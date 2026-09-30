# =============================================================================
# 파일명: causal.py
# 경로: src/data_analytics/causal.py
# 목적: 이중차분법(DiD) 및 성향점수매칭(PSM) 기반 인과추론 분석을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Causal Inference & Quasi-Experimental Evaluation Engine.

Implements Difference-in-Differences (DiD) and Propensity Score Matching (PSM)
for causal effect estimation when randomized A/B testing is unfeasible.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger("data_analytics.causal")


@dataclass
class DiDResult:
    """이중차분법(Difference-in-Differences) 추정치 및 회귀 분석 통계량을 저장함."""
    treatment_effect_estimate: float  # beta_3 (DiD estimator)
    standard_error: float
    t_stat: float
    p_value: float
    ci_95: tuple[float, float]
    mean_treatment_pre: float
    mean_treatment_post: float
    mean_control_pre: float
    mean_control_post: float
    counterfactual_estimate: float
    is_statistically_significant: bool
    summary_text: str


@dataclass
class PSMResult:
    """성향점수 매칭(PSM) 분석 및 공변량 균형도(SMD) 검증 결과를 저장함."""
    att: float  # Average Treatment Effect on the Treated
    p_value: float
    n_treated_matched: int
    n_control_matched: int
    covariate_balance: pd.DataFrame  # Standardized Mean Differences before and after
    treatment_mean: float
    matched_control_mean: float
    is_balanced: bool  # max post-match SMD < 0.10
    summary_text: str


class CausalInferenceEngine:
    """관측 데이터 기반 이중차분법 및 성향점수 매칭으로 처치 효과(ATT)를 편향 없이 추정함."""

    @classmethod
    def difference_in_differences(
        cls,
        df: pd.DataFrame,
        outcome_col: str,
        treatment_col: str,
        post_col: str,
        covariate_cols: list[str] | None = None,
    ) -> DiDResult:
        """Estimates Average Treatment Effect via Difference-in-Differences OLS regression.

        Model: Y = b0 + b1*Treatment + b2*Post + b3*(Treatment * Post) + gamma*X + e
        The causal impact is captured by b3.
        """
        data = df.dropna(subset=[outcome_col, treatment_col, post_col]).copy()
        data["did_interaction"] = data[treatment_col] * data[post_col]

        # Calculate sample means
        y = data[outcome_col].to_numpy(dtype=float)
        t_arr = data[treatment_col].to_numpy(dtype=float)
        p_arr = data[post_col].to_numpy(dtype=float)

        treat_pre = float(np.mean(y[(t_arr == 1) & (p_arr == 0)]))
        treat_post = float(np.mean(y[(t_arr == 1) & (p_arr == 1)]))
        ctrl_pre = float(np.mean(y[(t_arr == 0) & (p_arr == 0)]))
        ctrl_post = float(np.mean(y[(t_arr == 0) & (p_arr == 1)]))

        # Basic 2x2 DiD formula: (Treat_Post - Treat_Pre) - (Ctrl_Post - Ctrl_Pre)
        raw_did = (treat_post - treat_pre) - (ctrl_post - ctrl_pre)
        counterfactual = treat_pre + (ctrl_post - ctrl_pre)

        # Regression estimation for standard errors and p-values
        x_features = ["did_interaction", treatment_col, post_col]
        if covariate_cols:
            x_features.extend(covariate_cols)

        X = data[x_features].copy()
        X.insert(0, "intercept", 1.0)

        # OLS Normal Equation: (X'X)^-1 X'y
        X_mat = X.to_numpy(dtype=float)
        try:
            beta = np.linalg.pinv(X_mat.T @ X_mat) @ (X_mat.T @ y)
            residuals = y - X_mat @ beta
            n, k = X_mat.shape
            dof = max(n - k, 1)
            sigma2 = np.sum(residuals**2) / dof
            cov_matrix = sigma2 * np.linalg.pinv(X_mat.T @ X_mat)
            # did_interaction is at column index 1
            se_b3 = float(np.sqrt(cov_matrix[1, 1]))
            b3 = float(beta[1])
            t_stat = b3 / se_b3 if se_b3 > 0 else 0.0
            p_val = float(2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df=dof)))
            ci_lower = b3 - 1.96 * se_b3
            ci_upper = b3 + 1.96 * se_b3
        except Exception:
            b3 = raw_did
            se_b3 = 0.0
            t_stat = 0.0
            p_val = 1.0
            ci_lower, ci_upper = b3, b3

        sig = p_val < 0.05
        summary = (
            f"이중차분법(DiD) 처치 효과(Treatment Effect)는 {b3:+,.2f}로 추정되었습니다 "
            f"(p={p_val:.4f}, 95% CI: [{ci_lower:+,.2f}, {ci_upper:+,.2f}]). "
            f"실제 처치 집단 결과는 {treat_post:,.2f}이며, 처치가 없었을 경우의 반사실적 기대치(Counterfactual)는 {counterfactual:,.2f}입니다."
        )

        return DiDResult(
            treatment_effect_estimate=round(b3, 4),
            standard_error=round(se_b3, 4),
            t_stat=round(t_stat, 4),
            p_value=round(p_val, 5),
            ci_95=(round(ci_lower, 4), round(ci_upper, 4)),
            mean_treatment_pre=round(treat_pre, 2),
            mean_treatment_post=round(treat_post, 2),
            mean_control_pre=round(ctrl_pre, 2),
            mean_control_post=round(ctrl_post, 2),
            counterfactual_estimate=round(counterfactual, 2),
            is_statistically_significant=sig,
            summary_text=summary,
        )

    @classmethod
    def propensity_score_matching(
        cls,
        df: pd.DataFrame,
        outcome_col: str,
        treatment_col: str,
        feature_cols: list[str],
        caliper: float | None = 0.05,
    ) -> PSMResult:
        """Estimates Average Treatment Effect on Treated (ATT) using 1:1 Nearest-Neighbor Propensity Score Matching."""
        clean_df = df.dropna(subset=[outcome_col, treatment_col] + feature_cols).copy()

        # 1. Fit Propensity Score Model
        X = clean_df[feature_cols]
        t = clean_df[treatment_col].values

        ps_model = LogisticRegression(max_iter=500, random_state=42)
        ps_model.fit(X, t)
        propensity_scores = ps_model.predict_proba(X)[:, 1]
        clean_df["propensity_score"] = propensity_scores

        treated = clean_df[clean_df[treatment_col] == 1].reset_index(drop=True)
        control = clean_df[clean_df[treatment_col] == 0].reset_index(drop=True)

        if len(treated) == 0 or len(control) == 0:
            raise ValueError("Treatment or control group has 0 samples.")

        # 2. 1:1 Nearest Neighbor matching on propensity score
        nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree")
        nn.fit(control[["propensity_score"]])

        distances, indices = nn.kneighbors(treated[["propensity_score"]])

        matched_treated_indices = []
        matched_control_indices = []

        for i, dist in enumerate(distances):
            if caliper is None or dist[0] <= caliper:
                matched_treated_indices.append(i)
                matched_control_indices.append(indices[i][0])

        if len(matched_treated_indices) == 0:
            raise ValueError(f"No matched pairs found within caliper {caliper}.")

        matched_t = treated.iloc[matched_treated_indices].reset_index(drop=True)
        matched_c = control.iloc[matched_control_indices].reset_index(drop=True)

        # 3. Calculate ATT
        diffs = np.asarray(matched_t[outcome_col], dtype=float) - np.asarray(matched_c[outcome_col], dtype=float)
        att = float(np.mean(diffs))
        ttest_res = stats.ttest_1samp(diffs, popmean=0.0)
        p_val = float(np.asarray(getattr(ttest_res, "pvalue", ttest_res[1])).item())

        # 4. Check Covariate Balance (Standardized Mean Difference: SMD)
        balance_records = []
        is_balanced = True

        for col in feature_cols:
            t_orig = np.asarray(treated[col], dtype=float)
            c_orig = np.asarray(control[col], dtype=float)
            smd_pre = (np.mean(t_orig) - np.mean(c_orig)) / np.sqrt((np.var(t_orig) + np.var(c_orig)) / 2.0 + 1e-8)

            t_match = np.asarray(matched_t[col], dtype=float)
            c_match = np.asarray(matched_c[col], dtype=float)
            smd_post = (np.mean(t_match) - np.mean(c_match)) / np.sqrt((np.var(t_match) + np.var(c_match)) / 2.0 + 1e-8)

            if abs(smd_post) > 0.10:
                is_balanced = False

            balance_records.append(
                {
                    "feature": col,
                    "smd_pre_matching": round(float(smd_pre), 4),
                    "smd_post_matching": round(float(smd_post), 4),
                    "balanced": abs(smd_post) <= 0.10,
                }
            )

        balance_df = pd.DataFrame(balance_records)
        t_mean = float(np.mean(np.asarray(matched_t[outcome_col], dtype=float)))
        c_mean = float(np.mean(np.asarray(matched_c[outcome_col], dtype=float)))

        summary = (
            f"성향점수 매칭(PSM) ATT는 {att:+,.2f}로 추정되었습니다 "
            f"(처치군 평균: {t_mean:,.2f}, 매칭 대조군 평균: {c_mean:,.2f}, p={p_val:.4f}). "
            f"총 {len(matched_treated_indices):,}개 쌍 매칭 완료 (공변량 균형 상태: {'균형 확보(SMD<=0.10)' if is_balanced else '추가 보정 권장'})."
        )

        return PSMResult(
            att=round(att, 4),
            p_value=round(p_val, 5),
            n_treated_matched=len(matched_treated_indices),
            n_control_matched=len(matched_control_indices),
            covariate_balance=balance_df,
            treatment_mean=round(t_mean, 2),
            matched_control_mean=round(c_mean, 2),
            is_balanced=is_balanced,
            summary_text=summary,
        )
