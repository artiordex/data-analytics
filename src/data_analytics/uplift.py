# =============================================================================
# 파일명: uplift.py
# 경로: src/data_analytics/uplift.py
# 목적: 메타러너(S/T/X-Learner) 기반 이질적 처치 효과(HTE) 및 업리프트를 모델링함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Heterogeneous Treatment Effect (HTE) & Uplift Modeling Engine.

Implements S-Learner, T-Learner, and X-Learner meta-learners (Künzel et al. 2019)
to estimate Conditional Average Treatment Effects (CATE) / Individual Treatment Effects (ITE),
calculate Qini Curve / AUUC, and classify customer cohorts into Persuadables, Sure Things,
Lost Causes, and Sleeping Dogs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger("data_analytics.uplift")


@dataclass
class UpliftDecileSummary:
    """예측된 업리프트 분위수별 전환율 및 처치군/대조군 인원 요약을 저장함."""
    decile: int
    n_treated: int
    n_control: int
    treated_conv_rate: float
    control_conv_rate: float
    uplift: float
    cumulative_gain: float


@dataclass
class UpliftEvaluationResult:
    """Qini 곡선 면적(AUUC) 및 Qini 스코어 등 업리프트 모델 평가 결과를 저장함."""
    meta_learner: str
    sample_size: int
    overall_ate: float
    qini_score: float
    auuc: float
    decile_table: list[UpliftDecileSummary]
    segment_counts: dict[str, int]
    top_decile_lift: float


class UpliftEngine:
    """S-Learner, T-Learner, X-Learner 메타러너 기법으로 개별 사용자별 조건부 평균 처치 효과(CATE)를 추정함."""

    @classmethod
    def fit_s_learner(
        cls,
        df: pd.DataFrame,
        feature_cols: list[str],
        treatment_col: str,
        outcome_col: str,
        model_type: Literal["lightgbm", "sklearn"] = "lightgbm",
        random_state: int = 42,
    ) -> np.ndarray:
        """S-Learner (Single Model): Fits Y ~ f(X, T) and evaluates f(X, 1) - f(X, 0)."""
        X = df[feature_cols].copy()
        T = df[treatment_col].values.astype(int)
        y = df[outcome_col].values.astype(float)

        X_with_t = X.copy()
        X_with_t["_treatment_flag_"] = T

        if model_type == "lightgbm":
            model = LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=random_state, verbose=-1)
        else:
            model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, random_state=random_state)

        model.fit(X_with_t, y)

        X_t1 = X.copy()
        X_t1["_treatment_flag_"] = 1
        pred_1 = model.predict(X_t1)

        X_t0 = X.copy()
        X_t0["_treatment_flag_"] = 0
        pred_0 = model.predict(X_t0)

        cate = pred_1 - pred_0
        return np.asarray(cate, dtype=float)

    @classmethod
    def fit_t_learner(
        cls,
        df: pd.DataFrame,
        feature_cols: list[str],
        treatment_col: str,
        outcome_col: str,
        model_type: Literal["lightgbm", "sklearn"] = "lightgbm",
        random_state: int = 42,
    ) -> np.ndarray:
        """T-Learner (Two Models): Fits f1(X) on treated and f0(X) on control."""
        treated_mask = df[treatment_col] == 1
        control_mask = df[treatment_col] == 0

        X_t = df.loc[treated_mask, feature_cols]
        y_t = df.loc[treated_mask, outcome_col].values.astype(float)

        X_c = df.loc[control_mask, feature_cols]
        y_c = df.loc[control_mask, outcome_col].values.astype(float)

        if model_type == "lightgbm":
            model_t = LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=random_state, verbose=-1)
            model_c = LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=random_state, verbose=-1)
        else:
            model_t = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, random_state=random_state)
            model_c = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, random_state=random_state)

        model_t.fit(X_t, y_t)
        model_c.fit(X_c, y_c)

        all_X = df[feature_cols]
        pred_1 = model_t.predict(all_X)
        pred_0 = model_c.predict(all_X)

        cate = pred_1 - pred_0
        return np.asarray(cate, dtype=float)

    @classmethod
    def fit_x_learner(
        cls,
        df: pd.DataFrame,
        feature_cols: list[str],
        treatment_col: str,
        outcome_col: str,
        model_type: Literal["lightgbm", "sklearn"] = "lightgbm",
        random_state: int = 42,
    ) -> np.ndarray:
        """X-Learner (Cross-Learner): Superior performance in unbalanced treatment regimes."""
        treated_mask = df[treatment_col] == 1
        control_mask = df[treatment_col] == 0

        X_t = df.loc[treated_mask, feature_cols]
        y_t = df.loc[treated_mask, outcome_col].values.astype(float)

        X_c = df.loc[control_mask, feature_cols]
        y_c = df.loc[control_mask, outcome_col].values.astype(float)

        # Stage 1: Fit base models
        if model_type == "lightgbm":
            base_t = LGBMRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state, verbose=-1)
            base_c = LGBMRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state, verbose=-1)
        else:
            base_t = GradientBoostingRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state)
            base_c = GradientBoostingRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state)

        base_t.fit(X_t, y_t)
        base_c.fit(X_c, y_c)

        # Stage 2: Impute counterfactuals
        # D_1 = Y_1 - base_c(X_1)
        # D_0 = base_t(X_0) - Y_0
        d_1 = y_t - base_c.predict(X_t)
        d_0 = base_t.predict(X_c) - y_c

        # Stage 3: Fit effect models
        if model_type == "lightgbm":
            effect_t = LGBMRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state, verbose=-1)
            effect_c = LGBMRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state, verbose=-1)
        else:
            effect_t = GradientBoostingRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state)
            effect_c = GradientBoostingRegressor(n_estimators=80, learning_rate=0.05, random_state=random_state)

        effect_t.fit(X_t, d_1)
        effect_c.fit(X_c, d_0)

        # Stage 4: Propensity score model e(X) = P(T=1 | X)
        all_X = df[feature_cols]
        all_T = df[treatment_col].values.astype(int)
        prop_model = LogisticRegression(random_state=random_state, max_iter=500)
        prop_model.fit(all_X, all_T)
        propensity = prop_model.predict_proba(all_X)[:, 1]

        # Stage 5: Weighted CATE: e(X) * effect_c(X) + (1 - e(X)) * effect_t(X)
        pred_tau_c = effect_c.predict(all_X)
        pred_tau_t = effect_t.predict(all_X)

        cate = propensity * pred_tau_c + (1.0 - propensity) * pred_tau_t
        return np.asarray(cate, dtype=float)

    @classmethod
    def evaluate_uplift(
        cls,
        df: pd.DataFrame,
        predicted_cate: np.ndarray,
        treatment_col: str,
        outcome_col: str,
        meta_learner_name: str = "X-Learner",
    ) -> UpliftEvaluationResult:
        """Evaluates Uplift model using Qini Curve, AUUC, and Decile Lift decomposition."""
        eval_df = df[[treatment_col, outcome_col]].copy()
        eval_df["pred_uplift"] = predicted_cate
        # Sort descending by predicted uplift (best targeting first)
        eval_df = eval_df.sort_values("pred_uplift", ascending=False).reset_index(drop=True)

        n = len(eval_df)
        total_treated = int(eval_df[treatment_col].sum())
        total_control = int(n - total_treated)
        total_conv_treated = float(eval_df.loc[eval_df[treatment_col] == 1, outcome_col].sum())
        total_conv_control = float(eval_df.loc[eval_df[treatment_col] == 0, outcome_col].sum())

        overall_ate = (total_conv_treated / max(total_treated, 1)) - (total_conv_control / max(total_control, 1))

        # 10 Decile Analysis
        eval_df["decile"] = pd.qcut(eval_df.index, q=10, labels=range(1, 11))
        decile_list: list[UpliftDecileSummary] = []

        cum_treated_conv = 0.0
        cum_control_conv = 0.0
        cum_treated = 0
        cum_control = 0

        for d in range(1, 11):
            sub = eval_df[eval_df["decile"] == d]
            n_t = int(sub[treatment_col].sum())
            n_c = int(len(sub) - n_t)
            conv_t = float(sub.loc[sub[treatment_col] == 1, outcome_col].sum())
            conv_c = float(sub.loc[sub[treatment_col] == 0, outcome_col].sum())

            rate_t = (conv_t / n_t) if n_t > 0 else 0.0
            rate_c = (conv_c / n_c) if n_c > 0 else 0.0
            uplift_d = rate_t - rate_c

            cum_treated_conv += conv_t
            cum_control_conv += conv_c
            cum_treated += n_t
            cum_control += n_c

            # Qini cumulative gain: Y_t - (Y_c * N_t / N_c)
            scale = (cum_treated / cum_control) if cum_control > 0 else 1.0
            cum_gain = cum_treated_conv - (cum_control_conv * scale)

            decile_list.append(
                UpliftDecileSummary(
                    decile=d,
                    n_treated=n_t,
                    n_control=n_c,
                    treated_conv_rate=round(rate_t, 4),
                    control_conv_rate=round(rate_c, 4),
                    uplift=round(uplift_d, 4),
                    cumulative_gain=round(cum_gain, 2),
                )
            )

        # AUUC (Area Under Uplift Curve) and Qini Score
        # Qini curve coordinates: (n_t / total_t, cum_gain)
        qini_curve = [0.0] + [row.cumulative_gain for row in decile_list]
        random_baseline = np.linspace(0, qini_curve[-1], 11)
        qini_score = float(np.sum(np.array(qini_curve) - random_baseline))

        auuc = float(np.mean(qini_curve[1:]))
        top_decile_lift = decile_list[0].uplift

        # Quadrant segmentation
        # High uplift (> 0.03): Persuadables
        # Negative uplift (< -0.01): Sleeping Dogs
        # Remainder:
        #   If outcome_rate high -> Sure Things
        #   Else -> Lost Causes
        segment_counts = {
            "Persuadables (적극 타겟팅 추천)": int(np.sum(predicted_cate >= 0.03)),
            "Sure Things (자연 전환군 / 비용 절감)": int(
                np.sum((predicted_cate < 0.03) & (predicted_cate >= 0.0) & (eval_df[outcome_col] == 1))
            ),
            "Lost Causes (반응 무관 비전환군)": int(
                np.sum((predicted_cate < 0.03) & (predicted_cate >= 0.0) & (eval_df[outcome_col] == 0))
            ),
            "Sleeping Dogs (역효과 방지군)": int(np.sum(predicted_cate < 0.0)),
        }

        return UpliftEvaluationResult(
            meta_learner=meta_learner_name,
            sample_size=n,
            overall_ate=round(overall_ate, 4),
            qini_score=round(qini_score, 2),
            auuc=round(auuc, 2),
            decile_table=decile_list,
            segment_counts=segment_counts,
            top_decile_lift=round(top_decile_lift, 4),
        )

    @classmethod
    def generate_synthetic_uplift_data(
        cls,
        n_samples: int = 3000,
        treatment_ratio: float = 0.5,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Generates realistic marketing campaign data with known heterogeneous treatment effects."""
        np.random.seed(random_state)

        age = np.random.normal(34, 8, n_samples).clip(19, 65)
        tenure_months = np.random.exponential(12, n_samples).clip(1, 60)
        recent_logins = np.random.poisson(15, n_samples)
        past_spend = np.random.lognormal(10, 0.8, n_samples)

        T = (np.random.random(n_samples) < treatment_ratio).astype(int)

        # Baseline conversion propensity (without treatment)
        # Higher spend & logins -> naturally higher baseline
        base_logit = -2.5 + 0.05 * (age - 34) + 0.04 * recent_logins + 0.000005 * past_spend
        p_base = 1.0 / (1.0 + np.exp(-base_logit))

        # Heterogeneous treatment effect (Lift tau):
        # High uplift for younger users with high recent logins (Persuadables)
        # Negative uplift for older users with very high tenure (Sleeping Dogs: annoyed by push)
        tau = 0.15 * (recent_logins > 16) - 0.08 * (age > 48) + 0.05

        p_treated = np.clip(p_base + tau, 0.01, 0.99)
        p_actual = np.where(T == 1, p_treated, p_base)

        y = (np.random.random(n_samples) < p_actual).astype(int)

        return pd.DataFrame(
            {
                "age": np.round(age, 1),
                "tenure_months": np.round(tenure_months, 1),
                "recent_logins": recent_logins,
                "past_spend": np.round(past_spend, 0),
                "treatment": T,
                "conversion": y,
            }
        )
