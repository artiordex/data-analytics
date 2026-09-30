# =============================================================================
# 파일명: doubly_robust.py
# 경로: src/data_analytics/doubly_robust.py
# 목적: AIPW 기반 이중 강건(Doubly Robust) 인과추론 및 선택 편향을 보정함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Doubly Robust Causal Estimation & Inverse Probability Weighting (AIPW / IPTW) Engine.

Implements Augmented Inverse Probability Weighting (AIPW), Inverse Probability
of Treatment Weighting (IPTW), and Regression Adjustment (G-Computation).

AIPW possesses the 'double robustness' property: if either the propensity score
model (treatment assignment) OR the outcome regression model is correctly specified,
the causal treatment effect estimate remains asymptotically unbiased and efficient.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

logger = logging.getLogger("data_analytics.doubly_robust")


@dataclass
class EstimatorComparison:
    """단순 평균, 회귀 보정, 역확률 가중, 이중 강건 추정치 간의 편향 비교를 저장함."""

    naive_difference: float
    naive_p_value: float
    iptw_estimate: float
    iptw_ci_95: tuple[float, float]
    regression_adjustment_estimate: float
    regression_ci_95: tuple[float, float]
    aipw_doubly_robust_estimate: float
    aipw_se: float
    aipw_ci_95: tuple[float, float]
    aipw_p_value: float
    confounding_bias_gap: float  # Naive - AIPW


@dataclass
class DoublyRobustResult:
    """AIPW(Augmented IPW) 기반 인과 처치 효과 및 표준오차 추정 결과를 저장함."""

    total_samples: int
    treated_count: int
    control_count: int
    covariates: list[str]
    comparison: EstimatorComparison
    propensity_overlap_df: pd.DataFrame
    is_statistically_significant: bool
    summary_text: str
    insights: list[str]


class DoublyRobustEngine:
    """성향점수 모형과 결과 예측 모형 중 하나만 올바르게 설정되어도 일치성을 보장하는 이중 강건 인과추론을 수행함."""

    @classmethod
    def generate_confounded_saas_experiment(
        cls,
        n_samples: int = 1500,
        true_ate: float = 15.0,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Generates realistic observational SaaS data with strong treatment selection bias."""
        rng = np.random.default_rng(seed)

        user_ids = [f"USR-{1000 + i}" for i in range(n_samples)]
        prior_spend = rng.exponential(scale=80.0, size=n_samples) + 20.0
        tenure_months = rng.integers(1, 36, size=n_samples)
        weekly_active_days = rng.integers(1, 8, size=n_samples)
        support_tickets = rng.poisson(lam=1.5, size=n_samples)

        # Standardized confounders
        z_spend = (prior_spend - prior_spend.mean()) / prior_spend.std()
        z_tenure = (tenure_months - tenure_months.mean()) / tenure_months.std()
        z_active = (weekly_active_days - weekly_active_days.mean()) / weekly_active_days.std()
        z_tickets = (support_tickets - support_tickets.mean()) / support_tickets.std()

        # Selection bias: VIP users (high spend, high tenure) are far more likely to receive promotion
        selection_logit = 0.65 * z_spend + 0.40 * z_tenure + 0.30 * z_active - 0.25 * z_tickets - 0.15
        propensity = 1.0 / (1.0 + np.exp(-selection_logit))
        treatment = (rng.uniform(0, 1, size=n_samples) < propensity).astype(int)

        # Outcome generation: baseline + true ATE + confounding effects + noise
        baseline_revenue = (
            50.0 + 0.55 * prior_spend + 1.8 * tenure_months + 4.2 * weekly_active_days - 2.5 * support_tickets
        )
        noise = rng.normal(0, 8.0, size=n_samples)

        # Observed revenue: receives treatment lift if treated
        revenue = baseline_revenue + true_ate * treatment + noise

        return pd.DataFrame(
            {
                "user_id": user_ids,
                "treatment": treatment,
                "subsequent_ltv": np.round(revenue, 2),
                "prior_spend": np.round(prior_spend, 2),
                "tenure_months": tenure_months,
                "weekly_active_days": weekly_active_days,
                "support_tickets": support_tickets,
            }
        )

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        treatment_col: str = "treatment",
        outcome_col: str = "subsequent_ltv",
        covariate_cols: Sequence[str] | None = None,
        clip_bounds: tuple[float, float] = (0.02, 0.98),
    ) -> DoublyRobustResult:
        """Computes AIPW Doubly Robust effect, IPTW, and Regression Adjustment."""
        data = df.copy()
        n_total = len(data)

        w = data[treatment_col].values.astype(int)
        y = data[outcome_col].values.astype(float)

        treated_count = int(np.sum(w == 1))
        control_count = int(np.sum(w == 0))

        if covariate_cols is None:
            covariate_cols = [c for c in data.columns if c not in (treatment_col, outcome_col, "user_id")]

        x = data[list(covariate_cols)].values.astype(float)

        # 1. Naive Difference in Means
        y1_mean = float(np.mean(y[w == 1]))
        y0_mean = float(np.mean(y[w == 0]))
        naive_diff = y1_mean - y0_mean
        tt_res = stats.ttest_ind(y[w == 1], y[w == 0], equal_var=False)
        naive_p = float(np.asarray(tt_res.pvalue).item())

        # 2. Propensity Score Model e(X) = P(W = 1 | X)
        ps_model = LogisticRegression(max_iter=500)
        ps_model.fit(x, w)
        e_hat_raw = ps_model.predict_proba(x)[:, 1]
        e_hat = np.clip(e_hat_raw, clip_bounds[0], clip_bounds[1])

        # Propensity score common support diagnostics
        treated_ps = e_hat[w == 1]
        control_ps = e_hat[w == 0]
        overlap_df = pd.DataFrame(
            {
                "Group": ["Treated (W=1)", "Control (W=0)"],
                "Count": [treated_count, control_count],
                "Min_PS": [round(float(np.min(treated_ps)), 4), round(float(np.min(control_ps)), 4)],
                "Q25_PS": [
                    round(float(np.percentile(treated_ps, 25)), 4),
                    round(float(np.percentile(control_ps, 25)), 4),
                ],
                "Median_PS": [round(float(np.median(treated_ps)), 4), round(float(np.median(control_ps)), 4)],
                "Q75_PS": [
                    round(float(np.percentile(treated_ps, 75)), 4),
                    round(float(np.percentile(control_ps, 75)), 4),
                ],
                "Max_PS": [round(float(np.max(treated_ps)), 4), round(float(np.max(control_ps)), 4)],
            }
        )

        # 3. Inverse Probability of Treatment Weighting (IPTW / Horvitz-Thompson)
        iptw_weights_1 = w / e_hat
        iptw_weights_0 = (1.0 - w) / (1.0 - e_hat)
        iptw_mean_1 = np.sum(iptw_weights_1 * y) / np.sum(iptw_weights_1)
        iptw_mean_0 = np.sum(iptw_weights_0 * y) / np.sum(iptw_weights_0)
        iptw_tau = float(iptw_mean_1 - iptw_mean_0)

        # IPTW standard error via influence function
        iptw_psi = (iptw_weights_1 * (y - iptw_mean_1)) - (iptw_weights_0 * (y - iptw_mean_0))
        iptw_se = float(np.std(iptw_psi) / np.sqrt(n_total))
        iptw_ci = (round(iptw_tau - 1.96 * iptw_se, 2), round(iptw_tau + 1.96 * iptw_se, 2))

        # 4. Outcome Regression Model (G-Computation)
        m1_model = Ridge(alpha=1.0)
        m0_model = Ridge(alpha=1.0)
        m1_model.fit(x[w == 1], y[w == 1])
        m0_model.fit(x[w == 0], y[w == 0])

        mu1_hat = m1_model.predict(x)
        mu0_hat = m0_model.predict(x)
        g_comp_tau = float(np.mean(mu1_hat - mu0_hat))
        g_comp_se = float(np.std(mu1_hat - mu0_hat) / np.sqrt(n_total))
        g_comp_ci = (round(g_comp_tau - 1.96 * g_comp_se, 2), round(g_comp_tau + 1.96 * g_comp_se, 2))

        # 5. Augmented Inverse Probability Weighting (AIPW - Doubly Robust)
        gamma = (mu1_hat - mu0_hat) + (w * (y - mu1_hat) / e_hat) - ((1.0 - w) * (y - mu0_hat) / (1.0 - e_hat))
        aipw_tau = float(np.mean(gamma))
        aipw_se = float(np.std(gamma) / np.sqrt(n_total))
        aipw_ci = (round(aipw_tau - 1.96 * aipw_se, 2), round(aipw_tau + 1.96 * aipw_se, 2))

        z_score = aipw_tau / max(1e-9, aipw_se)
        aipw_p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z_score))))
        is_significant = (aipw_p_value < 0.05) and (aipw_ci[0] * aipw_ci[1] > 0)

        confounding_gap = naive_diff - aipw_tau

        comp = EstimatorComparison(
            naive_difference=round(naive_diff, 2),
            naive_p_value=round(float(naive_p), 4),
            iptw_estimate=round(iptw_tau, 2),
            iptw_ci_95=iptw_ci,
            regression_adjustment_estimate=round(g_comp_tau, 2),
            regression_ci_95=g_comp_ci,
            aipw_doubly_robust_estimate=round(aipw_tau, 2),
            aipw_se=round(aipw_se, 4),
            aipw_ci_95=aipw_ci,
            aipw_p_value=round(aipw_p_value, 4),
            confounding_bias_gap=round(confounding_gap, 2),
        )

        # 6. Strategic Insights
        insights = cls._generate_insights(comp, n_total, treated_count, control_count)
        summary_text = (
            f"Doubly Robust (AIPW) causal effect is estimated at +₩{aipw_tau:.2f} "
            f"(95% CI: [{aipw_ci[0]:.2f}, {aipw_ci[1]:.2f}], p={aipw_p_value:.4f}). "
            f"Observational confounding caused the Naive comparison (+₩{naive_diff:.2f}) "
            f"to exhibit a selection bias of +₩{confounding_gap:.2f}."
        )

        return DoublyRobustResult(
            total_samples=n_total,
            treated_count=treated_count,
            control_count=control_count,
            covariates=list(covariate_cols),
            comparison=comp,
            propensity_overlap_df=overlap_df,
            is_statistically_significant=is_significant,
            summary_text=summary_text,
            insights=insights,
        )

    @classmethod
    def _generate_insights(
        cls,
        c: EstimatorComparison,
        n_total: int,
        n_treated: int,
        n_control: int,
    ) -> list[str]:
        insights = []
        insights.append(
            f"Analyzed {n_total:,} observational users ({n_treated:,} treated, {n_control:,} control) across propensity and outcome models."
        )

        if abs(c.confounding_bias_gap) > 1.0:
            direction = "overestimated" if c.confounding_bias_gap > 0 else "underestimated"
            insights.append(
                f"Selection Bias Warning: Naive difference (+₩{c.naive_difference:,.2f}) {direction} the true causal lift "
                f"by +₩{abs(c.confounding_bias_gap):,.2f} due to non-random treatment assignment."
            )

        if c.aipw_p_value < 0.05:
            insights.append(
                f"Doubly Robust AIPW confirms genuine causal effect of +₩{c.aipw_doubly_robust_estimate:,.2f} "
                f"(95% CI: [{c.aipw_ci_95[0]:,.2f}, {c.aipw_ci_95[1]:,.2f}], p = {c.aipw_p_value:.4f})."
            )
        else:
            insights.append(
                f"No statistically significant treatment effect detected at alpha=0.05 (p={c.aipw_p_value:.4f})."
            )

        insights.append(
            "Double robustness holds: Consistency guaranteed even if either the propensity logit or the ridge outcome model is misspecified."
        )

        return insights
