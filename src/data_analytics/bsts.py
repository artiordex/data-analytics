# =============================================================================
# 파일명: bsts.py
# 경로: src/data_analytics/bsts.py
# 목적: 베이지안 구조 시계열(BSTS) 및 반사실적 인과 효과를 추정함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Bayesian Structural Time Series (BSTS) & Counterfactual Causal Impact Engine.

Implements state-space unobserved components modeling (local linear trend,
stochastic seasonality, and exogenous control regressors) to estimate counterfactual
trajectories and evaluate the causal lift of product launches, marketing campaigns,
or macro shocks without randomized A/B control groups.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.statespace.structural import UnobservedComponents

logger = logging.getLogger("data_analytics.bsts")


@dataclass
class CausalImpactMetrics:
    """베이지안 구조 시계열 기반 반사실적 인과 효과 및 유의성 지표를 저장함."""

    actual_post_sum: float
    counterfactual_post_sum: float
    counterfactual_ci_95: tuple[float, float]
    absolute_lift: float
    absolute_lift_ci_95: tuple[float, float]
    relative_lift_pct: float
    relative_lift_ci_95: tuple[float, float]
    pointwise_average_lift: float
    posterior_prob_positive_effect: float  # P(Cumulative Lift > 0)
    p_value_two_sided: float
    is_statistically_significant: bool


@dataclass
class BSTSResult:
    """BSTS 상태 공간 모형 적합 및 기간별 인과 궤적 결과를 저장함."""

    pre_period_length: int
    post_period_length: int
    model_aic: float
    model_bic: float
    metrics: CausalImpactMetrics
    pointwise_df: pd.DataFrame
    parameters: dict[str, float]
    summary_text: str
    insights: list[str]


class BayesianStructuralTimeSeriesEngine:
    """상태 공간 모형(추세, 계절성, 회귀요소)을 적합하여 개입(Intervention)의 인과적 영향을 추정함."""

    @classmethod
    def generate_synthetic_intervention_series(
        cls,
        n_days: int = 120,
        intervention_day: int = 80,
        true_lift: float = 35.0,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Generates realistic daily SaaS revenue series with macro control trends and an intervention shock."""
        rng = np.random.default_rng(seed)

        dates = pd.date_range(start="2025-01-01", periods=n_days, freq="D")
        t = np.arange(n_days)

        # Exogenous control market index (co-trending covariate)
        market_index = 100.0 + 0.15 * t + np.sin(2 * np.pi * t / 30.0) * 8.0 + rng.normal(0, 1.5, n_days)
        organic_traffic = 500.0 + 0.8 * t + np.cos(2 * np.pi * t / 7.0) * 40.0 + rng.normal(0, 10.0, n_days)

        # Baseline latent components: local linear trend + weekly day-of-week seasonality
        baseline_trend = 120.0 + 0.45 * t
        weekly_seasonal = 15.0 * np.sin(2 * np.pi * t / 7.0)
        exog_effect = 0.35 * (market_index - 100.0) + 0.05 * (organic_traffic - 500.0)
        noise = rng.normal(0, 2.5, n_days)

        # Counterfactual path (what would have happened without intervention)
        counterfactual = baseline_trend + weekly_seasonal + exog_effect + noise

        # Actual path: receives causal lift shock starting at intervention_day
        treatment_shock = np.zeros(n_days)
        treatment_shock[intervention_day:] = true_lift + rng.normal(0, 1.0, n_days - intervention_day)

        actual_revenue = counterfactual + treatment_shock

        return pd.DataFrame(
            {
                "date": dates,
                "revenue": np.round(actual_revenue, 2),
                "market_index": np.round(market_index, 2),
                "organic_traffic": np.round(organic_traffic, 2),
                "is_post_intervention": (t >= intervention_day).astype(int),
            }
        )

    @classmethod
    def fit_causal_impact(
        cls,
        df: pd.DataFrame,
        time_col: str = "date",
        outcome_col: str = "revenue",
        intervention_time: Any | None = None,
        post_col: str | None = "is_post_intervention",
        control_cols: Sequence[str] | None = None,
        seasonal_period: int | None = 7,
        level: str = "local linear trend",
    ) -> BSTSResult:
        """Fits Bayesian Structural Time Series on pre-period and evaluates post-period counterfactual lift.

        Args:
            df: DataFrame containing time series data.
            time_col: Column with timestamps or chronological indices.
            outcome_col: Target metric (e.g. revenue, conversion volume).
            intervention_time: Timestamp or value indicating when treatment began.
            post_col: Optional pre-computed 0/1 indicator for post-intervention period.
            control_cols: Optional list of exogenous covariate columns (e.g. market index).
            seasonal_period: Integer period for seasonal cycle (e.g. 7 for day-of-week).
            level: State-space level specification ('local linear trend', 'local level').
        """
        data = df.sort_values(by=time_col).reset_index(drop=True)

        if intervention_time is not None:
            post_mask = data[time_col] >= intervention_time
        elif post_col in data.columns:
            post_mask = data[post_col] == 1
        else:
            raise ValueError("Must provide either intervention_time or post_col indicator.")

        pre_mask = ~post_mask
        n_pre = int(pre_mask.sum())
        n_post = int(post_mask.sum())

        if n_pre < 15:
            raise ValueError(f"Pre-intervention period must have at least 15 points (got {n_pre}).")
        if n_post < 1:
            raise ValueError("Post-intervention period is empty.")

        y_pre = data.loc[pre_mask, outcome_col].values.astype(float)
        y_post = data.loc[post_mask, outcome_col].values.astype(float)

        exog_pre = None
        exog_post = None
        if control_cols and len(control_cols) > 0:
            exog_pre = data.loc[pre_mask, list(control_cols)].values.astype(float)
            exog_post = data.loc[post_mask, list(control_cols)].values.astype(float)

        # 1. Fit Unobserved Components State-Space Model on Pre-Intervention Period
        model = UnobservedComponents(
            endog=y_pre,
            exog=exog_pre,
            level=level,
            seasonal=seasonal_period,
            stochastic_seasonal=(seasonal_period is not None),
        )

        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            fitted_res = model.fit(disp=False, maxiter=500)

        # Extract variance and regression parameters
        param_dict = {name: round(float(val), 4) for name, val in zip(fitted_res.param_names, fitted_res.params)}

        # 2. Generate Out-of-Sample Counterfactual Forecast for Post-Intervention Period
        forecast = fitted_res.get_forecast(steps=n_post, exog=exog_post)
        summary_frame = forecast.summary_frame(alpha=0.05)

        cf_mean = summary_frame["mean"].values
        cf_se = summary_frame["mean_se"].values
        cf_ci_lower = summary_frame["mean_ci_lower"].values
        cf_ci_upper = summary_frame["mean_ci_upper"].values

        # 3. Calculate Pointwise and Cumulative Causal Lift
        pointwise_lift = y_post - cf_mean
        pointwise_ci_lower = y_post - cf_ci_upper
        pointwise_ci_upper = y_post - cf_ci_lower
        cumulative_lift = np.cumsum(pointwise_lift)

        actual_post_sum = float(np.sum(y_post))
        cf_post_sum = float(np.sum(cf_mean))
        cf_ci_lower_sum = float(np.sum(cf_ci_lower))
        cf_ci_upper_sum = float(np.sum(cf_ci_upper))

        total_abs_lift = float(np.sum(pointwise_lift))
        total_abs_ci_lower = float(np.sum(pointwise_ci_lower))
        total_abs_ci_upper = float(np.sum(pointwise_ci_upper))

        rel_lift_pct = (total_abs_lift / max(1e-6, cf_post_sum)) * 100.0
        rel_ci_lower = (total_abs_ci_lower / max(1e-6, cf_post_sum)) * 100.0
        rel_ci_upper = (total_abs_ci_upper / max(1e-6, cf_post_sum)) * 100.0

        # Cumulative Standard Error for statistical inference
        # Residual variance sigma2_irregular
        sigma2_irregular = float(param_dict.get("sigma2.irregular", np.var(fitted_res.resid)))
        cum_var = float(np.sum(cf_se**2) + n_post * sigma2_irregular)
        cum_se = np.sqrt(max(1e-9, cum_var))

        # Posterior probability that true cumulative lift is strictly positive
        z_score = total_abs_lift / cum_se
        posterior_prob = float(stats.norm.cdf(z_score))
        p_val_two_sided = float(2.0 * (1.0 - stats.norm.cdf(abs(z_score))))
        is_significant = (p_val_two_sided < 0.05) and (posterior_prob > 0.95 or posterior_prob < 0.05)

        metrics = CausalImpactMetrics(
            actual_post_sum=round(actual_post_sum, 2),
            counterfactual_post_sum=round(cf_post_sum, 2),
            counterfactual_ci_95=(round(cf_ci_lower_sum, 2), round(cf_ci_upper_sum, 2)),
            absolute_lift=round(total_abs_lift, 2),
            absolute_lift_ci_95=(round(total_abs_ci_lower, 2), round(total_abs_ci_upper, 2)),
            relative_lift_pct=round(rel_lift_pct, 2),
            relative_lift_ci_95=(round(rel_ci_lower, 2), round(rel_ci_upper, 2)),
            pointwise_average_lift=round(float(np.mean(pointwise_lift)), 2),
            posterior_prob_positive_effect=round(posterior_prob, 4),
            p_value_two_sided=round(p_val_two_sided, 4),
            is_statistically_significant=is_significant,
        )

        # 4. Build Pointwise Trajectory DataFrame
        post_dates = data.loc[post_mask, time_col].values
        pointwise_df = pd.DataFrame(
            {
                "time": post_dates,
                "actual": np.round(y_post, 2),
                "counterfactual": np.round(cf_mean, 2),
                "cf_ci_lower": np.round(cf_ci_lower, 2),
                "cf_ci_upper": np.round(cf_ci_upper, 2),
                "pointwise_lift": np.round(pointwise_lift, 2),
                "cumulative_lift": np.round(cumulative_lift, 2),
            }
        )

        # 5. Strategic summary text and insights
        summary_text = (
            f"During the post-intervention period of {n_post} periods, the observed response was {actual_post_sum:,.1f}. "
            f"In the absence of the intervention, the expected counterfactual baseline was {cf_post_sum:,.1f} "
            f"[95% CI: {cf_ci_lower_sum:,.1f}, {cf_ci_upper_sum:,.1f}]. "
            f"The intervention generated an estimated causal lift of +{total_abs_lift:,.1f} "
            f"({rel_lift_pct:+.1f}%), with posterior probability of positive causal effect P(Lift > 0) = {posterior_prob * 100:.1f}% "
            f"(p = {p_val_two_sided:.4f})."
        )

        insights = cls._generate_insights(metrics, n_pre, n_post, param_dict)

        return BSTSResult(
            pre_period_length=n_pre,
            post_period_length=n_post,
            model_aic=round(float(fitted_res.aic), 2),
            model_bic=round(float(fitted_res.bic), 2),
            metrics=metrics,
            pointwise_df=pointwise_df,
            parameters=param_dict,
            summary_text=summary_text,
            insights=insights,
        )

    @classmethod
    def _generate_insights(
        cls,
        m: CausalImpactMetrics,
        n_pre: int,
        n_post: int,
        params: dict[str, float],
    ) -> list[str]:
        insights = []

        if m.is_statistically_significant:
            insights.append(
                f"Statistically significant causal impact confirmed: {m.relative_lift_pct:+.1f}% lift "
                f"(95% CI: [{m.relative_lift_ci_95[0]:+.1f}%, {m.relative_lift_ci_95[1]:+.1f}%], "
                f"P(Lift > 0) = {m.posterior_prob_positive_effect * 100:.1f}%)."
            )
        else:
            insights.append(
                f"No statistically significant causal effect detected at alpha=0.05 (p={m.p_value_two_sided:.4f}). "
                f"The observed delta could plausibly be explained by natural stochastic variation."
            )

        insights.append(
            f"Trained on {n_pre} pre-intervention observations with state-space trend & seasonal decomposition; "
            f"evaluated over {n_post} post-intervention intervals."
        )

        exog_betas = {k: v for k, v in params.items() if k.startswith("beta.")}
        if exog_betas:
            beta_strs = [f"{k.replace('beta.', '')}: {v:+.3f}" for k, v in exog_betas.items()]
            insights.append(f"Exogenous control elasticities: {', '.join(beta_strs)}.")

        return insights
