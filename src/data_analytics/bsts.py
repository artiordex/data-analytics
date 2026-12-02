# =============================================================================
# 파일명: bsts.py
# 경로: src/data_analytics/bsts.py
# 목적: 베이지안 구조 시계열(BSTS) 및 반사실적 인과 효과를 추정함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""베이지안 구조 시계열(BSTS) 및 반사실적 인과 효과 분석 엔진

상태 공간 비관측 요소 모형(국소 선형 추세, 확률적 계절성, 외생 통제 변수)을 적용해 반사실적 추이를 추정하고, 무작위 A/B 대조군 없이 제품 출시·마케팅 캠페인·거시 충격의 인과 효과를 평가함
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
    """베이지안 구조 시계열 기반 반사실적 인과 효과 및 유의성 지표를 저장함"""

    actual_post_sum: float
    counterfactual_post_sum: float
    counterfactual_ci_95: tuple[float, float]
    absolute_lift: float
    absolute_lift_ci_95: tuple[float, float]
    relative_lift_pct: float
    relative_lift_ci_95: tuple[float, float]
    pointwise_average_lift: float
    posterior_prob_positive_effect: float  # P(누적 상승 효과 > 0)
    p_value_two_sided: float
    is_statistically_significant: bool


@dataclass
class BSTSResult:
    """BSTS 상태 공간 모형 적합 및 기간별 인과 궤적 결과를 저장함"""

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
    """상태 공간 모형(추세, 계절성, 회귀요소)을 적합하여 개입(Intervention)의 인과적 영향을 추정함"""

    @classmethod
    def generate_synthetic_intervention_series(
        cls,
        n_days: int = 120,
        intervention_day: int = 80,
        true_lift: float = 35.0,
        seed: int = 42,
    ) -> pd.DataFrame:
        """거시 통제 추세와 개입 충격을 포함한 일별 SaaS 매출 시계열을 생성함"""
        rng = np.random.default_rng(seed)

        dates = pd.date_range(start="2025-01-01", periods=n_days, freq="D")
        t = np.arange(n_days)

        # 외생 통제 변수인 시장 지수 (함께 추세가 움직이는 공변량)
        market_index = 100.0 + 0.15 * t + np.sin(2 * np.pi * t / 30.0) * 8.0 + rng.normal(0, 1.5, n_days)
        organic_traffic = 500.0 + 0.8 * t + np.cos(2 * np.pi * t / 7.0) * 40.0 + rng.normal(0, 10.0, n_days)

        # 기준 잠재 요소: 국소 선형 추세와 주간 요일 계절성
        baseline_trend = 120.0 + 0.45 * t
        weekly_seasonal = 15.0 * np.sin(2 * np.pi * t / 7.0)
        exog_effect = 0.35 * (market_index - 100.0) + 0.05 * (organic_traffic - 500.0)
        noise = rng.normal(0, 2.5, n_days)

        # 개입이 없었을 때의 반사실 경로
        counterfactual = baseline_trend + weekly_seasonal + exog_effect + noise

        # 실제 경로: 개입일부터 인과 상승 효과 반영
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
        """개입 전 기간으로 베이지안 구조 시계열 모형을 적합하고 개입 후 반사실적 효과를 평가함

        인자:
            df: 시계열 데이터가 포함된 데이터프레임
            time_col: 시각 또는 시간 순서 인덱스 열
            outcome_col: 결과 지표(예: 매출, 전환 수) 열
            intervention_time: 처치가 시작된 시각 또는 값
            post_col: 개입 이후 기간을 나타내는 선택적 0/1 열
            control_cols: 외생 공변량 열 목록(예: 시장 지수)
            seasonal_period: 계절 주기(예: 요일 주기는 7)
            level: 상태 공간 수준 설정('local linear trend', 'local level')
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

        # 개입 전 기간의 비관측 요소 상태공간 모형 적합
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

        # 분산 및 회귀 모수 추출
        param_dict = {name: round(float(val), 4) for name, val in zip(fitted_res.param_names, fitted_res.params)}

        # 개입 후 기간의 표본 외 반사실 예측 생성
        forecast = fitted_res.get_forecast(steps=n_post, exog=exog_post)
        summary_frame = forecast.summary_frame(alpha=0.05)

        cf_mean = summary_frame["mean"].values
        cf_se = summary_frame["mean_se"].values
        cf_ci_lower = summary_frame["mean_ci_lower"].values
        cf_ci_upper = summary_frame["mean_ci_upper"].values

        # 시점별·누적 인과 상승 효과 계산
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

        # 통계 추론용 누적 표준오차
        # 잔차 분산 sigma2_irregular
        sigma2_irregular = float(param_dict.get("sigma2.irregular", np.var(fitted_res.resid)))
        cum_var = float(np.sum(cf_se**2) + n_post * sigma2_irregular)
        cum_se = np.sqrt(max(1e-9, cum_var))

        # 실제 누적 상승 효과가 양수일 사후확률
        z_score = total_abs_lift / cum_se
        posterior_prob = float(stats.norm.cdf(z_score))
        # 작은 꼬리 확률을 직접 구해 1에서 뺄 때 생기는 정밀도 손실을 줄임
        p_val_two_sided = float(2.0 * stats.norm.sf(abs(z_score)))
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

        # 시점별 추이 데이터프레임 구성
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

        # 전략 요약과 분석 결과 작성
        summary_text = (
            f"During the post-intervention period of {n_post} periods, the observed response was {actual_post_sum:,.1f}. "
            f"In the absence of the intervention, the expected counterfactual baseline was {cf_post_sum:,.1f} "
            f"[95% CI: {cf_ci_lower_sum:,.1f}, {cf_ci_upper_sum:,.1f}]. "
            f"The intervention generated an estimated causal lift of {total_abs_lift:+,.1f} "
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
