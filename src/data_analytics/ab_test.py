# =============================================================================
# 파일명: ab_test.py
# 경로: src/data_analytics/ab_test.py
# 목적: 통계적 A/B 가설 검정 및 신뢰구간 분석을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Statistical A/B Testing & Hypothesis Testing Engine."""

from __future__ import annotations

import logging
import math
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

logger = logging.getLogger("data_analytics.ab_test")


class ABTestResult(NamedTuple):
    """통계적 가설 검정 및 신뢰구간 분석 결과를 저장함."""
    metric_type: str
    group_a_size: int
    group_b_size: int
    group_a_metric: float
    group_b_metric: float
    absolute_diff: float
    relative_lift_pct: float
    test_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    is_significant: bool
    test_method: str
    recommendation: str


class ABTestingEngine:
    """모비율 및 모평균 차이에 대한 통계적 가설 검정 및 표본 크기 계산을 수행함."""

    @classmethod
    def test_proportions(
        cls,
        count_a: int,
        nobs_a: int,
        count_b: int,
        nobs_b: int,
        alpha: float = 0.05,
        alternative: str = "two-sided",
    ) -> ABTestResult:
        """Run two-proportion Z-test and Chi-Square test for conversion rate experiments."""
        if nobs_a <= 0 or nobs_b <= 0:
            raise ValueError("Sample sizes must be strictly positive.")

        rate_a = count_a / nobs_a
        rate_b = count_b / nobs_b
        abs_diff = rate_b - rate_a
        relative_lift = ((rate_b - rate_a) / rate_a * 100.0) if rate_a > 0 else 0.0

        # Statsmodels two-proportion Z-test
        z_stat, p_val = proportions_ztest(
            count=[count_b, count_a],
            nobs=[nobs_b, nobs_a],
            alternative=alternative,
        )

        # 95% Confidence Interval for difference of proportions
        ci_lower, ci_upper = confint_proportions_2indep(
            count1=count_b,
            nobs1=nobs_b,
            count2=count_a,
            nobs2=nobs_a,
            alpha=alpha,
            method="wald",
        )

        is_significant = bool(p_val < alpha)

        if is_significant:
            if rate_b > rate_a:
                rec = (
                    f"실험군(B)의 전환율이 통계적으로 유의하게 {relative_lift:+.2f}% 향상되었습니다. 배포를 권장합니다."
                )
            else:
                rec = f"실험군(B)의 전환율이 통계적으로 유의하게 {relative_lift:+.2f}% 하락했습니다. 배포를 중단하고 롤백을 권장합니다."
        else:
            rec = f"p-value({p_val:.4f})가 유의수준({alpha}) 이상으로, 두 그룹 간 통계적 유의미한 차이가 없습니다 (표본 추가 수집 필요)."

        return ABTestResult(
            metric_type="Conversion Rate (Proportion)",
            group_a_size=nobs_a,
            group_b_size=nobs_b,
            group_a_metric=round(rate_a, 4),
            group_b_metric=round(rate_b, 4),
            absolute_diff=round(abs_diff, 4),
            relative_lift_pct=round(relative_lift, 2),
            test_statistic=round(float(z_stat), 4),
            p_value=round(float(p_val), 6),
            ci_lower=round(float(ci_lower), 4),
            ci_upper=round(float(ci_upper), 4),
            is_significant=is_significant,
            test_method="Two-Sample Proportions Z-Test",
            recommendation=rec,
        )

    @classmethod
    def test_continuous(
        cls,
        data_a: np.ndarray | list[float] | pd.Series,
        data_b: np.ndarray | list[float] | pd.Series,
        alpha: float = 0.05,
    ) -> ABTestResult:
        """Run hypothesis testing on continuous metrics (Revenue, ARPU, Time on Page)."""
        arr_a = np.asarray(data_a, dtype=float)
        arr_b = np.asarray(data_b, dtype=float)
        arr_a = arr_a[~np.isnan(arr_a)]
        arr_b = arr_b[~np.isnan(arr_b)]

        n_a, n_b = len(arr_a), len(arr_b)
        if n_a < 3 or n_b < 3:
            raise ValueError("Continuous test requires at least 3 samples per variant.")

        mean_a, mean_b = np.mean(arr_a), np.mean(arr_b)
        abs_diff = mean_b - mean_a
        relative_lift = ((mean_b - mean_a) / mean_a * 100.0) if mean_a != 0 else 0.0

        # Check normality via Shapiro-Wilk (on subsample if n > 5000)
        sub_a = arr_a[: min(n_a, 1000)]
        sub_b = arr_b[: min(n_b, 1000)]
        _, p_norm_a = stats.shapiro(sub_a)
        _, p_norm_b = stats.shapiro(sub_b)

        # Non-parametric vs Parametric selection
        if p_norm_a < 0.01 or p_norm_b < 0.01:
            # Skewed distribution (e.g. monetary revenue) -> Mann-Whitney U Test
            u_res = stats.mannwhitneyu(arr_b, arr_a, alternative="two-sided")
            test_name = "Mann-Whitney U Test (Non-parametric)"
            t_stat = float(np.asarray(u_res.statistic).item())
            p_val = float(np.asarray(u_res.pvalue).item())
        else:
            # Normal distribution -> Welch's t-test (unequal variances assumed)
            t_res = stats.ttest_ind(arr_b, arr_a, equal_var=False)
            test_name = "Welch's Two-Sample t-Test"
            t_stat = float(np.asarray(t_res.statistic).item())
            p_val = float(np.asarray(t_res.pvalue).item())

        # Effect Size: Cohen's d
        s_pooled = math.sqrt(((n_a - 1) * np.var(arr_a, ddof=1) + (n_b - 1) * np.var(arr_b, ddof=1)) / (n_a + n_b - 2))
        cohens_d = (mean_b - mean_a) / s_pooled if s_pooled > 0 else 0.0

        # 95% CI of difference of means
        se_diff = math.sqrt(np.var(arr_a, ddof=1) / n_a + np.var(arr_b, ddof=1) / n_b)
        ci_lower = abs_diff - (1.96 * se_diff)
        ci_upper = abs_diff + (1.96 * se_diff)

        is_significant = bool(p_val < alpha)

        if is_significant:
            rec = f"실험군(B)의 연속형 지표가 유의하게 {relative_lift:+.2f}% 변동했습니다 (Cohen's d: {cohens_d:.2f})."
        else:
            rec = f"두 그룹의 평균 차이가 통계적 유의미성에 도달하지 못했습니다 (p-value: {p_val:.4f})."

        return ABTestResult(
            metric_type="Continuous Metric (Mean/Revenue)",
            group_a_size=n_a,
            group_b_size=n_b,
            group_a_metric=round(float(mean_a), 2),
            group_b_metric=round(float(mean_b), 2),
            absolute_diff=round(float(abs_diff), 2),
            relative_lift_pct=round(relative_lift, 2),
            test_statistic=round(t_stat, 4),
            p_value=round(float(p_val), 6),
            ci_lower=round(float(ci_lower), 2),
            ci_upper=round(float(ci_upper), 2),
            is_significant=is_significant,
            test_method=test_name,
            recommendation=rec,
        )

    @classmethod
    def calculate_required_sample_size(
        cls,
        baseline_rate: float,
        min_detectable_effect_relative: float = 0.10,  # 10% lift
        alpha: float = 0.05,
        power: float = 0.80,
    ) -> int:
        """Calculate minimum required sample size per variant for a conversion experiment."""
        p1 = baseline_rate
        p2 = baseline_rate * (1 + min_detectable_effect_relative)
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)

        p_pooled = (p1 + p2) / 2
        numerator = (
            z_alpha * math.sqrt(2 * p_pooled * (1 - p_pooled)) + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        ) ** 2
        denominator = (p2 - p1) ** 2

        sample_size = math.ceil(numerator / denominator)
        return int(sample_size)
