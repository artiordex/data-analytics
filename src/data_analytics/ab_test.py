# =============================================================================
# 파일명: ab_test.py
# 경로: src/data_analytics/ab_test.py
# 목적: 통계적 A/B 가설 검정 및 신뢰구간 분석을 수행함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-28
# =============================================================================

"""통계적 A/B 및 가설 검정 엔진"""

from __future__ import annotations

import logging
import math
from numbers import Real
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

logger = logging.getLogger("data_analytics.ab_test")


def _validate_open_unit_interval(value: object, parameter_name: str) -> None:
    """값이 0보다 크고 1보다 작은 실수인지 검사함"""
    if not isinstance(value, Real) or isinstance(value, np.timedelta64) or not 0.0 < value < 1.0:
        raise ValueError(f"{parameter_name} must be strictly between 0 and 1.")


def validate_significance_level(alpha: object) -> None:
    """유의수준으로 0보다 크고 1보다 작은 실수가 주어졌는지 검사함

    타입이나 범위가 조건을 벗어나면 `ValueError`를 발생시킴
    """
    _validate_open_unit_interval(alpha, "alpha")


class ABTestResult(NamedTuple):
    """통계적 가설 검정 및 신뢰구간 분석 결과를 저장함"""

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
    """모비율 및 모평균 차이에 대한 통계적 가설 검정 및 표본 크기 계산을 수행함"""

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
        """두 그룹의 전환 수와 표본 수로 전환율 차이를 검정하고 신뢰구간을 반환함

        각 그룹의 표본 수는 양수이며 전환 수는 0 이상 해당 그룹의 표본 수 이하여야 함
        `alpha`는 0보다 크고 1보다 작은 실수이며 조건에 맞지 않는 입력은
        `ValueError`로 거부함
        """
        validate_significance_level(alpha)
        if nobs_a <= 0 or nobs_b <= 0:
            raise ValueError("Sample sizes must be strictly positive.")
        for group, conversion_count, sample_size in (("A", count_a, nobs_a), ("B", count_b, nobs_b)):
            if not 0 <= conversion_count <= sample_size:
                raise ValueError(f"Group {group} conversions must be between 0 and its sample size, inclusive.")

        rate_a = count_a / nobs_a
        rate_b = count_b / nobs_b
        abs_diff = rate_b - rate_a
        relative_lift = ((rate_b - rate_a) / rate_a * 100.0) if rate_a > 0 else 0.0

        # statsmodels 두 비율 Z 검정
        z_stat, p_val = proportions_ztest(
            count=[count_b, count_a],
            nobs=[nobs_b, nobs_a],
            alternative=alternative,
        )

        # 두 비율 차이의 양측 신뢰구간을 신뢰수준 1 - alpha에서 계산함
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
        """두 그룹의 독립 표본으로 연속형 지표를 검정함

        각 그룹은 유한한 관측값과 결측값을 받으며 결측값을 제외한 관측값이 3개 이상이어야 함
        유의성 판정에 사용할 `alpha`는 0보다 크고 1보다 작은 실수임
        무한 관측값, 조건에 맞지 않는 `alpha`, 유한하지 않은 p값에는 `ValueError`를 발생시킴
        평균 차이의 95% 근사 신뢰구간을 반환함
        """
        validate_significance_level(alpha)
        arr_a = np.asarray(data_a, dtype=float)
        arr_b = np.asarray(data_b, dtype=float)
        if np.isinf(arr_a).any() or np.isinf(arr_b).any():
            raise ValueError("두 지표 열에는 유한한 숫자 또는 빈 셀이 필요합니다.")
        arr_a = arr_a[~np.isnan(arr_a)]
        arr_b = arr_b[~np.isnan(arr_b)]

        n_a, n_b = len(arr_a), len(arr_b)
        if n_a < 3 or n_b < 3:
            raise ValueError("Continuous test requires at least 3 samples per variant.")

        mean_a, mean_b = np.mean(arr_a), np.mean(arr_b)
        abs_diff = mean_b - mean_a
        relative_lift = ((mean_b - mean_a) / mean_a * 100.0) if mean_a != 0 else 0.0

        # Shapiro-Wilk 정규성 검정 (5,000개 초과 시 일부 표본 사용)
        sub_a = arr_a[: min(n_a, 1000)]
        sub_b = arr_b[: min(n_b, 1000)]
        _, p_norm_a = stats.shapiro(sub_a)
        _, p_norm_b = stats.shapiro(sub_b)

        # 비모수·모수 검정 선택
        if p_norm_a < 0.01 or p_norm_b < 0.01:
            # 비대칭 분포(예: 매출)에는 Mann-Whitney U 검정
            u_res = stats.mannwhitneyu(arr_b, arr_a, alternative="two-sided")
            test_name = "Mann-Whitney U Test (Non-parametric)"
            t_stat = float(np.asarray(u_res.statistic).item())
            p_val = float(np.asarray(u_res.pvalue).item())
        else:
            # 정규분포에는 Welch t 검정 (등분산을 가정하지 않음)
            t_res = stats.ttest_ind(arr_b, arr_a, equal_var=False)
            test_name = "Welch's Two-Sample t-Test"
            t_stat = float(np.asarray(t_res.statistic).item())
            p_val = float(np.asarray(t_res.pvalue).item())

        if not math.isfinite(p_val):
            raise ValueError("p-value를 계산할 수 없습니다. 두 그룹의 지표 값과 변동을 확인하세요.")

        # 효과 크기: Cohen의 d
        s_pooled = math.sqrt(((n_a - 1) * np.var(arr_a, ddof=1) + (n_b - 1) * np.var(arr_b, ddof=1)) / (n_a + n_b - 2))
        cohens_d = (mean_b - mean_a) / s_pooled if s_pooled > 0 else 0.0

        # 평균 차이의 95% 신뢰구간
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
        min_detectable_effect_relative: float = 0.10,  # 상승 효과 10%
        alpha: float = 0.05,
        power: float = 0.80,
    ) -> int:
        """전환 실험에서 각 그룹에 필요한 최소 표본 크기를 계산함

        기준 전환율과 상대 효과를 적용한 목표 전환율은 0 이상 1 이하인 유한한 값임
        두 전환율의 차이의 제곱은 0보다 커야 함
        양측 검정의 유의수준 `alpha`와 검정력 `power`는 각각 0보다 크고 1보다 작은 실수임
        입력 조건을 충족하지 않거나 유한한 표본 수를 계산할 수 없으면
        `ValueError`를 발생시킴
        """
        validate_significance_level(alpha)
        if not 0.0 <= baseline_rate <= 1.0:
            raise ValueError("baseline_rate must be between 0 and 1, inclusive.")
        target_rate = baseline_rate * (1 + min_detectable_effect_relative)
        if not 0.0 <= target_rate <= 1.0:
            raise ValueError("Target conversion rate must be between 0 and 1, inclusive.")

        squared_rate_difference = (target_rate - baseline_rate) ** 2
        if squared_rate_difference == 0.0:
            raise ValueError("Conversion rate difference is too small to calculate the required sample size.")

        _validate_open_unit_interval(power, "power")
        upper_tail_probability = alpha / 2
        if upper_tail_probability == 0.0:
            raise ValueError("alpha is too small to calculate the two-sided critical value.")

        # 작은 상측 꼬리 확률을 1에서 빼면 1로 반올림될 수 있음
        z_alpha = stats.norm.isf(upper_tail_probability)
        z_beta = stats.norm.ppf(power)

        p_pooled = (baseline_rate + target_rate) / 2
        numerator = (
            z_alpha * math.sqrt(2 * p_pooled * (1 - p_pooled))
            + z_beta * math.sqrt(baseline_rate * (1 - baseline_rate) + target_rate * (1 - target_rate))
        ) ** 2

        with np.errstate(over="ignore"):
            unrounded_sample_size = numerator / squared_rate_difference
        if not math.isfinite(unrounded_sample_size):
            raise ValueError("Required sample size is outside the finite numeric range for the given inputs.")
        return int(math.ceil(unrounded_sample_size))
