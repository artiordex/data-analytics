# =============================================================================
# 파일명: experiment_diagnostics.py
# 경로: src/data_analytics/experiment_diagnostics.py
# 목적: 실험 배정 품질을 진단하고 CUPED로 실험 효과 추정의 분산을 줄임
# 작성자: AI전략팀
# 작성일: 2026-10-01
# 수정일: 2026-11-28
# =============================================================================

"""A/B 실험 배정 진단과 사전 기간 지표를 이용한 CUPED 보정"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ldexp, sqrt
from numbers import Integral
from statistics import mean
from typing import Mapping, Sequence

import numpy as np
from scipy import stats


DEFAULT_CUPED_ALPHA = 0.05
DEFAULT_SRM_ALPHA = 0.001


@dataclass(frozen=True)
class SampleRatioMismatchResult:
    """할당 비율과 관측 비율의 카이제곱 적합도 검정 결과"""

    arm_names: tuple[str, ...]
    observed_counts: dict[str, int]
    expected_counts: dict[str, float]
    chi2_statistic: float
    degrees_of_freedom: int
    p_value: float
    alpha: float
    mismatch_detected: bool
    minimum_expected_count: float


@dataclass(frozen=True)
class CUPEDResult:
    """CUPED 보정 효과, Welch 신뢰구간 및 분산 감소율"""

    control_size: int
    treatment_size: int
    dropped_rows: int
    theta: float
    raw_effect: float
    adjusted_effect: float
    test_statistic: float
    standard_error: float
    degrees_of_freedom: float
    p_value: float
    ci_lower: float
    ci_upper: float
    variance_reduction_pct: float
    alpha: float


class ExperimentDiagnosticsEngine:
    """무작위 배정 비율과 CUPED 보정 실험 결과를 진단함"""

    @staticmethod
    def test_sample_ratio_mismatch(
        observed_counts: Mapping[str, int],
        expected_allocation: Mapping[str, float] | None = None,
        alpha: float = DEFAULT_SRM_ALPHA,
    ) -> SampleRatioMismatchResult:
        """관측 표본 수가 계획한 배정 비율과 다른지 카이제곱 검정함

        `expected_allocation` 값은 비율 또는 비율에 비례하는 가중치로 받음
        SRM 진단은 실험 노출 단위(예: 사용자)별 집계 수에 적용해야 함
        관측 합계와 기대 건수는 유한한 양수여야 하며 검정 결과는 유한해야 함
        검정은 부동소수점으로 계산하고 결과의 관측 건수에는 입력 정수값을 보존함
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if len(observed_counts) < 2:
            raise ValueError("At least two experiment arms are required.")

        arm_names = tuple(observed_counts.keys())
        original_counts = [observed_counts[arm] for arm in arm_names]
        try:
            observed = np.asarray(original_counts, dtype=float)
        except OverflowError as exc:
            raise ValueError("Observed counts are outside the finite calculation range.") from exc
        if not np.all(np.isfinite(observed)) or np.any(observed < 0) or np.any(observed != np.floor(observed)):
            raise ValueError("Observed counts must be finite non-negative integers.")
        with np.errstate(over="ignore"):
            total = float(observed.sum())
        if not np.isfinite(total):
            raise ValueError("Observed counts must have a finite total.")
        if total <= 0:
            raise ValueError("Observed counts must have a positive total.")

        if expected_allocation is None:
            weights = np.ones(len(arm_names), dtype=float)
        else:
            if set(expected_allocation) != set(arm_names):
                raise ValueError("Expected allocation must contain exactly the observed arm names.")
            weights = np.asarray([expected_allocation[name] for name in arm_names], dtype=float)
            if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
                raise ValueError("Expected allocation weights must be finite and strictly positive.")

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled_weights = weights / weights.max()
            allocation = scaled_weights / scaled_weights.sum()
            expected = total * allocation
            if not np.all(np.isfinite(expected)) or np.any(expected <= 0):
                raise ValueError("Expected counts must be finite and strictly positive.")
            statistic, p_value = stats.chisquare(f_obs=observed, f_exp=expected)
        if not np.isfinite(p_value):
            raise ValueError("The sample ratio test could not produce a finite p-value.")
        if not np.isfinite(statistic):
            raise ValueError("The sample ratio test could not produce a finite chi-square statistic.")

        expected_counts = {name: float(count) for name, count in zip(arm_names, expected, strict=True)}
        observed_counts_clean = {
            name: int(original if isinstance(original, Integral) else converted)
            for name, original, converted in zip(arm_names, original_counts, observed, strict=True)
        }
        return SampleRatioMismatchResult(
            arm_names=arm_names,
            observed_counts=observed_counts_clean,
            expected_counts=expected_counts,
            chi2_statistic=float(statistic),
            degrees_of_freedom=len(arm_names) - 1,
            p_value=float(p_value),
            alpha=alpha,
            mismatch_detected=bool(p_value < alpha),
            minimum_expected_count=float(expected.min()),
        )

    @staticmethod
    def cuped_adjustment(
        outcomes: Sequence[float] | np.ndarray,
        pre_period_metric: Sequence[float] | np.ndarray,
        treatment: Sequence[int | bool] | np.ndarray,
        alpha: float = DEFAULT_CUPED_ALPHA,
    ) -> CUPEDResult:
        """사전 기간 공변량으로 CUPED 조정 효과와 신뢰구간을 계산함

        입력은 무작위 배정 단위당 한 행이어야 하며, `treatment`는 대조군 0,
        처치군 1로 표시함
        outcome 또는 사전 지표가 결측인 행은 함께 제외함
        공통 기울기 theta는 처치군별 공분산을 합산해 구해 처치 효과가 기울기에
        섞이는 것을 줄임
        효과, 표준오차, 신뢰구간, p값 또는 분산 감소율이 계산 범위를 벗어나면 `ValueError`를 발생시킴
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1.")

        y = np.asarray(outcomes, dtype=float)
        x = np.asarray(pre_period_metric, dtype=float)
        group = np.asarray(treatment, dtype=float)
        if y.ndim != 1 or x.ndim != 1 or group.ndim != 1:
            raise ValueError("outcomes, pre_period_metric, and treatment must be one-dimensional.")
        if not (len(y) == len(x) == len(group)):
            raise ValueError("All CUPED inputs must have the same number of rows.")
        if not np.all(np.isfinite(group)) or not np.all(np.isin(group, [0.0, 1.0])):
            raise ValueError("treatment must contain only 0 (control) and 1 (treatment).")

        valid = np.isfinite(y) & np.isfinite(x)
        dropped_rows = int(len(y) - valid.sum())
        y = y[valid]
        x = x[valid]
        group = group[valid]

        control_mask = group == 0.0
        treatment_mask = group == 1.0
        n_control = int(control_mask.sum())
        n_treatment = int(treatment_mask.sum())
        if n_control < 2 or n_treatment < 2:
            raise ValueError("CUPED requires at least two valid rows in each experiment arm.")

        pre_period_residuals, _, _ = _within_arm_residuals_and_means(x, control_mask, treatment_mask)
        raw_residuals, raw_control_mean, raw_treatment_mean = _within_arm_residuals_and_means(
            y, control_mask, treatment_mask
        )
        theta = _cuped_slope(pre_period_residuals, raw_residuals)
        adjusted = _cuped_adjusted_outcomes(y, x, theta)

        adjusted_residuals, adjusted_control_mean, adjusted_treatment_mean = _within_arm_residuals_and_means(
            adjusted, control_mask, treatment_mask
        )
        raw_effect = raw_treatment_mean - raw_control_mean
        adjusted_effect = adjusted_treatment_mean - adjusted_control_mean
        standard_error, degrees_of_freedom = _welch_standard_error_and_df(
            adjusted_residuals, control_mask, treatment_mask
        )

        if standard_error == 0.0:
            test_statistic = 0.0 if adjusted_effect == 0.0 else float(np.copysign(np.inf, adjusted_effect))
            p_value = 1.0 if adjusted_effect == 0.0 else 0.0
            margin = 0.0
        else:
            test_statistic = adjusted_effect / standard_error
            p_value = float(2.0 * stats.t.sf(abs(test_statistic), df=degrees_of_freedom))
            # 작은 유의수준에서도 상측 꼬리 확률을 직접 사용함
            margin = float(stats.t.isf(alpha / 2.0, df=degrees_of_freedom) * standard_error)

        variance_reduction = _within_arm_variance_reduction_pct(raw_residuals, adjusted_residuals)
        ci_lower = adjusted_effect - margin
        ci_upper = adjusted_effect + margin
        reported_values = (raw_effect, adjusted_effect, ci_lower, ci_upper, p_value, variance_reduction)
        if not np.all(np.isfinite(reported_values)):
            raise ValueError("The CUPED analysis could not produce finite results.")

        return CUPEDResult(
            control_size=n_control,
            treatment_size=n_treatment,
            dropped_rows=dropped_rows,
            theta=float(theta),
            raw_effect=raw_effect,
            adjusted_effect=adjusted_effect,
            test_statistic=float(test_statistic),
            standard_error=standard_error,
            degrees_of_freedom=degrees_of_freedom,
            p_value=float(p_value),
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            variance_reduction_pct=float(variance_reduction),
            alpha=alpha,
        )


def _cuped_mean(values: np.ndarray) -> float:
    """유한한 값의 합이 부동소수점 범위를 넘으면 분수 연산으로 평균을 계산함"""
    with np.errstate(over="ignore", invalid="ignore"):
        mean_value = float(values.mean())
    if np.isfinite(mean_value):
        return mean_value
    if not np.all(np.isfinite(values)):
        raise ValueError("CUPED requires finite values when calculating means.")
    return mean(map(float, values))


def _cuped_adjusted_outcomes(outcomes: np.ndarray, pre_period_metric: np.ndarray, theta: float) -> np.ndarray:
    """사전 지표를 중심화해 결과값을 CUPED로 보정함"""
    if theta == 0.0:
        return outcomes

    pre_period_mean = _cuped_mean(pre_period_metric)
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted = outcomes - theta * (pre_period_metric - pre_period_mean)
    overflowed_rows = np.flatnonzero(~np.isfinite(adjusted))
    if overflowed_rows.size == 0:
        return adjusted

    # 중간 뺄셈이나 곱셈이 넘친 행은 보정 결과까지 분수로 계산한 뒤 변환함
    mean_fraction = Fraction(pre_period_mean)
    theta_fraction = Fraction(theta)
    try:
        for row in overflowed_rows:
            centered = Fraction(float(pre_period_metric[row])) - mean_fraction
            adjusted[row] = float(Fraction(float(outcomes[row])) - theta_fraction * centered)
    except OverflowError as exc:
        raise ValueError("A CUPED adjusted outcome is outside the finite calculation range.") from exc
    return adjusted


@dataclass(frozen=True)
class _WithinArmResiduals:
    """그룹별 잔차를 입력 순서대로 가수와 이진 지수로 저장함"""

    fractions: np.ndarray
    exponents: np.ndarray

    @property
    def largest_exponent(self) -> int | None:
        """0이 아닌 잔차의 가장 큰 지수를 반환함"""
        nonzero = self.fractions != 0.0
        return int(self.exponents[nonzero].max()) if np.any(nonzero) else None

    def scaled_to(self, exponent: int) -> np.ndarray:
        """잔차를 지정한 이진 지수의 배율로 나눈 값을 반환함"""
        with np.errstate(under="ignore"):
            return np.ldexp(self.fractions, self.exponents - exponent)


def _within_arm_residuals_and_means(
    values: np.ndarray,
    control_mask: np.ndarray,
    treatment_mask: np.ndarray,
) -> tuple[_WithinArmResiduals, float, float]:
    """입력 순서대로 그룹별 잔차를 구하고 대조군과 처치군의 평균을 함께 반환함"""
    control = values[control_mask]
    treatment = values[treatment_mask]
    control_mean = _cuped_mean(control)
    treatment_mean = _cuped_mean(treatment)
    residuals = np.empty_like(values)
    with np.errstate(over="ignore"):
        residuals[control_mask] = control - control_mean
        residuals[treatment_mask] = treatment - treatment_mean
    overflowed = np.isinf(residuals)
    if np.any(overflowed):
        # 오버플로한 잔차만 절반 단위로 계산해 작은 잔차의 정밀도를 보존함
        control_overflowed = overflowed & control_mask
        treatment_overflowed = overflowed & treatment_mask
        residuals[control_overflowed] = values[control_overflowed] * 0.5 - control_mean * 0.5
        residuals[treatment_overflowed] = values[treatment_overflowed] * 0.5 - treatment_mean * 0.5
    fractions, exponents = np.frexp(residuals)
    exponents[overflowed] += 1
    return _WithinArmResiduals(fractions, exponents), control_mean, treatment_mean


def _cuped_slope(pre_period_residuals: _WithinArmResiduals, outcome_residuals: _WithinArmResiduals) -> float:
    """정규화한 그룹 내 잔차로 CUPED 기울기를 구함"""
    pre_period_exponent = pre_period_residuals.largest_exponent
    if pre_period_exponent is None:
        return 0.0
    covariance_terms = pre_period_residuals.fractions * outcome_residuals.fractions
    nonzero_terms = covariance_terms != 0.0
    if not np.any(nonzero_terms):
        return 0.0

    # 잔차의 지수를 따로 처리해 두 지표의 규모가 크게 달라도 곱을 합산할 수 있게 함
    term_exponents = pre_period_residuals.exponents[nonzero_terms] + outcome_residuals.exponents[nonzero_terms]
    covariance_scale_exponent = int(term_exponents.max())
    with np.errstate(under="ignore"):
        scaled_terms = np.ldexp(covariance_terms[nonzero_terms], term_exponents - covariance_scale_exponent)
    scaled_covariance = float(np.sum(scaled_terms))
    cancellation_threshold = sqrt(np.finfo(float).eps) * float(np.sum(np.abs(scaled_terms)))
    try:
        # 상쇄가 크면 잔차 가수와 지수로 곱을 만들어 정수로 합산함
        if abs(scaled_covariance) <= cancellation_threshold:
            exact_covariance, exact_variance = _exact_cuped_sums(pre_period_residuals, outcome_residuals)
            if exact_covariance == 0:
                return 0.0
            theta = exact_covariance / exact_variance
        else:
            scaled_pre_period = pre_period_residuals.scaled_to(pre_period_exponent)
            scaled_variance = float(np.dot(scaled_pre_period, scaled_pre_period))
            theta = ldexp(scaled_covariance / scaled_variance, covariance_scale_exponent - 2 * pre_period_exponent)
    except OverflowError as exc:
        raise ValueError("The CUPED slope is outside the finite calculation range.") from exc
    if theta == 0.0:
        raise ValueError("The CUPED slope is outside the finite calculation range.")
    return theta


def _exact_cuped_sums(
    pre_period_residuals: _WithinArmResiduals,
    outcome_residuals: _WithinArmResiduals,
) -> tuple[int, int]:
    """같은 이진 배율의 정수로 잔차 곱의 합과 사전 지표 잔차 제곱합을 반환함"""
    significand_bits = np.finfo(float).nmant + 1
    pre_period_significands = np.ldexp(pre_period_residuals.fractions, significand_bits).astype(np.int64)
    outcome_significands = np.ldexp(outcome_residuals.fractions, significand_bits).astype(np.int64)
    minimum_product_exponent = 2 * min(
        int(pre_period_residuals.exponents.min()), int(outcome_residuals.exponents.min())
    )

    covariance = 0
    variance = 0
    for pre_significand, outcome_significand, pre_exponent, outcome_exponent in zip(
        pre_period_significands,
        outcome_significands,
        pre_period_residuals.exponents,
        outcome_residuals.exponents,
        strict=True,
    ):
        pre_value = int(pre_significand)
        product_shift = int(pre_exponent) + int(outcome_exponent) - minimum_product_exponent
        square_shift = 2 * int(pre_exponent) - minimum_product_exponent
        covariance += (pre_value * int(outcome_significand)) << product_shift
        variance += (pre_value * pre_value) << square_shift
    return covariance, variance


def _welch_standard_error_and_df(
    residuals: _WithinArmResiduals,
    control_mask: np.ndarray,
    treatment_mask: np.ndarray,
) -> tuple[float, float]:
    """그룹 내 잔차에서 평균 차이의 표준오차와 Welch 자유도를 구함"""
    n_control = int(control_mask.sum())
    n_treatment = int(treatment_mask.sum())
    residual_exponent = residuals.largest_exponent
    if residual_exponent is None:
        return 0.0, float(n_control + n_treatment - 2)

    # 분산을 구하기 전에 잔차의 규모를 맞추며 공통 배율은 자유도 계산에서 소거됨
    scaled_residuals = residuals.scaled_to(residual_exponent)
    scaled_control = scaled_residuals[control_mask]
    scaled_treatment = scaled_residuals[treatment_mask]
    control_component = float(np.dot(scaled_control, scaled_control)) / (n_control * (n_control - 1))
    treatment_component = float(np.dot(scaled_treatment, scaled_treatment)) / (n_treatment * (n_treatment - 1))
    component_sum = control_component + treatment_component
    with np.errstate(over="ignore", under="ignore"):
        standard_error = float(np.ldexp(sqrt(component_sum), residual_exponent))
    if standard_error == 0.0 or not np.isfinite(standard_error):
        raise ValueError("The CUPED standard error is outside the finite calculation range.")

    denominator = control_component**2 / (n_control - 1) + treatment_component**2 / (n_treatment - 1)
    degrees_of_freedom = component_sum**2 / denominator
    return standard_error, degrees_of_freedom


def _within_arm_variance_reduction_pct(
    raw_residuals: _WithinArmResiduals,
    adjusted_residuals: _WithinArmResiduals,
) -> float:
    """보정 전후 그룹 내 합동 분산으로 감소율을 계산함"""
    raw_exponent = raw_residuals.largest_exponent
    if raw_exponent is None:
        return 0.0

    adjusted_exponent = adjusted_residuals.largest_exponent
    if adjusted_exponent is None:
        return 100.0

    # 공통 배율의 제곱과 합동 자유도는 보정 전후 분산의 비율에서 소거됨
    scale_exponent = max(raw_exponent, adjusted_exponent)
    scaled_raw = raw_residuals.scaled_to(scale_exponent)
    raw_sum_squares = float(np.dot(scaled_raw, scaled_raw))
    if raw_sum_squares == 0.0:
        raise ValueError("The CUPED variance ratio is outside the finite calculation range.")
    scaled_adjusted = adjusted_residuals.scaled_to(scale_exponent)
    adjusted_sum_squares = float(np.dot(scaled_adjusted, scaled_adjusted))
    return 100.0 * (1.0 - adjusted_sum_squares / raw_sum_squares)
