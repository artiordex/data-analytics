# =============================================================================
# 파일명: doubly_robust.py
# 경로: src/data_analytics/doubly_robust.py
# 목적: AIPW 기반 이중 강건 인과추론 및 선택 편향을 보정함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""이중 강건 인과 추정 및 역확률 가중(AIPW/IPTW) 엔진

증강 역확률 가중(AIPW), 처치 역확률 가중(IPTW), 회귀 보정(G-계산)을 구현함

인과 해석은 처치 일관성, 단위 간 간섭 없음, 공변량 조건부 교환 가능성, 처치와 대조의 양의 확률을 가정함
식별 가정과 정규성 조건 아래 결과 회귀 또는 가중에 사용하는 성향점수가 참값으로 수렴하면 AIPW 추정량은 일치성을 가질 수 있음
성향점수의 수렴 조건은 클리핑을 적용한 뒤의 가중용 성향점수에 해당함
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

from data_analytics._formatting import format_signed_won
from data_analytics._numeric_validation import (
    coerce_finite_real_array,
    contains_complex_values,
    is_finite_nonnegative_real_scalar,
    kish_effective_sample_size,
    mean_of_finite_values,
    population_std_at_exponent,
    scaled_population_std,
)
from data_analytics._propensity_support import (
    PropensityCommonSupport as PropensityCommonSupport,
    build_common_support_comparison_frame,
    build_common_support_coverage_frame,
    build_propensity_distribution_comparison_frame,
    measure_propensity_common_support,
    summarize_propensity_distribution,
)

logger = logging.getLogger("data_analytics.doubly_robust")

DEFAULT_PROPENSITY_CLIP_BOUNDS = (0.02, 0.98)
WELCH_MIN_GROUP_SIZE = 2
_SIGNIFICANCE_LEVEL = 0.05
_IPTW_COVARIATE_BALANCE_ATTR = "iptw_covariate_balance"

_IPTWBalanceRow = tuple[str, float | None, float | None]


def _read_single_column(data: pd.DataFrame, column: str, *, column_label: str) -> pd.Series:
    """입력 이름에 해당하는 단일 열을 반환함"""
    values = data[column]
    if not isinstance(values, pd.Series):
        raise ValueError(f"{column_label} must identify a single column.")
    return values


def _read_binary_treatment(data: pd.DataFrame, column: str) -> np.ndarray:
    """정수 문자열을 해석하고 이진 처치값을 정수 배열로 반환함"""
    values = _read_single_column(data, column, column_label=f"treatment_col {column!r}")
    error_message = f"treatment_col {column!r} must contain only binary values 0 and 1."
    if not pd.api.types.is_numeric_dtype(values.dtype):
        try:
            values = pd.Series(
                (int(value) if isinstance(value, (str, bytes)) else value for value in values),
                dtype=object,
            )
        except ValueError as exc:
            raise ValueError(error_message) from exc
    if contains_complex_values(values) or not values.isin([0, 1]).all():
        raise ValueError(error_message)
    return values.to_numpy(dtype=int)


def _read_clip_bounds(clip_bounds: tuple[float, float]) -> tuple[float, float]:
    """성향점수 클리핑 경계의 개수, 자료형, 범위와 순서를 확인함"""
    error_message = "clip_bounds must contain two finite real bounds with 0 <= lower <= upper <= 1."
    try:
        if len(clip_bounds) != 2:
            raise ValueError(error_message)
        lower, upper = clip_bounds[0], clip_bounds[1]
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError(error_message) from exc

    for bound in (lower, upper):
        if not isinstance(bound, (Real, np.bool_)) or isinstance(bound, np.timedelta64):
            raise ValueError(error_message)
    if not 0.0 <= lower <= upper <= 1.0:
        raise ValueError(error_message)
    if upper == 0.0 or lower == 1.0:
        raise ValueError("clip_bounds must allow propensity scores strictly between 0 and 1.")
    return lower, upper


def _welch_p_value(treated: np.ndarray, control: np.ndarray) -> float:
    """극단 범위의 결과값에 공통 이진 배율을 적용해 양측 Welch p값을 구함"""
    if min(treated.size, control.size) < WELCH_MIN_GROUP_SIZE:
        return float("nan")

    largest_outcome = max(np.abs(treated).max(), np.abs(control).max())
    _, exponent = np.frexp(largest_outcome)
    limits = np.finfo(treated.dtype)
    # Welch 자유도는 분산 항을 다시 제곱하므로 결과값의 지수에 여유를 둠
    if not limits.minexp // 8 <= exponent <= limits.maxexp // 8:
        with np.errstate(under="ignore"):
            treated = np.ldexp(treated, -exponent)
            control = np.ldexp(control, -exponent)

    result = stats.ttest_ind(treated, control, equal_var=False)
    return float(np.asarray(result.pvalue).item())


def _standard_error_of_mean(values: np.ndarray) -> float:
    """관측값 배열의 표준편차를 표본 수의 제곱근으로 나눔"""
    sqrt_sample_size = np.sqrt(values.size)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        variance = np.var(values)
        standard_error = float(np.sqrt(variance) / sqrt_sample_size)
    if np.isfinite(standard_error) and standard_error > 0.0 and variance >= np.finfo(type(variance)).tiny:
        return standard_error
    if not np.isfinite(values).all():
        return standard_error
    if (values == values[0]).all():
        return 0.0

    # 직접 계산한 분산이 정규수 범위를 벗어나면 이진 배율로 다시 계산함
    with np.errstate(over="ignore", under="ignore"):
        scaled_std, exponent = scaled_population_std(values)
        scaled_standard_error = scaled_std / sqrt_sample_size
        standard_error = float(np.ldexp(scaled_standard_error, exponent))
    if standard_error == 0.0:
        raise ValueError("The standard error of nonconstant observations is below the floating-point range.")
    return standard_error


def _normal_95_ci_bounds(
    estimate: float, standard_error: float, critical_value: float, *, estimator: str
) -> tuple[float, float]:
    """표준정규 95% 신뢰구간의 유한한 경계를 반올림 없이 반환함"""
    margin = critical_value * standard_error
    lower = estimate - margin
    upper = estimate + margin
    if not (np.isfinite(lower) and np.isfinite(upper)):
        raise ValueError(f"{estimator} 95% confidence interval bounds must be finite.")
    return lower, upper


def _standardize_balance_difference(mean_difference: float, reference_std: float) -> float | None:
    """가중 전 표준편차로 평균 차이를 나누고 유한한 값만 반환함"""
    if reference_std == 0.0:
        return 0.0 if mean_difference == 0.0 else None
    smd = mean_difference / reference_std
    return smd if np.isfinite(smd) else None


def _summarize_iptw_covariate_balance(
    covariates: Sequence[str],
    values: np.ndarray,
    *,
    treated_mask: np.ndarray,
    control_mask: np.ndarray,
    iptw_weights_1: np.ndarray,
    iptw_weights_0: np.ndarray,
) -> list[_IPTWBalanceRow]:
    """두 집단의 가중 전 모분산 평균으로 가중 전후 평균 차이를 표준화함"""
    treated_weights = iptw_weights_1[treated_mask]
    control_weights = iptw_weights_0[control_mask]
    rows: list[_IPTWBalanceRow] = []
    with np.errstate(under="ignore"):
        for covariate, column in zip(covariates, values.T, strict=True):
            treated = column[treated_mask]
            control = column[control_mask]
            lower, upper = column.min(), column.max()
            _, exponent = np.frexp(max(abs(lower), abs(upper)))
            treated_std = population_std_at_exponent(treated, exponent)
            control_std = population_std_at_exponent(control, exponent)
            reference_std = float(np.hypot(treated_std, control_std) / np.sqrt(2.0))

            # 두 집단에 공통 이진 배율과 중심을 적용해 큰 공통 기준값의 영향을 줄임
            center = np.ldexp(np.clip(0.0, lower, upper), -exponent)
            treated = np.ldexp(treated, -exponent) - center
            control = np.ldexp(control, -exponent) - center
            unweighted_difference = float(treated.mean() - control.mean())
            weighted_difference = float(
                np.average(treated, weights=treated_weights) - np.average(control, weights=control_weights)
            )
            rows.append(
                (
                    covariate,
                    _standardize_balance_difference(unweighted_difference, reference_std),
                    _standardize_balance_difference(weighted_difference, reference_std),
                )
            )
    return rows


def _clipped_propensity_overlap_frame(
    treated_scores: np.ndarray,
    control_scores: np.ndarray,
    *,
    clip_bounds: tuple[float, float],
    include_support_interval: bool,
) -> pd.DataFrame:
    """클리핑 후 집단별 성향점수의 분포와 적용 경계, 요청된 공통 구간을 표에 기록함"""
    frame = pd.DataFrame(summarize_propensity_distribution(treated_scores, control_scores))
    frame.attrs["applied_clip_bounds"] = clip_bounds
    if include_support_interval:
        frame.attrs["clipped_common_support"] = measure_propensity_common_support(treated_scores, control_scores)
    return frame


def _record_raw_propensity_diagnostics(
    frame: pd.DataFrame,
    treated_scores: np.ndarray,
    control_scores: np.ndarray,
    *,
    include_distribution: bool,
    include_support_interval: bool,
) -> None:
    """표의 속성에 요청된 클리핑 전 분포와 공통 구간을 각각 기록함"""
    if include_distribution:
        frame.attrs["raw_propensity_overlap"] = summarize_propensity_distribution(treated_scores, control_scores)
    if include_support_interval:
        frame.attrs["raw_common_support"] = measure_propensity_common_support(treated_scores, control_scores)


def _count_propensity_clips(
    raw_scores: np.ndarray,
    treated_mask: np.ndarray,
    control_mask: np.ndarray,
    *,
    clip_bounds: tuple[float, float],
) -> dict[str, tuple[int, int]]:
    """클리핑 전 점수로 처치군과 대조군의 하한 미만·상한 초과 관측 수를 집계함"""
    lower, upper = clip_bounds
    below_lower = raw_scores < lower
    above_upper = raw_scores > upper
    groups = (("treated", treated_mask), ("control", control_mask))
    return {
        group: (int(np.count_nonzero(mask & below_lower)), int(np.count_nonzero(mask & above_upper)))
        for group, mask in groups
    }


def _propensity_clip_counts_frame(
    counts: dict[str, tuple[int, int]], bounds: tuple[float, float] | None
) -> pd.DataFrame:
    """클리핑 경계와 관측 수를 처치군, 대조군 순서로 표에 담음 경계 기록이 없으면 해당 열을 비움"""
    lower, upper = bounds if bounds is not None else (None, None)
    return pd.DataFrame(
        [(group, lower, upper, *counts[group]) for group in ("treated", "control")],
        columns=["group", "lower_bound", "upper_bound", "below_lower_count", "above_upper_count"],
    )


def _iptw_balance_frame(rows: Sequence[_IPTWBalanceRow]) -> pd.DataFrame:
    """공변량 이름과 반올림 전 SMD를 입력 행 순서대로 표로 반환함"""
    features, before_weighting, after_weighting = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            "feature": pd.Series(features, dtype=object),
            "smd_before_weighting": pd.Series(before_weighting, dtype=float),
            "smd_after_weighting": pd.Series(after_weighting, dtype=float),
        }
    )


@dataclass
class EstimatorComparison:
    """단순 평균, 회귀 보정, 역확률 가중, 이중 강건 추정치 비교를 저장함

    `naive_p_value`는 단순 평균 차이의 양측 Welch p값임 어느 한 집단의 관측값이 두 개 미만이면 NaN임
    Welch 계산에서 얻은 NaN도 보존함
    `iptw_estimate`는 처치군과 대조군의 가중평균 차이임 각 평균은 해당 집단의 가중치 합으로 정규화함
    `iptw_ci_95`는 적합된 성향점수를 고정하고 정규화 가중평균의 영향 함수로 계산한 근사 신뢰구간임
    `DoublyRobustEngine.fit`은 세 신뢰구간에 같은 양측 95% 표준정규 임계값과 각 추정량의 표준오차를 사용함
    AIPW 표준오차가 0이면 신뢰구간의 양 끝은 효과 추정치임
    이때 효과 추정치가 0이면 양측 p값은 1이며 그 외에는 0임
    `confounding_bias_gap`는 반올림 전 단순 평균 차이에서 AIPW 추정치를 뺀 뒤 소수점 둘째 자리로 반올림한 값임
    """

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
    confounding_bias_gap: float

    def to_frame(self, *, amount_unit: str | None = None) -> pd.DataFrame:
        """단순 차이, 회귀 보정, 정규화 IPTW, AIPW 순서의 추정량 비교표를 반환함

        열은 `estimator`, `estimate`, `ci_95_lower`, `ci_95_upper`, `p_value`, `amount_unit` 순서임
        추정치와 신뢰구간은 결과값의 단위를 유지하며 `amount_unit`은 해당 단위를 적는 선택적 이름임
        신뢰구간 또는 p값을 구하지 않은 경우 해당 셀은 결측값임
        """
        naive_p_value = self.naive_p_value if np.isfinite(self.naive_p_value) else None
        estimates = (
            ("naive_difference", self.naive_difference, None, naive_p_value),
            ("regression_adjustment", self.regression_adjustment_estimate, self.regression_ci_95, None),
            ("normalized_iptw", self.iptw_estimate, self.iptw_ci_95, None),
            ("aipw", self.aipw_doubly_robust_estimate, self.aipw_ci_95, self.aipw_p_value),
        )
        return pd.DataFrame(
            [
                (estimator, estimate, *(ci_95 or (None, None)), p_value, amount_unit)
                for estimator, estimate, ci_95, p_value in estimates
            ],
            columns=["estimator", "estimate", "ci_95_lower", "ci_95_upper", "p_value", "amount_unit"],
        )


class WelchTestUnavailable(NamedTuple):
    """단순 평균 차이의 Welch 검정에서 유한한 p값을 얻지 못한 이유를 담음

    `insufficient_group_size`이면 `undersized_groups`에 부족한 집단의 이름과 관측 수를 담음
    두 집단이 모두 부족하면 `treated`, `control` 순서이며 `nonfinite_p_value`이면 빈 튜플임
    """

    reason: Literal["insufficient_group_size", "nonfinite_p_value"]
    undersized_groups: tuple[tuple[str, int], ...]


class IPTWBalanceCounts(NamedTuple):
    """가중 후 SMD 절댓값의 기준 이하·초과와 계산 불가 공변량 건수임"""

    within_threshold: int
    above_threshold: int
    unavailable: int


class IPTWBalanceAssessment(NamedTuple):
    """가중 후 공변량별 SMD 판정과 집계임

    `within_threshold_by_covariate`는 균형 표와 같은 행 순서이며 기준 이하, 초과, 계산 불가는 각각 `True`, `False`, `None`임
    `counts`는 같은 판정을 집계한 결과임
    """

    counts: IPTWBalanceCounts
    within_threshold_by_covariate: tuple[bool | None, ...]


@dataclass(frozen=True)
class IPTWBalanceReport:
    """한 상한에서 계산한 IPTW 공변량 균형 판정과 원본 행을 담음

    `max_abs_smd`는 판정에 사용한 상한이며 `assessment`에는 각 행의 판정과 집계가 있음
    표는 요청할 때마다 평가 당시의 공변량 순서와 반복을 반영해 구성함
    """

    max_abs_smd: int | float | np.integer | np.floating
    assessment: IPTWBalanceAssessment
    _rows: tuple[_IPTWBalanceRow, ...] = field(repr=False)

    @property
    def balance_df(self) -> pd.DataFrame:
        """공변량 이름과 반올림 전 가중 전후 SMD를 반환함"""
        return _iptw_balance_frame(self._rows)

    @property
    def assessment_df(self) -> pd.DataFrame:
        """균형 표에 적용 상한과 각 행의 판정을 더한 CSV 형식의 데이터프레임을 반환함

        `balance_status`는 `within_threshold`, `above_threshold`, `unavailable` 중 하나임
        계산 불가 SMD 값은 NaN임
        """
        status_codes = {True: "within_threshold", False: "above_threshold", None: "unavailable"}
        return self.balance_df.assign(
            max_abs_smd=self.max_abs_smd,
            balance_status=[status_codes[decision] for decision in self.assessment.within_threshold_by_covariate],
        )


class AIPWSignificance(NamedTuple):
    """AIPW 유의성 판정에 사용할 수치를 담음

    `p_value`는 양측 p값이며 `ci_95`는 결과 변수 단위의 95% 신뢰구간 양 끝임
    `significance_level`은 p값에 적용한 유의수준임
    `DoublyRobustEngine.fit`의 결과에는 반올림 전 값이 담김
    """

    p_value: float
    ci_95: tuple[float, float]
    significance_level: float

    @property
    def p_value_below_significance_level(self) -> bool:
        """저장한 양측 p값이 유의수준 미만이면 참을 반환함"""
        return self.p_value < self.significance_level

    @property
    def confidence_interval_excludes_zero(self) -> bool:
        """저장한 95% 신뢰구간에 0이 포함되지 않으면 참을 반환함"""
        lower, upper = self.ci_95
        return lower > 0.0 or upper < 0.0

    @property
    def is_statistically_significant(self) -> bool:
        """p값이 유의수준 미만이고 신뢰구간이 0을 제외할 때 참을 반환함"""
        return self.p_value_below_significance_level and self.confidence_interval_excludes_zero

    def to_frame(self, *, amount_unit: str | None = None, include_conditions: bool = False) -> pd.DataFrame:
        """AIPW 유의성 판정에 쓰인 값과 판정을 한 행으로 반환함

        기본 열은 `p_value`, `ci_95_lower`, `ci_95_upper`, `significance_level`,
        `is_statistically_significant`, `amount_unit` 순서임
        `include_conditions=True`이면 `p_value_below_significance_level`과
        `confidence_interval_excludes_zero`를 두 불리언 열로 뒤에 추가함
        신뢰구간은 결과 변수의 원래 단위이며 `amount_unit`은 해당 단위를 적는 선택적 이름임
        양측 p값과 구간 경계는 저장한 정밀도로 반환함
        """
        lower, upper = self.ci_95
        row = {
            "p_value": self.p_value,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "significance_level": self.significance_level,
            "is_statistically_significant": self.is_statistically_significant,
            "amount_unit": amount_unit,
        }
        if include_conditions:
            row["p_value_below_significance_level"] = self.p_value_below_significance_level
            row["confidence_interval_excludes_zero"] = self.confidence_interval_excludes_zero
        return pd.DataFrame([row])


@dataclass
class DoublyRobustResult:
    """AIPW(Augmented IPW) 기반 인과 처치 효과 및 표준오차 추정 결과를 저장함

    `is_statistically_significant`는 반올림 전 AIPW 양측 p값이 0.05 미만이고 95% 신뢰구간이 0을 제외할 때 참임
    `insights`는 같은 판정을 사용함
    `aipw_significance`는 적합 시 판정에 사용한 수치이며 해당 기록이 없으면 `None`임
    """

    total_samples: int
    treated_count: int
    control_count: int
    covariates: list[str]
    comparison: EstimatorComparison
    propensity_overlap_df: pd.DataFrame
    is_statistically_significant: bool
    summary_text: str
    insights: list[str]
    aipw_significance: AIPWSignificance | None = field(default=None, repr=False, compare=False, kw_only=True)

    @property
    def naive_welch_test_unavailable(self) -> WelchTestUnavailable | None:
        """단순 평균 차이의 Welch 검정이 계산 불가한 이유를 반환함 p값이 유한하면 `None`임"""
        if np.isfinite(self.comparison.naive_p_value):
            return None
        group_counts = (("treated", self.treated_count), ("control", self.control_count))
        undersized_groups = tuple((group, count) for group, count in group_counts if count < WELCH_MIN_GROUP_SIZE)
        if undersized_groups:
            return WelchTestUnavailable("insufficient_group_size", undersized_groups)
        return WelchTestUnavailable("nonfinite_p_value", ())

    @property
    def naive_welch_test_df(self) -> pd.DataFrame:
        """단순 평균 차이의 양측 Welch 검정과 집단별 관측 수를 한 행으로 반환함

        열은 `treated_count`, `control_count`, `p_value`, `unavailable_reason` 순서임
        계산 불가 시 `p_value`를 비우고 원인 코드를 담음 유한한 p값은 비교표의 값이며 원인 열을 비움
        """
        unavailable = self.naive_welch_test_unavailable
        row = {
            "treated_count": self.treated_count,
            "control_count": self.control_count,
            "p_value": self.comparison.naive_p_value if unavailable is None else None,
            "unavailable_reason": unavailable.reason if unavailable is not None else None,
        }
        return pd.DataFrame([row])

    @property
    def applied_clip_bounds(self) -> tuple[float, float] | None:
        """성향점수에 적용한 하한과 상한을 반환함 경계 기록이 없는 결과에서는 `None`임"""
        return self.propensity_overlap_df.attrs.get("applied_clip_bounds")

    @property
    def propensity_clip_counts(self) -> dict[str, tuple[int, int]] | None:
        """요청한 경우 `treated`와 `control` 집단의 (하한 미만 관측 수, 상한 초과 관측 수)를 반환함"""
        return self.propensity_overlap_df.attrs.get("propensity_clip_counts")

    @property
    def propensity_clip_counts_df(self) -> pd.DataFrame | None:
        """적용 경계와 집단별 클리핑 관측 수를 표로 반환함

        열은 `group`, `lower_bound`, `upper_bound`, `below_lower_count`, `above_upper_count` 순서임
        행은 `treated`, `control` 순서이며 관측 수나 경계 기록이 없으면 `None`임
        """
        counts = self.propensity_clip_counts
        bounds = self.applied_clip_bounds
        if counts is None or bounds is None:
            return None
        return _propensity_clip_counts_frame(counts, bounds)

    @property
    def propensity_clip_rates_df(self) -> pd.DataFrame | None:
        """클리핑 건수에 집단별 전체 관측 수와 경계 밖 비율을 더한 표를 반환함

        건수 표의 열 뒤에 `observed_count`, `below_lower_rate`, `above_upper_rate`를 추가함
        하한 미만과 상한 초과 비율은 각 건수를 해당 집단의 전체 관측 수로 나눈 0~1 값임
        집단 관측 수가 0이면 두 비율이 결측값임 적용 경계 기록이 없으면 경계 열이 결측값임
        클리핑 건수 기록이 없으면 `None`을 반환함
        """
        counts = self.propensity_clip_counts
        if counts is None:
            return None
        frame = _propensity_clip_counts_frame(counts, self.applied_clip_bounds)
        observed_count = frame["group"].map({"treated": self.treated_count, "control": self.control_count})
        denominators = observed_count.where(observed_count > 0)
        return frame.assign(
            observed_count=observed_count,
            below_lower_rate=frame["below_lower_count"].div(denominators),
            above_upper_rate=frame["above_upper_count"].div(denominators),
        )

    @property
    def raw_propensity_overlap_df(self) -> pd.DataFrame | None:
        """요청한 경우 클리핑 전 성향점수의 집단별 요약을 반환함"""
        summary = self.propensity_overlap_df.attrs.get("raw_propensity_overlap")
        return pd.DataFrame(summary) if summary is not None else None

    @property
    def propensity_overlap_comparison_df(self) -> pd.DataFrame | None:
        """클리핑 전후 성향점수의 집단별 분포를 한 표로 반환함

        열은 `stage`, `Group`, `Count`, `Min_PS`, `Q25_PS`, `Median_PS`, `Q75_PS`, `Max_PS` 순서임
        단계는 `raw`, `clipped` 순서이며 각 단계의 행은 처치군, 대조군 순서임
        두 단계의 기존 요약값을 사용하며 클리핑 전 분포 기록이 없으면 `None`임
        """
        raw_overlap = self.raw_propensity_overlap_df
        if raw_overlap is None:
            return None
        return build_propensity_distribution_comparison_frame(
            raw_overlap, self.propensity_overlap_df, before_stage="raw", after_stage="clipped"
        )

    @property
    def raw_common_support(self) -> PropensityCommonSupport | None:
        """요청한 경우 클리핑 전 성향점수의 공통 구간 진단을 반환함"""
        return self.propensity_overlap_df.attrs.get("raw_common_support")

    @property
    def clipped_common_support(self) -> PropensityCommonSupport | None:
        """요청한 경우 가중치 계산에 쓰는 클리핑 후 성향점수의 공통 구간을 반환함"""
        return self.propensity_overlap_df.attrs.get("clipped_common_support")

    @property
    def common_support_comparison_df(self) -> pd.DataFrame | None:
        """클리핑 전후 성향점수의 공통 구간 진단을 두 행으로 반환함

        열은 `stage`, `lower_bound`, `upper_bound`, `treated_in_interval`, `control_in_interval` 순서임
        행은 `raw`, `clipped` 순서이며 한 단계의 진단 기록이라도 없으면 `None`임
        공통 구간이 없는 단계의 경계는 결측값이며 두 포함 건수는 0임
        """
        return build_common_support_comparison_frame(
            self.raw_common_support, self.clipped_common_support, before_stage="raw", after_stage="clipped"
        )

    @property
    def common_support_coverage_df(self) -> pd.DataFrame | None:
        """클리핑 전후 공통 구간에 포함된 집단별 관측 비율을 반환함

        비교표 뒤에 `treated_observed_count`, `control_observed_count`,
        `treated_in_interval_rate`, `control_in_interval_rate` 순서로 열을 추가함
        비율은 각 단계의 포함 건수를 해당 집단의 전체 관측 수로 나눈 0~1 값임
        관측 수가 0이면 해당 비율은 결측값이며 두 단계의 진단 기록이 모두 있어야 표를 반환함
        """
        comparison = self.common_support_comparison_df
        if comparison is None:
            return None
        return build_common_support_coverage_frame(
            comparison, treated_total=self.treated_count, control_total=self.control_count
        )

    @property
    def iptw_effective_sample_sizes(self) -> dict[str, float] | None:
        """요청한 경우 `treated`와 `control` 집단의 Kish 유효 표본 크기를 반환함"""
        return self.propensity_overlap_df.attrs.get("iptw_effective_sample_sizes")

    @property
    def iptw_effective_sample_sizes_df(self) -> pd.DataFrame | None:
        """정규화 IPTW의 집단별 관측 수와 Kish 유효 표본 크기를 표로 반환함

        열은 `group`, `observed_count`, `effective_sample_size` 순서이며 행은 `treated`, `control` 순서임
        계산 정밀도를 보존하며 유효 표본 크기 기록이 없으면 `None`임
        """
        sizes = self.iptw_effective_sample_sizes
        if sizes is None:
            return None
        return pd.DataFrame(
            [
                ("treated", self.treated_count, sizes["treated"]),
                ("control", self.control_count, sizes["control"]),
            ],
            columns=["group", "observed_count", "effective_sample_size"],
        )

    @property
    def iptw_covariate_balance_df(self) -> pd.DataFrame | None:
        """요청한 경우 공변량 순서대로 반올림 전 가중 전후 SMD를 반환함

        `feature`는 모형에 사용한 공변량 이름이며 중복 요청을 보존함
        `smd_before_weighting`과 `smd_after_weighting`은 처치군에서 대조군을 뺀 평균 차이를 표준화한 값임
        두 SMD에 가중 전 집단별 모분산 평균의 제곱근을 쓰며 가중 후 평균은 정규화 IPTW를 사용함
        기준 표준편차와 평균 차이가 모두 0이면 SMD는 0임 유한한 값으로 표준화할 수 없으면 NaN임
        """
        rows = self.propensity_overlap_df.attrs.get(_IPTW_COVARIATE_BALANCE_ATTR)
        return _iptw_balance_frame(rows) if rows is not None else None

    def iptw_balance_counts(self, max_abs_smd: int | float | np.integer | np.floating) -> IPTWBalanceCounts | None:
        """반올림 전 가중 후 SMD의 절댓값을 지정한 상한과 비교해 집계함

        유한한 비음수 실수 상한을 받으며 불리언 등 유효하지 않은 값에는 `ValueError`를 발생시킴
        상한과 같은 SMD 절댓값은 기준 이하임 중복 요청한 공변량도 각각 집계함
        `include_iptw_balance=True`로 적합한 진단이 없으면 `None`을 반환함
        """
        assessment = self.assess_iptw_balance(max_abs_smd)
        return assessment.counts if assessment is not None else None

    def assess_iptw_balance(
        self, max_abs_smd: int | float | np.integer | np.floating
    ) -> IPTWBalanceAssessment | None:
        """반올림 전 가중 후 SMD의 절댓값을 지정한 상한과 비교해 행별 판정과 집계를 반환함

        유한한 비음수 실수 상한을 받으며 잘못된 값에는 `ValueError`를 발생시킴
        공변량 입력 순서와 반복을 반영하며 균형 진단을 요청하지 않은 적합 결과에서는 `None`을 반환함
        """
        report = self.iptw_balance_report(max_abs_smd)
        return report.assessment if report is not None else None

    def iptw_balance_report(self, max_abs_smd: int | float | np.integer | np.floating) -> IPTWBalanceReport | None:
        """가중 후 SMD 절댓값을 지정한 상한과 비교하고 같은 판정의 표를 제공함

        유한한 비음수 실수 상한을 받으며 잘못된 값에는 `ValueError`를 발생시킴
        `include_iptw_balance=True`로 적합한 결과의 공변량과 반올림 전 SMD를 담으며 진단이 없으면 `None`임
        """
        if not is_finite_nonnegative_real_scalar(max_abs_smd):
            raise ValueError("max_abs_smd must be a finite non-negative real scalar.")
        rows = self.propensity_overlap_df.attrs.get(_IPTW_COVARIATE_BALANCE_ATTR)
        if rows is None:
            return None

        balance_rows = tuple(rows)
        # 좁은 NumPy 자료형으로 비교하면서 SMD가 반올림되는 일을 피함
        threshold = max_abs_smd.item() if isinstance(max_abs_smd, np.generic) else max_abs_smd
        decisions: list[bool | None] = []
        for _, _, weighted_smd in balance_rows:
            if weighted_smd is None or not np.isfinite(weighted_smd):
                decisions.append(None)
            else:
                decisions.append(bool(abs(weighted_smd) <= threshold))
        assessment = IPTWBalanceAssessment(
            counts=IPTWBalanceCounts(
                within_threshold=decisions.count(True),
                above_threshold=decisions.count(False),
                unavailable=decisions.count(None),
            ),
            within_threshold_by_covariate=tuple(decisions),
        )
        return IPTWBalanceReport(max_abs_smd=threshold, assessment=assessment, _rows=balance_rows)


class DoublyRobustEngine:
    """성향점수 가중과 결과 회귀로 평균 처치 효과와 근사 신뢰구간을 추정함"""

    @classmethod
    def generate_confounded_saas_experiment(
        cls,
        n_samples: int = 1500,
        true_ate: float = 15.0,
        seed: int = 42,
    ) -> pd.DataFrame:
        """강한 처치 선택 편향이 포함된 현실적인 관측 SaaS 데이터를 생성함"""
        rng = np.random.default_rng(seed)

        user_ids = [f"USR-{1000 + i}" for i in range(n_samples)]
        prior_spend = rng.exponential(scale=80.0, size=n_samples) + 20.0
        tenure_months = rng.integers(1, 36, size=n_samples)
        weekly_active_days = rng.integers(1, 8, size=n_samples)
        support_tickets = rng.poisson(lam=1.5, size=n_samples)

        # 표준화된 교란 변수
        z_spend = (prior_spend - prior_spend.mean()) / prior_spend.std()
        z_tenure = (tenure_months - tenure_months.mean()) / tenure_months.std()
        z_active = (weekly_active_days - weekly_active_days.mean()) / weekly_active_days.std()
        z_tickets = (support_tickets - support_tickets.mean()) / support_tickets.std()

        # 선택 편향: 지출·이용 기간이 큰 VIP 사용자는 프로모션을 받을 가능성이 높음
        selection_logit = 0.65 * z_spend + 0.40 * z_tenure + 0.30 * z_active - 0.25 * z_tickets - 0.15
        propensity = 1.0 / (1.0 + np.exp(-selection_logit))
        treatment = (rng.uniform(0, 1, size=n_samples) < propensity).astype(int)

        # 결과 생성: 기준값 + 실제 ATE + 교란 효과 + 잡음
        baseline_revenue = (
            50.0 + 0.55 * prior_spend + 1.8 * tenure_months + 4.2 * weekly_active_days - 2.5 * support_tickets
        )
        noise = rng.normal(0, 8.0, size=n_samples)

        # 관측 매출: 처치군에는 처치 효과 반영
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
        clip_bounds: tuple[float, float] = DEFAULT_PROPENSITY_CLIP_BOUNDS,
        *,
        include_clip_counts: bool = False,
        include_raw_overlap: bool = False,
        include_support_interval: bool = False,
        include_iptw_ess: bool = False,
        include_iptw_balance: bool = False,
        include_clipped_support_interval: bool = False,
    ) -> DoublyRobustResult:
        """AIPW 이중 강건 효과, 정규화 IPTW, 회귀 보정 추정치를 계산함

        처치 열은 0·1 수치, 불리언 또는 0·1로 해석되는 정수 문자열을 받음
        두 집단이 모두 있어야 하며 이진값이나 집단 조건을 위반하면 `ValueError`를 발생시킴
        결과는 하나의 열에서 읽으며 유한 실수로 변환할 수 있는 값과 수치 문자열을 받음
        공변량은 하나 이상을 선택하며 결과 열과 같은 유한 실수 변환을 적용함
        공변량 이름마다 원본에서 한 열을 선택하며 요청 순서와 반복을 반영함
        `covariate_cols`에 단일 문자열이나 바이트열을 전달하면 `ValueError`를 발생시킴
        공변량을 생략하면 처치 열과 결과 열, `user_id`를 제외한 열을 사용함
        `clip_bounds`는 0 이상 1 이하인 유한한 하한과 상한을 순서대로 받음
        0 또는 1에 고정되는 경계나 클리핑 후 0 또는 1에 닿는 성향점수에는 `ValueError`를 발생시킴
        적용한 경계는 결과의 `applied_clip_bounds`에서 읽을 수 있음
        `include_clip_counts=True`이면 클리핑 전 점수가 각 경계를 엄격히 벗어난 관측 수를 집단별로 기록함
        건수는 결과의 `propensity_clip_counts`에서 읽고 적용 경계를 함께 담은 표는 `propensity_clip_counts_df`에서 읽음
        `propensity_clip_rates_df`는 같은 건수와 집단별 전체 관측 수로 비율을 구함 옵션을 생략하면 세 속성은 `None`임
        `include_raw_overlap=True`이면 `raw_propensity_overlap_df`에서 클리핑 전 점수의 집단별 분포를 읽음
        `propensity_overlap_comparison_df`는 이 분포와 `propensity_overlap_df`의 클리핑 후 분포를 한 표로 제공함
        옵션을 생략하면 클리핑 전 분포와 비교표는 `None`임
        `include_support_interval=True`이면 `raw_common_support`에 클리핑 전 관측 범위의 교집합과 포함 건수를 기록함
        옵션을 생략하면 `raw_common_support`는 `None`임
        `include_clipped_support_interval=True`이면 가중치에 쓰는 클리핑 후 점수의 공통 구간과 포함 건수를
        `clipped_common_support`에 기록함 옵션을 생략하면 `None`임
        두 공통 구간 진단을 함께 요청하면 `common_support_comparison_df`에서 전후를 비교함
        `common_support_coverage_df`는 같은 표에 집단별 전체 관측 수와 포함 비율을 추가함
        `include_iptw_ess=True`이면 `iptw_effective_sample_sizes`에 정규화 IPTW의 집단별 Kish 유효 표본 크기를 기록함
        집단별 관측 수도 함께 담은 표는 `iptw_effective_sample_sizes_df`에서 읽으며 옵션을 생략하면 두 속성은 `None`임
        `include_iptw_balance=True`이면 `iptw_covariate_balance_df`에 정규화 IPTW 가중 전후의 공변량 SMD를 기록함
        옵션을 생략하면 `iptw_covariate_balance_df`는 `None`임
        `iptw_balance_counts(max_abs_smd)`로 적합 결과의 가중 후 균형을 지정한 상한과 비교할 수 있음
        `assess_iptw_balance(max_abs_smd)`는 같은 상한에 대한 행별 판정도 반환함
        `iptw_balance_report(max_abs_smd)`에서 판정과 CSV 형식의 데이터프레임을 함께 읽을 수 있음
        단순 평균 차이, 집단별 역확률 가중치 합, 회귀 보정의 예측 차이가 유한하지 않으면 `ValueError`를 발생시킴
        AIPW 보정값·평균·표준오차나 세 추정량의 95% 신뢰구간 경계가 유한하지 않아도 `ValueError`를 발생시킴
        서로 다른 관측값의 표준오차를 양의 실수로 표현할 수 없을 때도 `ValueError`를 발생시킴
        `confounding_bias_gap` 계산값이 유한하지 않아도 `ValueError`를 발생시킴
        """
        lower_bound, upper_bound = _read_clip_bounds(clip_bounds)
        data = df.copy()
        n_total = len(data)

        w = _read_binary_treatment(data, treatment_col)
        treated_count = int(np.count_nonzero(w))
        control_count = n_total - treated_count
        if not treated_count or not control_count:
            raise ValueError(f"treatment_col {treatment_col!r} must contain both treatment (1) and control (0).")

        outcome_label = f"outcome_col {outcome_col!r}"
        outcome_values = _read_single_column(data, outcome_col, column_label=outcome_label)
        y = coerce_finite_real_array(outcome_values, parameter_name=outcome_label)

        if covariate_cols is None:
            covariate_cols = [c for c in data.columns if c not in (treatment_col, outcome_col, "user_id")]
        elif isinstance(covariate_cols, (str, bytes, bytearray)):
            raise ValueError(
                "covariate_cols must be None or a sequence of column names. Use a one-element list for one column."
            )

        covariates = list(covariate_cols)
        if not covariates:
            raise ValueError("covariate_cols must select at least one column.")
        x = np.empty((n_total, len(covariates)), dtype=float)
        for position, column in enumerate(covariates):
            column_label = f"Covariate column {column!r}"
            values = _read_single_column(data, column, column_label=column_label)
            x[:, position] = coerce_finite_real_array(values, parameter_name=column_label)

        # 단순 평균 차이
        treated_mask = w == 1
        control_mask = w == 0
        treated_outcomes = y[treated_mask]
        control_outcomes = y[control_mask]
        naive_diff = mean_of_finite_values(treated_outcomes) - mean_of_finite_values(control_outcomes)
        if not np.isfinite(naive_diff):
            raise ValueError("The unadjusted difference in outcome means must be finite.")
        naive_p = _welch_p_value(treated_outcomes, control_outcomes)

        # 성향점수 모형 e(X) = P(W = 1 | X)
        ps_model = LogisticRegression(max_iter=500)
        ps_model.fit(x, w)
        e_hat_raw = ps_model.predict_proba(x)[:, 1]
        e_hat = np.clip(e_hat_raw, lower_bound, upper_bound)
        if not ((0.0 < e_hat) & (e_hat < 1.0)).all():
            raise ValueError("Clipped propensity scores must be strictly between 0 and 1.")

        overlap_df = _clipped_propensity_overlap_frame(
            e_hat[treated_mask],
            e_hat[control_mask],
            clip_bounds=(lower_bound, upper_bound),
            include_support_interval=include_clipped_support_interval,
        )
        if include_raw_overlap or include_support_interval:
            _record_raw_propensity_diagnostics(
                overlap_df,
                e_hat_raw[treated_mask],
                e_hat_raw[control_mask],
                include_distribution=include_raw_overlap,
                include_support_interval=include_support_interval,
            )
        if include_clip_counts:
            overlap_df.attrs["propensity_clip_counts"] = _count_propensity_clips(
                e_hat_raw, treated_mask, control_mask, clip_bounds=(lower_bound, upper_bound)
            )

        critical_value = float(stats.norm.isf(_SIGNIFICANCE_LEVEL / 2.0))

        # 집단별 가중치 합으로 정규화한 역확률 처치 가중 (IPTW)
        with np.errstate(over="ignore"):
            iptw_weights_1 = w / e_hat
            iptw_weights_0 = (1.0 - w) / (1.0 - e_hat)
            iptw_weight_sum_1 = np.sum(iptw_weights_1)
            iptw_weight_sum_0 = np.sum(iptw_weights_0)
        # 가중치는 음이 아니므로 합계에서 개별 가중치의 넘침도 확인할 수 있음
        if not (np.isfinite(iptw_weight_sum_1) and np.isfinite(iptw_weight_sum_0)):
            raise ValueError("IPTW weight sums for the treated and control groups must be finite.")

        # 결과값과 곱하기 전에 가중치를 정규화해 중간 가중합의 넘침을 줄임
        iptw_weights_1 /= iptw_weight_sum_1
        iptw_weights_0 /= iptw_weight_sum_0
        if include_iptw_ess:
            overlap_df.attrs["iptw_effective_sample_sizes"] = {
                "treated": kish_effective_sample_size(iptw_weights_1, treated_count),
                "control": kish_effective_sample_size(iptw_weights_0, control_count),
            }
        if include_iptw_balance:
            overlap_df.attrs[_IPTW_COVARIATE_BALANCE_ATTR] = _summarize_iptw_covariate_balance(
                covariates,
                x,
                treated_mask=treated_mask,
                control_mask=control_mask,
                iptw_weights_1=iptw_weights_1,
                iptw_weights_0=iptw_weights_0,
            )
        iptw_mean_1 = np.sum(iptw_weights_1 * y)
        iptw_mean_0 = np.sum(iptw_weights_0 * y)
        iptw_tau = float(iptw_mean_1 - iptw_mean_0)

        # 정규화 가중치에 전체 표본 수를 곱하면 집단별 평균 가중치를 분모로 사용한 영향 함수 가중치가 됨
        iptw_psi = (
            (iptw_weights_1 * n_total) * (y - iptw_mean_1)
            - (iptw_weights_0 * n_total) * (y - iptw_mean_0)
        )
        iptw_se = _standard_error_of_mean(iptw_psi)
        iptw_ci_lower, iptw_ci_upper = _normal_95_ci_bounds(iptw_tau, iptw_se, critical_value, estimator="IPTW")

        # 결과 회귀 모형 (G-Computation)
        m1_model = Ridge(alpha=1.0)
        m0_model = Ridge(alpha=1.0)
        m1_model.fit(x[treated_mask], treated_outcomes)
        m0_model.fit(x[control_mask], control_outcomes)

        mu1_hat = m1_model.predict(x)
        mu0_hat = m0_model.predict(x)
        with np.errstate(over="ignore", invalid="ignore"):
            predicted_effects = mu1_hat - mu0_hat
        if not np.isfinite(predicted_effects).all():
            raise ValueError("Regression adjustment outcome prediction differences must be finite.")

        g_comp_tau = mean_of_finite_values(predicted_effects)
        g_comp_se = _standard_error_of_mean(predicted_effects)
        g_comp_ci_lower, g_comp_ci_upper = _normal_95_ci_bounds(
            g_comp_tau, g_comp_se, critical_value, estimator="Regression adjustment"
        )

        # 보강 역확률 가중 (AIPW, 이중 강건 추정)
        with np.errstate(over="ignore", invalid="ignore"):
            gamma = (
                predicted_effects
                + (w * (y - mu1_hat) / e_hat)
                - ((1.0 - w) * (y - mu0_hat) / (1.0 - e_hat))
            )
        if not np.isfinite(gamma).all():
            raise ValueError("AIPW adjusted outcomes must be finite after propensity weighting.")

        aipw_tau = mean_of_finite_values(gamma)
        aipw_se = _standard_error_of_mean(gamma)
        if not (np.isfinite(aipw_tau) and np.isfinite(aipw_se)):
            raise ValueError("AIPW mean and standard error must be finite.")

        aipw_ci_lower, aipw_ci_upper = _normal_95_ci_bounds(aipw_tau, aipw_se, critical_value, estimator="AIPW")

        if aipw_se == 0.0:
            aipw_p_value = 1.0 if aipw_tau == 0.0 else 0.0
        else:
            z_score = aipw_tau / aipw_se
            # 작은 꼬리 확률을 직접 계산해 누적 확률을 1에서 뺄 때의 정밀도 손실을 줄임
            aipw_p_value = float(2.0 * stats.norm.sf(abs(z_score)))
        aipw_significance = AIPWSignificance(
            p_value=aipw_p_value,
            ci_95=(aipw_ci_lower, aipw_ci_upper),
            significance_level=_SIGNIFICANCE_LEVEL,
        )
        is_significant = aipw_significance.is_statistically_significant
        aipw_ci = (round(aipw_ci_lower, 2), round(aipw_ci_upper, 2))

        confounding_gap = naive_diff - aipw_tau
        if not np.isfinite(confounding_gap):
            raise ValueError("The gap between the unadjusted and AIPW estimates must be finite.")

        comp = EstimatorComparison(
            naive_difference=round(naive_diff, 2),
            naive_p_value=round(float(naive_p), 4),
            iptw_estimate=round(iptw_tau, 2),
            iptw_ci_95=(round(iptw_ci_lower, 2), round(iptw_ci_upper, 2)),
            regression_adjustment_estimate=round(g_comp_tau, 2),
            regression_ci_95=(round(g_comp_ci_lower, 2), round(g_comp_ci_upper, 2)),
            aipw_doubly_robust_estimate=round(aipw_tau, 2),
            aipw_se=round(aipw_se, 4),
            aipw_ci_95=aipw_ci,
            aipw_p_value=round(aipw_p_value, 4),
            confounding_bias_gap=round(confounding_gap, 2),
        )

        # 전략적 분석 결과
        insights = cls._generate_insights(comp, n_total, treated_count, control_count, is_significant=is_significant)
        summary_text = (
            f"Doubly Robust (AIPW) causal effect is estimated at {format_signed_won(aipw_tau, '.2f')} "
            f"(95% CI: [{aipw_ci[0]:.2f}, {aipw_ci[1]:.2f}], p={aipw_p_value:.4f}). "
            f"The unadjusted estimate is {format_signed_won(naive_diff, '.2f')}. "
            f"The difference (unadjusted minus AIPW) is {format_signed_won(confounding_gap, '.2f')}."
        )

        return DoublyRobustResult(
            total_samples=n_total,
            treated_count=treated_count,
            control_count=control_count,
            covariates=covariates,
            comparison=comp,
            propensity_overlap_df=overlap_df,
            is_statistically_significant=is_significant,
            summary_text=summary_text,
            insights=insights,
            aipw_significance=aipw_significance,
        )

    @classmethod
    def _generate_insights(
        cls,
        c: EstimatorComparison,
        n_total: int,
        n_treated: int,
        n_control: int,
        *,
        is_significant: bool,
    ) -> list[str]:
        insights = []
        insights.append(
            f"Analyzed {n_total:,} observational users ({n_treated:,} treated, {n_control:,} control) across propensity and outcome models."
        )

        if abs(c.confounding_bias_gap) > 1.0:
            direction = "higher" if c.confounding_bias_gap > 0 else "lower"
            insights.append(
                f"The unadjusted estimate ({format_signed_won(c.naive_difference, ',.2f')}) is {direction} "
                "than the AIPW estimate. The difference (unadjusted minus AIPW) is "
                f"{format_signed_won(c.confounding_bias_gap, ',.2f')}."
            )

        if is_significant:
            significance_insight = (
                f"The AIPW estimate of {format_signed_won(c.aipw_doubly_robust_estimate, ',.2f')} "
                f"meets the statistical significance criteria at alpha={_SIGNIFICANCE_LEVEL:g} "
                f"(95% CI [{c.aipw_ci_95[0]:,.2f}, {c.aipw_ci_95[1]:,.2f}], p = {c.aipw_p_value:.4f})."
            )
            displayed_significance = AIPWSignificance(
                p_value=c.aipw_p_value,
                ci_95=c.aipw_ci_95,
                significance_level=_SIGNIFICANCE_LEVEL,
            )
            if not displayed_significance.is_statistically_significant:
                significance_insight += " The significance decision uses the unrounded p-value and confidence interval."
            insights.append(significance_insight)
        else:
            insights.append(
                f"The AIPW significance criteria were unmet at alpha={_SIGNIFICANCE_LEVEL:g} "
                f"(p={c.aipw_p_value:.4f})."
            )

        insights.append(
            "Causal interpretation assumes consistency, no interference, conditional exchangeability and positivity. "
            "Under these assumptions and regularity conditions, AIPW can be consistent if either the outcome "
            "regressions or the clipped propensity scores converge to their true values."
        )

        return insights
