# =============================================================================
# 파일명: experiment_diagnostics.py
# 경로: src/data_analytics/experiment_diagnostics.py
# 목적: 실험 배정 품질을 진단하고 CUPED로 실험 효과 추정의 분산을 줄임
# =============================================================================

"""A/B 실험 배정 진단과 사전 기간 지표를 이용한 CUPED 보정"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats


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
        alpha: float = 0.001,
    ) -> SampleRatioMismatchResult:
        """관측 표본 수가 계획한 배정 비율과 다른지 카이제곱 검정함

        `expected_allocation` 값은 비율 또는 비율에 비례하는 가중치로 받음
        SRM 진단은 실험 노출 단위(예: 사용자)별 집계 수에 적용해야 함
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if len(observed_counts) < 2:
            raise ValueError("At least two experiment arms are required.")

        arm_names = tuple(observed_counts.keys())
        observed = np.asarray(list(observed_counts.values()), dtype=float)
        if not np.all(np.isfinite(observed)) or np.any(observed < 0) or np.any(observed != np.floor(observed)):
            raise ValueError("Observed counts must be finite non-negative integers.")
        total = float(observed.sum())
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

        scaled_weights = weights / weights.max()
        allocation = scaled_weights / scaled_weights.sum()
        expected = total * allocation
        statistic, p_value = stats.chisquare(f_obs=observed, f_exp=expected)

        expected_counts = {name: float(count) for name, count in zip(arm_names, expected, strict=True)}
        observed_counts_clean = {name: int(count) for name, count in zip(arm_names, observed, strict=True)}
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
        alpha: float = 0.05,
    ) -> CUPEDResult:
        """사전 기간 공변량으로 CUPED 조정 효과와 신뢰구간을 계산함

        입력은 무작위 배정 단위당 한 행이어야 하며, `treatment`는 대조군 0,
        처치군 1로 표시함
        outcome 또는 사전 지표가 결측인 행은 함께 제외함
        공통 기울기 theta는 처치군별 공분산을 합산해 구해 처치 효과가 기울기에
        섞이는 것을 줄임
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

        within_covariance = 0.0
        within_variance = 0.0
        for mask in (control_mask, treatment_mask):
            x_group = x[mask]
            y_group = y[mask]
            x_centered = x_group - x_group.mean()
            y_centered = y_group - y_group.mean()
            within_covariance += float(np.dot(x_centered, y_centered))
            within_variance += float(np.dot(x_centered, x_centered))

        theta = within_covariance / within_variance if within_variance > 0.0 else 0.0
        adjusted = y - theta * (x - x.mean())

        raw_effect = float(y[treatment_mask].mean() - y[control_mask].mean())
        adjusted_effect = float(adjusted[treatment_mask].mean() - adjusted[control_mask].mean())
        control_var = float(np.var(adjusted[control_mask], ddof=1))
        treatment_var = float(np.var(adjusted[treatment_mask], ddof=1))

        control_component = control_var / n_control
        treatment_component = treatment_var / n_treatment
        standard_error = float(np.sqrt(control_component + treatment_component))
        denominator = (control_component**2 / (n_control - 1)) + (treatment_component**2 / (n_treatment - 1))
        degrees_of_freedom = float((control_component + treatment_component) ** 2 / denominator) if denominator else float(
            n_control + n_treatment - 2
        )

        if standard_error == 0.0:
            test_statistic = 0.0 if adjusted_effect == 0.0 else float(np.copysign(np.inf, adjusted_effect))
            p_value = 1.0 if adjusted_effect == 0.0 else 0.0
            margin = 0.0
        else:
            test_statistic = adjusted_effect / standard_error
            p_value = float(2.0 * stats.t.sf(abs(test_statistic), df=degrees_of_freedom))
            margin = float(stats.t.ppf(1.0 - alpha / 2.0, df=degrees_of_freedom) * standard_error)

        raw_within_variance = _pooled_within_arm_variance(y, control_mask, treatment_mask)
        adjusted_within_variance = _pooled_within_arm_variance(adjusted, control_mask, treatment_mask)
        variance_reduction = (
            100.0 * (1.0 - adjusted_within_variance / raw_within_variance) if raw_within_variance > 0.0 else 0.0
        )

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
            ci_lower=adjusted_effect - margin,
            ci_upper=adjusted_effect + margin,
            variance_reduction_pct=float(variance_reduction),
            alpha=alpha,
        )


def _pooled_within_arm_variance(values: np.ndarray, control_mask: np.ndarray, treatment_mask: np.ndarray) -> float:
    """두 실험군의 pooled within-arm 분산을 반환함"""
    control = values[control_mask]
    treatment = values[treatment_mask]
    degrees_of_freedom = len(control) + len(treatment) - 2
    if degrees_of_freedom <= 0:
        return 0.0
    sum_squares = float(np.sum((control - control.mean()) ** 2) + np.sum((treatment - treatment.mean()) ** 2))
    return sum_squares / degrees_of_freedom
