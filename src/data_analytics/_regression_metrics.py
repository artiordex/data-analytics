# =============================================================================
# 파일명: _regression_metrics.py
# 경로: src/data_analytics/_regression_metrics.py
# 목적: 회귀 평가와 백테스트에서 공유하는 잔차와 오차 지표를 계산함
# 작성자: AI전략팀
# 작성일: 2026-11-28
# 수정일: 2026-11-28
# =============================================================================

"""회귀 예측의 공통 잔차 및 오차 지표를 계산함"""

from __future__ import annotations

import numpy as np


def absolute_regression_residuals(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """절대 잔차와 뺄셈을 절반 크기로 수행한 행을 반환함"""
    with np.errstate(over="ignore"):
        absolute_residuals = np.abs(actual - predicted)
    half_scaled_rows = np.isinf(absolute_residuals)
    if np.any(half_scaled_rows):
        absolute_residuals[half_scaled_rows] = np.abs(
            actual[half_scaled_rows] * 0.5 - predicted[half_scaled_rows] * 0.5
        )
    return absolute_residuals, half_scaled_rows


def scale_absolute_regression_residuals(
    absolute_residuals: np.ndarray, half_scaled_rows: np.ndarray
) -> tuple[np.ndarray, int]:
    """절대 잔차를 공통 이진 배율로 정규화하고 복원 지수를 반환함"""
    max_residual = float(absolute_residuals.max())
    if max_residual == 0.0:
        return absolute_residuals, 0

    # 절반 단위로 계산한 잔차가 있으면 원래 크기의 최댓값은 그 행에 속함
    _, max_exponent = np.frexp(max_residual)
    residual_exponent = int(max_exponent) + int(np.any(half_scaled_rows))
    with np.errstate(under="ignore"):
        scaled_residuals = np.ldexp(absolute_residuals, -residual_exponent)
    scaled_residuals[half_scaled_rows] *= 2.0
    return scaled_residuals, residual_exponent


def mae_from_scaled_residuals(scaled_absolute_residuals: np.ndarray, residual_exponent: int) -> float:
    """정규화한 절대 잔차의 평균을 원래 단위로 복원함"""
    with np.errstate(over="ignore", under="ignore"):
        return float(np.ldexp(scaled_absolute_residuals.mean(), residual_exponent))


def rmse_from_scaled_residuals(scaled_absolute_residuals: np.ndarray, residual_exponent: int) -> float:
    """정규화한 잔차의 평균제곱근을 구한 뒤 원래 단위로 복원함"""
    with np.errstate(over="ignore", under="ignore"):
        scaled_rmse = np.sqrt(np.mean(np.square(scaled_absolute_residuals)))
        return float(np.ldexp(scaled_rmse, residual_exponent))


def mape_pct_from_residuals(
    actual: np.ndarray, absolute_residuals: np.ndarray, half_scaled_rows: np.ndarray
) -> float | None:
    """실제값이 0이 아닌 행의 절대 백분율 오차를 평균함"""
    return _mean_residual_ratio(actual, absolute_residuals, half_scaled_rows, actual != 0.0, multiplier=100.0)


def mase_from_residuals(
    mase_scale: np.ndarray, absolute_residuals: np.ndarray, half_scaled_rows: np.ndarray
) -> float | None:
    """유한한 양수 기준 오차가 있는 행의 절대 잔차 비율을 평균함"""
    valid_scales = np.isfinite(mase_scale) & (mase_scale > 0.0)
    return _mean_residual_ratio(mase_scale, absolute_residuals, half_scaled_rows, valid_scales, multiplier=1.0)


def _mean_residual_ratio(
    scales: np.ndarray,
    absolute_residuals: np.ndarray,
    half_scaled_rows: np.ndarray,
    valid_scales: np.ndarray,
    *,
    multiplier: float,
) -> float | None:
    """절대 잔차와 기준값 절댓값의 비율을 정규화해 평균함"""
    n_samples = int(np.count_nonzero(valid_scales))
    if n_samples == 0:
        return None

    # 오차가 0인 행은 합산을 생략해도 평균의 표본 수에 포함함
    nonzero_errors = valid_scales & (absolute_residuals != 0.0)
    if not np.any(nonzero_errors):
        return 0.0

    residual_fractions, residual_exponents = np.frexp(absolute_residuals[nonzero_errors])
    scale_fractions, scale_exponents = np.frexp(np.abs(scales[nonzero_errors]))
    ratio_exponents = residual_exponents - scale_exponents + half_scaled_rows[nonzero_errors]
    ratio_scale_exponent = int(ratio_exponents.max())
    with np.errstate(over="ignore", under="ignore"):
        scaled_ratios = np.ldexp(residual_fractions / scale_fractions, ratio_exponents - ratio_scale_exponent)
        scaled_mean = float(scaled_ratios.sum()) / n_samples * multiplier
        return float(np.ldexp(scaled_mean, ratio_scale_exponent))


def smape_pct_from_residuals(
    actual: np.ndarray, predicted: np.ndarray, absolute_residuals: np.ndarray, half_scaled_rows: np.ndarray
) -> float:
    """행별 대칭 절대 백분율 오차를 평균하며 두 값이 모두 0인 행에는 0을 적용함"""
    absolute_actual = np.abs(actual)
    absolute_predicted = np.abs(predicted)
    _, magnitude_exponents = np.frexp(np.maximum(absolute_actual, absolute_predicted))
    with np.errstate(under="ignore"):
        scaled_denominator = np.ldexp(absolute_actual, -magnitude_exponents) + np.ldexp(
            absolute_predicted, -magnitude_exponents
        )
        scaled_residuals = np.ldexp(absolute_residuals, -magnitude_exponents + half_scaled_rows)
        terms = np.divide(
            2.0 * scaled_residuals,
            scaled_denominator,
            out=np.zeros_like(scaled_residuals),
            where=scaled_denominator > 0.0,
        )
    return float(terms.mean() * 100.0)


def wape_pct_from_scaled_residuals(
    actual: np.ndarray, scaled_absolute_residuals: np.ndarray, residual_exponent: int
) -> float | None:
    """절대 잔차 합과 실제값 절댓값 합의 비율을 백분율로 반환함"""
    absolute_actual = np.abs(actual)
    max_actual = float(np.max(absolute_actual))
    if max_actual == 0.0:
        return None

    _, actual_exponent = np.frexp(max_actual)
    with np.errstate(over="ignore", under="ignore"):
        scaled_actual_sum = float(np.ldexp(absolute_actual, -actual_exponent).sum())
        scaled_residual_sum = float(scaled_absolute_residuals.sum())
        scaled_wape_pct = scaled_residual_sum / scaled_actual_sum * 100.0
        return float(np.ldexp(scaled_wape_pct, residual_exponent - int(actual_exponent)))


def mae_and_rmse(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    """길이가 같은 비어 있지 않은 유한한 실제값과 예측값 벡터에서 MAE와 RMSE를 차례로 반환함"""
    absolute_residuals, half_scaled_rows = absolute_regression_residuals(actual, predicted)
    scaled_residuals, residual_exponent = scale_absolute_regression_residuals(absolute_residuals, half_scaled_rows)
    mae = mae_from_scaled_residuals(scaled_residuals, residual_exponent)
    rmse = rmse_from_scaled_residuals(scaled_residuals, residual_exponent)
    return mae, rmse
