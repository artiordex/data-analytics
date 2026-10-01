# =============================================================================
# 파일명: forecast_validation.py
# 경로: src/data_analytics/forecast_validation.py
# 목적: 롤링 오리진 백테스트와 단순 기준 예측을 비교함
# =============================================================================

"""시계열 예측기의 롤링 오리진 백테스트 및 기준 모델 비교"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForecastMetrics:
    """홀드아웃 예측 오차와 예측 구간 적중률"""

    n_predictions: int
    mae: float
    rmse: float
    mape_pct: float | None
    smape_pct: float
    wape_pct: float | None
    mase: float | None
    interval_coverage_pct: float | None
    interval_prediction_count: int


@dataclass(frozen=True)
class ForecastValidationResult:
    """모델과 계절 순진 예측 기준의 백테스트 결과"""

    model_name: str
    baseline_name: str
    folds_completed: int
    horizon: int
    step: int
    seasonal_period: int
    model_metrics: ForecastMetrics
    baseline_metrics: ForecastMetrics
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame


ForecastFunction = Callable[[pd.Series, int], object]


class ForecastValidationEngine:
    """훈련 구간만 전달하는 롤링 오리진 검증을 수행함"""

    @staticmethod
    def rolling_origin_backtest(
        series: pd.Series | Sequence[float] | np.ndarray,
        forecast_function: ForecastFunction,
        *,
        initial_train_size: int,
        horizon: int = 1,
        step: int = 1,
        seasonal_period: int = 1,
        model_name: str = "model",
    ) -> ForecastValidationResult:
        """확장 훈련 창으로 반복 예측하고 계절 순진 기준과 비교함

        `forecast_function(train, horizon)`은 훈련 구간만 입력받아 예측값 배열을
        반환해야 함. `ForecastResult`처럼 `forecast_series` DataFrame 속성을 제공하는
        결과도 받으며, 이 경우 `forecast_value`, `lower_bound`, `upper_bound` 열을
        읽어 구간 적중률을 계산함
        """
        integer_parameters = (initial_train_size, horizon, step, seasonal_period)
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in integer_parameters):
            raise ValueError("initial_train_size, horizon, step, and seasonal_period must be integers.")
        if initial_train_size < 2:
            raise ValueError("initial_train_size must be at least 2.")
        if horizon < 1 or step < 1 or seasonal_period < 1:
            raise ValueError("horizon, step, and seasonal_period must be positive integers.")

        if isinstance(series, pd.Series):
            original_index = series.index
            values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
        else:
            values = np.asarray(series, dtype=float)

        if values.ndim != 1:
            raise ValueError("series must be one-dimensional.")
        if not isinstance(series, pd.Series):
            original_index = pd.RangeIndex(len(values))
        if not np.all(np.isfinite(values)):
            raise ValueError("series must contain only finite values; handle missing periods before backtesting.")
        if len(values) < initial_train_size + horizon:
            raise ValueError("series must contain at least initial_train_size + horizon observations.")
        if initial_train_size <= seasonal_period:
            raise ValueError("initial_train_size must exceed seasonal_period to calculate MASE.")

        prediction_rows: list[dict[str, object]] = []
        fold_rows: list[dict[str, float | int]] = []
        fold_number = 0

        for origin in range(initial_train_size, len(values) - horizon + 1, step):
            fold_number += 1
            train = pd.Series(values[:origin], index=original_index[:origin], name="value")
            actual = values[origin : origin + horizon]
            model_output = forecast_function(train.copy(), horizon)
            model_point, lower, upper = _extract_forecast(model_output, horizon)
            baseline_point = _seasonal_naive_forecast(train.to_numpy(), horizon, seasonal_period)
            mase_scale = _seasonal_naive_scale(train.to_numpy(), seasonal_period)

            for horizon_step in range(horizon):
                prediction_rows.append(
                    {
                        "fold": fold_number,
                        "origin_position": origin,
                        "horizon_step": horizon_step + 1,
                        "target_index": original_index[origin + horizon_step],
                        "actual": float(actual[horizon_step]),
                        "forecast": float(model_point[horizon_step]),
                        "baseline_forecast": float(baseline_point[horizon_step]),
                        "lower_bound": float(lower[horizon_step]) if lower is not None else np.nan,
                        "upper_bound": float(upper[horizon_step]) if upper is not None else np.nan,
                        "mase_scale": mase_scale,
                    }
                )

            fold_frame = pd.DataFrame(prediction_rows[-horizon:])
            interval_coverage = _interval_coverage(fold_frame)
            fold_rows.append(
                {
                    "fold": fold_number,
                    "origin_position": origin,
                    "train_size": origin,
                    "mae": float(np.mean(np.abs(actual - model_point))),
                    "rmse": float(np.sqrt(np.mean((actual - model_point) ** 2))),
                    "baseline_mae": float(np.mean(np.abs(actual - baseline_point))),
                    "baseline_rmse": float(np.sqrt(np.mean((actual - baseline_point) ** 2))),
                    "interval_coverage_pct": interval_coverage if interval_coverage is not None else np.nan,
                }
            )

        predictions = pd.DataFrame(prediction_rows)
        model_metrics = _calculate_metrics(
            predictions["actual"].to_numpy(dtype=float),
            predictions["forecast"].to_numpy(dtype=float),
            predictions["mase_scale"].to_numpy(dtype=float),
            predictions["lower_bound"].to_numpy(dtype=float),
            predictions["upper_bound"].to_numpy(dtype=float),
        )
        baseline_metrics = _calculate_metrics(
            predictions["actual"].to_numpy(dtype=float),
            predictions["baseline_forecast"].to_numpy(dtype=float),
            predictions["mase_scale"].to_numpy(dtype=float),
        )

        return ForecastValidationResult(
            model_name=model_name,
            baseline_name=f"seasonal_naive(period={seasonal_period})",
            folds_completed=fold_number,
            horizon=horizon,
            step=step,
            seasonal_period=seasonal_period,
            model_metrics=model_metrics,
            baseline_metrics=baseline_metrics,
            predictions=predictions,
            fold_metrics=pd.DataFrame(fold_rows),
        )


def _extract_forecast(output: object, horizon: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """배열 또는 forecast_series 기반 결과에서 점 예측과 구간을 읽음"""
    frame = output if isinstance(output, pd.DataFrame) else getattr(output, "forecast_series", None)
    if isinstance(frame, pd.DataFrame):
        if "forecast_value" not in frame.columns:
            raise ValueError("Forecast DataFrame must contain a 'forecast_value' column.")
        point = frame["forecast_value"].to_numpy(dtype=float)
        has_lower = "lower_bound" in frame.columns
        has_upper = "upper_bound" in frame.columns
        if has_lower != has_upper:
            raise ValueError("Forecast intervals must include both lower_bound and upper_bound.")
        lower = frame["lower_bound"].to_numpy(dtype=float) if has_lower else None
        upper = frame["upper_bound"].to_numpy(dtype=float) if has_upper else None
    else:
        point = np.asarray(output, dtype=float)
        lower = None
        upper = None

    if point.ndim != 1 or len(point) != horizon or not np.all(np.isfinite(point)):
        raise ValueError("forecast_function must return exactly horizon finite point forecasts.")
    if lower is not None and upper is not None:
        if lower.ndim != 1 or upper.ndim != 1 or len(lower) != horizon or len(upper) != horizon:
            raise ValueError("Forecast interval bounds must contain exactly horizon values.")
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("Forecast interval bounds must be finite.")
        if np.any(lower > upper):
            raise ValueError("Every lower_bound must be less than or equal to its upper_bound.")
    return point, lower, upper


def _seasonal_naive_forecast(train: np.ndarray, horizon: int, seasonal_period: int) -> np.ndarray:
    """마지막 계절 주기를 반복하는 기준 예측을 반환함"""
    if len(train) < seasonal_period:
        raise ValueError("Training data must contain at least one complete seasonal period.")
    last_season = train[-seasonal_period:]
    return np.resize(last_season, horizon).astype(float)


def _seasonal_naive_scale(train: np.ndarray, seasonal_period: int) -> float:
    """훈련 구간의 계절 순진 절대 오차 평균을 반환함"""
    errors = np.abs(train[seasonal_period:] - train[:-seasonal_period])
    return float(errors.mean()) if len(errors) else float("nan")


def _calculate_metrics(
    actual: np.ndarray,
    forecast: np.ndarray,
    mase_scale: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> ForecastMetrics:
    """예측 오차 메트릭을 계산함"""
    errors = forecast - actual
    absolute_errors = np.abs(errors)
    nonzero_actual = np.abs(actual) > 0.0
    mape = float(np.mean(absolute_errors[nonzero_actual] / np.abs(actual[nonzero_actual])) * 100.0) if np.any(
        nonzero_actual
    ) else None
    smape_denominator = np.abs(actual) + np.abs(forecast)
    smape_terms = np.divide(
        2.0 * absolute_errors,
        smape_denominator,
        out=np.zeros_like(absolute_errors),
        where=smape_denominator > 0.0,
    )
    wape_denominator = float(np.abs(actual).sum())
    wape = float(absolute_errors.sum() / wape_denominator * 100.0) if wape_denominator > 0.0 else None
    valid_scales = np.isfinite(mase_scale) & (mase_scale > 0.0)
    mase = float(np.mean(absolute_errors[valid_scales] / mase_scale[valid_scales])) if np.any(valid_scales) else None

    interval_mask = np.zeros(len(actual), dtype=bool)
    coverage: float | None = None
    if lower is not None and upper is not None:
        interval_mask = np.isfinite(lower) & np.isfinite(upper)
        if np.any(interval_mask):
            coverage = float(np.mean((actual[interval_mask] >= lower[interval_mask]) & (actual[interval_mask] <= upper[interval_mask])) * 100.0)

    return ForecastMetrics(
        n_predictions=len(actual),
        mae=float(absolute_errors.mean()),
        rmse=float(np.sqrt(np.mean(errors**2))),
        mape_pct=mape,
        smape_pct=float(smape_terms.mean() * 100.0),
        wape_pct=wape,
        mase=mase,
        interval_coverage_pct=coverage,
        interval_prediction_count=int(interval_mask.sum()),
    )


def _interval_coverage(predictions: pd.DataFrame) -> float | None:
    """해당 백테스트 구간의 예측 범위 포함 비율을 계산함"""
    lower = predictions["lower_bound"].to_numpy(dtype=float)
    upper = predictions["upper_bound"].to_numpy(dtype=float)
    has_interval = np.isfinite(lower) & np.isfinite(upper)
    if not np.any(has_interval):
        return None
    actual = predictions["actual"].to_numpy(dtype=float)
    return float(np.mean((actual[has_interval] >= lower[has_interval]) & (actual[has_interval] <= upper[has_interval])) * 100.0)
