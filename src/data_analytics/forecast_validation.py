# =============================================================================
# 파일명: forecast_validation.py
# 경로: src/data_analytics/forecast_validation.py
# 목적: 롤링 오리진 백테스트와 단순 기준 예측을 비교함
# 작성자: AI전략팀
# 작성일: 2026-10-01
# 수정일: 2026-11-28
# =============================================================================

"""시계열 예측기의 롤링 오리진 백테스트 및 기준 모델 비교"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from data_analytics._numeric_validation import contains_complex_values
from data_analytics._regression_metrics import (
    absolute_regression_residuals,
    mae_and_rmse,
    mae_from_scaled_residuals,
    mape_pct_from_residuals,
    mase_from_residuals,
    rmse_from_scaled_residuals,
    scale_absolute_regression_residuals,
    smape_pct_from_residuals,
    wape_pct_from_scaled_residuals,
)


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

    def summary_metrics(self, *, include_intervals: bool = False) -> pd.DataFrame:
        """전체 지표를 모델과 계절 순진 기준 순으로 한 행씩 반환함

        각 행의 `role`은 model 또는 baseline이며 모델 이름과 완료한 검증 구간 수를 포함함
        오차 지표는 계산된 정밀도로 반환하며 `_pct`로 끝나는 지표의 단위는 %임
        `include_intervals=True`이면 유한한 하한·상한이 모두 있는 예측 건수와 해당 예측만을 분모로 한 적중률을 추가함
        구간을 평가할 수 없으면 건수는 0, 적중률은 결측임 계산할 수 없는 다른 지표도 결측임
        """
        rows: list[dict[str, str | int | float | None]] = []
        for role, model_name, metrics in (
            ("model", self.model_name, self.model_metrics),
            ("baseline", self.baseline_name, self.baseline_metrics),
        ):
            row: dict[str, str | int | float | None] = {
                "role": role,
                "model_name": model_name,
                "folds_completed": self.folds_completed,
                "n_predictions": metrics.n_predictions,
                "mae": metrics.mae,
                "rmse": metrics.rmse,
                "mape_pct": metrics.mape_pct,
                "smape_pct": metrics.smape_pct,
                "wape_pct": metrics.wape_pct,
                "mase": metrics.mase,
            }
            if include_intervals:
                row["interval_prediction_count"] = metrics.interval_prediction_count
                row["interval_coverage_pct"] = metrics.interval_coverage_pct
            rows.append(row)
        return pd.DataFrame(rows)

    def metrics_by_horizon(self, *, include_intervals: bool = False) -> pd.DataFrame:
        """예측 선행 기간별 건수와 모델 및 계절 순진 기준의 MAE·RMSE를 반환함

        `horizon_step`을 기준으로 검증 구간에서 기록한 예측 행을 모아 집계함
        결과는 1부터 시작하는 예측 선행 기간 순서대로 반환함
        `include_intervals=True`이면 양쪽 경계가 유한한 예측의 평가 건수
        `interval_prediction_count`와 해당 예측만을 분모로 한 적중률 `interval_coverage_pct`를 추가함
        평가할 구간이 없으면 평가 건수는 0이고 적중률은 결측임
        """
        columns = ["horizon_step", "n_predictions", "mae", "rmse", "baseline_mae", "baseline_rmse"]
        if include_intervals:
            columns.extend(["interval_prediction_count", "interval_coverage_pct"])
        if self.predictions.empty:
            return pd.DataFrame(columns=columns)

        rows: list[tuple[int | float, ...]] = []
        for horizon_step, group in self.predictions.groupby("horizon_step", sort=True):
            actual = group["actual"].to_numpy(dtype=float)
            model_mae, model_rmse = mae_and_rmse(actual, group["forecast"].to_numpy(dtype=float))
            baseline_mae, baseline_rmse = mae_and_rmse(actual, group["baseline_forecast"].to_numpy(dtype=float))
            row: tuple[int | float, ...] = (
                int(horizon_step), len(group), model_mae, model_rmse, baseline_mae, baseline_rmse
            )
            if include_intervals:
                coverage, interval_count = _interval_coverage(
                    actual,
                    group["lower_bound"].to_numpy(dtype=float),
                    group["upper_bound"].to_numpy(dtype=float),
                )
                row += (interval_count, coverage if coverage is not None else np.nan)
            rows.append(row)

        return pd.DataFrame(rows, columns=columns)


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
        include_fold_interval_counts: bool = False,
    ) -> ForecastValidationResult:
        """확장 훈련 창으로 반복 예측하고 계절 순진 기준과 비교함

        `forecast_function(train, horizon)`은 훈련 구간만 입력받아 예측값 배열을
        반환해야 함. `ForecastResult`처럼 `forecast_series` DataFrame 속성을 제공하는
        결과도 받으며, 이 경우 `forecast_value`, `lower_bound`, `upper_bound` 열을
        읽어 구간 적중률을 계산함
        첫 origin은 `initial_train_size`이며 이후 `step`만큼 이동하고 완전한 `horizon`을
        확보할 수 있는 origin만 사용함 검증 행은 fold 순서와 각 fold 내 horizon 순서로 저장함
        `step < horizon`이면 같은 target index가 여러 fold에 나타날 수 있고
        `step > horizon`이면 일부 관측값은 검증되지 않을 수 있음 마지막 불완전 horizon은 제외함
        크기와 간격은 정수여야 하며 `initial_train_size >= 2`, `horizon >= 1`,
        `step >= 1`, `seasonal_period >= 1`, `initial_train_size > seasonal_period`를 요구함
        입력은 `initial_train_size + horizon`개 이상이어야 함 모델별 추가 훈련 길이 조건은
        `forecast_function`이 결정함
        예측값과 구간 경계에 사용하는 각 열 이름은 결과에서 한 번만 허용함
        관측값과 예측값 및 구간 경계에는 실수로 변환할 수 있는 값을 받음
        크기와 간격에는 Python 또는 NumPy 정수를 받으며 내부에서 Python 정수로 계산함
        예측 함수 또는 결과 검증의 `ValueError`에는 검증 구간 번호와 훈련 표본 수를 노트로 추가함
        `include_fold_interval_counts=True`이면 `fold_metrics`의 마지막 열에
        `interval_prediction_count`를 추가함 평가할 예측 구간이 없으면 건수는 0임
        """
        integer_parameters = (initial_train_size, horizon, step, seasonal_period)
        if any(
            isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Integral)
            for value in integer_parameters
        ):
            raise ValueError("initial_train_size, horizon, step, and seasonal_period must be integers.")
        initial_train_size, horizon, step, seasonal_period = map(int, integer_parameters)
        if initial_train_size < 2:
            raise ValueError("initial_train_size must be at least 2.")
        if horizon < 1 or step < 1 or seasonal_period < 1:
            raise ValueError("horizon, step, and seasonal_period must be positive integers.")

        numeric_values = series
        if isinstance(series, pd.Series):
            try:
                numeric_values = pd.to_numeric(series, errors="raise")
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Could not convert series to floating-point values.") from exc
        values = _backtest_float_array(numeric_values, field_name="series")

        if values.ndim != 1:
            raise ValueError("series must be one-dimensional.")
        original_index = series.index if isinstance(series, pd.Series) else pd.RangeIndex(len(values))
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
            try:
                model_output = forecast_function(train.copy(), horizon)
                model_point, lower, upper = _extract_forecast(model_output, horizon)
            except ValueError as exc:
                exc.add_note(f"Backtest fold {fold_number} (train_size={origin})")
                raise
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

            interval_coverage, interval_count = _interval_coverage(actual, lower, upper)
            model_mae, model_rmse = mae_and_rmse(actual, model_point)
            baseline_mae, baseline_rmse = mae_and_rmse(actual, baseline_point)
            fold_row: dict[str, float | int] = {
                "fold": fold_number,
                "origin_position": origin,
                "train_size": origin,
                "mae": model_mae,
                "rmse": model_rmse,
                "baseline_mae": baseline_mae,
                "baseline_rmse": baseline_rmse,
                "interval_coverage_pct": interval_coverage if interval_coverage is not None else np.nan,
            }
            if include_fold_interval_counts:
                fold_row["interval_prediction_count"] = interval_count
            fold_rows.append(fold_row)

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
        duplicate_columns = frame.columns[frame.columns.duplicated()]
        for column in ("forecast_value", "lower_bound", "upper_bound"):
            if column in duplicate_columns:
                raise ValueError(f"Forecast DataFrame column {column!r} is duplicated.")
        point = _backtest_float_array(frame["forecast_value"], field_name="forecast_value")
        has_lower = "lower_bound" in frame.columns
        has_upper = "upper_bound" in frame.columns
        if has_lower != has_upper:
            raise ValueError("Forecast intervals must include both lower_bound and upper_bound.")
        lower = _backtest_float_array(frame["lower_bound"], field_name="lower_bound") if has_lower else None
        upper = _backtest_float_array(frame["upper_bound"], field_name="upper_bound") if has_upper else None
    else:
        point = _backtest_float_array(output, field_name="point forecasts")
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


def _backtest_float_array(values: object, *, field_name: str) -> np.ndarray:
    """관측값과 예측 결과를 실수 배열로 변환하며 오류에 필드 이름을 포함함"""
    try:
        if not contains_complex_values(values):
            if isinstance(values, (pd.Series, pd.DataFrame)):
                return values.to_numpy(dtype=float)
            return np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Could not convert {field_name} to floating-point values.") from exc
    raise ValueError(f"{field_name} must contain real numbers.")


def _seasonal_naive_forecast(train: np.ndarray, horizon: int, seasonal_period: int) -> np.ndarray:
    """마지막 계절 주기를 반복하는 기준 예측을 반환함"""
    if len(train) < seasonal_period:
        raise ValueError("Training data must contain at least one complete seasonal period.")
    last_season = train[-seasonal_period:]
    return np.resize(last_season, horizon).astype(float)


def _seasonal_naive_scale(train: np.ndarray, seasonal_period: int) -> float:
    """훈련 구간의 계절 순진 절대 오차 평균을 반환함"""
    if len(train) <= seasonal_period:
        return float("nan")

    absolute_residuals, half_scaled_rows = absolute_regression_residuals(
        train[seasonal_period:], train[:-seasonal_period]
    )
    scaled_residuals, residual_exponent = scale_absolute_regression_residuals(absolute_residuals, half_scaled_rows)
    return mae_from_scaled_residuals(scaled_residuals, residual_exponent)


def _calculate_metrics(
    actual: np.ndarray,
    forecast: np.ndarray,
    mase_scale: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> ForecastMetrics:
    """예측 오차 메트릭을 계산함"""
    absolute_residuals, half_scaled_rows = absolute_regression_residuals(actual, forecast)
    scaled_residuals, residual_exponent = scale_absolute_regression_residuals(absolute_residuals, half_scaled_rows)
    mape = mape_pct_from_residuals(actual, absolute_residuals, half_scaled_rows)
    smape = smape_pct_from_residuals(actual, forecast, absolute_residuals, half_scaled_rows)
    wape = wape_pct_from_scaled_residuals(actual, scaled_residuals, residual_exponent)
    mase = mase_from_residuals(mase_scale, absolute_residuals, half_scaled_rows)

    coverage, interval_count = _interval_coverage(actual, lower, upper)

    return ForecastMetrics(
        n_predictions=len(actual),
        mae=mae_from_scaled_residuals(scaled_residuals, residual_exponent),
        rmse=rmse_from_scaled_residuals(scaled_residuals, residual_exponent),
        mape_pct=mape,
        smape_pct=smape,
        wape_pct=wape,
        mase=mase,
        interval_coverage_pct=coverage,
        interval_prediction_count=interval_count,
    )


def _interval_coverage(
    actual: np.ndarray, lower: np.ndarray | None, upper: np.ndarray | None
) -> tuple[float | None, int]:
    """양쪽 경계가 유한한 예측만 분모로 삼은 적중률과 건수를 반환함"""
    if lower is None or upper is None:
        return None, 0

    has_interval = np.isfinite(lower) & np.isfinite(upper)
    interval_count = int(np.count_nonzero(has_interval))
    if interval_count == 0:
        return None, 0

    actual_with_intervals = actual[has_interval]
    covered = (lower[has_interval] <= actual_with_intervals) & (actual_with_intervals <= upper[has_interval])
    return float(covered.mean() * 100.0), interval_count
