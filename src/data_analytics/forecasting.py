# =============================================================================
# 파일명: forecasting.py
# 경로: src/data_analytics/forecasting.py
# 목적: 시계열 분해 및 매출 예측 모델링을 수행함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""시계열 분해 및 매출 예측 엔진"""

from __future__ import annotations

import logging
from math import isfinite
from typing import NamedTuple

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

from data_analytics._numeric_validation import contains_complex_values, validate_integer_count
from data_analytics._regression_metrics import (
    absolute_regression_residuals,
    mape_pct_from_residuals,
    rmse_from_scaled_residuals,
    scale_absolute_regression_residuals,
)

logger = logging.getLogger("data_analytics.forecasting")

DEFAULT_DECOMPOSITION_PERIOD = 12


class MonthlyContinuityError(ValueError):
    """월별 관측의 중복 또는 누락 구간을 알림"""


def validate_consecutive_months(months: pd.PeriodIndex, *, error_message: str) -> None:
    """정렬된 월 기간의 누락 구간을 검사하고 첫 누락 범위를 예외 노트에 기록함"""
    gaps = np.flatnonzero(np.diff(months.asi8) > 1)
    if gaps.size == 0:
        return

    gap = int(gaps[0])
    first_missing = months[gap] + 1
    last_missing = months[gap + 1] - 1
    missing_range = str(first_missing) if first_missing == last_missing else f"{first_missing} to {last_missing}"
    error = MonthlyContinuityError(error_message)
    error.add_note(f"First missing month range {missing_range}")
    raise error


def validate_forecast_periods(periods_ahead: object) -> int:
    """예측 기간을 검사하고 양의 Python 정수로 반환함

    양의 Python 또는 NumPy 정수를 개월 수로 받으며 잘못된 값에는
    `ValueError`를 발생시킴
    """
    return validate_integer_count(periods_ahead, parameter_name="periods_ahead")


def validate_distinct_time_series_columns(date_col: str, value_col: str) -> None:
    """날짜 열과 관측값 열에 같은 이름을 지정하면 ValueError를 발생시킴"""
    if date_col == value_col:
        raise ValueError("date_col and value_col must differ.")


def _validate_time_series_columns(df: pd.DataFrame, date_col: str, value_col: str) -> None:
    """시계열에서 서로 다른 날짜 열과 관측값 열이 각각 한 번 있는지 확인함"""
    validate_distinct_time_series_columns(date_col, value_col)
    for column in (date_col, value_col):
        column_count = int((df.columns == column).sum())
        if column_count == 0:
            raise ValueError(f"Required column {column!r} is missing.")
        if column_count > 1:
            raise ValueError(f"Required column {column!r} is duplicated.")


def _sort_time_series_by_date(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """입력 사본의 날짜 열을 변환하고 결측을 검사한 뒤 날짜 순서대로 정렬함"""
    temp = df.copy()
    try:
        dates = pd.to_datetime(temp[date_col])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Could not convert date column {date_col!r} to datetime values.") from exc
    if dates.isna().any():
        raise ValueError(f"Date column {date_col!r} must contain a date for every observation.")
    temp[date_col] = dates
    return temp.sort_values(date_col)


def _validate_regular_time_series_dates(df: pd.DataFrame, date_col: str) -> None:
    """중복 날짜와 추론할 수 없는 날짜 간격을 거부함"""
    dates = pd.DatetimeIndex(df[date_col])
    if dates.has_duplicates:
        raise ValueError(f"Date column {date_col!r} must contain one observation per date.")
    if len(dates) >= 3 and pd.infer_freq(dates) is None:
        raise ValueError(f"Date column {date_col!r} must have a regular interval between observations.")


def _as_float_time_series(df: pd.DataFrame, value_col: str) -> pd.Series:
    """관측값 열을 인덱스를 유지한 실수 시계열로 변환함"""
    try:
        values = df[value_col]
        if not contains_complex_values(values):
            return values.astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Could not convert value column {value_col!r} to floating-point values.") from exc
    raise ValueError(f"Value column {value_col!r} must contain real numbers.")


class ForecastResult(NamedTuple):
    """시계열 예측값, RMSE 기반 근사 예측 구간 및 추세 방향을 저장함

    마지막 관측값과 마지막 예측값의 대소에 따라 `trend_direction`은 `UPWARD`, `DOWNWARD`, `FLAT` 중 하나임
    마지막 관측값 또는 예측값이 비유한 경우 `trend_direction`은 `N/A`임
    """

    historical_series: pd.DataFrame
    forecast_series: pd.DataFrame
    mape: float  # 평균 절대 백분율 오차
    rmse: float  # 평균 제곱근 오차
    trend_direction: str


class TimeSeriesForecaster:
    """Holt-Winters 지수평활 및 가법 분해를 적용하여 매출 및 수요 지표를 예측함"""

    @classmethod
    def decompose_series(
        cls,
        df: pd.DataFrame,
        date_col: str = "period",
        value_col: str = "mrr",
        period: int | np.integer = DEFAULT_DECOMPOSITION_PERIOD,
        *,
        output_date_col: str | None = None,
    ) -> pd.DataFrame:
        """시계열을 추세, 계절성, 잔차 요소로 분해함

        `date_col`과 `value_col`은 서로 다른 이름으로 입력에 각각 한 번 있어야 함
        `date_col`에는 모든 관측의 날짜가 있어야 함
        날짜는 중복될 수 없고 관측 간격은 규칙적이어야 함 날짜 간격을 추론할 수 없는 시계열에는 `ValueError`를 발생시킴
        `value_col`의 관측값은 실수로 변환할 수 있어야 하며 복소수에는 `ValueError`를 발생시킴
        `period`는 2 이상의 Python 또는 NumPy 정수이며 달 수가 아닌 계절 주기의 관측 개수를 의미함
        관측 수가 요청 주기의 두 배보다 적으면 실제 주기를 `max(2, 관측 수 // 2)`로 낮춤
        두 개의 최소 주기를 만들 수 없도록 관측이 4개보다 적으면 `ValueError`를 발생시킴
        반환 DataFrame의 `attrs`에는 `requested_decomposition_period`와 `decomposition_period`를 기록함
        결과의 날짜 열에는 `output_date_col`을 사용하며 생략하면 `date_col`의 이름을 사용함
        날짜 출력 이름은 `observed`, `trend`, `seasonal`, `residual`과 달라야 함
        """
        _validate_time_series_columns(df, date_col, value_col)
        period = validate_integer_count(period, parameter_name="period")
        requested_period = period
        if output_date_col is not None and not isinstance(output_date_col, str):
            raise ValueError("output_date_col must be a string or None.")
        date_label = date_col if output_date_col is None else output_date_col
        component_columns = ("observed", "trend", "seasonal", "residual")
        if date_label in component_columns:
            raise ValueError(
                f"Date output column {date_label!r} conflicts with a decomposition component. "
                "Choose a distinct output_date_col."
            )
        temp = _sort_time_series_by_date(df, date_col)
        _validate_regular_time_series_dates(temp, date_col)
        temp = temp.set_index(date_col)
        if period < 2:
            raise ValueError("period must be at least 2 observations.")
        if len(temp) < 4:
            raise ValueError("Time series decomposition requires at least 4 observations.")

        # 계절성 분해에는 최소 2개 전체 주기 필요
        if len(temp) < period * 2:
            period = max(2, len(temp) // 2)

        series = _as_float_time_series(temp, value_col)
        res = seasonal_decompose(series, model="additive", period=period)

        components = (res.observed, res.trend, res.seasonal, res.resid)
        decomp_df = pd.DataFrame(dict(zip(component_columns, components, strict=True)))
        result = decomp_df.reset_index(names=output_date_col)
        result.attrs["requested_decomposition_period"] = requested_period
        result.attrs["decomposition_period"] = period
        return result

    @classmethod
    def forecast_metric(
        cls,
        df: pd.DataFrame,
        periods_ahead: int | np.integer = 3,
        date_col: str = "period",
        value_col: str = "mrr",
        *,
        fitted_col: str = "fitted_value",
        clip_lower_bound_at_zero: bool | np.bool_ = True,
        round_forecast: bool | np.bool_ = True,
    ) -> ForecastResult:
        """지정한 날짜 열과 관측값 열을 읽어 월별 예측값과 근사 예측 구간을 반환함

        `periods_ahead`는 양의 Python 또는 NumPy 정수로 받으며
        잘못된 값에는 모형 적합 전에 `ValueError`를 발생시킴
        `date_col`과 `value_col`은 서로 다른 이름으로 입력에 각각 한 번 있어야 함
        `date_col`에는 모든 관측의 날짜가 있어야 함
        각 관측은 서로 다른 연속된 달에 하나씩 있어야 하며 중복 월과 누락 월에는 `MonthlyContinuityError`를 발생시킴
        예측 날짜는 마지막 관측 시각에 각각 `DateOffset(months=i)`를 더해 만들며 대상 월에 같은 일이 없으면 그 월의 마지막 날짜를 사용함
        `value_col`의 관측값은 실수로 변환할 수 있어야 하며 복소수에는 `ValueError`를 발생시킴
        `historical_series`에는 날짜와 관측값에 이어 `fitted_col`에 모형 적합값을 담음
        `fitted_col`은 두 입력 열과 다른 문자열 이름으로 지정하며 기본값은 `fitted_value`임
        `clip_lower_bound_at_zero`는 불리언으로 받으며 기본값 `True`는 구간의 두 경계를 0 이상으로 제한함
        `round_forecast`는 `forecast_series`의 점 예측과 경계를 소수 둘째 자리로 반올림할지 정하며 기본값은 `True`임
        이 옵션은 `historical_series`의 적합값과 `mape`, `rmse`에 적용하지 않으며 이 세 결과는 항상 소수 둘째 자리로 반올림함
        추세 방향은 반올림 전 마지막 예측값과 마지막 관측값을 비교하며 `round_forecast`와 무관함
        유한한 마지막 관측값과 마지막 예측값은 각각 더 크면 `UPWARD`, 작으면 `DOWNWARD`, 같으면 `FLAT`으로 표시함
        마지막 관측값 또는 마지막 예측값이 비유한 경우 `trend_direction`은 `N/A`임
        모형 계산에 실패하면 유한한 직전 기간 대비 변화율의 평균을 사용하며 평균을 구할 수 없으면 마지막 관측값을 반복함
        대체 경로에서는 직전 관측값에 같은 변화율을 적용해 한 기간 앞 적합값을 구함
        직전 관측값이 없는 행의 적합값은 결측이며 표본 내 오차 계산에서 제외함
        유한한 마지막 관측값에서 시작한 대체 예측이 실수 범위를 넘으면 해당 기간을 담은 `ValueError`를 발생시킴
        """
        periods_ahead = validate_forecast_periods(periods_ahead)
        _validate_time_series_columns(df, date_col, value_col)
        if not isinstance(fitted_col, str):
            raise ValueError("fitted_col must be a string.")
        if fitted_col in (date_col, value_col):
            raise ValueError(f"fitted_col {fitted_col!r} must differ from date_col and value_col.")
        if not isinstance(clip_lower_bound_at_zero, (bool, np.bool_)):
            raise ValueError("clip_lower_bound_at_zero must be a boolean.")
        if not isinstance(round_forecast, (bool, np.bool_)):
            raise ValueError("round_forecast must be a boolean.")
        temp = _sort_time_series_by_date(df, date_col).reset_index(drop=True)
        monthly_dates = temp[date_col]
        if isinstance(monthly_dates.dtype, pd.DatetimeTZDtype):
            monthly_dates = monthly_dates.dt.tz_localize(None)
        months = pd.PeriodIndex(monthly_dates, freq="M")
        if months.has_duplicates:
            raise MonthlyContinuityError("Monthly observations must contain one observation per calendar month.")
        validate_consecutive_months(months, error_message="Monthly observations must contain consecutive months.")

        series = _as_float_time_series(temp, value_col)
        n = len(series)

        if n < 4:
            raise ValueError("Time series forecasting requires at least 4 historical periods.")

        # Holt-Winters 지수평활(가산 추세) 적합
        try:
            model = ExponentialSmoothing(series, trend="add", initialization_method="estimated")
            fitted_model = model.fit(smoothing_level=0.4, smoothing_trend=0.2)
            fitted_values = fitted_model.fittedvalues
            predictions = fitted_model.forecast(periods_ahead)
        except Exception:
            growth_rates = series.pct_change()
            finite_growth_rates = growth_rates[np.isfinite(growth_rates)]
            growth_rate = finite_growth_rates.mean()
            if not np.isfinite(growth_rate):
                growth_rate = 0.0
            growth_factor = 1.0 + float(growth_rate)
            forecast_value = float(series.iloc[-1])
            last_value_is_finite = isfinite(forecast_value)
            forecast_values: list[float] = []
            for step in range(1, periods_ahead + 1):
                forecast_value *= growth_factor
                if last_value_is_finite and not isfinite(forecast_value):
                    raise ValueError(f"Fallback forecast at step {step} exceeds the floating-point range.")
                forecast_values.append(forecast_value)
            predictions = pd.Series(forecast_values, dtype=float)
            fitted_values = series.shift(1) * growth_factor

        # 표본 내 오차 지표
        fitted_series = fitted_values
        if not isinstance(fitted_values, pd.Series):
            fitted_series = pd.Series(fitted_values, index=series.index)
        actual_for_errors, fitted_for_errors = series.align(fitted_series, join="inner")
        valid_residuals = (actual_for_errors - fitted_for_errors).notna()
        mape, rmse = _in_sample_error_metrics(
            actual_for_errors[valid_residuals].to_numpy(dtype=float),
            fitted_for_errors[valid_residuals].to_numpy(dtype=float),
        )

        # 미래 기간 날짜
        last_dt = temp[date_col].max()
        future_dates = [last_dt + pd.DateOffset(months=i) for i in range(1, periods_ahead + 1)]

        # 표본 내 RMSE 기반 근사 예측 구간을 계산함
        point_forecasts = predictions.to_numpy(dtype=float)
        lower_bound, upper_bound = _forecast_interval_bounds(point_forecasts, rmse)
        if clip_lower_bound_at_zero:
            lower_bound = np.maximum(0, lower_bound)
            upper_bound = np.maximum(0, upper_bound)
        if round_forecast:
            point_forecasts = _round_to_two_decimals(point_forecasts)
            lower_bound = _round_to_two_decimals(lower_bound)
            upper_bound = _round_to_two_decimals(upper_bound)
        forecast_df = pd.DataFrame(
            {
                "period": future_dates,
                "forecast_value": point_forecasts,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            }
        )

        hist_df = temp[[date_col, value_col]].copy()
        hist_df[fitted_col] = pd.Series(
            _round_to_two_decimals(fitted_series.to_numpy(dtype=float)), index=fitted_series.index
        )

        # 전체 추세 방향
        last_observation = float(series.iloc[-1])
        last_prediction = float(predictions.iloc[-1])
        if not isfinite(last_observation) or not isfinite(last_prediction):
            trend_direction = "N/A"
        elif last_prediction == last_observation:
            trend_direction = "FLAT"
        else:
            trend_direction = "UPWARD" if last_prediction > last_observation else "DOWNWARD"

        return ForecastResult(
            historical_series=hist_df,
            forecast_series=forecast_df,
            mape=round(mape, 2),
            rmse=round(rmse, 2),
            trend_direction=trend_direction,
        )


def _forecast_interval_bounds(point_forecasts: np.ndarray, rmse: float) -> tuple[np.ndarray, np.ndarray]:
    """점 예측과 표본 내 RMSE로 근사 예측 구간의 두 경계를 구함"""
    multiplier = 1.96
    radius = multiplier * rmse
    if isfinite(rmse) and not isfinite(radius):
        # 반경이 실수 범위를 넘으면 절반 단위에서 점 예측과 합산한 뒤 원래 단위로 복원함
        half_radius = (multiplier / 2.0) * rmse
        with np.errstate(over="ignore", under="ignore"):
            half_forecasts = point_forecasts * 0.5
            return (half_forecasts - half_radius) * 2.0, (half_forecasts + half_radius) * 2.0
    return point_forecasts - radius, point_forecasts + radius


def _round_to_two_decimals(values: np.ndarray) -> np.ndarray:
    """100배 중간 계산이 실수 범위에 드는 값만 소수 둘째 자리로 반올림함"""
    roundable = np.abs(values) < np.finfo(float).max / 100.0
    rounded = values.copy()
    rounded[roundable] = np.round(values[roundable], 2)
    return rounded


def _in_sample_error_metrics(actual: np.ndarray, fitted: np.ndarray) -> tuple[float, float]:
    """결측 잔차를 제외한 실제값과 적합값에서 표본 내 MAPE와 RMSE를 구함"""
    if actual.size == 0:
        return float("nan"), float("nan")

    finite_actual = np.isfinite(actual)
    finite_fitted = np.isfinite(fitted)
    finite_pairs = finite_actual & finite_fitted
    all_pairs_finite = bool(np.all(finite_pairs))
    if not all_pairs_finite:
        if np.any(finite_actual & (actual != 0.0) & ~finite_fitted):
            return float("inf"), float("inf")
        # 실제값이 무한대이면 백분율 오차가 결측이므로 MAPE 평균에서 제외함
        actual = actual[finite_pairs]
        fitted = fitted[finite_pairs]

    absolute_residuals, half_scaled_rows = absolute_regression_residuals(actual, fitted)
    mape = mape_pct_from_residuals(actual, absolute_residuals, half_scaled_rows)
    if mape is None:
        mape = float("nan")
    if not all_pairs_finite:
        return mape, float("inf")

    scaled_residuals, residual_exponent = scale_absolute_regression_residuals(absolute_residuals, half_scaled_rows)
    rmse = rmse_from_scaled_residuals(scaled_residuals, residual_exponent)
    return mape, rmse
