# =============================================================================
# 파일명: forecasting.py
# 경로: src/data_analytics/forecasting.py
# 목적: 시계열 분해 및 매출 예측 모델링을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""시계열 분해 및 매출 예측 엔진"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

logger = logging.getLogger("data_analytics.forecasting")


class ForecastResult(NamedTuple):
    """지수평활 기반 시계열 예측치, 상/하한 신뢰구간 및 추세 방향을 저장함"""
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
        period: int = 12,
    ) -> pd.DataFrame:
        """시계열을 추세, 계절성, 잔차 요소로 분해함"""
        temp = df.copy()
        temp[date_col] = pd.to_datetime(temp[date_col])
        temp = temp.sort_values(date_col).set_index(date_col)

        # 계절성 분해에는 최소 2개 전체 주기 필요
        if len(temp) < period * 2:
            period = max(2, len(temp) // 2)

        res = seasonal_decompose(temp[value_col], model="additive", period=period)

        decomp_df = pd.DataFrame(
            {
                "observed": res.observed,
                "trend": res.trend,
                "seasonal": res.seasonal,
                "residual": res.resid,
            }
        ).reset_index()

        return decomp_df

    @classmethod
    def forecast_metric(
        cls,
        df: pd.DataFrame,
        periods_ahead: int = 3,
        date_col: str = "period",
        value_col: str = "mrr",
    ) -> ForecastResult:
        """지수 평활 모형을 적합하고 신뢰구간과 함께 미래 값을 예측함"""
        temp = df.copy()
        temp[date_col] = pd.to_datetime(temp[date_col])
        temp = temp.sort_values(date_col).reset_index(drop=True)

        series = temp[value_col].astype(float)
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
            # 단순 이동평균 추세로 대체
            growth_rate = series.pct_change().dropna().mean()
            last_val = series.iloc[-1]
            predictions = pd.Series([last_val * ((1 + growth_rate) ** i) for i in range(1, periods_ahead + 1)])
            fitted_values = series.shift(1).bfill()

        # 표본 내 오차 지표
        errors = (series - fitted_values).dropna()
        rmse = float(np.sqrt(np.mean(errors**2)))
        mape = float(np.mean(np.abs(errors / series.replace(0, np.nan)).dropna()) * 100.0)

        # 미래 기간 날짜
        last_dt = temp[date_col].max()
        future_dates = [last_dt + pd.DateOffset(months=i) for i in range(1, periods_ahead + 1)]

        # 95% 신뢰구간(+/- 1.96 * RMSE)
        forecast_df = pd.DataFrame(
            {
                "period": future_dates,
                "forecast_value": np.round(predictions.to_numpy(dtype=float), 2),
                "lower_bound": np.round(np.maximum(0, predictions.to_numpy(dtype=float) - (1.96 * rmse)), 2),
                "upper_bound": np.round(predictions.to_numpy(dtype=float) + (1.96 * rmse), 2),
            }
        )

        hist_df = temp[[date_col, value_col]].copy()
        hist_df["fitted_value"] = np.round(fitted_values, 2)

        # 전체 추세 방향
        trend_direction = "UPWARD" if predictions.iloc[-1] > series.iloc[-1] else "DOWNWARD"

        return ForecastResult(
            historical_series=hist_df,
            forecast_series=forecast_df,
            mape=round(mape, 2),
            rmse=round(rmse, 2),
            trend_direction=trend_direction,
        )
