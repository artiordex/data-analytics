# =============================================================================
# 파일명: ts_econometrics.py
# 경로: src/data_analytics/ts_econometrics.py
# 목적: ADF/KPSS 정상성 검정 및 그랜저 인과성 시계열 계량 분석을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Advanced Time-Series Econometrics & Granger Causality Engine.

Implements stationarity testing (ADF & KPSS), Granger Causality analysis,
and automated ARIMA (p, d, q) order selection with out-of-sample confidence intervals.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss

logger = logging.getLogger("data_analytics.ts_econometrics")


@dataclass
class StationarityTestResult:
    """ADF 및 KPSS 단위근 검정 통계량과 정상성 판정 결과를 저장함."""
    series_name: str
    adf_statistic: float
    adf_p_value: float
    is_stationary_adf: bool
    kpss_statistic: float
    kpss_p_value: float
    is_stationary_kpss: bool
    conclusion: str


@dataclass
class GrangerCausalityResult:
    """시차별 F-검정 기반 그랜저 인과관계 분석 결과를 저장함."""
    cause_var: str
    effect_var: str
    max_lags: int
    lag_p_values: dict[int, float]  # lag -> p-value
    is_causal: bool  # min p-value < 0.05
    optimal_lag: int
    summary_text: str


@dataclass
class AutoARIMAResult:
    """AIC/BIC 정보 기준에 기반한 최적 ARIMA 차수 및 적합 결과를 저장함."""
    best_order: tuple[int, int, int]
    aic: float
    bic: float
    forecast_points: list[float]
    forecast_ci_lower: list[float]
    forecast_ci_upper: list[float]
    residual_mean: float
    residual_std: float


class TimeSeriesEconometricsEngine:
    """시계열의 정상성 검정, 선행-후행 인과성 검정 및 자동 시계열 예측을 수행함."""

    @classmethod
    def test_stationarity(
        cls,
        series: pd.Series,
        series_name: str = "metric",
    ) -> StationarityTestResult:
        """Runs Augmented Dickey-Fuller (ADF) and KPSS unit root stationarity tests."""
        clean = series.dropna().values.astype(float)
        if len(clean) < 10:
            raise ValueError("Time series too short for unit root test (min 10 points).")

        # 1. ADF Test (H0: unit root present / non-stationary)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_res = adfuller(clean, autolag="AIC")
            adf_stat = float(adf_res[0])
            adf_p = float(adf_res[1])
        is_stat_adf = bool(adf_p < 0.05)

        # 2. KPSS Test (H0: trend stationary)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                kpss_stat, kpss_p, _, _ = kpss(clean, regression="c", nlags="auto")
                is_stat_kpss = bool(kpss_p >= 0.05)
            except Exception:
                kpss_stat, kpss_p, is_stat_kpss = 0.0, 1.0, True

        if is_stat_adf and is_stat_kpss:
            conclusion = f"'{series_name}'은 정상 시계열(Stationary)입니다. 평균과 분산이 안정적입니다."
        elif not is_stat_adf and not is_stat_kpss:
            conclusion = f"'{series_name}'은 비정상 시계열(Non-Stationary)입니다. 차분(Differencing)이 필수적입니다."
        elif not is_stat_adf and is_stat_kpss:
            conclusion = f"'{series_name}'은 단위근(Unit Root) 존재로 인한 비정상성이 의심됩니다 (차분 권장)."
        else:
            conclusion = f"'{series_name}'은 추세 정상성(Trend Stationary)을 가집니다."

        return StationarityTestResult(
            series_name=series_name,
            adf_statistic=round(float(adf_stat), 4),
            adf_p_value=round(float(adf_p), 5),
            is_stationary_adf=is_stat_adf,
            kpss_statistic=round(float(kpss_stat), 4),
            kpss_p_value=round(float(kpss_p), 5),
            is_stationary_kpss=is_stat_kpss,
            conclusion=conclusion,
        )

    @classmethod
    def test_granger_causality(
        cls,
        cause_series: pd.Series,
        effect_series: pd.Series,
        cause_name: str = "Cause_X",
        effect_name: str = "Effect_Y",
        max_lags: int = 3,
    ) -> GrangerCausalityResult:
        """Tests whether past values of X provide statistically significant predictive information about Y."""
        df = pd.DataFrame({"effect": effect_series, "cause": cause_series}).dropna()
        if len(df) < (max_lags * 3 + 5):
            max_lags = max(1, len(df) // 4)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # grangercausalitytests expects [Y, X]
            res = grangercausalitytests(df[["effect", "cause"]], maxlag=max_lags)

        lag_pvals: dict[int, float] = {}
        for lag, tests in res.items():
            # Extract F-test p-value (params_ftest)
            f_p = float(tests[0]["params_ftest"][1])
            lag_pvals[lag] = round(f_p, 4)

        min_p = min(lag_pvals.values())
        optimal_lag = min(lag_pvals, key=lambda k: lag_pvals[k])
        is_causal = min_p < 0.05

        if is_causal:
            summary = (
                f"'{cause_name}'은 '{effect_name}'에 대해 그랜저 인과관계(Granger Causality)를 가집니다 "
                f"(최적 시차 Lag {optimal_lag}, p={min_p:.4f} < 0.05). 선행 지표로 활용 가능합니다."
            )
        else:
            summary = (
                f"'{cause_name}'은 '{effect_name}'에 대해 유의미한 그랜저 인과관계를 나타내지 않았습니다 "
                f"(최소 p={min_p:.4f} >= 0.05). 단순 상관관계일 가능성이 높습니다."
            )

        return GrangerCausalityResult(
            cause_var=cause_name,
            effect_var=effect_name,
            max_lags=max_lags,
            lag_p_values=lag_pvals,
            is_causal=is_causal,
            optimal_lag=optimal_lag,
            summary_text=summary,
        )

    @classmethod
    def fit_auto_arima(
        cls,
        series: pd.Series,
        forecast_steps: int = 3,
        p_range: tuple[int, int] = (0, 2),
        d_range: tuple[int, int] = (0, 1),
        q_range: tuple[int, int] = (0, 2),
    ) -> AutoARIMAResult:
        """Grid-searches over ARIMA(p, d, q) orders to find minimum AIC/BIC model."""
        clean = series.dropna().values.astype(float)
        best_aic = float("inf")
        best_order = (1, 1, 1)
        best_model_fit = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for p in range(p_range[0], p_range[1] + 1):
                for d in range(d_range[0], d_range[1] + 1):
                    for q in range(q_range[0], q_range[1] + 1):
                        try:
                            model = ARIMA(clean, order=(p, d, q))
                            fit = model.fit()
                            if fit.aic < best_aic:
                                best_aic = fit.aic
                                best_order = (p, d, q)
                                best_model_fit = fit
                        except Exception:
                            continue

        if best_model_fit is None:
            # Fallback
            model = ARIMA(clean, order=(1, 0, 0))
            best_model_fit = model.fit()
            best_order = (1, 0, 0)
            best_aic = best_model_fit.aic

        # Out of sample forecast
        fc_res = best_model_fit.get_forecast(steps=forecast_steps)
        fc_mean = fc_res.predicted_mean.tolist()
        ci = fc_res.conf_int(alpha=0.05)

        ci_lower = [float(row[0]) for row in ci]
        ci_upper = [float(row[1]) for row in ci]

        resid = best_model_fit.resid
        res_mean = float(np.mean(resid))
        res_std = float(np.std(resid))

        return AutoARIMAResult(
            best_order=best_order,
            aic=round(float(best_aic), 2),
            bic=round(float(best_model_fit.bic), 2),
            forecast_points=[round(float(v), 2) for v in fc_mean],
            forecast_ci_lower=[round(v, 2) for v in ci_lower],
            forecast_ci_upper=[round(v, 2) for v in ci_upper],
            residual_mean=round(res_mean, 4),
            residual_std=round(res_std, 2),
        )
