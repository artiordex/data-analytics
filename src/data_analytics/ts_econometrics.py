# =============================================================================
# 파일명: ts_econometrics.py
# 경로: src/data_analytics/ts_econometrics.py
# 목적: ADF/KPSS 정상성 검정 및 그랜저 인과성 시계열 계량 분석을 수행함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""고급 시계열 계량 분석 및 Granger 인과성 엔진

정상성 검정(ADF 및 KPSS), Granger 인과성 분석, 표본 외 예측 구간을 포함한 자동 ARIMA(p, d, q) 차수 선택을 구현함
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA, ARIMAResultsWrapper
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss

from data_analytics._numeric_validation import contains_complex_values, validate_integer_count

logger = logging.getLogger("data_analytics.ts_econometrics")

STATIONARITY_SIGNIFICANCE_LEVEL = 0.05
GRANGER_SIGNIFICANCE_LEVEL = 0.05
DEFAULT_GRANGER_MAX_LAGS = 3
DEFAULT_ARIMA_FORECAST_STEPS = 3
DEFAULT_ARIMA_P_RANGE = (0, 2)
DEFAULT_ARIMA_D_RANGE = (0, 1)
DEFAULT_ARIMA_Q_RANGE = (0, 2)
ARIMA_PREDICTION_INTERVAL_ALPHA = 0.05


@dataclass
class StationarityTestResult:
    """ADF 및 KPSS 검정 통계량과 정상성 판정을 저장함

    ADF/KPSS 통계량은 소수 넷째 자리, p값은 소수 다섯째 자리로 반환하며 판정은 반올림 전 값으로 계산함
    KPSS를 계산할 수 없으면 해당 통계량, p값, 판정을 None으로 반환함
    KPSS p값 보간 범위를 벗어나면 kpss_p_value_relation이 실제 p값과 반환 경곗값의 관계를 나타냄
    """
    series_name: str
    adf_statistic: float
    adf_p_value: float
    is_stationary_adf: bool
    kpss_statistic: float | None
    kpss_p_value: float | None
    is_stationary_kpss: bool | None
    conclusion: str
    kpss_p_value_relation: Literal["<", ">"] | None = None


@dataclass
class GrangerCausalityResult:
    """시차별 F-검정 결과와 반올림 전 p값을 저장함

    `lag_p_values`는 소수 넷째 자리 반올림 결과이고 `raw_lag_p_values`는 검정에서 얻은 원정밀도 값임
    최적 시차, 인과 판정과 요약은 원정밀도 p값으로 결정함
    """
    cause_var: str
    effect_var: str
    max_lags: int
    lag_p_values: dict[int, float]  # 소수 넷째 자리로 반올림한 시차별 p값
    is_causal: bool  # 최소 p값이 0.05 미만
    optimal_lag: int
    summary_text: str
    raw_lag_p_values: dict[int, float] | None = None


@dataclass
class AutoARIMAResult:
    """유한한 예측을 반환한 ARIMA 모형의 차수와 적합 결과를 저장함

    forecast_ci_lower와 forecast_ci_upper는 미래 관측값의 95% 예측 구간 경계임
    최적화기의 수렴 상태를 확인할 수 없으면 converged는 None임
    후보 탐색 결과를 얻지 못해 대체 모형을 사용하면 used_fallback은 True임
    """
    best_order: tuple[int, int, int]
    aic: float
    bic: float
    forecast_points: list[float]
    forecast_ci_lower: list[float]
    forecast_ci_upper: list[float]
    residual_mean: float
    residual_std: float
    converged: bool | None = None
    used_fallback: bool = False


def _prepare_real_observations(observations: pd.Series | pd.DataFrame, *, analysis_name: str) -> np.ndarray:
    """결측이 있는 행을 제외하고 관측값의 순서를 유지해 유한한 실수 배열로 변환함"""
    observations = observations.dropna()
    if observations.empty:
        return np.empty(observations.shape, dtype=float)
    if contains_complex_values(observations):
        raise ValueError(f"{analysis_name} observations must be real numbers.")
    try:
        values = observations.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Could not convert {analysis_name} observations to floating-point values.") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{analysis_name} observations must be finite.")
    return values


def _read_stationarity_statistics(result: Any) -> tuple[float, float]:
    """statsmodels의 튜플 또는 결과 객체에서 통계량과 p값을 읽음"""
    if isinstance(result, tuple):
        statistic, p_value = result[:2]
    else:
        statistic, p_value = result.statistic, result.pvalue
    return float(statistic), float(p_value)


def _kpss_p_value_relation(result: Any, statistic: float) -> Literal["<", ">"] | None:
    """반올림 전 통계량이 KPSS 보간표의 임계값 범위를 벗어났는지 확인함"""
    if isinstance(result, tuple):
        critical_values = result[3] if len(result) >= 4 else None
    else:
        critical_values = getattr(result, "critical_values", None)
    if not isinstance(critical_values, Mapping):
        return None

    lower_critical_value = critical_values.get("10%")
    upper_critical_value = critical_values.get("1%")
    if lower_critical_value is not None and statistic < lower_critical_value:
        return ">"
    if upper_critical_value is not None and statistic > upper_critical_value:
        return "<"
    return None


def validate_arima_order_bounds(bounds: Sequence[int], *, parameter_name: str) -> tuple[int, int]:
    """0 이상의 정수 하한과 상한을 받아 순서를 검사함"""
    shape_error = f"{parameter_name} must contain exactly two bounds."
    try:
        if len(bounds) != 2:
            raise ValueError(shape_error)
        lower, upper = bounds[0], bounds[1]
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError(shape_error) from exc
    lower = validate_integer_count(lower, parameter_name=f"{parameter_name} lower bound", allow_zero=True)
    upper = validate_integer_count(upper, parameter_name=f"{parameter_name} upper bound", allow_zero=True)
    if lower > upper:
        raise ValueError(f"{parameter_name} lower bound must be less than or equal to its upper bound.")
    return lower, upper


def _arima_order_range(bounds: tuple[int, int], *, parameter_name: str) -> range:
    """검사한 차수의 양 끝을 포함한 탐색 범위를 반환함"""
    lower, upper = validate_arima_order_bounds(bounds, parameter_name=parameter_name)
    return range(lower, upper + 1)


def _arima_forecast_result(
    fit: ARIMAResultsWrapper,
    order: tuple[int, int, int],
    forecast_steps: int,
    *,
    aic: float,
    round_forecast: bool,
    used_fallback: bool = False,
) -> AutoARIMAResult:
    """적합도와 요청한 예측 구간을 검증해 보고서 형식으로 반환함"""
    bic = float(fit.bic)
    if not np.isfinite((aic, bic)).all():
        raise ValueError("ARIMA fit must produce finite AIC and BIC values.")

    forecast = fit.get_forecast(steps=forecast_steps)
    points = np.asarray(forecast.predicted_mean, dtype=float)
    intervals = np.asarray(forecast.conf_int(alpha=ARIMA_PREDICTION_INTERVAL_ALPHA), dtype=float)
    if points.shape != (forecast_steps,) or intervals.shape != (forecast_steps, 2):
        raise ValueError("ARIMA forecast must contain a point and interval for each requested step.")
    if not np.isfinite(points).all() or not np.isfinite(intervals).all():
        raise ValueError("ARIMA forecast points and interval bounds must be finite.")
    lower, upper = intervals.T
    if np.any(lower > upper):
        raise ValueError("ARIMA forecast interval bounds are out of order.")

    residuals = fit.resid
    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals))
    if not np.isfinite((residual_mean, residual_std)).all():
        raise ValueError("ARIMA fit must produce finite residual statistics.")

    optimizer_result = getattr(fit, "mle_retvals", None)
    converged = optimizer_result.get("converged") if isinstance(optimizer_result, Mapping) else None
    if round_forecast:
        forecast_points = [round(float(value), 2) for value in points]
        forecast_ci_lower = [round(float(value), 2) for value in lower]
        forecast_ci_upper = [round(float(value), 2) for value in upper]
    else:
        forecast_points = points.tolist()
        forecast_ci_lower = lower.tolist()
        forecast_ci_upper = upper.tolist()
    return AutoARIMAResult(
        best_order=order,
        aic=round(aic, 2),
        bic=round(bic, 2),
        forecast_points=forecast_points,
        forecast_ci_lower=forecast_ci_lower,
        forecast_ci_upper=forecast_ci_upper,
        residual_mean=round(residual_mean, 4),
        residual_std=round(residual_std, 2),
        converged=bool(converged) if isinstance(converged, (bool, np.bool_)) else None,
        used_fallback=used_fallback,
    )


class TimeSeriesEconometricsEngine:
    """시계열의 정상성 검정, 선행-후행 인과성 검정 및 자동 시계열 예측을 수행함"""

    @classmethod
    def test_stationarity(
        cls,
        series: pd.Series,
        series_name: str = "metric",
    ) -> StationarityTestResult:
        """ADF와 KPSS 검정으로 시계열의 정상성을 평가함

        결측 행을 제외한 뒤 유한한 실수 관측값이 10개 이상 필요함
        무한대, 복소수 또는 실수로 변환할 수 없는 값은 오류로 거부함
        Series 인덱스로 주기를 보정하거나 누락 기간을 채우지 않으며 남은 입력 순서로 검정함
        ADF의 통계량 또는 p값이 유효하지 않으면 ValueError를 발생시킴
        ADF 계산 예외는 호출자에게 전달함 KPSS 계산 예외 또는 유효하지 않은 결과는 KPSS 통계량, p값, 판정을 None으로 반환함
        """
        clean = _prepare_real_observations(series, analysis_name="Stationarity test")
        if len(clean) < 10:
            raise ValueError("Time series too short for unit root test (min 10 points).")

        # ADF의 귀무가설은 단위근 존재임
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_res = adfuller(clean, autolag="AIC")
            adf_stat, adf_p = _read_stationarity_statistics(adf_res)
        if not np.isfinite(adf_stat):
            raise ValueError("ADF test must produce a finite statistic.")
        if not 0.0 <= adf_p <= 1.0:
            raise ValueError("ADF test p-value must be finite and between 0 and 1.")
        is_stat_adf = bool(adf_p < STATIONARITY_SIGNIFICANCE_LEVEL)

        # KPSS의 regression="c"는 수준 정상성을 귀무가설로 검정함
        kpss_statistic: float | None = None
        kpss_p_value: float | None = None
        is_stat_kpss: bool | None = None
        kpss_p_value_relation: Literal["<", ">"] | None = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                kpss_res = kpss(clean, regression="c", nlags="auto")
                kpss_stat, kpss_p = _read_stationarity_statistics(kpss_res)
            except Exception:
                logger.debug("KPSS test failed for %s", series_name, exc_info=True)
            else:
                if np.isfinite(kpss_stat) and 0.0 <= kpss_p <= 1.0:
                    kpss_statistic = round(kpss_stat, 4)
                    kpss_p_value = round(kpss_p, 5)
                    is_stat_kpss = bool(kpss_p >= STATIONARITY_SIGNIFICANCE_LEVEL)
                    kpss_p_value_relation = _kpss_p_value_relation(kpss_res, kpss_stat)

        adf_decision = "단위근 귀무가설 기각" if is_stat_adf else "단위근 귀무가설 기각 근거 부족"
        if is_stat_kpss is None:
            conclusion = f"'{series_name}'의 ADF 판정은 {adf_decision}입니다. KPSS는 검정 불가입니다."
        elif is_stat_adf and is_stat_kpss:
            conclusion = f"'{series_name}'은 정상 시계열(Stationary)입니다. 평균과 분산이 안정적입니다."
        elif not is_stat_adf and not is_stat_kpss:
            conclusion = f"'{series_name}'은 비정상 시계열(Non-Stationary)입니다. 차분(Differencing)이 필수적입니다."
        else:
            kpss_decision = "수준 정상성 귀무가설 기각 근거 부족" if is_stat_kpss else "수준 정상성 귀무가설 기각"
            conclusion = (
                f"'{series_name}'의 정상성에 대한 두 검정의 해석이 엇갈립니다. "
                f"ADF 판정은 {adf_decision}이며 KPSS 판정은 {kpss_decision}입니다."
            )

        return StationarityTestResult(
            series_name=series_name,
            adf_statistic=round(adf_stat, 4),
            adf_p_value=round(adf_p, 5),
            is_stationary_adf=is_stat_adf,
            kpss_statistic=kpss_statistic,
            kpss_p_value=kpss_p_value,
            is_stationary_kpss=is_stat_kpss,
            conclusion=conclusion,
            kpss_p_value_relation=kpss_p_value_relation,
        )

    @classmethod
    def test_granger_causality(
        cls,
        cause_series: pd.Series,
        effect_series: pd.Series,
        cause_name: str = "Cause_X",
        effect_name: str = "Effect_Y",
        max_lags: int = DEFAULT_GRANGER_MAX_LAGS,
    ) -> GrangerCausalityResult:
        """Y의 과거 값을 고려한 뒤 X의 과거 값에 추가 예측 정보가 있는지 검정함

        두 시계열을 Pandas 인덱스에 맞춰 짝짓고 양쪽에 결측이 없는 관측 쌍을 사용함
        결측 행은 제외하지만 무한대, 복소수 또는 실수 변환 불가 값은 오류로 거부함
        결측을 제외한 유한한 실수 관측 쌍이 5개 이상 필요함
        `max_lags`는 양의 정수이며 관측 쌍 수에 따라 줄어들 수 있음
        결측 쌍을 제외한 뒤에는 누락된 시점 간격을 보간하거나 복원하지 않음
        입력 검증 오류는 ValueError로 발생하며 Granger 검정 라이브러리의 실행 예외는 재포장하지 않고 호출자에게 전달함
        """
        max_lags = validate_integer_count(max_lags, parameter_name="max_lags")
        observations = pd.DataFrame({"effect": effect_series, "cause": cause_series})
        clean = _prepare_real_observations(observations, analysis_name="Granger test")
        pair_count = len(clean)
        # 1시차로 한 쌍을 잃고 회귀 계수 세 개를 추정한 뒤 잔차 자유도가 남아야 함
        min_pairs = 5
        if pair_count < min_pairs:
            raise ValueError(
                f"Granger test requires at least {min_pairs} paired observations for lag 1 (got {pair_count})."
            )
        if pair_count < (max_lags * 3 + 5):
            max_lags = max(1, pair_count // 4)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # grangercausalitytests 입력 형식은 [Y, X]
            res = grangercausalitytests(clean, maxlag=max_lags)

        raw_lag_p_values: dict[int, float] = {}
        for lag, lag_result in res.items():
            p_value = float(lag_result[0]["params_ftest"][1])
            if not 0.0 <= p_value <= 1.0:
                raise ValueError(f"Granger F-test p-value at lag {lag} must be finite and between 0 and 1.")
            raw_lag_p_values[lag] = p_value

        optimal_lag = min(raw_lag_p_values, key=raw_lag_p_values.__getitem__)
        min_p = raw_lag_p_values[optimal_lag]
        is_causal = min_p < GRANGER_SIGNIFICANCE_LEVEL
        lag_p_values = {lag: round(p_value, 4) for lag, p_value in raw_lag_p_values.items()}
        displayed_min_p = f"{min_p:.4f}"
        if is_causal and lag_p_values[optimal_lag] >= GRANGER_SIGNIFICANCE_LEVEL:
            displayed_min_p = str(min_p)

        if is_causal:
            summary = (
                f"그랜저 인과관계 검정에서 '{effect_name}'의 과거 값을 고려한 결과, "
                f"'{cause_name}'의 과거 값에 추가 예측 정보가 있다는 통계적 근거가 확인됐습니다 "
                f"(최적 시차 Lag {optimal_lag}, p={displayed_min_p} < {GRANGER_SIGNIFICANCE_LEVEL})."
            )
        else:
            summary = (
                f"검정한 시차 범위(1~{max_lags})에서 '{cause_name}'의 과거 값이 "
                f"'{effect_name}'의 예측에 추가 정보를 제공한다는 통계적 근거가 부족합니다 "
                f"(최소 p={displayed_min_p} >= {GRANGER_SIGNIFICANCE_LEVEL})."
            )

        return GrangerCausalityResult(
            cause_var=cause_name,
            effect_var=effect_name,
            max_lags=max_lags,
            lag_p_values=lag_p_values,
            is_causal=is_causal,
            optimal_lag=optimal_lag,
            summary_text=summary,
            raw_lag_p_values=raw_lag_p_values,
        )

    @classmethod
    def fit_auto_arima(
        cls,
        series: pd.Series,
        forecast_steps: int = DEFAULT_ARIMA_FORECAST_STEPS,
        p_range: tuple[int, int] = DEFAULT_ARIMA_P_RANGE,
        d_range: tuple[int, int] = DEFAULT_ARIMA_D_RANGE,
        q_range: tuple[int, int] = DEFAULT_ARIMA_Q_RANGE,
        *,
        round_forecast: bool | np.bool_ = True,
    ) -> AutoARIMAResult:
        """유효한 예측을 만든 ARIMA 후보 중 AIC가 가장 낮은 차수를 선택함

        `forecast_steps`는 양의 정수이며 각 차수 범위의 하한과 상한은 0 이상의 정수임
        하한은 상한 이하이며 차수 탐색에 두 끝값을 포함함
        `round_forecast`는 점예측과 구간 경계를 소수 둘째 자리로 반올림할지 정하며 기본값은 True임
        AIC와 BIC는 항상 소수 둘째 자리, 잔차 평균은 넷째 자리, 잔차 표준편차는 둘째 자리로 반올림함
        결측을 제외한 관측값은 유한한 실수로 변환할 수 있어야 하며 한 개 이상 필요함
        결측 행은 입력 순서를 유지하며 제외하고 Series 인덱스로 주기나 누락 기간을 복원하지 않음 반환 예측에는 날짜 인덱스가 없음
        AIC가 같으면 p, d, q 오름차순으로 먼저 순회한 유효 후보를 유지함
        후보 적합, AIC 검사 또는 예측 결과 구성 예외는 debug 로그를 남기고 해당 후보를 건너뜀 유한하지 않은 AIC도 건너뜀
        유효한 예측을 만든 후보가 없으면 ARIMA(1, 0, 0)를 대체 모형으로 적합함
        대체 모형 적합 또는 결과 구성 예외는 단계 정보를 예외 노트에 추가하고 호출자에게 다시 발생시킴
        """
        forecast_steps = validate_integer_count(forecast_steps, parameter_name="forecast_steps")
        p_orders = _arima_order_range(p_range, parameter_name="p_range")
        d_orders = _arima_order_range(d_range, parameter_name="d_range")
        q_orders = _arima_order_range(q_range, parameter_name="q_range")
        if not isinstance(round_forecast, (bool, np.bool_)):
            raise ValueError("round_forecast must be a boolean.")
        round_forecast = bool(round_forecast)

        clean = _prepare_real_observations(series, analysis_name="ARIMA")
        if clean.size == 0:
            raise ValueError("ARIMA requires at least one observation after dropping missing values.")

        best_aic = float("inf")
        best_result = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for p in p_orders:
                for d in d_orders:
                    for q in q_orders:
                        order = (p, d, q)
                        try:
                            fit = ARIMA(clean, order=order).fit()
                            aic = float(fit.aic)
                            if not np.isfinite(aic):
                                logger.debug("Skipping ARIMA candidate %s with non-finite AIC", order)
                                continue
                            if aic >= best_aic:
                                continue
                            result = _arima_forecast_result(
                                fit, order, forecast_steps, aic=aic, round_forecast=round_forecast
                            )
                        except Exception as exc:
                            logger.debug("Skipping ARIMA candidate %s after %s", order, type(exc).__name__)
                            continue
                        best_aic, best_result = aic, result

        if best_result is not None:
            return best_result

        fallback_order = (1, 0, 0)
        try:
            fallback_fit = ARIMA(clean, order=fallback_order).fit()
        except Exception as exc:
            exc.add_note(f"Fitting fallback ARIMA{fallback_order}")
            raise

        try:
            return _arima_forecast_result(
                fallback_fit,
                fallback_order,
                forecast_steps,
                aic=float(fallback_fit.aic),
                round_forecast=round_forecast,
                used_fallback=True,
            )
        except Exception as exc:
            exc.add_note(f"Preparing forecast result from fallback ARIMA{fallback_order}")
            raise
