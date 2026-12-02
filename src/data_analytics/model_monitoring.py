# =============================================================================
# 파일명: model_monitoring.py
# 경로: src/data_analytics/model_monitoring.py
# 목적: 지연된 정답을 사용해 분류·회귀 모델의 시간별 성능과 보정을 감시함
# 작성자: AI전략팀
# 작성일: 2026-10-01
# 수정일: 2026-12-02
# =============================================================================

"""실제 정답 유입 후 예측 품질, 분류 확률 보정 및 기간별 성능을 감시함"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeGuard

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data_analytics._numeric_validation import contains_complex_values
from data_analytics._regression_metrics import (
    absolute_regression_residuals,
    mae_from_scaled_residuals,
    mape_pct_from_residuals,
    rmse_from_scaled_residuals,
    scale_absolute_regression_residuals,
    wape_pct_from_scaled_residuals,
)


DEFAULT_MIN_CURRENT_SAMPLES = 100
DEFAULT_MIN_GROUP_SAMPLES = 30
DEFAULT_CLASSIFICATION_THRESHOLD = 0.5
DEFAULT_CALIBRATION_BINS = 10
DEFAULT_ROC_AUC_DROP_THRESHOLD = 0.05
DEFAULT_BRIER_SCORE_INCREASE_THRESHOLD = 0.02
DEFAULT_ECE_INCREASE_THRESHOLD = 0.02
DEFAULT_MAE_INCREASE_THRESHOLD_PCT = 20.0
DEFAULT_RMSE_INCREASE_THRESHOLD_PCT = 20.0

_GROUP_METADATA_COLUMNS = ("n_samples", "status")
_CALIBRATION_BIN_COLUMNS = (
    "bin",
    "lower_probability",
    "upper_probability",
    "count",
    "mean_predicted_probability",
    "observed_positive_rate",
    "absolute_calibration_error",
)


@dataclass(frozen=True)
class BinaryClassificationMetrics:
    """이진 분류 예측 성능, 임계값 지표와 확률 보정 결과"""

    n_samples: int
    positive_rate: float
    threshold: float
    roc_auc: float | None
    average_precision: float | None
    brier_score: float
    log_loss: float
    precision: float
    recall: float
    f1: float
    expected_calibration_error: float
    maximum_calibration_error: float
    calibration_bins: pd.DataFrame


@dataclass(frozen=True)
class RegressionMetrics:
    """회귀 예측의 절대·제곱 오차 및 결정계수"""

    n_samples: int
    mae: float
    rmse: float
    mape_pct: float | None
    wape_pct: float | None
    r_squared: float | None


@dataclass(frozen=True)
class BinaryPerformanceComparison:
    """기준 기간과 현재 기간의 분류 성능 차이와 경고

    `metric_deltas`는 각 지표의 현재값에서 기준값을 뺀 부호 있는 차이이며 비율 지표는 비율 단위를 유지함
    """

    reference: BinaryClassificationMetrics
    current: BinaryClassificationMetrics
    metric_deltas: dict[str, float | None]
    status: str
    alerts: list[str]


@dataclass(frozen=True)
class RegressionPerformanceComparison:
    """기준 기간과 현재 기간의 회귀 성능 차이와 경고

    `relative_deltas_pct`에는 MAE와 RMSE의 상대 변화율을 각각 `mae`, `rmse` 키로 보관함
    값은 `(현재 오차 - 기준 오차) / abs(기준 오차) * 100`이며 기준 오차가 0이면 두 오차가 모두 0일 때 0, 현재 오차가 양수일 때 양의 무한대임 양의 비영 기준값에서도 상대 변화율 계산이 부동소수점 범위를 넘으면 양의 무한대가 될 수 있음
    Python API와 변화 CSV는 양의 무한대를 숫자 `inf`로 보관하며 CLI 상대 변화 표와 경고 메시지는 `∞`로 표시함
    표본이 부족해도 두 기간의 지표와 상대 변화율은 보관하며 상태만 `INSUFFICIENT_DATA`로 설정하고 경고는 비움
    """

    reference: RegressionMetrics
    current: RegressionMetrics
    relative_deltas_pct: dict[str, float | None]
    status: str
    alerts: list[str]


class DegradationThresholdError(ValueError):
    """유효하지 않은 성능 저하 임계값의 Python 인수명을 제공하는 오류임"""

    def __init__(self, argument_name: str) -> None:
        super().__init__("Degradation thresholds must be non-negative.")
        self.argument_name = argument_name
        self.add_note(f"{argument_name} must be finite and non-negative.")


class _MonitorOptionError(ValueError):
    """모니터 비교 설정 오류의 Python 인수명을 보존함"""

    def __init__(self, argument_name: str, message: str) -> None:
        super().__init__(message)
        self.argument_name = argument_name


class ModelMonitoringEngine:
    """분류·회귀 모델 성능을 평가하고 기준 기간 대비 저하를 표시함"""

    @staticmethod
    def evaluate_binary_predictions(
        actual: Sequence[int | bool] | np.ndarray,
        probability: Sequence[float] | np.ndarray,
        *,
        threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
        calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    ) -> BinaryClassificationMetrics:
        """이진 분류의 성능과 균등 너비 calibration bin 통계를 계산함

        `actual`과 `probability`는 길이가 같은 비어 있지 않은 1차원 벡터이며 라벨은 0 또는 1, 확률은 유한한 0부터 1까지의 값이어야 함
        `threshold`는 불리언이 아닌 유한한 Python 또는 NumPy 수치 스칼라(정수형 포함)이며 0부터 1까지의 값을 받음 `calibration_bins`는 양의 Python 또는 NumPy 정수이며 불리언과 실수는 거부함
        한 클래스만 포함된 입력에서는 `roc_auc`와 `average_precision`을 계산할 수 없어 두 필드를 `None`으로 반환함 다른 지표와 보정 구간은 계속 계산함
        반환된 `calibration_bins`에는 표본이 있는 구간만 포함하며 `bin` 번호는 0부터 시작함 확률 평균, 관측 양성 비율, 절대 보정 오차, ECE와 MCE는 비율 단위의 0부터 1까지 값임
        구간은 하한을 포함하고 상한을 제외하며 확률 1은 마지막 구간에 포함함
        실제 라벨이나 예측 확률에 복소수가 포함되면 `ValueError`를 발생시킴
        실수 배열로 변환하는 중 발생한 입력 오류는 해당 인수명을 예외 노트에 담음
        """
        y, p = _validate_binary_inputs(actual, probability)
        _validate_binary_options(threshold, calibration_bins)

        predicted = p >= threshold
        has_both_classes = len(np.unique(y)) == 2
        roc_auc = float(roc_auc_score(y, p)) if has_both_classes else None
        average_precision = float(average_precision_score(y, p)) if has_both_classes else None
        bins, ece, mce = _calibration_summary(y, p, calibration_bins)

        return BinaryClassificationMetrics(
            n_samples=len(y),
            positive_rate=float(y.mean()),
            threshold=threshold,
            roc_auc=roc_auc,
            average_precision=average_precision,
            brier_score=float(brier_score_loss(y, p)),
            log_loss=float(log_loss(y, p, labels=[0, 1])),
            precision=float(precision_score(y, predicted, zero_division=0)),
            recall=float(recall_score(y, predicted, zero_division=0)),
            f1=float(f1_score(y, predicted, zero_division=0)),
            expected_calibration_error=ece,
            maximum_calibration_error=mce,
            calibration_bins=bins,
        )

    @classmethod
    def compare_binary_windows(
        cls,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        *,
        actual_col: str,
        probability_col: str,
        threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
        calibration_bins: int = DEFAULT_CALIBRATION_BINS,
        min_current_samples: int | np.integer = DEFAULT_MIN_CURRENT_SAMPLES,
        auc_drop_threshold: float = DEFAULT_ROC_AUC_DROP_THRESHOLD,
        brier_increase_threshold: float = DEFAULT_BRIER_SCORE_INCREASE_THRESHOLD,
        calibration_error_increase_threshold: float = DEFAULT_ECE_INCREASE_THRESHOLD,
        include_mce_delta: bool = False,
        mce_increase_threshold: float | None = None,
    ) -> BinaryPerformanceComparison:
        """라벨이 도착한 두 기간의 분류 성능 및 확률 보정을 비교함

        각 입력에서 요청한 실제값과 확률 열 이름은 한 번씩 나타나야 함
        `threshold`와 `calibration_bins`는 두 기간에 공통 적용되는 설정으로 기간별 데이터 평가 전에 검증하며 이 설정 오류에는 기간 문맥을 추가하지 않음
        `min_current_samples`는 양의 Python 또는 NumPy 정수로 받으며 불리언과 실수는 거부함
        현재 기간의 표본 수가 최소 기준보다 적으면 지표는 반환하되 저하 경고를 판정하지 않고 `INSUFFICIENT_DATA`와 표본 부족 안내를 반환함
        저하 임계값의 기본값은 시작점이며 도메인에 따라 조정해야 함
        저하 임계값은 유한한 0 이상의 Python 또는 NumPy 실수로 받으며 불리언과 비실수 값은 인수명을 포함한 `ValueError`로 거부함
        `metric_deltas`의 부호는 현재값에서 기준값을 뺀 결과이며 비율 지표의 차이와 임계값도 비율 단위로 지정함
        ROC AUC는 기준보다 하락할 때, Brier score와 ECE는 기준보다 증가할 때 해당 변화량이 임계값 이상이면 경고함 MCE도 임계값이 지정된 경우 같은 증가 조건으로 경고함
        경고 변화량은 기본적으로 소수점 이하 네 자리로 표시하며 그 반올림 값이 0이 되거나 임계값보다 작게 보이면 더 높은 정밀도로 표시함
        어느 한 기간이 단일 클래스이면 해당 기간의 ROC AUC와 Average precision은 `None`이며 두 지표의 차이도 `None`임 현재 표본 수가 기준 이상이면 이 경우에도 Brier score·ECE와 기준을 지정한 MCE의 경고를 판정하되 ROC AUC 하락 경고는 판정하지 않음
        현재 표본 수가 기준 미만이면 단일 클래스 여부와 관계없이 저하 경고를 모두 억제하고 `INSUFFICIENT_DATA` 상태를 우선 반환함
        유효하지 않은 저하 임계값의 인수명을 `ValueError`의 예외 노트에 담음
        기간 평가 중 `TypeError`, `ValueError`, `OverflowError`가 발생하면 해당 기간을 예외 노트에 담음
        `include_mce_delta=True`이면 현재 MCE에서 기준 MCE를 뺀 값을 `metric_deltas`의 마지막 키로 추가하며 상태, 경고 및 요약 지표에는 영향을 주지 않음
        `mce_increase_threshold`는 유한한 0 이상의 지표 단위 값임 표본 수 기준을 충족하고 MCE 증가량이 이 값 이상이면 경고함
        """
        _validate_monitor_positive_integer(
            min_current_samples,
            argument_name="min_current_samples",
            error_message="min_current_samples must be a positive integer.",
        )
        _validate_degradation_thresholds(
            auc_drop_threshold=auc_drop_threshold,
            brier_increase_threshold=brier_increase_threshold,
            calibration_error_increase_threshold=calibration_error_increase_threshold,
        )
        if mce_increase_threshold is not None:
            _validate_degradation_thresholds(mce_increase_threshold=mce_increase_threshold)
        _validate_binary_options(threshold, calibration_bins)

        with _prediction_window_columns(reference, actual_col, probability_col, window_name="reference") as inputs:
            reference_metrics = cls.evaluate_binary_predictions(
                *inputs, threshold=threshold, calibration_bins=calibration_bins
            )
        with _prediction_window_columns(current, actual_col, probability_col, window_name="current") as inputs:
            current_metrics = cls.evaluate_binary_predictions(
                *inputs, threshold=threshold, calibration_bins=calibration_bins
            )
        deltas = {
            "roc_auc": _difference(reference_metrics.roc_auc, current_metrics.roc_auc),
            "average_precision": _difference(reference_metrics.average_precision, current_metrics.average_precision),
            "brier_score": current_metrics.brier_score - reference_metrics.brier_score,
            "log_loss": current_metrics.log_loss - reference_metrics.log_loss,
            "f1": current_metrics.f1 - reference_metrics.f1,
            "expected_calibration_error": (
                current_metrics.expected_calibration_error - reference_metrics.expected_calibration_error
            ),
            "positive_rate": current_metrics.positive_rate - reference_metrics.positive_rate,
        }
        mce_delta = current_metrics.maximum_calibration_error - reference_metrics.maximum_calibration_error
        if include_mce_delta:
            deltas["maximum_calibration_error"] = mce_delta

        sample_status = _insufficient_sample_status(current_metrics.n_samples, min_current_samples)
        if sample_status is not None:
            status, alerts = sample_status
        else:
            alerts = []
            auc_delta = deltas["roc_auc"]
            auc_drop = None if auc_delta is None else -auc_delta
            if _meets_degradation_threshold(auc_drop, auc_drop_threshold):
                formatted_drop = _format_alert_change(auc_drop, auc_drop_threshold)
                alerts.append(f"ROC AUC가 기준 기간보다 {formatted_drop} 하락했습니다.")
            increase_checks = (
                ("Brier score", deltas["brier_score"], brier_increase_threshold),
                ("Expected calibration error", deltas["expected_calibration_error"], calibration_error_increase_threshold),
                ("Maximum calibration error", mce_delta, mce_increase_threshold),
            )
            alerts.extend(_metric_increase_alerts(increase_checks))
            status = "WARNING" if alerts else "OK"

        return BinaryPerformanceComparison(
            reference=reference_metrics,
            current=current_metrics,
            metric_deltas=deltas,
            status=status,
            alerts=alerts,
        )

    @classmethod
    def evaluate_binary_by_group(
        cls,
        predictions: pd.DataFrame,
        *,
        group_col: str,
        actual_col: str,
        probability_col: str,
        threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
        calibration_bins: int = DEFAULT_CALIBRATION_BINS,
        min_group_samples: int | np.integer = DEFAULT_MIN_GROUP_SAMPLES,
        include_mce: bool = False,
    ) -> pd.DataFrame:
        """기간 또는 고객 세그먼트별 분류 지표를 표로 반환함

        입력에서 요청한 그룹, 실제값 및 확률 열 이름은 한 번씩 나타나야 하며 선택하지 않은 다른 열의 중복은 검사하지 않음
        `min_group_samples`는 양의 Python 또는 NumPy 정수로 받으며 불리언과 실수는 거부함
        `threshold`는 0 이상 1 이하이며 `calibration_bins`는 양의 정수임 두 설정은 그룹을 나누기 전에 검사함
        `group_col`은 `n_samples`, `status`, `positive_rate`, `roc_auc`, `average_precision`, `brier_score`, `log_loss`, `precision`, `recall`, `f1`, `expected_calibration_error` 결과 열 이름과 겹칠 수 없음 `include_mce=True`이면 `maximum_calibration_error`도 예약됨
        Python API에서는 `group_col`이 `actual_col` 또는 `probability_col`과 같은 이름이어도 허용하지만 CLI는 이 열 이름을 그룹 열로 지정하는 입력을 거부함
        그룹 열의 결측값과 빈 문자열은 하나의 그룹으로 묶고 범주형 열의 미관측 범주는 표본 수가 0인 그룹으로 포함함
        Python API는 빈 문자열 외의 그룹 키를 문자열로 강제 변환하지 않음 결과 열의 자료형은 반환 행의 키와 결측값 조합에 따라 결정됨
        표본이 `min_group_samples`보다 적은 그룹도 행으로 남기지만, 지표는 계산하지
        않고 `INSUFFICIENT_DATA` 상태를 표시함
        표본이 부족한 그룹의 측정값은 지표 계산을 위한 실수 변환과 값 검사를 하지 않음
        두 클래스가 모두 포함된 그룹만 `roc_auc`와 `average_precision`을 계산함 한 클래스 그룹은 표본 기준을 충족하면 `OK` 상태를 유지하고 두 지표만 pandas 결측값으로 반환함
        양성 비율, ROC AUC, Average precision, Brier score, Precision, Recall, F1, ECE와 MCE는 0부터 1까지의 비율 또는 점수이며 `log_loss`는 0 이상이고 고정된 상한이 없음
        미산출 지표 값은 Python 결과에서 pandas 결측값으로 유지함
        그룹 지표 계산 중 `TypeError`, `ValueError`, `OverflowError`가 발생하면 그룹 열과 값을 예외 노트에 담음
        결과 행이 없어도 그룹 열, `n_samples`, `status`와 지표 열을 순서대로 반환함
        `include_mce=True`이면 확률 구간별 절대 보정 오차의 최댓값을 `maximum_calibration_error` 열에 추가함
        """
        return cls._evaluate_binary_by_group(
            predictions,
            group_col=group_col,
            actual_col=actual_col,
            probability_col=probability_col,
            threshold=threshold,
            calibration_bins=calibration_bins,
            min_group_samples=min_group_samples,
            include_mce=include_mce,
        )

    @classmethod
    def evaluate_binary_by_group_with_calibration(
        cls,
        predictions: pd.DataFrame,
        *,
        group_col: str,
        actual_col: str,
        probability_col: str,
        threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
        calibration_bins: int = DEFAULT_CALIBRATION_BINS,
        min_group_samples: int | np.integer = DEFAULT_MIN_GROUP_SAMPLES,
        include_mce: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """그룹별 분류 지표와 확률 보정 구간 표를 순서대로 반환함

        `evaluate_binary_by_group`과 같은 입력과 평가 조건을 사용함
        보정 표는 그룹 열 뒤에 표본이 있는 구간의 경계, 표본 수, 평균 예측 확률과 관측 비율 및 절대 보정 오차를 반환함
        표본이 부족한 그룹은 요약에만 포함하며 보정할 그룹이 없으면 `group_col` 뒤에 보정 열을 정해진 순서로 둔 빈 표를 반환함
        보정 표의 그룹은 요약 표에서 지표를 계산한 그룹의 방문 순서를 따르고 각 그룹의 구간은 번호 오름차순으로 반환함
        보정 지표의 API·CSV 정밀도는 유지하며 CLI 표에서만 소수점 이하 네 자리로 표시함
        `include_mce=True`는 요약 결과에만 `maximum_calibration_error`를 추가하며 보정 구간 표 열에는 추가하지 않음
        그룹 열 이름이 `bin`, `lower_probability`, `upper_probability`, `count`, `mean_predicted_probability`, `observed_positive_rate`, `absolute_calibration_error` 보정 표 열과 겹치면 `ValueError`를 발생시킴
        """
        if group_col in _CALIBRATION_BIN_COLUMNS:
            raise _MonitorOptionError(
                "group_col", f"group_col {group_col!r} conflicts with a calibration bin column."
            )
        bin_frames: list[pd.DataFrame] = []
        summary = cls._evaluate_binary_by_group(
            predictions,
            group_col=group_col,
            actual_col=actual_col,
            probability_col=probability_col,
            threshold=threshold,
            calibration_bins=calibration_bins,
            min_group_samples=min_group_samples,
            include_mce=include_mce,
            bin_frames=bin_frames,
        )
        if not bin_frames:
            return summary, pd.DataFrame(columns=[group_col, *_CALIBRATION_BIN_COLUMNS])
        return summary, pd.concat(bin_frames, ignore_index=True)

    @classmethod
    def _evaluate_binary_by_group(
        cls,
        predictions: pd.DataFrame,
        *,
        group_col: str,
        actual_col: str,
        probability_col: str,
        threshold: float,
        calibration_bins: int,
        min_group_samples: int | np.integer,
        include_mce: bool,
        bin_frames: list[pd.DataFrame] | None = None,
    ) -> pd.DataFrame:
        """그룹별 분류 지표를 계산하고 요청 시 같은 평가의 보정 행을 수집함"""
        _validate_monitor_positive_integer(
            min_group_samples,
            argument_name="min_group_samples",
            error_message="min_group_samples must be positive.",
        )
        frame = _required_columns(predictions, [group_col, actual_col, probability_col])
        _validate_binary_options(threshold, calibration_bins)
        metric_columns = (
            "positive_rate",
            "roc_auc",
            "average_precision",
            "brier_score",
            "log_loss",
            "precision",
            "recall",
            "f1",
            "expected_calibration_error",
        )
        if include_mce:
            metric_columns += ("maximum_calibration_error",)
        _validate_group_column(group_col, metric_columns)
        rows: list[dict[str, object]] = []
        for group_value, group_frame in _iter_prediction_groups(frame, group_col):
            row, should_evaluate = _prepare_group_result_row(
                group_col, group_value, len(group_frame), min_group_samples, metric_columns
            )
            if should_evaluate:
                with _group_prediction_arrays(
                    group_frame, actual_col, probability_col, group_col=group_col, group_value=group_value
                ) as inputs:
                    result = cls.evaluate_binary_predictions(
                        *inputs, threshold=threshold, calibration_bins=calibration_bins
                    )
                row.update({metric: getattr(result, metric) for metric in metric_columns})
                if bin_frames is not None:
                    group_bins = result.calibration_bins.copy()
                    group_bins.insert(0, group_col, [group_value] * len(group_bins))
                    bin_frames.append(group_bins)
            rows.append(row)
        return _build_group_result(rows, group_col, metric_columns)

    @staticmethod
    def evaluate_regression_predictions(
        actual: Sequence[float] | np.ndarray,
        prediction: Sequence[float] | np.ndarray,
    ) -> RegressionMetrics:
        """회귀 예측의 MAE, RMSE, MAPE, WAPE와 R²를 계산함

        실제값이나 예측값에 복소수가 포함되면 `ValueError`를 발생시킴
        실수 배열로 변환하는 중 발생한 입력 오류는 해당 인수명을 예외 노트에 담음
        `mape_pct`는 실제값이 0이 아닌 행의 절대 오차 비율 평균이며 해당 행이 없으면 `None`임
        `wape_pct`는 모든 행의 절대 오차 합을 실제값 절댓값 합으로 나눈 백분율임 실제값이 0인 행의 오차도 분자에 포함하며 분모가 0이면 `None`임
        실제값이 모두 같으면 R²를 `None`으로 반환함
        """
        y, predicted = _validate_regression_inputs(actual, prediction)
        absolute_residuals, half_scaled_rows = absolute_regression_residuals(y, predicted)
        scaled_absolute_residuals, residual_exponent = scale_absolute_regression_residuals(
            absolute_residuals, half_scaled_rows
        )

        return RegressionMetrics(
            n_samples=len(y),
            mae=mae_from_scaled_residuals(scaled_absolute_residuals, residual_exponent),
            rmse=rmse_from_scaled_residuals(scaled_absolute_residuals, residual_exponent),
            mape_pct=mape_pct_from_residuals(y, absolute_residuals, half_scaled_rows),
            wape_pct=wape_pct_from_scaled_residuals(y, scaled_absolute_residuals, residual_exponent),
            r_squared=_regression_r_squared(y, scaled_absolute_residuals, residual_exponent),
        )

    @classmethod
    def compare_regression_windows(
        cls,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        *,
        actual_col: str,
        prediction_col: str,
        min_current_samples: int | np.integer = DEFAULT_MIN_CURRENT_SAMPLES,
        mae_increase_threshold_pct: float = DEFAULT_MAE_INCREASE_THRESHOLD_PCT,
        rmse_increase_threshold_pct: float = DEFAULT_RMSE_INCREASE_THRESHOLD_PCT,
    ) -> RegressionPerformanceComparison:
        """라벨이 도착한 두 기간의 회귀 오차를 상대 증가율로 비교함

        기준·현재 데이터프레임의 실측값 열과 예측값 열을 입력받음 요청한 열 이름은 각 입력에 한 번씩 나타나야 함
        각 기간의 실측값과 예측값은 길이가 같은 비어 있지 않은 1차원 유한 실수여야 하며 복소수는 허용하지 않음
        `min_current_samples`는 양의 Python 또는 NumPy 정수로 받으며 불리언과 실수는 거부함 기본값은 100임
        현재 기간의 표본 수가 최소 기준보다 적으면 `INSUFFICIENT_DATA`를 반환함
        표본 수가 기준을 충족하면 오차가 증가하고 증가율이 지정한
        임계값(%) 이상인 지표마다 경고를 반환함
        표본이 부족해도 양쪽 기간의 지표와 MAE·RMSE 상대 변화율은 계산해 반환하되 상태만 `INSUFFICIENT_DATA`로 설정하고 경고는 반환하지 않음
        상대 증가 경고는 기본적으로 소수점 이하 한 자리로 표시하며 반올림 값이 0이 되거나 임계값보다 작게 보이면 더 높은 정밀도로 표시함
        `relative_deltas_pct`는 `mae`, `rmse` 키에 상대 변화율(%)을 보관함 기준 오차가 0이면 현재 오차도 0일 때 0, 현재 오차가 양수일 때 양의 무한대이며 양의 비영 기준값에서도 계산 결과가 부동소수점 범위를 넘으면 양의 무한대임
        각 기간의 `mape_pct`와 `wape_pct`는 단위가 %이며 실제값이 모두 0이면 `None`임 MAPE는 실제값이 0인 행을 제외하고 WAPE는 해당 행의 절대 오차를 분자에 포함함 이 두 지표는 상대 변화율이나 경고 판정에 사용하지 않음
        어느 기간의 실제값이 상수이면 해당 기간의 `r_squared`는 `None`이지만 MAE·RMSE 변화율 및 그 경고 판정에는 영향을 주지 않음
        `mae_increase_threshold_pct`와 `rmse_increase_threshold_pct`는 상한 제한이 없는 유한한 0 이상의 백분율이며 기본값은 각각 20.0임
        임계값은 불리언이 아닌 Python 또는 NumPy 정수·실수 스칼라로 받으며 음수와 비유한 실수 및 다른 자료형은 인수명을 포함한 `ValueError`로 거부함
        유효하지 않은 저하 임계값의 인수명을 `ValueError`의 예외 노트에 담음
        기간 평가 중 `TypeError`, `ValueError`, `OverflowError`가 발생하면 해당 기간을 예외 노트에 담음
        """
        _validate_monitor_positive_integer(
            min_current_samples,
            argument_name="min_current_samples",
            error_message="min_current_samples must be a positive integer.",
        )
        _validate_degradation_thresholds(
            mae_increase_threshold_pct=mae_increase_threshold_pct,
            rmse_increase_threshold_pct=rmse_increase_threshold_pct,
        )

        with _prediction_window_columns(reference, actual_col, prediction_col, window_name="reference") as inputs:
            reference_metrics = cls.evaluate_regression_predictions(*inputs)
        with _prediction_window_columns(current, actual_col, prediction_col, window_name="current") as inputs:
            current_metrics = cls.evaluate_regression_predictions(*inputs)
        mae_change_pct = _relative_increase_pct(reference_metrics.mae, current_metrics.mae)
        rmse_change_pct = _relative_increase_pct(reference_metrics.rmse, current_metrics.rmse)

        sample_status = _insufficient_sample_status(current_metrics.n_samples, min_current_samples)
        if sample_status is not None:
            status, alerts = sample_status
        else:
            increase_checks = (
                ("MAE", mae_change_pct, mae_increase_threshold_pct),
                ("RMSE", rmse_change_pct, rmse_increase_threshold_pct),
            )
            alerts = _metric_increase_alerts(increase_checks, decimal_places=1, unit_suffix="%")
            status = "WARNING" if alerts else "OK"

        return RegressionPerformanceComparison(
            reference=reference_metrics,
            current=current_metrics,
            relative_deltas_pct={"mae": mae_change_pct, "rmse": rmse_change_pct},
            status=status,
            alerts=alerts,
        )

    @classmethod
    def evaluate_regression_by_group(
        cls,
        predictions: pd.DataFrame,
        *,
        group_col: str,
        actual_col: str,
        prediction_col: str,
        min_group_samples: int | np.integer = DEFAULT_MIN_GROUP_SAMPLES,
    ) -> pd.DataFrame:
        """기간 또는 세그먼트별 회귀 성능을 표로 반환함

        입력에서 요청한 그룹, 실제값 및 예측값 열 이름은 한 번씩 나타나야 하며 선택하지 않은 다른 열의 중복은 검사하지 않음
        `min_group_samples`는 양의 Python 또는 NumPy 정수로 받으며 불리언과 실수는 거부함
        `group_col`은 `n_samples`, `status`, `mae`, `rmse`, `mape_pct`, `wape_pct`, `r_squared` 결과 열 이름과 겹칠 수 없음
        Python API에서는 `group_col`이 `actual_col` 또는 `prediction_col`과 같은 이름이어도 허용하지만 CLI는 이 열 이름을 그룹 열로 지정하는 입력을 거부함
        그룹 열의 결측값과 빈 문자열은 하나의 그룹으로 묶고 범주형 열의 미관측 범주는 표본 수가 0인 그룹으로 포함함
        Python API는 빈 문자열 외의 그룹 키를 문자열로 강제 변환하지 않음 결과 열의 자료형은 반환 행의 키와 결측값 조합에 따라 결정됨
        표본이 최소 기준보다 적은 그룹은 `INSUFFICIENT_DATA` 상태로 남김
        표본이 부족한 그룹의 측정값은 지표 계산을 위한 실수 변환과 값 검사를 하지 않음
        그룹 지표 계산 중 `TypeError`, `ValueError`, `OverflowError`가 발생하면 그룹 열과 값을 예외 노트에 담음
        결과 행 수에 관계없이 그룹 열, `n_samples`, `status` 뒤에 MAE, RMSE, MAPE, WAPE, R² 열을 순서대로 반환함
        `mape_pct`는 실제값이 0이 아닌 행의 평균 절대 백분율 오차이며 `wape_pct`는 절대 오차 합을 실제값 절댓값 합으로 나눈 백분율임 실제값이 모두 0이면 두 값은 `NaN`임
        `r_squared`는 무차원이며 실제값이 상수이면 `NaN`이고 그 밖에는 음수일 수 있음 표본이 부족한 그룹의 지표 값도 `NaN`임
        """
        _validate_monitor_positive_integer(
            min_group_samples,
            argument_name="min_group_samples",
            error_message="min_group_samples must be positive.",
        )
        frame = _required_columns(predictions, [group_col, actual_col, prediction_col])
        metric_columns = ("mae", "rmse", "mape_pct", "wape_pct", "r_squared")
        _validate_group_column(group_col, metric_columns)
        rows: list[dict[str, object]] = []
        for group_value, group_frame in _iter_prediction_groups(frame, group_col):
            row, should_evaluate = _prepare_group_result_row(
                group_col, group_value, len(group_frame), min_group_samples, metric_columns
            )
            if should_evaluate:
                with _group_prediction_arrays(
                    group_frame, actual_col, prediction_col, group_col=group_col, group_value=group_value
                ) as inputs:
                    result = cls.evaluate_regression_predictions(*inputs)
                row["n_samples"] = result.n_samples
                row.update({metric: getattr(result, metric) for metric in metric_columns})
            rows.append(row)
        return _build_group_result(rows, group_col, metric_columns)


def _validate_group_column(group_col: str, metric_columns: Sequence[str]) -> None:
    """그룹 열 이름이 평가 결과의 열과 겹치지 않는지 검사함"""
    if group_col in _GROUP_METADATA_COLUMNS or group_col in metric_columns:
        raise _MonitorOptionError(
            "group_col", f"group_col {group_col!r} conflicts with a monitoring result column."
        )


def _iter_prediction_groups(frame: pd.DataFrame, group_col: str) -> Iterator[tuple[object, pd.DataFrame]]:
    """빈 문자열을 결측값으로 묶고 결측 그룹과 미관측 범주를 포함해 순회함"""
    group_values = _group_values_with_empty_as_missing(frame[group_col])
    return iter(frame.groupby(group_values, dropna=False, sort=False, observed=False))


def _group_values_with_empty_as_missing(values: pd.Series) -> pd.Series:
    """빈 문자열 그룹을 CSV 로더와 같이 결측 그룹으로 정규화함"""
    if isinstance(values.dtype, pd.CategoricalDtype):
        if "" in values.cat.categories:
            return values.cat.remove_categories("")
        return values
    if not (pd.api.types.is_object_dtype(values.dtype) or pd.api.types.is_string_dtype(values.dtype)):
        return values

    empty_values = values.eq("").fillna(False)
    if not empty_values.any():
        return values
    return values.mask(empty_values, pd.NA)


@contextmanager
def _annotate_evaluation_errors(note_template: str, *note_args: object) -> Iterator[None]:
    """평가 대상의 식별 정보를 예외 노트에 추가함"""
    try:
        yield
    except (TypeError, ValueError, OverflowError) as exc:
        exc.add_note(note_template.format(*note_args))
        raise


@contextmanager
def _prediction_window_columns(
    frame: pd.DataFrame, actual_col: str, prediction_col: str, *, window_name: str
) -> Iterator[tuple[pd.Series, pd.Series]]:
    """실제값과 예측값 열을 제공하고 열 확인과 평가 오류에 기간을 표시함"""
    with _annotate_evaluation_errors("Evaluating the {!r} window", window_name):
        column_names = frame.columns
        duplicate_columns: pd.Index | None = None
        inputs: list[pd.Series] = []
        for column in (actual_col, prediction_col):
            if column not in column_names:
                raise ValueError(f"Required column '{column}' is missing.")
            if not column_names.is_unique:
                if duplicate_columns is None:
                    duplicate_columns = column_names[column_names.duplicated()]
                _require_unique_column(column, duplicate_columns)
            inputs.append(frame[column])
        actual, prediction = inputs
        yield actual, prediction


@contextmanager
def _group_prediction_arrays(
    frame: pd.DataFrame, actual_col: str, prediction_col: str, *, group_col: str, group_value: object
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """실제값과 예측값 배열을 제공하고 배열 추출과 평가 오류에 그룹 정보를 표시함"""
    with _annotate_evaluation_errors("Group {!r} = {!r}", group_col, group_value):
        yield frame[actual_col].to_numpy(), frame[prediction_col].to_numpy()


def _prepare_group_result_row(
    group_col: str,
    group_value: object,
    n_samples: int,
    min_group_samples: int | np.integer,
    metric_columns: Sequence[str],
) -> tuple[dict[str, object], bool]:
    """그룹의 기본 결과 행과 표본 수에 따른 평가 여부를 반환함"""
    row: dict[str, object] = {group_col: group_value, "n_samples": n_samples}
    if n_samples < min_group_samples:
        row["status"] = "INSUFFICIENT_DATA"
        row.update(dict.fromkeys(metric_columns, np.nan))
        return row, False
    row["status"] = "OK"
    return row, True


def _build_group_result(
    rows: list[dict[str, object]],
    group_col: str,
    metric_columns: Sequence[str],
) -> pd.DataFrame:
    """빈 결과에도 그룹 평가의 열 이름과 순서를 제공함"""
    if rows:
        return pd.DataFrame(rows)
    return pd.DataFrame(columns=[group_col, *_GROUP_METADATA_COLUMNS, *metric_columns])


def _validate_positive_integer(value: object, *, error_message: str) -> None:
    """값이 양의 Python 또는 NumPy 정수인지 검사함"""
    # NumPy는 시간 간격 타입도 정수 계열로 분류함
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.timedelta64))
        or value < 1
    ):
        raise ValueError(error_message)


def _insufficient_sample_status(
    current_samples: int, min_current_samples: int | np.integer
) -> tuple[str, list[str]] | None:
    """현재 기간의 표본 수가 기준에 미달하면 상태와 안내를 반환함"""
    if current_samples < min_current_samples:
        return "INSUFFICIENT_DATA", [
            f"현재 기간 표본 수 {current_samples}개가 최소 기준 {min_current_samples}개보다 적습니다."
        ]
    return None


def _meets_degradation_threshold(change: float | None, threshold: float | None) -> TypeGuard[float]:
    """저하 방향으로 환산한 변화량이 양수이고 지정한 임계값 이상인지 판단함"""
    return change is not None and threshold is not None and change > 0.0 and change >= threshold


def _format_alert_change(change: float, threshold: float | None, *, decimal_places: int = 4) -> str:
    """반올림이 경고 조건을 가리면 변화량의 정밀한 표현을 반환함"""
    if np.isposinf(change):
        return "∞"
    if np.isneginf(change):
        return "-∞"
    rounded = f"{change:.{decimal_places}f}"
    displayed_change = float(rounded)
    if displayed_change == 0.0 or (threshold is not None and displayed_change < threshold):
        return repr(change)
    return rounded


def _metric_increase_alerts(
    checks: Sequence[tuple[str, float | None, float | None]],
    *,
    decimal_places: int = 4,
    unit_suffix: str = "",
) -> list[str]:
    """증가 임계값을 충족한 지표의 경고를 입력 순서대로 반환함"""
    alerts: list[str] = []
    for metric_name, change, threshold in checks:
        if not _meets_degradation_threshold(change, threshold):
            continue
        formatted_change = _format_alert_change(change, threshold, decimal_places=decimal_places)
        alerts.append(f"{metric_name}가 기준 기간보다 {formatted_change}{unit_suffix} 증가했습니다.")
    return alerts


def _validate_degradation_thresholds(**thresholds: float) -> None:
    """저하 경고 기준을 차례로 검사하고 유효하지 않은 첫 인수의 이름을 예외에 담음"""
    for name, value in thresholds.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or (not isinstance(value, (int, np.integer)) and not np.isfinite(value))
            or value < 0.0
        ):
            raise DegradationThresholdError(name)


def _validate_binary_options(threshold: float, calibration_bins: int) -> None:
    """분류 임계값과 확률 보정 구간 수를 검사함"""
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.integer, np.floating))
        or not 0.0 <= threshold <= 1.0
        or not np.isfinite(threshold)
    ):
        raise _MonitorOptionError("threshold", "threshold must be a finite real value between 0 and 1.")
    try:
        _validate_positive_integer(calibration_bins, error_message="calibration_bins must be a positive integer.")
    except ValueError as exc:
        raise _MonitorOptionError("calibration_bins", str(exc)) from exc


def _validate_monitor_positive_integer(value: object, *, argument_name: str, error_message: str) -> None:
    """모니터링 표본 수를 검사하고 API 인수명을 오류에 보존함"""
    try:
        _validate_positive_integer(value, error_message=error_message)
    except ValueError as exc:
        raise _MonitorOptionError(argument_name, str(exc)) from exc


def _as_real_array(values: object, *, field_name: str) -> np.ndarray:
    """실수 배열로 변환하고 입력 오류에 인수 이름을 담음"""
    try:
        if not contains_complex_values(values):
            return np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        exc.add_note(f"Converting {field_name!r} to floating-point values")
        raise
    raise ValueError(f"{field_name} must contain real numbers.")


def _validate_binary_inputs(
    actual: Sequence[int | bool] | np.ndarray, probability: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """이진 라벨과 확률 벡터를 검사함"""
    y = _as_real_array(actual, field_name="actual")
    p = _as_real_array(probability, field_name="probability")
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("actual and probability must be one-dimensional arrays of equal length.")
    if len(y) == 0 or not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("actual and probability must be non-empty and finite.")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("actual must contain only binary values 0 and 1.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probability values must be between 0 and 1.")
    return y.astype(int), p


def _validate_regression_inputs(
    actual: Sequence[float] | np.ndarray, prediction: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """회귀 정답과 예측 벡터를 검사함"""
    y = _as_real_array(actual, field_name="actual")
    predicted = _as_real_array(prediction, field_name="prediction")
    if y.ndim != 1 or predicted.ndim != 1 or len(y) != len(predicted):
        raise ValueError("actual and prediction must be one-dimensional arrays of equal length.")
    if len(y) == 0 or not np.all(np.isfinite(y)) or not np.all(np.isfinite(predicted)):
        raise ValueError("actual and prediction must be non-empty and finite.")
    return y, predicted


def _regression_r_squared(
    actual: np.ndarray, scaled_absolute_residuals: np.ndarray, residual_exponent: int
) -> float | None:
    """정규화한 잔차와 실제값 편차의 제곱합으로 결정계수를 구함"""
    actual_minimum = float(actual.min())
    actual_maximum = float(actual.max())
    if actual_minimum == actual_maximum:
        return None

    _, actual_exponent = np.frexp(max(abs(actual_minimum), abs(actual_maximum)))
    with np.errstate(over="ignore", under="ignore"):
        scaled_actual = np.ldexp(actual, -actual_exponent)
        # 공통 오프셋을 먼저 빼 실제값이 서로 가까울 때의 변동을 보존함
        scaled_actual -= np.ldexp(actual_minimum, -actual_exponent)
        scaled_actual -= scaled_actual.mean()
        total_sum_squares = float(np.square(scaled_actual).sum())
        residual_sum_squares = float(np.square(scaled_absolute_residuals).sum())
        exponent_difference = 2 * (residual_exponent - int(actual_exponent))
        residual_ratio = np.ldexp(residual_sum_squares / total_sum_squares, exponent_difference)
    return 1.0 - float(residual_ratio)


def _calibration_summary(y: np.ndarray, probability: np.ndarray, n_bins: int) -> tuple[pd.DataFrame, float, float]:
    """균등 너비 bins별 예측 확률과 관측 비율의 차이를 계산함"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    assignments = np.minimum(np.digitize(probability, edges[1:-1], right=False), n_bins - 1)
    # 같은 구간의 표본 순서를 유지해 기존 평균 계산 순서를 보존함
    sample_order = np.argsort(assignments, kind="stable")
    sorted_assignments = assignments[sample_order]
    # 구간 번호에 쓰이지 않는 -1을 양끝에 두어 첫 시작과 마지막 끝도 경계로 찾음
    bin_boundaries = np.flatnonzero(np.diff(sorted_assignments, prepend=-1, append=-1))
    rows: list[dict[str, float | int]] = []
    weighted_errors: list[tuple[int, float]] = []
    for start, stop in zip(bin_boundaries[:-1], bin_boundaries[1:], strict=True):
        bin_index = int(sorted_assignments[start])
        sample_indices = sample_order[start:stop]
        count = len(sample_indices)
        mean_probability = float(probability[sample_indices].mean())
        observed_rate = float(y[sample_indices].mean())
        error = abs(mean_probability - observed_rate)
        rows.append(
            {
                "bin": bin_index,
                "lower_probability": float(edges[bin_index]),
                "upper_probability": float(edges[bin_index + 1]),
                "count": count,
                "mean_predicted_probability": mean_probability,
                "observed_positive_rate": observed_rate,
                "absolute_calibration_error": error,
            }
        )
        weighted_errors.append((count, error))

    ece = float(sum(count * error for count, error in weighted_errors) / len(y))
    mce = float(max((error for _, error in weighted_errors), default=0.0))
    return pd.DataFrame(rows, columns=_CALIBRATION_BIN_COLUMNS), ece, mce


def _require_unique_column(column: str, duplicate_columns: pd.Index) -> None:
    """선택한 열 이름이 중복되면 해당 이름을 오류에 표시함"""
    if column in duplicate_columns:
        raise ValueError(f"Required column {column!r} is duplicated.")


def _required_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """필요한 각 열 이름이 입력 프레임에 한 번씩 나타나는지 검사함"""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        if len(columns) == 1:
            raise ValueError(f"Required column '{missing[0]}' is missing.")
        raise ValueError(f"Required columns are missing: {', '.join(missing)}")
    if not frame.columns.is_unique:
        duplicate_columns = frame.columns[frame.columns.duplicated()]
        for column in columns:
            _require_unique_column(column, duplicate_columns)
    return frame


def _difference(reference: float | None, current: float | None) -> float | None:
    """현재 값에서 기준 값을 뺀 차이를 계산함"""
    if reference is None or current is None:
        return None
    return current - reference


def _relative_increase_pct(reference: float, current: float) -> float:
    """기준 오차 대비 현재 오차의 상대 증가율을 계산함"""
    if reference == 0.0:
        return 0.0 if current == 0.0 else float("inf")
    return (current - reference) / abs(reference) * 100.0
