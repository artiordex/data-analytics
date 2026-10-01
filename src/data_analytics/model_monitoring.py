# =============================================================================
# 파일명: model_monitoring.py
# 경로: src/data_analytics/model_monitoring.py
# 목적: 지연된 정답을 사용해 분류·회귀 모델의 시간별 성능과 보정을 감시함
# =============================================================================

"""실제 정답 유입 후 예측 품질, 분류 확률 보정 및 기간별 성능을 감시함"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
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
    """기준 기간과 현재 기간의 분류 성능 차이와 경고"""

    reference: BinaryClassificationMetrics
    current: BinaryClassificationMetrics
    metric_deltas: dict[str, float | None]
    status: str
    alerts: list[str]


@dataclass(frozen=True)
class RegressionPerformanceComparison:
    """기준 기간과 현재 기간의 회귀 성능 차이와 경고"""

    reference: RegressionMetrics
    current: RegressionMetrics
    relative_deltas_pct: dict[str, float | None]
    status: str
    alerts: list[str]


class ModelMonitoringEngine:
    """분류·회귀 모델 성능을 평가하고 기준 기간 대비 저하를 표시함"""

    @staticmethod
    def evaluate_binary_predictions(
        actual: Sequence[int | bool] | np.ndarray,
        probability: Sequence[float] | np.ndarray,
        *,
        threshold: float = 0.5,
        calibration_bins: int = 10,
    ) -> BinaryClassificationMetrics:
        """이진 분류의 성능과 균등 너비 calibration bin 통계를 계산함"""
        y, p = _validate_binary_inputs(actual, probability)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        if isinstance(calibration_bins, bool) or not isinstance(calibration_bins, (int, np.integer)) or calibration_bins < 1:
            raise ValueError("calibration_bins must be a positive integer.")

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
        threshold: float = 0.5,
        calibration_bins: int = 10,
        min_current_samples: int = 100,
        auc_drop_threshold: float = 0.05,
        brier_increase_threshold: float = 0.02,
        calibration_error_increase_threshold: float = 0.02,
    ) -> BinaryPerformanceComparison:
        """라벨이 도착한 두 기간의 분류 성능 및 확률 보정을 비교함

        저하 임계값은 도메인에 따라 조정해야 함. 기본값은 시작점이며 보편적인
        품질 기준을 뜻하지 않음
        """
        if min_current_samples < 1:
            raise ValueError("min_current_samples must be positive.")
        thresholds = (auc_drop_threshold, brier_increase_threshold, calibration_error_increase_threshold)
        if not all(np.isfinite(value) and value >= 0.0 for value in thresholds):
            raise ValueError("Degradation thresholds must be non-negative.")

        reference_metrics = cls.evaluate_binary_predictions(
            _required_column(reference, actual_col),
            _required_column(reference, probability_col),
            threshold=threshold,
            calibration_bins=calibration_bins,
        )
        current_metrics = cls.evaluate_binary_predictions(
            _required_column(current, actual_col),
            _required_column(current, probability_col),
            threshold=threshold,
            calibration_bins=calibration_bins,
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

        alerts: list[str] = []
        if current_metrics.n_samples < min_current_samples:
            status = "INSUFFICIENT_DATA"
            alerts.append(
                f"현재 기간 표본 수 {current_metrics.n_samples}개가 최소 기준 {min_current_samples}개보다 적습니다."
            )
        else:
            if deltas["roc_auc"] is not None and deltas["roc_auc"] < 0.0 and -deltas["roc_auc"] >= auc_drop_threshold:
                alerts.append(f"ROC AUC가 기준 기간보다 {abs(deltas['roc_auc']):.4f} 하락했습니다.")
            if (
                deltas["brier_score"] is not None
                and deltas["brier_score"] > 0.0
                and deltas["brier_score"] >= brier_increase_threshold
            ):
                alerts.append(f"Brier score가 기준 기간보다 {deltas['brier_score']:.4f} 증가했습니다.")
            if (
                deltas["expected_calibration_error"] is not None
                and deltas["expected_calibration_error"] > 0.0
                and deltas["expected_calibration_error"] >= calibration_error_increase_threshold
            ):
                alerts.append(
                    "Expected calibration error가 기준 기간보다 "
                    f"{deltas['expected_calibration_error']:.4f} 증가했습니다."
                )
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
        threshold: float = 0.5,
        calibration_bins: int = 10,
        min_group_samples: int = 30,
    ) -> pd.DataFrame:
        """기간 또는 고객 세그먼트별 분류 지표를 표로 반환함

        표본이 `min_group_samples`보다 적은 그룹도 행으로 남기지만, 지표는 계산하지
        않고 `INSUFFICIENT_DATA` 상태를 표시함
        """
        if isinstance(min_group_samples, bool) or not isinstance(min_group_samples, (int, np.integer)) or min_group_samples < 1:
            raise ValueError("min_group_samples must be positive.")
        frame = _required_columns(predictions, [group_col, actual_col, probability_col])
        rows: list[dict[str, object]] = []
        for group_value, group_frame in frame.groupby(group_col, dropna=False, sort=False):
            row: dict[str, object] = {group_col: group_value, "n_samples": len(group_frame)}
            if len(group_frame) < min_group_samples:
                row["status"] = "INSUFFICIENT_DATA"
                for metric in (
                    "positive_rate",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                    "log_loss",
                    "precision",
                    "recall",
                    "f1",
                    "expected_calibration_error",
                ):
                    row[metric] = np.nan
            else:
                result = cls.evaluate_binary_predictions(
                    group_frame[actual_col].to_numpy(),
                    group_frame[probability_col].to_numpy(),
                    threshold=threshold,
                    calibration_bins=calibration_bins,
                )
                row.update(
                    {
                        "status": "OK",
                        "positive_rate": result.positive_rate,
                        "roc_auc": result.roc_auc,
                        "average_precision": result.average_precision,
                        "brier_score": result.brier_score,
                        "log_loss": result.log_loss,
                        "precision": result.precision,
                        "recall": result.recall,
                        "f1": result.f1,
                        "expected_calibration_error": result.expected_calibration_error,
                    }
                )
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def evaluate_regression_predictions(
        actual: Sequence[float] | np.ndarray,
        prediction: Sequence[float] | np.ndarray,
    ) -> RegressionMetrics:
        """회귀 예측의 MAE, RMSE, MAPE, WAPE와 R²를 계산함"""
        y, predicted = _validate_regression_inputs(actual, prediction)
        nonzero_actual = np.abs(y) > 0.0
        mape = float(np.mean(np.abs((y[nonzero_actual] - predicted[nonzero_actual]) / y[nonzero_actual])) * 100.0) if np.any(
            nonzero_actual
        ) else None
        wape_denominator = float(np.abs(y).sum())
        wape = float(np.abs(y - predicted).sum() / wape_denominator * 100.0) if wape_denominator > 0.0 else None
        r_squared = float(r2_score(y, predicted)) if len(y) > 1 and np.var(y) > 0.0 else None

        return RegressionMetrics(
            n_samples=len(y),
            mae=float(mean_absolute_error(y, predicted)),
            rmse=float(np.sqrt(mean_squared_error(y, predicted))),
            mape_pct=mape,
            wape_pct=wape,
            r_squared=r_squared,
        )

    @classmethod
    def compare_regression_windows(
        cls,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        *,
        actual_col: str,
        prediction_col: str,
        min_current_samples: int = 100,
        mae_increase_threshold_pct: float = 20.0,
        rmse_increase_threshold_pct: float = 20.0,
    ) -> RegressionPerformanceComparison:
        """라벨이 도착한 두 기간의 회귀 오차를 상대 증가율로 비교함"""
        if min_current_samples < 1:
            raise ValueError("min_current_samples must be positive.")
        thresholds = (mae_increase_threshold_pct, rmse_increase_threshold_pct)
        if not all(np.isfinite(value) and value >= 0.0 for value in thresholds):
            raise ValueError("Degradation thresholds must be non-negative.")

        reference_metrics = cls.evaluate_regression_predictions(
            _required_column(reference, actual_col), _required_column(reference, prediction_col)
        )
        current_metrics = cls.evaluate_regression_predictions(
            _required_column(current, actual_col), _required_column(current, prediction_col)
        )
        deltas = {
            "mae": _relative_increase_pct(reference_metrics.mae, current_metrics.mae),
            "rmse": _relative_increase_pct(reference_metrics.rmse, current_metrics.rmse),
        }

        alerts: list[str] = []
        if current_metrics.n_samples < min_current_samples:
            status = "INSUFFICIENT_DATA"
            alerts.append(
                f"현재 기간 표본 수 {current_metrics.n_samples}개가 최소 기준 {min_current_samples}개보다 적습니다."
            )
        else:
            if deltas["mae"] is not None and deltas["mae"] >= mae_increase_threshold_pct:
                alerts.append(f"MAE가 기준 기간보다 {deltas['mae']:.1f}% 증가했습니다.")
            if deltas["rmse"] is not None and deltas["rmse"] >= rmse_increase_threshold_pct:
                alerts.append(f"RMSE가 기준 기간보다 {deltas['rmse']:.1f}% 증가했습니다.")
            status = "WARNING" if alerts else "OK"

        return RegressionPerformanceComparison(
            reference=reference_metrics,
            current=current_metrics,
            relative_deltas_pct=deltas,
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
        min_group_samples: int = 30,
    ) -> pd.DataFrame:
        """기간 또는 세그먼트별 회귀 성능을 표로 반환함"""
        if isinstance(min_group_samples, bool) or not isinstance(min_group_samples, (int, np.integer)) or min_group_samples < 1:
            raise ValueError("min_group_samples must be positive.")
        frame = _required_columns(predictions, [group_col, actual_col, prediction_col])
        rows: list[dict[str, object]] = []
        for group_value, group_frame in frame.groupby(group_col, dropna=False, sort=False):
            row: dict[str, object] = {group_col: group_value, "n_samples": len(group_frame)}
            if len(group_frame) < min_group_samples:
                row.update(
                    {
                        "status": "INSUFFICIENT_DATA",
                        "mae": np.nan,
                        "rmse": np.nan,
                        "mape_pct": np.nan,
                        "wape_pct": np.nan,
                        "r_squared": np.nan,
                    }
                )
            else:
                result = cls.evaluate_regression_predictions(
                    group_frame[actual_col].to_numpy(), group_frame[prediction_col].to_numpy()
                )
                row.update({"status": "OK", **result.__dict__})
            rows.append(row)
        return pd.DataFrame(rows)


def _validate_binary_inputs(
    actual: Sequence[int | bool] | np.ndarray, probability: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """이진 라벨과 확률 벡터를 검사함"""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(probability, dtype=float)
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
    y = np.asarray(actual, dtype=float)
    predicted = np.asarray(prediction, dtype=float)
    if y.ndim != 1 or predicted.ndim != 1 or len(y) != len(predicted):
        raise ValueError("actual and prediction must be one-dimensional arrays of equal length.")
    if len(y) == 0 or not np.all(np.isfinite(y)) or not np.all(np.isfinite(predicted)):
        raise ValueError("actual and prediction must be non-empty and finite.")
    return y, predicted


def _calibration_summary(y: np.ndarray, probability: np.ndarray, n_bins: int) -> tuple[pd.DataFrame, float, float]:
    """균등 너비 bins별 예측 확률과 관측 비율의 차이를 계산함"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    assignments = np.minimum(np.digitize(probability, edges[1:-1], right=False), n_bins - 1)
    rows: list[dict[str, float | int]] = []
    weighted_errors: list[tuple[int, float]] = []
    for bin_index in range(n_bins):
        mask = assignments == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        mean_probability = float(probability[mask].mean())
        observed_rate = float(y[mask].mean())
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
    return pd.DataFrame(rows), ece, mce


def _required_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """입력 프레임에 필요한 열이 있는지 확인함"""
    if column not in frame.columns:
        raise ValueError(f"Required column '{column}' is missing.")
    return frame[column]


def _required_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """입력 프레임에 필요한 열이 모두 있는지 확인함"""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Required columns are missing: {', '.join(missing)}")
    return frame


def _difference(reference: float | None, current: float | None) -> float | None:
    """현재 값에서 기준 값을 뺀 차이를 계산함"""
    if reference is None or current is None:
        return None
    return current - reference


def _relative_increase_pct(reference: float, current: float) -> float | None:
    """기준 오차 대비 현재 오차의 상대 증가율을 계산함"""
    if reference == 0.0:
        return 0.0 if current == 0.0 else float("inf")
    return (current - reference) / abs(reference) * 100.0
