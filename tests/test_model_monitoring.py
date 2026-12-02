# =============================================================================
# 파일명: test_model_monitoring.py
# 경로: tests/test_model_monitoring.py
# 목적: 모델 성능 모니터링의 입력과 경고 조건을 검증함
# 작성자: AI전략팀
# 작성일: 2026-11-28
# 수정일: 2026-11-28
# =============================================================================

"""기간별 성능 비교의 최소 표본 수와 회귀 오차 증가 경고를 검증함"""

from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
import pytest

from data_analytics import BinaryPerformanceComparison, ModelMonitoringEngine, RegressionPerformanceComparison


@pytest.fixture(
    params=[
        (ModelMonitoringEngine.compare_binary_windows, "probability_col"),
        (ModelMonitoringEngine.compare_regression_windows, "prediction_col"),
    ],
    ids=["binary", "regression"],
)
def compare_windows(
    request: pytest.FixtureRequest,
) -> Callable[..., BinaryPerformanceComparison | RegressionPerformanceComparison]:
    compare, score_column_arg = request.param
    reference = pd.DataFrame({"actual": [0, 1], "score": [0.1, 0.9]})
    current = reference.assign(score=1 - reference["score"])
    return partial(compare, reference, current, actual_col="actual", **{score_column_arg: "score"})


@pytest.mark.parametrize(
    "min_current_samples",
    [
        float("nan"),
        float("inf"),
        1.5,
        np.float64(2.0),
        True,
        np.bool_(True),
        0,
        -1,
        "2",
        np.timedelta64(2, "D"),
    ],
    ids=[
        "nan",
        "infinity",
        "fractional",
        "integral-float",
        "bool",
        "numpy-bool",
        "zero",
        "negative",
        "string",
        "timedelta",
    ],
)
def test_compare_windows_rejects_invalid_minimum(
    compare_windows: Callable[..., BinaryPerformanceComparison | RegressionPerformanceComparison],
    min_current_samples: object,
) -> None:
    with pytest.raises(ValueError, match="min_current_samples"):
        compare_windows(min_current_samples=min_current_samples)


@pytest.mark.parametrize(
    ("min_current_samples", "expected_status"),
    [(2, "WARNING"), (np.int64(2), "WARNING"), (3, "INSUFFICIENT_DATA")],
    ids=["python-int", "numpy-int", "insufficient"],
)
def test_compare_windows_applies_minimum(
    compare_windows: Callable[..., BinaryPerformanceComparison | RegressionPerformanceComparison],
    min_current_samples: int | np.integer,
    expected_status: str,
) -> None:
    comparison = compare_windows(min_current_samples=min_current_samples)

    assert comparison.current.n_samples == 2
    assert comparison.status == expected_status


@pytest.mark.parametrize(
    ("reference_errors", "current_errors", "expected_status", "expected_alert_metrics"),
    [
        ((1, 1), (1, 1), "OK", ()),
        ((0, 0), (0, 0), "OK", ()),
        ((1, 1), (0, 0), "OK", ()),
        ((0, 5), (3, 4), "WARNING", ("MAE",)),
        ((2, 2), (1, 3), "WARNING", ("RMSE",)),
        ((0, 0), (1, 1), "WARNING", ("MAE", "RMSE")),
    ],
    ids=["unchanged-error", "unchanged-perfect", "improved", "mae-only", "rmse-only", "worsened-from-perfect"],
)
def test_compare_regression_windows_zero_threshold(
    reference_errors: tuple[int, int],
    current_errors: tuple[int, int],
    expected_status: str,
    expected_alert_metrics: tuple[str, ...],
) -> None:
    actual = np.array([10.0, 20.0])
    reference = pd.DataFrame({"actual": actual, "prediction": actual + reference_errors})
    current = pd.DataFrame({"actual": actual, "prediction": actual + current_errors})

    comparison = ModelMonitoringEngine.compare_regression_windows(
        reference,
        current,
        actual_col="actual",
        prediction_col="prediction",
        min_current_samples=len(current),
        mae_increase_threshold_pct=0.0,
        rmse_increase_threshold_pct=0.0,
    )

    assert comparison.status == expected_status
    assert len(comparison.alerts) == len(expected_alert_metrics)
    for alert, metric in zip(comparison.alerts, expected_alert_metrics, strict=True):
        assert alert.startswith(metric)
