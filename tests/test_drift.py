"""Unit tests for Data Drift Detector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_analytics.drift import DataDriftDetector


def test_psi_and_drift_detection() -> None:
    np.random.seed(42)
    n = 200

    ref = pd.DataFrame(
        {
            "metric_stable": np.random.normal(100, 10, n),
            "metric_drift": np.random.normal(100, 10, n),
            "cat_stable": np.random.choice(["A", "B"], n, p=[0.6, 0.4]),
        }
    )

    cur = pd.DataFrame(
        {
            "metric_stable": np.random.normal(101, 10, n),  # Stable
            "metric_drift": np.random.normal(150, 15, n),  # Drifted
            "cat_stable": np.random.choice(["A", "B"], n, p=[0.58, 0.42]),
        }
    )

    summary = DataDriftDetector.compare_datasets(ref, cur)
    assert summary.total_features_evaluated == 3
    assert "metric_drift" in summary.critical_drift_features
    assert "metric_stable" not in summary.critical_drift_features
    assert summary.dataset_drift_detected is True
    assert len(summary.summary_dataframe) == 3
