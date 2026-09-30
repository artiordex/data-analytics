"""Unit tests for pure data analytics, statistical inference, and machine learning models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_analytics.ab_test import ABTestingEngine
from data_analytics.churn_model import ChurnPredictor
from data_analytics.forecasting import TimeSeriesForecaster
from data_analytics.profiling import DataProfiler
from data_analytics.rfm import RFMAnalyzer


@pytest.fixture
def mock_transactions() -> pd.DataFrame:
    # 30 transactions across 6 users with varying recency and frequency
    return pd.DataFrame(
        [
            {"user_id": f"U{i}", "transaction_date": f"2025-{m:02d}-15", "amount": 29000 if i % 2 == 0 else 99000}
            for i in range(1, 7)
            for m in range(1, 6)
        ]
    )


def test_rfm_analyzer(mock_transactions: pd.DataFrame) -> None:
    rfm = RFMAnalyzer.calculate_rfm(mock_transactions)
    assert len(rfm) == 6
    assert "r_score" in rfm.columns
    assert "f_score" in rfm.columns
    assert "m_score" in rfm.columns
    assert "segment" in rfm.columns
    assert rfm["r_score"].between(1, 5).all()

    summary = RFMAnalyzer.summarize_segments(rfm)
    assert not summary.empty
    assert "customer_count" in summary.columns
    assert "total_revenue" in summary.columns


def test_ab_testing_proportions() -> None:
    # A: 5000 visits, 250 conv (5.0%)
    # B: 5000 visits, 320 conv (6.4%)
    res = ABTestingEngine.test_proportions(count_a=250, nobs_a=5000, count_b=320, nobs_b=5000)
    assert res.is_significant is True
    assert res.relative_lift_pct == 28.0
    assert res.p_value < 0.05
    assert "향상되었습니다" in res.recommendation


def test_ab_sample_size_calculator() -> None:
    size = ABTestingEngine.calculate_required_sample_size(baseline_rate=0.05, min_detectable_effect_relative=0.10)
    assert size > 1000
    assert isinstance(size, int)


def test_churn_predictor_training() -> None:
    np.random.seed(42)
    # Generate mock user features with binary target
    n = 100
    df = pd.DataFrame(
        {
            "user_id": [f"U_{i}" for i in range(n)],
            "total_spend": np.random.uniform(20000, 500000, n),
            "transaction_count": np.random.randint(1, 20, n),
            "avg_ticket_size": np.random.uniform(20000, 100000, n),
            "tenure_days": np.random.randint(30, 400, n),
            "days_since_last_payment": np.random.randint(5, 120, n),
            "payment_frequency_ratio": np.random.uniform(0.01, 0.5, n),
            "is_churned": np.random.choice([0, 1], size=n, p=[0.7, 0.3]),
        }
    )

    results, eval_res = ChurnPredictor.train_and_predict(df)
    assert len(results) == n
    assert "churn_probability" in results.columns
    assert "risk_tier" in results.columns
    assert eval_res.roc_auc >= 0.5
    assert len(eval_res.feature_importances) > 0


def test_time_series_forecaster() -> None:
    # 12 months linear increasing trend
    periods = pd.date_range("2025-01-01", periods=12, freq="MS")
    df = pd.DataFrame(
        {
            "period": periods,
            "mrr": [1000000 + i * 200000 for i in range(12)],
        }
    )

    decomp = TimeSeriesForecaster.decompose_series(df, period=3)
    assert "trend" in decomp.columns

    res = TimeSeriesForecaster.forecast_metric(df, periods_ahead=3)
    assert len(res.forecast_series) == 3
    assert res.trend_direction == "UPWARD"
    assert res.forecast_series.iloc[0]["forecast_value"] > df.iloc[-1]["mrr"]


def test_data_profiler() -> None:
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "revenue": np.random.exponential(scale=50000, size=50),
            "orders": np.random.poisson(lam=5, size=50),
            "category": np.random.choice(["A", "B", "C"], size=50),
        }
    )

    report = DataProfiler.profile_dataset(df)
    assert len(report.numeric_summary) == 2
    assert "skewness" in report.numeric_summary.columns
    assert len(report.categorical_summary) == 1
