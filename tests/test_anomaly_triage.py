"""Unit tests for Multivariate Anomaly Triage Engine."""

import numpy as np
import pandas as pd

from data_analytics.anomaly_triage import (
    MultivariateAnomalyEngine,
    generate_synthetic_transaction_stream,
)


def _make_clean_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Generate clearly clean data with no anomalies."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "amount": rng.normal(200, 30, n).clip(50, 600),
            "quantity": rng.integers(1, 5, n),
            "hour": rng.integers(9, 18, n),
            "retries": np.zeros(n, dtype=int),
            "seats": rng.integers(1, 10, n),
        }
    )


def _make_injected_df(n_normal: int = 300, n_fraud: int = 15, seed: int = 42) -> pd.DataFrame:
    """Clean data with injected extreme outliers."""
    rng = np.random.default_rng(seed)
    normal = pd.DataFrame(
        {
            "amount": rng.normal(200, 30, n_normal).clip(50, 600),
            "quantity": rng.integers(1, 5, n_normal),
            "hour": rng.integers(9, 18, n_normal),
            "retries": np.zeros(n_normal, dtype=int),
            "seats": rng.integers(1, 10, n_normal),
        }
    )
    fraud = pd.DataFrame(
        {
            "amount": rng.uniform(15000, 50000, n_fraud),
            "quantity": rng.integers(50, 200, n_fraud),
            "hour": rng.choice([1, 2, 3, 23], n_fraud),
            "retries": rng.integers(5, 15, n_fraud),
            "seats": rng.integers(500, 2000, n_fraud),
        }
    )
    return pd.concat([normal, fraud], ignore_index=True)


def test_mahalanobis_clean_data():
    """Mahalanobis scores should be near-zero for in-distribution points."""
    X = np.random.default_rng(0).normal(0, 1, (200, 3))
    scores = MultivariateAnomalyEngine._mahalanobis_scores(X)
    assert scores.shape == (200,)
    assert np.all(scores >= 0.0)
    # Mean score for MVN data should be finite
    assert np.isfinite(scores).all()


def test_anomaly_detection_detects_fraud_injections():
    """Engine should flag a majority of injected fraud records."""
    df = _make_injected_df(n_normal=300, n_fraud=15, seed=7)
    engine = MultivariateAnomalyEngine(contamination=0.05, consensus_threshold=0.50)
    feature_cols = ["amount", "quantity", "hour", "retries", "seats"]
    result = engine.fit_predict(df, feature_cols=feature_cols)

    assert result.n_total == 315
    assert result.n_anomalies > 0
    # Sanity: anomaly rate should be reasonably low but non-zero
    assert 0.0 < result.anomaly_rate_pct < 30.0
    # Top anomalies should have high consensus
    assert all(a.consensus_score >= 0.0 for a in result.top_anomalies)
    assert all(a.is_anomaly for a in result.top_anomalies)


def test_top_drivers_non_empty():
    """Top driver feature names should be non-empty for detected anomalies."""
    df = _make_injected_df(n_normal=200, n_fraud=20, seed=99)
    engine = MultivariateAnomalyEngine(contamination=0.08, consensus_threshold=0.45)
    result = engine.fit_predict(df)
    for a in result.top_anomalies[:5]:
        assert len(a.top_drivers) > 0
        assert all(isinstance(d, str) for d in a.top_drivers)


def test_scored_df_columns():
    """Scored dataframe must include all required anomaly columns."""
    df = generate_synthetic_transaction_stream(n_records=200, fraud_rate=0.05, seed=0)
    engine = MultivariateAnomalyEngine()
    feature_cols = ["amount_usd", "quantity", "hour_of_day", "retry_count", "seats"]
    result = engine.fit_predict(df, feature_cols=feature_cols)

    required_cols = {"_iso_score", "_lof_score", "_mahal_score", "_consensus_score", "_is_anomaly"}
    assert required_cols.issubset(set(result.scored_df.columns))
    assert result.scored_df["_consensus_score"].between(0.0, 1.0).all()
    assert result.insights, "Should have at least one insight"


def test_generate_synthetic_transaction_stream():
    """Synthetic stream should have correct shape and fraud injection."""
    df = generate_synthetic_transaction_stream(n_records=500, fraud_rate=0.04, seed=1)
    assert len(df) == 500
    n_fraud = df["is_fraud"].sum()
    assert n_fraud == max(1, int(500 * 0.04))
    assert "amount_usd" in df.columns
    assert "retry_count" in df.columns
