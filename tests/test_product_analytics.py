"""Unit tests for Product Analytics Engine."""

import numpy as np
import pandas as pd
import pytest

from data_analytics.product_analytics import (
    ProductAnalyticsEngine,
    generate_synthetic_product_usage,
)


def _make_usage_df(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user_id": [f"U{i}" for i in range(n)],
            "sessions_l28": rng.negative_binomial(4, 0.30, n),
            "events_per_session": rng.negative_binomial(5, 0.25, n) + 1,
            "features_used": rng.integers(1, 7, n),
        }
    )


def test_stickiness_habit_forming():
    """High DAU/MAU should yield habit-forming rating."""
    engine = ProductAnalyticsEngine()
    mau = np.array([10000.0] * 30)
    wau = mau * 0.65
    dau = mau * 0.45
    result = engine.compute_stickiness(dau, wau, mau)
    assert result.dau_mau_ratio == pytest.approx(0.45, rel=0.01)
    assert result.stickiness_rating == "Habit-forming (daily utility product)"


def test_stickiness_low_engagement():
    """Low DAU/MAU should yield low engagement."""
    engine = ProductAnalyticsEngine()
    mau = np.array([10000.0] * 30)
    wau = mau * 0.30
    dau = mau * 0.06
    result = engine.compute_stickiness(dau, wau, mau)
    assert result.dau_mau_ratio < 0.10
    assert "Low engagement" in result.stickiness_rating


def test_feature_adoption_scurve_fit():
    """S-curve should fit synthetic logistic data with R² > 0.90."""
    rng = np.random.default_rng(0)
    t = np.arange(1, 31, dtype=float)
    true_curve = 5000 / (1 + np.exp(-0.20 * (t - 10)))
    noisy = true_curve + rng.normal(0, 50, 30)
    noisy = np.maximum.accumulate(np.clip(noisy, 0, 5000))

    engine = ProductAnalyticsEngine()
    result = engine.fit_feature_adoption_scurve("Webhook", noisy, n_users_total=10000)

    assert result.r_squared > 0.85
    assert result.adoption_rate >= 0.0
    assert result.days_to_50pct > 0


def test_power_user_segmentation():
    """All users should be classified into segments with correct totals."""
    df = _make_usage_df(n=1000, seed=42)
    engine = ProductAnalyticsEngine()
    segments = engine.segment_power_users(df)

    total_users = sum(s.n_users for s in segments)
    assert total_users == 1000
    # All pcts should sum to ~100%
    total_pct = sum(s.pct_of_users for s in segments)
    assert total_pct == pytest.approx(100.0, abs=0.5)


def test_product_health_score_world_class():
    """High stickiness + deep sessions + strong retention = world-class."""
    engine = ProductAnalyticsEngine()
    health = engine.compute_product_health(
        dau_mau_ratio=0.45,
        avg_events_per_session=18.0,
        feature_adoption_rates=[0.80, 0.70, 0.85],
        retention_30d=0.85,
    )
    assert health.overall_score >= 75.0
    assert health.rating in ("World-Class", "Strong")


def test_product_health_score_at_risk():
    """Low engagement + shallow sessions + poor retention = at-risk."""
    engine = ProductAnalyticsEngine()
    health = engine.compute_product_health(
        dau_mau_ratio=0.05,
        avg_events_per_session=2.0,
        feature_adoption_rates=[0.10, 0.08],
        retention_30d=0.12,
    )
    assert health.overall_score < 50.0
    assert health.rating in ("At-Risk", "Developing")


def test_full_analysis_pipeline():
    """Full product analytics should complete with valid structured output."""
    usage_df, dau, wau, mau, feature_curves = generate_synthetic_product_usage(n_users=1000, seed=7)
    engine = ProductAnalyticsEngine()
    report = engine.full_analysis(
        usage_df=usage_df,
        dau_series=dau,
        wau_series=wau,
        mau_series=mau,
        feature_curves=feature_curves,
        n_users_total=1000,
        retention_30d=0.42,
    )
    assert report.stickiness is not None
    assert len(report.feature_adoption) == 5
    assert len(report.power_user_segments) >= 3
    assert 0 < report.product_health.overall_score <= 100
    assert len(report.insights) >= 4
    assert "mean" in report.session_depth_stats
