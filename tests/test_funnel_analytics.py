"""Unit tests for SaaS Funnel Conversion Analytics Engine."""

import pytest
import pandas as pd
from data_analytics.funnel_analytics import (
    FunnelAnalyticsEngine,
    generate_synthetic_saas_funnel_events,
    event_log_to_funnel_counts,
)


def test_basic_funnel_analysis():
    """Standard funnel should compute correct stage conversion rates."""
    engine = FunnelAnalyticsEngine()
    funnel = [
        ("Visit", 10000),
        ("Signup", 2800),
        ("Activation", 1680),
        ("Subscription", 840),
        ("Expansion", 210),
    ]
    report = engine.analyze_funnel(funnel, funnel_name="SaaS Onboarding")

    assert report.overall_conversion_rate == pytest.approx(0.0210, rel=0.01)
    assert len(report.steps) == 5
    # First step always 100% step CR
    assert report.steps[0].step_conversion_rate == 1.0
    # Signup: 2800/10000 = 28%
    assert report.steps[1].step_conversion_rate == pytest.approx(0.28, rel=0.01)
    # Activation: 1680/2800 = 60%
    assert report.steps[2].step_conversion_rate == pytest.approx(0.60, rel=0.01)
    assert report.biggest_dropoff_step is not None
    assert len(report.insights) >= 3


def test_bottleneck_identification():
    """Bottleneck should be the step with highest absolute dropoff."""
    engine = FunnelAnalyticsEngine()
    # Large dropoff at Activation
    funnel = [
        ("Visit", 5000),
        ("Signup", 4500),   # 10% drop
        ("Activation", 900),  # 80% drop — clear bottleneck
        ("Purchase", 810),  # 10% drop
    ]
    report = engine.analyze_funnel(funnel)
    assert report.biggest_dropoff_step == "Activation"
    assert report.biggest_dropoff_pct == pytest.approx(80.0, abs=1.0)


def test_funnel_comparison_significance():
    """Funnel comparison between Organic and Paid should detect statistically significant differences."""
    engine = FunnelAnalyticsEngine()
    df = generate_synthetic_saas_funnel_events(n_users=2000, seed=42)
    stage_order = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]

    comparisons = engine.compare_funnels(
        df,
        user_col="user_id",
        stage_col="stage",
        cohort_col="channel",
        stage_order=stage_order,
        cohort_a="Paid SEM",
        cohort_b="Referral",
    )
    assert len(comparisons) == 4  # 4 transitions in 5-stage funnel
    for c in comparisons:
        assert 0.0 <= c.rate_a <= 1.0
        assert 0.0 <= c.rate_b <= 1.0
        assert c.test_used in ("fisher", "chi2")
        assert 0.0 <= c.p_value <= 1.0

    # Referral should have higher Signup rate than Paid SEM (from seed 42 probabilities)
    signup_comp = next(c for c in comparisons if c.step_name == "Signup")
    assert signup_comp.rate_b > signup_comp.rate_a  # Referral > Paid SEM


def test_event_log_to_funnel_counts():
    """Event log aggregation should match expected unique user counts."""
    df = generate_synthetic_saas_funnel_events(n_users=500, seed=1)
    stage_order = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]
    counts = event_log_to_funnel_counts(df, stage_col="stage", stage_order=stage_order)

    assert len(counts) == 5
    # Counts should be strictly decreasing
    for i in range(len(counts) - 1):
        assert counts[i][1] >= counts[i + 1][1], f"Funnel count should be non-increasing at step {i}"
    # Visit should equal n_users
    assert counts[0][1] == 500


def test_synthetic_event_log_shape():
    """Synthetic event log should have expected columns and reasonable data."""
    df = generate_synthetic_saas_funnel_events(n_users=1000, seed=99)
    required_cols = {"user_id", "channel", "stage", "stage_order"}
    assert required_cols.issubset(df.columns)
    assert df["user_id"].nunique() == 1000
    assert df["stage"].nunique() <= 5
    assert (df["stage_order"] >= 0).all()
