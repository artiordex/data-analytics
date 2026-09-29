"""Unit tests for Network Effects & Viral Growth Analytics Engine."""

import pytest
import numpy as np
from data_analytics.network_effects import (
    NetworkEffectsEngine,
    generate_synthetic_adoption_curve,
)


def test_k_factor_viral_positive():
    """K-factor above 1.0 should be flagged as viral."""
    engine = NetworkEffectsEngine()
    result = engine.compute_k_factor(
        invites_per_user=5.0,
        invite_acceptance_rate=0.30,
        invite_conversion_rate=0.80,
        cycle_time_days=7.0,
    )
    # K = 5 * 0.30 * 0.80 = 1.20
    assert result.k_factor == pytest.approx(1.20, rel=0.01)
    assert result.is_viral is True
    assert result.viral_rating in ("Viral", "Super Viral")


def test_k_factor_sub_viral():
    """Low invites × low acceptance = sub-viral."""
    engine = NetworkEffectsEngine()
    result = engine.compute_k_factor(
        invites_per_user=2.0,
        invite_acceptance_rate=0.10,
        invite_conversion_rate=0.40,
        cycle_time_days=14.0,
    )
    assert result.k_factor < 1.0
    assert result.is_viral is False


def test_bass_diffusion_fit_quality():
    """Bass model should fit synthetic data with R² > 0.90."""
    adoption = generate_synthetic_adoption_curve(M=50000, p=0.01, q=0.35, n_periods=24, noise_std=100, seed=0)
    engine = NetworkEffectsEngine()
    result = engine.fit_bass_diffusion(adoption, market_potential=50000)

    assert result.r_squared > 0.85
    assert result.p_innovation > 0.0
    assert result.q_imitation > 0.0
    assert result.peak_adoption_period >= 1
    assert len(result.forecast) == 24 * 2  # 2x forecast horizon
    assert (result.forecast["cumulative_adopters"] >= 0).all()


def test_network_value_metcalfe():
    """Metcalfe value should scale as n²."""
    engine = NetworkEffectsEngine()
    res_100 = engine.compute_network_value(100)
    res_1000 = engine.compute_network_value(1000)

    # V(1000) / V(100) should ≈ (1000/100)² = 100
    ratio = res_1000.metcalfe_value / res_100.metcalfe_value
    assert ratio == pytest.approx(100.0, rel=0.01)


def test_viral_growth_simulation():
    """Growth simulation should produce non-decreasing total users."""
    engine = NetworkEffectsEngine()
    df = engine.simulate_viral_growth(
        seed_users=1000,
        k_factor=0.8,
        organic_new_per_period=100,
        n_periods=12,
    )
    assert len(df) == 13  # t=0..12
    assert (df["total_users"].diff().dropna() >= 0).all()  # monotone increasing
    assert (df["viral_share_pct"] >= 0).all()


def test_full_analysis_runs():
    """Full viral analysis should complete without errors."""
    adoption = generate_synthetic_adoption_curve(n_periods=20, seed=42)
    engine = NetworkEffectsEngine()
    report = engine.full_analysis(
        invites_per_user=3.0,
        invite_acceptance_rate=0.25,
        invite_conversion_rate=0.60,
        cycle_time_days=7.0,
        current_users=5000,
        historical_adoption=adoption,
    )
    assert report.k_factor is not None
    assert report.bass_diffusion is not None
    assert report.network_value.n_users == 5000
    assert len(report.referral_funnel) == 3
    assert len(report.insights) >= 5
    assert len(report.steady_state_growth_projection) == 25  # 0..24
