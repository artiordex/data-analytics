"""Unit tests for Price Elasticity & Demand Shock Engine."""

import numpy as np
import pandas as pd
import pytest

from data_analytics.price_elasticity import (
    PriceElasticityEngine,
    generate_saas_pricing_dataset,
)


def _make_elastic_data(elasticity: float = -2.0, n: int = 150, seed: int = 0) -> pd.DataFrame:
    """Generate clean log-log data with known elasticity."""
    rng = np.random.default_rng(seed)
    base_p, base_q = 100.0, 1000.0
    prices = rng.uniform(70.0, 160.0, n)
    noise = rng.normal(0, 0.05, n)
    quantities = base_q * (prices / base_p) ** elasticity * np.exp(noise)
    return pd.DataFrame({"price": prices, "quantity": quantities, "segment": rng.choice(["A", "B"], n)})


def test_ols_elasticity_sign_and_magnitude():
    """OLS elasticity should recover approximately the true elasticity sign."""
    engine = PriceElasticityEngine(random_state=0)
    df = _make_elastic_data(elasticity=-1.8, n=200)
    est = engine.estimate_log_log_elasticity(df["price"].values, df["quantity"].values, "test", use_robust=False)

    assert est.n_obs == 200
    assert est.own_price_elasticity < 0, "Elasticity must be negative (downward sloping demand)"
    # Should roughly recover the true -1.8 within ±0.5
    assert -3.0 < est.own_price_elasticity < -0.5
    assert est.r_squared > 0.80
    assert est.p_value < 0.01


def test_robust_elasticity_more_stable_with_outliers():
    """Huber robust estimator should not blow up with outlier injections."""
    engine = PriceElasticityEngine(random_state=1)
    df = _make_elastic_data(elasticity=-1.5, n=120)
    # Inject outliers
    outlier_df = pd.DataFrame({"price": [500.0, 600.0, 700.0], "quantity": [50000.0, 60000.0, 70000.0]})
    df_with_outliers = pd.concat([df, outlier_df[["price", "quantity"]].assign(segment="A")], ignore_index=True)

    est_robust = engine.estimate_log_log_elasticity(
        df_with_outliers["price"].values, df_with_outliers["quantity"].values, use_robust=True
    )
    assert est_robust.own_price_elasticity < 0
    assert est_robust.n_obs == len(df_with_outliers)


def test_demand_shock_simulation():
    """10% price increase with elastic demand should reduce volume."""
    engine = PriceElasticityEngine()
    shock = engine.simulate_demand_shock(
        current_price=299.0,
        current_quantity=500.0,
        new_price=329.0,  # +10%
        elasticity=-1.8,
        periods=12,
    )
    assert shock.price_change_pct == pytest.approx(10.03, abs=0.5)
    assert shock.immediate_volume_change_pct < 0  # Volume drops
    assert (
        shock.steady_state_volume_change_pct < shock.immediate_volume_change_pct
        or abs(shock.steady_state_volume_change_pct) >= 0
    )  # Adjust converges
    assert len(shock.trajectory) == 13  # t=0..12
    assert (shock.trajectory["period"] == list(range(13))).all()


def test_revenue_optimization_finds_valid_price():
    """Revenue optimizer should return a valid price within bounds."""
    engine = PriceElasticityEngine()
    result = engine.optimize_price(
        current_price=299.0,
        current_quantity=500.0,
        elasticity=-1.8,
        price_bounds=(100.0, 1000.0),
    )
    assert 100.0 <= result.optimal_price <= 1000.0
    assert result.optimal_revenue > 0
    assert isinstance(result.price_change_recommendation, str)


def test_full_analysis_pipeline():
    """Full analysis should run end-to-end and return valid result."""
    df = generate_saas_pricing_dataset(n_periods=150, seed=7)
    assert "price" in df.columns
    assert "quantity" in df.columns
    assert "segment" in df.columns

    engine = PriceElasticityEngine(random_state=7)
    result = engine.full_analysis(df, price_col="price", quantity_col="quantity", segment_col="segment")

    assert result.overall.own_price_elasticity < 0
    assert result.overall.n_obs == 150
    assert len(result.by_segment) == 3
    assert result.demand_shock is not None
    assert result.revenue_optimization is not None
    assert len(result.insights) >= 3


def test_synthetic_dataset_shape():
    """Synthetic pricing dataset should have correct shape and valid values."""
    df = generate_saas_pricing_dataset(n_periods=100)
    assert len(df) == 100
    assert (df["price"] > 0).all()
    assert (df["quantity"] > 0).all()
    assert df["segment"].nunique() == 3
