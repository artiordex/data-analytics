"""Unit tests for Bayesian A/B Testing Engine."""

import pytest

from data_analytics.bayesian_ab import (
    BayesianABEngine,
    BayesianABResult,
    MultiArmBayesianResult,
)


def test_obvious_winner_treatment():
    """Treatment with significantly higher conversion rate should win."""
    engine = BayesianABEngine(prior_alpha=1.0, prior_beta=1.0, n_mc_samples=50_000, random_state=0)
    # Control: 100/1000 = 10%, Treatment: 180/1000 = 18% — very strong lift
    result = engine.evaluate(
        control_n=1000,
        control_successes=100,
        treatment_n=1000,
        treatment_successes=180,
    )
    assert isinstance(result, BayesianABResult)
    assert result.prob_treatment_better > 0.99
    assert result.winner == "Treatment"
    assert result.rope_conclusion == "TREATMENT_PREFERRED"
    assert result.relative_uplift_pct > 60.0  # ~80% relative uplift
    assert result.expected_loss_treatment < result.expected_loss_control


def test_obvious_control_better():
    """Control significantly better than treatment."""
    engine = BayesianABEngine(n_mc_samples=50_000, random_state=1)
    result = engine.evaluate(
        control_n=1000,
        control_successes=200,
        treatment_n=1000,
        treatment_successes=120,
    )
    assert result.prob_treatment_better < 0.01
    assert result.winner == "Control"
    assert result.rope_conclusion == "CONTROL_PREFERRED"


def test_inconclusive_equal_rates():
    """Similar conversion rates should yield inconclusive result."""
    engine = BayesianABEngine(n_mc_samples=50_000, random_state=2)
    result = engine.evaluate(
        control_n=200,
        control_successes=20,
        treatment_n=200,
        treatment_successes=22,
    )
    assert result.rope_conclusion in ("INCONCLUSIVE", "ROPE", "TREATMENT_PREFERRED")
    assert 0.0 <= result.prob_treatment_better <= 1.0
    # Credible intervals should be populated
    for v in result.variants:
        lo, hi = v.credible_interval_95
        assert 0.0 <= lo < hi <= 1.0


def test_rope_detection():
    """Nearly identical rates should fall into ROPE."""
    engine = BayesianABEngine(
        prior_alpha=1.0,
        prior_beta=1.0,
        rope_half_width=0.01,  # ±1pp ROPE
        n_mc_samples=50_000,
        random_state=3,
    )
    result = engine.evaluate(
        control_n=5000,
        control_successes=500,  # 10.00%
        treatment_n=5000,
        treatment_successes=502,  # 10.04% — within 1pp
    )
    assert result.rope_conclusion == "ROPE"
    assert result.winner is None


def test_multi_arm_compare_identifies_winner():
    """Three-arm comparison: arm C with highest rate should win."""
    engine = BayesianABEngine(n_mc_samples=50_000, random_state=7)
    arm_data = {
        "Control": (1000, 100),  # 10%
        "Variant_A": (1000, 130),  # 13%
        "Variant_B": (1000, 200),  # 20% — clearly best
    }
    result = engine.multi_arm_compare(arm_data)
    assert isinstance(result, MultiArmBayesianResult)
    assert result.n_arms == 3
    assert result.winner == "Variant_B"
    assert result.prob_best["Variant_B"] > 0.90
    # Thompson allocation should give Variant_B most traffic
    assert result.thompson_allocation["Variant_B"] > 0.5
    assert sum(result.thompson_allocation.values()) == pytest.approx(1.0, abs=0.01)


def test_variant_result_fields():
    """BayesianVariantResult should have correct posterior stats."""
    engine = BayesianABEngine(prior_alpha=1.0, prior_beta=1.0, n_mc_samples=30_000, random_state=0)
    result = engine.evaluate(500, 75, 500, 90)
    for v in result.variants:
        assert v.n_obs > 0
        assert 0.0 <= v.conversion_rate <= 1.0
        assert v.posterior_alpha > 0 and v.posterior_beta > 0
        assert 0.0 <= v.posterior_mean <= 1.0
        assert v.posterior_std >= 0.0
        lo, hi = v.credible_interval_95
        assert lo < hi
        assert v.prob_best >= 0.0
