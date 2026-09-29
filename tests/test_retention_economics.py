"""Unit tests for Retention Economics Engine."""

import pytest
import numpy as np
from data_analytics.retention_economics import (
    RetentionEconomicsEngine,
    generate_synthetic_cohort_specs,
)


def test_cohort_retention_grr_monotone():
    """GRR should be ≤ 100% and monotonically non-increasing."""
    engine = RetentionEconomicsEngine()
    result = engine.compute_cohort_retention(
        cohort_label="Q1",
        initial_customers=100,
        initial_mrr=100_000.0,
        monthly_churn_rate=0.02,
        monthly_expansion_rate=0.0,  # no expansion → GRR = NRR
        n_months=24,
    )
    assert result.grr_12m <= 100.0
    assert result.nrr_12m <= 100.0  # no expansion, so NRR ≤ GRR
    grr_values = result.period_data["grr"].values
    diffs = np.diff(grr_values)
    assert np.all(diffs <= 0.0001)  # non-increasing (allow float noise)


def test_cohort_nrr_above_100_with_expansion():
    """With strong expansion, NRR should exceed 100% (negative net churn)."""
    engine = RetentionEconomicsEngine()
    result = engine.compute_cohort_retention(
        cohort_label="Enterprise",
        initial_customers=50,
        initial_mrr=500_000.0,
        monthly_churn_rate=0.005,   # very low churn
        monthly_expansion_rate=0.03,  # 3% expansion per month
        n_months=12,
    )
    assert result.nrr_12m > 100.0, "Strong expansion should yield NRR > 100%"
    assert result.ltv_per_customer > 0.0


def test_mrr_waterfall_accounting():
    """MRR waterfall should balance: ending = starting + new + expansion - contraction - churn."""
    engine = RetentionEconomicsEngine()
    waterfall = engine.build_mrr_waterfall(
        periods=["Jan", "Feb", "Mar"],
        new_mrr=[10000, 12000, 11000],
        expansion_mrr=[3000, 3500, 4000],
        contraction_mrr=[1000, 1500, 1200],
        churn_mrr=[2000, 2500, 2200],
        starting_mrr=100_000.0,
    )
    assert len(waterfall) == 3
    for w in waterfall:
        expected_end = w.starting_mrr + w.new_mrr + w.expansion_mrr - w.contraction_mrr - w.churn_mrr
        assert w.ending_mrr == pytest.approx(expected_end, abs=1.0)


def test_churn_roi_positive_arr_delta():
    """Churn improvement should yield positive ARR delta."""
    engine = RetentionEconomicsEngine()
    result = engine.simulate_churn_roi(
        baseline_monthly_churn_pct=2.0,
        improvement_bps=50,   # 0.50pp improvement
        baseline_arr=5_000_000.0,
        avg_customers=500,
        avg_ltv=50_000.0,
        csm_investment=100_000.0,
        n_months=12,
    )
    assert result.arr_delta > 0, "Reducing churn should increase ARR"
    assert result.arr_delta_pct > 0.0
    assert result.ltv_delta_per_customer > 0.0
    assert result.improved_monthly_churn_pct < result.baseline_monthly_churn_pct


def test_full_report_runs():
    """Full report should run end-to-end with valid output."""
    specs = generate_synthetic_cohort_specs(n_cohorts=3, seed=99)
    engine = RetentionEconomicsEngine()
    report = engine.full_report(
        cohort_specs=specs,
        baseline_arr=2_000_000.0,
        avg_customers=200,
    )
    assert len(report.cohort_metrics) == 3
    assert len(report.mrr_waterfall) == 6  # 6 months synthetic waterfall
    assert report.portfolio_grr > 0.0
    assert report.portfolio_nrr > 0.0
    assert len(report.insights) >= 5
    assert report.churn_roi.arr_delta != 0.0


def test_synthetic_cohort_specs():
    """Synthetic specs should have valid positive values."""
    specs = generate_synthetic_cohort_specs(n_cohorts=4)
    assert len(specs) == 4
    for s in specs:
        assert s["customers"] > 0
        assert s["mrr"] > 0
        assert 0 < s["churn_rate"] < 0.10
        assert 0 < s["expansion_rate"] < 0.10
