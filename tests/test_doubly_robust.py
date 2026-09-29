"""Unit and integration tests for Doubly Robust (AIPW) Causal Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_analytics.doubly_robust import (
    DoublyRobustEngine,
    DoublyRobustResult,
    EstimatorComparison,
)


def test_generate_confounded_saas_experiment():
    df = DoublyRobustEngine.generate_confounded_saas_experiment(n_samples=600, true_ate=15.0, seed=42)
    assert len(df) == 600
    assert "user_id" in df.columns
    assert "treatment" in df.columns
    assert "subsequent_ltv" in df.columns
    assert "prior_spend" in df.columns

    # Check that selection bias exists: treated group has higher prior_spend
    treated_spend = df[df["treatment"] == 1]["prior_spend"].mean()
    control_spend = df[df["treatment"] == 0]["prior_spend"].mean()
    assert treated_spend > control_spend


def test_doubly_robust_fit_and_debiasing():
    df = DoublyRobustEngine.generate_confounded_saas_experiment(n_samples=1000, true_ate=15.0, seed=123)

    result = DoublyRobustEngine.fit(
        df=df,
        treatment_col="treatment",
        outcome_col="subsequent_ltv",
        covariate_cols=["prior_spend", "tenure_months", "weekly_active_days", "support_tickets"],
    )

    assert isinstance(result, DoublyRobustResult)
    assert result.total_samples == 1000
    assert result.treated_count > 0
    assert result.control_count > 0

    comp = result.comparison
    assert isinstance(comp, EstimatorComparison)

    # True ATE is 15.0. AIPW should be within [12.0, 18.0]
    assert 12.0 <= comp.aipw_doubly_robust_estimate <= 18.0
    # Naive difference is severely positively biased by confounding (> 20.0)
    assert comp.naive_difference > comp.aipw_doubly_robust_estimate
    assert comp.confounding_bias_gap > 3.0

    # Statistical significance
    assert comp.aipw_p_value < 0.05
    assert result.is_statistically_significant

    # Check common support diagnostic
    assert not result.propensity_overlap_df.empty
    assert "Min_PS" in result.propensity_overlap_df.columns
    assert "Max_PS" in result.propensity_overlap_df.columns

    # Check insights
    assert len(result.insights) >= 3
    assert any("selection bias" in ins.lower() for ins in result.insights)
