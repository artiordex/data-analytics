"""Unit and integration tests for Causal Sensitivity Analysis (Rosenbaum & Cinelli-Hazlett)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_analytics.sensitivity import (
    CausalSensitivityEngine,
    CausalSensitivityResult,
    CinelliHazlettResult,
    RosenbaumResult,
)


def test_generate_synthetic_study():
    df = CausalSensitivityEngine.generate_synthetic_study(n_samples=500, true_effect=15.0, seed=42)
    assert len(df) == 500
    assert "treatment" in df.columns
    assert "revenue" in df.columns
    assert "tenure_months" in df.columns
    assert "past_activity" in df.columns


def test_rosenbaum_bounds_monotonicity():
    rng = np.random.default_rng(123)
    # 80 pairs with positive treatment difference
    paired_diffs = rng.normal(12.0, 6.0, 80)

    result = CausalSensitivityEngine.rosenbaum_bounds(paired_diffs)
    assert isinstance(result, RosenbaumResult)
    assert result.n_pairs == 80
    assert result.gamma_star_threshold > 1.0
    assert not result.bounds_table.empty

    # Upper bound p-value must increase monotonically with gamma
    p_uppers = result.bounds_table["p_upper"].values
    for i in range(len(p_uppers) - 1):
        assert p_uppers[i] <= p_uppers[i + 1] + 1e-9


def test_cinelli_hazlett_and_full_robustness():
    df = CausalSensitivityEngine.generate_synthetic_study(n_samples=800, true_effect=14.0, seed=999)

    res = CausalSensitivityEngine.analyze_causal_robustness(
        df=df,
        treatment_col="treatment",
        outcome_col="revenue",
        covariate_cols=["tenure_months", "past_activity", "support_tickets"],
    )

    assert isinstance(res, CausalSensitivityResult)
    assert isinstance(res.rosenbaum, RosenbaumResult)
    assert isinstance(res.cinelli_hazlett, CinelliHazlettResult)

    ch = res.cinelli_hazlett
    assert ch.treatment_coef > 0
    assert ch.t_statistic > 0
    assert ch.partial_r2_treatment > 0
    assert ch.robustness_value_rv > 0
    assert len(ch.benchmark_covariates) == 3

    assert len(res.insights) >= 2
