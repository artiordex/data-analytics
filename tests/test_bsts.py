"""Unit and integration tests for Bayesian Structural Time Series (BSTS) Causal Impact Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_analytics.bsts import (
    BayesianStructuralTimeSeriesEngine,
    BSTSResult,
    CausalImpactMetrics,
)


def test_generate_synthetic_intervention_series():
    df = BayesianStructuralTimeSeriesEngine.generate_synthetic_intervention_series(
        n_days=90,
        intervention_day=60,
        true_lift=30.0,
        seed=42,
    )
    assert len(df) == 90
    assert "date" in df.columns
    assert "revenue" in df.columns
    assert "market_index" in df.columns
    assert "organic_traffic" in df.columns
    assert "is_post_intervention" in df.columns
    assert df["is_post_intervention"].sum() == 30


def test_bsts_causal_impact_with_controls():
    df = BayesianStructuralTimeSeriesEngine.generate_synthetic_intervention_series(
        n_days=100,
        intervention_day=70,
        true_lift=35.0,
        seed=123,
    )

    result = BayesianStructuralTimeSeriesEngine.fit_causal_impact(
        df=df,
        time_col="date",
        outcome_col="revenue",
        post_col="is_post_intervention",
        control_cols=["market_index", "organic_traffic"],
        seasonal_period=7,
    )

    assert isinstance(result, BSTSResult)
    assert result.pre_period_length == 70
    assert result.post_period_length == 30
    assert isinstance(result.metrics, CausalImpactMetrics)

    # Check causal lift detection
    assert result.metrics.absolute_lift > 0
    # True lift is ~35 per day for 30 days => ~1050
    assert result.metrics.absolute_lift > 500
    assert result.metrics.relative_lift_pct > 15.0
    assert result.metrics.posterior_prob_positive_effect > 0.95
    assert result.metrics.is_statistically_significant

    # Check pointwise trajectory
    assert len(result.pointwise_df) == 30
    assert "actual" in result.pointwise_df.columns
    assert "counterfactual" in result.pointwise_df.columns
    assert "pointwise_lift" in result.pointwise_df.columns
    assert "cumulative_lift" in result.pointwise_df.columns

    # Check insights
    assert len(result.insights) >= 2
    assert "statistically significant" in result.insights[0].lower()


def test_bsts_causal_impact_univariate_without_controls():
    df = BayesianStructuralTimeSeriesEngine.generate_synthetic_intervention_series(
        n_days=80,
        intervention_day=55,
        true_lift=25.0,
        seed=999,
    )

    result = BayesianStructuralTimeSeriesEngine.fit_causal_impact(
        df=df,
        time_col="date",
        outcome_col="revenue",
        post_col="is_post_intervention",
        control_cols=None,
        seasonal_period=7,
    )

    assert isinstance(result, BSTSResult)
    assert result.pre_period_length == 55
    assert result.post_period_length == 25
    assert result.metrics.absolute_lift > 0
    assert result.metrics.posterior_prob_positive_effect > 0.90
