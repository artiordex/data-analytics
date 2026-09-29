"""Unit tests for Synthetic Control Method (SCM) and Interrupted Time Series Analysis (ITSA)."""

from __future__ import annotations

import pandas as pd
import pytest

from data_analytics.synthetic_control import SyntheticControlEngine


def test_synthetic_control_estimation() -> None:
    panel = SyntheticControlEngine.generate_synthetic_panel_data(
        n_donors=5,
        n_pre=12,
        n_post=6,
        true_effect=100.0,
        random_state=42,
    )

    scm_res = SyntheticControlEngine.fit_synthetic_control(
        panel_df=panel,
        time_col="period",
        unit_col="region",
        outcome_col="revenue",
        treated_unit="Seoul_Treated",
        intervention_time="2025-M13",
    )

    assert scm_res.treated_unit == "Seoul_Treated"
    assert len(scm_res.donor_weights) > 0
    # Weights must sum to approx 1.0
    assert 0.99 <= sum(scm_res.donor_weights.values()) <= 1.01
    # Post RMSPE should be substantially higher than pre RMSPE due to treatment effect
    assert scm_res.post_rmspe > scm_res.pre_rmspe
    assert scm_res.rmspe_ratio > 1.0
    # Average treatment effect should be close to true effect (100.0)
    assert 85.0 <= scm_res.avg_treatment_effect <= 115.0
    assert scm_res.cumulative_treatment_effect > 0.0


def test_interrupted_time_series() -> None:
    # 20 pre periods, 10 post periods with an immediate level bump of +50 and trend increase of +3/period
    pre_y = [100.0 + 2.0 * t for t in range(20)]
    post_y = [100.0 + 2.0 * t + 50.0 + 3.0 * (t - 20) for t in range(20, 30)]
    all_y = pre_y + post_y
    time_series = [f"T_{i:02d}" for i in range(30)]

    df = pd.DataFrame({"time": time_series, "metric": all_y})

    itsa_res = SyntheticControlEngine.fit_interrupted_time_series(
        df=df,
        time_col="time",
        outcome_col="metric",
        intervention_time="T_20",
    )

    assert itsa_res.is_significant is True
    assert 45.0 <= itsa_res.immediate_level_change <= 55.0
    assert 2.5 <= itsa_res.post_trend_change <= 3.5
    assert itsa_res.r_squared > 0.95
