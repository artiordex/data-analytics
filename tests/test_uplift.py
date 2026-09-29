"""Unit tests for Heterogeneous Treatment Effect (HTE) & Uplift Modeling Engine."""

from __future__ import annotations

import numpy as np
import pytest

from data_analytics.uplift import UpliftEngine


def test_uplift_synthetic_data_generation() -> None:
    df = UpliftEngine.generate_synthetic_uplift_data(n_samples=500, random_state=42)
    assert len(df) == 500
    assert set(df.columns) == {"age", "tenure_months", "recent_logins", "past_spend", "treatment", "conversion"}
    assert set(df["treatment"].unique()).issubset({0, 1})
    assert set(df["conversion"].unique()).issubset({0, 1})


def test_uplift_s_learner() -> None:
    df = UpliftEngine.generate_synthetic_uplift_data(n_samples=600, random_state=42)
    features = ["age", "tenure_months", "recent_logins", "past_spend"]

    cate = UpliftEngine.fit_s_learner(
        df,
        feature_cols=features,
        treatment_col="treatment",
        outcome_col="conversion",
        model_type="sklearn",
        random_state=42,
    )
    assert len(cate) == 600
    assert isinstance(cate, np.ndarray)


def test_uplift_t_learner() -> None:
    df = UpliftEngine.generate_synthetic_uplift_data(n_samples=600, random_state=42)
    features = ["age", "tenure_months", "recent_logins", "past_spend"]

    cate = UpliftEngine.fit_t_learner(
        df,
        feature_cols=features,
        treatment_col="treatment",
        outcome_col="conversion",
        model_type="lightgbm",
        random_state=42,
    )
    assert len(cate) == 600
    assert np.all(np.isfinite(cate))


def test_uplift_x_learner_and_evaluation() -> None:
    df = UpliftEngine.generate_synthetic_uplift_data(n_samples=800, random_state=42)
    features = ["age", "tenure_months", "recent_logins", "past_spend"]

    cate = UpliftEngine.fit_x_learner(
        df,
        feature_cols=features,
        treatment_col="treatment",
        outcome_col="conversion",
        model_type="lightgbm",
        random_state=42,
    )
    assert len(cate) == 800

    eval_res = UpliftEngine.evaluate_uplift(
        df=df,
        predicted_cate=cate,
        treatment_col="treatment",
        outcome_col="conversion",
        meta_learner_name="X-Learner (LightGBM)",
    )

    assert eval_res.sample_size == 800
    assert len(eval_res.decile_table) == 10
    # Top decile lift should be higher than overall ATE due to model sorting
    assert eval_res.top_decile_lift >= eval_res.overall_ate - 0.05
    assert len(eval_res.segment_counts) == 4
    assert sum(eval_res.segment_counts.values()) == 800
