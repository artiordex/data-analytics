"""Unit tests for Causal Inference Engine (DiD and PSM)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_analytics.causal import CausalInferenceEngine


def test_difference_in_differences() -> None:
    np.random.seed(42)
    n = 300
    treat = np.random.choice([0, 1], n)
    post = np.random.choice([0, 1], n)
    # True treatment effect = +20,000
    y = 50000 + 3000 * treat + 5000 * post + 20000 * (treat * post) + np.random.normal(0, 500, n)
    df = pd.DataFrame({"treat": treat, "post": post, "y": y})

    res = CausalInferenceEngine.difference_in_differences(df, outcome_col="y", treatment_col="treat", post_col="post")
    assert 18000 <= res.treatment_effect_estimate <= 22000
    assert res.p_value < 0.05
    assert res.is_statistically_significant is True
    assert res.ci_95[0] < res.treatment_effect_estimate < res.ci_95[1]


def test_propensity_score_matching() -> None:
    np.random.seed(42)
    n = 250
    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(10, 2, n)
    # Probability of receiving treatment
    logit = 0.5 * x1 + 0.2 * (x2 - 10)
    p = 1 / (1 + np.exp(-logit))
    treat = (np.random.random(n) < p).astype(int)

    # True treatment effect on y = +50
    y = 200 + 50 * treat + 15 * x1 + 8 * x2 + np.random.normal(0, 5, n)
    df = pd.DataFrame({"y": y, "t": treat, "x1": x1, "x2": x2})

    res = CausalInferenceEngine.propensity_score_matching(
        df, outcome_col="y", treatment_col="t", feature_cols=["x1", "x2"], caliper=0.20
    )
    assert res.n_treated_matched > 0
    assert 40 <= res.att <= 60
    assert res.p_value < 0.05
    assert len(res.covariate_balance) == 2
