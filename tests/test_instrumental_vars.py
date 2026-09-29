"""Unit tests for Instrumental Variables (IV) and Two-Stage Least Squares (2SLS) Engine."""

from __future__ import annotations

import numpy as np
import pytest

from data_analytics.instrumental_vars import InstrumentalVariablesEngine


def test_2sls_price_elasticity_and_endogeneity() -> None:
    df = InstrumentalVariablesEngine.generate_endogenous_pricing_data(
        n_samples=1200,
        true_price_elasticity=-1.8,
        random_state=42,
    )

    res = InstrumentalVariablesEngine.fit_2sls(
        df=df,
        outcome_col="quantity",
        endogenous_col="price",
        instrument_cols=["supplier_cost_shock"],
        covariate_cols=["competitor_price", "business_size"],
    )

    # 1. First stage diagnostics
    assert res.first_stage.is_weak_instrument is False
    assert res.first_stage.f_statistic > 10.0
    assert res.first_stage.f_p_value < 0.001

    # 2. 2SLS estimate should be negative (demand curve slopes downward)
    assert res.iv_2sls_estimate < 0.0
    assert res.ci_95[0] < res.iv_2sls_estimate < res.ci_95[1]
    assert res.iv_2sls_p_value < 0.05

    # 3. Endogeneity check
    assert res.hausman_statistic > 0.0
    assert isinstance(res.endogeneity_detected, bool)
    assert "2SLS" in res.summary_text
