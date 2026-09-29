"""Unit and integration tests for Contractual Cohort CLV and SaaS Unit Economics Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_analytics.cohort_clv import (
    CohortCLVResult,
    ContractualCohortCLVEngine,
    RetentionCurveFit,
    SaaSScorecard,
)


def test_generate_subscription_cohorts():
    df = ContractualCohortCLVEngine.generate_subscription_cohorts(n_users=500, n_months=6, seed=42)
    assert not df.empty
    assert "user_id" in df.columns
    assert "cohort_month" in df.columns
    assert "activity_month" in df.columns
    assert "tenure_month" in df.columns
    assert "mrr" in df.columns

    # Verify tenure months span 0 to 5
    assert df["tenure_month"].min() == 0
    assert df["tenure_month"].max() <= 5
    assert (df["mrr"] > 0).all()


def test_cohort_clv_fit_and_economics():
    df = ContractualCohortCLVEngine.generate_subscription_cohorts(n_users=1000, n_months=12, seed=123)

    result = ContractualCohortCLVEngine.fit(
        df,
        cohort_col="cohort_month",
        tenure_col="tenure_month",
        mrr_col="mrr",
        user_col="user_id",
        cac=300000.0,
        gross_margin=0.80,
    )

    assert isinstance(result, CohortCLVResult)
    # Check user count matrix
    assert not result.cohort_user_matrix.empty
    assert result.cohort_user_matrix.shape[0] == 12

    # Check retention rate matrix
    assert not result.cohort_retention_rate_matrix.empty
    assert (result.cohort_retention_rate_matrix.iloc[:, 0] == 1.0).all()

    # Check NRR matrix
    assert not result.cohort_nrr_matrix.empty
    assert (result.cohort_nrr_matrix.iloc[:, 0] == 1.0).all()

    # Check curve fitting
    assert isinstance(result.best_retention_model, RetentionCurveFit)
    assert result.best_retention_model.r_squared > 0.50
    assert 0.0 <= result.best_retention_model.projected_retention_m12 <= 1.0
    assert 0.0 <= result.best_retention_model.projected_retention_m36 <= 1.0

    # Check SaaS scorecard
    card = result.scorecard
    assert isinstance(card, SaaSScorecard)
    assert card.arpu_monthly > 0.0
    assert card.gross_margin_pct == 80.0
    assert card.cac == 300000.0
    assert card.cac_payback_months > 0.0
    assert card.ltv_36m > card.ltv_12m
    assert card.ltv_cac_ratio > 0.0
    assert card.magic_number > 0.0
    assert card.rule_of_40_score != 0.0
    assert card.quick_ratio > 0.0

    # Check insights
    assert len(result.insights) >= 3
    assert any("LTV/CAC" in ins for ins in result.insights)
