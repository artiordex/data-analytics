"""Unit tests for B2B SaaS Customer Health Scoring & Churn Early Warning Engine."""

import pytest
import pandas as pd
from data_analytics.churn_alert import (
    ChurnEarlyWarningEngine,
    HealthTier,
    generate_synthetic_b2b_accounts,
)


def test_health_scoring_healthy_and_expansion():
    engine = ChurnEarlyWarningEngine()
    healthy_account = {
        "account_id": "ACC-0001",
        "company_name": "HyperScale Corp",
        "mrr": 5000.0,
        "contracted_seats": 50,
        "active_seats": 48,  # 96% utilization
        "wow_activity_change": 0.20,  # +20% WoW growth
        "adopted_features": 5,
        "total_features": 5,
        "open_tickets": 0,
        "avg_csat": 5.0,
        "failed_payment_retries": 0,
    }

    res = engine.evaluate_account(healthy_account)
    assert res.tier == HealthTier.HEALTHY
    assert res.health_score >= 85.0
    assert res.churn_probability < 0.10
    assert any("[EXPANSION_UPSELL]" in p for p in res.playbooks)
    assert res.revenue_at_risk < 500.0


def test_involuntary_churn_dunning_playbook():
    engine = ChurnEarlyWarningEngine()
    dunning_account = {
        "account_id": "ACC-0002",
        "company_name": "Cashflow Hurt Ltd",
        "mrr": 1200.0,
        "contracted_seats": 10,
        "active_seats": 8,
        "wow_activity_change": 0.05,
        "adopted_features": 3,
        "total_features": 5,
        "open_tickets": 0,
        "avg_csat": 4.5,
        "failed_payment_retries": 3,  # severe billing failure
    }

    res = engine.evaluate_account(dunning_account)
    # Failed payment should lower health score and trigger dunning recovery playbook
    assert any("[DUNNING_RECOVERY]" in p for p in res.playbooks)
    billing_factor = next(f for f in res.factor_scores if f.name == "billing_health")
    assert billing_factor.score == 0.0


def test_severe_cliff_critical_tier():
    engine = ChurnEarlyWarningEngine()
    critical_account = {
        "account_id": "ACC-0003",
        "company_name": "Failing Client",
        "mrr": 4000.0,
        "contracted_seats": 100,
        "active_seats": 15,  # 15% shelfware
        "wow_activity_change": -0.55,  # -55% drop
        "adopted_features": 1,
        "total_features": 5,
        "open_tickets": 4,  # high friction
        "avg_csat": 2.0,
        "failed_payment_retries": 1,
    }

    res = engine.evaluate_account(critical_account)
    assert res.tier == HealthTier.CRITICAL
    assert res.health_score < 45.0
    assert res.churn_probability > 0.50
    assert res.revenue_at_risk > 2000.0
    assert any("[ESCALATION_MANAGEMENT]" in p for p in res.playbooks)
    assert any("[RE-ENGAGEMENT_BLITZ]" in p for p in res.playbooks)
    assert any("[SEAT_UTILIZATION]" in p for p in res.playbooks)


def test_portfolio_analysis_and_priority_sorting():
    df = generate_synthetic_b2b_accounts(n_accounts=40, seed=123)
    assert len(df) == 40
    assert "mrr" in df.columns
    assert "contracted_seats" in df.columns

    engine = ChurnEarlyWarningEngine()
    summary = engine.analyze_portfolio(df)

    assert summary.total_accounts == 40
    assert summary.total_mrr > 0.0
    assert summary.total_revenue_at_risk > 0.0
    assert 0.0 <= summary.avg_health_score <= 100.0
    assert sum(summary.tier_distribution.values()) == 40

    # Ensure critical queue is sorted by revenue at risk descending
    if len(summary.critical_queue) >= 2:
        for idx in range(len(summary.critical_queue) - 1):
            assert summary.critical_queue[idx].revenue_at_risk >= summary.critical_queue[idx + 1].revenue_at_risk

    # Test dictionary export format
    summary_dict = summary.to_dict()
    assert "risk_pct_of_mrr" in summary_dict
    assert "critical_count" in summary_dict
