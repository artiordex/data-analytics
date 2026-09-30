# =============================================================================
# 파일명: test_startup_modules.py
# 경로: tests/test_startup_modules.py
# 목적: 7개 스타트업 비즈니스 분석 엔진의 단위 기능을 검증함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Unit tests for the 7 startup-specific analytics modules.

Covers: market_sizing, price_elasticity, funnel_analytics, product_analytics,
        network_effects, retention_economics, scenario_planning
"""

from __future__ import annotations

import pytest

from data_analytics.funnel_analytics import (
    FunnelAnalyticsEngine,
    event_log_to_funnel_counts,
    generate_synthetic_saas_funnel_events,
)
from data_analytics.market_sizing import MarketSizingEngine
from data_analytics.network_effects import (
    NetworkEffectsEngine,
    generate_synthetic_adoption_curve,
)
from data_analytics.price_elasticity import (
    PriceElasticityEngine,
    generate_saas_pricing_dataset,
)
from data_analytics.product_analytics import (
    ProductAnalyticsEngine,
    generate_synthetic_product_usage,
)
from data_analytics.retention_economics import (
    RetentionEconomicsEngine,
    generate_synthetic_cohort_specs,
)
from data_analytics.scenario_planning import (
    ScenarioAssumptions,
    ScenarioPlanningEngine,
)

# ─── Market Sizing ────────────────────────────────────────────────────────────


def test_market_sizing_tam_sam_som():
    engine = MarketSizingEngine()
    tam, sam, som = engine.estimate_tam_sam_som(
        total_market_companies=100_000,
        avg_deal_size=5_000_000,
        serviceable_fraction=0.30,
        obtainable_fraction=0.10,
    )
    assert tam.label == "TAM"
    assert sam.label == "SAM"
    assert som.label == "SOM"
    assert tam.amount == 500_000_000_000
    assert sam.amount == pytest.approx(150_000_000_000, rel=0.01)
    assert som.amount == pytest.approx(15_000_000_000, rel=0.01)
    assert tam.amount > sam.amount > som.amount


def test_market_sizing_hhi():
    engine = MarketSizingEngine()
    hhi = engine.compute_hhi({"A": 30, "B": 25, "C": 20, "us": 10, "E": 15})
    assert hhi.hhi > 0
    assert 0 <= hhi.our_share <= 100
    assert hhi.concentration in [
        "Highly Concentrated (진입 장벽 높음)",
        "Moderate Concentration (선두 확보 전략 필요)",
        "Competitive (점유율 탈취 가능)",
    ]


def test_market_sizing_penetration_curve():
    engine = MarketSizingEngine()
    model = engine.model_penetration_curve(
        product_category="SaaS",
        current_penetration_pct=5.0,
        tam=1_000_000_000_000,
        avg_revenue_per_user=1_000_000,
    )
    assert len(model.forecast) > 0
    assert "penetration_pct" in model.forecast.columns
    assert model.current_penetration_pct == pytest.approx(5.0)


# ─── Price Elasticity ─────────────────────────────────────────────────────────


def test_price_elasticity_log_log():
    df = generate_saas_pricing_dataset(n_periods=200, seed=42)
    engine = PriceElasticityEngine(random_state=42)
    result = engine.full_analysis(df, price_col="price", quantity_col="quantity", segment_col="segment")
    assert result.overall.own_price_elasticity < 0  # demand curves slope down
    assert len(result.by_segment) >= 1
    assert result.revenue_optimization is not None


def test_price_elasticity_significance():
    df = generate_saas_pricing_dataset(n_periods=300, seed=42)
    engine = PriceElasticityEngine(random_state=42)
    result = engine.full_analysis(df, price_col="price", quantity_col="quantity")
    assert result.overall is not None
    assert result.overall.p_value < 0.05  # should be significant


# ─── Funnel Analytics ─────────────────────────────────────────────────────────


def test_funnel_analyze():
    counts = [("Visit", 3000), ("Signup", 900), ("Activation", 540), ("Subscription", 216)]
    engine = FunnelAnalyticsEngine()
    report = engine.analyze_funnel(counts)
    assert len(report.steps) == 4
    assert 0 < report.overall_conversion_rate < 1
    assert report.biggest_dropoff_step in ["Signup", "Activation", "Subscription"]


def test_funnel_from_event_log():
    events_df = generate_synthetic_saas_funnel_events(n_users=1000, seed=42)
    stage_order = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]
    counts = event_log_to_funnel_counts(events_df, stage_col="stage", stage_order=stage_order)
    assert len(counts) == 5
    assert all(n >= 0 for _, n in counts)
    # Should be monotonically decreasing (more at top than bottom)
    values = [n for _, n in counts]
    assert values[0] >= values[-1]


# ─── Product Analytics ────────────────────────────────────────────────────────


def test_product_stickiness():
    usage_df, dau, wau, mau, _ = generate_synthetic_product_usage(n_users=500, n_days=60, seed=42)
    engine = ProductAnalyticsEngine()
    stickiness = engine.compute_stickiness(dau, wau, mau)
    assert 0 <= stickiness.dau_mau_ratio <= 1
    assert stickiness.avg_dau > 0
    assert stickiness.avg_mau >= stickiness.avg_dau


def test_product_health_score():
    engine = ProductAnalyticsEngine()
    health = engine.compute_product_health(
        dau_mau_ratio=0.25,
        avg_events_per_session=10.0,
        feature_adoption_rates=[0.5, 0.4, 0.3],
        retention_30d=0.45,
    )
    assert 0 <= health.overall_score <= 100
    assert health.rating in ["World-Class", "Strong", "Developing", "At-Risk"]


def test_power_user_segmentation():
    usage_df, *_ = generate_synthetic_product_usage(n_users=500, n_days=60, seed=42)
    engine = ProductAnalyticsEngine()
    segments = engine.segment_power_users(usage_df)
    assert len(segments) >= 1
    total_pct = sum(s.pct_of_users for s in segments)
    assert total_pct == pytest.approx(100.0, abs=0.1)


# ─── Network Effects ──────────────────────────────────────────────────────────


def test_k_factor():
    engine = NetworkEffectsEngine()
    k = engine.compute_k_factor(
        invites_per_user=3.0,
        invite_acceptance_rate=0.30,
        invite_conversion_rate=0.40,
        cycle_time_days=7.0,
    )
    assert k.k_factor == pytest.approx(3.0 * 0.30 * 0.40, rel=0.01)


def test_bass_diffusion():
    data = generate_synthetic_adoption_curve(n_periods=30, seed=42)
    engine = NetworkEffectsEngine()
    result = engine.fit_bass_diffusion(data)
    assert result.p_innovation > 0
    assert result.q_imitation > 0
    assert result.r_squared > 0.5  # should fit reasonably well


def test_network_value():
    engine = NetworkEffectsEngine()
    nv = engine.compute_network_value(n_users=10_000)
    assert nv.metcalfe_value > 0
    assert nv.n_users == 10_000
    assert nv.critical_mass_threshold > 0


# ─── Retention Economics ──────────────────────────────────────────────────────


def test_cohort_retention():
    engine = RetentionEconomicsEngine()
    cm = engine.compute_cohort_retention(
        cohort_label="Q1-2025",
        initial_customers=100,
        initial_mrr=50_000_000,
        monthly_churn_rate=0.02,
        monthly_expansion_rate=0.015,
        n_months=12,
    )
    assert cm.cohort_label == "Q1-2025"
    assert 0 < cm.grr_12m <= 100.0  # stored as percentage (e.g. 92.44%)
    assert cm.nrr_12m > 0
    assert len(cm.period_data) == 13  # period 0 (baseline) + 12 months


def test_retention_full_report():
    specs = generate_synthetic_cohort_specs(n_cohorts=3, seed=42)
    engine = RetentionEconomicsEngine()
    report = engine.full_report(specs)
    assert len(report.cohort_metrics) == 3
    assert len(report.mrr_waterfall) > 0
    assert report.churn_roi.arr_delta >= 0


# ─── Scenario Planning ────────────────────────────────────────────────────────


def test_scenario_projection():
    engine = ScenarioPlanningEngine()
    asm = ScenarioAssumptions(
        name="Base",
        annual_arr_growth_rate=0.80,
        monthly_churn_rate=0.02,
        gross_margin_pct=0.75,
        cac=2_000_000,
        nrr=1.10,
        headcount_growth_pct=0.25,
        opex_per_employee_annual=80_000_000,
    )
    proj = engine.project_scenario(
        scenario=asm,
        starting_arr=1_000_000_000,
        starting_headcount=15,
        starting_cash=5_000_000_000,
        n_months=24,
    )
    assert proj.year1_arr > 1_000_000_000  # should grow
    assert proj.year2_arr > proj.year1_arr
    assert 0 < proj.ltv_cac_ratio


def test_scenario_full_report():
    engine = ScenarioPlanningEngine()
    report = engine.full_report(
        starting_arr=2_000_000_000,
        starting_headcount=20,
        starting_cash=10_000_000_000,
    )
    assert len(report.scenarios) == 3  # Bear, Base, Bull
    assert len(report.tornado_sensitivities) > 0
    # Bull scenario should always have higher ARR than Bear
    bear = next(p for p in report.scenarios if p.scenario.name == "Bear")
    bull = next(p for p in report.scenarios if p.scenario.name == "Bull")
    assert bull.year3_arr > bear.year3_arr
