"""Unit tests for Market Sizing & Penetration Analytics Engine."""

import pytest
import numpy as np
import pandas as pd
from data_analytics.market_sizing import (
    MarketSizingEngine,
    MarketSizeEstimate,
    ICPSegment,
    MarketPenetrationModel,
    CompetitiveLandscape,
    MarketSizingReport,
)


def test_tam_sam_som_calculation():
    """Verify top-down TAM/SAM/SOM calculation logic and confidence bounds."""
    engine = MarketSizingEngine()
    tam, sam, som = engine.estimate_tam_sam_som(
        total_market_companies=10_000,
        avg_deal_size=5_000_000,  # 5M KRW
        serviceable_fraction=0.30,
        obtainable_fraction=0.10,
        currency="KRW",
    )

    assert tam.amount == 50_000_000_000  # 50B
    assert sam.amount == 15_000_000_000  # 15B
    assert som.amount == 1_500_000_000   # 1.5B
    assert tam.confidence_range[0] < tam.amount < tam.confidence_range[1]
    assert sam.confidence_range[0] < sam.amount < sam.confidence_range[1]
    assert som.confidence_range[0] < som.amount < som.confidence_range[1]


def test_icp_segments():
    """Verify bottom-up ICP segments generation and addressable revenue computation."""
    engine = MarketSizingEngine()
    specs = [
        {"name": "Early-Stage Startups", "n_companies": 2000, "avg_contract_value": 3_000_000, "penetration_rate_pct": 5.0, "market_share_pct": 2.0},
        {"name": "Mid-Market Tech", "n_companies": 500, "avg_contract_value": 15_000_000, "penetration_rate_pct": 10.0, "market_share_pct": 1.5},
    ]
    segments = engine.build_icp_segments(specs)
    assert len(segments) == 2
    # 2000 * 3M * 0.05 = 300,000,000
    assert segments[0].addressable_revenue == 300_000_000
    # 500 * 15M * 0.10 = 750,000,000
    assert segments[1].addressable_revenue == 750_000_000


def test_market_penetration_curve():
    """Verify Rogers diffusion model penetration curve generation."""
    engine = MarketSizingEngine()
    pen_model = engine.model_penetration_curve(
        product_category="Analytics SaaS",
        current_penetration_pct=2.0,
        tam=100_000_000_000,
        avg_revenue_per_user=10_000_000,
        n_years=5,
    )
    assert isinstance(pen_model, MarketPenetrationModel)
    assert len(pen_model.forecast) == 6  # 0 to 5
    assert pen_model.current_penetration_pct == 2.0
    assert (pen_model.forecast["penetration_pct"] >= 0).all()
    assert (pen_model.forecast["revenue"] >= 0).all()


def test_hhi_computation():
    """Verify Herfindahl-Hirschman Index and market concentration interpretation."""
    engine = MarketSizingEngine()
    # Concentrated market
    shares_concentrated = {"Player A": 60.0, "Player B": 25.0, "us": 10.0, "Player D": 5.0}
    comp_c = engine.compute_hhi(shares_concentrated, our_company="us")
    # 3600 + 625 + 100 + 25 = 4350
    assert comp_c.hhi == 4350
    assert "Highly Concentrated" in comp_c.concentration
    assert comp_c.our_share == 10.0
    assert comp_c.top_player_share == 60.0
    assert comp_c.share_gap_to_leader == 50.0

    # Competitive market
    shares_competitive = {f"P{i}": 10.0 for i in range(9)}
    shares_competitive["us"] = 10.0
    comp_comp = engine.compute_hhi(shares_competitive, our_company="us")
    assert comp_comp.hhi == 1000
    assert "Competitive" in comp_comp.concentration


def test_full_market_sizing_report():
    """Verify full end-to-end report synthesis."""
    engine = MarketSizingEngine()
    icp_specs = [
        {"name": "Series A-B SaaS", "n_companies": 1200, "avg_contract_value": 12_000_000, "penetration_rate_pct": 8.0, "market_share_pct": 3.0},
        {"name": "Traditional Enterprise", "n_companies": 300, "avg_contract_value": 45_000_000, "penetration_rate_pct": 4.0, "market_share_pct": 0.5},
    ]
    competitor_shares = {"Incumbent_X": 45.0, "Challenger_Y": 25.0, "us": 5.0, "Others": 25.0}

    report = engine.full_report(
        total_companies=5000,
        avg_deal_size=15_000_000,
        icp_specs=icp_specs,
        competitor_shares=competitor_shares,
        current_penetration_pct=3.5,
        currency="KRW",
    )

    assert isinstance(report, MarketSizingReport)
    assert report.tam.amount == 75_000_000_000
    assert len(report.icp_segments) == 2
    assert len(report.insights) >= 4
    assert report.gtm_efficiency["bottom_up_som"] > 0
