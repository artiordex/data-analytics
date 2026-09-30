# =============================================================================
# 파일명: market_sizing.py
# 경로: src/data_analytics/market_sizing.py
# 목적: TAM/SAM/SOM 시장 규모 추정 및 침투율 모델링을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Market Sizing & Penetration Analytics Engine.

Provides rigorous market opportunity quantification:
- TAM / SAM / SOM top-down and bottom-up estimation
- Bottom-up addressable market via ICP (Ideal Customer Profile) segmentation
- Market penetration rate modeling: Rogers Diffusion of Innovations curve
- Revenue bridge: current market share → target share projection
- Competitive landscape concentration (HHI - Herfindahl-Hirschman Index)
- Go-to-Market (GTM) efficiency: Cost to penetrate 1% of SAM
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class MarketSizeEstimate:
    """TAM, SAM, SOM 시장 규모 추정치 및 산출 방법론을 저장함."""

    label: str  # "TAM", "SAM", "SOM"
    amount: float  # in base currency
    currency: str  # "KRW", "USD"
    methodology: str  # "top-down", "bottom-up"
    key_assumptions: list[str]
    confidence_range: tuple[float, float]  # (low, high)


@dataclass
class ICPSegment:
    """이상적 고객 프로파일(ICP)별 세그먼트 규모 및 침투 잠재력을 저장함."""

    segment_name: str
    n_companies: int
    avg_contract_value: float
    penetration_rate_pct: float
    addressable_revenue: float  # n_companies × ACV × penetration_rate
    market_share_pct: float  # current share within segment


@dataclass
class MarketPenetrationModel:
    """Rogers 혁신 확산 곡선 기반 시장 침투율 연도별 전망치를 저장함."""

    product_category: str
    current_penetration_pct: float
    # Forecasted penetration per year (dict: year → pct)
    forecast: pd.DataFrame  # year, penetration_pct, market_users, revenue
    adopter_segments: dict[str, float]  # Innovators/Early Adopters/etc. → pct
    crossover_year: int | None  # Year penetration crosses 50%


@dataclass
class CompetitiveLandscape:
    """경쟁사 점유율 기반 허핀달-허쉬만 지수(HHI) 및 시장 집중도를 저장함."""

    hhi: float  # Herfindahl-Hirschman Index (0-10,000)
    concentration: str  # "Highly Concentrated", "Moderate", "Competitive"
    top_player_share: float
    top3_combined_share: float
    our_share: float
    share_gap_to_leader: float


@dataclass
class MarketSizingReport:
    """시장 기회 정량화, 경쟁 지형 및 GTM 침투 효율 종합 리포트를 저장함."""

    tam: MarketSizeEstimate
    sam: MarketSizeEstimate
    som: MarketSizeEstimate
    icp_segments: list[ICPSegment]
    penetration_model: MarketPenetrationModel
    competitive_landscape: CompetitiveLandscape
    gtm_efficiency: dict[str, Any]  # key GTM metrics
    insights: list[str] = field(default_factory=list)


class MarketSizingEngine:
    """탑다운 및 바텀업 기법을 결합하여 시장 기회 크기를 산출하고 확산 궤적을 모델링함."""

    def estimate_tam_sam_som(
        self,
        total_market_companies: int,
        avg_deal_size: float,
        serviceable_fraction: float,
        obtainable_fraction: float,
        currency: str = "KRW",
        key_assumptions: list[str] | None = None,
    ) -> tuple[MarketSizeEstimate, MarketSizeEstimate, MarketSizeEstimate]:
        """Top-down TAM/SAM/SOM estimation.

        Args:
            total_market_companies: Total potential buyers in market.
            avg_deal_size: Average annual contract value.
            serviceable_fraction: Fraction of TAM serviceable (e.g. 0.30).
            obtainable_fraction: Fraction of SAM obtainable in 3-5 years (e.g. 0.10).
        """
        if key_assumptions is None:
            key_assumptions = [
                f"평균 계약 규모 {avg_deal_size:,.0f} {currency}",
                f"전체 시장 {total_market_companies:,}개사",
            ]

        tam_amount = total_market_companies * avg_deal_size
        sam_amount = tam_amount * serviceable_fraction
        som_amount = sam_amount * obtainable_fraction

        tam = MarketSizeEstimate(
            label="TAM",
            amount=round(tam_amount, 0),
            currency=currency,
            methodology="top-down",
            key_assumptions=key_assumptions + [f"전체 {total_market_companies:,}개사 × ACV {avg_deal_size:,.0f}"],
            confidence_range=(round(tam_amount * 0.70, 0), round(tam_amount * 1.30, 0)),
        )
        sam = MarketSizeEstimate(
            label="SAM",
            amount=round(sam_amount, 0),
            currency=currency,
            methodology="top-down",
            key_assumptions=[f"TAM × 서비스 가능 비율 {serviceable_fraction:.0%}"],
            confidence_range=(round(sam_amount * 0.70, 0), round(sam_amount * 1.30, 0)),
        )
        som = MarketSizeEstimate(
            label="SOM",
            amount=round(som_amount, 0),
            currency=currency,
            methodology="top-down",
            key_assumptions=[f"SAM × 획득 가능 비율 {obtainable_fraction:.0%} (3~5년 목표)"],
            confidence_range=(round(som_amount * 0.60, 0), round(som_amount * 1.50, 0)),
        )
        return tam, sam, som

    def build_icp_segments(
        self,
        segments: list[dict],
    ) -> list[ICPSegment]:
        """Build bottom-up ICP segment addressable market.

        Args:
            segments: List of dicts with keys:
                name, n_companies, avg_contract_value, penetration_rate_pct, market_share_pct
        """
        result = []
        for s in segments:
            n = s["n_companies"]
            acv = s["avg_contract_value"]
            pen = s.get("penetration_rate_pct", 5.0) / 100.0
            share = s.get("market_share_pct", 0.0)
            addressable = n * acv * pen
            result.append(
                ICPSegment(
                    segment_name=s["name"],
                    n_companies=n,
                    avg_contract_value=acv,
                    penetration_rate_pct=s.get("penetration_rate_pct", 5.0),
                    addressable_revenue=round(addressable, 0),
                    market_share_pct=round(share, 2),
                )
            )
        return result

    def model_penetration_curve(
        self,
        product_category: str,
        current_penetration_pct: float,
        tam: float,
        avg_revenue_per_user: float,
        innovation_coefficient: float = 0.008,
        imitation_coefficient: float = 0.35,
        n_years: int = 10,
    ) -> MarketPenetrationModel:
        """Model market penetration via Bass Diffusion adopter segments.

        Maps cumulative penetration to Rogers' adopter categories.
        """
        t = np.arange(0, n_years + 1, dtype=float)
        p, q = innovation_coefficient, imitation_coefficient
        pq = p + q
        # Bass cumulative penetration (fraction)
        penetration_frac = (1 - np.exp(-pq * t)) / (1 + (q / max(p, 1e-9)) * np.exp(-pq * t))
        # Shift by current penetration
        current_frac = current_penetration_pct / 100.0
        # Remap: assume current_penetration_pct = value at t=0 in shifted model
        penetration_adjusted = current_frac + (penetration_frac - penetration_frac[0]) * (1 - current_frac)
        penetration_adjusted = np.clip(penetration_adjusted, 0.0, 1.0)

        max_users = tam / max(avg_revenue_per_user, 1.0)
        market_users = penetration_adjusted * max_users
        revenue = market_users * avg_revenue_per_user

        forecast_df = pd.DataFrame(
            {
                "year": (2025 + t).astype(int),
                "penetration_pct": np.round(penetration_adjusted * 100, 2),
                "market_users": np.round(market_users).astype(int),
                "revenue": np.round(revenue, 0),
            }
        )

        # Crossover year (50% penetration)
        above_50 = forecast_df[forecast_df["penetration_pct"] >= 50.0]
        crossover_year = int(above_50["year"].min()) if len(above_50) > 0 else None

        # Rogers segment boundaries (approximate percentiles):
        adopter_segments = {
            "Innovators (2.5%)": 2.5,
            "Early Adopters (13.5%)": 13.5,
            "Early Majority (34%)": 34.0,
            "Late Majority (34%)": 34.0,
            "Laggards (16%)": 16.0,
        }

        return MarketPenetrationModel(
            product_category=product_category,
            current_penetration_pct=current_penetration_pct,
            forecast=forecast_df,
            adopter_segments=adopter_segments,
            crossover_year=crossover_year,
        )

    def compute_hhi(
        self,
        competitor_shares: Mapping[str, float | int],  # company -> market share (0-100)
        our_company: str = "us",
    ) -> CompetitiveLandscape:
        """Compute Herfindahl-Hirschman Index and competitive positioning.

        HHI = sum of squared market shares (in %).
        HHI > 2500 = highly concentrated; 1500-2500 = moderate; < 1500 = competitive.
        """
        shares = list(competitor_shares.values())
        hhi = float(np.sum(np.array(shares) ** 2))
        sorted_shares = sorted(competitor_shares.items(), key=lambda x: x[1], reverse=True)
        top1 = sorted_shares[0][1] if sorted_shares else 0.0
        top3 = sum(s for _, s in sorted_shares[:3])
        our_share = competitor_shares.get(our_company, 0.0)

        if hhi > 2500:
            concentration = "Highly Concentrated (진입 장벽 높음)"
        elif hhi > 1500:
            concentration = "Moderate Concentration (선두 확보 전략 필요)"
        else:
            concentration = "Competitive (점유율 탈취 가능)"

        leader_share = sorted_shares[0][1] if sorted_shares else 0.0
        share_gap = leader_share - our_share

        return CompetitiveLandscape(
            hhi=round(hhi, 0),
            concentration=concentration,
            top_player_share=round(top1, 2),
            top3_combined_share=round(top3, 2),
            our_share=round(our_share, 2),
            share_gap_to_leader=round(share_gap, 2),
        )

    def full_report(
        self,
        total_companies: int,
        avg_deal_size: float,
        icp_specs: list[dict],
        competitor_shares: dict[str, float],
        current_penetration_pct: float = 1.0,
        currency: str = "KRW",
    ) -> MarketSizingReport:
        """Run complete market sizing analysis."""
        tam, sam, som = self.estimate_tam_sam_som(
            total_market_companies=total_companies,
            avg_deal_size=avg_deal_size,
            serviceable_fraction=0.30,
            obtainable_fraction=0.10,
            currency=currency,
        )

        icp_segments = self.build_icp_segments(icp_specs)

        penetration_model = self.model_penetration_curve(
            product_category="B2B SaaS Analytics",
            current_penetration_pct=current_penetration_pct,
            tam=tam.amount,
            avg_revenue_per_user=avg_deal_size,
        )

        competitive = self.compute_hhi(competitor_shares, our_company="us")

        # Bottom-up SOM vs. top-down SOM
        bottom_up_som = sum(seg.addressable_revenue for seg in icp_segments)
        gtm_eff = {
            "top_down_som": som.amount,
            "bottom_up_som": round(bottom_up_som, 0),
            "delta_pct": round((bottom_up_som - som.amount) / max(som.amount, 1.0) * 100, 1),
            "our_current_arr": round(competitor_shares.get("us", 0) / 100 * sam.amount, 0),
            "years_to_crossover": (penetration_model.crossover_year - 2025)
            if penetration_model.crossover_year
            else None,
        }

        insights = [
            f"TAM: {currency} {tam.amount:,.0f} / SAM: {currency} {sam.amount:,.0f} / SOM: {currency} {som.amount:,.0f}.",
            f"Bottom-Up SOM (ICP segmentation): {currency} {bottom_up_som:,.0f} (Top-Down 대비 {gtm_eff['delta_pct']:+.1f}%).",
            f"시장 집중도 (HHI): {competitive.hhi:,.0f} → {competitive.concentration}.",
            f"선도 플레이어 점유율: {competitive.top_player_share:.1f}% (우리 {competitive.our_share:.1f}% → 점유율 갭 {competitive.share_gap_to_leader:.1f}%p).",
            f"50% 시장 침투 달성 예상 연도: {penetration_model.crossover_year}년."
            if penetration_model.crossover_year
            else "50% 침투는 10년 내 달성 불가 예측.",
        ]

        return MarketSizingReport(
            tam=tam,
            sam=sam,
            som=som,
            icp_segments=icp_segments,
            penetration_model=penetration_model,
            competitive_landscape=competitive,
            gtm_efficiency=gtm_eff,
            insights=insights,
        )
