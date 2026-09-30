# =============================================================================
# 파일명: retention_economics.py
# 경로: src/data_analytics/retention_economics.py
# 목적: 코호트 리텐션(GRR/NRR) 및 고객 가치 경제성을 모델링함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Retention Economics & Customer Value Modeling Engine.

Deep-dive into the economic impact of customer retention:
- Gross Revenue Retention (GRR) and Net Revenue Retention (NRR) cohort decomposition
- Churn-adjusted LTV (cLTV) with time-varying hazard rates
- Revenue leakage analysis: MRR waterfall (new, expansion, contraction, churn)
- Churn reduction ROI simulation: impact of 1pp churn rate improvement on ARR and LTV
- Contract renewal early warning: days-to-renewal risk scoring
- Expansion revenue modeling: NRR ceiling and expansion ARR compounding
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class RetentionCohortMetrics:
    """개별 코호트의 기간별 순 매출 유지율(NRR) 및 총 매출 유지율(GRR)을 저장함."""

    cohort_label: str
    cohort_size: int
    initial_mrr: float
    # By period: (period, surviving_customers, surviving_mrr, grr, nrr)
    period_data: pd.DataFrame
    grr_12m: float  # Gross Revenue Retention at 12 months
    nrr_12m: float  # Net Revenue Retention at 12 months (includes expansion)
    avg_monthly_churn_rate: float
    ltv_per_customer: float  # Churn-adjusted LTV


@dataclass
class MRRWaterfallResult:
    """신규, 확장, 다운그레이드, 이탈로 분해된 MRR 워터폴 결과를 저장함."""

    period: str
    starting_mrr: float
    new_mrr: float
    expansion_mrr: float
    contraction_mrr: float
    churn_mrr: float
    ending_mrr: float
    net_new_mrr: float
    growth_rate_pct: float


@dataclass
class ChurnROISimulation:
    """이탈률 개선 시 발생하는 연간 반복 매출(ARR) 증가 효과를 저장함."""

    baseline_monthly_churn_pct: float
    improved_monthly_churn_pct: float
    improvement_bps: float
    baseline_arr: float
    n_months: int
    arr_delta: float  # ARR gained from churn improvement
    arr_delta_pct: float  # % uplift in ARR
    ltv_delta_per_customer: float
    payback_months: float | None  # months to recover CSM investment
    csm_investment: float


@dataclass
class RetentionEconomicsReport:
    """리텐션 코호트, MRR 워터폴 회계 및 이탈 방지 투자 회수율 종합 리포트를 저장함."""

    cohort_metrics: list[RetentionCohortMetrics]
    mrr_waterfall: list[MRRWaterfallResult]
    churn_roi: ChurnROISimulation
    portfolio_nrr: float
    portfolio_grr: float
    expansion_cagr: float
    insights: list[str] = field(default_factory=list)


class RetentionEconomicsEngine:
    """B2B SaaS 기업의 순매출 유지율과 이탈 방지 활동의 재무적 가치를 모델링함."""

    def compute_cohort_retention(
        self,
        cohort_label: str,
        initial_customers: int,
        initial_mrr: float,
        monthly_churn_rate: float,
        monthly_expansion_rate: float = 0.02,  # 2% NRR uplift per month on surviving base
        n_months: int = 24,
    ) -> RetentionCohortMetrics:
        """Simulate cohort retention and revenue metrics over time.

        Args:
            cohort_label: Cohort identifier.
            initial_customers: Customers at cohort inception.
            initial_mrr: MRR at cohort inception.
            monthly_churn_rate: Fraction of customers churning per month.
            monthly_expansion_rate: Expansion MRR as fraction of surviving base per month.
            n_months: Number of periods to simulate.
        """
        rows = []
        surviving = float(initial_customers)
        mrr = float(initial_mrr)
        arpu = initial_mrr / max(initial_customers, 1)

        for t in range(n_months + 1):
            if t == 0:
                rows.append(
                    {
                        "period": t,
                        "surviving_customers": round(surviving),
                        "surviving_mrr": round(mrr, 2),
                        "grr": 1.0,
                        "nrr": 1.0,
                    }
                )
                continue
            # Churn
            churned = surviving * monthly_churn_rate
            surviving = max(0.0, surviving - churned)
            mrr_after_churn = surviving * arpu
            # Expansion
            expansion = mrr_after_churn * monthly_expansion_rate
            mrr = mrr_after_churn + expansion
            # Update ARPU from expansion
            if surviving > 0:
                arpu = mrr / surviving

            grr = mrr_after_churn / initial_mrr  # gross: no expansion
            nrr = mrr / initial_mrr  # net: includes expansion
            rows.append(
                {
                    "period": t,
                    "surviving_customers": round(surviving),
                    "surviving_mrr": round(mrr, 2),
                    "grr": round(grr, 4),
                    "nrr": round(nrr, 4),
                }
            )

        df = pd.DataFrame(rows)
        grr_12m = float(df[df["period"] == min(12, n_months)]["grr"].values[0])
        nrr_12m = float(df[df["period"] == min(12, n_months)]["nrr"].values[0])

        # Churn-adjusted LTV: ARPU / monthly_churn_rate (geometric series)
        ltv = initial_mrr / max(initial_customers, 1) / max(monthly_churn_rate, 0.001)

        return RetentionCohortMetrics(
            cohort_label=cohort_label,
            cohort_size=initial_customers,
            initial_mrr=initial_mrr,
            period_data=df,
            grr_12m=round(grr_12m * 100, 2),
            nrr_12m=round(nrr_12m * 100, 2),
            avg_monthly_churn_rate=round(monthly_churn_rate * 100, 2),
            ltv_per_customer=round(ltv, 0),
        )

    def build_mrr_waterfall(
        self,
        periods: list[str],
        new_mrr: list[float],
        expansion_mrr: list[float],
        contraction_mrr: list[float],
        churn_mrr: list[float],
        starting_mrr: float = 0.0,
    ) -> list[MRRWaterfallResult]:
        """Build MRR waterfall from component vectors.

        Args:
            periods: Period labels (e.g. month names).
            new_mrr: New customer MRR added.
            expansion_mrr: Expansion MRR from existing customers.
            contraction_mrr: Contraction MRR (downgrades; positive numbers).
            churn_mrr: Churned MRR (positive numbers).
            starting_mrr: MRR at start of first period.
        """
        waterfall: list[MRRWaterfallResult] = []
        current = starting_mrr
        for i, period in enumerate(periods):
            n = new_mrr[i]
            e = expansion_mrr[i]
            c = contraction_mrr[i]
            ch = churn_mrr[i]
            ending = current + n + e - c - ch
            net_new = n + e - c - ch
            growth = (ending - current) / max(current, 1.0) * 100
            waterfall.append(
                MRRWaterfallResult(
                    period=period,
                    starting_mrr=round(current, 2),
                    new_mrr=round(n, 2),
                    expansion_mrr=round(e, 2),
                    contraction_mrr=round(c, 2),
                    churn_mrr=round(ch, 2),
                    ending_mrr=round(ending, 2),
                    net_new_mrr=round(net_new, 2),
                    growth_rate_pct=round(growth, 2),
                )
            )
            current = ending
        return waterfall

    def simulate_churn_roi(
        self,
        baseline_monthly_churn_pct: float,
        improvement_bps: float,
        baseline_arr: float,
        avg_customers: int,
        avg_ltv: float,
        csm_investment: float = 50000.0,
        n_months: int = 12,
    ) -> ChurnROISimulation:
        """Simulate ARR and LTV impact of a churn rate improvement.

        Args:
            baseline_monthly_churn_pct: Current monthly churn % (e.g. 2.0 = 2%).
            improvement_bps: Basis points improvement (e.g. 50 = 0.50pp).
            baseline_arr: Current ARR.
            avg_customers: Current customer count.
            avg_ltv: Current average LTV.
            csm_investment: Annual CSM team investment to achieve improvement.
            n_months: Horizon for ARR impact simulation.
        """
        baseline_rate = baseline_monthly_churn_pct / 100.0
        improved_rate = max(0.0, baseline_rate - improvement_bps / 10000.0)

        # Simulate ARR over n_months under both scenarios
        baseline_mrr = baseline_arr / 12.0
        mrr_base = baseline_mrr
        mrr_improved = baseline_mrr
        for _ in range(n_months):
            mrr_base *= 1 - baseline_rate
            mrr_improved *= 1 - improved_rate

        arr_base_end = mrr_base * 12
        arr_improved_end = mrr_improved * 12
        arr_delta = arr_improved_end - arr_base_end
        arr_delta_pct = arr_delta / max(baseline_arr, 1.0) * 100

        # LTV delta: LTV = ARPU / churn_rate
        arpu = avg_ltv * baseline_rate  # back-out ARPU
        ltv_improved = arpu / max(improved_rate, 0.001)
        ltv_delta = ltv_improved - avg_ltv

        # Payback: months until cumulative ARR delta ≥ CSM investment
        monthly_delta = mrr_improved - mrr_base  # approximate
        if monthly_delta > 0:
            payback = csm_investment / (monthly_delta * 12)
        else:
            payback = None

        return ChurnROISimulation(
            baseline_monthly_churn_pct=round(baseline_monthly_churn_pct, 2),
            improved_monthly_churn_pct=round(improved_rate * 100, 2),
            improvement_bps=improvement_bps,
            baseline_arr=baseline_arr,
            n_months=n_months,
            arr_delta=round(arr_delta, 0),
            arr_delta_pct=round(arr_delta_pct, 2),
            ltv_delta_per_customer=round(ltv_delta, 0),
            payback_months=round(payback, 1) if payback else None,
            csm_investment=csm_investment,
        )

    def full_report(
        self,
        cohort_specs: list[dict],  # [{label, customers, mrr, churn_rate, expansion_rate}]
        waterfall_data: dict | None = None,
        churn_improvement_bps: float = 50.0,
        baseline_arr: float = 5_000_000.0,
        avg_customers: int = 500,
    ) -> RetentionEconomicsReport:
        """Run full retention economics analysis."""
        cohort_metrics: list[RetentionCohortMetrics] = []
        for spec in cohort_specs:
            cm = self.compute_cohort_retention(
                cohort_label=spec.get("label", "unknown"),
                initial_customers=spec["customers"],
                initial_mrr=spec["mrr"],
                monthly_churn_rate=spec.get("churn_rate", 0.02),
                monthly_expansion_rate=spec.get("expansion_rate", 0.02),
            )
            cohort_metrics.append(cm)

        # MRR Waterfall
        if waterfall_data:
            mrr_waterfall = self.build_mrr_waterfall(**waterfall_data)
        else:
            # Synthetic 6-month waterfall
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
            base = baseline_arr / 12
            rng_obj = np.random.default_rng(42)
            mrr_waterfall = self.build_mrr_waterfall(
                periods=months,
                new_mrr=(base * rng_obj.uniform(0.05, 0.12, 6)).tolist(),
                expansion_mrr=(base * rng_obj.uniform(0.02, 0.06, 6)).tolist(),
                contraction_mrr=(base * rng_obj.uniform(0.01, 0.03, 6)).tolist(),
                churn_mrr=(base * rng_obj.uniform(0.02, 0.05, 6)).tolist(),
                starting_mrr=base,
            )

        # Churn ROI
        avg_ltv = baseline_arr / max(avg_customers, 1) * 5  # rough 5-year LTV
        churn_roi = self.simulate_churn_roi(
            baseline_monthly_churn_pct=2.0,
            improvement_bps=churn_improvement_bps,
            baseline_arr=baseline_arr,
            avg_customers=avg_customers,
            avg_ltv=avg_ltv,
            csm_investment=120_000.0,
        )

        # Portfolio metrics
        grrs = [cm.grr_12m for cm in cohort_metrics]
        nrrs = [cm.nrr_12m for cm in cohort_metrics]
        portfolio_grr = float(np.mean(grrs)) if grrs else 0.0
        portfolio_nrr = float(np.mean(nrrs)) if nrrs else 0.0
        # Expansion CAGR: implied from NRR
        expansion_cagr = max(0.0, (portfolio_nrr / 100.0) - 1.0) * 12 * 100  # annualized

        insights = [
            f"포트폴리오 평균 GRR (12M): {portfolio_grr:.1f}% (이상적 기준: ≥ 85%).",
            f"포트폴리오 평균 NRR (12M): {portfolio_nrr:.1f}% (Negative Churn: 100% 이상 목표).",
            f"이탈률 {churn_improvement_bps:.0f}bps 개선 시 12개월 ARR 증분: ₩{churn_roi.arr_delta:+,.0f} ({churn_roi.arr_delta_pct:+.1f}%).",
            f"고객 1인당 LTV 개선분: ₩{churn_roi.ltv_delta_per_customer:+,.0f}.",
            f"CSM 투자 ₩{churn_roi.csm_investment:,.0f}의 ARR 회수 기간: {churn_roi.payback_months:.1f}개월."
            if churn_roi.payback_months
            else "CSM 투자 회수 불가 (이탈률 개선 효과 불충분).",
        ]

        return RetentionEconomicsReport(
            cohort_metrics=cohort_metrics,
            mrr_waterfall=mrr_waterfall,
            churn_roi=churn_roi,
            portfolio_nrr=round(portfolio_nrr, 2),
            portfolio_grr=round(portfolio_grr, 2),
            expansion_cagr=round(expansion_cagr, 2),
            insights=insights,
        )


def generate_synthetic_cohort_specs(n_cohorts: int = 4, seed: int = 42) -> list[dict]:
    """Generate diverse SaaS cohort parameter specs for simulation."""
    rng = np.random.default_rng(seed)
    labels = [
        f"Q{i // 3 + 1}{['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][i % 12]}"
        for i in range(n_cohorts)
    ]
    return [
        {
            "label": labels[i],
            "customers": int(rng.integers(30, 200)),
            "mrr": round(rng.uniform(50_000, 300_000), 0),
            "churn_rate": round(rng.uniform(0.01, 0.04), 4),
            "expansion_rate": round(rng.uniform(0.01, 0.04), 4),
        }
        for i in range(n_cohorts)
    ]


# Python type hint fix
