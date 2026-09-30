# =============================================================================
# 파일명: retention_economics.py
# 경로: src/data_analytics/retention_economics.py
# 목적: 코호트 리텐션(GRR/NRR) 및 고객 가치 경제성을 모델링함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""리텐션 경제성 및 고객 가치 분석 엔진

고객 유지가 사업에 미치는 경제적 영향을 다음과 같이 분석함:
- 코호트별 총매출 유지율(GRR) 및 순매출 유지율(NRR) 분해
- 시간에 따라 달라지는 위험률을 반영한 이탈 조정 LTV(cLTV)
- 신규·확장·축소·이탈 MRR 워터폴을 통한 매출 누수 분석
- 이탈률 1%p 개선이 ARR과 LTV에 미치는 영향 및 투자수익 모의실험
- 갱신일까지 남은 기간에 따른 계약 갱신 조기 경보
- NRR 한도와 확장 ARR 복리 효과를 반영한 확장 매출 모델링
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class RetentionCohortMetrics:
    """개별 코호트의 기간별 순 매출 유지율(NRR) 및 총 매출 유지율(GRR)을 저장함"""

    cohort_label: str
    cohort_size: int
    initial_mrr: float
    # 기간별 항목: 기간, 생존 고객, 생존 MRR, GRR, NRR
    period_data: pd.DataFrame
    grr_12m: float  # 12개월 총매출 유지율(GRR)
    nrr_12m: float  # 확장을 포함한 12개월 순매출 유지율(NRR)
    avg_monthly_churn_rate: float
    ltv_per_customer: float  # 이탈률 반영 LTV


@dataclass
class MRRWaterfallResult:
    """신규, 확장, 다운그레이드, 이탈로 분해된 MRR 워터폴 결과를 저장함"""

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
    """이탈률 개선 시 발생하는 연간 반복 매출(ARR) 증가 효과를 저장함"""

    baseline_monthly_churn_pct: float
    improved_monthly_churn_pct: float
    improvement_bps: float
    baseline_arr: float
    n_months: int
    arr_delta: float  # 이탈률 개선으로 늘어난 ARR
    arr_delta_pct: float  # ARR 증가율
    ltv_delta_per_customer: float
    payback_months: float | None  # CSM 투자 회수 개월 수
    csm_investment: float


@dataclass
class RetentionEconomicsReport:
    """리텐션 코호트, MRR 워터폴 회계 및 이탈 방지 투자 회수율 종합 리포트를 저장함"""

    cohort_metrics: list[RetentionCohortMetrics]
    mrr_waterfall: list[MRRWaterfallResult]
    churn_roi: ChurnROISimulation
    portfolio_nrr: float
    portfolio_grr: float
    expansion_cagr: float
    insights: list[str] = field(default_factory=list)


class RetentionEconomicsEngine:
    """B2B SaaS 기업의 순매출 유지율과 이탈 방지 활동의 재무적 가치를 모델링함"""

    def compute_cohort_retention(
        self,
        cohort_label: str,
        initial_customers: int,
        initial_mrr: float,
        monthly_churn_rate: float,
        monthly_expansion_rate: float = 0.02,  # 생존 고객 기반 월 NRR 2% 증가
        n_months: int = 24,
    ) -> RetentionCohortMetrics:
        """시간에 따른 코호트 리텐션과 매출 지표를 모의실험함

        인자:
            cohort_label: 코호트 식별자
            initial_customers: 코호트 시작 시 고객 수
            initial_mrr: 코호트 시작 시 MRR
            monthly_churn_rate: 월별 이탈 고객 비율
            monthly_expansion_rate: 잔존 고객 기반 대비 월 확장 MRR 비율
            n_months: 모의실험 기간 수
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
            # 이탈
            churned = surviving * monthly_churn_rate
            surviving = max(0.0, surviving - churned)
            mrr_after_churn = surviving * arpu
            # 매출 확장
            expansion = mrr_after_churn * monthly_expansion_rate
            mrr = mrr_after_churn + expansion
            # 매출 확장에 따라 ARPU 갱신
            if surviving > 0:
                arpu = mrr / surviving

            grr = mrr_after_churn / initial_mrr  # 총매출: 확장 매출 제외
            nrr = mrr / initial_mrr  # 순매출: 확장 매출 포함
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

        # 이탈률 반영 LTV: ARPU / 월 이탈률(등비급수)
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
        """구성 요소별 벡터로 MRR 워터폴을 구성함

        인자:
            periods: 기간 이름(예: 월 이름)
            new_mrr: 신규 고객으로 발생한 MRR
            expansion_mrr: 기존 고객의 확장 MRR
            contraction_mrr: 요금제 하향으로 줄어든 MRR(양수)
            churn_mrr: 이탈로 줄어든 MRR(양수)
            starting_mrr: 첫 기간 시작 시점의 MRR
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
        """이탈률 개선에 따른 ARR 및 LTV 영향을 모의실험함

        인자:
            baseline_monthly_churn_pct: 현재 월 이탈률(예: 2.0은 2%)
            improvement_bps: 개선 폭(예: 50은 0.50%p)
            baseline_arr: 현재 ARR
            avg_customers: 현재 고객 수
            avg_ltv: 현재 평균 LTV
            csm_investment: 개선을 위한 연간 고객 성공팀 투자액
            n_months: ARR 영향 모의실험 기간
        """
        baseline_rate = baseline_monthly_churn_pct / 100.0
        improved_rate = max(0.0, baseline_rate - improvement_bps / 10000.0)

        # 두 시나리오에서 n_months 동안 ARR 모의 계산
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

        # LTV 변화: LTV = ARPU / 이탈률
        arpu = avg_ltv * baseline_rate  # ARPU 역산
        ltv_improved = arpu / max(improved_rate, 0.001)
        ltv_delta = ltv_improved - avg_ltv

        # 투자 회수: 누적 ARR 증가액이 CSM 투자액에 도달하는 개월 수
        monthly_delta = mrr_improved - mrr_base  # 근삿값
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
        cohort_specs: list[dict],  # [레이블, 고객 수, MRR, 이탈률, 확장률]
        waterfall_data: dict | None = None,
        churn_improvement_bps: float = 50.0,
        baseline_arr: float = 5_000_000.0,
        avg_customers: int = 500,
    ) -> RetentionEconomicsReport:
        """리텐션 경제성 분석 전체를 실행함"""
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

        # MRR 증감 분석
        if waterfall_data:
            mrr_waterfall = self.build_mrr_waterfall(**waterfall_data)
        else:
            # 6개월 가상 증감표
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

        # 이탈 방지 투자수익률
        avg_ltv = baseline_arr / max(avg_customers, 1) * 5  # 5년 LTV 근사값
        churn_roi = self.simulate_churn_roi(
            baseline_monthly_churn_pct=2.0,
            improvement_bps=churn_improvement_bps,
            baseline_arr=baseline_arr,
            avg_customers=avg_customers,
            avg_ltv=avg_ltv,
            csm_investment=120_000.0,
        )

        # 포트폴리오 지표
        grrs = [cm.grr_12m for cm in cohort_metrics]
        nrrs = [cm.nrr_12m for cm in cohort_metrics]
        portfolio_grr = float(np.mean(grrs)) if grrs else 0.0
        portfolio_nrr = float(np.mean(nrrs)) if nrrs else 0.0
        # NRR에서 역산한 매출 확장 CAGR
        expansion_cagr = max(0.0, (portfolio_nrr / 100.0) - 1.0) * 12 * 100  # 연환산 값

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
    """모의실험을 위한 다양한 SaaS 코호트 모수를 생성함"""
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


# Python 타입 힌트 수정
