# =============================================================================
# 파일명: accelerator.py
# 경로: src/data_analytics/accelerator.py
# 목적: Numba JIT 기반 몬테카를로 시뮬레이션 및 정량적 리스크 분석을 가속함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Numba JIT 기반 고속 몬테카를로 모의실험 및 정량적 위험 가속기

고객의 확률적 재무 경로와 VaR/CVaR 위험을 추정함. 수치 반복문을 LLVM으로 네이티브 기계어 컴파일해 계산을 가속함
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numba
import numpy as np

logger = logging.getLogger("data_analytics.accelerator")


@dataclass
class MonteCarloRiskResult:
    """Numba 기반 몬테카를로 VaR 및 CVaR 리스크 추정 결과를 저장함"""
    n_simulations: int
    horizon_months: int
    mean_projected_arr: float
    median_projected_arr: float
    std_projected_arr: float
    var_95: float  # 95% VaR (평균 대비 하방 손실)
    var_99: float  # 99% 신뢰수준 VaR
    cvar_95: float  # CVaR (최악의 5% 구간 평균 손실)
    percentiles: dict[str, float]
    execution_time_ms: float
    risk_summary: str


@dataclass
class MonteCarloCLVResult:
    """Numba 가속화 고객 생애 가치(CLV) 시뮬레이션 결과를 저장함"""
    n_simulations: int
    horizon_months: int
    mean_clv: float
    median_clv: float
    p10_clv: float
    p90_clv: float
    execution_time_ms: float


@numba.njit(fastmath=True, nogil=True)
def _simulate_arr_core(
    n_sims: int,
    mrr_0: float,
    base_churn: float,
    churn_vol: float,
    growth_mean: float,
    growth_vol: float,
    months: int,
) -> np.ndarray:
    """Numba로 JIT 컴파일한 사업 현금흐름 10만 개 이상 확률 경로 계산 루프"""
    results = np.zeros(n_sims, dtype=np.float64)

    for i in range(n_sims):
        mrr = mrr_0
        accumulated_revenue = 0.0
        for _ in range(months):
            # 월별 이탈률의 확률 충격 (정규분포, 최솟값 0.001)
            churn = base_churn + np.random.normal(0.0, churn_vol)
            if churn < 0.001:
                churn = 0.001
            elif churn > 0.99:
                churn = 0.99

            # 월별 신규 고객·확장 성장률의 확률 충격
            growth = growth_mean + np.random.normal(0.0, growth_vol)
            growth = max(growth, -0.50)

            # MRR 갱신
            mrr = mrr * (1.0 - churn) * (1.0 + growth)
            accumulated_revenue += mrr

        results[i] = accumulated_revenue

    return results


@numba.njit(fastmath=True, nogil=True)
def _simulate_clv_core(
    n_sims: int,
    base_arpu: float,
    monthly_retention: float,
    monthly_discount_rate: float,
    max_months: int,
) -> np.ndarray:
    """Numba로 JIT 컴파일한 고객 생애 기간 및 할인 현금흐름 확률 모의실험"""
    results = np.zeros(n_sims, dtype=np.float64)

    for i in range(n_sims):
        discounted_ltv = 0.0
        alive = True
        for m in range(1, max_months + 1):
            if not alive:
                break
            # 월별 유지율 확률에 따라 고객 잔존 여부 결정
            if np.random.random() > monthly_retention:
                alive = False
                continue

            # ARPU 주변 지출 변동 (로그정규분포)
            spend_shock = np.random.normal(0.0, 0.20)
            spend = base_arpu * np.exp(spend_shock)

            # 할인 계수
            discount_factor = 1.0 / ((1.0 + monthly_discount_rate) ** m)
            discounted_ltv += spend * discount_factor

        results[i] = discounted_ltv

    return results


class NumbaMonteCarloEngine:
    """Numba JIT 컴파일을 활용하여 대규모 몬테카를로 시뮬레이션 및 포트폴리오 리스크 연산을 가속함"""

    _warmed_up = False

    @classmethod
    def _warmup_jit(cls) -> None:
        """최초 실행 시 더미 입력값으로 JIT 컴파일을 수행함"""
        if not cls._warmed_up:
            _ = _simulate_arr_core(10, 1000.0, 0.05, 0.01, 0.05, 0.02, 3)
            _ = _simulate_clv_core(10, 50000.0, 0.95, 0.01, 6)
            cls._warmed_up = True

    @classmethod
    def simulate_revenue_risk(
        cls,
        current_mrr: float,
        monthly_churn_rate: float = 0.04,
        churn_volatility: float = 0.015,
        monthly_growth_rate: float = 0.06,
        growth_volatility: float = 0.03,
        horizon_months: int = 12,
        n_simulations: int = 100000,
    ) -> MonteCarloRiskResult:
        """10만 회 몬테카를로 모의실험으로 향후 ARR과 하방 VaR를 추정함"""
        cls._warmup_jit()

        t0 = time.perf_counter()
        sim_arr = _simulate_arr_core(
            n_sims=n_simulations,
            mrr_0=float(current_mrr),
            base_churn=float(monthly_churn_rate),
            churn_vol=float(churn_volatility),
            growth_mean=float(monthly_growth_rate),
            growth_vol=float(growth_volatility),
            months=int(horizon_months),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        mean_val = float(np.mean(sim_arr))
        median_val = float(np.median(sim_arr))
        std_val = float(np.std(sim_arr))

        # 하방 위험 계산
        p5 = float(np.percentile(sim_arr, 5))
        p1 = float(np.percentile(sim_arr, 1))
        p10 = float(np.percentile(sim_arr, 10))
        p25 = float(np.percentile(sim_arr, 25))
        p50 = median_val
        p75 = float(np.percentile(sim_arr, 75))
        p90 = float(np.percentile(sim_arr, 90))
        p95 = float(np.percentile(sim_arr, 95))

        # VaR: 기댓값과 5·1 백분위수의 차이
        var_95 = max(0.0, mean_val - p5)
        var_99 = max(0.0, mean_val - p1)

        # CVaR (95%): 5 백분위수 이하 구간의 평균 손실
        tail_5 = sim_arr[sim_arr <= p5]
        cvar_95 = max(0.0, mean_val - float(np.mean(tail_5))) if len(tail_5) > 0 else var_95

        percentiles_dict = {
            "p5 (Worst 5%)": round(p5, 0),
            "p10": round(p10, 0),
            "p25": round(p25, 0),
            "p50 (Median)": round(p50, 0),
            "p75": round(p75, 0),
            "p90": round(p90, 0),
            "p95 (Best 5%)": round(p95, 0),
        }

        risk_summary = (
            f"12개월 기대 총매출(Mean ARR)은 {mean_val:,.0f}원이며, "
            f"95% 신뢰수준 최대 하방 위험(VaR 95%)은 {var_95:,.0f}원(최소 {p5:,.0f}원 보장), "
            f"극단적 하방 시나리오(CVaR 95%) 평균 결손액은 {cvar_95:,.0f}원입니다."
        )

        return MonteCarloRiskResult(
            n_simulations=n_simulations,
            horizon_months=horizon_months,
            mean_projected_arr=round(mean_val, 0),
            median_projected_arr=round(median_val, 0),
            std_projected_arr=round(std_val, 0),
            var_95=round(var_95, 0),
            var_99=round(var_99, 0),
            cvar_95=round(cvar_95, 0),
            percentiles=percentiles_dict,
            execution_time_ms=round(elapsed_ms, 2),
            risk_summary=risk_summary,
        )

    @classmethod
    def simulate_clv_distribution(
        cls,
        avg_monthly_arpu: float,
        monthly_retention_rate: float = 0.95,
        annual_discount_rate: float = 0.08,
        horizon_months: int = 36,
        n_simulations: int = 50000,
    ) -> MonteCarloCLVResult:
        """확률적 이용 기간과 지출 충격을 반영해 경험적 CLV 분포를 모의실험함"""
        cls._warmup_jit()

        monthly_discount = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0

        t0 = time.perf_counter()
        sim_clv = _simulate_clv_core(
            n_sims=n_simulations,
            base_arpu=float(avg_monthly_arpu),
            monthly_retention=float(monthly_retention_rate),
            monthly_discount_rate=float(monthly_discount),
            max_months=int(horizon_months),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return MonteCarloCLVResult(
            n_simulations=n_simulations,
            horizon_months=horizon_months,
            mean_clv=round(float(np.mean(sim_clv)), 2),
            median_clv=round(float(np.median(sim_clv)), 2),
            p10_clv=round(float(np.percentile(sim_clv, 10)), 2),
            p90_clv=round(float(np.percentile(sim_clv, 90)), 2),
            execution_time_ms=round(elapsed_ms, 2),
        )
