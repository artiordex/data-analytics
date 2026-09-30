# =============================================================================
# 파일명: scenario_planning.py
# 경로: src/data_analytics/scenario_planning.py
# 목적: 스타트업 시나리오 플래닝 및 재무 시뮬레이션을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Startup Scenario Planning & Financial Simulation Engine.

Strategic financial modeling with:
- Bear / Base / Bull ARR growth scenarios (Monte Carlo simulation)
- Headcount & burn rate projections under each scenario
- Unit Economics stress test: LTV/CAC, Payback, Magic Number sensitivity
- Runway analysis: months of runway under each scenario
- Tornado chart sensitivity data: key drivers of ARR variance
- S&OP (Sales & Operations Planning) alignment table
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ScenarioAssumptions:
    """시나리오별 성장률, 이탈률, CAC 등 입력 가정을 정의함."""

    name: str  # "Bear", "Base", "Bull"
    annual_arr_growth_rate: float  # e.g. 0.80 for 80% YoY growth
    monthly_churn_rate: float  # e.g. 0.02 for 2%
    gross_margin_pct: float  # e.g. 0.78 for 78%
    cac: float  # avg CAC in KRW
    nrr: float  # net revenue retention (e.g. 1.10)
    headcount_growth_pct: float  # annual HC growth rate
    opex_per_employee_annual: float  # annual opex per employee


@dataclass
class ScenarioProjection:
    """기간 경과에 따른 ARR, 현금 잔고, 런웨이 재무 전망치를 저장함."""

    scenario: ScenarioAssumptions
    # Monthly time series
    monthly_df: pd.DataFrame  # period, arr, mrr, gross_profit, opex, ebitda, runway_months
    year1_arr: float
    year2_arr: float
    year3_arr: float
    year3_arr_cagr: float
    ebitda_margin_y3: float
    months_to_default: int | None  # None if infinite runway
    ltv_cac_ratio: float
    magic_number: float


@dataclass
class TornadoSensitivity:
    """주요 비즈니스 동인의 ±10% 변동에 따른 ARR 민감도 순위를 저장함."""

    driver_name: str
    base_arr: float
    upside_arr: float
    downside_arr: float
    upside_pct: float
    downside_pct: float
    impact_range_pct: float  # upside - downside


@dataclass
class ScenarioPlanningReport:
    """시나리오별 재무 전망, 토네이도 민감도 및 몬테카를로 불확실성 리포트를 저장함."""

    base_arr: float  # Starting ARR
    scenarios: list[ScenarioProjection]
    monte_carlo_df: pd.DataFrame  # n_sims x {year1, year2, year3, scenario}
    tornado_sensitivities: list[TornadoSensitivity]
    s_and_op_table: pd.DataFrame
    insights: list[str] = field(default_factory=list)


class ScenarioPlanningEngine:
    """결정론적 시나리오 플래닝 및 확률론적 시뮬레이션을 통해 미래 재무 궤적을 평가함."""

    def project_scenario(
        self,
        scenario: ScenarioAssumptions,
        starting_arr: float,
        starting_headcount: int,
        starting_cash: float,
        n_months: int = 36,
    ) -> ScenarioProjection:
        """Project ARR, EBITDA, and runway for a scenario.

        Args:
            scenario: Scenario assumptions.
            starting_arr: Current ARR.
            starting_headcount: Current headcount.
            starting_cash: Cash on hand.
            n_months: Projection horizon (months).
        """
        monthly_growth = (1 + scenario.annual_arr_growth_rate) ** (1 / 12) - 1
        monthly_nrr_gain = scenario.nrr ** (1 / 12) - 1

        rows = []
        arr = starting_arr
        mrr = arr / 12
        hc = float(starting_headcount)
        cash = float(starting_cash)
        monthly_opex_per_hc = scenario.opex_per_employee_annual / 12

        for t in range(1, n_months + 1):
            # ARR evolution: new + expansion - churn
            new_arr = arr * monthly_growth * 0.7  # 70% from new logos
            expansion = arr * monthly_nrr_gain
            churn_arr = arr * scenario.monthly_churn_rate * 12 / 12
            arr = arr + new_arr + expansion - churn_arr
            arr = max(0.0, arr)
            mrr = arr / 12

            # Headcount growth
            hc = hc * (1 + scenario.headcount_growth_pct / 12)

            # P&L
            gross_profit = mrr * scenario.gross_margin_pct
            opex = hc * monthly_opex_per_hc
            ebitda = gross_profit - opex
            cash += ebitda
            runway_months = cash / max(abs(min(ebitda, 0.0)) + 1.0, 1.0) if ebitda < 0 else 999.0

            rows.append(
                {
                    "period": t,
                    "arr": round(arr, 0),
                    "mrr": round(mrr, 0),
                    "gross_profit": round(gross_profit, 0),
                    "opex": round(opex, 0),
                    "ebitda": round(ebitda, 0),
                    "headcount": round(hc, 1),
                    "cash": round(cash, 0),
                    "runway_months": round(min(runway_months, 999.0), 1),
                }
            )

        monthly_df = pd.DataFrame(rows)
        y1 = (
            float(monthly_df[monthly_df["period"] == 12]["arr"].values[0])
            if 12 <= n_months
            else float(monthly_df["arr"].iloc[-1])
        )
        y2 = (
            float(monthly_df[monthly_df["period"] == 24]["arr"].values[0])
            if 24 <= n_months
            else float(monthly_df["arr"].iloc[-1])
        )
        y3 = (
            float(monthly_df[monthly_df["period"] == 36]["arr"].values[0])
            if 36 <= n_months
            else float(monthly_df["arr"].iloc[-1])
        )

        cagr = (y3 / max(starting_arr, 1.0)) ** (1.0 / 3.0) - 1.0
        ebitda_y3 = float(monthly_df[monthly_df["period"] == min(36, n_months)]["ebitda"].values[0])
        ebitda_margin_y3 = ebitda_y3 / max(y3 / 12, 1.0) * 100  # vs MRR

        # Months to cash-out
        negative_cash = monthly_df[monthly_df["cash"] < 0]
        months_to_default = int(negative_cash["period"].min()) if len(negative_cash) > 0 else None

        # Unit Economics
        arpu_monthly = (starting_arr / 12) / max(starting_headcount, 1) * 3  # rough proxy
        ltv = arpu_monthly * scenario.gross_margin_pct / max(scenario.monthly_churn_rate, 0.001)
        ltv_cac = ltv / max(scenario.cac, 1.0)
        magic = (monthly_df["arr"].diff().fillna(0).head(3).mean()) / max(opex * 12 * 0.4, 1.0)

        return ScenarioProjection(
            scenario=scenario,
            monthly_df=monthly_df,
            year1_arr=round(y1, 0),
            year2_arr=round(y2, 0),
            year3_arr=round(y3, 0),
            year3_arr_cagr=round(cagr * 100, 2),
            ebitda_margin_y3=round(ebitda_margin_y3, 2),
            months_to_default=months_to_default,
            ltv_cac_ratio=round(ltv_cac, 2),
            magic_number=round(magic, 3),
        )

    def run_monte_carlo(
        self,
        base_arr: float,
        base_growth: float,
        base_churn: float,
        n_sims: int = 5000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Monte Carlo simulation of 3-year ARR outcomes.

        Samples growth and churn from truncated normal distributions.
        """
        rng = np.random.default_rng(seed)
        growth_samples = rng.normal(base_growth, base_growth * 0.25, n_sims)
        growth_samples = np.clip(growth_samples, -0.50, 3.0)
        churn_samples = rng.normal(base_churn, base_churn * 0.30, n_sims)
        churn_samples = np.clip(churn_samples, 0.005, 0.10)

        y1_arrs, y2_arrs, y3_arrs = [], [], []
        for g, c in zip(growth_samples, churn_samples):
            arr = base_arr
            monthly_g = (1 + g) ** (1 / 12) - 1
            monthly_c = c / 12
            for month in range(36):
                arr = arr + arr * monthly_g - arr * monthly_c
                arr = max(0.0, arr)
                if month == 11:
                    y1_arrs.append(arr)
                elif month == 23:
                    y2_arrs.append(arr)
            y3_arrs.append(arr)

        df = pd.DataFrame(
            {
                "year1_arr": np.round(y1_arrs, 0),
                "year2_arr": np.round(y2_arrs, 0),
                "year3_arr": np.round(y3_arrs, 0),
                "growth_assumption": np.round(growth_samples * 100, 1),
                "churn_assumption": np.round(churn_samples * 100, 2),
            }
        )

        # Label percentile scenarios
        y3 = df["year3_arr"]
        df["scenario_label"] = "Base"
        df.loc[y3 <= y3.quantile(0.25), "scenario_label"] = "Bear"
        df.loc[y3 >= y3.quantile(0.75), "scenario_label"] = "Bull"

        return df

    def compute_tornado_sensitivity(
        self,
        base_arr: float,
        base_assumptions: dict[str, float],
        driver_order: list[str] | None = None,
        delta_pct: float = 0.10,
    ) -> list[TornadoSensitivity]:
        """Compute ARR sensitivity to ±delta_pct change in each driver.

        Simplified: ARR proxy = base_arr * (1 + growth_rate)^3 / (1 + churn_rate*3) * nrr
        """
        g = base_assumptions.get("growth_rate", 0.80)
        c = base_assumptions.get("churn_rate", 0.02)
        nrr = base_assumptions.get("nrr", 1.05)
        gm = base_assumptions.get("gross_margin", 0.75)
        cac_efficiency = base_assumptions.get("cac_efficiency", 0.50)

        def arr_proxy(growth: float, churn: float, nrr_: float, gm_: float, cac_eff_: float) -> float:
            return base_arr * (1 + growth) ** 3 / (1 + churn * 36 / 12) * nrr_ * (1 + gm_ * 0.1) * (1 + cac_eff_ * 0.05)

        base_val = arr_proxy(g, c, nrr, gm, cac_efficiency)
        drivers = {
            "ARR Growth Rate": (g, "growth_rate", 1.0, -1.0),
            "Monthly Churn Rate": (c, "churn_rate", -1.0, 1.0),  # higher churn = negative
            "NRR": (nrr, "nrr", 1.0, -1.0),
            "Gross Margin": (gm, "gross_margin", 1.0, -1.0),
            "CAC Efficiency": (cac_efficiency, "cac_efficiency", 1.0, -1.0),
        }

        results: list[TornadoSensitivity] = []
        for driver_label, (base_v, key, up_dir, dn_dir) in drivers.items():
            up_params = {k: v for k, v in base_assumptions.items()}
            dn_params = {k: v for k, v in base_assumptions.items()}
            up_params[key] = base_v * (1 + delta_pct * up_dir)
            dn_params[key] = base_v * (1 + delta_pct * dn_dir)
            up_arr = arr_proxy(
                up_params.get("growth_rate", g),
                up_params.get("churn_rate", c),
                up_params.get("nrr", nrr),
                up_params.get("gross_margin", gm),
                up_params.get("cac_efficiency", cac_efficiency),
            )
            dn_arr = arr_proxy(
                dn_params.get("growth_rate", g),
                dn_params.get("churn_rate", c),
                dn_params.get("nrr", nrr),
                dn_params.get("gross_margin", gm),
                dn_params.get("cac_efficiency", cac_efficiency),
            )
            up_pct = (up_arr - base_val) / base_val * 100
            dn_pct = (dn_arr - base_val) / base_val * 100
            results.append(
                TornadoSensitivity(
                    driver_name=driver_label,
                    base_arr=round(base_val, 0),
                    upside_arr=round(up_arr, 0),
                    downside_arr=round(dn_arr, 0),
                    upside_pct=round(up_pct, 2),
                    downside_pct=round(dn_pct, 2),
                    impact_range_pct=round(up_pct - dn_pct, 2),
                )
            )

        return sorted(results, key=lambda r: r.impact_range_pct, reverse=True)

    def full_report(
        self,
        starting_arr: float,
        starting_headcount: int,
        starting_cash: float,
    ) -> ScenarioPlanningReport:
        """Run complete scenario planning report with Bear/Base/Bull."""
        bear_asm = ScenarioAssumptions(
            name="Bear",
            annual_arr_growth_rate=0.30,
            monthly_churn_rate=0.04,
            gross_margin_pct=0.70,
            cac=3_000_000,
            nrr=0.95,
            headcount_growth_pct=0.10,
            opex_per_employee_annual=80_000_000,
        )
        base_asm = ScenarioAssumptions(
            name="Base",
            annual_arr_growth_rate=0.80,
            monthly_churn_rate=0.02,
            gross_margin_pct=0.78,
            cac=2_000_000,
            nrr=1.10,
            headcount_growth_pct=0.25,
            opex_per_employee_annual=80_000_000,
        )
        bull_asm = ScenarioAssumptions(
            name="Bull",
            annual_arr_growth_rate=1.50,
            monthly_churn_rate=0.01,
            gross_margin_pct=0.82,
            cac=1_500_000,
            nrr=1.20,
            headcount_growth_pct=0.40,
            opex_per_employee_annual=80_000_000,
        )

        projections = []
        for asm in [bear_asm, base_asm, bull_asm]:
            proj = self.project_scenario(asm, starting_arr, starting_headcount, starting_cash)
            projections.append(proj)

        # Monte Carlo
        mc_df = self.run_monte_carlo(starting_arr, 0.80, 0.02, n_sims=5000)

        # Tornado
        base_assumptions = {
            "growth_rate": 0.80,
            "churn_rate": 0.02,
            "nrr": 1.10,
            "gross_margin": 0.78,
            "cac_efficiency": 0.50,
        }
        tornado = self.compute_tornado_sensitivity(starting_arr, base_assumptions)

        # S&OP Table
        sop_rows = []
        for proj in projections:
            sop_rows.append(
                {
                    "시나리오": proj.scenario.name,
                    "Y1 ARR": f"₩{proj.year1_arr:,.0f}",
                    "Y2 ARR": f"₩{proj.year2_arr:,.0f}",
                    "Y3 ARR": f"₩{proj.year3_arr:,.0f}",
                    "3Y CAGR": f"{proj.year3_arr_cagr:.1f}%",
                    "Y3 EBITDA Margin": f"{proj.ebitda_margin_y3:.1f}%",
                    "LTV/CAC": f"{proj.ltv_cac_ratio:.1f}x",
                    "런웨이 고갈 월": f"M{proj.months_to_default}" if proj.months_to_default else "No Default",
                }
            )
        sop_table = pd.DataFrame(sop_rows)

        # Insights
        mc_p25 = mc_df["year3_arr"].quantile(0.25)
        mc_median = mc_df["year3_arr"].quantile(0.50)
        mc_p75 = mc_df["year3_arr"].quantile(0.75)
        top_driver = tornado[0] if tornado else None

        insights = [
            f"Base 시나리오 3년 ARR CAGR: {projections[1].year3_arr_cagr:.1f}% → Y3 ARR ₩{projections[1].year3_arr:,.0f}.",
            f"Monte Carlo 5,000회 시뮬레이션: P25=₩{mc_p25:,.0f} / P50=₩{mc_median:,.0f} / P75=₩{mc_p75:,.0f}.",
            f"최대 ARR 영향 드라이버: '{top_driver.driver_name}' (±10% 변동 시 ARR 범위: {top_driver.impact_range_pct:.1f}%p)."
            if top_driver
            else "",
            f"Bear 시나리오 런웨이: {f'M{projections[0].months_to_default}' if projections[0].months_to_default else '∞ (흑자)'}.",
            f"Bull 시나리오 LTV/CAC: {projections[2].ltv_cac_ratio:.1f}x (기준치 3x 이상 = Excellent).",
        ]
        insights = [i for i in insights if i]

        return ScenarioPlanningReport(
            base_arr=starting_arr,
            scenarios=projections,
            monte_carlo_df=mc_df,
            tornado_sensitivities=tornado,
            s_and_op_table=sop_table,
            insights=insights,
        )
