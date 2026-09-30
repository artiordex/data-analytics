"""시나리오 계획 및 재무 모의실험 엔진 테스트"""

from data_analytics.scenario_planning import (
    ScenarioAssumptions,
    ScenarioPlanningEngine,
)


def _make_base_asm() -> ScenarioAssumptions:
    return ScenarioAssumptions(
        name="Base",
        annual_arr_growth_rate=0.80,
        monthly_churn_rate=0.02,
        gross_margin_pct=0.78,
        cac=2_000_000,
        nrr=1.10,
        headcount_growth_pct=0.25,
        opex_per_employee_annual=80_000_000,
    )


def test_projection_arr_growth():
    """강세 시나리오의 3년 차 ARR이 약세 시나리오보다 큰지 확인함"""
    engine = ScenarioPlanningEngine()
    bear = ScenarioAssumptions(
        name="Bear",
        annual_arr_growth_rate=0.20,
        monthly_churn_rate=0.04,
        gross_margin_pct=0.70,
        cac=4_000_000,
        nrr=0.95,
        headcount_growth_pct=0.05,
        opex_per_employee_annual=80_000_000,
    )
    bull = ScenarioAssumptions(
        name="Bull",
        annual_arr_growth_rate=1.50,
        monthly_churn_rate=0.005,
        gross_margin_pct=0.82,
        cac=1_000_000,
        nrr=1.25,
        headcount_growth_pct=0.40,
        opex_per_employee_annual=80_000_000,
    )
    proj_bear = engine.project_scenario(bear, starting_arr=1_000_000, starting_headcount=20, starting_cash=5_000_000)
    proj_bull = engine.project_scenario(bull, starting_arr=1_000_000, starting_headcount=20, starting_cash=5_000_000)

    assert proj_bull.year3_arr > proj_bear.year3_arr
    assert proj_bull.year3_arr_cagr > proj_bear.year3_arr_cagr
    assert proj_bull.ltv_cac_ratio > proj_bear.ltv_cac_ratio


def test_projection_monthly_df_structure():
    """월별 전망이 필수 열을 포함한 36개 행인지 확인함"""
    engine = ScenarioPlanningEngine()
    proj = engine.project_scenario(_make_base_asm(), 2_000_000, 30, 10_000_000)
    assert len(proj.monthly_df) == 36
    required_cols = {"period", "arr", "mrr", "gross_profit", "opex", "ebitda", "cash"}
    assert required_cols.issubset(proj.monthly_df.columns)
    assert (proj.monthly_df["arr"] >= 0).all()


def test_monte_carlo_output():
    """몬테카를로 결과가 시나리오 라벨을 포함한 5,000개 행인지 확인함"""
    engine = ScenarioPlanningEngine()
    mc_df = engine.run_monte_carlo(1_000_000, 0.80, 0.02, n_sims=5000, seed=0)
    assert len(mc_df) == 5000
    assert set(mc_df["scenario_label"]).issubset({"Bear", "Base", "Bull"})
    assert (mc_df["year1_arr"] >= 0).all()
    assert (mc_df["year3_arr"] >= mc_df["year1_arr"] - 1).all()  # 대체로 증가해야 함
    # 성장률 80%일 때 ARR 중앙값은 시작 ARR보다 커야 함
    assert mc_df["year3_arr"].median() > 1_000_000


def test_tornado_sensitivity_ordered():
    """토네이도 분석 요인이 영향 범위 내림차순으로 정렬되는지 확인함"""
    engine = ScenarioPlanningEngine()
    base_asm = {"growth_rate": 0.80, "churn_rate": 0.02, "nrr": 1.10, "gross_margin": 0.75, "cac_efficiency": 0.50}
    tornado = engine.compute_tornado_sensitivity(5_000_000, base_asm)
    assert len(tornado) == 5
    for i in range(len(tornado) - 1):
        assert tornado[i].impact_range_pct >= tornado[i + 1].impact_range_pct
    # 상승 시나리오는 하락 시나리오보다 커야 함
    for t in tornado:
        assert t.upside_pct > t.downside_pct


def test_full_report_runs():
    """약세·기준·강세 전망을 포함한 전체 시나리오 보고서가 생성되는지 확인함"""
    engine = ScenarioPlanningEngine()
    report = engine.full_report(
        starting_arr=3_000_000,
        starting_headcount=25,
        starting_cash=8_000_000,
    )
    assert len(report.scenarios) == 3
    assert report.scenarios[0].scenario.name == "Bear"
    assert report.scenarios[1].scenario.name == "Base"
    assert report.scenarios[2].scenario.name == "Bull"
    assert len(report.monte_carlo_df) == 5000
    assert len(report.tornado_sensitivities) == 5
    assert len(report.s_and_op_table) == 3
    assert len(report.insights) >= 4

    # ARR 순서는 상승 > 기준 > 하락
    arrs = [p.year3_arr for p in report.scenarios]
    assert arrs[0] < arrs[1] < arrs[2]
