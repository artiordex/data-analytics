"""리텐션 경제성 분석 엔진 테스트"""

import numpy as np
import pytest

from data_analytics.retention_economics import (
    RetentionEconomicsEngine,
    generate_synthetic_cohort_specs,
)


def test_cohort_retention_grr_monotone():
    """GRR이 100% 이하이고 단조 비증가하는지 확인함"""
    engine = RetentionEconomicsEngine()
    result = engine.compute_cohort_retention(
        cohort_label="Q1",
        initial_customers=100,
        initial_mrr=100_000.0,
        monthly_churn_rate=0.02,
        monthly_expansion_rate=0.0,  # 매출 확장이 없으면 GRR = NRR
        n_months=24,
    )
    assert result.grr_12m <= 100.0
    assert result.nrr_12m <= 100.0  # 매출 확장이 없으므로 NRR ≤ GRR
    grr_values = result.period_data["grr"].values
    diffs = np.diff(grr_values)
    assert np.all(diffs <= 0.0001)  # 부동소수점 오차를 허용하며 증가하지 않아야 함


def test_cohort_nrr_above_100_with_expansion():
    """확장 매출이 충분하면 순매출 유지율(NRR)이 100%를 넘는지 확인함(순이탈률 음수)"""
    engine = RetentionEconomicsEngine()
    result = engine.compute_cohort_retention(
        cohort_label="Enterprise",
        initial_customers=50,
        initial_mrr=500_000.0,
        monthly_churn_rate=0.005,  # 매우 낮은 이탈률
        monthly_expansion_rate=0.03,  # 월 3% 매출 확장
        n_months=12,
    )
    assert result.nrr_12m > 100.0, "Strong expansion should yield NRR > 100%"
    assert result.ltv_per_customer > 0.0


def test_mrr_waterfall_accounting():
    """MRR 워터폴의 기말 값이 기초 + 신규 + 확장 - 축소 - 이탈과 일치하는지 확인함"""
    engine = RetentionEconomicsEngine()
    waterfall = engine.build_mrr_waterfall(
        periods=["Jan", "Feb", "Mar"],
        new_mrr=[10000, 12000, 11000],
        expansion_mrr=[3000, 3500, 4000],
        contraction_mrr=[1000, 1500, 1200],
        churn_mrr=[2000, 2500, 2200],
        starting_mrr=100_000.0,
    )
    assert len(waterfall) == 3
    for w in waterfall:
        expected_end = w.starting_mrr + w.new_mrr + w.expansion_mrr - w.contraction_mrr - w.churn_mrr
        assert w.ending_mrr == pytest.approx(expected_end, abs=1.0)


def test_churn_roi_positive_arr_delta():
    """이탈률 개선으로 ARR이 증가하는지 확인함"""
    engine = RetentionEconomicsEngine()
    result = engine.simulate_churn_roi(
        baseline_monthly_churn_pct=2.0,
        improvement_bps=50,  # 0.50%p 개선
        baseline_arr=5_000_000.0,
        avg_customers=500,
        avg_ltv=50_000.0,
        csm_investment=100_000.0,
        n_months=12,
    )
    assert result.arr_delta > 0, "Reducing churn should increase ARR"
    assert result.arr_delta_pct > 0.0
    assert result.ltv_delta_per_customer > 0.0
    assert result.improved_monthly_churn_pct < result.baseline_monthly_churn_pct


def test_full_report_runs():
    """전체 보고서가 유효한 결과로 끝까지 생성되는지 확인함"""
    specs = generate_synthetic_cohort_specs(n_cohorts=3, seed=99)
    engine = RetentionEconomicsEngine()
    report = engine.full_report(
        cohort_specs=specs,
        baseline_arr=2_000_000.0,
        avg_customers=200,
    )
    assert len(report.cohort_metrics) == 3
    assert len(report.mrr_waterfall) == 6  # 가상 6개월 증감표
    assert report.portfolio_grr > 0.0
    assert report.portfolio_nrr > 0.0
    assert len(report.insights) >= 5
    assert report.churn_roi.arr_delta != 0.0


def test_synthetic_cohort_specs():
    """합성 모수가 양수인 유효한 값인지 확인함"""
    specs = generate_synthetic_cohort_specs(n_cohorts=4)
    assert len(specs) == 4
    for s in specs:
        assert s["customers"] > 0
        assert s["mrr"] > 0
        assert 0 < s["churn_rate"] < 0.10
        assert 0 < s["expansion_rate"] < 0.10
