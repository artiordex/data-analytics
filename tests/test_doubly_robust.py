"""이중 강건(AIPW) 인과 분석 엔진 단위·통합 테스트"""

from __future__ import annotations

from data_analytics.doubly_robust import (
    DoublyRobustEngine,
    DoublyRobustResult,
    EstimatorComparison,
)


def test_generate_confounded_saas_experiment():
    df = DoublyRobustEngine.generate_confounded_saas_experiment(n_samples=600, true_ate=15.0, seed=42)
    assert len(df) == 600
    assert "user_id" in df.columns
    assert "treatment" in df.columns
    assert "subsequent_ltv" in df.columns
    assert "prior_spend" in df.columns

    # 처리군의 prior_spend가 더 큰 선택 편향이 있는지 확인
    treated_spend = df[df["treatment"] == 1]["prior_spend"].mean()
    control_spend = df[df["treatment"] == 0]["prior_spend"].mean()
    assert treated_spend > control_spend


def test_doubly_robust_fit_and_debiasing():
    df = DoublyRobustEngine.generate_confounded_saas_experiment(n_samples=1000, true_ate=15.0, seed=123)

    result = DoublyRobustEngine.fit(
        df=df,
        treatment_col="treatment",
        outcome_col="subsequent_ltv",
        covariate_cols=["prior_spend", "tenure_months", "weekly_active_days", "support_tickets"],
    )

    assert isinstance(result, DoublyRobustResult)
    assert result.total_samples == 1000
    assert result.treated_count > 0
    assert result.control_count > 0

    comp = result.comparison
    assert isinstance(comp, EstimatorComparison)

    # 실제 ATE는 15.0이며 AIPW는 [12.0, 18.0] 범위여야 함
    assert 12.0 <= comp.aipw_doubly_robust_estimate <= 18.0
    # 단순 차이는 교란으로 크게 양의 편향을 가짐(20.0 초과)
    assert comp.naive_difference > comp.aipw_doubly_robust_estimate
    assert comp.confounding_bias_gap > 3.0

    # 통계적 유의성
    assert comp.aipw_p_value < 0.05
    assert result.is_statistically_significant

    # 공통 지지 영역 진단 확인
    assert not result.propensity_overlap_df.empty
    assert "Min_PS" in result.propensity_overlap_df.columns
    assert "Max_PS" in result.propensity_overlap_df.columns

    # 분석 인사이트 확인
    assert len(result.insights) >= 3
    assert any("selection bias" in ins.lower() for ins in result.insights)
