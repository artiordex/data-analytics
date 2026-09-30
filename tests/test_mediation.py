"""인과 매개 분석 엔진 테스트"""

from __future__ import annotations

from data_analytics.mediation import CausalMediationEngine


def test_causal_mediation_decomposition() -> None:
    df = CausalMediationEngine.generate_synthetic_mediation_data(
        n_samples=1000,
        random_state=42,
    )

    res = CausalMediationEngine.fit_mediation(
        df=df,
        treatment_col="new_onboarding_treatment",
        mediator_col="invites_sent_mediator",
        outcome_col="revenue_outcome_thousands",
        covariate_cols=["user_tenure_days"],
        n_bootstraps=200,
        random_state=42,
    )

    assert res.total_effect > 0
    assert res.total_effect_p_value < 0.05

    # 직접 효과는 약 25여야 함
    assert 20.0 <= res.natural_direct_effect <= 30.0
    assert res.direct_effect_p_value < 0.05

    # 간접 효과는 약 3.5 * 15 = 52.5여야 함
    assert 40.0 <= res.natural_indirect_effect <= 65.0
    assert res.indirect_effect_p_value < 0.001
    assert res.sobel_z_stat > 3.0

    # 매개 비율은 50%를 넘어야 함
    assert res.proportion_mediated > 0.50
    assert res.ci_95_indirect[0] < res.natural_indirect_effect < res.ci_95_indirect[1]
    assert "유의미한 매개 효과" in res.summary_text
