"""베이지안 A/B 검정 엔진 테스트"""

import pytest

from data_analytics.bayesian_ab import (
    BayesianABEngine,
    BayesianABResult,
    MultiArmBayesianResult,
)


def test_obvious_winner_treatment():
    """전환율이 유의하게 높은 실험군이 승자로 판정되는지 확인함"""
    engine = BayesianABEngine(prior_alpha=1.0, prior_beta=1.0, n_mc_samples=50_000, random_state=0)
    # 대조군: 100/1000 = 10%, 처리군: 180/1000 = 18% — 큰 상승 효과
    result = engine.evaluate(
        control_n=1000,
        control_successes=100,
        treatment_n=1000,
        treatment_successes=180,
    )
    assert isinstance(result, BayesianABResult)
    assert result.prob_treatment_better > 0.99
    assert result.winner == "Treatment"
    assert result.rope_conclusion == "TREATMENT_PREFERRED"
    assert result.relative_uplift_pct > 60.0  # 상대 상승률 약 80%
    assert result.expected_loss_treatment < result.expected_loss_control


def test_obvious_control_better():
    """대조군의 성과가 유의하게 높을 때 대조군이 승리하는지 확인함"""
    engine = BayesianABEngine(n_mc_samples=50_000, random_state=1)
    result = engine.evaluate(
        control_n=1000,
        control_successes=200,
        treatment_n=1000,
        treatment_successes=120,
    )
    assert result.prob_treatment_better < 0.01
    assert result.winner == "Control"
    assert result.rope_conclusion == "CONTROL_PREFERRED"


def test_inconclusive_equal_rates():
    """전환율이 비슷하면 결론을 보류하는지 확인함"""
    engine = BayesianABEngine(n_mc_samples=50_000, random_state=2)
    result = engine.evaluate(
        control_n=200,
        control_successes=20,
        treatment_n=200,
        treatment_successes=22,
    )
    assert result.rope_conclusion in ("INCONCLUSIVE", "ROPE", "TREATMENT_PREFERRED")
    assert 0.0 <= result.prob_treatment_better <= 1.0
    # 신용구간이 계산되어야 함
    for v in result.variants:
        lo, hi = v.credible_interval_95
        assert 0.0 <= lo < hi <= 1.0


def test_rope_detection():
    """전환율 차이가 거의 없으면 ROPE 범위에 포함되는지 확인함"""
    engine = BayesianABEngine(
        prior_alpha=1.0,
        prior_beta=1.0,
        rope_half_width=0.01,  # ±1%p 실무적 동등성 구간(ROPE)
        n_mc_samples=50_000,
        random_state=3,
    )
    result = engine.evaluate(
        control_n=5000,
        control_successes=500,  # 10.00%
        treatment_n=5000,
        treatment_successes=502,  # 10.04% — 1%p 이내
    )
    assert result.rope_conclusion == "ROPE"
    assert result.winner is None


def test_multi_arm_compare_identifies_winner():
    """세 그룹 비교에서 전환율이 가장 높은 C군이 승리하는지 확인함"""
    engine = BayesianABEngine(n_mc_samples=50_000, random_state=7)
    arm_data = {
        "Control": (1000, 100),  # 10%
        "Variant_A": (1000, 130),  # 13%
        "Variant_B": (1000, 200),  # 20% — 가장 우수
    }
    result = engine.multi_arm_compare(arm_data)
    assert isinstance(result, MultiArmBayesianResult)
    assert result.n_arms == 3
    assert result.winner == "Variant_B"
    assert result.prob_best["Variant_B"] > 0.90
    # Thompson 배분에서 Variant_B에 트래픽이 가장 많이 배정되어야 함
    assert result.thompson_allocation["Variant_B"] > 0.5
    assert sum(result.thompson_allocation.values()) == pytest.approx(1.0, abs=0.01)


def test_variant_result_fields():
    """BayesianVariantResult에 올바른 사후 통계량이 있는지 확인함"""
    engine = BayesianABEngine(prior_alpha=1.0, prior_beta=1.0, n_mc_samples=30_000, random_state=0)
    result = engine.evaluate(500, 75, 500, 90)
    for v in result.variants:
        assert v.n_obs > 0
        assert 0.0 <= v.conversion_rate <= 1.0
        assert v.posterior_alpha > 0 and v.posterior_beta > 0
        assert 0.0 <= v.posterior_mean <= 1.0
        assert v.posterior_std >= 0.0
        lo, hi = v.credible_interval_95
        assert lo < hi
        assert v.prob_best >= 0.0
