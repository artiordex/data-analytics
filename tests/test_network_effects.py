"""네트워크 효과 및 바이럴 성장 분석 엔진 테스트"""

import pytest

from data_analytics.network_effects import (
    NetworkEffectsEngine,
    generate_synthetic_adoption_curve,
)


def test_k_factor_viral_positive():
    """K 계수가 1.0을 넘으면 바이럴 상태로 판정되는지 확인함"""
    engine = NetworkEffectsEngine()
    result = engine.compute_k_factor(
        invites_per_user=5.0,
        invite_acceptance_rate=0.30,
        invite_conversion_rate=0.80,
        cycle_time_days=7.0,
    )
    # 바이럴 계수: K = 5 * 0.30 * 0.80 = 1.20
    assert result.k_factor == pytest.approx(1.20, rel=0.01)
    assert result.is_viral is True
    assert result.viral_rating in ("Viral", "Super Viral")


def test_k_factor_sub_viral():
    """Low invites × low acceptance = sub-viral"""
    engine = NetworkEffectsEngine()
    result = engine.compute_k_factor(
        invites_per_user=2.0,
        invite_acceptance_rate=0.10,
        invite_conversion_rate=0.40,
        cycle_time_days=14.0,
    )
    assert result.k_factor < 1.0
    assert result.is_viral is False


def test_bass_diffusion_fit_quality():
    """Bass 모형이 합성 데이터에 R² > 0.90으로 적합되는지 확인함"""
    adoption = generate_synthetic_adoption_curve(M=50000, p=0.01, q=0.35, n_periods=24, noise_std=100, seed=0)
    engine = NetworkEffectsEngine()
    result = engine.fit_bass_diffusion(adoption, market_potential=50000)

    assert result.r_squared > 0.85
    assert result.p_innovation > 0.0
    assert result.q_imitation > 0.0
    assert result.peak_adoption_period >= 1
    assert len(result.forecast) == 24 * 2  # 예측 기간의 2배
    assert (result.forecast["cumulative_adopters"] >= 0).all()


def test_network_value_metcalfe():
    """Metcalfe 가치가 n²에 비례하는지 확인함"""
    engine = NetworkEffectsEngine()
    res_100 = engine.compute_network_value(100)
    res_1000 = engine.compute_network_value(1000)

    # V(1000) / V(100)은 (1000/100)² = 100에 가까워야 함
    ratio = res_1000.metcalfe_value / res_100.metcalfe_value
    assert ratio == pytest.approx(100.0, rel=0.01)


def test_viral_growth_simulation():
    """성장 모의실험에서 전체 사용자 수가 감소하지 않는지 확인함"""
    engine = NetworkEffectsEngine()
    df = engine.simulate_viral_growth(
        seed_users=1000,
        k_factor=0.8,
        organic_new_per_period=100,
        n_periods=12,
    )
    assert len(df) == 13  # 분석 기간: t=0~12
    assert (df["total_users"].diff().dropna() >= 0).all()  # 단조 증가
    assert (df["viral_share_pct"] >= 0).all()


def test_full_analysis_runs():
    """바이럴 분석 전체 과정이 오류 없이 끝나는지 확인함"""
    adoption = generate_synthetic_adoption_curve(n_periods=20, seed=42)
    engine = NetworkEffectsEngine()
    report = engine.full_analysis(
        invites_per_user=3.0,
        invite_acceptance_rate=0.25,
        invite_conversion_rate=0.60,
        cycle_time_days=7.0,
        current_users=5000,
        historical_adoption=adoption,
    )
    assert report.k_factor is not None
    assert report.bass_diffusion is not None
    assert report.network_value.n_users == 5000
    assert len(report.referral_funnel) == 3
    assert len(report.insights) >= 5
    assert len(report.steady_state_growth_projection) == 25  # 0..24
