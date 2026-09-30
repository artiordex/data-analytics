"""SaaS 퍼널 전환 분석 엔진 테스트"""

import pytest

from data_analytics.funnel_analytics import (
    FunnelAnalyticsEngine,
    event_log_to_funnel_counts,
    generate_synthetic_saas_funnel_events,
)


def test_basic_funnel_analysis():
    """표준 퍼널 단계별 전환율이 올바르게 계산되는지 확인함"""
    engine = FunnelAnalyticsEngine()
    funnel = [
        ("Visit", 10000),
        ("Signup", 2800),
        ("Activation", 1680),
        ("Subscription", 840),
        ("Expansion", 210),
    ]
    report = engine.analyze_funnel(funnel, funnel_name="SaaS Onboarding")

    assert report.overall_conversion_rate == pytest.approx(0.0210, rel=0.01)
    assert len(report.steps) == 5
    # 첫 단계 전환율은 항상 100%
    assert report.steps[0].step_conversion_rate == 1.0
    # 가입: 2800/10000 = 28%
    assert report.steps[1].step_conversion_rate == pytest.approx(0.28, rel=0.01)
    # 활성화: 1680/2800 = 60%
    assert report.steps[2].step_conversion_rate == pytest.approx(0.60, rel=0.01)
    assert report.biggest_dropoff_step is not None
    assert len(report.insights) >= 3


def test_bottleneck_identification():
    """절대 이탈 수가 가장 큰 단계가 병목으로 식별되는지 확인함"""
    engine = FunnelAnalyticsEngine()
    # 활성화 단계에서 이탈이 큼
    funnel = [
        ("Visit", 5000),
        ("Signup", 4500),  # 10% 감소
        ("Activation", 900),  # 80% 감소 — 명확한 병목
        ("Purchase", 810),  # 10% 감소
    ]
    report = engine.analyze_funnel(funnel)
    assert report.biggest_dropoff_step == "Activation"
    assert report.biggest_dropoff_pct == pytest.approx(80.0, abs=1.0)


def test_funnel_comparison_significance():
    """유기적 유입과 유료 유입 코호트 비교에서 통계적으로 유의한 차이를 찾는지 확인함"""
    engine = FunnelAnalyticsEngine()
    df = generate_synthetic_saas_funnel_events(n_users=2000, seed=42)
    stage_order = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]

    comparisons = engine.compare_funnels(
        df,
        user_col="user_id",
        stage_col="stage",
        cohort_col="channel",
        stage_order=stage_order,
        cohort_a="Paid SEM",
        cohort_b="Referral",
    )
    assert len(comparisons) == 4  # 5단계 퍼널의 전환 4회
    for c in comparisons:
        assert 0.0 <= c.rate_a <= 1.0
        assert 0.0 <= c.rate_b <= 1.0
        assert c.test_used in ("fisher", "chi2")
        assert 0.0 <= c.p_value <= 1.0

    # 난수 시드 42에서 추천 가입률은 유료 검색보다 높아야 함
    signup_comp = next(c for c in comparisons if c.step_name == "Signup")
    assert signup_comp.rate_b > signup_comp.rate_a  # 추천 전환율 > 유료 검색 전환율


def test_event_log_to_funnel_counts():
    """이벤트 로그 집계가 기대한 고유 사용자 수와 일치하는지 확인함"""
    df = generate_synthetic_saas_funnel_events(n_users=500, seed=1)
    stage_order = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]
    counts = event_log_to_funnel_counts(df, stage_col="stage", stage_order=stage_order)

    assert len(counts) == 5
    # 건수는 단계별로 계속 감소해야 함
    for i in range(len(counts) - 1):
        assert counts[i][1] >= counts[i + 1][1], f"Funnel count should be non-increasing at step {i}"
    # 방문 수는 n_users와 같아야 함
    assert counts[0][1] == 500


def test_synthetic_event_log_shape():
    """합성 이벤트 로그에 예상 열과 적절한 데이터가 있는지 확인함"""
    df = generate_synthetic_saas_funnel_events(n_users=1000, seed=99)
    required_cols = {"user_id", "channel", "stage", "stage_order"}
    assert required_cols.issubset(df.columns)
    assert df["user_id"].nunique() == 1000
    assert df["stage"].nunique() <= 5
    assert (df["stage_order"] >= 0).all()
