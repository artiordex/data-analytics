"""경쟁 위험 생존 분석 엔진 단위·통합 테스트"""

from __future__ import annotations

from data_analytics.competing_risks import CompetingRisksEngine, CompetingRisksResult


def test_generate_saas_churn_dataset():
    df = CompetingRisksEngine.generate_saas_churn_dataset(n_samples=500, seed=42)
    assert len(df) == 500
    assert "user_id" in df.columns
    assert "duration_days" in df.columns
    assert "event_code" in df.columns
    assert "event_label" in df.columns

    event_codes = set(df["event_code"].unique())
    # 중도절단(0)과 여러 원인(1, 2 등)을 포함해야 함
    assert 0 in event_codes
    assert 1 in event_codes
    assert 2 in event_codes
    assert (df["duration_days"] > 0).all()


def test_competing_risks_fit_and_cif_estimation():
    df = CompetingRisksEngine.generate_saas_churn_dataset(n_samples=800, seed=123)

    covariates = ["weekly_sessions", "team_seats", "support_tickets", "card_retries"]
    result = CompetingRisksEngine.fit(
        df,
        duration_col="duration_days",
        event_col="event_code",
        covariates=covariates,
        milestones=(30, 90, 180, 365),
    )

    assert isinstance(result, CompetingRisksResult)
    assert result.total_subjects == 800
    assert result.censored_count > 0
    assert len(result.causes) >= 2

    # 누적 발생률 확인
    for cause_id, summary in result.causes.items():
        assert summary.total_events > 0
        assert 0.0 <= summary.percentage <= 100.0
        # CIF는 시간에 따라 감소하지 않아야 함
        prev_cif = 0.0
        for m in (30, 90, 180, 365):
            cif_val = summary.cif_milestones[m]
            assert cif_val >= prev_cif - 1e-5
            prev_cif = cif_val

            # 경쟁 위험에서는 경쟁 위험 편향으로 단순 KM이 실제 CIF 이상임
            naive_val = summary.naive_km_milestones[m]
            assert naive_val >= cif_val - 1e-4
            assert summary.bias_gap_pct[m] >= -1e-4

    # 원인별 Cox 모형 적합 확인
    assert len(result.cause_specific_hazards) >= 2
    for cause_id, cph_res in result.cause_specific_hazards.items():
        assert cph_res.concordance_index > 0.0
        for cov in covariates:
            assert cov in cph_res.hazard_ratios
            assert cph_res.hazard_ratios[cov] > 0.0
            assert 0.0 <= cph_res.p_values[cov] <= 1.0

    # 주요 시점 비교 데이터프레임 확인
    assert not result.milestone_comparison_df.empty
    assert "true_cif_pct" in result.milestone_comparison_df.columns
    assert "naive_km_pct" in result.milestone_comparison_df.columns

    # 분석 인사이트 확인
    assert len(result.insights) >= 2
    assert any("competing" in ins.lower() or "bias" in ins.lower() for ins in result.insights)
