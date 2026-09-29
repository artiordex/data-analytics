"""Unit tests for Executive Analytics Brief Engine."""

from __future__ import annotations

from pathlib import Path

from data_analytics.executive_brief import ExecutiveBriefEngine


def test_executive_brief_generation(tmp_path: Path) -> None:
    snapshot = ExecutiveBriefEngine.generate_brief(output_dir=tmp_path)

    assert snapshot.total_mrr > 0
    assert snapshot.active_customers > 0
    assert snapshot.ltv_to_cac_ratio > 0
    assert len(snapshot.key_recommendations) >= 3

    md_report = tmp_path / "EXECUTIVE_ANALYTICS_BRIEF.md"
    assert md_report.exists()
    content = md_report.read_text(encoding="utf-8")
    assert "Executive Analytics Intelligence Brief" in content
    assert "Top-Line 성장성 및 SaaS 유닛 이코노믹스" in content
    assert "경영진 의사결정 전략 권고사항" in content
