"""DuckDB 의미 지표 계층 및 데이터 레이크 엔진 테스트"""

from __future__ import annotations

from data_analytics.semantic_layer import SemanticMetricsEngine


def test_semantic_metrics() -> None:
    # 분해된 MRR
    mrr_df = SemanticMetricsEngine.query_mrr_decomposition()
    assert len(mrr_df) > 0
    assert "period" in mrr_df.columns
    assert "total_mrr" in mrr_df.columns
    assert "new_mrr" in mrr_df.columns
    assert "expansion_mrr" in mrr_df.columns
    assert (mrr_df["total_mrr"] >= 0).all()

    # 단위 경제성
    econ = SemanticMetricsEngine.calculate_unit_economics()
    assert econ.total_revenue > 0
    assert econ.total_customers > 0
    assert econ.ltv_to_cac_ratio > 0
    assert len(econ.metrics_table) >= 5

    # 파티셔닝
    part_path = SemanticMetricsEngine.partition_parquet_dataset()
    assert part_path.exists()
    assert (part_path / "year=2025").exists()
