"""Unit tests for DuckDB Semantic Metrics Layer and Lake Engine."""

from __future__ import annotations

import pandas as pd
import pytest

from data_analytics.semantic_layer import SemanticMetricsEngine


def test_semantic_metrics() -> None:
    # 1. Decomposed MRR
    mrr_df = SemanticMetricsEngine.query_mrr_decomposition()
    assert len(mrr_df) > 0
    assert "period" in mrr_df.columns
    assert "total_mrr" in mrr_df.columns
    assert "new_mrr" in mrr_df.columns
    assert "expansion_mrr" in mrr_df.columns
    assert (mrr_df["total_mrr"] >= 0).all()

    # 2. Unit Economics
    econ = SemanticMetricsEngine.calculate_unit_economics()
    assert econ.total_revenue > 0
    assert econ.total_customers > 0
    assert econ.ltv_to_cac_ratio > 0
    assert len(econ.metrics_table) >= 5

    # 3. Partitioning
    part_path = SemanticMetricsEngine.partition_parquet_dataset()
    assert part_path.exists()
    assert (part_path / "year=2025").exists()
