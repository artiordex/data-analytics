"""Unit test suite for data-analytics package."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from data_analytics.loader import DataLoader
from data_analytics.metrics import MetricsCalculator
from data_analytics.reports import ReportGenerator
from data_analytics.visualizer import Visualizer


@pytest.fixture
def sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"user_id": "U1", "transaction_date": "2025-01-10", "amount": 29000},
            {"user_id": "U2", "transaction_date": "2025-01-15", "amount": 99000},
            {"user_id": "U1", "transaction_date": "2025-02-10", "amount": 29000},
            {"user_id": "U2", "transaction_date": "2025-02-15", "amount": 99000},
            {"user_id": "U3", "transaction_date": "2025-02-20", "amount": 29000},
        ]
    )


@pytest.fixture
def sample_funnel() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"user_id": "U1", "stage": "1. 방문"},
            {"user_id": "U2", "stage": "1. 방문"},
            {"user_id": "U3", "stage": "1. 방문"},
            {"user_id": "U1", "stage": "2. 가입"},
            {"user_id": "U2", "stage": "2. 가입"},
            {"user_id": "U1", "stage": "3. 유료"},
        ]
    )


def test_calculate_mrr(sample_transactions: pd.DataFrame) -> None:
    mrr_df = MetricsCalculator.calculate_mrr(sample_transactions)
    assert len(mrr_df) == 2
    # Jan: 29000 + 99000 = 128000
    assert mrr_df.iloc[0]["mrr"] == 128000
    assert mrr_df.iloc[0]["paying_users"] == 2
    assert mrr_df.iloc[0]["arpu"] == 64000.0

    # Feb: 29000 + 99000 + 29000 = 157000
    assert mrr_df.iloc[1]["mrr"] == 157000
    assert mrr_df.iloc[1]["paying_users"] == 3


def test_calculate_cohort_retention(sample_transactions: pd.DataFrame) -> None:
    retention = MetricsCalculator.calculate_cohort_retention(sample_transactions)
    assert not retention.empty
    # Month 0 should always be 100%
    assert retention.iloc[0, 0] == 100.0


def test_calculate_funnel_conversion(sample_funnel: pd.DataFrame) -> None:
    stages = ["1. 방문", "2. 가입", "3. 유료"]
    funnel = MetricsCalculator.calculate_funnel_conversion(sample_funnel, stage_order=stages)
    assert len(funnel) == 3
    # 3 visitors -> 100%
    assert funnel.iloc[0]["users"] == 3
    assert funnel.iloc[0]["overall_conversion_pct"] == 100.0
    # 2 signups -> 66.67%
    assert funnel.iloc[1]["users"] == 2
    assert funnel.iloc[1]["overall_conversion_pct"] == 66.67
    # 1 paid -> 33.33%
    assert funnel.iloc[2]["users"] == 1
    assert funnel.iloc[2]["overall_conversion_pct"] == 33.33


def test_duckdb_query(sample_transactions: pd.DataFrame) -> None:
    df = sample_transactions
    res = DataLoader.query_duckdb(
        "SELECT user_id, SUM(amount) as total FROM df GROUP BY user_id ORDER BY total DESC",
        tables={"df": df},
    )
    assert len(res) == 3
    assert res.iloc[0]["user_id"] == "U2"
    assert res.iloc[0]["total"] == 198000


def test_visualizer_and_report_generation(sample_transactions: pd.DataFrame, sample_funnel: pd.DataFrame) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        vis = Visualizer(output_dir=tmp_path / "figures")
        reporter = ReportGenerator(output_dir=tmp_path / "reports")

        mrr_df = MetricsCalculator.calculate_mrr(sample_transactions)
        cohort_matrix = MetricsCalculator.calculate_cohort_retention(sample_transactions)
        stages = ["1. 방문", "2. 가입", "3. 유료"]
        funnel_df = MetricsCalculator.calculate_funnel_conversion(sample_funnel, stage_order=stages)

        fig_mrr = vis.plot_mrr_trend(mrr_df, filename="test_mrr.png")
        assert fig_mrr.exists()
        assert fig_mrr.stat().st_size > 1000

        fig_cohort = vis.plot_cohort_heatmap(cohort_matrix, filename="test_cohort.png")
        assert fig_cohort.exists()

        fig_funnel = vis.plot_funnel(funnel_df, filename="test_funnel.png")
        assert fig_funnel.exists()

        md_file, html_file = reporter.generate_executive_report(
            mrr_df,
            cohort_matrix,
            funnel_df,
            {"mrr_chart": fig_mrr, "cohort_chart": fig_cohort, "funnel_chart": fig_funnel},
        )
        assert md_file.exists()
        assert html_file.exists()
        assert "월간 반복 매출" in md_file.read_text(encoding="utf-8")
        assert "<html" in html_file.read_text(encoding="utf-8").lower()


def test_high_volume_event_generator(tmp_path: Path) -> None:
    from data_analytics.generator import generate_high_volume_event_stream

    out_file = tmp_path / "test_events.parquet"
    res_path = generate_high_volume_event_stream(n_events=1500, output_path=out_file)

    assert res_path.exists()
    df = pd.read_parquet(res_path)
    assert len(df) == 1500
    assert "latency_ms" in df.columns
    assert "session_id" in df.columns
    assert "device" in df.columns
    assert "event_type" in df.columns
