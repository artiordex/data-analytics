"""Unit tests for Data Quality & Contract Assertion Suite."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_analytics.data_quality import DataQualitySuite


def test_data_quality_suite_assertions(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "order_id": ["ORD_001", "ORD_002", "ORD_003"],
            "user_id": ["USR_01", "USR_02", "USR_03"],
            "amount": [15000.0, 39000.0, 99000.0],
            "status": ["PAID", "PAID", "REFUNDED"],
        }
    )

    suite = (
        DataQualitySuite("orders", df)
        .expect_column_to_exist("order_id")
        .expect_column_to_exist("amount")
        .expect_column_values_to_not_be_null("order_id")
        .expect_column_values_to_be_unique("order_id")
        .expect_column_values_to_be_between("amount", min_val=1000.0, max_val=200000.0)
        .expect_column_values_to_be_in_set("status", {"PAID", "REFUNDED", "FAILED"})
    )

    report = suite.run(output_dir=tmp_path)

    assert report.total_records == 3
    assert report.total_expectations == 6
    assert report.passed_expectations == 6
    assert report.failed_expectations == 0
    assert report.success_rate == 100.0
    assert report.suite_passed is True

    json_file = tmp_path / "quality_report_orders.json"
    assert json_file.exists()


def test_data_quality_detects_violations(tmp_path: Path) -> None:
    # Introduce violations: duplicate order_id, out of range amount, unexpected status
    df = pd.DataFrame(
        {
            "order_id": ["ORD_001", "ORD_001"],  # Duplicate!
            "amount": [-500.0, 50000.0],  # Negative amount!
            "status": ["PAID", "FRAUDULENT"],  # Invalid status!
        }
    )

    suite = (
        DataQualitySuite("dirty_orders", df)
        .expect_column_values_to_be_unique("order_id")
        .expect_column_values_to_be_between("amount", min_val=0.0)
        .expect_column_values_to_be_in_set("status", {"PAID", "REFUNDED"})
    )

    report = suite.run(output_dir=tmp_path)

    assert report.suite_passed is False
    assert report.failed_expectations == 3
    assert report.success_rate == 0.0
