# =============================================================================
# 파일명: data_quality.py
# 경로: src/data_analytics/data_quality.py
# 목적: 자동화된 데이터 품질 진단 및 계약 단언 스위트를 실행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Automated Data Quality & Contract Assertion Framework.

Implements declarative Great Expectations-style data quality suites over DataFrames
including null checks, uniqueness, range constraints, categorical set validation,
and Benford's Law anomaly/fraud diagnostics for financial transactions.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from data_analytics.config import REPORTS_DIR

logger = logging.getLogger("data_analytics.data_quality")


@dataclass
class ExpectationResult:
    """단일 데이터 품질 단언 규칙(Expectation)의 검증 결과를 저장함."""
    expectation_type: str
    column: str
    success: bool
    observed_value: Any
    expected_value: Any
    details: dict[str, Any]


@dataclass
class QualitySuiteReport:
    """데이터 품질 단언 스위트 전체 실행 결과 및 통과율 리포트를 저장함."""
    dataset_name: str
    total_records: int
    total_expectations: int
    passed_expectations: int
    failed_expectations: int
    success_rate: float
    suite_passed: bool
    results: list[ExpectationResult]


class DataQualitySuite:
    """프로덕션 데이터셋의 결측치, 고유성, 범위, 무결성 제약조건을 자동으로 검증함."""

    def __init__(self, dataset_name: str, df: pd.DataFrame) -> None:
        self.dataset_name = dataset_name
        self.df = df
        self.n_rows = len(df)
        self.results: list[ExpectationResult] = []

    def expect_column_to_exist(self, column: str) -> DataQualitySuite:
        exists = column in self.df.columns
        self.results.append(
            ExpectationResult(
                expectation_type="expect_column_to_exist",
                column=column,
                success=exists,
                observed_value=exists,
                expected_value=True,
                details={"exists": exists},
            )
        )
        return self

    def expect_column_values_to_not_be_null(self, column: str, max_null_pct: float = 0.0) -> DataQualitySuite:
        if column not in self.df.columns:
            return self
        null_count = int(self.df[column].isna().sum())
        null_pct = (null_count / max(self.n_rows, 1)) * 100.0
        success = null_pct <= max_null_pct
        self.results.append(
            ExpectationResult(
                expectation_type="expect_column_values_to_not_be_null",
                column=column,
                success=success,
                observed_value=f"{null_pct:.2f}% ({null_count} nulls)",
                expected_value=f"<= {max_null_pct:.2f}%",
                details={"null_count": null_count, "null_pct": round(null_pct, 3)},
            )
        )
        return self

    def expect_column_values_to_be_unique(self, column: str) -> DataQualitySuite:
        if column not in self.df.columns:
            return self
        n_unique = int(self.df[column].nunique(dropna=False))
        is_unique = n_unique == self.n_rows
        duplicates = self.n_rows - n_unique
        self.results.append(
            ExpectationResult(
                expectation_type="expect_column_values_to_be_unique",
                column=column,
                success=is_unique,
                observed_value=f"{duplicates} duplicate values",
                expected_value="0 duplicates",
                details={"duplicate_count": duplicates, "unique_count": n_unique},
            )
        )
        return self

    def expect_column_values_to_be_between(
        self,
        column: str,
        min_val: float | None = None,
        max_val: float | None = None,
    ) -> DataQualitySuite:
        if column not in self.df.columns:
            return self
        vals = self.df[column].dropna().values.astype(float)
        obs_min = float(np.min(vals)) if len(vals) > 0 else 0.0
        obs_max = float(np.max(vals)) if len(vals) > 0 else 0.0

        success = True
        if min_val is not None and obs_min < min_val:
            success = False
        if max_val is not None and obs_max > max_val:
            success = False

        self.results.append(
            ExpectationResult(
                expectation_type="expect_column_values_to_be_between",
                column=column,
                success=success,
                observed_value=f"[{obs_min:,.2f}, {obs_max:,.2f}]",
                expected_value=f"[{'-inf' if min_val is None else f'{min_val:,.2f}'}, {'inf' if max_val is None else f'{max_val:,.2f}'}]",
                details={"observed_min": obs_min, "observed_max": obs_max},
            )
        )
        return self

    def expect_column_values_to_be_in_set(self, column: str, allowed_set: set[Any]) -> DataQualitySuite:
        if column not in self.df.columns:
            return self
        unique_vals = set(self.df[column].dropna().unique())
        unexpected = unique_vals - set(allowed_set)
        success = len(unexpected) == 0
        self.results.append(
            ExpectationResult(
                expectation_type="expect_column_values_to_be_in_set",
                column=column,
                success=success,
                observed_value=f"{len(unexpected)} unexpected categories" if unexpected else "All valid",
                expected_value=f"Subset of {list(allowed_set)[:5]}...",
                details={"unexpected_values": list(unexpected)},
            )
        )
        return self

    def expect_benford_law_conformance(self, column: str, p_threshold: float = 0.01) -> DataQualitySuite:
        """Tests whether positive numerical transactions adhere to Benford's Law (fraud/manipulation audit)."""
        if column not in self.df.columns:
            return self

        # Extract leading first digits (1 to 9)
        positive_vals = self.df[column].dropna()
        positive_vals = positive_vals[positive_vals > 0].astype(str)
        leading_digits = [int(str(v).lstrip("0.")[0]) for v in positive_vals if str(v).lstrip("0.")]
        leading_digits = [d for d in leading_digits if 1 <= d <= 9]

        if len(leading_digits) < 100:
            # Insufficient sample
            self.results.append(
                ExpectationResult(
                    expectation_type="expect_benford_law_conformance",
                    column=column,
                    success=True,
                    observed_value="Sample too small (< 100 rows)",
                    expected_value="Benford Distribution",
                    details={"skipped": True},
                )
            )
            return self

        observed_counts = np.bincount(leading_digits, minlength=10)[1:10]
        n_obs = len(leading_digits)

        # Theoretical Benford probabilities: P(d) = log10(1 + 1/d)
        digits = np.arange(1, 10)
        expected_probs = np.log10(1.0 + 1.0 / digits)
        expected_counts = expected_probs * n_obs

        chi2_stat, p_val = stats.chisquare(observed_counts, f_exp=expected_counts)
        # H0: Follows Benford's Law. If p < threshold, data violates Benford's law (possible fraud/synthetic pattern)
        success = p_val >= p_threshold

        self.results.append(
            ExpectationResult(
                expectation_type="expect_benford_law_conformance",
                column=column,
                success=success,
                observed_value=f"Chi2={chi2_stat:.2f} (p={p_val:.4f})",
                expected_value=f"p >= {p_threshold:.2f} (Benford Fit)",
                details={"chi2": round(float(chi2_stat), 2), "p_value": round(float(p_val), 5)},
            )
        )
        return self

    def run(self, output_dir: Path | None = None) -> QualitySuiteReport:
        """Compiles results, calculates pass rates, and serializes report."""
        total_exp = len(self.results)
        passed = sum(1 for r in self.results if r.success)
        failed = total_exp - passed
        rate = (passed / max(total_exp, 1)) * 100.0
        suite_passed = failed == 0

        report = QualitySuiteReport(
            dataset_name=self.dataset_name,
            total_records=self.n_rows,
            total_expectations=total_exp,
            passed_expectations=passed,
            failed_expectations=failed,
            success_rate=round(rate, 1),
            suite_passed=suite_passed,
            results=self.results,
        )

        out_dir = output_dir or REPORTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"quality_report_{self.dataset_name.lower().replace(' ', '_')}.json"

        def default_serializer(obj: Any) -> Any:
            if isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            if isinstance(obj, (np.integer, int)):
                return int(obj)
            if isinstance(obj, (np.floating, float)):
                return float(obj)
            if isinstance(obj, (np.ndarray, list, set)):
                return list(obj)
            return str(obj)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset_name": report.dataset_name,
                    "total_records": report.total_records,
                    "total_expectations": report.total_expectations,
                    "passed_expectations": report.passed_expectations,
                    "failed_expectations": report.failed_expectations,
                    "success_rate": report.success_rate,
                    "suite_passed": report.suite_passed,
                    "results": [asdict(r) for r in report.results],
                },
                f,
                indent=2,
                ensure_ascii=False,
                default=default_serializer,
            )

        return report
