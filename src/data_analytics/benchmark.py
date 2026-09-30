# =============================================================================
# 파일명: benchmark.py
# 경로: src/data_analytics/benchmark.py
# 목적: 고성능 OLAP 엔진(DuckDB, Polars, Pandas) 연산 성능을 벤치마킹함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""고성능 OLAP 엔진 성능 비교 도구

DuckDB(C++ 벡터화), Polars(Rust 멀티스레드), Pandas 2.x(PyArrow 기반), 순수 NumPy의 벡터화 열 지향 질의 성능과 실행 시간을 비교함
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
import polars as pl

logger = logging.getLogger("data_analytics.benchmark")


@dataclass
class EngineBenchmarkResult:
    """단일 OLAP 연산 엔진의 수행 시간 및 처리량 측정 결과를 저장함"""
    engine_name: str
    operation: str
    dataset_rows: int
    duration_ms: float
    throughput_rows_sec: float
    speedup_vs_baseline: float


class OLAPBenchmarkSuite:
    """DuckDB, Polars, Pandas 간 대용량 데이터 집계 및 필터링 연산 성능을 비교 벤치마킹함"""

    @classmethod
    def generate_benchmark_data(cls, n_rows: int = 200000, random_state: int = 42) -> pd.DataFrame:
        """카디널리티가 높은 전자상거래 거래 데이터를 생성함"""
        np.random.seed(random_state)
        n_users = max(100, n_rows // 50)
        n_categories = 25

        user_ids = [f"USR_{np.random.randint(1, n_users):06d}" for _ in range(n_rows)]
        categories = [f"CAT_{np.random.randint(1, n_categories):03d}" for _ in range(n_rows)]
        amounts = np.random.exponential(45000, n_rows) + 5000
        quantities = np.random.randint(1, 10, n_rows)

        base_date = pd.Timestamp("2025-01-01")
        seconds_offsets = np.random.randint(0, 365 * 24 * 3600, n_rows)
        timestamps = base_date + pd.to_timedelta(seconds_offsets, unit="s")

        return pd.DataFrame(
            {
                "user_id": user_ids,
                "category": categories,
                "amount": amounts.round(2),
                "quantity": quantities,
                "timestamp": timestamps,
            }
        )

    @classmethod
    def run_groupby_benchmark(cls, df: pd.DataFrame, n_runs: int = 3) -> list[EngineBenchmarkResult]:
        """각 엔진의 다중 키 집계(SUM, AVG, COUNT, STD) 성능을 비교함"""
        n_rows = len(df)
        results: list[EngineBenchmarkResult] = []

        # Pandas 기준 성능
        durations = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = df.groupby(["user_id", "category"]).agg(
                total_spend=("amount", "sum"),
                avg_spend=("amount", "mean"),
                order_count=("amount", "count"),
            )
            durations.append((time.perf_counter() - t0) * 1000)
        pandas_ms = float(np.median(durations))
        results.append(
            EngineBenchmarkResult(
                engine_name="Pandas",
                operation="Multi-Key GroupBy & Aggregations",
                dataset_rows=n_rows,
                duration_ms=round(pandas_ms, 2),
                throughput_rows_sec=round(n_rows / (pandas_ms / 1000.0), 0),
                speedup_vs_baseline=1.0,
            )
        )

        # Polars (Rust 멀티스레드 엔진)
        pl_df = pl.from_pandas(df)
        durations = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = pl_df.group_by(["user_id", "category"]).agg(
                [
                    pl.col("amount").sum().alias("total_spend"),
                    pl.col("amount").mean().alias("avg_spend"),
                    pl.col("amount").count().alias("order_count"),
                ]
            )
            durations.append((time.perf_counter() - t0) * 1000)
        polars_ms = float(np.median(durations))
        results.append(
            EngineBenchmarkResult(
                engine_name="Polars (Rust)",
                operation="Multi-Key GroupBy & Aggregations",
                dataset_rows=n_rows,
                duration_ms=round(polars_ms, 2),
                throughput_rows_sec=round(n_rows / (polars_ms / 1000.0), 0),
                speedup_vs_baseline=round(pandas_ms / max(polars_ms, 1e-6), 2),
            )
        )

        # DuckDB (C++ 벡터화 OLAP)
        con = duckdb.connect(":memory:")
        con.register("df_table", df)
        durations = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = con.execute("""
                SELECT
                    user_id,
                    category,
                    SUM(amount) AS total_spend,
                    AVG(amount) AS avg_spend,
                    COUNT(*) AS order_count
                FROM df_table
                GROUP BY user_id, category
            """).fetchall()
            durations.append((time.perf_counter() - t0) * 1000)
        duckdb_ms = float(np.median(durations))
        results.append(
            EngineBenchmarkResult(
                engine_name="DuckDB (Vectorized)",
                operation="Multi-Key GroupBy & Aggregations",
                dataset_rows=n_rows,
                duration_ms=round(duckdb_ms, 2),
                throughput_rows_sec=round(n_rows / (duckdb_ms / 1000.0), 0),
                speedup_vs_baseline=round(pandas_ms / max(duckdb_ms, 1e-6), 2),
            )
        )

        return results

    @classmethod
    def run_filter_scan_benchmark(cls, df: pd.DataFrame, n_runs: int = 3) -> list[EngineBenchmarkResult]:
        """복합 조건 필터링과 선택 열 투영 성능을 비교함"""
        n_rows = len(df)
        results: list[EngineBenchmarkResult] = []

        # Pandas 실행
        durations = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = df.loc[(df["amount"] > 30000.0) & (df["quantity"] >= 3), ["user_id", "amount", "quantity"]]
            durations.append((time.perf_counter() - t0) * 1000)
        pandas_ms = float(np.median(durations))
        results.append(
            EngineBenchmarkResult(
                engine_name="Pandas",
                operation="Multi-Predicate Filter & Scan",
                dataset_rows=n_rows,
                duration_ms=round(pandas_ms, 2),
                throughput_rows_sec=round(n_rows / (pandas_ms / 1000.0), 0),
                speedup_vs_baseline=1.0,
            )
        )

        # Polars 실행
        pl_df = pl.from_pandas(df)
        durations = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = pl_df.filter((pl.col("amount") > 30000.0) & (pl.col("quantity") >= 3)).select(
                ["user_id", "amount", "quantity"]
            )
            durations.append((time.perf_counter() - t0) * 1000)
        polars_ms = float(np.median(durations))
        results.append(
            EngineBenchmarkResult(
                engine_name="Polars (Rust)",
                operation="Multi-Predicate Filter & Scan",
                dataset_rows=n_rows,
                duration_ms=round(polars_ms, 2),
                throughput_rows_sec=round(n_rows / (polars_ms / 1000.0), 0),
                speedup_vs_baseline=round(pandas_ms / max(polars_ms, 1e-6), 2),
            )
        )

        # DuckDB 실행
        con = duckdb.connect(":memory:")
        con.register("df_table", df)
        durations = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = con.execute("""
                SELECT user_id, amount, quantity
                FROM df_table
                WHERE amount > 30000.0 AND quantity >= 3
            """).fetchall()
            durations.append((time.perf_counter() - t0) * 1000)
        duckdb_ms = float(np.median(durations))
        results.append(
            EngineBenchmarkResult(
                engine_name="DuckDB (Vectorized)",
                operation="Multi-Predicate Filter & Scan",
                dataset_rows=n_rows,
                duration_ms=round(duckdb_ms, 2),
                throughput_rows_sec=round(n_rows / (duckdb_ms / 1000.0), 0),
                speedup_vs_baseline=round(pandas_ms / max(duckdb_ms, 1e-6), 2),
            )
        )

        return results
