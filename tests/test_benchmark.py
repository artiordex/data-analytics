"""Unit tests for OLAP Benchmark Suite."""

from __future__ import annotations

from data_analytics.benchmark import OLAPBenchmarkSuite


def test_benchmark_data_generation() -> None:
    df = OLAPBenchmarkSuite.generate_benchmark_data(n_rows=1000, random_state=42)
    assert len(df) == 1000
    assert set(df.columns) == {"user_id", "category", "amount", "quantity", "timestamp"}


def test_run_groupby_benchmark() -> None:
    df = OLAPBenchmarkSuite.generate_benchmark_data(n_rows=2000, random_state=42)
    results = OLAPBenchmarkSuite.run_groupby_benchmark(df, n_runs=1)

    assert len(results) == 3
    engine_names = [r.engine_name for r in results]
    assert "Pandas" in engine_names
    assert "Polars (Rust)" in engine_names
    assert "DuckDB (Vectorized)" in engine_names

    for r in results:
        assert r.duration_ms > 0
        assert r.throughput_rows_sec > 0


def test_run_filter_scan_benchmark() -> None:
    df = OLAPBenchmarkSuite.generate_benchmark_data(n_rows=2000, random_state=42)
    results = OLAPBenchmarkSuite.run_filter_scan_benchmark(df, n_runs=1)

    assert len(results) == 3
    for r in results:
        assert r.duration_ms > 0
