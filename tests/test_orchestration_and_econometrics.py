"""Unit tests for Orchestration Pipeline, Sequential Testing, Time-Series Econometrics, and Exporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_analytics.exporter import DataExporter
from data_analytics.pipeline import BatchAnalyticsPipeline
from data_analytics.sequential_test import SequentialTestingEngine
from data_analytics.ts_econometrics import TimeSeriesEconometricsEngine


def test_sequential_mixture_sprt() -> None:
    np.random.seed(42)
    n = 200

    # 1. Null scenario (no treatment effect)
    c_null = np.random.normal(100.0, 10.0, n)
    t_null = np.random.normal(100.0, 10.0, n)
    res_null = SequentialTestingEngine.mixture_sprt(c_null, t_null, alpha=0.05)
    assert res_null.observed_steps == n
    assert res_null.reject_null is False
    assert res_null.always_valid_p_value > 0.05

    # 2. Strong effect scenario (significant lift)
    c_alt = np.random.normal(100.0, 5.0, n)
    t_alt = np.random.normal(115.0, 5.0, n)
    res_alt = SequentialTestingEngine.mixture_sprt(c_alt, t_alt, alpha=0.05)
    assert res_alt.observed_steps == n
    assert res_alt.reject_null is True
    assert res_alt.treatment_lift > 10.0
    assert "조기 종료 가능" in res_alt.decision


def test_thompson_sampling_bandit() -> None:
    arm_probs = {
        "variant_suboptimal": 0.04,
        "variant_average": 0.08,
        "variant_champion": 0.28,
    }
    sim = SequentialTestingEngine.simulate_thompson_sampling(arm_probs, n_rounds=2000, random_state=42)

    assert sim.total_rounds == 2000
    assert sim.winning_arm == "variant_champion"
    # Thompson Sampling should allocate majority of rounds to highest converting arm
    assert sim.arm_allocations["variant_champion"] > sim.arm_allocations["variant_suboptimal"]
    assert sim.arm_allocations["variant_champion"] > sim.arm_allocations["variant_average"]
    assert sim.overall_conversion_rate > 0.15
    assert sim.cumulative_regret >= 0.0


def test_stationarity_adf_and_kpss() -> None:
    np.random.seed(42)
    # White noise (stationary)
    stationary_data = pd.Series(np.random.normal(0, 1, 200), name="noise")
    res = TimeSeriesEconometricsEngine.test_stationarity(stationary_data, "noise")
    assert res.is_stationary_adf is True
    assert res.adf_p_value < 0.05

    # Random walk (non-stationary)
    rw_data = pd.Series(np.cumsum(np.random.normal(0, 1, 200)), name="random_walk")
    rw_res = TimeSeriesEconometricsEngine.test_stationarity(rw_data, "random_walk")
    assert rw_res.is_stationary_adf is False


def test_granger_causality() -> None:
    np.random.seed(42)
    n = 150
    # X causes Y with 1 lag
    x = pd.Series(np.random.normal(0, 1, n))
    y_vals = np.zeros(n)
    for t in range(1, n):
        y_vals[t] = 0.7 * x.iloc[t - 1] + 0.2 * np.random.normal(0, 1)
    y = pd.Series(y_vals)

    causality = TimeSeriesEconometricsEngine.test_granger_causality(
        cause_series=x,
        effect_series=y,
        cause_name="x",
        effect_name="y",
        max_lags=3,
    )
    assert causality.is_causal is True
    assert causality.optimal_lag == 1
    assert "그랜저 인과관계" in causality.summary_text


def test_auto_arima_forecast() -> None:
    np.random.seed(42)
    # AR(1) process
    n = 100
    series_vals = [10.0]
    for _ in range(1, n):
        series_vals.append(0.6 * series_vals[-1] + np.random.normal(0, 1))
    s = pd.Series(series_vals)

    res = TimeSeriesEconometricsEngine.fit_auto_arima(
        s, forecast_steps=5, p_range=(0, 2), d_range=(0, 1), q_range=(0, 2)
    )
    assert len(res.forecast_points) == 5
    assert len(res.forecast_ci_lower) == 5
    assert len(res.forecast_ci_upper) == 5
    for low, fcast, high in zip(res.forecast_ci_lower, res.forecast_points, res.forecast_ci_upper):
        assert low <= fcast <= high


def test_data_exporter(tmp_path: Path) -> None:
    test_df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alpha", "Beta", "Gamma"],
            "metric": [10.5, 20.2, 30.1],
        }
    )

    # Test export all formats
    export_dict = DataExporter.export_all_formats(test_df, "test_dataset", output_dir=tmp_path)
    assert "parquet" in export_dict and export_dict["parquet"].exists()
    assert "arrow_ipc" in export_dict and export_dict["arrow_ipc"].exists()
    assert "jsonl" in export_dict and export_dict["jsonl"].exists()
    assert "csv_gz" in export_dict and export_dict["csv_gz"].exists()

    # Verify Parquet re-read
    loaded_pq = pd.read_parquet(export_dict["parquet"])
    assert len(loaded_pq) == 3
    assert list(loaded_pq["name"]) == ["Alpha", "Beta", "Gamma"]

    # Test DuckDB file export
    db_path = tmp_path / "analytics.duckdb"
    res_db = DataExporter.export_to_duckdb_file({"test_tbl": test_df}, db_path=db_path)
    assert res_db.exists()


def test_batch_analytics_pipeline(tmp_path: Path) -> None:
    pipeline = BatchAnalyticsPipeline(output_dir=tmp_path)
    report = pipeline.run()

    assert report.success is True
    assert len(report.steps) == 6
    assert (tmp_path / "pipeline_manifest.json").exists()

    with open(tmp_path / "pipeline_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["success"] is True
    assert "summary" in manifest
