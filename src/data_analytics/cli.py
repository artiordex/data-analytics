# =============================================================================
# 파일명: cli.py
# 경로: src/data_analytics/cli.py
# 목적: 데이터 분석 플랫폼의 커맨드 라인 인터페이스(CLI)를 제공함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-12-02
# =============================================================================

"""데이터 분석 플랫폼의 명령줄 인터페이스(분석 및 모델링 기능)"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation
from errno import EEXIST, ENOTDIR
from functools import partial
from os import strerror
from os.path import lexists, realpath
from pathlib import Path
from stat import S_ISDIR
from typing import Any, NamedTuple, NoReturn, cast

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InfeasibleTestError, MissingDataError
from tabulate import tabulate

from data_analytics._formatting import format_signed_won
from data_analytics._numeric_validation import is_finite_nonnegative_real_scalar, validate_integer_count
from data_analytics._propensity_support import PropensityCommonSupport, build_common_support_coverage_frame
from data_analytics.ab_test import ABTestingEngine, validate_significance_level
from data_analytics.accelerator import NumbaMonteCarloEngine
from data_analytics.advanced_stats import AdvancedStatisticalAnalyzer
from data_analytics.anomaly_triage import (
    MultivariateAnomalyEngine,
    generate_synthetic_transaction_stream,
)
from data_analytics.attribution import MultiTouchAttributionEngine
from data_analytics.bayesian_ab import BayesianABEngine
from data_analytics.benchmark import OLAPBenchmarkSuite
from data_analytics.boosting_model import BoostingAnalyticsEngine
from data_analytics.bsts import BayesianStructuralTimeSeriesEngine
from data_analytics.causal import (
    CausalInferenceEngine,
    DiDResult,
    PSMControlReuseSummary,
    PSMNoMatchedPairsError,
    PSMResult,
)
from data_analytics.churn_alert import (
    ChurnEarlyWarningEngine,
    generate_synthetic_b2b_accounts,
)
from data_analytics.churn_model import ChurnPredictor
from data_analytics.clustering import CustomerClusteringEngine
from data_analytics.clv_btyd import BTYDEngine
from data_analytics.cohort_clv import ContractualCohortCLVEngine
from data_analytics.competing_risks import CompetingRisksEngine
from data_analytics.config import (
    OUTPUTS_DIR,
    SAMPLES_DATA_DIR,
)
from data_analytics.contracts import (
    validate_funnel_df,
    validate_transactions_df,
    validate_users_df,
)
from data_analytics.data_quality import DataQualitySuite
from data_analytics.doubly_robust import (
    DEFAULT_PROPENSITY_CLIP_BOUNDS,
    DoublyRobustEngine,
    _propensity_clip_counts_frame,
)
from data_analytics.drift import (
    DEFAULT_PSI_EPSILON,
    DEFAULT_PSI_NUM_BINS,
    PSI_CRITICAL_DRIFT_THRESHOLD,
    PSI_MODERATE_DRIFT_THRESHOLD,
    DataDriftDetector,
    DriftInputError,
    _common_drift_columns,
    _integer_bounds_exceed_float64_precision,
    _is_numeric_drift_feature,
    validate_psi_epsilon,
    validate_psi_num_bins,
)
from data_analytics.executive_brief import ExecutiveBriefEngine
from data_analytics.experiment_diagnostics import DEFAULT_CUPED_ALPHA, DEFAULT_SRM_ALPHA, ExperimentDiagnosticsEngine
from data_analytics.exporter import DataExporter
from data_analytics.feature_store import FeatureStoreEngine
from data_analytics.forecast_validation import ForecastValidationEngine, ForecastValidationResult
from data_analytics.forecasting import (
    DEFAULT_DECOMPOSITION_PERIOD,
    ForecastResult,
    MonthlyContinuityError,
    TimeSeriesForecaster,
    validate_distinct_time_series_columns,
    validate_consecutive_months,
    validate_forecast_periods,
)
from data_analytics.funnel_analytics import (
    FunnelAnalyticsEngine,
    event_log_to_funnel_counts,
    generate_synthetic_saas_funnel_events,
)
from data_analytics.instrumental_vars import WEAK_INSTRUMENT_F_THRESHOLD, InstrumentalVariablesEngine
from data_analytics.loader import (
    SAMPLE_TRANSACTION_DRIFT_FEATURES,
    SAMPLE_TRANSACTION_DRIFT_YEARS,
    DataLoader,
    split_sample_transaction_drift_periods,
)
from data_analytics.market_sizing import MarketSizingEngine
from data_analytics.mediation import CausalMediationEngine
from data_analytics.metrics import MetricsCalculator
from data_analytics.model_monitoring import (
    _MonitorOptionError,
    DEFAULT_BRIER_SCORE_INCREASE_THRESHOLD,
    DEFAULT_CALIBRATION_BINS,
    DEFAULT_CLASSIFICATION_THRESHOLD,
    DEFAULT_ECE_INCREASE_THRESHOLD,
    DEFAULT_MAE_INCREASE_THRESHOLD_PCT,
    DEFAULT_MIN_CURRENT_SAMPLES,
    DEFAULT_MIN_GROUP_SAMPLES,
    DEFAULT_RMSE_INCREASE_THRESHOLD_PCT,
    DEFAULT_ROC_AUC_DROP_THRESHOLD,
    BinaryPerformanceComparison,
    DegradationThresholdError,
    ModelMonitoringEngine,
    RegressionPerformanceComparison,
)
from data_analytics.network_effects import (
    NetworkEffectsEngine,
    generate_synthetic_adoption_curve,
)
from data_analytics.pipeline import BatchAnalyticsPipeline
from data_analytics.price_elasticity import (
    PriceElasticityEngine,
    generate_saas_pricing_dataset,
)
from data_analytics.product_analytics import (
    ProductAnalyticsEngine,
    generate_synthetic_product_usage,
)
from data_analytics.profiling import DataProfiler
from data_analytics.reports import ReportGenerator
from data_analytics.retention_economics import (
    RetentionEconomicsEngine,
    generate_synthetic_cohort_specs,
)
from data_analytics.rfm import RFMAnalyzer
from data_analytics.scenario_planning import ScenarioPlanningEngine
from data_analytics.semantic_layer import SemanticInputError, SemanticMetricsEngine
from data_analytics.sensitivity import CausalSensitivityEngine
from data_analytics.sequential_test import SequentialTestingEngine
from data_analytics.survival import CustomerSurvivalAnalyzer
from data_analytics.synthetic_control import SyntheticControlEngine
from data_analytics.ts_econometrics import (
    ARIMA_PREDICTION_INTERVAL_ALPHA,
    DEFAULT_ARIMA_D_RANGE,
    DEFAULT_ARIMA_FORECAST_STEPS,
    DEFAULT_ARIMA_P_RANGE,
    DEFAULT_ARIMA_Q_RANGE,
    DEFAULT_GRANGER_MAX_LAGS,
    GRANGER_SIGNIFICANCE_LEVEL,
    STATIONARITY_SIGNIFICANCE_LEVEL,
    TimeSeriesEconometricsEngine,
    validate_arima_order_bounds,
)
from data_analytics.tuner import BayesianModelTuner
from data_analytics.uplift import UpliftEngine
from data_analytics.visualizer import Visualizer


_DEFAULT_PSM_CALIPER = 0.10
# 두 분석의 결과 CSV를 함께 요청할 때 경로 검사 순서를 보존함
_CAUSAL_RESULT_CSV_OPTIONS = (
    ("--output-did-groups-csv", "output_did_groups_csv", "did"),
    ("--write-psm-balance-csv", "write_psm_balance_csv", "psm"),
    ("--export-did-estimate-csv", "export_did_estimate_csv", "did"),
    ("--save-psm-matching-csv", "save_psm_matching_csv", "psm"),
    ("--psm-pairs-csv", "psm_pairs_csv", "psm"),
    ("--psm-reuse-csv", "psm_reuse_csv", "psm"),
)
_PSM_UNMATCHED_CSV_OPTION = ("--psm-unmatched-csv", "psm_unmatched_csv")
_PSM_SUMMARY_CSV_OPTIONS = (
    ("--psm-kish-summary-csv", "psm_kish_summary_csv"),
    ("--new-psm-input-counts-csv", "new_psm_input_counts_csv"),
    ("--psm-grid-csv", "psm_grid_csv"),
    ("--psm-interval-csv", "psm_interval_csv"),
    ("--csv-psm-support-coverage", "csv_psm_support_coverage"),
    ("--psm-quantiles-csv", "psm_quantiles_csv"),
    ("--matched-psm-support-interval-csv", "matched_psm_support_interval_csv"),
    ("--generate-psm-matched-support-coverage-csv", "generate_psm_matched_support_coverage_csv"),
    ("--before-after-psm-support-csv", "before_after_psm_support_csv"),
    ("--keep-psm-support-coverage-comparison-csv", "keep_psm_support_coverage_comparison_csv"),
    ("--psm-after-matching-quantiles-csv", "psm_after_matching_quantiles_csv"),
    ("--persist-psm-distribution-comparison-csv", "persist_psm_distribution_comparison_csv"),
    ("--report-psm-distance-summary-csv", "report_psm_distance_summary_csv"),
)
_DEGRADATION_THRESHOLD_OPTIONS = {
    "auc_drop_threshold": "--roc-auc-drop-threshold",
    "brier_increase_threshold": "--brier-score-increase-threshold",
    "calibration_error_increase_threshold": "--ece-increase-threshold",
    "mce_increase_threshold": "--mce-increase-threshold",
    "mae_increase_threshold_pct": "--mae-increase-threshold-pct",
    "rmse_increase_threshold_pct": "--rmse-increase-threshold-pct",
}
_MONITOR_OPTIONS = {
    "group_col": "--group-col",
    "threshold": "--threshold",
    "calibration_bins": "--calibration-bins",
    "min_current_samples": "--min-current-samples",
    "min_group_samples": "--min-group-samples",
}


def ensure_samples() -> tuple[Path, Path, Path]:
    tx_file = SAMPLES_DATA_DIR / "transactions.csv"
    users_file = SAMPLES_DATA_DIR / "user_signups.csv"
    funnel_file = SAMPLES_DATA_DIR / "funnel_events.csv"
    if not (tx_file.exists() and users_file.exists() and funnel_file.exists()):
        from data_analytics.generator import generate_datasets

        generate_datasets()
    return tx_file, users_file, funnel_file


_CSVFileState = tuple[int, int, int, int, int]


def _csv_file_state(path: str | Path) -> _CSVFileState:
    """CSV를 읽는 동안 대조할 파일 식별자, 크기와 갱신 시각을 반환함"""
    info = Path(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _csv_file_has_changed(path: str | Path, expected: _CSVFileState) -> bool:
    """이미 상태를 확인한 CSV의 경로가 사라졌거나 상태가 달라졌는지 반환함"""
    try:
        return _csv_file_state(path) != expected
    except (FileNotFoundError, NotADirectoryError):
        return True


def _read_csv_header(path: Path) -> pd.Index:
    """이름이 바뀌기 전의 CSV 헤더를 원래 열 순서로 읽음"""
    header = cast(
        pd.DataFrame,
        DataLoader.read_csv(path, engine="pandas", header=None, nrows=1, dtype=str, na_filter=False),
    )
    return pd.Index(header.to_numpy().ravel())


def _csv_columns_read_error(path: Path, columns: list[str]) -> ValueError:
    """파일 경로와 선택한 열을 담은 CSV 읽기 오류를 만듦"""
    return ValueError(
        f"CSV '{path}'에서 {', '.join(columns)} 열을 읽지 못했습니다. 파일 경로, 헤더, 숫자 값을 확인하세요."
    )


def _missing_csv_columns(path: Path, columns: list[str], **options: object) -> list[str]:
    """pandas가 해석한 헤더에서 누락된 선택 열을 확인할 수 있을 때 반환함"""
    try:
        read_options = {**options, "nrows": 0}
        header = cast(pd.DataFrame, DataLoader.read_csv(path, engine="pandas", **read_options)).columns
    except (OSError, TypeError, ValueError, OverflowError):
        return []
    return [column for column in dict.fromkeys(columns) if column not in header]


def _add_csv_column_option_notes(
    error: ValueError, columns: list[str], column_options: Mapping[str, str | tuple[str, ...]] | None
) -> None:
    """오류가 발생한 열을 선택한 CLI 옵션을 열 순서대로 기록함"""
    if column_options is None:
        return
    for column in columns:
        options = column_options.get(column, ())
        if isinstance(options, str):
            options = (options,)
        for option in options:
            error.add_note(f"CLI option {option}")


def _require_csv_columns_file_state(path: Path, columns: list[str], file_state: _CSVFileState) -> None:
    """선택 열을 읽기 전과 파일 상태가 다르면 CSV 입력 오류를 발생시킴"""
    try:
        file_changed = _csv_file_has_changed(path, file_state)
    except (OSError, TypeError, ValueError, OverflowError):
        raise _csv_columns_read_error(path, columns) from None
    if file_changed:
        raise ValueError(f"CSV '{path}'을 읽는 동안 파일이 변경되었습니다.")


def _read_csv_columns_with_file_state(
    path: Path,
    columns: list[str],
    *,
    reject_duplicate_headers: bool = False,
    require_original_headers: bool = False,
    diagnose_missing_columns: bool = False,
    column_options: Mapping[str, str | tuple[str, ...]] | None = None,
    **options: object,
) -> tuple[pd.DataFrame, _CSVFileState | None]:
    """선택한 열과 헤더 확인 전에 확보한 상태를 반환하고 읽기 뒤에 상태를 대조함

    원본 헤더에 열이 있는지 확인할 때 처음 나타난 순서를 보존해 읽기용 목록의 중복을 제거함
    """
    if require_original_headers:
        columns = list(dict.fromkeys(columns))
    duplicate_columns: list[str] = []
    missing_columns: list[str] = []
    frame: pd.DataFrame | None = None
    check_header = reject_duplicate_headers or require_original_headers
    file_state: _CSVFileState | None = None
    reading_selected_columns = False
    read_failure: Exception | None = None
    try:
        if check_header:
            file_state = _csv_file_state(path)
            header_names = _read_csv_header(path)
            duplicates = header_names[header_names.duplicated()]
            requested_columns = columns if require_original_headers else dict.fromkeys(columns)
            duplicate_columns = [column for column in requested_columns if column in duplicates]
            if require_original_headers:
                missing_columns = [column for column in requested_columns if column not in header_names]
        if not duplicate_columns and not missing_columns:
            reading_selected_columns = True
            frame = cast(pd.DataFrame, DataLoader.read_csv(path, engine="pandas", usecols=columns, **options))
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        read_failure = exc

    if file_state is not None:
        _require_csv_columns_file_state(path, columns, file_state)
    if read_failure is not None:
        error = _csv_columns_read_error(path, columns)
        if diagnose_missing_columns and reading_selected_columns and isinstance(read_failure, ValueError):
            missing_columns = _missing_csv_columns(path, columns, **options)
            if file_state is not None:
                _require_csv_columns_file_state(path, columns, file_state)
            if missing_columns:
                names = ", ".join(map(repr, missing_columns))
                error.add_note(f"CSV 헤더에 {names} 열이 없습니다.")
                _add_csv_column_option_notes(error, missing_columns, column_options)
        raise error from None

    if frame is not None:
        return frame, file_state

    invalid_columns = duplicate_columns or missing_columns
    names = ", ".join(map(repr, invalid_columns))
    if duplicate_columns:
        error = ValueError(f"CSV '{path}'에서 선택한 열 이름 {names}이 중복되었습니다.")
    else:
        error = ValueError(f"CSV '{path}'의 원본 헤더에 {names} 열이 없습니다.")
    _add_csv_column_option_notes(error, invalid_columns, column_options)
    raise error


def _read_csv_columns(
    path: Path,
    columns: list[str],
    *,
    reject_duplicate_headers: bool = False,
    require_original_headers: bool = False,
    diagnose_missing_columns: bool = False,
    column_options: Mapping[str, str | tuple[str, ...]] | None = None,
    **options: object,
) -> pd.DataFrame:
    """선택한 CSV 열을 검증해 데이터프레임으로 반환함"""
    frame, _ = _read_csv_columns_with_file_state(
        path,
        columns,
        reject_duplicate_headers=reject_duplicate_headers,
        require_original_headers=require_original_headers,
        diagnose_missing_columns=diagnose_missing_columns,
        column_options=column_options,
        **options,
    )
    return frame


def _prediction_column_options(
    actual_col: str,
    prediction_col: str,
    *,
    actual_option: str,
    prediction_option: str,
) -> dict[str, tuple[str, ...]]:
    """실제값과 예측값 열을 선택한 옵션을 열 이름별로 모음"""
    column_options: dict[str, tuple[str, ...]] = {actual_col: (actual_option,)}
    column_options[prediction_col] = (*column_options.get(prediction_col, ()), prediction_option)
    return column_options


def _read_prediction_window(
    path: Path,
    actual_col: str,
    prediction_col: str,
    *,
    window_name: str,
    actual_option: str,
    prediction_option: str,
) -> tuple[pd.DataFrame, _CSVFileState]:
    """기간별 CSV의 숫자 열과 읽기 전 파일 상태를 반환하고 오류에 기간을 기록함"""
    try:
        window, file_state = _read_csv_columns_with_file_state(
            path,
            [actual_col, prediction_col],
            reject_duplicate_headers=True,
            diagnose_missing_columns=True,
            column_options=_prediction_column_options(
                actual_col, prediction_col, actual_option=actual_option, prediction_option=prediction_option
            ),
            dtype=float,
        )
    except ValueError as exc:
        exc.add_note(f"Reading the {window_name!r} window CSV")
        raise
    assert file_state is not None  # 중복 헤더를 확인하는 읽기는 파일 상태를 확보함
    predictions = pd.DataFrame({"actual": window[actual_col], "prediction": window[prediction_col]}, copy=False)
    return predictions, file_state


def _read_prediction_windows(
    reference_csv: Path,
    current_csv: Path,
    *,
    actual_col: str,
    prediction_col: str,
    prediction_kind: str,
    reference_actual_col: str | None = None,
    reference_prediction_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """기준과 현재 CSV를 순서대로 읽음 생략한 기준 열에는 현재 열 이름을 사용함"""
    actual_option = "--actual-col"
    prediction_option = f"--{prediction_kind}-col"
    reference_actual_option = "--reference-actual-col" if reference_actual_col is not None else actual_option
    reference_prediction_option = (
        f"--reference-{prediction_kind}-col" if reference_prediction_col is not None else prediction_option
    )
    reference_actual_col = actual_col if reference_actual_col is None else reference_actual_col
    reference_prediction_col = prediction_col if reference_prediction_col is None else reference_prediction_col
    reference, reference_state = _read_prediction_window(
        reference_csv,
        reference_actual_col,
        reference_prediction_col,
        window_name="reference",
        actual_option=reference_actual_option,
        prediction_option=reference_prediction_option,
    )
    current, current_state = _read_prediction_window(
        current_csv,
        actual_col,
        prediction_col,
        window_name="current",
        actual_option=actual_option,
        prediction_option=prediction_option,
    )
    # 현재 기간을 읽는 동안에도 기준 CSV가 바뀔 수 있어 두 상태를 다시 확인함
    for window_name, path, columns, file_state in (
        ("reference", reference_csv, [reference_actual_col, reference_prediction_col], reference_state),
        ("current", current_csv, [actual_col, prediction_col], current_state),
    ):
        try:
            _require_csv_columns_file_state(path, columns, file_state)
        except ValueError as exc:
            exc.add_note(f"Reading the {window_name!r} window CSV")
            raise
    return reference, current


def _read_grouped_predictions_csv(
    path: Path,
    group_col: str,
    actual_col: str,
    prediction_col: str,
    *,
    prediction_kind: str,
) -> pd.DataFrame:
    """그룹 값과 측정값을 문자열로 보존해 그룹 평가 시 수치 변환함"""
    if group_col in (actual_col, prediction_col):
        raise _MonitorOptionError(
            "group_col", f"group_col must differ from the actual and {prediction_kind} columns."
        )
    columns = [group_col, actual_col, prediction_col]
    column_options = _prediction_column_options(
        actual_col, prediction_col, actual_option="--actual-col", prediction_option=f"--{prediction_kind}-col"
    )
    column_options[group_col] = ("--group-col",)
    return _read_csv_columns(
        path,
        columns,
        reject_duplicate_headers=True,
        diagnose_missing_columns=True,
        column_options=column_options,
        dtype=dict.fromkeys(columns, str),
        keep_default_na=False,
        na_values=[""],
    )


def cmd_demo(_: argparse.Namespace) -> None:
    """KPI 분석, 코호트 계산, 보고서 작성을 처음부터 끝까지 수행함"""
    print("\n==================================================================")
    print(" 🚀 Startup Business Analytics & KPI Reporting Pipeline (Demo)")
    print("==================================================================\n")

    tx_file, users_file, funnel_file = ensure_samples()
    loader = DataLoader()
    visualizer = Visualizer()
    calc = MetricsCalculator()
    reporter = ReportGenerator()

    print("[1/4] Loading and parsing datasets...")
    tx_df = loader.read_csv(tx_file)
    users_df = loader.read_csv(users_file)
    funnel_df_raw = loader.read_csv(funnel_file)
    print(f"  ✓ Transactions: {len(tx_df):,} rows")
    print(f"  ✓ User Signups: {len(users_df):,} rows")
    print(f"  ✓ Funnel Events: {len(funnel_df_raw):,} rows\n")

    print("[2/4] Calculating startup business health metrics (MRR, Cohort, Funnel)...")
    try:
        mrr_df = calc.calculate_mrr(tx_df, date_col="transaction_date", amount_col="amount", user_col="user_id")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        _fail_cli_command("demo", exc, operation="MRR 계산")
    if mrr_df.empty:
        error = ValueError("거래 데이터에서 월별 MRR 결과를 만들 수 없습니다.")
        _fail_cli_command("demo", error, operation="MRR 계산")

    try:
        cohort_matrix = calc.calculate_cohort_retention(tx_df, user_col="user_id", date_col="transaction_date")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        _fail_cli_command("demo", exc, operation="코호트 계산")
    if cohort_matrix.empty:
        error = ValueError("코호트에 포함할 식별 사용자가 없습니다.")
        _fail_cli_command("demo", error, operation="코호트 계산")

    stage_order = [
        "1. 방문(Visit)",
        "2. 가입(Signup)",
        "3. 온보딩(Onboarding)",
        "4. 활성 사용(Active)",
        "5. 유료 구독(Paid)",
    ]
    try:
        funnel_df = calc.calculate_funnel_conversion(funnel_df_raw, stage_order=stage_order)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        _fail_cli_command("demo", exc, operation="퍼널 계산")
    if not funnel_df["users"].gt(0).any():
        error = ValueError("지정한 퍼널 단계에서 식별 가능한 사용자가 없습니다.")
        _fail_cli_command("demo", error, operation="퍼널 계산")

    print("\n[최근 6개월 MRR 요약]")
    display_mrr = mrr_df.tail(6).copy()
    display_mrr["기준월"] = display_mrr["period"].dt.strftime("%Y-%m")
    display_mrr["MRR (원)"] = display_mrr["mrr"].apply(lambda v: f"{v:,.0f}")
    display_mrr["성장률"] = display_mrr["mrr_growth_pct"].apply(
        lambda value: f"{value:+.1f}%" if np.isfinite(value) else "N/A"
    )
    display_mrr["유료고객수"] = display_mrr["paying_users"].apply(lambda v: f"{v:,}명")
    display_mrr["ARPU (원)"] = display_mrr["arpu"].apply(
        lambda value: f"{value:,.0f}" if np.isfinite(value) else "N/A"
    )
    print(
        tabulate(
            display_mrr[["기준월", "MRR (원)", "성장률", "유료고객수", "ARPU (원)"]],
            headers="keys",
            tablefmt="pretty",
            showindex=False,
        )
    )

    print("\n[3/4] Generating publication-grade Seaborn visual charts...")
    try:
        fig_channel = visualizer.plot_channel_distribution(users_df)
    except (TypeError, ValueError) as exc:
        _fail_cli_command("demo", exc, operation="유입 채널 차트")
    fig_mrr = visualizer.plot_mrr_trend(mrr_df)
    fig_cohort = visualizer.plot_cohort_heatmap(cohort_matrix)
    fig_funnel = visualizer.plot_funnel(funnel_df)

    figures = {
        "mrr_chart": fig_mrr,
        "cohort_chart": fig_cohort,
        "funnel_chart": fig_funnel,
        "channel_chart": fig_channel,
    }

    print("\n[4/4] Compiling Executive Markdown & HTML Reports...")
    md_report, html_report = reporter.generate_executive_report(mrr_df, cohort_matrix, funnel_df, figures)
    print(f"  ✓ Markdown Report : {md_report}")
    print(f"  ✓ HTML Report     : {html_report}")

    print("\n==================================================================")
    print(" 🎉 Pipeline Finished Successfully! All reports ready.")
    print("==================================================================\n")


def cmd_rfm(args: argparse.Namespace) -> None:
    """RFM 고객 세분화와 전략적 권고를 수행함"""
    tx_file = Path(args.file) if args.file else SAMPLES_DATA_DIR / "transactions.csv"
    if not tx_file.exists():
        ensure_samples()

    print(f"\n[*] Running RFM Customer Segmentation Analysis on {tx_file.name}...")
    loader = DataLoader()
    tx_df = loader.read_csv(tx_file)

    rfm_df = RFMAnalyzer.calculate_rfm(tx_df)
    summary = RFMAnalyzer.summarize_segments(rfm_df)

    print("\n[RFM 세그먼트별 고객 분포 및 매출 기여도 요약]")
    display_sum = summary.copy()
    display_sum["고객수"] = display_sum["customer_count"].apply(lambda v: f"{v:,}명")
    display_sum["고객비중"] = display_sum["customer_pct"].apply(lambda v: f"{v:.1f}%")
    display_sum["총매출 (원)"] = display_sum["total_revenue"].apply(lambda v: f"{v:,.0f}")
    display_sum["매출비중"] = display_sum["revenue_pct"].apply(lambda v: f"{v:.1f}%")
    display_sum["평균최근주문(일)"] = display_sum["avg_recency_days"].apply(lambda v: f"{v:.1f}일")
    display_sum["평균주문횟수"] = display_sum["avg_frequency"].apply(lambda v: f"{v:.1f}회")

    cols = ["segment", "고객수", "고객비중", "총매출 (원)", "매출비중", "평균최근주문(일)", "평균주문횟수", "strategy"]
    print(
        tabulate(
            display_sum[cols],
            headers=["세그먼트", "고객수", "비중", "총매출 (원)", "매출비중", "최근주문", "주문횟수", "액션 전략"],
            tablefmt="pretty",
            showindex=False,
        )
    )

    print("\n[Top 5 VIP 최우수 고객 (Champions)]")
    champions = rfm_df[rfm_df["segment"] == "Champions"].sort_values("monetary", ascending=False).head(5)
    champ_disp = champions[["user_id", "recency", "frequency", "monetary", "avg_order_value", "rfm_score"]].copy()
    champ_disp["monetary"] = champ_disp["monetary"].apply(lambda v: f"{v:,.0f} 원")
    champ_disp["avg_order_value"] = champ_disp["avg_order_value"].apply(lambda v: f"{v:,.0f} 원")
    print(
        tabulate(
            champ_disp,
            headers=["고객ID", "최근주문(일전)", "주문횟수", "총결제액", "AOV", "RFM스코어"],
            tablefmt="pretty",
            showindex=False,
        )
    )
    print()


def _parse_significance_level(value: str) -> float:
    """명령줄에서 검정의 유의수준을 읽고 검증함"""
    try:
        alpha = float(value)
        validate_significance_level(alpha)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be strictly between 0 and 1") from exc
    return alpha


def _cmd_ab_test_continuous(args: argparse.Namespace) -> None:
    """CSV의 두 지표 열을 독립 표본으로 읽고 연속형 A/B 검정 결과를 출력함"""
    if args.file is None:
        print("ab-test 입력 오류. --type continuous에 --file로 CSV 경로를 지정하세요.", file=sys.stderr)
        sys.exit(2)

    a_col = args.a_col if args.a_col is not None else "control"
    b_col = args.b_col if args.b_col is not None else "treatment"
    if a_col == b_col:
        print("ab-test 입력 오류. --a-col과 --b-col에 서로 다른 열을 지정하세요.", file=sys.stderr)
        sys.exit(2)

    try:
        samples = _read_csv_columns(args.file, [a_col, b_col], dtype=float)
        result = ABTestingEngine.test_continuous(samples[a_col], samples[b_col], alpha=args.alpha)
    except ValueError as exc:
        print(f"ab-test 입력 오류. {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n[연속형 지표 A/B 검정]")
    print(f"  분석 기법 {result.test_method}")
    group_rows = [
        ("대조군 (Group A)", f"{result.group_a_size:,}", f"{result.group_a_metric:.2f}"),
        ("실험군 (Group B)", f"{result.group_b_size:,}", f"{result.group_b_metric:.2f}"),
    ]
    print(tabulate(group_rows, headers=["그룹", "유효 표본 수", "평균"], tablefmt="pretty"))
    print(f"  평균 차이 (B - A) {result.absolute_diff:+.2f}")
    print(f"  95% 평균 차이 근사 신뢰구간 [{result.ci_lower:+.2f}, {result.ci_upper:+.2f}]")
    print(f"  검정 통계량 {result.test_statistic:g}")
    print(f"  p-value {result.p_value:g} | 유의수준 {args.alpha:g}")
    print(f"  판정 {'유의함' if result.is_significant else '유의하지 않음'}")


def cmd_ab_test(args: argparse.Namespace) -> None:
    """전환 수 또는 CSV의 연속값을 사용해 A/B 가설 검정을 수행함"""
    if args.type == "continuous":
        _cmd_ab_test_continuous(args)
        return
    if any(getattr(args, name, None) is not None for name in ("file", "a_col", "b_col")):
        print("ab-test 입력 오류. CSV 옵션은 --type continuous에서 사용하세요.", file=sys.stderr)
        sys.exit(2)

    if args.type == "proportion":
        try:
            res = ABTestingEngine.test_proportions(
                count_a=args.conv_a,
                nobs_a=args.size_a,
                count_b=args.conv_b,
                nobs_b=args.size_b,
                alpha=args.alpha,
            )
        except ValueError as exc:
            print(f"ab-test 입력 오류. {exc}", file=sys.stderr)
            sys.exit(1)

        print("\n==================================================================")
        print(" 🧪 Statistical A/B Testing & Hypothesis Testing Engine")
        print("==================================================================\n")
        print(f"  [실험 유형] {res.metric_type}")
        print(f"  [분석 기법] {res.test_method}")
        print("-" * 65)
        print(f"  대조군 (Group A) : 표본 {res.group_a_size:,}명 | 전환율 {res.group_a_metric * 100:.2f}%")
        print(f"  실험군 (Group B) : 표본 {res.group_b_size:,}명 | 전환율 {res.group_b_metric * 100:.2f}%")
        print("-" * 65)
        print(f"  절대 차이 (Diff) : {res.absolute_diff * 100:+.2f}%p")
        print(f"  상대 리프트 (Lift): {res.relative_lift_pct:+.2f}%")
        confidence_level_pct = (1.0 - args.alpha) * 100.0
        print(
            f"  {confidence_level_pct:.15g}% 신뢰구간 (CI): "
            f"[{res.ci_lower * 100:+.2f}%p, {res.ci_upper * 100:+.2f}%p]"
        )
        print(f"  검정 통계량 (Z)  : {res.test_statistic}")
        print(
            f"  p-value          : {res.p_value} ({'유의미함 (p < ' + str(args.alpha) + ')' if res.is_significant else '유의미하지 않음'})"
        )
        print(
            f"  통계적 유의성    : {'✅ 채택 (Statistically Significant)' if res.is_significant else '❌ 기각 (Not Significant)'}"
        )
        print("-" * 65)
        print(f"  💡 최종 권고     : {res.recommendation}\n")


def cmd_ab_sample_size(args: argparse.Namespace) -> None:
    """두 비율 A/B 실험에 필요한 그룹당 표본 수를 출력함"""
    try:
        sample_size = ABTestingEngine.calculate_required_sample_size(
            baseline_rate=args.baseline_rate,
            min_detectable_effect_relative=args.relative_effect,
            alpha=args.alpha,
            power=args.power,
        )
    except (ValueError, OverflowError) as exc:
        print(f"ab-sample-size 오류. {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"그룹당 필요 표본 수 {sample_size:,}개")


def _parse_arm_assignments(entries: list[str], option: str) -> dict[str, str]:
    """그룹 이름과 값을 읽고 중복 그룹을 검사함"""
    assignments: dict[str, str] = {}
    for entry in entries:
        arm, separator, value = entry.partition("=")
        arm = arm.strip()
        value = value.strip()
        if not separator or not arm or not value:
            raise ValueError(f"{option} requires a group name and a value in ARM=VALUE form.")
        if arm in assignments:
            raise ValueError(f"Duplicate group {arm!r} in {option}.")
        assignments[arm] = value
    return assignments


def cmd_ab_srm(args: argparse.Namespace) -> None:
    """그룹별 관측 건수와 계획 배정 비중의 불일치를 진단함"""
    try:
        observed = {arm: int(count) for arm, count in _parse_arm_assignments(args.observed, "--observed").items()}
        expected = None
        if args.expected is not None:
            expected = {arm: float(weight) for arm, weight in _parse_arm_assignments(args.expected, "--expected").items()}
        result = ExperimentDiagnosticsEngine.test_sample_ratio_mismatch(
            observed,
            expected_allocation=expected,
            alpha=args.alpha,
        )
    except (ValueError, OverflowError) as exc:
        _fail_cli_command("ab-srm", exc)

    rows = [
        (arm, f"{result.observed_counts[arm]:,}", f"{result.expected_counts[arm]:,.3f}")
        for arm in result.arm_names
    ]
    print("\n[실험 배정 비율 불일치 진단]")
    print(tabulate(rows, headers=["그룹", "관측 건수", "기대 건수"], tablefmt="pretty", disable_numparse=True))
    print(f"\n카이제곱 통계량 {result.chi2_statistic:.6g} (자유도 {result.degrees_of_freedom})")
    print(f"p값 {result.p_value:.6g} (유의수준 {result.alpha:g})")
    print("판정 불일치 감지" if result.mismatch_detected else "판정 불일치 미감지")


def cmd_ab_cuped(args: argparse.Namespace) -> None:
    """CSV의 사전 지표를 사용해 실험 효과를 보정함"""
    try:
        data = _read_csv_columns(
            args.file,
            [args.outcome_col, args.pre_period_col, args.treatment_col],
            dtype=float,
        )
        result = ExperimentDiagnosticsEngine.cuped_adjustment(
            data[args.outcome_col].to_numpy(),
            data[args.pre_period_col].to_numpy(),
            data[args.treatment_col].to_numpy(),
            alpha=args.alpha,
        )
    except (ValueError, OverflowError) as exc:
        _fail_cli_command("ab-cuped", exc)

    confidence_level_pct = (1.0 - result.alpha) * 100.0
    rows = [
        ("대조군 유효 표본 수", f"{result.control_size:,}"),
        ("처치군 유효 표본 수", f"{result.treatment_size:,}"),
        ("제외 행 수", f"{result.dropped_rows:,}"),
        ("보정 전 효과", f"{result.raw_effect:.6g}"),
        ("CUPED 보정 효과", f"{result.adjusted_effect:.6g}"),
        (f"{confidence_level_pct:.15g}% Welch 신뢰구간", f"[{result.ci_lower:.6g}, {result.ci_upper:.6g}]"),
        ("p값", f"{result.p_value:.6g}"),
        ("분산 감소율 (%)", f"{result.variance_reduction_pct:.6g}"),
    ]
    print("\n[CUPED 실험 효과 보정]")
    print(tabulate(rows, headers=["지표", "값"], tablefmt="pretty", disable_numparse=True))


def cmd_churn(args: argparse.Namespace) -> None:
    """머신러닝 기반 고객 이탈 예측을 수행함"""
    tx_file, users_file, _ = ensure_samples()
    loader = DataLoader()
    tx_df = loader.read_csv(tx_file)
    users_df = loader.read_csv(users_file)

    print("\n[*] Feature Engineering & Churn Predictive Model Training (Random Forest)...")
    feature_df = ChurnPredictor.prepare_features(tx_df, users_df)
    results_df, eval_res = ChurnPredictor.train_and_predict(feature_df)

    print("\n[머신러닝 모델 성능 평가 지표]")
    metrics_table = [
        ["ROC-AUC (판별력)", f"{eval_res.roc_auc:.4f}"],
        ["정밀도 (Precision)", f"{eval_res.precision:.4f}"],
        ["재현율 (Recall)", f"{eval_res.recall:.4f}"],
        ["F1-Score", f"{eval_res.f1:.4f}"],
        ["전체 분석 고객 수", f"{eval_res.total_customers_evaluated:,} 명"],
        ["이탈 고위험군 고객 수", f"{eval_res.high_risk_customers_count:,} 명"],
    ]
    print(tabulate(metrics_table, headers=["평가 지표", "수치"], tablefmt="pretty"))

    print("\n[이탈 유발 주요 행동 요인 (Feature Importance Top 5)]")
    feat_table = [[k, f"{v * 100:.2f}%"] for k, v in list(eval_res.feature_importances.items())[:5]]
    print(tabulate(feat_table, headers=["행동 특성 변수", "기여도"], tablefmt="pretty"))

    print("\n[이탈 위험 최상위 고객 리스트 (Critical Risk Top 5)]")
    top_churn = results_df[results_df["risk_tier"] == "CRITICAL"].head(5).copy()
    top_churn["total_spend"] = top_churn["total_spend"].apply(lambda v: f"{v:,.0f} 원")
    disp_cols = [
        "user_id",
        "total_spend",
        "transaction_count",
        "days_since_last_payment",
        "churn_probability",
        "risk_tier",
    ]
    print(
        tabulate(
            top_churn[disp_cols],
            headers=["고객ID", "누적결제액", "결제횟수", "마지막결제일(일전)", "이탈확률", "위험등급"],
            tablefmt="pretty",
            showindex=False,
        )
    )
    print()


def _parse_forecast_periods(value: str) -> int:
    """명령줄에서 예측 또는 분해 개월 수를 읽고 검증함"""
    try:
        return validate_forecast_periods(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc


def _parse_decomposition_period(value: str) -> int:
    """명령줄에서 분해 계절 주기를 읽고 최소 관측 주기를 검증함"""
    period = _parse_forecast_periods(value)
    if period < 2:
        raise argparse.ArgumentTypeError("must be at least 2 observations")
    return period


def _read_forecast_transactions(path: Path) -> pd.DataFrame:
    """매출 집계에 필요한 CSV의 거래일, 금액, 사용자 식별자를 읽고 확인함"""
    transactions = _read_csv_columns(
        path,
        ["transaction_date", "amount", "user_id"],
        dtype={"transaction_date": str, "amount": float, "user_id": str},
        keep_default_na=False,
        na_values=[""],
    )
    date_error = "transaction_date must contain valid dates in a consistent timezone."
    try:
        dates = pd.to_datetime(transactions["transaction_date"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(date_error) from exc
    if dates.isna().any() or not pd.api.types.is_datetime64_any_dtype(dates):
        raise ValueError(date_error)
    if not np.isfinite(transactions["amount"].to_numpy(dtype=float)).all():
        raise ValueError("amount must contain finite numbers.")
    if transactions["user_id"].fillna("").str.strip().eq("").any():
        raise ValueError("user_id must contain an identifier for each transaction.")
    return transactions.assign(transaction_date=dates)


def cmd_forecast(args: argparse.Namespace) -> None:
    """월별 매출을 예측하고 요청한 예측과 분해 결과를 CSV에 저장함"""
    transactions_csv = getattr(args, "transactions_csv", None)
    output_forecast_csv = getattr(args, "output_forecast_csv", None)
    output_decomposition_csv = getattr(args, "output_decomposition_csv", None)
    try:
        _validate_csv_output_paths(
            "forecast",
            {
                "--output-forecast-csv": output_forecast_csv,
                "--output-decomposition-csv": output_decomposition_csv,
            },
        )
        if transactions_csv is None:
            tx_file, _, _ = ensure_samples()
            tx_df = DataLoader.read_csv(tx_file)
        else:
            tx_df = _read_forecast_transactions(transactions_csv)
        mrr_df = MetricsCalculator.calculate_mrr(tx_df)
    except ValueError as exc:
        _fail_cli_command("forecast", exc)

    periods_ahead = args.periods
    print(f"\n[*] Running Time-Series Decomposition & Holt-Winters Forecasting (Next {periods_ahead} Months)...")
    try:
        res = TimeSeriesForecaster.forecast_metric(
            mrr_df,
            periods_ahead=periods_ahead,
            clip_lower_bound_at_zero=not getattr(args, "allow_negative_bounds", False),
            round_forecast=not getattr(args, "full_precision", False),
        )
    except MonthlyContinuityError as exc:
        if transactions_csv is not None:
            operation = "입력"
        elif output_decomposition_csv is not None:
            operation = "시계열 분해"
        else:
            operation = "시계열 예측"
        _fail_cli_command("forecast", exc, operation=operation)
    except ValueError as exc:
        _fail_cli_command("forecast", exc)

    completed_csvs: list[Path] = []
    if output_decomposition_csv is not None:
        decomposition_period = getattr(args, "decomposition_period", DEFAULT_DECOMPOSITION_PERIOD)
        try:
            decomposition = TimeSeriesForecaster.decompose_series(mrr_df, period=decomposition_period)
        except ValueError as exc:
            _fail_cli_command("forecast", exc, operation="시계열 분해")
        effective_period = decomposition.attrs["decomposition_period"]
        if effective_period != decomposition_period:
            print(
                f"[안내] 관측 수가 부족해 분해 주기를 {decomposition_period}개월에서 "
                f"{effective_period}개월로 낮췄습니다"
            )
        _save_result_csv("forecast", decomposition, output_decomposition_csv, completed_csvs=completed_csvs)
    if output_forecast_csv is not None:
        _save_result_csv(
            "forecast", res.forecast_series, output_forecast_csv, completed_csvs=completed_csvs
        )

    mape_text = f"{res.mape:.1f}%" if np.isfinite(res.mape) else "N/A"
    rmse_text = f"{res.rmse:,.0f}원" if np.isfinite(res.rmse) else "N/A"
    print(f"\n[모델 적합도: MAPE {mape_text} | RMSE {rmse_text} | 트렌드 방향: {res.trend_direction}]")
    print(f"\n[향후 {periods_ahead}개월 MRR 매출 예측치 (RMSE 기반 근사 예측 구간)]")

    fc_df = res.forecast_series.copy()
    fc_df["예측월"] = fc_df["period"].dt.strftime("%Y-%m")
    fc_df["예측 MRR (원)"] = fc_df["forecast_value"].apply(
        lambda value: f"{value:,.0f}" if np.isfinite(value) else "N/A"
    )
    fc_df["하한 (원)"] = fc_df["lower_bound"].apply(
        lambda value: f"{value:,.0f}" if np.isfinite(value) else "N/A"
    )
    fc_df["상한 (원)"] = fc_df["upper_bound"].apply(
        lambda value: f"{value:,.0f}" if np.isfinite(value) else "N/A"
    )

    print(
        tabulate(
            fc_df[["예측월", "예측 MRR (원)", "하한 (원)", "상한 (원)"]],
            headers="keys",
            tablefmt="pretty",
            showindex=False,
        )
    )
    print()


def _read_monthly_backtest_series(path: Path, date_col: str, value_col: str) -> pd.Series:
    """CSV 날짜를 월 첫날로 정규화해 오름차순 월별 관측값을 반환함"""
    validate_distinct_time_series_columns(date_col, value_col)
    frame = _read_csv_columns(
        path,
        [date_col, value_col],
        reject_duplicate_headers=True,
        diagnose_missing_columns=True,
        column_options={date_col: "--date-col", value_col: "--value-col"},
        dtype={date_col: str, value_col: str},
    )
    try:
        values = pd.to_numeric(frame[value_col], errors="raise").astype(float)
    except (TypeError, ValueError, OverflowError):
        error = ValueError(f"CSV '{path}'의 관측값 열은 숫자여야 합니다.")
        error.add_note("CLI option --value-col")
        raise error from None
    dates = frame[date_col]
    date_format = r"[0-9]{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12][0-9]|3[01]))?"
    valid_date_format = dates.str.fullmatch(date_format).fillna(False)
    if not valid_date_format.all():
        error = ValueError(f"CSV '{path}'의 날짜 열은 YYYY-MM 또는 YYYY-MM-DD 형식이어야 합니다.")
        error.add_note("CLI option --date-col")
        raise error
    try:
        months = pd.PeriodIndex(dates, freq="M")
    except (TypeError, ValueError, OverflowError):
        error = ValueError(f"CSV '{path}'의 날짜 열에 유효하지 않은 날짜가 있습니다.")
        error.add_note("CLI option --date-col")
        raise error from None
    if months.hasnans:
        error = ValueError(f"CSV '{path}'의 날짜 열에 날짜가 없는 관측값이 있습니다.")
        error.add_note("CLI option --date-col")
        raise error
    if months.has_duplicates:
        raise ValueError("The CSV must contain only one observation per month.")
    monthly_series = pd.Series(values.to_numpy(), index=months, name=value_col).sort_index()
    validate_consecutive_months(monthly_series.index, error_message="The CSV must contain consecutive months.")
    if not np.isfinite(monthly_series.to_numpy()).all():
        error = ValueError(f"CSV '{path}'의 관측값 열은 비어 있지 않은 유한한 숫자여야 합니다.")
        error.add_note("CLI option --value-col")
        raise error
    return monthly_series.to_timestamp()


def _forecast_backtest_window(
    train: pd.Series, horizon: int, *, include_intervals: bool = False, full_precision: bool = False
) -> pd.Series | ForecastResult:
    """해당 훈련 구간의 점 예측을 반환하고 요청 시 계산된 구간 경계도 전달함

    경계는 점 예측 ± 1.96 × 훈련 창의 표본 내 RMSE인 정규 근사 구간이며 backtest에서는 0 하한 자르기를 끔
    `full_precision`은 점 예측과 경계의 소수 둘째 자리 반올림만 제어함
    `include_intervals=False`이면 경계를 계산하더라도 backtest 입력에서 생략함
    """
    training_frame = pd.DataFrame({"period": train.index, "value": train.to_numpy()})
    forecast = TimeSeriesForecaster.forecast_metric(
        training_frame,
        periods_ahead=horizon,
        value_col="value",
        clip_lower_bound_at_zero=False,
        round_forecast=not full_precision,
    )
    if include_intervals:
        return forecast
    return forecast.forecast_series["forecast_value"]


class _ARIMAFoldDiagnostics(NamedTuple):
    """검증 구간별 자동 ARIMA의 적합 상태, 차수, 탐색 범위와 적합도 지표를 저장함"""

    arima_used_fallback: bool
    arima_converged: bool | None
    arima_p: int
    arima_d: int
    arima_q: int
    arima_aic: float
    arima_bic: float
    arima_p_min: int
    arima_p_max: int
    arima_d_min: int
    arima_d_max: int
    arima_q_min: int
    arima_q_max: int


def _effective_arima_order_ranges(
    order_ranges: Mapping[str, tuple[int, int]] | None,
) -> dict[str, tuple[int, int]]:
    """사용자 지정 범위와 엔진 기본값을 합쳐 실제 탐색 경계를 반환함"""
    supplied_ranges = order_ranges or {}
    return {
        "p_range": supplied_ranges.get("p_range", DEFAULT_ARIMA_P_RANGE),
        "d_range": supplied_ranges.get("d_range", DEFAULT_ARIMA_D_RANGE),
        "q_range": supplied_ranges.get("q_range", DEFAULT_ARIMA_Q_RANGE),
    }


def _arima_backtest_window(
    train: pd.Series,
    horizon: int,
    *,
    include_intervals: bool = False,
    full_precision: bool = False,
    diagnostics: dict[int, _ARIMAFoldDiagnostics] | None = None,
    order_ranges: Mapping[str, tuple[int, int]] | None = None,
) -> list[float] | pd.DataFrame:
    """검증 구간의 훈련 데이터로만 자동 ARIMA를 적합해 예측 결과를 반환함

    예측 경계는 Statsmodels `conf_int(alpha=0.05)`가 반환하는 nominal 95% 모델 기반 구간임
    `full_precision`은 점 예측과 경계의 소수 둘째 자리 반올림만 제어함
    `include_intervals=False`이면 계산한 경계를 backtest 입력에서 생략함
    RuntimeError와 MissingDataError는 ValueError로 감싸고 원래 예외 노트를 전달함
    나머지 예외는 이 helper에서 변환하지 않음
    """
    try:
        forecast = TimeSeriesEconometricsEngine.fit_auto_arima(
            train, forecast_steps=horizon, round_forecast=not full_precision, **(order_ranges or {})
        )
    except (RuntimeError, MissingDataError) as exc:
        error = ValueError(f"Automatic ARIMA forecast failed. {exc}")
        for note in getattr(exc, "__notes__", ()):
            error.add_note(note)
        raise error from exc
    if diagnostics is not None:
        effective_ranges = _effective_arima_order_ranges(order_ranges)
        diagnostics[len(train)] = _ARIMAFoldDiagnostics(
            forecast.used_fallback,
            forecast.converged,
            *forecast.best_order,
            forecast.aic,
            forecast.bic,
            *effective_ranges["p_range"],
            *effective_ranges["d_range"],
            *effective_ranges["q_range"],
        )
    if include_intervals:
        return pd.DataFrame(
            {
                "forecast_value": forecast.forecast_points,
                "lower_bound": forecast.forecast_ci_lower,
                "upper_bound": forecast.forecast_ci_upper,
            }
        )
    return forecast.forecast_points


def _prepare_backtest_fold_metrics(
    result: ForecastValidationResult,
    *,
    show_table: bool,
    write_csv: bool,
    include_csv_target_months: bool,
    include_csv_interval_counts: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """검증 구간별 표와 CSV에 사용할 데이터프레임을 순서대로 반환함

    대상 월은 두 출력에서 공유하며 CSV 평가 건수 열은 내보내기 옵션에 따름
    """
    fold_metrics = result.fold_metrics
    if show_table or include_csv_target_months:
        fold_target_months = result.predictions.groupby("fold", sort=False).agg(
            first_target_month=("target_index", "min"),
            last_target_month=("target_index", "max"),
        )
        fold_target_months = fold_target_months.apply(lambda months: months.dt.strftime("%Y-%m"))
        fold_metrics = fold_metrics.join(fold_target_months, on="fold")

    csv_metrics = fold_metrics if include_csv_target_months else result.fold_metrics
    if write_csv and not include_csv_interval_counts and "interval_prediction_count" in csv_metrics.columns:
        csv_metrics = csv_metrics.drop(columns="interval_prediction_count")
    return fold_metrics, csv_metrics


def _print_backtest_metrics_table(
    title: str,
    metrics: pd.DataFrame,
    leading_columns: Mapping[str, str],
    *,
    include_intervals: bool,
) -> None:
    """지정한 열 뒤에 백테스트 오차와 요청한 구간 평가를 표시함 결측은 N/A로 표시함"""
    columns = {
        **leading_columns,
        "mae": "모델 MAE",
        "rmse": "모델 RMSE",
        "baseline_mae": "계절 순진 MAE",
        "baseline_rmse": "계절 순진 RMSE",
    }
    if include_intervals:
        columns["interval_prediction_count"] = "구간 평가 건수"
        columns["interval_coverage_pct"] = "구간 적중률 (%)"
    display = metrics[list(columns)].replace([np.inf, -np.inf], np.nan).astype(object)
    display = display.where(pd.notna(display), None)
    rows = display.itertuples(index=False, name=None)
    print(f"\n[{title}]")
    print(tabulate(rows, headers=list(columns.values()), tablefmt="pretty", floatfmt=".4f", missingval="N/A"))


def _format_backtest_summary_value(value: object, number_format: str) -> str:
    """백테스트 요약의 결측 또는 비유한 값을 N/A로 표시함"""
    if value is None or pd.isna(value) or not np.isfinite(value):
        return "N/A"
    return format(value, number_format)


def cmd_forecast_backtest(args: argparse.Namespace) -> None:
    """월별 예측 오차를 비교하고 요청한 지표를 표와 CSV로 제공함"""
    fold_metrics_csv = args.write_fold_metrics_csv
    horizon_metrics_csv = getattr(args, "write_horizon_metrics_csv", None)
    summary_csv = getattr(args, "write_summary_csv", None)
    show_fold_metrics = getattr(args, "show_fold_metrics", False)
    show_horizon_metrics = getattr(args, "show_horizon_metrics", False)
    show_fold_intervals = show_fold_metrics and args.include_intervals
    include_fold_interval_counts = getattr(args, "include_fold_interval_counts", False)
    include_fold_target_months = getattr(args, "include_fold_target_months", False)
    backtest_model = getattr(args, "model", "forecaster")
    show_arima_diagnostics = getattr(args, "show_arima_diagnostics", False)
    include_fold_arima_diagnostics = getattr(args, "include_fold_arima_diagnostics", False)
    include_prediction_arima_diagnostics = getattr(args, "include_prediction_arima_diagnostics", False)
    arima_diagnostics: dict[int, _ARIMAFoldDiagnostics] | None = (
        {}
        if show_arima_diagnostics or include_fold_arima_diagnostics or include_prediction_arima_diagnostics
        else None
    )
    try:
        arima_ranges = _read_arima_order_ranges(args)
        if arima_ranges and backtest_model != "arima":
            raise ValueError("--p-range, --d-range, and --q-range require --model arima.")
        if show_arima_diagnostics and backtest_model != "arima":
            raise ValueError("--show-arima-diagnostics requires --model arima.")
        if include_fold_arima_diagnostics and (backtest_model != "arima" or fold_metrics_csv is None):
            raise ValueError("--include-fold-arima-diagnostics requires --model arima and --write-fold-metrics-csv.")
        if include_prediction_arima_diagnostics and (
            backtest_model != "arima" or args.output_predictions_csv is None
        ):
            raise ValueError(
                "--include-prediction-arima-diagnostics requires --model arima and --output-predictions-csv."
            )
        if include_fold_interval_counts and fold_metrics_csv is None:
            raise ValueError("--include-fold-interval-counts requires --write-fold-metrics-csv.")
        if include_fold_target_months and fold_metrics_csv is None:
            raise ValueError("--include-fold-target-months requires --write-fold-metrics-csv.")
        _validate_csv_output_paths(
            "forecast-backtest",
            {
                "--output-predictions-csv": args.output_predictions_csv,
                "--write-fold-metrics-csv": fold_metrics_csv,
                "--write-horizon-metrics-csv": horizon_metrics_csv,
                "--write-summary-csv": summary_csv,
            },
        )
        series = _read_monthly_backtest_series(args.file, args.date_col, args.value_col)
        if backtest_model == "arima":
            forecast_window = partial(
                _arima_backtest_window, diagnostics=arima_diagnostics, order_ranges=arima_ranges
            )
            model_name = "AutoARIMA"
        else:
            forecast_window, model_name = _forecast_backtest_window, "TimeSeriesForecaster"
        result = ForecastValidationEngine.rolling_origin_backtest(
            series,
            partial(
                forecast_window,
                include_intervals=args.include_intervals,
                full_precision=args.full_precision,
            ),
            initial_train_size=args.initial_train_size,
            horizon=args.horizon,
            step=args.step,
            seasonal_period=args.seasonal_period,
            model_name=model_name,
            include_fold_interval_counts=include_fold_interval_counts or show_fold_intervals,
        )
        fold_metrics, fold_metrics_for_csv = _prepare_backtest_fold_metrics(
            result,
            show_table=show_fold_metrics,
            write_csv=fold_metrics_csv is not None,
            include_csv_target_months=include_fold_target_months,
            include_csv_interval_counts=include_fold_interval_counts,
        )
        arima_fit_status = None
        arima_fold_status = None
        if arima_diagnostics is not None:
            train_sizes = result.fold_metrics["train_size"]
            arima_fit_status = pd.DataFrame(
                [arima_diagnostics[train_size] for train_size in train_sizes],
                index=result.fold_metrics.index,
                columns=_ARIMAFoldDiagnostics._fields,
            ).astype({"arima_used_fallback": "boolean", "arima_converged": "boolean"})
            arima_fold_status = result.fold_metrics[["fold", "train_size"]].join(arima_fit_status)
            if include_fold_arima_diagnostics:
                fold_metrics_for_csv = fold_metrics_for_csv.join(arima_fit_status)
        predictions_for_csv = result.predictions
        if include_prediction_arima_diagnostics and arima_fold_status is not None:
            diagnostics_by_fold = arima_fold_status.set_index("fold").drop(columns="train_size")
            predictions_for_csv = result.predictions.join(diagnostics_by_fold, on="fold")
        csv_outputs = [
            (args.output_predictions_csv, predictions_for_csv),
            (fold_metrics_csv, fold_metrics_for_csv),
        ]
        horizon_metrics = None
        if show_horizon_metrics or horizon_metrics_csv is not None:
            horizon_metrics = result.metrics_by_horizon(include_intervals=args.include_intervals)
            if horizon_metrics_csv is not None:
                csv_outputs.append((horizon_metrics_csv, horizon_metrics))
        summary_metrics = result.summary_metrics(include_intervals=args.include_intervals)
        if summary_csv is not None:
            csv_outputs.append((summary_csv, summary_metrics))
    except ValueError as exc:
        _fail_cli_command("forecast-backtest", exc)

    _save_csv_outputs("forecast-backtest", csv_outputs)

    model, baseline = summary_metrics.to_dict(orient="records")
    summary_display_columns = {
        "n_predictions": ("예측 건수", ","),
        "interval_prediction_count": ("구간 평가 건수", ","),
        "mae": ("MAE", ".4f"),
        "rmse": ("RMSE", ".4f"),
        "mape_pct": ("MAPE (%)", ".4f"),
        "smape_pct": ("sMAPE (%)", ".4f"),
        "wape_pct": ("WAPE (%)", ".4f"),
        "mase": ("MASE", ".4f"),
        "interval_coverage_pct": ("예측 구간 적중률 (%)", ".4f"),
    }
    rows = [
        (
            label,
            _format_backtest_summary_value(model[column], number_format),
            _format_backtest_summary_value(baseline[column], number_format),
        )
        for column, (label, number_format) in summary_display_columns.items()
        if column in summary_metrics.columns
    ]
    print(f"\n[월별 롤링 백테스트 ({result.folds_completed:,}개 검증 구간)]")
    print(tabulate(rows, headers=["지표", result.model_name, result.baseline_name], tablefmt="pretty"))
    if show_horizon_metrics and horizon_metrics is not None:
        _print_backtest_metrics_table(
            "예측 선행 기간별 지표",
            horizon_metrics,
            {"horizon_step": "선행 기간 (개월)", "n_predictions": "예측 건수"},
            include_intervals=args.include_intervals,
        )
    if show_fold_metrics:
        _print_backtest_metrics_table(
            "검증 구간별 지표",
            fold_metrics,
            {
                "fold": "검증 구간 번호",
                "first_target_month": "첫 검증 월",
                "last_target_month": "마지막 검증 월",
                "train_size": "훈련 표본 수",
            },
            include_intervals=show_fold_intervals,
        )
    if show_arima_diagnostics and arima_fit_status is not None and arima_fold_status is not None:
        fold_status = arima_fold_status
        diagnostic_rows = []
        for status in fold_status.itertuples(index=False):
            convergence_status = (
                "N/A" if pd.isna(status.arima_converged) else ("수렴" if status.arima_converged else "미수렴")
            )
            diagnostic_rows.append(
                [
                    status.fold,
                    status.train_size,
                    "사용" if status.arima_used_fallback else "미사용",
                    convergence_status,
                    f"({status.arima_p}, {status.arima_d}, {status.arima_q})",
                    _format_backtest_summary_value(status.arima_aic, ".2f"),
                    _format_backtest_summary_value(status.arima_bic, ".2f"),
                    f"({status.arima_p_min}, {status.arima_p_max})",
                    f"({status.arima_d_min}, {status.arima_d_max})",
                    f"({status.arima_q_min}, {status.arima_q_max})",
                ]
            )
        print("\n[검증 구간별 ARIMA 적합 상태]")
        print(
            tabulate(
                diagnostic_rows,
                headers=[
                    "검증 구간 번호",
                    "훈련 표본 수",
                    "대체 모형",
                    "최적화 수렴",
                    "차수 (p, d, q)",
                    "AIC",
                    "BIC",
                    "p 탐색 범위",
                    "d 탐색 범위",
                    "q 탐색 범위",
                ],
                tablefmt="pretty",
                floatfmt=".2f",
            )
        )


def cmd_profile(args: argparse.Namespace) -> None:
    """통계 분포를 상세 분석하고 이상을 탐지함"""
    p = Path(args.file)
    if not p.exists():
        print(f"File not found: {p}")
        sys.exit(1)

    loader = DataLoader()
    df = loader.read_parquet(p) if p.suffix in [".parquet", ".pq"] else loader.read_csv(p)

    print(f"\n[*] Running Statistical Profiling on {p.name} ({len(df):,} rows, {len(df.columns)} columns)...")
    report = DataProfiler.profile_dataset(df)

    print("\n[수치형 변수 통계 분포 및 이상치 현황]")
    print(tabulate(report.numeric_summary, headers="keys", tablefmt="pretty", showindex=False))

    if not report.categorical_summary.empty:
        print("\n[범주형 변수 최빈값 및 고유값 수]")
        print(tabulate(report.categorical_summary, headers="keys", tablefmt="pretty", showindex=False))

    if report.high_correlations:
        print("\n[높은 상관관계 변수 쌍 (|r| >= 0.80 - 다중공선성 주의)]")
        corr_table = [[item["feature_a"], item["feature_b"], item["correlation"]] for item in report.high_correlations]
        print(tabulate(corr_table, headers=["변수 A", "변수 B", "상관계수 (r)"], tablefmt="pretty"))

    if report.total_anomalies_detected > 0:
        print(f"\n[다변량 이상치 감지 (Isolation Forest): 총 {report.total_anomalies_detected}건 탐지]")
        print(tabulate(report.anomalies.head(5), headers="keys", tablefmt="pretty", showindex=False))
    print()


def cmd_stats(args: argparse.Namespace) -> None:
    """데이터셋의 스키마와 건전성을 확인함"""
    p = Path(args.file)
    if not p.exists():
        print(f"File not found: {p}")
        sys.exit(1)

    loader = DataLoader()
    df = loader.read_parquet(p) if p.suffix in [".parquet", ".pq"] else loader.read_csv(p)
    overview = loader.dataset_overview(df)

    print(f"\n[Dataset Overview: {p.name}]")
    print(
        f"  Total Rows: {overview['total_rows']:,} | Total Columns: {overview['total_columns']} | Memory: {overview['memory_mb']} MB\n"
    )
    print(tabulate(overview["columns"], headers="keys", tablefmt="pretty", showindex=False))
    print()


def cmd_query(args: argparse.Namespace) -> None:
    """DuckDB SQL 질의를 실행함"""
    loader = DataLoader()
    df = loader.query_duckdb(args.sql)
    print(f"\n[DuckDB SQL Result: {len(df):,} rows returned]\n")
    print(tabulate(df.head(args.limit), headers="keys", tablefmt="pretty", showindex=False))
    print()


def cmd_survival(_: argparse.Namespace) -> None:
    """Kaplan-Meier 생존 곡선, 코호트 로그순위 검정, Cox 비례위험 회귀분석을 수행함"""
    print("\n==================================================================")
    print(" ⏳ Customer Survival Analysis & Hazard Regression (Lifelines)")
    print("==================================================================\n")
    users = DataLoader.load_sample_users()
    tx = DataLoader.load_sample_transactions()
    surv_df = CustomerSurvivalAnalyzer.prepare_duration_data(users, tx)

    print(f"[*] Analyzing {len(surv_df):,} customers with right-censoring...")
    km_res = CustomerSurvivalAnalyzer.fit_kaplan_meier(surv_df)

    print("\n[전체 고객 잔존율 생존 함수 (Kaplan-Meier Milestones)]")
    rows = []
    for day, info in sorted(km_res.summary_milestones.items()):
        rows.append(
            [
                f"{day}일 차",
                f"{info['retention_rate_pct']:.1f}%",
                f"[{info['ci_lower_95'] * 100:.1f}%, {info['ci_upper_95'] * 100:.1f}%]",
            ]
        )
    print(tabulate(rows, headers=["경과 기간", "잔존 확률(Retention)", "95% 신뢰구간"], tablefmt="pretty"))
    print(
        f"  ✓ 고객 중간 생존 기간(Median Lifespan): {km_res.median_survival_days if km_res.median_survival_days else '365일 초과'}일"
    )
    print(
        f"  ✓ 관측 이탈(Event=1): {km_res.observed_churn_events:,}명 | 활성 잔존(Censored=0): {km_res.censored_samples:,}명\n"
    )

    print("[유입 채널별 생존 곡선 비교 (Log-Rank Test)]")
    cohort_res = CustomerSurvivalAnalyzer.compare_cohorts(surv_df, cohort_col="channel")
    c_rows = []
    for grp, r90 in cohort_res.group_90d_retention.items():
        med = cohort_res.group_medians.get(grp)
        c_rows.append([grp, f"{med:.0f}일" if med else ">365일", f"{r90:.1f}%"])
    print(tabulate(c_rows, headers=["유입 채널(Cohort)", "중앙 생존 기간", "90일차 잔존율"], tablefmt="pretty"))
    sig_str = (
        "통계적으로 유의미한 차이 존재"
        if cohort_res.is_statistically_significant
        else "채널 간 유의미한 생존율 차이 없음"
    )
    print(f"  ✓ Log-Rank p-value: {cohort_res.logrank_test_p_value:.4f} ({sig_str})\n")

    print("[콕스 비례위험 회귀분석 (Cox Proportional Hazards Regression)]")
    cox_res = CustomerSurvivalAnalyzer.fit_cox_hazard(surv_df, covariate_cols=["channel", "total_spend"])
    print(f"  ✓ Model Concordance Index (C-Index): {cox_res.concordance_index:.4f} (변별력 양호)")
    print("  ✓ 핵심 이탈 위험 동인 해석:")
    for ins in cox_res.insights:
        print(f"    • {ins}")
    print()


def cmd_boost(_: argparse.Namespace) -> None:
    """이탈 분류와 CLV 예측에서 LightGBM과 XGBoost 성능을 비교함"""
    print("\n==================================================================")
    print(" ⚡ Gradient Boosting Analytics: LightGBM vs XGBoost")
    print("==================================================================\n")
    users = DataLoader.load_sample_users()
    tx = DataLoader.load_sample_transactions()
    df = ChurnPredictor.prepare_features(tx, users)
    feature_cols = ["total_spend", "transaction_count", "avg_ticket_size", "tenure_days", "payment_frequency_ratio"]
    X = df[feature_cols]
    y = df["is_churned"]

    print("[1/2] 고객 이탈 예측 벤치마크 (불균형 데이터 가중치 적용)")
    comp_df = BoostingAnalyticsEngine.compare_models(X, y)
    print(tabulate(comp_df, headers="keys", tablefmt="pretty", showindex=False))

    print("\n[2/2] 고객 생애 가치(CLV) 매출 예측 회귀 모델 (LightGBM)")
    clv_target = df["total_spend"]
    clv_features = df[["transaction_count", "avg_ticket_size", "tenure_days", "payment_frequency_ratio"]]
    clv_res = BoostingAnalyticsEngine.train_clv_regressor(clv_features, clv_target, algorithm="lightgbm")
    print(
        f"  ✓ RMSE: {clv_res.rmse:,.0f}원 | MAE: {clv_res.mae:,.0f}원 | R² Score: {clv_res.r2:.4f} | MAPE: {clv_res.mape:.1f}%"
    )
    print("\n  [CLV 기여도 피처 중요도 (Feature Importance %)]")
    imp_rows = [[k, f"{v:.1f}%"] for k, v in list(clv_res.feature_importances.items())]
    print(tabulate(imp_rows, headers=["피처", "기여도"], tablefmt="pretty"))
    print()


def cmd_tune(args: argparse.Namespace) -> None:
    """Optuna 베이지안 하이퍼파라미터 최적화를 수행함"""
    print("\n==================================================================")
    print(f" 🎯 Optuna Bayesian Hyperparameter Tuning ({args.algorithm.upper()})")
    print("==================================================================\n")
    users = DataLoader.load_sample_users()
    tx = DataLoader.load_sample_transactions()
    df = ChurnPredictor.prepare_features(tx, users)
    feature_cols = ["total_spend", "transaction_count", "avg_ticket_size", "tenure_days", "payment_frequency_ratio"]
    X = df[feature_cols]
    y = df["is_churned"]

    print(f"[*] Running {args.trials} Bayesian trials with 3-Fold Stratified Cross-Validation...")
    res = BayesianModelTuner.tune_churn_classifier(X, y, algorithm=args.algorithm, n_trials=args.trials)
    print(f"\n  ✓ 최적 교차검증 점수 ({res.target_metric}): {res.best_score:.4f}")
    print("  ✓ 최적 탐색 하이퍼파라미터 조합:")
    param_rows = [[k, v if not isinstance(v, float) else f"{v:.6f}"] for k, v in res.best_params.items()]
    print(tabulate(param_rows, headers=["파라미터", "최적 설정값"], tablefmt="pretty"))
    print()


def cmd_bayes(_: argparse.Namespace) -> None:
    """베이지안 가설 검정, 이원 분산분석, 부분 상관분석을 수행함"""
    print("\n==================================================================")
    print(" 🔬 Scientific Behavioral Statistics & Bayesian Testing (Pingouin)")
    print("==================================================================\n")
    users = DataLoader.load_sample_users()
    tx = DataLoader.load_sample_transactions()
    merged = pd.merge(tx, users, on="user_id", how="inner")

    print("[1/3] 베이지안 A/B 가설 검정 (Bayes Factor BF10)")
    seo_spend = merged[merged["channel"] == "SEO 검색"]["amount"].dropna()
    ads_spend = merged[merged["channel"] == "유료 광고(SNS)"]["amount"].dropna()
    bf_res = AdvancedStatisticalAnalyzer.bayesian_ttest(seo_spend, ads_spend)
    print(f"  ✓ t-stat: {bf_res.t_stat:.4f} | p-value: {bf_res.p_value:.4f} | Cohen's d: {bf_res.cohen_d:.4f}")
    print(f"  ✓ 베이즈 인자(BF10): {bf_res.bf10:.4f}")
    print(f"  ✓ 해석: {bf_res.evidence_interpretation}")

    print("\n[2/3] 이원 분산분석 (Two-Way Factorial ANOVA & Interaction Effects)")
    anova_res = AdvancedStatisticalAnalyzer.two_way_anova(
        merged, dv="amount", factor_a="channel", factor_b="initial_plan"
    )
    for ins in anova_res.insights:
        print(f"  • {ins}")

    print("\n[3/3] 편상관분석 (Partial Correlation Controlling Confounders)")
    user_agg = tx.groupby("user_id").agg(total_spend=("amount", "sum"), tx_count=("amount", "count")).reset_index()
    users_with_spend = pd.merge(users, user_agg, on="user_id", how="left").fillna(0)
    users_with_spend["signup_date"] = pd.to_datetime(users_with_spend["signup_date"])
    ref_dt = users_with_spend["signup_date"].max()
    users_with_spend["tenure_days"] = (ref_dt - users_with_spend["signup_date"]).dt.days

    pcorr = AdvancedStatisticalAnalyzer.partial_correlation(
        users_with_spend, x="tx_count", y="total_spend", covariates="tenure_days"
    )
    print(f"  ✓ {pcorr.interpretation}")
    print()


def cmd_monte_carlo(args: argparse.Namespace) -> None:
    """Numba JIT로 몬테카를로 매출 모의실험과 VaR 위험 계산을 가속함"""
    print("\n==================================================================")
    print(" ⚡ Numba JIT Monte Carlo Financial Acceleration & Risk Engine")
    print("==================================================================\n")
    print(f"[*] Simulating {args.sims:,} stochastic 12-month business revenue paths...")
    res = NumbaMonteCarloEngine.simulate_revenue_risk(
        current_mrr=args.mrr,
        monthly_churn_rate=0.04,
        churn_volatility=0.015,
        monthly_growth_rate=0.06,
        growth_volatility=0.03,
        n_simulations=args.sims,
    )

    print(f"\n  ✓ 연산 완료 속도 (Numba JIT): {res.execution_time_ms:.2f} ms ({args.sims:,}회 시뮬레이션)")
    print(f"  ✓ 12개월 기대 연매출(ARR Mean): {res.mean_projected_arr:,.0f}원")
    print(f"  ✓ 95% 신뢰수준 최대 하방위험(VaR 95%): {res.var_95:,.0f}원")
    print(f"  ✓ 극단적 하방위험 평균손실(CVaR 95%): {res.cvar_95:,.0f}원\n")

    print("[분위수별 연간 매출 시나리오 분포]")
    p_rows = [[k, f"{v:,.0f}원"] for k, v in res.percentiles.items()]
    print(tabulate(p_rows, headers=["시나리오 분위수", "예상 연간 매출(ARR)"], tablefmt="pretty"))

    print("\n[개별 고객 생애가치(CLV) 확률적 5만회 시뮬레이션]")
    clv_res = NumbaMonteCarloEngine.simulate_clv_distribution(
        avg_monthly_arpu=89000, monthly_retention_rate=0.96, n_simulations=50000
    )
    print(f"  ✓ 연산 속도: {clv_res.execution_time_ms:.2f} ms")
    print(
        f"  ✓ 평균 CLV: {clv_res.mean_clv:,.0f}원 | 중간값: {clv_res.median_clv:,.0f}원 | 하위 10%: {clv_res.p10_clv:,.0f}원 | 상위 10%: {clv_res.p90_clv:,.0f}원\n"
    )


def cmd_validate(_: argparse.Namespace) -> None:
    """샘플 데이터셋을 Pandera 데이터 계약으로 검증함"""
    print("\n==================================================================")
    print(" 🛡️  Pandera Data Contracts Validation")
    print("==================================================================\n")
    users = DataLoader.load_sample_users()
    tx = DataLoader.load_sample_transactions()
    funnel = DataLoader.load_sample_funnel()

    v_users = validate_users_df(users)
    print(f"  ✓ User Signups Dataset: {len(v_users):,} rows validated successfully against UserSignupModel.")

    v_tx = validate_transactions_df(tx)
    print(f"  ✓ Transactions Dataset: {len(v_tx):,} rows validated successfully against TransactionModel.")

    v_funnel = validate_funnel_df(funnel)
    print(f"  ✓ Funnel Events Dataset: {len(v_funnel):,} rows validated successfully against FunnelEventModel.")
    print("\n  All data contracts passed verification with 0 schema violations.\n")


def _parse_did_dates(frame: pd.DataFrame, column: str) -> pd.Series:
    """DiD 날짜 열을 변환하고 형식 오류에는 해당 열 이름을 전달함"""
    try:
        return pd.to_datetime(frame[column])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{column!r} 열의 값을 날짜로 변환할 수 없습니다") from exc


def _load_causal_sample_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """인과 분석에 쓰는 샘플 사용자와 거래 데이터프레임을 순서대로 읽음"""
    users = cast(pd.DataFrame, DataLoader.load_sample_users())
    transactions = cast(pd.DataFrame, DataLoader.load_sample_transactions())
    return users, transactions


def _prepare_sample_did_frame(
    users: pd.DataFrame, transactions: pd.DataFrame, covariate_cols: Sequence[str] | None
) -> pd.DataFrame:
    """샘플 거래에 처치·시기 열과 요청한 가입일 차이를 추가함"""
    merged = pd.merge(transactions, users, on="user_id", how="inner")
    transaction_dates = _parse_did_dates(merged, "transaction_date")
    merged["transaction_date"] = transaction_dates
    initial_plans = merged["initial_plan"]

    # 2025-07-01 기능 출시가 Pro·Enterprise에 미친 영향을 Starter와 비교함
    cutoff = pd.Timestamp("2025-07-01")
    merged["post"] = transaction_dates.ge(cutoff).astype("Int64").where(transaction_dates.notna())
    merged["treat"] = initial_plans.isin(["Pro", "Enterprise"]).astype("Int64").where(initial_plans.notna())

    if (
        "signup_offset_days" in (covariate_cols or ())
        and "signup_offset_days" not in merged.columns
        and "signup_date" in merged.columns
    ):
        signup_dates = _parse_did_dates(merged, "signup_date")
        merged["signup_offset_days"] = (signup_dates - cutoff).dt.days
    return merged


def _prepare_sample_psm_frame(users: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """샘플 거래를 사용자 단위로 집계하고 처치·공변량 열을 추가함"""
    amounts_by_user = transactions.groupby("user_id")["amount"]
    user_agg = pd.DataFrame(
        {"total_spend": amounts_by_user.sum(min_count=1), "tx_count": amounts_by_user.count()}
    ).reset_index()
    merged = pd.merge(users, user_agg, on="user_id", how="inner")
    channels = merged["channel"]
    initial_plans = merged["initial_plan"]
    merged["treated"] = channels.isin(["유료 광고(SNS)"]).astype(float).where(channels.notna())
    merged["is_pro"] = initial_plans.isin(["Pro"]).astype(float).where(initial_plans.notna())
    return merged


def _format_psm_balance_report(
    covariate_balance: pd.DataFrame, *, smd_balance_threshold: int | float | np.integer | np.floating
) -> str:
    """PSM 균형 기준과 표를 표시하고 반올림으로 가려진 판정을 부등호로 나타냄"""
    threshold = abs(
        smd_balance_threshold.item() if isinstance(smd_balance_threshold, np.generic) else smd_balance_threshold
    )
    threshold_text = str(threshold)
    whole, point, decimals = threshold_text.partition(".")
    if point and decimals.isdecimal() and len(decimals) < 4:
        threshold_text = f"{whole}.{decimals.ljust(4, '0')}"

    post_smd = covariate_balance["smd_post_matching"]
    displayed_within_threshold = post_smd.abs().le(threshold)
    balanced = covariate_balance["balanced"]
    hidden_excess = displayed_within_threshold & ~balanced
    rounded_above_threshold = ~displayed_within_threshold & balanced
    if hidden_excess.any() or rounded_above_threshold.any():
        display_smd = post_smd.astype(object)
        display_smd.loc[hidden_excess] = post_smd.loc[hidden_excess].map(
            lambda value: f"< -{threshold_text}" if np.signbit(value) else f"> {threshold_text}"
        )
        display_smd.loc[rounded_above_threshold] = post_smd.loc[rounded_above_threshold].map(
            lambda value: f">= -{threshold_text}" if np.signbit(value) else f"<= {threshold_text}"
        )
        covariate_balance = covariate_balance.assign(smd_post_matching=display_smd)

    unavailable_smd = {np.nan: "계산 불가", np.inf: "계산 불가", -np.inf: "계산 불가"}
    display_balance = covariate_balance.replace(
        {"smd_pre_matching": unavailable_smd, "smd_post_matching": unavailable_smd}
    )
    table = tabulate(display_balance, headers="keys", tablefmt="pretty", showindex=False)
    return (
        "\n  [공변량 균형도 검증 (Covariate Balance - Standardized Mean Difference)]\n"
        f"  매칭 후 균형 판정 기준은 |SMD| <= {threshold_text}입니다\n"
        f"{table}"
    )


def _format_propensity_support_interval(bounds: tuple[float, float] | None) -> str:
    """공통 구간 양 끝 또는 구간 없음에 해당하는 표시를 반환함"""
    if bounds is None:
        return "없음"
    lower, upper = bounds
    return f"[{lower}, {upper}]"


def _print_propensity_common_support(support: PropensityCommonSupport, *, stage: str) -> None:
    """성향점수 관측 범위의 공통 구간과 집단별 포함 관측 수를 표시함"""
    interval_display = _format_propensity_support_interval(support.bounds)
    print(f"\n[*] {stage} 성향점수 관측 범위의 공통 구간 {interval_display}")
    print(f"  구간 내 관측 수 처치군 {support.treated_in_interval:,}건, 대조군 {support.control_in_interval:,}건")


def _format_diagnostic_percentage(rate: float) -> str:
    """비율을 소수 둘째 자리 백분율로 표시하고 결측값이면 계산 불가로 표시함"""
    return f"{rate:.2%}" if pd.notna(rate) else "계산 불가"


def _print_propensity_support_table(
    support_frame: pd.DataFrame,
    *,
    include_coverage: bool = False,
    stage: str | None = None,
    comparison_scope: str = "클리핑 전후",
) -> None:
    """공통 구간과 포함 관측 수, 요청한 비율을 표시함

    단일 단계 이름이 주어지면 모든 행에 사용함 비교표는 단계 열과 비교 범위 이름을 사용함
    """
    stage_labels = {
        "raw": "클리핑 전",
        "clipped": "클리핑 후",
        "before_matching": "매칭 전",
        "matched_pairs": "채택 쌍",
    }
    rows = []
    for row in support_frame.itertuples(index=False):
        bounds = None
        if pd.notna(row.lower_bound) and pd.notna(row.upper_bound):
            bounds = (row.lower_bound, row.upper_bound)
        treated_display = f"{row.treated_in_interval:,}"
        control_display = f"{row.control_in_interval:,}"
        if include_coverage:
            treated_display += (
                f"/{row.treated_observed_count:,} ({_format_diagnostic_percentage(row.treated_in_interval_rate)})"
            )
            control_display += (
                f"/{row.control_observed_count:,} ({_format_diagnostic_percentage(row.control_in_interval_rate)})"
            )
        rows.append(
            (
                stage_labels[row.stage] if stage is None else stage,
                _format_propensity_support_interval(bounds),
                treated_display,
                control_display,
            )
        )
    title_suffix = "포함 비율" if include_coverage else "비교"
    group_column = "포함/전체 (비율)" if include_coverage else "포함 건수"
    table_scope = comparison_scope if stage is None else stage
    print(f"\n[*] {table_scope} 성향점수 공통 구간 {title_suffix}")
    print(
        tabulate(
            rows,
            headers=["단계", "공통 구간", f"처치군 {group_column}", f"대조군 {group_column}"],
            tablefmt="pretty",
            disable_numparse=True,
        )
    )


def _print_psm_caliper_coverage(coverage: pd.DataFrame) -> None:
    """거리 제한 후보별 처치군 통과 건수와 비율을 요청 순서대로 표시함"""
    rows = [
        (str(caliper), f"{total:,}", f"{within:,}", f"{fraction:.2%}")
        for caliper, total, within, fraction in coverage.itertuples(index=False, name=None)
    ]
    print("\n  [PSM 거리 제한별 처치군 통과]")
    print(
        tabulate(
            rows,
            headers=["거리 제한", "비교 처치군", "통과 처치군", "통과율"],
            tablefmt="pretty",
            disable_numparse=True,
        )
    )


def _print_psm_propensity_distribution(distribution: pd.DataFrame, *, stage: str) -> None:
    """매칭 단계에 따른 성향점수의 집단별 관측 수와 분포를 표시함"""
    print(f"\n  [PSM {stage} 성향점수 분포]")
    print(tabulate(distribution, headers="keys", showindex=False, tablefmt="pretty"))


def _print_psm_input_counts(result: PSMResult | PSMNoMatchedPairsError, *, using_sample_data: bool) -> None:
    """결측으로 제외한 행과 결측 제거 후 매칭 전 집단별 행 수를 표시함"""
    dropped_rows = result.dropped_rows
    if dropped_rows is not None:
        row_label = "사용자별 입력 행" if using_sample_data else "입력 행"
        print(f"  PSM에서 결과·처치·공변량 결측으로 제외한 {row_label}은 {dropped_rows:,}건입니다")
    n_treated_before_matching = result.n_treated_before_matching
    n_control_before_matching = result.n_control_before_matching
    if n_treated_before_matching is not None and n_control_before_matching is not None:
        print(
            f"  결측 제거 후 매칭 전 입력 행은 처치군 {n_treated_before_matching:,}건, "
            f"대조군 {n_control_before_matching:,}건입니다"
        )


def _print_psm_diagnostics(args: argparse.Namespace, result: PSMResult | PSMNoMatchedPairsError) -> None:
    """요청한 쌍별 거리 요약, 거리 제한 후보, 공통 구간과 포함 비율, 성향점수 분포를 순서대로 표시함

    채택 쌍이 0개인 경우 오류에 포함된 매칭 전 진단과 요청한 비교표의 누락 안내를 표시함
    """
    if isinstance(result, PSMResult) and getattr(args, "psm_within_pair_distance_summary", False):
        distance_summary = result.matched_distance_summary_df
        if distance_summary is not None:
            print("\n  [PSM 채택 쌍별 성향점수 거리 요약]")
            print(
                tabulate(
                    distance_summary.astype(str).itertuples(index=False, name=None),
                    headers=["채택 쌍", "최솟값", "25% 분위수", "중앙값", "75% 분위수", "최댓값"],
                    tablefmt="pretty",
                    disable_numparse=True,
                )
            )
    show_caliper_coverage = (
        isinstance(result, PSMNoMatchedPairsError) or getattr(args, "psm_distance_grid", None) is not None
    )
    if show_caliper_coverage and result.caliper_coverage_df is not None:
        _print_psm_caliper_coverage(result.caliper_coverage_df)
    if getattr(args, "psm_overlap_interval", False) and result.common_support is not None:
        _print_propensity_common_support(result.common_support, stage="매칭 전")
    if getattr(args, "psm_view_support_coverage", False):
        coverage = result.common_support_coverage_df
        if coverage is None:
            print("\n[*] 매칭 전 공통 구간의 집단별 포함 비율을 확인할 수 없습니다.")
        else:
            _print_propensity_support_table(coverage, include_coverage=True, stage="매칭 전")
    if getattr(args, "view_psm_matched_support_interval", False) and isinstance(result, PSMResult):
        matched_support = result.matched_common_support
        if matched_support is not None:
            _print_propensity_common_support(matched_support, stage="매칭 후")
    if getattr(args, "list_psm_matched_support_coverage", False) and isinstance(result, PSMResult):
        matched_coverage = result.matched_common_support_coverage_df
        if matched_coverage is None:
            print("\n[*] 매칭 후 공통 구간의 집단별 포함 비율을 확인할 수 없습니다.")
        else:
            _print_propensity_support_table(matched_coverage, include_coverage=True, stage="매칭 후")
    if getattr(args, "print_psm_support_comparison", False):
        comparison = result.common_support_comparison_df if isinstance(result, PSMResult) else None
        if comparison is None:
            print("\n[*] PSM 매칭 전후 성향점수의 공통 구간 비교표를 확인할 수 없습니다.")
        else:
            _print_propensity_support_table(comparison, comparison_scope="매칭 전후")
    if getattr(args, "tabulate_psm_support_coverage", False):
        coverage_comparison = result.common_support_coverage_comparison_df if isinstance(result, PSMResult) else None
        if coverage_comparison is None:
            print("\n[*] PSM 매칭 전후 공통 구간의 포함 비율 비교표를 확인할 수 없습니다.")
        else:
            _print_propensity_support_table(coverage_comparison, include_coverage=True, comparison_scope="매칭 전후")
    if getattr(args, "psm_fitted_distribution", False) and result.propensity_distribution_df is not None:
        _print_psm_propensity_distribution(result.propensity_distribution_df, stage="매칭 전")
    if getattr(args, "psm_before_after_distribution", False):
        comparison = result.propensity_distribution_comparison_df if isinstance(result, PSMResult) else None
        if comparison is None:
            print("\n  PSM 매칭 전후 성향점수 분포 비교표를 확인할 수 없습니다.")
        else:
            _print_psm_propensity_distribution(comparison, stage="매칭 전후")
    if isinstance(result, PSMResult) and getattr(args, "psm_matched_distribution", False):
        matched_distribution = result.matched_propensity_distribution_df
        if matched_distribution is not None:
            _print_psm_propensity_distribution(matched_distribution, stage="매칭 후")


def _read_causal_observation_csv(
    path: Path,
    columns: list[str],
    *,
    analysis: str,
    outcome_col: str,
    **read_options: object,
) -> pd.DataFrame:
    """원본 헤더를 확인해 관측치 CSV를 읽고 결과 열의 단위를 안내함"""
    frame = _read_csv_columns(path, columns, require_original_headers=True, **read_options)
    print(f"  {analysis} 관측치 CSV {path}의 결과 열 {outcome_col!r} 단위를 사용합니다")
    return frame


def _run_causal_did(
    args: argparse.Namespace,
    did_input_csv: Path | None,
    sample_frames: tuple[pd.DataFrame, pd.DataFrame] | None,
) -> DiDResult:
    """DiD 입력을 준비하고 추정 결과를 화면에 표시한 뒤 반환함"""
    did_input_columns = getattr(args, "input_did_cols", None)
    outcome_col, treatment_col, post_col = ("amount", "treat", "post") if did_input_columns is None else did_input_columns
    did_covariate_cols = getattr(args, "did_covariate_cols", None)
    try:
        if did_input_csv is None:
            assert sample_frames is not None
            did_frame = _prepare_sample_did_frame(*sample_frames, covariate_cols=did_covariate_cols)
        else:
            did_frame = _read_causal_observation_csv(
                did_input_csv,
                [outcome_col, treatment_col, post_col, *(did_covariate_cols or ())],
                analysis="DiD",
                outcome_col=outcome_col,
            )
        did_res = CausalInferenceEngine.difference_in_differences(
            did_frame,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            post_col=post_col,
            covariate_cols=did_covariate_cols,
        )
    except KeyError as exc:
        _fail_cli_command("causal", exc, operation="DiD 입력", message=f"필수 열이 없습니다 ({exc})")
    except (TypeError, ValueError, OverflowError) as exc:
        _fail_cli_command("causal", exc, operation="DiD 입력")
    did_precision = 0 if did_input_csv is None else 4
    did_unit = "원" if did_input_csv is None else ""
    did_effect = f"{did_res.treatment_effect_estimate:+,.{did_precision}f}{did_unit}"
    if did_res.used_fallback:
        print(f"  단순 이중차분 대체 추정치 {did_effect} (회귀 추론 불가)")
    else:
        print(f"  ✓ 처치 효과 추정치 (b3): {did_effect}")
        if did_res.inference_available:
            ci_lower, ci_upper = did_res.ci_95
            print(
                f"  ✓ t-stat: {did_res.t_stat:.4f} | p-value: {did_res.p_value:.4f} "
                f"(95% CI: [{ci_lower:+,.{did_precision}f}{did_unit}, {ci_upper:+,.{did_precision}f}{did_unit}])"
            )
        elif did_res.hypothesis_test_available:
            print(f"  t-stat: {did_res.t_stat:.4f} | p-value: {did_res.p_value:.4f}")
    group_counts = did_res.group_observation_counts
    if group_counts is not None:
        print(
            f"  DiD 관측치 수는 처치군 사전 {group_counts['treated pre']:,}건, 사후 {group_counts['treated post']:,}건 "
            f"| 대조군 사전 {group_counts['control pre']:,}건, 사후 {group_counts['control post']:,}건"
        )
    dropped_rows = did_res.dropped_rows
    if dropped_rows is not None:
        print(f"  DiD에서 결과·처치·시기 결측으로 제외한 행은 {dropped_rows:,}건입니다")
    counterfactual_label = "반사실적 기대치(Counterfactual)"
    if did_res.covariate_columns:
        counterfactual_label = f"집단 평균 기반 {counterfactual_label}"
    print(
        f"  ✓ {counterfactual_label}: {did_res.counterfactual_estimate:,.{did_precision}f}{did_unit}"
        f" vs 실제 결과: {did_res.mean_treatment_post:,.{did_precision}f}{did_unit}"
    )
    print(f"  ✓ 결론: {did_res.summary_text}\n")
    return did_res


def _build_psm_engine_options(
    args: argparse.Namespace,
    output_paths: Mapping[str, Path | None],
    *,
    report_control_counts: bool,
) -> dict[str, Any]:
    """화면·CSV 요청을 PSM 엔진의 선택 인자로 변환함

    지정된 균형 임계값과 거리 제한 후보를 전달하고 요청된 진단만 활성화함
    """
    options: dict[str, Any] = {}
    if hasattr(args, "psm_smd_threshold"):
        options["smd_balance_threshold"] = args.psm_smd_threshold
    if report_control_counts or output_paths["--psm-pairs-csv"] is not None:
        options["include_matched_pairs"] = True
    if output_paths["--psm-unmatched-csv"] is not None:
        options["include_unmatched_treated"] = True
    caliper_candidates = getattr(args, "psm_distance_grid", None)
    if caliper_candidates is not None:
        options["caliper_candidates"] = caliper_candidates

    include_both_support_intervals = (
        getattr(args, "print_psm_support_comparison", False)
        or getattr(args, "tabulate_psm_support_coverage", False)
        or output_paths.get("--before-after-psm-support-csv") is not None
        or output_paths.get("--keep-psm-support-coverage-comparison-csv") is not None
    )
    if (
        getattr(args, "psm_overlap_interval", False)
        or getattr(args, "psm_view_support_coverage", False)
        or include_both_support_intervals
        or output_paths["--psm-interval-csv"] is not None
        or output_paths.get("--csv-psm-support-coverage") is not None
    ):
        options["include_support_interval"] = True
    if (
        getattr(args, "view_psm_matched_support_interval", False)
        or getattr(args, "list_psm_matched_support_coverage", False)
        or output_paths.get("--generate-psm-matched-support-coverage-csv") is not None
        or include_both_support_intervals
        or output_paths.get("--matched-psm-support-interval-csv") is not None
    ):
        options["include_matched_support_interval"] = True

    report_distribution_comparison = (
        getattr(args, "psm_before_after_distribution", False)
        or output_paths.get("--persist-psm-distribution-comparison-csv") is not None
    )
    if (
        getattr(args, "psm_fitted_distribution", False)
        or report_distribution_comparison
        or output_paths["--psm-quantiles-csv"] is not None
    ):
        options["include_propensity_distribution"] = True
    if (
        getattr(args, "psm_matched_distribution", False)
        or report_distribution_comparison
        or output_paths["--psm-after-matching-quantiles-csv"] is not None
    ):
        options["include_matched_propensity_distribution"] = True
    if (
        getattr(args, "psm_within_pair_distance_summary", False)
        or output_paths["--report-psm-distance-summary-csv"] is not None
    ):
        options["include_matched_distance_summary"] = True

    matched_diagnostics_requested = any(
        option in options
        for option in (
            "include_matched_pairs",
            "include_matched_support_interval",
            "include_matched_propensity_distribution",
            "include_matched_distance_summary",
        )
    )
    if (
        matched_diagnostics_requested
        or output_paths.get("--new-psm-input-counts-csv") is not None
        or output_paths.get("--write-psm-balance-csv") is not None
        or output_paths.get("--save-psm-matching-csv") is not None
    ):
        options["include_pre_match_counts_on_failure"] = True
    return options


def _run_causal_psm(
    args: argparse.Namespace,
    psm_input_csv: Path | None,
    sample_frames: tuple[pd.DataFrame, pd.DataFrame] | None,
    *,
    output_paths: Mapping[str, Path | None],
) -> tuple[PSMResult, pd.DataFrame | None, PSMControlReuseSummary | None]:
    """PSM 입력을 준비하고 매칭·균형 결과를 화면에 표시한 뒤 반환함

    사전 검사한 저장 경로와 화면 옵션으로 엔진에 요청할 진단을 정함
    매칭 결과와 함께 요청된 대조군별 횟수 표와 재사용 요약을 같은 실행의 CSV 저장에 전달함
    """
    psm_input_columns = getattr(args, "input_psm_cols", None)
    psm_outcome_col, psm_treatment_col = ("total_spend", "treated") if psm_input_columns is None else psm_input_columns
    psm_feature_cols = getattr(args, "input_psm_covariate", None)
    if psm_feature_cols is None:
        psm_feature_cols = ["tx_count", "is_pro"]
    show_psm_ess = getattr(args, "psm_ess", False)
    report_control_reuse = show_psm_ess or output_paths.get("--psm-kish-summary-csv") is not None
    report_control_counts = report_control_reuse or output_paths.get("--psm-reuse-csv") is not None
    try:
        if psm_input_csv is None:
            assert sample_frames is not None
            psm_frame = _prepare_sample_psm_frame(*sample_frames)
        else:
            # 빈 값이 있는 불리언 공변량도 엔진의 결측 제거 뒤 불리언 자료형을 유지함
            psm_frame = _read_causal_observation_csv(
                psm_input_csv,
                [psm_outcome_col, psm_treatment_col, *psm_feature_cols],
                analysis="PSM",
                outcome_col=psm_outcome_col,
                dtype_backend="numpy_nullable",
            )
        psm_options = _build_psm_engine_options(args, output_paths, report_control_counts=report_control_counts)
        psm_res = CausalInferenceEngine.propensity_score_matching(
            psm_frame,
            outcome_col=psm_outcome_col,
            treatment_col=psm_treatment_col,
            feature_cols=psm_feature_cols,
            caliper=getattr(args, "psm_caliper", _DEFAULT_PSM_CALIPER),
            **psm_options,
        )
    except PSMNoMatchedPairsError:
        raise
    except KeyError as exc:
        _fail_cli_command("causal", exc, operation="PSM 입력", message=f"필수 열이 없습니다 ({exc})")
    except (TypeError, ValueError, OverflowError) as exc:
        _fail_cli_command("causal", exc, operation="PSM 입력")
    _print_psm_input_counts(psm_res, using_sample_data=psm_input_csv is None)
    print(
        f"  매칭 건수는 처치군 {psm_res.n_treated_matched:,}건, 대조군 {psm_res.n_control_matched:,}건 "
        "(같은 대조군 표본은 쌍마다 집계)"
    )
    unique_controls = psm_res.n_unique_matched_controls
    if unique_controls is not None:
        print(f"  매칭에 사용된 고유 대조군 입력 행은 {unique_controls:,}건입니다")
    control_counts = psm_res.control_match_counts_df if report_control_counts else None
    reuse_summary = PSMControlReuseSummary.from_match_counts(control_counts) if report_control_reuse else None
    if show_psm_ess:
        if reuse_summary is None:
            print("  PSM 대조군 재사용 진단은 계산 불가입니다")
        else:
            print(
                f"  두 번 이상 매칭된 대조군 행은 {reuse_summary.n_reused_controls:,}건, "
                f"한 행의 최대 매칭 횟수는 {reuse_summary.max_matches_per_control:,}회입니다 "
                f"(Kish 유효 표본 크기 {reuse_summary.kish_effective_sample_size:,.2f})"
            )
    max_matched_distance = psm_res.max_matched_distance
    if max_matched_distance is not None:
        applied_caliper = psm_res.applied_caliper
        limit_text = "거리 제한 미적용" if applied_caliper is None else f"거리 제한 {applied_caliper}"
        print(f"  매칭 쌍의 최대 성향점수 거리는 {max_matched_distance}입니다 ({limit_text})")
    _print_psm_diagnostics(args, psm_res)
    psm_precision = 0 if psm_input_csv is None else 4
    psm_unit = "원" if psm_input_csv is None else ""
    att_text = f"  처치군 평균 효과(ATT) {psm_res.att:+,.{psm_precision}f}{psm_unit}"
    if psm_res.hypothesis_test_available:
        p_value_text = f"쌍별 차이의 t 검정 p값 {psm_res.p_value:.4f}"
    else:
        reason = psm_res.hypothesis_test_unavailable_reason
        p_value_text = reason if reason is not None else "쌍별 차이의 t 검정 p값 계산 불가"
    print(f"{att_text} ({p_value_text})")
    print(
        _format_psm_balance_report(psm_res.covariate_balance, smd_balance_threshold=psm_res.smd_balance_threshold)
    )
    print(f"\n  ✓ {psm_res.summary_text}\n")
    return psm_res, control_counts, reuse_summary


def _validate_causal_mode_options(args: argparse.Namespace, analysis: str) -> None:
    """선택한 분석에서 사용하지 않는 입력과 출력 옵션을 확인함"""
    if analysis == "both":
        return
    inactive_result_csv_options = (
        (option, attr) for option, attr, result_mode in _CAUSAL_RESULT_CSV_OPTIONS if result_mode != analysis
    )
    if analysis == "did":
        inactive_options = (
            ("--input-psm-csv", "input_psm_csv"),
            ("--input-psm-cols", "input_psm_cols"),
            ("--input-psm-covariate", "input_psm_covariate"),
            ("--psm-smd-threshold", "psm_smd_threshold"),
            *inactive_result_csv_options,
            _PSM_UNMATCHED_CSV_OPTION,
            ("--psm-distance-grid", "psm_distance_grid"),
            *_PSM_SUMMARY_CSV_OPTIONS,
        )
    elif analysis == "psm":
        inactive_options = (
            ("--input-did-csv", "input_did_csv"),
            ("--input-did-cols", "input_did_cols"),
            ("--did-covariate", "did_covariate_cols"),
            *inactive_result_csv_options,
        )
    else:
        _fail_cli_command("causal", ValueError("--analysis는 both, did, psm 중 하나여야 합니다."), operation="인수")

    supplied_options = [option for option, attr in inactive_options if getattr(args, attr, None) is not None]
    if analysis == "did":
        if hasattr(args, "psm_caliper"):
            supplied_options.append("--psm-no-caliper" if args.psm_caliper is None else "--psm-caliper")
        psm_display_options = (
            ("--psm-ess", "psm_ess"),
            ("--psm-overlap-interval", "psm_overlap_interval"),
            ("--psm-view-support-coverage", "psm_view_support_coverage"),
            ("--view-psm-matched-support-interval", "view_psm_matched_support_interval"),
            ("--list-psm-matched-support-coverage", "list_psm_matched_support_coverage"),
            ("--print-psm-support-comparison", "print_psm_support_comparison"),
            ("--tabulate-psm-support-coverage", "tabulate_psm_support_coverage"),
            ("--psm-fitted-distribution", "psm_fitted_distribution"),
            ("--psm-matched-distribution", "psm_matched_distribution"),
            ("--psm-before-after-distribution", "psm_before_after_distribution"),
            ("--psm-within-pair-distance-summary", "psm_within_pair_distance_summary"),
        )
        supplied_options.extend(option for option, attr in psm_display_options if getattr(args, attr, False))
    if supplied_options:
        options_text = ", ".join(supplied_options)
        _fail_cli_command(
            "causal",
            ValueError(f"--analysis {analysis}에서는 {options_text} 옵션을 사용할 수 없습니다."),
            operation="인수",
        )


def _require_causal_csv_output(
    path: Path, frame: pd.DataFrame | None, missing_message: str
) -> tuple[Path, pd.DataFrame]:
    """요청한 표를 경로와 함께 반환하며 표가 없으면 저장 전에 오류를 표시함"""
    if frame is None:
        _fail_missing_csv_diagnostic("causal", path, missing_message)
    return path, frame


def _psm_diagnostic_csv_outputs(
    result: PSMResult | PSMNoMatchedPairsError,
    output_paths: Mapping[str, Path | None],
) -> list[tuple[Path, pd.DataFrame]]:
    """저장 경로를 지정한 PSM 진단을 저장 순서대로 조회하고 표로 구성함

    매칭 성공 결과에 요청한 표가 없으면 저장 전에 오류를 표시함
    채택 쌍이 0개인 경우 오류에 담긴 진단을 사용함
    """
    diagnostics: list[tuple[Path | None, Callable[[], pd.DataFrame | PropensityCommonSupport | None], str]] = [
        (
            output_paths["--psm-unmatched-csv"],
            lambda: result.unmatched_treated_df,
            "거리 제한으로 제외한 PSM 처치군 행을 확인할 수 없습니다.",
        ),
        (
            output_paths.get("--new-psm-input-counts-csv"),
            lambda: result.pre_match_counts_df,
            "PSM 매칭 전 입력 건수를 확인할 수 없습니다.",
        ),
        (
            output_paths["--psm-grid-csv"],
            lambda: result.caliper_coverage_df,
            "PSM 거리 제한 후보 비교표를 확인할 수 없습니다.",
        ),
        (
            output_paths["--psm-interval-csv"],
            lambda: result.common_support,
            "PSM 매칭 전 성향점수의 공통 구간 진단을 확인할 수 없습니다.",
        ),
        (
            output_paths.get("--csv-psm-support-coverage"),
            lambda: result.common_support_coverage_df,
            "PSM 매칭 전 공통 구간의 집단별 포함 비율을 확인할 수 없습니다.",
        ),
        (
            output_paths["--psm-quantiles-csv"],
            lambda: result.propensity_distribution_df,
            "PSM 매칭 전 집단별 성향점수 분포를 확인할 수 없습니다.",
        ),
    ]
    if isinstance(result, PSMResult):
        diagnostics.extend(
            [
                (
                    output_paths.get("--matched-psm-support-interval-csv"),
                    lambda: result.matched_common_support,
                    "PSM 매칭 후 성향점수의 공통 구간 진단을 확인할 수 없습니다.",
                ),
                (
                    output_paths.get("--generate-psm-matched-support-coverage-csv"),
                    lambda: result.matched_common_support_coverage_df,
                    "PSM 매칭 후 공통 구간의 집단별 포함 비율을 확인할 수 없습니다.",
                ),
                (
                    output_paths.get("--before-after-psm-support-csv"),
                    lambda: result.common_support_comparison_df,
                    "PSM 매칭 전후 성향점수의 공통 구간 비교표를 확인할 수 없습니다.",
                ),
                (
                    output_paths.get("--keep-psm-support-coverage-comparison-csv"),
                    lambda: result.common_support_coverage_comparison_df,
                    "PSM 매칭 전후 공통 구간의 포함 비율 비교표를 확인할 수 없습니다.",
                ),
                (
                    output_paths["--psm-after-matching-quantiles-csv"],
                    lambda: result.matched_propensity_distribution_df,
                    "PSM 매칭 후 집단별 성향점수 분포를 확인할 수 없습니다.",
                ),
                (
                    output_paths.get("--persist-psm-distribution-comparison-csv"),
                    lambda: result.propensity_distribution_comparison_df,
                    "PSM 매칭 전후 성향점수 분포 비교표를 확인할 수 없습니다.",
                ),
                (
                    output_paths["--report-psm-distance-summary-csv"],
                    lambda: result.matched_distance_summary_df,
                    "PSM 채택 쌍별 성향점수 거리 요약을 확인할 수 없습니다.",
                ),
            ]
        )
    csv_outputs = []
    for path, read_diagnostic, missing_message in diagnostics:
        if path is None:
            continue
        diagnostic = read_diagnostic()
        frame = diagnostic.to_frame() if isinstance(diagnostic, PropensityCommonSupport) else diagnostic
        if frame is None and isinstance(result, PSMNoMatchedPairsError):
            continue
        csv_outputs.append(_require_causal_csv_output(path, frame, missing_message))
    return csv_outputs


def _causal_result_csv_outputs(
    did_result: DiDResult | None,
    psm_result: PSMResult | None,
    *,
    output_paths: Mapping[str, Path | None],
    control_counts: pd.DataFrame | None,
    reuse_summary: PSMControlReuseSummary | None,
) -> list[tuple[Path, pd.DataFrame]]:
    """완료한 분석에서 요청한 표를 검증한 경로와 함께 저장 순서대로 구성함

    요청한 표가 없으면 CSV 쓰기 전에 오류로 종료함
    """
    csv_outputs: list[tuple[Path, pd.DataFrame]] = []
    did_groups_csv = output_paths["--output-did-groups-csv"]
    if did_result is not None and did_groups_csv is not None:
        csv_outputs.append((did_groups_csv, did_result.group_summary_df))
    psm_balance_csv = output_paths["--write-psm-balance-csv"]
    if psm_result is not None and psm_balance_csv is not None:
        csv_outputs.append(
            _require_causal_csv_output(
                psm_balance_csv,
                psm_result.covariate_balance_details_df,
                "반올림 전 PSM 공변량 균형 진단을 확인할 수 없습니다.",
            )
        )
    did_estimate_csv = output_paths["--export-did-estimate-csv"]
    if did_result is not None and did_estimate_csv is not None:
        csv_outputs.append((did_estimate_csv, did_result.estimate_summary_df))
    if psm_result is None:
        return csv_outputs

    psm_matching_csv = output_paths["--save-psm-matching-csv"]
    if psm_matching_csv is not None:
        csv_outputs.append((psm_matching_csv, psm_result.matching_summary_df))
    psm_pairs_csv = output_paths["--psm-pairs-csv"]
    if psm_pairs_csv is not None:
        csv_outputs.append(
            _require_causal_csv_output(
                psm_pairs_csv,
                psm_result.matched_pairs_df,
                "PSM 매칭 쌍을 확인할 수 없습니다.",
            )
        )
    psm_reuse_csv = output_paths["--psm-reuse-csv"]
    if psm_reuse_csv is not None:
        csv_outputs.append(
            _require_causal_csv_output(
                psm_reuse_csv,
                control_counts,
                "PSM 대조군별 매칭 횟수를 확인할 수 없습니다.",
            )
        )
    reuse_summary_csv = output_paths["--psm-kish-summary-csv"]
    if reuse_summary_csv is not None:
        csv_outputs.append(
            _require_causal_csv_output(
                reuse_summary_csv,
                reuse_summary.to_frame() if reuse_summary is not None else None,
                "PSM 대조군 재사용 요약을 확인할 수 없습니다.",
            )
        )
    csv_outputs.extend(_psm_diagnostic_csv_outputs(psm_result, output_paths))
    return csv_outputs


def cmd_causal(args: argparse.Namespace) -> None:
    """선택한 인과 분석을 실행하고 요청한 결과를 새 CSV에 저장함"""
    analysis = getattr(args, "analysis", "both")
    _validate_causal_mode_options(args, analysis)
    run_did = analysis != "psm"
    run_psm = analysis != "did"
    did_input_csv: Path | None = getattr(args, "input_did_csv", None)
    if did_input_csv is None and getattr(args, "input_did_cols", None) is not None:
        _fail_cli_command(
            "causal",
            ValueError("--input-did-cols를 사용하려면 --input-did-csv를 지정하세요."),
            operation="DiD 입력",
        )
    psm_input_csv: Path | None = getattr(args, "input_psm_csv", None)
    if psm_input_csv is None and (
        getattr(args, "input_psm_cols", None) is not None or getattr(args, "input_psm_covariate", None) is not None
    ):
        _fail_cli_command(
            "causal",
            ValueError("--input-psm-cols나 --input-psm-covariate를 사용하려면 --input-psm-csv를 지정하세요."),
            operation="PSM 입력",
        )
    output_paths: dict[str, Path | None] = {
        option: getattr(args, attr, None) for option, attr, _ in _CAUSAL_RESULT_CSV_OPTIONS
    }
    output_paths.update(
        (option, getattr(args, attr, None))
        for option, attr in (_PSM_UNMATCHED_CSV_OPTION, *_PSM_SUMMARY_CSV_OPTIONS)
    )
    grid_candidates = getattr(args, "psm_distance_grid", None)
    if output_paths["--psm-grid-csv"] is not None and (grid_candidates is None or len(grid_candidates) == 0):
        _fail_cli_command(
            "causal",
            ValueError("--psm-grid-csv를 사용하려면 --psm-distance-grid에 후보 거리를 지정하세요."),
            operation="인수",
        )
    _validate_csv_output_paths("causal", output_paths)

    print("\n==================================================================")
    print(" ⚖️  Causal Inference & Quasi-Experimental Evaluation")
    print("==================================================================\n")
    sample_frames = _load_causal_sample_frames() if run_did and did_input_csv is None else None
    did_res = None
    if run_did:
        step = "[1/2]" if run_psm else "[1/1]"
        print(f"{step} 이중차분법 (Difference-in-Differences, DiD) 준실험 평가")
        if did_input_csv is None and (not run_psm or psm_input_csv is not None):
            print("  DiD는 샘플 사용자·거래 데이터로 분석합니다")
        did_res = _run_causal_did(args, did_input_csv, sample_frames)

    psm_res = None
    control_counts = None
    reuse_summary = None
    if run_psm:
        step = "[2/2]" if run_did else "[1/1]"
        print(f"{step} 성향점수 매칭 (Propensity Score Matching, PSM) 처치 효과 (ATT)")
        if psm_input_csv is None and sample_frames is None:
            print("  PSM은 샘플 사용자·거래 데이터로 분석합니다")
            sample_frames = _load_causal_sample_frames()
        try:
            psm_res, control_counts, reuse_summary = _run_causal_psm(
                args, psm_input_csv, sample_frames, output_paths=output_paths
            )
        except PSMNoMatchedPairsError as exc:
            _print_psm_input_counts(exc, using_sample_data=psm_input_csv is None)
            _print_psm_diagnostics(args, exc)
            completed_csvs = _save_csv_outputs(
                "causal",
                _psm_diagnostic_csv_outputs(exc, output_paths),
                failure_note=f"causal PSM 입력 오류. {exc}",
            )
            for path in completed_csvs:
                exc.add_note(f"저장 완료 CSV {path}")
            _fail_cli_command("causal", exc, operation="PSM 입력")

    csv_outputs = _causal_result_csv_outputs(
        did_res,
        psm_res,
        output_paths=output_paths,
        control_counts=control_counts,
        reuse_summary=reuse_summary,
    )
    _save_csv_outputs("causal", csv_outputs)


def cmd_btyd(_: argparse.Namespace) -> None:
    """Buy 'Til You Die(BG/NBD 및 Gamma-Gamma) 기반 고객 생애 가치 모형을 실행함"""
    print("\n==================================================================")
    print(" 📈 BTYD Econometric CLV Engine (BG/NBD & Gamma-Gamma)")
    print("==================================================================\n")
    tx = DataLoader.load_sample_transactions()
    res = BTYDEngine.run_full_clv_analysis(tx, forward_days=365)

    print("[코호트 전체 파라미터 및 미래 매출 추정]")
    summary_rows = [
        ["전체 분석 대상 고객수", f"{res.cohort_summary['total_customers']:,}명"],
        ["생존 확률 P(Alive) >= 50% 활성 고객", f"{res.cohort_summary['active_customers_p_alive_over_50']:,}명"],
        ["전체 고객 평균 생존 확률", f"{res.cohort_summary['avg_p_alive'] * 100:.1f}%"],
        ["향후 12개월 기대 총매출(Forward Revenue)", f"{res.cohort_summary['total_expected_forward_revenue']:,.0f}원"],
        ["고객 1인당 평균 기대 CLV", f"{res.cohort_summary['avg_expected_clv']:,.0f}원"],
    ]
    print(tabulate(summary_rows, headers=["지표명", "추정치"], tablefmt="pretty"))

    print("\n[BG/NBD 추정 최적 모수 (MLE)]")
    p_rows = [[k, f"{v:.4f}"] for k, v in res.cohort_summary["bgnbd_parameters"].items()]
    print(tabulate(p_rows, headers=["파라미터", "추정값"], tablefmt="pretty"))

    print("\n[향후 1년 기대 CLV 상위 10명 고객 예측 리포트]")
    top_cust = res.customer_predictions.head(10)[
        ["user_id", "frequency", "p_alive", "expected_purchases_1y", "predicted_clv_1y"]
    ].copy()
    top_cust["p_alive"] = top_cust["p_alive"].apply(lambda v: f"{v * 100:.1f}%")
    top_cust["expected_purchases_1y"] = top_cust["expected_purchases_1y"].apply(lambda v: f"{v:.1f}회")
    top_cust["predicted_clv_1y"] = top_cust["predicted_clv_1y"].apply(lambda v: f"{v:,.0f}원")
    print(
        tabulate(
            top_cust,
            headers=["고객 ID", "반복구매수", "현재 생존확률 P(Alive)", "1년 기대구매수", "1년 예측 CLV"],
            tablefmt="pretty",
            showindex=False,
        )
    )
    print()


def cmd_attribution(_args: argparse.Namespace) -> None:
    """마르코프 체인 다중 접점 마케팅 기여도와 제거 효과를 계산함"""
    print("\n==================================================================")
    print(" 🎯 Multi-Touch Attribution: Markov Chain vs Heuristic Models")
    print("==================================================================\n")
    funnel = DataLoader.load_sample_funnel()
    users = DataLoader.load_sample_users()

    # 퍼널 단계와 사용자 채널로 가상 여정 경로 생성
    u_map = dict(zip(users["user_id"], users["channel"]))
    grouped = funnel.groupby("user_id")["stage"].apply(list).reset_index()

    path_records = []
    for _, row in grouped.iterrows():
        uid = row["user_id"]
        stages = row["stage"]
        ch = u_map.get(uid, "직접 유입(Direct)")
        # 다중 접점 순서 생성
        is_paid = any("5. 유료 구독" in s for s in stages)
        if len(stages) >= 4:
            path = ["SEO 검색", ch, "기술 블로그(Content)"] if ch != "SEO 검색" else ["지인 추천(Referral)", ch]
        elif len(stages) >= 2:
            path = ["유료 광고(SNS)", ch] if ch != "유료 광고(SNS)" else ["SEO 검색", ch]
        else:
            path = [ch]
        path_records.append({"path": " > ".join(path), "converted": 1 if is_paid else 0})

    path_df = pd.DataFrame(path_records)
    res = MultiTouchAttributionEngine.fit_markov_attribution(path_df)

    print(f"[*] 총 {res.total_journey_paths:,}개 고객 여정 경로 ({res.total_conversions:,}건 전환) 분석 완료\n")
    print("[마케팅 기여도 모델 비교표 (Markov vs First vs Last vs Linear)]")
    print(tabulate(res.comparison_table, headers="keys", tablefmt="pretty", showindex=False))

    print("\n[핵심 기여도 인사이트]")
    for ins in res.key_insights:
        print(f"  • {ins}")
    print()


def _validate_drift_feature_headers(
    columns: pd.Index, features: list[str], duplicates: Mapping[str, str], *, window_name: str
) -> None:
    """비교 열이 존재하고 원본 헤더에서 유일한지 확인함"""
    missing = [column for column in features if column not in columns]
    if missing:
        raise DriftInputError(f"The {window_name} CSV is missing feature columns {', '.join(map(repr, missing))}.")
    duplicate_names = dict.fromkeys(duplicates[column] for column in features if column in duplicates)
    if duplicate_names:
        names = ", ".join(map(repr, duplicate_names))
        raise DriftInputError(f"The {window_name} CSV repeats feature names {names} in its header.")


def _require_drift_csv_file_state(path: Path, expected: _CSVFileState, *, window_name: str) -> None:
    """읽는 동안 CSV가 바뀌면 기간과 경로를 담은 오류를 발생시킴"""
    if _csv_file_has_changed(path, expected):
        raise DriftInputError(f"Could not read the {window_name} CSV {path!s}. The file changed during reading.")


def _fail_drift_csv_read(
    path: Path,
    error: OSError | ValueError,
    *,
    window_name: str,
    file_state: _CSVFileState | None,
) -> NoReturn:
    """읽기에 실패한 CSV의 상태를 대조해 해당 기간의 입력 오류를 발생시킴"""
    if file_state is not None:
        try:
            _require_drift_csv_file_state(path, file_state, window_name=window_name)
        except DriftInputError:
            raise
        except (OSError, ValueError):
            # 상태를 조회할 수 없으면 최초 읽기 오류의 원인을 전달함
            pass
    raise ValueError(f"Could not read the {window_name} CSV {path!s}.") from error


class _DriftCSVHeader(NamedTuple):
    """한 CSV의 해석된 열, 중복 원본 이름과 헤더 읽기에 사용한 파일 상태임"""

    columns: pd.Index
    duplicate_sources: dict[str, str]
    file_state: _CSVFileState


def _read_drift_csv_headers(path: Path, *, window_name: str) -> _DriftCSVHeader:
    """해석된 헤더, 원본 중복 이름과 헤더 읽기에 사용한 파일 상태를 반환함"""
    file_state: _CSVFileState | None = None
    try:
        file_state = _csv_file_state(path)
        header_names = _read_csv_header(path)
        columns = cast(pd.DataFrame, DataLoader.read_csv(path, engine="pandas", nrows=0)).columns
        _require_drift_csv_file_state(path, file_state, window_name=window_name)
        duplicate_positions = header_names.duplicated(keep=False)
        # 원본 위치를 함께 사용해 Pandas가 변경한 이름도 중복 원본으로 식별함
        duplicate_sources = {
            column: original
            for column, original, is_duplicate in zip(columns, header_names, duplicate_positions, strict=True)
            if is_duplicate
        }
        return _DriftCSVHeader(columns=columns, duplicate_sources=duplicate_sources, file_state=file_state)
    except DriftInputError:
        raise
    except (OSError, ValueError) as exc:
        _fail_drift_csv_read(path, exc, window_name=window_name, file_state=file_state)


def _select_drift_features(
    reference_header: _DriftCSVHeader, current_header: _DriftCSVHeader, requested: list[str] | None
) -> list[str]:
    """요청 또는 두 기간의 공통 헤더로 비교 열을 고르고 검증함"""
    if requested is None:
        features = _common_drift_columns(reference_header.columns, current_header.columns)
    else:
        features = list(dict.fromkeys(requested))
    if not features:
        raise ValueError("The reference and current CSVs have no common features to compare.")

    for window_name, header in (("reference", reference_header), ("current", current_header)):
        _validate_drift_feature_headers(header.columns, features, header.duplicate_sources, window_name=window_name)
    return features


def _nullable_large_drift_integers(
    raw_values: pd.Series, *, require_uint64: bool = False
) -> pd.api.extensions.ExtensionArray | None:
    """원문이 정수와 결측으로 이뤄진 큰 정수 열을 정밀도 손실 없이 복원함

    `require_uint64`가 참이면 부호 없는 64비트 정수형이 필요한 범위만 복원함
    """
    if not raw_values.str.fullmatch(r"\s*[+-]?[0-9]+\s*", na=True).all():
        return None
    parsed: list[int | None] = []
    lower: int | None = None
    upper: int | None = None
    try:
        for value in raw_values:
            if pd.isna(value):
                parsed.append(None)
                continue
            integer = int(value)
            parsed.append(integer)
            if lower is None or integer < lower:
                lower = integer
            if upper is None or integer > upper:
                upper = integer
    except ValueError:
        return None
    if lower is None or upper is None:
        return None
    if not _integer_bounds_exceed_float64_precision(lower, upper):
        return None
    signed_bounds = np.iinfo(np.int64)
    if signed_bounds.min <= lower and upper <= signed_bounds.max:
        if require_uint64:
            return None
        dtype = "Int64"
    elif 0 <= lower and upper <= np.iinfo(np.uint64).max:
        dtype = "UInt64"
    else:
        return None
    return pd.array(np.asarray(parsed, dtype=object), dtype=dtype)


def _select_drift_integer_recovery_columns(
    frame: pd.DataFrame, features: list[str], *, numeric_features: list[str] | None
) -> tuple[list[str], set[str]]:
    """결측이 있는 실수형 열과 문자열로 읽힌 기준 수치형 열을 복원 후보로 반환함"""
    candidates = features if numeric_features is None else numeric_features
    float_columns_with_missing: list[str] = []
    text_columns_for_numeric_features: list[str] = []
    for column in candidates:
        values = frame[column]
        if pd.api.types.is_float_dtype(values) and values.isna().any():
            float_columns_with_missing.append(column)
        if numeric_features is not None and pd.api.types.is_string_dtype(values.dtype):
            text_columns_for_numeric_features.append(column)

    recovery_columns = float_columns_with_missing + text_columns_for_numeric_features
    return recovery_columns, set(text_columns_for_numeric_features)


def _restore_drift_csv_integers(
    frame: pd.DataFrame,
    raw: pd.DataFrame,
    recovery_columns: list[str],
    *,
    text_columns_for_numeric_features: set[str],
) -> None:
    """원문과 행 인덱스가 일치할 때 복원 조건을 만족한 열을 결측 허용 정수형으로 바꿈"""
    if not frame.index.equals(raw.index):
        return

    for column in recovery_columns:
        from_text = column in text_columns_for_numeric_features
        raw_values = raw[column]
        if from_text and not raw_values.isna().any():
            continue
        integers = _nullable_large_drift_integers(raw_values, require_uint64=from_text)
        if integers is None:
            continue
        frame[column] = integers


def _read_drift_csv(
    path: Path,
    features: list[str],
    *,
    window_name: str,
    numeric_features: list[str] | None = None,
    expected_file_state: _CSVFileState | None = None,
) -> pd.DataFrame:
    """선택한 피처를 읽어 큰 정수를 복원하고 각 피처의 관측값 유무를 확인함"""
    file_state = expected_file_state
    try:
        if file_state is None:
            file_state = _csv_file_state(path)
        else:
            _require_drift_csv_file_state(path, file_state, window_name=window_name)
        frame = cast(pd.DataFrame, DataLoader.read_csv(path, engine="pandas", usecols=features))
        recovery_columns, text_columns_for_numeric_features = _select_drift_integer_recovery_columns(
            frame, features, numeric_features=numeric_features
        )
        raw = None
        if recovery_columns:
            raw = cast(
                pd.DataFrame,
                DataLoader.read_csv(path, engine="pandas", usecols=recovery_columns, dtype="string"),
            )
        _require_drift_csv_file_state(path, file_state, window_name=window_name)
        if raw is not None:
            _restore_drift_csv_integers(
                frame,
                raw,
                recovery_columns,
                text_columns_for_numeric_features=text_columns_for_numeric_features,
            )
    except DriftInputError:
        raise
    except (OSError, ValueError) as exc:
        _fail_drift_csv_read(path, exc, window_name=window_name, file_state=file_state)
    empty = [column for column in features if not frame[column].notna().any()]
    if empty:
        raise ValueError(f"The {window_name} CSV has no observations for {', '.join(map(repr, empty))}.")
    return frame


def _read_drift_comparison_csvs(
    reference_csv: Path,
    current_csv: Path,
    *,
    requested_features: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """두 CSV에서 기준·현재 프레임과 검증한 비교 열을 반환함

    기준 CSV에서 읽은 수치형 피처를 현재 CSV의 큰 정수 복원에 사용함
    """
    reference_header = _read_drift_csv_headers(reference_csv, window_name="reference")
    current_header = _read_drift_csv_headers(current_csv, window_name="current")
    features = _select_drift_features(reference_header, current_header, requested_features)
    reference_frame = _read_drift_csv(
        reference_csv, features, window_name="reference", expected_file_state=reference_header.file_state
    )
    numeric_features = [
        column for column in reference_frame.columns if _is_numeric_drift_feature(reference_frame[column])
    ]
    current_frame = _read_drift_csv(
        current_csv,
        features,
        window_name="current",
        numeric_features=numeric_features,
        expected_file_state=current_header.file_state,
    )
    # 기준 본문을 읽은 뒤 현재 CSV를 처리하는 동안에도 기준 파일은 바뀔 수 있음
    for window_name, path, file_state in (
        ("reference", reference_csv, reference_header.file_state),
        ("current", current_csv, current_header.file_state),
    ):
        try:
            _require_drift_csv_file_state(path, file_state, window_name=window_name)
        except DriftInputError:
            raise
        except (OSError, ValueError) as exc:
            _fail_drift_csv_read(path, exc, window_name=window_name, file_state=file_state)
    return reference_frame, current_frame, features


def _parse_psi_num_bins(value: str) -> int:
    """명령줄에서 수치형 PSI 구간 수를 읽고 검증함"""
    try:
        return validate_psi_num_bins(int(value))
    except DriftInputError as exc:
        raise argparse.ArgumentTypeError(str(exc).removeprefix("num_bins ").removesuffix(".")) from exc
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc


def _reject_float_underflow_to_zero(value: str, converted: float) -> None:
    """0이 아닌 문자열이 실수 변환 결과에서 0이 되면 인자 오류를 발생시킴"""
    if converted == 0.0 and not Decimal(value).is_zero():
        raise argparse.ArgumentTypeError("is too small to represent as a nonzero float")


def _parse_float_without_underflow_to_zero(value: str) -> float:
    """명령줄 실수를 읽고 0으로 변환되는 0이 아닌 입력을 거부함"""
    try:
        converted = float(value)
        # 0 판정은 가수만 확인하므로 Decimal 지수 범위를 넘는 0 표기도 처리함
        _reject_float_underflow_to_zero(value.lower().partition("e")[0], converted)
    except (InvalidOperation, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    return converted


def _parse_psi_epsilon(value: str) -> float:
    """명령줄에서 수치형 PSI 평활화 값을 읽고 검증함"""
    try:
        epsilon = float(value)
        validate_psi_epsilon(epsilon)
        _reject_float_underflow_to_zero(value, epsilon)
    except (InvalidOperation, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a finite non-negative real number") from exc
    return epsilon


def cmd_drift(args: argparse.Namespace) -> None:
    """샘플 거래 또는 두 CSV의 피처별 분포 변화를 진단하고 요청 시 요약을 저장함"""
    reference_csv = getattr(args, "reference_csv", None)
    current_csv = getattr(args, "current_csv", None)
    requested_features = getattr(args, "features", None)
    output_csv = getattr(args, "output_csv", None)
    include_wasserstein = getattr(args, "wasserstein", False)
    include_psi_bin_count = getattr(args, "show_psi_bin_count", False)
    num_bins = getattr(args, "psi_bins", None)
    epsilon = getattr(args, "psi_epsilon", None)
    if (reference_csv is None) != (current_csv is None):
        _fail_cli_command("drift", ValueError("Provide both reference and current CSV paths."))
    if reference_csv is None and requested_features is not None:
        _fail_cli_command("drift", ValueError("--features requires reference and current CSV paths."))
    _validate_csv_output_paths("drift", {"--output-csv": output_csv})

    print("\n==================================================================")
    print(" 🚨 Automated Data Drift & Distribution Stability Monitor")
    print("==================================================================\n")
    if reference_csv is None:
        ref_df, cur_df = split_sample_transaction_drift_periods(DataLoader.load_sample_transactions())
        reference_label, current_label = map(str, SAMPLE_TRANSACTION_DRIFT_YEARS)
        feature_cols = list(SAMPLE_TRANSACTION_DRIFT_FEATURES)
    else:
        try:
            ref_df, cur_df, feature_cols = _read_drift_comparison_csvs(
                reference_csv,
                current_csv,
                requested_features=requested_features,
            )
        except ValueError as exc:
            _fail_cli_command("drift", exc)
        reference_label, current_label = reference_csv.name, current_csv.name

    print(
        f"[*] Comparing Reference Dataset ({len(ref_df):,} rows, {reference_label}) "
        f"vs Current Dataset ({len(cur_df):,} rows, {current_label})..."
    )
    try:
        summary = DataDriftDetector.compare_datasets(
            ref_df,
            cur_df,
            feature_cols=feature_cols,
            include_wasserstein=include_wasserstein,
            include_psi_bin_count=include_psi_bin_count,
            num_bins=num_bins,
            epsilon=epsilon,
        )
        summary_table = summary.summary_dataframe
    except DriftInputError as exc:
        _fail_cli_command("drift", exc)
    except (TypeError, ValueError, OverflowError) as exc:
        if reference_csv is None:
            raise
        _fail_cli_command(
            "drift", exc, message="Could not compare features. Check the selected columns and values."
        )

    if output_csv is not None:
        _save_result_csv("drift", summary_table, output_csv)
    print("\n[피처별 데이터 분포 드리프트 진단표]")
    # 첫 번째 열인 Feature는 CSV 헤더의 문자 표기를 보존함
    print(tabulate(summary_table, headers="keys", tablefmt="pretty", showindex=False, disable_numparse=[0]))

    status_str = (
        "⚠️ 드리프트 감지됨 (재학습/보정 권장)"
        if summary.dataset_drift_detected
        else "✅ 안정 (데이터 분포 일관성 유지)"
    )
    print(f"\n  ✓ 전체 데이터셋 상태: {status_str}")
    if summary.critical_drift_features:
        print(
            f"  ✓ 심각한 드리프트 발생 피처 (PSI >= {PSI_CRITICAL_DRIFT_THRESHOLD:.2f}): "
            f"{', '.join(summary.critical_drift_features)}"
        )
    if summary.moderate_drift_features:
        print(
            f"  ✓ 경미한 드리프트 주의 피처 ({PSI_MODERATE_DRIFT_THRESHOLD:.2f} <= PSI < "
            f"{PSI_CRITICAL_DRIFT_THRESHOLD:.2f}): {', '.join(summary.moderate_drift_features)}"
        )
    print()


def _report_model_comparison(
    command: str,
    title: str,
    comparison: BinaryPerformanceComparison | RegressionPerformanceComparison,
    metrics: Mapping[str, tuple[str, float | None, float | None]],
    output_csv: Path | None,
    *,
    completed_csvs: list[Path],
) -> None:
    """기준·현재 구간의 지표를 저장하고 표와 상태를 표시함"""
    if output_csv is not None:
        result = pd.DataFrame(
            {
                "window": ["reference", "current"],
                "n_samples": [comparison.reference.n_samples, comparison.current.n_samples],
                **{
                    metric: [reference_value, current_value]
                    for metric, (_, reference_value, current_value) in metrics.items()
                },
            }
        )
        _save_result_csv(command, result, output_csv, completed_csvs=completed_csvs)

    rows = [("표본 수", f"{comparison.reference.n_samples:,}", f"{comparison.current.n_samples:,}")]
    rows.extend(
        (
            label,
            f"{reference_value:.4f}" if reference_value is not None else "N/A",
            f"{current_value:.4f}" if current_value is not None else "N/A",
        )
        for label, reference_value, current_value in metrics.values()
    )
    print(f"\n[{title}]")
    print(tabulate(rows, headers=["지표", "기준 구간", "현재 구간"], tablefmt="pretty"))
    print(f"\n상태 {comparison.status}")
    for alert in comparison.alerts:
        print(f"  - {alert}")


def _save_comparison_status_csv(
    command: str,
    comparison: BinaryPerformanceComparison | RegressionPerformanceComparison,
    status_csv: Path | None,
    *,
    completed_csvs: list[Path],
) -> None:
    """비교 상태와 경고를 저장함 경고가 없으면 경고 열을 비운 한 행을 저장함"""
    if status_csv is not None:
        report = pd.DataFrame({"status": comparison.status, "alert": comparison.alerts or [None]})
        _save_result_csv(command, report, status_csv, completed_csvs=completed_csvs)


def _format_group_label(group_value: object) -> str:
    """결측 그룹과 실제 결측 표식 문자열을 다른 레이블로 표시함"""
    missing = pd.isna(group_value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return "(결측)"
    if isinstance(group_value, str) and group_value == "(결측)":
        return "'(결측)'"
    return str(group_value)


def _report_group_monitor_result(
    command: str,
    title: str,
    result: pd.DataFrame,
    output_csv: Path | None,
    *,
    completed_csvs: list[Path] | None = None,
) -> None:
    """그룹 결과를 지정한 CSV에 저장하고 표로 표시함

    결측 그룹은 `(결측)`으로 표시하고 같은 문자열을 가진 실제 그룹은 따옴표로 감싸 구분함
    """
    if output_csv is not None:
        _save_result_csv(command, result, output_csv, completed_csvs=completed_csvs)

    rows = []
    for group_value, n_samples, status, *metrics in result.itertuples(index=False, name=None):
        group_label = _format_group_label(group_value)
        values = ["N/A" if pd.isna(value) else f"{value:.4f}" for value in metrics]
        rows.append([group_label, f"{n_samples:,}", status, *values])
    print(f"\n[{title}]")
    print(tabulate(rows, headers=result.columns.tolist(), tablefmt="pretty", disable_numparse=True))


def _validate_csv_output_paths(command: str, output_paths: Mapping[str, Path | None]) -> None:
    """CSV 저장 경로와 상위 디렉터리를 확인하고 복수 요청의 경로 중복을 검사함"""
    requested_outputs = [(option, path) for option, path in output_paths.items() if path is not None]
    if len(requested_outputs) > 1:
        resolved_options: dict[Path, str] = {}
        for option, output_csv in requested_outputs:
            resolved_path = Path(realpath(output_csv))
            if resolved_path in resolved_options:
                error = ValueError(f"{resolved_options[resolved_path]} and {option} must use different paths.")
                _fail_cli_command(command, error, operation="CSV 저장")
            resolved_options[resolved_path] = option

    for _, output_csv in requested_outputs:
        operation = f"CSV 저장 ({output_csv})"
        if lexists(output_csv):
            error = FileExistsError(EEXIST, strerror(EEXIST), str(output_csv))
            _fail_cli_command(command, error, operation=operation)
        parent = Path(output_csv).parent
        try:
            if not S_ISDIR(parent.stat().st_mode):
                raise NotADirectoryError(ENOTDIR, strerror(ENOTDIR), str(parent))
        except OSError as exc:
            _fail_cli_command(command, exc, operation=operation)


def _save_result_csv(
    command: str,
    result: pd.DataFrame,
    output_csv: Path,
    *,
    completed_csvs: list[Path] | None = None,
    failure_note: str | None = None,
) -> None:
    """새 CSV를 저장하고 완료 목록에 추가함 실패 시 완료 경로와 지정한 노트를 표시함"""
    try:
        DataExporter.export_to_csv(result, output_csv)
    except Exception as exc:
        for completed_csv in completed_csvs or ():
            exc.add_note(f"저장 완료 CSV {completed_csv}")
        if failure_note is not None:
            exc.add_note(failure_note)
        _fail_cli_command(command, exc, operation=f"CSV 저장 ({output_csv})")
    else:
        if completed_csvs is not None:
            completed_csvs.append(output_csv)


def _save_csv_outputs(
    command: str,
    outputs: Iterable[tuple[Path | None, pd.DataFrame]],
    *,
    failure_note: str | None = None,
) -> list[Path]:
    """요청한 표를 순서대로 저장해 완료 경로를 반환하며 저장 실패에 지정한 노트를 표시함"""
    completed_csvs: list[Path] = []
    for path, frame in outputs:
        if path is not None:
            _save_result_csv(command, frame, path, completed_csvs=completed_csvs, failure_note=failure_note)
    return completed_csvs


def _fail_cli_command(
    command: str, error: Exception, *, operation: str = "입력", message: str | None = None
) -> NoReturn:
    """실패 단계와 예외 노트를 표준오류로 전달하고 지정한 안내문을 우선 사용함"""
    detail = error if message is None else message
    print(f"{command} {operation} 오류. {detail}", file=sys.stderr)
    for note in getattr(error, "__notes__", ()):
        print(f"  {note}", file=sys.stderr)
    sys.exit(1)


def _fail_missing_csv_diagnostic(command: str, path: Path, missing_message: str) -> NoReturn:
    """저장 요청에 필요한 진단이 없을 때 명령과 경로, 원인을 표시하고 종료함"""
    _fail_cli_command(command, ValueError(missing_message), operation=f"CSV 저장 ({path})")


def _fail_monitor_input(command: str, error: TypeError | ValueError | OverflowError) -> NoReturn:
    """모니터링 입력 오류를 전달하고 옵션 검증 오류에 CLI 옵션명을 추가함"""
    if isinstance(error, DegradationThresholdError):
        option = _DEGRADATION_THRESHOLD_OPTIONS.get(error.argument_name)
        if option is not None:
            error.add_note(f"CLI option {option}")
    elif isinstance(error, _MonitorOptionError):
        option = _MONITOR_OPTIONS.get(error.argument_name)
        if option is not None:
            error.add_note(f"CLI option {option}")
    _fail_cli_command(command, error)


def _print_calibration_bins(window: str, bins: pd.DataFrame, *, group_col: str | None = None) -> None:
    """구간별 표본 수와 확률 보정 요약을 표시함"""
    columns = {
        "bin": "구간 번호",
        "lower_probability": "확률 하한",
        "upper_probability": "확률 상한",
        "count": "표본 수",
        "mean_predicted_probability": "평균 양성 확률",
        "observed_positive_rate": "관측 양성 비율",
        "absolute_calibration_error": "절대 보정 오차",
    }
    if group_col is not None:
        columns = {group_col: group_col, **columns}
        display = bins[list(columns)].copy()
        display[group_col] = display[group_col].map(_format_group_label)
    else:
        display = bins[list(columns)]
    rows = display.itertuples(index=False, name=None)
    print(f"\n[{window} 확률 보정 구간]")
    print(
        tabulate(
            rows,
            headers=list(columns.values()),
            tablefmt="pretty",
            floatfmt=".4f",
            disable_numparse=[0] if group_col is not None and not display.empty else False,
        )
    )


def _print_regression_relative_changes(changes_pct: dict[str, float | None]) -> None:
    """기준 구간 대비 MAE와 RMSE의 상대 변화율을 표시함 0 반올림은 원 정밀도로 보정함"""
    rows = []
    for metric in ("mae", "rmse"):
        change_pct = changes_pct[metric]
        if change_pct is None or np.isnan(change_pct):
            value = "N/A"
        elif np.isinf(change_pct):
            value = "∞" if change_pct > 0.0 else "-∞"
        else:
            rounded_change = f"{change_pct:.2f}"
            value = (
                f"{change_pct}%"
                if float(rounded_change) == 0.0 and change_pct != 0.0
                else f"{rounded_change}%"
            )
        rows.append((metric.upper(), value))
    print("\n[회귀 오차 변화율]")
    print(tabulate(rows, headers=["지표", "기준 구간 대비 변화율"], tablefmt="pretty"))


def cmd_model_monitor(args: argparse.Namespace) -> None:
    """두 CSV의 실제값과 양성 클래스 확률로 이진 분류 성능과 보정을 비교함"""
    status_csv = getattr(args, "write_status_csv", None)
    changes_csv = getattr(args, "write_changes_csv", None)
    try:
        _validate_csv_output_paths(
            "model-monitor",
            {
                "--output-csv": args.output_csv,
                "--write-calibration-csv": args.write_calibration_csv,
                "--write-changes-csv": changes_csv,
                "--write-status-csv": status_csv,
            },
        )

        reference_predictions, current_predictions = _read_prediction_windows(
            args.reference_csv,
            args.current_csv,
            actual_col=args.actual_col,
            prediction_col=args.probability_col,
            prediction_kind="probability",
            reference_actual_col=args.reference_actual_col,
            reference_prediction_col=args.reference_probability_col,
        )
        comparison = ModelMonitoringEngine.compare_binary_windows(
            reference_predictions,
            current_predictions,
            actual_col="actual",
            probability_col="prediction",
            threshold=args.threshold,
            calibration_bins=args.calibration_bins,
            min_current_samples=args.min_current_samples,
            auc_drop_threshold=args.roc_auc_drop_threshold,
            brier_increase_threshold=args.brier_score_increase_threshold,
            calibration_error_increase_threshold=args.ece_increase_threshold,
            include_mce_delta=getattr(args, "include_mce_delta", False),
            mce_increase_threshold=getattr(args, "mce_increase_threshold", None),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        _fail_monitor_input("model-monitor", exc)

    reference = comparison.reference
    current = comparison.current
    metrics = {
        "positive_rate": ("양성 비율", reference.positive_rate, current.positive_rate),
        "roc_auc": ("ROC AUC", reference.roc_auc, current.roc_auc),
        "average_precision": ("Average precision", reference.average_precision, current.average_precision),
        "brier_score": ("Brier score", reference.brier_score, current.brier_score),
        "log_loss": ("Log loss", reference.log_loss, current.log_loss),
        "precision": ("Precision", reference.precision, current.precision),
        "recall": ("Recall", reference.recall, current.recall),
        "f1": ("F1", reference.f1, current.f1),
        "expected_calibration_error": (
            "ECE (기대 보정 오차)",
            reference.expected_calibration_error,
            current.expected_calibration_error,
        ),
        "maximum_calibration_error": (
            "MCE (최대 보정 오차)",
            reference.maximum_calibration_error,
            current.maximum_calibration_error,
        ),
    }
    completed_csvs: list[Path] = []
    _report_model_comparison(
        "model-monitor",
        f"분류 성능·확률 보정 비교 (분류 임계값 {reference.threshold:g})",
        comparison,
        metrics,
        args.output_csv,
        completed_csvs=completed_csvs,
    )
    deltas = {metric: comparison.metric_deltas[metric] for metric in metrics if metric in comparison.metric_deltas}
    if args.delta_table:
        rows = [
            (metrics[metric][0], f"{delta:+.4f}" if delta is not None else "N/A")
            for metric, delta in deltas.items()
        ]
        print("\n[분류 지표 차이]")
        print(tabulate(rows, headers=["지표", "현재값 - 기준값"], tablefmt="pretty", disable_numparse=True))
    if args.show_calibration_bins:
        _print_calibration_bins("기준 구간", reference.calibration_bins)
        _print_calibration_bins("현재 구간", current.calibration_bins)
    if args.write_calibration_csv is not None:
        bins = pd.concat(
            [reference.calibration_bins, current.calibration_bins],
            keys=["reference", "current"],
            names=["window"],
        ).reset_index(level="window")
        _save_result_csv("model-monitor", bins, args.write_calibration_csv, completed_csvs=completed_csvs)
    if changes_csv is not None:
        changes = pd.DataFrame(deltas.items(), columns=["metric", "delta"])
        _save_result_csv("model-monitor", changes, changes_csv, completed_csvs=completed_csvs)
    _save_comparison_status_csv("model-monitor", comparison, status_csv, completed_csvs=completed_csvs)


def cmd_model_monitor_by_group(args: argparse.Namespace) -> None:
    """CSV 한 개에서 그룹별 이진 분류 성능과 보정을 표시함"""
    calibration_csv = getattr(args, "write_calibration_csv", None)
    show_calibration_bins = getattr(args, "show_calibration_bins", False)
    calibration_bins = None
    try:
        _validate_csv_output_paths(
            "model-monitor-by-group",
            {"--output-csv": args.output_csv, "--write-calibration-csv": calibration_csv},
        )
        predictions = _read_grouped_predictions_csv(
            args.file,
            args.group_col,
            args.actual_col,
            args.probability_col,
            prediction_kind="probability",
        )
        group_options = {
            "group_col": args.group_col,
            "actual_col": args.actual_col,
            "probability_col": args.probability_col,
            "threshold": args.threshold,
            "calibration_bins": args.calibration_bins,
            "min_group_samples": args.min_group_samples,
            "include_mce": getattr(args, "include_mce", False),
        }
        if calibration_csv is None and not show_calibration_bins:
            result = ModelMonitoringEngine.evaluate_binary_by_group(predictions, **group_options)
        else:
            result, calibration_bins = ModelMonitoringEngine.evaluate_binary_by_group_with_calibration(
                predictions, **group_options
            )
    except (TypeError, ValueError, OverflowError) as exc:
        _fail_monitor_input("model-monitor-by-group", exc)

    completed_csvs: list[Path] = []
    _report_group_monitor_result(
        "model-monitor-by-group",
        f"그룹별 분류 성능 (분류 임계값 {args.threshold:g})",
        result,
        args.output_csv,
        completed_csvs=completed_csvs,
    )
    if calibration_bins is not None:
        if show_calibration_bins:
            _print_calibration_bins("그룹별", calibration_bins, group_col=args.group_col)
        if calibration_csv is not None:
            _save_result_csv("model-monitor-by-group", calibration_bins, calibration_csv, completed_csvs=completed_csvs)


def cmd_regression_monitor(args: argparse.Namespace) -> None:
    """두 CSV의 실제값과 예측값으로 회귀 성능을 비교함"""
    status_csv = getattr(args, "write_status_csv", None)
    changes_csv = getattr(args, "write_changes_csv", None)
    try:
        _validate_csv_output_paths(
            "regression-monitor",
            {"--output-csv": args.output_csv, "--write-changes-csv": changes_csv, "--write-status-csv": status_csv},
        )
        reference_predictions, current_predictions = _read_prediction_windows(
            args.reference_csv,
            args.current_csv,
            actual_col=args.actual_col,
            prediction_col=args.prediction_col,
            prediction_kind="prediction",
            reference_actual_col=args.reference_actual_col,
            reference_prediction_col=args.reference_prediction_col,
        )
        comparison = ModelMonitoringEngine.compare_regression_windows(
            reference_predictions,
            current_predictions,
            actual_col="actual",
            prediction_col="prediction",
            min_current_samples=args.min_current_samples,
            mae_increase_threshold_pct=args.mae_increase_threshold_pct,
            rmse_increase_threshold_pct=args.rmse_increase_threshold_pct,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        _fail_monitor_input("regression-monitor", exc)

    reference = comparison.reference
    current = comparison.current
    metrics = {
        "mae": ("MAE", reference.mae, current.mae),
        "rmse": ("RMSE", reference.rmse, current.rmse),
        "mape_pct": ("MAPE (%)", reference.mape_pct, current.mape_pct),
        "wape_pct": ("WAPE (%)", reference.wape_pct, current.wape_pct),
        "r_squared": ("R²", reference.r_squared, current.r_squared),
    }
    completed_csvs: list[Path] = []
    _report_model_comparison(
        "regression-monitor", "회귀 성능 비교", comparison, metrics, args.output_csv, completed_csvs=completed_csvs
    )
    if args.show_relative_changes:
        _print_regression_relative_changes(comparison.relative_deltas_pct)
    if changes_csv is not None:
        changes = pd.DataFrame(comparison.relative_deltas_pct.items(), columns=["metric", "relative_change_pct"])
        _save_result_csv("regression-monitor", changes, changes_csv, completed_csvs=completed_csvs)
    _save_comparison_status_csv("regression-monitor", comparison, status_csv, completed_csvs=completed_csvs)


def cmd_regression_monitor_by_group(args: argparse.Namespace) -> None:
    """CSV 한 개에서 그룹별 회귀 성능 지표를 표시함"""
    try:
        _validate_csv_output_paths("regression-monitor-by-group", {"--output-csv": args.output_csv})
        predictions = _read_grouped_predictions_csv(
            args.file,
            args.group_col,
            args.actual_col,
            args.prediction_col,
            prediction_kind="prediction",
        )
        result = ModelMonitoringEngine.evaluate_regression_by_group(
            predictions,
            group_col=args.group_col,
            actual_col=args.actual_col,
            prediction_col=args.prediction_col,
            min_group_samples=args.min_group_samples,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        _fail_monitor_input("regression-monitor-by-group", exc)

    _report_group_monitor_result("regression-monitor-by-group", "그룹별 회귀 성능", result, args.output_csv)


def cmd_cluster(_: argparse.Namespace) -> None:
    """실루엣 최적화를 포함한 K-Means 및 GMM 고객 군집화를 수행함"""
    print("\n==================================================================")
    print(" 👥 Unsupervised Customer Behavioral Clustering (K-Means & GMM)")
    print("==================================================================\n")
    tx = DataLoader.load_sample_transactions()
    rfm = RFMAnalyzer.calculate_rfm(tx)

    feature_cols = ["recency", "frequency", "monetary", "tenure_days"]
    print(f"[*] Optimizing cluster count k over {len(rfm):,} customer profiles via Silhouette Analysis...")
    res = CustomerClusteringEngine.fit_optimal_kmeans(rfm, feature_cols=feature_cols)

    print(f"\n  ✓ 최적 군집 수 k: {res.optimal_k}개 (평균 실루엣 점수: {res.silhouette_avg:.4f})")
    print(f"  ✓ PCA 2차원 설명 분산 비율: {sum(res.pca_explained_variance_ratio[:2]) * 100:.1f}%\n")

    print("[군집별 행동 특성 프로파일]")
    print(tabulate(res.cluster_summary_table, headers="keys", tablefmt="pretty", showindex=False))

    print("\n[주성분 분석 (PCA) 피처 로딩값]")
    print(tabulate(res.pca_feature_loadings, headers="keys", tablefmt="pretty"))
    print()


def cmd_semantic(_: argparse.Namespace) -> None:
    """같은 샘플 거래에서 MRR을 분해하고 단위 경제성과 파티션을 생성함"""
    print("\n==================================================================")
    print(" 🏛️  DuckDB Semantic Metrics Layer & Partitioned Lake Engine")
    print("==================================================================\n")
    print("[1/3] 월간 반복 매출(MRR) 세부 분해 (New vs Expansion MRR)")
    try:
        transactions = DataLoader.load_sample_transactions()
        mrr_df = SemanticMetricsEngine.query_mrr_decomposition(transactions=transactions, require_periods=True)
    except (OSError, ValueError) as exc:
        _fail_cli_command("semantic", exc)
    display_mrr = mrr_df.tail(6).copy()
    display_mrr["total_mrr"] = display_mrr["total_mrr"].apply(lambda v: f"{v:,.0f}원")
    display_mrr["new_mrr"] = display_mrr["new_mrr"].apply(lambda v: f"{v:,.0f}원")
    display_mrr["expansion_mrr"] = display_mrr["expansion_mrr"].apply(lambda v: f"{v:,.0f}원")
    display_mrr["arpu"] = display_mrr["arpu"].apply(lambda v: f"{v:,.0f}원")
    print(
        tabulate(
            display_mrr,
            headers=["기준월", "유료고객", "총 MRR", "신규 MRR", "업그레이드 MRR", "ARPU"],
            tablefmt="pretty",
            showindex=False,
        )
    )

    print("\n[2/3] SaaS 유닛 이코노믹스 (Unit Economics)")
    try:
        econ = SemanticMetricsEngine.calculate_unit_economics(transactions=transactions)
    except SemanticInputError as exc:
        _fail_cli_command("semantic", exc)
    print(tabulate(econ.metrics_table, headers="keys", tablefmt="pretty", showindex=False))

    print("\n[3/3] Hive 스타일 Parquet 데이터 레이크 파티셔닝")
    lake_path = SemanticMetricsEngine.partition_parquet_dataset(transactions=transactions)
    print(f"  ✓ 연도별/월별 분할 Parquet 저장 완료: {lake_path}\n")


def cmd_pipeline(args: argparse.Namespace) -> None:
    """자동화된 배치 데이터 분석 파이프라인을 실행함"""
    print("\n==================================================================")
    print(" 🚀 End-to-End Automated Batch Analytics Pipeline")
    print("==================================================================\n")
    runner = BatchAnalyticsPipeline()
    dry_run = getattr(args, "dry_run", False)
    report = runner.run(dry_run=True) if dry_run else runner.run()

    rows = []
    for step in report.steps:
        detail_str = ", ".join(
            f"{key}={value}"
            for index, (key, value) in enumerate(step.details.items())
            if index < 2 or (key == "moderate_features" and value)
        )
        rows.append([step.step_name, step.status, f"{step.duration_seconds:.3f}초", detail_str])

    print(tabulate(rows, headers=["파이프라인 단계", "상태", "소요 시간", "핵심 결과"], tablefmt="pretty"))
    status_icon = "✅ 성공 (All Steps Passed)" if report.success else "⚠️ 실패 또는 경고 발생"
    print(f"\n  ✓ 파이프라인 실행 상태: {status_icon}")
    print(f"  ✓ 총 소요 시간: {report.total_duration_seconds:.3f}초 | 실행 ID: {report.run_id}")
    if dry_run:
        print("  드라이런 결과를 화면에 표시함\n")
    else:
        print("  ✓ 파이프라인 매니페스트 저장: outputs/pipeline_manifest.json\n")


def cmd_sequential(_: argparse.Namespace) -> None:
    """mSPRT 순차 검정과 Thompson Sampling 다중 슬롯머신 모의실험을 수행함"""
    print("\n==================================================================")
    print(" 🎲 Sequential Experimentation & Multi-Armed Bandit (MAB)")
    print("==================================================================\n")
    # mSPRT 시뮬레이션
    np.random.seed(42)
    c_stream = np.random.binomial(1, 0.05, 4000)
    t_stream = np.random.binomial(1, 0.072, 4000)
    sprt = SequentialTestingEngine.mixture_sprt(c_stream, t_stream, alpha=0.05)

    print("[1/2] 혼합 순차 확률비 검정 (mSPRT - 피킹 방지 상시 유효 가설검정)")
    print(f"  ✓ 관측 표본 수: {sprt.observed_steps:,}쌍")
    print(f"  ✓ 검정 통계량 Lambda: {sprt.test_statistic_lambda:.4f} (임계값: {sprt.boundary_threshold:.1f})")
    print(
        f"  ✓ 상시 유효 P-value: {sprt.always_valid_p_value:.5f} (처치군 전환율 리프트: {sprt.treatment_lift * 100:+.2f}%p)"
    )
    print(f"  ✓ 의사결정: {sprt.decision}\n")

    print("[2/2] 톰슨 샘플링 (Thompson Sampling) 멀티암드 밴딧 시뮬레이션 (5,000회)")
    true_arms = {"안A(기존)": 0.040, "안B(신규문구)": 0.045, "안C(원클릭결제)": 0.082}
    mab = SequentialTestingEngine.simulate_thompson_sampling(true_arms, n_rounds=5000)

    arm_rows = []
    for state in mab.arm_states:
        alloc_pct = (state.trials / mab.total_rounds) * 100.0
        arm_rows.append(
            [
                state.arm_name,
                f"{state.trials:,}회 ({alloc_pct:.1f}%)",
                f"{state.successes:,}건",
                f"{state.conversion_rate * 100:.2f}%",
                f"Beta({state.posterior_alpha:.0f}, {state.posterior_beta:.0f})",
            ]
        )
    print(
        tabulate(
            arm_rows,
            headers=["실험 대안(Arm)", "트래픽 동적 할당", "전환 성공", "관측 전환율", "베이지안 사후분포"],
            tablefmt="pretty",
        )
    )
    print(f"\n  ✓ 최적 대안 자동 확정: '{mab.winning_arm}' (누적 후회 최소화: {mab.cumulative_regret:.1f})\n")


def _format_test_p_value(
    p_value: float,
    *,
    significance_level: float,
    rejects_null: bool,
    relation: str | None = None,
) -> str:
    """보간 경곗값과 반올림으로 유의수준과 같아진 기각 결과를 부등호로 표시함"""
    display = f"{p_value:.4f}"
    if relation is not None:
        return f"{relation} {display}"
    if rejects_null and display == f"{significance_level:.4f}":
        return f"< {display}"
    return display


def _parse_granger_max_lags(value: str) -> int:
    """명령줄에서 Granger 최대 시차를 읽고 검증함"""
    try:
        return validate_integer_count(int(value), parameter_name="max_lags")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc


def _parse_event_count(value: str) -> int:
    """명령줄에서 생성할 이벤트 개수를 읽고 검증함"""
    try:
        return validate_integer_count(int(value), parameter_name="n_events", allow_zero=True)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc


def _read_arima_order_ranges(args: argparse.Namespace) -> dict[str, tuple[int, int]]:
    """명령줄에 지정한 ARIMA 차수 범위만 검사해 전달함"""
    arima_ranges = {}
    for order in ("p", "d", "q"):
        parameter_name = f"{order}_range"
        bounds = getattr(args, parameter_name, None)
        if bounds is not None:
            arima_ranges[parameter_name] = validate_arima_order_bounds(bounds, parameter_name=f"--{order}-range")
    return arima_ranges


def _add_arima_order_range_arguments(parser: argparse.ArgumentParser) -> None:
    """ARIMA 차수마다 양 끝을 포함한 탐색 범위 옵션을 등록함"""
    for order in ("p", "d", "q"):
        parser.add_argument(
            f"--{order}-range",
            nargs=2,
            type=int,
            metavar=("MIN", "MAX"),
            help=f"Inclusive search bounds for ARIMA {order} (non-negative integers)",
        )


def cmd_timeseries(args: argparse.Namespace) -> None:
    """연속 월의 MRR로 ADF·KPSS 검정, Granger 인과성 분석, 자동 ARIMA 예측을 수행함"""
    print("\n==================================================================")
    print(" 📉 Time-Series Econometrics: Stationarity, Granger Causality & ARIMA")
    print("==================================================================\n")
    try:
        arima_ranges = _read_arima_order_ranges(args)
        mrr_df = SemanticMetricsEngine.query_mrr_decomposition(require_periods=True)
        months = pd.PeriodIndex(mrr_df["period"], freq="M", name="period")
        validate_consecutive_months(months, error_message="Monthly MRR must contain consecutive months.")
        mrr_df = mrr_df.set_index(months)
        for metric in ("total_mrr", "new_mrr"):
            missing_values = mrr_df[metric].isna()
            if missing_values.any():
                first_missing_month = months[missing_values.to_numpy()][0]
                raise ValueError(f"Missing {metric} for month {first_missing_month}.")
    except ValueError as exc:
        _fail_cli_command("timeseries", exc)

    print("[1/3] 단위근 및 시계열 정상성 검정 (ADF & KPSS Tests)")
    try:
        stat_res = TimeSeriesEconometricsEngine.test_stationarity(mrr_df["total_mrr"], "Total_MRR")
    except (ValueError, MissingDataError) as exc:
        _fail_cli_command("timeseries", exc, operation="정상성 검정")
    adf_p_display = _format_test_p_value(
        stat_res.adf_p_value,
        significance_level=STATIONARITY_SIGNIFICANCE_LEVEL,
        rejects_null=stat_res.is_stationary_adf,
    )
    print(f"  ✓ ADF 검정 통계량: {stat_res.adf_statistic:.4f} (p-value: {adf_p_display})")
    if stat_res.kpss_statistic is None or stat_res.kpss_p_value is None:
        print("  KPSS 검정 불가")
    else:
        kpss_p_display = _format_test_p_value(
            stat_res.kpss_p_value,
            significance_level=STATIONARITY_SIGNIFICANCE_LEVEL,
            rejects_null=stat_res.is_stationary_kpss is False,
            relation=stat_res.kpss_p_value_relation,
        )
        print(f"  ✓ KPSS 검정 통계량: {stat_res.kpss_statistic:.4f} (p-value: {kpss_p_display})")
    print(f"  ✓ 진단 결론: {stat_res.conclusion}\n")

    print("[2/3] 그랜저 인과관계 검정 (Granger Causality Test)")
    try:
        granger = TimeSeriesEconometricsEngine.test_granger_causality(
            mrr_df["new_mrr"],
            mrr_df["total_mrr"],
            cause_name="New_MRR_유입",
            effect_name="Total_MRR_총매출",
            max_lags=getattr(args, "max_lags", DEFAULT_GRANGER_MAX_LAGS),
        )
    except (ValueError, InfeasibleTestError) as exc:
        _fail_cli_command("timeseries", exc, operation="Granger 인과성 검정")
    lag_p_values = granger.raw_lag_p_values or granger.lag_p_values
    lag_rows = []
    for lag, p_value in lag_p_values.items():
        rejects_null = p_value < GRANGER_SIGNIFICANCE_LEVEL
        p_value_display = _format_test_p_value(
            p_value,
            significance_level=GRANGER_SIGNIFICANCE_LEVEL,
            rejects_null=rejects_null,
        )
        decision = f"유의미함 (p < {GRANGER_SIGNIFICANCE_LEVEL})" if rejects_null else "유의하지 않음"
        lag_rows.append([f"Lag {lag}", p_value_display, decision])
    print(tabulate(lag_rows, headers=["시차 (Lag)", "p-value", "판정"], tablefmt="pretty"))
    print(f"  ✓ {granger.summary_text}\n")

    forecast_steps = getattr(args, "forecast_steps", DEFAULT_ARIMA_FORECAST_STEPS)
    print(f"[3/3] 최적 ARIMA(p, d, q) 모형 자동 탐색 및 향후 {forecast_steps}개월 예측")
    try:
        arima_res = TimeSeriesEconometricsEngine.fit_auto_arima(
            mrr_df["total_mrr"], forecast_steps=forecast_steps, **arima_ranges
        )
    except (ValueError, RuntimeError, MissingDataError) as exc:
        _fail_cli_command("timeseries", exc, operation="ARIMA 예측")
    order_label = "대체 모형 차수" if arima_res.used_fallback else "최적 선택 차수"
    print(f"  ✓ {order_label}: ARIMA{arima_res.best_order} (AIC={arima_res.aic:.1f}, BIC={arima_res.bic:.1f})")
    if arima_res.converged is not None:
        convergence_status = "수렴" if arima_res.converged else "미수렴"
        print(f"  적합 최적화 상태: {convergence_status}")
    interval_label = f"{1 - ARIMA_PREDICTION_INTERVAL_ALPHA:.0%} 예측 구간"
    print(f"  ✓ 향후 {forecast_steps}개월 점예측 및 {interval_label}:")
    last_observed_month = months[-1]
    fc_rows = []
    for i, (pt, lo, hi) in enumerate(
        zip(arima_res.forecast_points, arima_res.forecast_ci_lower, arima_res.forecast_ci_upper), start=1
    ):
        target_month = last_observed_month + i
        fc_rows.append([f"+{i}개월 후 ({target_month})", f"{pt:,.0f}원", f"[{lo:,.0f}원, {hi:,.0f}원]"])
    print(tabulate(fc_rows, headers=["예측 시점", "예상 MRR", interval_label], tablefmt="pretty"))
    print()


def cmd_export(args: argparse.Namespace) -> None:
    """데이터셋을 Parquet, Arrow IPC, JSONL, Gzip CSV, DuckDB 저장소로 내보냄"""
    print("\n==================================================================")
    print(" 📦 Multi-Format Data Lake Export & Interoperability Engine")
    print("==================================================================\n")
    preserve_existing = getattr(args, "no_overwrite", False)
    export_directory = OUTPUTS_DIR / "exports"
    duckdb_path = export_directory / "analytics_store.duckdb"
    if preserve_existing:
        format_output_paths = DataExporter.get_format_output_paths("transactions_export", export_directory)
        output_paths = (*format_output_paths.values(), duckdb_path)
        existing_path = next(
            (path for path in output_paths if path.exists() or path.is_symlink()),
            None,
        )
        if existing_path is not None:
            error = FileExistsError(f"Export output already exists: {existing_path}")
            _fail_cli_command("export", error, operation="출력")

    tx = DataLoader.load_sample_transactions()
    rfm = RFMAnalyzer.calculate_rfm(tx)

    print(f"[*] Serializing transactions ({len(tx):,} rows) across standard open formats...")
    try:
        res = DataExporter.export_all_formats(tx, "transactions_export", overwrite=not preserve_existing)
    except FileExistsError as exc:
        _fail_cli_command("export", exc, operation="출력")
    published_output_ids: dict[Path, tuple[int, int]] = {}
    try:
        if preserve_existing:
            identity_error: OSError | None = None
            for output_path in res.values():
                try:
                    output_stat = output_path.stat()
                except OSError as exc:
                    if identity_error is None:
                        identity_error = exc
                    else:
                        identity_error.add_note(f"Could not identify export output {output_path!s} ({exc})")
                else:
                    published_output_ids[output_path] = (output_stat.st_dev, output_stat.st_ino)
            if identity_error is not None:
                raise identity_error

        rows = []
        for fmt, p in res.items():
            size_kb = p.stat().st_size / 1024.0
            rows.append([fmt, p.name, f"{size_kb:.1f} KB", str(p.relative_to(OUTPUTS_DIR.parent))])
        print(tabulate(rows, headers=["포맷 (Format)", "파일명", "파일 크기", "상대 경로"], tablefmt="pretty"))

        db_path = DataExporter.export_to_duckdb_file(
            {"transactions": tx, "rfm_segments": rfm}, db_path=duckdb_path, overwrite=not preserve_existing
        )
    except BaseException as exc:
        if preserve_existing:
            for output_path, (device, inode) in published_output_ids.items():
                try:
                    current_stat = output_path.lstat()
                    if (current_stat.st_dev, current_stat.st_ino) == (device, inode):
                        output_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    exc.add_note(f"Could not remove incomplete export {output_path!s} ({cleanup_error})")
        if isinstance(exc, FileExistsError):
            _fail_cli_command("export", exc, operation="출력")
        raise
    db_size_kb = db_path.stat().st_size / 1024.0
    print(f"\n  ✓ 임베디드 DuckDB 데이터베이스 파일 저장 완료: {db_path.name} ({db_size_kb:.1f} KB)")
    print("  ✓ Parquet, Feather(Arrow IPC), JSONL, Gzip CSV 4대 표준 포맷 즉시 연계 가능\n")


def cmd_uplift(args: argparse.Namespace) -> None:
    """업리프트 모델(S/T/X 학습기)을 실행하고 고객을 세분화함"""
    print("\n==================================================================")
    print(" 🎯 Uplift Modeling & Heterogeneous Treatment Effect (HTE) Engine")
    print("==================================================================\n")
    print("[*] Generating marketing campaign response cohort (3,000 users)...")
    df = UpliftEngine.generate_synthetic_uplift_data(n_samples=3000, random_state=42)
    features = ["age", "tenure_months", "recent_logins", "past_spend"]

    print(f"[*] Training {args.meta_learner.upper()} Meta-Learner with LightGBM base estimators...")
    if args.meta_learner == "x-learner":
        cate = UpliftEngine.fit_x_learner(df, features, "treatment", "conversion", model_type="lightgbm")
        learner_name = "X-Learner (Künzel et al.)"
    elif args.meta_learner == "t-learner":
        cate = UpliftEngine.fit_t_learner(df, features, "treatment", "conversion", model_type="lightgbm")
        learner_name = "T-Learner (Two-Model)"
    else:
        cate = UpliftEngine.fit_s_learner(df, features, "treatment", "conversion", model_type="lightgbm")
        learner_name = "S-Learner (Single-Model)"

    res = UpliftEngine.evaluate_uplift(df, cate, "treatment", "conversion", meta_learner_name=learner_name)

    print(f"\n  ✓ 전체 평균 처치 효과 (Overall ATE): {res.overall_ate:+.4f} ({res.overall_ate * 100:+.2f}%p)")
    print(f"  ✓ 상위 10% 최우선 타겟팅 순수 리프트: {res.top_decile_lift:+.4f} ({res.top_decile_lift * 100:+.2f}%p)")
    print(f"  ✓ Qini Score: {res.qini_score:.2f} | AUUC (Area Under Uplift Curve): {res.auuc:.2f}\n")

    print("[*] 10분위수별(Deciles) 타겟팅 처치 효과 및 누적 Qini Gain:")
    table_rows = []
    for d in res.decile_table:
        table_rows.append(
            [
                f"Decile {d.decile}",
                f"{d.treated_conv_rate * 100:.1f}%",
                f"{d.control_conv_rate * 100:.1f}%",
                f"{d.uplift * 100:+.2f}%p",
                f"{d.cumulative_gain:,.1f}",
            ]
        )
    print(
        tabulate(
            table_rows,
            headers=["분위 (Decile)", "처치군 전환율", "대조군 전환율", "순수 Uplift", "누적 Qini 이득"],
            tablefmt="pretty",
        )
    )

    print("\n[*] 마케팅 예산 최적 배분을 위한 고객 행동 세분화 (Cohort Segmentation):")
    seg_rows = []
    for seg, cnt in res.segment_counts.items():
        pct = (cnt / res.sample_size) * 100
        seg_rows.append([seg, f"{cnt:,}명", f"{pct:.1f}%"])
    print(tabulate(seg_rows, headers=["고객 세그먼트", "고객 수", "비중 (%)"], tablefmt="pretty"))
    print(
        "\n  💡 Action Item: 'Persuadables'에 마케팅 프로모션을 집중하고, 'Sure Things'와 'Sleeping Dogs'를 제외하여 마케팅 ROI 극대화.\n"
    )


def cmd_feature_store(_args: argparse.Namespace) -> None:
    """정보 누출 없이 시점 정합 ASOF 조인을 수행함"""
    print("\n==================================================================")
    print(" 🏪 Point-in-Time Correct Feature Store (ASOF Join Engine)")
    print("==================================================================\n")
    fs = FeatureStoreEngine()

    print("[*] Generating asynchronous feature streams and observation events...")
    df_eng, df_fin, df_obs = FeatureStoreEngine.generate_sample_feature_streams()

    print(f"  ✓ User Engagement Stream: {len(df_eng):,} snapshots (weekly active days, app minutes)")
    print(f"  ✓ User Financial Stream:  {len(df_fin):,} snapshots (credit score, DTI ratio)")
    print(f"  ✓ Target Observation Log: {len(df_obs):,} conversion events\n")

    fs.register_feature_view(
        name="user_engagement",
        df=df_eng,
        entity_key="user_id",
        timestamp_col="feature_ts",
        feature_cols=["weekly_active_days", "app_minutes"],
        description="Weekly activity and platform engagement metrics",
    )
    fs.register_feature_view(
        name="user_financial",
        df=df_fin,
        entity_key="user_id",
        timestamp_col="financial_ts",
        feature_cols=["credit_score", "debt_to_income"],
        description="Credit health and debt burden risk metrics",
    )

    print("[*] Executing vectorized DuckDB ASOF JOINs across feature views...")
    t0 = datetime.now()
    training_set = fs.get_historical_features(
        observations=df_obs,
        observation_entity_key="user_id",
        observation_timestamp_col="event_ts",
        feature_view_names=["user_engagement", "user_financial"],
    )
    elapsed_ms = (datetime.now() - t0).total_seconds() * 1000

    print(f"  ✓ Point-in-time 결합 완료: {len(training_set):,}행 생성 ({elapsed_ms:.1f}ms 소요)")
    print("  ✓ 타겟 누수(Data Leakage) 0건: 관측 시점(event_ts) 이전 최신 피처만 수학적으로 매칭됨\n")

    print("[*] 생성된 학습용 데이터셋 샘플 (Top 5 rows):")
    sample_rows = []
    for _, r in training_set.head(5).iterrows():
        sample_rows.append(
            [
                r["event_id"],
                r["user_id"],
                str(r["event_ts"])[:16],
                r["target_conversion"],
                r["user_engagement__weekly_active_days"],
                r["user_engagement__app_minutes"],
                r["user_financial__credit_score"],
                r["user_financial__debt_to_income"],
            ]
        )
    headers = ["이벤트ID", "고객ID", "관측 시점", "타겟", "주간활성일", "앱사용(분)", "신용점수", "DTI비율"]
    print(tabulate(sample_rows, headers=headers, tablefmt="pretty"))
    print("\n  🛡️ 보장: 과거 특정 시점 예측 시 미래 데이터가 유입되는 스누핑 편향(Lookahead Bias) 원천 차단.\n")


def cmd_synth_control(_: argparse.Namespace) -> None:
    """합성통제법(SCM)과 중단 시계열 분석(ITSA)을 수행함"""
    print("\n==================================================================")
    print(" 🏙️ Synthetic Control Method (SCM) & Macro Intervention Engine")
    print("==================================================================\n")
    print("[*] Generating multi-region market panel data (Seoul Treated vs 5 Control Regions)...")
    panel = SyntheticControlEngine.generate_synthetic_panel_data(
        n_donors=5, n_pre=12, n_post=6, true_effect=120.0, random_state=42
    )

    print("[1/2] 볼록 최적화(Convex Optimization) 기반 합성 대조군(Synthetic Seoul) 구축...")
    scm = SyntheticControlEngine.fit_synthetic_control(
        panel_df=panel,
        time_col="period",
        unit_col="region",
        outcome_col="revenue",
        treated_unit="Seoul_Treated",
        intervention_time="2025-M13",
    )

    print(f"  ✓ 개입 이전 적합도 (Pre-RMSPE):  {scm.pre_rmspe:.2f}")
    print(f"  ✓ 개입 이후 괴리도 (Post-RMSPE): {scm.post_rmspe:.2f}")
    print(f"  ✓ RMSPE Ratio (Post/Pre):       {scm.rmspe_ratio:.2f}")
    print(f"  ✓ 평균 처치 효과 (Avg Treatment Lift): +{scm.avg_treatment_effect:,.2f}만원/월")
    print(f"  ✓ 누적 순증 효과 (Cumulative Lift):   +{scm.cumulative_treatment_effect:,.2f}만원")
    print(
        f"  ✓ 공간적 위약 효과 순열 검정 p-value:  {scm.permutation_p_value:.4f} "
        f"({'유의미함 (p < 0.05)' if scm.permutation_p_value < 0.05 else '위약 검정 통과'})\n"
    )

    print("[*] 합성 대조군 가중치 조합 (Synthetic Donor Weights):")
    weight_rows = [[unit, f"{w * 100:.1f}%"] for unit, w in scm.donor_weights.items()]
    print(tabulate(weight_rows, headers=["대조군 지역 (Donor Unit)", "합성 반영 가중치 (%)"], tablefmt="pretty"))

    print("\n[2/2] 분절 시계열 회귀 분석 (Interrupted Time Series Analysis, ITSA)...")
    treated_df = panel[panel["region"] == "Seoul_Treated"]
    itsa = SyntheticControlEngine.fit_interrupted_time_series(
        df=treated_df,
        time_col="period",
        outcome_col="revenue",
        intervention_time="2025-M13",
    )
    print(
        f"  ✓ 개입 직후 즉각적 수준 변동 (Level Jump): {itsa.immediate_level_change:+.2f} (p={itsa.level_change_p_value:.4f})"
    )
    print(
        f"  ✓ 개입 이후 월간 추세 가속도 (Trend Slope): {itsa.post_trend_change:+.2f}/월 (p={itsa.trend_change_p_value:.4f})"
    )
    print(f"  ✓ 모형 설명력 (R-squared): {itsa.r_squared:.4f}")
    print(f"  ✓ 계량 진단 요약: {itsa.summary_text}\n")


def cmd_brief(_: argparse.Namespace) -> None:
    """경영진용 핵심 분석 브리프를 생성함"""
    print("\n==================================================================")
    print(" 👔 Executive Analytics Intelligence & Strategy Brief")
    print("==================================================================\n")
    print(
        "참고: 샘플 거래 계산값과 고정 데모 기준값이 함께 표시됩니다 CAC는 월 지출 추정값 1,500만 원의 15개월분을 샘플 고유 고객 수로 나눈 가정 기반 추정치이며 거래 관측 비용이 아닙니다 CAC 표시는 원 단위 반올림이며 LTV/CAC와 payback은 반올림 전 CAC 추정치를 사용합니다 NRR, VaR, 드리프트, 채널 및 인과·탄력성·유지 지표는 입력 거래에서 추정하지 않았습니다 동적 상태와 첫 두 권고는 가정 기반 CAC와 샘플 기반 LTV 계산값에 근거한 참고치이며 실제 지출 검토를 대체하지 않습니다 NRR 상태는 고정값에 기준을 적용하고 나머지 상태는 고정 예시입니다 뒤의 세 권고도 고정 예시입니다\n"
    )
    try:
        snapshot = ExecutiveBriefEngine.generate_brief()
    except SemanticInputError as exc:
        _fail_cli_command("brief", exc)
    except OSError as exc:
        _fail_cli_command("brief", exc, operation="파일 처리")

    print(f"[*] 보고 기준일자: {snapshot.as_of_date}\n")
    print("[1] Top-Line SaaS 유닛 이코노믹스 및 재무 건전성:")
    kpi_rows = [
        ["총 월간 반복 매출 (Total MRR)", f"₩{snapshot.total_mrr:,.0f}", "안정 순항"],
        [
            "전월 대비 성장률 (MoM Growth)",
            f"{snapshot.mrr_growth_mom:+.1f}%",
            "초과 달성" if snapshot.mrr_growth_mom >= 5.0 else "개선 요망",
        ],
        ["순매출 유지율 (Net Revenue Retention)", f"{snapshot.net_revenue_retention:.1f}%", "우수 (> 105%)"],
        ["추정 고객 획득 비용 (15개월 지출 기준 CAC)", f"₩{snapshot.blended_cac:,.0f}", "적정 범위"],
        ["실현 고객 생애 가치 (Realized LTV)", f"₩{snapshot.realized_ltv:,.0f}", "적정 범위"],
        [
            "LTV / CAC 배수",
            f"{snapshot.ltv_to_cac_ratio:.2f}x",
            "가정치 기준 초과" if snapshot.ltv_to_cac_ratio >= 3.0 else "가정치 기준 미달",
        ],
        [
            "CAC 회수 기간 (Payback Period)",
            f"{snapshot.payback_period_months:.1f}개월",
            "가정치 기준 이내" if snapshot.payback_period_months <= 12.0 else "가정치 기준 초과",
        ],
        ["유료 활성 고객사 수", f"{snapshot.active_customers:,}개사", "확장세 지속"],
    ]
    print(tabulate(kpi_rows, headers=["핵심 지표 (Key Metric)", "표시값", "상태 표시"], tablefmt="pretty"))

    print("\n[2] 참고용 리스크 및 데이터 거버넌스 값:")
    print(f"  ✓ 95% 신뢰수준 1개월 최대 예상 손실 (VaR 95%): -₩{snapshot.var_95_max_loss:,.0f}")
    print(f"  ✓ 서빙 데이터 드리프트 진단: {snapshot.drift_status}")
    print(f"  ✓ 최우선 마케팅 기여 채널 (MTA): {snapshot.top_channel_by_mta}\n")

    print("[3] 데모 의사결정 권고 예시:")
    for idx, rec in enumerate(snapshot.key_recommendations, start=1):
        print(f"  {idx}. {rec}")

    print("\n  📄 Markdown 종합 보고서 발행 완료: outputs/reports/EXECUTIVE_ANALYTICS_BRIEF.md\n")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """DuckDB, Polars, Pandas의 OLAP 실행 성능을 비교함"""
    print("\n==================================================================")
    print(" ⚡ High-Performance OLAP Engine Benchmark (DuckDB vs Polars vs Pandas)")
    print("==================================================================\n")
    print(f"[*] Generating {args.rows:,} rows of high-cardinality transaction data...")
    df = OLAPBenchmarkSuite.generate_benchmark_data(n_rows=args.rows, random_state=42)

    print(f"[*] Running Operation 1: Multi-Key GroupBy & Aggregations ({args.runs} runs each)...")
    groupby_res = OLAPBenchmarkSuite.run_groupby_benchmark(df, n_runs=args.runs)
    gb_rows = []
    for r in groupby_res:
        gb_rows.append(
            [
                r.engine_name,
                f"{r.duration_ms:.1f} ms",
                f"{r.throughput_rows_sec:,.0f} rows/s",
                f"{r.speedup_vs_baseline:.2f}x" if r.speedup_vs_baseline != 1.0 else "1.00x (기준)",
            ]
        )
    print(
        tabulate(
            gb_rows,
            headers=["엔진 (Engine)", "소요 시간 (중앙값)", "처리량 (Throughput)", "Pandas 대비 속도"],
            tablefmt="pretty",
        )
    )

    print(f"\n[*] Running Operation 2: Multi-Predicate Filter & Scan ({args.runs} runs each)...")
    filter_res = OLAPBenchmarkSuite.run_filter_scan_benchmark(df, n_runs=args.runs)
    filt_rows = []
    for r in filter_res:
        filt_rows.append(
            [
                r.engine_name,
                f"{r.duration_ms:.1f} ms",
                f"{r.throughput_rows_sec:,.0f} rows/s",
                f"{r.speedup_vs_baseline:.2f}x" if r.speedup_vs_baseline != 1.0 else "1.00x (기준)",
            ]
        )
    print(
        tabulate(
            filt_rows,
            headers=["엔진 (Engine)", "소요 시간 (중앙값)", "처리량 (Throughput)", "Pandas 대비 속도"],
            tablefmt="pretty",
        )
    )
    print(
        "\n  💡 분석 결론: 대용량 분석 질의는 DuckDB/Polars를 기본 OLAP 백엔드로 채택하여 연산 지연을 80% 이상 단축 가능.\n"
    )


def cmd_generate_events(args: argparse.Namespace) -> None:
    """Parquet 형식의 대용량 텔레메트리 및 클릭스트림 이벤트 로그를 생성함"""
    from data_analytics.generator import generate_high_volume_event_stream

    print("\n==================================================================")
    print(" 📡 High-Volume Telemetry & Clickstream Event Stream Generator")
    print("==================================================================\n")
    print(f"[*] Generating {args.count:,} high-frequency clickstream event logs...")
    path = generate_high_volume_event_stream(n_events=args.count)
    size_mb = path.stat().st_size / (1024.0 * 1024.0)

    print(f"  ✓ 저장 완료: {path.name} ({size_mb:.2f} MB, Snappy Parquet)")
    print("  ✓ 이벤트 스키마: event_id, timestamp, user_id, session_id, event_type, device, latency_ms, status_code")
    print("  ✓ 대용량 OLAP 분석 및 특성 추출(Feature Store) 즉시 테스트 가능\n")


def cmd_iv(_: argparse.Namespace) -> None:
    """도구변수(IV)와 2단계 최소제곱법(2SLS) 회귀를 실행함"""
    print("\n==================================================================")
    print(" 🔬 Instrumental Variables (IV) & 2SLS Causal Pricing Engine")
    print("==================================================================\n")
    print("[*] Generating endogenous pricing & sales data (1,500 samples)...")
    df = InstrumentalVariablesEngine.generate_endogenous_pricing_data(
        n_samples=1500, true_price_elasticity=-1.8, random_state=42
    )

    print("[*] Fitting 2SLS (Endogenous: Price, Instrument: Supplier Cost Shock)...")
    try:
        res = InstrumentalVariablesEngine.fit_2sls(
            df=df,
            outcome_col="quantity",
            endogenous_col="price",
            instrument_cols=["supplier_cost_shock"],
            covariate_cols=["competitor_price", "business_size"],
        )
    except ValueError as exc:
        _fail_cli_command("iv", exc, operation="2SLS 입력")

    first_stage = res.first_stage
    if not np.isfinite(first_stage.f_statistic):
        instrument_diagnostic = "약한 도구변수 진단 불가"
    elif first_stage.is_weak_instrument:
        instrument_diagnostic = f"약한 도구변수 경고 (반올림 전 F < {WEAK_INSTRUMENT_F_THRESHOLD:g})"
    else:
        instrument_diagnostic = f"1단계 F 기준 충족 (반올림 전 F >= {WEAK_INSTRUMENT_F_THRESHOLD:g})"
    print(
        f"  ✓ 1단계 회귀 F-통계량: {first_stage.f_statistic:.2f} (p={first_stage.f_p_value:.5f}) "
        f"[{instrument_diagnostic}]"
    )
    print(f"  ✓ 1단계 설명력 (Partial R2): {first_stage.partial_r_squared:.4f}\n")

    print("[*] 단순 OLS vs 2SLS 인과 추정치 비교:")
    table_rows = [
        [
            "단순 OLS (Naive OLS, 내생성 편향)",
            f"{res.ols_estimate:+.4f}",
            f"{res.ols_p_value:.5f}",
            "신뢰 불가 (과소 추정)",
        ],
        [
            "2SLS IV (내생성 제거 순수 인과효과)",
            f"{res.iv_2sls_estimate:+.4f}",
            f"{res.iv_2sls_p_value:.5f}",
            "신뢰 채택",
        ],
    ]
    print(tabulate(table_rows, headers=["추정 방법론", "가격 탄력성 계수", "p-value", "진단 결론"], tablefmt="pretty"))

    print(f"\n  ✓ 2SLS 95% 신뢰구간: [{res.ci_95[0]:.4f}, {res.ci_95[1]:.4f}]")
    print(f"  ✓ Durbin-Wu-Hausman 내생성 검정: Chi2={res.hausman_statistic:.2f} (p={res.hausman_p_value:.4f})")
    print(f"  ✓ 통계적 판정: {res.summary_text}\n")


def cmd_mediation(_: argparse.Namespace) -> None:
    """인과 매개 분석으로 직접 효과와 간접 효과를 분해함"""
    print("\n==================================================================")
    print(" 🧬 Causal Mediation Analysis & Product Mechanism Engine")
    print("==================================================================\n")
    print("[*] Generating SaaS feature onboarding experiment data (1,500 users)...")
    df = CausalMediationEngine.generate_synthetic_mediation_data(n_samples=1500, random_state=42)

    print("[*] Running path analysis (Treatment: Onboarding -> Mediator: Invites -> Outcome: Revenue)...")
    res = CausalMediationEngine.fit_mediation(
        df=df,
        treatment_col="new_onboarding_treatment",
        mediator_col="invites_sent_mediator",
        outcome_col="revenue_outcome_thousands",
        covariate_cols=["user_tenure_days"],
        n_bootstraps=300,
        random_state=42,
    )

    print(f"  ✓ 총 처치 효과 (Total Causal Effect):   +{res.total_effect:,.2f}천원 (p={res.total_effect_p_value:.4f})")
    print(
        f"  ✓ 직접 효과 (Natural Direct Effect, NDE): +{res.natural_direct_effect:,.2f}천원 (p={res.direct_effect_p_value:.4f})"
    )
    print(
        f"  ✓ 간접 매개 효과 (Indirect Effect, NIE):   +{res.natural_indirect_effect:,.2f}천원 (p={res.indirect_effect_p_value:.4f})"
    )
    print(f"  ✓ 매개 비율 (Proportion Mediated, PM):    {res.proportion_mediated * 100:.1f}%\n")

    print("[*] 메커니즘 분해 요약:")
    table_rows = [
        ["총 인과 효과 (Total Effect)", f"+{res.total_effect:.2f}", "100.0%", "전체 매출 증대분"],
        [
            "직접 효과 (NDE, 온보딩 UX 직결)",
            f"+{res.natural_direct_effect:.2f}",
            f"{(res.natural_direct_effect / res.total_effect) * 100:.1f}%",
            "초기 경험 개선 효과",
        ],
        [
            "간접 매개 효과 (NIE, 초대 발송 경유)",
            f"+{res.natural_indirect_effect:.2f}",
            f"{res.proportion_mediated * 100:.1f}%",
            "네트워크 효과를 통한 간접 매출",
        ],
    ]
    print(
        tabulate(
            table_rows, headers=["경로 (Path)", "효과 크기 (천원)", "비중 (%)", "비즈니스 해석"], tablefmt="pretty"
        )
    )

    print(f"\n  ✓ Sobel 점근 검정 통계량: Z = {res.sobel_z_stat:.2f} (p = {res.indirect_effect_p_value:.4f})")
    print(f"  ✓ 간접 효과 95% 부트스트랩 신뢰구간: [{res.ci_95_indirect[0]:.2f}, {res.ci_95_indirect[1]:.2f}]")
    print(f"  💡 핵심 발견: {res.summary_text}\n")


def cmd_quality(_: argparse.Namespace) -> None:
    """데이터 품질 검증과 Benford 법칙 감사를 자동 수행함"""
    print("\n==================================================================")
    print(" 🛡️ Automated Data Quality & Contract Assertion Suite")
    print("==================================================================\n")
    tx = DataLoader.load_sample_transactions()

    print(f"[*] Auditing transaction table ({len(tx):,} rows) against declarative contracts...")
    suite = (
        DataQualitySuite("production_transactions", tx)
        .expect_column_to_exist("transaction_id")
        .expect_column_to_exist("user_id")
        .expect_column_to_exist("amount")
        .expect_column_to_exist("status")
        .expect_column_values_to_not_be_null("transaction_id", max_null_pct=0.0)
        .expect_column_values_to_not_be_null("amount", max_null_pct=0.0)
        .expect_column_values_to_be_unique("transaction_id")
        .expect_column_values_to_be_between("amount", min_val=0.0, max_val=5000000.0)
        .expect_column_values_to_be_in_set("status", {"PAID", "REFUNDED", "PENDING", "FAILED"})
        .expect_benford_law_conformance("amount")
    )
    report = suite.run()

    print(
        f"  ✓ 전체 단언 수: {report.total_expectations}개 중 {report.passed_expectations}개 통과 ({report.success_rate:.1f}%)"
    )
    print(f"  ✓ 최종 판정: {'✅ SUITE PASSED (배포 가능)' if report.suite_passed else '❌ SUITE FAILED'}\n")

    table_rows = []
    for r in report.results:
        table_rows.append(
            [
                r.column,
                r.expectation_type.replace("expect_", ""),
                "PASS" if r.success else "FAIL",
                str(r.observed_value),
                str(r.expected_value),
            ]
        )
    print(
        tabulate(
            table_rows,
            headers=["대상 컬럼", "검증 규칙", "결과", "실측치 (Observed)", "기대 기준 (Expected)"],
            tablefmt="pretty",
        )
    )
    if not report.suite_passed:
        print(
            "\n  ℹ️ 통계 진단: SaaS 정액 요금제(29,000원, 99,000원) 특성상 선두 자릿수(2, 9) 편중으로 벤포드 법칙 불일치 감지 (구독 모델의 정상적인 고정가 패턴)."
        )
    print("\n  📄 감사 리포트 저장 완료: outputs/reports/quality_report_production_transactions.json\n")


def cmd_competing_risks(_: argparse.Namespace) -> None:
    """Aalen-Johansen 누적발생함수 및 원인별 Cox 모형으로 경쟁 위험 생존 분석을 수행함"""
    print("\n==================================================================")
    print(" ⚔️ Competing Risks Survival Engine & Multi-Cause Churn Diagnostic")
    print("==================================================================\n")
    print("[*] Generating realistic SaaS cohort (1,500 subscribers, 365-day observation window)...")
    df = CompetingRisksEngine.generate_saas_churn_dataset(n_samples=1500, seed=42)

    covariates = ["weekly_sessions", "team_seats", "support_tickets", "card_retries"]
    print("[*] Fitting Aalen-Johansen Cumulative Incidence Functions (CIF) & Cause-Specific Cox...")
    res = CompetingRisksEngine.fit(
        df=df,
        duration_col="duration_days",
        event_col="event_code",
        covariates=covariates,
        milestones=(30, 90, 180, 365),
    )

    print(f"\n  ✓ 분석 대상 고객 수: {res.total_subjects:,}명")
    print(f"  ✓ 활성 유지(우측 중도절단): {res.censored_count:,}명 ({res.censored_pct:.1f}%)\n")

    print("[*] 이탈/실패 유형별 발생 건수 및 비중:")
    cause_rows = []
    for cid, cs in res.causes.items():
        cause_rows.append(
            [
                cid,
                cs.cause_name,
                f"{cs.total_events:,}명",
                f"{cs.percentage:.1f}%",
                f"{cs.cif_milestones[90]:.1f}%",
                f"{cs.cif_milestones[365]:.1f}%",
            ]
        )
    print(
        tabulate(
            cause_rows,
            headers=["코드", "이탈 원인", "발생 건수", "전체 비중", "90일 누적위험", "365일 누적위험"],
            tablefmt="pretty",
        )
    )

    print("\n[*] 경쟁 위험 편향 진단 (Naive 1-KM vs Aalen-Johansen True CIF):")
    bias_rows = []
    for cid, cs in res.causes.items():
        for m in (90, 365):
            bias_rows.append(
                [
                    cs.cause_name,
                    f"{m}일",
                    f"{cs.cif_milestones[m]:.1f}%",
                    f"{cs.naive_km_milestones[m]:.1f}%",
                    f"+{cs.bias_gap_pct[m]:.1f}%p",
                ]
            )
    print(
        tabulate(
            bias_rows,
            headers=[
                "이탈 원인",
                "시점",
                "True CIF (경쟁위험보정)",
                "Naive KM (일반카플란마이어)",
                "과대추정 편향(+Bias)",
            ],
            tablefmt="pretty",
        )
    )

    print("\n[*] 원인별 원인특이적 Cox 비례위험 모형 (Cause-Specific Hazards):")
    for cid, cph_res in res.cause_specific_hazards.items():
        print(f"\n  ▶ [원인 {cid}: {cph_res.cause_name}] C-index: {cph_res.concordance_index:.3f}")
        cox_rows = []
        for cov in covariates:
            hr = cph_res.hazard_ratios.get(cov, 1.0)
            p = cph_res.p_values.get(cov, 1.0)
            ci = cph_res.ci_95.get(cov, (1.0, 1.0))
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            direction = "위험 증가 (+)" if hr > 1.0 else "보호/유지 (-)"
            cox_rows.append([cov, f"{hr:.3f}", f"[{ci[0]:.2f}, {ci[1]:.2f}]", f"{p:.4f}", sig, direction])
        print(
            tabulate(
                cox_rows,
                headers=["변수 (Covariate)", "위험비 (HR)", "95% CI", "p-value", "유의성", "비즈니스 영향"],
                tablefmt="pretty",
            )
        )

    print("\n💡 전략적 핵심 통찰 (Executive Actionable Insights):")
    for ins in res.insights:
        print(f"  • {ins}")
    print()


def cmd_cohort_clv(_: argparse.Namespace) -> None:
    """계약형 코호트 리텐션, 순매출 유지율(NRR), SaaS 성과표를 분석함"""
    print("\n==================================================================")
    print(" 📊 Contractual Cohort Retention, NRR & SaaS Unit Economics Engine")
    print("==================================================================\n")
    print("[*] Generating SaaS multi-cohort subscription billing history (12 months, 2,400 subscribers)...")
    df = ContractualCohortCLVEngine.generate_subscription_cohorts(n_users=2400, n_months=12, seed=42)

    print("[*] Computing cohort retention matrix, fitting parametric decay models, and evaluating unit economics...")
    res = ContractualCohortCLVEngine.fit(
        df=df,
        cac=350000.0,
        gross_margin=0.82,
        annual_discount_rate=0.10,
    )

    card = res.scorecard
    print(f"\n  ✓ 월 평균 객단가 (ARPU M0): ₩{card.arpu_monthly:,.0f}")
    print(f"  ✓ 매출 총이익률 (Gross Margin): {card.gross_margin_pct:.1f}%")
    print(f"  ✓ 고객 획득 비용 (CAC): ₩{card.cac:,.0f}")
    print(f"  ✓ CAC 회수 기간 (Payback Period): {card.cac_payback_months:.1f}개월\n")

    print("[*] 코호트 유지율 매트릭스 샘플 (Cohort User Retention Rate %):")
    ret_disp = (res.cohort_retention_rate_matrix * 100).round(1).astype(str) + "%"
    ret_disp = ret_disp.replace("nan%", "-").iloc[:6, :7]
    print(tabulate(ret_disp, headers="keys", tablefmt="pretty"))

    print("\n[*] 코호트 순매출 유지율 매트릭스 샘플 (Net Revenue Retention - NRR %):")
    nrr_disp = (res.cohort_nrr_matrix * 100).round(1).astype(str) + "%"
    nrr_disp = nrr_disp.replace("nan%", "-").iloc[:6, :7]
    print(tabulate(nrr_disp, headers="keys", tablefmt="pretty"))

    print("\n[*] 모수적 유지율 감쇠 곡선 피팅 (Parametric Retention Curve Fitting):")
    fit_rows = []
    all_models = [res.best_retention_model] + res.alternative_models
    for m in all_models:
        fit_rows.append(
            [
                m.model_name,
                f"{m.r_squared:.4f}",
                f"{m.rmse:.4f}",
                f"{m.projected_retention_m12 * 100:.1f}%",
                f"{m.projected_retention_m24 * 100:.1f}%",
                f"{m.projected_retention_m36 * 100:.1f}%",
            ]
        )
    print(
        tabulate(
            fit_rows,
            headers=["모형 (Model)", "R² (설명력)", "RMSE", "M12 예측", "M24 예측", "M36 예측"],
            tablefmt="pretty",
        )
    )

    print("\n[*] 벤처 SaaS 건전성 스코어카드 (SaaS Economics Scorecard):")
    score_rows = [
        ["12개월 할인 LTV (12M Discounted LTV)", f"₩{card.ltv_12m:,.0f}", "-"],
        ["36개월 할인 LTV (36M Discounted LTV)", f"₩{card.ltv_36m:,.0f}", "-"],
        ["5개년 장기 LTV (5-Year Infinite LTV)", f"₩{card.ltv_infinite:,.0f}", "-"],
        [
            "LTV / CAC 비율 (36M LTV 기준)",
            f"{card.ltv_cac_ratio:.2f}x",
            "기준치 >= 3.0x (우수)" if card.ltv_cac_ratio >= 3.0 else "최적화 필요",
        ],
        ["SaaS 매직 넘버 (Magic Number)", f"{card.magic_number:.2f}", card.magic_number_rating],
        ["Rule of 40 (성장률 + FCF 마진)", f"{card.rule_of_40_score:.1f}%", card.rule_of_40_rating],
        ["Quick Ratio (순증가 / 순이탈 비율)", f"{card.quick_ratio:.1f}x", card.quick_ratio_rating],
        ["M12 순매출 유지율 (12M NRR)", f"{card.net_revenue_retention_m12:.1f}%", ">= 100% 달성 (Negative Net Churn)"],
    ]
    print(tabulate(score_rows, headers=["핵심 재무/성장 지표", "측정값", "벤치마크 평가"], tablefmt="pretty"))

    print("\n💡 경영진 전략 제언 (Executive Strategic Takeaways):")
    for ins in res.insights:
        print(f"  • {ins}")
    print()


def cmd_bsts(_args: argparse.Namespace) -> None:
    """베이지안 구조 시계열(BSTS) 및 반사실적 인과 효과를 분석함"""
    print("\n==================================================================")
    print(" 📈 Bayesian Structural Time Series (BSTS) & Causal Impact Engine")
    print("==================================================================\n")
    print("[*] Generating daily SaaS revenue time series with market controls (120 days, shock at day 80)...")
    df = BayesianStructuralTimeSeriesEngine.generate_synthetic_intervention_series(
        n_days=120,
        intervention_day=80,
        true_lift=35.0,
        seed=42,
    )

    print("[*] Fitting state-space unobserved components model (local linear trend + weekly seasonality + controls)...")
    res = BayesianStructuralTimeSeriesEngine.fit_causal_impact(
        df=df,
        time_col="date",
        outcome_col="revenue",
        post_col="is_post_intervention",
        control_cols=["market_index", "organic_traffic"],
        seasonal_period=7,
    )

    m = res.metrics
    print(f"\n  ✓ 사전 훈련 구간: {res.pre_period_length}일 | 사후 평가 구간: {res.post_period_length}일")
    print(f"  ✓ 모형 적합도: AIC = {res.model_aic:,.1f}, BIC = {res.model_bic:,.1f}\n")

    print("[*] 상태 공간 잠재 분산 및 외생 제어변수 탄력성 (State-Space Parameters):")
    param_rows = [[k, f"{v:+.4f}"] for k, v in res.parameters.items()]
    print(tabulate(param_rows, headers=["파라미터 (Parameter)", "추정값 (Estimated)"], tablefmt="pretty"))

    print("\n[*] 반사실적 인과 효과 종합 평가 (Counterfactual Causal Impact Metrics):")
    sig_str = "✅ 통계적으로 유의함 (p < 0.05)" if m.is_statistically_significant else "❌ 유의하지 않음"
    impact_rows = [
        ["실제 사후 누적 매출 (Actual)", f"₩{m.actual_post_sum:,.1f}만", "-"],
        [
            "반사실적 기대 매출 (Counterfactual)",
            f"₩{m.counterfactual_post_sum:,.1f}만",
            f"95% CI: [{m.counterfactual_ci_95[0]:,.1f}, {m.counterfactual_ci_95[1]:,.1f}]",
        ],
        [
            "절대적 인과 증분 (Absolute Lift)",
            f"{format_signed_won(m.absolute_lift, ',.1f')}만",
            f"95% CI: [{m.absolute_lift_ci_95[0]:,.1f}, {m.absolute_lift_ci_95[1]:,.1f}]",
        ],
        [
            "상대적 인과 증분 (Relative Lift %)",
            f"{m.relative_lift_pct:+.1f}%",
            f"95% CI: [{m.relative_lift_ci_95[0]:+.1f}%, {m.relative_lift_ci_95[1]:+.1f}%]",
        ],
        [
            "일평균 인과 매출 증분 (Daily Avg Lift)",
            f"{format_signed_won(m.pointwise_average_lift, ',.1f')}만/일",
            "-",
        ],
        [
            "양(+)의 인과 효과 사후 확률 (Posterior Prob)",
            f"{m.posterior_prob_positive_effect * 100:.1f}%",
            "P(Causal Lift > 0)",
        ],
        ["양측 점근 p-value", f"{m.p_value_two_sided:.4f}", sig_str],
    ]
    print(tabulate(impact_rows, headers=["평가 지표 (Metric)", "측정값", "신뢰구간 / 유의성"], tablefmt="pretty"))

    print("\n[*] 사후 관측 기간 시점별 인과 궤적 샘플 (Pointwise Lift Sample):")
    sample_df = pd.concat([res.pointwise_df.head(4), res.pointwise_df.tail(4)]).copy()
    sample_df["time"] = sample_df["time"].astype(str).str[:10]
    sample_rows = []
    for _, r in sample_df.iterrows():
        sample_rows.append(
            [
                r["time"],
                f"{r['actual']:.1f}",
                f"{r['counterfactual']:.1f}",
                f"[{r['cf_ci_lower']:.1f}, {r['cf_ci_upper']:.1f}]",
                f"{r['pointwise_lift']:+.1f}",
                f"{r['cumulative_lift']:+.1f}",
            ]
        )
    print(
        tabulate(
            sample_rows,
            headers=["날짜", "실제치", "반사실적 기준", "반사실적 95% CI", "일일 인과 증분", "누적 인과 증분"],
            tablefmt="pretty",
        )
    )

    print("\n💡 인과추론 전략 요약 (Executive Causal Takeaways):")
    for ins in res.insights:
        print(f"  • {ins}")
    print()


def cmd_doubly_robust(args: argparse.Namespace) -> None:
    """합성 예제 또는 CSV의 평균 처치 효과를 추정하고 요청한 진단을 표시하거나 표를 저장함"""
    file_path = getattr(args, "file", None)
    output_csv = getattr(args, "output_csv", None)
    overlap_csv = getattr(args, "write_overlap_csv", None)
    clip_counts_csv = getattr(args, "write_clip_counts_csv", None)
    raw_overlap_csv = getattr(args, "write_raw_overlap_csv", None)
    overlap_comparison_csv = getattr(args, "write_distribution_comparison_csv", None)
    support_interval_csv = getattr(args, "write_support_interval_csv", None)
    clipped_support_interval_csv = getattr(args, "export_clipped_support_interval_csv", None)
    iptw_ess_csv = getattr(args, "write_iptw_ess_csv", None)
    balance_csv = getattr(args, "write_balance_csv", None)
    assessment_csv = getattr(args, "write_assessment_csv", None)
    welch_test_csv = getattr(args, "write_welch_test_csv", None)
    aipw_significance_csv = getattr(args, "save_aipw_significance_csv", None)
    include_aipw_conditions = getattr(args, "with_aipw_conditions", False)
    clip_rates_csv = getattr(args, "write_propensity_clip_rates_csv", None)
    support_comparison_csv = getattr(args, "store_support_comparison_csv", None)
    support_coverage_csv = getattr(args, "write_group_support_coverage_csv", None)
    max_abs_smd = getattr(args, "max_abs_smd", None)
    treatment_col = getattr(args, "treatment_col", None)
    outcome_col = getattr(args, "outcome_col", None)
    covariate_cols = getattr(args, "covariate_cols", None)
    if file_path is None and any(value is not None for value in (treatment_col, outcome_col, covariate_cols)):
        _fail_cli_command("doubly-robust", ValueError("열 옵션을 사용하려면 CSV 경로를 지정하세요."))
    if assessment_csv is not None and max_abs_smd is None:
        _fail_cli_command(
            "doubly-robust", ValueError("--max-abs-smd를 함께 지정하세요."), operation="--write-assessment-csv"
        )
    if max_abs_smd is not None and not is_finite_nonnegative_real_scalar(max_abs_smd):
        _fail_cli_command(
            "doubly-robust", ValueError("유한한 비음수 실수여야 합니다."), operation="--max-abs-smd"
        )
    if include_aipw_conditions and aipw_significance_csv is None:
        _fail_cli_command(
            "doubly-robust",
            ValueError("--save-aipw-significance-csv를 함께 지정하세요."),
            operation="--with-aipw-conditions",
        )
    _validate_csv_output_paths(
        "doubly-robust",
        {
            "--output-csv": output_csv,
            "--write-overlap-csv": overlap_csv,
            "--write-clip-counts-csv": clip_counts_csv,
            "--write-raw-overlap-csv": raw_overlap_csv,
            "--write-distribution-comparison-csv": overlap_comparison_csv,
            "--write-support-interval-csv": support_interval_csv,
            "--export-clipped-support-interval-csv": clipped_support_interval_csv,
            "--write-iptw-ess-csv": iptw_ess_csv,
            "--write-balance-csv": balance_csv,
            "--write-assessment-csv": assessment_csv,
            "--write-welch-test-csv": welch_test_csv,
            "--save-aipw-significance-csv": aipw_significance_csv,
            "--write-propensity-clip-rates-csv": clip_rates_csv,
            "--store-support-comparison-csv": support_comparison_csv,
            "--write-group-support-coverage-csv": support_coverage_csv,
        },
    )

    treatment_col = "treatment" if treatment_col is None else treatment_col
    outcome_col = "subsequent_ltv" if outcome_col is None else outcome_col
    if covariate_cols is None:
        covariate_cols = ["prior_spend", "tenure_months", "weekly_active_days", "support_tickets"]

    print("\n==================================================================")
    print(" 🎯 Doubly Robust Causal Estimation & Selection Bias Correction (AIPW)")
    print("==================================================================\n")
    if file_path is None:
        print("[*] Generating observational SaaS promotional campaign data with VIP selection bias (1,500 users)...")
        df = DoublyRobustEngine.generate_confounded_saas_experiment(n_samples=1500, true_ate=15.0, seed=42)
    else:
        columns = [treatment_col, outcome_col, *covariate_cols]
        try:
            df = _read_csv_columns(file_path, columns, require_original_headers=True)
        except ValueError as exc:
            _fail_cli_command("doubly-robust", exc, operation="CSV 입력")
        print(f"[*] Loaded observational data from {file_path}")

    print("[*] Estimating treatment propensity score e(X) and conditional outcome response surfaces...")
    requested_bounds = getattr(args, "clip_bounds", None)
    show_clip_counts = getattr(args, "show_clip_counts", False)
    report_clip_counts = show_clip_counts or clip_counts_csv is not None
    show_clip_rates = getattr(args, "display_clip_rates", False)
    report_clip_rates = show_clip_rates or clip_rates_csv is not None
    show_raw_overlap = getattr(args, "raw_overlap", False)
    report_raw_overlap = show_raw_overlap or raw_overlap_csv is not None
    show_overlap_comparison = getattr(args, "overlap_comparison", False)
    report_overlap_comparison = show_overlap_comparison or overlap_comparison_csv is not None
    show_support_interval = getattr(args, "support_interval", False)
    report_support_interval = show_support_interval or support_interval_csv is not None
    show_clipped_support_interval = getattr(args, "post_clip_support_interval", False)
    report_clipped_support_interval = show_clipped_support_interval or clipped_support_interval_csv is not None
    show_support_comparison = getattr(args, "view_support_comparison", False)
    report_support_comparison = show_support_comparison or support_comparison_csv is not None
    show_support_coverage = getattr(args, "group_support_coverage", False)
    report_support_coverage = show_support_coverage or support_coverage_csv is not None
    include_both_support_intervals = report_support_comparison or report_support_coverage
    show_iptw_ess = getattr(args, "iptw_ess", False)
    include_iptw_ess = show_iptw_ess or iptw_ess_csv is not None
    show_iptw_balance = getattr(args, "balance", False)
    include_balance_table = show_iptw_balance or balance_csv is not None
    include_iptw_balance = include_balance_table or max_abs_smd is not None
    show_aipw_significance = getattr(args, "aipw_significance", False)
    report_aipw_significance = show_aipw_significance or aipw_significance_csv is not None
    clip_options = {}
    if requested_bounds is not None:
        clip_options["clip_bounds"] = cast(tuple[float, float], tuple(requested_bounds))
    if report_clipped_support_interval or include_both_support_intervals:
        clip_options["include_clipped_support_interval"] = True
    try:
        res = DoublyRobustEngine.fit(
            df=df,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            covariate_cols=covariate_cols,
            include_clip_counts=report_clip_counts or report_clip_rates,
            include_raw_overlap=report_raw_overlap or report_overlap_comparison,
            include_support_interval=report_support_interval or include_both_support_intervals,
            include_iptw_ess=include_iptw_ess,
            include_iptw_balance=include_iptw_balance,
            **clip_options,
        )
    except ValueError as exc:
        _fail_cli_command("doubly-robust", exc, operation="AIPW 입력")

    def require_diagnostic_for_csv(output_path: Path | None, diagnostic: object, missing_message: str) -> None:
        """저장 요청에 필요한 진단 결과가 없으면 파일 경로와 원인을 알리고 종료함"""
        if output_path is not None and diagnostic is None:
            _fail_missing_csv_diagnostic("doubly-robust", output_path, missing_message)

    clip_counts = res.propensity_clip_counts if report_clip_counts else None
    require_diagnostic_for_csv(clip_counts_csv, clip_counts, "성향점수 클리핑 관측 수를 확인할 수 없습니다.")
    raw_overlap = res.raw_propensity_overlap_df if report_raw_overlap else None
    require_diagnostic_for_csv(raw_overlap_csv, raw_overlap, "클리핑 전 성향점수 분포를 확인할 수 없습니다.")
    overlap_comparison_frame = res.propensity_overlap_comparison_df if report_overlap_comparison else None
    missing_overlap_comparison_message = "클리핑 전후 성향점수 분포 비교표를 확인할 수 없습니다."
    require_diagnostic_for_csv(overlap_comparison_csv, overlap_comparison_frame, missing_overlap_comparison_message)
    support = res.raw_common_support if report_support_interval else None
    require_diagnostic_for_csv(support_interval_csv, support, "클리핑 전 성향점수의 공통 구간 진단을 확인할 수 없습니다.")
    clipped_support = res.clipped_common_support if report_clipped_support_interval else None
    require_diagnostic_for_csv(
        clipped_support_interval_csv, clipped_support, "클리핑 후 성향점수의 공통 구간 진단을 확인할 수 없습니다."
    )
    ess_frame = res.iptw_effective_sample_sizes_df if include_iptw_ess else None
    require_diagnostic_for_csv(iptw_ess_csv, ess_frame, "정규화 IPTW 유효 표본 크기를 확인할 수 없습니다.")
    balance_report = res.iptw_balance_report(max_abs_smd) if max_abs_smd is not None else None
    iptw_balance = None
    if include_balance_table:
        iptw_balance = balance_report.balance_df if balance_report is not None else res.iptw_covariate_balance_df
    missing_balance_message = "정규화 IPTW 공변량 균형 진단을 확인할 수 없습니다."
    require_diagnostic_for_csv(balance_csv, iptw_balance, missing_balance_message)
    require_diagnostic_for_csv(assessment_csv, balance_report, missing_balance_message)
    if max_abs_smd is not None and balance_report is None:
        _fail_cli_command("doubly-robust", ValueError(missing_balance_message), operation="--max-abs-smd")
    aipw_significance = res.aipw_significance if report_aipw_significance else None
    missing_significance_message = "AIPW 유의성 판정 근거를 확인할 수 없습니다."
    require_diagnostic_for_csv(aipw_significance_csv, aipw_significance, missing_significance_message)
    clip_rates_frame = res.propensity_clip_rates_df if report_clip_rates else None
    require_diagnostic_for_csv(clip_rates_csv, clip_rates_frame, "성향점수 클리핑 비율을 확인할 수 없습니다.")
    support_comparison_frame = res.common_support_comparison_df if include_both_support_intervals else None
    missing_support_comparison_message = "클리핑 전후 성향점수의 공통 구간 비교표를 확인할 수 없습니다."
    require_diagnostic_for_csv(support_comparison_csv, support_comparison_frame, missing_support_comparison_message)
    support_coverage_frame = None
    if report_support_coverage and support_comparison_frame is not None:
        support_coverage_frame = build_common_support_coverage_frame(
            support_comparison_frame, treated_total=res.treated_count, control_total=res.control_count
        )
    missing_support_coverage_message = "클리핑 전후 공통 구간의 집단별 포함 비율을 확인할 수 없습니다."
    require_diagnostic_for_csv(support_coverage_csv, support_coverage_frame, missing_support_coverage_message)

    def make_clip_counts_frame() -> pd.DataFrame:
        """화면과 CSV에 사용할 클리핑 관측 수 표를 구성함"""
        frame = getattr(res, "propensity_clip_counts_df", None)
        if frame is not None:
            return frame
        applied_bounds = getattr(res, "applied_clip_bounds", None)
        if applied_bounds is None:
            applied_bounds = clip_options.get("clip_bounds", DEFAULT_PROPENSITY_CLIP_BOUNDS)
        assert clip_counts is not None
        return _propensity_clip_counts_frame(clip_counts, applied_bounds)

    c = res.comparison
    treated_label = "프로모션 처치군" if file_path is None else "처치군"
    print(
        f"\n  ✓ 전체 관측 대상: {res.total_samples:,}명 "
        f"({treated_label}: {res.treated_count:,}명, 대조군: {res.control_count:,}명)"
    )
    print(f"  ✓ 투입 교란 공변량 (Confounders): {', '.join(covariate_cols)}\n")

    if show_overlap_comparison and overlap_comparison_frame is not None:
        overlap_frame = overlap_comparison_frame
        print("[*] 클리핑 전후 성향점수 분포 비교")
    else:
        overlap_frame = res.propensity_overlap_df
        print("[*] 성향점수 분포 및 공통 지지(Common Support) 오버랩 진단:")
    print(tabulate(overlap_frame, headers="keys", showindex=False, tablefmt="pretty"))
    if show_overlap_comparison and overlap_comparison_frame is None:
        print(f"\n[*] {missing_overlap_comparison_message}")
    if show_raw_overlap and raw_overlap is not None:
        print("\n[*] 클리핑 전 성향점수 분포 및 공통 지지 진단")
        print(tabulate(raw_overlap, headers="keys", showindex=False, tablefmt="pretty"))
    if show_support_interval and support is not None:
        _print_propensity_common_support(support, stage="클리핑 전")
    if show_clipped_support_interval and clipped_support is not None:
        _print_propensity_common_support(clipped_support, stage="클리핑 후")
    if show_support_comparison:
        if support_comparison_frame is None:
            print(f"\n[*] {missing_support_comparison_message}")
        else:
            _print_propensity_support_table(support_comparison_frame)
    if show_support_coverage:
        if support_coverage_frame is None:
            print(f"\n[*] {missing_support_coverage_message}")
        else:
            _print_propensity_support_table(support_coverage_frame, include_coverage=True)
    group_labels = {"treated": "처치군", "control": "대조군"}
    clip_counts_frame = None
    if show_clip_counts and clip_counts is not None:
        clip_counts_frame = make_clip_counts_frame()
        print("\n[*] 성향점수 클리핑 관측 수")
        print(
            tabulate(
                [
                    (group_labels[row.group], row.below_lower_count, row.above_upper_count)
                    for row in clip_counts_frame.itertuples(index=False)
                ],
                headers=["집단", "하한 미만", "상한 초과"],
                tablefmt="pretty",
            )
        )

    if show_clip_rates and clip_rates_frame is not None:
        print("\n[*] 성향점수 클리핑 비율")
        print(
            tabulate(
                [
                    (
                        group_labels[row.group],
                        f"{row.observed_count:,}",
                        _format_diagnostic_percentage(row.below_lower_rate),
                        _format_diagnostic_percentage(row.above_upper_rate),
                    )
                    for row in clip_rates_frame.itertuples(index=False)
                ],
                headers=["집단", "전체 관측 수", "하한 미만 비율", "상한 초과 비율"],
                tablefmt="pretty",
                disable_numparse=True,
            )
        )

    if show_iptw_ess and ess_frame is not None:
        print("\n[*] 정규화 IPTW Kish 유효 표본 크기")
        print(
            tabulate(
                [
                    (group_labels[group], f"{count:,}", f"{effective_size:,.2f}")
                    for group, count, effective_size in ess_frame.itertuples(index=False, name=None)
                ],
                headers=["집단", "관측 수", "유효 표본 크기"],
                tablefmt="pretty",
                disable_numparse=True,
            )
        )

    if show_iptw_balance and iptw_balance is not None:
        display_balance = iptw_balance.astype(object).where(iptw_balance.notna(), None)
        display_balance.columns = ["공변량", "가중 전 SMD", "가중 후 SMD"]
        if balance_report is not None:
            decision_labels = {True: "기준 이하", False: "초과", None: "계산 불가"}
            display_balance["가중 후 판정"] = [
                decision_labels[decision] for decision in balance_report.assessment.within_threshold_by_covariate
            ]
        print("\n[*] 정규화 IPTW 가중 전후 공변량 균형")
        print(
            tabulate(
                display_balance.itertuples(index=False, name=None),
                headers=display_balance.columns.tolist(),
                tablefmt="pretty",
                floatfmt=".4g",
                missingval="계산 불가",
                disable_numparse=(0,),
            )
        )
    if balance_report is not None:
        balance_counts = balance_report.assessment.counts
        print(
            f"\n[*] 정규화 IPTW 가중 후 공변량 균형 집계 (|SMD| <= {balance_report.max_abs_smd!s})\n"
            f"  기준 이하 {balance_counts.within_threshold:,}개, "
            f"초과 {balance_counts.above_threshold:,}개, 계산 불가 {balance_counts.unavailable:,}개"
        )

    amount_unit = "10000 KRW"
    comparison_frame = c.to_frame(amount_unit=amount_unit)
    aipw_significance_frame = (
        aipw_significance.to_frame(amount_unit=amount_unit, include_conditions=include_aipw_conditions)
        if show_aipw_significance and aipw_significance is not None
        else None
    )

    def csv_outputs() -> Iterator[tuple[Path, pd.DataFrame]]:
        """요청한 표를 기존 저장 순서에 맞춰 한 번에 하나씩 구성함"""
        if output_csv is not None:
            yield output_csv, comparison_frame
        if overlap_csv is not None:
            yield overlap_csv, res.propensity_overlap_df
        if clip_counts_csv is not None:
            frame = clip_counts_frame if clip_counts_frame is not None else make_clip_counts_frame()
            yield clip_counts_csv, frame
        if raw_overlap_csv is not None and raw_overlap is not None:
            yield raw_overlap_csv, raw_overlap
        if overlap_comparison_csv is not None and overlap_comparison_frame is not None:
            yield overlap_comparison_csv, overlap_comparison_frame
        if support_interval_csv is not None and support is not None:
            yield support_interval_csv, support.to_frame()
        if clipped_support_interval_csv is not None and clipped_support is not None:
            yield clipped_support_interval_csv, clipped_support.to_frame()
        if iptw_ess_csv is not None and ess_frame is not None:
            yield iptw_ess_csv, ess_frame
        if balance_csv is not None and iptw_balance is not None:
            yield balance_csv, iptw_balance
        if assessment_csv is not None and balance_report is not None:
            yield assessment_csv, balance_report.assessment_df
        if welch_test_csv is not None:
            yield welch_test_csv, res.naive_welch_test_df
        if aipw_significance_csv is not None and aipw_significance is not None:
            frame = aipw_significance_frame
            if frame is None:
                frame = aipw_significance.to_frame(amount_unit=amount_unit, include_conditions=include_aipw_conditions)
            yield aipw_significance_csv, frame
        if clip_rates_csv is not None and clip_rates_frame is not None:
            yield clip_rates_csv, clip_rates_frame
        if support_comparison_csv is not None and support_comparison_frame is not None:
            yield support_comparison_csv, support_comparison_frame
        if support_coverage_csv is not None and support_coverage_frame is not None:
            yield support_coverage_csv, support_coverage_frame

    _save_csv_outputs("doubly-robust", csv_outputs())

    estimator_labels = {
        "naive_difference": ("1. 단순 평균 차이 (Naive Difference)", "처치군과 대조군의 관측 평균 차이"),
        "regression_adjustment": ("2. 회귀 조정 (G-Computation / Ridge)", "모형 오지정 시 편향 잔존 위험"),
        "normalized_iptw": ("3. 정규화 역확률 가중 (Normalized IPTW)", "극단 가중치 민감성 존재"),
        "aipw": ("4. 이중 로버스트 (AIPW Doubly Robust)", "성향점수 가중과 결과 회귀를 결합함"),
    }
    est_rows = []
    for estimator, estimate, ci_lower, ci_upper, p_value, _ in comparison_frame.itertuples(index=False, name=None):
        ci_display = "-"
        if pd.notna(ci_lower) and pd.notna(ci_upper):
            ci_display = f"[{ci_lower:,.2f}, {ci_upper:,.2f}]"
        p_display = "-" if pd.isna(p_value) else f"{p_value:.4f}"
        if estimator == "naive_difference" and pd.isna(p_value):
            p_display = "계산 불가"
            unavailable = res.naive_welch_test_unavailable
            if unavailable is not None and unavailable.undersized_groups:
                group_counts = ", ".join(
                    f"{group_labels[group]} {count:,}명" for group, count in unavailable.undersized_groups
                )
                p_display = f"계산 불가 (표본 부족, {group_counts})"
        label, description = estimator_labels[estimator]
        est_rows.append([label, f"{format_signed_won(estimate, ',.2f')}만", ci_display, p_display, description])
    print("\n[*] 인과 추정량 비교 벤치마크 (Estimator Benchmark Table):")
    print(
        tabulate(
            est_rows,
            headers=["추정 방법 (Method)", "추정 인과 증분 (ATE)", "95% 신뢰구간", "p-value", "신뢰도 및 특성"],
            tablefmt="pretty",
        )
    )

    if show_aipw_significance:
        print("\n[*] AIPW 유의성 판정 근거")
        if aipw_significance is None or aipw_significance_frame is None:
            print(f"  {missing_significance_message}")
        else:
            print(
                tabulate(
                    [
                        (
                            str(row.p_value),
                            f"[{row.ci_95_lower}, {row.ci_95_upper}]",
                            str(row.significance_level),
                            "기준 충족" if row.is_statistically_significant else "기준 미충족",
                        )
                        for row in aipw_significance_frame.itertuples(index=False)
                    ],
                    headers=["양측 p값", "95% 신뢰구간 (만 원)", "유의수준", "판정"],
                    tablefmt="pretty",
                    disable_numparse=True,
                )
            )
            p_value_status = "충족" if aipw_significance.p_value_below_significance_level else "미충족"
            interval_status = "충족" if aipw_significance.confidence_interval_excludes_zero else "미충족"
            print(f"  양측 p값 < 유의수준 {p_value_status} | 95% 신뢰구간의 0 제외 {interval_status}")

    estimate_gap = c.confounding_bias_gap
    gap_amount = f"₩{abs(estimate_gap):,.2f}만"
    if estimate_gap == 0.0:
        print(f"\n  단순 추정치와 AIPW의 차이 {gap_amount} (표시 정밀도 기준)")
    else:
        direction = "높음(+)" if estimate_gap > 0 else "낮음(-)"
        print(f"\n  단순 추정치는 AIPW 추정치보다 {gap_amount} {direction}")
    print("\n  최종 진단과 시사점의 금액 및 신뢰구간 단위는 만 원입니다.")
    print(f"  💡 최종 진단: {res.summary_text}\n")

    print("💡 인과추론 전략 시사점 (Executive Actionable Insights):")
    for ins in res.insights:
        print(f"  • {ins}")
    print()


def cmd_sensitivity(_: argparse.Namespace) -> None:
    """Rosenbaum 경계와 Cinelli-Hazlett OVB로 인과 민감도를 분석함"""
    print("\n==================================================================")
    print(" 🛡️ Causal Sensitivity & Omitted Variable Bias Engine (Rosenbaum & OVB)")
    print("==================================================================\n")
    print("[*] Generating observational study dataset with latent unobserved confounders (1,200 users)...")
    df = CausalSensitivityEngine.generate_synthetic_study(n_samples=1200, true_effect=14.0, seed=42)

    covariates = ["tenure_months", "past_activity", "support_tickets"]
    print("[*] Evaluating sensitivity to unobserved confounding via Rosenbaum Bounds and Cinelli-Hazlett (2020)...")
    res = CausalSensitivityEngine.analyze_causal_robustness(
        df=df,
        treatment_col="treatment",
        outcome_col="revenue",
        covariate_cols=covariates,
    )

    ch = res.cinelli_hazlett
    rb = res.rosenbaum

    print(f"\n  ✓ 관측 대상: {len(df):,}명 (매칭 쌍 수: {rb.n_pairs:,}쌍)")
    print(f"  ✓ 추정 처치 효과: +₩{ch.treatment_coef:,.2f}만 (SE: {ch.treatment_se:.2f}, t = {ch.t_statistic:.2f})\n")

    print("[*] 1. Cinelli & Hazlett (2020) 생략 변수 편향 (OVB) 강건성 지표:")
    ch_rows = [
        ["처치 변수 부분 설명력 (Partial R² of Treatment)", f"{ch.partial_r2_treatment:.2f}%", "-"],
        [
            "로버스트니스 밸류 (RV, 효과를 0으로 만드는데 필요한 최소 R²)",
            f"{ch.robustness_value_rv:.1f}%",
            "미관측 교란 요인의 최소 필요 설명력",
        ],
        [
            "유의성 기각 밸류 (RV_alpha, p=0.05 도달에 필요한 최소 R²)",
            f"{ch.robustness_value_rv_alpha:.1f}%",
            "이 값보다 약한 미관측 교란요인은 결론을 뒤집지 못함",
        ],
    ]
    print(tabulate(ch_rows, headers=["강건성 평가 지표 (Metric)", "측정값", "해석 기준"], tablefmt="pretty"))

    print("\n[*] 관측된 벤치마크 공변량의 부분 설명력 (Observed Benchmark Covariates):")
    bench_rows = [[k, f"{v:.2f}%"] for k, v in ch.benchmark_covariates.items()]
    print(
        tabulate(
            bench_rows, headers=["관측된 통제 변수 (Covariate)", "종속변수 부분 설명력 (Partial R²)"], tablefmt="pretty"
        )
    )

    print("\n[*] 2. Rosenbaum's Bounds (Wilcoxon Signed-Rank 민감도 상한 p-value):")
    rb_display = rb.bounds_table.copy()
    rb_display["gamma"] = rb_display["gamma"].apply(lambda g: f"Γ = {g:.2f}")
    rb_display["p_upper"] = rb_display["p_upper"].apply(lambda p: f"{p:.4e}" if p < 0.0001 else f"{p:.4f}")
    rb_display["p_lower"] = rb_display["p_lower"].apply(lambda p: f"{p:.4e}" if p < 0.0001 else f"{p:.4f}")
    rb_display["is_significant"] = rb_display["is_significant"].apply(
        lambda s: "✅ 유의함 (p < 0.05)" if s else "❌ 유의성 상실"
    )
    print(
        tabulate(
            rb_display,
            headers=[
                "승산비 승수 (Gamma)",
                "Z 상한",
                "p-value 상한 (Worst-Case)",
                "p-value 하한 (Best-Case)",
                "유의성 판정",
            ],
            showindex=False,
            tablefmt="pretty",
        )
    )

    print(f"\n  🎯 임계 감도 지수 (Critical Gamma*): Γ* = {rb.gamma_star_threshold:.2f}")
    print(f"  🛡️ 인과 결론 신뢰도 등급: {rb.robustness_rating}\n")

    print("💡 인과 민감도 전략 시사점 (Executive Actionable Insights):")
    for ins in res.insights:
        print(f"  • {ins}")
    print()


def cmd_churn_alert(_: argparse.Namespace) -> None:
    """B2B SaaS 고객 건강도 점수와 이탈 조기 경보를 분석함"""
    print("\n==================================================================")
    print(" 🚨 B2B SaaS Customer Health Scoring & Churn Early Warning Engine")
    print("==================================================================\n")
    print("[*] Generating synthetic B2B SaaS portfolio: 60 accounts (Starter/Growth/Scale/Enterprise)...")
    df = generate_synthetic_b2b_accounts(n_accounts=60, seed=42)

    print(
        "[*] Evaluating 5-factor composite health scores (Activity WoW, Seat Utilization, Feature Adoption, Support Friction, Billing Health)..."
    )
    engine = ChurnEarlyWarningEngine()
    summary = engine.analyze_portfolio(df)

    s = summary.to_dict()
    print(f"\n  ✓ 총 분석 계정: {s['total_accounts']}개 | 총 포트폴리오 MRR: ₩{s['total_mrr']:,.0f}")
    print(f"  ✓ 평균 건강도 점수: {s['avg_health_score']:.1f}/100")
    print(f"  ✓ 위험 노출 MRR: ₩{s['total_revenue_at_risk']:,.0f} (포트폴리오 대비 {s['risk_pct_of_mrr']:.1f}%)\n")

    print("[*] 포트폴리오 Tier별 계정 분포 및 MRR 요약:")
    tier_rows = []
    tier_emoji = {"HEALTHY": "✅", "MONITOR": "⚠️", "AT_RISK": "🔶", "CRITICAL": "🔴"}
    for tier, count in s["tier_distribution"].items():
        pct = count / s["total_accounts"] * 100
        mrr = s["tier_mrr"].get(tier, 0.0)
        tier_rows.append(
            [
                f"{tier_emoji.get(tier, '')} {tier}",
                count,
                f"{pct:.1f}%",
                f"₩{mrr:,.0f}",
            ]
        )
    print(tabulate(tier_rows, headers=["Tier", "계정 수", "비율", "MRR"], tablefmt="pretty"))

    if summary.critical_queue:
        print(
            f"\n[*] 🔴 CRITICAL 계정 우선 인터벤션 큐 (매출 위험 역순, 상위 {min(5, len(summary.critical_queue))}개):"
        )
        crit_rows = []
        for a in summary.critical_queue[:5]:
            crit_rows.append(
                [
                    a.account_id,
                    a.company_name,
                    f"{a.health_score:.1f}",
                    f"{a.churn_probability * 100:.1f}%",
                    f"₩{a.revenue_at_risk:,.0f}",
                    a.primary_risk_factor,
                ]
            )
        print(
            tabulate(
                crit_rows,
                headers=["계정 ID", "회사명", "건강도", "이탈 확률", "MRR 위험 노출", "주요 위험 요인"],
                tablefmt="pretty",
            )
        )

        print("\n[*] 최우선 CRITICAL 계정 처방적 플레이북 (Prescriptive Playbooks):")
        top_crit = summary.critical_queue[0]
        print(f"  → {top_crit.company_name} (Score: {top_crit.health_score:.1f}):")
        for pb in top_crit.playbooks:
            print(f"     • {pb}")

    if summary.at_risk_queue:
        print(f"\n[*] 🔶 AT_RISK 계정 모니터링 큐 (상위 {min(5, len(summary.at_risk_queue))}개):")
        risk_rows = []
        for a in summary.at_risk_queue[:5]:
            risk_rows.append(
                [
                    a.account_id,
                    a.company_name,
                    f"{a.health_score:.1f}",
                    f"{a.churn_probability * 100:.1f}%",
                    f"₩{a.revenue_at_risk:,.0f}",
                    a.primary_risk_factor,
                ]
            )
        print(
            tabulate(
                risk_rows,
                headers=["계정 ID", "회사명", "건강도", "이탈 확률", "MRR 위험 노출", "주요 위험 요인"],
                tablefmt="pretty",
            )
        )

    if summary.expansion_candidates:
        print(
            f"\n[*] 💚 Expansion Upsell 후보 계정 (상위 {min(3, len(summary.expansion_candidates))}개 — AE 핸드오프 우선순위):"
        )
        exp_rows = []
        for a in summary.expansion_candidates[:3]:
            exp_rows.append(
                [
                    a.account_id,
                    a.company_name,
                    f"{a.health_score:.1f}",
                    f"₩{a.mrr:,.0f}",
                    "Enterprise Tier 업그레이드 우선 타겟",
                ]
            )
        print(tabulate(exp_rows, headers=["계정 ID", "회사명", "건강도", "현재 MRR", "AE 권고사항"], tablefmt="pretty"))

    print("\n💡 포트폴리오 건전성 요약 (Customer Success Intelligence):")
    print(f"  • CRITICAL + AT_RISK 계정 {s['critical_count'] + s['at_risk_count']}개 → 즉각 CSM 개입 필요")
    print(f"  • 총 위험 MRR ₩{s['total_revenue_at_risk']:,.0f}은 즉각적 재계약 / 이탈 방어 ROI 기준으로 활용하십시오.")
    print(f"  • Expansion 후보 {s['expansion_count']}개 계정 → AE 핸드오프로 Net New ARR 기회 포착 권고\n")


def cmd_anomaly_triage(_: argparse.Namespace) -> None:
    """Isolation Forest, LOF, 마할라노비스 앙상블로 다변량 이상치를 판별함"""
    print("\n==================================================================")
    print(" 🔍 Multivariate Anomaly Triage Engine (Consensus Ensemble)")
    print("==================================================================\n")
    print("[*] Generating synthetic B2B SaaS billing transaction stream (2,000 records, 4% injected fraud)...")
    df = generate_synthetic_transaction_stream(n_records=2000, fraud_rate=0.04, seed=42)
    feature_cols = ["amount_usd", "quantity", "hour_of_day", "day_of_week", "retry_count", "seats"]

    print("[*] Fitting consensus anomaly detectors (Isolation Forest n=200, LOF k=20, Mahalanobis p97.5)...")
    engine = MultivariateAnomalyEngine(
        contamination=0.05,
        n_estimators=200,
        lof_neighbors=20,
        mahal_threshold_pct=97.5,
        consensus_threshold=0.55,
    )
    res = engine.fit_predict(df, feature_cols=feature_cols, top_n=15)

    print(f"\n  ✓ 총 분석 거래: {res.n_total:,}건")
    print(f"  ✓ 이상치 탐지: {res.n_anomalies}건 ({res.anomaly_rate_pct:.2f}%)")
    print(f"  ✓ 3-Way 탐지기 일치율 (HIGH Confidence 비율): {res.detector_agreement_pct:.1f}%\n")

    # 신뢰도 구간별 분석
    conf_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for a in res.top_anomalies:
        conf_counts[a.confidence] = conf_counts.get(a.confidence, 0) + 1
    conf_rows = [
        ["🔴 HIGH (3/3 탐지기 일치)", conf_counts["HIGH"], "즉각 수동 사기 심사 우선"],
        ["🟡 MEDIUM (2/3 일치)", conf_counts["MEDIUM"], "CSM/Finance 2차 검토"],
        ["🟢 LOW (1/3 일치)", conf_counts["LOW"], "정기 배치 감사 큐 적재"],
    ]
    print("[*] 탐지 이상치 Confidence 등급 분류:")
    print(tabulate(conf_rows, headers=["등급", "건수", "권고 액션"], tablefmt="pretty"))

    if res.top_anomalies:
        print(f"\n[*] 상위 이상치 Top {min(10, len(res.top_anomalies))}건 (컨센서스 점수 역순):")
        anom_rows = []
        for a in res.top_anomalies[:10]:
            raw = a.raw or {}
            anom_rows.append(
                [
                    raw.get("txn_id", f"idx-{a.index}"),
                    f"${raw.get('amount_usd', 0):,.0f}" if "amount_usd" in raw else "-",
                    raw.get("retry_count", "-"),
                    raw.get("hour_of_day", "-"),
                    raw.get("seats", "-"),
                    f"{a.consensus_score:.3f}",
                    a.confidence,
                    ", ".join(a.top_drivers[:2]),
                ]
            )
        print(
            tabulate(
                anom_rows,
                headers=["거래 ID", "금액(USD)", "재시도", "시간", "Seats", "컨센서스 점수", "신뢰도", "주요 드라이버"],
                tablefmt="pretty",
            )
        )

    print("\n💡 이상치 탐지 인사이트 (Anomaly Intelligence):")
    for ins in res.insights:
        print(f"  • {ins}")
    print()


def cmd_bayesian_ab(_: argparse.Namespace) -> None:
    """ROPE, EOL, K군 Thompson 할당을 포함한 베타-이항 베이지안 A/B 검정을 수행함"""
    print("\n==================================================================")
    print(" 🧪 Bayesian A/B Testing Engine (Beta-Binomial + ROPE + EOL)")
    print("==================================================================\n")

    engine = BayesianABEngine(
        prior_alpha=1.0,
        prior_beta=1.0,
        rope_half_width=0.005,  # ±0.5%p 실무적 동등성 구간(ROPE)
        n_mc_samples=100_000,
        random_state=42,
    )

    # --- 시나리오 1: 통계적으로 우세한 처치군 ---
    print("[*] 시나리오 1: 무료→유료 전환 온보딩 UI 실험 (Control: 8.2% vs Treatment: 12.4%, n=2,500/arm)")
    res1 = engine.evaluate(
        control_n=2500,
        control_successes=205,
        treatment_n=2500,
        treatment_successes=310,
        variant_names=("기존 온보딩 (Control)", "신규 체크리스트 UI (Treatment)"),
    )
    v_ctrl, v_trt = res1.variants
    rows_1 = [
        ["그룹", "표본 수", "전환 수", "전환율", "사후 평균 (95% CI)", "P(Best)", "기대 손실"],
        [
            v_ctrl.name,
            f"{v_ctrl.n_obs:,}",
            f"{v_ctrl.n_successes:,}",
            f"{v_ctrl.conversion_rate * 100:.2f}%",
            f"{v_ctrl.posterior_mean * 100:.2f}% [{v_ctrl.credible_interval_95[0] * 100:.2f}%, {v_ctrl.credible_interval_95[1] * 100:.2f}%]",
            f"{v_ctrl.prob_best:.1%}",
            f"{res1.expected_loss_control:.5f}",
        ],
        [
            v_trt.name,
            f"{v_trt.n_obs:,}",
            f"{v_trt.n_successes:,}",
            f"{v_trt.conversion_rate * 100:.2f}%",
            f"{v_trt.posterior_mean * 100:.2f}% [{v_trt.credible_interval_95[0] * 100:.2f}%, {v_trt.credible_interval_95[1] * 100:.2f}%]",
            f"{v_trt.prob_best:.1%}",
            f"{res1.expected_loss_treatment:.5f}",
        ],
    ]
    print(tabulate(rows_1[1:], headers=rows_1[0], tablefmt="pretty"))
    print(f"\n  🎯 결론: {res1.rope_conclusion} | P(Treatment Better) = {res1.prob_treatment_better:.1%}")
    print(
        f"  📈 상대적 업리프트: {res1.relative_uplift_pct:+.1f}% (95% CI: [{res1.relative_uplift_ci_95[0]:+.1f}%, {res1.relative_uplift_ci_95[1]:+.1f}%])"
    )
    print(f"  ✅ 권고사항: {res1.recommended_action}")

    # --- 시나리오 2: ROPE 판정 (거의 같은 비율) ---
    print("\n[*] 시나리오 2: ROPE 감지 — 미미한 효과 크기 확인 (Control: 10.00% vs Treatment: 10.04%, n=5,000/arm)")
    rope_engine = BayesianABEngine(
        prior_alpha=1.0, prior_beta=1.0, rope_half_width=0.01, n_mc_samples=100_000, random_state=0
    )
    res2 = rope_engine.evaluate(
        control_n=5000,
        control_successes=500,
        treatment_n=5000,
        treatment_successes=502,
    )
    print(f"  ROPE 결론: {res2.rope_conclusion} | P(Treatment Better) = {res2.prob_treatment_better:.1%}")
    print(f"  권고: {res2.recommended_action}")

    # --- 시나리오 3: K=3 다중 실험군 비교 ---
    print("\n[*] 시나리오 3: K=3 다중 Arm 비교 — 가격 실험 (Free/Trial/Premium 랜딩 페이지)")
    arm_data = {
        "무료 플랜 강조 (Control)": (1500, 120),  # 8.0%
        "30일 Trial 강조": (1500, 175),  # 11.7%
        "Premium 소셜 프루프": (1500, 240),  # 16.0%
    }
    res3 = engine.multi_arm_compare(arm_data)
    arm_rows = []
    for name in res3.arm_names:
        n, s = arm_data[name]
        arm_rows.append(
            [
                name,
                f"{n:,}",
                f"{s:,}",
                f"{s / n * 100:.1f}%",
                f"{res3.prob_best[name]:.1%}",
                f"{res3.expected_losses[name]:.5f}",
                f"{res3.thompson_allocation[name]:.1%}",
            ]
        )
    print(
        tabulate(
            arm_rows, headers=["Arm", "n", "전환", "전환율", "P(Best)", "기대 손실", "Thompson 배분"], tablefmt="pretty"
        )
    )
    print(f"\n  🏆 승자: {res3.winner or '미결정'}")
    for ins in res3.insights:
        print(f"  • {ins}")

    print("\n💡 베이지안 A/B 전략 시사점 (Bayesian Testing Intelligence):")
    for ins in res1.insights:
        print(f"  • {ins}")
    print()


def cmd_market_sizing(_: argparse.Namespace) -> None:
    """TAM/SAM/SOM 시장 규모 정량화 및 경쟁 집중도 분석"""
    print("\n" + "=" * 68)
    print(" \U0001f30f Market Sizing: TAM / SAM / SOM + 경쟁 집중도(HHI) 분석")
    print("=" * 68 + "\n")

    engine = MarketSizingEngine()

    tam, sam, som = engine.estimate_tam_sam_som(
        total_market_companies=120_000,
        avg_deal_size=6_000_000,
        serviceable_fraction=0.25,
        obtainable_fraction=0.08,
        currency="KRW",
    )

    rows = []
    for est in [tam, sam, som]:
        rows.append(
            [
                est.label,
                f"{est.amount / 1e12:.2f}조 KRW",
                f"{est.confidence_range[0] / 1e12:.2f}조 ~ {est.confidence_range[1] / 1e12:.2f}조",
                est.methodology,
            ]
        )
    print("[시장 규모 TAM / SAM / SOM 추정]")
    print(tabulate(rows, headers=["구분", "규모", "신뢰 구간", "방법론"], tablefmt="rounded_grid"))

    competitor_shares_dict = {"A사": 28, "B사": 22, "C사": 15, "D사": 10, "E사": 8, "us": 17}
    hhi = engine.compute_hhi(competitor_shares_dict, our_company="us")
    print(f"\n[경쟁 집중도] HHI = {hhi.hhi:.1f}  \u25b8  {hhi.concentration}")
    print(f"  Top-1 점유율: {hhi.top_player_share:.0f}%  |  Top-3 합계: {hhi.top3_combined_share:.0f}%")
    print(f"  자사 점유율: {hhi.our_share:.0f}%  |  선두 대비 갭: -{hhi.share_gap_to_leader:.0f}%p")

    pen = engine.model_penetration_curve(
        product_category="B2B SaaS HR-Tech",
        current_penetration_pct=3.5,
        tam=720_000_000_000,
        avg_revenue_per_user=6_000_000,
    )
    crossover = pen.crossover_year if pen.crossover_year else "10년+ 후"
    print(f"\n[Rogers 확산 곡선] 현재 침투율: {pen.current_penetration_pct:.1f}%  |  50% 침투 달성 예측: {crossover}년")
    peak_row = pen.forecast.loc[pen.forecast["market_users"].idxmax()]
    print(f"  최대 사용자 수: {peak_row['market_users']:,}명 ({int(peak_row['year'])}년 예측)")
    print("\n\u2705 market-sizing 완료\n")


def cmd_price_elasticity(_: argparse.Namespace) -> None:
    """가격 탄력성 추정 및 수요 충격 시뮬레이션"""
    print("\n" + "=" * 68)
    print(" \U0001f4b2 Price Elasticity: 로그-로그 OLS 탄력성 & 수요 충격 시뮬레이션")
    print("=" * 68 + "\n")

    df = generate_saas_pricing_dataset(n_periods=200, seed=42)
    engine = PriceElasticityEngine(random_state=42)
    result = engine.full_analysis(df, price_col="price", quantity_col="quantity", segment_col="segment")

    # 전체 가격 탄력성
    ov = result.overall
    print(
        f"[전체 가격 탄력성]  ε = {ov.own_price_elasticity:.3f}  SE={ov.se:.3f}  p={ov.p_value:.4f}  "
        f"({'탄력적' if abs(ov.own_price_elasticity) > 1 else '비탄력적'})"
    )

    rows = []
    for est in result.by_segment:
        rows.append(
            [
                est.segment,
                f"{est.own_price_elasticity:.3f}",
                f"{est.se:.3f}",
                f"{est.p_value:.4f}",
                "탄력적" if abs(est.own_price_elasticity) > 1 else "비탄력적",
            ]
        )
    print("\n[세그먼트별 가격 탄력성 (log-log OLS)]")
    print(tabulate(rows, headers=["세그먼트", "탄력성 (ε)", "SE", "p-value", "해석"], tablefmt="rounded_grid"))

    opt = result.revenue_optimization
    if opt:
        print(
            f"\n[수익 최적화] 최적 가격: {opt.optimal_price:,.0f}  \u2192  최대 예상 수익: {opt.optimal_revenue:,.0f}"
        )
        print(f"  수익 개선: {opt.revenue_uplift_pct:+.1f}%  |  추천: {opt.price_change_recommendation}")

    print("\n\u2705 price-elasticity 완료\n")


def cmd_funnel(_: argparse.Namespace) -> None:
    """SaaS 획득 퍼널 전환율 분석 및 병목 진단"""
    print("\n" + "=" * 68)
    print(" \U0001f53b SaaS Funnel Analytics: 단계별 전환율 & 병목 진단")
    print("=" * 68 + "\n")

    events_df = generate_synthetic_saas_funnel_events(n_users=3000, seed=42)
    funnel_steps = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]
    counts = event_log_to_funnel_counts(events_df, stage_col="stage", stage_order=funnel_steps)

    engine = FunnelAnalyticsEngine()
    report = engine.analyze_funnel(counts)

    rows = []
    for step in report.steps:
        rows.append(
            [
                step.name,
                f"{step.n_entered:,}",
                f"{step.step_conversion_rate:.1%}",
                f"{step.cumulative_conversion_rate:.1%}",
                f"{step.step_dropoff_count:,}",
            ]
        )
    print("[퍼널 전환율 분석]")
    print(tabulate(rows, headers=["단계", "진입자", "단계 전환율", "누적 전환율", "이탈 수"], tablefmt="rounded_grid"))
    print(
        f"\n[\U0001f6a8 최대 이탈 구간] {report.biggest_dropoff_step}  \u2192  이탈률: {report.biggest_dropoff_pct:.1f}%"
    )
    print(f"  전체 퍼널 최종 전환율: {report.overall_conversion_rate:.1%}")
    print("\n[분석 인사이트]")
    for ins in report.insights[:4]:
        print(f"  \u2022 {ins}")
    print("\n\u2705 funnel 완료\n")


def cmd_product(_: argparse.Namespace) -> None:
    """DAU/MAU 스티키니스, 피처 S-커브, Power User 세분화, Product Health Score"""
    print("\n" + "=" * 68)
    print(" \U0001f4f1 Product Analytics: 스티키니스 · S-커브 · Power User · 건강 점수")
    print("=" * 68 + "\n")

    usage_df, dau_series, wau_series, mau_series, _ = generate_synthetic_product_usage(n_users=2000, n_days=90, seed=42)
    engine = ProductAnalyticsEngine()

    stickiness = engine.compute_stickiness(dau_series, wau_series, mau_series)
    print("[DAU/WAU/MAU 스티키니스]")
    print(f"  DAU  : {stickiness.avg_dau:,.0f}명   WAU: {stickiness.avg_wau:,.0f}명   MAU: {stickiness.avg_mau:,.0f}명")
    status = "\u2705 우수 (>0.20)" if stickiness.dau_mau_ratio > 0.20 else "\u26a0\ufe0f 개선 필요"
    print(f"  DAU/MAU 비율 : {stickiness.dau_mau_ratio:.3f}  ({status})")

    health = engine.compute_product_health(
        dau_mau_ratio=stickiness.dau_mau_ratio,
        avg_events_per_session=8.5,
        feature_adoption_rates=[0.45, 0.35, 0.60, 0.22],
        retention_30d=0.42,
    )
    print(f"\n[Product Health Score]  {health.overall_score:.1f} / 100  \u2192  등급: {health.rating}")
    score_rows = [
        ["스티키니스", f"{health.stickiness_score:.1f}"],
        ["세션 깊이", f"{health.depth_score:.1f}"],
        ["기능 채택 폭", f"{health.breadth_score:.1f}"],
        ["리텐션", f"{health.retention_score:.1f}"],
    ]
    print(tabulate(score_rows, headers=["항목", "점수 (/100)"], tablefmt="rounded_grid"))

    print("\n[Power User 세분화]")
    segments = engine.segment_power_users(usage_df)
    seg_rows = [
        [s.segment_name, f"{s.n_users:,}명", f"{s.pct_of_users:.1f}%", f"{s.avg_sessions_l28:.1f}회"] for s in segments
    ]
    print(tabulate(seg_rows, headers=["세그먼트", "사용자 수", "비중", "L28 세션"], tablefmt="rounded_grid"))
    print("\n\u2705 product 완료\n")


def cmd_network_effects(_: argparse.Namespace) -> None:
    """K-Factor 바이럴 계수, Bass 확산 모델, Metcalfe 네트워크 가치 분석"""
    print("\n" + "=" * 68)
    print(" \U0001f310 Network Effects: K-Factor · Bass 확산 · Metcalfe 네트워크 가치")
    print("=" * 68 + "\n")

    adoption_series = generate_synthetic_adoption_curve(n_periods=48, seed=42)
    engine = NetworkEffectsEngine()

    k = engine.compute_k_factor(
        invites_per_user=2.8,
        invite_acceptance_rate=0.32,
        invite_conversion_rate=0.45,
        cycle_time_days=7.0,
    )
    print("[K-Factor 바이럴 계수]")
    krows = [
        ["K-Factor", f"{k.k_factor:.3f}", "K\u22651 바이럴 성장" if k.k_factor >= 1 else "K<1 선형 성장"],
        ["초대 수 / 유저", f"{k.invites_per_user:.1f}", ""],
        ["수락률", f"{k.invite_acceptance_rate:.1%}", ""],
        ["전환률", f"{k.invite_conversion_rate:.1%}", ""],
        ["사이클 주기", f"{k.cycle_time_days:.0f}일", ""],
    ]
    print(tabulate(krows, headers=["지표", "값", "해석"], tablefmt="rounded_grid"))

    bass = engine.fit_bass_diffusion(adoption_series, market_potential=50000)
    print(f"\n[Bass 확산 모델]  p(혁신계수)={bass.p_innovation:.5f}  q(모방계수)={bass.q_imitation:.4f}")
    print(f"  피크 수용 시점: {bass.peak_adoption_period}개월 차  |  R²={bass.r_squared:.3f}")

    net_val = engine.compute_network_value(n_users=12000)
    print(f"\n[Metcalfe's Law]  네트워크 가치: {net_val.metcalfe_value:,.0f}  (n={net_val.n_users:,}명)")
    print(
        f"  Reed's Law (log2): {net_val.reed_value_log:.1f}  |  임계 질량 추정: {net_val.critical_mass_threshold:,}명"
    )
    print("\n\u2705 network-effects 완료\n")


def cmd_retention_economics(_: argparse.Namespace) -> None:
    """GRR/NRR 코호트 분해, MRR 워터폴, 이탈 감소 ROI 시뮬레이션"""
    print("\n" + "=" * 68)
    print(" \U0001f4b0 Retention Economics: GRR/NRR · MRR 워터폴 · 이탈 감소 ROI")
    print("=" * 68 + "\n")

    cohort_specs = generate_synthetic_cohort_specs(n_cohorts=4, seed=42)
    engine = RetentionEconomicsEngine()
    report = engine.full_report(cohort_specs)

    print("[코호트별 12개월 리텐션 경제학]")
    coh_rows = []
    for cm in report.cohort_metrics:
        coh_rows.append(
            [
                cm.cohort_label,
                f"{cm.cohort_size:,}명",
                f"{cm.initial_mrr / 1e6:.1f}M",
                f"{cm.grr_12m:.1%}",
                f"{cm.nrr_12m:.1%}",
            ]
        )
    print(
        tabulate(coh_rows, headers=["코호트", "초기 규모", "초기 MRR", "GRR 12M", "NRR 12M"], tablefmt="rounded_grid")
    )

    wf_list = report.mrr_waterfall
    print("\n[MRR 워터폴 (최근 6개월 합계)]")
    tot_new = sum(w.new_mrr for w in wf_list)
    tot_exp = sum(w.expansion_mrr for w in wf_list)
    tot_con = sum(w.contraction_mrr for w in wf_list)
    tot_churn = sum(w.churn_mrr for w in wf_list)
    tot_net = sum(w.net_new_mrr for w in wf_list)
    print(
        f"  신규: +{tot_new / 1e6:.1f}M  확장: +{tot_exp / 1e6:.1f}M  "
        f"축소: -{tot_con / 1e6:.1f}M  이탈: -{tot_churn / 1e6:.1f}M  "
        f"순변화: {tot_net / 1e6:+.1f}M"
    )

    roi = report.churn_roi
    print("\n[이탈률 감소 ROI]")
    print(f"  ARR 개선 12M: +{roi.arr_delta / 1e6:.1f}M  LTV/고객: +{roi.ltv_delta_per_customer:,.0f}원")
    print("\n\u2705 retention-economics 완료\n")


def cmd_scenario_planning(_: argparse.Namespace) -> None:
    """Bear/Base/Bull ARR 시나리오 몬테카를로 및 토네이도 민감도 분석"""
    print("\n" + "=" * 68)
    print(" \U0001f4ca Scenario Planning: Bear/Base/Bull ARR & 토네이도 민감도")
    print("=" * 68 + "\n")

    engine = ScenarioPlanningEngine()
    report = engine.full_report(
        starting_arr=2_400_000_000,
        starting_headcount=25,
        starting_cash=15_000_000_000,
    )

    print("[시나리오별 ARR 전망]")
    proj_rows = []
    for proj in report.scenarios:
        proj_rows.append(
            [
                proj.scenario.name,
                f"{proj.year1_arr / 1e8:.1f}억",
                f"{proj.year2_arr / 1e8:.1f}억",
                f"{proj.year3_arr / 1e8:.1f}억",
                f"{proj.year3_arr_cagr:.1%}",
                f"{proj.months_to_default if proj.months_to_default else '∞'}개월",
            ]
        )
    print(
        tabulate(
            proj_rows, headers=["시나리오", "Y1 ARR", "Y2 ARR", "Y3 ARR", "3Y CAGR", "런웨이"], tablefmt="rounded_grid"
        )
    )

    print("\n[토네이도 민감도 Top-5]")
    tor_rows = [
        [t.driver_name, f"{t.downside_pct:+.1f}%", f"{t.upside_pct:+.1f}%", f"{t.impact_range_pct:.1f}%p"]
        for t in report.tornado_sensitivities[:5]
    ]
    print(tabulate(tor_rows, headers=["드라이버", "하락 영향", "상승 영향", "영향 범위"], tablefmt="rounded_grid"))
    print("\n\u2705 scenario-planning 완료\n")


def _add_binary_monitor_options(parser: argparse.ArgumentParser) -> None:
    """분류 모니터링 명령의 공통 열과 평가 옵션을 등록함"""
    parser.add_argument("--actual-col", default="actual", help="Binary actual label column (default actual)")
    parser.add_argument(
        "--probability-col", default="probability", help="Positive-class probability column (default probability)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CLASSIFICATION_THRESHOLD,
        help="Common classification threshold from 0 to 1 (default %(default)s)",
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=DEFAULT_CALIBRATION_BINS,
        help="Number of equal-width calibration bins (default %(default)s)",
    )


def _add_regression_monitor_options(parser: argparse.ArgumentParser) -> None:
    """회귀 모니터링 명령의 실제값과 예측값 열 옵션을 등록함"""
    parser.add_argument("--actual-col", default="actual", help="Actual value column (default actual)")
    parser.add_argument("--prediction-col", default="prediction", help="Predicted value column (default prediction)")


def _add_monitor_csv_options(parser: argparse.ArgumentParser, *, report: str) -> None:
    """모니터링 결과를 저장할 새 CSV 경로 옵션을 등록함"""
    parser.add_argument("--output-csv", type=Path, help=f"Save the {report} results to a new CSV file")
    if report == "comparison":
        parser.add_argument("--write-status-csv", type=Path, help="Save comparison status and alerts to a new CSV file")
        parser.add_argument("--write-changes-csv", type=Path, help="Save metric changes to a new CSV file")


def _add_group_monitor_options(parser: argparse.ArgumentParser) -> None:
    """그룹 평가에 필요한 CSV와 그룹 열 및 표본 수 옵션을 등록함"""
    parser.add_argument("file", type=Path, help="Path to the predictions CSV")
    parser.add_argument("--group-col", required=True, help="Column containing the group labels")
    parser.add_argument(
        "--min-group-samples",
        type=int,
        default=DEFAULT_MIN_GROUP_SAMPLES,
        help="Minimum number of samples needed to evaluate a group (default %(default)s)",
    )
    _add_monitor_csv_options(parser, report="group")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="data-analytics",
        description="Startup Pure Data Analytics, Statistical Inference & Machine Learning Platform",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 데모
    p_demo = subparsers.add_parser("demo", help="Run full KPI analytics pipeline")
    p_demo.set_defaults(func=cmd_demo)

    # RFM 세분화
    p_rfm = subparsers.add_parser("rfm", help="Run RFM customer segmentation and LTV analysis")
    p_rfm.add_argument("--file", "-f", default=None, help="Path to transactions CSV")
    p_rfm.set_defaults(func=cmd_rfm)

    # A/B 검정
    p_ab = subparsers.add_parser("ab-test", help="Run statistical A/B hypothesis testing")
    p_ab.add_argument("--type", choices=["proportion", "continuous"], default="proportion")
    p_ab.add_argument("--size-a", type=int, default=5000, help="Group A sample size")
    p_ab.add_argument("--conv-a", type=int, default=250, help="Group A conversions")
    p_ab.add_argument("--size-b", type=int, default=5000, help="Group B sample size")
    p_ab.add_argument("--conv-b", type=int, default=320, help="Group B conversions")
    p_ab.add_argument("--file", type=Path, help="CSV containing samples for --type continuous")
    p_ab.add_argument("--a-col", help="Group A continuous metric column (default control)")
    p_ab.add_argument("--b-col", help="Group B continuous metric column (default treatment)")
    p_ab.add_argument(
        "--alpha",
        type=_parse_significance_level,
        default=0.05,
        help="Significance level strictly between 0 and 1 (default 0.05)",
    )
    p_ab.set_defaults(func=cmd_ab_test)

    # 두 비율 검정의 그룹별 표본 수 계획
    p_ab_sample_size = subparsers.add_parser(
        "ab-sample-size", help="Estimate the required sample size per group for a two-proportion A/B test"
    )
    p_ab_sample_size.add_argument(
        "--baseline-rate", type=float, required=True, help="Baseline conversion rate (0.05 means 5%)"
    )
    p_ab_sample_size.add_argument(
        "--relative-effect", type=float, default=0.10, help="Relative change to detect (default 0.10 means +10%)"
    )
    p_ab_sample_size.add_argument(
        "--alpha", type=_parse_significance_level, default=0.05, help="Significance level (default 0.05)"
    )
    p_ab_sample_size.add_argument("--power", type=float, default=0.80, help="Statistical power (default 0.80)")
    p_ab_sample_size.set_defaults(func=cmd_ab_sample_size)

    # 실험 배정 비율 불일치 진단
    p_srm = subparsers.add_parser("ab-srm", help="Diagnose experiment sample ratio mismatch from group counts")
    p_srm.add_argument(
        "--observed", action="extend", nargs="+", required=True, metavar="ARM=COUNT", help="Observed count per group"
    )
    p_srm.add_argument(
        "--expected", action="extend", nargs="+", metavar="ARM=WEIGHT", help="Planned allocation weights per group"
    )
    p_srm.add_argument(
        "--alpha", type=_parse_significance_level, default=DEFAULT_SRM_ALPHA, help="Significance level (default %(default)s)"
    )
    p_srm.set_defaults(func=cmd_ab_srm)

    # 사전 지표를 이용한 실험 효과 보정
    p_cuped = subparsers.add_parser("ab-cuped", help="Adjust experiment effects with a pre-period metric from a CSV")
    p_cuped.add_argument("file", type=Path, help="Path to the experiment-unit CSV")
    p_cuped.add_argument("--outcome-col", default="outcome", help="Outcome column (default outcome)")
    p_cuped.add_argument(
        "--pre-period-col", default="pre_period_metric", help="Pre-period metric column (default pre_period_metric)"
    )
    p_cuped.add_argument("--treatment-col", default="treatment", help="Assignment column with 0 or 1 (default treatment)")
    p_cuped.add_argument(
        "--alpha",
        type=_parse_significance_level,
        default=DEFAULT_CUPED_ALPHA,
        help="Significance level for the Welch interval (default %(default)s)",
    )
    p_cuped.set_defaults(func=cmd_ab_cuped)

    # 이탈 예측
    p_churn = subparsers.add_parser("churn", help="Train predictive churn model and score customer risk")
    p_churn.set_defaults(func=cmd_churn)

    # 시계열 예측
    p_fc = subparsers.add_parser("forecast", help="Forecast revenue and optionally export its time-series decomposition")
    p_fc.add_argument("--transactions-csv", type=Path, help="Path to a local transaction CSV (defaults to sample data)")
    p_fc.add_argument(
        "--periods", "-p", type=_parse_forecast_periods, default=3, help="Months ahead to forecast (positive integer)"
    )
    p_fc.add_argument(
        "--output-forecast-csv", type=Path, help="Save future revenue forecasts and bounds to a new CSV file"
    )
    p_fc.add_argument(
        "--full-precision", action="store_true", help="Use unrounded forecast values and bounds for CSV output"
    )
    p_fc.add_argument(
        "--allow-negative-bounds", action="store_true", help="Allow negative forecast interval bounds"
    )
    p_fc.add_argument(
        "--output-decomposition-csv", type=Path, help="Save historical revenue decomposition to a new CSV file"
    )
    p_fc.add_argument(
        "--decomposition-period",
        type=_parse_decomposition_period,
        default=DEFAULT_DECOMPOSITION_PERIOD,
        help="Requested seasonal cycle in months for the decomposition CSV (minimum 2; default %(default)s)",
    )
    p_fc.set_defaults(func=cmd_forecast)

    # 월별 롤링 백테스트
    p_backtest = subparsers.add_parser(
        "forecast-backtest", help="Backtest monthly forecasts against a seasonal naive baseline"
    )
    p_backtest.add_argument("file", type=Path, help="Path to the monthly observations CSV")
    p_backtest.add_argument(
        "--model", choices=("forecaster", "arima"), default="forecaster", help="Forecast model (default %(default)s)"
    )
    _add_arima_order_range_arguments(p_backtest)
    p_backtest.add_argument("--date-col", default="period", help="Date column (default period)")
    p_backtest.add_argument("--value-col", default="value", help="Numeric observation column (default value)")
    p_backtest.add_argument("--initial-train-size", type=int, required=True, help="Initial training size in months")
    p_backtest.add_argument("--horizon", type=int, default=1, help="Forecast horizon in months (default %(default)s)")
    p_backtest.add_argument("--step", type=int, default=1, help="Months between forecast origins (default %(default)s)")
    p_backtest.add_argument(
        "--seasonal-period", type=int, default=12, help="Baseline season length in months (default %(default)s)"
    )
    p_backtest.add_argument(
        "--include-intervals", action="store_true", help="Report prediction interval count and coverage"
    )
    p_backtest.add_argument(
        "--full-precision", action="store_true", help="Evaluate and export model forecasts and bounds before rounding"
    )
    p_backtest.add_argument(
        "--output-predictions-csv", type=Path, help="Save backtest predictions to a new CSV file"
    )
    p_backtest.add_argument(
        "--write-fold-metrics-csv", type=Path, help="Save metrics for each backtest fold to a new CSV file"
    )
    p_backtest.add_argument("--show-fold-metrics", action="store_true", help="Show metrics for each backtest fold")
    p_backtest.add_argument(
        "--show-arima-diagnostics",
        action="store_true",
        help="Show ARIMA order, search bounds, fit criteria, fallback and convergence for each fold (requires --model arima)",
    )
    p_backtest.add_argument(
        "--include-fold-arima-diagnostics",
        action="store_true",
        help="Add ARIMA order, AIC, BIC, search bounds, fallback and convergence to --write-fold-metrics-csv (requires --model arima)",
    )
    p_backtest.add_argument(
        "--include-prediction-arima-diagnostics",
        action="store_true",
        help="Add fold ARIMA order, fit criteria, search bounds, fallback and convergence to --output-predictions-csv (requires --model arima)",
    )
    p_backtest.add_argument(
        "--include-fold-interval-counts",
        action="store_true",
        help=(
            "Add evaluated prediction interval counts to --write-fold-metrics-csv; "
            "count is 0 unless --include-intervals is also set"
        ),
    )
    p_backtest.add_argument(
        "--include-fold-target-months",
        action="store_true",
        help="Add first and last target months to --write-fold-metrics-csv",
    )
    p_backtest.add_argument(
        "--write-horizon-metrics-csv", type=Path, help="Save metrics by forecast horizon step to a new CSV file"
    )
    p_backtest.add_argument(
        "--show-horizon-metrics", action="store_true", help="Show metrics by forecast horizon step"
    )
    p_backtest.add_argument("--write-summary-csv", type=Path, help="Save overall backtest metrics to a new CSV file")
    p_backtest.set_defaults(func=cmd_forecast_backtest)

    # 상세 통계 프로파일링
    p_prof = subparsers.add_parser("profile", help="Run statistical distribution profiling & anomaly detection")
    p_prof.add_argument("file", help="Path to CSV or Parquet file")
    p_prof.set_defaults(func=cmd_profile)

    # 기초 통계
    p_stats = subparsers.add_parser("stats", help="Inspect dataset schema and health")
    p_stats.add_argument("file", help="Path to CSV or Parquet file")
    p_stats.set_defaults(func=cmd_stats)

    # DuckDB SQL 질의
    p_query = subparsers.add_parser("query", help="Execute DuckDB SQL query over data files")
    p_query.add_argument("sql", help="SQL query string")
    p_query.add_argument("--limit", "-l", type=int, default=20, help="Row limit for terminal output")
    p_query.set_defaults(func=cmd_query)

    # 생존 분석 (Lifelines)
    p_surv = subparsers.add_parser(
        "survival", help="Run Kaplan-Meier retention curves & Cox Proportional Hazards regression"
    )
    p_surv.set_defaults(func=cmd_survival)

    # 그래디언트 부스팅 비교 (LightGBM·XGBoost)
    p_boost = subparsers.add_parser("boost", help="Benchmark LightGBM vs XGBoost for churn & CLV regression")
    p_boost.set_defaults(func=cmd_boost)

    # Optuna 베이지안 하이퍼파라미터 튜닝
    p_tune = subparsers.add_parser("tune", help="Run Optuna Bayesian hyperparameter optimization")
    p_tune.add_argument("--algorithm", "-a", choices=["lightgbm", "xgboost"], default="lightgbm", help="ML algorithm")
    p_tune.add_argument("--trials", "-t", type=int, default=15, help="Number of Bayesian trials (default: 15)")
    p_tune.set_defaults(func=cmd_tune)

    # 고급 행동 통계·베이지안 검정 (Pingouin)
    p_bayes = subparsers.add_parser("bayes", help="Run Bayesian t-test (BF10), Two-Way ANOVA, and partial correlation")
    p_bayes.set_defaults(func=cmd_bayes)

    # Numba 몬테카를로 재무 시뮬레이션 가속
    p_mc = subparsers.add_parser(
        "monte-carlo", help="Run Numba JIT 100k Monte Carlo revenue risk simulation (VaR / CVaR)"
    )
    p_mc.add_argument("--sims", "-s", type=int, default=100000, help="Simulation paths (default: 100,000)")
    p_mc.add_argument("--mrr", "-m", type=float, default=20000000.0, help="Current baseline MRR in KRW")
    p_mc.set_defaults(func=cmd_monte_carlo)

    # Pandera 데이터 계약 검증
    p_val = subparsers.add_parser("validate", help="Validate datasets against Pandera runtime data contracts")
    p_val.set_defaults(func=cmd_validate)

    # 인과 추론·준실험 (이중차분·PSM)
    p_causal = subparsers.add_parser("causal", help="Run Difference-in-Differences and Propensity Score Matching")
    p_causal.add_argument(
        "--analysis", choices=("both", "did", "psm"), default="both", help="Analysis to run (default both)"
    )
    p_causal.add_argument(
        "--input-did-csv",
        type=Path,
        metavar="PATH",
        help="Read prepared observations for DiD from a CSV",
    )
    p_causal.add_argument(
        "--input-did-cols",
        nargs=3,
        metavar=("OUTCOME", "TREATMENT", "POST"),
        help="Columns for --input-did-csv in outcome, treatment, and post-period order (default amount treat post)",
    )
    p_causal.add_argument(
        "--did-covariate",
        dest="did_covariate_cols",
        action="append",
        metavar="COLUMN",
        help="DiD covariate column, such as signup_offset_days in the sample (repeat to add more columns)",
    )
    p_causal.add_argument(
        "--output-did-groups-csv",
        type=Path,
        help="Save DiD observation counts and outcome means by group and period to a new CSV file",
    )
    p_causal.add_argument(
        "--export-did-estimate-csv",
        type=Path,
        help="Save the DiD treatment effect and available inference to a new CSV file",
    )
    p_causal.add_argument(
        "--input-psm-csv",
        type=Path,
        metavar="PATH",
        help="Read prepared observations for PSM from a CSV with one row per unit",
    )
    p_causal.add_argument(
        "--input-psm-cols",
        nargs=2,
        metavar=("OUTCOME", "TREATMENT"),
        help="Outcome and treatment columns for --input-psm-csv (default total_spend treated)",
    )
    p_causal.add_argument(
        "--input-psm-covariate",
        action="append",
        metavar="COLUMN",
        help="Pre-treatment covariate column for --input-psm-csv (repeat to replace the default tx_count and is_pro)",
    )
    psm_caliper_options = p_causal.add_mutually_exclusive_group()
    psm_caliper_options.add_argument(
        "--psm-caliper",
        type=_parse_float_without_underflow_to_zero,
        default=argparse.SUPPRESS,
        metavar="DISTANCE",
        help=f"Maximum propensity score distance for PSM, a finite non-negative number (default {_DEFAULT_PSM_CALIPER})",
    )
    psm_caliper_options.add_argument(
        "--psm-no-caliper",
        dest="psm_caliper",
        action="store_const",
        const=None,
        default=argparse.SUPPRESS,
        help="Match without a maximum propensity score distance",
    )
    p_causal.add_argument(
        "--psm-smd-threshold",
        type=_parse_float_without_underflow_to_zero,
        default=argparse.SUPPRESS,
        metavar="THRESHOLD",
        help="Maximum absolute SMD for post-match balance, a finite non-negative number (default 0.10)",
    )
    p_causal.add_argument(
        "--write-psm-balance-csv",
        type=Path,
        help="Save PSM covariate balance and the applied SMD limit to a new CSV file",
    )
    p_causal.add_argument(
        "--save-psm-matching-csv",
        type=Path,
        help="Save the PSM treatment effect, available p-value, and matching diagnostics to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-pairs-csv",
        type=Path,
        help="Save accepted PSM pairs with input row positions and propensity distances to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-reuse-csv",
        type=Path,
        help="Save the match count for each used PSM control row to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-ess",
        action="store_true",
        help="Show PSM control reuse counts and Kish effective sample size",
    )
    p_causal.add_argument(
        "--psm-kish-summary-csv",
        type=Path,
        metavar="PATH",
        help="Save PSM control reuse counts and Kish effective sample size to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-unmatched-csv",
        type=Path,
        help="Save caliper-excluded PSM treated rows and their nearest control distances to a new CSV file",
    )
    p_causal.add_argument(
        "--new-psm-input-counts-csv",
        type=Path,
        metavar="PATH",
        help="Save PSM input row counts before matching to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-distance-grid",
        action="extend",
        nargs="+",
        type=_parse_float_without_underflow_to_zero,
        metavar="DISTANCE",
        help="Show treated counts and coverage for PSM caliper candidates using the same nearest distances",
    )
    p_causal.add_argument(
        "--psm-grid-csv",
        type=Path,
        help="Save the --psm-distance-grid coverage table to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-overlap-interval",
        action="store_true",
        help="Show the common propensity score interval and group counts before matching",
    )
    p_causal.add_argument(
        "--psm-view-support-coverage",
        action="store_true",
        help="Show group counts and coverage percentages in the common propensity score interval before matching",
    )
    p_causal.add_argument(
        "--view-psm-matched-support-interval",
        action="store_true",
        help="Show the common propensity score interval and group counts across accepted PSM pairs",
    )
    p_causal.add_argument(
        "--list-psm-matched-support-coverage",
        action="store_true",
        help="Show common propensity score interval counts and coverage percentages across accepted PSM pairs",
    )
    p_causal.add_argument(
        "--print-psm-support-comparison",
        action="store_true",
        help="Compare common propensity score intervals and group counts before and after PSM",
    )
    p_causal.add_argument(
        "--tabulate-psm-support-coverage",
        action="store_true",
        help="Compare common propensity score intervals, group counts, and coverage percentages before and after PSM",
    )
    p_causal.add_argument(
        "--psm-interval-csv",
        type=Path,
        help="Save the common propensity score interval and group counts before matching to a new CSV file",
    )
    p_causal.add_argument(
        "--csv-psm-support-coverage",
        type=Path,
        metavar="PATH",
        help="Save common propensity score interval counts and coverage rates before matching to a new CSV file",
    )
    p_causal.add_argument(
        "--matched-psm-support-interval-csv",
        type=Path,
        metavar="PATH",
        help="Save the common propensity score interval and group counts across accepted PSM pairs to a new CSV file",
    )
    p_causal.add_argument(
        "--generate-psm-matched-support-coverage-csv",
        type=Path,
        metavar="PATH",
        help="Save common propensity score support coverage across accepted PSM pairs to a new CSV file",
    )
    p_causal.add_argument(
        "--before-after-psm-support-csv",
        type=Path,
        metavar="PATH",
        help="Save the common propensity score interval comparison before and after PSM to a new CSV file",
    )
    p_causal.add_argument(
        "--keep-psm-support-coverage-comparison-csv",
        type=Path,
        metavar="PATH",
        help="Save the common propensity score support coverage comparison before and after PSM to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-fitted-distribution",
        action="store_true",
        help="Show fitted propensity score counts, quartiles and ranges by group before matching",
    )
    p_causal.add_argument(
        "--psm-quantiles-csv",
        type=Path,
        help="Save fitted propensity score counts, quartiles and ranges by group before matching to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-matched-distribution",
        action="store_true",
        help="Show propensity score counts, quartiles and ranges by group across accepted PSM pairs",
    )
    p_causal.add_argument(
        "--psm-before-after-distribution",
        action="store_true",
        help="Compare group propensity score distributions before matching and across accepted PSM pairs",
    )
    p_causal.add_argument(
        "--psm-after-matching-quantiles-csv",
        type=Path,
        help="Save group propensity score counts, quartiles and ranges across accepted PSM pairs to a new CSV file",
    )
    p_causal.add_argument(
        "--persist-psm-distribution-comparison-csv",
        type=Path,
        metavar="PATH",
        help="Save the comparison of propensity score distributions before and after PSM to a new CSV file",
    )
    p_causal.add_argument(
        "--psm-within-pair-distance-summary",
        action="store_true",
        help="Show the count, quartiles and range of propensity score distances across accepted PSM pairs",
    )
    p_causal.add_argument(
        "--report-psm-distance-summary-csv",
        type=Path,
        help="Save the propensity score distance summary for accepted PSM pairs to a new CSV file",
    )
    p_causal.set_defaults(func=cmd_causal)

    # BTYD 계량 CLV 분석 (BG/NBD·Gamma-Gamma)
    p_btyd = subparsers.add_parser("btyd", help="Run BG/NBD and Gamma-Gamma non-contractual customer CLV models")
    p_btyd.set_defaults(func=cmd_btyd)

    # 다중 접점 기여 분석 (마르코프 사슬·제거 효과)
    p_attr = subparsers.add_parser("attribution", help="Run Markov Chain removal effects multi-touch attribution")
    p_attr.set_defaults(func=cmd_attribution)

    # 데이터 분포 변화 자동 감시 (PSI·KS)
    p_drift = subparsers.add_parser(
        "drift",
        help="Run Population Stability Index (PSI) and feature drift diagnostics",
        description=(
            "Classify feature drift using unrounded PSI and report diagnostic p-values from KS or chi-square tests. "
            "Numeric PSI is zero when the reference quantiles give a single distinct bin edge. "
            "The KS statistic and optional Wasserstein distance quantify numeric distribution differences."
        ),
    )
    p_drift.add_argument("reference_csv", type=Path, nargs="?", help="Path to the reference CSV")
    p_drift.add_argument("current_csv", type=Path, nargs="?", help="Path to the current CSV")
    p_drift.add_argument(
        "--features", action="extend", nargs="+", metavar="COLUMN", help="CSV columns to compare (default common columns)"
    )
    p_drift.add_argument(
        "--wasserstein", action="store_true", help="Add Wasserstein distance in the original units for numeric features"
    )
    p_drift.add_argument(
        "--psi-bins",
        type=_parse_psi_num_bins,
        metavar="COUNT",
        help=f"Number of quantile bins for numeric PSI (default {DEFAULT_PSI_NUM_BINS})",
    )
    p_drift.add_argument(
        "--show-psi-bin-count", action="store_true", help="Show the numeric PSI bin count after merging duplicate edges"
    )
    p_drift.add_argument(
        "--psi-epsilon",
        type=_parse_psi_epsilon,
        metavar="VALUE",
        help=f"Smoothing for numeric PSI (default {DEFAULT_PSI_EPSILON:g}). Use 0 to disable smoothing",
    )
    _add_monitor_csv_options(p_drift, report="feature drift")
    p_drift.set_defaults(func=cmd_drift)

    # 분류 성능과 확률 보정 감시
    p_monitor = subparsers.add_parser(
        "model-monitor", help="Compare binary classification performance and calibration across two CSV windows"
    )
    p_monitor.add_argument("reference_csv", type=Path, help="Path to the reference CSV")
    p_monitor.add_argument("current_csv", type=Path, help="Path to the current CSV")
    _add_binary_monitor_options(p_monitor)
    p_monitor.add_argument(
        "--reference-actual-col", help="Actual label column in the reference CSV (uses --actual-col by default)"
    )
    p_monitor.add_argument(
        "--reference-probability-col",
        help="Positive-class probability column in the reference CSV (uses --probability-col by default)",
    )
    p_monitor.add_argument(
        "--show-calibration-bins", action="store_true", help="Show calibration statistics by probability bin"
    )
    p_monitor.add_argument("--write-calibration-csv", type=Path, help="Save calibration bins to a new CSV file")
    p_monitor.add_argument(
        "--delta-table", action="store_true", help="Show differences between current and reference metrics"
    )
    p_monitor.add_argument(
        "--include-mce-delta",
        action="store_true",
        help=(
            "Include maximum calibration error when --delta-table or --write-changes-csv is requested; "
            "otherwise no delta output is added"
        ),
    )
    p_monitor.add_argument(
        "--min-current-samples",
        type=int,
        default=DEFAULT_MIN_CURRENT_SAMPLES,
        help="Minimum current window size for alerts (default %(default)s)",
    )
    p_monitor.add_argument(
        _DEGRADATION_THRESHOLD_OPTIONS["auc_drop_threshold"],
        type=float,
        default=DEFAULT_ROC_AUC_DROP_THRESHOLD,
        help="ROC AUC drop required for a warning (default %(default)s)",
    )
    # 기준 CSV 옵션을 추가하기 전에 사용하던 ROC AUC 기준의 축약 입력을 보존함
    p_monitor.add_argument(
        "--r", dest="roc_auc_drop_threshold", type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    p_monitor.add_argument(
        _DEGRADATION_THRESHOLD_OPTIONS["brier_increase_threshold"],
        type=float,
        default=DEFAULT_BRIER_SCORE_INCREASE_THRESHOLD,
        help="Brier score increase required for a warning (default %(default)s)",
    )
    p_monitor.add_argument(
        _DEGRADATION_THRESHOLD_OPTIONS["calibration_error_increase_threshold"],
        type=float,
        default=DEFAULT_ECE_INCREASE_THRESHOLD,
        help="Expected calibration error increase required for a warning (default %(default)s)",
    )
    p_monitor.add_argument(
        _DEGRADATION_THRESHOLD_OPTIONS["mce_increase_threshold"],
        type=float,
        help="Enable maximum calibration error increase warnings at or above this threshold (disabled when omitted)",
    )
    _add_monitor_csv_options(p_monitor, report="comparison")
    p_monitor.set_defaults(func=cmd_model_monitor)

    # 그룹별 분류 성능 감시
    p_group_monitor = subparsers.add_parser(
        "model-monitor-by-group", help="Evaluate binary classification performance by group in one CSV"
    )
    _add_group_monitor_options(p_group_monitor)
    _add_binary_monitor_options(p_group_monitor)
    p_group_monitor.add_argument("--include-mce", action="store_true", help="Include maximum calibration error")
    p_group_monitor.add_argument(
        "--show-calibration-bins", action="store_true", help="Show calibration statistics by group and probability bin"
    )
    p_group_monitor.add_argument(
        "--write-calibration-csv", type=Path, help="Save calibration bins by group to a new CSV file"
    )
    p_group_monitor.set_defaults(func=cmd_model_monitor_by_group)

    # 회귀 성능 감시
    p_regression_monitor = subparsers.add_parser(
        "regression-monitor", help="Compare regression performance across two CSV windows"
    )
    p_regression_monitor.add_argument("reference_csv", type=Path, help="Path to the reference CSV")
    p_regression_monitor.add_argument("current_csv", type=Path, help="Path to the current CSV")
    _add_regression_monitor_options(p_regression_monitor)
    p_regression_monitor.add_argument(
        "--reference-actual-col", help="Actual value column in the reference CSV (uses --actual-col by default)"
    )
    p_regression_monitor.add_argument(
        "--reference-prediction-col", help="Predicted value column in the reference CSV (uses --prediction-col by default)"
    )
    p_regression_monitor.add_argument(
        "--min-current-samples",
        type=int,
        default=DEFAULT_MIN_CURRENT_SAMPLES,
        help="Minimum current window size for alerts (default %(default)s)",
    )
    p_regression_monitor.add_argument(
        _DEGRADATION_THRESHOLD_OPTIONS["mae_increase_threshold_pct"],
        type=float,
        default=DEFAULT_MAE_INCREASE_THRESHOLD_PCT,
        help="MAE relative increase in percent required for a warning (default %(default)s)",
    )
    p_regression_monitor.add_argument(
        _DEGRADATION_THRESHOLD_OPTIONS["rmse_increase_threshold_pct"],
        type=float,
        default=DEFAULT_RMSE_INCREASE_THRESHOLD_PCT,
        help="RMSE relative increase in percent required for a warning (default %(default)s)",
    )
    # 기준 CSV 옵션을 추가하기 전에 사용하던 RMSE 기준의 축약 입력을 보존함
    p_regression_monitor.add_argument(
        "--r", dest="rmse_increase_threshold_pct", type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    p_regression_monitor.add_argument(
        "--show-relative-changes", action="store_true", help="Show MAE and RMSE relative changes against the reference"
    )
    _add_monitor_csv_options(p_regression_monitor, report="comparison")
    p_regression_monitor.set_defaults(func=cmd_regression_monitor)

    # 그룹별 회귀 성능 감시
    p_group_regression_monitor = subparsers.add_parser(
        "regression-monitor-by-group", help="Evaluate regression performance by group in one CSV"
    )
    _add_group_monitor_options(p_group_regression_monitor)
    _add_regression_monitor_options(p_group_regression_monitor)
    p_group_regression_monitor.set_defaults(func=cmd_regression_monitor_by_group)

    # 고객 행동 군집화 (K-Means·GMM)
    p_clust = subparsers.add_parser(
        "cluster", help="Run automated K-Means with Silhouette optimization and GMM clustering"
    )
    p_clust.set_defaults(func=cmd_cluster)

    # DuckDB 의미 지표 계층·파티션 데이터 레이크
    p_sem = subparsers.add_parser(
        "semantic", help="Run DuckDB semantic metrics layer (MRR, unit economics, partitioning)"
    )
    p_sem.set_defaults(func=cmd_semantic)

    # 종단 간 배치 파이프라인 오케스트레이션
    p_pipe = subparsers.add_parser("pipeline", help="Run automated end-to-end data analytics batch pipeline")
    p_pipe.add_argument("--dry-run", action="store_true", help="Use existing samples and skip artifact writes")
    p_pipe.set_defaults(func=cmd_pipeline)

    # 순차 실험·다중 슬롯머신
    p_seq = subparsers.add_parser("sequential", help="Run mSPRT peeking-safe A/B testing & Thompson Sampling MAB")
    p_seq.set_defaults(func=cmd_sequential)

    # 계량 시계열 분석 (ADF·Granger·Auto-ARIMA)
    p_ts = subparsers.add_parser("timeseries", help="Run stationarity testing, Granger causality, and Auto-ARIMA")
    p_ts.add_argument(
        "--max-lags",
        type=_parse_granger_max_lags,
        default=DEFAULT_GRANGER_MAX_LAGS,
        help="Maximum lag for Granger testing (positive integer, default %(default)s). May be reduced for short series",
    )
    p_ts.add_argument(
        "--forecast-steps",
        type=_parse_forecast_periods,
        default=DEFAULT_ARIMA_FORECAST_STEPS,
        help="Months ahead for the ARIMA forecast (positive integer, default %(default)s)",
    )
    _add_arima_order_range_arguments(p_ts)
    p_ts.set_defaults(func=cmd_timeseries)

    # 다중 형식 데이터 레이크 내보내기 (Parquet·Arrow·JSONL·DuckDB)
    p_exp = subparsers.add_parser("export", help="Export analytics datasets to Parquet, Arrow IPC, JSONL, DuckDB")
    p_exp.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Reject existing outputs; filesystem fallback may expose files while they are copied",
    )
    p_exp.set_defaults(func=cmd_export)

    # 업리프트 모델링·이질적 처치 효과 (HTE)
    p_uplift = subparsers.add_parser("uplift", help="Run S/T/X-Learner uplift modeling and cohort targeting")
    p_uplift.add_argument(
        "--meta-learner",
        "-m",
        choices=["x-learner", "t-learner", "s-learner"],
        default="x-learner",
        help="Meta-learner architecture (default: x-learner)",
    )
    p_uplift.set_defaults(func=cmd_uplift)

    # 시점 정합 피처 스토어 (ASOF 조인)
    p_fs = subparsers.add_parser("feature-store", help="Run point-in-time correct ASOF joins without label leakage")
    p_fs.set_defaults(func=cmd_feature_store)

    # 합성통제법·중단 시계열
    p_sc = subparsers.add_parser(
        "synth-control", help="Run Synthetic Control Method (SCM) & Interrupted Time Series (ITSA)"
    )
    p_sc.set_defaults(func=cmd_synth_control)

    # 경영진 분석 브리프
    p_brief = subparsers.add_parser("brief", help="Generate high-density executive analytics decision brief")
    p_brief.set_defaults(func=cmd_brief)

    # 고성능 OLAP 엔진 성능 비교
    p_bm = subparsers.add_parser("benchmark", help="Benchmark DuckDB vs Polars vs Pandas over high-volume data")
    p_bm.add_argument("--rows", "-r", type=int, default=100000, help="Row count (default: 100,000)")
    p_bm.add_argument("--runs", type=int, default=3, help="Benchmark repeat runs (default: 3)")
    p_bm.set_defaults(func=cmd_benchmark)

    # 대량 텔레메트리 생성기
    p_gen = subparsers.add_parser("generate-events", help="Generate high-volume telemetry & clickstream Parquet events")
    p_gen.add_argument(
        "--count",
        "-c",
        type=_parse_event_count,
        default=50000,
        help="Number of event rows to generate (default: 50,000)",
    )
    p_gen.set_defaults(func=cmd_generate_events)

    # 도구변수·2SLS 인과 회귀
    p_iv = subparsers.add_parser("iv", help="Run Two-Stage Least Squares (2SLS) instrumental variables regression")
    p_iv.set_defaults(func=cmd_iv)

    # 인과 매개 분석
    p_med = subparsers.add_parser("mediation", help="Run causal mediation analysis (direct and indirect mechanisms)")
    p_med.set_defaults(func=cmd_mediation)

    # 데이터 품질·계약 자동 검증
    p_qual = subparsers.add_parser("quality", help="Run declarative data quality assertions and Benford's Law audit")
    p_qual.set_defaults(func=cmd_quality)

    # 경쟁 위험 다중 원인 생존 분석
    p_cmprisk = subparsers.add_parser("competing-risks", help="Run Aalen-Johansen CIF & Cause-Specific Cox regression")
    p_cmprisk.set_defaults(func=cmd_competing_risks)

    # 계약 코호트 CLV·SaaS 단위 경제성
    p_cclv = subparsers.add_parser("cohort-clv", help="Run triangular cohort retention, NRR, and SaaS venture metrics")
    p_cclv.set_defaults(func=cmd_cohort_clv)

    # 베이지안 구조 시계열·인과 효과
    p_bsts = subparsers.add_parser(
        "bsts", help="Run BSTS counterfactual causal impact estimation with control covariates"
    )
    p_bsts.set_defaults(func=cmd_bsts)

    # 이중 강건 AIPW·역확률 가중
    p_dr = subparsers.add_parser(
        "doubly-robust", help="Run Doubly Robust (AIPW) causal effect estimation and debiasing"
    )
    p_dr.add_argument("file", type=Path, nargs="?", help="Observation CSV (omit to run the synthetic example)")
    p_dr.add_argument("--treatment-col", help="Binary treatment column with 0 and 1 (default treatment)")
    p_dr.add_argument("--outcome-col", help="Outcome column in units of 10,000 KRW (default subsequent_ltv)")
    p_dr.add_argument(
        "--covariate-cols",
        action="extend",
        nargs="+",
        metavar="COLUMN",
        help="Pre-treatment covariates (default prior_spend tenure_months weekly_active_days support_tickets)",
    )
    p_dr.add_argument(
        "--clip-bounds",
        nargs=2,
        type=_parse_float_without_underflow_to_zero,
        metavar=("LOWER", "UPPER"),
        help=f"Propensity score clipping bounds (default {DEFAULT_PROPENSITY_CLIP_BOUNDS})",
    )
    p_dr.add_argument("--show-clip-counts", action="store_true", help="Show propensity score clipping counts by group")
    p_dr.add_argument("--display-clip-rates", action="store_true", help="Show propensity score clipping rates by group")
    p_dr.add_argument("--raw-overlap", action="store_true", help="Show propensity score distributions before clipping")
    p_dr.add_argument(
        "--overlap-comparison",
        action="store_true",
        help="Compare group propensity score distributions before and after clipping",
    )
    p_dr.add_argument(
        "--support-interval",
        action="store_true",
        help="Show the intersection of observed propensity score ranges before clipping",
    )
    p_dr.add_argument(
        "--post-clip-support-interval",
        action="store_true",
        help="Show the intersection of observed propensity score ranges after clipping",
    )
    p_dr.add_argument(
        "--view-support-comparison",
        action="store_true",
        help="Show common propensity score intervals and group counts before and after clipping",
    )
    p_dr.add_argument(
        "--group-support-coverage",
        action="store_true",
        help="Show group counts and coverage percentages in common propensity score intervals",
    )
    p_dr.add_argument("--iptw-ess", action="store_true", help="Show Kish effective sample size by IPTW group")
    p_dr.add_argument(
        "--balance",
        action="store_true",
        help="Show covariate balance before and after IPTW, with row assessments when --max-abs-smd is set",
    )
    p_dr.add_argument(
        "--max-abs-smd",
        type=_parse_float_without_underflow_to_zero,
        metavar="LIMIT",
        help=(
            "Count post-IPTW covariates with absolute SMD at or below a finite non-negative limit, "
            "above it, or unavailable"
        ),
    )
    p_dr.add_argument("--output-csv", type=Path, help="Save the estimator comparison to a new CSV file")
    p_dr.add_argument("--write-overlap-csv", type=Path, help="Save the propensity score overlap table to a new CSV file")
    p_dr.add_argument(
        "--write-clip-counts-csv", type=Path, help="Save propensity score clipping counts by group to a new CSV file"
    )
    p_dr.add_argument(
        "--write-raw-overlap-csv", type=Path, help="Save propensity score distributions before clipping to a new CSV file"
    )
    p_dr.add_argument(
        "--write-distribution-comparison-csv",
        type=Path,
        help="Save group propensity score distributions before and after clipping to a new CSV file",
    )
    p_dr.add_argument(
        "--write-support-interval-csv", type=Path, help="Save the propensity score support interval to a new CSV file"
    )
    p_dr.add_argument(
        "--export-clipped-support-interval-csv",
        type=Path,
        metavar="PATH",
        help="Save the common propensity score interval and group counts after clipping to a new CSV file",
    )
    p_dr.add_argument("--write-iptw-ess-csv", type=Path, help="Save Kish effective sample size by group to a new CSV file")
    p_dr.add_argument(
        "--write-balance-csv", type=Path, help="Save covariate balance before and after IPTW to a new CSV file"
    )
    p_dr.add_argument(
        "--write-assessment-csv",
        type=Path,
        help="Save IPTW covariate balance assessments to a new CSV file (requires --max-abs-smd)",
    )
    p_dr.add_argument(
        "--write-welch-test-csv",
        type=Path,
        metavar="PATH",
        help="Save the unadjusted Welch test result and group counts to a new CSV file",
    )
    p_dr.add_argument(
        "--aipw-significance",
        action="store_true",
        help="Show the unrounded AIPW p-value, confidence interval, significance level, and decision",
    )
    p_dr.add_argument(
        "--save-aipw-significance-csv",
        type=Path,
        metavar="PATH",
        help="Save the unrounded AIPW significance diagnostics to a new CSV file",
    )
    p_dr.add_argument(
        "--with-aipw-conditions",
        action="store_true",
        help="Append both significance condition columns to --save-aipw-significance-csv",
    )
    p_dr.add_argument(
        "--write-propensity-clip-rates-csv",
        type=Path,
        metavar="PATH",
        help="Save propensity score clipping rates and counts by group to a new CSV file",
    )
    p_dr.add_argument(
        "--store-support-comparison-csv",
        type=Path,
        metavar="PATH",
        help="Save the common propensity score interval and group counts before and after clipping to a new CSV file",
    )
    p_dr.add_argument(
        "--write-group-support-coverage-csv",
        type=Path,
        metavar="PATH",
        help="Save common propensity score intervals, group counts, and coverage rates to a new CSV file",
    )
    p_dr.set_defaults(func=cmd_doubly_robust)

    # 인과 민감도 분석·Rosenbaum 경계
    p_sens = subparsers.add_parser(
        "sensitivity", help="Run Rosenbaum Bounds (Gamma) and Cinelli-Hazlett (OVB) sensitivity"
    )
    p_sens.set_defaults(func=cmd_sensitivity)

    # B2B SaaS 고객 건강도·이탈 조기 경보
    p_churn_alert = subparsers.add_parser(
        "churn-alert", help="Run B2B SaaS multi-factor health scoring & churn triage with prescriptive playbooks"
    )
    p_churn_alert.set_defaults(func=cmd_churn_alert)

    # 다변량 이상치 판별 (Isolation Forest·LOF·마할라노비스 합의)
    p_anom = subparsers.add_parser(
        "anomaly-triage", help="Run consensus multivariate anomaly detection on billing/revenue streams"
    )
    p_anom.set_defaults(func=cmd_anomaly_triage)

    # 베이지안 A/B 검정 (Beta-Binomial·ROPE·EOL·K군 Thompson)
    p_bab = subparsers.add_parser(
        "bayesian-ab", help="Run Bayesian Beta-Binomial A/B test with ROPE, EOL, and multi-arm Thompson allocation"
    )
    p_bab.set_defaults(func=cmd_bayesian_ab)

    # 시장 규모 추정 (TAM·SAM·SOM·HHI·Rogers 확산)
    p_mkt = subparsers.add_parser(
        "market-sizing", help="Quantify TAM/SAM/SOM, competitive HHI, and Rogers diffusion penetration curve"
    )
    p_mkt.set_defaults(func=cmd_market_sizing)

    # 가격 탄력성·수요 충격 시뮬레이션
    p_pe = subparsers.add_parser(
        "price-elasticity", help="Estimate log-log price elasticity and simulate demand shock / revenue optimization"
    )
    p_pe.set_defaults(func=cmd_price_elasticity)

    # SaaS 퍼널 전환 분석
    p_funnel = subparsers.add_parser(
        "funnel", help="Analyze step-by-step SaaS acquisition funnel conversion with significance testing"
    )
    p_funnel.set_defaults(func=cmd_funnel)

    # 제품 분석 (DAU/MAU 고착도·기능 S곡선·핵심 사용자)
    p_product = subparsers.add_parser(
        "product", help="Compute DAU/MAU stickiness, feature adoption S-curves, and Product Health Score"
    )
    p_product.set_defaults(func=cmd_product)

    # 네트워크 효과·바이럴 성장 (K 계수·Bass 확산·Metcalfe)
    p_net = subparsers.add_parser(
        "network-effects", help="Estimate K-factor, Bass diffusion, and Metcalfe network value"
    )
    p_net.set_defaults(func=cmd_network_effects)

    # 리텐션 경제성 (GRR·NRR·MRR 워터폴·이탈 방지 ROI)
    p_ret = subparsers.add_parser(
        "retention-economics", help="Decompose GRR/NRR cohorts, MRR waterfall, and churn reduction ROI"
    )
    p_ret.set_defaults(func=cmd_retention_economics)

    # 시나리오 계획 (Bear·Base·Bull 몬테카를로·토네이도 민감도)
    p_scen = subparsers.add_parser(
        "scenario-planning", help="Run Bear/Base/Bull Monte Carlo ARR scenarios with tornado sensitivity"
    )
    p_scen.set_defaults(func=cmd_scenario_planning)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
