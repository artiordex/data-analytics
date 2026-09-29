"""Command Line Interface for Data Analytics Platform (Pure Analytics & Modeling)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

from data_analytics.ab_test import ABTestingEngine
from data_analytics.churn_model import ChurnPredictor
from data_analytics.config import (
    FIGURES_DIR,
    REPORTS_DIR,
    SAMPLES_DATA_DIR,
)
from data_analytics.forecasting import TimeSeriesForecaster
from data_analytics.loader import DataLoader
from data_analytics.metrics import MetricsCalculator
from data_analytics.profiling import DataProfiler
from data_analytics.reports import ReportGenerator
from data_analytics.rfm import RFMAnalyzer
from data_analytics.visualizer import Visualizer


def ensure_samples() -> tuple[Path, Path, Path]:
    tx_file = SAMPLES_DATA_DIR / "transactions.csv"
    users_file = SAMPLES_DATA_DIR / "user_signups.csv"
    funnel_file = SAMPLES_DATA_DIR / "funnel_events.csv"
    if not (tx_file.exists() and users_file.exists() and funnel_file.exists()):
        from data_analytics.generator import generate_datasets
        generate_datasets()
    return tx_file, users_file, funnel_file


def cmd_demo(_: argparse.Namespace) -> None:
    """Run end-to-end KPI analytics, cohort calculation, and reporting."""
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
    mrr_df = calc.calculate_mrr(tx_df, date_col="transaction_date", amount_col="amount", user_col="user_id")
    cohort_matrix = calc.calculate_cohort_retention(tx_df, user_col="user_id", date_col="transaction_date")
    stage_order = [
        "1. 방문(Visit)",
        "2. 가입(Signup)",
        "3. 온보딩(Onboarding)",
        "4. 활성 사용(Active)",
        "5. 유료 구독(Paid)",
    ]
    funnel_df = calc.calculate_funnel_conversion(funnel_df_raw, stage_order=stage_order)

    print("\n[최근 6개월 MRR 요약]")
    display_mrr = mrr_df.tail(6).copy()
    display_mrr["기준월"] = display_mrr["period"].dt.strftime("%Y-%m")
    display_mrr["MRR (원)"] = display_mrr["mrr"].apply(lambda v: f"{v:,.0f}")
    display_mrr["성장률"] = display_mrr["mrr_growth_pct"].apply(lambda v: f"{v:+.1f}%" if v == v else "-")
    display_mrr["유료고객수"] = display_mrr["paying_users"].apply(lambda v: f"{v:,}명")
    display_mrr["ARPU (원)"] = display_mrr["arpu"].apply(lambda v: f"{v:,.0f}")
    print(tabulate(
        display_mrr[["기준월", "MRR (원)", "성장률", "유료고객수", "ARPU (원)"]],
        headers="keys",
        tablefmt="pretty",
        showindex=False,
    ))

    print("\n[3/4] Generating publication-grade Seaborn visual charts...")
    fig_mrr = visualizer.plot_mrr_trend(mrr_df)
    fig_cohort = visualizer.plot_cohort_heatmap(cohort_matrix)
    fig_funnel = visualizer.plot_funnel(funnel_df)
    fig_channel = visualizer.plot_channel_distribution(users_df)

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
    """Perform RFM customer segmentation and strategic recommendations."""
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
    print(tabulate(display_sum[cols], headers=["세그먼트", "고객수", "비중", "총매출 (원)", "매출비중", "최근주문", "주문횟수", "액션 전략"], tablefmt="pretty", showindex=False))

    print("\n[Top 5 VIP 최우수 고객 (Champions)]")
    champions = rfm_df[rfm_df["segment"] == "Champions"].sort_values("monetary", ascending=False).head(5)
    champ_disp = champions[["user_id", "recency", "frequency", "monetary", "avg_order_value", "rfm_score"]].copy()
    champ_disp["monetary"] = champ_disp["monetary"].apply(lambda v: f"{v:,.0f} 원")
    champ_disp["avg_order_value"] = champ_disp["avg_order_value"].apply(lambda v: f"{v:,.0f} 원")
    print(tabulate(champ_disp, headers=["고객ID", "최근주문(일전)", "주문횟수", "총결제액", "AOV", "RFM스코어"], tablefmt="pretty", showindex=False))
    print()


def cmd_ab_test(args: argparse.Namespace) -> None:
    """Perform statistical A/B hypothesis testing."""
    print("\n==================================================================")
    print(" 🧪 Statistical A/B Testing & Hypothesis Testing Engine")
    print("==================================================================\n")

    if args.type == "proportion":
        # Conversion rate test
        res = ABTestingEngine.test_proportions(
            count_a=args.conv_a,
            nobs_a=args.size_a,
            count_b=args.conv_b,
            nobs_b=args.size_b,
            alpha=args.alpha,
        )
        print(f"  [실험 유형] {res.metric_type}")
        print(f"  [분석 기법] {res.test_method}")
        print("-" * 65)
        print(f"  대조군 (Group A) : 표본 {res.group_a_size:,}명 | 전환율 {res.group_a_metric*100:.2f}%")
        print(f"  실험군 (Group B) : 표본 {res.group_b_size:,}명 | 전환율 {res.group_b_metric*100:.2f}%")
        print("-" * 65)
        print(f"  절대 차이 (Diff) : {res.absolute_diff*100:+.2f}%p")
        print(f"  상대 리프트 (Lift): {res.relative_lift_pct:+.2f}%")
        print(f"  95% 신뢰구간 (CI): [{res.ci_lower*100:+.2f}%p, {res.ci_upper*100:+.2f}%p]")
        print(f"  검정 통계량 (Z)  : {res.test_statistic}")
        print(f"  p-value          : {res.p_value} ({'유의미함 (p < ' + str(args.alpha) + ')' if res.is_significant else '유의미하지 않음'})")
        print(f"  통계적 유의성    : {'✅ 채택 (Statistically Significant)' if res.is_significant else '❌ 기각 (Not Significant)'}")
        print("-" * 65)
        print(f"  💡 최종 권고     : {res.recommendation}\n")


def cmd_churn(args: argparse.Namespace) -> None:
    """Run machine learning customer churn predictive modeling."""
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
    feat_table = [[k, f"{v*100:.2f}%"] for k, v in list(eval_res.feature_importances.items())[:5]]
    print(tabulate(feat_table, headers=["행동 특성 변수", "기여도"], tablefmt="pretty"))

    print("\n[이탈 위험 최상위 고객 리스트 (Critical Risk Top 5)]")
    top_churn = results_df[results_df["risk_tier"] == "CRITICAL"].head(5).copy()
    top_churn["total_spend"] = top_churn["total_spend"].apply(lambda v: f"{v:,.0f} 원")
    disp_cols = ["user_id", "total_spend", "transaction_count", "days_since_last_payment", "churn_probability", "risk_tier"]
    print(tabulate(top_churn[disp_cols], headers=["고객ID", "누적결제액", "결제횟수", "마지막결제일(일전)", "이탈확률", "위험등급"], tablefmt="pretty", showindex=False))
    print()


def cmd_forecast(args: argparse.Namespace) -> None:
    """Run time-series decomposition and revenue forecasting."""
    tx_file, _, _ = ensure_samples()
    loader = DataLoader()
    tx_df = loader.read_csv(tx_file)
    calc = MetricsCalculator()
    mrr_df = calc.calculate_mrr(tx_df)

    periods_ahead = args.periods
    print(f"\n[*] Running Time-Series Decomposition & Holt-Winters Forecasting (Next {periods_ahead} Months)...")
    res = TimeSeriesForecaster.forecast_metric(mrr_df, periods_ahead=periods_ahead)

    print(f"\n[모델 적합도: MAPE {res.mape:.1f}% | RMSE {res.rmse:,.0f}원 | 트렌드 방향: {res.trend_direction}]")
    print("\n[향후 3개월 MRR 매출 예측치 (95% 신뢰구간)]")

    fc_df = res.forecast_series.copy()
    fc_df["예측월"] = fc_df["period"].dt.strftime("%Y-%m")
    fc_df["예측 MRR (원)"] = fc_df["forecast_value"].apply(lambda v: f"{v:,.0f}")
    fc_df["최소 하한 (Lower 95%)"] = fc_df["lower_bound"].apply(lambda v: f"{v:,.0f}")
    fc_df["최대 상한 (Upper 95%)"] = fc_df["upper_bound"].apply(lambda v: f"{v:,.0f}")

    print(tabulate(fc_df[["예측월", "예측 MRR (원)", "최소 하한 (Lower 95%)", "최대 상한 (Upper 95%)"]], headers="keys", tablefmt="pretty", showindex=False))
    print()


def cmd_profile(args: argparse.Namespace) -> None:
    """Run deep statistical distribution profiling and anomaly detection."""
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
    """Inspect dataset schema and health."""
    p = Path(args.file)
    if not p.exists():
        print(f"File not found: {p}")
        sys.exit(1)

    loader = DataLoader()
    df = loader.read_parquet(p) if p.suffix in [".parquet", ".pq"] else loader.read_csv(p)
    overview = loader.dataset_overview(df)

    print(f"\n[Dataset Overview: {p.name}]")
    print(f"  Total Rows: {overview['total_rows']:,} | Total Columns: {overview['total_columns']} | Memory: {overview['memory_mb']} MB\n")
    print(tabulate(overview["columns"], headers="keys", tablefmt="pretty", showindex=False))
    print()


def cmd_query(args: argparse.Namespace) -> None:
    """Execute DuckDB SQL query."""
    loader = DataLoader()
    df = loader.query_duckdb(args.sql)
    print(f"\n[DuckDB SQL Result: {len(df):,} rows returned]\n")
    print(tabulate(df.head(args.limit), headers="keys", tablefmt="pretty", showindex=False))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="data-analytics",
        description="Startup Pure Data Analytics, Statistical Inference & Machine Learning Platform",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 1. Demo
    p_demo = subparsers.add_parser("demo", help="Run full KPI analytics pipeline")
    p_demo.set_defaults(func=cmd_demo)

    # 2. RFM Segmentation
    p_rfm = subparsers.add_parser("rfm", help="Run RFM customer segmentation and LTV analysis")
    p_rfm.add_argument("--file", "-f", default=None, help="Path to transactions CSV")
    p_rfm.set_defaults(func=cmd_rfm)

    # 3. A/B Testing
    p_ab = subparsers.add_parser("ab-test", help="Run statistical A/B hypothesis testing")
    p_ab.add_argument("--type", choices=["proportion", "continuous"], default="proportion")
    p_ab.add_argument("--size-a", type=int, default=5000, help="Group A sample size")
    p_ab.add_argument("--conv-a", type=int, default=250, help="Group A conversions")
    p_ab.add_argument("--size-b", type=int, default=5000, help="Group B sample size")
    p_ab.add_argument("--conv-b", type=int, default=320, help="Group B conversions")
    p_ab.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    p_ab.set_defaults(func=cmd_ab_test)

    # 4. Churn Prediction
    p_churn = subparsers.add_parser("churn", help="Train predictive churn model and score customer risk")
    p_churn.set_defaults(func=cmd_churn)

    # 5. Time Series Forecast
    p_fc = subparsers.add_parser("forecast", help="Decompose time series and forecast revenue")
    p_fc.add_argument("--periods", "-p", type=int, default=3, help="Months ahead to forecast")
    p_fc.set_defaults(func=cmd_forecast)

    # 6. Deep Statistical Profiling
    p_prof = subparsers.add_parser("profile", help="Run statistical distribution profiling & anomaly detection")
    p_prof.add_argument("file", help="Path to CSV or Parquet file")
    p_prof.set_defaults(func=cmd_profile)

    # 7. Basic Stats
    p_stats = subparsers.add_parser("stats", help="Inspect dataset schema and health")
    p_stats.add_argument("file", help="Path to CSV or Parquet file")
    p_stats.set_defaults(func=cmd_stats)

    # 8. DuckDB SQL Query
    p_query = subparsers.add_parser("query", help="Execute DuckDB SQL query over data files")
    p_query.add_argument("sql", help="SQL query string")
    p_query.add_argument("--limit", "-l", type=int, default=20, help="Row limit for terminal output")
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
