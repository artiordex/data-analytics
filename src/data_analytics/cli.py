"""Command Line Interface for Data Analytics Platform."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tabulate import tabulate

from data_analytics.config import (
    FIGURES_DIR,
    REPORTS_DIR,
    SAMPLES_DATA_DIR,
    setup_korean_font,
)
from data_analytics.loader import DataLoader
from data_analytics.metrics import MetricsCalculator
from data_analytics.reports import ReportGenerator
from data_analytics.visualizer import Visualizer


def cmd_demo(_: argparse.Namespace) -> None:
    """Run end-to-end analytics workflow: sample generation, KPI calculation, visualization, and reporting."""
    print("\n==================================================================")
    print(" 🚀 Startup Business Analytics & KPI Reporting Pipeline (Demo)")
    print("==================================================================\n")

    # 1. Check or generate sample datasets
    tx_file = SAMPLES_DATA_DIR / "transactions.csv"
    users_file = SAMPLES_DATA_DIR / "user_signups.csv"
    funnel_file = SAMPLES_DATA_DIR / "funnel_events.csv"

    if not (tx_file.exists() and users_file.exists() and funnel_file.exists()):
        from data_analytics.generator import generate_datasets
        generate_datasets()

    loader = DataLoader()
    visualizer = Visualizer()
    calc = MetricsCalculator()
    reporter = ReportGenerator()

    # 2. Ingest Data
    print("[1/4] Loading and parsing datasets...")
    tx_df = loader.read_csv(tx_file)
    users_df = loader.read_csv(users_file)
    funnel_df_raw = loader.read_csv(funnel_file)
    print(f"  ✓ Transactions: {len(tx_df):,} rows")
    print(f"  ✓ User Signups: {len(users_df):,} rows")
    print(f"  ✓ Funnel Events: {len(funnel_df_raw):,} rows\n")

    # 3. Calculate Core Metrics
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

    # Print summary table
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

    # 4. Generate Visualizations
    print("\n[3/4] Generating publication-grade Seaborn & Matplotlib visual charts...")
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
    print(f"  ✓ {fig_mrr.name} (MRR & Paying Users Dual Axis)")
    print(f"  ✓ {fig_cohort.name} (Cohort Retention Triangular Heatmap)")
    print(f"  ✓ {fig_funnel.name} (Conversion Funnel Horizontal Bar)")
    print(f"  ✓ {fig_channel.name} (Acquisition Channel Distribution Donut)")

    # 5. Generate Executive Reports
    print("\n[4/4] Compiling Executive Markdown & HTML Reports...")
    md_report, html_report = reporter.generate_executive_report(mrr_df, cohort_matrix, funnel_df, figures)
    print(f"  ✓ Markdown Report : {md_report}")
    print(f"  ✓ HTML Report     : {html_report}")

    print("\n==================================================================")
    print(" 🎉 Pipeline Finished Successfully! All reports and figures ready.")
    print("==================================================================\n")


def cmd_stats(args: argparse.Namespace) -> None:
    """Inspect dataset statistics and schema."""
    path = Path(args.file)
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)

    loader = DataLoader()
    df = loader.read_parquet(path) if path.suffix in [".parquet", ".pq"] else loader.read_csv(path)
    overview = loader.dataset_overview(df)

    print(f"\n[Dataset Overview: {path.name}]")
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
        description="Startup Business Analytics & Reporting Platform",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    p_demo = subparsers.add_parser("demo", help="Run full demo analytics pipeline (KPI, charts, report)")
    p_demo.set_defaults(func=cmd_demo)

    p_stats = subparsers.add_parser("stats", help="Inspect dataset schema and health")
    p_stats.add_argument("file", help="Path to CSV or Parquet file")
    p_stats.set_defaults(func=cmd_stats)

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
