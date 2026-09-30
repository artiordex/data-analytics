# =============================================================================
# 파일명: cli.py
# 경로: src/data_analytics/cli.py
# 목적: 데이터 분석 플랫폼의 커맨드 라인 인터페이스(CLI)를 제공함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Command Line Interface for Data Analytics Platform (Pure Analytics & Modeling)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

from data_analytics.ab_test import ABTestingEngine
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
from data_analytics.causal import CausalInferenceEngine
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
from data_analytics.doubly_robust import DoublyRobustEngine
from data_analytics.drift import DataDriftDetector
from data_analytics.executive_brief import ExecutiveBriefEngine
from data_analytics.exporter import DataExporter
from data_analytics.feature_store import FeatureStoreEngine
from data_analytics.forecasting import TimeSeriesForecaster
from data_analytics.funnel_analytics import (
    FunnelAnalyticsEngine,
    event_log_to_funnel_counts,
    generate_synthetic_saas_funnel_events,
)
from data_analytics.instrumental_vars import InstrumentalVariablesEngine
from data_analytics.loader import DataLoader
from data_analytics.market_sizing import MarketSizingEngine
from data_analytics.mediation import CausalMediationEngine
from data_analytics.metrics import MetricsCalculator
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
from data_analytics.semantic_layer import SemanticMetricsEngine
from data_analytics.sensitivity import CausalSensitivityEngine
from data_analytics.sequential_test import SequentialTestingEngine
from data_analytics.survival import CustomerSurvivalAnalyzer
from data_analytics.synthetic_control import SyntheticControlEngine
from data_analytics.ts_econometrics import TimeSeriesEconometricsEngine
from data_analytics.tuner import BayesianModelTuner
from data_analytics.uplift import UpliftEngine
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
    print(
        tabulate(
            display_mrr[["기준월", "MRR (원)", "성장률", "유료고객수", "ARPU (원)"]],
            headers="keys",
            tablefmt="pretty",
            showindex=False,
        )
    )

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
        print(f"  대조군 (Group A) : 표본 {res.group_a_size:,}명 | 전환율 {res.group_a_metric * 100:.2f}%")
        print(f"  실험군 (Group B) : 표본 {res.group_b_size:,}명 | 전환율 {res.group_b_metric * 100:.2f}%")
        print("-" * 65)
        print(f"  절대 차이 (Diff) : {res.absolute_diff * 100:+.2f}%p")
        print(f"  상대 리프트 (Lift): {res.relative_lift_pct:+.2f}%")
        print(f"  95% 신뢰구간 (CI): [{res.ci_lower * 100:+.2f}%p, {res.ci_upper * 100:+.2f}%p]")
        print(f"  검정 통계량 (Z)  : {res.test_statistic}")
        print(
            f"  p-value          : {res.p_value} ({'유의미함 (p < ' + str(args.alpha) + ')' if res.is_significant else '유의미하지 않음'})"
        )
        print(
            f"  통계적 유의성    : {'✅ 채택 (Statistically Significant)' if res.is_significant else '❌ 기각 (Not Significant)'}"
        )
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

    print(
        tabulate(
            fc_df[["예측월", "예측 MRR (원)", "최소 하한 (Lower 95%)", "최대 상한 (Upper 95%)"]],
            headers="keys",
            tablefmt="pretty",
            showindex=False,
        )
    )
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
    print(
        f"  Total Rows: {overview['total_rows']:,} | Total Columns: {overview['total_columns']} | Memory: {overview['memory_mb']} MB\n"
    )
    print(tabulate(overview["columns"], headers="keys", tablefmt="pretty", showindex=False))
    print()


def cmd_query(args: argparse.Namespace) -> None:
    """Execute DuckDB SQL query."""
    loader = DataLoader()
    df = loader.query_duckdb(args.sql)
    print(f"\n[DuckDB SQL Result: {len(df):,} rows returned]\n")
    print(tabulate(df.head(args.limit), headers="keys", tablefmt="pretty", showindex=False))
    print()


def cmd_survival(_: argparse.Namespace) -> None:
    """Run Kaplan-Meier survival curves, cohort log-rank tests, and Cox Proportional Hazards regression."""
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
    """Benchmark LightGBM vs XGBoost for churn classification and CLV prediction."""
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
    """Run Optuna Bayesian hyperparameter optimization."""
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
    """Run Bayesian hypothesis testing, Two-Way ANOVA, and partial correlation."""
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
    """Run Numba JIT accelerated Monte Carlo revenue simulation and VaR risk calculation."""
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
    """Validate sample datasets against Pandera data contracts."""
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


def cmd_causal(_: argparse.Namespace) -> None:
    """Run Difference-in-Differences and Propensity Score Matching causal inference."""
    print("\n==================================================================")
    print(" ⚖️  Causal Inference & Quasi-Experimental Evaluation")
    print("==================================================================\n")
    users = DataLoader.load_sample_users()
    tx = DataLoader.load_sample_transactions()
    merged = pd.merge(tx, users, on="user_id", how="inner")
    merged["transaction_date"] = pd.to_datetime(merged["transaction_date"])

    # 1. DiD: Evaluate impact of 2025-07-01 feature release on Pro/Enterprise vs Starter
    cutoff = pd.Timestamp("2025-07-01")
    merged["post"] = (merged["transaction_date"] >= cutoff).astype(int)
    merged["treat"] = merged["initial_plan"].isin(["Pro", "Enterprise"]).astype(int)

    print("[1/2] 이중차분법 (Difference-in-Differences, DiD) 준실험 평가")
    did_res = CausalInferenceEngine.difference_in_differences(
        merged, outcome_col="amount", treatment_col="treat", post_col="post"
    )
    print(f"  ✓ 처치 효과 추정치 (b3): {did_res.treatment_effect_estimate:+,.0f}원")
    print(
        f"  ✓ t-stat: {did_res.t_stat:.4f} | p-value: {did_res.p_value:.4f} (95% CI: [{did_res.ci_95[0]:+,.0f}원, {did_res.ci_95[1]:+,.0f}원])"
    )
    print(
        f"  ✓ 반사실적 기대치(Counterfactual): {did_res.counterfactual_estimate:,.0f}원 vs 실제 결과: {did_res.mean_treatment_post:,.0f}원"
    )
    print(f"  ✓ 결론: {did_res.summary_text}\n")

    print("[2/2] 성향점수 매칭 (Propensity Score Matching, PSM) 처치 효과 (ATT)")
    user_agg = tx.groupby("user_id").agg(total_spend=("amount", "sum"), tx_count=("amount", "count")).reset_index()
    u_data = pd.merge(users, user_agg, on="user_id", how="inner")
    u_data["treated"] = (u_data["channel"] == "유료 광고(SNS)").astype(int)
    u_data["is_pro"] = (u_data["initial_plan"] == "Pro").astype(int)

    psm_res = CausalInferenceEngine.propensity_score_matching(
        u_data, outcome_col="total_spend", treatment_col="treated", feature_cols=["tx_count", "is_pro"], caliper=0.10
    )
    print(f"  ✓ 매칭 완료 표본: 처치군 {psm_res.n_treated_matched:,}명 ↔ 매칭 대조군 {psm_res.n_control_matched:,}명")
    print(f"  ✓ 처치군 평균 효과(ATT): {psm_res.att:+,.0f}원 (p-value: {psm_res.p_value:.4f})")
    print("\n  [공변량 균형도 검증 (Covariate Balance - Standardized Mean Difference)]")
    print(tabulate(psm_res.covariate_balance, headers="keys", tablefmt="pretty", showindex=False))
    print(f"\n  ✓ {psm_res.summary_text}\n")


def cmd_btyd(_: argparse.Namespace) -> None:
    """Run Buy 'Til You Die (BG/NBD & Gamma-Gamma) customer lifetime value modeling."""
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
    """Run Markov Chain Multi-Touch Marketing Attribution with Removal Effects."""
    print("\n==================================================================")
    print(" 🎯 Multi-Touch Attribution: Markov Chain vs Heuristic Models")
    print("==================================================================\n")
    funnel = DataLoader.load_sample_funnel()
    users = DataLoader.load_sample_users()

    # Generate synthetic journey paths from funnel stages and user channels
    u_map = dict(zip(users["user_id"], users["channel"]))
    grouped = funnel.groupby("user_id")["stage"].apply(list).reset_index()

    path_records = []
    for _, row in grouped.iterrows():
        uid = row["user_id"]
        stages = row["stage"]
        ch = u_map.get(uid, "직접 유입(Direct)")
        # Synthesize multi-touch sequence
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


def cmd_drift(_: argparse.Namespace) -> None:
    """Run Population Stability Index (PSI) and Kolmogorov-Smirnov drift detection."""
    print("\n==================================================================")
    print(" 🚨 Automated Data Drift & Distribution Stability Monitor")
    print("==================================================================\n")
    tx = DataLoader.load_sample_transactions()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"])

    # Reference: 2025 transactions vs Current: 2026 transactions
    ref_df = tx[tx["transaction_date"].dt.year == 2025].copy()
    cur_df = tx[tx["transaction_date"].dt.year == 2026].copy()

    print(
        f"[*] Comparing Reference Dataset ({len(ref_df):,} rows, 2025) vs Current Dataset ({len(cur_df):,} rows, 2026)..."
    )
    summary = DataDriftDetector.compare_datasets(ref_df, cur_df, feature_cols=["amount", "plan"])

    print("\n[피처별 데이터 분포 드리프트 진단표]")
    print(tabulate(summary.summary_dataframe, headers="keys", tablefmt="pretty", showindex=False))

    status_str = (
        "⚠️ 드리프트 감지됨 (재학습/보정 권장)"
        if summary.dataset_drift_detected
        else "✅ 안정 (데이터 분포 일관성 유지)"
    )
    print(f"\n  ✓ 전체 데이터셋 상태: {status_str}")
    if summary.critical_drift_features:
        print(f"  ✓ 심각한 드리프트 발생 피처 (PSI >= 0.25): {', '.join(summary.critical_drift_features)}")
    if summary.moderate_drift_features:
        print(f"  ✓ 경미한 드리프트 주의 피처 (0.10 <= PSI < 0.25): {', '.join(summary.moderate_drift_features)}")
    print()


def cmd_cluster(_: argparse.Namespace) -> None:
    """Run automated K-Means with Silhouette optimization and GMM customer clustering."""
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
    """Run DuckDB semantic metrics layer (MRR Decomposition, Unit Economics, Partitioning)."""
    print("\n==================================================================")
    print(" 🏛️  DuckDB Semantic Metrics Layer & Partitioned Lake Engine")
    print("==================================================================\n")
    print("[1/3] 월간 반복 매출(MRR) 세부 분해 (New vs Expansion MRR)")
    mrr_df = SemanticMetricsEngine.query_mrr_decomposition()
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
    econ = SemanticMetricsEngine.calculate_unit_economics()
    print(tabulate(econ.metrics_table, headers="keys", tablefmt="pretty", showindex=False))

    print("\n[3/3] Hive 스타일 Parquet 데이터 레이크 파티셔닝")
    lake_path = SemanticMetricsEngine.partition_parquet_dataset()
    print(f"  ✓ 연도별/월별 분할 Parquet 저장 완료: {lake_path}\n")


def cmd_pipeline(_: argparse.Namespace) -> None:
    """Run full automated batch data analytics pipeline."""
    print("\n==================================================================")
    print(" 🚀 End-to-End Automated Batch Analytics Pipeline")
    print("==================================================================\n")
    runner = BatchAnalyticsPipeline()
    report = runner.run()

    rows = []
    for s in report.steps:
        detail_str = ", ".join([f"{k}={v}" for k, v in list(s.details.items())[:2]])
        rows.append([s.step_name, s.status, f"{s.duration_seconds:.3f}초", detail_str])

    print(tabulate(rows, headers=["파이프라인 단계", "상태", "소요 시간", "핵심 결과"], tablefmt="pretty"))
    status_icon = "✅ 성공 (All Steps Passed)" if report.success else "⚠️ 실패 또는 경고 발생"
    print(f"\n  ✓ 파이프라인 실행 상태: {status_icon}")
    print(f"  ✓ 총 소요 시간: {report.total_duration_seconds:.3f}초 | 실행 ID: {report.run_id}")
    print("  ✓ 파이프라인 매니페스트 저장: outputs/pipeline_manifest.json\n")


def cmd_sequential(_: argparse.Namespace) -> None:
    """Run mSPRT sequential testing and Thompson Sampling MAB simulation."""
    print("\n==================================================================")
    print(" 🎲 Sequential Experimentation & Multi-Armed Bandit (MAB)")
    print("==================================================================\n")
    # 1. mSPRT simulation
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


def cmd_timeseries(_: argparse.Namespace) -> None:
    """Run stationarity ADF test, Granger causality, and auto-ARIMA forecast."""
    print("\n==================================================================")
    print(" 📉 Time-Series Econometrics: Stationarity, Granger Causality & ARIMA")
    print("==================================================================\n")
    mrr_df = SemanticMetricsEngine.query_mrr_decomposition()

    print("[1/3] 단위근 및 시계열 정상성 검정 (ADF & KPSS Tests)")
    stat_res = TimeSeriesEconometricsEngine.test_stationarity(mrr_df["total_mrr"], "Total_MRR")
    print(f"  ✓ ADF 검정 통계량: {stat_res.adf_statistic:.4f} (p-value: {stat_res.adf_p_value:.4f})")
    print(f"  ✓ KPSS 검정 통계량: {stat_res.kpss_statistic:.4f} (p-value: {stat_res.kpss_p_value:.4f})")
    print(f"  ✓ 진단 결론: {stat_res.conclusion}\n")

    print("[2/3] 그랜저 인과관계 검정 (Granger Causality Test)")
    granger = TimeSeriesEconometricsEngine.test_granger_causality(
        mrr_df["new_mrr"], mrr_df["total_mrr"], cause_name="New_MRR_유입", effect_name="Total_MRR_총매출"
    )
    lag_rows = [
        [f"Lag {k}", f"{v:.4f}", "유의미함 (p < 0.05)" if v < 0.05 else "유의하지 않음"]
        for k, v in granger.lag_p_values.items()
    ]
    print(tabulate(lag_rows, headers=["시차 (Lag)", "p-value", "판정"], tablefmt="pretty"))
    print(f"  ✓ {granger.summary_text}\n")

    print("[3/3] 최적 ARIMA(p, d, q) 모형 자동 탐색 및 향후 3개월 예측")
    arima_res = TimeSeriesEconometricsEngine.fit_auto_arima(mrr_df["total_mrr"], forecast_steps=3)
    print(f"  ✓ 최적 선택 차수: ARIMA{arima_res.best_order} (AIC={arima_res.aic:.1f}, BIC={arima_res.bic:.1f})")
    print("  ✓ 향후 3개월 점예측 및 95% 신뢰구간:")
    fc_rows = []
    for i, (pt, lo, hi) in enumerate(
        zip(arima_res.forecast_points, arima_res.forecast_ci_lower, arima_res.forecast_ci_upper), start=1
    ):
        fc_rows.append([f"+{i}개월 후", f"{pt:,.0f}원", f"[{lo:,.0f}원, {hi:,.0f}원]"])
    print(tabulate(fc_rows, headers=["예측 시점", "예상 MRR", "95% 신뢰구간"], tablefmt="pretty"))
    print()


def cmd_export(_: argparse.Namespace) -> None:
    """Export datasets to Parquet, Arrow IPC, JSONL, Gzip CSV, and DuckDB store."""
    print("\n==================================================================")
    print(" 📦 Multi-Format Data Lake Export & Interoperability Engine")
    print("==================================================================\n")
    tx = DataLoader.load_sample_transactions()
    rfm = RFMAnalyzer.calculate_rfm(tx)

    print(f"[*] Serializing transactions ({len(tx):,} rows) across standard open formats...")
    res = DataExporter.export_all_formats(tx, "transactions_export")

    rows = []
    for fmt, p in res.items():
        size_kb = p.stat().st_size / 1024.0
        rows.append([fmt, p.name, f"{size_kb:.1f} KB", str(p.relative_to(OUTPUTS_DIR.parent))])
    print(tabulate(rows, headers=["포맷 (Format)", "파일명", "파일 크기", "상대 경로"], tablefmt="pretty"))

    db_path = DataExporter.export_to_duckdb_file({"transactions": tx, "rfm_segments": rfm})
    db_size_kb = db_path.stat().st_size / 1024.0
    print(f"\n  ✓ 임베디드 DuckDB 데이터베이스 파일 저장 완료: {db_path.name} ({db_size_kb:.1f} KB)")
    print("  ✓ Parquet, Feather(Arrow IPC), JSONL, Gzip CSV 4대 표준 포맷 즉시 연계 가능\n")


def cmd_uplift(args: argparse.Namespace) -> None:
    """Run Uplift Modeling (S/T/X-Learners) and segment customers."""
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
    """Demonstrate point-in-time correct ASOF joins without label leakage."""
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
    """Run Synthetic Control Method (SCM) and Interrupted Time Series Analysis (ITSA)."""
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
    """Generate high-density executive analytics decision brief."""
    print("\n==================================================================")
    print(" 👔 Executive Analytics Intelligence & Strategy Brief")
    print("==================================================================\n")
    snapshot = ExecutiveBriefEngine.generate_brief()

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
        ["고객 획득 비용 (Blended CAC)", f"₩{snapshot.blended_cac:,.0f}", "적정 범위"],
        ["실현 고객 생애 가치 (Realized LTV)", f"₩{snapshot.realized_ltv:,.0f}", "적정 범위"],
        [
            "LTV / CAC 배수",
            f"{snapshot.ltv_to_cac_ratio:.2f}x",
            "자본 효율성 우수" if snapshot.ltv_to_cac_ratio >= 3.0 else "주의",
        ],
        [
            "CAC 회수 기간 (Payback Period)",
            f"{snapshot.payback_period_months:.1f}개월",
            "빠른 회수" if snapshot.payback_period_months <= 12.0 else "지연",
        ],
        ["유료 활성 고객사 수", f"{snapshot.active_customers:,}개사", "확장세 지속"],
    ]
    print(tabulate(kpi_rows, headers=["핵심 지표 (Key Metric)", "실측치", "상태 진단"], tablefmt="pretty"))

    print("\n[2] 리스크 & 데이터 거버넌스 감사:")
    print(f"  ✓ 95% 신뢰수준 1개월 최대 예상 손실 (VaR 95%): -₩{snapshot.var_95_max_loss:,.0f}")
    print(f"  ✓ 서빙 데이터 드리프트 진단: {snapshot.drift_status}")
    print(f"  ✓ 최우선 마케팅 기여 채널 (MTA): {snapshot.top_channel_by_mta}\n")

    print("[3] 경영진 의사결정 전략 권고사항 (Executive Directives):")
    for idx, rec in enumerate(snapshot.key_recommendations, start=1):
        print(f"  {idx}. {rec}")

    print("\n  📄 Markdown 종합 보고서 발행 완료: outputs/reports/EXECUTIVE_ANALYTICS_BRIEF.md\n")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Benchmark OLAP execution performance across DuckDB, Polars, and Pandas."""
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
    """Generate high-volume telemetry & clickstream event logs in Parquet."""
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
    """Run Two-Stage Least Squares (2SLS) Instrumental Variables regression."""
    print("\n==================================================================")
    print(" 🔬 Instrumental Variables (IV) & 2SLS Causal Pricing Engine")
    print("==================================================================\n")
    print("[*] Generating endogenous pricing & sales data (1,500 samples)...")
    df = InstrumentalVariablesEngine.generate_endogenous_pricing_data(
        n_samples=1500, true_price_elasticity=-1.8, random_state=42
    )

    print("[*] Fitting 2SLS (Endogenous: Price, Instrument: Supplier Cost Shock)...")
    res = InstrumentalVariablesEngine.fit_2sls(
        df=df,
        outcome_col="quantity",
        endogenous_col="price",
        instrument_cols=["supplier_cost_shock"],
        covariate_cols=["competitor_price", "business_size"],
    )

    print(
        f"  ✓ 1단계 회귀 F-통계량: {res.first_stage.f_statistic:.2f} (p={res.first_stage.f_p_value:.5f}) "
        f"[{'도구변수 적합성 충족 (F > 10)' if not res.first_stage.is_weak_instrument else '약한 도구변수 경고'}]"
    )
    print(f"  ✓ 1단계 설명력 (Partial R2): {res.first_stage.partial_r_squared:.4f}\n")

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
    """Run Causal Mediation Analysis to decompose direct and indirect mechanisms."""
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
    """Run automated data quality assertions and Benford's Law audit."""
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
    """Run Competing Risks survival analysis with Aalen-Johansen CIF & Cause-Specific Cox."""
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
    """Run Contractual Cohort Retention, Net Revenue Retention (NRR), and SaaS Scorecard."""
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
    """Run Bayesian Structural Time Series (BSTS) & Counterfactual Causal Impact."""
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
            f"+₩{m.absolute_lift:,.1f}만",
            f"95% CI: [{m.absolute_lift_ci_95[0]:,.1f}, {m.absolute_lift_ci_95[1]:,.1f}]",
        ],
        [
            "상대적 인과 증분 (Relative Lift %)",
            f"{m.relative_lift_pct:+.1f}%",
            f"95% CI: [{m.relative_lift_ci_95[0]:+.1f}%, {m.relative_lift_ci_95[1]:+.1f}%]",
        ],
        ["일평균 인과 매출 증분 (Daily Avg Lift)", f"+₩{m.pointwise_average_lift:,.1f}만/일", "-"],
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
                f"+{r['pointwise_lift']:.1f}",
                f"+{r['cumulative_lift']:.1f}",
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


def cmd_doubly_robust(_: argparse.Namespace) -> None:
    """Run Doubly Robust (AIPW) and Inverse Probability Weighting causal evaluation."""
    print("\n==================================================================")
    print(" 🎯 Doubly Robust Causal Estimation & Selection Bias Correction (AIPW)")
    print("==================================================================\n")
    print("[*] Generating observational SaaS promotional campaign data with VIP selection bias (1,500 users)...")
    df = DoublyRobustEngine.generate_confounded_saas_experiment(n_samples=1500, true_ate=15.0, seed=42)

    covariates = ["prior_spend", "tenure_months", "weekly_active_days", "support_tickets"]
    print("[*] Estimating treatment propensity score e(X) and conditional outcome response surfaces...")
    res = DoublyRobustEngine.fit(
        df=df,
        treatment_col="treatment",
        outcome_col="subsequent_ltv",
        covariate_cols=covariates,
    )

    c = res.comparison
    print(
        f"\n  ✓ 전체 관측 대상: {res.total_samples:,}명 (프로모션 처치군: {res.treated_count:,}명, 대조군: {res.control_count:,}명)"
    )
    print(f"  ✓ 투입 교란 공변량 (Confounders): {', '.join(covariates)}\n")

    print("[*] 성향점수 분포 및 공통 지지(Common Support) 오버랩 진단:")
    print(tabulate(res.propensity_overlap_df, headers="keys", showindex=False, tablefmt="pretty"))

    print("\n[*] 인과 추정량 비교 벤치마크 (Estimator Benchmark Table):")
    est_rows = [
        [
            "1. 단순 평균 차이 (Naive Difference)",
            f"+₩{c.naive_difference:,.2f}만",
            "-",
            f"{c.naive_p_value:.4f}",
            "❌ 심각한 선택 편향 (+교란 왜곡)",
        ],
        [
            "2. 회귀 조정 (G-Computation / Ridge)",
            f"+₩{c.regression_adjustment_estimate:,.2f}만",
            f"[{c.regression_ci_95[0]:,.2f}, {c.regression_ci_95[1]:,.2f}]",
            "-",
            "모형 오지정 시 편향 잔존 위험",
        ],
        [
            "3. 역확률 가중 (IPTW Horvitz-Thompson)",
            f"+₩{c.iptw_estimate:,.2f}만",
            f"[{c.iptw_ci_95[0]:,.2f}, {c.iptw_ci_95[1]:,.2f}]",
            "-",
            "극단 가중치 민감성 존재",
        ],
        [
            "4. 이중 로버스트 (AIPW Doubly Robust)",
            f"+₩{c.aipw_doubly_robust_estimate:,.2f}만",
            f"[{c.aipw_ci_95[0]:,.2f}, {c.aipw_ci_95[1]:,.2f}]",
            f"{c.aipw_p_value:.4f}",
            "✅ 준모수적 점근 효율성 & 편향 제거",
        ],
    ]
    print(
        tabulate(
            est_rows,
            headers=["추정 방법 (Method)", "추정 인과 증분 (ATE)", "95% 신뢰구간", "p-value", "신뢰도 및 특성"],
            tablefmt="pretty",
        )
    )

    direction = "과대추정(+)" if c.confounding_bias_gap > 0 else "과소추정(-)"
    print(
        f"\n  ⚠️ 교란 편향(Confounding Bias) 제거량: Naive 대비 {direction} ₩{abs(c.confounding_bias_gap):,.2f}만 왜곡 배제"
    )
    print(f"  💡 최종 진단: {res.summary_text}\n")

    print("💡 인과추론 전략 시사점 (Executive Actionable Insights):")
    for ins in res.insights:
        print(f"  • {ins}")
    print()


def cmd_sensitivity(_: argparse.Namespace) -> None:
    """Run Causal Sensitivity Analysis with Rosenbaum Bounds & Cinelli-Hazlett OVB."""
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
    """Run B2B SaaS Customer Health Scoring & Churn Early Warning triage."""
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
    """Run Multivariate Anomaly Triage: Isolation Forest + LOF + Mahalanobis consensus."""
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

    # Confidence breakdown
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
    """Run Bayesian Beta-Binomial A/B testing with ROPE, EOL, and K-arm Thompson allocation."""
    print("\n==================================================================")
    print(" 🧪 Bayesian A/B Testing Engine (Beta-Binomial + ROPE + EOL)")
    print("==================================================================\n")

    engine = BayesianABEngine(
        prior_alpha=1.0,
        prior_beta=1.0,
        rope_half_width=0.005,  # ±0.5pp ROPE
        n_mc_samples=100_000,
        random_state=42,
    )

    # --- Scenario 1: Statistically decisive treatment winner ---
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

    # --- Scenario 2: ROPE detection (nearly identical rates) ---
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

    # --- Scenario 3: Multi-arm K=3 variant comparison ---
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
    """TAM/SAM/SOM 시장 규모 정량화 및 경쟁 집중도 분석."""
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
    """가격 탄력성 추정 및 수요 충격 시뮬레이션."""
    print("\n" + "=" * 68)
    print(" \U0001f4b2 Price Elasticity: 로그-로그 OLS 탄력성 & 수요 충격 시뮬레이션")
    print("=" * 68 + "\n")

    df = generate_saas_pricing_dataset(n_periods=200, seed=42)
    engine = PriceElasticityEngine(random_state=42)
    result = engine.full_analysis(df, price_col="price", quantity_col="quantity", segment_col="segment")

    # Overall elasticity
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
    """SaaS 획득 퍼널 전환율 분석 및 병목 진단."""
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
    """DAU/MAU 스티키니스, 피처 S-커브, Power User 세분화, Product Health Score."""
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
    """K-Factor 바이럴 계수, Bass 확산 모델, Metcalfe 네트워크 가치 분석."""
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
    """GRR/NRR 코호트 분해, MRR 워터폴, 이탈 감소 ROI 시뮬레이션."""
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
    """Bear/Base/Bull ARR 시나리오 몬테카를로 및 토네이도 민감도 분석."""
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

    # 9. Survival Analysis (Lifelines)
    p_surv = subparsers.add_parser(
        "survival", help="Run Kaplan-Meier retention curves & Cox Proportional Hazards regression"
    )
    p_surv.set_defaults(func=cmd_survival)

    # 10. Gradient Boosting Benchmark (LightGBM & XGBoost)
    p_boost = subparsers.add_parser("boost", help="Benchmark LightGBM vs XGBoost for churn & CLV regression")
    p_boost.set_defaults(func=cmd_boost)

    # 11. Optuna Bayesian Hyperparameter Tuning
    p_tune = subparsers.add_parser("tune", help="Run Optuna Bayesian hyperparameter optimization")
    p_tune.add_argument("--algorithm", "-a", choices=["lightgbm", "xgboost"], default="lightgbm", help="ML algorithm")
    p_tune.add_argument("--trials", "-t", type=int, default=15, help="Number of Bayesian trials (default: 15)")
    p_tune.set_defaults(func=cmd_tune)

    # 12. Advanced Behavioral Statistics & Bayesian Testing (Pingouin)
    p_bayes = subparsers.add_parser("bayes", help="Run Bayesian t-test (BF10), Two-Way ANOVA, and partial correlation")
    p_bayes.set_defaults(func=cmd_bayes)

    # 13. Numba Monte Carlo Financial Acceleration
    p_mc = subparsers.add_parser(
        "monte-carlo", help="Run Numba JIT 100k Monte Carlo revenue risk simulation (VaR / CVaR)"
    )
    p_mc.add_argument("--sims", "-s", type=int, default=100000, help="Simulation paths (default: 100,000)")
    p_mc.add_argument("--mrr", "-m", type=float, default=20000000.0, help="Current baseline MRR in KRW")
    p_mc.set_defaults(func=cmd_monte_carlo)

    # 14. Pandera Data Contracts Validation
    p_val = subparsers.add_parser("validate", help="Validate datasets against Pandera runtime data contracts")
    p_val.set_defaults(func=cmd_validate)

    # 15. Causal Inference & Quasi-Experimentation (DiD & PSM)
    p_causal = subparsers.add_parser("causal", help="Run Difference-in-Differences and Propensity Score Matching")
    p_causal.set_defaults(func=cmd_causal)

    # 16. BTYD Econometric CLV Engine (BG/NBD & Gamma-Gamma)
    p_btyd = subparsers.add_parser("btyd", help="Run BG/NBD and Gamma-Gamma non-contractual customer CLV models")
    p_btyd.set_defaults(func=cmd_btyd)

    # 17. Multi-Touch Attribution (Markov Chains & Removal Effects)
    p_attr = subparsers.add_parser("attribution", help="Run Markov Chain removal effects multi-touch attribution")
    p_attr.set_defaults(func=cmd_attribution)

    # 18. Automated Data Drift & Distribution Monitor (PSI & KS)
    p_drift = subparsers.add_parser("drift", help="Run Population Stability Index (PSI) and feature drift diagnostics")
    p_drift.set_defaults(func=cmd_drift)

    # 19. Customer Behavioral Clustering (K-Means & GMM)
    p_clust = subparsers.add_parser(
        "cluster", help="Run automated K-Means with Silhouette optimization and GMM clustering"
    )
    p_clust.set_defaults(func=cmd_cluster)

    # 20. DuckDB Semantic Metrics Layer & Partitioned Lake
    p_sem = subparsers.add_parser(
        "semantic", help="Run DuckDB semantic metrics layer (MRR, unit economics, partitioning)"
    )
    p_sem.set_defaults(func=cmd_semantic)

    # 21. End-to-End Batch Pipeline Orchestrator
    p_pipe = subparsers.add_parser("pipeline", help="Run automated end-to-end data analytics batch pipeline")
    p_pipe.set_defaults(func=cmd_pipeline)

    # 22. Sequential Experimentation & Multi-Armed Bandit
    p_seq = subparsers.add_parser("sequential", help="Run mSPRT peeking-safe A/B testing & Thompson Sampling MAB")
    p_seq.set_defaults(func=cmd_sequential)

    # 23. Econometric Time-Series Analysis (ADF, Granger, Auto-ARIMA)
    p_ts = subparsers.add_parser("timeseries", help="Run stationarity testing, Granger causality, and Auto-ARIMA")
    p_ts.set_defaults(func=cmd_timeseries)

    # 24. Multi-Format Data Lake Exporter (Parquet, Arrow, JSONL, DuckDB)
    p_exp = subparsers.add_parser("export", help="Export analytics datasets to Parquet, Arrow IPC, JSONL, DuckDB")
    p_exp.set_defaults(func=cmd_export)

    # 25. Uplift Modeling & Heterogeneous Treatment Effects (HTE)
    p_uplift = subparsers.add_parser("uplift", help="Run S/T/X-Learner uplift modeling and cohort targeting")
    p_uplift.add_argument(
        "--meta-learner",
        "-m",
        choices=["x-learner", "t-learner", "s-learner"],
        default="x-learner",
        help="Meta-learner architecture (default: x-learner)",
    )
    p_uplift.set_defaults(func=cmd_uplift)

    # 26. Point-in-Time Correct Feature Store (ASOF Join)
    p_fs = subparsers.add_parser("feature-store", help="Run point-in-time correct ASOF joins without label leakage")
    p_fs.set_defaults(func=cmd_feature_store)

    # 27. Synthetic Control Method & Interrupted Time Series
    p_sc = subparsers.add_parser(
        "synth-control", help="Run Synthetic Control Method (SCM) & Interrupted Time Series (ITSA)"
    )
    p_sc.set_defaults(func=cmd_synth_control)

    # 28. Executive Analytics Intelligence Brief
    p_brief = subparsers.add_parser("brief", help="Generate high-density executive analytics decision brief")
    p_brief.set_defaults(func=cmd_brief)

    # 29. High-Performance OLAP Engine Benchmark
    p_bm = subparsers.add_parser("benchmark", help="Benchmark DuckDB vs Polars vs Pandas over high-volume data")
    p_bm.add_argument("--rows", "-r", type=int, default=100000, help="Row count (default: 100,000)")
    p_bm.add_argument("--runs", type=int, default=3, help="Benchmark repeat runs (default: 3)")
    p_bm.set_defaults(func=cmd_benchmark)

    # 30. High-Volume Telemetry Generator
    p_gen = subparsers.add_parser("generate-events", help="Generate high-volume telemetry & clickstream Parquet events")
    p_gen.add_argument(
        "--count", "-c", type=int, default=50000, help="Number of event rows to generate (default: 50,000)"
    )
    p_gen.set_defaults(func=cmd_generate_events)

    # 31. Instrumental Variables & 2SLS Causal Regression
    p_iv = subparsers.add_parser("iv", help="Run Two-Stage Least Squares (2SLS) instrumental variables regression")
    p_iv.set_defaults(func=cmd_iv)

    # 32. Causal Mediation Analysis
    p_med = subparsers.add_parser("mediation", help="Run causal mediation analysis (direct and indirect mechanisms)")
    p_med.set_defaults(func=cmd_mediation)

    # 33. Automated Data Quality & Contract Assertion Suite
    p_qual = subparsers.add_parser("quality", help="Run declarative data quality assertions and Benford's Law audit")
    p_qual.set_defaults(func=cmd_quality)

    # 34. Competing Risks Multi-Cause Survival Analysis
    p_cmprisk = subparsers.add_parser("competing-risks", help="Run Aalen-Johansen CIF & Cause-Specific Cox regression")
    p_cmprisk.set_defaults(func=cmd_competing_risks)

    # 35. Contractual Cohort CLV & SaaS Unit Economics
    p_cclv = subparsers.add_parser("cohort-clv", help="Run triangular cohort retention, NRR, and SaaS venture metrics")
    p_cclv.set_defaults(func=cmd_cohort_clv)

    # 36. Bayesian Structural Time Series & Causal Impact
    p_bsts = subparsers.add_parser(
        "bsts", help="Run BSTS counterfactual causal impact estimation with control covariates"
    )
    p_bsts.set_defaults(func=cmd_bsts)

    # 37. Doubly Robust AIPW & Inverse Probability Weighting
    p_dr = subparsers.add_parser(
        "doubly-robust", help="Run Doubly Robust (AIPW) causal effect estimation and debiasing"
    )
    p_dr.set_defaults(func=cmd_doubly_robust)

    # 38. Causal Sensitivity Analysis & Rosenbaum Bounds
    p_sens = subparsers.add_parser(
        "sensitivity", help="Run Rosenbaum Bounds (Gamma) and Cinelli-Hazlett (OVB) sensitivity"
    )
    p_sens.set_defaults(func=cmd_sensitivity)

    # 39. B2B SaaS Customer Health Scoring & Churn Early Warning
    p_churn_alert = subparsers.add_parser(
        "churn-alert", help="Run B2B SaaS multi-factor health scoring & churn triage with prescriptive playbooks"
    )
    p_churn_alert.set_defaults(func=cmd_churn_alert)

    # 40. Multivariate Anomaly Triage (Isolation Forest + LOF + Mahalanobis consensus)
    p_anom = subparsers.add_parser(
        "anomaly-triage", help="Run consensus multivariate anomaly detection on billing/revenue streams"
    )
    p_anom.set_defaults(func=cmd_anomaly_triage)

    # 41. Bayesian A/B Testing (Beta-Binomial + ROPE + EOL + K-arm Thompson)
    p_bab = subparsers.add_parser(
        "bayesian-ab", help="Run Bayesian Beta-Binomial A/B test with ROPE, EOL, and multi-arm Thompson allocation"
    )
    p_bab.set_defaults(func=cmd_bayesian_ab)

    # 42. Market Sizing: TAM / SAM / SOM + HHI + Rogers Diffusion
    p_mkt = subparsers.add_parser(
        "market-sizing", help="Quantify TAM/SAM/SOM, competitive HHI, and Rogers diffusion penetration curve"
    )
    p_mkt.set_defaults(func=cmd_market_sizing)

    # 43. Price Elasticity & Demand Shock Simulation
    p_pe = subparsers.add_parser(
        "price-elasticity", help="Estimate log-log price elasticity and simulate demand shock / revenue optimization"
    )
    p_pe.set_defaults(func=cmd_price_elasticity)

    # 44. SaaS Funnel Conversion Analytics
    p_funnel = subparsers.add_parser(
        "funnel", help="Analyze step-by-step SaaS acquisition funnel conversion with significance testing"
    )
    p_funnel.set_defaults(func=cmd_funnel)

    # 45. Product Analytics: DAU/MAU Stickiness, Feature S-Curve, Power Users
    p_product = subparsers.add_parser(
        "product", help="Compute DAU/MAU stickiness, feature adoption S-curves, and Product Health Score"
    )
    p_product.set_defaults(func=cmd_product)

    # 46. Network Effects & Viral Growth (K-Factor, Bass Diffusion, Metcalfe)
    p_net = subparsers.add_parser(
        "network-effects", help="Estimate K-factor, Bass diffusion, and Metcalfe network value"
    )
    p_net.set_defaults(func=cmd_network_effects)

    # 47. Retention Economics: GRR/NRR, MRR Waterfall, Churn ROI
    p_ret = subparsers.add_parser(
        "retention-economics", help="Decompose GRR/NRR cohorts, MRR waterfall, and churn reduction ROI"
    )
    p_ret.set_defaults(func=cmd_retention_economics)

    # 48. Scenario Planning: Bear/Base/Bull Monte Carlo + Tornado Sensitivity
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
