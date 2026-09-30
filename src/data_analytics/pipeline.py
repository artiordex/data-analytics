# =============================================================================
# 파일명: pipeline.py
# 경로: src/data_analytics/pipeline.py
# 목적: 배치 데이터 분석 파이프라인의 오케스트레이션을 실행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Production Batch Data Analytics Pipeline Orchestrator.

Chains ingestion, schema validation, feature engineering, partitioned storage,
model scoring (BTYD, Churn, Clustering), drift monitoring, and executive summaries.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from data_analytics.clustering import CustomerClusteringEngine
from data_analytics.clv_btyd import BTYDEngine
from data_analytics.config import (
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
)
from data_analytics.contracts import (
    validate_funnel_df,
    validate_transactions_df,
    validate_users_df,
)
from data_analytics.drift import DataDriftDetector
from data_analytics.loader import DataLoader
from data_analytics.rfm import RFMAnalyzer
from data_analytics.semantic_layer import SemanticMetricsEngine

logger = logging.getLogger("data_analytics.pipeline")


@dataclass
class PipelineStepResult:
    """배치 분석 파이프라인 내 개별 실행 단계의 상태 및 소요 시간을 저장함."""
    step_name: str
    status: str  # SUCCESS, WARNING, FAILED
    duration_seconds: float
    details: dict[str, Any]


@dataclass
class PipelineRunReport:
    """전체 파이프라인 실행 결과, 산출물 경로 및 성공 여부 요약을 저장함."""
    run_id: str
    start_time: str
    end_time: str
    total_duration_seconds: float
    success: bool
    steps: list[PipelineStepResult]
    summary: dict[str, Any]


class BatchAnalyticsPipeline:
    """계약 검증, 레이크 파티셔닝, 피처 엔지니어링, 모델 스코어링 파이프라인을 자동 오케스트레이션함."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = output_dir or OUTPUTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.steps: list[PipelineStepResult] = []

    def run(self, dry_run: bool = False) -> PipelineRunReport:
        """Executes full data ingestion, validation, scoring, and metrics aggregation pipeline."""
        start_ts = datetime.now()
        run_id = f"RUN_{start_ts.strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"[*] Starting Batch Analytics Pipeline: {run_id}")

        self.steps = []
        overall_success = True

        # Step 1: Ingestion & Contract Validation
        t0 = time.perf_counter()
        try:
            users_df = DataLoader.load_sample_users()
            tx_df = DataLoader.load_sample_transactions()
            funnel_df = DataLoader.load_sample_funnel()

            _ = validate_users_df(users_df)
            _ = validate_transactions_df(tx_df)
            _ = validate_funnel_df(funnel_df)

            self.steps.append(
                PipelineStepResult(
                    step_name="1_validation_and_contracts",
                    status="SUCCESS",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"users_count": len(users_df), "tx_count": len(tx_df), "funnel_count": len(funnel_df)},
                )
            )
        except Exception as e:
            overall_success = False
            self.steps.append(
                PipelineStepResult(
                    step_name="1_validation_and_contracts",
                    status="FAILED",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"error": str(e)},
                )
            )
            return self._build_report(run_id, start_ts, overall_success)

        # Step 2: Storage Partitioning (Hive Parquet)
        t0 = time.perf_counter()
        try:
            lake_dir = SemanticMetricsEngine.partition_parquet_dataset()
            self.steps.append(
                PipelineStepResult(
                    step_name="2_hive_lake_partitioning",
                    status="SUCCESS",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"partition_dir": str(lake_dir)},
                )
            )
        except Exception as e:
            self.steps.append(
                PipelineStepResult(
                    step_name="2_hive_lake_partitioning",
                    status="FAILED",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"error": str(e)},
                )
            )

        # Step 3: Feature Engineering (RFM)
        t0 = time.perf_counter()
        try:
            rfm_df = RFMAnalyzer.calculate_rfm(tx_df)
            rfm_out = PROCESSED_DATA_DIR / "rfm_features.parquet"
            rfm_df.to_parquet(rfm_out, index=False)
            self.steps.append(
                PipelineStepResult(
                    step_name="3_rfm_feature_engineering",
                    status="SUCCESS",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"features_saved": str(rfm_out), "customer_count": len(rfm_df)},
                )
            )
        except Exception as e:
            self.steps.append(
                PipelineStepResult(
                    step_name="3_rfm_feature_engineering",
                    status="FAILED",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"error": str(e)},
                )
            )

        # Step 4: Machine Learning & Econometric Scoring (BTYD CLV & Clustering)
        t0 = time.perf_counter()
        try:
            # BTYD
            btyd_res = BTYDEngine.run_full_clv_analysis(tx_df, forward_days=365)
            clv_out = PROCESSED_DATA_DIR / "btyd_clv_predictions.parquet"
            btyd_res.customer_predictions.to_parquet(clv_out, index=False)

            # Clustering
            cluster_res = CustomerClusteringEngine.fit_optimal_kmeans(
                rfm_df, feature_cols=["recency", "frequency", "monetary", "tenure_days"]
            )
            clust_out = PROCESSED_DATA_DIR / "customer_clusters.parquet"
            cluster_res.labeled_dataframe.to_parquet(clust_out, index=False)

            self.steps.append(
                PipelineStepResult(
                    step_name="4_predictive_model_scoring",
                    status="SUCCESS",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={
                        "total_expected_forward_revenue": btyd_res.cohort_summary["total_expected_forward_revenue"],
                        "optimal_clusters_k": cluster_res.optimal_k,
                        "silhouette_score": cluster_res.silhouette_avg,
                    },
                )
            )
        except Exception as e:
            self.steps.append(
                PipelineStepResult(
                    step_name="4_predictive_model_scoring",
                    status="FAILED",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"error": str(e)},
                )
            )

        # Step 5: Data Drift Diagnostics
        t0 = time.perf_counter()
        try:
            tx_copy = tx_df.copy()
            tx_copy["transaction_date"] = pd.to_datetime(tx_copy["transaction_date"])
            ref_data = tx_copy[tx_copy["transaction_date"].dt.year == 2025]
            cur_data = tx_copy[tx_copy["transaction_date"].dt.year == 2026]

            drift_summary = DataDriftDetector.compare_datasets(ref_data, cur_data, feature_cols=["amount", "plan"])
            drift_status = "WARNING" if drift_summary.dataset_drift_detected else "SUCCESS"
            self.steps.append(
                PipelineStepResult(
                    step_name="5_data_drift_monitoring",
                    status=drift_status,
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={
                        "drift_detected": drift_summary.dataset_drift_detected,
                        "critical_features": drift_summary.critical_drift_features,
                    },
                )
            )
        except Exception as e:
            self.steps.append(
                PipelineStepResult(
                    step_name="5_data_drift_monitoring",
                    status="FAILED",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"error": str(e)},
                )
            )

        # Step 6: Semantic Metrics Layer Aggregation
        t0 = time.perf_counter()
        try:
            mrr_decomp = SemanticMetricsEngine.query_mrr_decomposition()
            econ = SemanticMetricsEngine.calculate_unit_economics()

            mrr_out = PROCESSED_DATA_DIR / "mrr_decomposed.parquet"
            mrr_decomp.to_parquet(mrr_out, index=False)

            self.steps.append(
                PipelineStepResult(
                    step_name="6_semantic_metrics_aggregation",
                    status="SUCCESS",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={
                        "latest_mrr": float(mrr_decomp.iloc[-1]["total_mrr"]),
                        "realized_ltv": econ.arpu * 12.0,
                        "ltv_to_cac": econ.ltv_to_cac_ratio,
                        "cac_payback_months": econ.cac_payback_months,
                    },
                )
            )
        except Exception as e:
            self.steps.append(
                PipelineStepResult(
                    step_name="6_semantic_metrics_aggregation",
                    status="FAILED",
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    details={"error": str(e)},
                )
            )

        return self._build_report(run_id, start_ts, overall_success)

    def _build_report(self, run_id: str, start_ts: datetime, overall_success: bool) -> PipelineRunReport:
        end_ts = datetime.now()
        duration = round((end_ts - start_ts).total_seconds(), 3)

        summary = {
            "total_steps": len(self.steps),
            "successful_steps": sum(1 for s in self.steps if s.status in ["SUCCESS", "WARNING"]),
            "failed_steps": sum(1 for s in self.steps if s.status == "FAILED"),
        }

        report = PipelineRunReport(
            run_id=run_id,
            start_time=start_ts.isoformat(),
            end_time=end_ts.isoformat(),
            total_duration_seconds=duration,
            success=overall_success and summary["failed_steps"] == 0,
            steps=self.steps,
            summary=summary,
        )

        # Save manifest to disk
        manifest_path = self.output_dir / "pipeline_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(asdict(report), f, indent=2, ensure_ascii=False)

        logger.info(f"  ✓ Pipeline manifest saved to {manifest_path} (Duration: {duration}s)")
        return report
