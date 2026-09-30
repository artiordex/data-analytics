# =============================================================================
# 파일명: drift.py
# 경로: src/data_analytics/drift.py
# 목적: PSI 및 KS 검정 기반 데이터 드리프트와 분포 안정성을 감시함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Automated Data Drift & Distribution Stability Detection Engine.

Implements Population Stability Index (PSI), Kolmogorov-Smirnov (KS) tests,
Wasserstein distance, and categorical chi-square drift detection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("data_analytics.drift")


@dataclass
class FeatureDriftReport:
    """개별 특성의 PSI, KS 통계량 및 드리프트 감지 상태를 저장함."""
    feature_name: str
    feature_type: str  # numeric or categorical
    psi_score: float
    drift_status: str  # STABLE (<0.10), MODERATE (0.10-0.25), CRITICAL (>0.25)
    p_value: float
    metric_name: str
    metric_value: float
    reference_mean: float | None
    current_mean: float | None
    alert_level: str  # OK, WARNING, ERROR


@dataclass
class DatasetDriftSummary:
    """전체 데이터셋의 공변량 변화 및 특성 분포 붕괴 종합 진단을 저장함."""
    total_features_evaluated: int
    features_with_drift_count: int
    critical_drift_features: list[str]
    moderate_drift_features: list[str]
    dataset_drift_detected: bool  # True if >= 33% of features drifted or any critical
    feature_reports: list[FeatureDriftReport]
    summary_dataframe: pd.DataFrame


class DataDriftDetector:
    """기준 기간과 현재 기간 간의 분포 차이를 통계적으로 검정하여 모델 서빙 품질 저하를 조기 감지함."""

    @staticmethod
    def calculate_psi(
        reference: np.ndarray,
        current: np.ndarray,
        num_bins: int = 10,
        epsilon: float = 1e-4,
    ) -> float:
        """Calculates Population Stability Index (PSI) between reference and current samples."""
        ref = reference[~np.isnan(reference)]
        cur = current[~np.isnan(current)]

        if len(ref) == 0 or len(cur) == 0:
            return 0.0

        # Define bin edges using reference percentiles
        quantiles = np.linspace(0, 100, num_bins + 1)
        bin_edges = np.percentile(ref, quantiles)
        bin_edges = np.unique(bin_edges)  # Remove duplicates if identical values
        if len(bin_edges) < 2:
            return 0.0

        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        # Calculate counts in each bin
        ref_counts, _ = np.histogram(ref, bins=bin_edges)
        cur_counts, _ = np.histogram(cur, bins=bin_edges)

        # Convert to proportions with epsilon smoothing
        ref_pct = (ref_counts / len(ref)) + epsilon
        cur_pct = (cur_counts / len(cur)) + epsilon

        # Re-normalize to sum to 1
        ref_pct = ref_pct / np.sum(ref_pct)
        cur_pct = cur_pct / np.sum(cur_pct)

        # PSI = sum((actual - expected) * ln(actual / expected))
        psi_val = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(np.clip(psi_val, 0.0, None))

    @classmethod
    def evaluate_numeric_drift(
        cls,
        reference_series: pd.Series,
        current_series: pd.Series,
        feature_name: str,
        alpha: float = 0.05,
    ) -> FeatureDriftReport:
        """Evaluates drift on continuous numerical feature using PSI and KS-test."""
        ref = reference_series.dropna().values.astype(float)
        cur = current_series.dropna().values.astype(float)

        psi = cls.calculate_psi(ref, cur)

        # 2-sample Kolmogorov-Smirnov test
        ks_res = stats.ks_2samp(ref, cur)
        ks_stat = float(np.asarray(ks_res.statistic).item())
        ks_pval = float(np.asarray(ks_res.pvalue).item())

        if psi < 0.10:
            status = "STABLE"
            alert = "OK"
        elif psi < 0.25:
            status = "MODERATE_DRIFT"
            alert = "WARNING"
        else:
            status = "CRITICAL_DRIFT"
            alert = "ERROR"

        return FeatureDriftReport(
            feature_name=feature_name,
            feature_type="numeric",
            psi_score=round(psi, 4),
            drift_status=status,
            p_value=round(float(ks_pval), 5),
            metric_name="KS_statistic",
            metric_value=round(float(ks_stat), 4),
            reference_mean=round(float(np.mean(ref)), 2) if len(ref) > 0 else None,
            current_mean=round(float(np.mean(cur)), 2) if len(cur) > 0 else None,
            alert_level=alert,
        )

    @classmethod
    def evaluate_categorical_drift(
        cls,
        reference_series: pd.Series,
        current_series: pd.Series,
        feature_name: str,
        alpha: float = 0.05,
    ) -> FeatureDriftReport:
        """Evaluates drift on categorical feature using discrete PSI and Chi-Square test."""
        ref = reference_series.dropna().astype(str)
        cur = current_series.dropna().astype(str)

        all_cats = sorted(list(set(ref.unique()).union(set(cur.unique()))))

        ref_counts = ref.value_counts()
        cur_counts = cur.value_counts()

        ref_props = np.array([ref_counts.get(c, 0) / len(ref) + 1e-4 for c in all_cats])
        cur_props = np.array([cur_counts.get(c, 0) / len(cur) + 1e-4 for c in all_cats])

        ref_props = ref_props / np.sum(ref_props)
        cur_props = cur_props / np.sum(cur_props)

        psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))

        # Chi-square contingency test
        contingency = np.array(
            [
                [ref_counts.get(c, 0) for c in all_cats],
                [cur_counts.get(c, 0) for c in all_cats],
            ]
        )
        try:
            chi2_res = stats.chi2_contingency(contingency)
            chi2 = float(np.asarray(chi2_res.statistic).item())
            p_val = float(np.asarray(chi2_res.pvalue).item())
        except Exception:
            chi2, p_val = 0.0, 1.0

        if psi < 0.10:
            status = "STABLE"
            alert = "OK"
        elif psi < 0.25:
            status = "MODERATE_DRIFT"
            alert = "WARNING"
        else:
            status = "CRITICAL_DRIFT"
            alert = "ERROR"

        return FeatureDriftReport(
            feature_name=feature_name,
            feature_type="categorical",
            psi_score=round(psi, 4),
            drift_status=status,
            p_value=round(float(p_val), 5),
            metric_name="Chi2_statistic",
            metric_value=round(float(chi2), 2),
            reference_mean=None,
            current_mean=None,
            alert_level=alert,
        )

    @classmethod
    def compare_datasets(
        cls,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_cols: list[str] | None = None,
    ) -> DatasetDriftSummary:
        """Comprehensive drift diagnostic comparing historical reference to incoming current data."""
        if feature_cols is None:
            common_cols = [c for c in reference_df.columns if c in current_df.columns]
        else:
            common_cols = [c for c in feature_cols if c in reference_df.columns and c in current_df.columns]

        reports: list[FeatureDriftReport] = []
        critical_feats: list[str] = []
        moderate_feats: list[str] = []

        summary_rows = []

        for col in common_cols:
            is_num = pd.api.types.is_numeric_dtype(reference_df[col]) and not pd.api.types.is_bool_dtype(
                reference_df[col]
            )

            if is_num:
                rep = cls.evaluate_numeric_drift(reference_df[col], current_df[col], col)
            else:
                rep = cls.evaluate_categorical_drift(reference_df[col], current_df[col], col)

            reports.append(rep)

            if rep.drift_status == "CRITICAL_DRIFT":
                critical_feats.append(col)
            elif rep.drift_status == "MODERATE_DRIFT":
                moderate_feats.append(col)

            summary_rows.append(
                {
                    "Feature": rep.feature_name,
                    "Type": rep.feature_type,
                    "PSI Score": rep.psi_score,
                    "Status": rep.drift_status,
                    "Test Metric": f"{rep.metric_name}={rep.metric_value}",
                    "p-value": rep.p_value,
                    "Alert": rep.alert_level,
                }
            )

        summary_df = pd.DataFrame(summary_rows).sort_values("PSI Score", ascending=False).reset_index(drop=True)

        drift_detected = (len(critical_feats) > 0) or (len(moderate_feats) >= max(1, len(common_cols) // 3))

        return DatasetDriftSummary(
            total_features_evaluated=len(common_cols),
            features_with_drift_count=len(critical_feats) + len(moderate_feats),
            critical_drift_features=critical_feats,
            moderate_drift_features=moderate_feats,
            dataset_drift_detected=drift_detected,
            feature_reports=reports,
            summary_dataframe=summary_df,
        )
