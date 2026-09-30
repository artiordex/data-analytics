# =============================================================================
# 파일명: profiling.py
# 경로: src/data_analytics/profiling.py
# 목적: 데이터 기초 통계 프로파일링 및 이상치 탐지를 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Statistical Data Profiling & Multivariate Anomaly Detection Engine."""

from __future__ import annotations

import logging
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

logger = logging.getLogger("data_analytics.profiling")


class ProfileReport(NamedTuple):
    """수치형 및 범주형 데이터 프로파일링 통계와 고상관 특성 쌍을 저장함."""
    numeric_summary: pd.DataFrame
    categorical_summary: pd.DataFrame
    high_correlations: list[dict[str, Any]]
    anomalies: pd.DataFrame
    total_anomalies_detected: int


class DataProfiler:
    """데이터셋의 요약 통계, 결측율, 왜도 및 다변량 특성 간 상관관계를 점검함."""

    @classmethod
    def profile_dataset(
        cls,
        df: pd.DataFrame,
        anomaly_contamination: float = 0.02,
    ) -> ProfileReport:
        """Run complete statistical profile across numeric and categorical variables."""
        # 1. Numeric Profiles
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_stats = []

        for col in num_cols:
            clean = df[col].dropna()
            if len(clean) == 0:
                continue

            q25 = clean.quantile(0.25)
            q75 = clean.quantile(0.75)
            iqr = q75 - q25

            num_stats.append(
                {
                    "column": col,
                    "mean": round(float(clean.mean()), 2),
                    "std": round(float(clean.std()), 2),
                    "median": round(float(clean.median()), 2),
                    "min": round(float(clean.min()), 2),
                    "max": round(float(clean.max()), 2),
                    "iqr": round(float(iqr), 2),
                    "skewness": round(float(stats.skew(clean)), 2),
                    "kurtosis": round(float(stats.kurtosis(clean)), 2),
                    "outlier_count_iqr": int(((clean < q25 - 1.5 * iqr) | (clean > q75 + 1.5 * iqr)).sum()),
                }
            )

        num_df = pd.DataFrame(num_stats)

        # 2. Categorical Profiles
        cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        cat_stats = []
        for col in cat_cols:
            s = df[col].dropna()
            top_val = s.mode().iloc[0] if len(s) > 0 else "-"
            top_freq = s.value_counts().iloc[0] if len(s) > 0 else 0
            cat_stats.append(
                {
                    "column": col,
                    "unique_count": int(s.nunique()),
                    "top_value": str(top_val),
                    "top_frequency": int(top_freq),
                    "top_pct": round((top_freq / len(s) * 100.0), 1) if len(s) > 0 else 0.0,
                }
            )
        cat_df = pd.DataFrame(cat_stats)

        # 3. High Correlation Detection (|r| >= 0.80)
        high_corr = []
        if len(num_cols) >= 2:
            corr_mat = df[num_cols].corr()
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    col_a = num_cols[i]
                    col_b = num_cols[j]
                    r = corr_mat.iloc[i, j]
                    if abs(r) >= 0.80 and not np.isnan(r):
                        high_corr.append(
                            {
                                "feature_a": col_a,
                                "feature_b": col_b,
                                "correlation": round(float(r), 4),
                            }
                        )

        # 4. Multivariate Anomaly Detection via Isolation Forest
        anomalies_df = pd.DataFrame()
        if len(num_cols) >= 1 and len(df) >= 20:
            X_num = df[num_cols].fillna(df[num_cols].median())
            iso = IsolationForest(contamination=anomaly_contamination, random_state=42)
            preds = iso.fit_predict(X_num)
            scores = iso.decision_function(X_num)

            anomaly_mask = preds == -1
            anomalies_df = df[anomaly_mask].copy()
            anomalies_df["anomaly_score"] = np.round(scores[anomaly_mask], 4)
            anomalies_df = anomalies_df.sort_values("anomaly_score").reset_index(drop=True)

        return ProfileReport(
            numeric_summary=num_df,
            categorical_summary=cat_df,
            high_correlations=high_corr,
            anomalies=anomalies_df,
            total_anomalies_detected=len(anomalies_df),
        )
