# =============================================================================
# 파일명: anomaly_triage.py
# 경로: src/data_analytics/anomaly_triage.py
# 목적: 다변량 이상치 탐지 및 합의 앙상블 기반 분류를 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Multivariate Anomaly Triage Engine.

Consensus ensemble of Isolation Forest, Local Outlier Factor (LOF), and Mahalanobis
distance for revenue fraud triage, high-value transaction anomaly detection, and
explainable outlier scoring in SaaS billing streams.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler


@dataclass
class AnomalyRecord:
    """단일 이상 거래 및 탐지기별 판정 세부 정보를 저장함."""

    index: int
    iso_score: float
    lof_score: float
    mahal_score: float
    consensus_score: float  # 0.0–1.0; higher = more anomalous
    is_anomaly: bool
    confidence: str  # "HIGH", "MEDIUM", "LOW"
    top_drivers: list[str] = field(default_factory=list)  # feature names driving anomaly
    raw: dict[str, Any] | None = None


@dataclass
class AnomalyTriageResult:
    """다변량 이상치 앙상블 분류 및 우선순위 트리아지 종합 결과를 저장함."""

    n_total: int
    n_anomalies: int
    anomaly_rate_pct: float
    # Full scored dataframe (original columns + _iso_score, _lof_score, _mahal_score, _consensus, _is_anomaly)
    scored_df: pd.DataFrame
    # Top-ranked anomalies sorted by consensus score
    top_anomalies: list[AnomalyRecord]
    # Summary stats per detector
    detector_agreement_pct: float
    insights: list[str] = field(default_factory=list)


class MultivariateAnomalyEngine:
    """Isolation Forest, LOF, 마할라노비스 거리 3종 앙상블을 통해 고위험 이상치를 다각도로 분류함."""

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        lof_neighbors: int = 20,
        mahal_threshold_pct: float = 97.5,
        consensus_threshold: float = 0.55,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.lof_neighbors = lof_neighbors
        self.mahal_threshold_pct = mahal_threshold_pct
        self.consensus_threshold = consensus_threshold
        self.random_state = random_state

        self._scaler = RobustScaler()
        self._iso = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        self._lof = LocalOutlierFactor(
            n_neighbors=lof_neighbors,
            contamination=contamination,
            novelty=False,
        )

    @staticmethod
    def _mahalanobis_scores(X: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance for each row; robust to singular covariance via pinv."""
        mu = np.mean(X, axis=0)
        cov = np.cov(X, rowvar=False)
        try:
            cov_inv = np.linalg.pinv(cov)
        except np.linalg.LinAlgError:
            return np.zeros(len(X))
        diffs = X - mu
        md = np.sqrt(np.einsum("ij,jk,ik->i", diffs, cov_inv, diffs))
        return md

    @staticmethod
    def _top_feature_drivers(
        X_scaled: np.ndarray,
        feature_names: list[str],
        idx: int,
        top_k: int = 3,
    ) -> list[str]:
        """Return top-k feature names with highest absolute z-score for a given row."""
        row = X_scaled[idx]
        z = np.abs(row)
        top_indices = np.argsort(z)[::-1][:top_k]
        return [feature_names[i] for i in top_indices if i < len(feature_names)]

    def fit_predict(
        self,
        df: pd.DataFrame,
        feature_cols: list[str] | None = None,
        top_n: int = 20,
    ) -> AnomalyTriageResult:
        """Fit ensemble detectors on df and return AnomalyTriageResult.

        Args:
            df: Input DataFrame.
            feature_cols: Numeric columns to use; if None, all numeric columns.
            top_n: Number of top anomalies to surface in result.
        """
        if feature_cols is None:
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        X_raw = df[feature_cols].fillna(df[feature_cols].median()).values
        X_scaled = self._scaler.fit_transform(X_raw)

        # 1. Isolation Forest — anomaly_score (higher = more anomalous, range ~0-1)
        iso_labels = self._iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
        iso_raw_scores = -self._iso.score_samples(X_scaled)  # negate: higher = anomalous
        # Normalize to [0, 1]
        iso_min, iso_max = iso_raw_scores.min(), iso_raw_scores.max()
        iso_scores = (iso_raw_scores - iso_min) / (iso_max - iso_min + 1e-9)

        # 2. LOF — negative_outlier_factor (more negative = more anomalous)
        lof_raw = -self._lof.fit_predict(X_scaled)  # sklearn fit_predict returns -1/1
        lof_factors = -self._lof.negative_outlier_factor_  # positive now; higher = anomalous
        lof_min, lof_max = lof_factors.min(), lof_factors.max()
        lof_scores = (lof_factors - lof_min) / (lof_max - lof_min + 1e-9)

        # 3. Mahalanobis
        mahal_raw = self._mahalanobis_scores(X_scaled)
        mahal_min, mahal_max = mahal_raw.min(), mahal_raw.max()
        mahal_scores = (mahal_raw - mahal_min) / (mahal_max - mahal_min + 1e-9)

        # Consensus: equal-weight geometric mean → flag if > threshold
        consensus = (iso_scores + lof_scores + mahal_scores) / 3.0
        is_anomaly = consensus >= self.consensus_threshold

        # Detector agreement count (all 3 agree = highest confidence)
        iso_flag = iso_labels == -1
        lof_flag = lof_raw == 1
        mahal_threshold_val = np.percentile(mahal_raw, self.mahal_threshold_pct)
        mahal_flag = mahal_raw >= mahal_threshold_val
        detector_votes = iso_flag.astype(int) + lof_flag.astype(int) + mahal_flag.astype(int)

        n_all_agree = int((detector_votes == 3).sum())
        n_total = len(df)
        n_anomalies = int(is_anomaly.sum())
        detector_agreement_pct = round(n_all_agree / max(n_anomalies, 1) * 100, 1)

        # Build scored dataframe
        scored_df = df.copy()
        scored_df["_iso_score"] = np.round(iso_scores, 4)
        scored_df["_lof_score"] = np.round(lof_scores, 4)
        scored_df["_mahal_score"] = np.round(mahal_scores, 4)
        scored_df["_consensus_score"] = np.round(consensus, 4)
        scored_df["_detector_votes"] = detector_votes
        scored_df["_is_anomaly"] = is_anomaly

        # Build top anomaly records
        top_anomalies: list[AnomalyRecord] = []
        anomaly_indices = np.where(is_anomaly)[0]
        anomaly_indices_sorted = anomaly_indices[np.argsort(consensus[anomaly_indices])[::-1]]
        for i in anomaly_indices_sorted[:top_n]:
            votes = int(detector_votes[i])
            if votes == 3:
                confidence = "HIGH"
            elif votes == 2:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"
            top_drivers = self._top_feature_drivers(X_scaled, feature_cols, i)
            raw_row = {col: df.iloc[i][col] for col in df.columns}
            top_anomalies.append(
                AnomalyRecord(
                    index=int(df.index.values[i]) if not isinstance(df.index, pd.RangeIndex) else i,
                    iso_score=float(iso_scores[i]),
                    lof_score=float(lof_scores[i]),
                    mahal_score=float(mahal_scores[i]),
                    consensus_score=float(consensus[i]),
                    is_anomaly=True,
                    confidence=confidence,
                    top_drivers=top_drivers,
                    raw=raw_row,
                )
            )

        # Generate insights
        insights: list[str] = []
        if n_anomalies > 0:
            anomaly_rate = n_anomalies / n_total * 100
            insights.append(
                f"전체 {n_total:,}건 중 {n_anomalies}건({anomaly_rate:.1f}%)이 이상치로 탐지됨 "
                f"(Iso + LOF + Mahalanobis 3-Way 컨센서스 임계값 {self.consensus_threshold:.2f})."
            )
            high_conf = [a for a in top_anomalies if a.confidence == "HIGH"]
            if high_conf:
                insights.append(
                    f"3개 탐지기 전체 일치(HIGH Confidence) 이상치: {len(high_conf)}건 — 즉각 사기/오류 수동 리뷰 우선순위 대상."
                )
            all_drivers: dict[str, int] = {}
            for a in top_anomalies:
                for d in a.top_drivers:
                    all_drivers[d] = all_drivers.get(d, 0) + 1
            if all_drivers:
                top_driver = max(all_drivers, key=lambda k: all_drivers[k])
                insights.append(
                    f"이상 행동 주도 피처: '{top_driver}' ({all_drivers[top_driver]}개 이상 거래에서 공통 드라이버로 집계)."
                )
        else:
            insights.append("컨센서스 임계값 초과 이상치 없음 — 정상 분포 데이터셋.")

        return AnomalyTriageResult(
            n_total=n_total,
            n_anomalies=n_anomalies,
            anomaly_rate_pct=round(n_anomalies / n_total * 100, 2),
            scored_df=scored_df,
            top_anomalies=top_anomalies,
            detector_agreement_pct=detector_agreement_pct,
            insights=insights,
        )


def generate_synthetic_transaction_stream(
    n_records: int = 2000,
    fraud_rate: float = 0.04,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthetic B2B SaaS billing transaction stream with injected anomalies.

    Normal transactions: amounts $49–$999, regular cadence, single seat.
    Fraud anomalies: atypically high amount, unusual hour, excessive seats or quantity.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(n_records * fraud_rate))
    n_normal = n_records - n_fraud

    channels = ["stripe_card", "bank_transfer", "paypal", "invoice_net30"]
    plans = ["Starter", "Growth", "Scale", "Enterprise"]

    # Normal
    normal_rows = {
        "txn_id": [f"TXN-{i:05d}" for i in range(n_normal)],
        "amount_usd": rng.uniform(49, 999, n_normal).round(2),
        "quantity": rng.integers(1, 5, n_normal),
        "hour_of_day": rng.integers(8, 20, n_normal),
        "day_of_week": rng.integers(0, 5, n_normal),  # Mon–Fri
        "retry_count": rng.choice([0, 1], p=[0.94, 0.06], size=n_normal),
        "seats": rng.integers(1, 20, n_normal),
        "channel": rng.choice(channels, n_normal),
        "plan": rng.choice(plans, n_normal),
        "is_fraud": [False] * n_normal,
    }

    # Anomalies: high amount, odd hours, many retries, extreme seats
    fraud_rows = {
        "txn_id": [f"TXN-F{i:04d}" for i in range(n_fraud)],
        "amount_usd": rng.uniform(5000, 50000, n_fraud).round(2),  # abnormally high
        "quantity": rng.integers(10, 50, n_fraud),
        "hour_of_day": rng.choice([0, 1, 2, 3, 22, 23], n_fraud),  # off-hours
        "day_of_week": rng.choice([5, 6], n_fraud),  # weekend
        "retry_count": rng.integers(3, 10, n_fraud),
        "seats": rng.integers(200, 1000, n_fraud),
        "channel": rng.choice(channels, n_fraud),
        "plan": rng.choice(["Starter", "Growth"], n_fraud),  # cheap plan, high $
        "is_fraud": [True] * n_fraud,
    }

    df_normal = pd.DataFrame(normal_rows)
    df_fraud = pd.DataFrame(fraud_rows)
    df = pd.concat([df_normal, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df
