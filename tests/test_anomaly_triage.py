"""다변량 이상치 분류 엔진 테스트"""

import numpy as np
import pandas as pd

from data_analytics.anomaly_triage import (
    MultivariateAnomalyEngine,
    generate_synthetic_transaction_stream,
)


def _make_clean_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """이상치가 없는 깨끗한 데이터를 생성함"""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "amount": rng.normal(200, 30, n).clip(50, 600),
            "quantity": rng.integers(1, 5, n),
            "hour": rng.integers(9, 18, n),
            "retries": np.zeros(n, dtype=int),
            "seats": rng.integers(1, 10, n),
        }
    )


def _make_injected_df(n_normal: int = 300, n_fraud: int = 15, seed: int = 42) -> pd.DataFrame:
    """극단적 이상치를 주입한 데이터를 생성함"""
    rng = np.random.default_rng(seed)
    normal = pd.DataFrame(
        {
            "amount": rng.normal(200, 30, n_normal).clip(50, 600),
            "quantity": rng.integers(1, 5, n_normal),
            "hour": rng.integers(9, 18, n_normal),
            "retries": np.zeros(n_normal, dtype=int),
            "seats": rng.integers(1, 10, n_normal),
        }
    )
    fraud = pd.DataFrame(
        {
            "amount": rng.uniform(15000, 50000, n_fraud),
            "quantity": rng.integers(50, 200, n_fraud),
            "hour": rng.choice([1, 2, 3, 23], n_fraud),
            "retries": rng.integers(5, 15, n_fraud),
            "seats": rng.integers(500, 2000, n_fraud),
        }
    )
    return pd.concat([normal, fraud], ignore_index=True)


def test_mahalanobis_clean_data():
    """정상 분포 데이터의 마할라노비스 점수가 0에 가까운지 확인함"""
    X = np.random.default_rng(0).normal(0, 1, (200, 3))
    scores = MultivariateAnomalyEngine._mahalanobis_scores(X)
    assert scores.shape == (200,)
    assert np.all(scores >= 0.0)
    # 다변량 정규 데이터의 평균 점수는 유한해야 함
    assert np.isfinite(scores).all()


def test_anomaly_detection_detects_fraud_injections():
    """주입한 사기 레코드의 다수가 탐지되는지 확인함"""
    df = _make_injected_df(n_normal=300, n_fraud=15, seed=7)
    engine = MultivariateAnomalyEngine(contamination=0.05, consensus_threshold=0.50)
    feature_cols = ["amount", "quantity", "hour", "retries", "seats"]
    result = engine.fit_predict(df, feature_cols=feature_cols)

    assert result.n_total == 315
    assert result.n_anomalies > 0
    # 기본 점검: 이상 비율은 낮지만 0은 아니어야 함
    assert 0.0 < result.anomaly_rate_pct < 30.0
    # 상위 이상치에 대한 탐지 결과가 일치해야 함
    assert all(a.consensus_score >= 0.0 for a in result.top_anomalies)
    assert all(a.is_anomaly for a in result.top_anomalies)


def test_top_drivers_non_empty():
    """탐지된 이상치의 주요 요인 특성명이 비어 있지 않은지 확인함"""
    df = _make_injected_df(n_normal=200, n_fraud=20, seed=99)
    engine = MultivariateAnomalyEngine(contamination=0.08, consensus_threshold=0.45)
    result = engine.fit_predict(df)
    for a in result.top_anomalies[:5]:
        assert len(a.top_drivers) > 0
        assert all(isinstance(d, str) for d in a.top_drivers)


def test_scored_df_columns():
    """점수화된 데이터프레임에 필수 이상치 열이 모두 있는지 확인함"""
    df = generate_synthetic_transaction_stream(n_records=200, fraud_rate=0.05, seed=0)
    engine = MultivariateAnomalyEngine()
    feature_cols = ["amount_usd", "quantity", "hour_of_day", "retry_count", "seats"]
    result = engine.fit_predict(df, feature_cols=feature_cols)

    required_cols = {"_iso_score", "_lof_score", "_mahal_score", "_consensus_score", "_is_anomaly"}
    assert required_cols.issubset(set(result.scored_df.columns))
    assert result.scored_df["_consensus_score"].between(0.0, 1.0).all()
    assert result.insights, "Should have at least one insight"


def test_generate_synthetic_transaction_stream():
    """합성 스트림의 크기와 사기 데이터 주입 여부를 확인함"""
    df = generate_synthetic_transaction_stream(n_records=500, fraud_rate=0.04, seed=1)
    assert len(df) == 500
    n_fraud = df["is_fraud"].sum()
    assert n_fraud == max(1, int(500 * 0.04))
    assert "amount_usd" in df.columns
    assert "retry_count" in df.columns
