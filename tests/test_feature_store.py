"""시점 정합 ASOF 조인 특성 저장소 엔진 테스트"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_analytics.feature_store import FeatureStoreEngine


def test_feature_store_point_in_time_asof_join(tmp_path: Path) -> None:
    fs = FeatureStoreEngine(storage_dir=tmp_path)

    # 특성 스트림: 10시와 12시의 사용자 잔액 스냅샷
    features_df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2"],
            "updated_at": ["2026-01-01 10:00:00", "2026-01-01 12:00:00", "2026-01-01 10:00:00"],
            "account_balance": [1000.0, 2500.0, 500.0],
        }
    )

    fs.register_feature_view(
        name="user_balance",
        df=features_df,
        entity_key="user_id",
        timestamp_col="updated_at",
        feature_cols=["account_balance"],
    )

    # 관측 시점:
    # - u1은 11시에 10시 잔액(1000.0)을 사용해야 하며, 12시 값(2500.0)이 섞이면 안 됨
    # - u1은 13시에 12시 잔액(2500.0)을 사용해야 함
    # - u1의 09:00 관측값은 특성 생성 전이므로 NaN/None이어야 함
    obs_df = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "user_id": ["u1", "u1", "u1"],
            "ordered_at": ["2026-01-01 11:00:00", "2026-01-01 13:00:00", "2026-01-01 09:00:00"],
        }
    )

    joined = fs.get_historical_features(
        observations=obs_df,
        observation_entity_key="user_id",
        observation_timestamp_col="ordered_at",
        feature_view_names=["user_balance"],
    )

    assert len(joined) == 3
    # o1(11시)의 값이 1000.0인지 확인
    o1_row = joined[joined["order_id"] == "o1"].iloc[0]
    assert o1_row["user_balance__account_balance"] == 1000.0

    # o2(13시)의 값이 2500.0인지 확인
    o2_row = joined[joined["order_id"] == "o2"].iloc[0]
    assert o2_row["user_balance__account_balance"] == 2500.0

    # o3(09시)가 NaN인지 확인(미래 데이터 누수 없음)
    o3_row = joined[joined["order_id"] == "o3"].iloc[0]
    assert pd.isna(o3_row["user_balance__account_balance"])


def test_feature_store_multi_view_streams(tmp_path: Path) -> None:
    fs = FeatureStoreEngine(storage_dir=tmp_path)
    df_eng, df_fin, df_obs = FeatureStoreEngine.generate_sample_feature_streams()

    fs.register_feature_view(
        name="engagement_features",
        df=df_eng,
        entity_key="user_id",
        timestamp_col="feature_ts",
        feature_cols=["weekly_active_days", "app_minutes"],
    )

    fs.register_feature_view(
        name="financial_features",
        df=df_fin,
        entity_key="user_id",
        timestamp_col="financial_ts",
        feature_cols=["credit_score", "debt_to_income"],
    )

    joined = fs.get_historical_features(
        observations=df_obs,
        observation_entity_key="user_id",
        observation_timestamp_col="event_ts",
        feature_view_names=["engagement_features", "financial_features"],
    )

    assert len(joined) == len(df_obs)
    assert "engagement_features__weekly_active_days" in joined.columns
    assert "engagement_features__app_minutes" in joined.columns
    assert "financial_features__credit_score" in joined.columns
    assert "financial_features__debt_to_income" in joined.columns
