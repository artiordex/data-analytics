"""Unit tests for Point-in-Time Correct Feature Store Engine with ASOF Joins."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_analytics.feature_store import FeatureStoreEngine


def test_feature_store_point_in_time_asof_join(tmp_path: Path) -> None:
    fs = FeatureStoreEngine(storage_dir=tmp_path)

    # 1. Feature Stream: User balance snapshots at 10:00 and 12:00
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

    # 2. Observations at:
    # - u1 at 11:00: should see 10:00 balance (1000.0), NOT 12:00 (2500.0) -> ZERO DATA LEAKAGE!
    # - u1 at 13:00: should see 12:00 balance (2500.0)
    # - u1 at 09:00 (before any feature): should be NaN/None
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
    # Check o1 (at 11:00) gets 1000.0
    o1_row = joined[joined["order_id"] == "o1"].iloc[0]
    assert o1_row["user_balance__account_balance"] == 1000.0

    # Check o2 (at 13:00) gets 2500.0
    o2_row = joined[joined["order_id"] == "o2"].iloc[0]
    assert o2_row["user_balance__account_balance"] == 2500.0

    # Check o3 (at 09:00) is NaN (no future leakage)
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
