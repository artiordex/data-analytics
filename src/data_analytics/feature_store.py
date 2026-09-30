# =============================================================================
# 파일명: feature_store.py
# 경로: src/data_analytics/feature_store.py
# 목적: ASOF 결합 기반 시점 정합 피처 저장소를 관리함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""ASOF 조인 기반 시점 정합 특성 저장소 엔진

DuckDB/Polars의 벡터화 ASOF 조인으로 관측 시점에 존재했던 특성값만 연결해 오프라인 머신러닝 및 과거 분석에서 레이블 누출과 목표값 엿보기를 방지함
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from data_analytics.config import PROCESSED_DATA_DIR

logger = logging.getLogger("data_analytics.feature_store")


@dataclass
class FeatureViewMeta:
    """피처 뷰의 메타데이터 및 등록 정보를 저장함"""
    name: str
    entity_key: str
    timestamp_col: str
    feature_cols: list[str]
    description: str


class FeatureStoreEngine:
    """관측 시점 이전의 최신 피처 스냅샷만을 결합하는 ASOF 조인 기반 시점 정합성 피처 스토어를 제공함"""

    def __init__(self, storage_dir: Path | None = None) -> None:
        self.storage_dir = storage_dir or (PROCESSED_DATA_DIR / "feature_store")
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.registry: dict[str, FeatureViewMeta] = {}
        self.con = duckdb.connect(":memory:")

    def register_feature_view(
        self,
        name: str,
        df: pd.DataFrame,
        entity_key: str,
        timestamp_col: str,
        feature_cols: list[str],
        description: str = "",
    ) -> FeatureViewMeta:
        """특성 뷰를 등록하고 열 지향 Parquet 형식으로 저장함"""
        # 타임스탬프를 datetime 형식으로 변환
        clean_df = df.copy()
        clean_df[timestamp_col] = pd.to_datetime(clean_df[timestamp_col])

        # Parquet으로 저장
        view_path = self.storage_dir / f"{name}.parquet"
        cols_to_save = [entity_key, timestamp_col] + feature_cols
        clean_df[cols_to_save].to_parquet(view_path, index=False, compression="snappy")

        meta = FeatureViewMeta(
            name=name,
            entity_key=entity_key,
            timestamp_col=timestamp_col,
            feature_cols=feature_cols,
            description=description,
        )
        self.registry[name] = meta
        self.con.register(name, clean_df[cols_to_save])
        logger.info(f"Registered FeatureView '{name}' ({len(clean_df):,} rows, {len(feature_cols)} features)")
        return meta

    def get_historical_features(
        self,
        observations: pd.DataFrame,
        observation_entity_key: str,
        observation_timestamp_col: str,
        feature_view_names: list[str],
    ) -> pd.DataFrame:
        """미래 데이터 누출을 막는 시점 정합 ASOF 조인을 수행함

        각 관측 행에서 특성 시각이 관측 시각 이하인 최신 기록을 연결함
        """
        obs = observations.copy()
        obs[observation_timestamp_col] = pd.to_datetime(obs[observation_timestamp_col])
        self.con.register("obs_df", obs)

        # 단계별 DuckDB ASOF JOIN SQL 생성
        current_table = "obs_df"
        for idx, view_name in enumerate(feature_view_names):
            if view_name not in self.registry:
                raise ValueError(f"FeatureView '{view_name}' is not registered.")

            meta = self.registry[view_name]
            joined_table = f"_step_{idx}"

            # DuckDB 벡터화 ASOF JOIN
            sql = f"""
            SELECT
                t.*,
                {", ".join([f"f.{col} AS {view_name}__{col}" for col in meta.feature_cols])}
            FROM {current_table} t
            ASOF LEFT JOIN {view_name} f
                ON t.{observation_entity_key} = f.{meta.entity_key}
                AND t.{observation_timestamp_col} >= f.{meta.timestamp_col}
            """
            self.con.execute(f"CREATE OR REPLACE TEMP TABLE {joined_table} AS {sql}")
            current_table = joined_table

        result_df = self.con.execute(f"SELECT * FROM {current_table}").fetchdf()
        return result_df

    @classmethod
    def generate_sample_feature_streams(cls) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """현실적인 엔터티 이벤트와 비동기 특성 스냅샷을 생성함"""
        np.random.seed(42)
        n_users = 200

        # 특성 스트림 1: 일별 이용 현황(로그인 수, 앱 사용 시간 등)
        engagement_records = []
        for uid in range(1, n_users + 1):
            base_date = datetime(2025, 1, 1)
            for day in range(0, 90, 7):  # 주별 스냅샷
                ts = base_date + timedelta(days=int(day))
                engagement_records.append(
                    {
                        "user_id": f"USR_{uid:04d}",
                        "feature_ts": ts,
                        "weekly_active_days": int(np.random.randint(1, 8)),
                        "app_minutes": round(float(np.random.gamma(30, 2)), 1),
                    }
                )
        df_engagement = pd.DataFrame(engagement_records)

        # 특성 스트림 2: 월별 신용·금융 위험 프로파일
        financial_records = []
        for uid in range(1, n_users + 1):
            base_date = datetime(2025, 1, 1)
            for month in range(4):  # 월별 스냅샷
                ts = base_date + timedelta(days=int(month * 30))
                financial_records.append(
                    {
                        "user_id": f"USR_{uid:04d}",
                        "financial_ts": ts,
                        "credit_score": int(np.random.normal(720, 40)),
                        "debt_to_income": round(float(np.random.uniform(0.1, 0.45)), 3),
                    }
                )
        df_financial = pd.DataFrame(financial_records)

        # 관측 테이블: 임의 시점의 구매·전환 이벤트
        obs_records = []
        for uid in range(1, n_users + 1):
            n_events = int(np.random.randint(1, 4))
            for _ in range(n_events):
                event_day = int(np.random.randint(10, 85))
                event_hour = int(np.random.randint(0, 24))
                event_ts = datetime(2025, 1, 1) + timedelta(days=event_day, hours=event_hour)
                converted = int(np.random.random() < 0.25)
                obs_records.append(
                    {
                        "event_id": f"EVT_{len(obs_records) + 1:05d}",
                        "user_id": f"USR_{uid:04d}",
                        "event_ts": event_ts,
                        "target_conversion": converted,
                    }
                )
        df_obs = pd.DataFrame(obs_records).sort_values("event_ts").reset_index(drop=True)

        return df_engagement, df_financial, df_obs
