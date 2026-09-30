# =============================================================================
# 파일명: metrics.py
# 경로: src/data_analytics/metrics.py
# 목적: 스타트업 핵심 KPI 지표 및 비즈니스 인텔리전스를 산출함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""스타트업 비즈니스 인텔리전스 및 핵심 지표 엔진"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger("data_analytics.metrics")


class MetricsCalculator:
    """MRR, Churn Rate, LTV, CAC 등 스타트업 핵심 재무 및 성장 KPI를 계산함"""

    @staticmethod
    def calculate_mrr(
        df: pd.DataFrame,
        date_col: str = "transaction_date",
        amount_col: str = "amount",
        user_col: str = "user_id",
        freq: str = "MS",  # 월 시작일
    ) -> pd.DataFrame:
        """월 반복 매출(MRR), 유료 사용자 수, ARPU를 기간별로 계산함"""
        temp = df.copy()
        temp[date_col] = pd.to_datetime(temp[date_col])
        temp["period"] = temp[date_col].dt.to_period("M").dt.to_timestamp()

        grouped = (
            temp.groupby("period")
            .agg(
                mrr=(amount_col, "sum"),
                paying_users=(user_col, "nunique"),
                total_transactions=(amount_col, "count"),
            )
            .reset_index()
        )

        grouped["arpu"] = (grouped["mrr"] / grouped["paying_users"]).round(2)
        grouped["mrr_growth_pct"] = grouped["mrr"].pct_change() * 100.0
        return grouped

    @staticmethod
    def calculate_cohort_retention(
        df: pd.DataFrame,
        user_col: str = "user_id",
        date_col: str = "activity_date",
    ) -> pd.DataFrame:
        """0개월부터 N개월까지의 코호트 리텐션 행렬을 생성함"""
        temp = df.copy()
        actual_date = date_col
        if actual_date not in temp.columns:
            for candidate in ["transaction_date", "signup_date", "date", "created_at"]:
                if candidate in temp.columns:
                    actual_date = candidate
                    break
        temp[actual_date] = pd.to_datetime(temp[actual_date])
        temp["activity_period"] = temp[actual_date].dt.to_period("M")

        # 사용자별 첫 활동 기간으로 코호트 결정
        cohorts = temp.groupby(user_col)["activity_period"].min().reset_index()
        cohorts.columns = [user_col, "cohort"]

        merged = pd.merge(temp, cohorts, on=user_col)
        # 월 오프셋(기간 차이) 계산
        merged["cohort_index"] = (merged["activity_period"].dt.year - merged["cohort"].dt.year) * 12 + (
            merged["activity_period"].dt.month - merged["cohort"].dt.month
        )

        cohort_data = merged.groupby(["cohort", "cohort_index"])[user_col].nunique().reset_index()
        cohort_pivot = cohort_data.pivot(index="cohort", columns="cohort_index", values=user_col)

        # 코호트 규모(0열) 기준 유지율 계산
        cohort_sizes = cohort_pivot.iloc[:, 0]
        retention_matrix = cohort_pivot.divide(cohort_sizes, axis=0) * 100.0

        return retention_matrix.round(1)

    @staticmethod
    def calculate_funnel_conversion(
        df: pd.DataFrame,
        stage_order: list[str],
        stage_col: str = "stage",
        user_col: str = "user_id",
    ) -> pd.DataFrame:
        """퍼널 단계별 이탈률과 전환율을 계산함"""
        stage_counts = []
        for stage in stage_order:
            count = df[df[stage_col] == stage][user_col].nunique()
            stage_counts.append({"stage": stage, "users": count})

        funnel_df = pd.DataFrame(stage_counts)
        initial_users = funnel_df.iloc[0]["users"] if len(funnel_df) > 0 and funnel_df.iloc[0]["users"] > 0 else 1

        funnel_df["overall_conversion_pct"] = ((funnel_df["users"] / initial_users) * 100.0).round(2)
        funnel_df["step_conversion_pct"] = (
            (funnel_df["users"] / funnel_df["users"].shift(1).fillna(funnel_df["users"])) * 100.0
        ).round(2)
        funnel_df["dropoff_users"] = funnel_df["users"].shift(1).fillna(funnel_df["users"]) - funnel_df["users"]

        return funnel_df

    @staticmethod
    def detect_outliers_iqr(
        series: pd.Series,
        factor: float = 1.5,
    ) -> pd.Series:
        """사분위 범위(IQR)를 사용해 수치형 시계열의 이상치를 탐지함"""
        clean = series.dropna()
        q1 = clean.quantile(0.25)
        q3 = clean.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - (factor * iqr)
        upper_bound = q3 + (factor * iqr)
        return (series < lower_bound) | (series > upper_bound)
