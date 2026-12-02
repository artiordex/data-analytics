# =============================================================================
# 파일명: metrics.py
# 경로: src/data_analytics/metrics.py
# 목적: 스타트업 핵심 KPI 지표 및 비즈니스 인텔리전스를 산출함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""스타트업 비즈니스 인텔리전스 및 핵심 지표 엔진"""

from __future__ import annotations

import logging
import math
from numbers import Real

import numpy as np
import pandas as pd

from ._funnel_counts import unique_users_by_stage
from ._numeric_validation import contains_complex_values

logger = logging.getLogger("data_analytics.metrics")


class MetricsCalculator:
    """MRR, Churn Rate, LTV, CAC 등 스타트업 핵심 재무 및 성장 KPI를 계산함"""

    @staticmethod
    def calculate_mrr(
        df: pd.DataFrame,
        date_col: str = "transaction_date",
        amount_col: str = "amount",
        user_col: str = "user_id",
        freq: str = "MS",
    ) -> pd.DataFrame:
        """거래를 `freq` 구간으로 묶어 MRR, 유료 사용자 수, ARPU를 계산함

        `freq`는 Pandas 날짜 빈도이며 기본값 `MS`는 월 시작 경계를 사용함
        빈 입력은 결과 행이 없는 같은 스키마를 반환하고 거래가 없는 구간은 생략하며 `period`는 timezone-naive timestamp로 반환함
        월 이외의 `freq`에는 구간 매출을 계산하며 월 환산이나 누락 구간 보정은 하지 않음
        `mrr_growth_pct`는 남은 결과 행끼리 비교하며 경과한 구간 수로 정규화하지 않음
        `user_col`의 결측값은 `paying_users`에서 제외되지만 해당 행의 유효한 금액은 MRR에 포함됨
        빈 문자열은 사용자 식별자 하나로 집계되므로 직접 호출자는 필요에 따라 입력을 검증해야 함
        결측 금액은 합계와 거래 수에서 제외되며 사용자는 금액 유효성과 별도로 셈함
        결측이 아닌 금액은 실수형 숫자여야 하며 문자열, 불리언, 복소수 금액은 `ValueError`로 거부함
        구간별 MRR 합계는 유한해야 하며 합산 결과가 실수 범위를 넘으면 해당 기간을 포함한 `ValueError`를 발생시킴
        유료 사용자 수가 0인 구간의 ARPU는 비유한 값이며 CLI와 보고서에서는 `N/A`로 표시함
        전월 MRR이 0이거나 성장률 계산이 실수 범위를 넘으면 성장률은 비유한 값일 수 있으며 CLI와 보고서에서는 `N/A`로 표시함
        결과 열은 `period`, `mrr`, `paying_users`, `total_transactions`, `arpu`, `mrr_growth_pct` 순임
        """
        temp = df.copy()
        temp[date_col] = pd.to_datetime(temp[date_col])
        if temp[date_col].isna().any():
            raise ValueError(f"{date_col!r} must contain a valid date for every transaction.")
        amounts = temp[amount_col].dropna()
        if contains_complex_values(amounts) or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in amounts
        ):
            raise ValueError(f"{amount_col!r} must contain real numeric values or missing values.")

        grouped = (
            temp.groupby(pd.Grouper(key=date_col, freq=freq))
            .agg(
                mrr=(amount_col, "sum"),
                paying_users=(user_col, "nunique"),
                total_transactions=(amount_col, "count"),
                _period_rows=(date_col, "size"),
            )
            .reset_index()
        )
        grouped = (
            grouped.loc[grouped.pop("_period_rows").gt(0)]
            .rename(columns={date_col: "period"})
            .reset_index(drop=True)
        )
        if isinstance(grouped["period"].dtype, pd.DatetimeTZDtype):
            grouped["period"] = grouped["period"].dt.tz_localize(None)

        if contains_complex_values(grouped["mrr"]):
            raise ValueError(f"Monthly MRR totals from {amount_col!r} must be real numeric values.")
        try:
            mrr_values = grouped["mrr"].to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Monthly MRR totals from {amount_col!r} must be real numeric values.") from exc
        nonfinite_mrr = ~np.isfinite(mrr_values)
        if nonfinite_mrr.any():
            first_period = grouped.loc[nonfinite_mrr, "period"].iloc[0]
            raise ValueError(f"Monthly MRR total for period {first_period} must be finite.")

        grouped["arpu"] = (grouped["mrr"] / grouped["paying_users"]).round(2)
        grouped["mrr_growth_pct"] = grouped["mrr"].pct_change() * 100.0
        return grouped

    @staticmethod
    def calculate_cohort_retention(
        df: pd.DataFrame,
        user_col: str = "user_id",
        date_col: str = "activity_date",
    ) -> pd.DataFrame:
        """사용자별 최초 활동 월을 기준으로 월별 코호트 잔존율을 계산함

        `user_col`은 사용자 식별 열이며 `date_col`이 없으면 `transaction_date`,
        `signup_date`, `date`, `created_at` 순으로 날짜 열을 선택함
        timezone이 있는 날짜는 UTC로 변환하지 않고 입력 timestamp의 달력 월을 사용함
        결측 사용자 ID 행은 코호트 생성과 잔존율 계산에서 제외하고 빈 문자열 ID는 한 사용자로 셈함
        결측 사용자 ID를 제외한 거래의 날짜는 모두 유효해야 함 그렇지 않으면 `ValueError`를 발생시킴
        코호트 규모와 월별 잔존 인원은 각 사용자 ID를 한 번만 셈함
        사용자 또는 입력 행이 없으면 빈 행렬을 반환하며 인덱스는 월 `Period`, 열은 경과 월임
        결과 셀은 0부터 100까지의 잔존 퍼센트이며 관측되지 않은 코호트 나이는 결측으로 남김
        """
        temp = df.copy()
        actual_date = date_col
        if actual_date not in temp.columns:
            for candidate in ["transaction_date", "signup_date", "date", "created_at"]:
                if candidate in temp.columns:
                    actual_date = candidate
                    break
        if actual_date not in temp.columns:
            raise KeyError(actual_date)
        temp = temp.loc[temp[user_col].notna()].copy()
        if temp.empty:
            return pd.DataFrame(
                index=pd.PeriodIndex([], freq="M", name="cohort"),
                columns=pd.Index([], dtype="int64", name="cohort_index"),
                dtype="float64",
            )
        temp[actual_date] = pd.to_datetime(temp[actual_date])
        if temp[actual_date].isna().any():
            raise ValueError(f"{actual_date!r} must contain a valid date for each identified user.")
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
        """지정 순서에 따라 단계별 고유 사용자와 전환 지표를 계산함

        `stage_order` 순서대로 결과를 만들고 관측되지 않은 단계는 사용자 수 0인 행으로 반환함
        중복 단계 레이블은 결과 행에도 반복되므로 단계 목록은 고유하게 전달해야 함
        반복 사용자 행은 한 번만 셈함
        결측 사용자 ID는 제외하며 빈 문자열 ID는 하나의 사용자로 셈함
        전체 전환율은 첫 단계 대비, 단계 전환율과 이탈 인원은 바로 앞 단계 대비 계산함
        첫 단계가 0명이면 계산 분모는 1이지만 보고서와 차트는 전체 전환율을 `N/A`로 표시함
        앞 단계가 0명이면 단계 전환율은 유한하지 않을 수 있음
        빈 `stage_order`는 행이 없는 같은 스키마의 DataFrame을 반환함
        반환 열은 `stage`, `users`, `overall_conversion_pct`, `step_conversion_pct`, `dropoff_users` 순임
        """
        stage_counts = [
            {"stage": stage, "users": users}
            for stage, users in unique_users_by_stage(df, stage_col, stage_order, user_col)
        ]

        funnel_df = pd.DataFrame(stage_counts, columns=["stage", "users"])
        funnel_df = funnel_df.astype({"users": "int64"})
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
        """IQR 경계 밖의 값에 표시한 원래 인덱스 정렬 Boolean mask를 반환함

        null은 사분위 경계 계산에서 제외하며 반환 mask는 원래 인덱스를 유지함
        비어 있거나 null만 있는 입력은 모두 False인 mask, 상수열은 이상치 없음으로 처리함
        `factor`는 유한한 0 이상의 실수여야 하며 그 밖의 값은 `ValueError`로 거부함
        값은 실수형 수치여야 하며 비유한 값과 복소수는 `ValueError`로 거부함
        """
        if (
            isinstance(factor, bool)
            or not isinstance(factor, Real)
            or not math.isfinite(factor)
            or factor < 0
        ):
            raise ValueError("factor must be a finite non-negative number.")

        clean = series.dropna()
        if clean.empty:
            return pd.Series(False, index=series.index, dtype=bool)
        if contains_complex_values(clean) or not pd.api.types.is_numeric_dtype(clean.dtype):
            raise ValueError("series must contain real numeric values.")
        if not np.isfinite(clean.to_numpy(dtype=float)).all():
            raise ValueError("series must contain finite numbers.")

        q1 = clean.quantile(0.25)
        q3 = clean.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - (factor * iqr)
        upper_bound = q3 + (factor * iqr)
        return (series < lower_bound) | (series > upper_bound)
