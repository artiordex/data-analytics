# =============================================================================
# 파일명: semantic_layer.py
# 경로: src/data_analytics/semantic_layer.py
# 목적: DuckDB 기반 인메모리 시맨틱 메트릭스 레이어를 제공함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""DuckDB 메모리 내 의미 지표 계층 및 파티션 데이터 레이크 엔진

데이터 이동 없이 Parquet 데이터를 DuckDB SQL로 벡터화 처리해 MRR 분해, 코호트 리텐션, 단위 경제성 지표를 중앙에서 계산함
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from data_analytics.config import PROCESSED_DATA_DIR, SAMPLES_DATA_DIR
from data_analytics.loader import DataLoader

logger = logging.getLogger("data_analytics.semantic")
_CAC_ESTIMATION_PERIOD_MONTHS = 15.0


class SemanticInputError(ValueError):
    """의미 지표 계산에 필요한 거래나 기간이 없음을 나타내는 오류임"""


def _resolve_transaction_input(
    parquet_path: str | Path | None,
    *,
    transactions: pd.DataFrame | None,
    generate_if_missing: bool = False,
) -> Path | pd.DataFrame:
    """거래 프레임과 Parquet 경로 중 하나를 선택함"""
    if transactions is not None:
        if parquet_path is not None:
            raise ValueError("Provide a transaction DataFrame or a Parquet path.")
        if not isinstance(transactions, pd.DataFrame):
            raise TypeError("transactions must be a pandas.DataFrame.")
        return transactions

    if parquet_path is not None and not isinstance(parquet_path, (str, Path)):
        raise TypeError("parquet_path must be a string, pathlib.Path, or None.")
    use_default_sample = not parquet_path
    path = Path(parquet_path) if not use_default_sample else SAMPLES_DATA_DIR / "transactions.parquet"
    if generate_if_missing and use_default_sample and not path.exists():
        from data_analytics.generator import generate_datasets

        generate_datasets()
    return path


def _query_transaction_metrics(
    query: str,
    parquet_path: str | Path | None,
    *,
    transactions: pd.DataFrame | None,
    generate_if_missing: bool,
) -> pd.DataFrame:
    """집계 SQL에 거래 프레임 또는 Parquet 파일을 연결함"""
    source = _resolve_transaction_input(
        parquet_path, transactions=transactions, generate_if_missing=generate_if_missing
    )
    if isinstance(source, Path):
        return duckdb.query(query.format(transaction_source="read_parquet(?)"), params=[str(source)]).df()
    return DataLoader.query_duckdb(
        query.format(transaction_source="transactions"), tables={"transactions": source}
    )


@dataclass
class UnitEconomicsResult:
    """시맨틱 레이어에서 집계한 유닛 이코노믹스 지표를 저장함

    `realized_ltv`는 거래 금액 합계를 고유 고객 수로 나눈 뒤 원 단위로 반올림한 값임
    월 지출이 0원이면 기존 수치 API의 LTV/CAC 및 payback은 0으로 유지하고 표에서는 산출 불가로 표시함
    직접 생성한 기존 객체에서는 생략할 수 있으며 이 경우 `None`임
    """
    total_revenue: float
    total_customers: int
    arpu: float
    estimated_cac: float
    ltv_to_cac_ratio: float
    cac_payback_months: float
    metrics_table: pd.DataFrame
    realized_ltv: float | None = None


class SemanticMetricsEngine:
    """DuckDB 인메모리 엔진을 활용하여 파티셔닝된 데이터 레이크에 일관된 비즈니스 로직을 적용함"""

    @classmethod
    def query_mrr_decomposition(
        cls,
        parquet_path: str | Path | None = None,
        *,
        generate_if_missing: bool = True,
        transactions: pd.DataFrame | None = None,
        require_periods: bool = False,
    ) -> pd.DataFrame:
        """DuckDB 윈도우 SQL로 월 반복 매출을 신규·확장·이탈 MRR로 분해함

        `transactions`로 거래 프레임을 전달할 수 있으며 Parquet 경로와 함께 지정하면 오류를 발생시킴
        `transactions`는 pandas 데이터프레임이어야 하며 다른 자료형이면 `TypeError`를 발생시킴
        프레임 대신 경로를 사용할 때 `parquet_path`는 문자열·`Path`·`None`을 받으며 `None` 또는 빈 문자열은 기본 샘플 Parquet 경로를 선택하고 다른 자료형은 `TypeError`를 발생시킴
        거래 입력에는 `transaction_date`, `user_id`, `amount` 열이 필요하며 필수 열 누락이나 날짜 변환 실패는 `SemanticInputError`를 발생시킴
        기본 샘플 경로가 선택되고 `generate_if_missing`이 참이면 파일 부재 시 샘플을 생성함 명시된 Parquet 경로가 없으면 샘플 생성 없이 DuckDB 읽기 오류를 전달함 생성기 오류는 DuckDB 질의 전에 그대로 전달되며 순차 생성한 일부 샘플 파일이 남을 수 있음
        Parquet 파일을 읽을 수 없는 오류는 DuckDB에서 호출자에게 전달함
        `require_periods`가 참이면 월이 있는 행만 반환하며 집계 월이 없으면 `SemanticInputError`를 발생시킴
        """
        query = """
        WITH monthly_user_billing AS (
            SELECT
                strftime(transaction_date::DATE, '%Y-%m') AS period,
                user_id,
                SUM(amount) AS user_mrr
            FROM {transaction_source}
            GROUP BY 1, 2
        ),
        user_lagged AS (
            SELECT
                period,
                user_id,
                user_mrr,
                LAG(user_mrr) OVER (PARTITION BY user_id ORDER BY period) AS prev_mrr,
                LAG(period) OVER (PARTITION BY user_id ORDER BY period) AS prev_period
            FROM monthly_user_billing
        ),
        classified AS (
            SELECT
                period,
                user_id,
                user_mrr,
                prev_mrr,
                CASE
                    WHEN prev_mrr IS NULL THEN 'NEW'
                    WHEN user_mrr > prev_mrr THEN 'EXPANSION'
                    WHEN user_mrr < prev_mrr THEN 'CONTRACTION'
                    ELSE 'RETAINED'
                END AS movement_type,
                CASE
                    WHEN prev_mrr IS NULL THEN user_mrr
                    WHEN user_mrr > prev_mrr THEN (user_mrr - prev_mrr)
                    ELSE 0
                END AS expansion_amount
            FROM user_lagged
        )
        SELECT
            period,
            COUNT(DISTINCT user_id) AS total_paying_users,
            ROUND(SUM(user_mrr), 0) AS total_mrr,
            ROUND(SUM(CASE WHEN movement_type = 'NEW' THEN user_mrr ELSE 0 END), 0) AS new_mrr,
            ROUND(SUM(CASE WHEN movement_type = 'EXPANSION' THEN expansion_amount ELSE 0 END), 0) AS expansion_mrr,
            ROUND(AVG(user_mrr), 0) AS arpu
        FROM classified
        GROUP BY period
        ORDER BY period ASC;
        """
        try:
            result = _query_transaction_metrics(
                query, parquet_path, transactions=transactions, generate_if_missing=generate_if_missing
            )
        except (duckdb.BinderException, duckdb.ConversionException) as exc:
            raise SemanticInputError(
                "MRR decomposition requires transaction_date, user_id, and aggregatable amount columns."
            ) from exc
        if require_periods:
            result = result.dropna(subset=["period"])
            if result.empty:
                raise SemanticInputError("No monthly MRR periods are available in the transactions.")
        return result

    @classmethod
    def calculate_unit_economics(
        cls,
        tx_parquet: str | Path | None = None,
        marketing_spend_monthly_est: float = 15000000.0,  # 월 1,500만 원
        *,
        generate_if_missing: bool = True,
        transactions: pd.DataFrame | None = None,
    ) -> UnitEconomicsResult:
        """DuckDB OLAP으로 SaaS 단위 경제성(CAC, LTV/CAC, 투자 회수 기간)을 계산함

        `transactions`로 거래 프레임을 전달할 수 있으며 Parquet 경로와 함께 지정하면 오류를 발생시킴
        `transactions`는 `user_id`와 수치형 `amount` 열을 가진 pandas 데이터프레임이어야 함 다른 자료형이면 `TypeError`, 필수 열 또는 집계 가능한 금액이 없으면 `SemanticInputError`를 발생시킴
        프레임 대신 경로를 사용할 때 `tx_parquet`는 문자열·`Path`·`None`을 받으며 `None` 또는 빈 문자열은 기본 샘플 Parquet 경로를 선택하고 다른 자료형은 `TypeError`를 발생시킴
        기본 샘플 경로가 선택되고 `generate_if_missing`이 참이면 파일 부재 시 샘플을 생성함 명시된 Parquet 경로가 없으면 샘플 생성 없이 DuckDB 읽기 오류를 전달함 생성기 오류는 DuckDB 질의 전에 그대로 전달되며 순차 생성한 일부 샘플 파일이 남을 수 있음
        거래·고객 식별자·금액을 집계할 수 없으면 `SemanticInputError`를 발생시킴
        `marketing_spend_monthly_est`는 불리언·문자열이 아닌 유한한 0 이상의 숫자여야 하며 잘못된 값은 `ValueError`를 발생시킴
        지출액으로 유한한 CAC나 하위 지표를 표현할 수 없는 경우에도 `ValueError`를 발생시킴
        CAC는 월 추정 지출액에 고정 15개월을 곱해 고유 고객 수로 나눔
        결과의 `realized_ltv`, LTV/CAC 및 CAC 회수 기간은 거래 금액 합계와 고유 고객 수에서 같은 반올림된 LTV를 사용함
        반환된 `estimated_cac`는 소수 둘째 자리로 반올림하지만 LTV/CAC와 회수 기간은 반올림 전 추정 CAC를 사용함
        `metrics_table`의 CAC 표시값은 원 단위로 반올림함
        """
        if (
            isinstance(marketing_spend_monthly_est, (bool, np.bool_))
            or not isinstance(marketing_spend_monthly_est, (int, float, np.integer, np.floating))
            or isinstance(marketing_spend_monthly_est, np.timedelta64)
        ):
            raise ValueError("marketing_spend_monthly_est must be a finite non-negative real number.")
        try:
            marketing_spend = float(marketing_spend_monthly_est)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("marketing_spend_monthly_est must be a finite non-negative real number.") from exc
        if not np.isfinite(marketing_spend) or marketing_spend < 0.0:
            raise ValueError("marketing_spend_monthly_est must be a finite non-negative real number.")

        query = """
        SELECT
            COUNT(DISTINCT user_id) AS total_customers,
            ROUND(SUM(amount), 0) AS total_revenue,
            ROUND(AVG(amount), 0) AS avg_transaction_val,
            COUNT(*) AS total_transactions,
            ROUND(SUM(amount) / COUNT(DISTINCT user_id), 0) AS realized_ltv
        FROM {transaction_source};
        """
        try:
            summary = _query_transaction_metrics(
                query, tx_parquet, transactions=transactions, generate_if_missing=generate_if_missing
            ).iloc[0]
        except duckdb.BinderException as exc:
            raise SemanticInputError(
                "Unit economics requires transaction data with a customer ID column and an aggregatable amount column."
            ) from exc

        if summary["total_transactions"] == 0:
            raise SemanticInputError("Unit economics requires at least one transaction.")
        total_cust = int(summary["total_customers"])
        if total_cust == 0 or pd.isna(summary["total_revenue"]):
            raise SemanticInputError("Unit economics requires at least one customer ID and one transaction amount.")
        total_rev = float(summary["total_revenue"])
        realized_ltv = float(summary["realized_ltv"])

        estimated_cac = (marketing_spend * _CAC_ESTIMATION_PERIOD_MONTHS) / max(total_cust, 1)
        if not np.isfinite(estimated_cac):
            raise ValueError("marketing_spend_monthly_est is too large to calculate a finite CAC.")
        ltv_cac = realized_ltv / estimated_cac if estimated_cac > 0 else 0.0

        # 회수 기간: CAC / (ARPU * 매출총이익률 85%)
        monthly_arpu = realized_ltv / 12.0
        gross_margin = 0.85
        payback_months = estimated_cac / (monthly_arpu * gross_margin) if monthly_arpu > 0 else 0.0
        if not np.isfinite(ltv_cac) or not np.isfinite(payback_months):
            raise ValueError("marketing_spend_monthly_est produces non-finite unit economics.")

        ltv_cac_display = (
            f"{ltv_cac:.2f}x (벤치마크: > 3.0x)" if estimated_cac > 0 else "산출 불가 (CAC 0원)"
        )
        payback_display = (
            f"{payback_months:.1f}개월 (벤치마크: < 12개월)" if estimated_cac > 0 else "산출 불가 (CAC 0원)"
        )
        econ_records = [
            {"Metric": "총 누적 결제액 (Total Revenue)", "Value": f"{total_rev:,.0f}원"},
            {"Metric": "총 유료 결제 고객수", "Value": f"{total_cust:,}명"},
            {"Metric": "실현 고객 생애 가치 (Realized LTV)", "Value": f"{realized_ltv:,.0f}원"},
            {"Metric": "추정 고객 획득 비용 (CAC, 원 단위 표시 반올림)", "Value": f"{estimated_cac:,.0f}원"},
            {"Metric": "LTV / CAC 비율", "Value": ltv_cac_display},
            {"Metric": "CAC 회수 기간 (Payback Period)", "Value": payback_display},
        ]

        return UnitEconomicsResult(
            total_revenue=total_rev,
            total_customers=total_cust,
            arpu=round(monthly_arpu, 2),
            estimated_cac=round(estimated_cac, 2),
            ltv_to_cac_ratio=round(ltv_cac, 2),
            cac_payback_months=round(payback_months, 1),
            metrics_table=pd.DataFrame(econ_records),
            realized_ltv=realized_ltv,
        )

    @classmethod
    def partition_parquet_dataset(
        cls,
        source_parquet: str | Path | None = None,
        target_dir: str | os.PathLike[str] | None = None,
        *,
        transactions: pd.DataFrame | None = None,
    ) -> Path:
        """거래일의 연·월로 Hive Parquet 파티션을 저장하고 목적 디렉터리를 반환함

        `transactions`는 pandas 데이터프레임이어야 하며 다른 자료형은 `TypeError`, Parquet 경로와의 동시 지정은 `ValueError`를 발생시킴
        프레임 대신 경로를 사용할 때 `source_parquet`는 문자열·`Path`·`None`을 받으며 `None` 또는 빈 문자열은 기본 샘플 Parquet 경로를 선택하고 다른 자료형은 `TypeError`를 발생시킴
        `target_dir`는 문자열·경로형 객체·`None`을 받으며 다른 자료형은 출력 디렉터리 생성 전에 `TypeError`를 발생시킴 `None` 또는 빈 문자열은 기본 처리 디렉터리를 선택함
        DuckDB COPY의 `OVERWRITE_OR_IGNORE` 옵션을 사용하므로 기존 목적 디렉터리를 이어쓰기하지 않고 엔진 동작에 따라 덮어씀
        목적 디렉터리를 먼저 만들고 SQL에서 `transaction_date`를 날짜로 변환함 잘못된 비-null 날짜는 디렉터리 생성 뒤 변환 오류가 날 수 있고 null 날짜는 `year=__HIVE_DEFAULT_PARTITION__/month=__HIVE_DEFAULT_PARTITION__` Hive 파티션에 기록됨
        원본에 `year` 또는 `month` 열이 있으면 날짜에서 계산한 파티션 열을 먼저 두고 대소문자와 무관하게 같은 이름인 원본 열은 DuckDB 중복 이름 규칙의 접미사로 보존함
        DuckDB COPY 기본값에 따라 `year`와 `month`는 파일 내용이 아닌 Hive 디렉터리 경로에 저장됨 Hive partitioning을 사용해 읽으면 경로 값을 열로 복원할 수 있음
        올바른 열을 가진 빈 입력은 생성된 목적 디렉터리만 반환하고 파티션 행은 기록하지 않음
        입력·쓰기 실패 시 생성 디렉터리나 일부 파티션 파일을 정리하거나 롤백하지 않음
        상대 `target_dir`는 절대 경로로 바꾸지 않으며 반환값도 상대 경로를 유지함
        """
        if target_dir is not None and not isinstance(target_dir, (str, os.PathLike)):
            raise TypeError("target_dir must be a string, path-like object, or None.")
        source = _resolve_transaction_input(source_parquet, transactions=transactions)
        use_default_target = target_dir is None or (isinstance(target_dir, str) and not target_dir)
        dest = (PROCESSED_DATA_DIR / "partitioned_transactions") if use_default_target else Path(target_dir)
        dest.mkdir(parents=True, exist_ok=True)
        destination_sql = str(dest).replace("'", "''")

        query = f"""
        COPY (
            SELECT
                strftime(transaction_date::DATE, '%Y') AS year,
                strftime(transaction_date::DATE, '%m') AS month,
                *
            FROM transactions
        ) TO '{destination_sql}' (FORMAT PARQUET, PARTITION_BY (year, month), OVERWRITE_OR_IGNORE 1);
        """
        with duckdb.connect() as connection:
            if isinstance(source, Path):
                connection.from_parquet(str(source)).create_view("transactions")
            else:
                connection.register("transactions", source)
            connection.execute(query)
        return dest
