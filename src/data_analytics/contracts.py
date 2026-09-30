# =============================================================================
# 파일명: contracts.py
# 경로: src/data_analytics/contracts.py
# 목적: Pandera 기반 데이터 계약 스키마 검증을 정의함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Data Contracts and Schema Validation with Pandera."""

from __future__ import annotations

import logging

import pandas as pd

try:
    import pandera.pandas as pa
    from pandera.pandas import Check, Column, DataFrameSchema
except ImportError:
    import pandera as pa  # type: ignore[no-redef]
    from pandera import Check, Column, DataFrameSchema  # type: ignore[no-redef]

logger = logging.getLogger("data_analytics.contracts")

# 1. Transaction Data Schema Contract
TransactionSchema = DataFrameSchema(
    columns={
        "transaction_id": Column(pa.String, nullable=False),
        "user_id": Column(pa.String, nullable=False),
        "transaction_date": Column(pa.DateTime, coerce=True, nullable=False),
        "plan": Column(pa.String, Check.isin(["Starter", "Pro", "Enterprise", "Free"]), nullable=False),
        "amount": Column(pa.Float, Check.greater_than(0), nullable=False),
    },
    strict=False,  # Allow additional metadata columns
    coerce=True,
)

# 2. User Signups Schema Contract
UserSignupSchema = DataFrameSchema(
    columns={
        "user_id": Column(pa.String, nullable=False),
        "signup_date": Column(pa.DateTime, coerce=True, nullable=False),
        "channel": Column(pa.String, nullable=False),
        "initial_plan": Column(pa.String, Check.isin(["Free", "Starter", "Pro", "Enterprise"]), nullable=False),
    },
    strict=False,
    coerce=True,
)

# 3. Funnel Event Schema Contract
FunnelEventSchema = DataFrameSchema(
    columns={
        "user_id": Column(pa.String, nullable=False),
        "stage": Column(pa.String, nullable=False),
    },
    strict=False,
    coerce=True,
)

# Class-level model aliases
TransactionModel = TransactionSchema
UserSignupModel = UserSignupSchema
FunnelEventModel = FunnelEventSchema


class DataValidator:
    """Pandera 스키마 계약을 통해 트랜잭션, 사용자, 퍼널 데이터셋의 정합성을 검증함."""

    @classmethod
    def validate_transactions(cls, df: pd.DataFrame) -> tuple[bool, pd.DataFrame, list[str]]:
        """Validate transaction DataFrame against TransactionSchema."""
        errors: list[str] = []
        try:
            validated_df = TransactionSchema.validate(df, lazy=True)
            return True, validated_df, []
        except pa.errors.SchemaErrors as err:
            for failure in err.failure_cases.itertuples():
                errors.append(
                    f"Column '{failure.column}': check '{failure.check}' failed at index {failure.index} with value '{failure.failure_case}'"
                )
            return False, df, errors

    @classmethod
    def validate_users(cls, df: pd.DataFrame) -> tuple[bool, pd.DataFrame, list[str]]:
        """Validate user signups DataFrame against UserSignupSchema."""
        errors: list[str] = []
        try:
            validated_df = UserSignupSchema.validate(df, lazy=True)
            return True, validated_df, []
        except pa.errors.SchemaErrors as err:
            for failure in err.failure_cases.itertuples():
                errors.append(
                    f"Column '{failure.column}': check '{failure.check}' failed at index {failure.index} with value '{failure.failure_case}'"
                )
            return False, df, errors

    @classmethod
    def validate_funnel(cls, df: pd.DataFrame) -> tuple[bool, pd.DataFrame, list[str]]:
        """Validate funnel events DataFrame against FunnelEventSchema."""
        errors: list[str] = []
        try:
            validated_df = FunnelEventSchema.validate(df, lazy=True)
            return True, validated_df, []
        except pa.errors.SchemaErrors as err:
            for failure in err.failure_cases.itertuples():
                errors.append(
                    f"Column '{failure.column}': check '{failure.check}' failed at index {failure.index} with value '{failure.failure_case}'"
                )
            return False, df, errors


def validate_users_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience validation returning validated DataFrame."""
    return UserSignupSchema.validate(df)


def validate_transactions_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience validation returning validated DataFrame."""
    return TransactionSchema.validate(df)


def validate_funnel_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience validation returning validated DataFrame."""
    return FunnelEventSchema.validate(df)
