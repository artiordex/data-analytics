# =============================================================================
# 파일명: churn_model.py
# 경로: src/data_analytics/churn_model.py
# 목적: 고객 이탈 위험도 예측 모델링 및 리스크 요인을 분석함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Customer Churn Risk Predictive Modeling Engine."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("data_analytics.churn_model")


class ChurnModelEvaluation(NamedTuple):
    """이탈 예측 모델의 분류 평가지표(ROC-AUC, F1, 혼동행렬)를 저장함."""
    roc_auc: float
    precision: float
    recall: float
    f1: float
    feature_importances: dict[str, float]
    total_customers_evaluated: int
    high_risk_customers_count: int


class ChurnPredictor:
    """로지스틱 회귀 및 랜덤 포레스트 기반으로 고객 이탈 확률을 예측함."""

    @classmethod
    def prepare_features(
        cls,
        tx_df: pd.DataFrame,
        users_df: pd.DataFrame | None = None,
        date_col: str = "transaction_date",
        user_col: str = "user_id",
        amount_col: str = "amount",
        inactivity_days_threshold: int = 45,
    ) -> pd.DataFrame:
        """Engineer user-level behavioral features from transaction history."""
        df = tx_df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        reference_dt = df[date_col].max() + timedelta(days=1)

        # 1. User aggregations
        grouped = (
            df.groupby(user_col)
            .agg(
                total_spend=(amount_col, "sum"),
                transaction_count=(amount_col, "count"),
                avg_ticket_size=(amount_col, "mean"),
                last_payment_date=(date_col, "max"),
                first_payment_date=(date_col, "min"),
            )
            .reset_index()
        )

        grouped["days_since_last_payment"] = (reference_dt - grouped["last_payment_date"]).dt.days
        grouped["tenure_days"] = (reference_dt - grouped["first_payment_date"]).dt.days
        grouped["payment_frequency_ratio"] = (grouped["transaction_count"] / (grouped["tenure_days"] + 1)).round(4)

        # Churn Label: Inactive for >= threshold days
        grouped["is_churned"] = (grouped["days_since_last_payment"] >= inactivity_days_threshold).astype(int)

        # Merge with user signups metadata if provided
        if users_df is not None:
            u_clean = users_df[[user_col, "channel", "initial_plan"]].copy()
            grouped = pd.merge(grouped, u_clean, on=user_col, how="left")

        return grouped

    @classmethod
    def train_and_predict(
        cls,
        feature_df: pd.DataFrame,
        model_type: str = "random_forest",
        user_col: str = "user_id",
    ) -> tuple[pd.DataFrame, ChurnModelEvaluation]:
        """Train classifier and assign churn probability scores to all customers."""
        df = feature_df.copy()

        feature_cols = [
            "total_spend",
            "transaction_count",
            "avg_ticket_size",
            "tenure_days",
            "payment_frequency_ratio",
        ]

        # One-hot encode categorical features if present
        if "channel" in df.columns:
            df = pd.get_dummies(df, columns=["channel"], drop_first=True)
        if "initial_plan" in df.columns:
            df = pd.get_dummies(df, columns=["initial_plan"], drop_first=True)

        feature_cols = [
            c for c in df.columns if c in feature_cols or c.startswith("channel_") or c.startswith("initial_plan_")
        ]

        X = df[feature_cols].fillna(0)
        y = df["is_churned"]

        # Ensure we have both classes
        if len(y.unique()) < 2:
            raise ValueError("Target variable requires both churned (1) and active (0) instances.")

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        if model_type == "logistic_regression":
            model = LogisticRegression(class_weight="balanced", random_state=42)
            model.fit(X_train_scaled, y_train)
            importances = dict(zip(feature_cols, np.round(model.coef_[0], 4)))
        else:
            model = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced", random_state=42)
            model.fit(X_train, y_train)
            importances = dict(zip(feature_cols, np.round(model.feature_importances_, 4)))

        # Evaluate on test set
        X_test_eval = X_test_scaled if model_type == "logistic_regression" else X_test
        y_pred = model.predict(X_test_eval)
        y_prob_test = model.predict_proba(X_test_eval)[:, 1]

        auc = float(roc_auc_score(y_test, y_prob_test))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))

        # Predict probabilities across full dataset
        X_full = scaler.transform(X) if model_type == "logistic_regression" else X
        df["churn_probability"] = np.round(model.predict_proba(X_full)[:, 1], 4)

        # Risk tier assignment
        def assign_risk(prob: float) -> str:
            if prob >= 0.75:
                return "CRITICAL"
            elif prob >= 0.50:
                return "HIGH"
            elif prob >= 0.30:
                return "MEDIUM"
            return "LOW"

        df["risk_tier"] = df["churn_probability"].apply(assign_risk)

        high_risk_count = int((df["churn_probability"] >= 0.50).sum())

        eval_summary = ChurnModelEvaluation(
            roc_auc=round(auc, 4),
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            feature_importances=dict(sorted(importances.items(), key=lambda item: abs(item[1]), reverse=True)),
            total_customers_evaluated=len(df),
            high_risk_customers_count=high_risk_count,
        )

        # Result dataframe with relevant columns
        cols_to_keep = [
            user_col,
            "total_spend",
            "transaction_count",
            "tenure_days",
            "days_since_last_payment",
            "churn_probability",
            "risk_tier",
            "is_churned",
        ]
        result_df = df[cols_to_keep].sort_values("churn_probability", ascending=False).reset_index(drop=True)

        return result_df, eval_summary
