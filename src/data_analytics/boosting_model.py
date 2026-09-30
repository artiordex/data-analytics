# =============================================================================
# 파일명: boosting_model.py
# 경로: src/data_analytics/boosting_model.py
# 목적: LightGBM 및 XGBoost 기반 고객 이탈 및 CLV 예측 모델을 학습함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""High-Performance Gradient Boosting Engine for CLV & Churn Analytics.

Integrates LightGBM and XGBoost for Customer Lifetime Value (CLV) regression
and high-precision churn risk prediction with imbalanced class support.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

logger = logging.getLogger("data_analytics.boosting")


@dataclass
class CLVRegressionResult:
    """LightGBM 및 XGBoost 기반 고객 생애 가치(CLV) 회귀 평가 결과를 저장함."""
    algorithm: str
    rmse: float
    mae: float
    r2: float
    mape: float
    feature_importances: dict[str, float]
    predictions_sample: pd.DataFrame
    model: Any


@dataclass
class ChurnBoostingResult:
    """그래디언트 부스팅 기반 고객 이탈 분류 모델 학습 및 특성 중요도 결과를 저장함."""
    algorithm: str
    roc_auc: float
    pr_auc: float  # Average Precision (vital for imbalanced data)
    f1_score: float
    brier_score: float
    accuracy: float
    feature_importances: dict[str, float]
    predictions_sample: pd.DataFrame
    model: Any


class BoostingAnalyticsEngine:
    """LightGBM 및 XGBoost 알고리즘을 활용하여 이탈 예측 및 매출 회귀 분석을 수행함."""

    @classmethod
    def train_clv_regressor(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        algorithm: Literal["lightgbm", "xgboost"] = "lightgbm",
        params: dict[str, Any] | None = None,
        random_state: int = 42,
    ) -> CLVRegressionResult:
        """Trains a gradient-boosted regressor to predict forward customer lifetime spend."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

        feature_names = list(X.columns)

        if algorithm == "lightgbm":
            default_params: dict[str, Any] = {
                "objective": "regression",
                "metric": "rmse",
                "boosting_type": "gbdt",
                "n_estimators": 150,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": random_state,
                "verbose": -1,
            }
            if params:
                default_params.update(params)
            model = lgb.LGBMRegressor(**default_params)
            model.fit(X_train, y_train)
            importances = model.feature_importances_

        elif algorithm == "xgboost":
            default_params = {
                "objective": "reg:squarederror",
                "n_estimators": 150,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": random_state,
                "verbosity": 0,
            }
            if params:
                default_params.update(params)
            model = xgb.XGBRegressor(**default_params)
            model.fit(X_train, y_train)
            importances = model.feature_importances_
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        y_pred = model.predict(X_test)
        # Ensure predictions are non-negative for revenue
        y_pred = np.clip(y_pred, 0, None)

        # Calculate evaluation metrics
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        # Safe MAPE calculation ignoring 0 actuals
        nonzero_mask = y_test > 0
        if np.any(nonzero_mask):
            mape = float(mean_absolute_percentage_error(y_test[nonzero_mask], y_pred[nonzero_mask]))
        else:
            mape = 0.0

        # Feature importances normalized to percentage
        total_imp = np.sum(importances)
        norm_imp = (importances / total_imp * 100.0) if total_imp > 0 else importances
        importance_dict = {
            f: round(float(v), 2) for f, v in sorted(zip(feature_names, norm_imp), key=lambda x: x[1], reverse=True)
        }

        eval_df = pd.DataFrame(
            {
                "actual_spend": y_test.values,
                "predicted_spend": np.round(y_pred, 2),
                "residual": np.round(y_test.values - y_pred, 2),
            }
        ).reset_index(drop=True)

        return CLVRegressionResult(
            algorithm=algorithm,
            rmse=round(rmse, 2),
            mae=round(mae, 2),
            r2=round(r2, 4),
            mape=round(mape * 100.0, 2),
            feature_importances=importance_dict,
            predictions_sample=eval_df.head(20),
            model=model,
        )

    @classmethod
    def train_churn_classifier(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        algorithm: Literal["lightgbm", "xgboost"] = "lightgbm",
        params: dict[str, Any] | None = None,
        random_state: int = 42,
    ) -> ChurnBoostingResult:
        """Trains a gradient-boosted binary classifier for customer churn detection."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        feature_names = list(X.columns)

        # Scale positive weight to handle class imbalance (negative / positive ratio)
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        pos_scale = float(neg_count / pos_count) if pos_count > 0 else 1.0

        if algorithm == "lightgbm":
            default_params: dict[str, Any] = {
                "objective": "binary",
                "metric": "binary_logloss",
                "boosting_type": "gbdt",
                "n_estimators": 120,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "scale_pos_weight": pos_scale,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": random_state,
                "verbose": -1,
            }
            if params:
                default_params.update(params)
            model = lgb.LGBMClassifier(**default_params)
            model.fit(X_train, y_train)
            importances = model.feature_importances_

        elif algorithm == "xgboost":
            default_params = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "n_estimators": 120,
                "learning_rate": 0.05,
                "max_depth": 6,
                "scale_pos_weight": pos_scale,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": random_state,
                "verbosity": 0,
            }
            if params:
                default_params.update(params)
            model = xgb.XGBClassifier(**default_params)
            model.fit(X_train, y_train)
            importances = model.feature_importances_
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        # Classification metrics
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        brier = float(brier_score_loss(y_test, y_prob))
        acc = float(accuracy_score(y_test, y_pred))

        # Normalized feature importances
        total_imp = np.sum(importances)
        norm_imp = (importances / total_imp * 100.0) if total_imp > 0 else importances
        importance_dict = {
            f: round(float(v), 2) for f, v in sorted(zip(feature_names, norm_imp), key=lambda x: x[1], reverse=True)
        }

        eval_df = pd.DataFrame(
            {
                "actual_churn": y_test.values,
                "churn_probability": np.round(y_prob, 4),
                "predicted_churn": y_pred,
            }
        ).reset_index(drop=True)

        return ChurnBoostingResult(
            algorithm=algorithm,
            roc_auc=round(roc_auc, 4),
            pr_auc=round(pr_auc, 4),
            f1_score=round(f1, 4),
            brier_score=round(brier, 4),
            accuracy=round(acc, 4),
            feature_importances=importance_dict,
            predictions_sample=eval_df.head(20),
            model=model,
        )

    @classmethod
    def compare_models(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
    ) -> pd.DataFrame:
        """Benchmarks LightGBM, XGBoost, and baseline models side-by-side."""
        lgb_res = cls.train_churn_classifier(X, y, test_size=test_size, algorithm="lightgbm")
        xgb_res = cls.train_churn_classifier(X, y, test_size=test_size, algorithm="xgboost")

        comparison = [
            {
                "Model": "LightGBM",
                "ROC-AUC": lgb_res.roc_auc,
                "PR-AUC": lgb_res.pr_auc,
                "F1-Score": lgb_res.f1_score,
                "Brier Score": lgb_res.brier_score,
                "Accuracy": lgb_res.accuracy,
                "Top Feature": list(lgb_res.feature_importances.keys())[0] if lgb_res.feature_importances else "-",
            },
            {
                "Model": "XGBoost",
                "ROC-AUC": xgb_res.roc_auc,
                "PR-AUC": xgb_res.pr_auc,
                "F1-Score": xgb_res.f1_score,
                "Brier Score": xgb_res.brier_score,
                "Accuracy": xgb_res.accuracy,
                "Top Feature": list(xgb_res.feature_importances.keys())[0] if xgb_res.feature_importances else "-",
            },
        ]
        return pd.DataFrame(comparison)
