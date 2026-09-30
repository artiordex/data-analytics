# =============================================================================
# 파일명: tuner.py
# 경로: src/data_analytics/tuner.py
# 목적: Optuna TPE 기반 베이지안 하이퍼파라미터 최적화를 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Optuna 기반 베이지안 하이퍼파라미터 최적화 엔진

층화 교차 검증과 트리 구조 Parzen 추정기(TPE)를 이용해 LightGBM 및 XGBoost의 최적 하이퍼파라미터를 찾음
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal, cast

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

# DEBUG가 아니면 Optuna 상세 로그 숨김
optuna.logging.set_verbosity(optuna.logging.WARNING)

logger = logging.getLogger("data_analytics.tuner")


@dataclass
class TuningResult:
    """베이지안 하이퍼파라미터 최적화 결과, 최적 점수 및 최적 파라미터를 저장함"""
    algorithm: str
    target_metric: str
    best_score: float
    best_params: dict[str, Any]
    n_trials: int
    study: optuna.Study


class BayesianModelTuner:
    """Optuna TPE 샘플러를 활용하여 LightGBM 및 XGBoost 모형의 최적 하이퍼파라미터를 탐색함"""

    @classmethod
    def tune_churn_classifier(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        algorithm: Literal["lightgbm", "xgboost"] = "lightgbm",
        n_trials: int = 25,
        cv_folds: int = 3,
        random_state: int = 42,
    ) -> TuningResult:
        """베이지안 탐색으로 이탈 분류 ROC-AUC를 최적화함"""
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

        neg_count = (y == 0).sum()
        pos_count = (y == 1).sum()
        pos_scale = float(neg_count / pos_count) if pos_count > 0 else 1.0

        def objective(trial: optuna.Trial) -> float:
            if algorithm == "lightgbm":
                params = {
                    "objective": "binary",
                    "metric": "binary_logloss",
                    "boosting_type": "gbdt",
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                    "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                    "scale_pos_weight": pos_scale,
                    "random_state": random_state,
                    "verbose": -1,
                }
                model = lgb.LGBMClassifier(**params)
            else:
                params = {
                    "objective": "binary:logistic",
                    "eval_metric": "logloss",
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    "max_depth": trial.suggest_int("max_depth", 3, 9),
                    "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                    "scale_pos_weight": pos_scale,
                    "random_state": random_state,
                    "verbosity": 0,
                }
                model = xgb.XGBClassifier(**params)

            scores = cross_val_score(cast(BaseEstimator, model), X, y, cv=skf, scoring="roc_auc", n_jobs=1)
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
        study.optimize(objective, n_trials=n_trials)

        return TuningResult(
            algorithm=algorithm,
            target_metric="ROC-AUC",
            best_score=round(float(study.best_value), 4),
            best_params=study.best_params,
            n_trials=n_trials,
            study=study,
        )

    @classmethod
    def tune_clv_regressor(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        algorithm: Literal["lightgbm", "xgboost"] = "lightgbm",
        n_trials: int = 25,
        cv_folds: int = 3,
        random_state: int = 42,
    ) -> TuningResult:
        """베이지안 탐색으로 CLV 매출 회귀 RMSE를 최소화함"""
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

        def objective(trial: optuna.Trial) -> float:
            if algorithm == "lightgbm":
                params = {
                    "objective": "regression",
                    "metric": "rmse",
                    "boosting_type": "gbdt",
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                    "random_state": random_state,
                    "verbose": -1,
                }
                model = lgb.LGBMRegressor(**params)
            else:
                params = {
                    "objective": "reg:squarederror",
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    "max_depth": trial.suggest_int("max_depth", 3, 9),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                    "random_state": random_state,
                    "verbosity": 0,
                }
                model = xgb.XGBRegressor(**params)

            # scikit-learn은 neg_root_mean_squared_error를 최대화함
            scores = cross_val_score(cast(BaseEstimator, model), X, y, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
        study.optimize(objective, n_trials=n_trials)

        best_rmse = round(-float(study.best_value), 2)

        return TuningResult(
            algorithm=algorithm,
            target_metric="RMSE (Minimization)",
            best_score=best_rmse,
            best_params=study.best_params,
            n_trials=n_trials,
            study=study,
        )
