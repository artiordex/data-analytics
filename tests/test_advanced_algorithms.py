"""고급 데이터 과학, 통계 모델링, 머신러닝 모듈의 단위 테스트"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_analytics.accelerator import NumbaMonteCarloEngine
from data_analytics.advanced_stats import AdvancedStatisticalAnalyzer
from data_analytics.boosting_model import BoostingAnalyticsEngine
from data_analytics.contracts import DataValidator, validate_transactions_df, validate_users_df
from data_analytics.loader import DataLoader
from data_analytics.survival import CustomerSurvivalAnalyzer
from data_analytics.tuner import BayesianModelTuner


@pytest.fixture
def sample_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """사용자 가입 정보와 거래 내역을 제공하는 테스트 픽스처"""
    users = DataLoader.load_sample_users()
    tx = DataLoader.load_sample_transactions()
    return users, tx


def test_survival_analysis(sample_datasets: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    users, tx = sample_datasets

    surv_df = CustomerSurvivalAnalyzer.prepare_duration_data(users, tx, churn_inactivity_days=60)
    assert "duration" in surv_df.columns
    assert "event" in surv_df.columns
    assert surv_df["duration"].min() >= 1

    # Kaplan-Meier 생존 분석
    km_res = CustomerSurvivalAnalyzer.fit_kaplan_meier(surv_df)
    assert km_res.total_samples == len(surv_df)
    assert 30 in km_res.summary_milestones
    assert 90 in km_res.summary_milestones
    assert 0.0 <= km_res.summary_milestones[90]["survival_probability"] <= 1.0

    # 코호트 비교(로그순위 검정)
    comp_res = CustomerSurvivalAnalyzer.compare_cohorts(surv_df, cohort_col="channel")
    assert 0.0 <= comp_res.logrank_test_p_value <= 1.0
    assert len(comp_res.group_90d_retention) > 0

    # Cox 비례위험 모형
    cox_res = CustomerSurvivalAnalyzer.fit_cox_hazard(surv_df, covariate_cols=["channel", "total_spend"])
    assert 0.0 <= cox_res.concordance_index <= 1.0
    assert len(cox_res.hazard_ratios) > 0
    assert len(cox_res.insights) > 0


def test_boosting_models() -> None:
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(
        {
            "feature_1": np.random.normal(10, 2, n),
            "feature_2": np.random.exponential(5, n),
            "feature_3": np.random.uniform(0, 100, n),
        }
    )
    # 분류 대상 변수(불균형 데이터)
    y_clf = pd.Series((X["feature_1"] + X["feature_2"] > 18).astype(int))

    # LightGBM 분류기
    lgb_clf = BoostingAnalyticsEngine.train_churn_classifier(X, y_clf, algorithm="lightgbm")
    assert 0.0 <= lgb_clf.roc_auc <= 1.0
    assert 0.0 <= lgb_clf.pr_auc <= 1.0
    assert len(lgb_clf.feature_importances) == 3

    # XGBoost 분류기
    xgb_clf = BoostingAnalyticsEngine.train_churn_classifier(X, y_clf, algorithm="xgboost")
    assert 0.0 <= xgb_clf.roc_auc <= 1.0
    assert 0.0 <= xgb_clf.accuracy <= 1.0

    # 모형 비교표
    comp = BoostingAnalyticsEngine.compare_models(X, y_clf)
    assert len(comp) == 2
    assert "ROC-AUC" in comp.columns

    # LightGBM 고객 생애가치 회귀기
    y_reg = pd.Series(X["feature_1"] * 10000 + X["feature_2"] * 5000 + np.random.normal(0, 1000, n))
    lgb_reg = BoostingAnalyticsEngine.train_clv_regressor(X, y_reg, algorithm="lightgbm")
    assert lgb_reg.rmse > 0
    assert lgb_reg.r2 > 0.5


def test_bayesian_tuner() -> None:
    np.random.seed(42)
    n = 120
    X = pd.DataFrame(
        {
            "f1": np.random.normal(5, 1, n),
            "f2": np.random.normal(10, 2, n),
        }
    )
    y = pd.Series((X["f1"] + X["f2"] > 15).astype(int))

    tune_res = BayesianModelTuner.tune_churn_classifier(X, y, algorithm="lightgbm", n_trials=3, cv_folds=2)
    assert tune_res.n_trials == 3
    assert 0.0 <= tune_res.best_score <= 1.0
    assert "learning_rate" in tune_res.best_params
    assert "num_leaves" in tune_res.best_params


def test_advanced_statistical_testing() -> None:
    np.random.seed(42)
    # 베이지안 t 검정
    a = np.random.normal(100, 10, 80)
    b = np.random.normal(110, 10, 80)
    bf_res = AdvancedStatisticalAnalyzer.bayesian_ttest(a, b)
    assert bf_res.bf10 > 0
    assert bf_res.p_value < 0.05
    assert len(bf_res.evidence_interpretation) > 0

    # 이원 분산분석
    n = 120
    df_anova = pd.DataFrame(
        {
            "f_a": np.random.choice(["X", "Y"], n),
            "f_b": np.random.choice(["High", "Low"], n),
            "value": np.random.normal(50, 5, n),
        }
    )
    anova_res = AdvancedStatisticalAnalyzer.two_way_anova(df_anova, dv="value", factor_a="f_a", factor_b="f_b")
    assert len(anova_res.anova_table) >= 3
    assert len(anova_res.insights) >= 3

    # 부분 상관분석
    df_corr = pd.DataFrame(
        {
            "x": np.random.normal(10, 2, n),
            "z": np.random.normal(20, 5, n),
        }
    )
    df_corr["y"] = 2.0 * df_corr["x"] + 3.0 * df_corr["z"] + np.random.normal(0, 0.5, n)
    pcorr_res = AdvancedStatisticalAnalyzer.partial_correlation(df_corr, x="x", y="y", covariates="z")
    assert pcorr_res.partial_r > 0.8
    assert pcorr_res.p_value < 0.05
    assert "양(+)" in pcorr_res.interpretation


def test_numba_monte_carlo() -> None:
    # 매출 위험 모의실험
    risk_res = NumbaMonteCarloEngine.simulate_revenue_risk(
        current_mrr=10000000.0,
        monthly_churn_rate=0.03,
        monthly_growth_rate=0.05,
        horizon_months=12,
        n_simulations=10000,
    )
    assert risk_res.n_simulations == 10000
    assert risk_res.mean_projected_arr > 10000000.0
    assert risk_res.var_95 >= 0
    assert risk_res.cvar_95 >= risk_res.var_95
    assert risk_res.execution_time_ms < 2000.0  # Numba 실행 시간은 200ms 미만

    # 고객 생애가치 모의실험
    clv_res = NumbaMonteCarloEngine.simulate_clv_distribution(
        avg_monthly_arpu=50000.0,
        monthly_retention_rate=0.95,
        n_simulations=5000,
    )
    assert clv_res.mean_clv > 0
    assert clv_res.p90_clv >= clv_res.median_clv >= clv_res.p10_clv
    assert clv_res.execution_time_ms < 1000.0


def test_pandera_data_contracts(sample_datasets: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    users, tx = sample_datasets
    # 유효한 데이터는 통과해야 함
    v_users = validate_users_df(users)
    assert len(v_users) == len(users)

    v_tx = validate_transactions_df(tx)
    assert len(v_tx) == len(tx)

    # 잘못된 데이터는 검증에 실패해야 함
    corrupted_users = users.copy()
    corrupted_users.loc[0, "initial_plan"] = "InvalidPlanNonExistent"
    ok, _, errors = DataValidator.validate_users(corrupted_users)
    assert ok is False
    assert len(errors) > 0
