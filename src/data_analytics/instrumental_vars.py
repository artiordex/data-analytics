# =============================================================================
# 파일명: instrumental_vars.py
# 경로: src/data_analytics/instrumental_vars.py
# 목적: 2단계 최소제곱법(2SLS) 도구변수 회귀분석으로 내생성을 해결함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Instrumental Variables (IV) & Two-Stage Least Squares (2SLS) Engine.

Solves endogeneity, omitted variable bias, and reverse causality in econometric modeling
(e.g., estimating true price elasticity of demand or promotional sensitivity).
Implements First-Stage F-tests, Stock-Yogo weak instrument diagnostics, proper 2SLS standard errors,
and Durbin-Wu-Hausman endogeneity specification tests.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

logger = logging.getLogger("data_analytics.instrumental_vars")


@dataclass
class FirstStageDiagnostics:
    """도구변수 1단계 회귀의 F-통계량 및 도구변수 유효성 진단 결과를 저장함."""
    instrument_names: list[str]
    f_statistic: float
    f_p_value: float
    is_weak_instrument: bool  # Rule of thumb: F < 10 indicates weak instrument
    partial_r_squared: float


@dataclass
class TwoStageLeastSquaresResult:
    """2SLS 회귀 추정 계수, 표준오차 및 내생성(Hausman) 검정 결과를 저장함."""
    endogenous_var: str
    outcome_var: str
    ols_estimate: float
    ols_p_value: float
    iv_2sls_estimate: float
    iv_2sls_std_error: float
    iv_2sls_p_value: float
    ci_95: tuple[float, float]
    hausman_statistic: float
    hausman_p_value: float
    endogeneity_detected: bool  # Hausman rejects H0 (OLS is inconsistent)
    first_stage: FirstStageDiagnostics
    summary_text: str


class InstrumentalVariablesEngine:
    """외생적 도구변수를 활용하여 내생성 문제를 해결하고 가격 탄력성 등 인과 효과를 추정함."""

    @classmethod
    def fit_2sls(
        cls,
        df: pd.DataFrame,
        outcome_col: str,
        endogenous_col: str,
        instrument_cols: list[str],
        covariate_cols: list[str] | None = None,
    ) -> TwoStageLeastSquaresResult:
        """Executes full 2SLS regression with proper residual adjustment and diagnostics."""
        clean_df = df.dropna().copy()
        n = len(clean_df)
        if n < 30:
            raise ValueError("Insufficient sample size for 2SLS (minimum 30 rows).")

        covariates = covariate_cols or []
        y = clean_df[outcome_col].values.astype(float)
        d = clean_df[endogenous_col].values.astype(float)

        # -------------------------------------------------------------
        # 1. Baseline Naive OLS: Y = alpha + beta_ols * D + gamma * X
        # -------------------------------------------------------------
        ols_X_cols = [endogenous_col] + covariates
        ols_X = sm.add_constant(clean_df[ols_X_cols])
        ols_model = sm.OLS(y, ols_X).fit()
        ols_coef = float(ols_model.params[endogenous_col])
        ols_p = float(ols_model.pvalues[endogenous_col])

        # -------------------------------------------------------------
        # 2. First Stage: D = pi_0 + pi_1 * Z + pi_2 * X + v
        # -------------------------------------------------------------
        fs_X_cols = instrument_cols + covariates
        fs_X = sm.add_constant(clean_df[fs_X_cols])
        fs_model = sm.OLS(d, fs_X).fit()
        d_hat = fs_model.fittedvalues.values
        fs_residuals = fs_model.resid.values

        # First stage F-statistic on instruments
        hypotheses = [f"{col} = 0" for col in instrument_cols]
        f_test = fs_model.f_test(", ".join(hypotheses))
        fs_f_stat = float(f_test.fvalue)
        fs_f_p = float(f_test.pvalue)
        is_weak = fs_f_stat < 10.0  # Stock & Yogo (2005) threshold
        partial_r2 = float(fs_model.rsquared)

        first_stage_diag = FirstStageDiagnostics(
            instrument_names=instrument_cols,
            f_statistic=round(fs_f_stat, 2),
            f_p_value=round(fs_f_p, 5),
            is_weak_instrument=is_weak,
            partial_r_squared=round(partial_r2, 4),
        )

        # -------------------------------------------------------------
        # 3. Second Stage: Y = alpha + beta_2sls * D_hat + gamma * X
        # -------------------------------------------------------------
        ss_X = pd.DataFrame({"const": 1.0, endogenous_col: d_hat})
        for c in covariates:
            ss_X[c] = clean_df[c].values

        ss_model = sm.OLS(y, ss_X).fit()
        beta_2sls = float(ss_model.params[endogenous_col])

        # CRITICAL: Second stage variance must use actual D, NOT D_hat!
        # e = Y - (alpha + beta_2sls * D + gamma * X)
        actual_X = sm.add_constant(clean_df[[endogenous_col] + covariates])
        true_residuals = y - (actual_X.values @ ss_model.params.values)
        k = ss_X.shape[1]
        sigma2 = float(np.sum(true_residuals**2) / (n - k))

        # Covariance matrix: sigma2 * (X_hat' X_hat)^(-1)
        X_hat = ss_X.values
        inv_X_hat = np.linalg.pinv(X_hat.T @ X_hat)
        correct_cov = sigma2 * inv_X_hat
        se_2sls = float(np.sqrt(correct_cov[1, 1]))

        # t-statistic and p-value
        t_stat = beta_2sls / max(se_2sls, 1e-9)
        p_val_2sls = float(2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df=n - k)))

        crit_t = float(stats.t.ppf(0.975, df=n - k))
        ci_lower = beta_2sls - crit_t * se_2sls
        ci_upper = beta_2sls + crit_t * se_2sls

        # -------------------------------------------------------------
        # 4. Durbin-Wu-Hausman Endogeneity Test:
        # Include first-stage residual v_hat into second stage OLS.
        # If coef on v_hat != 0, D is endogenous and OLS is inconsistent.
        # -------------------------------------------------------------
        hausman_X = clean_df[[endogenous_col] + covariates].copy()
        hausman_X["v_hat"] = fs_residuals
        hausman_X = sm.add_constant(hausman_X)
        hausman_model = sm.OLS(y, hausman_X).fit()
        hausman_stat = float(hausman_model.tvalues["v_hat"] ** 2)
        hausman_p = float(hausman_model.pvalues["v_hat"])
        endog_detected = hausman_p < 0.05

        if endog_detected:
            summary = (
                f"내생성(Endogeneity) 감지됨 (Hausman p={hausman_p:.4f} < 0.05). "
                f"단순 OLS 추정치({ols_coef:+.3f})는 편향되어 있으며, "
                f"2SLS 인과 추정치({beta_2sls:+.3f}, p={p_val_2sls:.4f})를 채택해야 합니다."
            )
        else:
            summary = (
                f"내생성이 통계적으로 유의하지 않음 (Hausman p={hausman_p:.4f} >= 0.05). "
                f"OLS({ols_coef:+.3f})와 2SLS({beta_2sls:+.3f})가 유사하며 OLS 사용이 가능합니다."
            )

        return TwoStageLeastSquaresResult(
            endogenous_var=endogenous_col,
            outcome_var=outcome_col,
            ols_estimate=round(ols_coef, 4),
            ols_p_value=round(ols_p, 5),
            iv_2sls_estimate=round(beta_2sls, 4),
            iv_2sls_std_error=round(se_2sls, 4),
            iv_2sls_p_value=round(p_val_2sls, 5),
            ci_95=(round(ci_lower, 4), round(ci_upper, 4)),
            hausman_statistic=round(hausman_stat, 2),
            hausman_p_value=round(hausman_p, 5),
            endogeneity_detected=endog_detected,
            first_stage=first_stage_diag,
            summary_text=summary,
        )

    @classmethod
    def generate_endogenous_pricing_data(
        cls,
        n_samples: int = 1500,
        true_price_elasticity: float = -1.8,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Generates realistic pricing & demand data with strong omitted variable endogeneity."""
        np.random.seed(random_state)

        # Unobserved demand shock / customer willingness-to-pay (omitted in regression)
        unobserved_demand = np.random.normal(0, 1.5, n_samples)

        # Exogenous covariate: competitor price & customer segment
        competitor_price = np.random.normal(50.0, 5.0, n_samples)
        business_size = np.random.uniform(1.0, 10.0, n_samples)

        # Instrument Z: Wholesale supplier cost shock (exogenous to demand, highly correlated with price)
        supplier_cost_shock = np.random.normal(30.0, 6.0, n_samples)

        # Endogenous Price P: set based on cost + unobserved demand shock (endogenous!)
        price = (
            10.0
            + 0.8 * supplier_cost_shock
            + 0.4 * competitor_price
            + 0.9 * unobserved_demand
            + np.random.normal(0, 0.8, n_samples)
        )

        # Sales quantity Q: true price elasticity = -1.8, but unobserved demand pushes quantity UP!
        # Naive OLS will underestimate price sensitivity (elasticity closer to 0 or positive)
        log_q = (
            8.0
            + true_price_elasticity * (price / 50.0)
            + 0.5 * (competitor_price / 50.0)
            + 0.2 * business_size
            + 0.7 * unobserved_demand
            + np.random.normal(0, 0.5, n_samples)
        )
        quantity = np.exp(log_q).round(1)

        return pd.DataFrame(
            {
                "quantity": quantity,
                "price": np.round(price, 2),
                "supplier_cost_shock": np.round(supplier_cost_shock, 2),
                "competitor_price": np.round(competitor_price, 2),
                "business_size": np.round(business_size, 2),
            }
        )
