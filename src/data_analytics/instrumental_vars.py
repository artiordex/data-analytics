# =============================================================================
# 파일명: instrumental_vars.py
# 경로: src/data_analytics/instrumental_vars.py
# 목적: 2단계 최소제곱법(2SLS) 도구변수 회귀분석으로 내생성을 해결함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""도구변수(IV) 및 2단계 최소제곱법(2SLS) 엔진

계량 모형에서 내생성, 누락 변수 편향, 역인과성을 해결함(예: 실제 가격 탄력성이나 판촉 효과 추정)
1단계 F 검정과 약한 도구변수 경험칙, 2SLS 표준오차 보정, Durbin-Wu-Hausman 내생성 검정을 구현함
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

logger = logging.getLogger("data_analytics.instrumental_vars")

WEAK_INSTRUMENT_F_THRESHOLD = 10.0


@dataclass
class FirstStageDiagnostics:
    """도구변수 1단계 회귀의 F 검정과 약한 도구변수 진단 결과를 저장함

    `is_weak_instrument`는 반올림 전 F 통계량이 `WEAK_INSTRUMENT_F_THRESHOLD` 미만이면 참임
    `partial_r_squared`는 절편·공변량으로 설명되지 않은 변동 중 도구변수가 추가로 설명한 비율임
    기준 잔차제곱합이 0이거나 잔차제곱합을 유한하게 계산할 수 없으면 `NaN`임
    """
    instrument_names: list[str]
    f_statistic: float
    f_p_value: float
    is_weak_instrument: bool
    partial_r_squared: float


@dataclass
class TwoStageLeastSquaresResult:
    """2SLS 회귀 추정 계수, 표준오차 및 내생성(Hausman) 검정 결과를 저장함"""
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
    endogeneity_detected: bool  # Hausman 검정이 귀무가설을 기각함(OLS 불일치)
    first_stage: FirstStageDiagnostics
    summary_text: str


class InstrumentalVariablesEngine:
    """외생적 도구변수를 활용하여 내생성 문제를 해결하고 가격 탄력성 등 인과 효과를 추정함"""

    @classmethod
    def fit_2sls(
        cls,
        df: pd.DataFrame,
        outcome_col: str,
        endogenous_col: str,
        instrument_cols: list[str],
        covariate_cols: list[str] | None = None,
    ) -> TwoStageLeastSquaresResult:
        """잔차 보정과 진단을 포함한 전체 2SLS 회귀를 실행함

        결측 제거 후 30행 이상과 양의 2단계 잔차 자유도가 필요함 위반 시 `ValueError`를 발생시킴
        """
        clean_df = df.dropna().copy()
        n = len(clean_df)
        if n < 30:
            raise ValueError("Insufficient sample size for 2SLS (minimum 30 rows).")

        covariates = covariate_cols or []
        # 2단계 프레임에서 같은 이름에 다시 대입하면 기존 열을 덮어씀
        second_stage_column_count = len({"const", endogenous_col, *covariates})
        residual_degrees_of_freedom = n - second_stage_column_count
        if residual_degrees_of_freedom <= 0:
            raise ValueError(
                "2SLS requires positive residual degrees of freedom "
                f"(complete rows: {n}, second-stage columns: {second_stage_column_count})."
            )
        y = clean_df[outcome_col].values.astype(float)
        d = clean_df[endogenous_col].values.astype(float)

        # -------------------------------------------------------------
        # 기준 단순 OLS: Y = alpha + beta_ols * D + gamma * X
        # -------------------------------------------------------------
        ols_X_cols = [endogenous_col] + covariates
        ols_X = sm.add_constant(clean_df[ols_X_cols])
        ols_model = sm.OLS(y, ols_X).fit()
        ols_coef = float(ols_model.params[endogenous_col])
        ols_p = float(ols_model.pvalues[endogenous_col])

        # -------------------------------------------------------------
        # 1단계 모형: D = pi_0 + pi_1 * Z + pi_2 * X + v
        # -------------------------------------------------------------
        fs_X_cols = instrument_cols + covariates
        fs_X = sm.add_constant(clean_df[fs_X_cols])
        fs_model = sm.OLS(d, fs_X).fit()
        d_hat = fs_model.fittedvalues.values
        fs_residuals = fs_model.resid.values

        # 도구변수의 1단계 F 통계량
        hypotheses = [f"{col} = 0" for col in instrument_cols]
        f_test = fs_model.f_test(", ".join(hypotheses))
        fs_f_stat = float(f_test.fvalue)
        fs_f_p = float(f_test.pvalue)
        is_weak = fs_f_stat < WEAK_INSTRUMENT_F_THRESHOLD

        if covariates:
            restricted_X = sm.add_constant(clean_df[covariates])
            restricted_ssr = float(sm.OLS(d, restricted_X).fit().ssr)
        else:
            restricted_ssr = float(fs_model.centered_tss)
        unrestricted_ssr = float(fs_model.ssr)
        if restricted_ssr > 0.0 and np.isfinite((restricted_ssr, unrestricted_ssr)).all():
            partial_r2 = max(restricted_ssr - unrestricted_ssr, 0.0) / restricted_ssr
        else:
            partial_r2 = float("nan")

        first_stage_diag = FirstStageDiagnostics(
            instrument_names=instrument_cols,
            f_statistic=round(fs_f_stat, 2),
            f_p_value=round(fs_f_p, 5),
            is_weak_instrument=is_weak,
            partial_r_squared=round(partial_r2, 4),
        )

        # -------------------------------------------------------------
        # 2단계 모형: Y = alpha + beta_2sls * D_hat + gamma * X
        # -------------------------------------------------------------
        ss_X = pd.DataFrame({"const": 1.0, endogenous_col: d_hat})
        for c in covariates:
            ss_X[c] = clean_df[c].values

        ss_model = sm.OLS(y, ss_X).fit()
        beta_2sls = float(ss_model.params[endogenous_col])

        # 중요: 2단계 분산에는 D_hat이 아닌 실제 D를 사용
        # 잔차: e = Y - (alpha + beta_2sls * D + gamma * X)
        actual_X = sm.add_constant(clean_df[[endogenous_col] + covariates])
        true_residuals = y - (actual_X.values @ ss_model.params.values)
        sigma2 = float(np.sum(true_residuals**2) / residual_degrees_of_freedom)

        # 공분산 행렬: sigma2 * (X_hat' X_hat)^(-1)
        X_hat = ss_X.values
        inv_X_hat = np.linalg.pinv(X_hat.T @ X_hat)
        correct_cov = sigma2 * inv_X_hat
        se_2sls = float(np.sqrt(correct_cov[1, 1]))

        # t 통계량과 p값
        t_stat = beta_2sls / max(se_2sls, 1e-9)
        # 작은 꼬리 확률을 직접 구해 누적 확률을 뺄 때의 정밀도 손실을 줄임
        p_val_2sls = float(2.0 * stats.t.sf(abs(t_stat), df=residual_degrees_of_freedom))

        crit_t = float(stats.t.ppf(0.975, df=residual_degrees_of_freedom))
        ci_lower = beta_2sls - crit_t * se_2sls
        ci_upper = beta_2sls + crit_t * se_2sls

        # -------------------------------------------------------------
        # Durbin-Wu-Hausman 내생성 검정:
        # 1단계 잔차 v_hat을 2단계 OLS에 포함
        # v_hat 계수가 0이 아니면 D는 내생적이며 OLS는 불일치함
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
        """누락 변수 내생성이 강한 현실적인 가격·수요 데이터를 생성함"""
        np.random.seed(random_state)

        # 관측되지 않은 수요 충격·고객 지불 의향(회귀에서 누락)
        unobserved_demand = np.random.normal(0, 1.5, n_samples)

        # 외생 공변량: 경쟁사 가격과 고객 세그먼트
        competitor_price = np.random.normal(50.0, 5.0, n_samples)
        business_size = np.random.uniform(1.0, 10.0, n_samples)

        # 도구변수 Z: 도매 공급 원가 충격(수요와 무관하고 가격과 높은 상관)
        supplier_cost_shock = np.random.normal(30.0, 6.0, n_samples)

        # 내생 변수 가격 P: 원가와 관측되지 않은 수요 충격으로 결정
        price = (
            10.0
            + 0.8 * supplier_cost_shock
            + 0.4 * competitor_price
            + 0.9 * unobserved_demand
            + np.random.normal(0, 0.8, n_samples)
        )

        # 판매량 Q: 실제 가격탄력성은 -1.8이나 관측되지 않은 수요가 판매량을 높임
        # 단순 OLS는 가격 민감도를 과소 추정함(탄력성이 0에 가깝거나 양수가 됨)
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
