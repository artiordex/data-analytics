# =============================================================================
# 파일명: sensitivity.py
# 경로: src/data_analytics/sensitivity.py
# 목적: 로젠바움 경계 및 누락 변수 편향에 대한 인과 민감도를 분석함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Causal Sensitivity Analysis & Omitted Variable Bias Engine.

Implements:
1. Rosenbaum's Bounds (Gamma) for unobserved confounding in matched/paired cohorts.
2. Cinelli & Hazlett (2020) Omitted Variable Bias (OVB) Sensitivity & Robustness Values (RV).

Evaluates how strong an unobserved confounder (e.g., latent motivation, brand affinity)
must be to explain away observed treatment effects.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LinearRegression

logger = logging.getLogger("data_analytics.sensitivity")


@dataclass
class RosenbaumRow:
    """단일 감도 배수(Gamma)에서의 검정 통계량 및 상한 p-value를 저장함."""
    gamma: float
    p_upper: float
    p_lower: float
    z_upper: float
    is_significant: bool


@dataclass
class RosenbaumResult:
    """로젠바움 윌콕슨 부호순위 경계 분석 및 임계 감도 지수 결과를 저장함."""

    wilcoxon_stat: float
    n_pairs: int
    gamma_star_threshold: float
    robustness_rating: str
    bounds_table: pd.DataFrame


@dataclass
class CinelliHazlettResult:
    """Cinelli-Hazlett 누락 변수 편향(OVB) 민감도 지표 및 강건성 점수를 저장함."""

    treatment_coef: float
    treatment_se: float
    t_statistic: float
    degrees_of_freedom: int
    partial_r2_treatment: float
    robustness_value_rv: float
    robustness_value_rv_alpha: float
    benchmark_covariates: dict[str, float]


@dataclass
class CausalSensitivityResult:
    """관측 연구 인과 추론 결과의 은닉 편향 저항성 종합 평가를 저장함."""

    rosenbaum: RosenbaumResult
    cinelli_hazlett: CinelliHazlettResult
    insights: list[str]


class CausalSensitivityEngine:
    """미관측 교란 변수가 존재할 때 인과 결론이 뒤집힐 수 있는 민감도 임계값을 산출함."""

    @classmethod
    def generate_synthetic_study(
        cls,
        n_samples: int = 1200,
        true_effect: float = 14.0,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Generates realistic observational product data with observed and latent confounders."""
        rng = np.random.default_rng(seed)

        user_ids = [f"USR-{1000 + i}" for i in range(n_samples)]
        tenure_months = rng.integers(1, 36, size=n_samples)
        past_activity = rng.gamma(shape=3.0, scale=10.0, size=n_samples)
        support_tickets = rng.poisson(lam=1.2, size=n_samples)

        # Unobserved latent motivation U
        latent_motivation = rng.normal(0, 1.0, size=n_samples)

        # Treatment probability depends on both observed covariates and latent motivation
        logit = 0.03 * tenure_months + 0.04 * past_activity - 0.3 * support_tickets + 0.5 * latent_motivation - 1.5
        prob = 1.0 / (1.0 + np.exp(-logit))
        treatment = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

        # Outcome
        revenue = (
            100.0
            + true_effect * treatment
            + 1.5 * tenure_months
            + 0.8 * past_activity
            - 4.0 * support_tickets
            + 8.0 * latent_motivation
            + rng.normal(0, 6.0, size=n_samples)
        )

        return pd.DataFrame(
            {
                "user_id": user_ids,
                "treatment": treatment,
                "revenue": np.round(revenue, 2),
                "tenure_months": tenure_months,
                "past_activity": np.round(past_activity, 2),
                "support_tickets": support_tickets,
            }
        )

    @classmethod
    def rosenbaum_bounds(
        cls,
        paired_differences: Sequence[float],
        gamma_values: Sequence[float] | None = None,
        alpha: float = 0.05,
    ) -> RosenbaumResult:
        """Calculates Rosenbaum's Wilcoxon signed-rank bounds for unobserved selection bias.

        Args:
            paired_differences: Array of Y_treated - Y_control for matched pairs.
            gamma_values: Sequence of Gamma multipliers to evaluate (default: 1.0 to 3.5).
            alpha: Significance threshold (default: 0.05).
        """
        diffs = np.array([d for d in paired_differences if abs(d) > 1e-9], dtype=float)
        n = len(diffs)
        if n < 10:
            raise ValueError(f"At least 10 non-zero paired differences required (got {n}).")

        abs_diffs = np.abs(diffs)
        ranks = stats.rankdata(abs_diffs)
        t_stat = float(np.sum(ranks[diffs > 0]))

        gammas: Sequence[float] = (
            [float(x) for x in np.round(np.arange(1.0, 3.6, 0.25), 2)]
            if gamma_values is None
            else gamma_values
        )

        rows = []
        for g in gammas:
            g = float(g)
            p_plus = g / (1.0 + g)
            p_minus = 1.0 / (1.0 + g)

            e_t_plus = float(np.sum(ranks * p_plus))
            var_t = float(np.sum((ranks**2) * p_plus * (1.0 - p_plus)))
            se_t = np.sqrt(max(1e-9, var_t))

            # Upper bound on p-value (worst case against positive treatment effect)
            z_upper = (t_stat - e_t_plus - 0.5) / se_t
            p_upper = float(1.0 - stats.norm.cdf(z_upper))

            # Lower bound
            e_t_minus = float(np.sum(ranks * p_minus))
            z_lower = (t_stat - e_t_minus - 0.5) / se_t
            p_lower = float(1.0 - stats.norm.cdf(z_lower))

            rows.append(
                {
                    "gamma": g,
                    "z_upper": round(z_upper, 3),
                    "p_upper": p_upper,
                    "p_lower": p_lower,
                    "is_significant": p_upper < alpha,
                }
            )

        bounds_df = pd.DataFrame(rows)

        # Binary search for critical gamma* where p_upper == alpha
        def p_upper_at_g(g_val: float) -> float:
            p_hi = g_val / (1.0 + g_val)
            e_val = np.sum(ranks * p_hi)
            var_val = np.sum((ranks**2) * p_hi * (1.0 - p_hi))
            z_val = (t_stat - e_val - 0.5) / np.sqrt(max(1e-9, var_val))
            return float(1.0 - stats.norm.cdf(z_val)) - alpha

        try:
            # Check if root lies in [1.0, 10.0]
            if p_upper_at_g(1.0) >= 0:
                gamma_star = 1.0
            elif p_upper_at_g(10.0) <= 0:
                gamma_star = 10.0
            else:
                sol = optimize.root_scalar(p_upper_at_g, bracket=[1.0, 10.0], method="brentq")
                gamma_star = float(sol.root)
        except Exception:
            gamma_star = 1.0

        gamma_star = round(gamma_star, 2)

        if gamma_star >= 2.5:
            rating = f"Highly Robust (Γ* = {gamma_star} >= 2.5: An unobserved confounder must increase treatment odds by >{int((gamma_star - 1) * 100)}% to overturn result)"
        elif gamma_star >= 1.5:
            rating = f"Moderately Robust (Γ* = {gamma_star}: Stable against moderate unobserved confounding)"
        else:
            rating = f"Fragile (Γ* = {gamma_star} < 1.5: Susceptible to weak unobserved selection bias)"

        return RosenbaumResult(
            wilcoxon_stat=round(t_stat, 1),
            n_pairs=n,
            gamma_star_threshold=gamma_star,
            robustness_rating=rating,
            bounds_table=bounds_df,
        )

    @classmethod
    def cinelli_hazlett_sensitivity(
        cls,
        df: pd.DataFrame,
        treatment_col: str,
        outcome_col: str,
        covariate_cols: Sequence[str],
        alpha: float = 0.05,
    ) -> CinelliHazlettResult:
        """Computes Cinelli & Hazlett (2020) Omitted Variable Bias (OVB) Robustness Values."""
        data = df.dropna(subset=[treatment_col, outcome_col] + list(covariate_cols)).copy()
        n = len(data)

        y = data[outcome_col].values.astype(float)
        d = data[treatment_col].values.astype(float)
        x = data[list(covariate_cols)].values.astype(float)

        # Full model: Y ~ D + X
        xd = np.column_stack([d, x])
        full_reg = LinearRegression().fit(xd, y)
        y_hat = full_reg.predict(xd)
        resid = y - y_hat
        p_total = xd.shape[1] + 1  # including intercept
        df_error = n - p_total

        # Covariance matrix of coefficients
        sigma2 = np.sum(resid**2) / max(1, df_error)
        x_design = np.column_stack([np.ones(n), xd])
        xtx_inv = np.linalg.pinv(x_design.T @ x_design)
        se_all = np.sqrt(np.diagonal(xtx_inv) * sigma2)

        tau_hat = float(full_reg.coef_[0])
        tau_se = float(se_all[1])
        t_stat = tau_hat / max(1e-9, tau_se)

        # Partial R2 of treatment: t^2 / (t^2 + df)
        partial_r2_d = (t_stat**2) / ((t_stat**2) + df_error)

        # Critical t-value for alpha
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_error))

        # Robustness Value (RV): strength needed to bring estimate to 0
        f_0 = abs(t_stat) / np.sqrt(df_error)
        rv_0 = (np.sqrt(f_0**4 + 4.0 * (f_0**2)) - (f_0**2)) / 2.0

        # Robustness Value at alpha (RV_alpha): strength needed to bring estimate to critical t
        f_alpha = max(0.0, (abs(t_stat) - t_crit) / np.sqrt(df_error))
        rv_alpha = (np.sqrt(f_alpha**4 + 4.0 * (f_alpha**2)) - (f_alpha**2)) / 2.0

        # Benchmark observed covariates: partial R2 of each covariate with outcome
        benchmark_r2s: dict[str, float] = {}
        for idx, col in enumerate(covariate_cols):
            coef_idx = idx + 2
            t_cov = full_reg.coef_[idx + 1] / max(1e-9, se_all[coef_idx])
            pr2_cov = (t_cov**2) / ((t_cov**2) + df_error)
            benchmark_r2s[col] = round(float(pr2_cov * 100), 2)

        return CinelliHazlettResult(
            treatment_coef=round(tau_hat, 3),
            treatment_se=round(tau_se, 3),
            t_statistic=round(t_stat, 2),
            degrees_of_freedom=int(df_error),
            partial_r2_treatment=round(float(partial_r2_d * 100), 2),
            robustness_value_rv=round(float(rv_0 * 100), 2),
            robustness_value_rv_alpha=round(float(rv_alpha * 100), 2),
            benchmark_covariates=benchmark_r2s,
        )

    @classmethod
    def analyze_causal_robustness(
        cls,
        df: pd.DataFrame,
        treatment_col: str = "treatment",
        outcome_col: str = "revenue",
        covariate_cols: Sequence[str] | None = None,
    ) -> CausalSensitivityResult:
        """Runs full joint Rosenbaum Bounds and Cinelli-Hazlett sensitivity evaluation."""
        if covariate_cols is None:
            covariate_cols = [c for c in df.columns if c not in (treatment_col, outcome_col, "user_id")]

        # 1. Cinelli-Hazlett OVB
        ch_res = cls.cinelli_hazlett_sensitivity(
            df=df,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            covariate_cols=covariate_cols,
        )

        # 2. Form paired differences via nearest-neighbor propensity matching for Rosenbaum test
        from sklearn.neighbors import NearestNeighbors

        w = df[treatment_col].values.astype(int)
        x = df[list(covariate_cols)].values.astype(float)
        y = df[outcome_col].values.astype(float)

        treated_idx = np.where(w == 1)[0]
        control_idx = np.where(w == 0)[0]

        nn = NearestNeighbors(n_neighbors=1).fit(x[control_idx])
        distances, indices = nn.kneighbors(x[treated_idx])

        matched_control_indices = control_idx[indices.flatten()]
        paired_diffs = y[treated_idx] - y[matched_control_indices]

        rb_res = cls.rosenbaum_bounds(paired_diffs)

        # 3. Formulate Strategic Insights
        insights = []
        insights.append(
            f"Rosenbaum critical threshold Γ* = {rb_res.gamma_star_threshold:.2f}. {rb_res.robustness_rating}."
        )
        insights.append(
            f"Cinelli-Hazlett Robustness Value RV = {ch_res.robustness_value_rv:.1f}% "
            f"(RV_alpha={ch_res.robustness_value_rv_alpha:.1f}%): An unobserved confounder must explain "
            f">{ch_res.robustness_value_rv_alpha:.1f}% of residual treatment & outcome variance to make the effect non-significant."
        )

        # Compare against top observed benchmark covariate
        if ch_res.benchmark_covariates:
            top_covar, top_r2 = max(ch_res.benchmark_covariates.items(), key=lambda item: item[1])
            if ch_res.robustness_value_rv_alpha > top_r2:
                insights.append(
                    f"Benchmark comparison favorable: RV_alpha ({ch_res.robustness_value_rv_alpha:.1f}%) exceeds the strongest "
                    f"observed covariate '{top_covar}' (partial R² = {top_r2:.1f}%). Hidden confounding would need to be stronger than any observed predictor."
                )
            else:
                insights.append(
                    f"Benchmark comparison cautious: Observed covariate '{top_covar}' (partial R² = {top_r2:.1f}%) "
                    f"approaches the critical robustness threshold."
                )

        return CausalSensitivityResult(
            rosenbaum=rb_res,
            cinelli_hazlett=ch_res,
            insights=insights,
        )
