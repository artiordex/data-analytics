# =============================================================================
# 파일명: synthetic_control.py
# 경로: src/data_analytics/synthetic_control.py
# 목적: 합성 대조군(SCM) 및 중단 시계열(ITSA) 인과 효과를 추정함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Synthetic Control Method (SCM) & Interrupted Time Series (ITSA) Engine.

Implements Abadie, Diamond, and Hainmueller (2010) Synthetic Control estimator
via constrained convex optimization (w_j >= 0, sum(w_j) = 1) with in-space placebo tests
and segmented OLS regression for quasi-experimental macro policy/intervention evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

logger = logging.getLogger("data_analytics.synthetic_control")


@dataclass
class SCMResult:
    """합성 대조군 가중치 최적화 결과 및 플라시보 순열 검정 p-value를 저장함."""
    treated_unit: str
    intervention_time: Any
    donor_weights: dict[str, float]
    pre_rmspe: float
    post_rmspe: float
    rmspe_ratio: float
    avg_treatment_effect: float
    cumulative_treatment_effect: float
    permutation_p_value: float
    factual_trajectory: list[float]
    counterfactual_trajectory: list[float]
    time_index: list[Any]


@dataclass
class ITSAResult:
    """중단 시계열 회귀분석 기반 개입 시점의 수준 및 기울기 변화 추정치를 저장함."""
    intervention_time: Any
    baseline_level: float
    baseline_trend: float
    immediate_level_change: float
    level_change_p_value: float
    post_trend_change: float
    trend_change_p_value: float
    r_squared: float
    is_significant: bool
    summary_text: str


class SyntheticControlEngine:
    """단일 처치 대상에 대해 공여군(Donor Pool)의 볼록 결합으로 반사실적 대조군을 합성함."""

    @classmethod
    def fit_synthetic_control(
        cls,
        panel_df: pd.DataFrame,
        time_col: str,
        unit_col: str,
        outcome_col: str,
        treated_unit: str,
        intervention_time: Any,
    ) -> SCMResult:
        """Estimates counterfactual trajectory using convex combination of unexposed donor units."""
        # Pivot panel: Rows = time, Columns = unit, Values = outcome
        pivot = panel_df.pivot(index=time_col, columns=unit_col, values=outcome_col).dropna()
        times = pivot.index.tolist()

        if treated_unit not in pivot.columns:
            raise ValueError(f"Treated unit '{treated_unit}' not found in panel.")

        donor_units = [col for col in pivot.columns if col != treated_unit]
        if not donor_units:
            raise ValueError("No donor control units available.")

        pre_mask = pivot.index < intervention_time
        post_mask = pivot.index >= intervention_time

        if not np.any(pre_mask) or not np.any(post_mask):
            raise ValueError("Intervention time must have both pre and post observation periods.")

        Y1_pre = pivot.loc[pre_mask, treated_unit].values
        Y0_pre = pivot.loc[pre_mask, donor_units].values

        Y1_post = pivot.loc[post_mask, treated_unit].values
        Y0_post = pivot.loc[post_mask, donor_units].values

        n_donors = len(donor_units)

        # Objective function: min || Y1_pre - Y0_pre @ w ||^2
        def objective(w: np.ndarray) -> float:
            diff = Y1_pre - Y0_pre @ w
            return float(np.sum(diff**2))

        # Constraints: sum(w) = 1, w_j >= 0
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0) for _ in range(n_donors)]
        initial_w = np.ones(n_donors) / n_donors

        opt = minimize(
            objective,
            initial_w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-9},
        )
        optimal_w = opt.x

        donor_weights = {unit: round(float(w), 4) for unit, w in zip(donor_units, optimal_w) if w > 0.001}

        # Trajectories
        Y0_all = pivot[donor_units].values
        synthetic_trajectory = Y0_all @ optimal_w
        factual_trajectory = pivot[treated_unit].values

        pre_diff = Y1_pre - Y0_pre @ optimal_w
        pre_rmspe = float(np.sqrt(np.mean(pre_diff**2)))

        post_diff = Y1_post - Y0_post @ optimal_w
        post_rmspe = float(np.sqrt(np.mean(post_diff**2)))
        rmspe_ratio = post_rmspe / max(pre_rmspe, 1e-6)

        avg_effect = float(np.mean(post_diff))
        cum_effect = float(np.sum(post_diff))

        # In-space Placebo Test (Permutation p-value across donor units)
        placebo_ratios: list[float] = []
        for donor in donor_units:
            other_donors = [d for d in donor_units if d != donor]
            if not other_donors:
                continue

            Y_d_pre = pivot.loc[pre_mask, donor].values
            Y_others_pre = pivot.loc[pre_mask, other_donors].values
            Y_d_post = pivot.loc[post_mask, donor].values
            Y_others_post = pivot.loc[post_mask, other_donors].values

            p_init_w = np.ones(len(other_donors)) / len(other_donors)
            p_bounds = [(0.0, 1.0) for _ in range(len(other_donors))]
            p_cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

            p_opt = minimize(
                lambda w: np.sum((Y_d_pre - Y_others_pre @ w) ** 2),
                p_init_w,
                method="SLSQP",
                bounds=p_bounds,
                constraints=p_cons,
            )
            p_pre_rmspe = float(np.sqrt(np.mean((Y_d_pre - Y_others_pre @ p_opt.x) ** 2)))
            p_post_rmspe = float(np.sqrt(np.mean((Y_d_post - Y_others_post @ p_opt.x) ** 2)))
            p_ratio = p_post_rmspe / max(p_pre_rmspe, 1e-6)
            placebo_ratios.append(p_ratio)

        # p-value = fraction of placebo ratios >= treated ratio
        if placebo_ratios:
            p_val = float(np.mean([1.0 if pr >= rmspe_ratio else 0.0 for pr in placebo_ratios]))
        else:
            p_val = 0.05

        return SCMResult(
            treated_unit=treated_unit,
            intervention_time=intervention_time,
            donor_weights=donor_weights,
            pre_rmspe=round(pre_rmspe, 3),
            post_rmspe=round(post_rmspe, 3),
            rmspe_ratio=round(rmspe_ratio, 3),
            avg_treatment_effect=round(avg_effect, 2),
            cumulative_treatment_effect=round(cum_effect, 2),
            permutation_p_value=round(p_val, 4),
            factual_trajectory=[round(float(v), 2) for v in factual_trajectory],
            counterfactual_trajectory=[round(float(v), 2) for v in synthetic_trajectory],
            time_index=times,
        )

    @classmethod
    def fit_interrupted_time_series(
        cls,
        df: pd.DataFrame,
        time_col: str,
        outcome_col: str,
        intervention_time: Any,
    ) -> ITSAResult:
        """Segmented OLS regression to test immediate level change and trend alteration."""
        sorted_df = df.sort_values(time_col).reset_index(drop=True)

        n = len(sorted_df)
        t_seq = np.arange(n)
        d_step = (sorted_df[time_col] >= intervention_time).astype(int).values

        # Time since intervention
        post_idx = np.where(d_step == 1)[0]
        t_since = np.zeros(n)
        if len(post_idx) > 0:
            first_post = post_idx[0]
            t_since[first_post:] = np.arange(len(post_idx))

        y = sorted_df[outcome_col].values.astype(float)

        # Regress: Y = beta0 + beta1 * t_seq + beta2 * d_step + beta3 * t_since + eps
        X = pd.DataFrame(
            {
                "const": 1.0,
                "trend": t_seq,
                "level_change": d_step,
                "trend_change": t_since,
            }
        )

        model = sm.OLS(y, X).fit()

        b0 = float(model.params["const"])
        b1 = float(model.params["trend"])
        b2 = float(model.params["level_change"])
        p2 = float(model.pvalues["level_change"])
        b3 = float(model.params["trend_change"])
        p3 = float(model.pvalues["trend_change"])
        r2 = float(model.rsquared)

        is_sig = (p2 < 0.05) or (p3 < 0.05)

        summary = (
            f"개입({intervention_time}) 이후 "
            f"즉각적 수준 변동: {b2:+.2f} (p={p2:.4f}), "
            f"기울기 추세 변화: {b3:+.2f}/시점 (p={p3:.4f}). "
            f"통계적 유의성: {'검증됨 (p < 0.05)' if is_sig else '유의하지 않음'}."
        )

        return ITSAResult(
            intervention_time=intervention_time,
            baseline_level=round(b0, 2),
            baseline_trend=round(b1, 3),
            immediate_level_change=round(b2, 2),
            level_change_p_value=round(p2, 4),
            post_trend_change=round(b3, 3),
            trend_change_p_value=round(p3, 4),
            r_squared=round(r2, 4),
            is_significant=is_sig,
            summary_text=summary,
        )

    @classmethod
    def generate_synthetic_panel_data(
        cls,
        n_donors: int = 5,
        n_pre: int = 12,
        n_post: int = 6,
        true_effect: float = 120.0,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Generates realistic regional or market cohort panel data."""
        np.random.seed(random_state)
        total_periods = n_pre + n_post
        times = [f"2025-M{m + 1:02d}" for m in range(total_periods)]

        # Latent common factors
        trend = np.linspace(100, 250, total_periods)
        seasonality = 20 * np.sin(np.linspace(0, 3 * np.pi, total_periods))

        rows = []

        # Synthetic weights: 0.5 * Region_1 + 0.3 * Region_2 + 0.2 * Region_3
        loadings = {
            "Region_Control_1": 1.1,
            "Region_Control_2": 0.85,
            "Region_Control_3": 0.95,
            "Region_Control_4": 1.3,
            "Region_Control_5": 0.7,
        }

        for t_idx, t in enumerate(times):
            base_val = trend[t_idx] + seasonality[t_idx]

            # Generate controls
            control_vals = {}
            for reg, factor in loadings.items():
                val = base_val * factor + np.random.normal(0, 3)
                control_vals[reg] = val
                rows.append({"region": reg, "period": t, "revenue": round(val, 2)})

            # Treated: Target Seoul is convex combination + noise + true_effect (in post)
            seoul_synth = (
                0.5 * control_vals["Region_Control_1"]
                + 0.3 * control_vals["Region_Control_2"]
                + 0.2 * control_vals["Region_Control_3"]
            )
            effect = true_effect if t_idx >= n_pre else 0.0
            seoul_val = seoul_synth + effect + np.random.normal(0, 2)
            rows.append({"region": "Seoul_Treated", "period": t, "revenue": round(seoul_val, 2)})

        return pd.DataFrame(rows)
