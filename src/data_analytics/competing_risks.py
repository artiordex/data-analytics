# =============================================================================
# 파일명: competing_risks.py
# 경로: src/data_analytics/competing_risks.py
# 목적: 다중 원인 고객 이탈에 대한 경합 위험 생존 분석을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Competing Risks Survival Engine for Multi-Cause Churn & Failure Modes.

Implements Cumulative Incidence Function (CIF) via the Aalen-Johansen estimator
and Cause-Specific Cox Proportional Hazards regression.

Addresses competing risks bias where standard Kaplan-Meier estimates overestimate
churn risk by treating alternative failure modes (e.g., involuntary payment failure,
fraud suspension) as independent right-censoring.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter, CoxPHFitter, KaplanMeierFitter

logger = logging.getLogger("data_analytics.competing_risks")

DEFAULT_EVENT_NAMES = {
    0: "Active / Censored",
    1: "Voluntary Churn",
    2: "Involuntary Payment Failure",
    3: "Fraud / Account Suspension",
}


@dataclass
class CauseSummary:
    """개별 경쟁 위험 원인별 발생 건수 및 최종 누적 발현율(CIF)을 저장함."""

    cause_id: int
    cause_name: str
    total_events: int
    percentage: float
    cif_milestones: dict[int, float]
    naive_km_milestones: dict[int, float]
    bias_gap_pct: dict[int, float]  # (Naive KM - True CIF) in percentage points


@dataclass
class CauseHazardRatio:
    """원인특이적 Cox 비례위험 모형의 위험비(Hazard Ratio) 및 신뢰구간을 저장함."""

    cause_id: int
    cause_name: str
    concordance_index: float
    coefficients: dict[str, float]
    hazard_ratios: dict[str, float]  # exp(coef)
    p_values: dict[str, float]
    ci_95: dict[str, tuple[float, float]]
    summary_df: pd.DataFrame


@dataclass
class CompetingRisksResult:
    """Aalen-Johansen 누적 발현 함수 및 다원인 이탈 분석 종합 결과를 저장함."""

    total_subjects: int
    censored_count: int
    censored_pct: float
    causes: dict[int, CauseSummary]
    cif_timeline_df: pd.DataFrame
    cause_specific_hazards: dict[int, CauseHazardRatio]
    milestone_comparison_df: pd.DataFrame
    insights: list[str]


class CompetingRisksEngine:
    """다양한 이탈 원인이 상호 경쟁하는 환경에서 Aalen-Johansen 기법으로 비모수적 발현율을 계산함."""

    @classmethod
    def generate_saas_churn_dataset(
        cls,
        n_samples: int = 2000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Generates realistic synthetic SaaS cohort data with competing churn causes.

        Events:
        - 0: Active / Censored (Retained)
        - 1: Voluntary Churn (Cancelled via UI, competitor switch)
        - 2: Involuntary Churn (Payment card failed, dunning exhaustion)
        - 3: Fraud / Terms Suspension (API abuse, suspicious activity)
        """
        rng = np.random.default_rng(seed)

        user_ids = [f"USR-{10000 + i}" for i in range(n_samples)]
        mrr = rng.choice([29.0, 79.0, 199.0, 499.0, 999.0], size=n_samples, p=[0.40, 0.30, 0.15, 0.10, 0.05])
        team_seats = rng.choice([1, 3, 5, 10, 25, 50], size=n_samples, p=[0.45, 0.25, 0.15, 0.08, 0.05, 0.02])
        weekly_sessions = rng.gamma(shape=3.0, scale=4.0, size=n_samples).round(1) + 1.0
        support_tickets = rng.poisson(lam=1.2, size=n_samples)
        card_retries = rng.poisson(lam=0.4, size=n_samples)
        has_discount = rng.choice([0, 1], size=n_samples, p=[0.75, 0.25])

        # Underlying latent hazard rates
        # Voluntary churn risk: higher when low sessions, 1 seat, high tickets, discount
        vol_risk = (
            0.003
            - 0.00015 * np.log1p(weekly_sessions)
            - 0.00020 * np.log1p(team_seats)
            + 0.00080 * support_tickets
            + 0.00050 * has_discount
        )
        vol_risk = np.clip(vol_risk, 0.0005, 0.05)

        # Involuntary payment failure risk: driven heavily by card retries and low team seats
        inv_risk = 0.001 + 0.0040 * card_retries + 0.0003 * (mrr > 100).astype(float) - 0.00015 * np.log1p(team_seats)
        inv_risk = np.clip(inv_risk, 0.0002, 0.04)

        # Suspension risk: rare, small baseline + high API/ticket anomaly
        susp_risk = 0.0003 + 0.0002 * (support_tickets > 4).astype(float)

        # Observation window up to 365 days
        max_days = 365
        t_vol = rng.exponential(scale=1.0 / vol_risk)
        t_inv = rng.exponential(scale=1.0 / inv_risk)
        t_susp = rng.exponential(scale=1.0 / susp_risk)
        t_censor = rng.uniform(low=60, high=max_days + 100, size=n_samples)

        durations = []
        events = []

        for i in range(n_samples):
            tv = t_vol[i]
            ti = t_inv[i]
            ts = t_susp[i]
            tc = min(t_censor[i], max_days)

            first_event_time = min(tv, ti, ts, tc)

            if first_event_time == tc or first_event_time >= max_days:
                durations.append(round(min(tc, max_days), 1))
                events.append(0)
            elif first_event_time == tv:
                durations.append(round(tv, 1))
                events.append(1)
            elif first_event_time == ti:
                durations.append(round(ti, 1))
                events.append(2)
            else:
                durations.append(round(ts, 1))
                events.append(3)

        durations = [max(1.0, d) for d in durations]
        event_names = [DEFAULT_EVENT_NAMES[e] for e in events]

        return pd.DataFrame(
            {
                "user_id": user_ids,
                "duration_days": durations,
                "event_code": events,
                "event_label": event_names,
                "mrr": mrr,
                "team_seats": team_seats,
                "weekly_sessions": weekly_sessions,
                "support_tickets": support_tickets,
                "card_retries": card_retries,
                "has_discount": has_discount,
            }
        )

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        duration_col: str = "duration_days",
        event_col: str = "event_code",
        event_names: dict[int, str] | None = None,
        covariates: Sequence[str] | None = None,
        milestones: Sequence[int] = (30, 60, 90, 180, 365),
    ) -> CompetingRisksResult:
        """Fits multi-cause Aalen-Johansen CIF and Cause-Specific Cox Regressions."""
        data = df.copy()
        names = {**DEFAULT_EVENT_NAMES, **(event_names or {})}

        durations = data[duration_col].to_numpy(dtype=float)
        events = data[event_col].to_numpy(dtype=int)
        n_total = len(data)

        unique_events = sorted([e for e in np.unique(events) if e != 0])
        censored_count = int(np.sum(events == 0))
        censored_pct = round((censored_count / n_total) * 100, 2)

        # 1. Fit Aalen-Johansen CIF for each competing event cause
        aj_fitters: dict[int, AalenJohansenFitter] = {}
        km_fitters: dict[int, KaplanMeierFitter] = {}
        cause_summaries: dict[int, CauseSummary] = {}

        # Collect union of event times for master CIF timeline
        all_event_times = sorted(np.unique(np.concatenate(([0.0], durations))))
        timeline_df = pd.DataFrame({"time": all_event_times})

        for cause_id in unique_events:
            c_name = names.get(cause_id, f"Cause {cause_id}")
            count = int(np.sum(events == cause_id))
            pct = round((count / n_total) * 100, 2)

            # Aalen-Johansen CIF
            aj = AalenJohansenFitter(calculate_variance=True)
            import warnings

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=Warning, module="lifelines")
                aj.fit(durations, events, event_of_interest=cause_id)
            aj_fitters[cause_id] = aj

            # Naive Kaplan-Meier (treating other causes as ordinary right-censoring)
            km = KaplanMeierFitter()
            km.fit(durations, event_observed=(events == cause_id).astype(int))
            km_fitters[cause_id] = km

            # Extract step-wise CIF and Naive KM at milestones
            cif_series = aj.cumulative_density_.iloc[:, 0]
            naive_km_series = 1.0 - km.survival_function_.iloc[:, 0]

            cif_ms: dict[int, float] = {}
            naive_ms: dict[int, float] = {}
            bias_ms: dict[int, float] = {}

            for m in milestones:
                cif_val = cls._query_step_function(cif_series, float(m))
                km_val = cls._query_step_function(naive_km_series, float(m))
                cif_ms[int(m)] = round(cif_val * 100, 2)
                naive_ms[int(m)] = round(km_val * 100, 2)
                bias_ms[int(m)] = round((km_val - cif_val) * 100, 2)

            cause_summaries[cause_id] = CauseSummary(
                cause_id=cause_id,
                cause_name=c_name,
                total_events=count,
                percentage=pct,
                cif_milestones=cif_ms,
                naive_km_milestones=naive_ms,
                bias_gap_pct=bias_ms,
            )

            # Interpolate onto master timeline
            timeline_vals = [cls._query_step_function(cif_series, t) for t in all_event_times]
            timeline_df[f"cif_{cause_id}_{c_name.lower().replace(' ', '_')}"] = timeline_vals

        # Cumulative incidence sum
        cif_cols = [c for c in timeline_df.columns if c.startswith("cif_")]
        timeline_df["cif_total_all_causes"] = timeline_df[cif_cols].sum(axis=1)

        # 2. Fit Cause-Specific Cox Proportional Hazards for each event
        cox_results: dict[int, CauseHazardRatio] = {}
        if covariates is not None and len(covariates) > 0:
            for cause_id in unique_events:
                c_name = names.get(cause_id, f"Cause {cause_id}")
                cols_to_use = [duration_col] + list(covariates)
                cox_df = data[cols_to_use].copy()
                # Target: 1 if this cause occurred, 0 if censored or any OTHER cause occurred
                cox_df["event_target"] = (events == cause_id).astype(int)

                # Remove invariant columns to avoid singularity
                valid_covars = [c for c in covariates if cox_df[c].nunique() > 1]
                if not valid_covars:
                    continue

                try:
                    cph = CoxPHFitter(penalizer=0.01)
                    cph.fit(
                        cox_df[[duration_col, "event_target"] + valid_covars],
                        duration_col=duration_col,
                        event_col="event_target",
                    )
                    smry = cph.summary

                    coefficients = {col: round(float(smry.loc[col, "coef"]), 4) for col in valid_covars}
                    hazard_ratios = {col: round(float(smry.loc[col, "exp(coef)"]), 4) for col in valid_covars}
                    p_vals = {col: float(smry.loc[col, "p"]) for col in valid_covars}
                    ci_bounds = {
                        col: (
                            round(float(smry.loc[col, "exp(coef) lower 95%"]), 4),
                            round(float(smry.loc[col, "exp(coef) upper 95%"]), 4),
                        )
                        for col in valid_covars
                    }

                    cox_results[cause_id] = CauseHazardRatio(
                        cause_id=cause_id,
                        cause_name=c_name,
                        concordance_index=round(float(cph.concordance_index_), 4),
                        coefficients=coefficients,
                        hazard_ratios=hazard_ratios,
                        p_values=p_vals,
                        ci_95=ci_bounds,
                        summary_df=smry,
                    )
                except Exception as exc:
                    logger.warning("Cause-Specific Cox fit failed for cause %s (%s): %s", cause_id, c_name, exc)

        # 3. Build Milestone Comparison Table
        comparison_rows = []
        for cause_id, cs in cause_summaries.items():
            for m in milestones:
                comparison_rows.append(
                    {
                        "cause_id": cause_id,
                        "cause_name": cs.cause_name,
                        "milestone_days": int(m),
                        "true_cif_pct": cs.cif_milestones[int(m)],
                        "naive_km_pct": cs.naive_km_milestones[int(m)],
                        "bias_overestimate_pct": cs.bias_gap_pct[int(m)],
                    }
                )
        milestone_df = pd.DataFrame(comparison_rows)

        # 4. Generate Strategic Insights
        insights = cls._generate_insights(
            n_total=n_total,
            censored_pct=censored_pct,
            cause_summaries=cause_summaries,
            cox_results=cox_results,
            milestones=milestones,
        )

        return CompetingRisksResult(
            total_subjects=n_total,
            censored_count=censored_count,
            censored_pct=censored_pct,
            causes=cause_summaries,
            cif_timeline_df=timeline_df,
            cause_specific_hazards=cox_results,
            milestone_comparison_df=milestone_df,
            insights=insights,
        )

    @staticmethod
    def _query_step_function(series: pd.Series, t: float) -> float:
        """Finds right-continuous step-function value at time t."""
        sub = series[series.index <= t]
        if len(sub) == 0:
            return 0.0
        return float(sub.iloc[-1])

    @classmethod
    def _generate_insights(
        cls,
        n_total: int,
        censored_pct: float,
        cause_summaries: dict[int, CauseSummary],
        cox_results: dict[int, CauseHazardRatio],
        milestones: Sequence[int],
    ) -> list[str]:
        insights = []
        insights.append(
            f"Analyzed {n_total:,} subscriber journeys across {len(cause_summaries)} distinct competing failure causes; "
            f"{censored_pct:.1f}% remained active/censored."
        )

        # Check maximum competing risk bias
        max_bias = 0.0
        max_bias_cause = ""
        max_bias_m = 0
        for cs in cause_summaries.values():
            for m, bias in cs.bias_gap_pct.items():
                if bias > max_bias:
                    max_bias = bias
                    max_bias_cause = cs.cause_name
                    max_bias_m = m

        if max_bias > 0.0:
            insights.append(
                f"Competing Risks Bias Alert: Naive Kaplan-Meier overestimates '{max_bias_cause}' churn by up to "
                f"+{max_bias:.2f}% points at day {max_bias_m} due to treating other terminal events as uninformative censoring."
            )

        # Highlight cause-specific hazard drivers
        for cid, chr_res in cox_results.items():
            top_protective = []
            top_risk = []
            for cov, hr in chr_res.hazard_ratios.items():
                p = chr_res.p_values.get(cov, 1.0)
                if p < 0.05:
                    if hr < 0.85:
                        top_protective.append(f"{cov} (HR {hr:.2f}, -{(1 - hr) * 100:.0f}%)")
                    elif hr > 1.15:
                        top_risk.append(f"{cov} (HR {hr:.2f}, +{(hr - 1) * 100:.0f}%)")

            cause_name = chr_res.cause_name
            if top_risk:
                insights.append(f"Primary risk drivers for '{cause_name}': {', '.join(top_risk[:2])}.")
            if top_protective:
                insights.append(
                    f"Primary retention drivers protecting against '{cause_name}': {', '.join(top_protective[:2])}."
                )

        return insights
