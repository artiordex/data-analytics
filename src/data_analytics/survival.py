# =============================================================================
# 파일명: survival.py
# 경로: src/data_analytics/survival.py
# 목적: 카플란-마이어 및 Cox 비례위험 모형 기반 고객 생존율을 분석함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Customer Survival & Retention Analysis Engine using Lifelines.

Implements Kaplan-Meier survival curves and Cox Proportional Hazards regression
for right-censored customer lifetime and churn duration data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

logger = logging.getLogger("data_analytics.survival")


@dataclass
class SurvivalKMResult:
    """카플란-마이어 생존 확률 추정치 및 중위 잔존 기간을 저장함."""
    median_survival_days: float | None
    summary_milestones: dict[int, dict[str, float]]  # {day: {survival_prob, ci_lower, ci_upper}}
    total_samples: int
    observed_churn_events: int
    censored_samples: int


@dataclass
class CohortComparisonResult:
    """코호트 집단 간 생존 곡선 차이에 대한 로그순위(Log-rank) 검정 결과를 저장함."""
    cohort_column: str
    group_medians: dict[str, float | None]
    group_90d_retention: dict[str, float]
    logrank_test_p_value: float
    is_statistically_significant: bool  # p < 0.05


@dataclass
class CoxHazardResult:
    """Cox 비례위험 회귀계수 및 위험비(Hazard Ratio) 분석 결과를 저장함."""
    concordance_index: float
    hazard_ratios: dict[str, float]  # exp(coef)
    p_values: dict[str, float]
    summary_df: pd.DataFrame
    insights: list[str]


class CustomerSurvivalAnalyzer:
    """고객 계약 기간 및 이탈 사건에 대한 비모수/준모수 생존 분석을 수행함."""

    @classmethod
    def prepare_duration_data(
        cls,
        signups_df: pd.DataFrame,
        transactions_df: pd.DataFrame,
        user_col: str = "user_id",
        signup_date_col: str = "signup_date",
        transaction_date_col: str = "transaction_date",
        amount_col: str = "amount",
        reference_date: datetime | None = None,
        churn_inactivity_days: int = 60,
    ) -> pd.DataFrame:
        """Constructs right-censored duration (T) and churn event indicator (E) per customer."""
        users = signups_df.copy()
        tx = transactions_df.copy()

        users[signup_date_col] = pd.to_datetime(users[signup_date_col])
        tx[transaction_date_col] = pd.to_datetime(tx[transaction_date_col])

        if reference_date is None:
            max_tx = tx[transaction_date_col].max()
            max_signup = users[signup_date_col].max()
            ref_dt = max(max_tx, max_signup) + timedelta(days=1)
        else:
            ref_dt = pd.to_datetime(reference_date)

        # Aggregate transaction statistics per user
        tx_agg = (
            tx.groupby(user_col)
            .agg(
                last_tx_date=(transaction_date_col, "max"),
                tx_count=(transaction_date_col, "count"),
                total_spend=(amount_col, "sum"),
                avg_spend=(amount_col, "mean"),
            )
            .reset_index()
        )

        merged = pd.merge(users, tx_agg, on=user_col, how="left")
        merged["tx_count"] = merged["tx_count"].fillna(0).astype(int)
        merged["total_spend"] = merged["total_spend"].fillna(0.0)
        merged["avg_spend"] = merged["avg_spend"].fillna(0.0)

        durations: list[float] = []
        events: list[int] = []

        for _, row in merged.iterrows():
            signup_dt = row[signup_date_col]
            last_tx = row["last_tx_date"]

            if pd.isna(last_tx):
                # Never made a paid purchase: duration is days observed or 1, event=1 if registered > churn threshold
                days_since_reg = (ref_dt - signup_dt).days
                dur = max(days_since_reg, 1)
                evt = 1 if days_since_reg >= churn_inactivity_days else 0
            else:
                days_since_last_tx = (ref_dt - last_tx).days
                total_lifespan = (last_tx - signup_dt).days

                if days_since_last_tx >= churn_inactivity_days:
                    # Churned: last transaction marks the event
                    dur = max(total_lifespan, 1)
                    evt = 1
                else:
                    # Right-censored: user is still active as of ref_dt
                    dur = max((ref_dt - signup_dt).days, 1)
                    evt = 0

            durations.append(dur)
            events.append(evt)

        merged["duration"] = durations
        merged["event"] = events  # 1 = Churned, 0 = Censored (Active)
        return merged

    @classmethod
    def fit_kaplan_meier(
        cls,
        df: pd.DataFrame,
        duration_col: str = "duration",
        event_col: str = "event",
        milestone_days: list[int] | None = None,
    ) -> SurvivalKMResult:
        """Fits Kaplan-Meier survival estimator to quantify customer retention over time."""
        if milestone_days is None:
            milestone_days = [30, 60, 90, 180, 365]

        kmf = KaplanMeierFitter()
        kmf.fit(durations=df[duration_col], event_observed=df[event_col], label="Overall Customer Retention")

        median_val = kmf.median_survival_time_
        median_survival = float(median_val) if np.isfinite(median_val) else None

        # Calculate survival probabilities at target milestone days
        milestones: dict[int, dict[str, float]] = {}
        for day in milestone_days:
            # Query point survival probability
            prob = float(kmf.predict(day))
            # Extract confidence intervals
            ci_row = kmf.confidence_interval_survival_function_.loc[
                kmf.confidence_interval_survival_function_.index <= day
            ].iloc[-1]
            ci_lower = float(ci_row.iloc[0])
            ci_upper = float(ci_row.iloc[1])

            milestones[day] = {
                "survival_probability": round(prob, 4),
                "retention_rate_pct": round(prob * 100, 2),
                "ci_lower_95": round(ci_lower, 4),
                "ci_upper_95": round(ci_upper, 4),
            }

        total = len(df)
        churned = int(df[event_col].sum())
        censored = total - churned

        return SurvivalKMResult(
            median_survival_days=median_survival,
            summary_milestones=milestones,
            total_samples=total,
            observed_churn_events=churned,
            censored_samples=censored,
        )

    @classmethod
    def compare_cohorts(
        cls,
        df: pd.DataFrame,
        cohort_col: str,
        duration_col: str = "duration",
        event_col: str = "event",
    ) -> CohortComparisonResult:
        """Compares retention curves across customer segments using the Log-Rank test."""
        clean_df = df.dropna(subset=[cohort_col, duration_col, event_col])
        groups = clean_df[cohort_col].unique()

        group_medians: dict[str, float | None] = {}
        group_90d: dict[str, float] = {}

        for grp in groups:
            sub = clean_df[clean_df[cohort_col] == grp]
            if len(sub) == 0:
                continue
            kmf = KaplanMeierFitter()
            kmf.fit(durations=sub[duration_col], event_observed=sub[event_col])
            m = kmf.median_survival_time_
            group_medians[str(grp)] = float(m) if np.isfinite(m) else None
            group_90d[str(grp)] = round(float(kmf.predict(90)) * 100, 2)

        # Run log-rank statistical test
        if len(groups) == 2:
            g1, g2 = groups[0], groups[1]
            sub1 = clean_df[clean_df[cohort_col] == g1]
            sub2 = clean_df[clean_df[cohort_col] == g2]
            res = logrank_test(
                sub1[duration_col],
                sub2[duration_col],
                event_observed_A=sub1[event_col],
                event_observed_B=sub2[event_col],
            )
            p_val = float(res.p_value)
        elif len(groups) > 2:
            res = multivariate_logrank_test(
                event_durations=clean_df[duration_col],
                groups=clean_df[cohort_col],
                event_observed=clean_df[event_col],
            )
            p_val = float(res.p_value)
        else:
            p_val = 1.0

        return CohortComparisonResult(
            cohort_column=cohort_col,
            group_medians=group_medians,
            group_90d_retention=group_90d,
            logrank_test_p_value=round(p_val, 6),
            is_statistically_significant=p_val < 0.05,
        )

    @classmethod
    def fit_cox_hazard(
        cls,
        df: pd.DataFrame,
        covariate_cols: list[str],
        duration_col: str = "duration",
        event_col: str = "event",
        penalizer: float = 0.01,
    ) -> CoxHazardResult:
        """Fits Cox Proportional Hazards regression to identify drivers of customer churn risk."""
        cols = list(set(covariate_cols + [duration_col, event_col]))
        sub_df = df[cols].copy().dropna()

        # One-hot encode categorical covariates
        encoded_df = pd.get_dummies(sub_df, drop_first=True, dtype=float)

        cph = CoxPHFitter(penalizer=penalizer)
        cph.fit(encoded_df, duration_col=duration_col, event_col=event_col)

        summary = cph.summary.copy()
        hazard_ratios: dict[str, float] = {}
        p_values: dict[str, float] = {}
        insights: list[str] = []

        for idx, row in summary.iterrows():
            col_name = str(idx)
            hr = float(row["exp(coef)"])
            pval = float(row["p"])
            hazard_ratios[col_name] = round(hr, 4)
            p_values[col_name] = round(pval, 5)

            if pval < 0.05:
                if hr > 1.0:
                    pct_increase = round((hr - 1.0) * 100, 1)
                    if pct_increase > 0.0:
                        insights.append(
                            f"'{col_name}' 유저는 기준 집단 대비 이탈 위험률(Hazard Rate)이 {pct_increase}% 유의미하게 높습니다 (p={pval:.4f})."
                        )
                    else:
                        insights.append(
                            f"'{col_name}' 유저는 수치가 증가할수록 이탈 위험률이 유의미하게 상승합니다 (Hazard Ratio={hr:.6f}, p={pval:.4f})."
                        )
                else:
                    pct_decrease = round((1.0 - hr) * 100, 1)
                    if pct_decrease > 0.0:
                        insights.append(
                            f"'{col_name}' 유저는 기준 집단 대비 이탈 위험률이 {pct_decrease}% 유의미하게 낮습니다 (생존력 우수, p={pval:.4f})."
                        )
                    else:
                        insights.append(
                            f"'{col_name}' 유저는 수치가 증가할수록 이탈 위험률이 유의미하게 감소합니다 (보호 효과, Hazard Ratio={hr:.6f}, p={pval:.4f})."
                        )

        if not insights:
            insights.append("5% 유의수준에서 통계적으로 유의미한 단일 위험 요인은 발견되지 않았습니다.")

        return CoxHazardResult(
            concordance_index=round(float(cph.concordance_index_), 4),
            hazard_ratios=hazard_ratios,
            p_values=p_values,
            summary_df=summary,
            insights=insights,
        )
