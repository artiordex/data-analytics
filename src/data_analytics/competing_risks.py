# =============================================================================
# 파일명: competing_risks.py
# 경로: src/data_analytics/competing_risks.py
# 목적: 다중 원인 고객 이탈에 대한 경합 위험 생존 분석을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""다중 원인 이탈 및 실패 모드 경쟁 위험 생존 분석 엔진

Aalen-Johansen 추정량으로 누적발생함수(CIF)를 계산하고 원인별 Cox 비례위험 회귀를 수행함

다른 실패 원인(예: 결제 실패, 사기 정지)을 독립 우측 중도절단으로 처리하면 Kaplan-Meier가 이탈 위험을 과대 추정하는 경쟁 위험 편향을 다룸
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
    """개별 경쟁 위험 원인별 발생 건수 및 최종 누적 발현율(CIF)을 저장함"""

    cause_id: int
    cause_name: str
    total_events: int
    percentage: float
    cif_milestones: dict[int, float]
    naive_km_milestones: dict[int, float]
    bias_gap_pct: dict[int, float]  # (단순 KM - 실제 CIF), 단위는 %p


@dataclass
class CauseHazardRatio:
    """원인특이적 Cox 비례위험 모형의 위험비(Hazard Ratio) 및 신뢰구간을 저장함"""

    cause_id: int
    cause_name: str
    concordance_index: float
    coefficients: dict[str, float]
    hazard_ratios: dict[str, float]  # exp(계수)
    p_values: dict[str, float]
    ci_95: dict[str, tuple[float, float]]
    summary_df: pd.DataFrame


@dataclass
class CompetingRisksResult:
    """Aalen-Johansen 누적 발현 함수 및 다원인 이탈 분석 종합 결과를 저장함"""

    total_subjects: int
    censored_count: int
    censored_pct: float
    causes: dict[int, CauseSummary]
    cif_timeline_df: pd.DataFrame
    cause_specific_hazards: dict[int, CauseHazardRatio]
    milestone_comparison_df: pd.DataFrame
    insights: list[str]


class CompetingRisksEngine:
    """다양한 이탈 원인이 상호 경쟁하는 환경에서 Aalen-Johansen 기법으로 비모수적 발현율을 계산함"""

    @classmethod
    def generate_saas_churn_dataset(
        cls,
        n_samples: int = 2000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """이탈 원인이 구분된 현실적인 합성 SaaS 코호트 데이터를 생성함

        사건 코드:
        - 0: 이용 중 또는 중도절단(유지)
        - 1: 자발적 이탈(UI 취소, 경쟁사 이동)
        - 2: 비자발적 이탈(결제 실패, 연체 절차 종료)
        - 3: 사기 또는 약관 위반 정지(API 악용, 의심 활동)
        """
        rng = np.random.default_rng(seed)

        user_ids = [f"USR-{10000 + i}" for i in range(n_samples)]
        mrr = rng.choice([29.0, 79.0, 199.0, 499.0, 999.0], size=n_samples, p=[0.40, 0.30, 0.15, 0.10, 0.05])
        team_seats = rng.choice([1, 3, 5, 10, 25, 50], size=n_samples, p=[0.45, 0.25, 0.15, 0.08, 0.05, 0.02])
        weekly_sessions = rng.gamma(shape=3.0, scale=4.0, size=n_samples).round(1) + 1.0
        support_tickets = rng.poisson(lam=1.2, size=n_samples)
        card_retries = rng.poisson(lam=0.4, size=n_samples)
        has_discount = rng.choice([0, 1], size=n_samples, p=[0.75, 0.25])

        # 잠재 위험률
        # 자발적 이탈 위험: 세션·좌석이 적고 문의·할인이 많을수록 증가
        vol_risk = (
            0.003
            - 0.00015 * np.log1p(weekly_sessions)
            - 0.00020 * np.log1p(team_seats)
            + 0.00080 * support_tickets
            + 0.00050 * has_discount
        )
        vol_risk = np.clip(vol_risk, 0.0005, 0.05)

        # 비자발적 결제 실패 위험: 카드 재시도 증가와 팀 좌석 감소에 큰 영향
        inv_risk = 0.001 + 0.0040 * card_retries + 0.0003 * (mrr > 100).astype(float) - 0.00015 * np.log1p(team_seats)
        inv_risk = np.clip(inv_risk, 0.0002, 0.04)

        # 이용 정지 위험: 기본 발생률은 낮고 API·문의 이상이 크면 증가
        susp_risk = 0.0003 + 0.0002 * (support_tickets > 4).astype(float)

        # 관측 기간은 최대 365일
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
        """다중 원인 Aalen-Johansen CIF 및 원인별 Cox 회귀를 적합함"""
        data = df.copy()
        names = {**DEFAULT_EVENT_NAMES, **(event_names or {})}

        durations = data[duration_col].to_numpy(dtype=float)
        events = data[event_col].to_numpy(dtype=int)
        n_total = len(data)

        unique_events = sorted([e for e in np.unique(events) if e != 0])
        censored_count = int(np.sum(events == 0))
        censored_pct = round((censored_count / n_total) * 100, 2)

        # 경쟁 사건 원인별 Aalen-Johansen 누적발생함수 적합
        aj_fitters: dict[int, AalenJohansenFitter] = {}
        km_fitters: dict[int, KaplanMeierFitter] = {}
        cause_summaries: dict[int, CauseSummary] = {}

        # 기준 CIF 시간축에 사용할 전체 사건 시점 수집
        all_event_times = sorted(np.unique(np.concatenate(([0.0], durations))))
        timeline_df = pd.DataFrame({"time": all_event_times})

        for cause_id in unique_events:
            c_name = names.get(cause_id, f"Cause {cause_id}")
            count = int(np.sum(events == cause_id))
            pct = round((count / n_total) * 100, 2)

            # Aalen-Johansen 누적발생함수
            aj = AalenJohansenFitter(calculate_variance=True)
            import warnings

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=Warning, module="lifelines")
                aj.fit(durations, events, event_of_interest=cause_id)
            aj_fitters[cause_id] = aj

            # 단순 Kaplan-Meier (다른 원인은 일반 우측 중도절단으로 처리)
            km = KaplanMeierFitter()
            km.fit(durations, event_observed=(events == cause_id).astype(int))
            km_fitters[cause_id] = km

            # 주요 시점별 CIF·단순 KM 값 추출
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

            # 기준 시간축에 맞춰 보간
            timeline_vals = [cls._query_step_function(cif_series, t) for t in all_event_times]
            timeline_df[f"cif_{cause_id}_{c_name.lower().replace(' ', '_')}"] = timeline_vals

        # 누적 발생률 합계
        cif_cols = [c for c in timeline_df.columns if c.startswith("cif_")]
        timeline_df["cif_total_all_causes"] = timeline_df[cif_cols].sum(axis=1)

        # 사건별 원인 특이 Cox 비례위험 모형 적합
        cox_results: dict[int, CauseHazardRatio] = {}
        if covariates is not None and len(covariates) > 0:
            for cause_id in unique_events:
                c_name = names.get(cause_id, f"Cause {cause_id}")
                cols_to_use = [duration_col] + list(covariates)
                cox_df = data[cols_to_use].copy()
                # 목표값: 해당 원인이면 1, 중도절단 또는 다른 원인이면 0
                cox_df["event_target"] = (events == cause_id).astype(int)

                # 특이행렬을 막기 위해 상수 열 제거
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

        # 주요 시점 비교표 구성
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

        # 전략적 분석 결과 생성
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
        """시각 t에서 우연속 계단 함수 값을 찾음"""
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

        # 경쟁 위험 편향의 최댓값 확인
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

        # 원인별 위험 요인 강조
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
