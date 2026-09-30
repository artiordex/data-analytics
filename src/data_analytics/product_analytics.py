# =============================================================================
# 파일명: product_analytics.py
# 경로: src/data_analytics/product_analytics.py
# 목적: 제품 고착도(DAU/MAU) 및 기능 채택률을 분석함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Product Analytics & User Engagement Engine.

Core product usage intelligence:
- DAU/MAU Stickiness ratio (engagement index)
- Feature adoption S-curve fitting per feature
- Session depth analysis: pages/events per session distribution
- Power User segmentation: L28, L7, casual vs. core vs. power cohorts
- Engagement decay: half-life of initial activation cohort
- Product Health Score: composite metric across DAU/MAU, depth, breadth, retention
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize


@dataclass
class StickinessMetrics:
    """DAU, WAU, MAU 기반 사용자 제품 고착도 지표를 저장함."""

    avg_dau: float
    avg_wau: float
    avg_mau: float
    dau_mau_ratio: float  # 0-1; higher = stickier; >0.20 = good SaaS
    dau_wau_ratio: float
    stickiness_rating: str  # "Habit-forming", "Engaging", "Casual", "Sticky but sparse"


@dataclass
class FeatureAdoptionCurve:
    """S-곡선 로지스틱 모형 기반 개별 기능 채택률 추세를 저장함."""

    feature_name: str
    n_users_total: int
    n_adopted: int
    adoption_rate: float
    # Fitted logistic S-curve: saturation, growth_rate, midpoint
    saturation: float
    growth_rate: float
    midpoint_day: float
    r_squared: float
    days_to_50pct: float
    days_to_80pct: float


@dataclass
class PowerUserSegment:
    """사용 빈도 기반 파워 유저 세그먼트 분포를 저장함."""

    segment_name: str  # "Lurker", "Casual", "Core", "Power"
    n_users: int
    pct_of_users: float
    avg_sessions_l28: float
    avg_events_per_session: float
    avg_features_used: float
    revenue_contribution_pct: float | None = None


@dataclass
class ProductHealthScore:
    """고착도, 채택률, 리텐션을 종합한 제품 건강도 점수(0-100)를 저장함."""

    overall_score: float
    stickiness_score: float
    depth_score: float
    breadth_score: float
    retention_score: float
    rating: str  # "World-Class", "Strong", "Developing", "At-Risk"
    component_weights: dict[str, float] = field(default_factory=dict)


@dataclass
class ProductAnalyticsReport:
    """제품 사용성, 기능별 채택 곡선 및 유저 참여도 종합 리포트를 저장함."""

    stickiness: StickinessMetrics
    feature_adoption: list[FeatureAdoptionCurve]
    power_user_segments: list[PowerUserSegment]
    product_health: ProductHealthScore
    session_depth_stats: dict[str, float]
    insights: list[str] = field(default_factory=list)


class ProductAnalyticsEngine:
    """사용자 세션 로그를 바탕으로 기능별 채택도 및 습관 형성 지수를 분석함."""

    def compute_stickiness(
        self,
        dau_series: np.ndarray,
        wau_series: np.ndarray,
        mau_series: np.ndarray,
    ) -> StickinessMetrics:
        """Compute DAU/WAU/MAU stickiness ratios."""
        avg_dau = float(np.mean(dau_series))
        avg_wau = float(np.mean(wau_series))
        avg_mau = float(np.mean(mau_series))

        dau_mau = avg_dau / max(avg_mau, 1.0)
        dau_wau = avg_dau / max(avg_wau, 1.0)

        if dau_mau >= 0.40:
            rating = "Habit-forming (daily utility product)"
        elif dau_mau >= 0.20:
            rating = "Engaging (strong weekly habit)"
        elif dau_mau >= 0.10:
            rating = "Casual (occasional usage)"
        else:
            rating = "Low engagement (activation problem)"

        return StickinessMetrics(
            avg_dau=round(avg_dau, 1),
            avg_wau=round(avg_wau, 1),
            avg_mau=round(avg_mau, 1),
            dau_mau_ratio=round(dau_mau, 4),
            dau_wau_ratio=round(dau_wau, 4),
            stickiness_rating=rating,
        )

    def fit_feature_adoption_scurve(
        self,
        feature_name: str,
        daily_adopters_cumulative: np.ndarray,
        n_users_total: int,
    ) -> FeatureAdoptionCurve:
        """Fit logistic S-curve to cumulative feature adoption data.

        Model: A(t) = L / (1 + exp(-k * (t - t0)))
        """
        n = len(daily_adopters_cumulative)
        t = np.arange(1, n + 1, dtype=float)
        y = np.clip(daily_adopters_cumulative.astype(float), 0, n_users_total)

        L_estimate = float(y[-1]) * 1.1

        def logistic(t_arr: np.ndarray, L: float, k: float, t0: float) -> np.ndarray:
            return L / (1 + np.exp(-k * (t_arr - t0)))

        try:
            popt, _ = optimize.curve_fit(
                logistic,
                t,
                y,
                p0=[L_estimate, 0.15, n / 2],
                bounds=([0, 0.001, 0], [n_users_total * 1.5, 2.0, n * 2]),
                maxfev=3000,
            )
            L_fit, k_fit, t0_fit = popt
        except Exception:
            L_fit, k_fit, t0_fit = L_estimate, 0.10, float(n // 2)

        y_hat = logistic(t, L_fit, k_fit, t0_fit)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)

        # Time to adoption targets
        def t_at_pct(pct: float) -> float:
            target = L_fit * pct
            if target <= 0 or k_fit <= 0:
                return float("nan")
            try:
                return float(t0_fit - np.log(L_fit / target - 1) / k_fit)
            except Exception:
                return float("nan")

        t50 = t_at_pct(0.50)
        t80 = t_at_pct(0.80)
        n_adopted = int(y[-1])
        adoption_rate = n_adopted / max(n_users_total, 1)

        return FeatureAdoptionCurve(
            feature_name=feature_name,
            n_users_total=n_users_total,
            n_adopted=n_adopted,
            adoption_rate=round(adoption_rate, 4),
            saturation=round(L_fit, 0),
            growth_rate=round(k_fit, 4),
            midpoint_day=round(t0_fit, 1),
            r_squared=round(r2, 4),
            days_to_50pct=round(t50, 1) if not np.isnan(t50) else -1.0,
            days_to_80pct=round(t80, 1) if not np.isnan(t80) else -1.0,
        )

    def segment_power_users(
        self,
        user_activity_df: pd.DataFrame,
        session_col: str = "sessions_l28",
        event_col: str = "events_per_session",
        feature_col: str = "features_used",
    ) -> list[PowerUserSegment]:
        """Segment users into Lurker/Casual/Core/Power based on L28 activity.

        Thresholds (sessions_l28):
        - Lurker: 0–1 session
        - Casual: 2–6 sessions
        - Core: 7–14 sessions
        - Power: 15+ sessions
        """
        n_total = len(user_activity_df)
        thresholds = [
            ("Lurker", 0, 1),
            ("Casual", 2, 6),
            ("Core", 7, 14),
            ("Power", 15, 9999),
        ]

        segments: list[PowerUserSegment] = []
        for seg_name, lo, hi in thresholds:
            mask = (user_activity_df[session_col] >= lo) & (user_activity_df[session_col] <= hi)
            grp = user_activity_df[mask]
            n = len(grp)
            if n == 0:
                continue
            segments.append(
                PowerUserSegment(
                    segment_name=seg_name,
                    n_users=n,
                    pct_of_users=round(n / max(n_total, 1) * 100, 2),
                    avg_sessions_l28=round(float(grp[session_col].mean()), 2),
                    avg_events_per_session=round(float(grp[event_col].mean()), 2),
                    avg_features_used=round(float(grp[feature_col].mean()), 2),
                )
            )
        return segments

    def compute_product_health(
        self,
        dau_mau_ratio: float,
        avg_events_per_session: float,
        feature_adoption_rates: list[float],  # adoption rate per feature
        retention_30d: float,  # 30-day retention rate
    ) -> ProductHealthScore:
        """Compute composite product health score."""
        # Component scores (0–100 each)
        stickiness_score = min(100.0, dau_mau_ratio / 0.50 * 100)  # benchmark: 50% DAU/MAU = 100
        depth_score = min(100.0, avg_events_per_session / 20.0 * 100)  # 20 events = 100
        breadth_score = min(100.0, float(np.mean(feature_adoption_rates)) * 100) if feature_adoption_rates else 50.0
        retention_score = min(100.0, retention_30d * 100)

        weights = {"stickiness": 0.30, "depth": 0.25, "breadth": 0.20, "retention": 0.25}
        overall = (
            stickiness_score * weights["stickiness"]
            + depth_score * weights["depth"]
            + breadth_score * weights["breadth"]
            + retention_score * weights["retention"]
        )
        overall = max(0.0, min(100.0, overall))

        if overall >= 80:
            rating = "World-Class"
        elif overall >= 65:
            rating = "Strong"
        elif overall >= 45:
            rating = "Developing"
        else:
            rating = "At-Risk"

        return ProductHealthScore(
            overall_score=round(overall, 1),
            stickiness_score=round(stickiness_score, 1),
            depth_score=round(depth_score, 1),
            breadth_score=round(breadth_score, 1),
            retention_score=round(retention_score, 1),
            rating=rating,
            component_weights=weights,
        )

    def full_analysis(
        self,
        usage_df: pd.DataFrame,
        dau_series: np.ndarray,
        wau_series: np.ndarray,
        mau_series: np.ndarray,
        feature_curves: dict[str, np.ndarray] | None = None,
        n_users_total: int = 10_000,
        retention_30d: float = 0.40,
    ) -> ProductAnalyticsReport:
        """Run full product analytics pipeline."""
        stickiness = self.compute_stickiness(dau_series, wau_series, mau_series)

        # Feature adoption
        adoption_curves: list[FeatureAdoptionCurve] = []
        if feature_curves:
            for fname, cumulative in feature_curves.items():
                ac = self.fit_feature_adoption_scurve(fname, cumulative, n_users_total)
                adoption_curves.append(ac)

        # Power user segmentation
        segments = self.segment_power_users(usage_df)

        # Session depth stats
        sess_col = "events_per_session" if "events_per_session" in usage_df.columns else usage_df.columns[0]
        depth_stats = {
            "mean": round(float(usage_df[sess_col].mean()), 2),
            "median": round(float(usage_df[sess_col].median()), 2),
            "p90": round(float(usage_df[sess_col].quantile(0.90)), 2),
            "p99": round(float(usage_df[sess_col].quantile(0.99)), 2),
        }

        adoption_rates = [ac.adoption_rate for ac in adoption_curves] if adoption_curves else [0.5]
        health = self.compute_product_health(
            dau_mau_ratio=stickiness.dau_mau_ratio,
            avg_events_per_session=depth_stats["mean"],
            feature_adoption_rates=adoption_rates,
            retention_30d=retention_30d,
        )

        power_seg = next((s for s in segments if s.segment_name == "Power"), None)
        core_seg = next((s for s in segments if s.segment_name == "Core"), None)

        insights = [
            f"DAU/MAU Stickiness: {stickiness.dau_mau_ratio:.1%} → {stickiness.stickiness_rating}.",
            f"제품 건강 점수: {health.overall_score:.1f}/100 ({health.rating}).",
            f"세션 깊이: 평균 {depth_stats['mean']:.1f}개 이벤트/세션, P90: {depth_stats['p90']:.1f}개.",
            f"Power User ({power_seg.pct_of_users:.1f}%, {power_seg.n_users:,}명) → 최고 참여도: 세션 {power_seg.avg_sessions_l28:.0f}/L28."
            if power_seg
            else "Power User 세그먼트 없음.",
            f"Core User ({core_seg.pct_of_users:.1f}%) 활성화 추진 시 Power 전환 가능성 높음." if core_seg else "",
        ]
        insights = [i for i in insights if i]

        return ProductAnalyticsReport(
            stickiness=stickiness,
            feature_adoption=adoption_curves,
            power_user_segments=segments,
            product_health=health,
            session_depth_stats=depth_stats,
            insights=insights,
        )


def generate_synthetic_product_usage(
    n_users: int = 5000,
    n_days: int = 90,
    seed: int = 42,
) -> tuple:
    """Generate synthetic product usage dataset.

    Returns: (usage_df, dau_series, wau_series, mau_series, feature_curves)
    """
    rng = np.random.default_rng(seed)

    # User-level L28 activity
    sessions = rng.negative_binomial(3, 0.30, n_users)
    events_per_session = rng.negative_binomial(5, 0.25, n_users) + 1
    features_used = rng.integers(1, 7, n_users)
    usage_df = pd.DataFrame(
        {
            "user_id": [f"U{i:05d}" for i in range(n_users)],
            "sessions_l28": sessions,
            "events_per_session": events_per_session,
            "features_used": features_used,
        }
    )

    # DAU/WAU/MAU time series
    base_mau = n_users * 0.60
    mau_series = base_mau + rng.normal(0, base_mau * 0.03, n_days // 30 + 1)
    wau_series = mau_series * rng.uniform(0.55, 0.65, len(mau_series))
    dau_series = wau_series * rng.uniform(0.35, 0.45, len(mau_series))

    # Feature adoption curves (30 days each)
    n_feat_days = 30
    feature_names = ["Dashboard", "API Integration", "Custom Reports", "Team Collaboration", "Webhooks"]
    feature_curves = {}
    saturations = [0.75, 0.40, 0.55, 0.80, 0.30]
    for feat, sat in zip(feature_names, saturations):
        t = np.arange(1, n_feat_days + 1, dtype=float)
        k = rng.uniform(0.10, 0.25)
        t0 = rng.uniform(5, 20)
        cum = sat * n_users / (1 + np.exp(-k * (t - t0)))
        cum += rng.normal(0, n_users * 0.005, n_feat_days)
        cum = np.clip(cum, 0, n_users * sat)
        cum = np.maximum.accumulate(cum)
        feature_curves[feat] = cum

    return usage_df, dau_series, wau_series, mau_series, feature_curves
