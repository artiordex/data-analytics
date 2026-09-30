# =============================================================================
# 파일명: churn_alert.py
# 경로: src/data_analytics/churn_alert.py
# 목적: B2B SaaS 고객 건강도 채점 및 조기 이탈 경보를 생성함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""B2B SaaS Customer Health Scoring & Churn Early Warning Engine.

Implements multi-factor behavioral health indices, involuntary & voluntary churn
probability estimation, revenue-at-risk triage, and automated prescriptive playbooks
for Customer Success and Account Management teams.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


class HealthTier(enum.StrEnum):
    """고객 건강도 등급(HEALTHY, MONITOR, AT_RISK, CRITICAL)을 정의하는 열거형 클래스임."""
    HEALTHY = "HEALTHY"
    MONITOR = "MONITOR"
    AT_RISK = "AT_RISK"
    CRITICAL = "CRITICAL"


@dataclass
class FactorScore:
    """건강도 산출에 기여한 개별 요인별 가중치 및 점수를 저장함."""

    name: str
    weight: float
    raw_value: float
    score: float
    description: str


@dataclass
class AccountHealth:
    """단일 B2B 계정의 종합 건강도 점수, 위험 요인 및 권고 액션을 저장함."""

    account_id: str
    company_name: str
    tier: HealthTier
    health_score: float
    mrr: float
    churn_probability: float
    revenue_at_risk: float
    primary_risk_factor: str
    factor_scores: list[FactorScore] = field(default_factory=list)
    playbooks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_id": self.account_id,
            "company_name": self.company_name,
            "tier": self.tier.value,
            "health_score": round(self.health_score, 1),
            "mrr": round(self.mrr, 2),
            "churn_probability": round(self.churn_probability, 4),
            "revenue_at_risk": round(self.revenue_at_risk, 2),
            "primary_risk_factor": self.primary_risk_factor,
            "playbooks": self.playbooks,
            "factors": {f.name: round(f.score, 1) for f in self.factor_scores},
        }


@dataclass
class ChurnAlertSummary:
    """전체 포트폴리오 고객 건강도 분포 및 위험 노출 매출 요약을 저장함."""

    total_accounts: int
    total_mrr: float
    total_revenue_at_risk: float
    avg_health_score: float
    tier_distribution: dict[str, int]
    tier_mrr: dict[str, float]
    critical_queue: list[AccountHealth]
    at_risk_queue: list[AccountHealth]
    expansion_candidates: list[AccountHealth]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_accounts": self.total_accounts,
            "total_mrr": round(self.total_mrr, 2),
            "total_revenue_at_risk": round(self.total_revenue_at_risk, 2),
            "risk_pct_of_mrr": round((self.total_revenue_at_risk / max(self.total_mrr, 1.0)) * 100, 2),
            "avg_health_score": round(self.avg_health_score, 1),
            "tier_distribution": self.tier_distribution,
            "tier_mrr": {k: round(v, 2) for k, v in self.tier_mrr.items()},
            "critical_count": len(self.critical_queue),
            "at_risk_count": len(self.at_risk_queue),
            "expansion_count": len(self.expansion_candidates),
        }


class ChurnEarlyWarningEngine:
    """다차원 사용 패턴 및 재무 지표를 결합하여 B2B SaaS 고객 이탈 조기 경보를 발행함."""

    DEFAULT_WEIGHTS = {
        "activity_velocity": 0.25,
        "seat_utilization": 0.20,
        "feature_adoption": 0.20,
        "support_friction": 0.15,
        "billing_health": 0.20,
    }

    def __init__(self, weights: dict[str, float] | None = None):
        raw_weights = weights or self.DEFAULT_WEIGHTS.copy()
        total_w = sum(raw_weights.values())
        self.weights = {k: v / total_w for k, v in raw_weights.items()}

    def _score_activity_velocity(self, wow_change: float) -> tuple[float, str]:
        """Score activity velocity based on Week-over-Week usage delta."""
        if wow_change >= 0.15:
            return 100.0, f"Rapid growth (+{wow_change * 100:.1f}% WoW sessions)"
        elif wow_change >= 0.0:
            return 85.0, f"Stable activity (+{wow_change * 100:.1f}% WoW sessions)"
        elif wow_change >= -0.15:
            return 65.0, f"Mild dip ({wow_change * 100:.1f}% WoW sessions)"
        elif wow_change >= -0.35:
            return 40.0, f"Significant drop ({wow_change * 100:.1f}% WoW sessions)"
        else:
            return 15.0, f"Critical activity cliff ({wow_change * 100:.1f}% WoW sessions)"

    def _score_seat_utilization(self, active_seats: int, total_seats: int) -> tuple[float, str]:
        """Score license utilization."""
        if total_seats <= 0:
            return 50.0, "Undefined seat capacity"
        utilization = active_seats / total_seats
        if utilization >= 0.85:
            return 100.0, f"High utilization ({utilization * 100:.0f}%, {active_seats}/{total_seats})"
        elif utilization >= 0.65:
            return 80.0, f"Optimal utilization ({utilization * 100:.0f}%, {active_seats}/{total_seats})"
        elif utilization >= 0.45:
            return 50.0, f"Underutilized licenses ({utilization * 100:.0f}%, {active_seats}/{total_seats})"
        else:
            return 20.0, f"Severe shelfware risk ({utilization * 100:.0f}%, {active_seats}/{total_seats})"

    def _score_feature_adoption(self, adopted_count: int, total_features: int) -> tuple[float, str]:
        """Score feature adoption breadth across key stickiness drivers."""
        if total_features <= 0:
            return 50.0, "No tracked feature checklist"
        ratio = adopted_count / total_features
        if ratio >= 0.75:
            return 100.0, f"Broad stickiness ({adopted_count}/{total_features} core features)"
        elif ratio >= 0.50:
            return 75.0, f"Moderate adoption ({adopted_count}/{total_features} core features)"
        elif ratio >= 0.30:
            return 45.0, f"Shallow adoption ({adopted_count}/{total_features} core features)"
        else:
            return 20.0, f"Unactivated account ({adopted_count}/{total_features} core features)"

    def _score_support_friction(self, open_tickets: int, avg_csat: float) -> tuple[float, str]:
        """Score customer service friction and sentiment."""
        if open_tickets == 0:
            return 100.0, "Zero open tickets; smooth operations"
        elif open_tickets == 1:
            base = 75.0 if avg_csat >= 4.0 else 55.0
            return base, f"1 open ticket (CSAT: {avg_csat:.1f}/5.0)"
        elif open_tickets == 2:
            base = 50.0 if avg_csat >= 4.0 else 35.0
            return base, f"2 open tickets (CSAT: {avg_csat:.1f}/5.0)"
        else:
            return 15.0, f"Severe support escalation ({open_tickets} open tickets, CSAT: {avg_csat:.1f})"

    def _score_billing_health(self, failed_retries: int) -> tuple[float, str]:
        """Score payment health and involuntary dunning risk."""
        if failed_retries == 0:
            return 100.0, "Clean billing history; 0 failed payment retries"
        elif failed_retries == 1:
            return 50.0, "1 failed payment retry (early dunning)"
        elif failed_retries == 2:
            return 25.0, "2 failed payment retries (imminent suspension)"
        else:
            return 0.0, f"{failed_retries} failed retries (high involuntary churn risk)"

    def evaluate_account(self, row: pd.Series | dict[str, Any]) -> AccountHealth:
        """Evaluate a single customer account record."""
        def _get_float(key: str, default: float = 0.0) -> float:
            val = row.get(key, default)
            return default if val is None or pd.isna(val) else float(val)

        def _get_int(key: str, default: int = 0) -> int:
            val = row.get(key, default)
            return default if val is None or pd.isna(val) else int(val)

        account_id = str(row.get("account_id", "ACC-UNKNOWN"))
        company_name = str(row.get("company_name", account_id))
        mrr = _get_float("mrr", 0.0)

        # 1. Activity Velocity
        wow_change = _get_float("wow_activity_change", 0.0)
        act_score, act_desc = self._score_activity_velocity(wow_change)

        # 2. Seat Utilization
        active_seats = _get_int("active_seats", 1)
        contracted_seats = _get_int("contracted_seats", 1)
        seat_score, seat_desc = self._score_seat_utilization(active_seats, contracted_seats)

        # 3. Feature Adoption
        adopted_feat = _get_int("adopted_features", 1)
        total_feat = _get_int("total_features", 5)
        feat_score, feat_desc = self._score_feature_adoption(adopted_feat, total_feat)

        # 4. Support Friction
        open_tickets = _get_int("open_tickets", 0)
        avg_csat = _get_float("avg_csat", 5.0)
        supp_score, supp_desc = self._score_support_friction(open_tickets, avg_csat)

        # 5. Billing Health
        failed_retries = _get_int("failed_payment_retries", 0)
        bill_score, bill_desc = self._score_billing_health(failed_retries)

        factors = [
            FactorScore("activity_velocity", self.weights["activity_velocity"], wow_change, act_score, act_desc),
            FactorScore(
                "seat_utilization",
                self.weights["seat_utilization"],
                active_seats / max(contracted_seats, 1),
                seat_score,
                seat_desc,
            ),
            FactorScore(
                "feature_adoption",
                self.weights["feature_adoption"],
                adopted_feat / max(total_feat, 1),
                feat_score,
                feat_desc,
            ),
            FactorScore(
                "support_friction", self.weights["support_friction"], float(open_tickets), supp_score, supp_desc
            ),
            FactorScore("billing_health", self.weights["billing_health"], float(failed_retries), bill_score, bill_desc),
        ]

        # Composite score
        health_score = sum(f.score * f.weight for f in factors)
        health_score = max(0.0, min(100.0, health_score))

        # Tiers
        if health_score >= 80.0:
            tier = HealthTier.HEALTHY
        elif health_score >= 65.0:
            tier = HealthTier.MONITOR
        elif health_score >= 45.0:
            tier = HealthTier.AT_RISK
        else:
            tier = HealthTier.CRITICAL

        # Calibrated churn probability: logistic sigmoid centered at 50
        churn_prob = 1.0 / (1.0 + np.exp((health_score - 50.0) / 10.0))
        revenue_at_risk = mrr * churn_prob

        # Find primary risk factor (lowest score among weighted factors)
        min_factor = min(factors, key=lambda f: f.score)
        primary_risk = min_factor.name if min_factor.score < 70.0 else "none"

        # Generate prescriptive playbooks
        playbooks: list[str] = []
        if failed_retries > 0:
            playbooks.append(
                f"[DUNNING_RECOVERY] Trigger smart retry schedule; display in-app card update banner for {failed_retries} failed charge(s)."
            )
        if (active_seats / max(contracted_seats, 1)) < 0.50:
            playbooks.append(
                "[SEAT_UTILIZATION] Launch 'Invite Teammate' sequence; schedule CSM license rightsizing call before renewal."
            )
        if wow_change <= -0.25:
            playbooks.append(
                f"[RE-ENGAGEMENT_BLITZ] WoW activity collapsed by {abs(wow_change * 100):.0f}%. Reach out to executive sponsor; offer workflow optimization."
            )
        if open_tickets >= 2 or (open_tickets >= 1 and avg_csat < 3.5):
            playbooks.append(
                f"[ESCALATION_MANAGEMENT] Account has {open_tickets} open tickets with low CSAT ({avg_csat:.1f}). Escalate to Engineering Lead."
            )
        if (adopted_feat / max(total_feat, 1)) < 0.40:
            playbooks.append(
                "[FEATURE_ACTIVATION] Core stickiness low. Trigger guided product walkthroughs for Integrations and Analytics export."
            )
        if tier == HealthTier.HEALTHY and (active_seats / max(contracted_seats, 1)) >= 0.85:
            playbooks.append(
                "[EXPANSION_UPSELL] High seat saturation and healthy engagement. Signal AE to pitch Enterprise tier upgrade."
            )

        if not playbooks:
            playbooks.append("[STANDARD_MONITORING] Maintain bi-weekly automated health polling.")

        return AccountHealth(
            account_id=account_id,
            company_name=company_name,
            tier=tier,
            health_score=health_score,
            mrr=mrr,
            churn_probability=churn_prob,
            revenue_at_risk=revenue_at_risk,
            primary_risk_factor=primary_risk,
            factor_scores=factors,
            playbooks=playbooks,
        )

    def analyze_portfolio(self, df: pd.DataFrame) -> ChurnAlertSummary:
        """Run triage over an entire portfolio of customer accounts."""
        evaluated: list[AccountHealth] = []
        for _, row in df.iterrows():
            evaluated.append(self.evaluate_account(row))

        total_accounts = len(evaluated)
        total_mrr = sum(a.mrr for a in evaluated)
        total_revenue_at_risk = sum(a.revenue_at_risk for a in evaluated)
        avg_health = np.mean([a.health_score for a in evaluated]) if evaluated else 0.0

        tier_dist = {tier.value: 0 for tier in HealthTier}
        tier_mrr = {tier.value: 0.0 for tier in HealthTier}
        for a in evaluated:
            tier_dist[a.tier.value] += 1
            tier_mrr[a.tier.value] += a.mrr

        critical_queue = [a for a in evaluated if a.tier == HealthTier.CRITICAL]
        at_risk_queue = [a for a in evaluated if a.tier == HealthTier.AT_RISK]
        expansion_queue = [
            a for a in evaluated if a.tier == HealthTier.HEALTHY and any("[EXPANSION_UPSELL]" in p for p in a.playbooks)
        ]

        # Sort priority queues by revenue at risk descending
        critical_queue.sort(key=lambda a: a.revenue_at_risk, reverse=True)
        at_risk_queue.sort(key=lambda a: a.revenue_at_risk, reverse=True)
        expansion_queue.sort(key=lambda a: a.mrr, reverse=True)

        return ChurnAlertSummary(
            total_accounts=total_accounts,
            total_mrr=total_mrr,
            total_revenue_at_risk=total_revenue_at_risk,
            avg_health_score=float(avg_health),
            tier_distribution=tier_dist,
            tier_mrr=tier_mrr,
            critical_queue=critical_queue,
            at_risk_queue=at_risk_queue,
            expansion_candidates=expansion_queue,
        )


def generate_synthetic_b2b_accounts(n_accounts: int = 60, seed: int = 42) -> pd.DataFrame:
    """Generate realistic B2B SaaS accounts with varied behavioral metrics."""
    rng = np.random.default_rng(seed)

    company_prefixes = [
        "Acro",
        "Omni",
        "Hyper",
        "Nova",
        "Cyber",
        "Data",
        "Cloud",
        "Apex",
        "Vortex",
        "Meta",
        "Synapse",
        "Pulse",
        "Stratum",
        "Sol",
        "Aura",
        "Prime",
        "Quantum",
        "Nexus",
    ]
    company_suffixes = ["Tech", "Labs", "AI", "Analytics", "Networks", "Solutions", "Dynamics", "Systems", "Corp"]

    tiers = ["Starter", "Growth", "Scale", "Enterprise"]
    tier_weights = [0.40, 0.35, 0.15, 0.10]

    rows = []
    for i in range(1, n_accounts + 1):
        c_name = f"{rng.choice(company_prefixes)} {rng.choice(company_suffixes)} {i}"
        plan = rng.choice(tiers, p=tier_weights)

        if plan == "Starter":
            mrr = rng.uniform(49.0, 199.0)
            contracted_seats = rng.integers(1, 6)
        elif plan == "Growth":
            mrr = rng.uniform(299.0, 999.0)
            contracted_seats = rng.integers(5, 21)
        elif plan == "Scale":
            mrr = rng.uniform(1200.0, 3500.0)
            contracted_seats = rng.integers(20, 81)
        else:  # Enterprise
            mrr = rng.uniform(4000.0, 15000.0)
            contracted_seats = rng.integers(80, 301)

        # Usage and behavior
        # Inject ~15% critical/at-risk anomalies
        is_struggling = rng.random() < 0.18
        if is_struggling:
            wow_activity_change = rng.uniform(-0.60, -0.20)
            seat_util_ratio = rng.uniform(0.15, 0.45)
            adopted_features = rng.integers(1, 3)
            open_tickets = rng.choice([1, 2, 3, 4], p=[0.3, 0.3, 0.25, 0.15])
            avg_csat = rng.uniform(1.8, 3.4)
            failed_retries = rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1])
        else:
            wow_activity_change = rng.uniform(-0.10, 0.35)
            seat_util_ratio = rng.uniform(0.60, 1.0)
            adopted_features = rng.integers(3, 6)
            open_tickets = rng.choice([0, 1], p=[0.85, 0.15])
            avg_csat = rng.uniform(4.0, 5.0)
            failed_retries = 0

        active_seats = max(1, int(round(contracted_seats * seat_util_ratio)))
        active_seats = min(active_seats, contracted_seats)

        rows.append(
            {
                "account_id": f"ACC-{i:04d}",
                "company_name": c_name,
                "plan_tier": plan,
                "mrr": round(mrr, 2),
                "contracted_seats": contracted_seats,
                "active_seats": active_seats,
                "wow_activity_change": round(wow_activity_change, 3),
                "adopted_features": adopted_features,
                "total_features": 5,
                "open_tickets": open_tickets,
                "avg_csat": round(avg_csat, 2),
                "failed_payment_retries": failed_retries,
            }
        )

    return pd.DataFrame(rows)
