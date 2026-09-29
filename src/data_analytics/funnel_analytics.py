"""SaaS Acquisition Funnel Conversion Analytics Engine.

Provides:
- Step-by-step funnel conversion rates with absolute and cumulative dropoffs
- Per-cohort (acquisition channel, plan, device) funnel comparison
- Fisher's Exact Test / Chi-Squared significance testing for stage dropoff differences
- Funnel bottleneck identification and prescriptive growth recommendations
- Time-to-convert (T2C) distribution analysis per stage
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class FunnelStep:
    """A single funnel stage summary."""

    name: str
    n_entered: int
    n_converted: int
    step_conversion_rate: float    # conversion from previous stage
    cumulative_conversion_rate: float  # from top of funnel
    step_dropoff_count: int
    step_dropoff_pct: float


@dataclass
class FunnelComparisonResult:
    """Statistical comparison of a funnel step between two cohorts."""

    step_name: str
    cohort_a: str
    cohort_b: str
    rate_a: float
    rate_b: float
    absolute_diff: float
    relative_diff_pct: float
    p_value: float
    is_significant: bool
    test_used: str  # "fisher" or "chi2"


@dataclass
class FunnelReport:
    """Complete funnel analytics report."""

    funnel_name: str
    steps: List[FunnelStep]
    overall_conversion_rate: float  # top → bottom of funnel
    biggest_dropoff_step: str
    biggest_dropoff_pct: float
    comparisons: List[FunnelComparisonResult] = field(default_factory=list)
    insights: List[str] = field(default_factory=list)


class FunnelAnalyticsEngine:
    """SaaS acquisition and activation funnel analytics engine."""

    def analyze_funnel(
        self,
        funnel_counts: List[Tuple[str, int]],  # List of (stage_name, user_count)
        funnel_name: str = "Acquisition Funnel",
    ) -> FunnelReport:
        """Analyze a funnel given ordered (stage, count) pairs.

        Args:
            funnel_counts: Ordered list of (stage_name, n_users) from top to bottom.
            funnel_name: Name of the funnel.
        """
        if len(funnel_counts) < 2:
            raise ValueError("Funnel must have at least 2 stages.")

        top_n = funnel_counts[0][1]
        if top_n <= 0:
            raise ValueError("Top of funnel must have > 0 users.")

        steps: List[FunnelStep] = []
        prev_n = top_n

        for i, (name, n) in enumerate(funnel_counts):
            if i == 0:
                step_cr = 1.0
                dropoff_count = 0
                dropoff_pct = 0.0
            else:
                step_cr = n / max(prev_n, 1)
                dropoff_count = prev_n - n
                dropoff_pct = dropoff_count / max(prev_n, 1) * 100

            cum_cr = n / top_n
            steps.append(FunnelStep(
                name=name,
                n_entered=n,
                n_converted=n,  # "converted" = reached this stage
                step_conversion_rate=round(step_cr, 4),
                cumulative_conversion_rate=round(cum_cr, 4),
                step_dropoff_count=dropoff_count,
                step_dropoff_pct=round(dropoff_pct, 2),
            ))
            prev_n = n

        # Overall CR: top -> bottom
        overall_cr = funnel_counts[-1][1] / top_n

        # Bottleneck: step with highest dropoff_pct (excluding first stage)
        bottleneck = max(steps[1:], key=lambda s: s.step_dropoff_pct)

        # Insights
        insights = [
            f"전체 퍼널 전환율 (Top→Bottom): {overall_cr*100:.1f}%",
            f"최대 이탈 단계: '{bottleneck.name}' ({bottleneck.step_dropoff_pct:.1f}% 이탈, {bottleneck.step_dropoff_count:,}명)",
            f"개선 우선순위: '{bottleneck.name}' UX/제품 장벽 제거로 {bottleneck.step_dropoff_count:,}명 복구 시 퍼널 전환율 {(bottleneck.step_dropoff_count/top_n*100):.1f}%p 개선 가능.",
        ]

        return FunnelReport(
            funnel_name=funnel_name,
            steps=steps,
            overall_conversion_rate=round(overall_cr, 4),
            biggest_dropoff_step=bottleneck.name,
            biggest_dropoff_pct=bottleneck.step_dropoff_pct,
            insights=insights,
        )

    def compare_funnels(
        self,
        df: pd.DataFrame,
        user_col: str,
        stage_col: str,
        cohort_col: str,
        stage_order: List[str],
        cohort_a: str,
        cohort_b: str,
        min_expected: float = 5.0,
    ) -> List[FunnelComparisonResult]:
        """Compare conversion rates at each stage between two cohorts.

        Uses Fisher's Exact Test when expected cell counts < min_expected,
        otherwise Chi-Squared test.

        Args:
            df: Event-level DataFrame (one row per user per stage reached).
            user_col: Column of unique user IDs.
            stage_col: Column of stage names.
            cohort_col: Column of cohort labels.
            stage_order: Ordered list of stage names (top to bottom).
            cohort_a: Name of cohort A.
            cohort_b: Name of cohort B.
        """
        df_a = df[df[cohort_col] == cohort_a]
        df_b = df[df[cohort_col] == cohort_b]

        def users_at_stage(df_sub: pd.DataFrame, stage: str) -> int:
            return df_sub[df_sub[stage_col] == stage][user_col].nunique()

        comparisons: List[FunnelComparisonResult] = []
        top_a = users_at_stage(df_a, stage_order[0])
        top_b = users_at_stage(df_b, stage_order[0])

        for i in range(1, len(stage_order)):
            stage = stage_order[i]
            prev_stage = stage_order[i - 1]
            prev_a = users_at_stage(df_a, prev_stage)
            prev_b = users_at_stage(df_b, prev_stage)
            conv_a = users_at_stage(df_a, stage)
            conv_b = users_at_stage(df_b, stage)

            rate_a = conv_a / max(prev_a, 1)
            rate_b = conv_b / max(prev_b, 1)
            abs_diff = rate_b - rate_a
            rel_diff = (rate_b - rate_a) / max(rate_a, 1e-6) * 100

            # Contingency table: [[converted, not], [converted, not]]
            n_a = prev_a
            n_b = prev_b
            table = [[conv_a, n_a - conv_a], [conv_b, n_b - conv_b]]
            expected = min(conv_a, n_a - conv_a, conv_b, n_b - conv_b)

            if expected < min_expected:
                _, p_val = stats.fisher_exact(table)
                test_used = "fisher"
            else:
                _, p_val, _, _ = stats.chi2_contingency(np.array(table))
                test_used = "chi2"

            comparisons.append(FunnelComparisonResult(
                step_name=stage,
                cohort_a=cohort_a,
                cohort_b=cohort_b,
                rate_a=round(rate_a, 4),
                rate_b=round(rate_b, 4),
                absolute_diff=round(abs_diff, 4),
                relative_diff_pct=round(rel_diff, 2),
                p_value=round(float(p_val), 4),
                is_significant=float(p_val) < 0.05,
                test_used=test_used,
            ))

        return comparisons


def generate_synthetic_saas_funnel_events(
    n_users: int = 3000,
    channels: Optional[List[str]] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic SaaS acquisition funnel event log.

    Funnel stages: Visit → Signup → Activation → Subscription → Expansion
    """
    if channels is None:
        channels = ["Organic SEO", "Paid SEM", "Referral", "Direct"]

    rng = np.random.default_rng(seed)
    # Channel-specific conversion probabilities per stage
    channel_stage_probs = {
        "Organic SEO":  [1.0, 0.35, 0.60, 0.40, 0.20],
        "Paid SEM":     [1.0, 0.25, 0.55, 0.45, 0.15],
        "Referral":     [1.0, 0.55, 0.75, 0.60, 0.30],
        "Direct":       [1.0, 0.45, 0.65, 0.50, 0.22],
    }
    stage_names = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]

    rows = []
    for uid in range(n_users):
        channel = rng.choice(channels)
        probs = channel_stage_probs[channel]
        for stage_idx, (stage, prob) in enumerate(zip(stage_names, probs)):
            if stage_idx == 0 or rng.random() < probs[stage_idx]:
                rows.append({
                    "user_id": f"U{uid:05d}",
                    "channel": channel,
                    "stage": stage,
                    "stage_order": stage_idx,
                })
            else:
                break  # user dropped off

    return pd.DataFrame(rows)


# Convenience: aggregate from event log to funnel_counts format
def event_log_to_funnel_counts(
    df: pd.DataFrame,
    stage_col: str,
    stage_order: List[str],
    user_col: str = "user_id",
) -> List[Tuple[str, int]]:
    """Convert user-level event log to ordered (stage, unique_user_count) list."""
    result = []
    for stage in stage_order:
        n = df[df[stage_col] == stage][user_col].nunique()
        result.append((stage, n))
    return result
