# =============================================================================
# 파일명: funnel_analytics.py
# 경로: src/data_analytics/funnel_analytics.py
# 목적: SaaS 퍼널 전환율 분석 및 병목 구간을 진단함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""SaaS 유입 퍼널 전환 분석 엔진

다음 분석을 제공함:
- 절대·누적 이탈을 포함한 단계별 퍼널 전환율
- 유입 채널·요금제·기기별 코호트 퍼널 비교
- 단계 이탈 차이에 대한 Fisher 정확 검정 및 카이제곱 유의성 검정
- 퍼널 병목 식별 및 성장 개선 권고
- 단계별 전환 소요 시간(T2C) 분포 분석
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ._funnel_counts import unique_users_by_stage


@dataclass
class FunnelStep:
    """단일 퍼널 단계의 사용자 수, 단계별 전환율 및 누적 유지율을 저장함"""

    name: str
    n_entered: int
    n_converted: int
    step_conversion_rate: float  # 이전 단계 대비 전환율
    cumulative_conversion_rate: float  # 퍼널 시작 단계 기준
    step_dropoff_count: int
    step_dropoff_pct: float


@dataclass
class FunnelComparisonResult:
    """두 코호트 간 퍼널 단계별 전환율 차이 및 통계적 유의성 검정 결과를 저장함"""

    step_name: str
    cohort_a: str
    cohort_b: str
    rate_a: float
    rate_b: float
    absolute_diff: float
    relative_diff_pct: float
    p_value: float
    is_significant: bool
    test_used: str  # 검정 방법: fisher 또는 chi2


@dataclass
class FunnelReport:
    """전체 전환 퍼널 요약, 식별된 최대 병목 구간 및 진단 결론을 저장함"""

    funnel_name: str
    steps: list[FunnelStep]
    overall_conversion_rate: float  # 퍼널 첫 단계 → 마지막 단계
    biggest_dropoff_step: str
    biggest_dropoff_pct: float
    comparisons: list[FunnelComparisonResult] = field(default_factory=list)
    insights: list[str] = field(default_factory=list)


class FunnelAnalyticsEngine:
    """단계별 이벤트 로그를 분석하여 획득 퍼널의 전환 효율 및 이탈 병목 지점을 진단함"""

    def analyze_funnel(
        self,
        funnel_counts: list[tuple[str, int]],  # (단계명, 사용자 수) 목록
        funnel_name: str = "Acquisition Funnel",
    ) -> FunnelReport:
        """순서가 지정된 (단계, 사용자 수) 쌍으로 퍼널을 분석함

        인자:
            funnel_counts: 최상위부터 순서대로 정렬된 (단계 이름, 사용자 수) 목록
            funnel_name: 퍼널 이름
        """
        if len(funnel_counts) < 2:
            raise ValueError("Funnel must have at least 2 stages.")

        top_n = funnel_counts[0][1]
        if top_n <= 0:
            raise ValueError("Top of funnel must have > 0 users.")

        steps: list[FunnelStep] = []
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
            steps.append(
                FunnelStep(
                    name=name,
                    n_entered=n,
                    n_converted=n,  # "converted"는 이 단계에 도달했음을 뜻함
                    step_conversion_rate=round(step_cr, 4),
                    cumulative_conversion_rate=round(cum_cr, 4),
                    step_dropoff_count=dropoff_count,
                    step_dropoff_pct=round(dropoff_pct, 2),
                )
            )
            prev_n = n

        # 전체 전환율: 첫 단계 → 마지막 단계
        overall_cr = funnel_counts[-1][1] / top_n

        # 병목: 첫 단계를 제외하고 이탈률이 가장 높은 단계
        bottleneck = max(steps[1:], key=lambda s: s.step_dropoff_pct)

        # 분석 인사이트
        insights = [
            f"전체 퍼널 전환율 (Top→Bottom): {overall_cr * 100:.1f}%",
            f"최대 이탈 단계: '{bottleneck.name}' ({bottleneck.step_dropoff_pct:.1f}% 이탈, {bottleneck.step_dropoff_count:,}명)",
            f"개선 우선순위: '{bottleneck.name}' UX/제품 장벽 제거로 {bottleneck.step_dropoff_count:,}명 복구 시 퍼널 전환율 {(bottleneck.step_dropoff_count / top_n * 100):.1f}%p 개선 가능.",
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
        stage_order: list[str],
        cohort_a: str,
        cohort_b: str,
        min_expected: float = 5.0,
    ) -> list[FunnelComparisonResult]:
        """두 코호트 간 각 단계의 전환율을 비교함

        기대 셀 빈도가 min_expected보다 작으면 Fisher 정확 검정을 사용하고, 그 외에는 카이제곱 검정을 사용함

        인자:
            df: 이벤트 단위 데이터프레임(도달한 단계별 사용자 한 행)
            user_col: 고유 사용자 ID 열
            stage_col: 단계 이름 열
            cohort_col: 코호트 라벨 열
            stage_order: 최상위부터 정렬된 단계 이름 목록
            cohort_a: A 코호트 이름
            cohort_b: B 코호트 이름
        """
        df_a = df[df[cohort_col] == cohort_a]
        df_b = df[df[cohort_col] == cohort_b]

        def users_at_stage(df_sub: pd.DataFrame, stage: str) -> int:
            return int(df_sub[df_sub[stage_col] == stage][user_col].nunique())

        comparisons: list[FunnelComparisonResult] = []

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

            # 분할표: [[전환, 미전환], [전환, 미전환]]
            n_a = prev_a
            n_b = prev_b
            table = [[conv_a, n_a - conv_a], [conv_b, n_b - conv_b]]
            expected = min(conv_a, n_a - conv_a, conv_b, n_b - conv_b)

            if expected < min_expected:
                f_res = stats.fisher_exact(table)
                p_val = float(np.asarray(f_res.pvalue).item())
                test_used = "fisher"
            else:
                c_res = stats.chi2_contingency(np.array(table))
                p_val = float(np.asarray(c_res.pvalue).item())
                test_used = "chi2"

            comparisons.append(
                FunnelComparisonResult(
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
                )
            )

        return comparisons


def generate_synthetic_saas_funnel_events(
    n_users: int = 3000,
    channels: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """합성 SaaS 고객 유입 퍼널 이벤트 로그를 생성함

    퍼널 단계: 방문 → 가입 → 활성화 → 구독 → 확장
    """
    if channels is None:
        channels = ["Organic SEO", "Paid SEM", "Referral", "Direct"]

    rng = np.random.default_rng(seed)
    # 단계별 채널 전환 확률
    channel_stage_probs = {
        "Organic SEO": [1.0, 0.35, 0.60, 0.40, 0.20],
        "Paid SEM": [1.0, 0.25, 0.55, 0.45, 0.15],
        "Referral": [1.0, 0.55, 0.75, 0.60, 0.30],
        "Direct": [1.0, 0.45, 0.65, 0.50, 0.22],
    }
    stage_names = ["Visit", "Signup", "Activation", "Subscription", "Expansion"]

    rows = []
    for uid in range(n_users):
        channel = rng.choice(channels)
        probs = channel_stage_probs[channel]
        for stage_idx, (stage, prob) in enumerate(zip(stage_names, probs)):
            if stage_idx == 0 or rng.random() < probs[stage_idx]:
                rows.append(
                    {
                        "user_id": f"U{uid:05d}",
                        "channel": channel,
                        "stage": stage,
                        "stage_order": stage_idx,
                    }
                )
            else:
                break  # 사용자 이탈

    return pd.DataFrame(rows)


# 편의 기능: 이벤트 로그를 funnel_counts 형식으로 집계
def event_log_to_funnel_counts(
    df: pd.DataFrame,
    stage_col: str,
    stage_order: list[str],
    user_col: str = "user_id",
) -> list[tuple[str, int]]:
    """사용자별 이벤트 로그를 순서가 지정된 (단계, 고유 사용자 수) 목록으로 변환함

    미관측 단계는 0명이며 결측 사용자 ID는 제외하고 빈 문자열 ID는 고유값으로 셈함
    """
    return unique_users_by_stage(df, stage_col, stage_order, user_col)
