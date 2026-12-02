# =============================================================================
# 파일명: _propensity_support.py
# 경로: src/data_analytics/_propensity_support.py
# 목적: 성향점수 분포와 공통 지지 구간을 계산하고 공통 구간 표를 제공함
# 작성자: AI전략팀
# 작성일: 2026-11-29
# 수정일: 2026-11-29
# =============================================================================

"""집단별 성향점수 분포와 공통 구간을 계산하고 공통 구간 결과를 표로 제공함"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd


class PropensityCommonSupport(NamedTuple):
    """반올림 전 성향점수의 관측 범위 교집합과 집단별 포함 관측 수임

    `bounds`는 양 끝을 포함한 경계임 범위가 겹치지 않으면 `None`이며 두 건수는 0임
    """

    bounds: tuple[float, float] | None
    treated_in_interval: int
    control_in_interval: int

    def to_frame(self) -> pd.DataFrame:
        """공통 구간과 집단별 포함 관측 수를 한 행의 표로 반환함

        열은 `lower_bound`, `upper_bound`, `treated_in_interval`, `control_in_interval` 순서임
        `bounds`가 `None`이면 두 경계 열은 결측값임 포함 건수는 결과의 값을 사용함
        """
        return pd.DataFrame([build_common_support_record(self)])


def build_common_support_record(support: PropensityCommonSupport) -> dict[str, float | int | None]:
    """공통 구간 경계와 집단별 포함 관측 수를 표의 열 순서대로 반환함"""
    lower, upper = support.bounds or (None, None)
    return {
        "lower_bound": lower,
        "upper_bound": upper,
        "treated_in_interval": support.treated_in_interval,
        "control_in_interval": support.control_in_interval,
    }


def build_common_support_comparison_frame(
    before: PropensityCommonSupport | None,
    after: PropensityCommonSupport | None,
    *,
    before_stage: str,
    after_stage: str,
) -> pd.DataFrame | None:
    """두 공통 구간 진단을 단계 열이 있는 표로 반환함 한 단계의 기록이라도 없으면 `None`임"""
    if before is None or after is None:
        return None
    stages = ((before_stage, before), (after_stage, after))
    rows = [{"stage": stage, **build_common_support_record(support)} for stage, support in stages]
    return pd.DataFrame(rows)


def build_common_support_coverage_frame(
    support_frame: pd.DataFrame, *, treated_total: int, control_total: int
) -> pd.DataFrame:
    """공통 구간 표에 집단별 전체 관측 수와 포함 비율을 추가한 새 표를 반환함

    각 비율의 분모는 해당 집단의 전체 관측 수이며 0이면 비율은 결측값임
    """
    return support_frame.assign(
        treated_observed_count=treated_total,
        control_observed_count=control_total,
        treated_in_interval_rate=support_frame["treated_in_interval"].div(
            treated_total if treated_total > 0 else np.nan
        ),
        control_in_interval_rate=support_frame["control_in_interval"].div(
            control_total if control_total > 0 else np.nan
        ),
    )


def summarize_propensity_distribution(
    treated_scores: np.ndarray, control_scores: np.ndarray
) -> dict[str, list[str] | list[int] | list[float]]:
    """비어 있지 않은 두 집단의 점수를 처치군, 대조군 순서로 요약함

    관측 수는 정수로 기록하고 최솟값·사분위수·최댓값은 소수점 넷째 자리로 반올림함
    """
    groups = (treated_scores, control_scores)
    return {
        "Group": ["Treated (W=1)", "Control (W=0)"],
        "Count": [scores.size for scores in groups],
        "Min_PS": [round(float(np.min(scores)), 4) for scores in groups],
        "Q25_PS": [round(float(np.percentile(scores, 25)), 4) for scores in groups],
        "Median_PS": [round(float(np.median(scores)), 4) for scores in groups],
        "Q75_PS": [round(float(np.percentile(scores, 75)), 4) for scores in groups],
        "Max_PS": [round(float(np.max(scores)), 4) for scores in groups],
    }


def build_propensity_distribution_comparison_frame(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    before_stage: str,
    after_stage: str,
) -> pd.DataFrame:
    """두 성향점수 분포의 값과 행 순서를 보존하며 맨 앞에 단계 열을 추가함"""
    comparison = pd.concat([before, after], ignore_index=True)
    stages = [before_stage] * len(before) + [after_stage] * len(after)
    comparison.insert(0, "stage", stages)
    return comparison


def measure_propensity_common_support(
    treated_scores: np.ndarray, control_scores: np.ndarray
) -> PropensityCommonSupport:
    """비어 있지 않은 두 집단의 유한한 점수 배열에서 공통 구간과 포함 관측 수를 구함"""
    lower = max(treated_scores.min(), control_scores.min())
    upper = min(treated_scores.max(), control_scores.max())
    if lower > upper:
        return PropensityCommonSupport(bounds=None, treated_in_interval=0, control_in_interval=0)

    treated_count, control_count = (
        int(np.count_nonzero((lower <= scores) & (scores <= upper))) for scores in (treated_scores, control_scores)
    )
    return PropensityCommonSupport((float(lower), float(upper)), treated_count, control_count)
