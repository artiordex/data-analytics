# =============================================================================
# 파일명: _funnel_counts.py
# 경로: src/data_analytics/_funnel_counts.py
# 목적: 퍼널 이벤트 로그에서 단계별 고유 사용자 수를 공통 계산함
# 작성자: AI전략팀
# 작성일: 2026-11-29
# 수정일: 2026-11-29
# =============================================================================

"""퍼널 단계별 사용자 수 집계의 내부 공통 규칙"""

from __future__ import annotations

import pandas as pd


def unique_users_by_stage(
    df: pd.DataFrame,
    stage_col: str,
    stage_order: list[str],
    user_col: str,
) -> list[tuple[str, int]]:
    """요청된 순서에 따라 단계별 고유 사용자 수를 반환함

    미관측 단계는 0명이며 결측 사용자 ID는 제외하고 빈 문자열 ID는 고유값으로 셈함
    중복 단계 레이블은 결과 목록에도 반복함
    """
    return [
        (stage, df[df[stage_col] == stage][user_col].nunique())
        for stage in stage_order
    ]
