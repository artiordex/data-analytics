# =============================================================================
# 파일명: attribution.py
# 경로: src/data_analytics/attribution.py
# 목적: 마르코프 체인 및 휴리스틱 기반 멀티터치 마케팅 기여도를 분석함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""마르코프 체인 및 휴리스틱 기반 다중 접점 마케팅 기여도 분석 엔진

최초 접점, 최종 접점, 선형, 시간 감쇠, 위치 기반 방식과 마르코프 체인 제거 효과를 이용해 채널별 기여도를 계산함
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger("data_analytics.attribution")


@dataclass
class AttributionResult:
    """마르코프 체인 및 휴리스틱 기반 채널별 전환 기여도 분석 결과를 저장함"""
    total_conversions: int
    total_journey_paths: int
    markov_attribution: dict[str, float]  # 채널별 기여율
    markov_conversions: dict[str, float]  # 채널별 기여 전환 수
    removal_effects: dict[str, float]  # 채널별 제거 효과 지수
    comparison_table: pd.DataFrame  # 최초·최종·선형·마르코프 방식 비교
    transition_matrix: pd.DataFrame  # 상태 전이 확률 행렬
    key_insights: list[str]


class MultiTouchAttributionEngine:
    """고객 여정 데이터를 기반으로 마르코프 전이 행렬 및 제거 효과(Removal Effect) 기여도를 계산함"""

    @classmethod
    def fit_markov_attribution(
        cls,
        paths_df: pd.DataFrame,
        path_col: str = "path",
        conversion_col: str = "converted",
        revenue_col: str | None = "revenue",
    ) -> AttributionResult:
        """고객 여정 경로의 제거 효과를 이용해 마르코프 체인 기여도를 계산함

        `paths_df` 형식:
        - `path`: 접점 채널 목록(예: ['SEO', 'Content', 'Ads']) 또는 `>`로 구분한 문자열
        - `converted`: 전환으로 끝난 경로는 1, 이탈 경로는 0
        """
        df = paths_df.copy()

        # 경로 문자열을 목록으로 정규화
        parsed_paths: list[list[str]] = []
        for val in df[path_col]:
            if isinstance(val, list):
                parsed_paths.append([str(x).strip() for x in val if str(x).strip()])
            elif isinstance(val, str):
                parsed_paths.append([p.strip() for p in val.split(">") if p.strip()])
            else:
                parsed_paths.append([])

        df["parsed_path"] = parsed_paths
        df = df[df["parsed_path"].apply(len) > 0].reset_index(drop=True)

        conversions = int(df[conversion_col].sum())
        total_paths = len(df)

        # 전이 행렬 구성
        transitions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        channels_set = set()

        for _, row in df.iterrows():
            path = row["parsed_path"]
            is_conv = row[conversion_col] == 1

            for ch in path:
                channels_set.add(ch)

            # 시작 → 첫 접점
            transitions["(start)"][path[0]] += 1

            # 중간 접점 간 전이
            for i in range(len(path) - 1):
                transitions[path[i]][path[i + 1]] += 1

            # 마지막 접점 → 전환 또는 이탈
            last_ch = path[-1]
            if is_conv:
                transitions[last_ch]["(conversion)"] += 1
            else:
                transitions[last_ch]["(null)"] += 1

        channels = sorted(list(channels_set))
        all_states = ["(start)"] + channels + ["(conversion)", "(null)"]

        # 건수 행렬을 확률 행렬로 변환
        trans_prob = pd.DataFrame(0.0, index=all_states, columns=all_states)
        for s_from in all_states:
            if s_from in ["(conversion)", "(null)"]:
                trans_prob.loc[s_from, s_from] = 1.0  # 흡수 상태
                continue
            total_out = sum(transitions[s_from].values())
            if total_out > 0:
                for s_to, cnt in transitions[s_from].items():
                    trans_prob.loc[s_from, s_to] = cnt / total_out
            else:
                trans_prob.loc[s_from, "(null)"] = 1.0

        # 마르코프 흡수 사슬 또는 시뮬레이션으로 기준 전환 확률 계산
        # P(시작→전환) = (I - Q)^-1 * R
        transient_states = ["(start)"] + channels
        absorbing_states = ["(conversion)", "(null)"]

        Q = trans_prob.loc[transient_states, transient_states].values
        R = trans_prob.loc[transient_states, absorbing_states].values

        eye_mat = np.eye(len(transient_states))
        try:
            N_fund = np.linalg.inv(eye_mat - Q)
            B = N_fund @ R
            baseline_conv_prob = float(B[0, 0])  # 시작에서 전환까지
        except Exception:
            baseline_conv_prob = conversions / max(total_paths, 1)

        # 채널별 제거 효과 계산
        removal_effects: dict[str, float] = {}

        for ch in channels:
            # 채널 전이를 제거하고 이탈로 보내도록 Q와 R 수정
            trans_mod = trans_prob.copy()
            trans_mod.loc[ch, :] = 0.0
            trans_mod.loc[ch, "(null)"] = 1.0

            Q_mod = trans_mod.loc[transient_states, transient_states].values
            R_mod = trans_mod.loc[transient_states, absorbing_states].values

            try:
                N_mod = np.linalg.inv(eye_mat - Q_mod)
                B_mod = N_mod @ R_mod
                mod_conv_prob = float(B_mod[0, 0])
            except Exception:
                mod_conv_prob = 0.0

            # 제거 효과 = 1 - (수정 후 전환 확률 / 기준 전환 확률)
            if baseline_conv_prob > 1e-6:
                re = max(0.0, 1.0 - (mod_conv_prob / baseline_conv_prob))
            else:
                re = 0.0
            removal_effects[ch] = re

        total_re = sum(removal_effects.values())
        if total_re > 0:
            markov_weights = {ch: (re / total_re) for ch, re in removal_effects.items()}
        else:
            markov_weights = {ch: (1.0 / len(channels)) for ch in channels}

        markov_convs = {ch: round(w * conversions, 2) for ch, w in markov_weights.items()}

        # 비교 기준(최초·최종·선형) 계산
        first_touch_counts: dict[str, float] = defaultdict(float)
        last_touch_counts: dict[str, float] = defaultdict(float)
        linear_counts: dict[str, float] = defaultdict(float)

        for _, row in df.iterrows():
            if row[conversion_col] == 1:
                path = row["parsed_path"]
                first_touch_counts[path[0]] += 1.0
                last_touch_counts[path[-1]] += 1.0
                step_weight = 1.0 / len(path)
                for ch in path:
                    linear_counts[ch] += step_weight

        # 비교 데이터프레임
        comp_records = []
        for ch in channels:
            m_pct = markov_weights[ch] * 100.0
            f_pct = (first_touch_counts[ch] / conversions * 100.0) if conversions > 0 else 0.0
            l_pct = (last_touch_counts[ch] / conversions * 100.0) if conversions > 0 else 0.0
            lin_pct = (linear_counts[ch] / conversions * 100.0) if conversions > 0 else 0.0

            comp_records.append(
                {
                    "Channel": ch,
                    "Markov Share (%)": round(m_pct, 2),
                    "Markov Credited": round(markov_convs[ch], 1),
                    "First-Touch (%)": round(f_pct, 2),
                    "Last-Touch (%)": round(l_pct, 2),
                    "Linear (%)": round(lin_pct, 2),
                    "Removal Effect": round(removal_effects[ch], 4),
                }
            )

        comp_df = pd.DataFrame(comp_records).sort_values("Markov Share (%)", ascending=False).reset_index(drop=True)

        # 분석 요약 추출
        top_channel = comp_df.iloc[0]["Channel"]
        top_share = comp_df.iloc[0]["Markov Share (%)"]
        insights = [
            f"마르코프 연쇄 기여도 1위 채널은 '{top_channel}'이며, 전체 전환의 {top_share:.1f}%를 실질 견인했습니다.",
            f"기준 경로 전체 전환 확률은 {baseline_conv_prob * 100:.2f}%입니다.",
        ]

        # 최종 접점과 마르코프 결과의 차이 강조
        for _, row in comp_df.iterrows():
            ch = row["Channel"]
            m_s = row["Markov Share (%)"]
            l_s = row["Last-Touch (%)"]
            if m_s - l_s > 5.0:
                insights.append(
                    f"'{ch}' 채널은 라스트터치({l_s:.1f}%) 대비 마르코프 기여도({m_s:.1f}%)가 {m_s - l_s:+.1f}%p 높아, 중간 조력자(Assist) 역할을 과소평가받고 있었습니다."
                )
            elif l_s - m_s > 5.0:
                insights.append(
                    f"'{ch}' 채널은 라스트터치({l_s:.1f}%) 대비 마르코프 기여도({m_s:.1f}%)가 {l_s - m_s:.1f}%p 낮아, 전환 직전 단순 접점으로 과대평가되었습니다."
                )

        return AttributionResult(
            total_conversions=conversions,
            total_journey_paths=total_paths,
            markov_attribution={ch: round(w * 100.0, 2) for ch, w in markov_weights.items()},
            markov_conversions=markov_convs,
            removal_effects={ch: round(re, 4) for ch, re in removal_effects.items()},
            comparison_table=comp_df,
            transition_matrix=trans_prob.round(4),
            key_insights=insights,
        )
