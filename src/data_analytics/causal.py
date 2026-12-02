# =============================================================================
# 파일명: causal.py
# 경로: src/data_analytics/causal.py
# 목적: 이중차분법(DiD) 및 성향점수매칭(PSM) 기반 인과추론 분석을 수행함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-12-02
# =============================================================================

"""인과 추론 및 준실험 평가 엔진

무작위 A/B 검정이 어려운 경우 인과 효과를 추정하기 위해 이중차분법(DiD)과 성향점수 매칭(PSM)을 구현함
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from statistics import mean

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from data_analytics._numeric_validation import (
    coerce_finite_real_array,
    contains_complex_values,
    is_finite_nonnegative_real_scalar,
    kish_effective_sample_size,
    mean_of_finite_values,
    population_std_at_exponent,
)
from data_analytics._propensity_support import (
    PropensityCommonSupport,
    build_common_support_comparison_frame,
    build_common_support_coverage_frame,
    build_propensity_distribution_comparison_frame,
    measure_propensity_common_support,
    summarize_propensity_distribution,
)

logger = logging.getLogger("data_analytics.causal")

_DID_INTERACTION_COLUMN = 1
_DID_SIGNIFICANCE_LEVEL = 0.05
_PSM_SMD_BALANCE_THRESHOLD = 0.10


@dataclass
class DiDResult:
    """이중차분법(Difference-in-Differences) 추정치 및 회귀 분석 통계량을 저장함

    `used_fallback`이 참이면 회귀로 처치 효과를 추정할 수 없어 집단 평균의 단순 이중차분값을 반환함
    `residual_degrees_of_freedom`은 표본 수에서 회귀의 수치적 랭크를 뺀 값이며 최소 0임
    랭크에서 자유도를 구할 수 없었거나 기존 인자로 직접 생성한 결과에는 자유도가 `None`임
    `interaction_identifiable`은 회귀의 수치적 기준에서 상호작용 계수가 고유한지 나타내며 판정하지 못했으면 `None`임
    상호작용 계수를 고유하게 정할 수 없으면 단순 이중차분값을 사용함
    `hypothesis_test_available`이 거짓이면 표준오차, t 통계량과 p값은 호출 호환을 위한 기본값임
    식별 가능한 회귀에서 잔차 자유도가 0이거나 검정에 수치 오류가 나면 회귀 추정치를 반환함
    `hypothesis_test_unavailable_reason`에는 대체 추정, 잔차 자유도 부족 또는 검정 수치 오류의 사유를 담음
    `inference_available`이 거짓이면 `ci_95`의 양 끝은 호출 호환을 위한 효과 추정치임
    구간 끝값이 표현 범위를 벗어나면 `confidence_interval_unavailable_reason`에 사유를 담고 t 검정 결과를 반환함
    계산된 95% 신뢰구간은 p값과 같은 잔차 자유도의 양측 t 분포 임계값을 사용함
    잔차와 표준오차가 모두 0이면 신뢰구간의 양 끝은 처치 효과 추정치임
    이때 0인 추정치에는 t 통계량 0과 p값 1을, 양수·음수인 추정치에는 해당 부호의 무한대와 p값 0을 반환함
    `covariate_columns`는 회귀 설계에 포함한 공변량 이름을 지정한 순서와 반복 그대로 담음
    기본 모형이나 단순 이중차분 대체 추정에는 빈 튜플을 반환함
    `unadjusted_treatment_effect_estimate`는 처치군 평균 변화량에서 대조군 평균 변화량을 뺀 값임
    결과 변수의 단위로 소수점 넷째 자리까지 반환하며 기존 인자로 직접 생성한 결과에서는 `None`임
    `counterfactual_estimate`는 처치군 사전 평균에 대조군의 사후 평균과 사전 평균의 차이를 더한 값임
    공변량을 사용한 회귀에서도 선택된 행의 집단 평균으로 이 값을 계산함
    단순 이중차분값이나 반사실적 기대치가 실수 표현 범위를 넘으면 부호 있는 무한대를 반환함
    `group_observation_counts`는 결측 제거 후 각 평균에 사용한 입력 행 수를 담음
    키는 `treated pre`, `treated post`, `control pre`, `control post`이며 기존 인자로 직접 생성하면 `None`임
    `dropped_rows`는 결과·처치·시기 열 중 하나라도 결측이어서 제외한 입력 행 수임
    결측으로 제외한 행이 없으면 0이며 기존 인자로 직접 생성하면 `None`임
    """
    treatment_effect_estimate: float  # beta_3 (이중차분 추정치)
    standard_error: float
    t_stat: float
    p_value: float
    ci_95: tuple[float, float]
    mean_treatment_pre: float
    mean_treatment_post: float
    mean_control_pre: float
    mean_control_post: float
    counterfactual_estimate: float
    is_statistically_significant: bool
    summary_text: str
    used_fallback: bool = False
    residual_degrees_of_freedom: int | None = None
    interaction_identifiable: bool | None = None
    confidence_interval_unavailable_reason: str | None = None
    hypothesis_test_unavailable_reason: str | None = None
    covariate_columns: tuple[str, ...] = ()
    unadjusted_treatment_effect_estimate: float | None = None
    group_observation_counts: dict[str, int] | None = None
    dropped_rows: int | None = None

    @property
    def hypothesis_test_available(self) -> bool:
        """표준오차와 t 검정 결과가 계산됐는지 반환함"""
        degrees = self.residual_degrees_of_freedom
        return (
            not self.used_fallback
            and (degrees is None or degrees > 0)
            and self.hypothesis_test_unavailable_reason is None
        )

    @property
    def inference_available(self) -> bool:
        """t 검정과 95% 신뢰구간을 모두 계산했는지 반환함"""
        return self.hypothesis_test_available and self.confidence_interval_unavailable_reason is None

    @property
    def estimate_summary_df(self) -> pd.DataFrame:
        """효과 추정치와 회귀 추론의 가용 여부·사유를 한 행으로 반환함

        `used_fallback`이 참이면 집단 평균의 단순 이중차분 추정치임
        추정치와 표준오차 및 신뢰구간은 기존 결과의 단위와 정밀도를 사용함
        검정이 불가능하면 표준오차·t 통계량·p값·유의성 판정은 결측값임
        신뢰구간을 계산하지 못했으면 두 경계는 결측값이며 계산된 t 통계량의 무한대는 보존함
        """
        test_available = self.hypothesis_test_available
        interval_available = self.inference_available
        ci_lower, ci_upper = self.ci_95 if interval_available else (None, None)
        return pd.DataFrame(
            [
                {
                    "treatment_effect_estimate": self.treatment_effect_estimate,
                    "used_fallback": self.used_fallback,
                    "standard_error": self.standard_error if test_available else None,
                    "t_stat": self.t_stat if test_available else None,
                    "p_value": self.p_value if test_available else None,
                    "ci_95_lower": ci_lower,
                    "ci_95_upper": ci_upper,
                    "residual_degrees_of_freedom": self.residual_degrees_of_freedom,
                    "is_statistically_significant": self.is_statistically_significant if test_available else None,
                    "hypothesis_test_available": test_available,
                    "inference_available": interval_available,
                    "hypothesis_test_unavailable_reason": self.hypothesis_test_unavailable_reason,
                    "confidence_interval_unavailable_reason": self.confidence_interval_unavailable_reason,
                }
            ]
        )

    @property
    def group_summary_df(self) -> pd.DataFrame:
        """처치군 사전·사후, 대조군 사전·사후 순서로 관측 수와 결과 평균을 반환함

        평균은 기존 결과 필드의 정밀도와 단위를 사용함 제공되지 않은 관측 수는 결측값임
        """
        group_means = (
            ("treated", "pre", self.mean_treatment_pre),
            ("treated", "post", self.mean_treatment_post),
            ("control", "pre", self.mean_control_pre),
            ("control", "post", self.mean_control_post),
        )
        counts = self.group_observation_counts or {}
        observation_counts = [counts.get(f"{group} {period}") for group, period, _ in group_means]
        groups, periods, mean_outcomes = zip(*group_means, strict=True)
        return pd.DataFrame(
            {
                "group": groups,
                "period": periods,
                "observation_count": pd.array(observation_counts, dtype="Int64"),
                "mean_outcome": mean_outcomes,
            }
        )


@dataclass(frozen=True)
class PSMControlReuseSummary:
    """채택한 쌍에서 대조군의 재사용 집중도를 요약함

    고유 대조군 수와 두 번 이상 매칭에 쓰인 대조군 수, 한 행의 최대 매칭 횟수를 담음
    Kish 유효 표본 크기는 대조군 행별 매칭 횟수를 가중치로 사용함
    """

    n_unique_matched_controls: int
    n_reused_controls: int
    max_matches_per_control: int
    kish_effective_sample_size: float

    @classmethod
    def from_match_counts(cls, counts: pd.DataFrame | None) -> PSMControlReuseSummary | None:
        """대조군별 매칭 횟수 표에서 재사용 요약을 계산함

        `PSMResult.control_match_counts_df`의 `match_count`를 가중치로 사용함
        표가 없거나 비어 있으면 `None`임
        """
        if counts is None or counts.empty:
            return None
        match_counts = counts["match_count"].to_numpy()
        n_unique_controls = len(match_counts)
        return cls(
            n_unique_matched_controls=n_unique_controls,
            n_reused_controls=int(np.count_nonzero(match_counts > 1)),
            max_matches_per_control=int(match_counts.max()),
            kish_effective_sample_size=kish_effective_sample_size(match_counts.astype(float), n_unique_controls),
        )

    def to_frame(self) -> pd.DataFrame:
        """대조군 재사용 요약과 Kish 유효 표본 크기를 필드 순서의 한 행으로 반환함

        세 건수는 정수이며 유효 표본 크기는 계산 정밀도를 보존함
        """
        return pd.DataFrame(
            {
                "n_unique_matched_controls": [self.n_unique_matched_controls],
                "n_reused_controls": [self.n_reused_controls],
                "max_matches_per_control": [self.max_matches_per_control],
                "kish_effective_sample_size": [self.kish_effective_sample_size],
            }
        )


def _psm_control_rows_reused(n_unique_controls: int | None, n_matched_controls: int) -> bool | None:
    """고유 대조군 행 수와 쌍마다 센 대조군 참여 건수로 재사용을 판정함 고유 행 수가 없으면 `None`임"""
    if n_unique_controls is None:
        return None
    return n_unique_controls < n_matched_controls


def _psm_common_support_coverage_frame(
    support: PropensityCommonSupport | None, *, treated_total: int | None, control_total: int | None
) -> pd.DataFrame | None:
    """공통 구간과 집단별 전체 관측 수가 있으면 포함 비율 표를 반환함"""
    if support is None or treated_total is None or control_total is None:
        return None
    return build_common_support_coverage_frame(
        support.to_frame(), treated_total=treated_total, control_total=control_total
    )


def _psm_pre_match_counts_frame(result: PSMResult | PSMNoMatchedPairsError) -> pd.DataFrame:
    """성공 결과와 진단 오류의 매칭 전 입력 건수를 같은 표로 구성함"""
    return pd.DataFrame(
        {
            "dropped_rows": [result.dropped_rows],
            "n_treated_before_matching": [result.n_treated_before_matching],
            "n_control_before_matching": [result.n_control_before_matching],
        },
        dtype="Int64",
    )


class PSMNoMatchedPairsError(ValueError):
    """채택한 PSM 쌍이 없을 때 요청한 진단 결과를 제공하는 오류임

    엔진은 결측 제거 후 매칭 전 관측 수를 `n_treated_before_matching`과 `n_control_before_matching`에 기록함
    `applied_caliper`는 실제 매칭에 적용한 성향점수 거리 제한이며 입력 자료형과 정밀도를 보존함
    `dropped_rows`는 결과·처치·공변량 열 중 하나라도 결측이어서 제외한 입력 행 수임
    엔진이 제외한 행이 없으면 0임 직접 생성할 때 `applied_caliper`나 `dropped_rows`를 생략하면 해당 값은 `None`임
    """

    def __init__(
        self,
        message: str,
        *,
        unmatched_treated_df: pd.DataFrame | None = None,
        caliper_coverage_df: pd.DataFrame | None = None,
        common_support: PropensityCommonSupport | None = None,
        propensity_distribution_df: pd.DataFrame | None = None,
        n_treated_before_matching: int | None = None,
        n_control_before_matching: int | None = None,
        applied_caliper: int | float | np.integer | np.floating | None = None,
        dropped_rows: int | None = None,
    ) -> None:
        super().__init__(message)
        self.unmatched_treated_df = unmatched_treated_df
        self.caliper_coverage_df = caliper_coverage_df
        self.common_support = common_support
        self.propensity_distribution_df = propensity_distribution_df
        self.n_treated_before_matching = n_treated_before_matching
        self.n_control_before_matching = n_control_before_matching
        self.applied_caliper = applied_caliper
        self.dropped_rows = dropped_rows

    @property
    def pre_match_counts_df(self) -> pd.DataFrame:
        """`PSMResult.pre_match_counts_df`와 같은 형식으로 매칭 전 입력 건수를 반환함"""
        return _psm_pre_match_counts_frame(self)

    @property
    def common_support_coverage_df(self) -> pd.DataFrame | None:
        """매칭 쌍이 없어도 요청한 공통 구간의 포함 비율을 성공 결과와 같은 형식으로 반환함

        공통 구간 진단이나 매칭 전 집단 크기 기록이 없으면 `None`임
        """
        return _psm_common_support_coverage_frame(
            self.common_support,
            treated_total=self.n_treated_before_matching,
            control_total=self.n_control_before_matching,
        )


@dataclass
class PSMResult:
    """성향점수 매칭(PSM) 분석 및 공변량 균형도(SMD) 검증 결과를 저장함

    `n_treated_matched`와 `n_control_matched`는 각 집단의 매칭 참여 건수로 모두 매칭 쌍 수와 같음
    같은 대조군 표본을 여러 쌍에 재사용하면 쌍마다 한 건으로 집계함
    `n_unique_matched_controls`는 매칭에 참여한 대조군 행을 행 위치 기준으로 한 번씩 집계한 수임
    기존 인자로 직접 만든 결과에는 고유 대조군 행 수가 `None`임
    `n_treated_before_matching`과 `n_control_before_matching`은 결측 제거 후 매칭을 시작할 때 각 집단에 속한 입력 행 수임
    기존 인자로 직접 만든 결과에는 두 값이 `None`임
    `max_matched_distance`는 채택한 쌍의 성향점수 거리 중 최댓값이며 쌍을 선택할 때의 정밀도로 반환함
    기존 인자로 직접 만든 결과에는 최대 거리가 `None`임
    `applied_caliper`는 매칭 쌍을 선택할 때 사용한 성향점수 거리 제한이며 입력 수치의 정밀도를 보존함
    엔진 결과에서 `None`은 거리 제한 미적용을 뜻하며 직접 생성할 때도 생략하면 `None`임
    ATT는 매칭된 쌍별 처치군과 대조군 결과값 차이의 평균이며 원래 단위로 반환함
    ATT가 실수 표현 범위를 넘으면 부호에 맞는 무한대를 반환함
    `p_value`는 쌍별 결과 차이의 평균이 0이라는 귀무가설에 대한 양측 단일 표본 t 검정의 p값임
    `hypothesis_test_unavailable_reason`에는 매칭 쌍 부족 또는 유한한 p값을 얻을 수 없었던 사유를 담음
    검정 불가 시에도 ATT와 기존의 비유한 p값을 반환하며 사유 필드를 생략하면 기본값은 `None`임
    이 검정은 쌍별 차이의 독립을 전제로 함 대조군을 재사용하면 여러 차이가 같은 대조 결과를 공유하므로
    `summary_text`에서 p값을 참고값으로 안내함
    SMD는 두 집단의 평균 차이를 모집단 분산의 평균에 1e-8을 더한 값의 제곱근으로 나눔
    `raw_smd_pre_matching`은 공변량 이름별로 결측 제거 뒤 매칭 전 두 집단의 반올림 전 SMD를 담음
    `raw_smd_post_matching`은 공변량 이름별로 균형 판정에 사용한 반올림 전 매칭 후 SMD를 담음
    `covariate_balance`는 소수점 넷째 자리 반올림 값을 담으며 기존 인자로 직접 생성하면 원정밀도 값은 `None`임
    `smd_balance_threshold`는 균형 판정에 적용한 SMD 절댓값의 상한이며 기본값은 0.10임
    전체 균형은 모든 공변량의 반올림 전 매칭 후 SMD 절댓값이 이 기준 이하일 때만 참임
    매칭 후 SMD가 비유한 공변량은 균형 조건을 충족하지 못함
    `dropped_rows`는 결과·처치·공변량 열 중 하나라도 결측이어서 제외한 입력 행 수임
    결측으로 제외한 행이 없으면 0이며 기존 인자로 직접 생성하면 `None`임
    `matched_pairs_df`는 요청한 경우 채택한 매칭 쌍마다 원래 입력 프레임의 0부터 시작하는 행 위치와 성향점수 거리를 담음
    열은 `treated_row_position`, `control_row_position`, `propensity_distance` 순서이며 요청을 생략하면 `None`임
    결과는 처치군 입력 순서로 정렬되며 재사용된 대조군의 행 위치는 매칭 쌍마다 반복됨
    `control_match_counts_df`는 이 쌍을 대조군 행 위치별 매칭 건수로 집계함
    `control_reuse_summary`는 같은 건수로 대조군 재사용과 Kish 유효 표본 크기를 요약함
    `unmatched_treated_df`는 요청한 경우 거리 제한을 통과하지 못한 처치군 행을 입력 순서대로 담음
    열은 결측 제거 전 0부터 시작하는 `treated_row_position`과 반올림 전 `nearest_control_distance` 순서임
    거리 제한으로 제외된 행이 없으면 빈 표이며 요청을 생략하면 `None`임
    `caliper_coverage_df`는 요청한 거리 제한마다 통과하는 처치군 수와 비율을 후보 순서대로 담음
    비율의 분모는 결측 제거 후 처치군 수이며 후보가 없으면 `None`임
    `common_support`는 요청한 경우 매칭 전 성향점수 관측 범위의 교집합과 집단별 포함 관측 수를 담음
    요청하지 않으면 `None`이며 관측 범위가 겹치지 않으면 결과의 `bounds`가 `None`이고 두 건수가 0임
    `matched_common_support`는 채택 쌍의 반올림 전 점수로 같은 진단을 구함 재사용된 대조군은 쌍마다 집계함
    요청하지 않으면 `None`이며 공통 구간의 경계와 포함 건수는 `common_support`와 같은 형식임
    `propensity_distribution_df`는 요청한 경우 결측 제거 후 매칭 전 성향점수를 처치군, 대조군 순서로 요약함
    열은 `Group`, `Count`, `Min_PS`, `Q25_PS`, `Median_PS`, `Q75_PS`, `Max_PS` 순서임
    점수 통계량은 소수점 넷째 자리로 반올림하며 요청하지 않으면 `None`임
    `matched_propensity_distribution_df`는 채택한 쌍의 점수를 같은 열과 반올림 규칙으로 요약함
    두 집단의 `Count`는 각각 채택 쌍 수이며 재사용된 대조군 행은 쌍마다 집계함 요청을 생략하면 `None`임
    `matched_distance_summary_df`는 요청한 경우 채택 쌍의 성향점수 거리 요약을 한 행으로 제공함
    열은 `n_matched_pairs`, `min_distance`, `q25_distance`, `median_distance`, `q75_distance`, `max_distance` 순서임
    분위수는 매칭에 사용한 거리에서 선형 보간으로 계산함 표는 계산 정밀도를 보존하며 요청을 생략하면 `None`임
    """
    att: float  # 처치군 평균 처치 효과
    p_value: float
    n_treated_matched: int
    n_control_matched: int
    covariate_balance: pd.DataFrame  # 매칭 전후 표준화 평균 차이
    treatment_mean: float
    matched_control_mean: float
    is_balanced: bool
    summary_text: str
    dropped_rows: int | None = None
    n_unique_matched_controls: int | None = None
    hypothesis_test_unavailable_reason: str | None = None
    n_treated_before_matching: int | None = None
    n_control_before_matching: int | None = None
    max_matched_distance: float | None = None
    applied_caliper: int | float | np.integer | np.floating | None = None
    raw_smd_post_matching: dict[str, float] | None = None
    raw_smd_pre_matching: dict[str, float] | None = None
    smd_balance_threshold: int | float | np.integer | np.floating = _PSM_SMD_BALANCE_THRESHOLD
    matched_pairs_df: pd.DataFrame | None = field(default=None, repr=False, compare=False, kw_only=True)
    unmatched_treated_df: pd.DataFrame | None = field(default=None, repr=False, compare=False, kw_only=True)
    caliper_coverage_df: pd.DataFrame | None = field(default=None, repr=False, compare=False, kw_only=True)
    common_support: PropensityCommonSupport | None = field(default=None, repr=False, compare=False, kw_only=True)
    propensity_distribution_df: pd.DataFrame | None = field(default=None, repr=False, compare=False, kw_only=True)
    matched_propensity_distribution_df: pd.DataFrame | None = field(default=None, repr=False, compare=False, kw_only=True)
    matched_distance_summary_df: pd.DataFrame | None = field(default=None, repr=False, compare=False, kw_only=True)
    matched_common_support: PropensityCommonSupport | None = field(default=None, repr=False, compare=False, kw_only=True)

    @property
    def propensity_distribution_comparison_df(self) -> pd.DataFrame | None:
        """매칭 전 분포와 채택 쌍의 성향점수 분포를 한 표로 반환함

        기존 분포 열 앞에 `stage`를 추가하며 `before_matching`, `matched_pairs` 순으로 기록함
        각 단계의 행은 처치군, 대조군 순서임 채택 쌍 단계에서 재사용된 대조군 행은 쌍마다 집계함
        두 분포 중 하나라도 기록이 없으면 `None`임
        """
        before_matching = self.propensity_distribution_df
        matched_pairs = self.matched_propensity_distribution_df
        if before_matching is None or matched_pairs is None:
            return None
        return build_propensity_distribution_comparison_frame(
            before_matching,
            matched_pairs,
            before_stage="before_matching",
            after_stage="matched_pairs",
        )

    @property
    def common_support_comparison_df(self) -> pd.DataFrame | None:
        """매칭 전과 채택 쌍의 공통 구간 진단을 두 행으로 반환함

        열은 `stage`, `lower_bound`, `upper_bound`, `treated_in_interval`, `control_in_interval` 순서임
        행은 `before_matching`, `matched_pairs` 순서임 공통 구간이 없으면 해당 경계는 결측값이며 건수는 0임
        어느 한 단계의 진단 기록이 없으면 `None`임
        """
        return build_common_support_comparison_frame(
            self.common_support,
            self.matched_common_support,
            before_stage="before_matching",
            after_stage="matched_pairs",
        )

    @property
    def common_support_coverage_df(self) -> pd.DataFrame | None:
        """매칭 전 공통 구간에 포함된 집단별 관측 비율을 한 행으로 반환함

        공통 구간의 네 열 뒤에 `treated_observed_count`, `control_observed_count`,
        `treated_in_interval_rate`, `control_in_interval_rate` 순서로 열을 추가함
        분모는 결측 제거 후 매칭 전 집단별 관측 수이며 0이면 해당 비율은 결측값임
        공통 구간 진단이나 매칭 전 집단 크기 기록이 없으면 `None`임
        """
        return _psm_common_support_coverage_frame(
            self.common_support,
            treated_total=self.n_treated_before_matching,
            control_total=self.n_control_before_matching,
        )

    @property
    def matched_common_support_coverage_df(self) -> pd.DataFrame | None:
        """채택 쌍의 공통 구간과 집단별 포함 비율을 한 행으로 반환함

        열 순서는 `common_support_coverage_df`와 같음 분모는 `n_treated_matched`와 `n_control_matched`임
        재사용된 대조군은 채택 쌍마다 셈 전체 건수가 0인 집단의 비율은 결측값임
        공통 구간 진단이나 집단 크기 기록이 없으면 `None`임
        """
        return _psm_common_support_coverage_frame(
            self.matched_common_support,
            treated_total=self.n_treated_matched,
            control_total=self.n_control_matched,
        )

    @property
    def common_support_coverage_comparison_df(self) -> pd.DataFrame | None:
        """매칭 전과 채택 쌍의 공통 구간 포함 비율을 두 행으로 반환함

        기존 포함 비율표의 여덟 열 앞에 `stage`를 두고 `before_matching`, `matched_pairs` 순서로 반환함
        분모는 매칭 전에는 결측 제거 후 집단별 관측 수이고 매칭 후에는 집단별 매칭 참여 건수임
        재사용된 대조군은 쌍마다 셈 겹치는 구간이 없으면 경계가 결측이고 포함 건수는 0임
        비율은 0~1 값이며 분모가 0이면 결측값임 어느 한 단계의 진단이나 집단 크기 기록이 없으면 `None`임
        """
        before_matching = self.common_support_coverage_df
        matched_pairs = self.matched_common_support_coverage_df
        if before_matching is None or matched_pairs is None:
            return None
        rows = [
            {"stage": "before_matching", **before_matching.to_dict(orient="records")[0]},
            {"stage": "matched_pairs", **matched_pairs.to_dict(orient="records")[0]},
        ]
        return pd.DataFrame(rows)

    @property
    def control_match_counts_df(self) -> pd.DataFrame | None:
        """매칭에 쓰인 각 대조군 행의 원본 위치와 매칭 횟수를 위치 오름차순으로 반환함

        열은 `control_row_position`, `match_count` 순서임 쌍 표가 없으면 `None`임
        """
        pairs = self.matched_pairs_df
        if pairs is None:
            return None
        return pairs.groupby("control_row_position", sort=True).size().reset_index(name="match_count")

    @property
    def control_reuse_summary(self) -> PSMControlReuseSummary | None:
        """대조군별 매칭 횟수에서 재사용과 가중치 집중도를 계산함 채택한 쌍 정보가 없으면 `None`임"""
        return PSMControlReuseSummary.from_match_counts(self.control_match_counts_df)

    @property
    def hypothesis_test_available(self) -> bool:
        """검정 불가 사유가 없고 쌍별 차이의 t 검정 p값이 유한한지 반환함"""
        return self.hypothesis_test_unavailable_reason is None and bool(np.isfinite(self.p_value))

    @property
    def pre_match_counts_df(self) -> pd.DataFrame:
        """결측 제외 행 수와 결측 제거 후 매칭 전 집단별 행 수를 한 행으로 반환함

        열은 `dropped_rows`, `n_treated_before_matching`, `n_control_before_matching` 순서임
        각 열은 결측을 허용하는 `Int64`이며 미제공 값은 `pd.NA`임
        """
        return _psm_pre_match_counts_frame(self)

    @property
    def matching_summary_df(self) -> pd.DataFrame:
        """ATT와 검정 결과 및 매칭 진단을 한 행으로 반환함

        검정 불가 사유가 있거나 p값이 비유한 경우 p값은 결측값임
        대조군 재사용 시 p값은 쌍별 차이의 독립을 가정한 참고값임
        미제공 진단과 거리 제한 미적용 값은 결측값임
        """
        test_available = self.hypothesis_test_available
        unique_controls = self.n_unique_matched_controls
        control_rows_reused = _psm_control_rows_reused(unique_controls, self.n_control_matched)
        return pd.DataFrame(
            {
                "att": [self.att],
                "p_value": [self.p_value if test_available else None],
                "hypothesis_test_available": [test_available],
                "hypothesis_test_unavailable_reason": [self.hypothesis_test_unavailable_reason],
                "n_treated_before_matching": [self.n_treated_before_matching],
                "n_control_before_matching": [self.n_control_before_matching],
                "n_treated_matched": [self.n_treated_matched],
                "n_control_matched": [self.n_control_matched],
                "n_unique_matched_controls": [unique_controls],
                "control_rows_reused": [control_rows_reused],
                # Pandas의 자료형 추론으로 NumPy 거리 제한값의 정밀도가 달라지는 것을 피함
                "applied_caliper": pd.Series([self.applied_caliper], dtype=object),
                "max_matched_distance": [self.max_matched_distance],
                "dropped_rows": [self.dropped_rows],
            }
        )

    @property
    def covariate_balance_details_df(self) -> pd.DataFrame | None:
        """반올림 전 매칭 전후 SMD와 균형 판정 및 적용 상한을 공변량 순서대로 반환함

        유한하지 않은 SMD는 NaN임 반올림 전 SMD가 없는 기존 결과에서는 `None`을 반환함
        """
        if self.raw_smd_pre_matching is None or self.raw_smd_post_matching is None:
            return None

        balance = self.covariate_balance
        features = balance["feature"]
        threshold = self.smd_balance_threshold
        if isinstance(threshold, np.generic):
            threshold = threshold.item()
        return pd.DataFrame(
            {
                "feature": features,
                "smd_pre_matching": features.map(self.raw_smd_pre_matching).replace([np.inf, -np.inf], np.nan),
                "smd_post_matching": features.map(self.raw_smd_post_matching).replace([np.inf, -np.inf], np.nan),
                "balanced": balance["balanced"],
                "smd_balance_threshold": threshold,
            }
        )


class CausalInferenceEngine:
    """관측 데이터 기반 이중차분법 및 성향점수 매칭으로 처치 효과(ATT)를 편향 없이 추정함"""

    @classmethod
    def difference_in_differences(
        cls,
        df: pd.DataFrame,
        outcome_col: str,
        treatment_col: str,
        post_col: str,
        covariate_cols: Sequence[str] | None = None,
    ) -> DiDResult:
        """이중차분 OLS 회귀로 평균 처치 효과를 추정함

        모형: Y = b0 + b1*Treatment + b2*Post + b3*(Treatment * Post) + gamma*X + e
        인과 효과는 b3에 해당함
        필수 열 이름에 해시할 수 없는 값을 넘기면 해당 인자명을 담은 `ValueError`를 발생시킴
        결과·처치·시기 이름이 없거나 여러 열을 가리키면 결측 행을 제외하기 전에 이름을 담은 `ValueError`를 발생시킴
        결과·처치·시기 열의 결측 행을 제외한 뒤 두 집단 모두 사전과 사후 표본이 필요함
        결과 열의 남은 값은 유한한 실수로 변환할 수 있어야 함
        위반 시 결과 열 이름을 담은 `ValueError`를 발생시킴
        처치와 시기 값은 수치형 0·1 또는 불리언이어야 하며 위반 시 해당 열 이름을 담은 `ValueError`를 발생시킴
        비어 있는 집단·시기 조합이 있으면 그 이름을 담은 `ValueError`를 발생시킴
        `covariate_cols`에 열 이름 문자열을 목록이나 튜플 같은 시퀀스로 전달함
        `None`과 빈 시퀀스는 기본 모형을 사용하며 형식이나 원소 자료형이 올바르지 않으면 `ValueError`를 발생시킴
        요청한 공변량 열이 없으면 결측 행을 제외하기 전에 누락된 이름을 담은 `ValueError`를 발생시킴
        집단별 평균을 계산하기 전에 공변량 이름이 각각 한 열을 가리키고 선택한 행의 값이 유한한 실수로 변환되는지 확인함
        위반 시 공변량 열 이름을 담은 `ValueError`를 발생시킴
        공변량을 지정한 순서와 반복 횟수를 회귀 행렬에 반영함
        """
        required_column_args = {
            "outcome_col": outcome_col,
            "treatment_col": treatment_col,
            "post_col": post_col,
        }
        for parameter_name, column in required_column_args.items():
            try:
                hash(column)
            except TypeError as exc:
                raise ValueError(f"{parameter_name} must be a hashable column label.") from exc

        required_columns = list(dict.fromkeys(required_column_args.values()))
        missing_columns = [column for column in required_columns if column not in df.columns]
        if missing_columns:
            raise ValueError(f"Required DiD columns are missing: {', '.join(map(repr, missing_columns))}.")
        if covariate_cols is not None and (
            not isinstance(covariate_cols, Sequence)
            or isinstance(covariate_cols, (str, bytes, bytearray))
            or any(not isinstance(column, str) for column in covariate_cols)
        ):
            raise ValueError("covariate_cols must be None or a sequence of column-name strings.")
        covariate_columns = tuple(covariate_cols or ())
        unique_covariate_columns = list(dict.fromkeys(covariate_columns))
        missing_covariates = [column for column in unique_covariate_columns if column not in df.columns]
        if missing_covariates:
            raise ValueError(f"DiD covariate columns are missing: {', '.join(map(repr, missing_covariates))}.")
        outcome_values = _read_single_column(df, outcome_col, context="DiD outcome")
        treatment_values = _read_single_column(df, treatment_col, context="treatment_col")
        post_values = _read_single_column(df, post_col, context="post_col")
        complete_rows = outcome_values.notna() & treatment_values.notna() & post_values.notna()
        complete_row_positions = np.flatnonzero(complete_rows.to_numpy())
        dropped_rows = len(df) - len(complete_row_positions)

        y = coerce_finite_real_array(
            outcome_values.iloc[complete_row_positions], parameter_name=f"DiD outcome column {outcome_col!r}"
        )
        t_arr = _did_binary_array(treatment_values.iloc[complete_row_positions], parameter_name="treatment_col")
        p_arr = _did_binary_array(post_values.iloc[complete_row_positions], parameter_name="post_col")
        covariate_values_by_column: dict[str, np.ndarray] = {}
        for column in unique_covariate_columns:
            covariate_values = _read_single_column(df, column, context="DiD covariate")
            covariate_values_by_column[column] = coerce_finite_real_array(
                covariate_values.iloc[complete_row_positions], parameter_name=f"DiD covariate column {column!r}"
            )

        treated, control = t_arr == 1, t_arr == 0
        pre, post = p_arr == 0, p_arr == 1
        group_masks = (
            ("treated pre", treated & pre),
            ("treated post", treated & post),
            ("control pre", control & pre),
            ("control post", control & post),
        )
        group_observation_counts = {name: np.count_nonzero(mask) for name, mask in group_masks}
        empty_groups = [name for name, count in group_observation_counts.items() if count == 0]
        if empty_groups:
            raise ValueError(
                "DiD requires observations in all four groups after dropping missing values. "
                f"Empty groups: {', '.join(empty_groups)}."
            )
        treat_pre, treat_post, ctrl_pre, ctrl_post = (
            mean_of_finite_values(y[mask]) for _, mask in group_masks
        )

        # 기본 2×2 이중차분식: (처치군 사후 - 사전) - (대조군 사후 - 사전)
        control_change = ctrl_post - ctrl_pre
        raw_did = (treat_post - treat_pre) - control_change
        counterfactual = treat_pre + control_change
        if not np.isfinite((raw_did, counterfactual)).all():
            # 중간 차이가 넘친 경우 집단 평균부터 다시 구해 큰 값의 상쇄를 보존함
            exact_treat_pre, exact_treat_post, exact_ctrl_pre, exact_ctrl_post = (
                mean(Fraction(float(value)) for value in y[mask]) for _, mask in group_masks
            )
            exact_control_change = exact_ctrl_post - exact_ctrl_pre
            if not np.isfinite(raw_did):
                raw_did = _fraction_as_float(exact_treat_post - exact_treat_pre - exact_control_change)
            if not np.isfinite(counterfactual):
                counterfactual = _fraction_as_float(exact_treat_pre + exact_control_change)

        # 절편과 상호작용 항은 입력 열 이름과 분리해 회귀 행렬에 배치함
        design_terms = [np.ones(len(complete_row_positions)), t_arr * p_arr, t_arr, p_arr]
        design_terms.extend(covariate_values_by_column[column] for column in covariate_columns)
        X_mat = np.column_stack(design_terms)

        # OLS 정규방정식: (X'X)^-1 X'y
        used_fallback = False
        residual_degrees_of_freedom = None
        interaction_identifiable = None
        confidence_interval_unavailable_reason = None
        hypothesis_test_unavailable_reason = None
        with np.errstate(over="ignore", invalid="ignore"):
            try:
                gram = X_mat.T @ X_mat
                if not np.isfinite(gram).all():
                    raise FloatingPointError("DiD normal equations contain non-finite values.")
                gram_inverse, rank, interaction_identifiable = _decompose_did_gram(gram)
                residual_degrees_of_freedom = max(X_mat.shape[0] - rank, 0)
                if not interaction_identifiable:
                    raise np.linalg.LinAlgError("DiD interaction coefficient is not identifiable.")
                if not np.isfinite(gram_inverse).all():
                    raise FloatingPointError("DiD normal equations produced a non-finite pseudoinverse.")
                beta = _did_regression_coefficients(X_mat, y, gram_inverse)
                if not np.isfinite(beta).all():
                    raise FloatingPointError("DiD regression produced non-finite coefficients.")
                b3 = float(beta[_DID_INTERACTION_COLUMN])
                if residual_degrees_of_freedom == 0:
                    hypothesis_test_unavailable_reason = "잔차 자유도가 0이라 회귀 p값과 신뢰구간을 계산할 수 없습니다."
            except Exception:
                used_fallback = True
                b3 = raw_did
                hypothesis_test_unavailable_reason = (
                    "회귀의 상호작용 계수를 고유하게 정할 수 없습니다."
                    if interaction_identifiable is False
                    else "회귀 계산에 실패했습니다."
                )

            if not used_fallback and residual_degrees_of_freedom:
                try:
                    residuals, residual_exponent = _did_regression_residuals(X_mat, y, beta)
                    variance_factor = float(gram_inverse[_DID_INTERACTION_COLUMN, _DID_INTERACTION_COLUMN])
                    se_b3 = _did_standard_error(
                        residuals,
                        residual_degrees_of_freedom,
                        variance_factor,
                        residual_exponent=residual_exponent,
                    )
                    if se_b3 == 0.0:
                        if b3 != 0.0:
                            t_stat, p_val = float(np.copysign(np.inf, b3)), 0.0
                        else:
                            t_stat, p_val = 0.0, 1.0
                        margin = 0.0
                    else:
                        t_stat = b3 / se_b3
                        # 큰 t 통계량에서도 작은 꼬리 확률을 직접 계산해 정밀도를 유지함
                        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=residual_degrees_of_freedom))
                        critical_value = float(
                            stats.t.isf(_DID_SIGNIFICANCE_LEVEL / 2.0, df=residual_degrees_of_freedom)
                        )
                        margin = critical_value * se_b3
                    ci_lower = b3 - margin
                    ci_upper = b3 + margin
                    # t값이 부호 있는 무한대일 때 양측 p값의 극한은 0임
                    if not np.isfinite(p_val):
                        raise FloatingPointError("DiD regression produced a non-finite p-value.")
                    if not np.isfinite((ci_lower, ci_upper)).all():
                        confidence_interval_unavailable_reason = "95% 신뢰구간의 끝값이 부동소수점 표현 범위를 벗어났습니다."
                        ci_lower, ci_upper = b3, b3
                except ArithmeticError as exc:
                    hypothesis_test_unavailable_reason = f"회귀 t 검정에서 수치 오류가 발생했습니다. {exc}"

        if hypothesis_test_unavailable_reason is not None:
            se_b3 = 0.0
            t_stat = 0.0
            p_val = 1.0
            ci_lower, ci_upper = b3, b3

        sig = p_val < _DID_SIGNIFICANCE_LEVEL
        if used_fallback:
            summary = (
                f"{hypothesis_test_unavailable_reason} 집단 평균의 단순 이중차분값 {b3:+,.2f}를 사용했습니다. "
                "회귀 p값과 신뢰구간은 계산할 수 없습니다. "
            )
        elif hypothesis_test_unavailable_reason is not None:
            summary = f"회귀 처치 효과 추정치는 {b3:+,.2f}입니다. {hypothesis_test_unavailable_reason} "
        elif confidence_interval_unavailable_reason is not None:
            summary = (
                f"회귀 처치 효과 추정치는 {b3:+,.2f}입니다 (p={p_val:.4f}). "
                f"{confidence_interval_unavailable_reason} "
            )
        else:
            summary = (
                f"이중차분법(DiD) 처치 효과(Treatment Effect)는 {b3:+,.2f}로 추정되었습니다 "
                f"(p={p_val:.4f}, 95% CI: [{ci_lower:+,.2f}, {ci_upper:+,.2f}]). "
            )
        fitted_covariate_columns = () if used_fallback else covariate_columns
        counterfactual_label = "반사실적 기대치(Counterfactual)"
        if fitted_covariate_columns:
            summary += f"회귀에 포함한 공변량은 {', '.join(map(repr, fitted_covariate_columns))}입니다. "
            summary += f"집단 평균으로 계산한 단순 이중차분 효과는 {raw_did:+,.2f}입니다. "
            counterfactual_label = f"집단 평균 기반 {counterfactual_label}"
        summary += (
            f"실제 처치 집단 결과는 {treat_post:,.2f}이며, 처치가 없었을 경우의 "
            f"{counterfactual_label}는 {counterfactual:,.2f}입니다."
        )

        return DiDResult(
            treatment_effect_estimate=round(b3, 4),
            standard_error=round(se_b3, 4),
            t_stat=round(t_stat, 4),
            p_value=round(p_val, 5),
            ci_95=(round(ci_lower, 4), round(ci_upper, 4)),
            mean_treatment_pre=round(treat_pre, 2),
            mean_treatment_post=round(treat_post, 2),
            mean_control_pre=round(ctrl_pre, 2),
            mean_control_post=round(ctrl_post, 2),
            counterfactual_estimate=round(counterfactual, 2),
            is_statistically_significant=sig,
            summary_text=summary,
            used_fallback=used_fallback,
            residual_degrees_of_freedom=residual_degrees_of_freedom,
            interaction_identifiable=interaction_identifiable,
            confidence_interval_unavailable_reason=confidence_interval_unavailable_reason,
            hypothesis_test_unavailable_reason=hypothesis_test_unavailable_reason,
            covariate_columns=fitted_covariate_columns,
            unadjusted_treatment_effect_estimate=round(raw_did, 4),
            group_observation_counts=group_observation_counts,
            dropped_rows=dropped_rows,
        )

    @classmethod
    def propensity_score_matching(
        cls,
        df: pd.DataFrame,
        outcome_col: str,
        treatment_col: str,
        feature_cols: list[str],
        caliper: int | float | np.integer | np.floating | None = 0.05,
        *,
        smd_balance_threshold: int | float | np.integer | np.floating = _PSM_SMD_BALANCE_THRESHOLD,
        include_matched_pairs: bool = False,
        include_unmatched_treated: bool = False,
        caliper_candidates: Sequence[int | float | np.integer | np.floating] | np.ndarray | None = None,
        include_support_interval: bool = False,
        include_propensity_distribution: bool = False,
        include_matched_propensity_distribution: bool = False,
        include_matched_distance_summary: bool = False,
        include_matched_support_interval: bool = False,
        include_pre_match_counts_on_failure: bool = False,
    ) -> PSMResult:
        """1:1 최근접 이웃 성향점수 매칭으로 처치 집단 평균 처치 효과(ATT)를 추정함

        처치군 표본마다 성향점수가 가장 가까운 대조군 표본을 고르고 거리 제한을 만족하는 쌍만 사용함
        같은 대조군 표본을 여러 쌍에 재사용할 수 있음
        `feature_cols`는 비어 있지 않은 문자열 열 이름 목록이며 입력 프레임에 존재하고 중복되지 않아야 함
        공변량은 실수형 또는 boolean dtype이어야 하며 결측 제거 뒤 값은 유한해야 함
        outcome, treatment 및 공변량 열 이름은 서로 달라야 함
        결과·처치·공변량 중 하나라도 결측인 행은 제외함
        처치 열은 수치 0·1 또는 불리언을 받으며 결측 제거 뒤 두 집단의 행이 모두 필요함
        복소수와 이진 범위 밖의 값은 `ValueError`로 거부함
        매칭된 두 집단의 결과값은 유한한 실수로 변환할 수 있어야 하며 위반 시 `ValueError`를 발생시킴
        `caliper`는 유한한 0 이상의 Python `int`·`float` 또는 NumPy 정수·부동소수점 스칼라를 받음
        기본값은 0.05이며 `None`이면 매칭 거리 제한을 적용하지 않음
        상한은 두지 않으며 1보다 큰 값은 확률 점수 차이에서 모든 쌍을 허용함
        불리언, 비유한 값, 음수 또는 NumPy 수치 연산으로 표현할 수 없는 값은 `ValueError`로 거부함
        `smd_balance_threshold`는 매칭 후 SMD 절댓값의 상한이며 기본값은 0.10임
        유한한 0 이상의 Python 또는 NumPy 실수 스칼라를 받으며 위반 시 `ValueError`를 발생시킴
        `include_matched_pairs=True`이면 `matched_pairs_df`에 원본 프레임의 행 위치와 반올림 전 성향점수 거리를 기록함
        `include_unmatched_treated=True`이면 `unmatched_treated_df`에 거리 제한으로 제외한 행의 위치와 최근접 성향점수 거리를 기록함
        `caliper_candidates`는 유한한 비음수 실수로 이루어진 시퀀스 또는 1차원 NumPy 배열임
        후보를 주면 같은 최근접 거리에서 경계값을 포함한 통과 건수와 비율을 `caliper_coverage_df`에 기록함
        후보의 순서와 반복을 보존하며 실제 매칭은 `caliper`를 사용함
        `include_support_interval=True`이면 결측 제거 후 매칭 전 점수의 공통 구간을 `common_support`에 기록함
        이때 `common_support_coverage_df`에서 공통 구간과 집단별 관측 수 및 포함 비율을 읽음
        `include_matched_support_interval=True`이면 채택한 쌍의 공통 구간을 `matched_common_support`에 기록함
        이때 `matched_common_support_coverage_df`에서 채택 쌍의 집단별 전체 관측 수와 포함 비율도 읽음
        두 공통 구간을 함께 요청하면 `common_support_comparison_df`에서 두 단계를 한 표로 읽음
        `common_support_coverage_comparison_df`에서는 단계별 전체 관측 수를 분모로 사용한 포함 비율도 읽음
        `include_propensity_distribution=True`이면 같은 점수의 집단별 분포를 `propensity_distribution_df`에 기록함
        `include_matched_propensity_distribution=True`이면 채택한 쌍의 점수 분포를 `matched_propensity_distribution_df`에 기록함
        두 분포를 함께 요청하면 `propensity_distribution_comparison_df`에서 두 단계를 한 표로 읽음
        `include_matched_distance_summary=True`이면 채택한 쌍의 거리 요약을 `matched_distance_summary_df`에 기록함
        채택한 쌍이 하나도 없으면 `ValueError`를 발생시킴
        이때 요청한 미매칭 처치군, 거리 제한 후보, 공통 구간과 포함 비율, 매칭 전 분포 진단은
        `PSMNoMatchedPairsError`의 같은 이름의 속성에서 읽을 수 있음
        이 오류의 `applied_caliper`에서 실제 적용한 거리 제한을, `dropped_rows`에서 결측 제외 행 수를 읽을 수 있음
        `include_pre_match_counts_on_failure=True`이면 다른 진단 요청이 없어도 채택 쌍이 0개일 때
        `PSMNoMatchedPairsError.pre_match_counts_df`에서 매칭 전 입력 건수를 읽을 수 있음
        """
        if not isinstance(feature_cols, list) or not feature_cols:
            raise ValueError("feature_cols must be a non-empty list of column-name strings.")
        if any(not isinstance(column, str) for column in feature_cols):
            raise ValueError("feature_cols must contain only column-name strings.")
        seen_features: set[str] = set()
        duplicate_features: list[str] = []
        for column in feature_cols:
            if column in seen_features and column not in duplicate_features:
                duplicate_features.append(column)
            seen_features.add(column)
        if duplicate_features:
            raise ValueError(f"feature_cols contains duplicate names: {', '.join(map(repr, duplicate_features))}.")
        if not isinstance(outcome_col, str) or not isinstance(treatment_col, str):
            raise ValueError("outcome_col and treatment_col must be column-name strings.")
        if outcome_col == treatment_col:
            raise ValueError("outcome_col and treatment_col must refer to different columns.")
        overlapping_features = [column for column in feature_cols if column in {outcome_col, treatment_col}]
        if overlapping_features:
            raise ValueError(
                "Outcome and treatment columns cannot be used as PSM features: "
                f"{', '.join(map(repr, overlapping_features))}."
            )

        required_columns = list(dict.fromkeys([outcome_col, treatment_col, *feature_cols]))
        missing_columns = [column for column in required_columns if column not in df.columns]
        if missing_columns:
            raise ValueError(f"Required PSM columns are missing: {', '.join(map(repr, missing_columns))}.")
        duplicate_frame_columns = df.columns[df.columns.duplicated()]
        duplicate_required_columns = list(
            dict.fromkeys(column for column in required_columns if column in duplicate_frame_columns)
        )
        if duplicate_required_columns:
            raise ValueError(
                f"Required PSM columns are duplicated: {', '.join(map(repr, duplicate_required_columns))}."
            )

        if caliper is not None and not is_finite_nonnegative_real_scalar(caliper):
            raise ValueError("caliper must be None or a finite non-negative real scalar.")
        if not is_finite_nonnegative_real_scalar(smd_balance_threshold):
            raise ValueError("smd_balance_threshold must be a finite non-negative real scalar.")

        candidates: tuple[int | float | np.integer | np.floating, ...] = ()
        if caliper_candidates is not None:
            if (
                not isinstance(caliper_candidates, (Sequence, np.ndarray))
                or isinstance(caliper_candidates, (str, bytes, bytearray))
                or (isinstance(caliper_candidates, np.ndarray) and caliper_candidates.ndim != 1)
            ):
                raise ValueError("caliper_candidates must be a sequence or one-dimensional NumPy array.")
            candidates = tuple(caliper_candidates)
            if any(not is_finite_nonnegative_real_scalar(candidate) for candidate in candidates):
                raise ValueError("caliper_candidates must contain only finite non-negative real scalars.")

        required_data = df.loc[:, required_columns]
        include_row_positions = include_matched_pairs or include_unmatched_treated
        if include_row_positions:
            # 결측 제거 뒤에도 원본의 행 위치를 읽도록 작업 프레임에 위치 인덱스를 부여함
            required_data = required_data.copy(deep=False)
            required_data.index = pd.RangeIndex(len(required_data))
        clean_df = required_data.dropna()
        dropped_rows = len(df) - len(clean_df)
        if clean_df.empty:
            raise ValueError("No complete rows remain for PSM after dropping missing values.")
        non_numeric_features = [
            column
            for column in feature_cols
            if not (
                pd.api.types.is_numeric_dtype(clean_df[column])
                or pd.api.types.is_bool_dtype(clean_df[column])
            )
            or pd.api.types.is_complex_dtype(clean_df[column])
        ]
        if non_numeric_features:
            raise ValueError(
                f"PSM feature columns must be real numeric or boolean: {', '.join(map(repr, non_numeric_features))}."
            )
        try:
            feature_values = clean_df[feature_cols].to_numpy(dtype=float)
            finite_features = np.isfinite(feature_values).all(axis=0)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("PSM feature columns must be convertible to finite real values.") from exc
        non_finite_features = [
            column for column, is_finite in zip(feature_cols, finite_features, strict=True) if not is_finite
        ]
        if non_finite_features:
            raise ValueError(
                f"PSM feature columns contain non-finite values: {', '.join(map(repr, non_finite_features))}."
            )

        treatment_values = clean_df[treatment_col]
        if contains_complex_values(treatment_values) or not treatment_values.isin([0, 1]).all():
            raise ValueError("treatment_col must contain only binary values 0 and 1.")
        treated_mask = treatment_values.eq(1).to_numpy(dtype=bool)
        control_mask = treatment_values.eq(0).to_numpy(dtype=bool)
        if not treated_mask.any() or not control_mask.any():
            raise ValueError("Treatment or control group has 0 samples after dropping missing values.")

        # 성향점수 모형 적합
        treatment_labels = treated_mask.astype(int)
        ps_model = LogisticRegression(max_iter=500, random_state=42)
        ps_model.fit(feature_values, treatment_labels)
        propensity_scores = ps_model.predict_proba(feature_values)[:, 1]

        # 결측 제거 후 동일한 행 위치를 성향점수와 결과값, 균형도 계산에 사용함
        treated_positions = np.flatnonzero(treated_mask)
        control_positions = np.flatnonzero(control_mask)
        n_treated_before_matching = len(treated_positions)
        n_control_before_matching = len(control_positions)
        treated_scores = propensity_scores[treated_positions]
        control_scores = propensity_scores[control_positions]
        common_support = (
            measure_propensity_common_support(treated_scores, control_scores)
            if include_support_interval
            else None
        )
        propensity_distribution_df = (
            pd.DataFrame(summarize_propensity_distribution(treated_scores, control_scores))
            if include_propensity_distribution
            else None
        )

        # 성향점수 기반 1:1 최근접 이웃 매칭
        nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree")
        nn.fit(control_scores.reshape(-1, 1))

        distances, indices = nn.kneighbors(treated_scores.reshape(-1, 1))
        nearest_distances = distances[:, 0]

        within_caliper = None
        if caliper is None:
            matched_treated_indices = np.arange(nearest_distances.size)
        else:
            within_caliper = _within_psm_caliper(nearest_distances, caliper)
            matched_treated_indices = np.flatnonzero(within_caliper)
        n_matched_pairs = len(matched_treated_indices)

        caliper_coverage_df = None
        if candidates:
            applied_caliper_count = (caliper, n_matched_pairs) if caliper is not None else None
            within_counts = _count_psm_caliper_candidates(
                nearest_distances, candidates, applied_caliper_count=applied_caliper_count
            )
            caliper_coverage_df = pd.DataFrame(
                {
                    "caliper": pd.Series(candidates, dtype=object),
                    "n_treated_before_matching": nearest_distances.size,
                    "n_treated_within_caliper": within_counts,
                    "treated_coverage": within_counts / nearest_distances.size,
                }
            )

        input_positions = clean_df.index.to_numpy(copy=False) if include_row_positions else None
        unmatched_treated_df = None
        if include_unmatched_treated:
            assert input_positions is not None
            unmatched_treated_indices = (
                np.empty(0, dtype=np.intp) if within_caliper is None else np.flatnonzero(~within_caliper)
            )
            unmatched_treated_positions = treated_positions[unmatched_treated_indices]
            unmatched_treated_df = pd.DataFrame(
                {
                    "treated_row_position": input_positions[unmatched_treated_positions],
                    "nearest_control_distance": nearest_distances[unmatched_treated_indices],
                }
            )

        if n_matched_pairs == 0:
            message = f"No matched pairs found within caliper {caliper}."
            if (
                unmatched_treated_df is not None
                or caliper_coverage_df is not None
                or common_support is not None
                or propensity_distribution_df is not None
                or include_pre_match_counts_on_failure
            ):
                raise PSMNoMatchedPairsError(
                    message,
                    unmatched_treated_df=unmatched_treated_df,
                    caliper_coverage_df=caliper_coverage_df,
                    common_support=common_support,
                    propensity_distribution_df=propensity_distribution_df,
                    n_treated_before_matching=n_treated_before_matching,
                    n_control_before_matching=n_control_before_matching,
                    applied_caliper=caliper,
                    dropped_rows=dropped_rows,
                )
            raise ValueError(message)

        matched_control_indices = indices[matched_treated_indices, 0]
        matched_treated_positions = treated_positions[matched_treated_indices]
        matched_control_positions = control_positions[matched_control_indices]

        # ATT 계산
        outcome_values = _read_single_column(clean_df, outcome_col, context="Matched treated outcome")
        treated_outcomes = coerce_finite_real_array(
            outcome_values.iloc[matched_treated_positions],
            parameter_name=f"Matched treated outcome column {outcome_col!r}",
        )
        control_outcomes = coerce_finite_real_array(
            outcome_values.iloc[matched_control_positions],
            parameter_name=f"Matched control outcome column {outcome_col!r}",
        )
        att, p_val, hypothesis_test_unavailable_reason = _matched_att_and_p_value(treated_outcomes, control_outcomes)

        # 공변량 균형 확인 (표준화 평균 차이: SMD)
        balance_records = []
        raw_smd_pre_matching: dict[str, float] = {}
        raw_smd_post_matching: dict[str, float] = {}
        # 좁은 NumPy 자료형으로 비교하면서 이미 계산한 SMD가 반올림되는 일을 피함
        comparison_threshold = (
            smd_balance_threshold.item() if isinstance(smd_balance_threshold, np.generic) else smd_balance_threshold
        )
        is_balanced = True

        for column_index, col in enumerate(feature_cols):
            smd_pre = _standardized_mean_difference(
                feature_values[treated_positions, column_index],
                feature_values[control_positions, column_index],
            )
            raw_smd_pre_matching[col] = smd_pre

            smd_post = _standardized_mean_difference(
                feature_values[matched_treated_positions, column_index],
                feature_values[matched_control_positions, column_index],
            )
            raw_smd_post_matching[col] = smd_post

            feature_balanced = bool(abs(smd_post) <= comparison_threshold)
            is_balanced = is_balanced and feature_balanced

            balance_records.append(
                {
                    "feature": col,
                    "smd_pre_matching": round(float(smd_pre), 4),
                    "smd_post_matching": round(float(smd_post), 4),
                    "balanced": feature_balanced,
                }
            )

        balance_df = pd.DataFrame(balance_records)
        t_mean = mean_of_finite_values(treated_outcomes)
        c_mean = mean_of_finite_values(control_outcomes)

        p_value_text = f", p={p_val:.4f}" if hypothesis_test_unavailable_reason is None else ""
        threshold_text = (
            f"{comparison_threshold:.2f}"
            if comparison_threshold == _PSM_SMD_BALANCE_THRESHOLD
            else str(comparison_threshold)
        )
        balance_status = f"균형 확보(SMD<={threshold_text})" if is_balanced else "추가 보정 권장"
        summary = (
            f"성향점수 매칭(PSM) ATT는 {att:+,.2f}로 추정되었습니다 "
            f"(처치군 평균: {t_mean:,.2f}, 매칭 대조군 평균: {c_mean:,.2f}{p_value_text}). "
            f"총 {n_matched_pairs:,}개 쌍 매칭 완료 (공변량 균형 상태: {balance_status})."
        )
        if hypothesis_test_unavailable_reason is not None:
            summary += f" {hypothesis_test_unavailable_reason}."
        n_unique_matched_controls = len(set(matched_control_indices))
        if _psm_control_rows_reused(n_unique_matched_controls, n_matched_pairs):
            summary += " 같은 대조군 표본을 여러 쌍에 사용했습니다."
            if hypothesis_test_unavailable_reason is None:
                summary += " p값은 쌍별 차이의 독립을 가정한 참고값입니다."

        matched_distances = nearest_distances[matched_treated_indices]
        max_matched_distance = float(matched_distances.max())
        matched_distance_summary_df = None
        if include_matched_distance_summary:
            q25, median, q75 = np.percentile(matched_distances, (25, 50, 75), method="linear")
            matched_distance_summary_df = pd.DataFrame(
                {
                    "n_matched_pairs": [n_matched_pairs],
                    "min_distance": [float(matched_distances.min())],
                    "q25_distance": [float(q25)],
                    "median_distance": [float(median)],
                    "q75_distance": [float(q75)],
                    "max_distance": [max_matched_distance],
                }
            )
        matched_pairs_df = None
        if include_matched_pairs:
            assert input_positions is not None
            matched_pairs_df = pd.DataFrame(
                {
                    "treated_row_position": input_positions[matched_treated_positions],
                    "control_row_position": input_positions[matched_control_positions],
                    "propensity_distance": matched_distances,
                }
            )

        matched_common_support = None
        matched_propensity_distribution_df = None
        if include_matched_support_interval or include_matched_propensity_distribution:
            matched_treated_scores = propensity_scores[matched_treated_positions]
            matched_control_scores = propensity_scores[matched_control_positions]
            if include_matched_propensity_distribution:
                matched_propensity_distribution_df = pd.DataFrame(
                    summarize_propensity_distribution(matched_treated_scores, matched_control_scores)
                )
            if include_matched_support_interval:
                matched_common_support = measure_propensity_common_support(matched_treated_scores, matched_control_scores)

        return PSMResult(
            att=round(att, 4),
            p_value=round(p_val, 5),
            n_treated_matched=n_matched_pairs,
            n_control_matched=n_matched_pairs,
            covariate_balance=balance_df,
            treatment_mean=round(t_mean, 2),
            matched_control_mean=round(c_mean, 2),
            is_balanced=is_balanced,
            summary_text=summary,
            dropped_rows=dropped_rows,
            n_unique_matched_controls=n_unique_matched_controls,
            hypothesis_test_unavailable_reason=hypothesis_test_unavailable_reason,
            n_treated_before_matching=n_treated_before_matching,
            n_control_before_matching=n_control_before_matching,
            max_matched_distance=max_matched_distance,
            applied_caliper=caliper,
            raw_smd_post_matching=raw_smd_post_matching,
            raw_smd_pre_matching=raw_smd_pre_matching,
            smd_balance_threshold=smd_balance_threshold,
            matched_pairs_df=matched_pairs_df,
            unmatched_treated_df=unmatched_treated_df,
            caliper_coverage_df=caliper_coverage_df,
            common_support=common_support,
            propensity_distribution_df=propensity_distribution_df,
            matched_propensity_distribution_df=matched_propensity_distribution_df,
            matched_distance_summary_df=matched_distance_summary_df,
            matched_common_support=matched_common_support,
        )


def _psm_caliper_comparison_value(
    distance_dtype: np.dtype, caliper: int | float | np.integer | np.floating
) -> np.ndarray:
    """거리와 제한값에 공통으로 적용하는 자료형으로 제한값을 변환함"""
    caliper_value = np.asarray(caliper)
    comparison_dtype = np.result_type(distance_dtype, caliper_value.dtype)
    return caliper_value.astype(comparison_dtype, copy=False)


def _within_psm_caliper(distances: np.ndarray, caliper: int | float | np.integer | np.floating) -> np.ndarray:
    """거리와 제한값의 정밀도를 보존하며 경계를 포함한 통과 여부를 반환함"""
    comparison_caliper = _psm_caliper_comparison_value(distances.dtype, caliper)
    return distances.astype(comparison_caliper.dtype, copy=False) <= comparison_caliper


def _psm_caliper_comparison_key(
    distance_dtype: np.dtype, caliper: int | float | np.integer | np.floating
) -> tuple[np.dtype, np.generic]:
    """거리 배열의 변환 정밀도도 반영하도록 비교 자료형과 변환된 제한값을 반환함"""
    comparison_caliper = _psm_caliper_comparison_value(distance_dtype, caliper)
    return comparison_caliper.dtype, comparison_caliper[()]


def _count_psm_caliper_candidates(
    distances: np.ndarray,
    candidates: Sequence[int | float | np.integer | np.floating],
    *,
    applied_caliper_count: tuple[int | float | np.integer | np.floating, int] | None = None,
) -> np.ndarray:
    """유한한 거리 제한 후보의 순서와 반복에 맞춰 통과 건수를 반환함

    실제로 적용한 제한값과 채택 쌍 수가 주어지면 같은 비교 조건의 후보에 사용함
    """
    counts_by_caliper: dict[tuple[np.dtype, np.generic], int] = {}
    if applied_caliper_count is not None:
        applied_caliper, n_matched_pairs = applied_caliper_count
        key = _psm_caliper_comparison_key(distances.dtype, applied_caliper)
        counts_by_caliper[key] = n_matched_pairs

    candidate_keys = [_psm_caliper_comparison_key(distances.dtype, candidate) for candidate in candidates]
    limits_by_dtype: dict[np.dtype, set[np.generic]] = {}
    for key in candidate_keys:
        if key not in counts_by_caliper:
            comparison_dtype, limit = key
            limits_by_dtype.setdefault(comparison_dtype, set()).add(limit)

    # 정렬 비용을 감안해 거리 수의 이진 자릿수보다 후보가 충분히 많은 자료형에서 정렬을 사용함
    min_candidates_to_sort = 4 * max(1, distances.size.bit_length())
    for comparison_dtype, limits in limits_by_dtype.items():
        comparison_distances = distances.astype(comparison_dtype, copy=False)
        if len(limits) < min_candidates_to_sort:
            for limit in limits:
                counts_by_caliper[comparison_dtype, limit] = np.count_nonzero(comparison_distances <= limit)
            continue

        sorted_distances = np.sort(comparison_distances, axis=None)
        comparison_limits = np.array(tuple(limits), dtype=comparison_dtype)
        within_counts = np.searchsorted(sorted_distances, comparison_limits, side="right")
        for limit, count in zip(comparison_limits, within_counts, strict=True):
            counts_by_caliper[comparison_dtype, limit] = int(count)

    return np.array([counts_by_caliper[key] for key in candidate_keys])


def _decompose_did_gram(gram: np.ndarray) -> tuple[np.ndarray, int, bool]:
    """같은 특이값 기준으로 의사역행렬과 랭크 및 상호작용 계수의 식별 여부를 구함"""
    left, singular_values, right_transposed = np.linalg.svd(gram, full_matrices=False)
    # 기존 pinv의 기본 상대 기준을 적용해 계수 계산과 랭크 판정을 일치시킴
    retained = singular_values > 1e-15 * singular_values[0]
    reciprocals = np.divide(1.0, singular_values, out=np.zeros_like(singular_values), where=retained)
    inverse = right_transposed.T @ (reciprocals[:, None] * left.T)
    # 버린 방향에 상호작용 축이 섞이면 동일한 적합값에서 그 계수가 달라질 수 있음
    null_projection = np.linalg.norm(right_transposed[~retained, _DID_INTERACTION_COLUMN])
    roundoff_tolerance = 8 * gram.shape[0] * np.finfo(right_transposed.dtype).eps
    interaction_identifiable = bool(null_projection <= roundoff_tolerance)
    return inverse, int(np.count_nonzero(retained)), interaction_identifiable


def _did_regression_coefficients(
    design: np.ndarray, outcome: np.ndarray, gram_inverse: np.ndarray
) -> np.ndarray:
    """결과값을 투영해 회귀 계수를 원래 단위로 구함"""
    projected_outcome = design.T @ outcome
    if np.isfinite(projected_outcome).all():
        return gram_inverse @ projected_outcome

    _, outcome_exponent = np.frexp(np.abs(outcome).max())
    with np.errstate(under="ignore"):
        scaled_outcome = np.ldexp(outcome, -outcome_exponent)
        scaled_projection = design.T @ scaled_outcome
        if not np.isfinite(scaled_projection).all():
            raise FloatingPointError("DiD scaled outcome projection contains non-finite values.")
        scaled_coefficients = gram_inverse @ scaled_projection
        return np.ldexp(scaled_coefficients, outcome_exponent)


def _did_regression_residuals(
    design: np.ndarray, outcome: np.ndarray, coefficients: np.ndarray
) -> tuple[np.ndarray, int]:
    """잔차 배열과 원래 단위로 복원하는 2의 거듭제곱 지수를 반환함"""
    residuals = outcome - design @ coefficients
    nonfinite_rows = ~np.isfinite(residuals)
    if not nonfinite_rows.any():
        return residuals, 0

    affected_outcomes = outcome[nonfinite_rows]
    _, exponent = np.frexp(max(np.abs(affected_outcomes).max(), np.abs(coefficients).max()))
    with np.errstate(under="ignore"):
        # 관측값과 계수의 공통 배율을 잔차까지 유지해 적합값의 중간 오버플로를 피함
        scaled_outcomes = np.ldexp(affected_outcomes, -exponent)
        scaled_coefficients = np.ldexp(coefficients, -exponent)
        scaled_residuals = scaled_outcomes - design[nonfinite_rows] @ scaled_coefficients
        restored_residuals = np.ldexp(scaled_residuals, exponent)
        if np.isfinite(restored_residuals).all():
            residuals[nonfinite_rows] = restored_residuals
            return residuals, 0

        # 원래 단위의 잔차가 표현 범위를 넘으면 전체 배열을 같은 배율로 유지함
        np.ldexp(residuals, -exponent, out=residuals)
        residuals[nonfinite_rows] = scaled_residuals
    return residuals, int(exponent)


def _did_standard_error(
    residuals: np.ndarray, degrees_of_freedom: int, variance_factor: float, *, residual_exponent: int = 0
) -> float:
    """잔차와 의사역행렬 대각 성분으로 처치 효과의 표준오차를 원래 단위로 구함

    잔차가 남은 상태에서 표준오차가 0으로 계산되면 수치 오류로 처리함
    """
    with np.errstate(under="ignore"):
        residual_variance = np.sum(residuals**2) / degrees_of_freedom
        effect_variance = residual_variance * variance_factor
        if (
            np.isnan(effect_variance)
            or effect_variance < 0.0
            or (residual_exponent != 0 and variance_factor <= 0.0)
        ):
            raise FloatingPointError("DiD regression produced an invalid effect variance.")
        if np.isfinite(effect_variance) and (
            variance_factor <= 0.0 or min(residual_variance, effect_variance) >= np.finfo(float).tiny
        ):
            scaled_standard_error = np.sqrt(effect_variance)
        else:
            residual_scale = float(np.max(np.abs(residuals)))
            if not np.isfinite(residual_scale):
                raise FloatingPointError("DiD regression produced non-finite residuals.")
            if residual_scale == 0.0:
                return 0.0
            # 분산이 표현 범위를 벗어나면 잔차를 정규화해 표준오차 단위에서 배율을 복원함
            scaled_residuals = residuals / residual_scale
            scaled_residual_std = np.sqrt(np.sum(scaled_residuals**2) / degrees_of_freedom)
            scaled_standard_error = residual_scale * (scaled_residual_std * np.sqrt(variance_factor))
        standard_error = float(np.ldexp(scaled_standard_error, residual_exponent))
        if not np.isfinite(standard_error):
            raise FloatingPointError("DiD regression produced a non-finite standard error.")
        if standard_error == 0.0 and residuals.any():
            raise FloatingPointError("DiD regression produced a zero standard error with nonzero residuals.")
        return standard_error


def _read_single_column(frame: pd.DataFrame, column: str, *, context: str) -> pd.Series:
    """열 이름이 하나의 열을 가리키는지 확인하고 그 열을 반환함"""
    column_label = f"{context} column {column!r}"
    if column not in frame.columns:
        raise ValueError(f"{column_label} is missing.")
    values = frame[column]
    if not isinstance(values, pd.Series):
        raise ValueError(f"{column_label} must identify a single column.")
    return values


def _did_binary_array(values: pd.Series, *, parameter_name: str) -> np.ndarray:
    """처치·시기 열의 0과 1을 회귀용 실수 배열로 반환함"""
    if contains_complex_values(values) or not (values.eq(0) | values.eq(1)).all():
        raise ValueError(f"{parameter_name} must contain only binary values 0 and 1 (column {values.name!r}).")
    return values.to_numpy(dtype=float)


def _fraction_as_float(value: Fraction) -> float:
    """정확한 계산 결과를 실수로 바꾸고 표현 범위를 넘으면 부호 있는 무한대를 반환함"""
    try:
        return float(value)
    except OverflowError:
        return float("inf") if value > 0 else float("-inf")


def _matched_att_and_p_value(treated: np.ndarray, control: np.ndarray) -> tuple[float, float, str | None]:
    """유한한 매칭 결과에서 원 단위 ATT, 쌍별 t 검정 p값과 검정 불가 사유를 반환함"""
    with np.errstate(over="ignore"):
        differences = treated - control
    largest_difference = np.abs(differences).max()

    if np.isinf(largest_difference):
        # 표현 범위를 넘는 차이끼리 상쇄될 수 있으므로 평균까지 분수로 계산함
        exact_att = mean(Fraction(float(t)) - Fraction(float(c)) for t, c in zip(treated, control, strict=True))
        att = _fraction_as_float(exact_att)

        _, exponent = np.frexp(max(np.abs(treated).max(), np.abs(control).max()))
        with np.errstate(under="ignore"):
            differences = np.ldexp(treated, -exponent) - np.ldexp(control, -exponent)
    else:
        att = mean_of_finite_values(differences)
        # 평균에서 벗어난 편차가 최대 차이 절댓값의 두 배까지 커질 수 있어 제곱합에 여유를 둠
        safe_difference = np.sqrt(np.finfo(float).max / differences.size) / 4.0
        if largest_difference > safe_difference:
            _, exponent = np.frexp(largest_difference)
            with np.errstate(under="ignore"):
                differences = np.ldexp(differences, -exponent)

    if differences.size < 2:
        return att, float("nan"), "매칭 쌍이 하나여서 쌍별 차이의 t 검정을 수행할 수 없습니다"

    # 양의 공통 배율은 t 통계량에서 소거됨
    ttest_res = stats.ttest_1samp(differences, popmean=0.0)
    try:
        raw_p_value = ttest_res.pvalue
    except AttributeError:
        raw_p_value = ttest_res[1]
    p_value = float(np.asarray(raw_p_value).item())
    if not np.isfinite(p_value):
        return att, p_value, "쌍별 차이의 t 검정에서 유한한 p값을 계산할 수 없습니다"
    return att, p_value, None


def _standardized_mean_difference(treated: np.ndarray, control: np.ndarray) -> float:
    """비어 있지 않은 유한 공변량 배열의 평균 차이를 표준화함"""
    variance_offset = 1e-8
    with np.errstate(over="ignore", invalid="ignore"):
        pooled_variance = (np.var(treated) + np.var(control)) / 2.0
        smd = (np.mean(treated) - np.mean(control)) / np.sqrt(pooled_variance + variance_offset)
    if np.isfinite(pooled_variance) and np.isfinite(smd):
        return float(smd)

    # 분자와 표준편차에 같은 이진 배율을 적용해 중간 계산의 범위를 줄임
    _, exponent = np.frexp(max(np.abs(treated).max(), np.abs(control).max()))
    with np.errstate(over="ignore", under="ignore"):
        scaled_treated = np.ldexp(treated, -exponent)
        scaled_control = np.ldexp(control, -exponent)
        center = scaled_treated[0]
        mean_difference = np.mean(scaled_treated - center) - np.mean(scaled_control - center)

        treated_std = population_std_at_exponent(treated, exponent)
        control_std = population_std_at_exponent(control, exponent)
        pooled_std = np.hypot(treated_std, control_std) / np.sqrt(2.0)
        # 분산 단위에서 제곱하면 사라질 수 있는 보정항을 표준편차 단위에서 합침
        offset_std = np.ldexp(np.sqrt(variance_offset), -exponent)
        return float(mean_difference / np.hypot(pooled_std, offset_std))
