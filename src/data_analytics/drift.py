# =============================================================================
# 파일명: drift.py
# 경로: src/data_analytics/drift.py
# 목적: PSI 및 KS 검정 기반 데이터 드리프트와 분포 안정성을 감시함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-12-02
# =============================================================================

"""자동 데이터 변화 및 분포 안정성 감지 엔진

모집단 안정성 지수(PSI), Kolmogorov-Smirnov(KS) 검정, Wasserstein 거리, 범주형 카이제곱 검정을 구현함
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from statistics import mean
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from scipy import stats

from data_analytics._numeric_validation import contains_complex_values

logger = logging.getLogger("data_analytics.drift")

PSI_MODERATE_DRIFT_THRESHOLD = 0.10
PSI_CRITICAL_DRIFT_THRESHOLD = 0.25
DEFAULT_PSI_NUM_BINS = 10
DEFAULT_PSI_EPSILON = 1e-4
FLOAT64_EXACT_INTEGER_LIMIT = 2**53
_PSI_QUANTILE_DTYPE = np.dtype(np.float64)
# 백분위 배열에는 구간 수보다 경계가 하나 더 필요함
_MAX_PSI_NUM_BINS = int(np.iinfo(np.intp).max) // _PSI_QUANTILE_DTYPE.itemsize - 1


class DriftInputError(ValueError):
    """드리프트 계산에 사용할 수 없는 입력을 식별하는 오류임"""


def _is_numeric_drift_feature(reference_series: pd.Series) -> bool:
    """기준 열의 자료형으로 수치형 피처를 판정하며 불리언은 범주형으로 분류함"""
    return pd.api.types.is_numeric_dtype(reference_series) and not pd.api.types.is_bool_dtype(reference_series)


def validate_psi_num_bins(num_bins: object) -> int:
    """PSI 구간 수와 경계 배열의 크기를 검사하고 양의 Python 정수로 반환함"""
    if (
        not isinstance(num_bins, (int, np.integer))
        or isinstance(num_bins, (bool, np.timedelta64))
        or num_bins < 1
    ):
        raise DriftInputError("num_bins must be a positive integer.")
    num_bins = int(num_bins)
    if num_bins > _MAX_PSI_NUM_BINS:
        raise DriftInputError(f"num_bins must be at most {_MAX_PSI_NUM_BINS} for the NumPy percentile array.")
    return num_bins


def validate_psi_epsilon(epsilon: object) -> float | np.floating | np.integer:
    """유한한 0 이상의 PSI 평활화 값을 NumPy 계산에서 사용할 수 있게 반환함"""
    if (
        not isinstance(epsilon, (int, float, np.integer, np.floating))
        or isinstance(epsilon, (bool, np.timedelta64))
        or not 0 <= epsilon < np.inf
    ):
        raise DriftInputError("epsilon must be a finite non-negative real number.")
    if isinstance(epsilon, int) and epsilon > np.finfo(float).max:
        try:
            epsilon = np.longdouble(epsilon)
        except (OverflowError, TypeError, ValueError) as exc:
            raise DriftInputError("epsilon must be representable by NumPy floating-point arithmetic.") from exc
        if not np.isfinite(epsilon):
            raise DriftInputError("epsilon must be representable by NumPy floating-point arithmetic.")
    return epsilon


class _NumericPSIOptions(TypedDict, total=False):
    """호출자가 지정한 수치형 PSI 계산 인수임"""

    num_bins: int
    epsilon: float | np.floating | np.integer


@dataclass
class FeatureDriftReport:
    """개별 피처의 PSI, 검정 결과와 드리프트 상태를 저장함

    등급과 경고는 반올림 전 PSI로 정함 `p_value`는 KS 또는 카이제곱 검정의 진단 결과임
    """
    feature_name: str
    feature_type: str  # 수치형 또는 범주형
    psi_score: float
    drift_status: str  # STABLE, MODERATE_DRIFT 또는 CRITICAL_DRIFT임
    p_value: float
    metric_name: str
    metric_value: float
    reference_mean: float | None
    current_mean: float | None
    alert_level: str  # 상태: OK(정상), WARNING(경고), ERROR(오류)


@dataclass
class DatasetDriftSummary:
    """전체 데이터셋의 공변량 변화 및 특성 분포 붕괴 종합 진단을 저장함

    `dataset_drift_detected`는 치명적 드리프트 피처가 하나라도 있거나
    중간 드리프트 피처 수가 `max(1, total_features_evaluated // 3)` 이상이면 True임
    """
    total_features_evaluated: int
    features_with_drift_count: int
    critical_drift_features: list[str]
    moderate_drift_features: list[str]
    dataset_drift_detected: bool
    feature_reports: list[FeatureDriftReport]
    summary_dataframe: pd.DataFrame


class DataDriftDetector:
    """기준 기간과 현재 기간 간의 분포 차이를 통계적으로 검정하여 모델 서빙 품질 저하를 조기 감지함"""

    @staticmethod
    def calculate_psi(
        reference: np.ndarray,
        current: np.ndarray,
        num_bins: int | np.integer = DEFAULT_PSI_NUM_BINS,
        epsilon: float | np.floating | np.integer = DEFAULT_PSI_EPSILON,
    ) -> float:
        """기준 표본과 현재 표본 간 모집단 안정성 지수(PSI)를 계산함

        `num_bins`는 NumPy 경계 배열로 표현할 수 있는 양의 Python 또는 NumPy 정수로 받음
        백분위 경계 계산 중 메모리 할당에 실패하면 요청 구간 수를 담은 `DriftInputError`를 발생시킴
        히스토그램 집계 중 메모리 할당에 실패하면 중복 경계 제거 뒤의 구간 수를 담은 `DriftInputError`를 발생시킴
        결측값을 제외한 한 기간의 표본이 비거나 기준 표본의 서로 다른 백분위 경계가 두 개 미만이면 0.0을 반환함
        `epsilon`은 유한한 0 이상의 실수이며 0이면 평활화를 생략함
        float64 범위를 넘는 Python 정수 `epsilon`은 `np.longdouble`로 변환하며 NumPy 부동소수점 범위에도 표현할 수 없으면 `DriftInputError`를 발생시킴
        평활화를 생략하면 양쪽이 모두 빈 구간의 기여도는 0이며 한쪽에만 관측값이 있는 구간이 있으면 PSI는 무한대임
        실수 표본의 NaN은 제외하고 복소수 및 무한값은 기간을 담은 `ValueError`로 처리함
        """
        num_bins = validate_psi_num_bins(num_bins)
        epsilon = validate_psi_epsilon(epsilon)

        _reject_complex_drift_samples(reference, current)
        ref = reference[~np.isnan(reference)]
        cur = current[~np.isnan(current)]
        _reject_infinite_drift_samples(ref, cur)
        if len(ref) == 0 or len(cur) == 0:
            return 0.0

        score, _ = _calculate_prepared_psi_and_bin_count(ref, cur, num_bins=num_bins, epsilon=epsilon)
        return score

    @staticmethod
    def calculate_wasserstein_distance(
        reference_series: pd.Series, current_series: pd.Series, feature_name: str
    ) -> float:
        """두 수치형 Series의 1차원 Wasserstein 거리를 입력 피처 단위로 반환함

        각 기간에서 관측값을 동일 가중치로 계산함
        결측 제거 후 빈 기간이나 복소수 또는 무한값은 기간과 피처를 담은 `DriftInputError`로 처리함
        거리 계산 결과가 float의 표현 범위를 넘으면 무한대를 반환함
        """
        reference, current, _ = _prepare_numeric_drift_samples(
            reference_series, current_series, feature_name=feature_name
        )
        support, reference_ranks, current_ranks = _rank_drift_samples(reference, current)
        return _wasserstein_distance_for_ranks(support, reference_ranks, current_ranks)

    @classmethod
    def evaluate_numeric_drift(
        cls,
        reference_series: pd.Series,
        current_series: pd.Series,
        feature_name: str,
        alpha: float = 0.05,
        *,
        num_bins: int | np.integer | None = None,
        epsilon: float | np.floating | np.integer | None = None,
    ) -> FeatureDriftReport:
        """연속형 수치 특성의 PSI와 KS 검정으로 분포 변화를 평가함

        `alpha`는 기존 호출과의 호환을 위한 인수임
        `num_bins`로 수치형 PSI에 사용할 양의 정수 구간 수를 지정하며 기본값은 10임
        `epsilon`은 수치형 PSI의 평활화 값이며 기본값은 1e-4이고 0이면 평활화를 생략함
        기준 표본에서 서로 다른 백분위 경계가 두 개 미만이면 PSI는 0.0임 KS 통계량과 p값은 두 표본의 진단 결과임
        실수 변환 중 생긴 NaN도 제외한 표본으로 PSI, KS 검정, 요약 평균을 계산함
        실수 변환이 실패하면 기존 예외에 기간과 피처 이름을 노트로 추가함
        결측값 제외 후 관측값이 없거나 복소수 또는 무한값이 있으면 기간과 피처 이름을 담은 `DriftInputError`를 발생시킴
        PSI 계산 중 발생한 `DriftInputError`에는 피처 이름을 노트로 추가함
        float64의 연속 정수 범위를 넘는 표본은 확장 정밀도로 비교함
        """
        psi_options = _numeric_psi_options(num_bins, epsilon)
        ref, cur, has_large_integers = _prepare_numeric_drift_samples(
            reference_series, current_series, feature_name=feature_name
        )
        ks_samples = _select_drift_ks_samples(ref, cur, has_large_integers=has_large_integers)
        return cls._evaluate_prepared_numeric_drift(ref, cur, feature_name, ks_samples=ks_samples, psi_options=psi_options)

    @classmethod
    def _evaluate_prepared_numeric_drift(
        cls,
        ref: np.ndarray,
        cur: np.ndarray,
        feature_name: str,
        *,
        ks_samples: tuple[np.ndarray, np.ndarray],
        psi_options: _NumericPSIOptions,
        psi_score: float | None = None,
    ) -> FeatureDriftReport:
        """준비한 실수 표본으로 PSI와 KS 검정 및 요약 평균을 계산함"""
        psi = psi_score
        if psi is None:
            psi, _ = cls._calculate_numeric_feature_psi(ref, cur, feature_name, psi_options=psi_options)

        # 두 표본 Kolmogorov-Smirnov 검정
        ks_res = stats.ks_2samp(*ks_samples)
        ks_stat = float(np.asarray(ks_res.statistic).item())
        ks_pval = float(np.asarray(ks_res.pvalue).item())

        return _build_feature_drift_report(
            feature_name=feature_name,
            feature_type="numeric",
            psi=psi,
            p_value=ks_pval,
            metric_name="KS_statistic",
            metric_value=round(ks_stat, 4),
            reference_mean=_drift_report_mean(ref),
            current_mean=_drift_report_mean(cur),
        )

    @classmethod
    def evaluate_categorical_drift(
        cls,
        reference_series: pd.Series,
        current_series: pd.Series,
        feature_name: str,
        alpha: float = 0.05,
    ) -> FeatureDriftReport:
        """범주형 특성의 이산 PSI와 카이제곱 검정으로 분포 변화를 평가함

        `alpha`는 기존 호출과의 호환을 위한 인수임
        결측값 제외 후 관측값이 없으면 기간과 피처 이름을 담은 `DriftInputError`를 발생시킴
        두 기간을 합쳐 관측된 범주가 하나이면 자유도 0에 해당하는 통계량 0과 p값 1을 반환함
        검정 계산 중 발생한 예외에는 피처 이름을 노트로 덧붙여 전달함
        """
        reference_observations, current_observations = _require_drift_observations(
            reference_series, current_series, feature_name=feature_name
        )
        ref = reference_observations.astype(str)
        cur = current_observations.astype(str)

        ref_counts = ref.value_counts(sort=False)
        cur_counts = cur.value_counts(sort=False)
        categories = sorted(set(ref_counts.index).union(cur_counts.index))
        # 교차표의 행은 기준·현재 기간이며 열은 정렬된 범주에 대응함
        contingency = np.stack(
            [
                ref_counts.reindex(categories, fill_value=0).to_numpy(dtype=np.int64),
                cur_counts.reindex(categories, fill_value=0).to_numpy(dtype=np.int64),
            ]
        )

        ref_props = _normalize_psi_proportions(contingency[0], len(ref), DEFAULT_PSI_EPSILON)
        cur_props = _normalize_psi_proportions(contingency[1], len(cur), DEFAULT_PSI_EPSILON)
        psi = float(_sum_psi_contributions(ref_props, cur_props))

        try:
            chi2_res = stats.chi2_contingency(contingency)
            chi2 = float(np.asarray(chi2_res.statistic).item())
            p_val = float(np.asarray(chi2_res.pvalue).item())
        except Exception as exc:
            exc.add_note(f"Calculating the chi-square test for feature {feature_name!r}")
            raise

        return _build_feature_drift_report(
            feature_name=feature_name,
            feature_type="categorical",
            psi=psi,
            p_value=p_val,
            metric_name="Chi2_statistic",
            metric_value=round(chi2, 2),
        )

    @classmethod
    def _calculate_numeric_feature_psi(
        cls,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str,
        *,
        psi_options: _NumericPSIOptions,
        include_bin_count: bool = False,
    ) -> tuple[float, int | None]:
        """피처의 PSI와 요청한 구간 수를 반환하고 PSI 오류에 피처 이름을 추가함"""
        try:
            if include_bin_count:
                return _calculate_prepared_psi_and_bin_count(reference, current, **psi_options)
            return cls.calculate_psi(reference, current, **psi_options), None
        except DriftInputError as exc:
            exc.add_note(f"Calculating PSI for feature {feature_name!r}")
            raise

    @classmethod
    def _evaluate_numeric_drift_with_diagnostics(
        cls,
        reference_series: pd.Series,
        current_series: pd.Series,
        feature_name: str,
        *,
        psi_options: _NumericPSIOptions,
        include_wasserstein: bool,
        include_psi_bin_count: bool,
    ) -> tuple[FeatureDriftReport, float | None, int | None]:
        """수치형 피처의 보고서와 요청한 Wasserstein 거리 및 PSI 구간 수를 반환함"""
        ref, cur, has_large_integers = _prepare_numeric_drift_samples(
            reference_series, current_series, feature_name=feature_name
        )
        ranked_samples = _rank_drift_samples(ref, cur) if include_wasserstein else None
        ks_samples = _select_drift_ks_samples(
            ref, cur, has_large_integers=has_large_integers, ranked_samples=ranked_samples
        )
        psi_score = None
        bin_count = None
        if include_psi_bin_count:
            psi_score, bin_count = cls._calculate_numeric_feature_psi(
                ref, cur, feature_name, psi_options=psi_options, include_bin_count=True
            )
        report = cls._evaluate_prepared_numeric_drift(
            ref, cur, feature_name, ks_samples=ks_samples, psi_options=psi_options, psi_score=psi_score
        )
        distance = _wasserstein_distance_for_ranks(*ranked_samples) if ranked_samples is not None else None
        return report, distance, bin_count

    @classmethod
    def _evaluate_drift_feature(
        cls,
        reference_series: pd.Series,
        current_series: pd.Series,
        feature_name: str,
        *,
        psi_options: _NumericPSIOptions,
        include_wasserstein: bool,
        include_psi_bin_count: bool,
    ) -> tuple[FeatureDriftReport, float | None, int | None]:
        """기준 열의 자료형과 요청 옵션에 따라 피처 보고서와 선택 진단을 반환함"""
        if not _is_numeric_drift_feature(reference_series):
            return cls.evaluate_categorical_drift(reference_series, current_series, feature_name), None, None
        if include_wasserstein or include_psi_bin_count:
            return cls._evaluate_numeric_drift_with_diagnostics(
                reference_series,
                current_series,
                feature_name,
                psi_options=psi_options,
                include_wasserstein=include_wasserstein,
                include_psi_bin_count=include_psi_bin_count,
            )
        return cls.evaluate_numeric_drift(reference_series, current_series, feature_name, **psi_options), None, None

    @classmethod
    def compare_datasets(
        cls,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_cols: Iterable[str] | None = None,
        *,
        include_wasserstein: bool = False,
        include_psi_bin_count: bool = False,
        num_bins: int | np.integer | None = None,
        epsilon: float | np.floating | np.integer | None = None,
    ) -> DatasetDriftSummary:
        """기준과 현재 데이터의 공통 피처를 비교해 분포 변화를 진단함

        `feature_cols`를 지정하면 요청 순서로, 생략하면 기준 데이터의 열 순서로 공통 피처를 평가함 반복된 이름은 요청 횟수만큼 평가함
        `feature_cols` 중 어느 한쪽에만 있는 이름은 제외하고 공통 피처가 없으면 `DriftInputError`를 발생시킴
        수치형 여부는 기준 데이터 열의 dtype으로 정하며 boolean dtype은 범주형으로 평가함
        `feature_cols`는 문자열 열 이름의 반복 입력이며 단일 문자열, 반복할 수 없는 입력 또는 비문자 열 이름은 `DriftInputError`로 거부함
        요약표는 표시용 PSI의 내림차순으로 정렬하고 같은 점수는 피처 평가 순서를 따름
        `feature_reports`와 상태별 피처 목록은 정렬하지 않고 피처 평가 순서를 유지함
        `include_wasserstein`이 참이면 수치형 피처의 거리를 원래 단위로 요약표에 추가함 범주형의 거리는 빈 값임
        `include_psi_bin_count`가 참이면 수치형 PSI의 중복 경계 제거 뒤 구간 수를 추가함 범주형은 빈 값임
        `num_bins`와 `epsilon`은 각각 수치형 PSI의 구간 수와 평활화 값임
        float64 범위를 넘는 Python 정수 `epsilon`은 `np.longdouble`로 변환하며 NumPy 부동소수점 범위에도 표현할 수 없으면 `DriftInputError`를 발생시킴
        비교할 피처가 없거나 어느 기간에든 비교 열 이름이 중복되면 `DriftInputError`를 발생시킴
        수치형 PSI 계산 중 발생한 `DriftInputError`에는 피처 이름을 노트로 추가함
        """
        psi_options = _numeric_psi_options(num_bins, epsilon)
        common_cols = _select_common_drift_features(reference_df, current_df, feature_cols)

        reports: list[FeatureDriftReport] = []
        critical_feats: list[str] = []
        moderate_feats: list[str] = []

        summary_rows: list[dict[str, str | float]] = []
        wasserstein_distances: list[float | None] | None = [] if include_wasserstein else None
        psi_bin_counts: list[int | None] | None = [] if include_psi_bin_count else None

        for col in common_cols:
            rep, distance, bin_count = cls._evaluate_drift_feature(
                reference_df[col],
                current_df[col],
                col,
                psi_options=psi_options,
                include_wasserstein=include_wasserstein,
                include_psi_bin_count=include_psi_bin_count,
            )

            reports.append(rep)
            if wasserstein_distances is not None:
                wasserstein_distances.append(distance)
            if psi_bin_counts is not None:
                psi_bin_counts.append(bin_count)

            if rep.drift_status == "CRITICAL_DRIFT":
                critical_feats.append(col)
            elif rep.drift_status == "MODERATE_DRIFT":
                moderate_feats.append(col)

            summary_rows.append(_drift_summary_row(rep))

        summary_df = _build_drift_summary_dataframe(
            summary_rows, wasserstein_distances=wasserstein_distances, psi_bin_counts=psi_bin_counts
        )

        total_features_evaluated = len(common_cols)
        min_moderate_features = max(1, total_features_evaluated // 3)
        drift_detected = bool(critical_feats) or len(moderate_feats) >= min_moderate_features

        return DatasetDriftSummary(
            total_features_evaluated=total_features_evaluated,
            features_with_drift_count=len(critical_feats) + len(moderate_feats),
            critical_drift_features=critical_feats,
            moderate_drift_features=moderate_feats,
            dataset_drift_detected=drift_detected,
            feature_reports=reports,
            summary_dataframe=summary_df,
        )


def _common_drift_columns(reference_columns: pd.Index, current_columns: pd.Index) -> list[Any]:
    """양쪽에 있는 열 이름을 기준 인덱스의 순서와 반복 그대로 반환함"""
    return [column for column in reference_columns if column in current_columns]


def _select_common_drift_features(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, feature_cols: Iterable[str] | None
) -> list[Any]:
    """입력 형식과 기간별 열 중복을 확인하며 원래 열 이름과 순서로 공통 피처를 고름"""
    if feature_cols is None:
        common_cols = _common_drift_columns(reference_df.columns, current_df.columns)
    else:
        if isinstance(feature_cols, str):
            raise DriftInputError("feature_cols must be an iterable of column-name strings, not a single string.")
        try:
            requested_features = list(feature_cols)
        except TypeError as exc:
            raise DriftInputError("feature_cols must be an iterable of column-name strings.") from exc
        if any(not isinstance(column, str) for column in requested_features):
            raise DriftInputError("feature_cols must contain only column-name strings.")
        common_cols = [
            column for column in requested_features if column in reference_df.columns and column in current_df.columns
        ]
    if not common_cols:
        raise DriftInputError("No features to compare across the reference and current datasets.")

    for window_name, frame in (("reference", reference_df), ("current", current_df)):
        if frame.columns.is_unique:
            continue
        duplicate_columns = frame.columns[frame.columns.duplicated()]
        duplicate_features = dict.fromkeys(column for column in common_cols if column in duplicate_columns)
        if duplicate_features:
            names = ", ".join(map(repr, duplicate_features))
            raise DriftInputError(f"The {window_name} dataset repeats feature names {names}.")
    return common_cols


def _build_feature_drift_report(
    *,
    feature_name: str,
    feature_type: str,
    psi: float,
    p_value: float,
    metric_name: str,
    metric_value: float,
    reference_mean: float | None = None,
    current_mean: float | None = None,
) -> FeatureDriftReport:
    """원래 PSI로 등급과 경고를 정하고 보고용 PSI와 p값을 반올림함"""
    drift_status, alert_level = _classify_psi(psi)
    return FeatureDriftReport(
        feature_name=feature_name,
        feature_type=feature_type,
        psi_score=round(psi, 4),
        drift_status=drift_status,
        p_value=round(p_value, 5),
        metric_name=metric_name,
        metric_value=metric_value,
        reference_mean=reference_mean,
        current_mean=current_mean,
        alert_level=alert_level,
    )


def _drift_summary_row(report: FeatureDriftReport) -> dict[str, str | float]:
    """피처 평가 시점의 표시값을 요약표의 한 행으로 변환함"""
    return {
        "Feature": report.feature_name,
        "Type": report.feature_type,
        "PSI Score": report.psi_score,
        "Status": report.drift_status,
        "Test Metric": f"{report.metric_name}={report.metric_value}",
        "p-value": report.p_value,
        "Alert": report.alert_level,
    }


def _build_drift_summary_dataframe(
    rows: list[dict[str, str | float]],
    *,
    wasserstein_distances: list[float | None] | None,
    psi_bin_counts: list[int | None] | None,
) -> pd.DataFrame:
    """피처 평가 순서로 선택 진단 열을 추가하고 표시용 PSI의 내림차순으로 정렬함"""
    summary_df = pd.DataFrame(rows)
    if wasserstein_distances is not None:
        summary_df["Wasserstein Distance"] = pd.Series(wasserstein_distances, index=summary_df.index, dtype=object)
    if psi_bin_counts is not None:
        summary_df["PSI Bin Count"] = pd.Series(psi_bin_counts, index=summary_df.index, dtype=object)
    return summary_df.sort_values("PSI Score", ascending=False, kind="stable", ignore_index=True)


def _calculate_prepared_psi_and_bin_count(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    num_bins: int = DEFAULT_PSI_NUM_BINS,
    epsilon: float | np.floating | np.integer = DEFAULT_PSI_EPSILON,
) -> tuple[float, int]:
    """정제된 비어 있지 않은 실수 표본과 검증된 옵션으로 PSI와 실제 구간 수를 계산함"""
    try:
        bin_edges = _calculate_psi_bin_edges(reference, num_bins)
    except MemoryError as exc:
        raise DriftInputError(
            f"Could not allocate memory for PSI percentile boundaries (num_bins={num_bins})."
        ) from exc

    if len(bin_edges) < 2:
        return 0.0, 0
    bin_count = len(bin_edges) - 1

    try:
        if _has_large_integer_values(current):
            # 현재 기간에만 큰 정수가 있어도 경계 비교에 확장 정밀도를 사용함
            bin_edges = bin_edges.astype(np.longdouble, copy=False)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        cur_counts, _ = np.histogram(current, bins=bin_edges)
    except MemoryError as exc:
        raise DriftInputError(f"Could not allocate memory for PSI histogram binning (bin_count={bin_count}).") from exc

    if epsilon == 0:
        reference_empty = ref_counts == 0
        current_empty = cur_counts == 0
        if np.any(reference_empty != current_empty):
            return float("inf"), bin_count
        occupied_bins = ~reference_empty
        ref_counts = ref_counts[occupied_bins]
        cur_counts = cur_counts[occupied_bins]

    ref_props = _normalize_psi_proportions(ref_counts, len(reference), epsilon)
    cur_props = _normalize_psi_proportions(cur_counts, len(current), epsilon)
    psi_val = _sum_psi_contributions(ref_props, cur_props)
    return float(np.clip(psi_val, 0.0, None)), bin_count


def _calculate_psi_bin_edges(reference: np.ndarray, num_bins: int) -> np.ndarray:
    """기준 표본의 백분위 경계를 계산하고 중복을 제거함"""
    kind = reference.dtype.kind
    use_extended_precision = False
    if kind in "iuf":
        minimum, maximum = reference.min(), reference.max()
        if minimum == maximum:
            # 상수 표본의 모든 백분위 경계는 같은 값임
            return reference[:1]
        if kind in "iu":
            integer_minimum, integer_maximum = int(minimum), int(maximum)
            use_extended_precision = _integer_bounds_exceed_float64_precision(integer_minimum, integer_maximum) or (
                kind == "i" and integer_maximum - integer_minimum > np.iinfo(reference.dtype).max
            )

    quantiles = np.linspace(0.0, 100.0, num_bins + 1, dtype=_PSI_QUANTILE_DTYPE)
    # 큰 정수의 구분과 넓은 정수 범위의 보간 차이를 확장 정밀도로 보존함
    interpolation_reference = reference.astype(np.longdouble) if use_extended_precision else reference
    with np.errstate(over="ignore", invalid="ignore"):
        bin_edges = np.percentile(interpolation_reference, quantiles)
    overflowed_edges = ~np.isfinite(bin_edges)
    if np.any(overflowed_edges):
        # 보간 구간의 양 끝값 차이가 넘친 경계만 절반 크기에서 다시 계산함
        with np.errstate(under="ignore"):
            scaled_edges = np.percentile(np.ldexp(interpolation_reference, -1), quantiles[overflowed_edges])
            bin_edges[overflowed_edges] = np.ldexp(scaled_edges, 1)
    return np.unique(bin_edges)


def _numeric_psi_options(
    num_bins: int | np.integer | None, epsilon: float | np.floating | np.integer | None
) -> _NumericPSIOptions:
    """호출자가 지정한 PSI 인수만 검증해 전달함"""
    options: _NumericPSIOptions = {}
    if num_bins is not None:
        options["num_bins"] = validate_psi_num_bins(num_bins)
    if epsilon is not None:
        options["epsilon"] = validate_psi_epsilon(epsilon)
    return options


def _rank_drift_samples(reference: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """두 기간을 합친 고유값과 기간별 공통 순위를 반환함"""
    support, ranks = np.unique(np.concatenate((reference, current)), return_inverse=True)
    return support, ranks[: reference.size], ranks[reference.size :]


def _select_drift_ks_samples(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    has_large_integers: bool,
    ranked_samples: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """큰 정수의 순서와 동률을 보존하도록 KS 검정에 쓸 표본을 선택함

    이미 계산한 공통 순위가 있으면 재사용함
    """
    if not has_large_integers:
        return reference, current
    if ranked_samples is None:
        ranked_samples = _rank_drift_samples(reference, current)
    _, reference_ranks, current_ranks = ranked_samples
    return reference_ranks, current_ranks


def _wasserstein_distance_for_ranks(
    support: np.ndarray, reference_ranks: np.ndarray, current_ranks: np.ndarray
) -> float:
    """관측값과 공통 순위로 누적분포 차이를 입력 단위로 적분함"""
    support = support.astype(np.longdouble, copy=False)
    interval_starts = support[:-1]
    interval_ends = support[1:]

    # 같은 관측값의 순위를 공유하며 각 기간에서 해당 값까지의 누적 건수를 구함
    reference_cumulative = np.bincount(reference_ranks, minlength=support.size).cumsum(dtype=np.int64)[:-1]
    current_cumulative = np.bincount(current_ranks, minlength=support.size).cumsum(dtype=np.int64)[:-1]
    reference_size = reference_ranks.size
    current_size = current_ranks.size
    common_denominator = reference_size * current_size
    if common_denominator <= np.iinfo(np.int64).max:
        # 통분한 정수의 차이를 먼저 구해 가까운 두 부동소수점 확률의 차이에서 생기는 오차를 줄임
        gap_counts = np.abs(reference_cumulative * current_size - current_cumulative * reference_size)
        cdf_gap = gap_counts.astype(support.dtype) / common_denominator
    else:
        reference_cdf = reference_cumulative.astype(support.dtype) / reference_size
        current_cdf = current_cumulative.astype(support.dtype) / current_size
        cdf_gap = np.abs(reference_cdf - current_cdf)

    with np.errstate(over="ignore", invalid="ignore"):
        contributions = np.diff(support) * cdf_gap
        wide_intervals = ~np.isfinite(contributions)
        if np.any(wide_intervals):
            # 너비가 표현 범위를 넘으면 구간 끝점에 CDF 차이를 먼저 곱함
            weights = cdf_gap[wide_intervals]
            weighted_ends = interval_ends[wide_intervals] * weights
            weighted_starts = interval_starts[wide_intervals] * weights
            contributions[wide_intervals] = weighted_ends - weighted_starts
        distance = np.sum(contributions)
    if distance > np.finfo(float).max:
        return float("inf")
    return float(distance)


def _has_large_integer_values(observations: np.ndarray | pd.Series) -> bool:
    """float64의 연속 정수 표현 범위를 벗어나는 관측값을 확인함"""
    return pd.api.types.is_integer_dtype(observations.dtype) and _integer_bounds_exceed_float64_precision(
        int(observations.min()), int(observations.max())
    )


def _integer_bounds_exceed_float64_precision(minimum: int, maximum: int) -> bool:
    """정수 표본의 끝값이 float64 연속 정수 표현 범위를 벗어나는지 확인함"""
    return minimum < -FLOAT64_EXACT_INTEGER_LIMIT or maximum > FLOAT64_EXACT_INTEGER_LIMIT


def _drift_report_mean(values: np.ndarray) -> float | None:
    """유한한 표본의 합이 넘치면 정확한 비율로 평균을 다시 계산함"""
    if values.size == 0:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        average = np.mean(values)
    if np.isfinite(average) or not np.isfinite(values).all():
        return round(float(average), 2)

    # 각 자료형의 값을 정확한 분수로 변환해 확장 정밀도와 상쇄된 합을 보존함
    exact_average = mean(Fraction(*value.as_integer_ratio()) for value in values)
    try:
        return round(float(exact_average), 2)
    except OverflowError:
        return float("inf") if exact_average > 0 else float("-inf")


def _normalize_psi_proportions(
    counts: np.ndarray, sample_size: int, epsilon: float | np.floating | np.integer
) -> np.ndarray:
    """기간별 표본 수로 나눈 건수에 평활화를 더하고 합이 1이 되도록 정규화함"""
    proportions = counts / sample_size + epsilon
    # 공통 배율은 정규화에서 소거되므로 큰 평활화 값은 합산 전에 나눔
    if epsilon > 1.0 and epsilon > np.finfo(proportions.dtype).max / (2 * proportions.size):
        proportions /= epsilon
    return proportions / np.sum(proportions)


def _sum_psi_contributions(
    reference_proportions: np.ndarray, current_proportions: np.ndarray
) -> np.floating:
    """정규화한 두 기간의 비율에서 PSI 기여도를 합산함"""
    with np.errstate(over="ignore"):
        ratio = current_proportions / reference_proportions
    log_ratio = np.log(ratio)
    overflowed = np.isinf(ratio)
    if np.any(overflowed):
        # 비율이 표현 범위를 넘긴 구간에서도 개별 로그는 계산할 수 있음
        log_ratio[overflowed] = np.log(current_proportions[overflowed]) - np.log(reference_proportions[overflowed])
    return np.sum((current_proportions - reference_proportions) * log_ratio)


def _classify_psi(psi: float) -> tuple[str, str]:
    """반올림 전 PSI에서 드리프트 등급과 경고 수준을 정함"""
    if psi < PSI_MODERATE_DRIFT_THRESHOLD:
        return "STABLE", "OK"
    if psi < PSI_CRITICAL_DRIFT_THRESHOLD:
        return "MODERATE_DRIFT", "WARNING"
    return "CRITICAL_DRIFT", "ERROR"


def _prepare_numeric_drift_samples(
    reference_series: pd.Series, current_series: pd.Series, *, feature_name: str
) -> tuple[np.ndarray, np.ndarray, bool]:
    """두 기간의 유한 실수 표본과 큰 정수 포함 여부를 반환함"""
    reference_observations, current_observations = _require_drift_observations(
        reference_series, current_series, feature_name=feature_name
    )
    _reject_complex_drift_samples(reference_observations, current_observations, feature_name=feature_name)
    has_large_integers = any(
        _has_large_integer_values(observations)
        for observations in (reference_observations, current_observations)
    )
    # 두 기간은 같은 자료형으로 비교해 큰 정수가 float64에서 같은 값으로 합쳐지는 일을 피함
    comparison_dtype = np.longdouble if has_large_integers else float
    ref = _as_drift_float_array(
        reference_observations, comparison_dtype, window_name="reference", feature_name=feature_name
    )
    cur = _as_drift_float_array(
        current_observations, comparison_dtype, window_name="current", feature_name=feature_name
    )
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    _require_nonempty_drift_samples(ref, cur, feature_name=feature_name)
    _reject_infinite_drift_samples(ref, cur, feature_name=feature_name)
    return ref, cur, has_large_integers


def _require_drift_observations(
    reference: pd.Series, current: pd.Series, *, feature_name: str
) -> tuple[pd.Series, pd.Series]:
    """결측값을 제외한 관측값을 반환하고 빈 기간의 피처를 오류에 표시함"""
    reference_observations = reference.dropna()
    current_observations = current.dropna()
    _require_nonempty_drift_samples(reference_observations, current_observations, feature_name=feature_name)
    return reference_observations, current_observations


def _require_nonempty_drift_samples(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    *,
    feature_name: str,
) -> None:
    """두 기간에 남은 관측값이 있는지 확인함"""
    for window_name, observations in (("reference", reference), ("current", current)):
        if observations.size == 0:
            raise DriftInputError(f"The {window_name} feature {feature_name!r} has no observations.")


def _as_drift_float_array(
    observations: pd.Series,
    dtype: type[float] | type[np.longdouble],
    *,
    window_name: str,
    feature_name: str,
) -> np.ndarray:
    """지정한 실수형으로 변환하고 실패 단계의 기간과 피처를 예외 노트에 담음"""
    try:
        return observations.values.astype(dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        exc.add_note(f"Converting the {window_name} feature {feature_name!r} to floating-point values")
        raise


def _reject_complex_drift_samples(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    *,
    feature_name: str | None = None,
) -> None:
    """복소수 표본을 실수 계산에 넘기기 전에 검사함"""
    for window_name, sample in (("reference", reference), ("current", current)):
        if sample.size and contains_complex_values(sample):
            target = "sample" if feature_name is None else f"feature {feature_name!r}"
            raise DriftInputError(f"The {window_name} {target} contains complex values.")


def _reject_infinite_drift_samples(
    reference: np.ndarray, current: np.ndarray, *, feature_name: str | None = None
) -> None:
    """무한값이 발견된 기간과 피처 이름을 오류에 담음"""
    for window_name, sample in (("reference", reference), ("current", current)):
        if np.isinf(sample).any():
            target = "sample" if feature_name is None else f"feature {feature_name!r}"
            raise DriftInputError(f"The {window_name} {target} contains infinite values.")
