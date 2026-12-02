# =============================================================================
# 파일명: _numeric_validation.py
# 경로: src/data_analytics/_numeric_validation.py
# 목적: 수치 입력을 검사하고 평균·표준편차·유효 표본 크기 계산을 지원함
# 작성자: AI전략팀
# 작성일: 2026-11-28
# 수정일: 2026-11-29
# =============================================================================

"""수치 입력의 제약을 검사하고 평균·표준편차·유효 표본 크기를 계산함"""

from statistics import mean

import numpy as np
import pandas as pd


def is_finite_number(value: object) -> bool:
    """표시 가능한 유한 실수 여부를 반환함"""
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError, OverflowError):
        return False


def is_finite_nonnegative_real_scalar(value: object) -> bool:
    """수치 변환 없이 유한한 비음수 실수 스칼라인지 확인함"""
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(
        value, (bool, np.bool_, np.timedelta64)
    ):
        return False
    try:
        return bool(np.isfinite(value)) and bool(value >= 0)
    except (TypeError, ValueError, OverflowError):
        return False


def mean_of_finite_values(values: np.ndarray) -> float:
    """유한한 값의 합이 표현 범위를 넘으면 정확한 비율로 평균을 계산함"""
    with np.errstate(over="ignore", invalid="ignore"):
        average = float(values.mean())
    if np.isfinite(average):
        return average
    return mean(map(float, values))


def kish_effective_sample_size(weights: np.ndarray, group_size: int) -> float:
    """비음수 부동소수점 가중치 합의 제곱을 제곱합으로 나눠 Kish 유효 표본 크기를 반환함

    두 합은 양수이며 계산에 필요한 제곱을 실수로 표현할 수 있어야 함
    `group_size`는 집단의 행 수이며 가중치 배열에는 집단 밖 행의 0도 들어갈 수 있음
    """
    weight_sum = float(np.sum(weights))
    squared_weight_sum = float(np.dot(weights, weights))
    effective_size = weight_sum**2 / squared_weight_sum
    # 부동소수점 오차로 인한 이론 범위 이탈을 보정함
    return min(float(group_size), max(1.0, effective_size))


def scaled_population_std(values: np.ndarray) -> tuple[np.floating, np.integer]:
    """비어 있지 않은 유한 실수 1차원 배열의 모표준편차를 이진 배율에서 계산함

    `(scaled_std, exponent)`를 반환하며 `np.ldexp(scaled_std, exponent)`로 원래 단위에 환산함
    """
    _, exponent = np.frexp(np.abs(values).max())
    scaled = np.ldexp(values, -exponent)
    return np.std(scaled - scaled[0]), exponent


def population_std_at_exponent(values: np.ndarray, exponent: int | np.integer) -> np.floating:
    """비어 있지 않은 유한 실수 1차원 배열의 모표준편차를 `2**exponent`로 나눈 값을 반환함"""
    # 분산을 구하기 전에 공통 배율로 나누면 범위가 작은 집단의 변동이 사라질 수 있음
    scaled_std, group_exponent = scaled_population_std(values)
    return np.ldexp(scaled_std, group_exponent - exponent)


def validate_real_numeric_series(values: pd.Series, *, parameter_name: str) -> None:
    """Series가 불리언과 복소수를 제외한 수치형인지 확인함"""
    if (
        not pd.api.types.is_numeric_dtype(values.dtype)
        or pd.api.types.is_bool_dtype(values.dtype)
        or pd.api.types.is_complex_dtype(values.dtype)
    ):
        raise ValueError(f"{parameter_name} must contain real numeric values.")


def validate_finite_numeric_series(values: pd.Series, *, parameter_name: str) -> np.ndarray:
    """Series를 유한 실수 배열로 반환하며 결측·비유한 값을 거부함"""
    validate_real_numeric_series(values, parameter_name=parameter_name)
    numeric_values = values.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(numeric_values).all():
        raise ValueError(f"{parameter_name} must contain finite values.")
    return numeric_values


def validate_nonnegative_integer_series(values: pd.Series, *, parameter_name: str) -> np.ndarray:
    """Series를 유한한 비음수 정수 배열로 반환함"""
    numeric_values = validate_finite_numeric_series(values, parameter_name=parameter_name)
    if (numeric_values < 0).any() or (numeric_values != np.floor(numeric_values)).any():
        raise ValueError(f"{parameter_name} must contain finite non-negative integer counts.")
    return numeric_values


def validate_integer_count(value: object, *, parameter_name: str, allow_zero: bool = False) -> int:
    """양의 정수 개수를 Python 정수로 반환하며 허용 옵션에 따라 0도 받음"""
    minimum = 0 if allow_zero else 1
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.timedelta64))
        or value < minimum
    ):
        requirement = "a non-negative integer" if allow_zero else "a positive integer"
        raise ValueError(f"{parameter_name} must be {requirement}.")
    return int(value)


def contains_complex_values(values: object) -> bool:
    """복소수 자료형 또는 객체 배열의 복소수 원소가 있는지 확인함"""
    if isinstance(values, (np.ndarray, pd.Series, pd.DataFrame)):
        array = np.asarray(values)
    else:
        array = np.asarray(values, dtype=object)
    return np.iscomplexobj(array) or (
        array.dtype.kind == "O"
        and any(isinstance(value, (complex, np.complexfloating)) for value in array.flat)
    )


def coerce_finite_real_array(values: pd.Series, *, parameter_name: str) -> np.ndarray:
    """수치 문자열을 포함한 열을 유한 실수 배열로 변환함"""
    error_message = f"{parameter_name} must contain finite real values."
    if contains_complex_values(values):
        raise ValueError(error_message)
    try:
        with np.errstate(over="ignore"):
            numeric_values = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error_message) from exc
    if not np.isfinite(numeric_values).all():
        raise ValueError(error_message)
    return numeric_values
