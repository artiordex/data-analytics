# =============================================================================
# 파일명: _formatting.py
# 경로: src/data_analytics/_formatting.py
# 목적: 분석 요약과 CLI에서 공통으로 사용하는 표시 형식을 제공함
# 작성자: AI전략팀
# 작성일: 2026-11-29
# 수정일: 2026-11-29
# =============================================================================

"""분석 요약과 CLI의 값 표시 형식을 제공함"""

from math import copysign


def format_signed_won(amount: float, format_spec: str) -> str:
    """금액 크기에 지정한 숫자 서식을 적용하고 원화 기호 앞에 부호를 붙임"""
    sign = "-" if copysign(1.0, amount) < 0 else "+"
    return f"{sign}₩{abs(amount):{format_spec}}"
