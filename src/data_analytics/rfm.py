# =============================================================================
# 파일명: rfm.py
# 경로: src/data_analytics/rfm.py
# 목적: RFM(최신성, 빈도, 금액) 기반 고객 세그먼테이션을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""RFM(최근성, 빈도, 구매액) 기반 고객 세분화 엔진"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd

logger = logging.getLogger("data_analytics.rfm")


class RFMAnalyzer:
    """거래 이력을 집계하여 Recency, Frequency, Monetary 점수를 부여하고 고객층을 세분화함"""

    SEGMENT_RULES = [
        # (세그먼트명, R·F 조건, 설명, 권장안)
        (
            "Champions",
            (4, 5),
            (4, 5),
            "최근 결제, 최고 빈도, 최고 결제액의 핵심 고객",
            "신규 기능 베타 초대, VIP 전담 혜택, 로열티 프로그램",
        ),
        (
            "Loyal Customers",
            (3, 5),
            (3, 5),
            "지속적으로 서비스를 활발히 이용하는 충성 고객",
            "상위 플랜 업셀링(Upsell), 리뷰 및 레퍼런스 요청",
        ),
        (
            "Potential Loyalists",
            (4, 5),
            (1, 3),
            "최근 유입되었으나 아직 결제 횟수가 적은 유망 고객",
            "온보딩 지원, 추가 결제 유도 프로모션",
        ),
        (
            "At Risk",
            (1, 2),
            (3, 5),
            "과거 결제 빈도는 높았으나 최근 이용이 중단된 고객",
            "이탈 방지 리인게이지먼트 이메일, 특별 할인 쿠폰",
        ),
        (
            "Cant Lose Them",
            (1, 2),
            (4, 5),
            "과거 매출 기여도가 극히 높았으나 이탈한 핵심 고객",
            "전담 매니저의 직접 연락, 심층 인터뷰 및 맞춤 재계약 제안",
        ),
        (
            "Hibernating",
            (1, 2),
            (1, 2),
            "이용 빈도가 낮고 오랫동안 활동이 없는 휴면 고객",
            "브랜드 재각인 뉴스레터, 가벼운 재방문 유도",
        ),
        ("Promising", (3, 4), (1, 2), "비교적 최근 가입한 일반 사용자", "핵심 가치 제안 및 사용 가이드 제공"),
        ("Needs Attention", (2, 3), (2, 3), "평균적인 활동성을 보이는 일반 고객", "한정 혜택을 통한 활동성 증대 유도"),
    ]

    @classmethod
    def calculate_rfm(
        cls,
        df: pd.DataFrame,
        user_col: str = "user_id",
        date_col: str = "transaction_date",
        amount_col: str = "amount",
        reference_date: datetime | None = None,
    ) -> pd.DataFrame:
        """고객별 최근 구매일(일수), 구매 빈도(주문 수), 구매액을 계산함"""
        temp = df.copy()
        temp[date_col] = pd.to_datetime(temp[date_col])

        if reference_date is None:
            # 최대 거래일 다음 날을 분석 기준일로 사용
            ref_dt = pd.to_datetime(temp[date_col].max()) + timedelta(days=1)
        else:
            ref_dt = pd.to_datetime(reference_date)

        # 사용자별 집계
        rfm = (
            temp.groupby(user_col)
            .agg(
                recency=(date_col, lambda x: (ref_dt - x.max()).days),
                frequency=(date_col, "count"),
                monetary=(amount_col, "sum"),
                first_transaction=(date_col, "min"),
                last_transaction=(date_col, "max"),
            )
            .reset_index()
        )

        # 첫 구매 후 경과 일수 계산
        rfm["tenure_days"] = (ref_dt - rfm["first_transaction"]).dt.days
        rfm["avg_order_value"] = (rfm["monetary"] / rfm["frequency"]).round(2)

        # 분위수로 R·F·M 점수를 1~5로 산정
        # 최근성: 경과 일수가 짧을수록 높은 점수(5점이 최고)
        rfm["r_score"] = pd.qcut(rfm["recency"].rank(method="first"), q=5, labels=[5, 4, 3, 2, 1]).astype(int)

        # 빈도: 횟수가 많을수록 점수 상승
        # 빈도값이 드물면 qcut 경계가 중복될 수 있어 rank 또는 cut 사용
        rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)

        # 구매액: 지출이 많을수록 점수 상승
        rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)

        # RFM 점수 문자열과 종합 점수 결합
        rfm["rfm_score"] = rfm["r_score"].astype(str) + rfm["f_score"].astype(str) + rfm["m_score"].astype(str)
        rfm["rfm_index"] = (rfm["r_score"] * 0.2 + rfm["f_score"] * 0.3 + rfm["m_score"] * 0.5).round(2)

        # 세그먼트 분류
        rfm["segment"] = rfm.apply(cls._classify_segment, axis=1)

        return rfm

    @classmethod
    def _classify_segment(cls, row: pd.Series) -> str:
        r = row["r_score"]
        f = row["f_score"]

        for name, r_range, f_range, _, _ in cls.SEGMENT_RULES:
            if (r_range[0] <= r <= r_range[1]) and (f_range[0] <= f <= f_range[1]):
                return name
        return "Others"

    @classmethod
    def summarize_segments(cls, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """세그먼트별 고객 수, 총매출, 평균 주문 금액을 요약함"""
        total_customers = len(rfm_df)
        total_revenue = rfm_df["monetary"].sum()

        summary = (
            rfm_df.groupby("segment")
            .agg(
                customer_count=("user_id", "count"),
                avg_recency_days=("recency", "mean"),
                avg_frequency=("frequency", "mean"),
                avg_monetary=("monetary", "mean"),
                total_revenue=("monetary", "sum"),
                avg_aov=("avg_order_value", "mean"),
            )
            .reset_index()
        )

        summary["customer_pct"] = ((summary["customer_count"] / total_customers) * 100.0).round(1)
        summary["revenue_pct"] = ((summary["total_revenue"] / total_revenue) * 100.0).round(1)

        # 권장안 매핑
        rec_map = {name: rec for name, _, _, _, rec in cls.SEGMENT_RULES}
        summary["strategy"] = summary["segment"].map(lambda s: rec_map.get(s, "맞춤 프로모션"))

        # 총매출 내림차순 정렬
        summary = summary.sort_values("total_revenue", ascending=False).reset_index(drop=True)
        return summary
