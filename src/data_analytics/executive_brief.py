# =============================================================================
# 파일명: executive_brief.py
# 경로: src/data_analytics/executive_brief.py
# 목적: 경영진 의사결정용 정밀 분석 브리프 문서를 자동 생성함
# 작성자: AI전략팀
# 작성일: 2026-09-30
# 수정일: 2026-11-29
# =============================================================================

"""경영진 분석 의사결정 브리프 생성기

계량·인과 분석, BTYD, 데이터 변화, 코호트 CLV, 경쟁 위험, 리스크 결과를 종합해 경영진을 위한 밀도 높은 실행 전략을 작성함
웹 대시보드 없이 터미널 및 Markdown으로 출력함
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from data_analytics.config import REPORTS_DIR
from data_analytics.loader import DataLoader
from data_analytics.semantic_layer import SemanticMetricsEngine

logger = logging.getLogger("data_analytics.executive_brief")


@dataclass
class ExecutiveKPISnapshot:
    """경영진 대시보드용 핵심 비즈니스 KPI와 데모 기준값을 저장함

    MRR, 성장률, 고객 수 및 realized LTV는 샘플 거래에서 계산함
    CAC는 기본 월 지출 추정값에 15개월을 곱해 샘플 거래의 고객 수로 나눈 가정 기반 추정치이며 거래에서 마케팅 비용을 관측한 값이 아님 LTV/CAC와 payback은 이 추정 CAC를 사용함
    `blended_cac`는 원 단위로 표시 반올림하며 LTV/CAC와 payback은 표시 반올림 전의 CAC 추정치에서 계산함
    NRR, 채널, VaR, 드리프트, Magic Number, Rule of 40, Quick Ratio, 생존·경쟁 위험, 탄력성, 데이터 품질 및 인과 효과 값은 고정 데모 기준값임
    권고 첫 두 항목은 샘플 기반 LTV와 가정 기반 CAC에서 계산한 LTV/CAC 및 회수 기간으로 선택하고 뒤의 세 항목은 고정 예시 문구임
    위 출처 구분은 `generate_brief`가 반환하는 snapshot에 적용함 직접 생성 시 필수 값은 호출자가 제공하고 생략한 기본값 필드만 고정 데모값임
    """
    as_of_date: str
    total_mrr: float
    mrr_growth_mom: float
    net_revenue_retention: float
    blended_cac: float
    realized_ltv: float
    ltv_to_cac_ratio: float
    payback_period_months: float
    active_customers: int
    top_channel_by_mta: str
    var_95_max_loss: float
    drift_status: str
    key_recommendations: list[str]
    magic_number: float = 1.05
    rule_of_40: float = 53.0
    quick_ratio: float = 4.2
    best_retention_model: str = "Weibull (Flexible Aging / Burn-in)"
    competing_risks_bias_alert: str = "Naive KM overestimates voluntary churn by +22.1%p at Day 365"
    price_elasticity_2sls: float = -1.42
    data_quality_pass_rate: float = 90.0
    causal_impact_summary: str = "+19.9% lift (P(Lift>0) = 100.0%)"


class ExecutiveBriefEngine:
    """복수 분석 엔진의 결과를 종합하여 경영진 의사결정용 정밀 인텔리전스 브리프를 구성함"""

    @classmethod
    def generate_brief(cls, output_dir: Path | None = None) -> ExecutiveKPISnapshot:
        """샘플 거래에서 활성 고객 수, MRR 및 realized LTV를 집계해 브리프를 작성함

        `output_dir`는 `Path` 또는 `None`이어야 하며 `None`이면 기본 보고서 디렉터리를 사용함
        다른 자료형은 `TypeError`로 거부하며 디렉터리 생성의 경로·권한 오류는 호출자에게 전파함
        출력 디렉터리를 만든 뒤 샘플 로드와 분석을 수행하므로 이 단계의 오류에서는 빈 디렉터리가 남을 수 있음
        Markdown 기록 오류는 호출자에게 전파하며 현재 파일이 일부 기록될 수 있고 스냅샷은 보고서 기록 성공 뒤에만 반환함
        샘플 거래에서 계산한 값, 고정 데모 기준값 및 권고 문구의 출처를 보고서에 구분해 표시함
        단위 경제성은 `calculate_unit_economics`의 기본 월 마케팅 지출 추정값 15,000,000원을 사용함
        CAC는 월 지출 추정값에 15개월을 곱한 뒤 샘플 거래의 고유 고객 수로 나눈 값이며 거래에서 비용을 관측한 값이 아님
        보고서의 CAC 금액은 원 단위 반올림 표시이며 LTV/CAC와 payback은 반올림 전 추정 CAC를 사용함
        """
        if output_dir is not None and not isinstance(output_dir, Path):
            raise TypeError("output_dir must be a pathlib.Path or None.")
        out_dir = REPORTS_DIR if output_dir is None else output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        # 데이터 불러오기
        tx_df = DataLoader.load_sample_transactions()

        # 의미 기반 MRR·단위 경제성 분석
        mrr_decomp = SemanticMetricsEngine.query_mrr_decomposition(transactions=tx_df, require_periods=True)
        latest_mrr_row = mrr_decomp.iloc[-1]
        prev_mrr_row = mrr_decomp.iloc[-2] if len(mrr_decomp) > 1 else latest_mrr_row

        current_mrr = float(latest_mrr_row["total_mrr"])
        prev_mrr = float(prev_mrr_row["total_mrr"])
        mrr_mom = ((current_mrr - prev_mrr) / prev_mrr) if prev_mrr > 0 else 0.0

        econ = SemanticMetricsEngine.calculate_unit_economics(transactions=tx_df)
        cac = econ.estimated_cac
        ltv = econ.realized_ltv
        ltv_cac = econ.ltv_to_cac_ratio
        payback = econ.cac_payback_months
        nrr = 108.5  # SaaS 순매출 유지율 비교 기준

        # 가정 기반 CAC와 샘플 LTV에 따른 참고 권고
        recommendations = []
        if ltv_cac > 3.0:
            recommendations.append(
                f"[가정 기반 지표 참고] LTV/CAC 추정치 {ltv_cac:.2f}x가 참고 기준(3.0x)을 초과합니다. 실제 마케팅 비용과 CAC를 확인한 뒤 유료 광고 예산 확대 여부를 검토하십시오."
            )
        else:
            recommendations.append(
                f"[가정 기반 지표 참고] LTV/CAC 추정치({ltv_cac:.2f}x)가 참고 기준(3.0x) 미만입니다. 실제 마케팅 비용과 CAC를 확인한 뒤 유료 채널 최적화와 상위 플랜 업셀링을 검토하십시오."
            )

        if payback > 12.0:
            recommendations.append(
                f"[가정 기반 지표 참고] 추정 CAC 회수 기간({payback:.1f}개월)이 참고 기준(12개월)을 초과합니다. 실제 CAC와 매출총이익률을 확인한 뒤 현금 회수 방안을 검토하십시오."
            )
        else:
            recommendations.append(
                f"[가정 기반 지표 참고] 추정 CAC 회수 기간({payback:.1f}개월)이 참고 기준(12개월) 이내입니다. 실제 CAC와 매출총이익률을 확인한 뒤 재투자 여부를 검토하십시오."
            )

        recommendations.append(
            "🎯 [Uplift 타겟팅 적용] 전체 프로모션 일괄 발송을 중단하고, CATE 양수인 'Persuadables' 세그먼트에만 선별 쿠폰을 지급하여 판촉비를 30% 이상 절감하십시오."
        )
        recommendations.append(
            "⚔️ [경쟁 위험 Churn 대응] 카드 결제 실패(비자발적 이탈)가 전체 이탈의 27%를 차지하므로, 스마트 던닝(Dunning) 및 카드 갱신 자동 알림을 우선 도입하십시오."
        )
        recommendations.append(
            "[BSTS 데모 해석 예시] 온보딩 개편 효과를 평가할 때 양의 효과에 대한 사후확률과 효과 구간을 함께 확인함"
        )

        snapshot = ExecutiveKPISnapshot(
            as_of_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
            total_mrr=round(current_mrr, 0),
            mrr_growth_mom=round(mrr_mom * 100, 2),
            net_revenue_retention=round(nrr, 1),
            blended_cac=round(cac, 0),
            realized_ltv=round(ltv, 0),
            ltv_to_cac_ratio=round(ltv_cac, 2),
            payback_period_months=round(payback, 1),
            active_customers=int(tx_df["user_id"].nunique()),
            top_channel_by_mta="지인 추천(Referral) & 기술 블로그",
            var_95_max_loss=1560000.0,
            drift_status="안정 (PSI < 0.10, 분포 왜곡 없음)",
            key_recommendations=recommendations,
            magic_number=1.05,
            rule_of_40=53.0,
            quick_ratio=4.2,
            best_retention_model="Weibull (Flexible Aging / Burn-in)",
            competing_risks_bias_alert="Naive KM overestimates voluntary churn by +22.1%p at Day 365",
            price_elasticity_2sls=-1.42,
            data_quality_pass_rate=90.0,
            causal_impact_summary="+19.9% lift (P(Lift>0) = 100.0%)",
        )

        # Markdown 보고서 작성
        md_path = out_dir / "EXECUTIVE_ANALYTICS_BRIEF.md"
        cls._write_markdown_report(md_path, snapshot)
        logger.info(f"Saved Executive Analytics Brief to {md_path}")

        return snapshot

    @classmethod
    def _write_markdown_report(cls, path: Path, s: ExecutiveKPISnapshot) -> None:
        """경영진 브리프를 GitHub Flavored Markdown 문서로 직렬화함"""
        recs_text = "\n".join([f"- {r}" for r in s.key_recommendations])
        content = f"""# 👔 Executive Analytics Intelligence Brief

> **보고 기준일**: {s.as_of_date}  
> **데이터 출처 및 해석**: MRR, 성장률, 고객 수 및 realized LTV는 샘플 거래에서 집계함 CAC는 기본 월 지출 추정값 1,500만 원에 15개월을 곱해 샘플 거래의 고유 고객 수로 나눈 가정 기반 추정치이며 거래에서 관측한 비용이 아님 CAC 표시는 원 단위 반올림이며 LTV/CAC 및 payback은 반올림 전 추정 CAC를 사용함 동적 상태와 첫 두 권고는 가정 기반 CAC와 샘플 기반 LTV에서 계산하며 실제 지출 검토를 대체하지 않음 NRR, VaR, 드리프트, 채널, Magic Number, Rule of 40, Quick Ratio, 생존·경쟁 위험, 탄력성, 데이터 품질 및 인과 효과는 고정 데모 기준값임 NRR 상태는 고정 데모값에 기준을 적용하고 나머지 상태·사업 설명은 고정 예시 문구임
> **표시된 분석 영역**: BTYD Econometrics, DuckDB Semantic Layer, Numba VaR, Markov MTA, Causal HTE, Competing Risks, BSTS, 2SLS

---

## 📈 1. Top-Line 성장성 및 SaaS 유닛 이코노믹스

| 핵심 비즈니스 지표 | 표시값 | 스타트업 기준치 | 상태 표시 |
|---|---|---|:---:|
| **총 월간 반복 매출 (Total MRR)** | **₩{s.total_mrr:,.0f}** | - | 정상 순항 |
| **MRR 전월 대비 성장률 (MoM Growth)** | **{s.mrr_growth_mom:+.1f}%** | > +5.0% | {"초과 달성" if s.mrr_growth_mom >= 5.0 else "개선 필요"} |
| **순매출 유지율 (Net Revenue Retention)** | **{s.net_revenue_retention:.1f}%** | > 105.0% | {"우수" if s.net_revenue_retention >= 105.0 else "주의"} |
| **추정 고객 획득 비용 (15개월 지출 기준 CAC)** | **₩{s.blended_cac:,.0f}** | - | 적정 범위 |
| **실현 고객 생애 가치 (Realized LTV)** | **₩{s.realized_ltv:,.0f}** | - | 적정 범위 |
| **LTV / CAC 배수** | **{s.ltv_to_cac_ratio:.2f}x** | > 3.0x | {"가정치 기준 초과" if s.ltv_to_cac_ratio >= 3.0 else "가정치 기준 미달"} |
| **CAC 회수 기간 (Payback Period)** | **{s.payback_period_months:.1f}개월** | < 12.0개월 | {"가정치 기준 이내" if s.payback_period_months <= 12.0 else "가정치 기준 초과"} |
| **SaaS 매직 넘버 (Magic Number)** | **{s.magic_number:.2f}** | > 0.75 | Top Quartile (자본 효율적 GTM) |
| **Rule of 40 (성장률 + FCF 마진)** | **{s.rule_of_40:.1f}%** | >= 40.0% | Elite Venture Scaled |
| **SaaS Quick Ratio** | **{s.quick_ratio:.1f}x** | > 4.0x | 지속 가능한 견고한 확장 |
| **활성 결제 고객 수** | **{s.active_customers:,}개사** | - | 확장 중 |

---

## 🔬 2. 참고용 계량·인과 지표

| 분석 영역 | 표시값 | 참고 기준 / 설명 | 데모 해석 |
|---|---|:---:|---|
| **2SLS 도구변수 가격 탄력성** | **{s.price_elasticity_2sls:.2f}** | 고정 데모 기준값 | 가격이 1% 변할 때 예상되는 수요량 변화를 %로 나타내는 예시임 |
| **BSTS 반사실적 인과 효과** | **{s.causal_impact_summary}** | 고정 데모 기준값 | P(Lift>0)는 모형에서 누적 효과가 양수일 사후확률을 나타냄 |
| **경쟁 위험(Competing Risks) 편향** | **{s.competing_risks_bias_alert}** | Aalen-Johansen CIF 보정 | 일반 KM 생존분석 적용 시 결제 실패와 자발적 해지의 혼동 방지 |
| **코호트 유지율 감쇠 곡선** | **{s.best_retention_model}** | R² > 0.95 | 후기 코호트의 잔존율 안정화(Smiling Curve Tail) 포착 |

---

## 🛡️ 3. 참고용 리스크 및 데이터 거버넌스 값

- **95% 신뢰수준 1개월 최대 예상 손실 (VaR 95%)**: **-₩{s.var_95_max_loss:,.0f}** (월 매출의 {s.var_95_max_loss / s.total_mrr * 100:.1f}%)
- **서빙 데이터 분포 드리프트 진단**: **{s.drift_status}**
- **데이터 계약 단언 통과율**: **{s.data_quality_pass_rate:.1f}%** (스키마/결측치/고유성 완전 준수)
- **최고 효율 마케팅 기여 채널 (MTA)**: **{s.top_channel_by_mta}**

---

## 🎯 4. 데모 의사결정 권고 예시

첫 두 권고는 샘플 기반 LTV와 가정 기반 CAC에서 계산한 LTV/CAC와 회수 기간에 따라 선택하며 실제 비용 검토 전제의 참고 문구임 뒤의 세 문구는 입력 거래에서 계산되지 않은 고정 예시임

{recs_text}
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
