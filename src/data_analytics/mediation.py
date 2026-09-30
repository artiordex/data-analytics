# =============================================================================
# 파일명: mediation.py
# 경로: src/data_analytics/mediation.py
# 목적: 인과 매개분석을 통해 직접 효과와 간접 효과 메커니즘을 분해함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""인과 매개 분석 엔진(직접·간접 효과 분해)

제품 기능이나 개입의 전체 인과 효과를 자연 직접 효과(NDE), 매개 변수를 통한 자연 간접 효과(NIE), 매개 비율(PM)로 분해함. Sobel 점근 검정, 델타 방법 표준 오차, 부트스트랩 신뢰구간을 제공함
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

logger = logging.getLogger("data_analytics.mediation")


@dataclass
class MediationResult:
    """인과 매개분석의 총 효과, 자연 직접 효과(NDE), 자연 간접 효과(NIE) 및 매개 비율을 저장함"""
    treatment_var: str
    mediator_var: str
    outcome_var: str
    total_effect: float
    total_effect_p_value: float
    natural_direct_effect: float
    direct_effect_p_value: float
    natural_indirect_effect: float
    indirect_effect_p_value: float  # Sobel 검정 p값
    proportion_mediated: float  # NIE / 총효과(비율)
    sobel_z_stat: float
    ci_95_indirect: tuple[float, float]
    summary_text: str


class CausalMediationEngine:
    """처치가 중간 매개자를 거쳐 결과에 미치는 직간접 인과 메커니즘을 통계적으로 분해함"""

    @classmethod
    def fit_mediation(
        cls,
        df: pd.DataFrame,
        treatment_col: str,
        mediator_col: str,
        outcome_col: str,
        covariate_cols: list[str] | None = None,
        n_bootstraps: int = 500,
        random_state: int = 42,
    ) -> MediationResult:
        """경로 분석으로 직접 효과, 간접 효과, 매개 비율을 추정함"""
        clean_df = df.dropna().copy()
        covariates = covariate_cols or []

        M = clean_df[mediator_col].values.astype(float)
        Y = clean_df[outcome_col].values.astype(float)

        # -------------------------------------------------------------
        # 총효과 모형: Y ~ T + X
        # -------------------------------------------------------------
        tot_X_cols = [treatment_col] + covariates
        tot_X = sm.add_constant(clean_df[tot_X_cols])
        tot_model = sm.OLS(Y, tot_X).fit()
        total_effect = float(tot_model.params[treatment_col])
        tot_p = float(tot_model.pvalues[treatment_col])

        # -------------------------------------------------------------
        # 매개변수 모형: M ~ T + X(경로 a)
        # -------------------------------------------------------------
        med_X_cols = [treatment_col] + covariates
        med_X = sm.add_constant(clean_df[med_X_cols])
        med_model = sm.OLS(M, med_X).fit()
        path_a = float(med_model.params[treatment_col])
        path_a_se = float(med_model.bse[treatment_col])

        # -------------------------------------------------------------
        # 결과 모형: Y ~ T + M + X(경로 c'와 b)
        # -------------------------------------------------------------
        out_X_cols = [treatment_col, mediator_col] + covariates
        out_X = sm.add_constant(clean_df[out_X_cols])
        out_model = sm.OLS(Y, out_X).fit()
        direct_effect = float(out_model.params[treatment_col])  # 경로 c'(직접효과 NDE)
        dir_p = float(out_model.pvalues[treatment_col])
        path_b = float(out_model.params[mediator_col])  # 경로 b
        path_b_se = float(out_model.bse[mediator_col])

        # -------------------------------------------------------------
        # 간접효과(NIE) = 경로 a * 경로 b
        # -------------------------------------------------------------
        indirect_effect = path_a * path_b
        # Sobel 표준오차: sqrt(a^2 * s_b^2 + b^2 * s_a^2)
        sobel_se = float(np.sqrt((path_a**2) * (path_b_se**2) + (path_b**2) * (path_a_se**2)))
        sobel_z = indirect_effect / max(sobel_se, 1e-9)
        sobel_p = float(2.0 * (1.0 - stats.norm.cdf(np.abs(sobel_z))))

        # 매개 비율
        pm = (indirect_effect / total_effect) if np.abs(total_effect) > 1e-9 else 0.0
        pm = float(np.clip(pm, 0.0, 1.0))

        # 간접효과의 부트스트랩 95% 신뢰구간
        np.random.seed(random_state)
        n = len(clean_df)
        boot_indirects = []
        for _ in range(n_bootstraps):
            idx = np.random.choice(n, size=n, replace=True)
            b_clean = clean_df.iloc[idx]
            # 고속 회귀 분석
            b_med = sm.OLS(b_clean[mediator_col].values, sm.add_constant(b_clean[[treatment_col] + covariates])).fit()
            b_out = sm.OLS(
                b_clean[outcome_col].values, sm.add_constant(b_clean[[treatment_col, mediator_col] + covariates])
            ).fit()
            boot_indirects.append(b_med.params[treatment_col] * b_out.params[mediator_col])

        ci_lower = float(np.percentile(boot_indirects, 2.5))
        ci_upper = float(np.percentile(boot_indirects, 97.5))

        if sobel_p < 0.05:
            summary = (
                f"유의미한 매개 효과(Mediation Effect) 검증됨 (Sobel Z={sobel_z:.2f}, p={sobel_p:.4f}). "
                f"총 효과({total_effect:+.3f}) 중 {pm * 100:.1f}%가 중간 매개체('{mediator_col}')를 통해 발현됩니다. "
                f"(직접 효과 NDE={direct_effect:+.3f}, 간접 효과 NIE={indirect_effect:+.3f})."
            )
        else:
            summary = (
                f"매개 효과가 통계적으로 유의하지 않음 (Sobel p={sobel_p:.4f} >= 0.05). "
                f"처치 효과는 주로 직접 경로(NDE={direct_effect:+.3f})를 통해 발생합니다."
            )

        return MediationResult(
            treatment_var=treatment_col,
            mediator_var=mediator_col,
            outcome_var=outcome_col,
            total_effect=round(total_effect, 4),
            total_effect_p_value=round(tot_p, 5),
            natural_direct_effect=round(direct_effect, 4),
            direct_effect_p_value=round(dir_p, 5),
            natural_indirect_effect=round(indirect_effect, 4),
            indirect_effect_p_value=round(sobel_p, 5),
            proportion_mediated=round(pm, 4),
            sobel_z_stat=round(sobel_z, 2),
            ci_95_indirect=(round(ci_lower, 4), round(ci_upper, 4)),
            summary_text=summary,
        )

    @classmethod
    def generate_synthetic_mediation_data(
        cls,
        n_samples: int = 1500,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """실제 인과 매개 효과가 설정된 SaaS 기능 실험 데이터를 생성함"""
        np.random.seed(random_state)

        # 처리 변수 T: 신규 온보딩 절차(1=신규, 0=기존)
        T = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
        user_tenure_days = np.random.exponential(30, size=n_samples)

        # 매개변수 M: 첫 주에 보낸 워크스페이스 협업 초대 수
        # 새 업무 흐름이 초대 수를 직접 늘림(경로 a = +3.5회)
        M = 2.0 + 3.5 * T + 0.05 * user_tenure_days + np.random.normal(0, 1.2, size=n_samples)
        M = np.maximum(M, 0.0).round(1)

        # 결과 Y: 30일 고객 LTV/유지 가치(천 원 단위)
        # T의 직접효과(경로 c' = +25k)와 M을 통한 매개효과(초대 1회당 경로 b = +15k)
        Y = 50.0 + 25.0 * T + 15.0 * M + 0.3 * user_tenure_days + np.random.normal(0, 8.0, size=n_samples)
        Y = np.maximum(Y, 10.0).round(1)

        return pd.DataFrame(
            {
                "new_onboarding_treatment": T,
                "invites_sent_mediator": M,
                "revenue_outcome_thousands": Y,
                "user_tenure_days": user_tenure_days.round(1),
            }
        )
