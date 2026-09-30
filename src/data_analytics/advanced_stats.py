# =============================================================================
# 파일명: advanced_stats.py
# 경로: src/data_analytics/advanced_stats.py
# 목적: Pingouin 기반 고급 통계 가설 검정 및 행동 분석을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Advanced Statistical Hypothesis Testing & Behavioral Analytics Engine using Pingouin.

Provides Bayesian hypothesis testing (Bayes Factor BF10), Two-Way Factorial ANOVA
with interaction effects, Post-Hoc multiple testing corrections (FDR / Bonferroni),
and Partial Correlation controlling for confounding variables.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import pingouin as pg

logger = logging.getLogger("data_analytics.advanced_stats")


@dataclass
class BayesianTestResult:
    """베이지안 T-검정 및 베이즈 요인(BF10) 분석 결과를 저장함."""
    t_stat: float
    degrees_of_freedom: float
    p_value: float
    bf10: float  # Bayes Factor for H1 vs H0
    cohen_d: float
    power: float
    ci_95: tuple[float, float]
    evidence_interpretation: str
    is_significant: bool  # p < 0.05


@dataclass
class TwoWayAnovaResult:
    """이원 분산분석(Two-Way ANOVA) 주효과 및 상호작용 효과 검정 결과를 저장함."""
    anova_table: pd.DataFrame
    main_effect_a_significant: bool
    main_effect_b_significant: bool
    interaction_significant: bool
    insights: list[str]


@dataclass
class PartialCorrResult:
    """교란 변수를 통제한 편상관 계수 분석 결과를 저장함."""
    x_var: str
    y_var: str
    covariates: list[str]
    partial_r: float
    r2_variance_explained_pct: float
    ci_95: tuple[float, float]
    p_value: float
    interpretation: str


class AdvancedStatisticalAnalyzer:
    """Pingouin 라이브러리를 활용하여 고급 통계 가설 검정 및 다변량 행동 분석을 수행함."""

    @staticmethod
    def interpret_bayes_factor(bf10: float) -> str:
        """Translates numerical Bayes Factor (BF10) into standard Jeffreys / Lee & Wagenmakers evidence categories."""
        if bf10 > 100.0:
            return f"대립가설(H1: 효과 존재)에 대한 결정적인 증거 (BF10={bf10:.2f} > 100)"
        elif bf10 > 30.0:
            return f"대립가설(H1: 효과 존재)에 대한 매우 강력한 증거 (BF10={bf10:.2f})"
        elif bf10 > 10.0:
            return f"대립가설(H1: 효과 존재)에 대한 강력한 증거 (BF10={bf10:.2f})"
        elif bf10 > 3.0:
            return f"대립가설(H1: 효과 존재)에 대한 중간 수준의 증거 (BF10={bf10:.2f})"
        elif bf10 > 1.0:
            return f"대립가설(H1: 효과 존재)에 대한 미약한/일화적 증거 (BF10={bf10:.2f})"
        elif np.isclose(bf10, 1.0, atol=0.05):
            return "가설 간 우열을 가릴 수 없음 (H0와 H1 증거 동등, BF10 ≈ 1)"
        elif bf10 > 0.333:
            return f"귀무가설(H0: 차이 없음)에 대한 미약한/일화적 증거 (BF10={bf10:.3f})"
        elif bf10 > 0.10:
            return f"귀무가설(H0: 차이 없음)에 대한 중간 수준의 지지 증거 (BF10={bf10:.3f})"
        elif bf10 > 0.033:
            return f"귀무가설(H0: 차이 없음)에 대한 강력한 지지 증거 (차이 없음 입증, BF10={bf10:.3f})"
        else:
            return f"귀무가설(H0: 차이 없음)에 대한 결정적인 지지 증거 (차이 없음 완벽 입증, BF10={bf10:.4f} < 0.033)"

    @classmethod
    def bayesian_ttest(
        cls,
        sample_a: list[float] | np.ndarray | pd.Series,
        sample_b: list[float] | np.ndarray | pd.Series,
        alternative: Literal["two-sided", "greater", "less"] = "two-sided",
        paired: bool = False,
    ) -> BayesianTestResult:
        """Performs Bayesian Welch's t-test with JZS Bayes Factor (BF10) and effect size."""
        a = np.asarray(sample_a, dtype=float)
        b = np.asarray(sample_b, dtype=float)
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]

        res = pg.ttest(a, b, paired=paired, alternative=alternative, correction=True)

        t_val = float(res["T"].values[0])
        dof_val = float(res["dof"].values[0])
        p_val = float(res["p-val"].values[0]) if "p-val" in res.columns else float(res["p_val"].values[0])
        ci_raw = res["CI95%"].values[0] if "CI95%" in res.columns else res["CI95"].values[0]
        cohen_d = float(res["cohen-d"].values[0]) if "cohen-d" in res.columns else float(res["cohen_d"].values[0])
        power_val = float(res["power"].values[0])
        bf10_val = float(res["BF10"].values[0])

        ci_tuple = (float(ci_raw[0]), float(ci_raw[1]))
        interpretation = cls.interpret_bayes_factor(bf10_val)

        return BayesianTestResult(
            t_stat=round(t_val, 4),
            degrees_of_freedom=round(dof_val, 2),
            p_value=round(p_val, 5),
            bf10=round(bf10_val, 4),
            cohen_d=round(cohen_d, 4),
            power=round(power_val, 4),
            ci_95=(round(ci_tuple[0], 4), round(ci_tuple[1], 4)),
            evidence_interpretation=interpretation,
            is_significant=p_val < 0.05,
        )

    @classmethod
    def two_way_anova(
        cls,
        df: pd.DataFrame,
        dv: str,
        factor_a: str,
        factor_b: str,
    ) -> TwoWayAnovaResult:
        """Decomposes metric variance across two categorical factors and evaluates interaction effects."""
        clean_df = df.dropna(subset=[dv, factor_a, factor_b]).copy()
        anova_df = pg.anova(data=clean_df, dv=dv, between=[factor_a, factor_b], detailed=True)

        insights: list[str] = []

        sig_a = False
        sig_b = False
        sig_ab = False

        for _, row in anova_df.iterrows():
            source = str(row["Source"])
            p_val = float(row["p_unc"]) if "p_unc" in row else float(row.get("p-unc", 1.0))
            np2 = float(row["np2"]) if "np2" in row else 0.0
            pct_var = round(np2 * 100, 2)

            if source == factor_a:
                sig_a = p_val < 0.05
                status = (
                    f"유의미함 (p={p_val:.4f}, 부분 설명분산 η²={pct_var}%)"
                    if sig_a
                    else f"유의하지 않음 (p={p_val:.4f})"
                )
                insights.append(f"요인 1 '{factor_a}' 주효과: {status}")
            elif source == factor_b:
                sig_b = p_val < 0.05
                status = (
                    f"유의미함 (p={p_val:.4f}, 부분 설명분산 η²={pct_var}%)"
                    if sig_b
                    else f"유의하지 않음 (p={p_val:.4f})"
                )
                insights.append(f"요인 2 '{factor_b}' 주효과: {status}")
            elif source in [f"{factor_a} * {factor_b}", f"{factor_a} * {factor_b}"]:
                sig_ab = p_val < 0.05
                if sig_ab:
                    insights.append(
                        f"상호작용 효과 ({factor_a} × {factor_b}): 통계적으로 유의미함 (p={p_val:.4f}). 두 요인의 조합에 따라 성과 패턴이 다르게 나타납니다."
                    )
                else:
                    insights.append(
                        f"상호작용 효과 ({factor_a} × {factor_b}): 유의하지 않음 (p={p_val:.4f}). 두 요인은 서로 독립적으로 기여합니다."
                    )

        return TwoWayAnovaResult(
            anova_table=anova_df,
            main_effect_a_significant=sig_a,
            main_effect_b_significant=sig_b,
            interaction_significant=sig_ab,
            insights=insights,
        )

    @classmethod
    def post_hoc_tests(
        cls,
        df: pd.DataFrame,
        dv: str,
        between: str,
        padjust: Literal["bonf", "fdr_bh", "holm"] = "fdr_bh",
    ) -> pd.DataFrame:
        """Pairwise post-hoc tests with Benjamini-Hochberg FDR or Bonferroni adjustments."""
        clean_df = df.dropna(subset=[dv, between])
        pairwise = pg.pairwise_tests(data=clean_df, dv=dv, between=between, padjust=padjust)
        return pairwise

    @classmethod
    def partial_correlation(
        cls,
        df: pd.DataFrame,
        x: str,
        y: str,
        covariates: str | list[str],
    ) -> PartialCorrResult:
        """Calculates Pearson partial correlation between x and y, controlling for confounding variables."""
        covars = [covariates] if isinstance(covariates, str) else covariates
        clean_df = df.dropna(subset=[x, y] + covars).copy()

        res = pg.partial_corr(data=clean_df, x=x, y=y, covar=covars)

        r_val = float(res["r"].values[0])
        p_val = float(res["p_val"].values[0]) if "p_val" in res.columns else float(res["p-val"].values[0])
        ci_raw = res["CI95"].values[0] if "CI95" in res.columns else res["CI95%"].values[0]
        ci_tuple = (float(ci_raw[0]), float(ci_raw[1]))
        r2_pct = round((r_val**2) * 100, 2)

        covar_str = ", ".join(covars)
        if p_val < 0.05:
            direction = "양(+)" if r_val > 0 else "음(-)"
            interpretation = (
                f"교란 변수({covar_str})의 영향을 통제한 순수 상관계수는 r={r_val:.4f} (p={p_val:.4f})로 "
                f"유의미한 {direction}의 상관관계를 나타냅니다 (순수 설명변량 {r2_pct}%)."
            )
        else:
            interpretation = (
                f"교란 변수({covar_str})를 통제하면 두 변수 간의 상관관계(r={r_val:.4f})는 "
                f"통계적으로 유의미하지 않습니다 (p={p_val:.4f}). 즉, 겉보기 상관관계는 교란 요인에 의한 것일 수 있습니다."
            )

        return PartialCorrResult(
            x_var=x,
            y_var=y,
            covariates=covars,
            partial_r=round(r_val, 4),
            r2_variance_explained_pct=r2_pct,
            ci_95=(round(ci_tuple[0], 4), round(ci_tuple[1], 4)),
            p_value=round(p_val, 5),
            interpretation=interpretation,
        )
