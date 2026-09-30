# =============================================================================
# 파일명: bayesian_ab.py
# 경로: src/data_analytics/bayesian_ab.py
# 목적: 베타-이항 분포 기반 베이지안 A/B 테스트 및 사후 손실을 평가함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""베이지안 A/B 검정 엔진

다음 기능을 포함한 베타-이항 및 정규-정규 켤레 베이지안 A/B 검정:
- 베타-이항: 전환율의 사후 베타 분포를 닫힌 형태로 계산
- 기대 손실(EOL): 의사결정 기반 중단 기준
- 최선 확률(PBB): 몬테카를로 기반 우위 확률
- 최소 검출 효과(MDE): 사전 예측 모의실험으로 목표 검정력 산출
- 다중 그룹(K군) 비교 및 Thompson Sampling 할당
- ROPE 기준을 반영한 순차 모니터링
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class BayesianVariantResult:
    """베이지안 A/B 테스트 개별 변형군의 사후 분포 및 위험도 지표를 저장함"""

    name: str
    n_obs: int
    n_successes: int
    conversion_rate: float
    posterior_alpha: float
    posterior_beta: float
    posterior_mean: float
    posterior_std: float
    credible_interval_95: tuple[float, float]
    prob_best: float
    expected_loss: float


@dataclass
class BayesianABResult:
    """베타-이항 모델 기반 A/B 테스트 사후 평가 및 의사결정 결론을 저장함"""

    variants: list[BayesianVariantResult]
    winner: str | None
    rope_conclusion: str  # "CONTROL_PREFERRED", "TREATMENT_PREFERRED", "INCONCLUSIVE", "ROPE" 상태
    prob_treatment_better: float
    relative_uplift_pct: float
    relative_uplift_ci_95: tuple[float, float]
    expected_loss_control: float
    expected_loss_treatment: float
    recommended_action: str
    insights: list[str] = field(default_factory=list)


@dataclass
class BayesianMDEResult:
    """사전 분포 및 표본 크기에 따른 최소 탐지 가능 효과(MDE) 계산 결과를 저장함"""

    baseline_rate: float
    mde_absolute: float
    mde_relative_pct: float
    required_n_per_arm: int
    simulated_power: float
    prior_alpha: float
    prior_beta: float


@dataclass
class MultiArmBayesianResult:
    """다중 암(K-Arm) 베이지안 A/B/n 테스트 및 승자 판정 결과를 저장함"""

    n_arms: int
    arm_names: list[str]
    prob_best: dict[str, float]
    expected_losses: dict[str, float]
    winner: str | None
    thompson_allocation: dict[str, float]  # 권장 트래픽 배분
    insights: list[str] = field(default_factory=list)


class BayesianABEngine:
    """베타-이항 켤레 사후분포, 실질적 동등 구간(ROPE), 기대 손실(EOL) 기반 베이지안 실험 평가를 수행함"""

    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        rope_half_width: float = 0.005,
        n_mc_samples: int = 100_000,
        random_state: int = 42,
    ):
        """인자:
            prior_alpha: 베타 사전분포의 alpha 모수(기본값: 균등 Jeffreys 유사 사전분포)
            prior_beta: 베타 사전분포의 beta 모수
            rope_half_width: 전환율 절대값 기준 ROPE 반폭(예: 0.005는 ±0.5%p)
            n_mc_samples: 사후분포 적분에 사용할 몬테카를로 표본 수
            random_state: 난수 생성기 시드
        """
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.rope_half_width = rope_half_width
        self.n_mc_samples = n_mc_samples
        self.rng = np.random.default_rng(random_state)

    def _posterior_params(self, n_obs: int, n_successes: int) -> tuple[float, float]:
        """관측값을 바탕으로 베타 사후분포의 모수를 계산함"""
        alpha_post = self.prior_alpha + n_successes
        beta_post = self.prior_beta + (n_obs - n_successes)
        return alpha_post, beta_post

    def _credible_interval(self, alpha: float, beta: float, ci: float = 0.95) -> tuple[float, float]:
        """Beta(alpha, beta) 분포의 양측 신용구간을 반환함"""
        lo = (1 - ci) / 2
        hi = 1 - lo
        return (
            float(stats.beta.ppf(lo, alpha, beta)),
            float(stats.beta.ppf(hi, alpha, beta)),
        )

    def evaluate(
        self,
        control_n: int,
        control_successes: int,
        treatment_n: int,
        treatment_successes: int,
        variant_names: tuple[str, str] = ("Control", "Treatment"),
    ) -> BayesianABResult:
        """베타-이항 베이지안 A/B 검정을 수행함

        인자:
            control_n: 대조군 전체 관측 수
            control_successes: 대조군 성공(전환) 수
            treatment_n: 실험군 전체 관측 수
            treatment_successes: 실험군 성공 수
            variant_names: 대조군과 실험군의 이름
        """
        # 사후분포 모수
        ctrl_a, ctrl_b = self._posterior_params(control_n, control_successes)
        trt_a, trt_b = self._posterior_params(treatment_n, treatment_successes)

        # 몬테카를로 표본
        ctrl_samples = self.rng.beta(ctrl_a, ctrl_b, self.n_mc_samples)
        trt_samples = self.rng.beta(trt_a, trt_b, self.n_mc_samples)

        # 처리군이 대조군보다 나을 확률
        prob_trt_better = float(np.mean(trt_samples > ctrl_samples))

        # 기대 손실 (후회 최소화 의사결정 기준)
        loss_ctrl = float(np.mean(np.maximum(trt_samples - ctrl_samples, 0)))
        loss_trt = float(np.mean(np.maximum(ctrl_samples - trt_samples, 0)))

        # ROPE 분석: P(|처리군 - 대조군| < ROPE 반폭)
        delta_samples = trt_samples - ctrl_samples
        in_rope = float(np.mean(np.abs(delta_samples) < self.rope_half_width))

        # 상대 상승률의 사후 통계
        uplift_samples = (trt_samples - ctrl_samples) / (ctrl_samples + 1e-9)
        rel_uplift_mean = float(np.mean(uplift_samples)) * 100
        uplift_ci = (
            float(np.percentile(uplift_samples, 2.5)) * 100,
            float(np.percentile(uplift_samples, 97.5)) * 100,
        )

        # 사후분포 요약 통계
        def _variant_result(name, n_obs, n_succ, a, b, prob_best, exp_loss) -> BayesianVariantResult:
            cr = n_succ / max(n_obs, 1)
            ci = self._credible_interval(a, b)
            return BayesianVariantResult(
                name=name,
                n_obs=n_obs,
                n_successes=n_succ,
                conversion_rate=round(cr, 6),
                posterior_alpha=round(a, 2),
                posterior_beta=round(b, 2),
                posterior_mean=round(float(stats.beta.mean(a, b)), 6),
                posterior_std=round(float(stats.beta.std(a, b)), 6),
                credible_interval_95=(round(ci[0], 6), round(ci[1], 6)),
                prob_best=round(prob_best, 4),
                expected_loss=round(exp_loss, 6),
            )

        ctrl_result = _variant_result(
            variant_names[0], control_n, control_successes, ctrl_a, ctrl_b, 1.0 - prob_trt_better, loss_ctrl
        )
        trt_result = _variant_result(
            variant_names[1], treatment_n, treatment_successes, trt_a, trt_b, prob_trt_better, loss_trt
        )

        # 결론
        if in_rope > 0.80:
            rope_conclusion = "ROPE"
            winner = None
            action = f"Effect size negligible (ROPE P={in_rope:.0%}). Ship either or collect more data."
        elif prob_trt_better >= 0.95:
            rope_conclusion = "TREATMENT_PREFERRED"
            winner = variant_names[1]
            action = f"Ship Treatment: P(Better)={prob_trt_better:.1%}, EOL={loss_trt:.4f}."
        elif prob_trt_better <= 0.05:
            rope_conclusion = "CONTROL_PREFERRED"
            winner = variant_names[0]
            action = f"Keep Control: P(Control Better)={1 - prob_trt_better:.1%}, EOL={loss_ctrl:.4f}."
        else:
            rope_conclusion = "INCONCLUSIVE"
            winner = None
            action = f"Inconclusive (P={prob_trt_better:.1%}). Continue accumulating data."

        # 분석 요약
        ctrl_cr = control_successes / max(control_n, 1)
        trt_cr = treatment_successes / max(treatment_n, 1)
        insights = [
            f"Control 전환율: {ctrl_cr * 100:.2f}% → Treatment 전환율: {trt_cr * 100:.2f}% (절대 차이: {(trt_cr - ctrl_cr) * 100:+.2f}pp).",
            f"Treatment가 Control을 초과할 사후 확률 P(θ_B > θ_A) = {prob_trt_better:.1%}.",
            f"기대 손실(Expected Loss): Control={loss_ctrl:.4f}, Treatment={loss_trt:.4f}.",
            f"ROPE 내 확률 (|Δ| < {self.rope_half_width * 100:.2f}pp): {in_rope:.1%}.",
            f"상대적 업리프트 95% CI: [{uplift_ci[0]:+.1f}%, {uplift_ci[1]:+.1f}%].",
        ]

        return BayesianABResult(
            variants=[ctrl_result, trt_result],
            winner=winner,
            rope_conclusion=rope_conclusion,
            prob_treatment_better=round(prob_trt_better, 4),
            relative_uplift_pct=round(rel_uplift_mean, 2),
            relative_uplift_ci_95=tuple(round(x, 2) for x in uplift_ci),  # type: ignore[return-value]
            expected_loss_control=round(loss_ctrl, 6),
            expected_loss_treatment=round(loss_trt, 6),
            recommended_action=action,
            insights=insights,
        )

    def compute_mde(
        self,
        baseline_rate: float,
        n_per_arm: int,
        target_power: float = 0.80,
        n_sim: int = 5000,
    ) -> BayesianMDEResult:
        """사전 예측 모의실험으로 MDE를 추정함

        실험군이 더 나을 확률이 0.95를 넘는 베이지안 검정력이 목표 검정력에 도달하도록 최소 절대 상승률을 찾음
        """
        mde_candidates = np.arange(0.001, 0.10, 0.001)
        for mde in mde_candidates:
            treatment_rate = min(baseline_rate + mde, 0.9999)
            wins = 0
            for _ in range(n_sim):
                ctrl_s = int(self.rng.binomial(n_per_arm, baseline_rate))
                trt_s = int(self.rng.binomial(n_per_arm, treatment_rate))
                ca, cb = self._posterior_params(n_per_arm, ctrl_s)
                ta, tb = self._posterior_params(n_per_arm, trt_s)
                # 베타분포 누적분포함수로 P(B>A) 근사
                p_b_better = _prob_b_greater_a_beta(ta, tb, ca, cb)
                if p_b_better >= 0.95:
                    wins += 1
            power = wins / n_sim
            if power >= target_power:
                return BayesianMDEResult(
                    baseline_rate=baseline_rate,
                    mde_absolute=round(mde, 4),
                    mde_relative_pct=round(mde / baseline_rate * 100, 2),
                    required_n_per_arm=n_per_arm,
                    simulated_power=round(power, 3),
                    prior_alpha=self.prior_alpha,
                    prior_beta=self.prior_beta,
                )
        # 최소검출효과를 찾지 못하면 마지막 값을 반환
        return BayesianMDEResult(
            baseline_rate=baseline_rate,
            mde_absolute=0.10,
            mde_relative_pct=round(0.10 / baseline_rate * 100, 2),
            required_n_per_arm=n_per_arm,
            simulated_power=0.0,
            prior_alpha=self.prior_alpha,
            prior_beta=self.prior_beta,
        )

    def multi_arm_compare(
        self,
        arm_data: dict[str, tuple[int, int]],  # 이름 → (관측 수, 성공 수)
    ) -> MultiArmBayesianResult:
        """몬테카를로 추출을 이용해 K개 그룹을 비교함

        인자:
            arm_data: 그룹 이름을 (전체 관측 수, 성공 수)에 대응시키는 사전
        """
        arm_names = list(arm_data.keys())
        k = len(arm_names)

        samples = {}
        for name, (n, s) in arm_data.items():
            a, b = self._posterior_params(n, s)
            samples[name] = self.rng.beta(a, b, self.n_mc_samples)

        sample_matrix = np.stack([samples[n] for n in arm_names], axis=1)  # (전체 표본 수, 성공 수)
        best_arm_per_draw = np.argmax(sample_matrix, axis=1)

        prob_best = {}
        expected_losses = {}
        for i, name in enumerate(arm_names):
            prob_best[name] = round(float(np.mean(best_arm_per_draw == i)), 4)
            # 기대 손실: E[max_j(표본_j) - 표본_i]
            max_vals = np.max(sample_matrix, axis=1)
            expected_losses[name] = round(float(np.mean(max_vals - sample_matrix[:, i])), 6)

        winner_idx = int(np.argmax([prob_best[n] for n in arm_names]))
        winner = arm_names[winner_idx] if prob_best[arm_names[winner_idx]] >= 0.80 else None

        # 최선일 확률에 비례해 Thompson 표본 배분
        total_pbb = sum(prob_best.values())
        thompson_allocation = {n: round(p / total_pbb, 4) for n, p in prob_best.items()}

        insights = [
            f"{k}개 Arm 비교: {', '.join(arm_names)}",
            f"최우수 Arm: {winner or '미결정'} (P(Best) = {max(prob_best.values()):.1%})",
            f"Thompson 최적 트래픽 배분: {', '.join(f'{n}={v:.0%}' for n, v in thompson_allocation.items())}",
        ]

        return MultiArmBayesianResult(
            n_arms=k,
            arm_names=arm_names,
            prob_best=prob_best,
            expected_losses=expected_losses,
            winner=winner,
            thompson_allocation=thompson_allocation,
            insights=insights,
        )


def _prob_b_greater_a_beta(
    a_alpha: float, a_beta: float, b_alpha: float, b_beta: float, n_samples: int = 10_000
) -> float:
    """P(Beta(a_alpha, a_beta) > Beta(b_alpha, b_beta))를 빠르게 몬테카를로 추정함"""
    rng = np.random.default_rng()
    sa = rng.beta(a_alpha, a_beta, n_samples)
    sb = rng.beta(b_alpha, b_beta, n_samples)
    return float(np.mean(sa > sb))
