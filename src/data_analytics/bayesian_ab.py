# =============================================================================
# 파일명: bayesian_ab.py
# 경로: src/data_analytics/bayesian_ab.py
# 목적: 베타-이항 분포 기반 베이지안 A/B 테스트 및 사후 손실을 평가함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Bayesian A/B Testing Engine.

Full Bayesian Beta-Binomial and Normal-Normal conjugate A/B testing with:
- Beta-Binomial: Closed-form posterior Beta distribution for conversion rates
- Expected Loss (EOL): Decision-theoretic stopping rule
- Probability of Being Best (PBB): Monte Carlo credible superiority
- Minimum Detectable Effect (MDE) at target power via prior predictive simulation
- Multi-variant (K-arm) Bayesian comparison with Thompson sampling allocation
- Sequential monitoring with ROPE (Region of Practical Equivalence) guardrail
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class BayesianVariantResult:
    """베이지안 A/B 테스트 개별 변형군의 사후 분포 및 위험도 지표를 저장함."""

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
    """베타-이항 모델 기반 A/B 테스트 사후 평가 및 의사결정 결론을 저장함."""

    variants: list[BayesianVariantResult]
    winner: str | None
    rope_conclusion: str  # "CONTROL_PREFERRED", "TREATMENT_PREFERRED", "INCONCLUSIVE", "ROPE"
    prob_treatment_better: float
    relative_uplift_pct: float
    relative_uplift_ci_95: tuple[float, float]
    expected_loss_control: float
    expected_loss_treatment: float
    recommended_action: str
    insights: list[str] = field(default_factory=list)


@dataclass
class BayesianMDEResult:
    """사전 분포 및 표본 크기에 따른 최소 탐지 가능 효과(MDE) 계산 결과를 저장함."""

    baseline_rate: float
    mde_absolute: float
    mde_relative_pct: float
    required_n_per_arm: int
    simulated_power: float
    prior_alpha: float
    prior_beta: float


@dataclass
class MultiArmBayesianResult:
    """다중 암(K-Arm) 베이지안 A/B/n 테스트 및 승자 판정 결과를 저장함."""

    n_arms: int
    arm_names: list[str]
    prob_best: dict[str, float]
    expected_losses: dict[str, float]
    winner: str | None
    thompson_allocation: dict[str, float]  # Recommended traffic split
    insights: list[str] = field(default_factory=list)


class BayesianABEngine:
    """베타-이항 켤레 사후분포, 실질적 동등 구간(ROPE), 기대 손실(EOL) 기반 베이지안 실험 평가를 수행함."""

    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        rope_half_width: float = 0.005,
        n_mc_samples: int = 100_000,
        random_state: int = 42,
    ):
        """
        Args:
            prior_alpha: Beta prior alpha (default: uniform Jeffreys-like prior).
            prior_beta: Beta prior beta.
            rope_half_width: ROPE half-width in absolute conversion rate (e.g. 0.005 = ±0.5pp).
            n_mc_samples: Monte Carlo samples for posterior integration.
            random_state: RNG seed.
        """
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.rope_half_width = rope_half_width
        self.n_mc_samples = n_mc_samples
        self.rng = np.random.default_rng(random_state)

    def _posterior_params(self, n_obs: int, n_successes: int) -> tuple[float, float]:
        """Beta posterior parameters given observations."""
        alpha_post = self.prior_alpha + n_successes
        beta_post = self.prior_beta + (n_obs - n_successes)
        return alpha_post, beta_post

    def _credible_interval(self, alpha: float, beta: float, ci: float = 0.95) -> tuple[float, float]:
        """Return equal-tailed credible interval for Beta(alpha, beta)."""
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
        """Run Bayesian Beta-Binomial A/B test.

        Args:
            control_n: Control arm total observations.
            control_successes: Control arm successes (conversions).
            treatment_n: Treatment arm total observations.
            treatment_successes: Treatment arm successes.
            variant_names: Names for (control, treatment).
        """
        # Posterior parameters
        ctrl_a, ctrl_b = self._posterior_params(control_n, control_successes)
        trt_a, trt_b = self._posterior_params(treatment_n, treatment_successes)

        # Monte Carlo samples
        ctrl_samples = self.rng.beta(ctrl_a, ctrl_b, self.n_mc_samples)
        trt_samples = self.rng.beta(trt_a, trt_b, self.n_mc_samples)

        # Probability treatment > control
        prob_trt_better = float(np.mean(trt_samples > ctrl_samples))

        # Expected Loss (regret-minimizing decision rule)
        loss_ctrl = float(np.mean(np.maximum(trt_samples - ctrl_samples, 0)))
        loss_trt = float(np.mean(np.maximum(ctrl_samples - trt_samples, 0)))

        # ROPE analysis: P(|trt - ctrl| < rope_half_width)
        delta_samples = trt_samples - ctrl_samples
        in_rope = float(np.mean(np.abs(delta_samples) < self.rope_half_width))

        # Relative uplift posterior stats
        uplift_samples = (trt_samples - ctrl_samples) / (ctrl_samples + 1e-9)
        rel_uplift_mean = float(np.mean(uplift_samples)) * 100
        uplift_ci = (
            float(np.percentile(uplift_samples, 2.5)) * 100,
            float(np.percentile(uplift_samples, 97.5)) * 100,
        )

        # Posterior summary stats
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

        # Conclusion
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

        # Insights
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
        """Estimate MDE via prior predictive simulation.

        Finds minimum absolute lift such that Bayesian power (P(treatment better) > 0.95)
        achieves target_power fraction of simulations.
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
                # Approximate P(B>A) via beta distribution CDF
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
        # If no MDE found, return last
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
        arm_data: dict[str, tuple[int, int]],  # name -> (n_obs, n_successes)
    ) -> MultiArmBayesianResult:
        """K-arm Bayesian comparison using Monte Carlo draws.

        Args:
            arm_data: Dict mapping arm name to (total_obs, successes).
        """
        arm_names = list(arm_data.keys())
        k = len(arm_names)

        samples = {}
        for name, (n, s) in arm_data.items():
            a, b = self._posterior_params(n, s)
            samples[name] = self.rng.beta(a, b, self.n_mc_samples)

        sample_matrix = np.stack([samples[n] for n in arm_names], axis=1)  # (N, k)
        best_arm_per_draw = np.argmax(sample_matrix, axis=1)

        prob_best = {}
        expected_losses = {}
        for i, name in enumerate(arm_names):
            prob_best[name] = round(float(np.mean(best_arm_per_draw == i)), 4)
            # Expected loss: E[max_j(sample_j) - sample_i]
            max_vals = np.max(sample_matrix, axis=1)
            expected_losses[name] = round(float(np.mean(max_vals - sample_matrix[:, i])), 6)

        winner_idx = int(np.argmax([prob_best[n] for n in arm_names]))
        winner = arm_names[winner_idx] if prob_best[arm_names[winner_idx]] >= 0.80 else None

        # Thompson allocation proportional to P(best)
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
    """Fast MC estimate of P(Beta(a_alpha,a_beta) > Beta(b_alpha,b_beta))."""
    rng = np.random.default_rng()
    sa = rng.beta(a_alpha, a_beta, n_samples)
    sb = rng.beta(b_alpha, b_beta, n_samples)
    return float(np.mean(sa > sb))
