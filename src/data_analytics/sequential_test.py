# =============================================================================
# 파일명: sequential_test.py
# 경로: src/data_analytics/sequential_test.py
# 목적: 조기 종료 순차 검정 및 멀티암드 밴딧(MAB) 실험을 최적화함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Sequential Testing & Multi-Armed Bandit (MAB) Experimentation Engine.

Implements Mixture Sequential Probability Ratio Test (mSPRT) for continuous peeking
without Type I error inflation, and Thompson Sampling / Epsilon-Greedy MAB.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("data_analytics.sequential_test")


@dataclass
class MSPRTResult:
    """혼합 순차 확률비 검정(mSPRT) 우도비 통계량 및 조기 기각 여부를 저장함."""
    observed_steps: int
    test_statistic_lambda: float
    boundary_threshold: float  # 1 / alpha
    always_valid_p_value: float
    reject_null: bool  # Can stop early with statistically rigorous significance
    treatment_lift: float
    decision: str


@dataclass
class BanditArmState:
    """멀티암드 밴딧 개별 암(Arm)의 시행 횟수 및 사후 분포 상태를 저장함."""
    arm_name: str
    trials: int
    successes: int
    conversion_rate: float
    posterior_alpha: float
    posterior_beta: float


@dataclass
class BanditSimulationResult:
    """톰슨 샘플링 적응형 라우팅 시뮬레이션 및 누적 후회(Regret) 결과를 저장함."""
    algorithm: str
    total_rounds: int
    total_conversions: int
    overall_conversion_rate: float
    cumulative_regret: float
    arm_allocations: dict[str, int]
    arm_conversion_rates: dict[str, float]
    winning_arm: str
    arm_states: list[BanditArmState]


class SequentialTestingEngine:
    """실시간 데이터 스트림에서 제1종 오류를 통제하며 조기 결론을 내리는 순차 실험을 수행함."""

    @classmethod
    def mixture_sprt(
        cls,
        control_stream: np.ndarray,
        treatment_stream: np.ndarray,
        alpha: float = 0.05,
        mixing_variance_tau2: float = 0.10,
    ) -> MSPRTResult:
        """Evaluates Mixture Sequential Probability Ratio Test (mSPRT) on streaming observations.

        Guarantees that Type I error <= alpha AT ANY POINT IN TIME, allowing continuous monitoring.
        """
        c = np.asarray(control_stream, dtype=float)
        t = np.asarray(treatment_stream, dtype=float)

        n = min(len(c), len(t))
        if n == 0:
            raise ValueError("Empty observation stream.")

        c_sub = c[:n]
        t_sub = t[:n]

        # Differences
        diffs = t_sub - c_sub
        S_n = float(np.sum(diffs))
        s2 = float(np.var(diffs, ddof=1)) if n > 1 else 1.0

        tau2 = mixing_variance_tau2
        threshold = 1.0 / alpha

        # 2-sided Normal Mixture SPRT statistic (Robbins 1970 / Johari et al. 2017)
        # Lambda_n = sqrt(s2 / (s2 + n * tau2)) * exp( (S_n^2 * tau2) / (2 * s2 * (s2 + n * tau2)) )
        s2 = max(s2, 1e-6)
        ratio = s2 / (s2 + n * tau2)
        exponent = ((S_n**2) * tau2) / (2.0 * s2 * (s2 + n * tau2))
        exponent = min(exponent, 700.0)  # avoid overflow
        lambda_n = float(np.sqrt(ratio) * np.exp(exponent))

        p_val = float(min(1.0, 1.0 / max(lambda_n, 1e-9)))
        reject = lambda_n >= threshold

        lift = float(np.mean(t_sub) - np.mean(c_sub))

        if reject:
            decision = f"조기 종료 가능 (Significance Reached): 처치 효과 리프트={lift:+.4f}, mSPRT Lambda={lambda_n:.2f} >= 임계값 {threshold:.1f}"
        else:
            decision = f"실험 계속 진행 필요 (Inconclusive): mSPRT Lambda={lambda_n:.2f} < 임계값 {threshold:.1f} (P-value={p_val:.4f})"

        return MSPRTResult(
            observed_steps=n,
            test_statistic_lambda=round(lambda_n, 4),
            boundary_threshold=round(threshold, 2),
            always_valid_p_value=round(p_val, 5),
            reject_null=reject,
            treatment_lift=round(lift, 5),
            decision=decision,
        )

    @classmethod
    def simulate_thompson_sampling(
        cls,
        true_arm_probs: dict[str, float],
        n_rounds: int = 10000,
        random_state: int = 42,
    ) -> BanditSimulationResult:
        """Simulates Bayesian Thompson Sampling multi-armed bandit traffic allocation."""
        np.random.seed(random_state)
        arms = list(true_arm_probs.keys())

        # Beta priors (alpha=1, beta=1 uniform)
        alphas = {arm: 1.0 for arm in arms}
        betas = {arm: 1.0 for arm in arms}

        counts = {arm: 0 for arm in arms}
        successes = {arm: 0 for arm in arms}

        best_arm_prob = max(true_arm_probs.values())
        cumulative_regret = 0.0

        for _ in range(n_rounds):
            # Sample theta from posterior Beta(alpha, beta) for each arm
            samples = {arm: np.random.beta(alphas[arm], betas[arm]) for arm in arms}
            chosen_arm = max(samples, key=lambda k: samples[k])

            # Pull arm
            prob = true_arm_probs[chosen_arm]
            reward = 1 if np.random.random() < prob else 0

            # Update posterior
            alphas[chosen_arm] += reward
            betas[chosen_arm] += 1 - reward

            counts[chosen_arm] += 1
            successes[chosen_arm] += reward

            # Regret = E[optimal] - E[chosen]
            cumulative_regret += best_arm_prob - prob

        total_conv = sum(successes.values())
        conv_rates = {arm: round(successes[arm] / max(counts[arm], 1), 4) for arm in arms}
        winning_arm = max(conv_rates, key=lambda k: conv_rates[k])

        arm_states = [
            BanditArmState(
                arm_name=arm,
                trials=counts[arm],
                successes=successes[arm],
                conversion_rate=conv_rates[arm],
                posterior_alpha=round(alphas[arm], 1),
                posterior_beta=round(betas[arm], 1),
            )
            for arm in arms
        ]

        return BanditSimulationResult(
            algorithm="Thompson_Sampling",
            total_rounds=n_rounds,
            total_conversions=total_conv,
            overall_conversion_rate=round(total_conv / n_rounds, 4),
            cumulative_regret=round(cumulative_regret, 2),
            arm_allocations=counts,
            arm_conversion_rates=conv_rates,
            winning_arm=winning_arm,
            arm_states=arm_states,
        )
