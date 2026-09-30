# =============================================================================
# 파일명: network_effects.py
# 경로: src/data_analytics/network_effects.py
# 목적: 네트워크 효과, K-factor 바이럴 계수 및 확산 모델을 분석함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Network Effects & Viral Growth Analytics Engine.

Quantifies product virality, network value, and referral-driven growth:
- Viral / Referral Coefficient (K-factor) estimation via cohort tracking
- Viral loop cycle time and steady-state amplification
- Bass Diffusion Model: p (innovation), q (imitation) coefficient estimation
- Metcalfe's Law network value: V ∝ n² and Reed's Law: V ∝ 2^n for group-forming
- Referral funnel analytics: invite sent → accepted → converted chain
- Viral ceiling simulation: critical mass, market saturation trajectory
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize


@dataclass
class KFactorResult:
    """바이럴 계수(K-factor), 초청 전환율 및 바이럴 성장 등급을 저장함."""

    k_factor: float  # average invites × acceptance rate × conversion rate
    invites_per_user: float
    invite_acceptance_rate: float
    invite_conversion_rate: float
    cycle_time_days: float
    monthly_amplification: float  # total users added per month per seed user
    is_viral: bool  # k_factor > 1.0
    viral_rating: str  # "Super Viral", "Viral", "Sub-Viral", "Stalled"


@dataclass
class BassDiffusionResult:
    """Bass 확산 모형의 혁신 계수(p), 모방 계수(q) 및 최대 채택 시점 예측을 저장함."""

    p_innovation: float  # coefficient of innovation (external influence)
    q_imitation: float  # coefficient of imitation (word of mouth)
    market_potential: float  # M — total addressable market
    peak_adoption_period: int  # time period of maximum adoption rate
    peak_adoption_rate: float
    r_squared: float
    # Forecasted cumulative adoption (n_periods)
    forecast: pd.DataFrame  # columns: period, cumulative_adopters, new_adopters


@dataclass
class NetworkValueResult:
    """Metcalfe 및 Reed 법칙 기반 네트워크 가치 추정치를 저장함."""

    n_users: int
    metcalfe_value: float  # ∝ n²
    reed_value_log: float  # log₂(2^n) = n (log-normalized)
    network_density: float  # actual connections / max possible connections
    critical_mass_threshold: int  # estimated users needed for tipping point


@dataclass
class ViralGrowthReport:
    """네트워크 효과, 바이럴 퍼널 및 장기 성장 시뮬레이션 종합 리포트를 저장함."""

    k_factor: KFactorResult
    bass_diffusion: BassDiffusionResult | None
    network_value: NetworkValueResult
    referral_funnel: list[tuple[str, int, float]]  # (stage, count, step_rate)
    steady_state_growth_projection: pd.DataFrame  # period, total_users, new_from_viral
    insights: list[str] = field(default_factory=list)


class NetworkEffectsEngine:
    """사용자 간 상호작용에 따른 바이럴 전파율 및 네트워크 가치 팽창을 계량화함."""

    def compute_k_factor(
        self,
        invites_per_user: float,
        invite_acceptance_rate: float,
        invite_conversion_rate: float,
        cycle_time_days: float = 7.0,
    ) -> KFactorResult:
        """Compute viral coefficient (K-factor).

        K = invites_per_user × acceptance_rate × conversion_rate
        Monthly amplification = K^(30/cycle_time)
        """
        k = invites_per_user * invite_acceptance_rate * invite_conversion_rate
        monthly_cycles = 30.0 / max(cycle_time_days, 0.1)
        monthly_amp = k**monthly_cycles if k > 0 else 0.0

        if k >= 1.5:
            rating = "Super Viral"
        elif k >= 1.0:
            rating = "Viral"
        elif k >= 0.5:
            rating = "Sub-Viral (referral augmented)"
        else:
            rating = "Stalled (referral negligible)"

        return KFactorResult(
            k_factor=round(k, 4),
            invites_per_user=invites_per_user,
            invite_acceptance_rate=invite_acceptance_rate,
            invite_conversion_rate=invite_conversion_rate,
            cycle_time_days=cycle_time_days,
            monthly_amplification=round(min(monthly_amp, 1e6), 4),  # cap for display
            is_viral=k >= 1.0,
            viral_rating=rating,
        )

    def fit_bass_diffusion(
        self,
        adoption_series: np.ndarray,  # cumulative adopters per period
        market_potential: float | None = None,
    ) -> BassDiffusionResult:
        """Fit Bass Diffusion Model to cumulative adoption data.

        dN/dt = (p + q * N/M) * (M - N)
        Cumulative: N(t) = M * (1 - e^(-(p+q)t)) / (1 + (q/p) * e^(-(p+q)t))
        """
        T = len(adoption_series)
        if market_potential is None:
            market_potential = float(adoption_series[-1]) * 2.5  # rough TAM estimate

        M = market_potential
        t = np.arange(1, T + 1, dtype=float)

        def bass_cumulative(t_arr: np.ndarray, p: float, q: float) -> np.ndarray:
            """Bass cumulative adoption N(t)."""
            pq = p + q
            return M * (1 - np.exp(-pq * t_arr)) / (1 + (q / max(p, 1e-8)) * np.exp(-pq * t_arr))

        # Initial guess: p=0.01, q=0.30
        try:
            popt, _ = optimize.curve_fit(
                bass_cumulative,
                t,
                adoption_series.astype(float),
                p0=[0.01, 0.30],
                bounds=([1e-4, 1e-4], [0.5, 0.99]),
                maxfev=5000,
            )
            p_fit, q_fit = float(popt[0]), float(popt[1])
        except Exception:
            p_fit, q_fit = 0.01, 0.30  # fallback to defaults

        # Compute fitted values
        fitted = bass_cumulative(t, p_fit, q_fit)
        ss_res = np.sum((adoption_series - fitted) ** 2)
        ss_tot = np.sum((adoption_series - adoption_series.mean()) ** 2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)

        # Peak adoption at t* = ln(q/p) / (p+q)
        if q_fit > p_fit:
            t_star = np.log(q_fit / p_fit) / (p_fit + q_fit)
        else:
            t_star = 1.0
        peak_period = max(1, int(round(t_star)))
        peak_rate = float((p_fit + q_fit) ** 2 / (4 * q_fit) * M) if q_fit > 0 else 0.0

        # Forecast 2× the data length
        t_fc = np.arange(1, T * 2 + 1, dtype=float)
        cum_fc = bass_cumulative(t_fc, p_fit, q_fit)
        new_fc = np.diff(cum_fc, prepend=0.0)
        forecast_df = pd.DataFrame(
            {
                "period": t_fc.astype(int),
                "cumulative_adopters": np.round(cum_fc).astype(int),
                "new_adopters": np.round(new_fc).astype(int),
            }
        )

        return BassDiffusionResult(
            p_innovation=round(p_fit, 5),
            q_imitation=round(q_fit, 5),
            market_potential=round(M, 0),
            peak_adoption_period=peak_period,
            peak_adoption_rate=round(peak_rate, 0),
            r_squared=round(r2, 4),
            forecast=forecast_df,
        )

    def compute_network_value(
        self,
        n_users: int,
        actual_connections: int | None = None,
        metcalfe_constant: float = 1.0,
    ) -> NetworkValueResult:
        """Compute Metcalfe's and Reed's Law network value estimates.

        Metcalfe: V = c * n² (n unique pairs: n*(n-1)/2)
        Reed: V ∝ 2^n (number of possible non-trivial subgroups)
        """
        max_connections = n_users * (n_users - 1) / 2
        metcalfe_value = metcalfe_constant * n_users**2
        # Reed's Law is exponential; log-normalize for display
        reed_value_log = n_users  # log₂(2^n) = n

        density = (actual_connections / max_connections) if actual_connections and max_connections > 0 else 0.0

        # Critical mass heuristic: typically 10-20% of TAM or sqrt(TAM)
        critical_mass = max(10, int(np.sqrt(n_users) * 3))

        return NetworkValueResult(
            n_users=n_users,
            metcalfe_value=round(metcalfe_value, 0),
            reed_value_log=reed_value_log,
            network_density=round(density, 4),
            critical_mass_threshold=critical_mass,
        )

    def simulate_viral_growth(
        self,
        seed_users: int,
        k_factor: float,
        organic_new_per_period: int,
        n_periods: int = 24,
    ) -> pd.DataFrame:
        """Simulate user growth trajectory under K-factor viral loop.

        Model: U(t+1) = U(t) + U(t) * K + organic_new
        """
        rows = []
        total = float(seed_users)
        for t in range(n_periods + 1):
            new_viral = round(total * k_factor) if t > 0 else 0
            total += new_viral + organic_new_per_period if t > 0 else 0
            rows.append(
                {
                    "period": t,
                    "total_users": round(total),
                    "new_from_viral": new_viral,
                    "new_organic": organic_new_per_period if t > 0 else 0,
                    "viral_share_pct": round(new_viral / max(new_viral + organic_new_per_period, 1) * 100, 1)
                    if t > 0
                    else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def full_analysis(
        self,
        invites_per_user: float,
        invite_acceptance_rate: float,
        invite_conversion_rate: float,
        cycle_time_days: float,
        current_users: int,
        historical_adoption: np.ndarray | None = None,
        seed_users: int = 1000,
        organic_new_per_period: int = 200,
    ) -> ViralGrowthReport:
        """Run comprehensive viral and network effects analysis."""

        k_result = self.compute_k_factor(
            invites_per_user, invite_acceptance_rate, invite_conversion_rate, cycle_time_days
        )

        bass_result: BassDiffusionResult | None = None
        if historical_adoption is not None and len(historical_adoption) >= 6:
            bass_result = self.fit_bass_diffusion(historical_adoption)

        net_val = self.compute_network_value(current_users)

        # Referral funnel summary
        invited = int(current_users * invites_per_user)
        accepted = int(invited * invite_acceptance_rate)
        converted = int(accepted * invite_conversion_rate)
        referral_funnel = [
            ("초대 발송 (Invites Sent)", invited, 1.0),
            ("초대 수락 (Accepted)", accepted, round(invite_acceptance_rate, 3)),
            ("등록 전환 (Converted)", converted, round(invite_conversion_rate, 3)),
        ]

        growth_df = self.simulate_viral_growth(seed_users, k_result.k_factor, organic_new_per_period, 24)

        # Insights
        k = k_result.k_factor
        insights = [
            f"K-factor = {k:.3f} → {k_result.viral_rating}.",
            f"30일 바이럴 증폭(Monthly Amplification): {k_result.monthly_amplification:.2f}x (k>1 이면 자체 지속 성장).",
            f"Metcalfe 네트워크 가치 지수: {net_val.metcalfe_value:,.0f} (∝ n² = {current_users:,}²).",
            f"임계 질량(Critical Mass) 추정치: {net_val.critical_mass_threshold:,}명 (현재 {current_users:,}명 {'초과 (달성)' if current_users >= net_val.critical_mass_threshold else '미달 (주의)'}).",
            f"초대 퍼널: {current_users:,}명 → {invited:,}발송 → {accepted:,}수락 → {converted:,}전환 (순 K-chain 완성).",
        ]
        if bass_result:
            insights.append(
                f"Bass 확산 모델: p={bass_result.p_innovation:.4f} (혁신), q={bass_result.q_imitation:.4f} (모방) — R²={bass_result.r_squared:.3f}. 최고 채택률: period {bass_result.peak_adoption_period}."
            )

        return ViralGrowthReport(
            k_factor=k_result,
            bass_diffusion=bass_result,
            network_value=net_val,
            referral_funnel=referral_funnel,
            steady_state_growth_projection=growth_df,
            insights=insights,
        )


def generate_synthetic_adoption_curve(
    M: float = 100_000,
    p: float = 0.008,
    q: float = 0.38,
    n_periods: int = 30,
    noise_std: float = 200.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate synthetic Bass diffusion cumulative adoption curve."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, n_periods + 1, dtype=float)
    pq = p + q
    cum = M * (1 - np.exp(-pq * t)) / (1 + (q / p) * np.exp(-pq * t))
    cum += rng.normal(0, noise_std, n_periods)
    cum = np.clip(cum, 0, M)
    cum = np.maximum.accumulate(cum)  # ensure monotone
    return cum
