# =============================================================================
# 파일명: price_elasticity.py
# 경로: src/data_analytics/price_elasticity.py
# 목적: 가격 탄력성 추정 및 수요 충격 시뮬레이션을 수행함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""Price Elasticity & Demand Shock Simulation Engine.

Multi-dimensional own-price and cross-price elasticity estimation via:
- Log-log OLS regression (constant elasticity model)
- Robust WLS with huber weighting (outlier-resistant)
- Price tier segmentation elasticity (by plan / cohort)
- Demand shock impulse response simulation (price -> volume trajectory)
- Revenue optimization: iso-revenue curve, optimal price point under demand curve
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import HuberRegressor


@dataclass
class ElasticityEstimate:
    """단일 상품/세그먼트의 가격 탄력성 계수 및 통계적 유의도를 저장함."""

    segment: str  # "overall" or plan-tier name
    own_price_elasticity: float  # dln(Q)/dln(P)
    se: float
    t_stat: float
    p_value: float
    r_squared: float
    n_obs: int
    is_elastic: bool  # |e| > 1
    interpretation: str


@dataclass
class CrossElasticityEstimate:
    """두 상품 간 교차 가격 탄력성 및 대체재/보완재 판정 결과를 저장함."""

    product_a: str
    product_b: str
    cross_elasticity: float  # dln(Q_A)/dln(P_B)
    relationship: str  # "substitute", "complement", "independent"


@dataclass
class DemandShockSimulation:
    """가격 변동 시나리오에 따른 수요 및 매출 변화 시뮬레이션 결과를 저장함."""

    initial_price: float
    new_price: float
    price_change_pct: float
    periods: int
    # Time series of (period, simulated_volume, simulated_revenue)
    trajectory: pd.DataFrame
    immediate_volume_change_pct: float
    steady_state_volume_change_pct: float
    revenue_impact_pct: float
    elasticity_used: float


@dataclass
class RevenueOptimizationResult:
    """추정된 수요 곡선 하에서 매출을 극대화하는 최적 가격을 저장함."""

    optimal_price: float
    optimal_quantity: float
    optimal_revenue: float
    current_price: float
    current_quantity: float
    current_revenue: float
    revenue_uplift_pct: float
    price_change_recommendation: str


@dataclass
class PriceElasticityResult:
    """가격 탄력성 회귀, 교차 탄력성 및 최적화 종합 결과를 저장함."""

    overall: ElasticityEstimate
    by_segment: list[ElasticityEstimate]
    cross_elasticities: list[CrossElasticityEstimate]
    revenue_optimization: RevenueOptimizationResult
    demand_shock: DemandShockSimulation
    insights: list[str] = field(default_factory=list)


class PriceElasticityEngine:
    """로그-로그 회귀 모형을 통해 가격 민감도를 추정하고 최적 수익 가격을 도출함."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def estimate_log_log_elasticity(
        self,
        prices: np.ndarray,
        quantities: np.ndarray,
        segment_name: str = "overall",
        use_robust: bool = False,
    ) -> ElasticityEstimate:
        """Estimate constant price elasticity via log-log OLS (or robust Huber).

        Model: ln(Q) = α + ε·ln(P) + u
        """
        valid_mask = (prices > 0) & (quantities > 0)
        ln_p = np.log(prices[valid_mask])
        ln_q = np.log(quantities[valid_mask])
        n = len(ln_p)

        if n < 4:
            return ElasticityEstimate(
                segment=segment_name,
                own_price_elasticity=float("nan"),
                se=float("nan"),
                t_stat=float("nan"),
                p_value=float("nan"),
                r_squared=float("nan"),
                n_obs=n,
                is_elastic=False,
                interpretation="Insufficient data",
            )

        if use_robust:
            X = ln_p.reshape(-1, 1)
            model = HuberRegressor(epsilon=1.35, max_iter=300)
            model.fit(X, ln_q)
            elasticity = float(model.coef_[0])
            # Approximate R² from robust predictions
            ln_q_hat = model.predict(X)
            ss_res = np.sum((ln_q - ln_q_hat) ** 2)
            ss_tot = np.sum((ln_q - ln_q.mean()) ** 2)
            r2 = 1.0 - ss_res / (ss_tot + 1e-12)
            # Bootstrap SE for Huber
            se = self._bootstrap_se(ln_p, ln_q, n_boot=300)
        else:
            # OLS via numpy lstsq
            X = np.column_stack([np.ones(n), ln_p])
            coeffs, residuals, rank, sv = np.linalg.lstsq(X, ln_q, rcond=None)
            _, elasticity = coeffs[0], coeffs[1]
            ln_q_hat = X @ coeffs
            ss_res = np.sum((ln_q - ln_q_hat) ** 2)
            ss_tot = np.sum((ln_q - ln_q.mean()) ** 2)
            r2 = 1.0 - ss_res / (ss_tot + 1e-12)
            sigma2 = ss_res / max(n - 2, 1)
            XtX_inv = np.linalg.pinv(X.T @ X)
            se = float(np.sqrt(sigma2 * XtX_inv[1, 1]))

        t_stat = elasticity / (se + 1e-12)
        p_val = float(2 * stats.t.sf(abs(t_stat), df=n - 2))
        is_elastic = abs(elasticity) > 1.0

        if elasticity < -1:
            interp = f"Elastic demand (ε={elasticity:.2f}): 1% price increase → {elasticity:.1f}% volume drop."
        elif -1 <= elasticity < 0:
            interp = f"Inelastic demand (ε={elasticity:.2f}): relatively insensitive to price changes."
        elif elasticity >= 0:
            interp = f"Giffen/Veblen good (ε={elasticity:.2f}): demand rises with price."
        else:
            interp = "Unit elastic (ε≈-1)."

        return ElasticityEstimate(
            segment=segment_name,
            own_price_elasticity=round(elasticity, 4),
            se=round(se, 4),
            t_stat=round(t_stat, 3),
            p_value=round(p_val, 4),
            r_squared=round(r2, 4),
            n_obs=n,
            is_elastic=is_elastic,
            interpretation=interp,
        )

    def _bootstrap_se(self, ln_p: np.ndarray, ln_q: np.ndarray, n_boot: int = 300) -> float:
        n = len(ln_p)
        boot_coefs = []
        for _ in range(n_boot):
            idx = self.rng.integers(0, n, size=n)
            X = np.column_stack([np.ones(n), ln_p[idx]])
            y = ln_q[idx]
            try:
                c, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                boot_coefs.append(c[1])
            except Exception:
                pass
        return float(np.std(boot_coefs)) if boot_coefs else 0.01

    def simulate_demand_shock(
        self,
        current_price: float,
        current_quantity: float,
        new_price: float,
        elasticity: float,
        periods: int = 12,
        adjustment_speed: float = 0.7,  # fraction of full adjustment per period
    ) -> DemandShockSimulation:
        """Simulate volume and revenue trajectory after a price change.

        Uses partial-adjustment model: partial adjustment toward long-run quantity.
        """
        price_change_pct = (new_price - current_price) / current_price * 100
        long_run_qty = current_quantity * ((new_price / current_price) ** elasticity)
        immediate_qty = current_quantity * ((new_price / current_price) ** (elasticity * adjustment_speed))

        rows = []
        qty = current_quantity
        for t in range(periods + 1):
            if t == 0:
                rows.append({"period": 0, "price": current_price, "quantity": qty, "revenue": current_price * qty})
            else:
                # Geometric decay toward long-run equilibrium
                qty = long_run_qty + (qty - long_run_qty) * (1 - adjustment_speed)
                rows.append(
                    {"period": t, "price": new_price, "quantity": round(qty, 2), "revenue": round(new_price * qty, 2)}
                )

        traj = pd.DataFrame(rows)
        final_qty = float(traj["quantity"].iloc[-1])
        final_revenue = float(traj["revenue"].iloc[-1])
        base_revenue = current_price * current_quantity

        return DemandShockSimulation(
            initial_price=current_price,
            new_price=new_price,
            price_change_pct=round(price_change_pct, 2),
            periods=periods,
            trajectory=traj,
            immediate_volume_change_pct=round((immediate_qty - current_quantity) / current_quantity * 100, 2),
            steady_state_volume_change_pct=round((final_qty - current_quantity) / current_quantity * 100, 2),
            revenue_impact_pct=round((final_revenue - base_revenue) / base_revenue * 100, 2),
            elasticity_used=elasticity,
        )

    def optimize_price(
        self,
        current_price: float,
        current_quantity: float,
        elasticity: float,
        price_bounds: tuple[float, float] | None = None,
    ) -> RevenueOptimizationResult:
        """Find revenue-maximizing price under constant elasticity demand.

        Q(P) = Q0 * (P/P0)^ε
        R(P) = P * Q(P) = Q0 * P0^(-ε) * P^(1+ε)
        dR/dP = 0 → P* = P0 when ε = -1 (unit elastic boundary)
        For |ε| > 1: optimal P_opt derived from FOC or via scipy.minimize_scalar.
        """
        if price_bounds is None:
            price_bounds = (current_price * 0.3, current_price * 3.0)

        def neg_revenue(p: float) -> float:
            q = current_quantity * (p / current_price) ** elasticity
            return -(p * q)

        result = optimize.minimize_scalar(
            neg_revenue,
            bounds=price_bounds,
            method="bounded",
        )
        opt_price = float(result.x)
        opt_qty = current_quantity * (opt_price / current_price) ** elasticity
        opt_revenue = opt_price * opt_qty
        base_revenue = current_price * current_quantity
        uplift = (opt_revenue - base_revenue) / base_revenue * 100

        if opt_price > current_price * 1.02:
            rec = f"가격을 ₩{opt_price:,.0f}으로 {(opt_price / current_price - 1) * 100:.1f}% 인상 권고."
        elif opt_price < current_price * 0.98:
            rec = f"가격을 ₩{opt_price:,.0f}으로 {(1 - opt_price / current_price) * 100:.1f}% 인하 → 수요 탄력성 활용 권고."
        else:
            rec = f"현재 가격 ₩{current_price:,.0f}이 수익 최적점에 근접함."

        return RevenueOptimizationResult(
            optimal_price=round(opt_price, 0),
            optimal_quantity=round(opt_qty, 2),
            optimal_revenue=round(opt_revenue, 2),
            current_price=current_price,
            current_quantity=current_quantity,
            current_revenue=round(base_revenue, 2),
            revenue_uplift_pct=round(uplift, 2),
            price_change_recommendation=rec,
        )

    def full_analysis(
        self, df: pd.DataFrame, price_col: str, quantity_col: str, segment_col: str | None = None
    ) -> PriceElasticityResult:
        """Run full price elasticity analysis pipeline.

        Args:
            df: DataFrame with price and quantity columns.
            price_col: Column name for price.
            quantity_col: Column name for quantity.
            segment_col: Optional categorical column for per-segment elasticity.
        """
        prices = df[price_col].values.astype(float)
        quantities = df[quantity_col].values.astype(float)

        # Overall elasticity (robust=True for resilience to outliers)
        overall = self.estimate_log_log_elasticity(prices, quantities, "overall", use_robust=True)

        # Per-segment elasticity
        by_segment: list[ElasticityEstimate] = []
        if segment_col and segment_col in df.columns:
            for seg, grp in df.groupby(segment_col):
                seg_est = self.estimate_log_log_elasticity(
                    grp[price_col].values.astype(float),
                    grp[quantity_col].values.astype(float),
                    str(seg),
                    use_robust=False,
                )
                by_segment.append(seg_est)

        # Cross-price elasticity placeholder (requires multi-product data)
        cross_elasticities: list[CrossElasticityEstimate] = []

        # Demand shock: +10% price increase
        avg_price = float(np.median(prices[prices > 0]))
        avg_qty = float(np.median(quantities[quantities > 0]))
        shock = self.simulate_demand_shock(
            current_price=avg_price,
            current_quantity=avg_qty,
            new_price=avg_price * 1.10,
            elasticity=overall.own_price_elasticity,
            periods=12,
        )

        # Revenue optimization
        rev_opt = self.optimize_price(
            current_price=avg_price,
            current_quantity=avg_qty,
            elasticity=overall.own_price_elasticity,
        )

        # Insights
        e = overall.own_price_elasticity
        insights = [
            f"전체 가격 탄력성: ε = {e:.3f} — {'탄력적 (|ε|>1): 가격 인하 시 수익 증가 가능' if abs(e) > 1 else '비탄력적 (|ε|<1): 가격 인상이 수익에 유리'}.",
            f"+10% 가격 인상 시 수량 즉각 변화: {shock.immediate_volume_change_pct:+.1f}%, 12개월 정착 후: {shock.steady_state_volume_change_pct:+.1f}%.",
            f"수익 영향 (가격 인상 시): {shock.revenue_impact_pct:+.1f}%.",
            f"수익 최적 가격점: ₩{rev_opt.optimal_price:,.0f} (현재 대비 {(rev_opt.optimal_price / avg_price - 1) * 100:+.1f}%), 예상 수익 증분: {rev_opt.revenue_uplift_pct:+.1f}%.",
            rev_opt.price_change_recommendation,
        ]

        return PriceElasticityResult(
            overall=overall,
            by_segment=by_segment,
            cross_elasticities=cross_elasticities,
            revenue_optimization=rev_opt,
            demand_shock=shock,
            insights=insights,
        )


def generate_saas_pricing_dataset(
    n_periods: int = 200,
    base_price: float = 299.0,
    base_quantity: float = 500.0,
    true_elasticity: float = -1.8,
    n_segments: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic SaaS pricing experiment dataset.

    Simulates price variation across time periods with known ground-truth elasticity.
    """
    rng = np.random.default_rng(seed)
    segments = ["Starter", "Growth", "Enterprise"]
    segment_elasticities = [-2.2, -1.8, -0.9]

    rows = []
    for i in range(n_periods):
        seg_idx = i % n_segments
        seg = segments[seg_idx]
        seg_e = segment_elasticities[seg_idx]

        # Simulate price variation: ±30% around base
        price = base_price * rng.uniform(0.7, 1.4)
        # Log-log demand with noise
        noise = rng.normal(0, 0.12)
        quantity = base_quantity * (price / base_price) ** seg_e * np.exp(noise)
        quantity = max(1.0, quantity)
        revenue = price * quantity

        rows.append(
            {
                "period": i,
                "segment": seg,
                "price": round(price, 2),
                "quantity": round(quantity, 1),
                "revenue": round(revenue, 2),
                "true_elasticity": seg_e,
            }
        )

    return pd.DataFrame(rows)
