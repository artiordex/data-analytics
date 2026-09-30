# =============================================================================
# 파일명: clv_btyd.py
# 경로: src/data_analytics/clv_btyd.py
# 목적: BG/NBD 및 감마-감마 계량경제 모형 기반 고객 생애 가치를 예측함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""BTYD (Buy 'Til You Die) Econometric CLV Engine.

Implements the BG/NBD (Beta-Geometric/Negative Binomial Distribution) transaction model
and Gamma-Gamma spend model for non-contractual customer lifetime value estimation.
Reference: Fader, Hardie, & Lee (2005).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special

logger = logging.getLogger("data_analytics.clv_btyd")


@dataclass
class BGNBDParams:
    """BG/NBD 계량경제학 모형의 적합 파라미터(r, alpha, a, b)를 저장함."""
    r: float
    alpha: float
    a: float
    b: float
    log_likelihood: float


@dataclass
class GammaGammaParams:
    """감마-감마 지출 모형의 적합 파라미터(p, q, v)를 저장함."""
    p: float
    q: float
    v: float
    log_likelihood: float


@dataclass
class CustomerBTYDPrediction:
    """개별 고객의 생존 확률, 기대 구매 수, 예상 지출액 및 1년 CLV 예측치를 저장함."""
    user_id: str
    frequency: int
    recency_days: float
    tenure_days: float
    p_alive: float  # P(Alive): probability user has not churned
    expected_purchases_1y: float
    expected_avg_spend: float
    predicted_clv_1y: float


@dataclass
class BTYDModelResult:
    """BTYD 파이프라인 전체 모형 적합 결과 및 고객별 예측 요약을 저장함."""
    bgnbd_params: BGNBDParams
    gamma_params: GammaGammaParams | None
    customer_predictions: pd.DataFrame
    cohort_summary: dict[str, Any]


class BTYDEngine:
    """BG/NBD 및 감마-감마 계량경제학 모형을 적합하여 계약 비구독형 고객의 미래 생애 가치를 예측함."""

    @classmethod
    def calculate_rfm_summary(
        cls,
        transactions_df: pd.DataFrame,
        user_col: str = "user_id",
        date_col: str = "transaction_date",
        amount_col: str = "amount",
        reference_date: datetime | None = None,
    ) -> pd.DataFrame:
        """Transforms raw transaction log into BTYD RFM summary (x, t_x, T, monetary_value).

        x (frequency): number of REPEAT transactions (total - 1).
        t_x (recency): time in days from first purchase to last purchase.
        T (tenure): time in days from first purchase to analysis reference date.
        monetary_value: average spend across repeat transactions.
        """
        df = transactions_df.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        if reference_date is None:
            ref_dt = df[date_col].max() + timedelta(days=1)
        else:
            ref_dt = pd.to_datetime(reference_date)

        # Aggregate transactions
        user_groups = df.groupby(user_col)
        records = []

        for uid, group in user_groups:
            n_tx = len(group)
            t_first = group[date_col].min()
            t_last = group[date_col].max()

            frequency = max(0, n_tx - 1)
            recency = max(0.0, (t_last - t_first).total_seconds() / 86400.0)
            tenure = max(recency, (ref_dt - t_first).total_seconds() / 86400.0)

            # Monetary value: mean of repeat purchases (or overall mean if frequency=0)
            if frequency > 0:
                # Exclude first purchase
                sorted_group = group.sort_values(date_col)
                monetary = float(sorted_group.iloc[1:][amount_col].mean())
            else:
                monetary = float(group[amount_col].mean())

            records.append(
                {
                    user_col: uid,
                    "frequency": frequency,
                    "recency": recency,
                    "tenure": tenure,
                    "monetary_value": monetary,
                }
            )

        return pd.DataFrame(records)

    @classmethod
    def fit_bgnbd(
        cls,
        frequency: np.ndarray,
        recency: np.ndarray,
        tenure: np.ndarray,
    ) -> BGNBDParams:
        """Fits BG/NBD parameters (r, alpha, a, b) via Maximum Likelihood Estimation (MLE)."""
        x = np.asarray(frequency, dtype=float)
        t_x = np.asarray(recency, dtype=float)
        T = np.asarray(tenure, dtype=float)

        # Negative log-likelihood function
        def neg_log_likelihood(params: np.ndarray) -> float:
            r, alpha, a, b = params
            if r <= 0 or alpha <= 0 or a <= 0 or b <= 0:
                return 1e12

            # Fader et al. (2005) Equation (6)
            A1 = special.gammaln(r + x) - special.gammaln(r) + r * np.log(alpha)
            A2 = special.betaln(a, b + x) - special.betaln(a, b)

            # Terms: (alpha + T)^-(r+x) + (x>0)*a/(b+x-1)*(alpha + t_x)^-(r+x)
            term1 = -(r + x) * np.log(alpha + T)

            nonzero_x = x > 0
            if np.any(nonzero_x):
                log_ratio = (
                    np.log(a) - np.log(b + x[nonzero_x] - 1.0) - (r + x[nonzero_x]) * np.log(alpha + t_x[nonzero_x])
                )
                # log(exp(term1) + exp(term2)) using logaddexp
                term1_sub = term1[nonzero_x]
                term_combined = np.logaddexp(term1_sub, log_ratio)
                ll = A1[nonzero_x] + A2[nonzero_x] + term_combined
            else:
                ll = np.array([], dtype=float)

            zero_x = x == 0
            if np.any(zero_x):
                ll_zero = A1[zero_x] + A2[zero_x] + term1[zero_x]
                total_ll = np.sum(ll) + np.sum(ll_zero)
            else:
                total_ll = np.sum(ll)

            if not np.isfinite(total_ll):
                return 1e12
            return -float(total_ll)

        init_params = np.array([0.5, 30.0, 0.5, 2.0])
        bounds = [(1e-4, 50.0), (1e-4, 500.0), (1e-4, 50.0), (1e-4, 50.0)]

        res = optimize.minimize(neg_log_likelihood, init_params, bounds=bounds, method="L-BFGS-B")
        r, alpha, a, b = res.x

        return BGNBDParams(
            r=round(float(r), 4),
            alpha=round(float(alpha), 4),
            a=round(float(a), 4),
            b=round(float(b), 4),
            log_likelihood=round(-float(res.fun), 2),
        )

    @classmethod
    def calculate_p_alive(
        cls,
        frequency: np.ndarray,
        recency: np.ndarray,
        tenure: np.ndarray,
        params: BGNBDParams,
    ) -> np.ndarray:
        """Calculates conditional probability P(Alive | x, t_x, T) for each customer."""
        r, alpha, a, b = params.r, params.alpha, params.a, params.b
        x = np.asarray(frequency, dtype=float)
        t_x = np.asarray(recency, dtype=float)
        T = np.asarray(tenure, dtype=float)

        # Fader et al. (2005) Equation (18)
        # P(Alive) = [ 1 + (a / (b + x - 1)) * ((alpha + T) / (alpha + t_x))^(r + x) ]^-1  for x > 0
        p_alive = np.ones_like(x)
        nonzero = x > 0
        if np.any(nonzero):
            term = (a / (b + x[nonzero] - 1.0)) * ((alpha + T[nonzero]) / (alpha + t_x[nonzero])) ** (r + x[nonzero])
            p_alive[nonzero] = 1.0 / (1.0 + term)

        return np.clip(p_alive, 0.0, 1.0)

    @classmethod
    def predict_expected_purchases(
        cls,
        frequency: np.ndarray,
        recency: np.ndarray,
        tenure: np.ndarray,
        params: BGNBDParams,
        t_periods_days: float = 365.0,
    ) -> np.ndarray:
        """Forecasts expected transactions in the forward t_periods_days."""
        r, alpha, a, b = params.r, params.alpha, params.a, params.b
        x = np.asarray(frequency, dtype=float)
        T = np.asarray(tenure, dtype=float)

        p_alive = cls.calculate_p_alive(frequency, recency, tenure, params)

        # Expected conditional transactions: (r + x) / (alpha + T) * P(Alive) * (a + b + x - 1) / (a - 1)
        # For stable projection:
        decay = (a + b + x - 1.0) / (a - 1.0) if a > 1.0 else 1.0
        expected_tx = ((r + x) / (alpha + T)) * p_alive * t_periods_days * decay
        return np.clip(expected_tx, 0.0, None)

    @classmethod
    def fit_gamma_gamma(cls, frequency: np.ndarray, monetary_value: np.ndarray) -> GammaGammaParams | None:
        """Fits Gamma-Gamma submodel for expected monetary value per transaction."""
        repeat_mask = frequency > 0
        if np.sum(repeat_mask) < 10:
            return None

        x = frequency[repeat_mask].astype(float)
        m = monetary_value[repeat_mask].astype(float)

        def neg_log_likelihood(params: np.ndarray) -> float:
            p, q, v = params
            if p <= 0 or q <= 0 or v <= 0:
                return 1e12

            # Gamma-Gamma log-likelihood
            term1 = special.gammaln(p * x + q) - special.gammaln(p * x) - special.gammaln(q)
            term2 = q * np.log(v) + (p * x - 1.0) * np.log(m) + (p * x) * np.log(x)
            term3 = -(p * x + q) * np.log(x * m + v)
            ll = term1 + term2 + term3
            return -float(np.sum(ll))

        init_params = np.array([1.0, 1.0, np.mean(m)])
        bounds = [(1e-4, 50.0), (1e-4, 50.0), (1e-4, 1e7)]

        try:
            res = optimize.minimize(neg_log_likelihood, init_params, bounds=bounds, method="L-BFGS-B")
            p, q, v = res.x
            return GammaGammaParams(
                p=round(float(p), 4),
                q=round(float(q), 4),
                v=round(float(v), 2),
                log_likelihood=round(-float(res.fun), 2),
            )
        except Exception:
            return None

    @classmethod
    def run_full_clv_analysis(
        cls,
        transactions_df: pd.DataFrame,
        user_col: str = "user_id",
        date_col: str = "transaction_date",
        amount_col: str = "amount",
        forward_days: int = 365,
        annual_discount_rate: float = 0.08,
    ) -> BTYDModelResult:
        """Executes full BG/NBD and Gamma-Gamma pipeline to predict individual customer CLV."""
        rfm = cls.calculate_rfm_summary(transactions_df, user_col, date_col, amount_col)

        freq = np.asarray(rfm["frequency"].to_numpy(), dtype=float)
        rec = np.asarray(rfm["recency"].to_numpy(), dtype=float)
        ten = np.asarray(rfm["tenure"].to_numpy(), dtype=float)
        mon = np.asarray(rfm["monetary_value"].to_numpy(), dtype=float)

        bgnbd = cls.fit_bgnbd(freq, rec, ten)
        p_alive = cls.calculate_p_alive(freq, rec, ten, bgnbd)
        exp_tx = cls.predict_expected_purchases(freq, rec, ten, bgnbd, t_periods_days=float(forward_days))

        gamma = cls.fit_gamma_gamma(freq, mon)

        # Expected transaction monetary value
        if gamma:
            p, q, v = gamma.p, gamma.q, gamma.v
            exp_spend = (p * freq * mon + q * v) / (p * freq + q - 1.0)
            # Replace invalid or non-repeat with average
            exp_spend = np.where(np.isfinite(exp_spend) & (exp_spend > 0), exp_spend, np.mean(mon))
        else:
            exp_spend = mon

        # Discount factor
        discount = 1.0 / (1.0 + annual_discount_rate * (forward_days / 365.0))
        predicted_clv = exp_tx * exp_spend * discount

        rfm["p_alive"] = np.round(p_alive, 4)
        rfm["expected_purchases_1y"] = np.round(exp_tx, 2)
        rfm["expected_avg_spend"] = np.round(exp_spend, 0)
        rfm["predicted_clv_1y"] = np.round(predicted_clv, 0)

        # Cohort summary
        summary = {
            "total_customers": len(rfm),
            "active_customers_p_alive_over_50": int((rfm["p_alive"] >= 0.50).sum()),
            "avg_p_alive": round(float(rfm["p_alive"].mean()), 4),
            "total_expected_forward_revenue": round(float(rfm["predicted_clv_1y"].sum()), 0),
            "avg_expected_clv": round(float(rfm["predicted_clv_1y"].mean()), 0),
            "bgnbd_parameters": {"r": bgnbd.r, "alpha": bgnbd.alpha, "a": bgnbd.a, "b": bgnbd.b},
        }

        return BTYDModelResult(
            bgnbd_params=bgnbd,
            gamma_params=gamma,
            customer_predictions=rfm.sort_values("predicted_clv_1y", ascending=False).reset_index(drop=True),
            cohort_summary=summary,
        )
