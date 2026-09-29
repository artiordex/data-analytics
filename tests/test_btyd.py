"""Unit tests for BTYD (BG/NBD & Gamma-Gamma) CLV models."""

from __future__ import annotations

import pandas as pd
import pytest

from data_analytics.clv_btyd import BTYDEngine
from data_analytics.loader import DataLoader


def test_btyd_pipeline() -> None:
    tx = DataLoader.load_sample_transactions()
    rfm = BTYDEngine.calculate_rfm_summary(tx)
    assert "frequency" in rfm.columns
    assert "recency" in rfm.columns
    assert "tenure" in rfm.columns
    assert "monetary_value" in rfm.columns
    assert rfm["frequency"].min() >= 0

    res = BTYDEngine.run_full_clv_analysis(tx, forward_days=365)
    assert res.bgnbd_params.r > 0
    assert res.bgnbd_params.alpha > 0
    assert res.cohort_summary["total_customers"] > 0
    assert res.cohort_summary["avg_p_alive"] > 0
    assert len(res.customer_predictions) == len(rfm)
    assert (res.customer_predictions["p_alive"] >= 0).all()
    assert (res.customer_predictions["p_alive"] <= 1.0).all()
    assert res.customer_predictions["predicted_clv_1y"].min() >= 0
