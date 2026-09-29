"""Unit tests for Multi-Touch Attribution Engine."""

from __future__ import annotations

import pandas as pd
import pytest

from data_analytics.attribution import MultiTouchAttributionEngine


def test_markov_attribution() -> None:
    data = [
        {"path": "SEO > Ads", "converted": 1},
        {"path": "Ads > Direct", "converted": 1},
        {"path": "SEO", "converted": 0},
        {"path": "Content > Ads > Direct", "converted": 1},
        {"path": "Direct", "converted": 0},
    ]
    df = pd.DataFrame(data * 20)

    res = MultiTouchAttributionEngine.fit_markov_attribution(df)
    assert res.total_conversions == 60
    assert len(res.markov_attribution) == 4
    # Weights sum to approx 100%
    total_share = sum(res.markov_attribution.values())
    assert 99.0 <= total_share <= 101.0
    assert "Direct" in res.removal_effects
    assert len(res.comparison_table) == 4
    assert len(res.key_insights) >= 2
