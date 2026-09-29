"""Unit tests for Customer Clustering Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_analytics.clustering import CustomerClusteringEngine


def test_kmeans_and_gmm() -> None:
    np.random.seed(42)
    # Generate 3 distinct clusters
    c1 = np.random.normal(10, 1, (50, 3))
    c2 = np.random.normal(50, 2, (50, 3))
    c3 = np.random.normal(100, 3, (50, 3))

    data = np.vstack([c1, c2, c3])
    df = pd.DataFrame(data, columns=["f1", "f2", "f3"])

    # 1. Optimal K-Means
    res = CustomerClusteringEngine.fit_optimal_kmeans(df, ["f1", "f2", "f3"], min_k=2, max_k=4)
    assert res.optimal_k == 3
    assert res.silhouette_avg > 0.50
    assert len(res.cluster_profiles) == 3
    assert "cluster" in res.labeled_dataframe.columns
    assert "pca_1" in res.labeled_dataframe.columns

    # 2. GMM soft clustering
    gmm_df, bic = CustomerClusteringEngine.fit_gaussian_mixture(df, ["f1", "f2", "f3"], n_components=3)
    assert "prob_cluster_0" in gmm_df.columns
    assert "gmm_cluster" in gmm_df.columns
    assert bic != 0.0
