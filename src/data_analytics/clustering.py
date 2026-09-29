"""Unsupervised Customer Behavioral Clustering & Dimensionality Reduction.

Implements automated K-Means with Silhouette optimization, Gaussian Mixture Models (GMM)
with BIC/AIC selection, and PCA latent variance decomposition.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("data_analytics.clustering")


@dataclass
class ClusterProfile:
    cluster_id: int
    size: int
    size_pct: float
    feature_means: Dict[str, float]
    label_persona: str


@dataclass
class ClusteringResult:
    algorithm: str
    optimal_k: int
    silhouette_avg: float
    cluster_profiles: List[ClusterProfile]
    labeled_dataframe: pd.DataFrame
    pca_explained_variance_ratio: List[float]
    pca_feature_loadings: pd.DataFrame
    cluster_summary_table: pd.DataFrame


class CustomerClusteringEngine:
    """Discovers organic customer behavior segments through unsupervised clustering."""

    @classmethod
    def fit_optimal_kmeans(
        cls,
        df: pd.DataFrame,
        feature_cols: List[str],
        id_col: Optional[str] = None,
        min_k: int = 2,
        max_k: int = 8,
        random_state: int = 42,
    ) -> ClusteringResult:
        """Finds optimal k via Silhouette Score and segments customer behavioral profiles."""
        clean_df = df.dropna(subset=feature_cols).copy()
        X = clean_df[feature_cols].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        best_k = min_k
        best_score = -1.0
        scores: Dict[int, float] = {}

        for k in range(min_k, min(max_k + 1, len(clean_df))):
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels = km.fit_predict(X_scaled)
            score = float(silhouette_score(X_scaled, labels))
            scores[k] = score
            if score > best_score:
                best_score = score
                best_k = k

        # Fit best model
        final_km = KMeans(n_clusters=best_k, random_state=random_state, n_init=15)
        final_labels = final_km.fit_predict(X_scaled)
        clean_df["cluster"] = final_labels

        # PCA Latent space projection
        n_comp = min(3, len(feature_cols))
        pca = PCA(n_components=n_comp, random_state=random_state)
        pca_transformed = pca.fit_transform(X_scaled)

        for i in range(n_comp):
            clean_df[f"pca_{i+1}"] = np.round(pca_transformed[:, i], 3)

        loadings = pd.DataFrame(
            pca.components_.T,
            columns=[f"PC{i+1}" for i in range(n_comp)],
            index=feature_cols,
        ).round(4)

        # Profile clusters
        total_n = len(clean_df)
        profiles: List[ClusterProfile] = []
        summary_rows = []

        overall_means = {col: float(clean_df[col].mean()) for col in feature_cols}

        for c_id in range(best_k):
            sub = clean_df[clean_df["cluster"] == c_id]
            c_size = len(sub)
            c_pct = round((c_size / total_n) * 100.0, 1)

            means: Dict[str, float] = {}
            row_dict: Dict[str, Any] = {"Cluster": f"C_{c_id}", "Size": c_size, "Share (%)": f"{c_pct}%"}

            # Determine distinct character
            distinctions = []
            for col in feature_cols:
                m = float(sub[col].mean())
                means[col] = round(m, 2)
                row_dict[col] = round(m, 2)
                diff_pct = (m - overall_means[col]) / (overall_means[col] + 1e-8) * 100.0
                if diff_pct > 30.0:
                    distinctions.append(f"High {col}")
                elif diff_pct < -30.0:
                    distinctions.append(f"Low {col}")

            persona = ", ".join(distinctions[:2]) if distinctions else "Average/Balanced"
            row_dict["Persona"] = persona

            profiles.append(
                ClusterProfile(
                    cluster_id=c_id,
                    size=c_size,
                    size_pct=c_pct,
                    feature_means=means,
                    label_persona=persona,
                )
            )
            summary_rows.append(row_dict)

        summary_df = pd.DataFrame(summary_rows)

        return ClusteringResult(
            algorithm="KMeans",
            optimal_k=best_k,
            silhouette_avg=round(best_score, 4),
            cluster_profiles=profiles,
            labeled_dataframe=clean_df,
            pca_explained_variance_ratio=[round(float(v), 4) for v in pca.explained_variance_ratio_],
            pca_feature_loadings=loadings,
            cluster_summary_table=summary_df,
        )

    @classmethod
    def fit_gaussian_mixture(
        cls,
        df: pd.DataFrame,
        feature_cols: List[str],
        n_components: int = 3,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, float]:
        """Fits Gaussian Mixture Model and attaches probabilistic soft cluster assignments."""
        clean_df = df.dropna(subset=feature_cols).copy()
        X = clean_df[feature_cols].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        gmm = GaussianMixture(n_components=n_components, random_state=random_state)
        gmm.fit(X_scaled)

        probs = gmm.predict_proba(X_scaled)
        for c in range(n_components):
            clean_df[f"prob_cluster_{c}"] = np.round(probs[:, c], 4)

        clean_df["gmm_cluster"] = np.argmax(probs, axis=1)
        bic_score = float(gmm.bic(X_scaled))

        return clean_df, round(bic_score, 2)
