"""Dimensionality reduction before clustering."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def components_for_variance(X: np.ndarray, threshold: float = 0.9) -> int:
    """Number of PCA components needed to explain ``threshold`` of the variance.

    Used as a diagnostic: in the dissertation corpus 24 of 775 components
    explained 90 % of the variance of the fused feature matrix.
    """
    pca = PCA(n_components=min(X.shape)).fit(X)
    return int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), threshold) + 1)


def umap_reduce(X: np.ndarray, n_components: int = 100, min_dist: float = 0.5,
                seed: int = 42) -> np.ndarray:
    """UMAP projection; fixed seed for reproducibility."""
    import umap

    n_components = min(n_components, X.shape[1], X.shape[0] - 2)
    return umap.UMAP(n_components=n_components, min_dist=min_dist,
                     random_state=seed).fit_transform(X)
