"""Run the k-means sweep and collect metrics per model."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .evaluate import coherence_cv, silhouette, topic_diversity
from .model import fit_kmeans_topics


def run_sweep(docs: Sequence[str], embeddings: np.ndarray, ks: Iterable[int],
              seed: int = 42, min_df: int = 5) -> pd.DataFrame:
    """Fit one model per k and score it. Returns one row per k."""
    tokenized = [d.split() for d in docs]
    rows = []
    for k in ks:
        res = fit_kmeans_topics(docs, embeddings, k=k, seed=seed, min_df=min_df)
        rows.append({
            "k": k,
            "coherence": coherence_cv(res.topic_words, tokenized),
            "diversity": topic_diversity(res.topic_words),
            "silhouette": silhouette(embeddings, res.labels),
            "top_words": res.topic_words,
        })
    return pd.DataFrame(rows)
