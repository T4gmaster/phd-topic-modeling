"""Feature fusion: transformer text embeddings + temporal + sentiment signals.

The idea from the dissertation: posts about the same topic are not only
semantically similar, they also cluster in *time* (game patches change what
players talk about) and in *tone*. Each block is standardised and weighted,
then the blocks are stacked into one matrix.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Weights used in the final notebook run (text dominates).
DEFAULT_WEIGHTS = {"text": 1.0, "time": 0.8, "sentiment": 0.3}


def embed_texts(texts: Sequence[str], model_name: str = "all-mpnet-base-v2") -> np.ndarray:
    """Encode texts with a sentence-transformer (768-dim for all-mpnet-base-v2)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(list(texts), show_progress_bar=True)


def temporal_features(dates: pd.Series) -> np.ndarray:
    """Year, month and weekday of each post, standardised."""
    d = pd.to_datetime(dates)
    raw = np.column_stack([d.dt.year, d.dt.month, d.dt.day_of_week]).astype(float)
    return StandardScaler().fit_transform(raw)


def sentiment_features(texts: Sequence[str]) -> np.ndarray:
    """VADER compound/pos/neg/neu scores, standardised."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(t) for t in texts]
    raw = np.array([[s["compound"], s["pos"], s["neg"], s["neu"]] for s in scores])
    return StandardScaler().fit_transform(raw)


def fuse(blocks: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
    """Weight each feature block and stack them column-wise."""
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    return np.hstack([weights.get(name, 1.0) * block for name, block in blocks.items()])
