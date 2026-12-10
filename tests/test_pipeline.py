import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from topic_pipeline import (clean_text, fuse, pareto_front, prepare_corpus, run_sweep,
                            temporal_features, topic_diversity)

DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic_sample.json"


def test_clean_text_removes_noise_and_stopwords():
    assert clean_text("The Sector-AI is BAD!!! 2024") == "sector ai bad"


def test_prepare_corpus_drops_duplicates():
    df = pd.DataFrame({"text": ["AI is bad.", "ai is bad", "planets"]})
    assert len(prepare_corpus(df)) == 2


def test_topic_diversity():
    assert topic_diversity([["a", "b"], ["c", "d"]]) == 1.0
    assert topic_diversity([["a", "b"], ["a", "b"]]) == 0.5


def test_pareto_front_keeps_only_non_dominated():
    df = pd.DataFrame({"k": [5, 7, 9, 11],
                       "coherence": [0.50, 0.40, 0.45, 0.30],
                       "diversity": [0.70, 0.90, 0.80, 0.60]})
    assert pareto_front(df)["k"].tolist() == [5, 7, 9]


def test_fuse_applies_weights():
    out = fuse({"text": np.ones((2, 3)), "time": np.ones((2, 1))}, {"time": 0.5})
    assert out.shape == (2, 4) and out[0, -1] == 0.5


def test_sweep_runs_end_to_end_on_synthetic_sample():
    """Full sweep on the synthetic corpus with stand-in embeddings (no model download)."""
    df = prepare_corpus(pd.DataFrame(json.loads(DATA.read_text())))
    themes = df["_synthetic_theme"].astype("category").cat.codes.to_numpy()
    rng = np.random.default_rng(0)
    emb = np.eye(themes.max() + 1)[themes] * 5 + rng.normal(0, 0.3, (len(df), themes.max() + 1))
    emb = np.hstack([emb, temporal_features(df["date"])])

    res = run_sweep(df["clean_text"].tolist(), emb, ks=[3, 5, 7], min_df=2)
    assert list(res["k"]) == [3, 5, 7]
    assert res["coherence"].between(0, 1).all()
    assert res["diversity"].between(0, 1).all()
    # five planted themes -> k=5 should separate best
    assert res.loc[res["silhouette"].idxmax(), "k"] == 5
