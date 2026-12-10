"""BERTopic with k-means instead of HDBSCAN.

Why k-means: HDBSCAN labels part of the corpus as noise (topic -1) and it is
hard to explain *why* a given post is noise. For a qualitative follow-up
(grounded-theory coding) every post needs a topic, so k-means forces each post
into exactly one cluster; the number of clusters is chosen by a sweep.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class TopicResult:
    k: int
    labels: np.ndarray
    topic_words: list[list[str]]
    model: object


def fit_kmeans_topics(docs: Sequence[str], embeddings: np.ndarray, k: int,
                      seed: int = 42, top_n_words: int = 10,
                      min_df: int = 5) -> TopicResult:
    """Cluster pre-reduced embeddings with k-means and describe clusters via c-TF-IDF.

    ``embeddings`` are used as they are (no second reduction step inside BERTopic).
    """
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from bertopic.vectorizers import ClassTfidfTransformer

    vectorizer = TfidfVectorizer(min_df=min_df, max_df=0.95, ngram_range=(1, 3),
                                 max_features=15_000, sublinear_tf=True)
    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=KMeans(n_clusters=k, random_state=seed, n_init=50, max_iter=300),
        vectorizer_model=vectorizer,
        ctfidf_model=ClassTfidfTransformer(),
        top_n_words=top_n_words,
        calculate_probabilities=False,
    )
    labels, _ = model.fit_transform(list(docs), embeddings=embeddings)
    labels = np.asarray(labels)
    words = [[w for w, _ in model.get_topic(t)[:top_n_words]] for t in sorted(set(labels))]
    return TopicResult(k=k, labels=labels, topic_words=words, model=model)
