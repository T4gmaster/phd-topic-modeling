"""Topic-model quality metrics: coherence, diversity, silhouette."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import silhouette_score


def topic_diversity(topic_words: Sequence[Sequence[str]], topk: int = 10) -> float:
    """Share of unique words among the top-k words of all topics (1.0 = no overlap).

    Same definition as OCTIS ``TopicDiversity``.
    """
    words = [w for topic in topic_words for w in list(topic)[:topk]]
    return len(set(words)) / len(words) if words else 0.0


def coherence_cv(topic_words: Sequence[Sequence[str]], tokenized_texts: Sequence[Sequence[str]],
                 topk: int = 10) -> float:
    """Mean c_v coherence (gensim). Words missing from the corpus dictionary are skipped."""
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel

    dictionary = Dictionary(tokenized_texts)
    vocab = set(dictionary.token2id)
    topics = [[w for w in list(t)[:topk] if w in vocab] for t in topic_words]
    topics = [t for t in topics if len(t) >= 2]
    if not topics:
        return float("nan")
    cm = CoherenceModel(topics=topics, texts=tokenized_texts, dictionary=dictionary,
                        coherence="c_v", processes=1)
    return float(cm.get_coherence())


def silhouette(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Cosine silhouette of the clustering (ignores HDBSCAN noise label -1)."""
    mask = labels != -1
    if len(set(labels[mask])) < 2:
        return float("nan")
    return float(silhouette_score(embeddings[mask], labels[mask], metric="cosine"))
