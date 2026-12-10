"""Topic-modeling pipeline from the dissertation project on algorithmic management.

text -> sentence-transformer embeddings (+ time + sentiment) -> UMAP
     -> k-means sweep -> c-TF-IDF topic words -> coherence / diversity / silhouette
     -> Pareto-front model selection
"""
from .evaluate import coherence_cv, silhouette, topic_diversity
from .features import embed_texts, fuse, sentiment_features, temporal_features
from .model import fit_kmeans_topics
from .preprocess import clean_text, prepare_corpus
from .reduce import components_for_variance, umap_reduce
from .select import pareto_front
from .sweep import run_sweep

__all__ = [
    "clean_text", "prepare_corpus", "embed_texts", "temporal_features",
    "sentiment_features", "fuse", "components_for_variance", "umap_reduce",
    "fit_kmeans_topics", "topic_diversity", "coherence_cv", "silhouette",
    "pareto_front", "run_sweep",
]
