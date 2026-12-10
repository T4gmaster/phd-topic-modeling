"""End-to-end run: corpus -> fused features -> UMAP -> k-means sweep -> Pareto front.

    python scripts/run_sweep.py data/synthetic_sample.json --k-min 3 --k-max 9
    python scripts/run_sweep.py path/to/your_posts.json            # default k = 5..99, step 2

Input: JSON records with at least ``text`` and ``date`` (see data/README.md).
Output: results/sweep.csv and results/pareto_front.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from topic_pipeline import (embed_texts, fuse, pareto_front, prepare_corpus, run_sweep,
                            sentiment_features, temporal_features, umap_reduce)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("corpus", type=Path)
    p.add_argument("--k-min", type=int, default=5)
    p.add_argument("--k-max", type=int, default=99)
    p.add_argument("--k-step", type=int, default=2)
    p.add_argument("--embedding-model", default="all-mpnet-base-v2")
    p.add_argument("--umap-components", type=int, default=100)
    p.add_argument("--min-df", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    df = prepare_corpus(pd.read_json(args.corpus))
    print(f"{len(df)} posts after cleaning and de-duplication")

    features = fuse({
        "text": embed_texts(df["clean_text"], args.embedding_model),
        "time": temporal_features(df["date"]),
        "sentiment": sentiment_features(df["text"]),
    })
    reduced = umap_reduce(features, n_components=args.umap_components)

    ks = range(args.k_min, args.k_max + 1, args.k_step)
    results = run_sweep(df["clean_text"].tolist(), reduced, ks, min_df=args.min_df)
    front = pareto_front(results)

    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(results["diversity"], results["coherence"], c="lightgray", s=60)
    ax.scatter(front["diversity"], front["coherence"], c="steelblue", edgecolors="black", s=160)
    for _, r in results.iterrows():
        ax.annotate(str(r["k"]), (r["diversity"], r["coherence"]), ha="center", va="center", fontsize=7)
    ax.set_xlabel("Topic diversity")
    ax.set_ylabel("Coherence (c_v)")
    fig.tight_layout()
    fig.savefig(args.out / "pareto_front.png", dpi=150)

    print("\nPareto-optimal models:")
    print(front[["k", "coherence", "diversity", "silhouette"]].to_string(index=False))


if __name__ == "__main__":
    main()
