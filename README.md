# phd-topic-modeling

**Transformer-based topic modeling of how gamers talk about an AI that manages their empire – the computational core of my PhD on algorithmic management.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![BERTopic](https://img.shields.io/badge/BERTopic-k--means-informational)
![Sentence-Transformers](https://img.shields.io/badge/sentence--transformers-all--mpnet--base--v2-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **Finding in one sentence:** Players don't simply accept or reject the game's AI – opaque intent and unexpected behaviour trigger a trade-off between *steering a function themselves* and *managing the algorithm*.
> *(Becker & Wurm, ECIS 2025 – topic modeling + grounded-theory coding)*

<p align="center">
  <img src="figures/topic_sizes_k39.png" width="720" alt="Topic sizes of a k-means BERTopic model with 39 topics; labels are the top c-TF-IDF terms, e.g. 'babysitting_abysmal_drone_bots' or 'automation system_sector focuses'">
  <br><sub>One model from the sweep (k = 39): every post gets exactly one topic, labelled by its top c-TF-IDF terms. Topic 26 – <i>babysitting, abysmal, drone, bots</i> – echoes the paper's title.</sub>
</p>

## What this repo shows

| | |
|---|---|
| **Transformer embeddings** | `all-mpnet-base-v2` sentence embeddings as the semantic backbone |
| **Feature engineering** | text embeddings fused with temporal and VADER sentiment signals (775 features) |
| **Model choice with a reason** | BERTopic's default HDBSCAN replaced by k-means after a documented baseline |
| **Systematic evaluation** | sweep over k = 5…99, scored on c_v coherence, topic diversity and silhouette |
| **Multi-objective selection** | Pareto front instead of a single "best score" |
| **Engineering** | notebooks refactored into a tested package (`topic_pipeline/`), runnable end-to-end on synthetic data |

## Pipeline

```mermaid
flowchart LR
    A[Forum posts<br>1.19 M scraped] --> B[Filter + clean<br>3,114 posts]
    B --> C[mpnet embeddings<br>768 dim]
    B --> D[Time features]
    B --> E[VADER sentiment]
    C & D & E --> F[Weighted fusion<br>775 dim]
    F --> G[UMAP]
    G --> H[k-means sweep<br>k = 5…99]
    H --> I[c-TF-IDF<br>topic words]
    I --> J[Coherence · Diversity · Silhouette]
    J --> K[Pareto front<br>→ k = 51]
```

## Why k-means instead of HDBSCAN

BERTopic ships with HDBSCAN. I started there ([notebook 01](notebooks/01_baseline_bertopic_hdbscan.ipynb)) and switched ([notebook 02](notebooks/02_feature_fusion_kmeans.ipynb)):

| | BERTopic + HDBSCAN (baseline) | BERTopic + k-means + feature fusion |
|---|---|---|
| Sub-corpus | posts on the game's AI | posts on the game's automation |
| Configurations | 35 (PCA dims × min cluster size) | 48 (k = 5…99) |
| Typical result | 2–5 topics, many posts labelled "noise" | every post assigned to one topic |
| Best run | 18 topics · c_v 0.53 · diversity 0.97 · **silhouette −0.04** | k = 51 · c_v ≈ 0.38 · diversity ≈ 0.92 · **silhouette ≈ 0.46** |
| Problem / benefit | clusters barely separate; no traceable reason why a post is noise | complete, interpretable assignment – needed for the qualitative coding that followed |

The two runs use different sub-corpora, so the scores are not a head-to-head benchmark; the table documents *why* the method changed.

## Model selection on the Pareto front

Coherence and diversity pull in opposite directions (more topics → more distinct, but less coherent). Instead of picking a single maximum, the sweep keeps every model that no other model beats on both:

<p align="center">
  <img src="figures/pareto_front_kmeans_sweep.png" width="820" alt="Scatter of diversity vs. coherence for k-means models with k from 7 to 97; Pareto-optimal models 9, 11, 19, 21, 43, 45, 51 and 63 highlighted">
</p>

The published model (k = 51) sits on this front: fine-grained enough for qualitative coding, still coherent. Silhouette across the sweep: [figure](figures/silhouette_by_k.png).

## Quickstart

```bash
git clone https://github.com/T4gmaster/phd-topic-modeling.git
cd phd-topic-modeling
pip install -e ".[dev]"

pytest                                   # 6 tests, no model download needed
python scripts/run_sweep.py data/synthetic_sample.json \
       --k-min 3 --k-max 9 --umap-components 10 --min-df 2
```

The run downloads `all-mpnet-base-v2` from Hugging Face on first use and writes `results/sweep.csv` and `results/pareto_front.png`. On the synthetic sample (five planted themes) the Pareto front picks k = 5 and 7.

Use it on your own corpus: a JSON list of records with `text` and `date` (see [data/README.md](data/README.md)), then `python scripts/run_sweep.py your_posts.json`.

## Repository structure

```
topic_pipeline/        tested package: preprocess · features · reduce · model · evaluate · select · sweep
scripts/run_sweep.py   end-to-end CLI
notebooks/             01 HDBSCAN baseline · 02 feature fusion + k-means (original research runs, outputs kept)
figures/               plots from the research run
data/                  schema + synthetic sample (the real corpus is not published)
tests/                 unit tests + end-to-end sweep on synthetic data
```

## Scope and limits

- **Proxy, not workplace data.** The corpus comes from the forum of a strategy game in which an in-game AI manages parts of the player's empire. Treating this as a lens on algorithmic management is a research design choice, argued in the paper – not a claim that games equal workplaces.
- **When.** The analysis is from autumn 2024, published at ECIS 2025; this repository was assembled from the original notebooks in December 2026. Dates from the data file names and Colab session logs inside the notebooks: AI sub-corpus filtered on 27 Sep 2024, automation sub-corpus on 28 Sep 2024; HDBSCAN notebook run in late September 2024; k-means sweep run on 1 Oct 2024. The forum scrape itself predates these files; its exact date is not recorded in the notebooks.
- **Exploration notebooks.** The notebooks are the original research runs (Google Colab). The figures come from the final sweep; an earlier results table with different values was removed to avoid confusion. Topic labels in the figures are machine-generated terms, not interpretations.
- **No raw data.** Forum posts are user-generated content; the repo contains no posts, user names or quotes – only a schema and synthetic examples.
- **Refactoring note.** Notebook 02 applies UMAP twice (BERTopic re-reduces already-reduced embeddings). `topic_pipeline/` uses a single reduction step, so its numbers will not match the notebook exactly.

*Side note: the 3-D UMAP point cloud ([figure](figures/umap_3d_by_year.png)) was also exported as a 3-D-printable model.*

## Context: the dissertation

*Implications of Algorithmic Management Systems for Managerial Work* – PhD in Information Systems, LMU Munich (2026, summa cum laude). Four studies on how algorithms change the work of managers: a systematic literature review (133 articles, ICIS 2023), this forum study (ECIS 2025), a multiple-case study with 33 interviews, and a survey of platform workers (n = 249, PLS-SEM, HICSS 2025, minitrack best paper award). This repository contains the code of the forum study.

## Citation

```bibtex
@inproceedings{becker2025babysitting,
  title     = {Babysitting Algorithms? Exploring Managers' Sensemaking of Algorithmic Management through Strategic Gaming},
  author    = {Becker, Luc and Wurm, Bastian},
  booktitle = {Proceedings of the European Conference on Information Systems (ECIS)},
  year      = {2025}
}
```

More publications: [Google Scholar](https://scholar.google.com/citations?user=HsmwiyoAAAAJ)

## License

Code under the [MIT License](LICENSE).
