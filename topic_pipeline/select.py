"""Model selection on the Pareto front of coherence and diversity."""
from __future__ import annotations

import pandas as pd


def pareto_front(df: pd.DataFrame, objectives: tuple[str, ...] = ("coherence", "diversity")) -> pd.DataFrame:
    """Return the rows that no other row beats on all objectives (higher is better).

    A model is *dominated* if another model is at least as good on every
    objective and strictly better on at least one. The non-dominated models form
    the shortlist; the final pick among them is a judgement call
    (interpretability of topics for the qualitative coding).
    """
    values = df[list(objectives)].to_numpy()
    keep = []
    for i, row in enumerate(values):
        dominated = ((values >= row).all(axis=1) & (values > row).any(axis=1)).any()
        keep.append(not dominated)
    return df[keep]
