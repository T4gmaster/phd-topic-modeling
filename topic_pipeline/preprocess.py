"""Text cleaning and de-duplication for forum posts."""
from __future__ import annotations

import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_NON_ALPHA = re.compile(r"[^a-z\s]")


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Lowercase, keep letters only, optionally drop English stop words.

    Mirrors the notebook step: ``lower -> strip non-letters -> tokenize -> filter``.
    """
    text = _NON_ALPHA.sub(" ", str(text).lower())
    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def prepare_corpus(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Add a ``clean_text`` column and drop posts that are duplicates after cleaning."""
    out = df.copy()
    out["clean_text"] = out[text_col].map(clean_text)
    out = out[out["clean_text"].str.len() > 0]
    out = out.drop_duplicates(subset="clean_text").reset_index(drop=True)
    return out
