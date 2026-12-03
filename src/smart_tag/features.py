"""Feature extraction shared by the learned methods."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from smart_tag.schema import Context, Item

_COURSE_RE = re.compile(r"\b\d{2}-?\d{3}\b")  # e.g. 10-601, 15213


def clean_text(text: str) -> str:
    text = text.lower()
    text = _COURSE_RE.sub(" coursenum ", text)
    return text


def urgency_bucket(item: Item, now: datetime) -> str:
    if item.start is None:
        return "none"
    h = (item.start - now).total_seconds() / 3600
    if h < 0:
        return "past"
    for limit, name in ((6, "lt6h"), (24, "lt24h"), (48, "lt48h"), (24 * 7, "lt7d")):
        if h < limit:
            return name
    return "later"


def daypart(dt: datetime | None) -> str:
    if dt is None:
        return "none"
    h = dt.hour
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 17:
        return "afternoon"
    if 17 <= h < 22:
        return "evening"
    return "night"


def time_features(item: Item, now: datetime) -> dict[str, str]:
    """Categorical, vocabulary-agnostic context features of an item."""
    start = item.start
    dur = "none"
    if start is not None and item.end is not None:
        mins = (item.end - start).total_seconds() / 60
        dur = "short" if mins <= 45 else "medium" if mins <= 180 else "long"
    return {
        "kind": item.kind.value,
        "urgency": urgency_bucket(item, now),
        "daypart": daypart(start),
        "weekend": "none" if start is None else ("yes" if start.weekday() >= 5 else "no"),
        "duration": dur,
        "has_location": "yes" if item.location else "no",
    }


class FeatureBuilder:
    """Text TF-IDF (word + char n-grams) + one-hot context (+ optional user id)."""

    def __init__(self, use_user: bool = True, max_features: int = 50_000):
        self.use_user = use_user
        self.word = TfidfVectorizer(
            preprocessor=clean_text, ngram_range=(1, 2), min_df=1, sublinear_tf=True,
            max_features=max_features,
        )
        self.char = TfidfVectorizer(
            preprocessor=clean_text, analyzer="char_wb", ngram_range=(2, 4), min_df=2,
            sublinear_tf=True, max_features=max_features,
        )
        self.ctx = DictVectorizer()

    def _ctx_dicts(self, items: Sequence[Item], ctx: Context | None) -> list[dict[str, float]]:
        out = []
        for it in items:
            now = (ctx or Context()).resolve_now(it)
            d = {f"{k}={v}": 1.0 for k, v in time_features(it, now).items()}
            if self.use_user:
                d[f"user={it.user_id}"] = 1.0
            out.append(d)
        return out

    def fit_transform(self, items: Sequence[Item]) -> sp.csr_matrix:
        texts = [it.text for it in items]
        return sp.hstack([
            self.word.fit_transform(texts),
            0.5 * self.char.fit_transform(texts),
            self.ctx.fit_transform(self._ctx_dicts(items, None)),
        ]).tocsr()

    def transform(self, items: Sequence[Item], ctx: Context | None = None) -> sp.csr_matrix:
        texts = [it.text for it in items]
        return sp.hstack([
            self.word.transform(texts),
            0.5 * self.char.transform(texts),
            self.ctx.transform(self._ctx_dicts(items, ctx)),
        ]).tocsr()


def tag_matrix(items: Sequence[Item]) -> tuple[list[str], sp.csr_matrix]:
    """Binary item x tag matrix and the tag vocabulary (sorted)."""
    vocab = sorted({t for it in items for t in it.tags})
    idx = {t: i for i, t in enumerate(vocab)}
    rows, cols = [], []
    for r, it in enumerate(items):
        for t in it.tags:
            rows.append(r)
            cols.append(idx[t])
    data = np.ones(len(rows), dtype=np.float32)
    return vocab, sp.csr_matrix((data, (rows, cols)), shape=(len(items), len(vocab)))


class TagSimilarity:
    """Second-order tag similarity: cosine between tags' co-occurrence profiles.

    "hw" and "homework" rarely appear together but both appear with "school", so
    they come out similar — which is what we want when penalising redundancy.
    """

    def fit(self, items: Sequence[Item]) -> TagSimilarity:
        vocab, Y = tag_matrix(items)
        C = (Y.T @ Y).toarray().astype(np.float64)
        np.fill_diagonal(C, 0)
        C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
        self._sim = C @ C.T
        self._idx = {t: i for i, t in enumerate(vocab)}
        return self

    def __call__(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        i, j = self._idx.get(a), self._idx.get(b)
        if i is None or j is None:
            return 0.0
        return float(self._sim[i, j])
