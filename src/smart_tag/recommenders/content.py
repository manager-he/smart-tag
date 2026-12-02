"""Content-based filtering: find similar past items, vote their tags."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from smart_tag.features import clean_text
from smart_tag.recommenders.base import Recommender, register
from smart_tag.schema import Context, Item


@register("tfidf-knn")
class TfidfKNN(Recommender):
    """k-nearest-neighbour over TF-IDF (word 1-2 grams + char 2-4 grams).

    Neighbours from the same user get ``self_weight`` x the vote, which is what makes
    it pick up personal vocabulary ("hw" vs "homework").  Same item kind gets a
    smaller boost. Votes are weighted by ``similarity ** power``.
    """

    def __init__(self, k: int = 30, self_weight: float = 3.0, kind_weight: float = 1.3,
                 power: float = 2.0):
        self.k = k
        self.self_weight = self_weight
        self.kind_weight = kind_weight
        self.power = power
        self._items: list[Item] = []

    def _vec(self, texts: list[str]) -> sp.csr_matrix:
        return sp.hstack([self._word.transform(texts), self._char.transform(texts)]).tocsr()

    def fit(self, items: Sequence[Item]) -> Self:
        self._items = [it for it in items if it.tags]
        texts = [it.text for it in self._items]
        self._word = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                     sublinear_tf=True).fit(texts)
        self._char = TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb",
                                     ngram_range=(2, 4), sublinear_tf=True, min_df=2).fit(texts)
        self._X = self._normalize(self._vec(texts))
        self._users = np.array([it.user_id for it in self._items])
        self._kinds = np.array([it.kind.value for it in self._items])
        return self

    @staticmethod
    def _normalize(X: sp.csr_matrix) -> sp.csr_matrix:
        norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
        norms[norms == 0] = 1
        return sp.diags(1 / norms) @ X

    def update(self, item: Item) -> None:
        if not item.tags or not self._items:
            return
        self._items.append(item)
        self._X = sp.vstack([self._X, self._normalize(self._vec([item.text]))]).tocsr()
        self._users = np.append(self._users, item.user_id)
        self._kinds = np.append(self._kinds, item.kind.value)

    def neighbours(self, item: Item) -> list[tuple[Item, float]]:
        q = self._normalize(self._vec([item.text]))
        sims = (self._X @ q.T).toarray().ravel()
        w = sims ** self.power
        w = w * np.where(self._users == item.user_id, self.self_weight, 1.0)
        w = w * np.where(self._kinds == item.kind.value, self.kind_weight, 1.0)
        if item.id:  # never let an item vote for itself
            for i in np.flatnonzero(w):
                if self._items[i].id == item.id:
                    w[i] = 0
        k = min(self.k, len(w))
        if k == 0:
            return []
        top = np.argpartition(-w, k - 1)[:k]
        return [(self._items[i], float(w[i])) for i in top if w[i] > 0]

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        out: dict[str, float] = {}
        for nb, w in self.neighbours(item):
            for t in nb.tags:
                out[t] = out.get(t, 0.0) + w
        return out
