"""Supervised multi-label classifiers: one score per tag in the training vocabulary."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Sequence
from typing import Self

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize

from smart_tag.features import FeatureBuilder, tag_matrix
from smart_tag.recommenders.base import Recommender, register, top_k
from smart_tag.schema import Context, Item


def _frequent_items(items: Sequence[Item], min_count: int) -> tuple[list[Item], list[str]]:
    counts = Counter(t for it in items for t in it.tags)
    keep = {t for t, c in counts.items() if c >= min_count}
    kept = [it.model_copy(update={"tags": tuple(t for t in it.tags if t in keep)})
            for it in items]
    return kept, sorted(keep)


@register("linear")
class LinearOvR(Recommender):
    """One-vs-rest logistic regression on TF-IDF + context one-hots + user id.

    Each tag gets its own binary classifier; tags seen fewer than ``min_count``
    times are dropped (they cannot be learned reliably).
    """

    def __init__(self, C: float = 4.0, min_count: int = 3, use_user: bool = True,
                 user_interactions: bool = True):
        self.C = C
        self.min_count = min_count
        self.use_user = use_user
        self.user_interactions = user_interactions

    def fit(self, items: Sequence[Item]) -> Self:
        items, _ = _frequent_items(items, self.min_count)
        self._fb = FeatureBuilder(use_user=self.use_user)
        X = self._fb.fit_transform(items)
        self._vocab, Y = tag_matrix(items)
        Y = Y.toarray()
        # Per-tag user prior: log share of a user's items carrying the tag. Lets a linear
        # model express "this user says 'hw', not 'homework'", which a plain user one-hot
        # (one bias per user, shared by all tags) cannot.
        self._user_prior: dict[str, np.ndarray] = {}
        if self.user_interactions:
            users = np.array([it.user_id for it in items])
            for u in np.unique(users):
                m = users == u
                self._user_prior[u] = Y[m].mean(0)
        n_feat, n_tags = X.shape[1], Y.shape[1]
        # Collapse the per-tag classifiers into one weight matrix for fast inference.
        self._W = np.zeros((n_feat, n_tags))
        self._b = np.zeros(n_tags)
        self._w_prior = np.zeros(n_tags)
        prior = self._prior_feature(items) if self.user_interactions else None
        for j in range(n_tags):
            y = Y[:, j]
            if y.min() == y.max():  # constant column: fixed logit
                self._b[j] = 10.0 if y[0] else -10.0
                continue
            clf = LogisticRegression(C=self.C, max_iter=200, solver="liblinear")
            Xj = X if prior is None else sp.hstack([X, sp.csr_matrix(prior[:, [j]])]).tocsr()
            clf.fit(Xj, y)
            coef = clf.coef_.ravel()
            self._W[:, j] = coef[:n_feat]
            self._b[j] = clf.intercept_[0]
            if prior is not None:
                self._w_prior[j] = coef[n_feat]
        return self

    def _prior_feature(self, items: Sequence[Item]) -> np.ndarray:
        zero = np.zeros(len(self._vocab))
        return np.log1p(20 * np.vstack([self._user_prior.get(it.user_id, zero) for it in items]))

    def predict_proba(self, items: Sequence[Item], ctx: Context | None = None) -> np.ndarray:
        logits = self._fb.transform(items, ctx) @ self._W + self._b
        if self.user_interactions:
            logits = logits + self._prior_feature(items) * self._w_prior
        return 1 / (1 + np.exp(-logits))

    def recommend_batch(self, items, k=5, ctx=None):
        items = list(items)
        ctx = ctx or Context()
        P = self.predict_proba(items, ctx)
        return [top_k({t: float(P[i, j]) for j, t in enumerate(self._vocab)}, k, it, ctx,
                      self.name) for i, it in enumerate(items)]

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        p = self.predict_proba([item], ctx)[0]
        return {t: float(p[j]) for j, t in enumerate(self._vocab) if p[j] > 1e-3}


@register("mlp")
class MLP(Recommender):
    """A small neural net: TF-IDF -> SVD (dense 256-d) ++ context/user one-hot ->
    hidden layer -> sigmoid per tag (multi-label). Trained jointly across tags, so it
    shares structure between them, unlike one-vs-rest."""

    deterministic = True

    def __init__(self, hidden: int = 256, dim: int = 256, min_count: int = 3,
                 alpha: float = 1e-4, epochs: int = 60, seed: int = 0):
        self.hidden = hidden
        self.dim = dim
        self.min_count = min_count
        self.alpha = alpha
        self.epochs = epochs
        self.seed = seed

    def _dense(self, items: Sequence[Item], ctx: Context | None, fit: bool) -> np.ndarray:
        texts = [it.text for it in items]
        if fit:
            T = sp.hstack([self._fb.word.fit_transform(texts),
                           self._fb.char.fit_transform(texts)]).tocsr()
            Z = self._svd.fit_transform(T)
            C = self._fb.ctx.fit_transform(self._fb._ctx_dicts(items, None)).toarray()
        else:
            T = sp.hstack([self._fb.word.transform(texts),
                           self._fb.char.transform(texts)]).tocsr()
            Z = self._svd.transform(T)
            C = self._fb.ctx.transform(self._fb._ctx_dicts(items, ctx)).toarray()
        return np.hstack([normalize(Z) * 3, C])

    def fit(self, items: Sequence[Item]) -> Self:
        items, _ = _frequent_items(items, self.min_count)
        items = [it for it in items if it.tags]
        self._fb = FeatureBuilder(use_user=True)
        self._svd = TruncatedSVD(n_components=self.dim, random_state=self.seed)
        X = self._dense(items, None, fit=True)
        self._vocab, Y = tag_matrix(items)
        self._net = MLPClassifier(hidden_layer_sizes=(self.hidden,), alpha=self.alpha,
                                  max_iter=self.epochs, early_stopping=False,
                                  random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self._net.fit(X, Y.toarray())
        return self

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        p = self._net.predict_proba(self._dense([item], ctx, fit=False))[0]
        return {t: float(p[j]) for j, t in enumerate(self._vocab) if p[j] > 1e-3}
