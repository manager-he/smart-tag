"""Collaborative filtering over the user x tag matrix, and a context-lift model."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Self

import numpy as np

from smart_tag.features import time_features
from smart_tag.recommenders.base import Recommender, register
from smart_tag.schema import Context, Item


@register("user-knn")
class UserKNN(Recommender):
    """"Users who tag like you also use ...": cosine similarity between users' tag
    distributions (per item kind), neighbours' tag frequencies weighted by similarity.

    Content-blind: it only knows *who* and *what kind*. Useful as a personalised prior
    inside a hybrid and for users with little history of their own.
    """

    def __init__(self, k: int = 10, include_self: float = 1.0):
        self.k = k
        self.include_self = include_self

    def fit(self, items: Sequence[Item]) -> Self:
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        kind_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        for it in items:
            counts[it.user_id].update(it.tags)
            kind_counts[(it.user_id, it.kind.value)].update(it.tags)
        self._users = sorted(counts)
        self._uidx = {u: i for i, u in enumerate(self._users)}
        self._tags = sorted({t for c in counts.values() for t in c})
        self._tidx = {t: i for i, t in enumerate(self._tags)}
        M = np.zeros((len(self._users), len(self._tags)), dtype=np.float32)
        for u, c in counts.items():
            for t, n in c.items():
                M[self._uidx[u], self._tidx[t]] = n
        P = M / np.maximum(M.sum(1, keepdims=True), 1)
        Pn = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
        self._sim = Pn @ Pn.T
        self._kind: dict[tuple[str, str], np.ndarray] = {}
        for (u, kind), c in kind_counts.items():
            v = np.zeros(len(self._tags), dtype=np.float32)
            for t, n in c.items():
                v[self._tidx[t]] = n
            self._kind[(u, kind)] = v / max(v.sum(), 1)
        self._P = P
        return self

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        if not self._tags:
            return {}
        kind = item.kind.value
        ui = self._uidx.get(item.user_id)
        if ui is None:  # unknown user: average kind distribution of everyone
            vecs = [v for (u, k), v in self._kind.items() if k == kind]
            s = np.mean(vecs, axis=0) if vecs else self._P.mean(0)
        else:
            sims = self._sim[ui].copy()
            sims[ui] = 0
            nbrs = np.argsort(-sims)[: self.k]
            s = np.zeros(len(self._tags), dtype=np.float32)
            for j in nbrs:
                v = self._kind.get((self._users[j], kind))
                if v is not None:
                    s += sims[j] * v
            s = s / max(sims[nbrs].sum(), 1e-9)
            own = self._kind.get((item.user_id, kind))
            if own is not None:
                s = s + self.include_self * own
        return {self._tags[i]: float(s[i]) for i in np.flatnonzero(s > 0)}


@register("context-lift")
class ContextLift(Recommender):
    """Learns which tags co-occur with *time/context* features (urgency, daypart,
    weekend, kind, duration) — e.g. a user's "asap" for tasks due < 48h. Scores are
    the lift P(tag | feature=value) / P(tag), per user when they have enough
    data, else global. Text-blind by design: a complement to content methods.
    """

    def __init__(self, min_support: int = 5, min_lift: float = 1.5, user_weight: float = 1.0):
        self.min_support = min_support
        self.min_lift = min_lift
        self.user_weight = user_weight

    def fit(self, items: Sequence[Item]) -> Self:
        self._g_tag: Counter[str] = Counter()
        self._g_feat: Counter[str] = Counter()
        self._g_joint: Counter[tuple[str, str]] = Counter()
        self._u_tag: dict[str, Counter[str]] = defaultdict(Counter)
        self._u_feat: dict[str, Counter[str]] = defaultdict(Counter)
        self._u_joint: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        self._g_n = 0
        self._u_n: Counter[str] = Counter()
        for it in items:
            self.update(it)
        return self

    def update(self, item: Item) -> None:
        now = item.created_at or item.start
        if now is None:
            return
        feats = [f"{k}={v}" for k, v in time_features(item, now).items()]
        u = item.user_id
        self._g_n += 1
        self._u_n[u] += 1
        self._g_tag.update(item.tags)
        self._u_tag[u].update(item.tags)
        self._g_feat.update(feats)
        self._u_feat[u].update(feats)
        for f in feats:
            for t in item.tags:
                self._g_joint[(f, t)] += 1
                self._u_joint[u][(f, t)] += 1

    def _lift(self, feats, n, tag_c, feat_c, joint_c) -> dict[str, float]:
        out: dict[str, float] = {}
        for f in feats:
            nf = feat_c.get(f, 0)
            if nf < self.min_support:
                continue
            for t, nt in tag_c.items():
                j = joint_c.get((f, t), 0)
                if j < 2:
                    continue
                lift = (j / nf) / (nt / n)
                if lift >= self.min_lift:
                    # weight by P(tag | feat) so frequent, strongly-associated tags win
                    out[t] = max(out.get(t, 0.0), (j / nf) * np.log(lift))
        return out

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        feats = [f"{k}={v}" for k, v in time_features(item, ctx.resolve_now(item)).items()]
        g = self._lift(feats, max(self._g_n, 1), self._g_tag, self._g_feat, self._g_joint)
        u = item.user_id
        if self._u_n.get(u, 0) >= 20:
            us = self._lift(feats, self._u_n[u], self._u_tag[u], self._u_feat[u],
                            self._u_joint[u])
            for t, s in us.items():
                g[t] = g.get(t, 0.0) * 0.3 + self.user_weight * s
        return g
