"""Composition: weighted hybrid of several methods, and MMR diversity re-ranking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Self

from smart_tag.features import TagSimilarity
from smart_tag.recommenders.base import (
    Recommender,
    TagSuggestion,
    create,
    normalize_scores,
    register,
    top_k,
)
from smart_tag.schema import Context, Item

ComponentSpec = float | Mapping[str, Any]

DEFAULT_HYBRID: dict[str, ComponentSpec] = {
    "linear": 1.0,
    "tfidf-knn": 0.8,
    "context-lift": 0.4,
    "user-popular": 0.15,
}


def _build(name: str, spec: ComponentSpec) -> tuple[Recommender, float]:
    if isinstance(spec, (int, float)):
        return create(name), float(spec)
    spec = dict(spec)
    return create(spec.pop("method", name), **spec.pop("params", {})), float(spec["weight"])


@register("hybrid")
class Hybrid(Recommender):
    """Weighted sum of max-normalised component scores (``fusion="score"``) or
    reciprocal-rank fusion (``fusion="rrf"``).

    ``components`` maps a method name to a weight, or to
    ``{"weight": w, "params": {...}, "method": "<name>"}`` (``method`` lets one
    method appear twice under different keys).
    """

    def __init__(self, components: Mapping[str, ComponentSpec] | None = None,
                 fusion: str = "score", rrf_k: int = 10):
        if fusion not in ("score", "rrf"):
            raise ValueError("fusion must be 'score' or 'rrf'")
        self.components = dict(components or DEFAULT_HYBRID)
        self.fusion = fusion
        self.rrf_k = rrf_k
        self._parts = [(key, *_build(key, spec)) for key, spec in self.components.items()]

    def params(self) -> dict[str, Any]:
        return {"fusion": self.fusion,
                "components": {k: w for k, _, w in self._parts}}

    def fit(self, items: Sequence[Item]) -> Self:
        for _, rec, _ in self._parts:
            rec.fit(items)
        return self

    def update(self, item: Item) -> None:
        for _, rec, _ in self._parts:
            rec.update(item)

    def explain(self, item: Item, ctx: Context) -> dict[str, dict[str, float]]:
        """Per-component normalised scores — handy for debugging & the API."""
        return {key: normalize_scores(rec.score(item, ctx)) for key, rec, _ in self._parts}

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        out: dict[str, float] = {}
        for _, rec, w in self._parts:
            s = rec.score(item, ctx)
            if self.fusion == "score":
                for t, v in normalize_scores(s).items():
                    out[t] = out.get(t, 0.0) + w * v
            else:
                ranked = sorted(s, key=lambda t: -s[t])
                for r, t in enumerate(ranked[:50]):
                    out[t] = out.get(t, 0.0) + w / (self.rrf_k + r + 1)
        return out


@register("mmr")
class MMR(Recommender):
    """Maximal Marginal Relevance re-ranking around any base method.

    Picks tags greedily by ``lam * relevance - (1 - lam) * max_sim(selected)``, where
    tag similarity is the cosine of their co-occurrence profiles (second order: "hw"
    and "homework" rarely co-occur but co-occur with the same tags, so they are
    similar). This trades a little accuracy for variety and avoids near-synonyms.
    """

    def __init__(self, base: str = "hybrid", lam: float = 0.75, pool: int = 20,
                 base_params: Mapping[str, Any] | None = None):
        self.base = base
        self.lam = lam
        self.pool = pool
        self._base = create(base, **dict(base_params or {}))

    def fit(self, items: Sequence[Item]) -> Self:
        self._base.fit(items)
        self._tagsim = TagSimilarity().fit(items)
        return self

    def update(self, item: Item) -> None:
        self._base.update(item)

    def similarity(self, a: str, b: str) -> float:
        return self._tagsim(a, b)

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        return self._base.score(item, ctx)

    def recommend(self, item: Item, k: int = 5, ctx: Context | None = None) -> list[TagSuggestion]:
        ctx = ctx or Context()
        cands = top_k(normalize_scores(self.score(item, ctx)), self.pool, item, ctx)
        chosen: list[TagSuggestion] = []
        while cands and len(chosen) < k:
            def mmr(c: TagSuggestion) -> float:
                red = max((self.similarity(c.tag, s.tag) for s in chosen), default=0.0)
                return self.lam * c.score - (1 - self.lam) * red

            best = max(cands, key=mmr)
            cands.remove(best)
            chosen.append(TagSuggestion(tag=best.tag, score=best.score, source=self.name))
        return chosen
