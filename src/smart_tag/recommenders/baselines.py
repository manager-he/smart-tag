"""Non-content baselines: global and per-user popularity."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Self

from smart_tag.recommenders.base import Recommender, register
from smart_tag.schema import Context, Item


@register("popular")
class Popular(Recommender):
    """Most frequent tags overall. The floor every method must beat."""

    def __init__(self) -> None:
        self._counts: Counter[str] = Counter()

    def fit(self, items: Sequence[Item]) -> Self:
        self._counts = Counter(t for it in items for t in it.tags)
        return self

    def update(self, item: Item) -> None:
        self._counts.update(item.tags)

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        total = sum(self._counts.values()) or 1
        return {t: c / total for t, c in self._counts.most_common(200)}


@register("user-popular")
class UserPopular(Recommender):
    """User's own most frequent tags, per item kind, backed off to the user's overall
    frequency and then global popularity (additive smoothing)."""

    def __init__(self, kind_weight: float = 1.0, global_weight: float = 0.05):
        self.kind_weight = kind_weight
        self.global_weight = global_weight
        self._user: dict[str, Counter[str]] = defaultdict(Counter)
        self._user_kind: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self._global: Counter[str] = Counter()

    def fit(self, items: Sequence[Item]) -> Self:
        self._user.clear()
        self._user_kind.clear()
        self._global.clear()
        for it in items:
            self.update(it)
        return self

    def update(self, item: Item) -> None:
        self._user[item.user_id].update(item.tags)
        self._user_kind[(item.user_id, item.kind.value)].update(item.tags)
        self._global.update(item.tags)

    def user_profile(self, user_id: str) -> Counter[str]:
        return self._user.get(user_id, Counter())

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        out: dict[str, float] = {}

        def add(counter: Counter[str], w: float) -> None:
            n = sum(counter.values())
            if n:
                for t, c in counter.items():
                    out[t] = out.get(t, 0.0) + w * c / n

        add(self._user.get(item.user_id, Counter()), 1.0)
        add(self._user_kind.get((item.user_id, item.kind.value), Counter()), self.kind_weight)
        add(Counter(dict(self._global.most_common(100))), self.global_weight)
        return out
