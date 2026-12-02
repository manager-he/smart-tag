"""The recommender interface and registry.

Every method implements :meth:`Recommender.fit` and :meth:`Recommender.score`.
``score`` returns *candidate -> score* for one item; ranking, filtering of
already-present / excluded tags and top-k truncation are done once in
:meth:`Recommender.recommend`, so every method behaves identically at the edges.

Adding a method::

    @register("my-method")
    class MyMethod(Recommender):
        def fit(self, items): ...; return self
        def score(self, item, ctx): return {"tag": 1.0}
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from typing import Any, ClassVar, Self

from smart_tag.schema import Context, Item, TagSuggestion

_REGISTRY: dict[str, type[Recommender]] = {}


def register(name: str) -> Callable[[type[Recommender]], type[Recommender]]:
    def deco(cls: type[Recommender]) -> type[Recommender]:
        if name in _REGISTRY:
            raise ValueError(f"recommender {name!r} already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def available() -> list[str]:
    _import_builtin()
    return sorted(_REGISTRY)


def create(name: str, **params: Any) -> Recommender:
    """Instantiate a registered recommender by name."""
    _import_builtin()
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown recommender {name!r}; available: {available()}") from None
    return cls(**params)


def _import_builtin() -> None:
    # Importing the package registers all built-in methods.
    import smart_tag.recommenders  # noqa: F401


class Recommender(ABC):
    name: ClassVar[str] = "base"

    #: Methods whose output depends on an external service / random state can
    #: set this to False so the benchmark warns about non-reproducibility.
    deterministic: ClassVar[bool] = True

    @abstractmethod
    def fit(self, items: Sequence[Item]) -> Self:
        """Learn from historical, already-tagged items."""

    @abstractmethod
    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        """Return candidate tags with scores (higher = better). Need not be sorted or
        truncated, and may include tags already on the item (they are filtered)."""

    def update(self, item: Item) -> None:  # noqa: B027 - optional hook
        """Online update with one newly tagged item (e.g. from user feedback).
        Default: no-op. Methods that can learn incrementally override it."""

    def recommend(self, item: Item, k: int = 5, ctx: Context | None = None) -> list[TagSuggestion]:
        ctx = ctx or Context()
        scores = self.score(item, ctx)
        return top_k(scores, k, item, ctx, source=self.name)

    def recommend_batch(
        self, items: Iterable[Item], k: int = 5, ctx: Context | None = None
    ) -> list[list[TagSuggestion]]:
        return [self.recommend(it, k, ctx) for it in items]

    def params(self) -> dict[str, Any]:
        """Hyper-parameters, for reports. Default: public scalar attributes."""
        return {
            k: v
            for k, v in vars(self).items()
            if not k.startswith("_") and isinstance(v, (int, float, str, bool, type(None)))
        }

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v!r}" for k, v in self.params().items())
        return f"{type(self).__name__}({p})"


def top_k(
    scores: dict[str, float], k: int, item: Item, ctx: Context, source: str = ""
) -> list[TagSuggestion]:
    blocked = set(item.tags) | set(ctx.exclude)
    ranked = sorted(
        ((t, s) for t, s in scores.items()
         if t not in blocked and s > 0 and (ctx.candidates is None or t in ctx.candidates)),
        key=lambda ts: (-ts[1], ts[0]),
    )
    return [TagSuggestion(tag=t, score=float(s), source=source) for t, s in ranked[:k]]


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    """Scale to [0, 1] by the max, so scores from different methods can be mixed."""
    if not scores:
        return {}
    m = max(scores.values())
    if m <= 0:
        return {}
    return {t: s / m for t, s in scores.items() if s > 0}
