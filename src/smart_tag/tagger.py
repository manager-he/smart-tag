"""In-process facade for host apps: load a model, suggest tags, learn from feedback.

    from smart_tag import Tagger

    tagger = Tagger.load("models/linear.joblib")
    suggestions = tagger.suggest(item, k=5, now=datetime.now())
    ...  # user edits tags and saves the item
    tagger.feedback(saved_item, suggested=[s.tag for s in suggestions])
    tagger.save("models/linear.joblib")   # persist what it learned
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from smart_tag.model_io import load_model, save_model
from smart_tag.recommenders import create
from smart_tag.recommenders.base import Recommender
from smart_tag.schema import Context, Item, TagSuggestion, normalize_tag


@dataclass
class FeedbackResult:
    accepted: list[str]
    rejected: list[str]
    added: list[str]  # final tags that were not suggested


@dataclass
class FeedbackStats:
    """Online quality from real usage (counterparts of the offline metrics)."""

    events: int = 0
    shown: int = 0
    accepted: int = 0
    final_tags: int = 0
    any_accepted: int = 0
    # plain dicts (not defaultdict(lambda)) so the stats can be pickled with the model
    accepted_by_user: dict[str, Counter[str]] = field(default_factory=dict)
    rejected_by_user: dict[str, Counter[str]] = field(default_factory=dict)

    @property
    def acceptance_rate(self) -> float:  # ~ precision
        return self.accepted / max(self.shown, 1)

    @property
    def coverage_of_final(self) -> float:  # ~ recall
        return self.accepted / max(self.final_tags, 1)

    @property
    def any_accepted_rate(self) -> float:  # ~ hit rate
        return self.any_accepted / max(self.events, 1)


class Tagger:
    """Thread-safe wrapper around a fitted :class:`Recommender`.

    Adds what an app needs on top of a bare model: online learning from saved items,
    and muting tags a user keeps dismissing (``mute_after`` rejections, never accepted).
    """

    def __init__(self, recommender: Recommender, mute_after: int = 3,
                 meta: dict[str, Any] | None = None):
        self.recommender = recommender
        self.mute_after = mute_after
        self.meta = meta or {}
        self.stats = FeedbackStats()
        self._lock = threading.RLock()

    # ---- construction / persistence
    @classmethod
    def train(cls, items: Sequence[Item], method: str = "linear", **params: Any) -> Tagger:
        return cls(create(method, **params).fit(items))

    @classmethod
    def load(cls, path: str | Path, mute_after: int = 3) -> Tagger:
        rec, meta = load_model(path)
        t = cls(rec, mute_after=mute_after, meta=meta)
        if isinstance(meta.get("meta", {}).get("feedback"), FeedbackStats):
            t.stats = meta["meta"]["feedback"]
        return t

    def save(self, path: str | Path, **meta: Any) -> Path:
        with self._lock:
            return save_model(self.recommender, path, feedback=self.stats, **meta)

    # ---- inference
    def muted(self, user_id: str) -> set[str]:
        acc = self.stats.accepted_by_user.get(user_id, Counter())
        return {t for t, n in self.stats.rejected_by_user.get(user_id, Counter()).items()
                if n >= self.mute_after and not acc.get(t)}

    def suggest(self, item: Item, k: int = 5, now: datetime | None = None,
                exclude: Iterable[str] = ()) -> list[TagSuggestion]:
        ctx = Context(now=now, exclude=frozenset(
            {normalize_tag(t) for t in exclude} | self.muted(item.user_id)))
        with self._lock:
            return self.recommender.recommend(item, k, ctx)

    def suggest_many(self, items: Iterable[Item], k: int = 5,
                     now: datetime | None = None) -> list[list[TagSuggestion]]:
        return [self.suggest(it, k, now) for it in items]

    # ---- learning
    def feedback(self, item: Item, suggested: Iterable[str] = (),
                 learn: bool = True) -> FeedbackResult:
        """Call when the user saves an item. ``item.tags`` = the final tags."""
        shown = {normalize_tag(t) for t in suggested}
        final = set(item.tags)
        acc, rej = shown & final, shown - final
        with self._lock:
            s = self.stats
            s.accepted_by_user.setdefault(item.user_id, Counter()).update(acc)
            s.rejected_by_user.setdefault(item.user_id, Counter()).update(rej)
            s.events += 1
            s.shown += len(shown)
            s.accepted += len(acc)
            s.final_tags += len(final)
            s.any_accepted += bool(acc)
            if learn and final:
                self.recommender.update(item)
        return FeedbackResult(sorted(acc), sorted(rej), sorted(final - shown))
