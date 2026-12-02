"""Core data types shared by every recommender, the benchmark and the Tagger facade.

An :class:`Item` is anything a user creates in the planner app (task, event,
record, reminder).  A recommender maps an item (+ optional request context) to a
ranked list of :class:`TagSuggestion`.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ItemKind(StrEnum):
    TASK = "task"
    EVENT = "event"
    RECORD = "record"
    REMINDER = "reminder"


_TAG_RE = re.compile(r"[^a-z0-9\-]+")


def normalize_tag(tag: str) -> str:
    """Canonical tag form: lowercase, words joined by '-', no '#'.

    ``"#DDL Soon"`` -> ``"ddl-soon"``.
    """
    t = tag.strip().lower().lstrip("#").replace("_", "-")
    t = re.sub(r"\s+", "-", t)
    t = _TAG_RE.sub("", t)
    return re.sub(r"-{2,}", "-", t).strip("-")


class Item(BaseModel):
    """A planner item. Only ``title`` is required; everything else is optional signal."""

    model_config = ConfigDict(frozen=True)

    id: str = ""
    user_id: str = "anonymous"
    kind: ItemKind = ItemKind.TASK
    title: str
    notes: str = ""
    location: str = ""
    created_at: datetime | None = None
    # task: due time · event: start time · reminder: fire time · record: occurred time
    start: datetime | None = None
    end: datetime | None = None
    tags: tuple[str, ...] = ()

    @field_validator("tags", mode="before")
    @classmethod
    def _norm_tags(cls, v):
        out: list[str] = []
        for t in v or ():
            n = normalize_tag(t)
            if n and n not in out:
                out.append(n)
        return tuple(out)

    @property
    def text(self) -> str:
        """All free text, used by content-based methods."""
        return " ".join(p for p in (self.title, self.notes, self.location) if p)


class TagSuggestion(BaseModel):
    tag: str
    score: float = Field(description="Method-specific score; higher is better. Comparable "
                         "within one response only.")
    source: str = Field(default="", description="Which component produced the tag.")


class Context(BaseModel):
    """Per-request context that is not part of the item itself."""

    now: datetime | None = Field(default=None, description="Request time; defaults to "
                                 "item.created_at, then wall clock.")
    exclude: frozenset[str] = Field(default=frozenset(), description="Tags never to return "
                                    "(e.g. ones the user rejected).")
    candidates: frozenset[str] | None = Field(default=None, description="If set, restrict "
                                              "output to this vocabulary.")

    def resolve_now(self, item: Item) -> datetime:
        return self.now or item.created_at or datetime.now()
