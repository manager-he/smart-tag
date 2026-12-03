"""Hand-written keyword + time rules. Needs no training data, so it is the cold-start
fallback for brand-new users / installs, and a sanity baseline for learned methods."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import timedelta
from typing import Self

from smart_tag.recommenders.base import Recommender, register
from smart_tag.schema import Context, Item, ItemKind

DEFAULT_LEXICON: dict[str, list[str]] = {
    r"\b(hw|homework|assignment|problem set|pset|q\d)\b": ["homework", "school"],
    r"\b(lecture|recitation|class)\b": ["class", "school"],
    r"\b(midterm|final|exam|quiz)\b": ["exam", "school"],
    r"\b(office hours|oh)\b": ["school"],
    r"\b\d{2}-\d{3}\b": ["school"],
    r"\b(paper|reading group|survey)\b": ["research", "reading"],
    r"\b(standup|1:1|1on1|retro|all hands|design review|planning)\b": ["work", "meeting"],
    r"\b(meeting|sync|mtg)\b": ["meeting"],
    r"\b(bug|deploy|refactor|pr|api|tests?|staging|endpoint|latency)\b": ["work", "coding"],
    r"\b(doc|rfc|report|slides|draft|postmortem)\b": ["writing"],
    r"\b(on-call|oncall|alerts?|incident)\b": ["work", "oncall"],
    r"\b(interview|phone screen|candidate)\b": ["interview", "work"],
    r"\b(mom|dad|grandma|sister|brother|family)\b": ["family"],
    r"\b(school|soccer|piano|permission slip|lunch)\b": ["kids", "family"],
    r"\b(gym|run|ran|yoga|swim|cycling|hiit|leg day|upper body|workout)\b": ["fitness", "health"],
    r"\b(\d+k|marathon|race)\b": ["running", "fitness"],
    r"\b(breakfast|lunch|dinner|meal|ramen|pizza|sushi|tacos)\b": ["food"],
    r"\b(dentist|doctor|dermatologist|gp|therapist|checkup|appointment)\b":
        ["health", "appointment"],
    r"\b(take|refill|pharmacy|pills|vitamin|prescription)\b": ["medication", "health"],
    r"\b(slept|mood|journal|feeling)\b": ["journal"],
    r"\b(pay|bill|rent|autopay|credit card)\b": ["finance", "bills"],
    r"(\$\d|\bspent\b|\bpaid\b)": ["finance", "expense"],
    r"\b(buy|grocery|groceries|costco|target|milk|eggs|store)\b": ["shopping", "errands"],
    r"\b(laundry|vacuum|clean|trash|plants|chores?)\b": ["chores", "home"],
    r"\b(taxes|fafsa|w-2|license|passport|renew)\b": ["admin", "finance"],
    r"\b(coffee|drinks|board games|party|hang ?out)\b": ["social", "friends"],
    r"\b(birthday|gift)\b": ["birthday", "social"],
    r"\b(flight|hotel|trip|pack|travel)\b": ["travel"],
    r"\b(book|read|pages)\b": ["reading"],
    r"\b(watch|watched|movie|episode|ep \d)\b": ["entertainment"],
}


@register("rules")
class KeywordRules(Recommender):
    """Regex lexicon -> tags, plus 'ddl-soon' / 'weekend' time rules."""

    def __init__(self, lexicon: dict[str, list[str]] | None = None, urgent_hours: float = 48):
        self.urgent_hours = urgent_hours
        self._rules = [(re.compile(p, re.I), tags)
                       for p, tags in (lexicon or DEFAULT_LEXICON).items()]

    def fit(self, items: Sequence[Item]) -> Self:
        return self

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        out: dict[str, float] = {}
        text = item.text
        for rx, tags in self._rules:
            if rx.search(text):
                for rank, t in enumerate(tags):
                    out[t] = out.get(t, 0.0) + 1.0 / (1 + rank)
        now = ctx.resolve_now(item)
        if item.start is not None:
            if item.kind in (ItemKind.TASK, ItemKind.REMINDER) and \
                    timedelta(0) <= item.start - now < timedelta(hours=self.urgent_hours):
                out["ddl-soon"] = out.get("ddl-soon", 0.0) + 0.8
            if item.kind == ItemKind.EVENT and item.start.weekday() >= 5:
                out["weekend"] = out.get("weekend", 0.0) + 0.5
        return out
