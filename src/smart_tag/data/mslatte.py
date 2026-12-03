"""Loader for MS-LaTTE (Microsoft Locations and Times of Task Execution).

10,101 real, anonymised to-do tasks; https://github.com/microsoft/MS-LaTTE
(CDLA-Permissive-2.0; cite Jauhar et al., arXiv:2111.06902).

Each task has a title, the title of the list it came from, location judgements from 3-4
annotators and time judgements from 5. We turn these into tags in four *families*:

* ``list``     — the list title mapped to a category ("homework" -> school,
                 "camping packing list" -> camping + packing). Generic lists
                 ("default list", "to do", "today", weekday names) give no tag.
* ``location`` — at-home / at-work / out, if a majority of annotators who knew the task
                 agree on exactly one of them.
* ``place``    — fine-grained public place (grocery, bank, pharmacy, ...), majority vote.
* ``time``     — weekday / weekend and morning / afternoon / evening / night, if at least
                 ``time_threshold`` of annotators chose it and it is the only one in its
                 group that did (most tasks are "weekday" for someone, which says nothing).

Caveats: there are no user ids or timestamps, so personalisation and temporal splits
don't apply (use the ``random`` split), and list / location / time labels describe the
task in general, not one person's tagging habits.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from smart_tag.schema import Item, ItemKind

FAMILIES = ("list", "location", "place", "time")

GENERIC_LISTS = re.compile(
    r"^(default list|to ?do( list| today|s?)?|my to do list|things to do|tasks|today|tonight|"
    r"tomorrow|now|this week|misc|other|i need|short term|long term|backlog|life|we|morning|"
    r"schedule|questions|summer|(mon|tues|wednes|thurs|fri|satur|sun)day)$")

# (pattern, tags) — every matching rule contributes, so a title can yield several tags.
LIST_RULES: list[tuple[str, tuple[str, ...]]] = [
    (r"\bpack(ing)?\b|bring|checklist|essentials|hospital bag|sleepover", ("packing",)),
    (r"camping|backpacking|\brv\b|canoe|fishing|kayak|\bski(s|ing)?\b", ("camping",)),
    (r"trip|travel|vacation|honeymoon|europe|cancun|cabo|\bny\b|\bdc\b|mountains", ("travel",)),
    (r"grocer|food shopping|pantry|\\bmarket\\b|tesco|stop and shop|menu|recipes|breakfast",
     ("groceries",)),
    (r"shopping|to buy|\bbuy\b|walmart|target|ikea|costco|gifts|orders|packages|thrifty|"
     r"melaleuca|to sell|things to sell", ("shopping",)),
    (r"home depot|bunnings|menards|baumarkt|hardware|improvement|renovation|repairs|"
     r"house projects|home projects|new house|outdoor projects|garage|moving|apartment|"
     r"real estate", ("home-improvement",)),
    (r"chore|clean|housework|house work|household|organize", ("chores",)),
    (r"^(home|house|at home|around the house|living room|bedroom|family room|dining room|"
     r"foyer|chest|home (to do|list|stuff|grocery|gym)|house (to do|stuff|list|to do list))$",
     ("home",)),
    (r"school|homework|^hw$|home work|assignment|\buni\b|universit|college|physics|chemistry|"
     r"biology|science|math|geometry|social studies|psychology|history|economics|apush|"
     r"^tests$|homeschool|data structures|education|dorm", ("school",)),
    (r"(?<!home )(?<!school )(?<!house )\bwork\b|career|business|marketing|meetings|"
     r"internship|teaching|website|design|blog|software|advertising", ("work",)),
    (r"family|kids|baby|pediatrician", ("family",)),
    (r"health|workout|exercise|gym|skin|makeup", ("health",)),
    (r"learn|skills|read|books?$|certs|certification|programming", ("learning",)),
    (r"watch|dvds|film|anime|boardgames|photography", ("entertainment",)),
    (r"admin|money|address|name change|passwords|requirements|appointments", ("admin",)),
    (r"^(car|truck|motorcycle|boat)$", ("vehicle",)),
    (r"errands", ("errands",)),
    (r"urgent", ("urgent",)),
    (r"christmas", ("holiday",)),
]
_LIST_RULES = [(re.compile(p), tags) for p, tags in LIST_RULES]

LOCATION_TAGS = {"home": "at-home", "work": "at-work", "public": "out"}
DAYPARTS = ("morning", "afternoon", "evening", "night")


def _split(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def list_tags(title: str) -> list[str]:
    t = title.strip().lower()
    if not t or GENERIC_LISTS.match(t):
        return []
    out: list[str] = []
    for rx, tags in _LIST_RULES:
        if rx.search(t):
            out += [x for x in tags if x not in out]
    return out


def location_tags(
    judgements: Iterable[dict], threshold: float = 0.5
) -> tuple[list[str], list[str]]:
    known = [j for j in judgements if str(j.get("Known", "")).lower() == "yes"]
    if not known:
        return [], []
    loc, place = Counter(), Counter()
    for j in known:
        loc.update(set(_split(j.get("Locations"))))
        place.update(set(_split(j.get("PublicLocations"))))
    n = len(known)
    locs = [LOCATION_TAGS[k] for k, c in loc.most_common() if c / n >= threshold
            and k in LOCATION_TAGS]
    locs = locs if len(locs) == 1 else []  # only a clear single winner is informative
    places = [k.replace("+", "-") for k, c in place.most_common() if c / n >= threshold]
    return locs, places


def time_tags(judgements: Iterable[dict], threshold: float = 0.6) -> list[str]:
    known = [j for j in judgements if str(j.get("Known", "")).lower() == "yes"]
    if not known:
        return []
    days, parts = Counter(), Counter()
    for j in known:
        labels = _split(j.get("Times"))
        days.update({"weekday" if lab.startswith("WD") else "weekend" for lab in labels})
        parts.update({lab.split("-", 1)[1] for lab in labels if "-" in lab})
    n = len(known)
    # Most tasks are "weekday" and "afternoon/evening" for someone; only a single clear
    # winner says something about the task, so ties and multi-winners give no tag.
    day = [d for d in ("weekday", "weekend") if days[d] / n >= threshold]
    part = [p for p in DAYPARTS if parts[p] / n >= threshold]
    return (day if len(day) == 1 else []) + (part if len(part) == 1 else [])


def load_mslatte(path: str | Path, families: Iterable[str] = FAMILIES,
                 time_threshold: float = 0.6, keep_untagged: bool = False) -> list[Item]:
    """Read ``MS-LaTTE.json`` into :class:`Item` objects tagged with the chosen families."""
    families = set(families)
    if unknown := families - set(FAMILIES):
        raise ValueError(f"unknown families {unknown}; choose from {FAMILIES}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    items: list[Item] = []
    for d in raw:
        tags: list[str] = []
        if "list" in families:
            tags += list_tags(d.get("ListTitle", ""))
        if families & {"location", "place"}:
            locs, places = location_tags(d.get("LocJudgements", []))
            tags += locs if "location" in families else []
            tags += places if "place" in families else []
        if "time" in families:
            tags += time_tags(d.get("TimeJudgements", []), time_threshold)
        if not tags and not keep_untagged:
            continue
        items.append(Item(id=str(d.get("ID", len(items))), user_id="mslatte",
                          kind=ItemKind.TASK, title=d["TaskTitle"], tags=tags))
    return items
