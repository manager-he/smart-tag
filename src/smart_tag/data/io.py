"""Read/write items as JSON Lines (one :class:`~smart_tag.schema.Item` per line).

To use real app data, export it to this format. Minimal line::

    {"user_id": "joy", "kind": "task", "title": "Finish 10-601 HW2",
     "created_at": "2026-12-02T10:00:00", "start": "2026-12-02T19:00:00",
     "tags": ["homework", "school"]}
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from smart_tag.schema import Item


def load_items(path: str | Path) -> list[Item]:
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(Item.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return items


def save_items(items: Iterable[Item], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(it.model_dump_json(exclude_defaults=True) + "\n")
            n += 1
    return n
