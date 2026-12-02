from datetime import datetime

from smart_tag.schema import Context, Item, normalize_tag


def test_normalize_tag():
    assert normalize_tag("#DDL Soon") == "ddl-soon"
    assert normalize_tag("  Work_Life ") == "work-life"
    assert normalize_tag("10-601") == "10-601"
    assert normalize_tag("!!!") == ""


def test_item_tags_normalized_and_deduped():
    it = Item(title="x", tags=["School", "school", "#HW", ""])
    assert it.tags == ("school", "hw")


def test_context_now_fallbacks():
    t = datetime(2026, 1, 1)
    assert Context().resolve_now(Item(title="x", created_at=t)) == t
    assert Context(now=datetime(2027, 1, 1)).resolve_now(Item(title="x", created_at=t)).year == 2027
