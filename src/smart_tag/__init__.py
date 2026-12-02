"""smart-tag: tag recommendation for planner items."""

__version__ = "0.1.0"

from smart_tag.recommenders import Recommender, available, create  # noqa: E402
from smart_tag.schema import Context, Item, ItemKind, TagSuggestion  # noqa: E402
from smart_tag.tagger import Tagger  # noqa: E402

__all__ = [
    "Context", "Item", "ItemKind", "Recommender", "TagSuggestion", "Tagger", "available",
    "create",
]
