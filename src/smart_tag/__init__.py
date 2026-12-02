"""smart-tag: tag recommendation for planner items."""

from smart_tag.recommenders import Recommender, available, create
from smart_tag.schema import Context, Item, ItemKind, TagSuggestion

__all__ = ["Context", "Item", "ItemKind", "Recommender", "TagSuggestion", "available", "create"]
__version__ = "0.1.0"
