"""All built-in recommenders. Importing this package registers them."""

from smart_tag.recommenders.base import (
    Recommender,
    available,
    create,
    register,
)
from smart_tag.recommenders.baselines import Popular, UserPopular
from smart_tag.recommenders.collaborative import ContextLift, UserKNN
from smart_tag.recommenders.content import TfidfKNN
from smart_tag.recommenders.ensemble import MMR, Hybrid
from smart_tag.recommenders.generative import EmbeddingKNN, LLMTagger
from smart_tag.recommenders.learned import MLP, LinearOvR
from smart_tag.recommenders.rules import KeywordRules

__all__ = [
    "MLP", "MMR", "ContextLift", "EmbeddingKNN", "Hybrid", "KeywordRules", "LLMTagger",
    "LinearOvR", "Popular", "Recommender", "TfidfKNN", "UserKNN", "UserPopular", "available",
    "create", "register",
]
