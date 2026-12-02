"""Methods backed by pretrained models: sentence embeddings and an LLM (Claude).

Both are optional extras (``uv sync --extra embed`` / ``--extra llm``); importing this
module never requires them, only instantiating the classes does.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Self

import numpy as np
from pydantic import BaseModel, Field

from smart_tag.recommenders.base import Recommender, register
from smart_tag.recommenders.content import TfidfKNN
from smart_tag.schema import Context, Item, normalize_tag


@register("embed-knn")
class EmbeddingKNN(Recommender):
    """kNN like ``tfidf-knn`` but over sentence-transformer embeddings, so it matches
    paraphrases ("jog" ~ "run") that share no tokens. Optionally adds zero-shot
    similarity between the item and the tag names themselves (``label_weight``),
    which lets it suggest tags it has seen only a few times."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", k: int = 30,
                 self_weight: float = 3.0, power: float = 3.0, label_weight: float = 0.0):
        self.model = model
        self.k = k
        self.self_weight = self_weight
        self.power = power
        self.label_weight = label_weight

    def _encoder(self):
        if getattr(self, "_enc", None) is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError("embed-knn needs: uv sync --extra embed") from e
            self._enc = SentenceTransformer(self.model)
        return self._enc

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._encoder().encode(texts, batch_size=128, normalize_embeddings=True,
                                      show_progress_bar=False)

    def fit(self, items: Sequence[Item]) -> Self:
        self._items = [it for it in items if it.tags]
        self._E = self._embed([it.text for it in self._items])
        self._users = np.array([it.user_id for it in self._items])
        self._vocab = sorted({t for it in self._items for t in it.tags})
        self._L = self._embed([t.replace("-", " ") for t in self._vocab]) \
            if self.label_weight else None
        return self

    def __getstate__(self):  # don't pickle the torch model
        d = dict(self.__dict__)
        d.pop("_enc", None)
        return d

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        q = self._embed([item.text])[0]
        sims = np.clip(self._E @ q, 0, None)
        w = sims ** self.power * np.where(self._users == item.user_id, self.self_weight, 1.0)
        top = np.argsort(-w)[: self.k]
        out: dict[str, float] = {}
        for i in top:
            for t in self._items[i].tags:
                out[t] = out.get(t, 0.0) + float(w[i])
        if self._L is not None and out:
            m = max(out.values())
            for t, s in zip(self._vocab, self._L @ q, strict=True):
                if s > 0.3:
                    out[t] = out.get(t, 0.0) + self.label_weight * m * float(s)
        return out


class _LLMTags(BaseModel):
    tags: list[str] = Field(description="Tags, most relevant first.")


SYSTEM_PROMPT = """\
You suggest tags for items in a personal planner app (tasks, events, records, reminders).

Good suggestions are:
- relevant to the item, in the user's own style: prefer tags from the user's existing
  vocabulary, spelled exactly as they spell them; only invent a new tag when none fits.
- varied: cover different facets (topic, area of life, people, urgency) rather than
  near-synonyms of one another.
- lowercase, words joined by '-'.

Time-sensitive tags (such as a user's tag for deadlines that are close) apply only
when the item's due/start time is close to the current time given.

Return between 1 and {k} tags, most relevant first."""


@register("llm")
class LLMTagger(Recommender):
    """Generative tagging with Claude, grounded by retrieval:

    * the user's own tag vocabulary (most frequent first), and
    * the most similar past items with their tags (via ``tfidf-knn``) as few-shot
      examples.

    Requires ``uv sync --extra llm`` and Anthropic credentials. Every call is a paid
    API request — benchmark it on a sample (``--sample``).
    """

    deterministic = False

    def __init__(self, model: str = "claude-opus-5-5", n_examples: int = 12,
                 vocab_size: int = 60, effort: str = "low", max_k: int = 8):
        self.model = model
        self.n_examples = n_examples
        self.vocab_size = vocab_size
        self.effort = effort
        self.max_k = max_k
        self._client = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_client"] = None
        return d

    def client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ImportError("llm needs: uv sync --extra llm") from e
            self._client = anthropic.Anthropic()
        return self._client

    def fit(self, items: Sequence[Item]) -> Self:
        self._retriever = TfidfKNN(k=self.n_examples).fit(items)
        self._vocab: dict[str, Counter[str]] = defaultdict(Counter)
        self._global = Counter()
        for it in items:
            self._vocab[it.user_id].update(it.tags)
            self._global.update(it.tags)
        return self

    def update(self, item: Item) -> None:
        self._retriever.update(item)
        self._vocab[item.user_id].update(item.tags)
        self._global.update(item.tags)

    @staticmethod
    def _describe(item: Item) -> str:
        parts = [f"kind: {item.kind.value}", f"title: {item.title}"]
        if item.notes:
            parts.append(f"notes: {item.notes}")
        if item.location:
            parts.append(f"location: {item.location}")
        if item.start:
            parts.append(f"time: {item.start:%a %Y-%m-%d %H:%M}")
        if item.end:
            parts.append(f"end: {item.end:%a %Y-%m-%d %H:%M}")
        return "; ".join(parts)

    def build_prompt(self, item: Item, ctx: Context) -> str:
        vocab = self._vocab.get(item.user_id) or self._global
        vocab_s = ", ".join(t for t, _ in vocab.most_common(self.vocab_size)) or "(none yet)"
        examples = self._retriever.neighbours(item)
        examples.sort(key=lambda x: -x[1])
        ex_s = "\n".join(f"- {self._describe(nb)} -> {', '.join(nb.tags)}"
                         for nb, _ in examples[: self.n_examples]) or "(none)"
        return (
            f"The user's existing tags (most used first): {vocab_s}\n\n"
            f"Similar past items and how they were tagged:\n{ex_s}\n\n"
            f"Current time: {ctx.resolve_now(item):%a %Y-%m-%d %H:%M}\n"
            f"New item: {self._describe(item)}"
            + (f"\nAlready tagged: {', '.join(item.tags)}" if item.tags else "")
        )

    def score(self, item: Item, ctx: Context) -> dict[str, float]:
        resp = self.client().messages.parse(
            model=self.model,
            max_tokens=2048,
            system=[{"type": "text", "text": SYSTEM_PROMPT.format(k=self.max_k),
                     "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": self.build_prompt(item, ctx)}],
            output_format=_LLMTags,
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return {}
        tags = [normalize_tag(t) for t in resp.parsed_output.tags]
        tags = list(dict.fromkeys(t for t in tags if t))
        # Rank-based score: the model gives an order, not calibrated probabilities.
        return {t: 1.0 / (1 + r) for r, t in enumerate(tags[: self.max_k])}
