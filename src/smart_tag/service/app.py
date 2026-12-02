"""HTTP API (FastAPI).

Endpoints
---------
GET  /health                  liveness + loaded models
GET  /v1/models               models and their parameters
POST /v1/recommend            tags for one item
POST /v1/recommend/batch      tags for many items
POST /v1/feedback             what the user did with suggestions -> online learning
GET  /v1/stats                online acceptance metrics (from feedback)

Several models can be served at once (``model`` field picks one, default = first),
which makes A/B comparison of methods in the app straightforward.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from smart_tag import __version__
from smart_tag.recommenders.base import Recommender
from smart_tag.recommenders.ensemble import Hybrid
from smart_tag.schema import Context, Item, TagSuggestion, normalize_tag


class RecommendRequest(BaseModel):
    item: Item
    k: int = Field(default=5, ge=1, le=50)
    model: str | None = Field(default=None, description="Model name; default = first loaded.")
    now: datetime | None = Field(default=None, description="Client's current time (for "
                                 "urgency tags). Default: item.created_at, then server time.")
    exclude: list[str] = Field(default_factory=list)
    explain: bool = Field(default=False, description="Include per-component scores "
                          "(hybrid models only).")


class RecommendResponse(BaseModel):
    tags: list[TagSuggestion]
    model: str
    latency_ms: float
    explanation: dict[str, dict[str, float]] | None = None


class BatchRequest(BaseModel):
    items: list[Item] = Field(max_length=1000)
    k: int = Field(default=5, ge=1, le=50)
    model: str | None = None
    now: datetime | None = None


class BatchResponse(BaseModel):
    results: list[list[TagSuggestion]]
    model: str
    latency_ms: float


class FeedbackRequest(BaseModel):
    item: Item = Field(description="The item as saved, with its final tags.")
    suggested: list[str] = Field(default_factory=list, description="Tags that were shown.")
    model: str | None = None
    learn: bool = Field(default=True, description="Update the model with the final tags.")


class FeedbackResponse(BaseModel):
    accepted: list[str]
    rejected: list[str]
    added: list[str] = Field(description="Final tags that were not suggested.")
    learned: bool


class FeedbackStore:
    """In-memory feedback tallies. Tags a user dismissed ``mute_after`` times and
    never accepted are muted for that user."""

    def __init__(self, mute_after: int = 3):
        self.mute_after = mute_after
        self.accepted: dict[str, Counter[str]] = defaultdict(Counter)
        self.rejected: dict[str, Counter[str]] = defaultdict(Counter)
        self.per_model: dict[str, Counter[str]] = defaultdict(Counter)

    def record(self, model: str, user: str, suggested: set[str], final: set[str]):
        acc, rej = suggested & final, suggested - final
        self.accepted[user].update(acc)
        self.rejected[user].update(rej)
        c = self.per_model[model]
        c["events"] += 1
        c["shown"] += len(suggested)
        c["accepted"] += len(acc)
        c["final_tags"] += len(final)
        c["any_accepted"] += bool(acc)
        return acc, rej

    def muted(self, user: str) -> set[str]:
        return {t for t, n in self.rejected.get(user, Counter()).items()
                if n >= self.mute_after and not self.accepted[user].get(t)}

    def stats(self) -> dict[str, dict[str, float]]:
        out = {}
        for m, c in self.per_model.items():
            out[m] = {
                "events": c["events"],
                "acceptance_rate": c["accepted"] / max(c["shown"], 1),  # ~ precision
                "coverage_of_final": c["accepted"] / max(c["final_tags"], 1),  # ~ recall
                "any_accepted_rate": c["any_accepted"] / max(c["events"], 1),  # ~ hit rate
            }
        return out


def create_app(models: Mapping[str, Recommender], meta: Mapping[str, dict] | None = None,
               mute_after: int = 3) -> FastAPI:
    if not models:
        raise ValueError("at least one model is required")
    models = dict(models)
    meta = dict(meta or {})
    default = next(iter(models))
    lock = threading.RLock()  # updates mutate models
    feedback = FeedbackStore(mute_after=mute_after)

    app = FastAPI(title="smart-tag", version=__version__,
                  description="Tag recommendations for planner items.")

    def pick(name: str | None) -> tuple[str, Recommender]:
        name = name or default
        if name not in models:
            raise HTTPException(404, f"unknown model {name!r}; loaded: {list(models)}")
        return name, models[name]

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "models": list(models),
                "default": default}

    @app.get("/v1/models")
    def list_models():
        return [{"name": n, "method": r.name, "params": r.params(), "default": n == default,
                 **{k: v for k, v in meta.get(n, {}).items() if k in ("saved_at", "meta")}}
                for n, r in models.items()]

    @app.post("/v1/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest):
        name, rec = pick(req.model)
        exclude = {normalize_tag(t) for t in req.exclude} | feedback.muted(req.item.user_id)
        ctx = Context(now=req.now, exclude=frozenset(exclude))
        t0 = time.perf_counter()
        with lock:
            tags = rec.recommend(req.item, req.k, ctx)
            expl = rec.explain(req.item, ctx) if req.explain and isinstance(rec, Hybrid) else None
        return RecommendResponse(tags=tags, model=name, explanation=expl,
                                 latency_ms=(time.perf_counter() - t0) * 1000)

    @app.post("/v1/recommend/batch", response_model=BatchResponse)
    def recommend_batch(req: BatchRequest):
        name, rec = pick(req.model)
        t0 = time.perf_counter()
        with lock:
            results = [rec.recommend(it, req.k, Context(
                now=req.now, exclude=frozenset(feedback.muted(it.user_id))))
                for it in req.items]
        return BatchResponse(results=results, model=name,
                             latency_ms=(time.perf_counter() - t0) * 1000)

    @app.post("/v1/feedback", response_model=FeedbackResponse)
    def post_feedback(req: FeedbackRequest):
        name, rec = pick(req.model)
        suggested = {normalize_tag(t) for t in req.suggested}
        final = set(req.item.tags)
        acc, rej = feedback.record(name, req.item.user_id, suggested, final)
        learned = False
        if req.learn and final:
            with lock:
                for r in models.values():  # every model learns from the same ground truth
                    r.update(req.item)
            learned = True
        return FeedbackResponse(accepted=sorted(acc), rejected=sorted(rej),
                                added=sorted(final - suggested), learned=learned)

    @app.get("/v1/stats")
    def stats():
        return feedback.stats()

    return app
