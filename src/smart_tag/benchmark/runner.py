"""Benchmark harness: split data, fit each method, score held-out items, report."""

from __future__ import annotations

import json
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from smart_tag.benchmark import metrics as M
from smart_tag.features import TagSimilarity
from smart_tag.recommenders import create
from smart_tag.recommenders.base import Recommender
from smart_tag.schema import Context, Item

KS = (1, 3, 5)


# --------------------------------------------------------------------------- splits

def split_temporal(items: Sequence[Item], test_frac: float = 0.2) -> tuple[list, list]:
    """Per user, the latest ``test_frac`` of items (by creation time) are test.
    Mirrors production: learn from the past, recommend for new items."""
    by_user: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_user[it.user_id].append(it)
    train, test = [], []
    for its in by_user.values():
        its.sort(key=lambda it: it.created_at or 0)
        cut = int(round(len(its) * (1 - test_frac)))
        train += its[:cut]
        test += its[cut:]
    return train, test


def split_random(items: Sequence[Item], test_frac: float = 0.2, seed: int = 0):
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    cut = int(len(items) * test_frac)
    test_idx = set(idx[:cut])
    return ([it for i, it in enumerate(items) if i not in test_idx],
            [it for i, it in enumerate(items) if i in test_idx])


def split_cold_user(items: Sequence[Item], test_frac: float = 0.2, seed: int = 0):
    """Whole users held out: how well does a method serve someone brand new?"""
    users = sorted({it.user_id for it in items})
    rng = random.Random(seed)
    test_users = set(rng.sample(users, max(1, int(len(users) * test_frac))))
    return ([it for it in items if it.user_id not in test_users],
            [it for it in items if it.user_id in test_users])


SPLITS = {"temporal": split_temporal, "random": split_random, "cold-user": split_cold_user}


# --------------------------------------------------------------------------- specs

@dataclass
class MethodSpec:
    label: str
    method: str
    params: dict[str, Any] = field(default_factory=dict)

    def build(self) -> Recommender:
        return create(self.method, **self.params)

    @classmethod
    def parse(cls, obj: str | dict) -> MethodSpec:
        if isinstance(obj, str):
            return cls(label=obj, method=obj)
        return cls(label=obj.get("label", obj["method"]), method=obj["method"],
                   params=obj.get("params", {}))


DEFAULT_SUITE: list[dict] = [
    {"method": "popular"},
    {"method": "user-popular"},
    {"method": "rules"},
    {"method": "user-knn"},
    {"method": "context-lift"},
    {"method": "tfidf-knn"},
    {"method": "tfidf-knn", "label": "tfidf-knn (no personalisation)",
     "params": {"self_weight": 1.0}},
    {"method": "linear"},
    {"method": "linear", "label": "linear (no user features)",
     "params": {"use_user": False, "user_interactions": False}},
    {"method": "mlp"},
    {"method": "hybrid"},
    {"method": "hybrid", "label": "hybrid (rrf)", "params": {"fusion": "rrf"}},
    {"method": "mmr", "label": "hybrid + mmr", "params": {"base": "hybrid", "lam": 0.75}},
]


# --------------------------------------------------------------------------- run

@dataclass
class MethodResult:
    label: str
    method: str
    params: dict[str, Any]
    split: str
    n_train: int
    n_test: int
    fit_s: float
    latency_ms_p50: float
    latency_ms_p95: float
    metrics: dict[str, float]
    ci95: dict[str, tuple[float, float]]
    by_kind: dict[str, float]
    error: str | None = None


def _bootstrap(values: np.ndarray, n: int = 500, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(rec: Recommender, test: Sequence[Item], tag_sim: TagSimilarity,
             train_vocab: set[str], kmax: int = max(KS)) -> dict[str, Any]:
    per: dict[str, list[float]] = defaultdict(list)
    lat: list[float] = []
    kinds: dict[str, list[float]] = defaultdict(list)
    recommended: set[str] = set()
    divs: list[float] = []
    for it in test:
        gold = set(it.tags)
        if not gold:  # nothing to score against
            continue
        query = it.model_copy(update={"tags": ()})
        t0 = time.perf_counter()
        ranked = [s.tag for s in rec.recommend(query, kmax, Context(now=it.created_at))]
        lat.append((time.perf_counter() - t0) * 1000)
        recommended.update(ranked)
        for k in KS:
            per[f"p@{k}"].append(M.precision_at_k(ranked, gold, k))
            per[f"r@{k}"].append(M.recall_at_k(ranked, gold, k))
            per[f"f1@{k}"].append(M.f1_at_k(ranked, gold, k))
            per[f"ndcg@{k}"].append(M.ndcg_at_k(ranked, gold, k))
        per["hit@3"].append(M.hit_at_k(ranked, gold, 3))
        per["mrr"].append(M.mrr(ranked, gold))
        # share of gold tags the method could ever produce (upper bound on recall)
        per["oov"].append(len(gold - train_vocab) / len(gold))
        kinds[it.kind.value].append(per["ndcg@5"][-1])
        d = M.intra_list_diversity(ranked[:5], tag_sim)
        if d is not None:
            divs.append(d)
    test_vocab = {t for it in test for t in it.tags}
    out = {k: float(np.mean(v)) for k, v in per.items()}
    out["diversity@5"] = float(np.mean(divs)) if divs else 0.0
    out["coverage"] = len(recommended & test_vocab) / max(len(test_vocab), 1)
    return {
        "metrics": out,
        "ci95": {k: _bootstrap(np.array(per[k])) for k in ("ndcg@5", "f1@3")},
        "by_kind": {k: float(np.mean(v)) for k, v in sorted(kinds.items())},
        "lat": lat,
    }


def run(items: Sequence[Item], specs: Sequence[MethodSpec], splits: Sequence[str] = ("temporal",),
        sample: int | None = None, seed: int = 0, log=print) -> list[MethodResult]:
    results: list[MethodResult] = []
    for split in splits:
        train, test = SPLITS[split](items)
        if not train or not test:
            raise ValueError(f"split {split!r} left train={len(train)} test={len(test)}; "
                             "cold-user needs several users, temporal needs created_at")
        if sample and len(test) > sample:
            test = random.Random(seed).sample(test, sample)
        tag_sim = TagSimilarity().fit(train)
        vocab = {t for it in train for t in it.tags}
        log(f"[{split}] train={len(train)} test={len(test)}")
        for spec in specs:
            try:
                rec = spec.build()
                t0 = time.perf_counter()
                rec.fit(train)
                fit_s = time.perf_counter() - t0
                ev = evaluate(rec, test, tag_sim, vocab)
            except ImportError as e:  # optional extra not installed
                log(f"  {spec.label:<34} skipped: {e}")
                continue
            lat = sorted(ev["lat"])
            r = MethodResult(
                label=spec.label, method=spec.method, params=spec.params, split=split,
                n_train=len(train), n_test=len(test), fit_s=fit_s,
                latency_ms_p50=statistics.median(lat),
                latency_ms_p95=lat[int(0.95 * (len(lat) - 1))],
                metrics=ev["metrics"], ci95=ev["ci95"], by_kind=ev["by_kind"],
            )
            results.append(r)
            m = r.metrics
            log(f"  {spec.label:<34} ndcg@5={m['ndcg@5']:.3f} f1@3={m['f1@3']:.3f} "
                f"hit@3={m['hit@3']:.3f} div={m['diversity@5']:.2f} "
                f"fit={fit_s:.1f}s p50={r.latency_ms_p50:.2f}ms")
    return results


# --------------------------------------------------------------------------- report

def to_markdown(results: Sequence[MethodResult], title: str = "Benchmark") -> str:
    lines = [f"# {title}", ""]
    for split in dict.fromkeys(r.split for r in results):
        rs = sorted((r for r in results if r.split == split), key=lambda r: -r.metrics["ndcg@5"])
        r0 = rs[0]
        lines += [f"## Split: `{split}`  (train={r0.n_train}, test={r0.n_test}, "
                  f"unreachable gold tags={r0.metrics['oov']:.1%})", "",
                  "| method | nDCG@5 (95% CI) | F1@3 | P@1 | R@5 | Hit@3 | MRR | "
                  "diversity@5 | coverage | fit s | p50 ms | p95 ms |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            m, ci = r.metrics, r.ci95["ndcg@5"]
            lines.append(
                f"| {r.label} | **{m['ndcg@5']:.3f}** ({ci[0]:.3f}–{ci[1]:.3f}) | "
                f"{m['f1@3']:.3f} | {m['p@1']:.3f} | {m['r@5']:.3f} | {m['hit@3']:.3f} | "
                f"{m['mrr']:.3f} | {m['diversity@5']:.2f} | {m['coverage']:.2f} | "
                f"{r.fit_s:.1f} | {r.latency_ms_p50:.2f} | {r.latency_ms_p95:.2f} |")
        kinds = sorted({k for r in rs for k in r.by_kind})
        lines += ["", "nDCG@5 by item kind:", "",
                  "| method | " + " | ".join(kinds) + " |",
                  "|---|" + "---|" * len(kinds)]
        for r in rs:
            lines.append(f"| {r.label} | " + " | ".join(
                f"{r.by_kind.get(k, 0):.3f}" for k in kinds) + " |")
        lines.append("")
    return "\n".join(lines)


def to_json(results: Sequence[MethodResult]) -> str:
    return json.dumps([asdict(r) for r in results], indent=2)
