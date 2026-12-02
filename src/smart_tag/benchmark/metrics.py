"""Ranking metrics for tag recommendation.

Per-item (averaged over test items): precision/recall/F1/nDCG/hit @k, MRR.
List-level: intra-list diversity (1 - mean pairwise tag similarity).
Corpus-level: catalog coverage (share of the test vocabulary ever recommended).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence


def precision_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return sum(t in gold for t in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return sum(t in gold for t in ranked[:k]) / len(gold) if gold else 0.0


def f1_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    p, r = precision_at_k(ranked, gold, k), recall_at_k(ranked, gold, k)
    return 2 * p * r / (p + r) if p + r else 0.0


def hit_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return float(any(t in gold for t in ranked[:k]))


def ndcg_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, t in enumerate(ranked[:k]) if t in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg else 0.0


def mrr(ranked: Sequence[str], gold: set[str]) -> float:
    for i, t in enumerate(ranked):
        if t in gold:
            return 1 / (i + 1)
    return 0.0


def intra_list_diversity(ranked: Sequence[str], sim: Callable[[str, str], float]) -> float | None:
    if len(ranked) < 2:
        return None
    pairs = [(a, b) for i, a in enumerate(ranked) for b in ranked[i + 1:]]
    return 1 - sum(sim(a, b) for a, b in pairs) / len(pairs)
