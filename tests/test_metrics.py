import pytest

from smart_tag.benchmark import metrics as M


def test_basic_metrics():
    ranked, gold = ["a", "x", "b"], {"a", "b"}
    assert M.precision_at_k(ranked, gold, 3) == pytest.approx(2 / 3)
    assert M.recall_at_k(ranked, gold, 1) == 0.5
    assert M.hit_at_k(["x", "a"], gold, 1) == 0
    assert M.mrr(["x", "a"], gold) == 0.5
    assert M.ndcg_at_k(["a", "b"], gold, 5) == pytest.approx(1.0)
    assert 0 < M.ndcg_at_k(["x", "a", "b"], gold, 5) < 1
    assert M.f1_at_k([], gold, 3) == 0


def test_diversity():
    same = lambda a, b: 1.0  # noqa: E731
    assert M.intra_list_diversity(["a", "b"], same) == 0
    assert M.intra_list_diversity(["a"], same) is None
