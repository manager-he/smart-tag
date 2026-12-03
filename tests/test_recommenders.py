from datetime import datetime

import pytest

from smart_tag.benchmark.runner import MethodSpec, evaluate, run
from smart_tag.features import TagSimilarity
from smart_tag.recommenders import available, create
from smart_tag.schema import Context, Item

OFFLINE = [m for m in available() if m not in ("embed-knn", "llm")]


@pytest.mark.parametrize("name", OFFLINE)
def test_interface_contract(name, split):
    train, test = split
    rec = create(name).fit(train)
    item = test[0].model_copy(update={"tags": ("school",)})
    out = rec.recommend(item, k=4, ctx=Context(exclude=frozenset({"work"})))
    tags = [s.tag for s in out]
    assert len(tags) <= 4 and len(set(tags)) == len(tags)
    assert "school" not in tags and "work" not in tags  # existing / excluded filtered
    assert all(s.score > 0 for s in out)
    assert [s.score for s in out] == sorted((s.score for s in out), reverse=True) or name == "mmr"
    rec.update(test[1])  # must not raise
    # unknown user + empty-ish item must not crash
    rec.recommend(Item(title="zzz", user_id="nobody"), k=3)


def test_candidates_restrict_output(split):
    train, test = split
    rec = create("tfidf-knn").fit(train)
    out = rec.recommend(test[0], 5, Context(candidates=frozenset({"school"})))
    assert {s.tag for s in out} <= {"school"}


@pytest.mark.parametrize("name", ["tfidf-knn", "linear", "hybrid"])
def test_learned_methods_beat_popularity(name, split):
    train, test = split
    sim, vocab = TagSimilarity().fit(train), {t for i in train for t in i.tags}
    base = evaluate(create("popular").fit(train), test, sim, vocab)["metrics"]["ndcg@5"]
    got = evaluate(create(name).fit(train), test, sim, vocab)["metrics"]["ndcg@5"]
    assert got > base + 0.2


def test_personal_vocabulary_is_learned(split):
    """A user's alias (e.g. 'hw') should beat the canonical tag for that user."""
    train, _ = split
    rec = create("linear").fit(train)
    users = {i.user_id: set() for i in train}
    for i in train:
        users[i.user_id].update(i.tags)
    u = next((u for u, t in users.items() if "hw" in t and "homework" not in t), None)
    if u is None:
        pytest.skip("no 'hw' user in this sample")
    s = rec.score(Item(title="15-213 homework 3", user_id=u), Context())
    assert s.get("hw", 0) > s.get("homework", 0)


def test_urgency_tag_depends_on_time():
    now = datetime(2026, 3, 2, 9)
    rules = create("rules")
    soon = Item(title="Pay rent", start=datetime(2026, 3, 2, 20))
    later = Item(title="Pay rent", start=datetime(2026, 3, 20, 20))
    assert "ddl-soon" in [s.tag for s in rules.recommend(soon, 5, Context(now=now))]
    assert "ddl-soon" not in [s.tag for s in rules.recommend(later, 5, Context(now=now))]


def test_mmr_increases_diversity(split):
    train, test = split
    sim = TagSimilarity().fit(train)
    vocab = {t for i in train for t in i.tags}
    plain = evaluate(create("hybrid").fit(train), test, sim, vocab)["metrics"]
    div = evaluate(create("mmr", lam=0.5).fit(train), test, sim, vocab)["metrics"]
    assert div["diversity@5"] > plain["diversity@5"]


def test_runner_all_splits(items):
    res = run(items, [MethodSpec.parse("user-popular")], ["temporal", "random", "cold-user"],
              log=lambda *_: None)
    assert [r.split for r in res] == ["temporal", "random", "cold-user"]
    assert all(0 <= r.metrics["ndcg@5"] <= 1 for r in res)


def test_unknown_method():
    with pytest.raises(KeyError):
        create("nope")
