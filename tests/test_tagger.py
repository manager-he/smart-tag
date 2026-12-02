from datetime import datetime

from smart_tag import Item, Tagger
from smart_tag.model_io import load_model, save_model
from smart_tag.recommenders import create


def test_suggest_with_time_and_exclude(split):
    train, _ = split
    t = Tagger.train(train, "hybrid")
    item = Item(title="Finish 10-601 HW2 programming part", user_id=train[0].user_id,
                start=datetime(2026, 12, 2, 19))
    out = t.suggest(item, k=3, now=datetime(2026, 12, 2, 10))
    assert 1 <= len(out) <= 3
    again = t.suggest(item, k=3, now=datetime(2026, 12, 2, 10), exclude=[out[0].tag])
    assert out[0].tag not in [s.tag for s in again]
    assert len(t.suggest_many([item, Item(title="gym")], k=2)) == 2


def test_feedback_mutes_learns_and_tracks_stats(split):
    train, _ = split
    t = Tagger.train(train, "tfidf-knn", k=10)
    t.mute_after = 2
    item = Item(title="Pay rent", user_id="joy")
    tag = t.suggest(item, k=1)[0].tag
    for _ in range(2):
        fb = t.feedback(item.model_copy(update={"tags": ("money",)}), suggested=[tag])
        assert fb.rejected == [tag] and fb.added == ["money"]
    assert tag not in [s.tag for s in t.suggest(item, k=5)]
    # learned joy's own word for it
    assert "money" in [s.tag for s in t.suggest(item, k=5)]
    assert t.stats.events == 2 and t.stats.acceptance_rate == 0
    # muting is per-user: others still get the tag
    assert tag in [s.tag for s in t.suggest(Item(title="Pay rent", user_id="other"), k=5)]


def test_save_load_keeps_feedback(split, tmp_path):
    train, _ = split
    t = Tagger.train(train, "linear")
    t.feedback(Item(title="x", user_id="joy", tags=["a"]), suggested=["b"], learn=False)
    t.save(tmp_path / "m.joblib")
    t2 = Tagger.load(tmp_path / "m.joblib")
    assert t2.stats.events == 1 and t2.stats.rejected_by_user["joy"]["b"] == 1


def test_model_roundtrip(split, tmp_path):
    train, test = split
    rec = create("linear").fit(train)
    p = save_model(rec, tmp_path / "m.joblib", note="t")
    rec2, meta = load_model(p)
    assert meta["method"] == "linear" and meta["meta"]["note"] == "t"
    assert rec.recommend(test[0], 5) == rec2.recommend(test[0], 5)
