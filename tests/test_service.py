from fastapi.testclient import TestClient

from smart_tag.model_io import load_model, save_model
from smart_tag.recommenders import create
from smart_tag.service.app import create_app


def _client(split, mute_after=3):
    train, _ = split
    models = {"hybrid": create("hybrid").fit(train), "knn": create("tfidf-knn").fit(train)}
    return TestClient(create_app(models, mute_after=mute_after)), train


def test_health_and_models(split):
    c, _ = _client(split)
    assert c.get("/health").json()["default"] == "hybrid"
    assert {m["name"] for m in c.get("/v1/models").json()} == {"hybrid", "knn"}


def test_recommend(split):
    c, train = _client(split)
    body = {"item": {"title": "Finish 10-601 HW2 programming part", "user_id": train[0].user_id,
                     "kind": "task", "start": "2026-12-02T19:00:00"},
            "now": "2026-12-02T10:00:00", "k": 3, "explain": True}
    r = c.post("/v1/recommend", json=body).json()
    assert len(r["tags"]) == 3 and r["model"] == "hybrid"
    assert set(r["explanation"]) == {"linear", "tfidf-knn", "context-lift", "user-popular"}
    r2 = c.post("/v1/recommend", json={**body, "model": "knn", "exclude": [r["tags"][0]["tag"]]})
    assert r["tags"][0]["tag"] not in [t["tag"] for t in r2.json()["tags"]]
    assert c.post("/v1/recommend", json={**body, "model": "nope"}).status_code == 404
    assert c.post("/v1/recommend", json={"item": {}}).status_code == 422


def test_batch(split):
    c, _ = _client(split)
    r = c.post("/v1/recommend/batch", json={"items": [{"title": "gym"}, {"title": "pay rent"}]})
    assert len(r.json()["results"]) == 2


def test_feedback_mutes_and_stats(split):
    c, _ = _client(split, mute_after=2)
    item = {"title": "Pay rent", "user_id": "joy"}
    tag = c.post("/v1/recommend", json={"item": item, "k": 1}).json()["tags"][0]["tag"]
    for _ in range(2):
        fb = c.post("/v1/feedback", json={"item": {**item, "tags": ["money"]},
                                          "suggested": [tag]}).json()
        assert fb["rejected"] == [tag] and fb["added"] == ["money"] and fb["learned"]
    after = [t["tag"] for t in c.post("/v1/recommend", json={"item": item, "k": 5}).json()["tags"]]
    assert tag not in after
    s = c.get("/v1/stats").json()["hybrid"]
    assert s["events"] == 2 and s["acceptance_rate"] == 0


def test_model_roundtrip(split, tmp_path):
    train, test = split
    rec = create("linear").fit(train)
    p = save_model(rec, tmp_path / "m.joblib", note="t")
    rec2, meta = load_model(p)
    assert meta["method"] == "linear" and meta["meta"]["note"] == "t"
    assert rec.recommend(test[0], 5) == rec2.recommend(test[0], 5)
