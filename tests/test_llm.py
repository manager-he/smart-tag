"""LLM tagger with a fake client: checks prompt grounding and output parsing,
without network or credentials."""

from types import SimpleNamespace

from smart_tag.recommenders import create
from smart_tag.schema import Item


class FakeMessages:
    def __init__(self):
        self.calls = []

    def parse(self, **kw):
        self.calls.append(kw)
        out = kw["output_format"](tags=["School", "hw", "#DDL soon", "hw"])
        return SimpleNamespace(stop_reason="end_turn", parsed_output=out)


def test_llm_prompt_and_parsing(split):
    train, test = split
    rec = create("llm", n_examples=3).fit(train)
    fake = FakeMessages()
    rec._client = SimpleNamespace(messages=fake)
    item = Item(title="Finish 10-601 HW2", user_id=train[0].user_id)
    tags = [s.tag for s in rec.recommend(item, 5)]
    assert tags == ["school", "hw", "ddl-soon"]
    prompt = fake.calls[0]["messages"][0]["content"]
    assert "Finish 10-601 HW2" in prompt and "existing tags" in prompt
    assert fake.calls[0]["model"] == "claude-opus-5-5"


def test_llm_refusal_returns_nothing(split):
    train, _ = split
    rec = create("llm").fit(train)
    rec._client = SimpleNamespace(messages=SimpleNamespace(
        parse=lambda **kw: SimpleNamespace(stop_reason="refusal", parsed_output=None)))
    assert rec.recommend(Item(title="x"), 3) == []
