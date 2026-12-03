"""Command line: ``smart-tag {generate,methods,bench,train,recommend}``."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from smart_tag.data import generate as gen_items
from smart_tag.data import load_items, save_items

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Tag recommendation for planner items.")


def _items(data: Path | None, users: int = 40, seed: int = 0):
    return load_items(data) if data else gen_items(n_users=users, seed=seed)


def _params(s: str | None) -> dict:
    return json.loads(s) if s else {}


@app.command()
def generate(out: Path = Path("data/synthetic.jsonl"), users: int = 40, seed: int = 0):
    """Write a synthetic dataset as JSONL."""
    n = save_items(gen_items(n_users=users, seed=seed), out)
    typer.echo(f"wrote {n} items to {out}")


@app.command("import-mslatte")
def import_mslatte(
    src: Annotated[Path, typer.Argument(help="Path to MS-LaTTE.json")],
    out: Path = Path("data/mslatte.jsonl"),
    families: Annotated[str, typer.Option(help="Tag families: list,location,place,time")] = (
        "list,location,place,time"),
    time_threshold: float = 0.6,
):
    """Convert Microsoft's MS-LaTTE to-do dataset to smart-tag JSONL."""
    from collections import Counter

    from smart_tag.data.mslatte import load_mslatte

    items = load_mslatte(src, [f.strip() for f in families.split(",")], time_threshold)
    n = save_items(items, out)
    tags = Counter(t for it in items for t in it.tags)
    typer.echo(f"wrote {n} items, {len(tags)} tags "
               f"({sum(tags.values()) / max(n, 1):.2f}/item) to {out}")


@app.command()
def methods():
    """List available recommenders."""
    from smart_tag.recommenders import available, create

    for name in available():
        cls = type(create(name)) if name not in ("embed-knn", "llm") else None
        doc = (cls.__doc__ if cls else {"embed-knn": "Sentence-embedding kNN (extra: embed).",
                                        "llm": "Claude, retrieval-grounded (extra: llm)."}[name])
        first = " ".join((doc or "").strip().split("\n\n")[0].split())
        typer.echo(f"{name:<14} {first.split('. ')[0].rstrip('.')}.")


@app.command()
def bench(
    data: Annotated[Path | None, typer.Option(help="JSONL items; default: synthetic")] = None,
    methods: Annotated[str | None, typer.Option(help="Comma-separated method names")] = None,
    config: Annotated[Path | None, typer.Option(help="JSON list of method specs")] = None,
    splits: str = "temporal",
    sample: Annotated[int | None, typer.Option(help="Evaluate on N test items")] = None,
    users: int = 40,
    seed: int = 0,
    out: Path = Path("results"),
):
    """Fit and evaluate methods; writes results/<split>.md and .json."""
    from smart_tag.benchmark.runner import DEFAULT_SUITE, MethodSpec, run, to_json, to_markdown

    if config:
        specs_raw = json.loads(config.read_text())
    elif methods:
        specs_raw = methods.split(",")
    else:
        specs_raw = DEFAULT_SUITE
    specs = [MethodSpec.parse(s) for s in specs_raw]
    split_list = [s.strip() for s in splits.split(",")]
    results = run(_items(data, users, seed), specs, split_list, sample=sample, seed=seed,
                  log=typer.echo)
    out.mkdir(parents=True, exist_ok=True)
    stem = "_".join(split_list)
    title = f"Benchmark ({data or f'synthetic, {users} users, seed {seed}'})"
    (out / f"{stem}.md").write_text(to_markdown(results, title))
    (out / f"{stem}.json").write_text(to_json(results))
    typer.echo(f"report: {out / f'{stem}.md'}")


@app.command()
def train(
    method: str = "hybrid",
    params: Annotated[str | None, typer.Option(help="JSON constructor params")] = None,
    data: Path | None = None,
    out: Path = Path("models/model.joblib"),
):
    """Fit one method on all data and save it."""
    from smart_tag.model_io import save_model
    from smart_tag.recommenders import create

    items = _items(data)
    rec = create(method, **_params(params)).fit(items)
    save_model(rec, out, data=str(data or "synthetic"), n_items=len(items))
    typer.echo(f"saved {rec!r} -> {out}")


@app.command()
def recommend(
    title: str,
    model: Path = Path("models/model.joblib"),
    user: str = "anonymous",
    kind: str = "task",
    start: Annotated[str | None, typer.Option(help="ISO time: due/start")] = None,
    now: Annotated[str | None, typer.Option(help="ISO time; default: now")] = None,
    k: int = 5,
):
    """Recommend tags for one item from a saved model."""
    from smart_tag.model_io import load_model
    from smart_tag.schema import Context, Item

    rec, _ = load_model(model)
    item = Item(title=title, user_id=user, kind=kind,
                start=datetime.fromisoformat(start) if start else None)
    ctx = Context(now=datetime.fromisoformat(now) if now else datetime.now())
    for s in rec.recommend(item, k, ctx):
        typer.echo(f"{s.score:7.3f}  {s.tag}")


if __name__ == "__main__":
    app()
