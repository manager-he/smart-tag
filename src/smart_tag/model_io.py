"""Save / load fitted recommenders (joblib) with a small metadata header."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from smart_tag import __version__
from smart_tag.recommenders.base import Recommender

FORMAT = 1


def save_model(rec: Recommender, path: str | Path, **meta: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "format": FORMAT,
        "version": __version__,
        "method": rec.name,
        "params": rec.params(),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "meta": meta,
        "model": rec,
    }, path, compress=3)
    return path


def load_model(path: str | Path) -> tuple[Recommender, dict[str, Any]]:
    """Only load files you created: joblib/pickle can execute code on load."""
    blob = joblib.load(path)
    if not isinstance(blob, dict) or blob.get("format") != FORMAT:
        raise ValueError(f"{path}: not a smart-tag model file (format {FORMAT})")
    rec = blob.pop("model")
    return rec, blob
