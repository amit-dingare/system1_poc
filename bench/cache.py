"""Raw-output cache: CACHE/raw/<model>/<job>/<dataset>__<prompt version>.jsonl, one record per id.

Re-running a job skips ids already cached, so inference is never repeated by accident and scoring
reads only these files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .config import CACHE


def path(model: str, job: str, dataset: str, version: str) -> Path:
    p = CACHE / "raw" / model / job / f"{dataset}__{version}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def done_ids(p: Path) -> set[str]:
    if not p.exists():
        return set()
    return {json.loads(line)["id"] for line in p.open(encoding="utf-8") if line.strip()}


def append(p: Path, records: Iterable[dict[str, Any]]) -> None:
    with p.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def load(p: Path) -> dict[str, dict[str, Any]]:
    if not p.exists():
        return {}
    out = {}
    for line in p.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out
