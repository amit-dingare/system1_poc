"""Load prepared documents and items. Selection is deterministic (file order) so smoke tests and
re-runs see the same documents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import DATA


def load(name: str, split: str | None = None, limit: int | None = None,
         task: str | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (DATA / f"{name}.jsonl").open(encoding="utf-8")]
    if task is not None:
        rows = [r for r in rows if r.get("task") == task]
    if split is not None:
        rows = [r for r in rows if r["split"] in split.split(",")]
    if name == "rvl":
        for r in rows:  # OCR text stays in the local cache; read it only into memory
            r["text"] = Path(r["text_path"]).read_text(encoding="utf-8")
    if limit:
        if name == "rvl" and task is None:
            # one page per class first, so a small smoke test covers several types
            seen, first, rest = set(), [], []
            for r in rows:
                (rest if r["label"] in seen else first).append(r)
                seen.add(r["label"])
            rows = (first + rest)
        rows = rows[:limit]
    return rows


def item_id(row: dict[str, Any]) -> str:
    return row.get("item_id") or row["doc_id"]
