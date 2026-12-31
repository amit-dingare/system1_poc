"""Paths, pinned revisions and secrets for the benchmark.

Code lives in the project folder, which is synced by OneDrive. Everything large or sensitive
(environments, model weights, datasets, OCR text, raw outputs) lives in WORK, outside OneDrive,
so RVL-CDIP scans and their OCR text never reach the synced folder. The only way RVL-CDIP text may leave
this machine is through the doctype_* jobs of run_hosted / run_claude / run_decisions, with Social Security numbers masked.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("BENCH_WORK", Path.home() / "system1_poc_work"))
HF_CACHE = WORK / "hf" / "hub"
DATA = WORK / "data"          # generated and prepared documents (JSONL)
CACHE = WORK / "cache"        # OCR text and raw model outputs
RESULTS = PROJECT / "results"  # scores and per-document CSVs (no RVL-CDIP text)

SEED = 20261228

PINS = {
    "laya": ("convaiinnovations/laya-multilingual", "d271d5625fc09acfb6e28398584275fdbec9134f"),
    "gliformer": ("knowledgator/gliformer-0.8b-v1.5", "6bbac3a207c7d5b78cfc491d63fa00486c7ba553"),
    "clairic-flash": ("@cf/cloudflare/clairic-flash", "hosted"),
    "rvl": ("vaclavpechtor/rvl_cdip-small-200", "dfecd585c9b5c8fe56e8d7809d5b3cf710668dff"),
    "cord": ("naver-clova-ix/cord-v2", "7f0115a4b758a71d6473b8d085751692da2fef98"),
}

# Datasets that may contain real personal data. Never printed. Hosted extraction and Clairic refuse them;
# only the masked doctype_* jobs of run_hosted / run_claude (user, 2026-12-30) and run_decisions (user,
# 2026-12-31) may send them.
LOCAL_ONLY_DATASETS = {"rvl"}

TESSERACT = Path(os.environ.get(
    "TESSERACT_CMD", Path.home() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe"))


def load_env() -> None:
    """Load PROJECT/.env into os.environ without printing anything."""
    path = PROJECT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value and key.strip() not in os.environ:
            os.environ[key.strip()] = value


def has_secret(name: str) -> bool:
    load_env()
    return bool(os.environ.get(name))


def snapshot_path(repo: str, revision: str, kind: str = "model") -> Path:
    prefix = "models" if kind == "model" else "datasets"
    return HF_CACHE / f"{prefix}--{repo.replace('/', '--')}" / "snapshots" / revision
