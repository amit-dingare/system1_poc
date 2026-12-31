"""RVL-CDIP small-200: OCR once with local Tesseract, cache, de-duplicate, split by class.

PRIVACY: these scans can contain real personal data (including SSNs). This module never prints
OCR text; it prints counts only. The text is stored in CACHE/ocr/rvl (outside OneDrive) and the
dataset is in config.LOCAL_ONLY_DATASETS, which hosted extraction and Clairic refuse (masked doctype_* jobs are allowed).

Near-duplicates are found before splitting, so no duplicate can straddle dev/test/train:
- text: word 5-gram shingle Jaccard >= 0.8 when both pages have >= 30 words;
- image: perceptual hash and difference hash both within 2 bits (pages with < 30 words only,
  because blank-looking pages such as file folders share coarse hashes without being copies).
Each duplicate group keeps one page (the first doc_id) if all labels agree; a group whose labels
disagree is dropped entirely, and reported.

Split per class after de-duplication: 20 dev, 50 test, the rest train (TF-IDF baseline only).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .config import CACHE, DATA, PINS, SEED, TESSERACT, snapshot_path

OCR_DIR = CACHE / "ocr" / "rvl"
LOW_TEXT_WORDS = 10  # fewer real words than this = "almost no readable text"
TESSERACT_CONFIG = "--oem 1 --psm 3"


def _key(rel: str) -> str:
    return hashlib.sha1(rel.encode()).hexdigest()[:16]


def _ocr_one(args: tuple[str, str]) -> dict[str, Any]:
    path, rel = args
    out = OCR_DIR / f"{_key(rel)}.txt"
    if out.exists():
        return {"rel": rel, "seconds": None}
    os.environ["OMP_THREAD_LIMIT"] = "1"
    import pytesseract
    from PIL import Image
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT)
    start = time.perf_counter()
    try:
        with Image.open(path) as im:
            text = pytesseract.image_to_string(im.convert("L"), lang="eng", config=TESSERACT_CONFIG)
        error = None
    except Exception as exc:  # recorded, never dropped: an OCR failure becomes empty text
        text, error = "", type(exc).__name__
    out.write_text(text, encoding="utf-8")
    return {"rel": rel, "seconds": time.perf_counter() - start, "error": error}


def real_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", text)]


def _shingles(words: list[str], k: int = 5) -> set[str]:
    w = [x.lower() for x in words]
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def main(workers: int = 20) -> None:
    import imagehash
    from PIL import Image

    repo, rev = PINS["rvl"]
    root = snapshot_path(repo, rev, "dataset")
    files = sorted(root.glob("*/*/*.tif"))
    pages = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        source, label, name = rel.split("/")
        pages.append({"doc_id": f"rvl-{label}-{Path(name).stem}", "rel": rel, "path": str(p),
                      "label": label, "source_split": source})
    print("pages found:", len(pages), "classes:", len({p["label"] for p in pages}),
          "per source split:", dict(Counter(p["source_split"] for p in pages)))

    OCR_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_ocr_one, [(p["path"], p["rel"]) for p in pages], chunksize=8))
    errors = sum(1 for r in results if r.get("error"))
    print(f"OCR done in {time.perf_counter() - start:.0f}s (cached pages skipped), errors: {errors}")

    texts = [(OCR_DIR / f"{_key(p['rel'])}.txt").read_text(encoding="utf-8") for p in pages]
    words = [real_words(t) for t in texts]
    for p, w in zip(pages, words):
        p["n_words"] = len(w)
        p["low_text"] = len(w) < LOW_TEXT_WORDS
        p["text_path"] = str(OCR_DIR / f"{_key(p['rel'])}.txt")

    # near-duplicates
    uf = _UnionFind(len(pages))
    reasons: Counter[str] = Counter()
    shingles = [_shingles(w) if len(w) >= 30 else set() for w in words]
    index: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(shingles):
        for sh in s:
            index[sh].append(i)
    candidates: Counter[tuple[int, int]] = Counter()
    for ids in index.values():
        if len(ids) > 50:
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                candidates[(ids[a], ids[b])] += 1
    for (a, b), shared in candidates.items():
        jac = shared / len(shingles[a] | shingles[b])
        if jac >= 0.8:
            uf.union(a, b)
            reasons["text"] += 1
    hashes = []
    for p in pages:
        with Image.open(p["path"]) as im:
            g = im.convert("L")
            hashes.append((imagehash.phash(g), imagehash.dhash(g)))
    sparse = [i for i, w in enumerate(words) if len(w) < 30]
    for x in range(len(sparse)):
        for y in range(x + 1, len(sparse)):
            a, b = sparse[x], sparse[y]
            if hashes[a][0] - hashes[b][0] <= 2 and hashes[a][1] - hashes[b][1] <= 2:
                uf.union(a, b)
                reasons["image"] += 1
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(pages)):
        groups[uf.find(i)].append(i)
    keep, dropped_dups, dropped_conflict = set(), 0, 0
    conflict_labels: Counter[str] = Counter()
    for members in groups.values():
        members.sort(key=lambda i: pages[i]["doc_id"])
        labels = {pages[i]["label"] for i in members}
        if len(labels) > 1:
            dropped_conflict += len(members)
            conflict_labels.update(pages[i]["label"] for i in members)
            continue
        keep.add(members[0])
        dropped_dups += len(members) - 1
    print("near-duplicate pairs found:", dict(reasons), "| duplicates removed:", dropped_dups,
          "| pages dropped for conflicting labels:", dropped_conflict, dict(conflict_labels))

    kept = [pages[i] for i in sorted(keep)]
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in kept:
        by_class[p["label"]].append(p)
    rng = random.Random(SEED + 3)
    for label in sorted(by_class):
        members = sorted(by_class[label], key=lambda p: p["doc_id"])
        rng.shuffle(members)
        for k, p in enumerate(members):
            p["split"] = "dev" if k < 20 else "test" if k < 70 else "train"
    out = DATA / "rvl.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for p in kept:
            row = {k: v for k, v in p.items() if k != "path"}
            row["image_path"] = p["path"]
            row["dataset"] = "rvl"
            f.write(json.dumps(row) + "\n")
    split_counts = Counter((p["label"], p["split"]) for p in kept)
    print("kept:", len(kept), "split totals:", dict(Counter(p["split"] for p in kept)))
    print("per class (dev/test/train, low-text pages):")
    for label in sorted(by_class):
        low = sum(p["low_text"] for p in by_class[label])
        print(f"  {label:<24}{split_counts[(label, 'dev')]:>4}{split_counts[(label, 'test')]:>4}"
              f"{split_counts[(label, 'train')]:>5}   low-text {low}")


if __name__ == "__main__":
    main()
