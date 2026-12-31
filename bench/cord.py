"""CORD v2 receipts (CC-BY-4.0) mapped onto the benchmark's invoice fields.

CORD v2 labels receipt menus and totals only. It has no invoice number, dates, PO, vendor or
currency, so only these fields are scored on it:

    subtotal  <- sub_total.subtotal_price      tax      <- sub_total.tax_price
    discount  <- sub_total.discount_price      total    <- total.total_price
    line items: description <- menu.nm, quantity <- menu.cnt,
                unit_price  <- menu.unitprice, line_amount <- menu.price

Nested sub-items (menu.sub) are add-ons printed under an item; they are not scored as rows.
The text given to every model is rebuilt from CORD's own word annotations (valid_line), grouped by
row and ordered left to right, so no OCR engine is involved. Amounts use Indonesian style
(60.000 = 60,000), so the documents use locale "id".
"""

from __future__ import annotations

import io
import json
import random
from collections import defaultdict
from typing import Any

from .config import DATA, PINS, SEED, snapshot_path

FILES = ["data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
         "data/test-00000-of-00001-9c204eb3f4e11791.parquet"]


def _str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        value = " ".join(str(v) for v in value if v is not None)
    value = str(value).strip()
    return value or None


def text_from_lines(valid_line: list[dict[str, Any]]) -> str:
    rows: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for group in valid_line:
        for word in group.get("words", []):
            q = word["quad"]
            rows[word["row_id"]].append((min(q["x1"], q["x4"]), word["text"]))
    ordered = sorted(rows.items(), key=lambda kv: kv[0])
    return "\n".join(" ".join(t for _, t in sorted(words)) for _, words in ordered) + "\n"


def ground_truth(parse: dict[str, Any]) -> dict[str, Any]:
    menu = parse.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    sub = parse.get("sub_total") or {}
    total = parse.get("total") or {}
    if isinstance(sub, list):
        sub = sub[0] if sub else {}
    if isinstance(total, list):
        total = total[0] if total else {}
    return {
        "subtotal": _str(sub.get("subtotal_price")), "tax": _str(sub.get("tax_price")),
        "discount": _str(sub.get("discount_price")), "total": _str(total.get("total_price")),
        "line_items": [{"description": _str(m.get("nm")), "quantity": _str(m.get("cnt")),
                        "unit_price": _str(m.get("unitprice")), "line_amount": _str(m.get("price"))}
                       for m in menu if isinstance(m, dict)],
    }


def main() -> None:
    import pyarrow.parquet as pq
    from PIL import Image

    repo, rev = PINS["cord"]
    root = snapshot_path(repo, rev, "dataset")
    image_dir = DATA / "cord_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for file in FILES:
        source = file.split("/")[1].split("-")[0]
        table = pq.read_table(root / file).to_pylist()
        for i, row in enumerate(table):
            gt_all = json.loads(row["ground_truth"])
            doc_id = f"cord-{source}-{i:03d}"
            image_path = image_dir / f"{doc_id}.png"
            if not image_path.exists():
                Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(image_path)
            docs.append({
                "doc_id": doc_id, "dataset": "cord", "locale": "id", "source_split": source,
                "text": text_from_lines(gt_all["valid_line"]), "gt": ground_truth(gt_all["gt_parse"]),
                "labeled_fields": ["subtotal", "tax", "discount", "total", "line_items"],
                "image_path": str(image_path),
            })
    order = list(range(len(docs)))
    random.Random(SEED + 2).shuffle(order)
    for rank, idx in enumerate(order):
        docs[idx]["split"] = "dev" if rank < 50 else "test"
    out = DATA / "cord.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    from collections import Counter
    print("wrote", len(docs), "receipts to", out, dict(Counter(d["split"] for d in docs)))
    for field in ("subtotal", "tax", "discount", "total"):
        print(f"{field}: present in {sum(d['gt'][field] is not None for d in docs)}")
    rows = [len(d["gt"]["line_items"]) for d in docs]
    print("rows: min", min(rows), "max", max(rows), "unit_price present in",
          sum(r["unit_price"] is not None for d in docs for r in d["gt"]["line_items"]), "of", sum(rows))


if __name__ == "__main__":
    main()
