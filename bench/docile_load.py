"""DocILE stage 2 (annotated train/validation set, research use; token required).

200 documents are sampled from DocILE's validation split (all 1-3 pages, English) and split 50 dev /
150 test. Text is DocILE's supplied OCR: words grouped into visual rows (same vertical position,
ordered left to right), pages separated by a marker. Scores compare normalized text values, so they
are NOT comparable to the DocILE leaderboard, which matches bounding boxes.

Field mapping (DocILE fieldtype -> benchmark field):
  document_id -> invoice_number      date_issue -> invoice_date     date_due -> due_date
  order_id -> po_number              vendor_name -> vendor_name     currency_code_amount_due -> currency
  amount_total_net -> subtotal       amount_total_tax -> tax        amount_due -> total
  (DocILE has no invoice-level discount field, so discount is not scored here.)
Line items (grouped by line_item_id):
  line_item_description -> description, line_item_quantity -> quantity,
  line_item_unit_price_net, else _gross -> unit_price, line_item_amount_net, else _gross -> line_amount.
A field annotated in several pieces is joined in reading order. Locale "us" (all documents are
English; 366 of 500 are in USD).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Any

from .config import DATA, SEED

ROOT = DATA / "docile"
KILE = {"document_id": "invoice_number", "date_issue": "invoice_date", "date_due": "due_date",
        "order_id": "po_number", "vendor_name": "vendor_name", "currency_code_amount_due": "currency",
        "amount_total_net": "subtotal", "amount_total_tax": "tax", "amount_due": "total"}
LIR = {"line_item_description": "description", "line_item_quantity": "quantity"}
LIR_PREF = {"unit_price": ("line_item_unit_price_net", "line_item_unit_price_gross"),
            "line_amount": ("line_item_amount_net", "line_item_amount_gross")}


def _join(pieces: list[dict[str, Any]]) -> str | None:
    pieces = sorted(pieces, key=lambda f: (f["page"], round(f["bbox"][1], 3), f["bbox"][0]))
    text = " ".join(p["text"].strip() for p in pieces if p.get("text"))
    return text or None


def _occurrences(pieces: list[dict[str, Any]]) -> list[str]:
    """DocILE annotates a value again wherever it is printed. Pieces on adjacent lines that overlap
    horizontally form one (multi-line) value; separate groups are alternative occurrences."""
    pieces = sorted(pieces, key=lambda f: (f["page"], f["bbox"][1], f["bbox"][0]))
    groups: list[list[dict[str, Any]]] = []
    for p in pieces:
        x0, y0, x1, y1 = p["bbox"]
        if groups:
            q = groups[-1][-1]
            qx0, qy0, qx1, qy1 = q["bbox"]
            same_page = q["page"] == p["page"]
            close = y0 - qy1 < 1.5 * max(y1 - y0, qy1 - qy0)
            overlap = min(x1, qx1) > max(x0, qx0)
            if same_page and close and overlap:
                groups[-1].append(p)
                continue
        groups.append([p])
    values = []
    for g in groups:
        v = _join(g)
        if v and v not in values:
            values.append(v)
    return values


def ocr_text(doc_id: str) -> str:
    ocr = json.loads((ROOT / "ocr" / f"{doc_id}.json").read_text(encoding="utf-8"))
    pages = []
    for page in ocr["pages"]:
        lines = []
        for block in page["blocks"]:
            for line in block["lines"]:
                (x0, y0), (x1, y1) = line["geometry"]
                words = " ".join(w["value"] for w in line["words"])
                if words.strip():
                    lines.append(((y0 + y1) / 2, y1 - y0, x0, words))
        lines.sort()
        rows: list[list[tuple[float, str]]] = []
        last_y, last_h = None, None
        for y, h, x, words in lines:
            if last_y is not None and abs(y - last_y) < 0.6 * max(h, last_h):
                rows[-1].append((x, words))
            else:
                rows.append([(x, words)])
                last_y, last_h = y, h
        pages.append("\n".join("   ".join(w for _, w in sorted(r)) for r in rows))
    return "\n\n--- page break ---\n\n".join(pages) + "\n"


def ground_truth(ann: dict[str, Any]) -> dict[str, Any]:
    by_type: dict[str, list] = defaultdict(list)
    for f in ann["field_extractions"]:
        by_type[f["fieldtype"]].append(f)
    gt: dict[str, Any] = {"_alternatives": {}}
    for theirs, ours in KILE.items():
        occ = _occurrences(by_type[theirs]) if by_type.get(theirs) else []
        gt[ours] = occ[0] if occ else None
        if len(occ) > 1:
            gt["_alternatives"][ours] = occ   # a prediction matching any occurrence is correct
    rows: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for f in ann["line_item_extractions"]:
        rows[f["line_item_id"]][f["fieldtype"]].append(f)
    items = []
    for _, fields in sorted(rows.items()):
        item = {ours: _join(fields[theirs]) if fields.get(theirs) else None for theirs, ours in LIR.items()}
        for ours, prefs in LIR_PREF.items():
            item[ours] = next((_join(fields[p]) for p in prefs if fields.get(p)), None)
        if any(v is not None for v in item.values()):
            items.append(item)
    gt["line_items"] = items
    gt["discount"] = None
    return gt


def main() -> None:
    ids = json.loads((ROOT / "val.json").read_text())
    rng = random.Random(SEED + 4)
    sample = sorted(rng.sample(sorted(ids), 200))
    rng.shuffle(sample)
    docs = []
    for rank, doc_id in enumerate(sample):
        ann = json.loads((ROOT / "annotations" / f"{doc_id}.json").read_text(encoding="utf-8"))
        docs.append({"doc_id": f"docile-{doc_id}", "dataset": "docile", "locale": "us", "split": "dev" if rank < 50 else "test",
                     "text": ocr_text(doc_id), "gt": ground_truth(ann), "pdf_path": str(ROOT / "pdfs" / f"{doc_id}.pdf"),
                     "page_count": ann["metadata"]["page_count"], "document_type": ann["metadata"]["document_type"],
                     "labeled_fields": ["invoice_number", "invoice_date", "due_date", "po_number", "vendor_name",
                                        "currency", "subtotal", "tax", "total", "line_items"]})
    out = DATA / "docile.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    from collections import Counter
    print("wrote", len(docs), "documents to", out, dict(Counter(d["split"] for d in docs)))
    for k in KILE.values():
        print(f"  {k:<16} present in {sum(d['gt'][k] is not None for d in docs)}")
    rows = [len(d["gt"]["line_items"]) for d in docs]
    print("  line items: docs with rows", sum(r > 0 for r in rows), "rows total", sum(rows), "max", max(rows))
    print("  pages:", dict(Counter(d["page_count"] for d in docs)), "types:", dict(Counter(d["document_type"] for d in docs)))


if __name__ == "__main__":
    main()
