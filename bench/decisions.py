"""Decision items derived from synthetic ground truth (never from a model).

- discount: does the invoice apply a discount? (yes/no, from gt.discount)
- duplicate: are two invoices likely duplicates? Pairs are built inside each split from one
  anchor invoice each: half are duplicates (an exact copy, a copy with a changed invoice number,
  or a copy with a changed date, in equal shares) and half are true non-duplicates from the same
  vendor (another invoice of that vendor in the split, or a freshly generated one).
- claim: duplicate billing, missed discount, arithmetic error or no issue (the planted error).

Note: the arithmetic-error class cannot be answered without arithmetic. The model is asked the
question as written; the report says so, and Python checks are the intended way to catch it.
"""

from __future__ import annotations

import datetime as dt
import json
import random
from collections import Counter, defaultdict
from typing import Any

from . import synth
from .config import DATA, SEED

CLAIM_DESCRIPTIONS = {
    "duplicate_billing": "the same goods or services are billed more than once",
    "missed_discount": "an agreed discount is stated but not applied to the amount charged",
    "arithmetic_error": "a printed amount or total does not match its quantities and prices",
    "no_issue": "the invoice shows none of these problems",
}


def _changed_number(number: str, rng: random.Random) -> str:
    digits = [i for i, c in enumerate(number) if c.isdigit()]
    if not digits or rng.random() < 0.3:
        return number + rng.choice(["-A", "R", "-1", "/2"])
    i = digits[-1] if rng.random() < 0.6 else rng.choice(digits)
    return number[:i] + str((int(number[i]) + rng.randrange(1, 9)) % 10) + number[i + 1:]


def build_pairs(docs: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed + 10)
    by_split_vendor: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in docs:
        by_split_vendor[(d["split"], d["spec"]["vendor_name"])].append(d)
    kinds = ["exact", "changed_number", "changed_date", "non_duplicate", "non_duplicate", "non_duplicate"]
    pairs = []
    for split in ("dev", "test"):
        anchors = [d for d in docs if d["split"] == split]
        plan = (kinds * (len(anchors) // len(kinds) + 1))[:len(anchors)]
        rng.shuffle(plan)
        for anchor, kind in zip(anchors, plan):
            spec = synth.spec_from_json(anchor["spec"])
            if kind == "exact":
                other_text = anchor["text"]
            elif kind == "changed_number":
                spec["invoice_number"] = _changed_number(spec["invoice_number"], rng)
                other_text = synth.render(spec)
            elif kind == "changed_date":
                shift = dt.timedelta(days=rng.choice([1, 2, 3, 7, 14, 30]) * rng.choice([-1, 1]))
                spec["invoice_date"] += shift
                if spec["due_date"]:
                    spec["due_date"] += shift
                other_text = synth.render(spec)
            else:
                same_vendor = [d for d in by_split_vendor[(split, anchor["spec"]["vendor_name"])]
                               if d["doc_id"] != anchor["doc_id"]]
                if same_vendor:
                    other_text = rng.choice(same_vendor)["text"]
                    kind = "non_duplicate_existing"
                else:
                    fresh = synth.make_spec(rng, 10_000, "no_issue", {}, vendor_name=anchor["spec"]["vendor_name"])
                    other_text = synth.render(fresh)
                    kind = "non_duplicate_generated"
            a, b = (anchor["text"], other_text) if rng.random() < 0.5 else (other_text, anchor["text"])
            pairs.append({"item_id": f"pair-{anchor['doc_id']}", "anchor": anchor["doc_id"], "split": split,
                          "kind": kind, "label": "no" if kind.startswith("non_duplicate") else "yes",
                          "invoice_a": a, "invoice_b": b})
    return pairs


def main() -> None:
    docs = [json.loads(line) for line in (DATA / "synthetic.jsonl").open(encoding="utf-8")]
    items = []
    for d in docs:
        items.append({"item_id": f"discount-{d['doc_id']}", "task": "discount", "doc_id": d["doc_id"],
                      "split": d["split"], "label": "yes" if d["gt"]["discount"] is not None else "no",
                      "invoice": d["text"]})
        items.append({"item_id": f"claim-{d['doc_id']}", "task": "claim", "doc_id": d["doc_id"],
                      "split": d["split"], "label": d["claim"], "invoice": d["text"]})
    for p in build_pairs(docs):
        items.append({"task": "duplicate", **p})
    out = DATA / "decisions.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("wrote", len(items), "decision items to", out)
    for task in ("discount", "duplicate", "claim"):
        for split in ("dev", "test"):
            c = Counter(i["label"] for i in items if i["task"] == task and i["split"] == split)
            print(f"  {task:<10}{split:<5}", dict(c))
    print("  pair kinds:", dict(Counter(i["kind"] for i in items if i["task"] == "duplicate")))


if __name__ == "__main__":
    main()
