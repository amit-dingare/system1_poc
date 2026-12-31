"""Sample up to 20 test failures per model for the manual review (step 5).

    python -m bench.failures --model "gliformer spans" --dataset synthetic   # extraction
    python -m bench.failures --decision discount                             # Laya decisions
    python -m bench.failures --rvl gliformer                                 # labels only

Extraction and decisions print the truth next to the prediction (synthetic, CORD, DocILE: public
or synthetic data). RVL-CDIP prints labels, predictions, word counts and the low-text flag only:
its OCR text may contain personal data and is never printed (reviewing it would also send it to
a hosted model).
"""

from __future__ import annotations

import argparse
import random

from bench import baselines, docs, tuned
from bench.evaluate import EXTRACTORS, _cls_pred, _preds, decision_rows
from bench.score import SCALAR_FIELDS, norm, score_extraction_doc

N = 20


def extraction(label: str, dataset: str, split: str) -> None:
    model, job = EXTRACTORS[label]
    rows = docs.load(dataset, split)
    preds = ({r["id"]: r for r in baselines.run_regex(rows)} if model is None
             else (_preds(model, job, dataset) or {}))
    bad = []
    for d in rows:
        p = preds.get(d["doc_id"])
        s = score_extraction_doc(d, p)
        if not s.get("doc_all_correct", s["header_all_correct"]):
            bad.append((d, p, s))
    print(f"{label} on {dataset}/{split}: {len(bad)} of {len(rows)} documents not fully correct")
    for d, p, s in random.Random(0).sample(bad, min(N, len(bad))):
        print(f"\n## {d['doc_id']} ({d.get('layout', d.get('document_type', ''))}) status={s['status']}")
        if s["failed"]:
            print("   failure:", (p or {}).get("error") or (p or {}).get("incomplete_fields") or "missing")
            continue
        for f in SCALAR_FIELDS:
            if f"{f}__correct" in s and not s[f"{f}__correct"]:
                inv = " (invalid)" if f in ((p or {}).get("invalid_fields") or []) else ""
                print(f"   {f:<15} truth={d['gt'].get(f)!r:<32} pred={(p.get('fields') or {}).get(f)!r}{inv}")
        if "li__n_true" in s:
            print(f"   lines: true {s['li__n_true']} pred {s['li__n_pred']} fully correct {s['li__rows_fully_correct']}")


def decision(task: str, split: str) -> None:
    qid = tuned.LAYA_DECISION[task]
    variant = "_v2" if qid.endswith("_v2") else ""
    y, yp, probs, _ = decision_rows(task, qid.replace("_v2", ""), split, variant)
    items = docs.load("decisions", split, task=task)
    bad = [(it, t, p, pr) for it, t, p, pr in zip(items, y, yp, probs) if p != t]
    print(f"laya {qid} on {task}/{split}: {len(bad)} of {len(items)} wrong")
    for it, t, p, pr in random.Random(0).sample(bad, min(N, len(bad))):
        print(f"   {docs.item_id(it):<28} kind={it.get('kind', '-'):<16} truth={t:<18} pred={p} conf={pr.max():.2f}")


def rvl(model: str, split: str) -> None:
    rows = docs.load("rvl", split)
    recs = _preds(model, "doctype_flat", "rvl") or {}
    bad = [(r, _cls_pred(recs.get(r["doc_id"]))[0]) for r in rows]
    bad = [(r, p) for r, p in bad if p != r["label"]]
    print(f"{model} flat on rvl/{split}: {len(bad)} of {len(rows)} wrong (labels only)")
    for r, p in random.Random(0).sample(bad, min(N, len(bad))):
        print(f"   {r['doc_id']:<34} truth={r['label']:<24} pred={p or 'FAILED':<24} words={r['n_words']} low_text={r['low_text']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--dataset")
    ap.add_argument("--decision")
    ap.add_argument("--rvl")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    if a.decision:
        decision(a.decision, a.split)
    elif a.rvl:
        rvl(a.rvl, a.split)
    else:
        extraction(a.model, a.dataset, a.split)


if __name__ == "__main__":
    main()
