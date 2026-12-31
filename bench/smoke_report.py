"""Write results/smoke.md: inputs, raw outputs and scores for 5 documents per job.

RVL-CDIP rows show only id, label, prediction and score: never OCR text (privacy rule).
"""

from __future__ import annotations

import json
from pathlib import Path

from . import cache, docs, prompts as P
from .baselines import majority, regex_extract, tfidf_fit_predict
from .config import RESULTS
from .score import score_extraction_doc

V = P.prompt_version  # per job


def _fmt(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, default=str)


def extraction_section(model: str, job: str, dataset: str, rows: list[dict], preds: dict) -> list[str]:
    out = [f"### {model} / {job} / {dataset}", ""]
    if not preds:
        return out + ["not run", ""]
    for d in rows:
        p = preds.get(d["doc_id"])
        s = score_extraction_doc(d, p)
        fields = [k.split("__")[0] for k in s if k.endswith("__correct")]
        wrong = [f for f in fields if not s[f"{f}__correct"]]
        line = (f"rows fully correct {s.get('li__rows_fully_correct')}/{s.get('li__row_union')} (true rows {s.get('li__n_true')}, "
                f"predicted {s.get('li__n_pred')})") if "li__n_true" in s else ""
        out += [f"**{d['doc_id']}**: status `{s['status']}`, fields correct {len(fields) - len(wrong)}/{len(fields)}"
                + (f" (wrong: {', '.join(wrong)})" if wrong else "") + f"; {line}; header conf {s['header_conf']}", ""]
        raw = {k: v for k, v in (p or {}).items() if k not in ("raw",)}
        out += ["<details><summary>raw output</summary>", "", "```json", _fmt(raw)[:6000], "```", "</details>", ""]
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    md = ["# Smoke test: 5 documents per job", "", f"Prompt versions are per job (bench/prompts.py). Inputs are shown once per dataset; "
          "RVL-CDIP shows labels, predictions and scores only.", ""]
    for dataset in ("synthetic", "cord", "docile"):
        rows = docs.load(dataset, "dev", 5)
        md += [f"## Extraction inputs: {dataset}", ""]
        for d in rows:
            md += [f"<details><summary>{d['doc_id']} ({d.get('layout', 'receipt')}, locale {d['locale']})</summary>", "",
                   "```text", d["text"].rstrip(), "```", "", "ground truth:", "```json", _fmt(d["gt"]), "```", "</details>", ""]
        regex = {d["doc_id"]: {"id": d["doc_id"], "status": "ok", **regex_extract(d["text"])} for d in rows}
        md += extraction_section("regex", "extract", dataset, rows, regex)
        for model, job in (("gliformer", "extract"), ("clairic-flash", "extract"), ("clairic-flash", "extract_image")):
            md += extraction_section(model, job, dataset, rows, cache.load(cache.path(model, job, dataset, V(job))))

    md += ["## Decisions (Laya)", ""]
    for task in ("discount", "duplicate", "claim"):
        items = docs.load("decisions", "dev", 5, task=task)
        preds = cache.load(cache.path("laya", task, "decisions", V(task)))
        dev_all = docs.load("decisions", "dev", task=task)
        maj = majority([i["label"] for i in dev_all])
        md += [f"### {task}", "", f"majority-class baseline (from dev labels): `{maj}`", "",
               "| item | label | " + " | ".join(["question", "pred", "probabilities"]) + " | status |", "|---|---|---|---|---|---|"]
        for it in items:
            p = preds.get(it["item_id"], {})
            for qid, a in (p.get("answers") or {}).items():
                truth = it["label"] if qid != "ab" else {"yes": "A", "no": "B"}[it["label"]]
                mark = "ok" if a["pred"] == truth else "WRONG"
                md.append(f"| {it['item_id']} | {it['label']} | {qid} | {a['pred']} ({mark}) | "
                          f"{json.dumps({k: round(v, 3) for k, v in a['probs'].items()})} | {p.get('status')} |")
            if not p:
                md.append(f"| {it['item_id']} | {it['label']} | - | not run | - | - |")
        md += ["", "<details><summary>inputs</summary>", ""]
        for it in items:
            body = it.get("invoice") or f"--- invoice_a ---\n{it['invoice_a']}\n--- invoice_b ---\n{it['invoice_b']}"
            md += [f"{it['item_id']} ({it.get('kind', it['label'])})", "```text", body.rstrip(), "```"]
        md += ["</details>", ""]

    md += ["## Document classification: RVL-CDIP (labels, predictions and scores only)", ""]
    rvl = docs.load("rvl", "dev", 5)
    train = docs.load("rvl", "train")
    dev_all = docs.load("rvl", "dev")
    opts = list(P.DOC_TYPES)
    tf = tfidf_fit_predict([d["text"] for d in train], [d["label"] for d in train],
                           [d["text"] for d in dev_all], [d["label"] for d in dev_all], [d["text"] for d in rvl], opts)
    tf_pred = dict(zip([d["doc_id"] for d in rvl], tf["test_pred"]))
    maj = majority([d["label"] for d in train])
    for job in ("doctype_flat", "doctype_binary"):
        lp = cache.load(cache.path("laya", job, "rvl", V(job)))
        gp = cache.load(cache.path("gliformer", job, "rvl", V(job)))
        md += [f"### {job}", "", "| page | label | low text | Laya | GLiFormer | TF-IDF | majority |", "|---|---|---|---|---|---|---|"]
        for d in rvl:
            truth = d["label"] if job == "doctype_flat" else ("invoice" if d["label"] == "invoice" else "other")

            def show(p):
                if not p:
                    return "not run"
                if p.get("status") != "ok":
                    return f"FAILED ({p.get('status')})"
                if "answers" in p:  # Laya: one question per call
                    p = next(iter(p["answers"].values()))
                mark = "ok" if p["pred"] == truth else "wrong"
                return f"{p['pred']} {max(p['probs'].values()):.2f} ({mark})"
            t = tf_pred[d["doc_id"]] if job == "doctype_flat" else ("invoice" if tf_pred[d["doc_id"]] == "invoice" else "other")
            m = maj if job == "doctype_flat" else "other"
            md.append(f"| {d['doc_id']} | {truth} | {d['low_text']} | {show(lp.get(d['doc_id']))} | {show(gp.get(d['doc_id']))} | "
                      f"{t} ({'ok' if t == truth else 'wrong'}) | {m} ({'ok' if m == truth else 'wrong'}) |")
        md.append("")
    md += [f"TF-IDF: C chosen on dev = {tf['C']}, dev macro-F1 = {tf['dev_macro_f1']:.3f} (trained on {len(train)} train pages).", ""]
    path = RESULTS / "smoke.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
