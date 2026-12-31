"""Render results/<split>/*.json (from bench.evaluate --write) as results/<split>/metrics.md:
every option that ran, with 95% bootstrap intervals (resampled by document).

    python -m bench.tables --split test
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from bench import cache, prompts as P
from bench.config import PROJECT
from bench.score import SCALAR_FIELDS, summarize_latency

COLS = ("description", "quantity", "unit_price", "line_amount")


def ci(x, digits: int = 2) -> str:
    if x is None:
        return "-"
    p, lo, hi = x
    if p != p:
        return "n/a"
    return f"{p:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def pt(x) -> str:
    return "-" if x is None or x[0] != x[0] else f"{x[0]:.2f}"


def auto(a: dict | None) -> str:
    if not a:
        return "-"
    if not a.get("usable_confidence"):
        return "no usable confidence"
    if a.get("threshold") is None:
        return "no dev threshold reaches 98%"
    return f"cov {ci(a['coverage'])}, prec {ci(a['precision'])} (t={a['threshold']:.3f})"


def extraction(res: dict) -> list[str]:
    md = ["## Extraction", "",
          "Exact match after normalizing dates, currency and numbers. *Header all correct*: every labeled "
          "header field right. *Docs fully correct*: header and every line item right. *Rows fully correct*: "
          "share of matched-or-unmatched rows (union) with every column right. Failures (crash, truncation, "
          "invalid output, missing) count as wrong. Auto-accept: threshold chosen on dev for 98% precision, "
          "coverage and precision measured on this split.", ""]
    blocks = list(dict.fromkeys(k.split(" | ")[1] for k in res if not k.startswith("info")))
    for block in blocks:
        rows = [(k.split(" | ")[0], v) for k, v in res.items() if k.endswith(f" | {block}")]
        md += [f"### {block}", "",
               "| option | n | failures | invalid fields | header all correct | docs fully correct | rows fully correct | mean false fill | header auto-accept | median / p95 s |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for label, s in rows:
            if s.get("not_run"):
                md.append(f"| {label} | not run{': ' + s['note'] if s.get('note') else ''} |||||||||")
                continue
            ff = [s[f]["false_fill"][0] for f in SCALAR_FIELDS if f in s and s[f].get("false_fill")]
            lat = s["latency"]
            md.append(f"| {label} | {s['n_docs']} | {s['failures']} | {s['invalid_fields']} | {ci(s['header_all_correct'])} | "
                      f"{ci(s.get('docs_all_correct'))} | {ci(s.get('line_rows_fully_correct'))} | "
                      f"{np.mean(ff):.2f} | {auto(s.get('header_auto_accept'))} | {lat['median_s']:.2f} / {lat['p95_s']:.2f} |")
        ran = [(l, s) for l, s in rows if not s.get("not_run")]
        if not ran:
            continue
        fields = [f for f in SCALAR_FIELDS if f in ran[0][1]]
        md += ["", "Per field: exact match on documents where the field is present (n present) / false-fill "
               "rate where it is absent (n absent).", "",
               "| option | " + " | ".join(fields) + " |", "|---|" + "---|" * len(fields)]
        md.append("| n present / absent | " + " | ".join(f"{ran[0][1][f]['n_present']} / {ran[0][1][f]['n_absent']}" for f in fields) + " |")
        for label, s in ran:
            md.append(f"| {label} | " + " | ".join(
                f"{pt(s[f]['exact'])} / {pt(s[f]['false_fill'])}" for f in fields) + " |")
        if "line_rows_fully_correct" in ran[0][1]:
            md += ["", "Line items: F1 per column after one-to-one row matching, and share of documents with all rows right.", "",
                   "| option | " + " | ".join(COLS) + " | docs all rows right |", "|---|" + "---|" * (len(COLS) + 1)]
            for label, s in ran:
                md.append(f"| {label} | " + " | ".join(ci(s.get(f"line_f1_{c}")) for c in COLS) +
                          f" | {ci(s.get('docs_lines_all_correct'))} |")
        md.append("")
    if "info | peak memory" in res:
        md += [f"Peak memory on this machine (local models): {res['info | peak memory']}", ""]
    return md


def decisions(res: dict) -> list[str]:
    md = ["## Decisions (synthetic invoices)", "",
          "Question ids: `noul` yes/no; `ab` two options with A = yes; `ba` the same options with A = no; "
          "`both` ab and ba probabilities averaged. `_v2` = the evidence-based wording. ECE: top-label "
          "calibration error before -> after temperature scaling fit on dev (T). Chosen on dev "
          "(bench/tuned.py): Laya discount `ab_v2`, duplicate `ba_v2`, claim `claim`; JEV-9B discount and "
          "duplicate `both_v2`, claim `claim`; gpt-6-luna-decisions discount `both_v2`, duplicate `noul_v2`, claim "
          "`claim`; gemini-decision-2 discount and duplicate `both_v2`, claim `claim`.", ""]
    for task in ("discount", "duplicate", "claim"):
        rows = [(k.split(" | ")[1], v) for k, v in res.items() if k.startswith(task + " | ")]
        yes = task != "claim"
        md += [f"### {task}", "", "| option | accuracy | macro F1 | " + ("precision (yes) | recall (yes) | " if yes else "")
               + "ECE before -> after (T) | predictions |", "|---|---|---|" + ("---|---|" if yes else "") + "---|---|"]
        for label, m in rows:
            if m.get("not_run"):
                md.append(f"| {label} | not run |||||")
                continue
            cal = m.get("calibration")
            cal_s = f"{cal['ece_before']:.2f} -> {cal['ece_after']:.2f} ({cal['temperature']:.2f})" if cal else "-"
            pr = f"{ci(m['precision'])} | {ci(m['recall'])} | " if yes else ""
            md.append(f"| {label} | {ci(m['accuracy'])} | {ci(m['macro_f1'])} | {pr}{cal_s} | {m.get('pred_counts', '-')} |")
        md.append("")
    return md


def classification(res: dict) -> list[str]:
    md = ["## Document classification (RVL-CDIP, OCR text)", "",
          "Runs: `flat` 16 types in one question; `two-step` group (defined on dev) then type; `binary` invoice "
          "vs everything else (1 invoice in 16 pages); `binary, dev cut-off` P(invoice) cut-off chosen on dev "
          "for the best invoice F1; `two-step binary` the two-step type mapped to invoice/other. Hosted models "
          "(added 2026-12-30, Social Security numbers masked first) ran on test only, one direct answer per "
          "question. The hosted System 1 APIs (gpt-6-luna-decisions, gemini-decision-2; added 2026-12-31, same "
          "masking) also ran on dev, so they have a dev cut-off. Clairic: not run.", "",
          "| run | model | accuracy | macro F1 | invoice precision | invoice recall | failures | without low-text pages: accuracy / macro F1 |",
          "|---|---|---|---|---|---|---|---|"]
    flat = {}
    for k, m in res.items():
        kind, model = k.split(" | ")
        if kind == "info":
            continue
        if m.get("not_run"):
            md.append(f"| {kind} | {model} | not run{': ' + m['note'] if m.get('note') else ''} |||||||")
            continue
        w = m["without_low_text"]
        md.append(f"| {kind} | {model} | {ci(m['accuracy'])} | {ci(m['macro_f1'])} | {ci(m.get('precision'))} | "
                  f"{ci(m.get('recall'))} | {m['failures']} | {pt(w['accuracy'])} / {pt(w['macro_f1'])} |")
        if kind in ("flat", "two-step"):
            flat[f"{model} ({kind})"] = m["f1_per_class"]
    info = {k.split(" | ")[1]: v for k, v in res.items() if k.startswith("info")}
    md += ["", f"Low-text pages (< 10 OCR words): {info.get('low_text_pages')}. TF-IDF: {info.get('tfidf C')}. "
           f"Binary cut-offs chosen on dev: {info.get('binary cut-offs (dev)')}.", "",
           "F1 per type:", "", "| type | " + " | ".join(flat) + " |", "|---|" + "---|" * len(flat)]
    for t in P.DOC_TYPES:
        md.append(f"| {t} | " + " | ".join(f"{flat[m][t]:.2f}" for m in flat) + " |")
    for k, m in res.items():
        if k in ("flat | claude opus 5.5", "flat | gpt-6.3-astra", "flat | gpt-6-luna", "flat | gemini-4-carbon",
                 "flat | gemini-3.5-flash-lite", "flat | laya", "flat | gliformer", "flat | jev-9b", "flat | gpt-6-luna-decisions",
                 "flat | gemini-decision-2", "flat | tfidf + logreg") and not m.get("not_run"):
            labels, mat = m["confusion"]["labels"], np.array(m["confusion"]["matrix"])
            off = [(mat[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j]
            top = ", ".join(f"{a}->{b} ({n})" for n, a, b in sorted(off, reverse=True)[:6])
            md += ["", f"Most common confusions, {k}: {top}"]
    md.append("")
    return md


def speed(split: str) -> list[str]:
    from bench import docs
    md = ["## Speed (this machine, after warm-up)", "", "| model | job | median s | p95 s |", "|---|---|---|---|"]
    jobs = [("laya", "discount_v2", "decisions"), ("laya", "duplicate_v2", "decisions"), ("laya", "claim", "decisions"),
            ("laya", "doctype_flat", "rvl"), ("gliformer", "doctype_flat", "rvl"), ("gliformer", "extract", "synthetic"),
            ("gliformer", "extract", "cord"), ("gliformer", "extract", "docile"),
            ("jev-9b", "discount_v2", "decisions"), ("jev-9b", "duplicate_v2", "decisions"), ("jev-9b", "claim", "decisions"),
            ("jev-9b", "doctype_flat", "rvl"), ("jev-9b", "doctype_binary", "rvl")]
    jobs += [(m, j, "rvl" if j.startswith("doctype") else "decisions") for m in ("gpt-6-luna-decisions", "gemini-decision-2")
             for j in ("discount_v2", "duplicate_v2", "claim", "doctype_flat", "doctype_binary")]
    for model, job, ds in jobs:
        recs = cache.load(cache.path(model, job, ds, P.prompt_version(job)))
        name = "decisions" if ds == "decisions" else ds
        ids = {docs.item_id(r) for r in docs.load(name, split, task=job.replace("_v2", "") if ds == "decisions" else None)}
        lat = summarize_latency(r.get("latency_s") for k, r in recs.items() if k in ids)
        md.append(f"| {model} | {job} ({ds}) | {lat['median_s']:.3f} | {lat['p95_s']:.3f} |")
    md += ["", "gpt-6-luna-decisions and gemini-decision-2 are hosted; their times include the network.", "JEV-9B latency is with part of the model in CPU RAM (its bf16 weights do not fit the 12 GB GPU).",
           "GLiFormer extraction latency is the 4-threshold confidence sweep divided by 4 (about one call).",
           "Clairic latencies (hosted, Workers AI) are in the extraction tables.", ""]
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    d = PROJECT / "results" / a.split
    md = [f"# Metrics: {a.split} split, every option", "",
          "Generated by `python -m bench.tables` from results/" + a.split + "/*.json. Intervals: 95% bootstrap, "
          "2,000 resamples by document.", ""]
    for name, fn in (("extraction", extraction), ("decisions", decisions), ("classification", classification)):
        f = d / f"{name}.json"
        md += fn(json.loads(f.read_text())) if f.exists() else [f"## {name}", "", "not scored yet", ""]
    md += speed(a.split)
    (d / "metrics.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", d / "metrics.md")


if __name__ == "__main__":
    main()
