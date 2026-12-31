"""Score every cached model output for one split. Reads only the caches (no inference).

    python -m bench.evaluate --split dev           # tuning view, printed
    python -m bench.evaluate --split test --write  # results/test/*.json and per-document CSVs

Rules applied here:
- A run with no cached output for the split is reported as "not run". A document missing from a
  run that did happen counts as a failure, like crashes, truncation and invalid output.
- Thresholds (auto-accept) and temperatures (Laya calibration) are fit on dev and applied to the
  evaluated split.
- Per-document CSVs hold ids, labels, flags, scores and confidences only: no document text and no
  extracted values (RVL-CDIP may contain personal data; DocILE is licensed for research).
"""

from __future__ import annotations

import argparse
import csv
import json
from typing import Any

import numpy as np

from bench import baselines, cache, docs, prompts as P
from bench.config import PROJECT
from bench.score import (_mean, auto_accept, apply_temperature, bootstrap, classification_metrics, ece, fit_temperature,
                         score_extraction_doc, summarize_extraction, summarize_latency)

EXTRACTION_DATASETS = ("synthetic", "cord", "docile")
# label -> (cache model, job). Text and image runs are reported separately, never mixed.
EXTRACTORS = {
    "clairic-flash text": ("clairic-flash", "extract"),
    "clairic-flash text, all-text fields": ("clairic-flash", "extract_textual"),
    "clairic-flash image": ("clairic-flash", "extract_image"),
    "clairic-flash image, all-text fields": ("clairic-flash", "extract_image_textual"),
    "gliformer spans": ("gliformer", "extract"),
    "gliformer typed": ("gliformer", "extract_typed"),
    "regex baseline": (None, None),
    "claude opus 5.5 text": ("claude-opus-5-5", "extract"),
    "gpt-6.3-astra text": ("gpt-6.3-astra", "extract"),
    "gpt-6-luna text": ("gpt-6-luna", "extract"),
    "gemini-4-carbon text": ("gemini-4-carbon", "extract"),
    "gemini-3.5-flash-lite text": ("gemini-3.5-flash-lite", "extract"),
}
HOSTED_DECISION_MODELS = ["gpt-6.3-astra", "gpt-6-luna", "gemini-4-carbon", "gemini-3.5-flash-lite"]
# hosted System 1 models (bench/run_decisions.py, added 2026-12-31): Laya's questions and record format
DECISION_API_MODELS = ["gpt-6-luna-decisions", "gemini-decision-2"]
CLAUDE_DECISION_JOB = {"discount": "discount_v2", "duplicate": "duplicate_v2", "claim": "claim"}
# Budget: Clairic text mode ran on DocILE test for a fixed subset only, the first 100 test documents
# in the dataset's seeded order (chosen before any test result). All models are also scored on it.
DOCILE_TEXT_SUBSET = 100
SUBSET_ONLY = {"clairic-flash text", "clairic-flash text, all-text fields"}
DECISION_TASKS = {"discount": ["yes", "no"], "duplicate": ["yes", "no"], "claim": list(P.CLAIM_TYPES)}
# Laya question id -> mapping from its answer keys to labels
QMAP = {"noul": {"yes": "yes", "no": "no"}, "ab": {"A": "yes", "B": "no"}, "ba": {"A": "no", "B": "yes"}}
DOCTYPES = list(P.DOC_TYPES)
BINARY = ["invoice", "other"]


def _version(model: str, job: str) -> str:
    if model.startswith("claude"):
        from bench.run_claude import version  # Claude's instructions and effort are in its version
        return version(job)
    from bench.run_hosted import MODELS, version as hosted_version
    if model in MODELS:
        return hosted_version(model, job)
    return P.prompt_version(job)


COMPARISON_MODELS = {"claude-opus-5-5", *HOSTED_DECISION_MODELS, *DECISION_API_MODELS}


def incomplete_note(model: str | None, job: str, dataset: str, ids: list[str]) -> str | None:
    """A comparison model whose run is still partial (e.g. Gemini free-tier daily request limit) is reported
    as 'not run (incomplete)' with its count, not scored with the missing documents as failures."""
    if model not in COMPARISON_MODELS:
        return None
    preds = _preds(model, job, dataset) or {}
    have = sum(i in preds for i in ids)
    return None if have in (0, len(ids)) else f"incomplete: {have} of {len(ids)} answered so far"


def _preds(model: str, job: str, dataset: str) -> dict[str, dict] | None:
    recs = cache.load(cache.path(model, job, dataset, _version(model, job)))
    return recs or None


# ------------------------------------------------------------------------------ extraction

def extraction_rows(label: str, dataset: str, split: str, limit: int | None = None) -> list[dict] | None:
    rows = docs.load(dataset, split, limit)
    model, job = EXTRACTORS[label]
    if model is None:
        preds = {r["id"]: r for r in baselines.run_regex(rows)}
    else:
        preds = _preds(model, job, dataset)
        if preds is None or not any(r["doc_id"] in preds for r in rows):
            return None
    out = []
    for d in rows:
        p = preds.get(d["doc_id"])
        s = score_extraction_doc(d, p)
        s.update({"model": label, "dataset": dataset, "latency_s": (p or {}).get("latency_s")})
        out.append(s)
    return out


def evaluate_extraction(split: str, n_boot: int) -> tuple[dict, list[dict]]:
    results, csv_rows = {}, []
    blocks = [(d, d, None) for d in EXTRACTION_DATASETS]
    if split == "test":
        blocks.append(("docile", f"docile (test subset {DOCILE_TEXT_SUBSET})", DOCILE_TEXT_SUBSET))
    for dataset, block, limit in blocks:
        for label in EXTRACTORS:
            if split == "test" and dataset == "docile" and limit is None and label in SUBSET_ONLY:
                results[(label, block)] = {"not_run": True, "note": f"run on the {DOCILE_TEXT_SUBSET}-document subset only (budget)"}
                continue
            m, j = EXTRACTORS[label]
            note = incomplete_note(m, j, dataset, [d["doc_id"] for d in docs.load(dataset, split, limit)])
            if note:
                results[(label, block)] = {"not_run": True, "note": note}
                continue
            rows = extraction_rows(label, dataset, split, limit)
            if rows is None:
                results[(label, block)] = {"not_run": True}
                continue
            dev = rows if split == "dev" else (extraction_rows(label, dataset, "dev") or [])
            summary = summarize_extraction(rows, n_boot)
            summary["header_auto_accept"] = auto_accept(dev, rows, "header_conf", "header_all_correct", n_boot=n_boot)
            if "doc_conf" in rows[0]:
                summary["doc_auto_accept"] = auto_accept(dev, rows, "doc_conf", "doc_all_correct", n_boot=n_boot)
            summary["header_all_correct"] = bootstrap([r["header_all_correct"] for r in rows], _mean, n_boot)
            if "doc_all_correct" in rows[0]:
                summary["docs_all_correct"] = bootstrap([r["doc_all_correct"] for r in rows], _mean, n_boot)
            summary["invalid_fields"] = int(sum(r["n_invalid_fields"] for r in rows))
            summary["latency"] = summarize_latency(r["latency_s"] for r in rows)
            results[(label, block)] = summary
            if limit is None:
                csv_rows += rows
    return results, csv_rows


def peak_memory() -> dict:
    """Peak GPU memory and process RSS per local model, from the runners' _runs records."""
    import json as _json
    from bench.config import CACHE
    out = {}
    for model in ("laya", "gliformer", "jev-9b"):
        recs = [_json.loads(l) for f in (CACHE / "raw" / model / "_runs").glob("*.jsonl") for l in f.open()]
        if recs:
            out[model] = {"peak_gpu_gib": max(r["peak_gpu_gib"] for r in recs), "rss_gib": max(r["rss_gib"] for r in recs)}
    return out


# ------------------------------------------------------------------------------- decisions

def _laya_probs(answer: dict, qid: str, options: list[str]) -> np.ndarray:
    mapping = QMAP.get(qid, {o: o for o in options})
    p = {mapping[k]: v for k, v in answer["probs"].items() if k in mapping}
    return np.array([p.get(o, 0.0) for o in options])


def decision_rows(task: str, qid: str, split: str, variant: str = "", model: str = "laya",
                  job: str | None = None) -> tuple[list[str], list[str | None], np.ndarray, list] | None:
    items = docs.load("decisions", split, task=task)
    preds = _preds(model, job or task + variant, "decisions")
    if preds is None or not any(docs.item_id(i) in preds for i in items):
        return None
    options = DECISION_TASKS[task]
    y, yp, probs, lat = [], [], [], []
    for it in items:
        p = preds.get(docs.item_id(it)) or {}
        ans = p.get("answers") or {}
        # "both": the A/B question asked in both option orders, probabilities averaged (removes a
        # first-option preference); fails if either order is missing.
        parts = ["ab", "ba"] if qid == "both" else [qid]
        y.append(it["label"])
        lat.append(p.get("latency_s"))
        if p.get("status") != "ok" or any(ans.get(q) is None for q in parts):
            yp.append(None)
            probs.append(np.full(len(options), 1 / len(options)))
            continue
        pr = np.mean([_laya_probs(ans[q], q, options) for q in parts], axis=0)
        probs.append(pr)
        yp.append(options[int(pr.argmax())])
    return y, yp, np.array(probs), lat


def _calibrate(dev: tuple, target: tuple, options: list[str]) -> dict:
    y_dev, yp_dev, p_dev, _ = dev
    ok = [i for i, v in enumerate(yp_dev) if v is not None]
    idx_dev = np.array([options.index(y_dev[i]) for i in ok])
    t = fit_temperature(p_dev[ok], idx_dev)
    y, yp, p, _ = target
    okt = [i for i, v in enumerate(yp) if v is not None]
    idx = np.array([options.index(y[i]) for i in okt])
    return {"temperature": t, "ece_before": ece(p[okt], idx), "ece_after": ece(apply_temperature(p[okt], t), idx)}


def evaluate_decisions(split: str, n_boot: int) -> tuple[dict, list[dict]]:
    results, csv_rows = {}, []
    for task, options in DECISION_TASKS.items():
        dev_items = docs.load("decisions", "dev", task=task)
        items = docs.load("decisions", split, task=task)
        maj = baselines.majority([i["label"] for i in dev_items])
        results[(task, "majority baseline")] = classification_metrics(
            [i["label"] for i in items], [maj] * len(items), options, n_boot=n_boot,
            positive="yes" if "yes" in options else None)
        runs = [(q, v) for v in ("", "_v2") for q in ("noul", "ab", "ba", "both")] if task != "claim" else [("claim", "")]
        runs = [(f"laya {q}{v}", (q, v, "laya", None)) for q, v in runs]
        # JEV-9B (added 2026-12-30): Laya's questions, v2 wording only (the wording family Laya chose on dev)
        jev = [("noul", "_v2"), ("ab", "_v2"), ("ba", "_v2"), ("both", "_v2")] if task != "claim" else [("claim", "")]
        runs += [(f"{m} {q}{v}", (q, v, m, None)) for m in ("jev-9b", *DECISION_API_MODELS) for q, v in jev]
        runs.append(("claude opus 5.5", ("claude", "", "claude-opus-5-5", CLAUDE_DECISION_JOB[task])))
        # hosted OpenAI / Gemini runs share Claude's prompts and record format (answer key "claude")
        runs += [(m, ("claude", "", m, CLAUDE_DECISION_JOB[task])) for m in HOSTED_DECISION_MODELS]
        for name, (qid, variant, model, job) in runs:
            note = incomplete_note(model, job or task + variant, "decisions", [docs.item_id(i) for i in items])
            if note:
                results[(task, name)] = {"not_run": True, "note": note}
                continue
            got = decision_rows(task, qid, split, variant, model, job)
            if got is None:
                results[(task, name)] = {"not_run": True}
                continue
            y, yp, probs, lat = got
            m = classification_metrics(y, yp, options, probs=probs, n_boot=n_boot,
                                       positive="yes" if "yes" in options else None)
            dev_rows = decision_rows(task, qid, "dev", variant, model, job)
            if dev_rows is not None:
                m["calibration"] = _calibrate(dev_rows, got, options)
            m["latency"] = summarize_latency(lat)
            m["pred_counts"] = {o: sum(v == o for v in yp) for o in options}
            results[(task, name)] = m
            for it, t, p, pr in zip(items, y, yp, probs):
                csv_rows.append({"task": task, "model": name, "id": docs.item_id(it), "split": split,
                                 "label": t, "pred": p if p is not None else "FAILED",
                                 "confidence": float(pr.max()), "correct": p == t})
    return results, csv_rows


# -------------------------------------------------------------------------- classification

def _cls_pred(rec: dict | None, key: str = "doctype") -> tuple[str | None, dict | None]:
    if not rec or rec.get("status") != "ok":
        return None, None
    if "answers" in rec:  # Laya
        a = rec["answers"].get(key)
        return (a["pred"], a["probs"]) if a else (None, None)
    return rec.get("pred"), rec.get("probs")  # GLiFormer


def _p_invoice(recs: dict, rows: list[dict]) -> list[float | None]:
    out = []
    for r in rows:
        _, probs = _cls_pred(recs.get(r["doc_id"]))
        out.append(None if probs is None else float(probs.get("invoice", 0.0)))
    return out


def _best_cut(p: list[float | None], truth: list[str]) -> float:
    """P(invoice) cut-off with the best invoice F1 on dev (ties: the higher cut-off)."""
    best = (-1.0, 1.0)
    for t in sorted({x for x in p if x is not None}, reverse=True):
        tp = sum(1 for x, y in zip(p, truth) if x is not None and x >= t and y == "invoice")
        fp = sum(1 for x, y in zip(p, truth) if x is not None and x >= t and y != "invoice")
        fn = sum(1 for x, y in zip(p, truth) if (x is None or x < t) and y == "invoice")
        f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f > best[0]:
            best = (f, t)
    return best[1]


def _cut(p: list[float | None], t: float) -> list[str | None]:
    return [None if x is None else ("invoice" if x >= t else "other") for x in p]


def two_step(model: str, rows: list[dict]) -> dict[str, str | None] | None:
    if not P.DOC_GROUPS:
        return None
    groups = _preds(model, "doctype_group", "rvl")
    if groups is None:
        return None
    out = {}
    for r in rows:
        g, _ = _cls_pred(groups.get(r["doc_id"]), "group")
        if g is None:
            out[r["doc_id"]] = None
            continue
        types = P.DOC_GROUPS[g]
        if len(types) == 1:
            out[r["doc_id"]] = types[0]
            continue
        within = _preds(model, f"doctype_within__{g}", "rvl") or {}
        out[r["doc_id"]] = _cls_pred(within.get(r["doc_id"]))[0]
    return out


def evaluate_classification(split: str, n_boot: int) -> tuple[dict, list[dict]]:
    rows = docs.load("rvl", split)
    train, dev = docs.load("rvl", "train"), docs.load("rvl", "dev")
    y = [r["label"] for r in rows]
    yb = ["invoice" if t == "invoice" else "other" for t in y]
    low = [r["low_text"] for r in rows]
    preds: dict[tuple[str, str], list[str | None]] = {}

    maj = baselines.majority([r["label"] for r in train])
    preds[("flat", "majority baseline")] = [maj] * len(rows)
    preds[("binary", "majority baseline")] = ["other"] * len(rows)
    tf = baselines.tfidf_fit_predict([r["text"] for r in train], [r["label"] for r in train],
                                     [r["text"] for r in dev], [r["label"] for r in dev],
                                     [r["text"] for r in rows], DOCTYPES)
    tf_pred = tf["test_pred"] if split != "dev" else tf["dev_pred"]
    preds[("flat", "tfidf + logreg")] = list(tf_pred)
    preds[("binary", "tfidf + logreg")] = ["invoice" if p == "invoice" else "other" for p in tf_pred]
    inv = DOCTYPES.index("invoice")
    dev_truth = ["invoice" if r["label"] == "invoice" else "other" for r in dev]
    cuts: dict[str, float] = {}
    cuts["tfidf + logreg"] = _best_cut(list(tf["dev_probs"][:, inv]), dev_truth)
    p_split = tf["dev_probs"][:, inv] if split == "dev" else tf["test_probs"][:, inv]
    preds[("binary, dev cut-off", "tfidf + logreg")] = _cut(list(p_split), cuts["tfidf + logreg"])
    lat: dict[tuple[str, str], dict] = {}
    for model in ("laya", "gliformer", "jev-9b", *DECISION_API_MODELS):
        for job, kind in (("doctype_flat", "flat"), ("doctype_binary", "binary")):
            recs = _preds(model, job, "rvl")
            if recs is None or not any(r["doc_id"] in recs for r in rows):
                preds[(kind, model)] = "not run"
                continue
            if model in DECISION_API_MODELS:  # hosted: a partial run is "not run", never scored
                have = sum(r["doc_id"] in recs for r in rows)
                if have < len(rows):
                    preds[(kind, model)] = f"not run: {have} of {len(rows)} pages answered"
                    continue
                lat[(kind, model)] = summarize_latency(recs[r["doc_id"]].get("latency_s") for r in rows)
            preds[(kind, model)] = [_cls_pred(recs.get(r["doc_id"]))[0] for r in rows]
            if kind == "binary":  # P(invoice) cut-off chosen on dev for the best invoice F1
                cuts[model] = _best_cut(_p_invoice(recs, dev), dev_truth)
                preds[("binary, dev cut-off", model)] = _cut(_p_invoice(recs, rows), cuts[model])
        ts = two_step(model, rows)
        preds[("two-step", model)] = [ts.get(r["doc_id"]) for r in rows] if ts else "not run"
        if ts:
            preds[("two-step binary", model)] = [None if p is None else ("invoice" if p == "invoice" else "other")
                                                 for p in preds[("two-step", model)]]
    # Hosted comparison models (approved for RVL-CDIP on 2026-12-30, SSNs masked): direct answers only.
    # No dev run, so no dev cut-off and no two-step. A partial run is "not run", never scored.
    for name, model in [("claude opus 5.5", "claude-opus-5-5")] + [(m, m) for m in HOSTED_DECISION_MODELS]:
        for job, kind in (("doctype_flat", "flat"), ("doctype_binary", "binary")):
            recs = _preds(model, job, "rvl") or {}
            if not all(r["doc_id"] in recs for r in rows):
                have = sum(r["doc_id"] in recs for r in rows)
                preds[(kind, name)] = f"not run: {have} of {len(rows)} pages answered" if have else "not run"
                continue
            preds[(kind, name)] = [_cls_pred(recs[r["doc_id"]])[0] for r in rows]
            lat[(kind, name)] = summarize_latency(recs[r["doc_id"]].get("latency_s") for r in rows)
    results, csv_rows = {}, []
    for (kind, model), yp in preds.items():
        if isinstance(yp, str):
            results[(kind, model)] = {"not_run": True, "note": yp.partition(": ")[2] or None}
            continue
        binary = "binary" in kind
        truth, options = (yb, BINARY) if binary else (y, DOCTYPES)
        m = classification_metrics(truth, yp, options, n_boot=n_boot, positive="invoice" if binary else None)
        if (kind, model) in lat:
            m["latency"] = lat[(kind, model)]
        keep = [i for i, lt in enumerate(low) if not lt]
        m["without_low_text"] = {k: v for k, v in classification_metrics(
            [truth[i] for i in keep], [yp[i] for i in keep], options, n_boot=n_boot,
            positive="invoice" if binary else None).items() if k in ("n", "accuracy", "macro_f1", "precision", "recall")}
        results[(kind, model)] = m
        for r, t, p in zip(rows, truth, yp):
            csv_rows.append({"run": kind, "model": model, "id": r["doc_id"], "split": split, "label": t,
                             "pred": p if p is not None else "FAILED", "correct": p == t, "low_text": r["low_text"]})
    results[("info", "binary cut-offs (dev)")] = cuts
    results[("info", "tfidf C")] = {"C": tf.get("C"), "dev_macro_f1": tf.get("dev_macro_f1")}
    results[("info", "low_text_pages")] = {"n": int(sum(low)), "of": len(rows)}
    return results, csv_rows


# ---------------------------------------------------------------------------------- output

def _fmt(ci) -> str:
    if ci is None:
        return "-"
    p, lo, hi = ci
    return "nan" if p != p else f"{p:.2f} [{lo:.2f}, {hi:.2f}]"


def print_extraction(res: dict) -> None:
    for block in dict.fromkeys(b for _, b in res):
        print(f"\n=== extraction: {block}")
        for label in EXTRACTORS:
            s = res[(label, block)]
            if s.get("not_run"):
                print(f"  {label:<38} not run {s.get('note', '')}")
                continue
            fields = [k for k in s if isinstance(s[k], dict) and "exact" in s[k]]
            exact = " ".join(f"{k[:8]}={s[k]['exact'][0]:.2f}" for k in fields)
            ff = [s[k]["false_fill"][0] for k in fields if s[k]["false_fill"]]
            aa = s["header_auto_accept"]
            aa_txt = (f"thr {aa['threshold']:.3f} cov {aa['coverage'][0]:.2f} prec {aa['precision'][0]:.2f}"
                      if aa.get("threshold") is not None else aa.get("note", ""))
            print(f"  {label:<38} n={s['n_docs']} fail={s['failures']} invalid={s['invalid_fields']} | "
                  f"header all correct {_fmt(s['header_all_correct'])} | docs all correct {_fmt(s.get('docs_all_correct'))}")
            print(f"  {'':<38} {exact}")
            print(f"  {'':<38} false-fill mean={np.mean(ff) if ff else float('nan'):.2f} | rows fully correct "
                  f"{_fmt(s.get('line_rows_fully_correct'))} | header auto-accept: {aa_txt} | "
                  f"median {s['latency']['median_s']:.2f}s")


def print_decisions(res: dict) -> None:
    print("\n=== decisions")
    for (task, model), m in res.items():
        if m.get("not_run"):
            print(f"  {task:<10} {model:<20} not run")
            continue
        extra = ""
        if "calibration" in m:
            c = m["calibration"]
            extra = f" | ECE {c['ece_before']:.2f} -> {c['ece_after']:.2f} (T={c['temperature']:.2f}) | preds {m['pred_counts']}"
        pr = f" P {_fmt(m['precision'])} R {_fmt(m['recall'])}" if "precision" in m else ""
        print(f"  {task:<10} {model:<20} acc {_fmt(m['accuracy'])} macroF1 {_fmt(m['macro_f1'])}{pr} fail={m['failures']}{extra}")


def print_classification(res: dict) -> None:
    print("\n=== document classification (RVL-CDIP)")
    for (kind, model), m in res.items():
        if kind == "info":
            print(f"  {model}: {m}")
            continue
        if m.get("not_run"):
            print(f"  {kind:<16} {model:<18} not run")
            continue
        pr = f" P {_fmt(m['precision'])} R {_fmt(m['recall'])}" if "precision" in m else ""
        w = m["without_low_text"]
        print(f"  {kind:<16} {model:<18} acc {_fmt(m['accuracy'])} macroF1 {_fmt(m['macro_f1'])}{pr} fail={m['failures']}"
              f" | without low-text: acc {w['accuracy'][0]:.2f} macroF1 {w['macro_f1'][0]:.2f}")


def _jsonable(res: dict) -> dict:
    return {" | ".join(k): v for k, v in res.items()}


def write_csv(path, rows: list[dict]) -> None:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "dataset", "task", "run", "id"), k))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--only", choices=["extraction", "decisions", "classification"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out_dir = PROJECT / "results" / args.split
    for name, fn, show in (("extraction", evaluate_extraction, print_extraction),
                           ("decisions", evaluate_decisions, print_decisions),
                           ("classification", evaluate_classification, print_classification)):
        if args.only and args.only != name:
            continue
        res, rows = fn(args.split, args.n_boot)
        show(res)
        if name == "extraction":
            res[("info", "peak memory")] = peak_memory()
            print("\npeak memory:", res[("info", "peak memory")])
        if args.write:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{name}.json").write_text(json.dumps(_jsonable(res), indent=1, default=float))
            write_csv(out_dir / f"{name}_per_document.csv", rows)


if __name__ == "__main__":
    main()
