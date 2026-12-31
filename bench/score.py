"""Scoring from cached raw outputs. No inference happens here, so scoring can be rerun freely.

Prediction records (one JSON line per document or item) look like:
  {"id": ..., "status": "ok" | "error" | "invalid" | "truncated", "latency_s": float,
   "fields": {name: value or None}, "conf": {name: float}, "line_items": [ {...} ] | None,
   "line_conf": float | None, "probs": {option: p}, "pred": option}
Any status other than "ok" is a failure. Failures are kept: they score as wrong, never dropped.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .linematch import COLUMNS, f1, score_line_items
from .normalize import normalize_discount, normalize_field

SCALAR_FIELDS = ("invoice_number", "invoice_date", "due_date", "po_number", "vendor_name", "currency",
                 "subtotal", "tax", "discount", "total")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def norm(name: str, value: Any, locale: str) -> Any:
    return normalize_discount(value, locale) if name == "discount" else normalize_field(name, value, locale)


# ------------------------------------------------------------------------------- extraction

def score_extraction_doc(doc: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    """Per-document scores. A missing prediction is a failure (status 'missing')."""
    locale = doc["locale"]
    status = (pred or {}).get("status", "missing")
    failed = status != "ok"
    fields = (pred or {}).get("fields") or {}
    conf = (pred or {}).get("conf") or {}
    invalid = set((pred or {}).get("invalid_fields") or [])  # fields the model returned as invalid output
    row: dict[str, Any] = {"id": doc["doc_id"], "split": doc["split"], "status": status, "failed": failed,
                           "n_invalid_fields": len(invalid)}
    all_ok, confs, conf_missing = not failed, [], False
    for name in SCALAR_FIELDS:
        if name not in doc["labeled_fields"]:
            continue
        truth = norm(name, doc["gt"].get(name), locale)
        guess = None if failed else norm(name, fields.get(name), locale)
        present = truth is not None
        # DocILE: a value printed in several places has several annotated occurrences; any one counts.
        alternatives = {norm(name, v, locale) for v in (doc["gt"].get("_alternatives") or {}).get(name, [])}
        bad = failed or name in invalid  # an invalid field is wrong even when the truth is empty
        correct = (not bad) and (guess == truth or (guess is not None and guess in alternatives))
        row[f"{name}__present"] = present
        row[f"{name}__correct"] = correct
        row[f"{name}__filled"] = (not failed) and (guess is not None or name in invalid)
        all_ok &= correct
        c = 0.0 if name in invalid else conf.get(name)
        if c is not None:
            confs.append(float(c))
        elif guess is not None:
            conf_missing = True  # a returned value without a score: no usable document confidence
    row["header_all_correct"] = all_ok
    # Document confidence = the lowest field confidence. Every returned value needs a score;
    # an empty answer may lack one (GLiFormer scores only the spans it returns).
    row["header_conf"] = None if (failed or conf_missing or not confs) else min(confs)
    if "line_items" in doc["labeled_fields"]:
        li = score_line_items(doc["gt"]["line_items"], None if failed else (pred or {}).get("line_items"), locale)
        row.update({f"li__{k}": v for k, v in li.items()})
        row["lines_all_correct"] = (not failed) and li["rows_fully_correct"] == li["row_union"] == li["n_true"]
        lc = (pred or {}).get("line_conf")
        row["doc_conf"] = (min(row["header_conf"], lc) if (row["header_conf"] is not None and lc is not None)
                           else None)
        row["doc_all_correct"] = all_ok and row["lines_all_correct"]
    return row


def bootstrap(values: Sequence[Any], stat: Callable[[Sequence[Any]], float], n: int = 2000,
              seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval, resampling units (documents) with replacement."""
    values = list(values)
    point = stat(values)
    if not values:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    stats = [stat([values[i] for i in row]) for row in idx]
    stats = [s for s in stats if not (isinstance(s, float) and math.isnan(s))]
    if not stats:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


def summarize_extraction(rows: list[dict[str, Any]], n_boot: int = 2000) -> dict[str, Any]:
    out: dict[str, Any] = {"n_docs": len(rows), "failures": sum(r["failed"] for r in rows)}
    for name in SCALAR_FIELDS:
        if f"{name}__present" not in (rows[0] if rows else {}):
            continue
        present = [r[f"{name}__correct"] for r in rows if r[f"{name}__present"]]
        absent = [r[f"{name}__filled"] for r in rows if not r[f"{name}__present"]]
        out[name] = {"n_present": len(present), "exact": bootstrap(present, _mean, n_boot),
                     "n_absent": len(absent), "false_fill": bootstrap(absent, _mean, n_boot) if absent else None}
    if rows and "li__n_true" in rows[0]:
        def row_share(rs):
            union = sum(r["li__row_union"] for r in rs)
            return sum(r["li__rows_fully_correct"] for r in rs) / union if union else float("nan")
        out["line_rows_fully_correct"] = bootstrap(rows, row_share, n_boot)
        for c in COLUMNS:
            def col_f1(rs, c=c):
                return f1(sum(r[f"li__{c}_tp"] for r in rs), sum(r[f"li__{c}_pred"] for r in rs),
                          sum(r[f"li__{c}_true"] for r in rs))[2]
            if sum(r[f"li__{c}_true"] for r in rows):
                out[f"line_f1_{c}"] = bootstrap(rows, col_f1, n_boot)
        out["docs_lines_all_correct"] = bootstrap([r["lines_all_correct"] for r in rows], _mean, n_boot)
    return out


# ---------------------------------------------------------------------------- auto-accept

def pick_threshold(conf: Sequence[float | None], correct: Sequence[bool], target: float = 0.98,
                   min_accepted: int = 5) -> float | None:
    """Lowest threshold whose accepted set (conf >= t) reaches the target precision on dev."""
    pairs = [(c, ok) for c, ok in zip(conf, correct) if c is not None]
    if not pairs:
        return None
    best = None
    for t in sorted({c for c, _ in pairs}, reverse=True):
        accepted = [ok for c, ok in pairs if c >= t]
        if len(accepted) >= min_accepted and sum(accepted) / len(accepted) >= target:
            best = t
    return best


def auto_accept(dev: list[dict[str, Any]], test: list[dict[str, Any]], conf_key: str, ok_key: str,
                target: float = 0.98, n_boot: int = 2000) -> dict[str, Any]:
    if not any(r.get(conf_key) is not None for r in dev + test):
        return {"usable_confidence": False, "note": "model gives no usable confidence"}
    t = pick_threshold([r.get(conf_key) for r in dev], [r[ok_key] for r in dev], target)
    if t is None:
        return {"usable_confidence": True, "threshold": None,
                "note": f"no dev threshold reaches {target:.0%} precision with >= 5 accepted documents"}
    flags = [(r.get(conf_key) is not None and r[conf_key] >= t, r[ok_key]) for r in test]

    def coverage(fs):
        return _mean([a for a, _ in fs])

    def precision(fs):
        acc = [ok for a, ok in fs if a]
        return _mean(acc) if acc else float("nan")
    return {"usable_confidence": True, "threshold": t, "coverage": bootstrap(flags, coverage, n_boot),
            "precision": bootstrap(flags, precision, n_boot), "n_accepted": sum(a for a, _ in flags)}


# ------------------------------------------------------------------ decisions / classification

def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Top-label expected calibration error. probs: (n, k); labels: (n,) option indices."""
    if len(labels) == 0:
        return float("nan")
    confidence = probs.max(1)
    correct = probs.argmax(1) == labels
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - confidence[m].mean())
    return float(total)


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / t
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    """One temperature minimizing NLL. softmax(log p / T) == softmax(z / T) for the model's logits z."""
    from scipy.optimize import minimize_scalar
    if len(labels) == 0:
        return 1.0

    def nll(t):
        p = apply_temperature(probs, t)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1))))
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str | None], options: Sequence[str],
                           probs: np.ndarray | None = None, positive: str | None = None,
                           n_boot: int = 2000) -> dict[str, Any]:
    """Failures arrive as y_pred=None and count as wrong (never as any class)."""
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    yt, yp = list(y_true), [p if p is not None else "__failed__" for p in y_pred]
    pairs = list(zip(yt, yp))

    def acc(ps):
        return _mean([a == b for a, b in ps])

    def macro(ps):
        return float(f1_score([a for a, _ in ps], [b for _, b in ps], labels=list(options), average="macro",
                              zero_division=0))
    out: dict[str, Any] = {"n": len(yt), "failures": sum(p is None for p in y_pred),
                           "accuracy": bootstrap(pairs, acc, n_boot), "macro_f1": bootstrap(pairs, macro, n_boot)}
    per = f1_score(yt, yp, labels=list(options), average=None, zero_division=0)
    out["f1_per_class"] = {o: float(v) for o, v in zip(options, per)}
    out["confusion"] = {"labels": list(options),
                        "matrix": confusion_matrix(yt, yp, labels=list(options)).tolist()}
    if positive is not None:
        def prec(ps):
            return float(precision_score([a == positive for a, _ in ps], [b == positive for _, b in ps],
                                         zero_division=0))

        def rec(ps):
            return float(recall_score([a == positive for a, _ in ps], [b == positive for _, b in ps],
                                      zero_division=0))
        out["precision"] = bootstrap(pairs, prec, n_boot)
        out["recall"] = bootstrap(pairs, rec, n_boot)
    if probs is not None:
        idx = np.array([list(options).index(t) for t in yt])
        out["ece"] = ece(probs, idx)
    return out


def summarize_latency(latencies: Iterable[float | None]) -> dict[str, float]:
    xs = [x for x in latencies if x is not None]
    if not xs:
        return {"median_s": float("nan"), "p95_s": float("nan")}
    return {"median_s": float(np.median(xs)), "p95_s": float(np.percentile(xs, 95))}
