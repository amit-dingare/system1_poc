"""Accuracy vs cost, one panel per task: results/<split>/accuracy_vs_cost_extraction.png and
_decision.png and _classification.png (standalone figures, each with its own task descriptions and key) and
results/<split>/accuracy_vs_cost.md. Reads only the scored JSON (bench/evaluate.py --write) and the
spend ledgers; run inside .venv-core.

- Accuracy: extraction = share of documents with every labelled header field correct; decisions =
  accuracy; classification = macro-F1. 95% bootstrap intervals resampled by document, from the JSON.
- Cost: measured API spend per 1,000 documents, mean over every call in the ledgers (dev + test),
  at list price. Clairic = Cloudflare Workers AI neurons as logged by bench/run_clairic.py. Gemini
  Flash-Lite ran partly on the free tier (not for classification): always plotted at list price.
- Local models (GLiFormer, Laya, JEV-9B, regex, majority) have no API cost and are drawn in a separate
  "local" column; their hardware cost is not estimated.
- Only the dev-chosen variant of each model is plotted (bench/tuned.py); every variant is in metrics.md.
- Quadrant lines sit at the median cost of the hosted models and the median accuracy of all points in
  that panel: a reading aid, not a threshold.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.config import CACHE  # noqa: E402
from bench.tuned import DECISION_API  # noqa: E402  hosted System 1 APIs and their question forms

ROOT = Path(__file__).resolve().parents[1]
# extraction label -> (ledger, ledger model, ledger job) ; None = local
EXTRACT = {
    "clairic-flash text, all-text fields": ("clairic", None, "extract_textual"),
    "clairic-flash image, all-text fields": ("clairic", None, "extract_image_textual"),
    "claude opus 5.5 text": ("claude", None, "extract"),
    "gpt-6.3-astra text": ("hosted", "gpt-6.3-astra", "extract"),
    "gpt-6-luna text": ("hosted", "gpt-6-luna", "extract"),
    "gemini-4-carbon text": ("hosted", "gemini-4-carbon", "extract"),
    "gemini-3.5-flash-lite text": ("hosted", "gemini-3.5-flash-lite", "extract"),
    "gliformer spans": None,
    "regex baseline": None,
}
DECIDE_JOB = {"discount": "discount_v2", "duplicate": "duplicate_v2", "claim": "claim"}
LAYA = {"discount": "laya ab_v2", "duplicate": "laya ba_v2", "claim": "laya claim"}  # bench/tuned.py
JEV = {"discount": "jev-9b both_v2", "duplicate": "jev-9b both_v2", "claim": "jev-9b claim"}  # bench/tuned.py
HOSTED = ["claude opus 5.5", "gpt-6.3-astra", "gpt-6-luna", "gemini-4-carbon", "gemini-3.5-flash-lite"]
SHORT = {"clairic-flash text, all-text fields": "Clairic text", "clairic-flash image, all-text fields": "Clairic image",
         "claude opus 5.5 text": "Opus 5.5", "claude opus 5.5": "Opus 5.5",
         "gpt-6-luna-decisions": "luna-decisions",
         "gliformer spans": "GLiFormer", "gliformer": "GLiFormer", "laya": "Laya", "jev-9b": "JEV-9B", "tfidf + logreg": "TF-IDF", "regex baseline": "regex", "majority baseline": "majority",
         **{v: "Laya" for v in LAYA.values()}, **{v: "JEV-9B" for v in JEV.values()}}
PANELS = [("extraction", "synthetic", "Extraction: synthetic"), ("extraction", "cord", "Extraction: CORD"),
          ("extraction", "docile (test subset 100)", "Extraction: DocILE (100-doc subset)"),
          ("decision", "discount", "Decision: discount"), ("decision", "duplicate", "Decision: duplicate"),
          ("decision", "claim", "Decision: claim type"),
          ("classification", "flat", "Classification: 16 document types"),
          ("classification", "binary", "Classification: invoice or not")]
CLASS_JOB = {"flat": "doctype_flat", "binary": "doctype_binary"}
# reference palette, first three categorical slots (validated all-pairs for scatter), text inks
# why a comparison model has no results at all (2026-12-29)
NOT_RUN_REASON = {"gemini-4-carbon": "test run stopped at the per-job spending limit; dev ran"}
COLORS = {"hosted": "#257de0", "system1 api": "#257de0", "local": "#f47230", "baseline": "#00b894"}
MARKERS = {"system1 api": "D"}  # hosted like the blue dots, told apart by shape
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _ledger(name: str) -> list[dict]:
    if name == "hosted":
        from bench.run_hosted import ledger
        return ledger()
    if name == "claude":
        from bench.run_claude import ledger as claude_ledger
        return claude_ledger()
    p = CACHE / {"clairic": "clairic_spend.jsonl", "claude": "claude_spend.jsonl"}[name]
    return [json.loads(l) for l in p.open() if l.strip()] if p.exists() else []


def per_1000(ledger: str, model: str | None, job: str, dataset: str) -> float | None:
    rows = [x for x in _ledger(ledger) if x["job"] == job and x["dataset"] == dataset
            and (model is None or x.get("model") == model)]
    return 1000 * sum(x["usd"] for x in rows) / len(rows) if rows else None


def _short(label: str) -> str:
    return SHORT.get(label, label.replace(" text", ""))


def points(split: str) -> list[dict]:
    ext = json.loads((ROOT / "results" / split / "extraction.json").read_text())
    dec = json.loads((ROOT / "results" / split / "decisions.json").read_text())
    cls = json.loads((ROOT / "results" / split / "classification.json").read_text())
    out = []
    for kind, block, title in PANELS:
        if kind == "classification":
            for name in ["majority baseline", "tfidf + logreg", "laya", "gliformer", "jev-9b", *DECISION_API, *HOSTED]:
                r = cls.get(f"{block} | {name}") or {}
                if r.get("not_run") or not r:
                    out.append(dict(panel=title, name=_short(name), not_run=True, note=r.get("note")))
                    continue
                cost, group = None, ("baseline" if name in ("majority baseline", "tfidf + logreg") else "local")
                if name in HOSTED:
                    src = ("claude", None) if name.startswith("claude") else ("hosted", name)
                    cost, group = per_1000(src[0], src[1], CLASS_JOB[block], "rvl"), "hosted"
                elif name in DECISION_API:
                    cost, group = per_1000("hosted", name, CLASS_JOB[block], "rvl"), "system1 api"
                out.append(dict(panel=title, name=_short(name), acc=r["macro_f1"], cost=cost, group=group, n=r.get("n")))
            continue
        if kind == "extraction":
            ds = block.split(" ")[0]
            for label, src in EXTRACT.items():
                r = ext.get(f"{label} | {block}") or {}
                if r.get("not_run"):
                    out.append(dict(panel=title, name=_short(label), not_run=True, note=r.get("note")))
                    continue
                if not r:
                    continue
                cost = None if src is None else per_1000(src[0], src[1], src[2], ds)
                group = "baseline" if "baseline" in label else ("local" if src is None else "hosted")
                out.append(dict(panel=title, name=_short(label), acc=r["header_all_correct"], cost=cost, group=group, n=r.get("n_docs")))
        else:
            api = {f"{m} {forms[block]}": m for m, forms in DECISION_API.items()}  # result label -> model
            names = ["majority baseline", LAYA[block], JEV[block], *api, *HOSTED]
            for name in names:
                r = dec.get(f"{block} | {name}") or {}
                if r.get("not_run") or not r:
                    out.append(dict(panel=title, name=_short(api.get(name, name)), not_run=True, note=(r or {}).get("note")))
                    continue
                if name in HOSTED:
                    src = ("claude", None) if name.startswith("claude") else ("hosted", name)
                    cost, group = per_1000(src[0], src[1], DECIDE_JOB[block], "decisions"), "hosted"
                elif name in api:
                    name = api[name]
                    cost, group = per_1000("hosted", name, DECIDE_JOB[block], "decisions"), "system1 api"
                else:
                    cost, group = None, ("baseline" if "baseline" in name else "local")
                out.append(dict(panel=title, name=_short(name), acc=r["accuracy"], cost=cost, group=group, n=r.get("n")))
    return out


def table(pts: list[dict]) -> str:
    lines = ["| Task | Model | Accuracy [95% CI] | API cost per 1,000 docs |", "|---|---|---|---|"]
    for p in pts:
        if p.get("not_run"):
            note = p.get("note") or NOT_RUN_REASON.get(p["name"])
            why = f" ({note})" if note else ""
            lines.append(f"| {p['panel']} | {p['name']} | not run{why} | – |")
            continue
        a = p["acc"]
        cost = "local ($0 API)" if p["cost"] is None else f"${p['cost']:.2f}"
        lines.append(f"| {p['panel']} | {p['name']} | {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] | {cost} |")
    return "\n".join(lines)


# what each panel measures, so a figure can be shared on its own ({n} = documents scored)
DESC = {
    "Extraction: synthetic": "Read the header fields (invoice number, dates, PO, vendor, currency)\nand totals from generated invoices in 5+ layouts. {n} test invoices.",
    "Extraction: CORD": "The same fields from real, public restaurant receipts (CORD v2),\nwhich label only some of them. {n} test receipts.",
    "Extraction: DocILE (100-doc subset)": "The same fields from real, public scanned business invoices\n(DocILE), the hardest set. {n}-document test subset.",
    "Decision: discount": "Yes/no: is a discount printed on the invoice and subtracted\nfrom the amount charged? {n} synthetic test invoices.",
    "Decision: duplicate": "Yes/no: do two invoices have the same vendor, line items and\ntotal (a possible duplicate payment)? {n} synthetic test pairs.",
    "Classification: 16 document types": "Sort scanned business pages (RVL-CDIP) into 16 types such as\nletter, memo, invoice or resume. {n} test pages, 50 per type.",
    "Classification: invoice or not": "Is this page a supplier's invoice, or anything else?\n{n} test pages, 50 of them invoices.",
    "Decision: claim type": "Pick the recovery-claim type: duplicate billing, missed discount,\narithmetic error or no issue. {n} synthetic test invoices.",
}
FIGURES = {
    "extraction": ("Invoice data extraction: accuracy vs. API cost",
                   "accuracy = share of documents with every labelled field right"),
    "decision": ("Audit decisions on invoices: accuracy vs. API cost",
                 "accuracy = share of questions answered right"),
    "classification": ("Sorting scanned documents: accuracy vs. API cost",
                       "macro-F1 (every type counts equally)"),
}
_HOSTED_KEY = ("Opus 5.5 = Anthropic Claude Opus 5.5; gpt-6.3-astra and gpt-6-luna = OpenAI flagship and low-cost tiers; "
               "gemini-4-carbon and gemini-3.5-flash-lite = Google flagship and low-cost tiers.")
_API_KEY = ("luna-decisions = gpt-6-luna through OpenAI's Decisions API; gemini-decision-2 = Google's Gemini Decisions API. ")
KEY = {
    "extraction": "Models: " + _HOSTED_KEY + "\nClairic = Clairic-flash on Cloudflare Workers AI, given the OCR text or the page "
                  "image; GLiFormer = small open model run locally; regex = pattern-matching baseline.",
    "decision": "Models: " + _HOSTED_KEY + "\n" + _API_KEY + "\nLaya and JEV-9B = open models run locally (question form chosen on dev); majority = "
                "baseline that always gives the most common answer.",
    "classification": "Models: " + _HOSTED_KEY + "\n" + _API_KEY + "\nLaya, GLiFormer and JEV-9B = open models run locally, no training; TF-IDF = simple "
                      "classifier trained on 2,077 labeled pages; majority = always the most common answer.",
}


def draw(pts: list[dict], path: Path, kind: str, split: str) -> None:
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
    panels = [x for x in PANELS if x[0] == kind]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 7.4), dpi=150)
    LOCAL_X = 0.02 if kind == "extraction" else 0.01  # where the local column sits on the log axis
    for ax, (_, _, title) in zip(axes.flat, panels):
        ps = [p for p in pts if p["panel"] == title and not p.get("not_run")]
        hosted_costs = [p["cost"] for p in ps if p["cost"] is not None]
        # local column: baselines a little left of centre, local models a little right
        xs = [p["cost"] if p["cost"] is not None else LOCAL_X * (0.75 if p["group"] == "baseline" else 1.33) for p in ps]
        hi = max(hosted_costs + [1.0]) * (8 if kind == "classification" else 3)
        ax.set_xscale("log")
        ax.set_xlim(LOCAL_X / 2.2, hi)
        ax.set_ylim(-0.03, 1.05)
        ax.axvspan(LOCAL_X / 2.2, LOCAL_X * 2.2, color="#f5f5f5", zorder=0, lw=0)
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if hosted_costs:
            ax.axvline(float(np.median(hosted_costs)), color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        if ps:
            ax.axhline(float(np.median([p["acc"][0] for p in ps])), color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        for p, x in zip(ps, xs):
            y, lo, up = p["acc"]
            c = COLORS[p["group"]]
            ax.errorbar([x], [y], yerr=[[y - lo], [up - y]], fmt="none", ecolor=c, elinewidth=1.4, capsize=0, zorder=2)
            ax.scatter([x], [y], s=46, marker=MARKERS.get(p["group"], "o"), color=c, edgecolor="white", linewidth=1.6, zorder=3)
        # labels: placed one at a time (highest accuracy first) beside their point; a label whose box
        # would overlap an earlier one moves down (or up near the axis) and gets a thin leader line
        x0 = np.log10(LOCAL_X / 2.2)
        span = np.log10(hi) - x0
        CH, H, OFF = 0.0155 * span, 0.06, 0.035 * span  # char width and label height in axis units
        # start with a small box around every point, so no label hides another model's dot (not on the extraction figure:
        # its panels are too crowded for it)
        boxes: list[tuple[float, float, float, float]] = [
            (np.log10(x) - 0.4 * OFF, np.log10(x) + 0.4 * OFF, p["acc"][0] - 0.02, p["acc"][0] + 0.02) for p, x in zip(ps, xs)
            if kind != "extraction"]

        def hits(b):
            return any(b[0] < o[1] and o[0] < b[1] and b[2] < o[3] and o[2] < b[3] for o in boxes)

        for i in sorted(range(len(ps)), key=lambda i: -ps[i]["acc"][0]):
            x, y, name = xs[i], ps[i]["acc"][0], ps[i]["name"]
            lx, w = np.log10(x), len(name) * CH
            right = (lx - x0) / span < 0.70
            bx0, bx1 = (lx + OFF, lx + OFF + w) if right else (lx - OFF - w, lx - OFF)
            ly, step, tries = y, -H, 0
            while hits((bx0, bx1, ly - H / 2, ly + H / 2)) and tries < 40:
                ly += step
                tries += 1
                if ly < 0.0 and step < 0:  # ran into the axis: search upward instead
                    ly, step = y + H, H
            if kind == "classification":  # few labels: take the nearest free spot on either side, above or below
                spots = [(abs(k) * H + (0 if side else 0.01), side, y + k * H)
                         for k in np.arange(-6, 6.5, 0.5) for side in (True, False)]
                for _, side, sy in sorted(spots):
                    sx = (lx + OFF, lx + OFF + w) if side else (lx - OFF - w, lx - OFF)
                    if 0 < sy < 1.02 and sx[0] > x0 and sx[1] < x0 + span and not hits((*sx, sy - H / 2, sy + H / 2)):
                        right, ly, (bx0, bx1) = side, sy, sx
                        break
            boxes.append((bx0, bx1, ly - H / 2, ly + H / 2))
            tx = 10 ** (bx0 if right else bx1)
            ax.annotate(name, (x, y), xytext=(tx, ly), textcoords="data", ha="left" if right else "right",
                        va="center", fontsize=7.8, color=INK, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=4)
                        if abs(ly - y) > 0.01 else None)
        n = max((p.get("n") or 0 for p in ps), default=0) or "?"
        desc = DESC[title].format(n=n)
        missing = [p["name"] + (" (incomplete)" if "incomplete" in (p.get("note") or "") else "")
                   for p in pts if p["panel"] == title and p.get("not_run")]
        if missing:
            desc += "\n" + textwrap.fill("Not run: " + ", ".join(missing), 80)
        ax.set_title(title.split(": ", 1)[1].replace(" (100-doc subset)", ""), loc="left", fontsize=11.5,
                     color=INK, fontweight="bold", pad=14 + 11 * (desc.count("\n") + 1))
        ax.text(0, 1.02, desc, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK2, linespacing=1.35)
        ticks = [t for t in (0.1, 1, 10, 100, 1000) if LOCAL_X * 2.2 < t < hi]
        ax.set_xticks([LOCAL_X, *ticks])
        ax.set_xticklabels(["local\n$0 API", *[f"${t:g}" for t in ticks]])
        ax.minorticks_off()
        ax.set_xlabel("API cost per 1,000 documents, USD, log scale  (← cheaper)")
    headline, acc_def = FIGURES[kind]
    axes.flat[0].set_ylabel(f"{acc_def}\n(↑ better; bar = 95% CI)")
    groups = [("hosted language model" if kind != "extraction" else "hosted API model", "hosted"),
              ("hosted System 1 API", "system1 api"), ("local model", "local"), ("baseline", "baseline")]
    handles = [plt.Line2D([], [], marker=MARKERS.get(g, "o"), ls="", color=COLORS[g], markeredgecolor="white", markersize=7, label=l)
               for l, g in groups if kind != "extraction" or g != "system1 api"]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.985), ncol=4, frameon=False, fontsize=9)
    fig.text(0.01, 0.975, headline, ha="left", va="top", fontsize=15, color=INK, fontweight="bold")
    fig.text(0.01, 0.935, "Benchmark for accounts payable recovery audit work. Every model gets the same OCR text and "
             f"instructions; scored on the held-out {split} split. Top left is best: accurate and cheap.",
             ha="left", va="top", fontsize=9.5, color=INK2)
    fig.text(0.01, 0.012, "How to read: marker = score; vertical bar = 95% bootstrap interval resampled by document "
             "(overlapping bars mean no clear winner). Dashed lines = median hosted cost and median accuracy in the "
             "panel, a reading aid only.\nCost = measured API spend at list price"
             + ("" if kind == "classification" else " (some Gemini Flash-Lite calls ran on the free tier)") + ". Local models have no API cost; their hardware cost is not included.\n" + KEY[kind],
             ha="left", va="bottom", fontsize=7.6, color=INK2, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.1 if kind == "extraction" else 0.12, 1, 0.9), w_pad=2.5)
    fig.savefig(path, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    pts = points(args.split)
    d = ROOT / "results" / args.split
    (d / "accuracy_vs_cost.md").write_text("# Accuracy vs. API cost\n\n" + (__doc__ or "").split("\n\n", 1)[1]
                                           + "\n" + table(pts) + "\n", encoding="utf-8")
    (d / "accuracy_vs_cost.png").unlink(missing_ok=True)  # replaced by one standalone figure per task family
    for kind in FIGURES:
        draw(pts, d / f"accuracy_vs_cost_{kind}.png", kind, args.split)
    print(f"wrote {d}/accuracy_vs_cost_{{extraction,decision,classification}}.png and accuracy_vs_cost.md")


if __name__ == "__main__":
    main()
