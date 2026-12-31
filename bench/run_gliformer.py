"""GLiFormer 0.8B v1.5 for extraction (model.inference with a structure schema) and document types
(model.classify). Run inside .venv-gliformer.

Deviations from the prompt, forced by the package (gliformer @ e63a2c5, transformers 5.22.2):
- Pydantic schemas are accepted, but the package reads only field names and types from them and
  drops Field(description=...). The equivalent dict schema with "$description" is used so the
  model receives the same field descriptions as the other models.
- The public API returns no per-field scores. Confidence is approximated with the public
  `threshold` (a score cutoff): the structure is re-extracted at thresholds 0.5/0.7/0.85/0.95 and
  a field's confidence is the highest threshold at which its value is unchanged. A null answer has
  no score. This is a stepped stand-in, reported as such.
- The model runs under bfloat16 autocast: loaded as shipped, its backbone is bf16 and its heads
  fp32, and a plain call fails with a dtype mismatch.
- Inputs longer than max_len (4,096 tokens incl. the schema) are cut by the package; they are
  detected with the model's own tokenizer and recorded as truncated (a failure).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import cache, docs, prompts as P  # noqa: E402
from bench.config import HF_CACHE, LOCAL_ONLY_DATASETS, PINS, snapshot_path  # noqa: E402

MODEL = "gliformer"
THRESHOLDS = (0.5, 0.7, 0.85, 0.95)


def schema(fields: list[str], typed: bool = False) -> dict:
    root = {}
    for name in fields:
        if name == "line_items":
            continue
        desc = {**P.HEADER_FIELDS, **P.AMOUNT_FIELDS}[name]
        spec = {"$type": "text", "$description": desc}
        if typed and name in P.AMOUNT_FIELDS:
            spec["$format"] = "number"
        if typed and name in ("invoice_date", "due_date"):
            spec = {"$type": "date", "$description": desc}
        root[name] = spec
    if "line_items" in fields:
        row = {c: {"$type": "text", "$description": d} for c, d in P.LINE_FIELDS.items()}
        if typed:
            for c in ("quantity", "unit_price", "line_amount"):
                row[c]["$format"] = "number"
        root["line_items"] = [row]
    return {"$root": root}


def _scalar(value):
    """A field may come back as a string, a {"value", "text"} dict, or a list of spans."""
    multi = isinstance(value, list)
    if multi:
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("value", value.get("text"))
        if isinstance(value, list):
            value = value[0] if value else None
    return value, multi


def flatten(structured: dict, fields: list[str]) -> tuple[dict, list | None, list[str]]:
    out, multi = {}, []
    for name in fields:
        if name == "line_items":
            continue
        v, m = _scalar(structured.get(name))
        out[name] = v
        if m:
            multi.append(name)
    lines = None
    if "line_items" in fields:
        raw = structured.get("line_items") or []
        lines = [{c: _scalar(r.get(c))[0] for c in P.LINE_FIELDS} for r in raw if isinstance(r, dict)]
    return out, lines, multi


class Runner:
    def __init__(self) -> None:
        import torch
        from gliformer import GLiFormer
        repo, rev = PINS["gliformer"]
        path = snapshot_path(repo, rev)
        self.torch = torch
        self.model = GLiFormer.from_pretrained(str(path), load_tokenizer=True).to("cuda").eval()
        self.tok = self.model.data_processor.transformer_tokenizer  # the tokenizer the model itself uses
        self.max_len = int(json.loads((path / "gliner_config.json").read_text())["max_len"])

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def call(self, fn, *a, **kw):
        with warnings.catch_warnings(record=True) as caught, \
                self.torch.autocast("cuda", dtype=self.torch.bfloat16), self.torch.inference_mode():
            warnings.simplefilter("always")
            result = fn(*a, **kw)
        cut = any("truncated" in str(w.message) for w in caught)
        return result, cut


def run_extract(runner: Runner, rows: list[dict], out, typed: bool) -> None:
    for r in rows:
        fields = r["labeled_fields"]
        sch = schema(fields, typed)
        budget_tokens = runner.n_tokens(r["text"]) + runner.n_tokens(json.dumps(sch))
        start = time.perf_counter()
        try:
            per_t, cut = {}, False
            for t in THRESHOLDS:
                res, c = runner.call(runner.model.inference, r["text"], structures=sch, threshold=t)
                cut |= c
                per_t[t] = flatten(res["structuring"][0] or {}, fields)
            base_fields, base_lines, multi = per_t[THRESHOLDS[0]]
            conf = {}
            for name, v in base_fields.items():
                if v is None:
                    continue
                conf[name] = max(t for t in THRESHOLDS if all(per_t[s][0].get(name) == v for s in THRESHOLDS if s <= t))
            line_conf = None
            if base_lines:
                line_conf = max(t for t in THRESHOLDS if all(per_t[s][1] == base_lines for s in THRESHOLDS if s <= t))
            truncated = cut or budget_tokens > runner.max_len
            rec = {"id": r["doc_id"], "status": "truncated" if truncated else "ok", "fields": base_fields,
                   "line_items": base_lines, "conf": conf, "line_conf": line_conf, "multi_span_fields": multi,
                   "input_tokens": budget_tokens, "truncated": truncated}
        except Exception as exc:  # recorded as a failure, never dropped
            rec = {"id": r["doc_id"], "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}
        total = time.perf_counter() - start
        rec["latency_s"] = total / len(THRESHOLDS)   # one extraction; the sweep is only for confidence
        rec["latency_sweep_s"] = total
        cache.append(out, [rec])


def labels_for(job: str, group: str | None) -> dict[str, str]:
    if job == "doctype_flat":
        return P.DOC_TYPES
    if job == "doctype_binary":
        return P.INVOICE_VS_REST
    if job == "doctype_group":
        return {g: "; ".join(P.DOC_TYPES[t].rstrip(".") for t in ts) + "." for g, ts in (P.DOC_GROUPS or {}).items()}
    if job == "doctype_within":
        return {t: P.DOC_TYPES[t] for t in (P.DOC_GROUPS or {})[group]}
    raise ValueError(job)


def run_classify(runner: Runner, rows: list[dict], out, job: str, group: str | None) -> None:
    options = labels_for(job, group)
    # Same one-sentence descriptions as every zero-shot model: the label text is "name: description".
    label_text = {f"{k.replace('_', ' ')}: {v}": k for k, v in options.items()}
    label_tokens = runner.n_tokens(" ".join(label_text))
    for r in rows:
        start = time.perf_counter()
        try:
            if len(options) == 1:
                only = next(iter(options))
                rec = {"id": r["doc_id"], "status": "ok", "probs": {only: 1.0}, "pred": only}
            else:
                # multi_label=True scores every label (single-label mode returns only the top one);
                # the prediction is the highest-scoring label.
                res, cut = runner.call(runner.model.classify, r["text"], list(label_text), threshold=0.0,
                                       multi_label=True)
                scores = {label_text[x["class_name"]]: float(x["score"]) for x in res if x["class_name"] in label_text}
                truncated = cut or runner.n_tokens(r["text"]) + label_tokens > runner.max_len
                if not scores:  # nothing returned (e.g. a page with no text): invalid output, a failure
                    rec = {"id": r["doc_id"], "status": "invalid", "error": "no label scores returned"}
                else:
                    for k in options:
                        scores.setdefault(k, 0.0)
                    total = sum(scores.values()) or 1.0
                    pred = max(scores, key=scores.get)
                    rec = {"id": r["doc_id"], "status": "truncated" if truncated else "ok", "raw_scores": scores,
                           "probs": {k: v / total for k, v in scores.items()}, "pred": pred, "truncated": truncated}
        except Exception as exc:
            rec = {"id": r["doc_id"], "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}
        rec["latency_s"] = time.perf_counter() - start
        cache.append(out, [rec])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="extract | doctype_flat | doctype_binary | doctype_group | doctype_within")
    ap.add_argument("--dataset", default="synthetic")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--typed", action="store_true", help="extraction variant: number/date typed fields")
    ap.add_argument("--group")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    dataset = "rvl" if args.job.startswith("doctype") else args.dataset
    rows = docs.load(dataset, args.split, args.limit)
    job_name = args.job + ("_typed" if args.typed else "") + (f"__{args.group}" if args.group else "")
    out = cache.path(MODEL, job_name, dataset, P.prompt_version(job_name))
    done = cache.done_ids(out)
    todo = [r for r in rows if r["doc_id"] not in done]
    print(f"{MODEL} {job_name} on {dataset}: {len(rows)} docs, {len(todo)} to run -> {out.name}")
    if not todo:
        return
    runner = Runner()
    import torch
    torch.cuda.reset_peak_memory_stats()
    warm = todo[:2]
    if args.job == "extract":
        for w in warm:
            runner.call(runner.model.inference, w["text"], structures=schema(w["labeled_fields"], args.typed))
        run_extract(runner, todo, out, args.typed)
    else:
        for w in warm:
            runner.call(runner.model.classify, w["text"], list(labels_for(args.job, args.group).values())[:2], threshold=0.0)
        run_classify(runner, todo, out, args.job, args.group)
    peak = torch.cuda.max_memory_allocated() / 2**30
    import psutil
    cache.append(cache.path(MODEL, "_runs", dataset, P.prompt_version(job_name)),
                 [{"id": f"{job_name}-{args.split}-{time.time():.0f}", "job": job_name, "n": len(todo),
                   "peak_gpu_gib": round(peak, 2), "rss_gib": round(psutil.Process().memory_info().rss / 2**30, 2)}])
    print(f"done; peak GPU {peak:.2f} GiB")


if __name__ == "__main__":
    assert LOCAL_ONLY_DATASETS  # this adapter is local; RVL-CDIP may be used here
    main()
