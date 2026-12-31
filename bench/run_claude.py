"""Claude Opus 5.5 (Anthropic API, hosted) as a comparison point: extraction on synthetic, CORD and
DocILE (OCR text, the same text every other model gets) and the three Laya decisions. Run inside
.venv-core.

Approved by the user on 2026-12-29: Opus 5.5 only, text input only, dev then test once, $40 total.

Safeguards:
- RVL-CDIP goes out only through the doctype jobs (approved by the user on 2026-12-30), with Social
  Security numbers masked first (bench/redact.py).
- The key comes from the environment / .env (ANTHROPIC_API_KEY) or an `ant auth login` profile and is
  never printed or written. Exception messages are reduced to their type.
- Paid calls need --approved-usd. The script prints an estimate first, refuses to start if it exceeds
  the approval or the $40 total cap, and stops as soon as measured spend reaches either.
  Price: $4 per million input tokens, $20 per million output tokens (thinking is billed as output).
- No refusal fallback: a fallback would answer with a different model. A refusal, a cut-off answer
  (stop_reason max_tokens) or output that doesn't parse is cached as a failure and scored as wrong.

Extraction asks for every value as printed text (bench/normalize.py parses it), so Claude never
computes a number. Confidences are Claude's own estimates, not probabilities from the model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import cache, docs, prompts as P, tuned  # noqa: E402
from bench.config import CACHE, LOCAL_ONLY_DATASETS, load_env  # noqa: E402
from bench.redact import mask_ssn  # noqa: E402

MODEL_ID = "claude-opus-5-5"
CACHE_MODEL = "claude-opus-5-5"
USD_PER_M_INPUT, USD_PER_M_OUTPUT = 4.00, 20.00
TOTAL_CAP_USD = 40.00  # approved by the user on 2026-12-29 for all Claude calls combined
LEDGER = CACHE / "claude_spend.jsonl"  # first trial rows; later runs write one file per job (parallel-safe)
LEDGER_DIR = CACHE / "claude_spend"
MAX_TOKENS = 16000

# Decision jobs use the wording Laya was tuned with on dev (bench/tuned.py); options keep their keys.
DECISION_JOBS = {
    "discount_v2": (P.QUESTIONS_V2["discount"], P.DISCOUNT_AB_V2, {"A": "yes", "B": "no"}),
    "duplicate_v2": (P.QUESTIONS_V2["duplicate"], P.DUPLICATE_AB_V2, {"A": "yes", "B": "no"}),
    "claim": (P.QUESTIONS["claim"], P.CLAIM_TYPES, {k: k for k in P.CLAIM_TYPES}),
}
DOCTYPE_JOBS = {
    "doctype_flat": (P.QUESTIONS["doctype"], P.DOC_TYPES, {k: k for k in P.DOC_TYPES}),
    "doctype_binary": (P.QUESTIONS["doctype"], P.INVOICE_VS_REST, {k: k for k in P.INVOICE_VS_REST}),
}


def dataset_for(job: str, dataset: str | None) -> str | None:
    return dataset if job == "extract" else "rvl" if job in DOCTYPE_JOBS else "decisions"

_NULLABLE = {"anyOf": [{"type": "string"}, {"type": "null"}]}


def version(job: str) -> str:
    return P.claude_version(job, tuned.CLAUDE_EFFORT)


def extraction_schema(labeled: list[str]) -> dict:
    header = [f for f in labeled if f != "line_items"]
    props = {f: dict(_NULLABLE, description=P.AMOUNT_FIELDS.get(f) or P.HEADER_FIELDS[f]) for f in header}
    required = list(header)
    if "line_items" in labeled:
        row = {c: dict(_NULLABLE, description=P.LINE_FIELDS[c]) for c in P.LINE_FIELDS}
        props["line_items"] = {"type": "array", "description": P.LINE_ITEMS,
                               "items": {"type": "object", "properties": row, "required": list(row),
                                         "additionalProperties": False}}
        required.append("line_items")
    conf_keys = header + (["line_items"] if "line_items" in labeled else [])
    props["confidence"] = {"type": "object", "properties": {k: {"type": "number"} for k in conf_keys},
                           "required": conf_keys, "additionalProperties": False}
    required.append("confidence")
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def decision_schema(keys: list[str]) -> dict:
    return {"type": "object", "properties": {"answer": {"type": "string", "enum": keys},
                                             "confidence": {"type": "number"}},
            "required": ["answer", "confidence"], "additionalProperties": False}


def build(job: str, row: dict) -> tuple[str, str, dict]:
    """(system, user text, schema) for one item."""
    if job == "extract":
        return P.CLAUDE_EXTRACT, f"<document>\n{row['text']}\n</document>", extraction_schema(row["labeled_fields"])
    question, options, _ = (DOCTYPE_JOBS if job in DOCTYPE_JOBS else DECISION_JOBS)[job]
    opts = "\n".join(f"{k}: {v}" for k, v in options.items())
    if job in DOCTYPE_JOBS:
        return (P.CLAUDE_DOCTYPE, f"<page>\n{mask_ssn(row['text'])[0]}\n</page>\n\nQuestion: {question}\nOptions:\n{opts}",
                decision_schema(list(options)))
    if "invoice_a" in row:
        body = f"<invoice_a>\n{row['invoice_a']}\n</invoice_a>\n<invoice_b>\n{row['invoice_b']}\n</invoice_b>"
    else:
        body = f"<invoice>\n{row['invoice']}\n</invoice>"
    return P.CLAUDE_DECIDE, f"{body}\n\nQuestion: {question}\nOptions:\n{opts}", decision_schema(list(options))


def _clip(c) -> float | None:
    return None if not isinstance(c, (int, float)) else min(1.0, max(0.0, float(c)))


def parse(job: str, row_id: str, data: dict, latency: float, usage: dict) -> dict:
    base = {"id": row_id, "status": "ok", "latency_s": latency, "usage": usage}
    if job == "extract":
        conf = data.get("confidence") or {}
        fields = {k: v for k, v in data.items() if k not in ("confidence", "line_items")}
        return dict(base, fields=fields, conf={k: _clip(conf.get(k)) for k in fields if _clip(conf.get(k)) is not None},
                    invalid_fields=[], line_items=data.get("line_items"), line_conf=_clip(conf.get("line_items")))
    _, options, mapping = (DOCTYPE_JOBS if job in DOCTYPE_JOBS else DECISION_JOBS)[job]
    labels = list(dict.fromkeys(mapping.values()))
    pred = mapping[data["answer"]]
    c = _clip(data.get("confidence"))
    c = 1.0 if c is None else c
    rest = (1 - c) / (len(labels) - 1)
    probs = {lab: (c if lab == pred else rest) for lab in labels}
    return dict(base, answers={"doctype" if job in DOCTYPE_JOBS else "claude": {"probs": probs, "pred": pred, "key": data["answer"]}})


def cost(usage: dict) -> float:
    return (usage.get("input_tokens", 0) * USD_PER_M_INPUT + usage.get("output_tokens", 0) * USD_PER_M_OUTPUT) / 1e6


def ledger() -> list[dict]:
    files = ([LEDGER] if LEDGER.exists() else []) + sorted(LEDGER_DIR.glob("*.jsonl"))
    return [json.loads(l) for f in files for l in f.open() if l.strip()]


def estimate(job: str, dataset: str, todo: list[dict]) -> float:
    seen = [x["usd"] for x in ledger() if x["job"] == job and x["dataset"] == dataset]
    if seen:
        return len(todo) * 1.5 * sum(seen) / len(seen)
    # No measurement yet: ~3.5 characters per token plus instructions and schema; 3,000 output
    # tokens (answer and thinking) per item. Replaced by measured means after the first calls.
    total = 0.0
    for r in todo:
        _, user, schema = build(job, r)
        tin = (len(user) + len(json.dumps(schema)) + 600) / 3.5
        total += (tin * USD_PER_M_INPUT + 3000 * USD_PER_M_OUTPUT) / 1e6
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["extract", *DECISION_JOBS, *DOCTYPE_JOBS])
    ap.add_argument("--dataset", help="extraction: synthetic, cord or docile")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--approved-usd", type=float, default=0.0)
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()
    dataset = dataset_for(args.job, args.dataset)
    if args.job == "extract" and dataset in LOCAL_ONLY_DATASETS:
        raise SystemExit("refused: this dataset may contain personal data and is processed locally only")
    if args.job == "extract" and dataset not in ("synthetic", "cord", "docile"):
        raise SystemExit("--dataset must be synthetic, cord or docile")
    if dataset == "decisions":
        rows = docs.load("decisions", args.split, args.limit, task=args.job.replace("_v2", ""))
    else:
        rows = docs.load(dataset, args.split, args.limit)
    out = cache.path(CACHE_MODEL, args.job, dataset, version(args.job))
    done = cache.done_ids(out)
    todo = [r for r in rows if docs.item_id(r) not in done]
    est = estimate(args.job, dataset, todo)
    spent_before = sum(x["usd"] for x in ledger())
    print(f"{MODEL_ID} {args.job} on {dataset}/{args.split} (effort {tuned.CLAUDE_EFFORT}): {len(todo)} to run, "
          f"estimated ${est:.2f}; spent so far ${spent_before:.2f} of the ${TOTAL_CAP_USD:.2f} cap")
    if args.estimate_only or not todo:
        return
    if est > args.approved_usd:
        raise SystemExit(f"refused: estimate ${est:.2f} exceeds approved ${args.approved_usd:.2f}")
    if spent_before + est / 1.5 > TOTAL_CAP_USD:
        raise SystemExit(f"refused: this run would pass the ${TOTAL_CAP_USD:.2f} total cap")

    load_env()
    import truststore  # Windows certificate store (corporate TLS inspection breaks certifi)
    truststore.inject_into_ssl()
    import anthropic
    client = anthropic.Anthropic(max_retries=4, timeout=600)

    run_usd = 0.0
    for r in todo:
        if run_usd >= args.approved_usd or spent_before + run_usd >= TOTAL_CAP_USD:
            print("stopping: approved spend reached")
            break
        rid = docs.item_id(r)
        system, user, schema = build(args.job, r)
        start = time.perf_counter()
        try:
            resp = client.messages.create(
                model=MODEL_ID, max_tokens=MAX_TOKENS, system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": tuned.CLAUDE_EFFORT, "format": {"type": "json_schema", "schema": schema}})
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as exc:
            print(f"  {rid}: {type(exc).__name__} after retries; not cached, rerun to retry")
            continue
        except anthropic.AuthenticationError:
            raise SystemExit("no valid Anthropic credential: set ANTHROPIC_API_KEY in .env (or run `ant auth login`)")
        except anthropic.PermissionDeniedError:
            raise SystemExit("the Anthropic account refused the request (permissions); nothing cached")
        except anthropic.APIStatusError as exc:  # a request the API rejected: a real failure, cached
            if "credit balance" in str(getattr(exc, "body", "")):  # account billing, not the model: stop
                raise SystemExit("Anthropic credit balance too low: add credits under Plans & Billing; nothing cached")
            cache.append(out, [{"id": rid, "status": "error", "latency_s": time.perf_counter() - start,
                                "error": f"HTTP {exc.status_code}: {type(exc).__name__}"}])
            continue
        latency = time.perf_counter() - start
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        usd = cost(usage)
        run_usd += usd
        LEDGER_DIR.mkdir(parents=True, exist_ok=True)
        with (LEDGER_DIR / f"{args.job}__{dataset}__{args.split}.jsonl").open("a") as f:
            f.write(json.dumps({"id": rid, "job": args.job, "dataset": dataset, "split": args.split,
                                **usage, "usd": usd, "time": time.time()}) + "\n")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if resp.stop_reason == "refusal":
            rec = {"id": rid, "status": "refused", "latency_s": latency, "usage": usage}
        elif resp.stop_reason == "max_tokens":
            rec = {"id": rid, "status": "truncated", "latency_s": latency, "usage": usage}
        else:
            try:
                rec = parse(args.job, rid, json.loads(text or ""), latency, usage)
            except (ValueError, KeyError, TypeError):
                rec = {"id": rid, "status": "invalid", "latency_s": latency, "usage": usage}
        cache.append(out, [rec])
    print(f"measured spend this run: ${run_usd:.2f}; total ${spent_before + run_usd:.2f} of ${TOTAL_CAP_USD:.2f}")


if __name__ == "__main__":
    main()
