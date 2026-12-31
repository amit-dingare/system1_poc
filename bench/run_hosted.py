"""OpenAI and Google Gemini models (hosted) as comparison points, two tiers per provider. Same jobs,
instructions, JSON schemas and scoring as bench/run_claude.py: extraction on synthetic, CORD and
DocILE OCR text, and the three Laya decisions. Run inside .venv-core.

Approved by the user on 2026-12-29: flagship + cheap tier from each provider, text input only,
RVL-CDIP only through the masked doctype_* jobs, dev then test once, one shared cap (TOTAL_CAP_USD).

Prices are list prices (standard tier, USD per 1M tokens) read from the providers' pricing pages on
2026-12-29: developers.openai.com/api/docs/pricing and aistudio.google.com/docs/pricing. Both bill
reasoning / thinking tokens as output. No prompt here comes near the long-context thresholds
(OpenAI 272K input tokens).

Safeguards:
- RVL-CDIP goes out only through the doctype jobs (approved by the user on 2026-12-30), with Social
  Security numbers masked first (bench/redact.py) and OpenAI response storage off (store=false).
- Keys come from the environment / .env (OPENAI_API_KEY, GEMINI_API_KEY), go only in request
  headers (never in a URL), and are never printed. Errors are reduced to status code and type.
- Paid calls need --approved-usd; the script refuses if the estimate exceeds it or the $40 total cap,
  and stops once measured spend reaches either.
- Billing and authentication errors stop the run and cache nothing. Other request errors are not
  cached either (rerun to retry); a document with no cached answer scores as a failure ("missing").
- A refusal, a cut-off answer or output that doesn't parse is cached as a failure.
- Reasoning effort / thinking: each provider's default, fixed before any run (no tuning).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import cache, docs, prompts as P  # noqa: E402
from bench import run_claude as RC  # noqa: E402  shared build() / parse() / schemas
from bench.config import CACHE, LOCAL_ONLY_DATASETS, load_env  # noqa: E402

# model id -> (provider, USD per 1M input, USD per 1M output, tier)
MODELS = {
    "gpt-6.3-astra": ("openai", 8.00, 40.00, "flagship"),
    "gpt-6-luna": ("openai", 0.10, 0.50, "cheap"),
    "gemini-4-carbon": ("gemini", 4.00, 20.00, "flagship"),
    "gemini-3.5-flash-lite": ("gemini", 0.30, 2.50, "cheap"),
}
TOTAL_CAP_USD = 80  # user, 2026-12-30: $40 -> $42 -> $45 to finish gemini-4-carbon, then $80 for RVL-CDIP
# One spend file per (model, job, dataset, split): runs of different jobs go in parallel, and
# concurrent appends to one shared file interleaved on Windows (2026-12-29).
LEDGER_DIR = CACHE / "hosted_spend"
MAX_OUTPUT_TOKENS = 25000  # OpenAI's reasoning guide: reserve at least 25,000 for reasoning + answer
EFFORT = "provider-default"  # part of the cache version; set before any run


class Stop(Exception):
    """Account-level problem (billing, key): stop the run, cache nothing."""


def version(model: str, job: str) -> str:
    return P.claude_version(job, f"{MODELS[model][0]}:{EFFORT}")


def cost(model: str, usage: dict) -> float:
    _, pin, pout, _ = MODELS[model]
    return (usage.get("input_tokens", 0) * pin + usage.get("output_tokens", 0) * pout) / 1e6


def _post(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def call_openai(model: str, system: str, user: str, schema: dict) -> tuple[str, str | None, dict]:
    """-> (status, text, usage). status: ok | refused | truncated."""
    d = _post("https://api.openai.com/v1/responses", {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
              {"model": model, "instructions": system, "input": user, "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False,
               "text": {"format": {"type": "json_schema", "name": "answer", "schema": schema, "strict": True}}})
    u = d.get("usage") or {}
    usage = {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
             "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)}
    parts = [c for o in d.get("output") or [] if o.get("type") == "message" for c in o.get("content") or []]
    if any(c.get("type") == "refusal" for c in parts):
        return "refused", None, usage
    if d.get("status") == "incomplete":
        reason = (d.get("incomplete_details") or {}).get("reason")
        return ("truncated" if reason == "max_output_tokens" else "refused"), None, usage
    return "ok", "".join(c.get("text", "") for c in parts if c.get("type") == "output_text"), usage


def call_gemini(model: str, system: str, user: str, schema: dict) -> tuple[str, str | None, dict]:
    d = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
              {"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
              {"systemInstruction": {"parts": [{"text": system}]},
               "contents": [{"role": "user", "parts": [{"text": user}]}],
               "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": schema,
                                    "maxOutputTokens": MAX_OUTPUT_TOKENS}})
    u = d.get("usageMetadata") or {}
    thoughts = u.get("thoughtsTokenCount", 0)
    usage = {"input_tokens": u.get("promptTokenCount", 0),
             "output_tokens": u.get("candidatesTokenCount", 0) + thoughts, "reasoning_tokens": thoughts}
    cands = d.get("candidates") or []
    if not cands:  # prompt blocked
        return "refused", None, usage
    finish = cands[0].get("finishReason")
    if finish == "MAX_TOKENS":
        return "truncated", None, usage
    if finish not in (None, "STOP"):
        return "refused", None, usage
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "ok", "".join(p.get("text", "") for p in parts if not p.get("thought")), usage


CALLERS = {"openai": call_openai, "gemini": call_gemini}


def _error(exc: urllib.error.HTTPError, provider: str) -> str:
    """Short description; raises Stop for account-level problems. Provider error bodies carry no keys."""
    try:
        body = json.loads(exc.read().decode() or "{}")
    except ValueError:
        body = {}
    err = body.get("error") or {}
    code = str(err.get("code") or err.get("status") or "")
    msg = str(err.get("message") or "")[:200]
    low = msg.lower()
    if provider == "gemini" and exc.code == 429:  # free-tier rate limit: retried, never a stop
        return f"HTTP 429 {code}: rate limited"
    if exc.code in (401, 403) or "insufficient_quota" in code or "billing" in low or "credit" in low \
            or (provider == "openai" and "exceeded your current quota" in low):
        # Gemini's free tier says "quota" on per-minute rate limits too: those are retried below
        raise Stop(f"HTTP {exc.code} {code}: {msg}")
    return f"HTTP {exc.code} {code}: {msg}"


def ledger() -> list[dict]:
    return [json.loads(l) for f in sorted(LEDGER_DIR.glob("*.jsonl")) for l in f.open() if l.strip()]


def ledger_file(model: str, job: str, dataset: str, split: str):
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    return LEDGER_DIR / f"{model}__{job}__{dataset}__{split}.jsonl"


def estimate(model: str, job: str, dataset: str, todo: list[dict]) -> float:
    seen = [x["usd"] for x in ledger() if x["model"] == model and x["job"] == job and x["dataset"] == dataset]
    if seen:
        return len(todo) * 1.5 * sum(seen) / len(seen)
    _, pin, pout, _ = MODELS[model]
    total = 0.0
    for r in todo:  # no measurement yet: ~3.5 characters per token; 3,000 output tokens per item
        _, user, schema = RC.build(job, r)
        total += ((len(user) + len(json.dumps(schema)) + 600) / 3.5 * pin + 3000 * pout) / 1e6
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--job", required=True, choices=["extract", *RC.DECISION_JOBS, *RC.DOCTYPE_JOBS])
    ap.add_argument("--dataset", help="extraction: synthetic, cord or docile")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--approved-usd", type=float, default=0.0)
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()
    dataset = RC.dataset_for(args.job, args.dataset)
    if args.job == "extract" and dataset in LOCAL_ONLY_DATASETS:
        raise SystemExit("refused: this dataset may contain personal data and is processed locally only")
    if args.job == "extract" and dataset not in ("synthetic", "cord", "docile"):
        raise SystemExit("--dataset must be synthetic, cord or docile")
    if dataset == "decisions":
        rows = docs.load("decisions", args.split, args.limit, task=args.job.replace("_v2", ""))
    else:
        rows = docs.load(dataset, args.split, args.limit)
    out = cache.path(args.model, args.job, dataset, version(args.model, args.job))
    done = cache.done_ids(out)
    todo = [r for r in rows if docs.item_id(r) not in done]
    est = estimate(args.model, args.job, dataset, todo)
    spent_before = sum(x["usd"] for x in ledger())
    print(f"{args.model} {args.job} on {dataset}/{args.split}: {len(todo)} to run, estimated ${est:.2f}; "
          f"spent so far ${spent_before:.2f} of the ${TOTAL_CAP_USD:.2f} cap")
    if args.estimate_only or not todo:
        return
    if est > args.approved_usd:
        raise SystemExit(f"refused: estimate ${est:.2f} exceeds approved ${args.approved_usd:.2f}")
    if spent_before + est / 1.5 > TOTAL_CAP_USD:
        raise SystemExit(f"refused: this run would pass the ${TOTAL_CAP_USD:.2f} total cap")

    load_env()
    import truststore  # Windows certificate store (corporate TLS inspection breaks certifi)
    truststore.inject_into_ssl()
    call = CALLERS[MODELS[args.model][0]]
    run_usd, errors = 0.0, 0
    for r in todo:
        if run_usd >= args.approved_usd or spent_before + run_usd >= TOTAL_CAP_USD:
            print("stopping: approved spend reached")
            break
        rid = docs.item_id(r)
        system, user, schema = RC.build(args.job, r)
        start = time.perf_counter()
        for attempt in range(5):
            try:
                status, text, usage = call(args.model, system, user, schema)
                break
            except urllib.error.HTTPError as exc:
                try:
                    why = _error(exc, MODELS[args.model][0])
                except Stop as s:
                    raise SystemExit(f"stopped, nothing cached for this item: {s}")
                if exc.code == 429 or exc.code >= 500:
                    time.sleep(2 ** attempt * 10)
                    continue
                status = None
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                why = type(exc).__name__
                time.sleep(2 ** attempt * 5)
                continue
        else:
            status = None
        if status is None:
            errors += 1
            print(f"  {rid}: {why}; not cached (scores as missing until rerun)")
            continue
        latency = time.perf_counter() - start
        usd = cost(args.model, usage)
        run_usd += usd
        with ledger_file(args.model, args.job, dataset, args.split).open("a") as f:
            f.write(json.dumps({"id": rid, "model": args.model, "job": args.job, "dataset": dataset,
                                "split": args.split, **usage, "usd": usd, "time": time.time()}) + "\n")
        if status != "ok":
            rec = {"id": rid, "status": status, "latency_s": latency, "usage": usage}
        else:
            try:
                rec = RC.parse(args.job, rid, json.loads(text or ""), latency, usage)
            except (ValueError, KeyError, TypeError):
                rec = {"id": rid, "status": "invalid", "latency_s": latency, "usage": usage}
        cache.append(out, [rec])
    print(f"measured spend this run: ${run_usd:.2f}; total ${spent_before + run_usd:.2f} of ${TOTAL_CAP_USD:.2f}"
          + (f"; {errors} request errors not cached" if errors else ""))


if __name__ == "__main__":
    main()
