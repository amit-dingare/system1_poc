"""Hosted System 1 models: OpenAI's Decisions API (gpt-6-luna) and Google's Gemini Decisions API
(gemini-decision-2). Typed questions in, a probability for every option out, no generated text. Same
questions as Laya and JEV-9B (run_laya.questions), so decisions and RVL-CDIP classification only, never
extraction. Run inside .venv-core.

Approved by the user on 2026-12-31: both models, OWN_CAP_USD in total, dev then test once, and masked
RVL-CDIP pages to both. Spend goes in run_hosted's ledger, so its TOTAL_CAP_USD applies as well.

Read from the official docs on 2026-12-31 (developers.openai.com/api/docs/guides/decisions,
aistudio.google.com/docs/decisions):
- Both bill $0.10 per 1M input tokens and nothing for output. OpenAI cache writes cost $0.125.
- Neither documents a store setting (run_hosted sends store=false to OpenAI; that isn't possible here).
- Gemini sorts option keys alphabetically. ab / ba swap the meanings of A and B, so they still test order.
- Gemini's free tier may use inputs to improve products: RVL-CDIP needs a paid-tier key.

Safeguards are run_hosted's: masked Social Security numbers, keys only in headers, --approved-usd,
request errors not cached. Blocked or refused items are cached as failures.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import cache, docs, prompts as P  # noqa: E402
from bench import run_hosted as H  # noqa: E402  ledger, error handling, total cap
from bench.config import load_env  # noqa: E402
from bench.redact import mask_ssn  # noqa: E402
from bench.run_laya import questions  # noqa: E402  (Laya's question sets, unchanged)

# our name (cache, ledger, results) -> (provider, API model id)
MODELS = {
    "gpt-6-luna-decisions": ("openai", "gpt-6-luna"),
    "gemini-decision-2": ("gemini", "gemini-decision-2"),
}
JOBS = ["discount_v2", "duplicate_v2", "claim", "doctype_flat", "doctype_binary"]
USD_PER_M_INPUT = 0.10
USD_PER_M_CACHE_WRITE_EXTRA = 0.025  # OpenAI: $0.125 for cache writes; read discounts are ignored
OWN_CAP_USD = 2.00  # approved by the user on 2026-12-31 for both models together
BLOCKED = {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}


def body_text(job: str, row: dict) -> str:
    """The document part, tagged exactly as in run_claude.build."""
    if job.startswith("doctype"):
        return f"<page>\n{mask_ssn(row['text'])[0]}\n</page>"
    if "invoice_a" in row:
        return f"<invoice_a>\n{row['invoice_a']}\n</invoice_a>\n<invoice_b>\n{row['invoice_b']}\n</invoice_b>"
    return f"<invoice>\n{row['invoice']}\n</invoice>"


def request(model: str, job: str, row: dict) -> tuple[str, dict]:
    """(url, JSON body) for one item; every question form goes in one request, as for Laya and JEV-9B."""
    provider, api_model = MODELS[model]
    _, qs = questions(job)
    text = body_text(job, row)
    if provider == "gemini":
        return ("https://generativelanguage.googleapis.com/v1beta/decisions",
                {"model": api_model, "input": text, "questions": qs})
    out = []
    for name, q in qs.items():
        if q["type"] == "noul":
            out.append({"type": "predicate", "name": name, "instructions": q["instructions"]})
        else:
            out.append({"type": "choice", "name": name, "instructions": q["instructions"],
                        "choices": [{"value": k, "description": v} for k, v in q["criteria"].items()]})
    return "https://api.openai.com/v1/decisions", {"model": api_model, "input": text, "questions": out}


def parse_usage(provider: str, d: dict) -> dict:
    u = d.get("usage") or {}
    if provider == "gemini":
        return {"input_tokens": u.get("total_input_tokens", 0), "output_tokens": u.get("total_output_tokens", 0)}
    det = u.get("input_tokens_details") or {}
    return {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
            "cache_write_tokens": det.get("cache_write_tokens", 0)}


def cost(usage: dict) -> float:
    return (usage.get("input_tokens", 0) * USD_PER_M_INPUT
            + usage.get("cache_write_tokens", 0) * USD_PER_M_CACHE_WRITE_EXTRA) / 1e6


def parse(provider: str, job: str, row_id: str, d: dict, latency: float) -> dict:
    """A record in Laya's format. A refused question fails the item; missing or malformed answers are invalid."""
    base = {"id": row_id, "latency_s": latency, "usage": parse_usage(provider, d)}
    _, qs = questions(job)
    try:
        raw = d["answers"] if provider == "gemini" else {a["name"]: a for a in d["answers"]}
        if any(a.get("type") == "refusal" for a in raw.values()):
            return dict(base, status="refused")
        answers = {}
        for qid, q in qs.items():
            a = raw[qid]
            if q["type"] == "noul":
                p = float(a["noul"] if provider == "gemini" else a["probability"])
                probs, pred = {"yes": p, "no": 1 - p}, "yes" if p >= 0.5 else "no"
            else:
                pr = a["probabilities"]
                probs = {k: float(v) for k, v in (pr.items() if provider == "gemini"
                                                  else ((x["value"], x["probability"]) for x in pr))}
                pred = a["choice"]
                if set(probs) != set(q["criteria"]) or pred not in probs:
                    raise ValueError("options do not match")
            if any(not 0 <= v <= 1 for v in probs.values()):
                raise ValueError("probability out of range")
            answers[qid] = {"probs": probs, "pred": pred}
    except (KeyError, TypeError, ValueError, AttributeError):
        return dict(base, status="invalid")
    return dict(base, status="ok", answers=answers)


def http_error(exc: urllib.error.HTTPError, provider: str) -> tuple[bool, str]:
    """(blocked by a content filter?, short reason). Raises H.Stop for billing or key problems. The
    provider's message is left out of the reason: it could repeat document text."""
    raw = exc.read()
    try:
        code = str((json.loads(raw.decode() or "{}").get("error") or {}).get("code") or "")
    except (ValueError, AttributeError):
        code = ""
    if exc.code == 400 and code in BLOCKED:
        return True, code
    H._error(urllib.error.HTTPError(exc.url, exc.code, exc.msg, exc.headers, io.BytesIO(raw)), provider)
    return False, f"HTTP {exc.code} {code}"


def own_spend() -> float:
    return sum(x["usd"] for x in H.ledger() if x["model"] in MODELS)


def estimate(model: str, job: str, dataset: str, todo: list[dict]) -> float:
    seen = [x["usd"] for x in H.ledger() if x["model"] == model and x["job"] == job]
    if seen:
        return len(todo) * 1.5 * sum(seen) / len(seen)
    return sum(len(json.dumps(request(model, job, r)[1])) / 3 * USD_PER_M_INPUT * 1.25 / 1e6 for r in todo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--job", required=True, choices=JOBS)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--approved-usd", type=float, default=0.0)
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()
    provider = MODELS[args.model][0]
    dataset = "rvl" if args.job.startswith("doctype") else "decisions"
    rows = docs.load(dataset, args.split, args.limit,
                     task=args.job.replace("_v2", "") if dataset == "decisions" else None)
    out = cache.path(args.model, args.job, dataset, P.prompt_version(args.job))
    done = cache.done_ids(out)
    todo = [r for r in rows if docs.item_id(r) not in done]
    est = estimate(args.model, args.job, dataset, todo)
    own, total = own_spend(), sum(x["usd"] for x in H.ledger())
    print(f"{args.model} {args.job} on {dataset}/{args.split}: {len(todo)} to run, estimated ${est:.4f}; "
          f"spent ${own:.4f} of the ${OWN_CAP_USD:.2f} Decisions cap, ${total:.2f} of the ${H.TOTAL_CAP_USD:.2f} total cap")
    if args.estimate_only or not todo:
        return
    if est > args.approved_usd:
        raise SystemExit(f"refused: estimate ${est:.4f} exceeds approved ${args.approved_usd:.4f}")
    if own + est > OWN_CAP_USD or total + est > H.TOTAL_CAP_USD:
        raise SystemExit("refused: this run could pass a spending cap")

    load_env()
    key_name = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
    if not os.environ.get(key_name):
        raise SystemExit(f"{key_name} not set")
    key = os.environ[key_name]
    headers = {"Authorization": "Bearer " + key} if provider == "openai" else {"x-goog-api-key": key}
    import truststore  # Windows certificate store (corporate TLS inspection breaks certifi)
    truststore.inject_into_ssl()
    run_usd, errors = 0.0, 0
    for r in todo:
        if run_usd >= args.approved_usd or own + run_usd >= OWN_CAP_USD or total + run_usd >= H.TOTAL_CAP_USD:
            print("stopping: approved spend reached")
            break
        rid = docs.item_id(r)
        url, body = request(args.model, args.job, r)
        rec, why = None, ""
        for attempt in range(5):
            start = time.perf_counter()  # latency of the successful attempt only, without back-off waits
            try:
                d = H._post(url, headers, body)
                rec = parse(provider, args.job, rid, d, time.perf_counter() - start)
                break
            except urllib.error.HTTPError as exc:
                try:
                    blocked, why = http_error(exc, provider)
                except H.Stop:
                    raise SystemExit(f"stopped: billing or key problem (HTTP {exc.code}); nothing cached for this item")
                if blocked:
                    rec = {"id": rid, "status": "refused", "error": why, "latency_s": time.perf_counter() - start, "usage": {}}
                    break
                if exc.code != 429 and exc.code < 500:
                    break
                time.sleep(2 ** attempt * 5)
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as exc:
                why = type(exc).__name__
                time.sleep(2 ** attempt * 5)
        if rec is None:
            errors += 1
            print(f"  {rid}: {why}; not cached (rerun to retry)")
            continue
        usd = cost(rec["usage"])
        run_usd += usd
        with H.ledger_file(args.model, args.job, dataset, args.split).open("a") as f:
            f.write(json.dumps({"id": rid, "model": args.model, "job": args.job, "dataset": dataset,
                                "split": args.split, **rec["usage"], "usd": usd, "time": time.time()}) + "\n")
        cache.append(out, [rec])
    print(f"measured spend this run: ${run_usd:.4f}" + (f"; {errors} request errors not cached" if errors else ""))


if __name__ == "__main__":
    main()
