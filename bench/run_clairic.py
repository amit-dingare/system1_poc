"""Clairic Flash through Cloudflare Workers AI (hosted), for extraction on synthetic invoices and
CORD only. Run inside .venv-core.

Safeguards:
- RVL-CDIP (config.LOCAL_ONLY_DATASETS) is refused before any request is built.
- Keys come from the environment / .env and are never printed or written to the cache.
- Paid calls need --approved-usd. The script first prints an estimate; it refuses to start if the
  estimate exceeds the approval and stops as soon as measured spend reaches it.
  Price: $0.10 per million input tokens (Workers AI pricing page, 2026-12-23); output is free;
  every internal pass re-bills the input, which usage.input_tokens already includes.
- At most 4 images per request (model card). Workers AI documents 32; the stricter card limit is used.

Fields: amounts use `number` with `source_only: true`, so the model selects printed numbers and
is never asked to compute one (the API refuses source_only on row properties). Line items are a
`list` of `object` rows with `properties`. --textual requests every field as `text` instead.
Estimates use 1.5x the measured mean tokens per document for the same dataset and mode.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import cache, docs, prompts as P  # noqa: E402
from bench.config import DATA, LOCAL_ONLY_DATASETS, load_env  # noqa: E402

MODEL_ID = "@cf/cloudflare/clairic-flash"
USD_PER_M_INPUT = 0.10
TOTAL_CAP_USD = 20.00  # approved by the user on 2026-12-28 (raised from $2) for all Clairic calls combined
ENDPOINT = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/" + MODEL_ID


def field_specs(labeled: list[str], textual: bool = False) -> dict:
    """textual=True (the `_textual` variant): every field is `text`, so the model copies the printed
    value and bench/normalize.py parses it; otherwise amounts are numbers and dates are dates."""
    specs = {}
    for name in labeled:
        if name == "line_items":
            continue
        if textual:
            desc = P.AMOUNT_FIELDS.get(name) or P.HEADER_FIELDS[name]
            specs[name] = {"type": "text", "instructions": desc}
        elif name in P.AMOUNT_FIELDS:
            specs[name] = {"type": "number", "source_only": True, "instructions": P.AMOUNT_FIELDS[name]}
        elif name in ("invoice_date", "due_date"):
            specs[name] = {"type": "date", "instructions": P.HEADER_FIELDS[name]}
        else:
            specs[name] = {"type": "text", "instructions": P.HEADER_FIELDS[name]}
    if "line_items" in labeled:
        props = {"description": {"type": "text", "instructions": P.LINE_FIELDS["description"]}}
        for c in ("quantity", "unit_price", "line_amount"):
            # the API rejects source_only on row properties ("scalar numbers and number lists" only)
            props[c] = {"type": "text" if textual else "number", "instructions": P.LINE_FIELDS[c]}
        specs["line_items"] = {"type": "list", "instructions": P.LINE_ITEMS,
                               "items": {"type": "object", "properties": props}}
    return specs


def render_text_image(text: str) -> bytes:
    """Synthetic invoices have no scan: draw the same text on a white page (monospace)."""
    from PIL import Image, ImageDraw, ImageFont
    font_path = Path("C:/Windows/Fonts/consola.ttf")
    font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default()
    lines = text.splitlines() or [""]
    width = max(1, max(len(l) for l in lines)) * 11 + 80
    height = len(lines) * 26 + 80
    img = Image.new("RGB", (max(width, 900), max(height, 600)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((40, 40 + i * 26), line, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def image_data_url(row: dict) -> str:
    from PIL import Image
    if row.get("pdf_path"):
        raise ValueError("PDF documents are sent through `documents`, not `images`")
    if row.get("image_path"):
        img = Image.open(row["image_path"]).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data, mime = buf.getvalue(), "image/jpeg"
        if len(data) > 4 * 2**20:  # card/API limit: 4 MiB per embedded image
            img.thumbnail((2000, 2000))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            data = buf.getvalue()
    else:
        data, mime = render_text_image(row["text"]), "image/png"
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def build_request(row: dict, mode: str, textual: bool = False) -> dict:
    body = {"model": MODEL_ID, "fields": field_specs(row["labeled_fields"], textual)}
    if mode == "text":
        body["state"] = row["text"]
    else:
        body["state"] = "Read the attached document."
        if row.get("pdf_path"):  # DocILE: the original PDF (1-3 pages, within the 4-page limit)
            pdf = Path(row["pdf_path"]).read_bytes()
            body["documents"] = ["data:application/pdf;base64," + base64.b64encode(pdf).decode("ascii")]
        else:
            body["images"] = [image_data_url(row)]
    return body


def estimate_tokens(row: dict, mode: str, passes: int = 4) -> int:
    schema = len(json.dumps(field_specs(row["labeled_fields"]))) // 3
    if mode == "text":
        state = len(row["text"]) // 3
    else:
        from PIL import Image
        if row.get("pdf_path"):
            return (row.get("page_count", 1) * (1700 // 32 + 1) * (2200 // 32 + 1) + schema) * passes
        if row.get("image_path"):
            w, h = Image.open(row["image_path"]).size
        else:
            lines = row["text"].splitlines()
            w, h = max(900, max(len(l) for l in lines) * 11 + 80), max(600, len(lines) * 26 + 80)
        state = (w // 32 + 1) * (h // 32 + 1) + 2
    return (state + schema) * passes


def parse(row_id: str, resp: dict, latency: float) -> dict:
    """The API sets `truncated` when any answer is incomplete or invalid. A scalar the API could not
    parse (valid: false, e.g. "Rp 54.000" as a number) is recorded in invalid_fields and scored as
    wrong; the document fails as a whole only if an answer is incomplete or the line list is invalid.
    `api_truncated` keeps the API's flag for the strict count in the report."""
    body = resp.get("result", resp) if isinstance(resp, dict) else {}
    answers = body.get("answers") or {}
    fields, conf, lines, line_conf, invalid, incomplete = {}, {}, None, None, [], []
    for name, a in answers.items():
        value = a.get("value")
        if a.get("complete") is False:
            incomplete.append(name)
        if name == "line_items":
            if a.get("valid") is False:
                incomplete.append(name)
            lines = [r for r in (value or []) if isinstance(r, dict)]
            confs = [c for c in (a.get("confidences") or []) if c is not None]
            line_conf = min(confs) if confs else a.get("confidence")
            continue
        if a.get("valid") is False:
            invalid.append(name)
            value = None
        fields[name] = value
        c = a.get("p_null") if value is None else a.get("confidence")
        if c is not None:
            conf[name] = float(c)
    status = "truncated" if incomplete else "ok"
    return {"id": row_id, "status": status, "fields": fields, "conf": conf, "invalid_fields": invalid,
            "incomplete_fields": incomplete, "line_items": lines, "line_conf": line_conf,
            "usage": body.get("usage"), "api_truncated": bool(body.get("truncated")), "truncated": bool(incomplete),
            "latency_s": latency, "raw": body}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["synthetic", "cord", "docile"])
    ap.add_argument("--mode", default="text", choices=["text", "image"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--approved-usd", type=float, default=0.0,
                    help="spend allowed for this run; all runs together never exceed TOTAL_CAP_USD")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--textual", action="store_true", help="variant: request every field as text")
    args = ap.parse_args()
    if args.dataset in LOCAL_ONLY_DATASETS:
        raise SystemExit("refused: this dataset may contain personal data and is processed locally only")

    rows = docs.load(args.dataset, args.split, args.limit)
    job = ("extract" if args.mode == "text" else "extract_image") + ("_textual" if args.textual else "")
    out = cache.path("clairic-flash", job, args.dataset, P.prompt_version(job))
    todo = [r for r in rows if r["doc_id"] not in cache.done_ids(out)]
    from bench.config import CACHE
    ledger = CACHE / "clairic_spend.jsonl"
    spent = [json.loads(l) for l in ledger.open()] if ledger.exists() else []
    # Estimate from measured calls on the same dataset and mode (the heuristic undercounts passes).
    base_job = job.replace("_textual", "")
    seen = [x["tokens"] for x in spent if x["dataset"] == args.dataset and x["job"].replace("_textual", "") == base_job]
    est_tokens = (int(len(todo) * 1.5 * sum(seen) / len(seen)) if seen
                  else sum(estimate_tokens(r, args.mode, passes=50) for r in todo))
    est_usd = est_tokens / 1e6 * USD_PER_M_INPUT
    print(f"clairic-flash {job} on {args.dataset}/{args.split}: {len(todo)} docs to run, "
          f"estimated {est_tokens:,} input tokens = ${est_usd:.4f} (before the free daily allocation)")
    if args.estimate_only or not todo:
        return
    spent_before = sum(x["usd"] for x in spent)
    print(f"spent so far on Clairic: ${spent_before:.4f} of the ${TOTAL_CAP_USD:.2f} cap")
    if est_usd > args.approved_usd:
        raise SystemExit(f"refused: estimate ${est_usd:.4f} exceeds approved ${args.approved_usd:.4f}")
    # Total cap: refuse if the expected cost (measured mean, without the 1.5x margin) would pass it;
    # the check before every call below stops the run at the cap in any case.
    expected_usd = est_usd / 1.5 if seen else est_usd
    if spent_before + expected_usd > TOTAL_CAP_USD:
        raise SystemExit(f"refused: this run would pass the ${TOTAL_CAP_USD:.2f} total cap")

    load_env()
    account, token = os.environ.get("CLOUDFLARE_ACCOUNT_ID"), os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        raise SystemExit("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN not set")
    import truststore  # use the Windows certificate store (corporate TLS inspection breaks certifi)
    truststore.inject_into_ssl()
    import requests
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    url = ENDPOINT.format(account=account)
    spent_tokens = 0
    for r in todo:
        run_usd = spent_tokens / 1e6 * USD_PER_M_INPUT
        if run_usd >= args.approved_usd or spent_before + run_usd >= TOTAL_CAP_USD:
            print("stopping: approved spend reached")
            break
        body = build_request(r, args.mode, args.textual)
        rec = None
        for attempt in range(4):
            start = time.perf_counter()
            try:
                resp = session.post(url, json=body, timeout=300)
            except Exception as exc:  # network trouble is not a model answer: retry, never cache it
                print(f"  {r['doc_id']}: {type(exc).__name__}, retry {attempt + 1}")  # type only: no URL
                time.sleep(5 * (attempt + 1))
                continue
            latency = time.perf_counter() - start
            if resp.status_code == 429 and "daily free allocation" in resp.text:
                raise SystemExit("stopped: Cloudflare daily free allocation used up (account is on the free "
                                 "Workers plan); nothing cached for the remaining documents")
            if resp.status_code == 429 or resp.status_code >= 500:  # rate limit / server error: retry
                time.sleep(5 * (attempt + 1))
                continue
            if resp.status_code != 200:  # a request the model rejected: a real failure, cached
                rec = {"id": r["doc_id"], "status": "error", "latency_s": latency,
                       "error": f"HTTP {resp.status_code}: {resp.text[:400]}".replace(account, "<account>")}
            else:
                try:
                    rec = parse(r["doc_id"], resp.json(), latency)
                except ValueError:
                    rec = {"id": r["doc_id"], "status": "invalid", "latency_s": latency, "error": "response is not JSON"}
                used = int((rec.get("usage") or {}).get("input_tokens") or 0)
                spent_tokens += used
                with ledger.open("a") as f:
                    f.write(json.dumps({"id": r["doc_id"], "job": job, "dataset": args.dataset, "tokens": used,
                                        "usd": used / 1e6 * USD_PER_M_INPUT, "time": time.time()}) + "\n")
            break
        if rec is None:
            print(f"  {r['doc_id']}: no answer after 4 attempts; not cached, rerun to retry")
            continue
        cache.append(out, [rec])
    print(f"measured input tokens: {spent_tokens:,} = ${spent_tokens / 1e6 * USD_PER_M_INPUT:.4f}")


if __name__ == "__main__":
    main()
