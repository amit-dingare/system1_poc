"""Laya (classic encoder, laya==0.7.0, convaiinnovations/laya-multilingual) for decisions and
document types. Run inside .venv-laya. Writes raw outputs to the cache; scoring happens elsewhere.

Every call passes max_len=8192 (the card: short inputs are unchanged; the default 1,024 would cut
long documents) and records Laya's own truncation flag. Truncated answers are failures.

Questions per job (same wording as prompts.py):
  discount, duplicate: a `noul` question and a two-option `choice` with neutral keys, asked in
                       both orders (ab: A = yes; ba: A = no), to test the card's warning that
                       `noul` under-reports "true" and to detect a first-option preference;
  claim:               a 4-option `choice`;
  doctype_flat:        16-option `choice` with one-sentence descriptions;
  doctype_binary:      invoice vs other;
  doctype_group / doctype_within: the two-step run (groups defined on dev, see bench/groups.py).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import cache, docs, prompts as P  # noqa: E402
from bench.config import HF_CACHE, PINS, snapshot_path  # noqa: E402

MODEL = "laya"


def questions(job: str, group: str | None = None) -> tuple[str, dict]:
    """State key and question set for a job."""
    # ab: A = yes, B = no. ba: the same two options with the keys swapped (A = no), to separate
    # a real answer from a preference for the first option. Scoring maps both back to yes/no.
    if job.split("_v2")[0] in ("discount", "duplicate"):
        v2, job = job.endswith("_v2"), job.split("_v2")[0]
        q = (P.QUESTIONS_V2 if v2 else P.QUESTIONS)[job]
        ab = ((P.DISCOUNT_AB_V2 if v2 else P.DISCOUNT_AB) if job == "discount"
              else (P.DUPLICATE_AB_V2 if v2 else P.DUPLICATE_AB))
        return ("invoice" if job == "discount" else "pair"), {
            "noul": {"type": "noul", "instructions": q},
            "ab": {"type": "choice", "instructions": q, "criteria": ab},
            "ba": {"type": "choice", "instructions": q, "criteria": {"A": ab["B"], "B": ab["A"]}}}
    if job == "claim":
        return "invoice", {"claim": {"type": "choice", "instructions": P.QUESTIONS["claim"], "criteria": P.CLAIM_TYPES}}
    if job == "doctype_flat":
        return "page", {"doctype": {"type": "choice", "instructions": P.QUESTIONS["doctype"], "criteria": P.DOC_TYPES}}
    if job == "doctype_binary":
        return "page", {"doctype": {"type": "choice", "instructions": P.QUESTIONS["doctype"], "criteria": P.INVOICE_VS_REST}}
    if job == "doctype_group":
        groups = P.DOC_GROUPS or {}
        crit = {g: "; ".join(P.DOC_TYPES[t].rstrip(".") for t in types) + "." for g, types in groups.items()}
        return "page", {"group": {"type": "choice", "instructions": P.QUESTIONS["doctype"], "criteria": crit}}
    if job == "doctype_within":
        types = (P.DOC_GROUPS or {})[group]
        if len(types) == 1:
            return "page", {}
        return "page", {"doctype": {"type": "choice", "instructions": P.QUESTIONS["doctype"],
                                    "criteria": {t: P.DOC_TYPES[t] for t in types}}}
    raise ValueError(job)


def state_for(row: dict, key: str) -> dict:
    if key == "pair":
        return {"invoice_a": row["invoice_a"], "invoice_b": row["invoice_b"]}
    return {key: row["invoice"] if key == "invoice" else row["text"]}


def record(row_id: str, result: dict | None, error: str | None, latency: float) -> dict:
    if error is not None:
        return {"id": row_id, "status": "error", "error": error, "latency_s": latency}
    usage = result.get("usage", {})
    answers = {}
    for qid, a in result["answers"].items():
        if a["type"] == "noul":
            p = float(a["noul"])
            answers[qid] = {"probs": {"yes": p, "no": 1 - p}, "pred": "yes" if p >= 0.5 else "no"}
        else:
            answers[qid] = {"probs": a["probabilities"], "pred": a["choice"]}
    truncated = bool(usage.get("truncated"))
    return {"id": row_id, "status": "truncated" if truncated else "ok", "latency_s": latency,
            "answers": answers, "usage": usage, "truncated": truncated}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--group", help="for doctype_within: the group whose types to choose among (run on every page; scoring routes by the predicted group)")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import laya
    import torch

    task = args.job.split("_v2")[0]
    dataset = "decisions" if task in ("discount", "duplicate", "claim") else "rvl"
    rows = docs.load(dataset, args.split, args.limit, task=task if dataset == "decisions" else None)
    key, qs = questions(args.job, args.group)
    job_name = args.job + (f"__{args.group}" if args.group else "")
    out = cache.path(MODEL, job_name, dataset, P.prompt_version(job_name))
    todo = [r for r in rows if docs.item_id(r) not in cache.done_ids(out)]
    print(f"{MODEL} {job_name}: {len(rows)} items, {len(todo)} to run -> {out.name}")
    if not todo:
        return
    repo, rev = PINS["laya"]
    agent = laya.load(str(snapshot_path(repo, rev)))
    torch.cuda.reset_peak_memory_stats()
    for warm in todo[:2]:  # warm-up, not timed, not cached
        agent.predict(state_for(warm, key), qs, max_len=8192)
    for r in todo:
        rid = docs.item_id(r)
        start = time.perf_counter()
        try:
            res, err = agent.predict(state_for(r, key), qs, max_len=8192), None
        except Exception as exc:  # recorded as a failure, never dropped
            res, err = None, f"{type(exc).__name__}: {exc}"[:500]
        cache.append(out, [record(rid, res, err, time.perf_counter() - start)])
    peak = torch.cuda.max_memory_allocated() / 2**30
    import psutil
    rss = psutil.Process().memory_info().rss / 2**30
    cache.append(cache.path(MODEL, "_runs", dataset, P.prompt_version(job_name)),
                 [{"id": f"{job_name}-{args.split}-{time.time():.0f}", "job": job_name, "n": len(todo),
                   "peak_gpu_gib": round(peak, 2), "rss_gib": round(rss, 2)}])
    print(f"done; peak GPU {peak:.2f} GiB")


if __name__ == "__main__":
    main()
