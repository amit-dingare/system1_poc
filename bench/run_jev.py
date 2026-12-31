"""JEV-9B (autotrust/JEV-9B, now autotrust/AutoTrust-Decider-Mini-9B): System 1 decisions and
document types, run locally. Run inside .venv-jev. Writes raw outputs to the cache in Laya's record
format, so scoring treats both System 1 decision models the same way.

Added after the main test run (2026-12-30), like the hosted comparison models:
- The questions are Laya's, word for word (`run_laya.questions`): same instructions, same criteria,
  same neutral A/B keys in both orders. Nothing was tuned for JEV.
- The model card's own route: transformers' "decision" pipeline with JevForDecision, the System 1
  LoRA of `adapter/` merged into the bf16 weights (as in the card's transformers + peft example), the 24-slot head and the per-kind temperatures of
  `calibration.json`. One prompt (one forward pass) per question.
- The bf16 weights (17.9 GB) don't fit the 12 GB GPU, so accelerate keeps the layers that don't fit
  in CPU RAM (device_map="auto"). Same weights, slower. Nothing is quantized.
- The serving default of 1,024 tokens (head 60 % / tail 40 %) belongs to the card's server; the
  pipeline reads the whole state. Inputs over MAX_TOKENS are cut the same way and marked
  "truncated", which scoring counts as a failure (as for Laya at max_len=8192).
- RVL-CDIP stays local: this script makes no network calls (HF_HUB_OFFLINE=1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("USE_TF", "0")
os.environ["HF_HUB_OFFLINE"] = "1"
# No compiled kernels fetched from the Hub (kernels-community/fla for Qwen3.5's Gated DeltaNet layers):
# unreviewed remote code. transformers then uses its own PyTorch implementation (same math, slower).
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import cache, docs, prompts as P  # noqa: E402
from bench.config import WORK  # noqa: E402
from bench.run_laya import questions, state_for  # noqa: E402  (Laya's question sets, unchanged)

MODEL = "jev-9b"
REPO = "autotrust/AutoTrust-Decider-Mini-9B"   # the card's autotrust/JEV-9B redirects here
REVISION = "7ac669b8fb476ba926491e3d1c39f9330d68dbed"
LOCAL = WORK / "models" / "jev-9b"              # snapshot_download of REVISION (weights, adapter/, head, configs)
MAX_TOKENS = 8192
GPU_GIB = os.environ.get("JEV_GPU_GIB", "10GiB")  # leave headroom for activations on a 12 GB card


def load():
    import torch
    from transformers import AutoTokenizer, JevForDecision, pipeline
    from accelerate import dispatch_model, infer_auto_device_map
    from peft.tuners.lora import LoraLayer
    tok = AutoTokenizer.from_pretrained(str(LOCAL))
    # LoRA layers added to accelerate-offloaded modules stay on the CPU (device mismatch), so the System 1
    # LoRA is merged into the bf16 weights on the CPU first, as in the card's transformers + peft example,
    # and the merged model is then split between the GPU and CPU RAM.
    model = JevForDecision.from_pretrained(str(LOCAL), dtype=torch.bfloat16, device_map="cpu")
    model.load_adapter(str(LOCAL), adapter_kwargs={"subfolder": model.decision_config.adapter})
    for m in model.modules():
        if isinstance(m, LoraLayer):
            m.merge()
    model.decision_config.adapter = None  # merged: the pipeline must not load it again
    no_split = getattr(model.model, "_no_split_modules", None) or []
    device_map = infer_auto_device_map(model, max_memory={0: GPU_GIB, "cpu": "40GiB"},
                                       no_split_module_classes=no_split)
    model = dispatch_model(model, device_map)
    model.eval()
    return pipeline("decision", model=model, tokenizer=tok), tok


def cut_state(state: dict, tok) -> tuple[dict, bool, int]:
    """Cut each text value of the state to its share of MAX_TOKENS (head 60 % / tail 40 %)."""
    total = sum(len(tok(v, add_special_tokens=False)["input_ids"]) for v in state.values())
    if total <= MAX_TOKENS:
        return state, False, total
    out = {}
    for k, v in state.items():
        ids = tok(v, add_special_tokens=False)["input_ids"]
        budget = max(1, int(MAX_TOKENS * len(ids) / total))
        head = int(budget * 0.6)
        out[k] = tok.decode(ids[:head]) + " ... " + tok.decode(ids[len(ids) - (budget - head):])
    return out, True, total


def record(row_id: str, answers: dict | None, error: str | None, latency: float, n_tokens: int,
           truncated: bool) -> dict:
    if error is not None:
        return {"id": row_id, "status": "error", "error": error, "latency_s": latency}
    out = {}
    for qid, a in answers.items():
        if a["type"] == "noul":
            p = float(a["noul"])
            out[qid] = {"probs": {"yes": p, "no": 1 - p}, "pred": "yes" if p >= 0.5 else "no"}
        else:
            out[qid] = {"probs": a["probabilities"], "pred": a["choice"]}
    return {"id": row_id, "status": "truncated" if truncated else "ok", "latency_s": latency,
            "answers": out, "usage": {"state_tokens": n_tokens, "truncated": truncated}, "truncated": truncated}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="discount_v2, duplicate_v2, claim, doctype_flat, doctype_binary")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    task = args.job.split("_v2")[0]
    dataset = "decisions" if task in ("discount", "duplicate", "claim") else "rvl"
    rows = docs.load(dataset, args.split, args.limit, task=task if dataset == "decisions" else None)
    key, qs = questions(args.job)
    out = cache.path(MODEL, args.job, dataset, P.prompt_version(args.job))
    todo = [r for r in rows if docs.item_id(r) not in cache.done_ids(out)]
    print(f"{MODEL} {args.job}: {len(rows)} items, {len(todo)} to run -> {out.name}", flush=True)
    if not todo:
        return
    import torch
    decide, tok = load()
    torch.cuda.reset_peak_memory_stats()
    decide({"state": state_for(todo[0], key), "questions": qs})  # warm-up, not timed, not cached
    for i, r in enumerate(todo, 1):
        rid = docs.item_id(r)
        start = time.perf_counter()
        try:
            state, cut, n = cut_state(state_for(r, key), tok)
            res, err = decide({"state": state, "questions": qs}), None
        except Exception as exc:  # recorded as a failure, never dropped
            res, err, cut, n = None, f"{type(exc).__name__}: {exc}"[:500], False, 0
        cache.append(out, [record(rid, res, err, time.perf_counter() - start, n, cut)])
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    import psutil
    rss = psutil.Process().memory_info().rss / 2**30
    cache.append(cache.path(MODEL, "_runs", dataset, P.prompt_version(args.job)),
                 [{"id": f"{args.job}-{args.split}-{time.time():.0f}", "job": args.job, "n": len(todo),
                   "peak_gpu_gib": round(peak, 2), "rss_gib": round(rss, 2),
                   "gpu_budget": GPU_GIB, "revision": REVISION}])
    print(f"done; peak GPU {peak:.2f} GiB, RSS {rss:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
