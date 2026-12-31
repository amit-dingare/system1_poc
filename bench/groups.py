"""Define the two-step document groups from the dev split only.

Types that the zero-shot models confuse with each other on dev go in the same group, so the first
step (pick a group) avoids those confusions and the second step (pick a type within the group)
faces fewer options. Method, fixed before running: add the dev confusion matrices of Laya and
GLiFormer (flat 16-way run), normalize each true-type row and make it symmetric. Then merge
greedily: repeatedly join the two groups with the highest mean pairwise confusion, never letting a
group exceed MAX_SIZE types, until K_GROUPS groups remain. Groups get neutral keys g1..g5.
Writes bench/doc_groups.json, which bench/prompts.py loads.

History (dev only): the first rule, unconstrained average-linkage clustering into 5 groups, put 10
of the 16 types in one group, which leaves the second step almost as hard as the flat question.
The size cap was added for that reason, before any test data was scored.

    python -m bench.groups
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bench import cache, docs, prompts as P

K_GROUPS = 5
MAX_SIZE = 4
OUT = Path(__file__).with_name("doc_groups.json")


def main() -> None:
    types = list(P.DOC_TYPES)
    dev = docs.load("rvl", "dev")
    conf = np.zeros((len(types), len(types)))
    for model in ("laya", "gliformer"):
        recs = cache.load(cache.path(model, "doctype_flat", "rvl", P.prompt_version("doctype_flat")))
        n = 0
        for r in dev:
            rec = recs.get(r["doc_id"])
            if not rec or rec.get("status") != "ok":
                continue
            pred = rec["answers"]["doctype"]["pred"] if "answers" in rec else rec["pred"]
            conf[types.index(r["label"]), types.index(pred)] += 1
            n += 1
        print(f"{model}: {n} usable dev predictions")
    rows = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    sim = (rows + rows.T) / 2
    np.fill_diagonal(sim, 0)
    groups = [[i] for i in range(len(types))]
    while len(groups) > K_GROUPS:
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if len(groups[a]) + len(groups[b]) > MAX_SIZE:
                    continue
                score = float(np.mean([sim[i, j] for i in groups[a] for j in groups[b]]))
                if best is None or score > best[0]:
                    best = (score, a, b)
        if best is None:
            break
        _, a, b = best
        groups[a] = groups[a] + groups[b]
        del groups[b]
    groups = {k: [types[i] for i in sorted(g)] for k, g in enumerate(sorted(groups, key=min))}
    named = {f"g{k + 1}": m for k, m in sorted(groups.items())}  # neutral keys (also safe file names)
    OUT.write_text(json.dumps(named, indent=1))
    for name, members in named.items():
        print(f"  {name}: {members}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
