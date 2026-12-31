#!/usr/bin/env python3
"""Independent self-check of data_hard/*.jsonl.

Re-runs each family's verify() on every record (with meta from the sidecar), the shared format
checks, duplicate checks (within/between files and against all kit questions), and prints counts
plus mean question/solution length (chars, and a rough ~chars/4 token estimate) per family/level.
"""
from __future__ import annotations

import collections
import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from build_data import OUT, kit_keys  # noqa: E402


def load(name):
    p = os.path.join(OUT, name)
    recs = [json.loads(l) for l in open(p)]
    meta = {m["id"]: m["meta"] for m in map(json.loads, open(p.replace(".jsonl", ".meta.jsonl")))}
    for r in recs:
        r["meta"] = meta.get(r["id"])
    return recs


def main():
    kit = kit_keys()
    bad = 0
    keys = {}
    for name in ("train_hard.jsonl", "eval_hard.jsonl"):
        recs = load(name)
        stats = collections.defaultdict(list)
        ats = collections.defaultdict(collections.Counter)
        for r in recs:
            mod = importlib.import_module("fam_" + r["family"])
            why = common.check_record(r)
            if not why and not mod.verify(r):
                why = "verify failed"
            if not r["id"].startswith("h"):
                why = "id lacks h prefix"
            k = common.qkey(r["question"])
            if k in kit:
                why = "duplicate of a kit question"
            if k in keys:
                why = f"duplicate of {keys[k]}"
            keys[k] = r["id"]
            if why:
                bad += 1
                print("BAD", name, r["id"], why)
            stats[(r["family"], r["difficulty"])].append((len(r["question"]), len(r["solution"])))
            ats[r["family"]][r["answer_type"]] += 1
        print(f"\n{name}: {len(recs)} records")
        print(f"{'family':11s} lvl    n  q_chars  sol_chars  sol_max  ~sol_tok")
        for (f, d), v in sorted(stats.items()):
            qs = sum(x for x, _ in v) / len(v)
            ss = sum(y for _, y in v) / len(v)
            print(f"{f:11s} {d:3d} {len(v):4d} {qs:8.0f} {ss:10.0f} {max(y for _, y in v):8d} {ss / 4:9.0f}")
        for f, c in sorted(ats.items()):
            print(f"  {f}: {dict(c)}")
    print(f"\nproblems: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
