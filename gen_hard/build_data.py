#!/usr/bin/env python3
"""Build data_hard/train_hard.jsonl and data_hard/eval_hard.jsonl, then self-check.

  python3 build_data.py [--train-per-level 125] [--eval-per-level 15] [--families a,b]

Train uses seed 1000, eval uses seed 9000 (disjoint RNG streams); eval questions are also
de-duplicated against train, and both against every question in the kit's train/dev/dev_unlabeled.
The internal puzzle spec ('meta') goes to *.meta.jsonl so check_data.py can re-verify later.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import gen_hard  # noqa: E402

REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "data_hard")
KIT = "/Users/ansh/elan-tech/source/kit/small_brain_big_reasoning_starter_kit/data"


def kit_keys():
    keys = set()
    for fn in ("train.jsonl", "dev.jsonl", "dev_unlabeled.jsonl"):
        p = os.path.join(KIT, fn)
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    keys.add(common.qkey(json.loads(line)["question"]))
    return keys


def write(path, recs):
    with open(path, "w") as f, open(path.replace(".jsonl", ".meta.jsonl"), "w") as g:
        for r in recs:
            g.write(json.dumps({"id": r["id"], "meta": r.get("meta")}, ensure_ascii=False) + "\n")
            f.write(json.dumps({k: r[k] for k in ("id", "family", "difficulty", "answer_type",
                                                  "question", "answer", "solution")},
                               ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-level", type=int, default=125)
    ap.add_argument("--eval-per-level", type=int, default=15)
    ap.add_argument("--families", default=",".join(gen_hard.FAMILIES))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seen = kit_keys()
    n_kit = len(seen)
    train, ev = [], []
    for fam in a.families.split(","):
        if not os.path.exists(os.path.join(HERE, f"fam_{fam}.py")):
            print(f"skip {fam}: no module", file=sys.stderr)
            continue
        for lvl in (4, 5):
            t0 = time.time()
            train += gen_hard.generate(fam, a.train_per_level, 1000, lvl, seen=seen)
            ev += gen_hard.generate(fam, a.eval_per_level, 9000, lvl, seen=seen)
            print(f"  {fam} L{lvl}: {time.time() - t0:.1f}s", file=sys.stderr)
    write(os.path.join(OUT, "train_hard.jsonl"), train)
    write(os.path.join(OUT, "eval_hard.jsonl"), ev)
    print(f"kit questions hashed: {n_kit}; wrote {len(train)} train, {len(ev)} eval", file=sys.stderr)


if __name__ == "__main__":
    main()
