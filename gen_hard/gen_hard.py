#!/usr/bin/env python3
"""Generate harder (difficulty 4/5) puzzles in the starter-kit format.

Usage:
  python3 gen_hard.py --family seating --n 100 --seed 1 --level 4 --out f.jsonl
  python3 gen_hard.py --family all --n 10 --seed 1 --level 5 --out f.jsonl

Every record is checked by the family's independent verify() and by the shared format
checks before it is written. Python stdlib only.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

FAMILIES = ["seating", "blood", "scheduling", "direction", "coding", "series", "calendar", "arith"]


def load(family):
    return importlib.import_module("fam_" + family)


def generate(family, n, seed, level, seen=None, max_tries_factor=200, log=sys.stderr):
    """Yield up to n verified, de-duplicated records. `seen` = set of qkeys to avoid."""
    mod = load(family)
    seen = set() if seen is None else seen
    out, tries, rejects = [], 0, {}
    # one RNG per record attempt, derived from (family, seed, level, attempt) -> reproducible
    while len(out) < n and tries < n * max_tries_factor:
        rng = random.Random(f"{family}|{seed}|{level}|{tries}")
        tries += 1
        try:
            r = mod.generate(rng, level)
        except Exception as e:  # a generator bug must not kill a long run, but is reported
            rejects["exception:" + type(e).__name__] = rejects.get("exception:" + type(e).__name__, 0) + 1
            continue
        if r is None:
            rejects["gen-none"] = rejects.get("gen-none", 0) + 1
            continue
        rec = {"id": "", "family": family, "difficulty": level, "answer_type": r["answer_type"],
               "question": r["question"], "answer": str(r["answer"]), "solution": r["solution"],
               "meta": r.get("meta")}
        why = common.check_record(rec)
        if not why:
            try:
                ok = mod.verify(rec)
            except Exception as e:
                ok, why = False, "verify-exception:" + type(e).__name__
            if not ok and not why:
                why = "verify-failed"
        if why:
            rejects[why] = rejects.get(why, 0) + 1
            continue
        k = common.qkey(rec["question"])
        if k in seen:
            rejects["duplicate"] = rejects.get("duplicate", 0) + 1
            continue
        seen.add(k)
        rec["id"] = common.make_id(family, rec["question"])
        out.append(rec)
    if log is not None:
        print(f"[{family} L{level} seed={seed}] kept {len(out)}/{n} after {tries} tries; "
              f"rejects={rejects}", file=log)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, help="one of %s or 'all'" % ", ".join(FAMILIES))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=int, choices=[4, 5], default=4)
    ap.add_argument("--out", default="-")
    ap.add_argument("--keep-meta", action="store_true", help="keep the internal 'meta' spec field")
    a = ap.parse_args()
    fams = FAMILIES if a.family == "all" else [a.family]
    f = sys.stdout if a.out == "-" else open(a.out, "w")
    for fam in fams:
        for rec in generate(fam, a.n, a.seed, a.level):
            if not a.keep_meta:
                rec.pop("meta", None)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if f is not sys.stdout:
        f.close()


if __name__ == "__main__":
    main()
