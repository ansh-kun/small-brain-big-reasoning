"""Build self-distillation (rejection-sampling) training rows from the base model's own generations.

python tools/build_rft.py --gens g1.jsonl g2.jsonl --train train.jsonl --evaluate kit/evaluate.py \
    --out data_rft/rft.jsonl [--max-per-puzzle 1] [--gold-fallback]

For each puzzle keep the SHORTEST generations whose extracted answer matches the gold answer (official
normalisation). Puzzles the model never solved fall back to the kit gold solution if --gold-fallback.
The training target is the model's own text, so fine-tuning stays close to its natural distribution.
"""
import argparse, json, os, sys
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--gens", nargs="+", required=True)
ap.add_argument("--train", required=True)
ap.add_argument("--evaluate", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-per-puzzle", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=700)
ap.add_argument("--gold-fallback", action="store_true")
ap.add_argument("--min-correct-binary", type=int, default=3,
                help="for yes/no-style answers a lucky guess is likely: require this many correct samples")
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(a.evaluate)))
import evaluate as ev  # noqa: E402

gold = {}
for l in open(a.train):
    r = json.loads(l)
    gold[r["id"]] = r
by = defaultdict(list)
for f in a.gens:
    for l in open(f):
        g = json.loads(l)
        by[g["id"]].append(g)
stats = defaultdict(lambda: [0, 0, 0])  # family -> [puzzles, solved>=1, fallback]
out = []
for rid, gs in by.items():
    r = gold[rid]
    fam = r["family"]
    stats[fam][0] += 1
    ok = [g for g in gs if g["answer"] and g["n_tokens"] < a.max_tokens and "ANSWER" in g["text"]
          and ev.normalize_answer(g["answer"], r["answer_type"]) == ev.normalize_answer(r["answer"], r["answer_type"])]
    if str(r["answer"]).strip().lower() in {"yes", "no", "true", "false", "valid", "invalid"} and len(ok) < a.min_correct_binary:
        ok = []
    ok.sort(key=lambda g: g["n_tokens"])
    seen = set()
    kept = 0
    for g in ok:
        t = g["text"].strip()
        if t in seen:
            continue
        seen.add(t)
        out.append({**{k: r[k] for k in ("id", "family", "difficulty", "answer_type", "question", "answer")},
                    "target": t, "source": "self", "n_tokens": g["n_tokens"]})
        kept += 1
        if kept >= a.max_per_puzzle:
            break
    if kept:
        stats[fam][1] += 1
    elif a.gold_fallback:
        out.append({**{k: r[k] for k in ("id", "family", "difficulty", "answer_type", "question", "answer")},
                    "target": r["solution"], "source": "gold"})
        stats[fam][2] += 1
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(f"rows: {len(out)}")
for fam, (n, s, fb) in sorted(stats.items()):
    print(f"  {fam:12s} puzzles {n:4d}  solved-by-self {s:4d} ({s / max(1, n):.0%})  gold-fallback {fb}")
