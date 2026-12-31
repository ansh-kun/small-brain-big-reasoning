"""Offline policy simulator: combine cached generations (no GPU) and score each answer-selection rule.

python tools/sim_policy.py --labels data_eval/tune.jsonl --evaluate kit/evaluate.py \
    --run A=path/to/adapter_greedy/generations.jsonl --run AV=path/adapter_vote8/generations.jsonl \
    --run B=path/base_greedy/... --run BV=path/base_vote8/...
Rules only compare model outputs (voting); they never look at the puzzle text.
"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True)
ap.add_argument("--evaluate", required=True)
ap.add_argument("--run", action="append", default=[])
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(a.evaluate)))
import evaluate as ev  # noqa: E402

labels = [json.loads(l) for l in open(a.labels)]
runs = {}
for spec in a.run:
    k, p = spec.split("=", 1)
    d = defaultdict(list)
    for l in open(p):
        g = json.loads(l)
        d[g["id"]].append((g["answer"], g["n_tokens"]))
    runs[k] = d


def key(x):
    x = x.strip().strip("*_`\"' ").rstrip(".").lower()
    x = re.sub(r"^(the|a|an)\s+", "", x)
    return re.sub(r"\s+", " ", x.replace(",", ""))


def maj(answers):
    v = [x for x in answers if x]
    if not v:
        return "", 0.0
    c = Counter(key(x) for x in v)
    top, n = c.most_common(1)[0]
    return next(x for x in v if key(x) == top), n / len(v)


def score(pred):
    obj, sa, _ = ev.score(pred, labels)
    return obj, {k: round(v, 3) for k, v in sa.items()}


def policy(name, fn):
    pred = {l["id"]: fn(l["id"]) for l in labels}
    obj, sa = score(pred)
    print(f"{name:42s} obj={obj:.4f}  {sa}")
    return obj


R = runs
for k in R:
    policy(f"{k}: first sample", lambda i, k=k: (R[k].get(i) or [("", 0)])[0][0])
    if max(len(v) for v in R[k].values()) > 1:
        for n in (3, 5, 8):
            policy(f"{k}: majority of first {n}", lambda i, k=k, n=n: maj([x for x, _ in R[k].get(i, [])[:n]])[0])
if "A" in R and "AV" in R and "BV" in R:
    def gate(i, thr=1.0):
        votes = [x for x, _ in R["A"].get(i, [])] + [x for x, _ in R["AV"].get(i, [])]
        ans, frac = maj(votes)
        if frac >= thr:
            return ans
        b, bf = maj([x for x, _ in R["BV"].get(i, [])])
        return b or ans
    for thr in (1.0, 0.8, 0.6):
        policy(f"gate: adapter agree>={thr} else base-vote", lambda i, t=thr: gate(i, t))
    policy("pool: adapter votes + base votes", lambda i: maj([x for x, _ in R["AV"].get(i, [])] + [x for x, _ in R["BV"].get(i, [])])[0])
if "AV" in R and "BV" in R:
    for n in (1, 2, 3, 4, 6, 8):
        policy(f"pool first {n} adapter + first {n} base", lambda i, n=n: maj([x for x, _ in R["AV"].get(i, [])[:n]] + [x for x, _ in R["BV"].get(i, [])[:n]])[0])
    if "A" in R and "B" in R:
        for n in (1, 2, 3, 4):
            policy(f"pool greedyA+greedyB + {n}+{n} samples", lambda i, n=n: maj([x for x, _ in R["A"].get(i, [])] + [x for x, _ in R["B"].get(i, [])] + [x for x, _ in R["AV"].get(i, [])[:n]] + [x for x, _ in R["BV"].get(i, [])[:n]])[0])
    for wa in (1.5, 2.0):
        def wpool(i, wa=wa):
            c = Counter(); first = {}
            for x, _ in R["AV"].get(i, []):
                if x: c[key(x)] += wa; first.setdefault(key(x), x)
            for x, _ in R["BV"].get(i, []):
                if x: c[key(x)] += 1; first.setdefault(key(x), x)
            return first[c.most_common(1)[0][0]] if c else ""
        policy(f"weighted pool adapter x{wa}", wpool)
    # token cost of pooling (mean tokens per puzzle)
    for k in ("AV", "BV"):
        toks = [t for v in R[k].values() for _, t in v]
        print(f"mean tokens per sample {k}: {sum(toks) / len(toks):.0f}")
