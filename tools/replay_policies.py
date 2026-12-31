"""Replays answer-selection policies on cached generations (results/cached_generations, vLLM, tune proxy). CPU only.
Run from the repo root: python tools/replay_policies.py
"""
import json, sys, os, re
from collections import Counter, defaultdict
sys.path.insert(0, 'kit'); import evaluate as ev
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'cached_generations')
labels = [json.loads(l) for l in open('data_eval/tune.jsonl')]
def load(p):
    d = defaultdict(list)
    for l in open(p):
        g = json.loads(l); d[g['id']].append(g['answer'])
    return d
A = load(f'{C}/A2_greedy_tune.jsonl'); AV = load(f'{C}/A2_vote8_tune.jsonl')
B = load(f'{C}/base_greedy_tune.jsonl'); BV = load(f'{C}/base_vote8_tune.jsonl')
def key(x):
    x = x.strip().strip("*_`\"' ").rstrip(".").lower(); x = re.sub(r"^(the|a|an)\s+", "", x); return re.sub(r"\s+", " ", x.replace(",", ""))
def maj(vs, wa=None):
    c, f = Counter(), {}
    for x, w in vs:
        if x: c[key(x)] += w; f.setdefault(key(x), x)
    return f[c.most_common(1)[0][0]] if c else ""
def run(name, fn):
    cost = [0]
    pred = {}
    for l in labels:
        a, n = fn(l['id']); pred[l['id']] = a; cost[0] += n
    obj, sa, _ = ev.score(pred, labels)
    print(f"{name:55s} obj={obj:.4f} gens/puzzle={cost[0]/len(labels):.2f} {({k: round(v,3) for k,v in sa.items()})}")
agree = sum(1 for l in labels if A[l['id']][0] and key(A[l['id']][0]) == key(B[l['id']][0] or '')) / len(labels)
print("greedy agree fraction", round(agree, 3))
for k in (1, 2, 3, 4, 6, 8):
    def f(i, k=k):
        a, b = A[i][0], B[i][0]
        if a and b and key(a) == key(b): return a, 2
        return maj([(a, 1.25), (b, 1)] + [(x, 1.25) for x in AV[i][:k]] + [(x, 1) for x in BV[i][:k]]), 2 + 2 * k
    run(f"gate greedy agree, else greedy+{k}+{k} pool", f)
    def g(i, k=k):
        a, b = A[i][0], B[i][0]
        if a and b and key(a) == key(b): return a, 2
        return maj([(x, 1.25) for x in AV[i][:k]] + [(x, 1) for x in BV[i][:k]] + [(a, 1.25), (b, 1)]), 2 + 2 * k
for k in (2, 4):
    run(f"no gate greedy+{k}+{k}", lambda i, k=k: (maj([(A[i][0], 1.25), (B[i][0], 1)] + [(x, 1.25) for x in AV[i][:k]] + [(x, 1) for x in BV[i][:k]]), 2 + 2 * k))
# sequential: greedy agree -> done; else +2+2, if leader has margin>=? stop
def seq(i, rounds=4, margin=2.0):
    a, b = A[i][0], B[i][0]; vs = [(a, 1.25), (b, 1)]; n = 2
    if a and b and key(a) == key(b): return a, n
    for r in range(rounds):
        vs += [(x, 1.25) for x in AV[i][2*r:2*r+2]] + [(x, 1) for x in BV[i][2*r:2*r+2]]; n += 4
        c = Counter()
        for x, w in vs:
            if x: c[key(x)] += w
        top = c.most_common(2)
        if len(top) == 1 or top[0][1] - top[1][1] >= margin * 2: break
    return maj(vs), n
for m in (1.0, 1.5, 2.0):
    run(f"sequential margin {m}", lambda i, m=m: seq(i, 4, m))
for wa in (1.0, 1.1, 1.25, 1.5):
    run(f"full pool 8+8 weight {wa}", lambda i, wa=wa: (maj([(x, wa) for x in AV[i]] + [(x, 1) for x in BV[i]]), 16))
    run(f"full pool 8+8 + greedy pair weight {wa}", lambda i, wa=wa: (maj([(A[i][0], wa), (B[i][0], 1)] + [(x, wa) for x in AV[i]] + [(x, 1) for x in BV[i]]), 18))
def seqw(i, wa, margin=2.0):
    a, b = A[i][0], B[i][0]; vs = [(a, wa), (b, 1)]; n = 2
    if a and b and key(a) == key(b): return a, n
    for r in range(3):
        vs += [(x, wa) for x in AV[i][2*r:2*r+2]] + [(x, 1) for x in BV[i][2*r:2*r+2]]; n += 4
        c = Counter()
        for x, w in vs:
            if x: c[key(x)] += w
        top = c.most_common(2)
        if top and (top[0][1] - (top[1][1] if len(top) > 1 else 0)) >= margin: break
    return maj(vs), n
for wa in (1.0, 1.25):
    run(f"solve.py exact policy (3 sampled rounds) weight {wa}", lambda i, wa=wa: seqw(i, wa))
# score of the solve.py policy when only the first k sampled rounds finish (time limit), weight 1.25
def seqk(i, k, wa=1.25, margin=2.0):
    a, b = A[i][0], B[i][0]; vs = [(a, wa), (b, 1)]; n = 2
    if a and b and key(a) == key(b): return a, n
    for r in range(k):
        vs += [(x, wa) for x in AV[i][2*r:2*r+2]] + [(x, 1) for x in BV[i][2*r:2*r+2]]; n += 4
        c = Counter()
        for x, w in vs:
            if x: c[key(x)] += w
        top = c.most_common(2)
        if top and (top[0][1] - (top[1][1] if len(top) > 1 else 0)) >= margin: break
    return maj(vs), n
for k in range(0, 5):
    run(f"solve.py policy, {k} sampled rounds finished", lambda i, k=k: seqk(i, k))
