"""Replays answer-selection policies on cached generations (results/cached_generations, vLLM, tune proxy). CPU only.
Run from the repo root: python tools/error_analysis.py
"""
import json, sys, os, re
from collections import Counter, defaultdict
sys.path.insert(0, 'kit'); import evaluate as ev
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'cached_generations')
labels = {json.loads(l)['id']: json.loads(l) for l in open('data_eval/tune.jsonl')}
def load(p):
    d = defaultdict(list)
    for l in open(p):
        g = json.loads(l); d[g['id']].append((g['answer'], g.get('n_tokens', 0), g.get('hit_cap', False)))
    return d
A = load(f'{C}/A2_greedy_tune.jsonl'); AV = load(f'{C}/A2_vote8_tune.jsonl')
B = load(f'{C}/base_greedy_tune.jsonl'); BV = load(f'{C}/base_vote8_tune.jsonl')
def key(x):
    x = x.strip().strip("*_`\"' ").rstrip(".").lower(); x = re.sub(r"^(the|a|an)\s+", "", x); return re.sub(r"\s+", " ", x.replace(",", ""))
def ok(i, a):
    l = labels[i]; return bool(a) and ev.normalize_answer(a, l['answer_type']) == ev.normalize_answer(str(l['answer']), l['answer_type'])
def pool(i):
    c, f = Counter(), {}
    for x, _, _ in AV[i]:
        if x: c[key(x)] += 1.25; f.setdefault(key(x), x)
    for x, _, _ in BV[i]:
        if x: c[key(x)] += 1; f.setdefault(key(x), x)
    return f[c.most_common(1)[0][0]] if c else ""
fam = defaultdict(lambda: [0, 0, 0, 0])
cats = Counter()
for i, l in labels.items():
    sp = 'unseen' if l['id'].startswith('bbh') else ('harder' if l['difficulty'] == 3 else 'seen')
    f = l['family'] if sp != 'unseen' else 'BBH:' + l['family'].replace('bbh_', '')
    k = f if sp == 'unseen' else f"{f}"
    r = fam[(sp if sp != 'seen' else 'seen', k)]
    r[0] += 1; r[1] += ok(i, B[i][0][0]); r[2] += ok(i, A[i][0][0]); r[3] += ok(i, pool(i))
    p = pool(i)
    if not ok(i, p):
        allv = [x for x, _, _ in AV[i] + BV[i] if x]
        cnt = Counter(key(x) for x in allv)
        anycorrect = any(ok(i, x) for x in allv)
        if not allv: cats['no answer in any of 16'] += 1
        elif not anycorrect and len(cnt) == 1: cats['all 16 agree on the same wrong answer'] += 1
        elif not anycorrect: cats['no sample correct, answers scattered'] += 1
        else: cats['correct answer present but outvoted'] += 1
print("split,family,n,base_greedy,A2_greedy,pool8+8")
for (sp, f), r in sorted(fam.items()):
    print(f"{sp},{f},{r[0]},{r[1]},{r[2]},{r[3]}")
tot = sum(cats.values()); print("pool errors", tot, dict(cats))
hc = sum(1 for v in BV.values() for x in v if x[2]) / sum(len(v) for v in BV.values()); hca = sum(1 for v in AV.values() for x in v if x[2]) / sum(len(v) for v in AV.values())
na = sum(1 for v in BV.values() for x in v if not x[0]) / sum(len(v) for v in BV.values()); naa = sum(1 for v in AV.values() for x in v if not x[0]) / sum(len(v) for v in AV.values())
print(f"hit 1024 cap: base {hc:.3f} adapter {hca:.3f}; no ANSWER line: base {na:.3f} adapter {naa:.3f}")
