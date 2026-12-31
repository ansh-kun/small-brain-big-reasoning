"""Build local proxy evaluation sets (labelled, with a `split` field the kit scorer understands).

tune.jsonl    = seen (dev difficulty 1-2) + harder (dev difficulty 3): 10 per family x difficulty (240), seed 0
                + unseen: BIG-Bench Hard tasks (MIT licence) converted to the kit answer format (40 per task)
confirm.jsonl = the remaining 760 dev puzzles + a disjoint 20 per BBH task (used once, for the final choice)
"""
import json, os, random, sys
from collections import defaultdict

KIT, BBH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
dev = [json.loads(l) for l in open(os.path.join(KIT, "dev.jsonl"))]
cells = defaultdict(list)
for r in dev:
    cells[(r["family"], r["difficulty"])].append(r)
rng = random.Random(0)
tune_ids = set()
for k in sorted(cells, key=str):
    c = cells[k][:]
    rng.shuffle(c)
    tune_ids |= {r["id"] for r in c[:10]}
def split_of(r):
    return "seen" if r["difficulty"] <= 2 else "harder"
tune = [{**r, "split": split_of(r)} for r in dev if r["id"] in tune_ids]
confirm = [{**r, "split": split_of(r)} for r in dev if r["id"] not in tune_ids]

TASKS = {  # task: (answer_type, instruction)
    "boolean_expressions": ("word", "Answer with just True or False."),
    "web_of_lies": ("word", "Answer with just Yes or No."),
    "navigate": ("word", "Answer with just Yes or No."),
    "object_counting": ("integer", "Answer with just the number."),
    "multistep_arithmetic_two": ("integer", "Answer with just the number."),
    "date_understanding": ("name", "Answer with just the option letter, for example: C"),
    "logical_deduction_five_objects": ("name", "Answer with just the option letter, for example: C"),
    "tracking_shuffled_objects_five_objects": ("name", "Answer with just the option letter, for example: C"),
    "temporal_sequences": ("name", "Answer with just the option letter, for example: C"),
    "penguins_in_a_table": ("name", "Answer with just the option letter, for example: C"),
    "reasoning_about_colored_objects": ("name", "Answer with just the option letter, for example: C"),
}
for t, (atype, instr) in TASKS.items():
    ex = json.load(open(os.path.join(BBH, t + ".json")))["examples"]
    rng2 = random.Random(1)
    ex = ex[:]
    rng2.shuffle(ex)
    for j, e in enumerate(ex[:60]):
        tgt = e["target"].strip()
        if atype == "name":
            tgt = tgt.strip("()")
        rec = {"id": f"bbh-{t}-{j}", "family": f"bbh_{t}", "difficulty": 0, "answer_type": atype,
               "question": e["input"].strip() + "\n" + instr, "answer": tgt, "split": "unseen"}
        (tune if j < 40 else confirm).append(rec)
for name, rows in (("tune", tune), ("confirm", confirm)):
    with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = defaultdict(int)
    for r in rows:
        c[r["split"]] += 1
    print(name, len(rows), dict(c))
