"""Extra permissively licensed puzzles for self-distillation (the model's OWN correct answers become targets):
GSM8K train (MIT) and 4 BIG-Bench Hard tasks (MIT) that are NOT in our unseen test set."""
import json, random, sys, os
RAW, OUT = sys.argv[1], sys.argv[2]
rng = random.Random(0)
rows = []
g = []
for l in open(os.path.join(RAW, "gsm8k_train.jsonl")):
    try:
        g.append(json.loads(l))
    except json.JSONDecodeError:
        pass  # partial download: skip broken lines
rng.shuffle(g)
for i, r in enumerate(g[:1500]):
    ans = r["answer"].split("####")[-1].strip().replace(",", "")
    rows.append({"id": f"gsm8k-{i}", "family": "x_gsm8k", "difficulty": 0, "answer_type": "integer",
                 "question": r["question"].strip() + "\nAnswer with just the number.", "answer": ans})
spec = {"formal_fallacies": ("word", "Answer with just valid or invalid."),
        "dyck_languages": ("sequence", "Answer with just the closing brackets, separated by spaces."),
        "word_sorting": ("sequence", "Answer with just the sorted words, separated by spaces."),
        "geometric_shapes": ("name", "Answer with just the option letter, for example: C")}
for t, (atype, instr) in spec.items():
    for i, e in enumerate(json.load(open(os.path.join(RAW, f"bbh_{t}.json")))["examples"]):
        tgt = e["target"].strip()
        if atype == "name":
            tgt = tgt.strip("()")
        rows.append({"id": f"x-{t}-{i}", "family": f"x_{t}", "difficulty": 0, "answer_type": atype,
                     "question": e["input"].strip() + "\n" + instr, "answer": tgt})
with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows))
