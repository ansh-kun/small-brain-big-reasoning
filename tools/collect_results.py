"""Collect every summary.json under the given folders into results/ablations.csv (one row per evaluated config).
This single file feeds the README, report tables and video, so no number is typed by hand."""
import csv, glob, json, os, sys
rows = []
for root in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(root, "**", "summary.json"), recursive=True)):
        s = json.load(open(f))
        sa = s.get("split_acc") or {}
        rows.append({"source": os.path.relpath(f, root), "name": s.get("name") or s.get("mode"),
                     "adapter": (s.get("adapter") or "")[-40:], "samples": s.get("samples"),
                     "temperature": s.get("temperature"), "n": s.get("n"),
                     "seen": sa.get("seen"), "harder": sa.get("harder"), "unseen": sa.get("unseen"),
                     "objective": s.get("objective"), "macro_acc_dev": s.get("macro_acc_over_families"),
                     "tok_per_call": s.get("mean_tokens_per_call"), "no_answer": s.get("no_answer_rate"),
                     "hit_cap": s.get("hit_cap_rate"), "sec_per_puzzle": s.get("sec_per_puzzle"),
                     "gpu": s.get("gpu"), "engine": "vllm " + s["vllm"] if s.get("vllm") else "transformers"})
os.makedirs("results", exist_ok=True)
with open("results/ablations.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['name'][:28]:28s} obj={r['objective']} seen={r['seen']} harder={r['harder']} unseen={r['unseen']} "
          f"dev={r['macro_acc_dev']} tok={r['tok_per_call']} s/puz={r['sec_per_puzzle']}")
