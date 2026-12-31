"""Fast batched generation with vLLM (development tool; also used for self-distillation data).

python src/vllm_gen.py --input file.jsonl --base <qwen3 dir> [--adapter dir] --out dir --name tag \
    [--per-cell 0] [--seed 0] [--samples 1] [--temperature 0] [--shard 0/1] [--evaluate-py kit/evaluate.py]

Same prompt and answer extraction as solve.py (non-thinking mode, one fixed system prompt).
Writes <out>/<name>/generations.jsonl, predictions.csv (majority vote over samples), summary.json.
"""
import argparse, csv, json, os, random, re, sys, time
from collections import Counter, defaultdict

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    lines = m[-1].strip().splitlines() if m else []
    ans = lines[0].strip() if lines else ""   # "ANSWER:" followed only by whitespace -> empty answer, never a crash
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]


def subset(rows, per_cell, seed):
    if per_cell <= 0:
        return rows
    cells = defaultdict(list)
    for r in rows:
        cells[(r.get("family"), r.get("difficulty"))].append(r)
    rng, out = random.Random(seed), []
    for k in sorted(cells, key=str):
        c = cells[k][:]
        rng.shuffle(c)
        out += c[:per_cell]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--per-cell", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--evaluate-py")
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    t0 = time.time()
    rows = subset([json.loads(l) for l in open(a.input) if l.strip()], a.per_cell, a.seed)
    k, n = (int(x) for x in a.shard.split("/"))
    rows = rows[k::n]
    llm = LLM(model=a.base, dtype=a.dtype, max_model_len=3072, gpu_memory_utilization=a.gpu_mem, seed=a.seed,
              enable_lora=bool(a.adapter), max_lora_rank=64, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    sp = SamplingParams(n=a.samples, max_tokens=a.max_tokens, seed=a.seed,
                        **(dict(temperature=a.temperature, top_p=a.top_p, top_k=20) if a.temperature > 0 else dict(temperature=0.0)))
    lora = None
    if a.adapter:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, a.adapter)
    t_load = time.time() - t0
    tg = time.time()
    outs = llm.generate(prompts, sp, lora_request=lora)
    wall = time.time() - tg
    ev = None
    if a.evaluate_py:
        sys.path.insert(0, os.path.dirname(a.evaluate_py))
        import evaluate as ev
    od = os.path.join(a.out, a.name)
    os.makedirs(od, exist_ok=True)
    gens, preds, ntok = [], {}, 0
    for r, o in zip(rows, outs):
        votes = []
        for s, c in enumerate(o.outputs):
            nt = len(c.token_ids)
            ntok += nt
            ans = extract_answer(c.text)
            votes.append(ans)
            gens.append({"id": r["id"], "sample": s, "n_tokens": nt, "answer": ans,
                         "hit_cap": nt >= a.max_tokens, "text": c.text})
        valid = [v for v in votes if v]
        preds[r["id"]] = Counter(valid).most_common(1)[0][0] if valid else ""
    with open(os.path.join(od, "generations.jsonl"), "w") as f:
        for g in gens:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    with open(os.path.join(od, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], preds.get(r["id"], "")])
    fam = defaultdict(lambda: [0, 0])
    for r in rows:
        if "answer" not in r:
            continue
        p = preds.get(r["id"], "")
        ok = (p != "" and ev.normalize_answer(p, r["answer_type"]) == ev.normalize_answer(r["answer"], r["answer_type"])) if ev \
            else p.strip().lower() == str(r["answer"]).strip().lower()
        key = (r.get("split", "all"), r.get("family"))
        fam[key][0] += int(ok)
        fam[key][1] += 1
    split_acc = defaultdict(list)
    for (sp_, f_), (c, t) in fam.items():
        split_acc[sp_].append(c / t)
    split_acc = {s: round(sum(v) / len(v), 4) for s, v in split_acc.items()}
    obj = None
    if ev and any(s in ("seen", "harder", "unseen") for s in split_acc):
        obj = round(ev.objective_from_splits(split_acc), 4)
    import torch, vllm
    s = {"name": a.name, "n": len(rows), "samples": a.samples, "temperature": a.temperature, "adapter": a.adapter,
         "split_acc": split_acc, "objective": obj,
         "per_family": {f"{k[0]}/{k[1]}": f"{c}/{t}" for k, (c, t) in sorted(fam.items(), key=str)},
         "mean_tokens_per_call": round(ntok / max(1, len(gens)), 1),
         "no_answer_rate": round(sum(1 for g in gens if not g["answer"]) / max(1, len(gens)), 4),
         "hit_cap_rate": round(sum(1 for g in gens if g["hit_cap"]) / max(1, len(gens)), 4),
         "load_s": round(t_load, 1), "gen_wall_s": round(wall, 1), "tok_per_s": round(ntok / wall, 1),
         "sec_per_puzzle": round(wall / max(1, len(rows)), 3), "gpu": torch.cuda.get_device_name(0),
         "vllm": vllm.__version__, "torch": torch.__version__}
    json.dump(s, open(os.path.join(od, "summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1), flush=True)


if __name__ == "__main__":
    main()
