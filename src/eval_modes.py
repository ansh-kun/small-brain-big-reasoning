"""Score inference modes on labelled puzzles (development tool, not used by the organisers).

python src/eval_modes.py --input dev.jsonl --base <qwen3 dir> [--adapter <dir>] --modes nothink,think768 \
    --per-cell 10 --out out_dir [--samples 1] [--temperature 0] [--lora-scale 1.0]

Modes:
  nothink        Qwen3 non-thinking mode, model = base (+adapter if given)
  base_nothink   same but adapter disabled
  think<B>       thinking mode; </think> is forced after B new tokens if still open (total cap 1,024)
  base_think<B>  same, adapter disabled
Writes <out>/<mode>/generations.jsonl, predictions.csv and summary.json (accuracy per family/difficulty,
tokens, throughput). The model alone produces every answer; the code only extracts the last ANSWER line.
"""
import argparse, csv, json, os, random, re, sys, time
from collections import Counter, defaultdict

import torch
import transformers
from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList,
                          StoppingCriteria, StoppingCriteriaList)

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
MAX_NEW = 1024
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]


class LoopStop(StoppingCriteria):
    def __init__(self, tok, prompt_len, repeats=4, every=32):
        self.tok, self.prompt_len, self.repeats, self.every = tok, prompt_len, repeats, every

    def __call__(self, input_ids, scores, **kw):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [l.strip() for l in t.splitlines()[:-1] if len(l.strip()) >= 20]
            if lines and max(Counter(lines).values()) >= self.repeats:
                done[i] = True
        return done


class ThinkBudget(LogitsProcessor):
    """Force the </think> token once `budget` new tokens have been generated and thinking is still open.
    Reads only generated token ids, never the puzzle."""

    def __init__(self, prompt_len, budget, close_id):
        self.prompt_len, self.budget, self.close_id = prompt_len, budget, close_id

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] - self.prompt_len < self.budget:
            return scores
        open_ = ~(input_ids[:, self.prompt_len:] == self.close_id).any(dim=1)
        if open_.any():
            scores[open_] = float("-inf")
            scores[open_, self.close_id] = 0.0
        return scores


def parse_mode(m):
    base = m.startswith("base_")
    core = m[5:] if base else m
    if core == "nothink":
        return dict(adapter_off=base, thinking=False, budget=None)
    if core.startswith("think"):
        return dict(adapter_off=base, thinking=True, budget=int(core[5:] or 768))
    raise ValueError(m)


def build_prompt(tok, q, thinking):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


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


@torch.no_grad()
def gen_batch(tok, model, qs, cfg, samples, temperature, close_id):
    texts = [build_prompt(tok, q, cfg["thinking"]) for q in qs]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    pl = enc["input_ids"].shape[1]
    lp = LogitsProcessorList([ThinkBudget(pl, cfg["budget"], close_id)] if cfg["budget"] else [])
    kw = dict(max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id, logits_processor=lp,
              stopping_criteria=StoppingCriteriaList([LoopStop(tok, pl)]), num_return_sequences=samples)
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=0.95, top_k=20)
    else:
        kw.update(do_sample=False)
    g = model.generate(**enc, **kw)[:, pl:]
    lens = (g != tok.pad_token_id).sum(dim=1).tolist()
    return [tok.decode(x, skip_special_tokens=True) for x in g], lens


def load(base, adapter, scale):
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tv = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0},
                                                 **{("dtype" if tv >= (4, 56) else "torch_dtype"): torch.float16})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)  # kept UNMERGED so it can be switched off
        if scale != 1.0:
            for mod in model.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in mod.scaling:
                        mod.scaling[k] *= scale
    return tok, model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--modes", default="nothink")
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--evaluate-py", default=None, help="path to the kit evaluate.py for official normalisation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="k/n: keep every n-th puzzle starting at k")
    a = ap.parse_args()

    rows = subset([json.loads(l) for l in open(a.input) if l.strip()], a.per_cell, a.seed)
    k, n = (int(x) for x in a.shard.split("/"))
    rows = rows[k::n]
    ev = None
    if a.evaluate_py:
        sys.path.insert(0, os.path.dirname(a.evaluate_py))
        import evaluate as ev  # official normalize_answer
    t0 = time.time()
    tok, model = load(a.base, a.adapter, a.lora_scale)
    close_id = tok.convert_tokens_to_ids("</think>")
    print(f"loaded in {time.time() - t0:.0f}s on {torch.cuda.get_device_name(0)}; {len(rows)} puzzles", flush=True)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    allsum = {}
    for mode in a.modes.split(","):
        cfg = parse_mode(mode)
        name = mode + (f"_s{a.samples}t{a.temperature}" if a.samples > 1 or a.temperature > 0 else "") + \
            (f"_sc{a.lora_scale}" if a.adapter and a.lora_scale != 1.0 else "")
        od = os.path.join(a.out, name)
        os.makedirs(od, exist_ok=True)
        gens, preds = [], {}
        tm, ntok = time.time(), 0
        bs = max(1, a.batch // a.samples)
        b = 0
        ctx = model.disable_adapter() if (cfg["adapter_off"] and a.adapter) else torch.no_grad()
        with ctx:
            while b < len(order):
                idx = order[b:b + bs]
                try:
                    texts, lens = gen_batch(tok, model, [rows[i]["question"] for i in idx], cfg, a.samples,
                                            a.temperature, close_id)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    print("OOM -> batch", bs, flush=True)
                    continue
                for j, i in enumerate(idx):
                    r = rows[i]
                    votes = []
                    for s in range(a.samples):
                        t, n = texts[j * a.samples + s], lens[j * a.samples + s]
                        ans = extract_answer(t)
                        votes.append(ans)
                        ntok += n
                        gens.append({"id": r["id"], "sample": s, "n_tokens": int(n), "answer": ans,
                                     "hit_cap": int(n) >= MAX_NEW, "text": t})
                    valid = [v for v in votes if v]
                    preds[r["id"]] = Counter(valid).most_common(1)[0][0] if valid else ""
                b += len(idx)
                dt = time.time() - tm
                print(f"[{name}] {b}/{len(order)} {dt:.0f}s {ntok / dt:.0f} tok/s", flush=True)
        wall = time.time() - tm
        with open(os.path.join(od, "generations.jsonl"), "w") as f:
            for g in gens:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        with open(os.path.join(od, "predictions.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for r in rows:
                w.writerow([r["id"], preds.get(r["id"], "")])
        fam, dif = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for r in rows:
            if "answer" not in r:
                continue
            p = preds.get(r["id"], "")
            if ev:
                ok = p != "" and ev.normalize_answer(p, r["answer_type"]) == ev.normalize_answer(r["answer"], r["answer_type"])
            else:
                ok = p.strip().lower() == str(r["answer"]).strip().lower()
            for d, k in ((fam, r.get("family")), (dif, r.get("difficulty"))):
                d[k][0] += int(ok)
                d[k][1] += 1
        macro = sum(c / t for c, t in fam.values()) / max(1, len(fam))
        s = {"mode": name, "n": len(rows), "macro_acc_over_families": round(macro, 4),
             "per_family": {k: f"{c}/{t}" for k, (c, t) in sorted(fam.items(), key=str)},
             "per_difficulty": {str(k): f"{c}/{t}" for k, (c, t) in sorted(dif.items(), key=str)},
             "mean_tokens_per_call": round(ntok / max(1, len(gens)), 1),
             "no_answer_rate": round(sum(1 for g in gens if not g["answer"]) / max(1, len(gens)), 4),
             "hit_cap_rate": round(sum(1 for g in gens if g["hit_cap"]) / max(1, len(gens)), 4),
             "wall_s": round(wall, 1), "tok_per_s": round(ntok / wall, 1),
             "sec_per_puzzle": round(wall / len(rows), 3), "samples": a.samples, "temperature": a.temperature,
             "adapter": a.adapter, "lora_scale": a.lora_scale, "gpu": torch.cuda.get_device_name(0),
             "torch": torch.__version__, "transformers": transformers.__version__}
        json.dump(s, open(os.path.join(od, "summary.json"), "w"), indent=1)
        allsum[name] = s
        print(json.dumps(s, indent=1), flush=True)
    json.dump(allsum, open(os.path.join(a.out, f"summary_{int(time.time())}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
