"""Inference script run by the organisers (offline, 1 GPU, <= 120 min):

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base/     Qwen3-1.7B (unchanged base model)
weights/adapter/  our LoRA adapter (kept UNMERGED: the same weights serve both modes below)

Policy: specialist (adapter ON) + generalist (adapter OFF) voting. Settings in DEFAULT_CFG (override: solve_config.json).
  round 1    : one greedy answer from each mode for every puzzle (files written after every batch)
  rounds 2-4 : only puzzles not yet settled (leader ahead by vote weight >= 2) get 2 sampled answers per mode,
               with new sampling seeds each round
  answer     : weighted majority over all answers (adapter 1.25, base 1.0)
  time guard : each batch's time is estimated before it starts; rounds 2-4 stop by 100 min, round 1 by 110 min
Every answer is the text after the last 'ANSWER:' in a model generation. The code never reads the puzzle
text except to place it in the chat prompt; answers are chosen only by comparing model outputs (voting).
Output files are replaced atomically (temporary file + rename) after every round-1 batch and every round.
"""
import argparse, csv, glob, hashlib, json, os, platform, re, time
from collections import Counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = {
    "system": ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
               "concisely. Finish with a final line of the form 'ANSWER: <answer>'."),
    "max_new_tokens": 1024,
    "batch": 48,
    "lora_scale": 1.0,
    "samples_per_round": 2,       # per mode (adapter and base) per round
    "max_rounds": 4,              # up to 8 adapter + 8 base answers per puzzle
    "first_round_greedy": True,   # round 1 = greedy adapter + greedy base, later rounds sample (unsettled puzzles only)
    "temperature": 0.7,
    "adapter_weight": 1.25,
    "settle_margin": 2.0,         # stop sampling a puzzle once its leading answer is ahead by this much weight       # vote weight of an adapter answer (base answer = 1.0); >1 breaks ties toward adapter
    "optional_pass_deadline_s": 100 * 60,  # rounds 2-4: no batch that would end after this
    "hard_deadline_s": 110 * 60,           # nothing starts after this
    "seed": 0,
    "backend": "auto",          # auto = vLLM if it loads, else transformers
    "vllm_chunk": 256,          # prompts per vLLM call (deadline checked between calls)
    "vllm_gpu_mem": 0.85,
}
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


def vote_key(a):
    """Light canonical form used only to compare two model answers with each other."""
    a = a.strip().strip("*_`\"' ").rstrip(".").lower()
    a = re.sub(r"^(the|a|an)\s+", "", a)
    return re.sub(r"\s+", " ", a.replace(",", ""))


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


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def weight_hashes(wdir):
    out = {}
    for p in sorted(glob.glob(os.path.join(wdir, "**", "*"), recursive=True)):
        if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
            out[os.path.relpath(p, wdir)] = sha256(p)   # paths relative to the weights root: stable across mounts
    return out


def load(wdir, cfg):
    base, adapter = os.path.join(wdir, "base"), os.path.join(wdir, "adapter")
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tv = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    kw = {("dtype" if tv >= (4, 56) else "torch_dtype"): torch.float16}
    model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0}, **kw)
    has_adapter = os.path.isdir(adapter)
    if has_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)  # unmerged
        if cfg["lora_scale"] != 1.0:
            for mod in model.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in mod.scaling:
                        mod.scaling[k] *= cfg["lora_scale"]
    return tok, model.eval(), has_adapter


def n_unique_params(model):
    seen, n = set(), 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            n += p.numel()
    return n


@torch.no_grad()
def generate(tok, model, cfg, questions, samples=1, temperature=0.0):
    msgs = [[{"role": "system", "content": cfg["system"]}, {"role": "user", "content": q}] for q in questions]
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    pl = enc["input_ids"].shape[1]
    kw = dict(max_new_tokens=cfg["max_new_tokens"], pad_token_id=tok.pad_token_id, num_return_sequences=samples,
              stopping_criteria=StoppingCriteriaList([LoopStop(tok, pl)]))
    kw.update(dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=20) if temperature > 0 else dict(do_sample=False))
    g = model.generate(**enc, **kw)[:, pl:]
    lens = (g != tok.pad_token_id).sum(dim=1).tolist()
    return [tok.decode(x, skip_special_tokens=True) for x in g], lens


def count_params_from_files(wdir):
    """Parameter count read from the safetensors headers of every weight file (base + adapter).
    Tensors that share storage are stored once on disk, so tied embeddings count once."""
    import struct
    n = 0
    tied = False
    try:
        tied = bool(json.load(open(os.path.join(wdir, "base", "config.json"))).get("tie_word_embeddings", False))
    except Exception:
        pass
    for p in sorted(glob.glob(os.path.join(wdir, "**", "*.safetensors"), recursive=True)):
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(hlen))
        for k, v in head.items():
            if k != "__metadata__" and not (tied and k.endswith("lm_head.weight")):  # tied: same matrix as embed_tokens
                c = 1
                for d in v["shape"]:
                    c *= d
                n += c
    return n


class HFBackend:
    name = "transformers"

    def __init__(self, wdir, cfg):
        self.cfg = cfg
        self.tok, self.model, self.has_adapter = load(wdir, cfg)
        self.bs = cfg["batch"]

    def generate(self, questions, samples, temperature, adapter_on):
        ctx = self.model.disable_adapter() if (self.has_adapter and not adapter_on) else torch.no_grad()
        texts, lens, b = [], [], 0
        with ctx:
            while b < len(questions):
                bs = max(1, self.bs // samples)
                try:
                    t, l = generate(self.tok, self.model, self.cfg, questions[b:b + bs], samples, temperature)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if self.bs == 1:
                        raise
                    self.bs = max(1, self.bs // 2)
                    continue
                texts += t
                lens += l
                b += bs
        return texts, lens

    def chunk(self, samples):
        return max(1, self.bs // samples)

    def generate_pair(self, questions, samples, temperature, seed=0):
        transformers.set_seed(seed)
        ta, la = self.generate(questions, samples, temperature, True) if self.has_adapter else ([], [])
        tb, lb = self.generate(questions, samples, temperature, False)
        return ta, la, tb, lb


class VLLMBackend:
    name = "vllm"

    def __init__(self, wdir, cfg):
        from vllm import LLM, SamplingParams  # noqa: F401
        self.cfg = cfg
        base, adapter = os.path.join(wdir, "base"), os.path.join(wdir, "adapter")
        self.has_adapter = os.path.isdir(adapter)
        major = torch.cuda.get_device_capability(0)[0]
        self.llm = LLM(model=base, dtype="bfloat16" if major >= 8 else "float16", max_model_len=3072,
                       gpu_memory_utilization=cfg["vllm_gpu_mem"], seed=cfg["seed"],
                       enable_lora=self.has_adapter, max_lora_rank=64, enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()
        self.lora = None
        if self.has_adapter:
            from vllm.lora.request import LoRARequest
            self.lora = LoRARequest("adapter", 1, adapter)
        self.model = None

    def generate(self, questions, samples, temperature, adapter_on):
        from vllm import SamplingParams
        prompts = [self.tok.apply_chat_template([{"role": "system", "content": self.cfg["system"]},
                                                 {"role": "user", "content": q}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False) for q in questions]
        kw = dict(temperature=temperature, top_p=0.95, top_k=20) if temperature > 0 else dict(temperature=0.0)
        sp = SamplingParams(n=samples, max_tokens=self.cfg["max_new_tokens"], seed=self.cfg["seed"], **kw)
        outs = self.llm.generate(prompts, sp, lora_request=self.lora if adapter_on else None, use_tqdm=False)
        texts, lens = [], []
        for o in outs:
            for c in o.outputs:
                texts.append(c.text)
                lens.append(len(c.token_ids))
        return texts, lens

    def chunk(self, samples):
        return max(1, self.cfg["vllm_chunk"] // samples)

    def generate_pair(self, questions, samples, temperature, seed=0):
        """Adapter and base requests in ONE vLLM call (one batch keeps the GPU full).
        `seed` changes per round, so sampled rounds draw NEW samples (vLLM gives sample k of a request seed + k)."""
        from vllm import SamplingParams
        prompts = [self.tok.apply_chat_template([{"role": "system", "content": self.cfg["system"]},
                                                 {"role": "user", "content": q}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False) for q in questions]
        kw = dict(temperature=temperature, top_p=0.95, top_k=20) if temperature > 0 else dict(temperature=0.0)
        sp = SamplingParams(n=samples, max_tokens=self.cfg["max_new_tokens"], seed=seed, **kw)
        if self.has_adapter:
            try:   # one mixed batch (adapter + base requests) keeps the GPU full
                outs = self.llm.generate(prompts + prompts, sp,
                                         lora_request=[self.lora] * len(prompts) + [None] * len(prompts), use_tqdm=False)
            except Exception as e:   # a vLLM version without per-request LoRA lists: two calls
                print(f"mixed LoRA batch unsupported ({type(e).__name__}); using separate calls", flush=True)
                outs = (self.llm.generate(prompts, sp, lora_request=self.lora, use_tqdm=False)
                        + self.llm.generate(prompts, sp, use_tqdm=False))
        else:
            outs = [None] * len(prompts) + self.llm.generate(prompts, sp, use_tqdm=False)
        def flat(os_):
            t, l = [], []
            for o in os_:
                for c in o.outputs:
                    t.append(c.text)
                    l.append(len(c.token_ids))
            return t, l
        ta, la = flat(outs[:len(prompts)]) if self.has_adapter else ([], [])
        tb, lb = flat(outs[len(prompts):])
        return ta, la, tb, lb


def make_backend(wdir, cfg):
    if cfg["backend"] in ("auto", "vllm"):
        try:
            b = VLLMBackend(wdir, cfg)
            print("backend: vllm", flush=True)
            return b
        except Exception as e:  # vLLM missing or unsupported GPU -> transformers
            if cfg["backend"] == "vllm":
                raise
            print(f"vLLM unavailable ({type(e).__name__}: {str(e)[:200]}); using transformers", flush=True)
    return HFBackend(wdir, cfg)


class Run:
    def __init__(self, rows, out_dir, backend, cfg, wdir):
        self.rows, self.out_dir, self.backend, self.cfg = rows, out_dir, backend, cfg
        self.wdir, self.has_adapter = wdir, backend.has_adapter
        self.gens = []                     # every generation call: id, pass, sample, n_tokens, answer, text
        self.final = {}                    # id -> chosen answer
        self.votes_a, self.votes_b = {}, {}
        self.passes_done = []
        self.nsamp = {}

    def log_gen(self, rid, mode, rnd, t, n):
        a = extract_answer(t)
        self.nsamp[rid] = self.nsamp.get(rid, -1) + 1
        self.gens.append({"id": rid, "pass": f"{mode}_r{rnd}", "sample": self.nsamp[rid],
                          "n_tokens": int(n), "answer": a, "text": t})
        (self.votes_a if mode == "adapter" else self.votes_b).setdefault(rid, []).append(a)

    def settled(self, rid):
        """A puzzle needs no more answers when the leading answer is ahead by `settle_margin` vote weight
        (after round 1 this means: adapter and base gave the same answer)."""
        score = Counter()
        for votes, w in ((self.votes_a.get(rid, []), self.cfg["adapter_weight"]), (self.votes_b.get(rid, []), 1.0)):
            for v in votes:
                if v:
                    score[vote_key(v)] += w
        top = score.most_common(2)
        if not top:
            return False
        second = top[1][1] if len(top) > 1 else 0.0
        return top[0][1] - second >= self.cfg["settle_margin"]

    def run_round(self, rnd, samples, temperature, hard_deadline, only=None):
        """One round = `samples` adapter answers + `samples` base answers per puzzle (all, or the `only` indices).
        Returns False if cut by the deadline."""
        pool = range(len(self.rows)) if only is None else only
        order = list(pool)   # input order: no code looks at the puzzle text (rules)
        step = self.backend.chunk(2 * samples)
        # sampled rounds 2, 3, 4 use sample seeds 0-1, 2-3, 4-5 (+ cfg seed): never a repeat of an earlier round
        seed = self.cfg["seed"] + max(0, rnd - 2) * self.cfg["samples_per_round"]
        per_puzzle = None   # measured seconds per puzzle in this round (longest puzzles come last, so keep the max)
        for b in range(0, len(order), step):
            idx = order[b:b + step]
            now = time.time() - T0
            need = 1.3 * per_puzzle * len(idx) if per_puzzle else 0.0
            if now + need > hard_deadline:
                print(f"[round {rnd}] deadline: {len(order) - b} puzzles not done in this round "
                      f"(t={now:.0f}s, next chunk needs ~{need:.0f}s)", flush=True)
                return False
            t_c = time.time()
            try:
                ta, la, tb, lb = self.backend.generate_pair([self.rows[i]["question"] for i in idx], samples, temperature, seed)
            except Exception as e:   # never lose earlier answers to a late failure: stop here, files get written
                print(f"[round {rnd}] generation failed ({type(e).__name__}: {str(e)[:200]}); stopping with answers so far", flush=True)
                return False
            per_puzzle = max(per_puzzle or 0.0, (time.time() - t_c) / len(idx))
            for j, i in enumerate(idx):
                rid = self.rows[i]["id"]
                for s_ in range(samples):
                    if ta:
                        self.log_gen(rid, "adapter", rnd, ta[j * samples + s_], la[j * samples + s_])
                    self.log_gen(rid, "base", rnd, tb[j * samples + s_], lb[j * samples + s_])
            print(f"[round {rnd}] {min(b + step, len(order))}/{len(order)}  t={time.time() - T0:.0f}s", flush=True)
            if rnd == 1:
                self.write()   # round 1: files exist (and grow) from the first chunk on
        return True

    def choose(self, rid):
        """Weighted majority over all model answers for this puzzle (adapter answers weigh adapter_weight)."""
        score, first = Counter(), {}
        for votes, w in ((self.votes_a.get(rid, []), self.cfg["adapter_weight"]), (self.votes_b.get(rid, []), 1.0)):
            for v in votes:
                if v:
                    k = vote_key(v)
                    score[k] += w
                    first.setdefault(k, v)
        if not score:
            return ""
        return first[score.most_common(1)[0][0]]

    def write(self):
        os.makedirs(self.out_dir, exist_ok=True)
        for r in self.rows:
            self.final[r["id"]] = self.choose(r["id"])
        def target(name):
            return os.path.join(self.out_dir, name)
        with open(target("predictions.csv.tmp"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for r in self.rows:
                w.writerow([r["id"], self.final.get(r["id"], "")])
        with open(target("generations.jsonl.tmp"), "w") as f:
            for g in self.gens:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        ntok = sum(g["n_tokens"] for g in self.gens)
        info = {"n_params": self.n_params, "backend": self.backend.name, "weights_dir": os.path.abspath(self.wdir),
                "adapter": self.has_adapter, "weight_sha256": self.hashes, "n_puzzles": len(self.rows),
                "n_answered": sum(1 for v in self.final.values() if v), "n_generations": len(self.gens),
                "mean_generated_tokens_per_puzzle": ntok / max(1, len(self.rows)), "passes_done": self.passes_done,
                "config": self.cfg, "gpu": torch.cuda.get_device_name(0),
                "vllm": __import__("vllm").__version__ if self.backend.name == "vllm" else None, "torch": torch.__version__,
                "transformers": transformers.__version__, "python": platform.python_version(),
                "wall_seconds": round(time.time() - T0, 1)}
        with open(target("run_info.json.tmp"), "w") as f:
            json.dump(info, f, indent=1)
        for name in ("predictions.csv", "generations.jsonl", "run_info.json"):   # atomic: a reader never sees half a file
            os.replace(target(name + ".tmp"), target(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "solve_config.json"))
    a = ap.parse_args()
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(a.config):
        cfg.update(json.load(open(a.config)))
    transformers.set_seed(cfg["seed"])
    rows = [json.loads(l) for l in open(a.input) if l.strip()]
    backend = make_backend(a.weights_dir, cfg)
    has_adapter = backend.has_adapter
    run = Run(rows, a.output_dir, backend, cfg, a.weights_dir)
    run.hashes = weight_hashes(a.weights_dir)
    run.n_params = count_params_from_files(a.weights_dir)
    print(f"loaded + hashed in {time.time() - T0:.0f}s; {len(rows)} puzzles; adapter={has_adapter}", flush=True)
    # Rounds: each adds adapter + base answers for every puzzle; files are rewritten after each round.
    # A new round starts only if the previous round's duration says it will finish before the optional deadline.
    last = None
    for rnd in range(1, cfg["max_rounds"] + 1):
        greedy = rnd == 1 and cfg["first_round_greedy"]
        n, temp = (1, 0.0) if greedy else (cfg["samples_per_round"], cfg["temperature"])
        now = time.time() - T0
        only = None
        if rnd > 1:
            only = [i for i, r in enumerate(rows) if not run.settled(r["id"])]
            print(f"round {rnd}: {len(only)}/{len(rows)} puzzles not settled yet", flush=True)
            if not only:
                break
            # a round that cannot finish is still useful: it stops at the optional deadline
            if now + 300 > cfg["optional_pass_deadline_s"]:
                print(f"stop before round {rnd}: {now:.0f}s used, under 5 min left before the optional deadline", flush=True)
                break
        t_r = time.time()
        complete = run.run_round(rnd, n, temp, cfg["optional_pass_deadline_s"] if rnd > 1 else cfg["hard_deadline_s"], only)
        last, prev_n, prev_count = time.time() - t_r, n, (len(rows) if only is None else len(only))
        run.passes_done.append(f"round{rnd}{'' if complete else '_partial'}")
        run.write()
        print(f"round {rnd} took {last:.0f}s", flush=True)
        if not complete:
            break
    print(f"done in {time.time() - T0:.0f}s: {sum(1 for v in run.final.values() if v)}/{len(rows)} answered", flush=True)


if __name__ == "__main__":
    main()
