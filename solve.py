"""Inference script run by the organisers (offline, 1 GPU, <= 120 min):

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base/     Qwen3-1.7B (unchanged base model)
weights/adapter/  our LoRA adapter (kept UNMERGED: the same weights serve both modes below)

Policy (configured in solve_config.json next to this file):
  pass "spec"  : adapter on, non-thinking, greedy           -> answers for every puzzle (written to disk at once)
  pass "votes" : adapter on, non-thinking, k samples (T>0)  -> majority with the greedy answer
  pass "base"  : adapter off, non-thinking, greedy           -> only for puzzles whose spec votes disagree
Every answer is the text after the last 'ANSWER:' in a model generation. The code never reads the puzzle
text except to place it in the chat prompt; answers are chosen only by comparing model outputs (voting).
Outputs are rewritten after every pass, so a timeout never leaves invalid files.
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
    "vote_samples": 2,
    "vote_temperature": 0.7,
    "use_base_on_disagreement": True,
    "optional_pass_deadline_s": 95 * 60,   # no optional batch starts after this
    "hard_deadline_s": 112 * 60,           # nothing starts after this
    "seed": 0,
    "backend": "auto",          # auto = vLLM if it loads, else transformers
    "vllm_chunk": 512,          # prompts per vLLM call (deadline checked between calls)
    "vllm_gpu_mem": 0.85,
}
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
    for p in sorted(glob.glob(os.path.join(wdir, "**", "*.safetensors"), recursive=True)):
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(hlen))
        for k, v in head.items():
            if k != "__metadata__":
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
        self.spec, self.votes, self.basea = {}, {}, {}
        self.passes_done = []
        self.nsamp = {}

    def run_pass(self, name, ids, samples, temperature, adapter_on, deadline):
        order = sorted(ids, key=lambda i: len(self.rows[i]["question"]))
        step = self.backend.chunk(samples)
        b = 0
        while b < len(order):
            if time.time() - T0 > deadline:
                print(f"[{name}] deadline: {len(order) - b} puzzles skipped", flush=True)
                break
            idx = order[b:b + step]
            texts, lens = self.backend.generate([self.rows[i]["question"] for i in idx], samples, temperature, adapter_on)
            for j, i in enumerate(idx):
                rid = self.rows[i]["id"]
                for s in range(samples):
                    t, n = texts[j * samples + s], lens[j * samples + s]
                    a = extract_answer(t)
                    self.nsamp[rid] = self.nsamp.get(rid, -1) + 1
                    self.gens.append({"id": rid, "pass": name, "sample": self.nsamp[rid],
                                      "n_tokens": int(n), "answer": a, "text": t})
                    yield rid, a
            b += len(idx)
            print(f"[{name}] {b}/{len(order)}  t={time.time() - T0:.0f}s", flush=True)

    def choose(self, rid):
        spec = self.spec.get(rid, "")
        votes = [v for v in [spec] + self.votes.get(rid, []) if v]
        if not votes:
            return self.basea.get(rid, "")
        keys = Counter(vote_key(v) for v in votes)
        top, cnt = keys.most_common(1)[0]
        unanimous = cnt == len(votes) and len(votes) == 1 + len(self.votes.get(rid, []))
        if not unanimous and self.basea.get(rid):
            return self.basea[rid]
        # majority among adapter answers; ties -> greedy answer
        if spec and keys[vote_key(spec)] == cnt:
            return spec
        return next(v for v in votes if vote_key(v) == top)

    def write(self):
        os.makedirs(self.out_dir, exist_ok=True)
        for r in self.rows:
            self.final[r["id"]] = self.choose(r["id"])
        with open(os.path.join(self.out_dir, "predictions.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for r in self.rows:
                w.writerow([r["id"], self.final.get(r["id"], "")])
        with open(os.path.join(self.out_dir, "generations.jsonl"), "w") as f:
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
        with open(os.path.join(self.out_dir, "run_info.json"), "w") as f:
            json.dump(info, f, indent=1)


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
    allidx = list(range(len(rows)))

    # Pass 1 (required): every puzzle gets an answer.
    for rid, ans in run.run_pass("spec", allidx, 1, 0.0, True, cfg["hard_deadline_s"]):
        run.spec[rid] = ans
    run.passes_done.append("spec")
    run.write()

    # Pass 2 (optional): extra adapter samples for voting.
    if has_adapter and cfg["vote_samples"] > 0:
        for rid, ans in run.run_pass("votes", allidx, cfg["vote_samples"], cfg["vote_temperature"], True,
                                     cfg["optional_pass_deadline_s"]):
            run.votes.setdefault(rid, []).append(ans)
        run.passes_done.append("votes")
        run.write()

        # Pass 3 (optional): base model only where the adapter's answers disagree.
        if cfg["use_base_on_disagreement"]:
            idmap = {r["id"]: i for i, r in enumerate(rows)}
            dis = [idmap[rid] for rid in run.votes
                   if len({vote_key(v) for v in [run.spec.get(rid, "")] + run.votes[rid]}) > 1]
            print(f"disagreements: {len(dis)}/{len(rows)}", flush=True)
            for rid, ans in run.run_pass("base", dis, 1, 0.0, False, cfg["optional_pass_deadline_s"]):
                run.basea[rid] = ans
            run.passes_done.append("base")
            run.write()
    print(f"done in {time.time() - T0:.0f}s: {sum(1 for v in run.final.values() if v)}/{len(rows)} answered", flush=True)


if __name__ == "__main__":
    main()
