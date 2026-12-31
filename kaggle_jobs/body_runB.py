# Run B: train on the model's OWN shortest correct answers (self-distillation / rejection-sampling fine-tuning),
# 2-GPU data parallel, then score each checkpoint on the tune set with vLLM (both GPUs).
OUT = f"{W}/runB"
RFT = find("rft.jsonl")
TUNE = find("tune.jsonl")
env = dict(os.environ)
cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", f"{CODE}/train_sft.py", "--model", BASE,
       "--train", RFT, "--exact", "--target", "target", "--out", OUT, "--lr", "1e-4", "--rank", "16",
       "--micro-bs", "4", "--grad-accum", "2", "--save-steps", "40", "--seed", "0", "--max-len", "1536"]
log = open(f"{W}/train_B.log", "w")
t = time.time(); rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
print("train B rc", rc, "secs", round(time.time() - t), flush=True)
print(open(f"{W}/train_B.log").read()[-3000:], flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, r.stderr[-1500:], flush=True)
cks = sorted(glob.glob(f"{OUT}/ckpt/checkpoint-*"), key=lambda x: int(x.rsplit("-", 1)[1])) + [f"{OUT}/adapter"]
cks = [c for c in cks if os.path.exists(f"{c}/adapter_model.safetensors")]
def evq(gpu, items):
    for c in items:
        tag = os.path.basename(c)
        p = launch(gpu, [f"{CODE}/vllm_gen.py", "--base", BASE, "--adapter", c, "--evaluate-py", EVP, "--input", TUNE,
                         "--out", f"{W}/evalB", "--name", tag], f"evalB_{tag}"); p.wait()
        try: print(tag, open(f"{W}/evalB/{tag}/summary.json").read()[:600], flush=True)
        except Exception as e: print(tag, "fail", e, open(f"{W}/evalB_{tag}.log").read()[-1500:], flush=True)
import threading
th = [threading.Thread(target=evq, args=(g, cks[g::2])) for g in (0, 1)]
[x.start() for x in th]; [x.join() for x in th]
