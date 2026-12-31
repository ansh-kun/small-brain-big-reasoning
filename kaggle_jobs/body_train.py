# Run B: train on the model's OWN shortest correct answers (self-distillation / rejection-sampling fine-tuning),
# 2-GPU data parallel, then score each checkpoint on the tune set with vLLM (both GPUs).
OUT = f"{W}/{JOB['tag']}"
RFT = find(JOB["train_file"])
TUNE = find("tune.jsonl")
env = dict(os.environ)
cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", f"{CODE}/train_sft.py", "--model", BASE,
       "--train", RFT, "--out", OUT, "--rank", "16", "--micro-bs", "4", "--grad-accum", "2", "--seed", "0",
       "--max-len", "1536"] + JOB["args"]
log = open(f"{W}/train.log", "w")
t = time.time(); rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
print("train B rc", rc, "secs", round(time.time() - t), flush=True)
print(open(f"{W}/train.log").read()[-3000:], flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, r.stderr[-1500:], flush=True)
cks = sorted(glob.glob(f"{OUT}/ckpt/checkpoint-*"), key=lambda x: int(x.rsplit("-", 1)[1])) + [f"{OUT}/adapter"]
cks = [c for c in cks if os.path.exists(f"{c}/adapter_model.safetensors")]
def evq(gpu, items):
    for c in items:
        tag = os.path.basename(c)
        p = launch(gpu, [f"{CODE}/vllm_gen.py", "--base", BASE, "--adapter", c, "--evaluate-py", EVP, "--input", TUNE,
                         "--out", f"{W}/eval_{JOB['tag']}", "--name", tag], f"eval_{JOB['tag']}_{tag}"); p.wait()
        try: print(tag, open(f"{W}/eval_{JOB['tag']}/{tag}/summary.json").read()[:600], flush=True)
        except Exception as e: print(tag, "fail", e, open(f"{W}/eval_{JOB['tag']}_{tag}.log").read()[-1500:], flush=True)
import threading
th = [threading.Thread(target=evq, args=(g, cks[g::2])) for g in (0, 1)]
[x.start() for x in th]; [x.join() for x in th]
