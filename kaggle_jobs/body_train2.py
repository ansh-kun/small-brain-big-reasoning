# Challenger run: 2-GPU LoRA training, then score ONLY the final adapter on the tune proxy: greedy + vote of 8 (sharded).
env = dict(os.environ)
RFT = find(JOB["train_file"]); OUT = f"{W}/{JOB['tag']}"
cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", f"{CODE}/train_sft.py", "--model", BASE,
       "--train", RFT, "--out", OUT, "--micro-bs", "4", "--grad-accum", "2", "--max-len", "1536"] + JOB["args"]
log = open(f"{W}/train.log", "w")
t = time.time(); rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
print("train rc", rc, "secs", round(time.time() - t), flush=True)
print(open(f"{W}/train.log").read()[-2500:], flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, flush=True)
TUNE = find("tune.jsonl"); AD = f"{OUT}/adapter"
def vg(gpu, args, tag):
    p = launch(gpu, [f"{CODE}/vllm_gen.py", "--base", BASE, "--adapter", AD, "--evaluate-py", EVP, "--input", TUNE, "--out", f"{W}/ev"] + args, tag); p.wait()
    try: print(tag, open(f"{W}/ev/{args[args.index('--name') + 1]}/summary.json").read()[:400], flush=True)
    except Exception: print(tag, "fail", open(f"{W}/{tag}.log").read()[-1500:], flush=True)
import threading
V8 = ["--samples", "8", "--temperature", "0.7"]
def g0():
    vg(0, ["--name", "greedy"], "evg"); vg(0, ["--name", "vote8_s0", "--shard", "0/2"] + V8, "ev0")
def g1():
    vg(1, ["--name", "vote8_s1", "--shard", "1/2"] + V8, "ev1")
a, b = threading.Thread(target=g0), threading.Thread(target=g1); a.start(); b.start(); a.join(); b.join()
