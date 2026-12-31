# vLLM: speed test + full proxy (tune.jsonl incl. BBH unseen) for the base model, then self-distillation data.
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, r.stdout[-1500:], r.stderr[-3000:], flush=True)
TUNE = find("tune.jsonl")
def vg(gpu, args, tag):
    return launch(gpu, [f"{CODE}/vllm_gen.py", "--base", BASE, "--evaluate-py", EVP, "--out", f"{W}/vg"] + args, tag)
def chain(gpu, jobs):
    for args, tag in jobs:
        p = vg(gpu, args, tag); p.wait(); print(tag, "rc", p.returncode, flush=True)
        try: print(open(f"{W}/{tag}.log").read()[-2500:], flush=True)
        except Exception as e: print(e)
import threading
RFT = ["--input", TRAIN, "--per-cell", "84", "--seed", "1", "--samples", "4", "--temperature", "0.7"]
t0 = threading.Thread(target=chain, args=(0, [(["--input", TUNE, "--name", "base_greedy_tune"], "vg_base_greedy"),
                                              (RFT + ["--shard", "0/2", "--name", "rft_s0"], "vg_rft0")]))
t1 = threading.Thread(target=chain, args=(1, [(["--input", TUNE, "--name", "base_vote8_tune", "--samples", "8", "--temperature", "0.7"], "vg_base_vote8"),
                                              (RFT + ["--shard", "1/2", "--name", "rft_s1"], "vg_rft1")]))
t0.start(); t1.start(); t0.join(); t1.join()
