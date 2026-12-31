# Self-distillation on extra puzzle types (GSM8K + 4 BBH tasks not in the unseen test): 4 samples, T=0.7, 2 GPUs.
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, flush=True)
XP = find("extra_pool.jsonl")
ps = [launch(g, [f"{CODE}/vllm_gen.py", "--base", BASE, "--evaluate-py", EVP, "--out", f"{W}/vg", "--input", XP,
                 "--samples", "4", "--temperature", "0.7", "--shard", f"{g}/2", "--name", f"x_s{g}"], f"vg_x{g}") for g in (0, 1)]
for p in ps: p.wait()
for g in (0, 1): print(open(f"{W}/vg_x{g}.log").read()[-1500:], flush=True)
