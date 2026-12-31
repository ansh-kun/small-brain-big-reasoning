# Self-distillation data: the untrained model answers 3,000 train puzzles (125 per family x difficulty), 4 samples each,
# thinking off, T=0.7. Correct + short answers become training targets later. Two GPUs = two shards.
EV = [f"{CODE}/eval_modes.py", "--input", TRAIN, "--base", BASE, "--evaluate-py", EVP, "--per-cell", "84",
      "--seed", "1", "--modes", "base_nothink", "--samples", "4", "--temperature", "0.7", "--batch", "64"]
p0 = launch(0, EV + ["--shard", "0/2", "--out", f"{W}/rft/s0"], "rft_g0")
p1 = launch(1, EV + ["--shard", "1/2", "--out", f"{W}/rft/s1"], "rft_g1")
for p in (p0, p1): p.wait()
for f in sorted(glob.glob(f"{W}/rft/*/*/summary.json")): print(open(f).read())
