# Benchmark the untrained model on 240 stratified dev puzzles (10 per family x difficulty) = TUNE set.
EV = [f"{CODE}/eval_modes.py", "--input", DEV, "--base", BASE, "--evaluate-py", EVP, "--per-cell", "10"]
p0 = launch(0, EV + ["--modes", "base_nothink,base_think768", "--out", f"{W}/bench"], "bench_g0")
p1 = launch(1, EV + ["--modes", "base_nothink", "--samples", "4", "--temperature", "0.7", "--out", f"{W}/bench"], "bench_g1")
for p in (p0, p1): p.wait()
for f in sorted(glob.glob(f"{W}/bench/*/summary.json")): print(open(f).read())
