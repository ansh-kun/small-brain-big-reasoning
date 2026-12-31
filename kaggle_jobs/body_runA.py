# Run A: kit SFT, gentler LR, adapter checkpoints every 125 steps (GPU0); evaluate each checkpoint on the TUNE set (GPU1).
OUT = f"{W}/runA"
tr = launch(0, [f"{CODE}/train_sft.py", "--model", BASE, "--train", TRAIN, "--out", OUT, "--n", "4000",
                "--lr", "1e-4", "--rank", "16", "--save-steps", "50", "--seed", "0", "--micro-bs", "4", "--grad-accum", "4"], "train_A")
done = set()
def ev(ad, tag):
    p = launch(1, [f"{CODE}/eval_modes.py", "--input", DEV, "--base", BASE, "--adapter", ad, "--evaluate-py", EVP,
                   "--per-cell", "10", "--modes", "nothink", "--out", f"{W}/evalA/{tag}"], f"evalA_{tag}")
    p.wait()
while True:
    finished = tr.poll() is not None
    for ck in sorted(glob.glob(f"{OUT}/ckpt/checkpoint-*"), key=lambda x: int(x.rsplit("-", 1)[1])):
        if ck not in done and os.path.exists(f"{ck}/adapter_model.safetensors"):
            time.sleep(5); done.add(ck); ev(ck, os.path.basename(ck))
    if finished: break
    time.sleep(30)
print("train exit", tr.returncode)
if os.path.isdir(f"{OUT}/adapter"): ev(f"{OUT}/adapter", "final")
for f in sorted(glob.glob(f"{W}/evalA/*/*/summary.json")): print(f, open(f).read())
