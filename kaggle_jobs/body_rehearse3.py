# Rehearsal with an adapter: solve.py exactly as the organisers run it, on ONE T4.
# 1) labelled tune set (680) -> real proxy objective of the full solve.py path; 2) 2,000-puzzle timing run.
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, flush=True)
AD = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/adapter_model.safetensors", recursive=True)
             if JOB["adapter_hint"] in p})[0]
print("adapter", AD, flush=True)
os.makedirs(f"{W}/weights", exist_ok=True)
for n_, src in (("base", BASE), ("adapter", AD)):
    if not os.path.exists(f"{W}/weights/{n_}"): os.symlink(src, f"{W}/weights/{n_}")
TUNE = find("tune.jsonl")
with open(f"{W}/tune_inputs.jsonl", "w") as f:
    for l in open(TUNE):
        d = json.loads(l); f.write(json.dumps({"id": d["id"], "question": d["question"]}) + "\n")
DU = find("dev_unlabeled.jsonl"); rows = [json.loads(l) for l in open(DU)]
with open(f"{W}/test2000.jsonl", "w") as f:
    for k in range(2):
        for r_ in rows: f.write(json.dumps({"id": f"{r_['id']}_{k}", "question": r_["question"]}) + "\n")
def one(gpu, tag, inp):
    t = time.time()
    p = launch(gpu, [f"{CODE}/solve.py", "--input", inp, "--output-dir", f"{W}/out_{tag}", "--weights-dir", f"{W}/weights"], f"solve_{tag}")
    p.wait(); print(tag, "rc", p.returncode, "wall", round(time.time() - t), flush=True)
import threading
th = [threading.Thread(target=one, args=(0, "tune", f"{W}/tune_inputs.jsonl")), threading.Thread(target=one, args=(1, "t2000", f"{W}/test2000.jsonl"))]
[x.start() for x in th]; [x.join() for x in th]
for tag in ("tune", "t2000"):
    print(open(f"{W}/solve_{tag}.log").read()[-3000:], flush=True)
sys.path.insert(0, os.path.dirname(EVP)); import evaluate as ev
labels = [json.loads(l) for l in open(TUNE)]
obj, sa, _ = ev.score(ev.load_predictions(f"{W}/out_tune/predictions.csv"), labels)
print("TUNE OBJECTIVE", round(obj, 4), {k: round(v, 4) for k, v in sa.items()}, flush=True)
v = subprocess.run([sys.executable, find("validate.py"), f"{W}/out_t2000/predictions.csv", f"{W}/test2000.jsonl", f"{W}/out_t2000/generations.jsonl"], capture_output=True, text=True)
print("validate", v.returncode, v.stdout[-1500:], flush=True)
print(open(f"{W}/out_t2000/run_info.json").read()[:1500], flush=True)
