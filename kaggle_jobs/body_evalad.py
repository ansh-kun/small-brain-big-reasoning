# Score trained adapters (from another kernel's output) on the FULL tune proxy with vLLM: greedy, and an 8-vote.
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, flush=True)
TUNE = find("tune.jsonl")
def name_of(a): return "_".join(a.rstrip("/").split("/")[-2:])
ads = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/adapter_model.safetensors", recursive=True)})
ads = [a for a in ads if any(k in a for k in JOB["want"])]
for a in list(ads):
    for sc in JOB.get("scales", []):
        if any(k in a for k in JOB.get("scale_these", [])):
            dst = f"{W}/scaled/{name_of(a)}_x{sc}"
            subprocess.run([sys.executable, f"{CODE}/scale_adapter.py", a, dst, str(sc)], check=True)
            ads.append(dst)
print("adapters", ads, flush=True)
jobs = []
for a in ads:
    jobs.append((["--adapter", a, "--name", name_of(a) + "_greedy"], ))
    if JOB.get("vote") and any(k in a for k in JOB["vote"]):
        jobs.append((["--adapter", a, "--name", name_of(a) + "_vote8", "--samples", "8", "--temperature", "0.7"], ))
def runq(g, js):
    for (args,) in js:
        tag = args[args.index("--name") + 1]
        p = launch(g, [f"{CODE}/vllm_gen.py", "--base", BASE, "--evaluate-py", EVP, "--input", TUNE, "--out", f"{W}/ev"] + args, f"ev_{tag}"); p.wait()
        try: print(tag, open(f"{W}/ev/{tag}/summary.json").read()[:700], flush=True)
        except Exception as e: print(tag, "fail", open(f"{W}/ev_{tag}.log").read()[-1500:], flush=True)
import threading
th = [threading.Thread(target=runq, args=(g, jobs[g::2])) for g in (0, 1)]
[t.start() for t in th]; [t.join() for t in th]
