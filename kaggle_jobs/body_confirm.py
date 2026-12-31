# Held-out check: the 980-puzzle confirm set (never used for choosing anything). Adapter and base, greedy + 8 samples.
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("pip vllm rc", r.returncode, flush=True)
CONF = find("confirm.jsonl")
AD = os.path.dirname(sorted(glob.glob("/kaggle/input/**/sbbr-final-adapter/**/adapter_model.safetensors", recursive=True))[0]); print("AD", AD, os.listdir(AD), flush=True)
def vg(gpu, args, tag):
    return launch(gpu, [f"{CODE}/vllm_gen.py", "--base", BASE, "--evaluate-py", EVP, "--out", f"{W}/vg", "--input", CONF] + args, tag)
def chain(gpu, jobs):
    for args, tag in jobs:
        p = vg(gpu, args, tag); p.wait(); print(tag, "rc", p.returncode, flush=True)
        try: print(open(f"{W}/vg/{args[args.index('--name') + 1]}/summary.json").read()[:500], flush=True)
        except Exception: print(open(f"{W}/{tag}.log").read()[-2000:], flush=True)
import threading
V8 = ["--samples", "8", "--temperature", "0.7"]
t0 = threading.Thread(target=chain, args=(0, [(["--adapter", AD, "--name", "conf_A_greedy"], "cA"), (["--adapter", AD, "--name", "conf_A_vote8"] + V8, "cAV")]))
t1 = threading.Thread(target=chain, args=(1, [(["--name", "conf_B_greedy"], "cB"), (["--name", "conf_B_vote8"] + V8, "cBV")]))
t0.start(); t1.start(); t0.join(); t1.join()
