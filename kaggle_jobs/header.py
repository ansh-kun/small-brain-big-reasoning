import glob, json, os, subprocess, sys, time, shutil
def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(name)
    return hits[0]
# Kaggle image ships torchao 0.10, which recent peft rejects at LoRA creation; peft works without torchao.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
try:
    import peft  # noqa
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
import torch, transformers, peft
CODE = os.path.dirname(find("eval_modes.py")); DEV = find("dev.jsonl"); TRAIN = find("train.jsonl"); EVP = find("evaluate.py")
cfgs = [c for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
        if json.load(open(c)).get("model_type") == "qwen3" and "adapter" not in c]
BASE = os.path.dirname(sorted(cfgs)[0])
W = "/kaggle/working"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("BASE", BASE, "CODE", CODE, flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
print("versions", sys.version, torch.__version__, transformers.__version__, peft.__version__, flush=True)
def launch(gpu, args, tag):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log = open(f"{W}/{tag}.log", "w")
    return subprocess.Popen([sys.executable] + args, env=env, stdout=log, stderr=subprocess.STDOUT)
