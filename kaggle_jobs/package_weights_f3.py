# Packages the exact submission weights in ONE fixed, versioned place: this notebook's output (/kaggle/working/weights).
#   weights/base    = official Qwen3-1.7B (Kaggle model qwen-lm/qwen-3/transformers/1.7b/1), unchanged
#   weights/adapter = our LoRA (dataset luka004/sbbr-final-adapter v1), unchanged
import glob, hashlib, json, os, shutil
W = "/kaggle/working/weights"
cfgs = [c for c in glob.glob("/kaggle/input/**/config.json", recursive=True) if json.load(open(c)).get("model_type") == "qwen3"]
BASE = os.path.dirname(sorted(cfgs)[0])
AD = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/adapter/adapter_model.safetensors", recursive=True) if "/ckpt/" not in p})[0]; print("ADAPTER FROM", AD, flush=True)
shutil.copytree(BASE, f"{W}/base", dirs_exist_ok=True)
os.makedirs(f"{W}/adapter", exist_ok=True)
for f in ("adapter_config.json", "adapter_model.safetensors"):
    shutil.copy2(f"{AD}/{f}", f"{W}/adapter/{f}")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
man = {os.path.relpath(p, W): sha(p) for p in sorted(glob.glob(f"{W}/**/*.safetensors", recursive=True))}
json.dump(man, open("/kaggle/working/weight_sha256.json", "w"), indent=1)
for root, _, files in os.walk(W):
    for f in sorted(files): print(os.path.relpath(os.path.join(root, f), W), os.path.getsize(os.path.join(root, f)))
print(json.dumps(man, indent=1))
