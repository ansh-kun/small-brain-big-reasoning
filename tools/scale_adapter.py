"""Write a copy of a LoRA adapter whose update is multiplied by s (scales every lora_B matrix).
s = 0.5 gives a model halfway between the base model and the fine-tuned one (a free 'how much fine-tuning' knob)."""
import os, shutil, sys
from safetensors.torch import load_file, save_file
src, dst, s = sys.argv[1], sys.argv[2], float(sys.argv[3])
shutil.copytree(src, dst, dirs_exist_ok=True)
p = os.path.join(src, "adapter_model.safetensors")
sd = load_file(p)
sd = {k: (v * s if "lora_B" in k else v) for k, v in sd.items()}
save_file(sd, os.path.join(dst, "adapter_model.safetensors"))
print("scaled", src, "->", dst, s)
