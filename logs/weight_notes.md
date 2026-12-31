# Weight manifest notes (final adapter: F3)
- `weight_hashes.txt` lists exactly the three `.safetensors` files that `solve.py` hashes into `run_info.json`.
- Not in the manifest (not a weight file): `adapter/adapter_config.json`, SHA-256 `97ca837a495951f404763bed6c4b683b70daffde5ce9f8780c8525972d5d309a` (copy in `logs/final_runF3/`).
- Parameter count from `run_info.json`: 1,755,440,128 = 1,720,574,976 base (tied embeddings counted once) + 34,865,152 LoRA (rank 32).
- Earlier adapter A2 (rank 16): adapter config SHA-256 `eef2c4eea76663f27d278582178368dd81be721ed4e64091cd9e63940116b4f1`, 1,738,007,552 parameters; logs in `logs/final_runA2/`.
