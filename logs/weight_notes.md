# Weight manifest notes
- `weight_hashes.txt` lists exactly the three `.safetensors` files that `solve.py` hashes into `run_info.json`.
- Not in the manifest (not a weight file): `adapter/adapter_config.json`, SHA-256 `eef2c4eea76663f27d278582178368dd81be721ed4e64091cd9e63940116b4f1`.
- Parameter count from `run_info.json`: 1,738,007,552 = 1,720,574,976 base (tied embeddings counted once) + 17,432,576 LoRA.
