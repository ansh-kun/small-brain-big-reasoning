# Small Brain, Big Reasoning — specialist + generalist voting

Innov-AI-tion (Elan & nVision 2027, IIT Hyderabad). We fine-tune **Qwen3-1.7B** with a LoRA adapter to solve logic and aptitude puzzles.

The central idea is simple. Fine-tuning makes the model a **specialist**: better on known puzzle families, worse on new ones. The untouched base model stays a **generalist**. Their mistakes differ, so at inference we let both vote. One model, one set of weights: the adapter is just switched on or off per request.

| Setup (proxy set: 160 seen / 80 harder / 440 unseen-type puzzles) | Objective | Seen | Harder | Unseen |
|---|---|---|---|---|
| Base Qwen3-1.7B, greedy | 0.437 | 0.431 | 0.300 | 0.584 |
| Our LoRA (F3) alone, greedy | 0.515 | 0.650 | 0.450 | 0.477 |
| Base, vote of 8 | 0.496 | 0.500 | 0.338 | 0.657 |
| **F3 + base pooled vote, 8 + 8 answers** | **0.636** | 0.700 | 0.512 | 0.695 |
| solve.py policy: greedy pair, then up to 3 rounds of 2 + 2 for unsettled puzzles only (simulated, 7.8 answers/puzzle) | 0.616 | 0.700 | 0.487 | 0.666 |
| same policy with the earlier adapter A2 | 0.592 | 0.650 | 0.475 | 0.650 |

**Measured:** the shipped solve.py with F3, run end-to-end on the tune proxy (two Kaggle T4s, all 4 rounds), scored **0.623** with the official scorer.

**Expected score of the shipped policy on our proxy: about 0.60–0.62**, depending on how many rounds the GPU finishes in time. At T4 speed it is about 0.60 (round 1 + one sampled round). See the rounds table in the report.

The objective is the competition's weighted geometric mean over splits, computed with the official `evaluate.py`. Single-model rows come from `src/vllm_gen.py` runs. Pooled rows re-vote the cached generations in `results/cached_generations/` on CPU (`tools/replay_policies.py`, `tools/sim_policy.py`). The equal-weight pools count adapter and base answers equally (ties go to the adapter). solve.py weighs adapter answers 1.25, which scores 0.596 in the full pool. All numbers are in `results/`; each row points to its source.

## Run it (organiser command)

```
pip install -r requirements.txt          # vllm, transformers, peft, safetensors
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```

- `weights/base` = official Qwen3-1.7B. `weights/adapter` = our LoRA. See Weights below.
- Offline. vLLM backend, with automatic fallback to transformers + PEFT if vLLM fails.
- Writes `predictions.csv`, `generations.jsonl` (every generation with its token count) and `run_info.json` (parameter count, SHA-256 of every weight file, config, versions). Files are written atomically (temporary file, then rename) after every round-1 batch and after every round.
- Every generation is at most 1024 new tokens. One fixed system prompt for all puzzles. The answer is the model's last `ANSWER:` line; no solver, retrieval, lookup or code execution.

### What solve.py does
1. **Round 1:** greedy answer from the adapter (specialist) and from the base (generalist) for every puzzle, in one mixed vLLM batch.
2. A puzzle is **settled** when its leading answer is ahead by vote weight ≥ 2. After round 1 this means both models agree, which is about 1 puzzle in 3.
3. **Rounds 2–4:** only unsettled puzzles get 2 more sampled answers from each model (T = 0.7, top-p 0.95, top-k 20). Each round uses new sampling seeds (0–1, 2–3, 4–5), so no round repeats an earlier one.
4. **Answer:** weighted majority over all answers (adapter answers weigh 1.25, so ties go to the specialist).
5. **Time guard:** before each batch, solve.py estimates the batch's time from the slowest batch so far, plus 30%. Rounds 2–4 stop by 100 min and round 1 by 110 min. Round-1 timing check (run with A2; F3 writes answers of similar length) on a Kaggle T4 (2,000 puzzles = the 1,000 dev questions twice): valid output, round 1 takes 39 min. Extra rounds on the RTX 4000 Ada are expected but not verified.

All settings are in `DEFAULT_CFG` at the top of `solve.py`; a `solve_config.json` next to it can override them.

## Weights
- **One fixed, versioned link holding both folders:** the output of Kaggle notebook `lukaoo4/sbbr-weights`, version 1 (https://www.kaggle.com/code/lukaoo4/sbbr-weights?scriptVersionId=391084127) (`/kaggle/working/weights/`). It contains `weights/base/` (official Qwen3-1.7B, Apache-2.0, copied unchanged from Kaggle model `qwen-lm/qwen-3/transformers/1.7b/1`; same weights as Hugging Face `Qwen/Qwen3-1.7B`) and `weights/adapter/` (our LoRA, from private dataset `luka004/sbbr-final-adapter` v1). The notebook prints the SHA-256 of all three weight files; they match `logs/weight_hashes.txt`.
- Private until organisers say otherwise.
- Parameter count: **1,755,440,128** = 1,720,574,976 base (tied embeddings counted once) + 34,865,152 LoRA (rank 32).
- SHA-256 of the three weight files: `logs/weight_hashes.txt` (exactly what `run_info.json` reports). Notes: `logs/weight_notes.md`.
- Packaging script for the submitted weights: `kaggle_jobs/package_weights_f3.py` (base + the F3 adapter from Kaggle notebook `lukaoo4/sbbr-f3`). `kaggle_jobs/package_weights.py` is the earlier A2 version.

## Training (reproducible on free Kaggle T4 × 2)
Final adapter = **Run F3**: LoRA r 32, alpha 64, all linear layers. Trained on 6,000 puzzles from the kit's `train.jsonl` (seeded selection, seed 0; ids in `logs/final_runF3/selected_ids.txt`), 1 epoch, lr 1e-4 cosine, effective batch 16 on 2 × T4, max length 1536, fp16, 375 steps, 25.8 min (0.86 GPU-hours). Exact Kaggle job: `kaggle_jobs/header.py` + `JOB = {"tag": "f3", "train_file": "train.jsonl", "args": ["--rank", "32", "--seed", "0", "--n", "6000", "--lr", "1e-4"]}` + `kaggle_jobs/body_train2.py`. Equivalent command:

```
torchrun --nproc_per_node 2 src/train_sft.py --model <Qwen3-1.7B> --train <kit>/data/train.jsonl --out runs/f3 --rank 32 --micro-bs 4 --grad-accum 2 --seed 0 --max-len 1536 --n 6000 --lr 1e-4
```

**Earlier adapter A2** (not submitted; kept as an ablation): LoRA r 16, alpha 32, all linear layers. Trained on 8,000 puzzles from the kit's `train.jsonl` (seeded selection, seed 0; ids in `logs/final_runA2/selected_ids.txt`) with the kit's gold solutions. 1 epoch, lr 5 × 10⁻⁵ cosine, micro-batch 4 × grad-accum 2 × 2 GPUs (effective batch 16), max length 1536, fp16, 500 steps. Took 35.5 min on 2 × T4 (1.28 GPU-hours).

```
torchrun --nproc_per_node 2 src/train_sft.py --model <Qwen3-1.7B> --train <kit>/data/train.jsonl \
  --out runs/runA2 --rank 16 --micro-bs 4 --grad-accum 2 --seed 0 --max-len 1536 --n 8000 --lr 5e-5 --save-steps 100
```
The exact Kaggle job is `kaggle_jobs/header.py` + `kaggle_jobs/body_train.py`, with `JOB = {"tag": "runA2", "train_file": "train.jsonl", "args": ["--n", "8000", "--lr", "5e-5", "--save-steps", "100"]}`. Its config, loss/LR log, hardware and hashes are in `logs/final_runA2/`.

## Experiments (details in the report)
| Run | Data | Result |
|---|---|---|
| A | 4,000 gold, lr 1 × 10⁻⁴, 1 GPU | seen ↑, unseen ↓ (0.584 → 0.423) |
| A2 (earlier final) | 8,000 gold, lr 5 × 10⁻⁵ | seen 0.638; solve.py policy 0.592 |
| F2 | 8,000 gold, lr 1 × 10⁻⁴ | greedy 0.484; policy 0.616 |
| **F3 (final)** | 6,000 gold, rank 32, lr 1 × 10⁻⁴ | greedy 0.515; policy 0.616 (replayed), **0.623 measured** |
| E | A2 recipe, seed 1 | 0.413: seed spread ≈ 0.04 |
| B | 2,673 of the model's own shortest correct answers (self-distillation) | keeps unseen (0.618), seen barely moves |
| B2 | B + gold fallback (3,622) | same pattern |
| C | 2,400 gold + 1,606 self-distilled answers on other problem types | worse than A2 |
| LoRA scaled ×0.5 / ×0.75 | A2 | worse than both ends |
| Voting policies | cached generations, `tools/replay_policies.py`, `tools/sim_policy.py` | pooling specialist + generalist is the big win; score by rounds finished (F3): 0.517 / 0.599 / 0.619 / 0.616 for 0 / 1 / 2 / 3 sampled rounds |

## Proxy evaluation
`tools/build_proxy.py` builds `data_eval/tune.jsonl` (680) and `data_eval/confirm.jsonl` (980, held out):
- seen = kit dev puzzles of difficulty 1–2, harder = difficulty 3
- unseen = 11 BIG-Bench Hard tasks. None is a kit family, but some are related (arithmetic, navigation, dates).

## Data and models used (all disclosed)
- Kit `train.jsonl` / `dev.jsonl` (organisers).
- Qwen3-1.7B (Apache-2.0): base model, and the source of all self-generated answers.
- BIG-Bench Hard (MIT): 11 tasks for the unseen proxy; `formal_fallacies`, `dyck_languages`, `word_sorting`, `geometric_shapes` as extra question pools (Run C only).
- GSM8K train (MIT): question pool for self-distillation (Run C only).
- No other model generated any training text. The final adapter is trained on kit data only.
- AI coding assistants were used for code and report drafting.
- The demo video was recorded before our final results came in, so it shows the earlier adapter A2 (0.59, 1.74 B). The newer F3 results came in after recording; the submitted weights and this README use F3 (measured 0.623, 1.76 B).

## Files
| Path | What |
|---|---|
| `solve.py` | final inference |
| `src/train_sft.py` | LoRA trainer (kit trainer + seed, DDP, adapter-only checkpoints, exact-rows mode) |
| `src/vllm_gen.py` | batch generation + scoring with vLLM |
| `src/eval_modes.py` | transformers-based scorer (thinking on/off, budgets) |
| `tools/` | data builders (`build_proxy`, `build_rft`, `build_extra_pool`), `sim_policy` + `replay_policies` (voting replays on cached generations), `error_analysis`, `scale_adapter`, `collect_results` |
| `kaggle_jobs/` | the exact Kaggle job scripts (`header.py` + one body per experiment) |
| `data_eval/`, `data_extra/`, `data_rft/` | proxy sets, extra question pools, self-distillation training sets |
| `logs/` | final training logs, hashes, 2,000-puzzle rehearsal `run_info.json` |
| `results/` | `ablations.csv` (every checkpoint scored), `voting_policies.csv` (with sources), `cached_generations/` (inputs to the pooled results), replay and error-analysis outputs |
| `kit/` | organisers' starter kit code (evaluate, validate, baseline solve/train), unchanged |

Third-party licences: `LICENSES/`. Credits: starter kit by the organisers; Qwen3 by the Qwen team; BIG-Bench Hard (Suzgun et al.); GSM8K (Cobbe et al.).
