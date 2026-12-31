# data_hard: procedurally generated "harder" puzzles (difficulty 4–5)

Purpose: training data and a local proxy for the hidden test's **harder** split (weight 0.3) =
the same 8 kit families at difficulty above the kit's 1–3.

## Files
- `train_hard.jsonl`: ~125 per (family, level 4/5) = ~250 per family. Seed 1000.
- `eval_hard.jsonl`: ~15 per (family, level) = ~30 per family. Seed 9000 (disjoint), deduped vs train.
- `*.meta.jsonl`: internal puzzle spec per id (used only by `gen_hard/check_data.py`).
- Records use the kit fields: id (`h<family>-<sha1[:12]>`), family, difficulty (4|5), answer_type,
  question, answer, solution (ends with `ANSWER: x`).

## How to rebuild
```
cd /Users/ansh/elan-tech/repo/gen_hard
python3 build_data.py            # writes ../data_hard/{train,eval}_hard(.meta).jsonl
python3 check_data.py            # independent re-verify + dup checks + length stats
python3 gen_hard.py --family seating --n 50 --seed 7 --level 5 --out /some/file.jsonl
```
Stdlib only, laptop CPU.

## Guarantees / checks
- Every record: the family's `generate` checks uniqueness by brute force / exact maths, then a separate
  `verify()` code path re-checks it from the stored spec; shared checks confirm the answer normalises
  under the kit scorer's `normalize_answer` for its answer_type and the solution's last `ANSWER:` matches.
- No duplicate questions within/between files, nor vs any question in kit train/dev/dev_unlabeled (hash
  of whitespace/case-normalised text).
- Solutions rejected above 2,400 chars; target mean ≤ 1,400 chars (≈ 350 tokens).

## Per-family notes
(merged from the per-family notes files below)
