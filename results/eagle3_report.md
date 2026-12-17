# EAGLE-3 on Qwen4-35B-A3B (UD-IQ1_S): Step 1 result and training go/no-go

Date checked: 2026-12-16 (Hugging Face API search). Machine: our RTX 4060 Laptop (8 GB), 14 GiB RAM.
The brief's setup used an AMD GPU and a different target; the baseline numbers in the brief (fresh 90,
gate 101, prose 61, occupancy 58) were not measured here and are not used. Our measured DFlash2 baseline
(batch 512, depth 3) is: acceptance code 45.9%, prose 26.3%, JSON 39.1%, math 48.1% (`results/mrope_report.md`).

## Step 1: compatible checkpoint search
Result: **none found for Qwen4-35B-A3B.** Searches: `eagle3 qwen4`, `Qwen4-35B-A3B eagle`, `qwen4 eagle3 gguf`,
`eagle3`, `35B-A3B eagle`, `A3B eagle3`.

| repo | base model | license | last modified | compatible? |
|---|---|---|---|---|
| Tengyunw/qwen_4b_eagle3 | Qwen 4B (not 35B) | not stated | 2025-11-27 | no (other size) |
| Issactoto/qwen4b-instruct-cantone-ft-eagle3 | Qwen 4B fine-tune | not stated | 2026-03-24 | no (other size) |
| jiapingW/Qwen3.5-35B-A3B-Eagle3-Specforge | Qwen/Qwen3.5-35B-A3B | MIT | 2026-03-14 | no: different base family |
| Dogacel/specdrift-qwen3.6-35b-a3b-eagle3 | Qwen3.6-35B-A3B (per name) | not stated | 2026-05-11 | no: different base family |

Compatibility checks against our target (`qwen4exp`, from the GGUF):

| property | target (Qwen4-35B-A3B) | Qwen3.5/3.6 EAGLE-3 drafts | match |
|---|---|---|---|
| hidden size | 2048 | 2048 | yes |
| vocabulary | 248320 | 248320 | yes |
| layers | 40 + 1 MTP | (draft has 1 layer) | n/a |
| trained on | Qwen4-35B-A3B | Qwen3.5/3.6-35B-A3B | **no** |

The two Qwen3.5/3.6 drafts match on hidden size and vocabulary, but EAGLE-3 learns to predict from the
target's own hidden states, so a draft trained on a different base is not valid for ours. Per the brief
(Step 1.2) they are not benchmarked.

Engine support: `src/models/eagle3.cpp` and `common/speculative.cpp` implement `draft-eagle3` in b13361.
The engine itself is not the blocker.

No conversion, load, depth sweep, or matrix was run, because Step 1 has no compatible checkpoint.

## Step 6: training go/no-go (not approved; not started)
Assumptions, to be checked before any run:
- Draft: one Llama-style layer, hidden 2048, intermediate 16384 (matches the Qwen3.5 draft config): about 117 M parameters from the layer alone.
- Training data: 100 M tokens (assumption, not a recipe).
- Target forward at our prefill speed (900 tok/s, measured pp512 at `-ncmoe 12`): about 31 GPU-hours for 100 M tokens, before any draft training.
- Hidden-state storage for 100 M tokens (3 tapped layers, fp16): about 1.2 TB. Our disk has 237 GB free, so the states must be streamed to the trainer, not stored.
- Training code and recipe: not chosen yet. Candidate recipe: the EAGLE-3 reference training code (not checked here).

Go/no-go: **no-go for now.** Estimated cost is about 31 GPU-hours of target forward plus draft training, with a streaming pipeline we don't have, for an unknown acceptance gain. Acceptance of a freshly trained draft is unknown and can't be estimated from our data.
If you want to proceed, the next decision is the data source and token budget.

## Not done
- Depth sweep (Step 3), workloads (Step 4), comparison matrix (Step 5): not run, because no compatible checkpoint exists.
- `results.csv` and the best-method table: not produced, for the same reason.
