# M-RoPE warning on the DFlash2 draft: steps 1-3 (read-only)

Date: 2026-12-16. Setup is ours, not the brief's: NVIDIA RTX 4060 (8 GB), CUDA build of b13361,
target `UD-IQ1_S` (shard 1), draft `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` Q4_K_M (240 MB, sha256
a03cca1d...cac). The brief's AMD/ROCm, Q8_0 draft and 395M parameter numbers do not apply here.
Steps 4-8 (before/after measurements) are NOT done yet; see the end.

## Step 1: warning text (`results/raw/dflash_check/server_dflash2.log`, line 40)
    W llama_context: DFlash draft has no rope sections but the target uses M-RoPE, using [64, 0, 0, 0]

The engine chose rope sections `[64, 0, 0, 0]` and switched the draft from NeoX RoPE to M-RoPE.

## Step 2: RoPE metadata, target vs draft (`gguf` package read)
| key | target (qwen4exp) | draft (dflash) | differs |
|---|---|---|---|
| rope.freq_base | 10000000.0 | 10000000.0 | no |
| rope.dimension_count | 64 | 128 | **yes** |
| rope.dimension_sections | [11, 11, 10, 0] | missing | **yes** |
| attention.key_length (head dim) | 256 | 128 | **yes** |
| attention.head_count / head_count_kv | 16 / 2 | 16 / 2 | no |
| context_length | 1048576 | 1048576 | no |
| embedding_length | 2048 | 2048 | no |
| block_count | 41 (40 + MTP) | 5 | (different models) |

Two differences, not one:
- the missing sections (what the warning reports);
- the rotary width: the target rotates 64 of its 256 dims (partial rotary, 25%); the draft rotates all 128 of its dims.

## Step 3: how the engine chooses the draft's RoPE
- Code: `src/llama-context.cpp` lines ~284-294. If the draft is `LLM_ARCH_DFLASH`, the target uses M-RoPE
  (`n_pos_per_embd() > 1`), the draft's rope type is NeoX, and it has no rope frequency tensors, the engine
  sets `rope_sections = { n_rot_full/2, 0, 0, 0 }` and switches the rope type to M-RoPE.
- The code comment says: "NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0]". For a text-only prompt, all
  M-RoPE position channels carry the same token position, so `[n/2, 0, 0, 0]` rotates the same pairs by
  the same angles as NeoX over `n` dims. Here `n_rot_full` = 128 (the draft's own rotary width), so the
  fallback gives the same rotation the draft was given in its own metadata.
- So the warning looks cosmetic for text input. The fallback does NOT copy the target's sections
  `[11, 11, 10, 0]`, and it does not change the draft's 128-dim rotation to the target's 64-dim one.
- Positions: I did not yet trace the exact position values the draft receives for the anchor and masked
  slots, or compare them with the target's positions for the same tokens. That is still open.

## Interpretation so far
- The warning is probably not the cause of low acceptance: the fallback matches the draft's own RoPE for
  text. This is a hypothesis from the code and metadata, not a measurement.
- The rotary-width difference (64 vs 128 dims) is by design, since the draft was trained with 128. Copying
  the target's sections (Option A in the brief) would change the draft's rotation and needs a measurement.
- Any acceptance number on this setup is suspect until the prompt-echo output bug (see docs/log.md) is
  explained, because acceptance is computed from the target's verification.

## Correction to the reading above
The fallback condition (`src/llama-context.cpp` ~287) requires `rope_type == NEOX`. The loader sets the DFlash draft's rope type to M-RoPE when the file has non-zero `dflash.rope.dimension_sections` (`src/llama-model.cpp` ~4025). So adding the target's sections to the file (variant A) does switch the draft to M-RoPE and removes the warning. The earlier statement that the file edit would be overridden was wrong.

## Variants (files written by `tools/make_draft_variants.py`; originals untouched)
- baseline: original draft (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`). Warning present.
- A: `dflash.rope.dimension_sections = [11, 11, 10, 0]` added (brief's Option A, metadata only). Warning absent; the draft uses M-RoPE with the target's sections (from the code path above; not separately logged).
- C0: a `rope_freqs.weight` tensor of 64 ones added. The fallback is skipped and the draft keeps plain NeoX over its 128 dims. Warning absent. This is a control: if C0 matches baseline, the fallback itself is not the cause.

## Results (`results/raw/dflash_check/results.csv`)
Setup: NVIDIA RTX 4060 (not AMD), Q4_K_M draft (not Q8_0 395M), pinned batch `-b 2048 -ub 512`, greedy (temperature 0), 128 new tokens, depth 3 (`--spec-draft-n-max 3`), target `UD-IQ1_S` with `-ncmoe 24`. Four workloads (two existing placeholder prompts plus two exploratory ones), 3 requests per workload, one warm-up per server. Acceptance is deterministic, so its spread across the 3 requests is zero; decode tok/s spread is the standard deviation over the 3 requests.

| workload | state | accepted length per block | acceptance rate % | decode tok/s | output equal to plain |
|---|---|---|---|---|---|
| code | before (baseline) | 1.377 | 45.9 | 43.77 +/- 1.21 | no |
| code | after A | 1.377 | 45.9 | 44.33 +/- 1.06 | no |
| code | after C0 | 1.377 | 45.9 | 43.41 +/- 0.90 | no |
| prose | before | 0.789 | 26.3 | 34.01 +/- 1.00 | no |
| prose | after A | 0.789 | 26.3 | 33.81 +/- 0.92 | no |
| prose | after C0 | 0.789 | 26.3 | 32.97 +/- 0.37 | no |
| JSON | before | 1.172 | 39.1 | 40.11 +/- 0.81 | no |
| JSON | after A | 1.172 | 39.1 | 39.75 +/- 1.05 | no |
| JSON | after C0 | 1.172 | 39.1 | 39.43 +/- 0.69 | no |
| math | before | 1.442 | 48.1 | 45.14 +/- 1.06 | no |
| math | after A | 1.442 | 48.1 | 44.95 +/- 1.53 | no |
| math | after C0 | 1.442 | 48.1 | 44.47 +/- 1.14 | no |

Other facts from the runs:
- The first divergence from plain output is at the same character in all three variants (code 195, prose 419, JSON 3, math 36).
- Plain decode in each session varied by up to about 3 tok/s between sessions, so speed differences under about 1 tok/s are not meaningful.

## Decision (Step 7)
**Not the cause.** Neither the target-section metadata (A) nor the explicit fallback-equivalent control (C0) changes acceptance or output. Per Step 7 nothing is kept: the original draft was never modified, and nothing was moved into a conversion script.

## Not done
- Step 8 (second tap): the brief's taps `attn_mix` and `hc_mean` are target tensor names, not runtime options. The draft's tap is fixed in its GGUF. Testing another tap needs a different draft or a source change, which I did not make.
- Option C (source patch): not needed, since A already removed the warning without a change in results.
- Position trace (Step 3): what position indices the draft receives for anchor and masked slots was not traced.

## Commands
    .venv/bin/python tools/make_draft_variants.py
    tools/run_mrope_test.sh   # runs dflash_check.py for baseline, A and C0 with DRAFT_PATH, TAG_SUFFIX and BATCH_ARGS="-b 2048 -ub 512"
    # table: inline script in the session that wrote results/raw/dflash_check/results.csv
