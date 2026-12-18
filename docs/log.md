# Log

Dated notes: what ran, what happened.

## YYYY-MM-DD
- TODO

## 2026-12-15 - Baseline setup (measurement only)
- Verified hardware: RTX 4060 Laptop 8 GB (driver 595.112.07, CUDA 12.4), Ryzen 9 8945HS, 14 GiB RAM, Ubuntu kernel 7.0.0-48. Recorded in `config/hardware.yaml`.
- Cloned llama.cpp tag `b12191` (commit `e95426f1`) into `llama.cpp/` and configured CUDA with `-DCMAKE_CUDA_ARCHITECTURES=89`.
- `llama-bench` built and detects the GPU (7807 MiB).
- `llama-server` FAILED to build. The UI asset step in this tag's `scripts/ui-assets.cmake` could not verify its downloaded "latest" UI bundle (missing `bundle[hash].css`, `workbox[hash].js`). The `b1` UI download also returned an HTTP error. Pending decision: patch out the UI step (a local deviation from the pinned commit), use a different tag, or supply a prebuilt binary.
- `llama-bench` at b12191 has no `--cpu-moe` flag (only `-ncmoe / --n-cpu-moe`). Run A in the spec needs a decision: equivalent is `-ncmoe` set to the total layer count, or a larger value.
- Model NOT downloaded yet: `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ1_S, two shards totalling ~19.8 GiB. Needs approval.
- `roofline_bench.py` is NOT in the repo. The file here is a placeholder stub, so Step 1 has not run.

## 2026-12-15 - Benchmark run (measurement only)
- Downloaded `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ1_S (2 shards, 19.80 GiB). sha256 in `config/model.yaml`.
- Engine: llama.cpp b12191 could not load the model (`unknown pre-tokenizer type: 'qwen4'`). Switched to b13361 (commit `96ffc688`), built llama-bench and llama-server with CUDA. Old checkout kept in `llama.cpp-b12191-unused/`.
- Wrote `tools/roofline_kernels.cu` and `tools/roofline_bench.py` (roofline probes); ran them -> `results/roofline.json`.
- Wrote `tools/model_bytes.py` (GGUF accounting) -> `results/model_bytes.json`. 3.39 B active params, 6.78 GFLOP/token.
- Run A (`-ncmoe 41`, all experts in RAM): pp512 389, pp4096 809, tg128 39.5 tok/s. Log: `results/raw/llama_bench_A.json`, `smi_A.csv`.
- Run B (`-ncmoe 24`, first value in the list, loads): pp512 856, pp4096 1112, tg128 49.7 tok/s. Log: `results/raw/llama_bench_B_ncmoe24.json`, `smi_B_ncmoe24.csv`.
- Run C (llama-server, config A, 400-token code and prose, 16K-token TTFT, 3 repeats each, one unmeasured warm-up): code 38.6, prose 35.1 tok/s, TTFT 16K 28.7 s. Log: `results/raw/server_C.json`, `smi_C.csv`.
- Built `bench/prompts/long_16k.txt` (16,000 tokens from `llama.cpp/docs/`). Code and prose prompts are still the short placeholders.
- `--cpu-moe` does not exist in b13361's llama-bench; run A uses `-ncmoe 41` instead.
- Throttle bits seen (SW power cap 0x4, SW thermal 0x20). Busy clock ~2580 MHz vs 3105 MHz max.
- Stopped the llama-server process at the end.
- Outputs: `results/baseline.tsv` (`tools/make_baseline.py`), `results/roofline_points.json`, `results/plots/*.png` (`tools/plot_roofline.py`), `results/BASELINE.md` (`tools/make_report.py`).

## 2026-12-16 - Placement check and two corrections
- Reloaded config A (`-ncmoe 41`, `-c 32768`) and `-ncmoe 24` with `llama-cli -v` (build b13361). Buffer lines are in `results/raw/load_ncmoe41.log` and `load_ncmoe24.log`. Built `llama-cli` at the same commit for this.
- Placement from the logs: config A -> CPU_Mapped experts 7056 MiB (all 40 decoder layers), CUDA0 model 1496.77 MiB, KV 640 MiB + indexer 160 MiB, recurrent state 63 MiB, compute 190.6 MiB (CUDA0) + 28.6 MiB (host). `-ncmoe 24` -> CPU experts 2400 + 1584 MiB, CUDA0 model 4568.77 MiB.
- Correction 1: `tools/model_bytes.py` counted the MTP block (blk.40) as decoder work. llama.cpp reports its tensors as unused. Now excluded: decoder layers are 0..39. Active params 3.389 B -> 3.323 B, FLOPs/token 6.777 -> 6.645 GFLOP. Predicted bounds: A 74.5 -> 77.2 tok/s, B 90.2 -> 91.8 tok/s. Measured tg128 unchanged.
- Correction 2: the `smi_B_ncmoe24.csv` file contained about 1500 idle rows from a stray `smi_logger.py` started in my first failed run. That process was not killed (my `kill` targeted the wrong PID). It is not running now. GPU stats in `make_baseline.py` now use only samples with the model resident in VRAM (>500 MiB). This is applied to all runs: A 38 samples, B 347, C 176. The excluded counts are kept in `results/roofline_points.json`.
- `BASELINE.md` regenerated from these files. The TSV still has no `notes` column required by AGENTS.md rule 2. Not added yet.

## 2026-12-16 - Phase 2 start: audit and profiling attempt
- `tools/resource_audit.py` written and run -> `results/resource_audit.json` (read-only: nothing stopped or changed). Snapshot: RAM 14.4 GiB total, 10.8 GiB available, 2.70 GiB of swap in use, memory and IO pressure zero. Enforced GPU power cap 55 W (max 90 W). AC online. Power profile "balanced". 13 zombie processes. Top CPU users: brave, gnome-shell, a Python process, the Ubuntu "resources" app.
- Correction: the power cap note in the baseline said "N/A". The enforced cap is 55 W. Updated in `BASELINE.md`.
- Nsight Systems: `nsys profile` with GPU tracing captured `results/raw/nsys_B_decode.qdstrm` and `nsys_B_cuda.qdstrm`. The bundled importer (`/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter`, 2023.4.4) fails in `EventCollection`, so no `.nsys-rep` was produced. Likely a version mismatch with the CUDA 13.2 driver. Not resolved.
- CPU sampling is unavailable: `perf_event_paranoid = 4` and no root. Not changed (needs the user's permission and sudo).
- Not yet done in phase 2: the expert placement sweep, routing instrumentation, memory-pressure and page-fault capture, the latency breakdown, and the `notes` column in `baseline.tsv`.

## 2026-12-16 - Nsight Compute attempt (blocked)
- `ncu` on config B decode (first 400 kernels, SpeedOfLight + MemoryWorkloadAnalysis) failed with ERR_NVGPUCTRPERM: no permission for GPU performance counters. Zero kernels profiled. Output: `results/raw/ncu_B_decode.csv`, `results/raw/ncu_B_decode.stderr`.
- Needs either sudo (run ncu as root) or the NVIDIA driver option `NVreg_RestrictProfilingToAdminUsers=0` plus reboot. Not changed.

## 2026-12-16 - Phase 2: Nsight Systems 2025.5.2 trace of config B decode
- Installed `nsight-systems-2025.5.2` (apt, sudo). The bundled 2023.4.4 importer fails on this driver; the new version imports the trace.
- Set `kernel.perf_event_paranoid=1` (sudo) to allow process-tree CPU sampling.
- Trace: `results/raw/ncmoe24_cpu_v2025.nsys-rep` (+ `.sqlite`), config B, `-n 128`, `--trace=cuda,nvtx,osrt --sample=process-tree --cpuctxsw=process-tree`. Traced run 27.0 tok/s (profiling overhead; unprofiled 49.7).
- Result: GPU idle 62% of decode time; PCIe copies 0.3 ms/token during decode; 4.8 GB host-to-device only at load; CPU leaf samples 43% OpenMP barrier spin, 18% libggml-cpu (expert math, 17.7% dot products).
- Written: `results/profiling.tsv` (`tools/profile_summary.py`), `results/PROFILING.md`, plots `profile_latency_breakdown.png`, `profile_gpu_timeline.png`, `profile_cpu_leaf_share.png`.
- Nsight Compute (`ncu`, sudo): run failed on `op_clamp_kernel`; no report. Not resolved.
- Baseline TSV now has the `notes` column required by AGENTS.md.
- Not done: expert placement sweep, expert routing instrumentation, page-fault capture, per-layer breakdown.

## 2026-12-16 - AGENTS.md changed to allow optimization work
- The user asked to change the agent rules (option b) so the repo can test optimizations (expert caching, DFlash2 speculative decoding, CPU fallback) against the baseline.
- `AGENTS.md`: the scope line changed from "measurement only" to "measurement and optimization". Added rules 6-8: the target model and its routing stay fixed; speculative or cached results are not called lossless until checked against greedy output; each optimization is its own configuration row, and engine changes go in a separate checkout so `llama.cpp/` stays at b13361.
- Rules 1-5 are unchanged. `bench/` is still fixed.
- Not yet done under the new rules: reading the expert cache and DFlash2 code, checking DFlash2 draft models for Qwen4, and any optimization run.

## 2026-12-16 - Expert cache and DFlash2: investigation and first greedy check
- **Engine (b13361, unchanged):** `--moe-cache-mib`, `--moe-cache-cpu-share`, `--cpu-moe`, `--load-mode`, `--spec-draft-n-max` are present. `--spec-type draft-dflash2` is a value of `--spec-type`, not a separate flag. `scripts/moe-cache-tune.py`, `docs/moe-cache.md` and `src/llama-moe-cache.cpp` are present. The expert cache works best with pinned experts (`-lm none|mlock|dio`); the default `-lm auto` is mmap'd, where the in-graph path is not used.
- **Draft model:** `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`, file `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, 240,356,608 bytes, sha256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`, downloaded to `models/dflash2/` (gitignored). Its base is `RadixArk/Qwen4-35B-A3B-Dflash2`. Its card says llama.cpp "can read the file's layout but does not run this drafter with the Qwen4 target"; this run tested that claim and b13361 did run it (see below).
- **Not used:** `SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF` (its target is IQ3_XXS, a different quant, and its drafter is in a `.pack` format). Also not downloaded: the BF16 drafter (801 MB, source for other quants).
- **Smoke test** (`results/raw/smoke_dflash2_ncmoe24.log`): config B (`-ncmoe 24`) with `--spec-type draft-dflash2 -md <Q4_K_M> --spec-draft-n-max 3`. Loaded and generated. Log warnings: "DFlash draft has no rope sections but the target uses M-RoPE, using [64,0,0,0]" and a memory-fitting warning ("dflash requires ctx_other"), noted as normal during fitting. Draft acceptance on one short code prompt: 42/61 = 68.9%.
- **Greedy check** (`tools/dflash_check.py`, `results/speculative_decoding_check.tsv`, raw under `results/raw/dflash_check/`): plain vs DFlash2 (depth 3), config B, greedy, 128 tokens, 3 repeats, 4 prompts. The two bench prompts are the PLACEHOLDER prompts; the JSON and math prompts are exploratory. Outputs are NOT identical to plain decoding on any prompt. Within each configuration, the three repeats are identical.
  - Speed (median tok/s, plain vs DFlash2): code 37.2 vs 46.8 (1.26x, acceptance 45.9%); prose 43.1 vs 34.2 (0.79x, 26.3%); JSON 40.1 vs 41.8 (1.04x, 39.1%); math 43.5 vs 47.7 (1.10x, 48.1%).
  - Note: plain decode here is about 40 tok/s, below the 47 tok/s of `llama-bench` at `-ncmoe 18`/`24` in the sweep. This is a server-vs-bench difference and is not directly comparable.
- **Control** (`tools/dflash_control.py`, `results/raw/dflash_check/control.json`):
  - Plain decoding with `-b 16 -ub 16` changes the output versus the default batch (diverges at char 1 on the code prompt). So plain decoding in this engine is NOT batch-invariant, and the non-speculative reference depends on batch settings.
  - DFlash2 at depth 1 matches plain on the code prompt and diverges on the other three.
  - Interpretation: the divergence is consistent with numerical differences from batched evaluation during verification. This is NOT proven. A state-rollback bug has not been ruled out, and nothing so far isolates it.
- **Conclusion for AGENTS.md rule 7:** DFlash2 is NOT reported as lossless. The speedups above are measured but do not count as verified throughput until the greedy mismatch is explained or the comparison is redone at matched batch settings.
- **Next:** isolate the mismatch (for example a logit comparison of plain vs verified positions, or the same batch size on both sides), then the cache sweep. The rope-section fallback for the draft is still unexamined.

## 2026-12-16 - DFlash2 with MTP off, batch-matched greedy check
- MTP: off. Server logs show only "unused tensor blk.40.nextn.*" and the speculative implementation loaded is `draft-dflash2`. Plain runs use no speculation.
- Ran `tools/dflash_check.py` with `BATCH_ARGS="-b 16 -ub 16"` on both plain and DFlash2 (depth 3), greedy, 128 tokens, 3 repeats. Results: `results/speculative_decoding_check_ub16.tsv`, raw in `results/raw/dflash_check/*_ub16*`.
- Result: outputs still NOT identical to plain decoding on any of the four prompts. Speed (median tok/s, plain vs DFlash2): code 41.3 vs 46.7, prose 41.2 vs 37.1, JSON 42.6 vs 41.2, math 43.5 vs 49.7. Acceptance 32% to 53%.
- So matched batch size does not remove the mismatch. The numerical-noise explanation is weakened; a rollback or verification bug is now the leading suspect, not yet confirmed.

## 2026-12-16 - M-RoPE warning on the DFlash2 draft: steps 1-3 (read-only)
- Warning: "DFlash draft has no rope sections but the target uses M-RoPE, using [64, 0, 0, 0]" (`results/raw/dflash_check/server_dflash2.log`).
- Metadata: target rotates 64 of 256 head dims with sections [11, 11, 10, 0]; draft rotates 128 of 128 with no sections. freq_base and context length match. See `results/mrope_report.md`.
- Code: `src/llama-context.cpp` ~284-294 switches the draft to M-RoPE `[n_rot/2, 0, 0, 0]`. For text this should match the draft's own NeoX rotation (hypothesis, not measured).
- Not done: before/after acceptance runs and any metadata edit or patch. Output correctness issue (prompt echo) is still open and affects any acceptance number.

## 2026-12-16 - DFlash2 prompt-echo bug: narrowing (not fixed)
- Prompt echo: on the prose prompt at `-b 16 -ub 16`, DFlash2 output starts by repeating the instruction. Plain decoding at the same batch size answers normally ("A. The sky is blue...").
- Depth dependence: echo at depth 1, 2 and 3 with `-ub 16`. At default batch size (512), depth 1 matches plain output for the first 500+ characters.
- Position of the error: first token `\n` matches plain. At the second output position, plain greedy ranks `A` first and DFlash2 ranks `Ex` first. Top-candidate ranking from the server's `n_probs` output (probability values came back as 0, so only the ranking is used). So the target's own verification ranking changes.
- Checked and ruled out as sole cause: plain decoding at `-ub 16` has no echo.
- Not yet known: which code path (verify batch, ubatch boundary, or recurrent-state handling) produces the wrong ranking. Not fixed. No patched checkout yet.
- Cleanup: a leftover llama-server I started (port 8093) was stopped.

## 2026-12-16 - DFlash2 prompt-echo: diagnosis (no fix; no logic bug found)
- **Correction to the previous entry:** the "depth 1 echoes at batch 16" result came from a leftover depth-2 server. The depth-1 server could not bind port 8093 (`results/raw/dflash_check/bisect_depth1.log`). Re-run on fresh servers: batch 16 echoes at depth 1 and depth 3 (`ub_sweep` runs). Depth 1 at batches 8, 32, 64 and 512 does not echo.
- **The plain target is not batch-invariant.** With no speculation, first-token logprobs for the same prompt change with batch size (`results/raw/dflash_check/first_token_ub*.log`):
  - batch 512 and 64: top `\n\n` -0.95, `\n` -1.055
  - batch 16: top `\n` -0.909, `\n\n` -1.062 (argmax flips, margin about 0.1 nats)
  - batch 8: top `\n\n` -0.804, `\n` -1.152
- **Position 2 at batch 16** (same context `prompt + \n`): plain picks `A` (-2.18), DFlash2 picks `Ex` (-2.41, `A` -2.59). A 0.4-nat gap on the same token. Verification runs 2-row batches, plain runs 1-row batches, so their kernels round differently.
- **Conclusion:** the echo is a greedy near-tie flip caused by batch-size-dependent numerics in this engine and quant (UD-IQ1_S on CUDA). It is not shown to be a DFlash2 logic error. The no-echo cases at other batch sizes fit the same explanation.
- **Consequence for AGENTS.md rule 7:** exact greedy agreement with plain decoding is not reachable here unless the batch shapes or kernels are made identical. Option for a decision: change the correctness standard to a measured divergence rate and logprob difference, with batch sizes fixed and disclosed.
- **Not done:** no patched checkout, no code change, no fix. The verification code path was read (`tools/server/server-context.cpp` around lines 4940-5010, 4661-4830) and showed no index error.
- Servers from these tests were all stopped.

## 2026-12-16 - DFlash2 batch setting pinned to ubatch 512 (workaround, not a fix)
- Decision: all DFlash2 and plain comparison runs use `-b 2048 -ub 512`. Reason: batch sizes 8, 32, 64 and 512 did not echo on the prose prompt at depth 1, batch 16 did. This avoids the trigger; it does not fix the near-tie numerical flips (see the diagnosis entry above).
- `tools/dflash_check.py` default `BATCH_ARGS` set to `-b 2048 -ub 512`.
- Metrics from the existing batch-512 greedy runs (`results/raw/dflash_check/results_plain.json`, `results_dflash2.json`; these were run with the same effective flags before the pin, since 512 is the default ubatch):
  - code: prefix match 195 of 588 chars
  - prose: prefix match 419 of 625 chars, no echo
  - JSON: prefix match 3 of 558 chars
  - math: prefix match 36 of 387 chars
  - Repeats are identical within each configuration.
- Not measured for these runs: per-token logprob gap (only the single batch-16 position-2 example exists), and more prompts are needed for a divergence rate.
- AGENTS.md rule 3: this pin is the environment change recorded here.

## 2026-12-16 - M-RoPE test on the DFlash2 draft (steps 1-8 except the second tap)
- Created two draft variants with `tools/make_draft_variants.py` (originals untouched): A adds `dflash.rope.dimension_sections=[11,11,10,0]`; C0 adds a `rope_freqs.weight` tensor of ones. Both verified to keep all original keys and tensors.
- Ran `tools/run_mrope_test.sh` (baseline, A, C0; batch 2048/512; greedy; depth 3; 4 workloads; 3 requests each).
- Warning: present for baseline, absent for A and C0.
- Result: acceptance, accepted length, first divergence from plain output, and output equality are identical across all three. Decode tok/s differs by less than 1 tok/s, within session noise.
- Decision: not the cause. Nothing kept; the original draft is unchanged.
- Correction: my earlier reading of the fallback condition missed the rope-type check. The metadata edit does take effect (rope type becomes M-RoPE).
- Not done: second tap (no runtime tap option exists), position trace.
- Details: `results/mrope_report.md`, `results/raw/dflash_check/results.csv`.

## 2026-12-16 - EAGLE-3 Step 1: no compatible checkpoint
- Searched Hugging Face for EAGLE-3 drafts for Qwen4-35B-A3B. None found. Candidates: Qwen 4B drafts (wrong size) and Qwen3.5/3.6-35B-A3B drafts (matching hidden size 2048 and vocabulary 248320, but trained on a different base).
- Per the brief, no incompatible draft was benchmarked. No conversion, load, sweep or matrix was run.
- Training go/no-go estimate written to `results/eagle3_report.md`: about 31 GPU-hours of target forward for 100M tokens, about 1.2 TB of hidden states to stream. Recommendation: no-go for now. Not approved, not started.
- The brief's baseline numbers (fresh 90, gate 101, prose 61, occupancy 58) come from another machine and were not reproduced here. Our DFlash2 acceptance numbers are the ones in `results/mrope_report.md`.

## 2026-12-17 - DFlash2 vs ordinary decoding investigation (expert cache on and off)
- Ran `tools/spec_matrix.py`: plain without cache, plain with cache 2048 and 1024 MiB, DFlash2 depth 1-7 without cache, DFlash2 depth 1-3 with cache 1024 MiB. Four prompts, 3 requests each. Results: `results/spec_matrix.tsv`, `results/raw/spec_matrix/`.
- DFlash2 + cache 2048 MiB: CUDA out of memory (`results/raw/spec_matrix/dflash2_cache_d3.server.log`). Not counted as a result; cache 1024 MiB is used for the DFlash2 comparison.
- Expert cache alone: plain decode 36-42 tok/s without cache, 48-50 with 1024 MiB, 52-54 with 2048 MiB.
- DFlash2 depth 3 + cache 1024 MiB: 57-66 tok/s, above plain + cache 1024 MiB on all four workloads. Without the cache, DFlash2 is at or below plain.
- Routing trace (`results/raw/moe_trace/`, `tools/moe_trace_run.py`, `tools/moe_trace_analyze.py`): reuse 1.63x within a verification block; simulated upload 37.6 vs 26.6 MiB per committed token (simulated, not engine-reported).
- Correctness: the cache alone changes the output versus no-cache plain decoding (differs at character 1 on code). Claims must use the matching reference.
- Not measured yet: draft vs verification latency and sync/rollback (needs Nsight Systems on DFlash2 + cache), RAM per configuration, depths 4-7 with the cache.
- Details: `results/spec_investigation.md`.

## 2026-12-17 - Updated native MTP vs DFlash2 (with and without expert cache)
- Checked the target: our two UD-IQ1_S shards match the current Unsloth repository hashes, so the built-in MTP is the Dec 7 release. Engine: `--spec-type draft-mtp` loads it.
- Ran `tools/spec_matrix.py` for built-in MTP at depths 1–7 without cache, depths 1–3 with 1 GiB cache, cache sweep 1280/1536/1792/2048 MiB at depth 3, depth 4 with 1 GiB cache. Results: `results/spec_matrix.tsv`, `results/raw/spec_matrix/`.
- Standalone MTP files Q4_K, Q5_K, Q6_K, Q8_0 downloaded to `models/mtp/` (gitignored). Each run at depth 3 with and without cache. Q8_0 with 1 GiB cache: CUDA OOM at load. Q6_K with 1 GiB cache: CUDA OOM at load, then crash (`results/raw/spec_matrix/mtpfile_Q6_K_cache1024_d3.server.log`). Neither is counted as a result.
- Best built-in MTP: depth 3 with 1792 MiB cache, 80.1 tok/s mean over 4 prompts. 2048 MiB gives 80.3 but peaks at 7.8 GB VRAM; 1792 recommended. Depth 4 with cache gives no gain.
- Routing trace of MTP d3 with 1 GiB cache (`results/raw/moe_trace/mtp_cache1024_d3.analysis.txt`): simulated upload 30.2 MiB per committed token vs 37.6 for DFlash2 (simulated, not engine-reported).
- Nsight Systems: first manual start/stop capture hung after the server was ready and was stopped by PID. Retried with `nsys profile --delay=30 --duration=75`; report `results/raw/nsys/mtp_cache1792_d3.nsys-rep`. Inside a 4.4 s window: GPU kernels busy 3.5%; cudaStreamSynchronize 1.42 s; cudaMemcpyAsync API 2.26 s; H2D 2.3 GB. Window is not NVTX-bounded (caveat in report). No DFlash2 profile run, so no direct comparison yet.
- Output differs from matched plain references for MTP as it does for DFlash2 (near-tie flips). Nothing reported as lossless.
- Built `results/mtp_benchmarks.tsv`, `results/mtp_acceptance.tsv`, `results/mtp_cache_sweep.tsv`, `results/mtp_memory_breakdown.tsv`, and plots in `results/plots/mtp_*.png` with `tools/make_mtp_report.py`.
- Not measured: position-wise acceptance, engine cache hit rate and eviction counts, per-component VRAM split, DFlash2 Nsight comparison, adaptive depth, BF16 standalone MTP. Details: `results/MTP_INVESTIGATION.md`.

## 2026-12-17 - Roofline plot updated with all measured decode configurations
- `tools/plot_roofline.py` now also plots every configuration in `results/raw/spec_matrix/*.json` (plain with 0/1024/2048 MiB cache, DFlash2 depths 1–7 with and without cache, built-in MTP depths 1–7 and cache sweep, standalone MTP Q4_K/Q5_K/Q6_K/Q8_0). Each point is the mean of 12 requests; bars are min–max; key configurations listed in a box on the figure.
- Vertical position is achieved GFLOP/s = committed tok/s × 6.645 GFLOP/token. Horizontal position is the baseline decode AI for all points, because bytes per token were not measured for cached or speculative runs. This matches the placement-sweep convention.
- Limitation: speculative points can sit above the per-token predicted bound (e.g. 77–92 tok/s) because one weight pass commits several tokens. The roofline does not show this; it is a per-token model.
- Output: `results/plots/roofline_baseline.png` (overwritten; the previous version is in git history); `results/plots/decode_breakdown.png` regenerated from unchanged inputs.

## 2026-12-17 - Roofline plot restructured (supersedes the previous entry)
- The spec/cache configurations are no longer plotted on the roofline: their bytes per token were not measured, so placing them at baseline AI overlapped and misled. The roofline now shows ceilings, the baseline A/B runs and the placement sweep only.
- All 32 measured decode configurations are in `results/plots/decode_configs.png`: mean of 12 requests, min–max line, sorted by mean tok/s, with the 80/100/120 tok/s targets and the current best (DFlash2 d3 + 1 GiB, 62.5) marked.
- Predicted-bound text labels removed from the roofline (the values stay in `decode_breakdown.png`).
- Regenerated by `tools/plot_roofline.py`.

## 2026-12-17 - MTP depth extension (5, 6, 8) and a clock confound
- Ran `tools/spec_matrix.py` for built-in MTP at depth 5 and 6 with 1024 MiB cache, and depth 8 with and without cache. Raw: `results/raw/spec_matrix/mtp_cache1024_d5|d6|d8.json`, `mtp_nocache_d8.json`, with smi logs.
- Means (4 prompts x 3 requests): depth 5 + cache 86.3 (sd 12.3, range 63.1–98.5); depth 6 + cache 78.1 (range 62.5–94.0); depth 8 + cache 64.9 (range 31.8–83.5); depth 8 no cache 44.9. Depth 4 + cache 72.7 and depth 3 + cache 72.5 were measured earlier.
- CONFOUND: depth 1–4 runs, the cache sweep, plain and DFlash2 runs held the GPU at 1545 MHz (median SM clock, ~25–38 W). The depth 5, 6, 8 runs ran at about 2385–2512 MHz (~45–61 W). The clock state changed between sessions (cause not identified; the earlier expert-placement sweep also ran at 1545 MHz). Depth 5/6/8 therefore cannot be compared with depth 1–4 as measured. No depth ranking is claimed until the depth ladder is re-run under one clock state.
- Per-prompt means at depth 5 + cache (clock-confounded): code 96.5, prose 67.6, JSON 86.6, math 94.5. Prose is the weak prompt at every depth above 3.

## 2026-12-17 (evening) - Depth ladder rerun, interleaved, with clock logged
- Ran `RUN_SUFFIX=__rerun tools/spec_matrix.py`: plain no-cache, MTP d3 (no cache and 1 GiB), then depths 1–8 with and without a 1 GiB cache, interleaved, with bookend d3-cache runs. Raw: `results/raw/spec_matrix/*__rerun.*`, console log `results/raw/mtp/rerun_ladder.log`. Summary: `results/mtp_rerun_ladder.tsv` (`tools/summarize_rerun.py`).
- Drift check: depth 3 + cache at the start of the rerun averaged 95.1 tok/s (from the console log); at the end, 92.8 (saved JSON). Difference 2.3 tok/s, inside run-to-run sd (~5.5).
- Bookkeeping error: both d3 bookends used the same output name, so the JSON holds the end run only; the start run exists only in the console log (`results/raw/mtp/rerun_ladder.log`, lines 27–39).
- CLOCK STATE: unlike the earlier runs, this session ran at a median SM clock of ~2300–2580 MHz (min ~1890 MHz); it was not locked. Absolute tok/s are therefore not comparable with the earlier 1545 MHz session: plain no-cache rose 40.2 → 45.9, MTP d3 + 1 GiB rose 72.5 → 92.8. The 80 tok/s "target reached" statements in `results/MTP_INVESTIGATION.md` came from the 1545 MHz session and are conditional on it.
- Rerun results (mean tok/s, 12 requests each):
  - With 1 GiB cache: d1 80.3, d2 90.3, d3 92.8, d4 89.8, d5 85.3, d6 77.0, d7 74.6, d8 65.4. Acceptance falls from 85% (d1) to 41% (d8).
  - No cache: d1 60.1, d2 61.6, d3 56.8, d4 53.4, d5 47.3, d6 42.5, d7 45.2, d8 43.7.
- Within this session, depths 2–4 with cache are within ~3 tok/s of each other with sd 5–10: not separable at 12 requests. Depth 3 is the best mean; depths 5 and up are lower. Prose is weakest at every depth.
- Not done: clock lock (needs sudo or a power-profile change); the rerun clock is still not fixed, so cross-session comparison remains invalid.

## 2026-12-17 - Record of all speculative and expert-cache runs
- `tools/make_spec_record.py` writes `results/spec_runs_all.tsv`: one row per result file (55 runs: 2026-12-16 matrix and 2026-12-17 evening rerun), with mean/sd/min/max, per-prompt means, draft proposed/accepted, acceptance %, SM clock median, power median and peak VRAM from the smi logs. Regenerate after any new run.
- `results/spec_matrix.tsv` predates this and has no MTP rows; it is superseded by `spec_runs_all.tsv` (not deleted).
- Runs with NO result file (recorded here so the record is complete):
  - `dflash2_cache_d3` (DFlash2 d3, 2048 MiB cache): CUDA out of memory; `results/raw/spec_matrix/dflash2_cache_d3.server.log`.
  - `mtpfile_Q8_0_cache1024_d3`: CUDA out of memory at load; log in `results/raw/spec_matrix/`.
  - `mtpfile_Q6_K_cache1024_d3`: CUDA out of memory at load, then crash; `results/raw/spec_matrix/mtpfile_Q6_K_cache1024_d3.server.log`.
  - Nsight Systems capture with manual start/stop (MTP d3 + 1792 MiB): hung after server start; stopped by PID. Replaced by the fixed-duration capture in `results/raw/nsys/`.
  - Depth-3 bookend, start of rerun: result exists only in the console log `results/raw/mtp/rerun_ladder.log` (lines 27–39); the JSON was overwritten by the end bookend (documented above).
- Clock state of every run is in the record; the 1545 MHz matrix and the ~2300–2580 MHz rerun are not comparable in absolute terms (see the correction in `results/MTP_INVESTIGATION.md`).
