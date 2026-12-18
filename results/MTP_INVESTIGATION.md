# Updated native MTP with expert caching vs DFlash2 (2026-12-17)

Hardware: RTX 4060 Laptop 8 GB, 14 GiB RAM, AC power. Target: UD-IQ1_S shard 1 (shards match the current
Unsloth repository hashes), `-ncmoe 24`, `-c 4096`, `-np 1`, `-b 2048 -ub 512`, greedy, 128 new tokens,
cache_prompt off. Four prompts (code, prose, JSON, math), 3 requests each. Engine: llama.cpp b13361 (pinned).
All numbers come from `results/mtp_*.tsv` (built by `tools/make_mtp_report.py` from the raw JSON and smi logs).

> **CORRECTION (2026-12-17 evening).** The numbers in this report, including the 80.1 tok/s figure and the "80 reached" statement in section 10, come from a session with the GPU held at about 1545 MHz. A later rerun under a different, unlocked clock state (median ~2400 MHz) measured the same depth-3 + 1 GiB configuration at 92.8 tok/s, and plain decoding at 45.9 rather than 40.2. Relative rankings inside one session are more reliable than absolute numbers across sessions. See `docs/log.md` and `results/mtp_rerun_ladder.tsv`; section 12 below gives the rerun results.

## 1. Does our file contain the updated MTP?
Yes, as far as the file can show. The repo's README says every quant includes the MTP layer built in. Our two
shards match the current repository's LFS hashes (`config/model.yaml`), so the built-in MTP is the Dec 7 release.
The engine loads it with `--spec-type draft-mtp` and logs "creating MTP draft context against the target model".
We did not separately confirm the version of the embedded tensors; the hash match is the evidence.

The standalone files (`mtp-Qwen4-35B-A3B-{Q4_K,Q5_K,Q6_K,Q8_0}.gguf`) were downloaded to `models/mtp/` with the
sizes listed by the repo. Their hashes were not compared (the repo tree gives sizes, not hashes, for these). BF16 was not tested.

## 2. Throughput (decode tok/s, mean over 4 prompts x 3 requests)
| config | mean | code | prose | JSON | math |
|---|---|---|---|---|---|
| A plain, no cache | 40.17 | 36.21 | 41.22 | 41.43 | 41.79 |
| B plain + 1 GiB cache | 48.64 | 49.82 | 48.92 | 47.67 | 48.14 |
| D0 DFlash2 d3, no cache | 38.85 | 38.65 | 33.44 | 39.70 | 43.60 |
| D DFlash2 d3 + 1 GiB cache | 62.53 | 63.51 | 56.92 | 63.35 | 66.32 |
| E MTP d3, no cache | 47.25 | 51.79 | 42.57 | 42.52 | 52.12 |
| F MTP d3 + 1 GiB cache | 72.55 | 74.09 | 70.44 | 72.89 | 72.77 |
| G MTP d3 + 1792 MiB cache | 80.14 | 80.52 | 77.89 | 82.61 | 79.56 |
| G2 MTP d3 + 2048 MiB cache | 80.26 | 83.32 | 76.86 | 81.37 | 79.49 |

Full per-prompt mean, median, min, max and sd: `results/mtp_benchmarks.tsv`.
Run-to-run spread is about 2–12 tok/s on a config (e.g. F code sd 12.7), so differences under about 5 tok/s are not meaningful.

The optimal cache for the built-in MTP at depth 3 is at least 1792 MiB. Peak VRAM at 1792 MiB is 7.5 GB; at
2048 MiB it is 7.8 GB (nearly the full 8 GB), and the gain over 1792 is within noise. We recommend 1792 MiB.

## 3. Depth sweep (built-in MTP)
Mean tok/s, no cache: d1 49.1, d2 49.4, d3 47.3, d4 42.9, d5 41.2, d6 37.5, d7 37.3.
With 1 GiB cache: d1 63.9, d2 68.7, d3 72.6, d4 72.7 (d4 has lower acceptance and is worse on prose: 62.1 vs 70.4).
Optimal depth with cache is 3 (d4 is tied on the mean but worse on prose, and it costs more per cycle).
Optimal depth without cache is 2 (49.4, within noise of d1).
Per prompt (with cache): the best depth on code and math is 3, on prose 3, on JSON 3. See `mtp_benchmarks.tsv`.

## 4. Acceptance (draft tokens only; correction and bonus tokens excluded)
Built-in MTP, depth 3, no cache, acceptance code/prose/JSON/math = 72/63/63/80 %. With 1 GiB cache: 79/69/81/77 %.
Committed output tokens per cycle (accepted draft + 1) at d3: about 3.1 (no cache) and 3.3 (cache).
Depth 7 no cache: acceptance falls to 34–53 %; tokens per cycle rises only to 3.4–4.7, so it is slower overall.
Position-wise acceptance (draft 1/2/3 separately): NOT MEASURED. The saved results record aggregate counts per request.
Recording it needs per-position counters in the engine or a log parse, which we have not done.
See `results/mtp_acceptance.tsv`.

## 5. Standalone MTP files vs built-in (depth 3)
| variant | file MiB | no cache | with 1 GiB cache | peak VRAM (cache) |
|---|---|---|---|---|
| built-in | in the model | 47.25 | 72.55 | 6737 MiB |
| standalone Q4_K | 1506 | 44.66 | 66.15 | 7717 MiB |
| standalone Q5_K | 1607 | 47.25 | 66.33 | 7801 MiB |
| standalone Q6_K | 1716 | 47.82 | failed: CUDA OOM at load, then crash | — |
| standalone Q8_0 | 1914 | 46.42 | failed: CUDA OOM at load | — |

Acceptance is about the same for all variants (the file sizes differ by 0.4 GB between Q4_K and Q8_0). The standalone
files raise peak VRAM by about 1.0–1.4 GB over the built-in MTP at the same settings (e.g. no cache: 6671–7081 vs 5691 MiB), which lowers the cache we can fit and so the speed. No standalone
variant beats the built-in MTP. Recommendation: built-in MTP.

## 6. VRAM breakdown
Only peak totals were measured (nvidia-smi, 1 Hz) for each run. Per-component split (target weights, KV cache,
MTP weights, expert cache, compute buffers) was NOT separated; the `component_split` column says so.
Peak totals: plain 5119 MiB, plain + 1 GiB cache 6167, MTP d3 no cache 5691, MTP d3 + 1 GiB 6737,
MTP d3 + 1792 MiB 7505, + 2048 MiB 7761, DFlash2 d3 no cache 5815, DFlash2 d3 + 1 GiB 6841.
So MTP uses less VRAM than DFlash2 at the same cache size (6737 vs 6841 MiB).
See `results/mtp_memory_breakdown.tsv`.

## 7. Expert cache interaction (routing trace; simulated, not engine-reported)
Traces: prose prompt, 128 committed tokens, 1 GiB cache, 24 CPU layers, `tools/moe_trace_analyze.py`
(simulated LRU, 62 slots per layer). Results in `results/raw/moe_trace/`.
| config | unique experts per layer per block (4-token block) | reuse within block | simulated hit rate | simulated upload MiB per committed token |
|---|---|---|---|---|
| plain | 8 per token | 1.00x | 79.7 % | 26.6 |
| DFlash2 d3 | 19.7 | 1.63x | 83.3 % | 37.6 |
| MTP d3 | 19.6 | 1.64x | 81.9 % | 30.2 |
MTP uploads about 20% less per committed token than DFlash2 in this simulation, because it commits more tokens per cycle.
Not measured: real engine hit rates, eviction counts, CPU expert fallback latency, and GPU expert compute latency
separately. The engine does not log these.

## 8. Nsight Systems profile (best MTP configuration, one request)
Configuration: MTP d3 + 1792 MiB cache. Capture: `nsys profile --delay=30 --duration=75` with one 128-token
request inside the window. The earlier manual start/stop attempt hung and was abandoned (see the log).
Raw: `results/raw/nsys/mtp_cache1792_d3.nsys-rep` and `.sqlite`; summary: `results/raw/nsys/mtp_cache1792_d3.summary.txt`.
Result inside the kernel window (4.38 s):
- GPU kernels busy 154 ms (3.5 %). The GPU is idle most of the time.
- Kernels by time: mul_mat_q 58 ms, mul_mat_vec_q 29 ms, mul_mat_vec_q_moe 19 ms, mul_mat_q_few 17 ms.
- Host-to-device copies: 13,987 copies, 2,346 MiB, 203 ms of copy time. Device-to-host: 1,710 copies, 235 MiB.
- CUDA API time: cudaMemcpyAsync 2,255 ms (15,866 calls), cudaStreamSynchronize 1,421 ms (4,735 calls), cudaLaunchKernel 48 ms.
Interpretation: the critical path is host-side waiting on copies and synchronization, not kernel compute.
Caveats: the window was set by delay and duration, not by NVTX ranges, so it may include some non-decode work
(the 4.38 s window is longer than the ~2.2 s the request spent decoding). The 2.3 GB of copies is likely expert
uploads on cache misses, but we did not attribute each copy. The Nsight profile of DFlash2 was not run, so the
direct comparison the brief asks for is NOT done.

## 9. Correctness
Output vs the matched plain reference: MTP depth 3 with no cache and plain no cache differ at the characters
listed in the log (code 195, prose 419, JSON 3, math 36). With the 1 GiB cache, MTP differs from plain + cache at
code 92, prose 225, JSON 3, math identical. Caching changes the output by itself, and so does speculation.
No MTP configuration is reported as lossless. The divergences are near-tie flips of the kind found for DFlash2.
Target verification was not relaxed and no routing was changed.

## 10. Targets (current best: DFlash2 d3 + 1 GiB, 62.53 tok/s mean)
- 80 tok/s: reached by MTP d3 with a 1792 MiB cache on the 4-prompt mean (80.1). Per prompt: code 80.5,
  prose 77.9, JSON 82.6, math 79.6. So it is reached on average, not on every prompt.
- 100 tok/s: not reached (best 80.3 at 2048 MiB).
- 120 tok/s (stretch): not reached.
The gap to 100 is the block time: in the profile, GPU kernels are busy 3.5 % of the time. The work that remains is
data movement and synchronization, which custom kernels would not directly address; reducing expert transfers would.

## 11. Not done
- Position-wise acceptance (needs per-position engine counters).
- Adaptive MTP depth (section 7 of the brief). Not implemented. The data above is enough to design it later.
- A direct Nsight comparison with DFlash2 (same window and method). Not run.
- Engine-reported cache hit rate, eviction counts, and CPU/GPU expert-compute latency split.
- Per-component VRAM breakdown.
- BF16 standalone MTP. Hash comparison of the standalone files against the repo.
- Custom kernels: deliberately not started, per the brief.

## 12. Depth ladder rerun (interleaved, clock logged)
Same session, interleaved no-cache and 1 GiB cache runs, depths 1–8, bookend depth-3 runs. Source:
`results/mtp_rerun_ladder.tsv`. Clock: median SM 2300–2580 MHz, not locked (min ~1890 MHz).

| depth | no cache | 1 GiB cache | cache acceptance |
|---|---|---|---|
| 1 | 60.1 | 80.3 | 85% |
| 2 | 61.6 | 90.3 | 82% |
| 3 | 56.8 | 92.8 | 76% |
| 4 | 53.4 | 89.8 | 65% |
| 5 | 47.3 | 85.3 | 56% |
| 6 | 42.5 | 77.0 | 50% |
| 7 | 45.2 | 74.6 | 44% |
| 8 | 43.7 | 65.4 | 41% |

- With the cache, depths 2–4 are within about 3 tok/s of each other, with sd 5–10 over 12 requests: not separable here.
  Depth 3 is the best mean. Depths 5 and above are clearly lower.
- Without the cache, depth 2 is marginally best (61.6), but within noise of depth 1.
- Prose is the weakest prompt at every depth above 2.
- Depth 3 bookend: 95.1 at the start of the rerun, 92.8 at the end (the start run was overwritten in the JSON; its values are in the console log).
- Depths 5, 6 and 8 under the earlier 1545 MHz session are NOT valid comparisons; see the log.
