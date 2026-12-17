# Profiling: where the decode time goes (config B)

Status: **partial**. GPU timeline and CPU sampling were captured and analysed for config B
decode. The expert placement sweep, expert routing analysis, page-fault measurement and
per-kernel Nsight Compute numbers are **not** done yet (see section 7).

Engine: llama.cpp `b13361` (`96ffc688`). Model: Qwen4-35B-A3B UD-IQ1_S. Device: RTX 4060
Laptop, AC power, `balanced` profile, enforced GPU cap 55 W.

## 1. Headline

- Unprofiled config B: **49.73 tok/s = 20.11 ms per token** (baseline, `results/baseline.tsv`).
- The traced run (GPU + CPU sampling) ran at **27.0 tok/s = 37.0 ms per token**. Profiling overhead
  is about 45% in that mode, so the traced run is used for **proportions**, not absolute times.
- **The GPU is idle for 62% of the traced decode time.** While the GPU waits, CPU threads are
  mostly spinning in OpenMP barriers, not doing expert arithmetic.
- **PCIe is not a meaningful decode cost**: about 0.3 ms per token, under 1% of token time.

## 2. Per-token breakdown (traced run, measured)

Source: `results/raw/ncmoe24_cpu_v2025.nsys-rep` (+ `.sqlite`), summarised by
`tools/profile_summary.py` into `results/profiling.tsv`.

| Quantity | Value | Basis |
|---|---:|---|
| Decode wall time per token | 37.03 ms | 4.739 s over 128 tokens (graph window) |
| GPU busy inside CUDA graphs | 13.90 ms (37.5%) | sum of graph kernel durations |
| GPU idle | 23.12 ms (62.5%) | wall minus busy |
| CUDA graph launches per token | 28.8 | 3689 launches / 128 tokens |
| Host to device during decode | 1.59 MB per token | copy records inside the decode window |
| Device to host during decode | 1.18 MB per token | copy records inside the decode window |
| PCIe copy time per token | 0.30 ms | copy durations inside the decode window |
| Host to device at load | 4792 MB | model upload, matches the 4568.8 MiB CUDA0 buffer |

`results/plots/profile_latency_breakdown.png` shows the GPU busy and idle split.

## 3. GPU timeline

`results/plots/profile_gpu_timeline.png`: GPU busy per 100 ms across the decode window.
Busy rises from about 5% in the first second to about 55% by the end. Early tokens are
slower. I checked file-access syscalls: all 57 events are before decode starts, and none
move bytes during decode, so disk reads don't explain the early slowdown. Page faults were
not traced, so memory faults are still a possible cause. This is an open question.

## 4. CPU samples (traced run, 26,381 leaf samples)

`results/plots/profile_cpu_leaf_share.png`, `results/profiling.tsv`:

| Leaf frame library | Share of leaf samples |
|---|---:|
| `libgomp` (OpenMP barrier spin) | 43.0% |
| kernel | 29.5% |
| `libggml-cpu` (expert math) | 18.4% |
| `libcuda` (driver) | 6.3% |

Within `libggml-cpu`, the expert dot products account for 17.7% of leaf samples:
`ggml_vec_dot_iq1_s_q8_K` 11.2% and `ggml_vec_dot_iq2_xxs_q8_K` 6.5%.

Reading: most CPU thread time is waiting at OpenMP barriers, and only about 18% is the
expert arithmetic itself. Other (unresolved) addresses were not symbolised.

CUDA API time: `cudaStreamSynchronize` is 55.6% (16,889 calls, average 113 µs), and
`cudaMemcpyAsync` is 35.1%. This indicates the host synchronises with the GPU often.

## 5. Answers to the questions in the phase-2 brief

1. **Primary decode bottleneck.** Serialisation of the CPU expert path with the GPU work.
   The GPU is idle 62% of the time while CPU threads wait at barriers. This is measured.
2. **The ~9.22 ms gap** (estimate, not a direct measurement). Scaling the traced GPU-busy
   fraction (37.5%) to the unprofiled 20.11 ms gives about 7.5 ms of GPU busy time. The
   model's GPU-bytes term for config B is 7.6 ms, so the GPU side matches the model. The
   remaining ~12.5 ms per token is the GPU waiting for the CPU expert step. The model
   predicts 3.3 ms for that step (its RAM-bytes term), so the CPU path runs about 3.8 times
   slower than its bandwidth-only prediction. The scaling assumes profiling overhead is
   uniform across GPU and CPU work, which is unverified.
3. **Is PCIe a meaningful bottleneck?** No. About 0.3 ms per token during decode. The
   large transfers are at load only (4.8 GB).
4. **Is RAM capacity or bandwidth limiting?** Capacity: no evidence of it. No file reads
   occur during decode, and the resource audit showed no memory pressure at idle. Bandwidth:
   not confirmed. The measured 40 GB/s RAM figure is a streaming sum, and I did not measure
   how fast the expert kernels stream from RAM during decode.
5. **Does the n-gram table cause significant memory pressure?** Not established. No file
   reads occur during decode. Page-fault counts were not captured, so lookup-driven faults
   can't be ruled out.
6. **Best expert placement.** Not answered. The sweep has not been run.
7. **Background applications.** Not quantified during runs. The idle audit showed the
   browser and desktop shell as the top CPU users, and the sweep has not been run.
8. **Three highest-impact optimisations.** Not ranked yet. Candidates to test, not
   conclusions: (a) cut the OpenMP barrier spinning on the CPU expert path (43% of samples);
   (b) overlap CPU expert work with GPU work, so the two terms don't add; (c) speed up the
   CPU expert dot products (17.7% of samples). Each needs a measurement before it is
   claimed.
9. **Realistic ceiling without changing model quality.** The model's current bound of
   91.8 tok/s assumes the GPU and CPU terms run in sequence. If the CPU term were fully
   hidden behind the GPU term, the bound would be about 1 / 7.6 ms = 131 tok/s. Overlap is
   not achieved today, and this ceiling is theoretical.

## 6. Method and caveats

- Trace tool: Nsight Systems 2025.5.2 (`/opt/nvidia/nsight-systems/2025.5.2/bin/nsys`). The
  bundled 2023.4.4 importer could not read these traces. The newer version imports them.
- Trace options: `--trace=cuda,nvtx,osrt --sample=process-tree --cpuctxsw=process-tree`.
  `perf_event_paranoid` was set to 1 (sudo) for CPU sampling.
- NVTX ranges are not present, so the decode window is taken from CUDA graph launches.
- Graph kernels appear only in the graph trace table, so per-kernel times for decode come
  from `ncu`, which is not working yet. The kernel summary table contains only about 0.6 s of
  kernels and does not cover decode.
- Overhead: the traced run is 27.0 tok/s against 49.7 unprofiled. An earlier GPU-only
  trace ran at 43.3 tok/s. All traced percentages are from the sampled run and are
  proportions.
- The resource audit (`results/resource_audit.json`) is a single idle snapshot, not a
  snapshot per run.

## 7. Not done (phase 2 remaining)

- Nsight Compute per-kernel numbers: blocked. Last run failed on `op_clamp_kernel`, and no
  report was produced.
- Expert placement sweep (`results/expert_placement.tsv`): not started.
- Expert routing instrumentation (`results/expert_routing.json`): not started. This needs a
  patched engine, which moves off the pinned commit.
- Page faults, resident memory per process, and cold-versus-warm measurements.
- Latency breakdown per layer (NVTX ranges needed).
- Raw artifacts: `results/raw/ncmoe24_cpu_v2025.nsys-rep` and `.sqlite`. The older
  `ncmoe24.qdstrm` and `ncmoe24_cpu.qdstrm` files from the 2023 importer are not readable.
