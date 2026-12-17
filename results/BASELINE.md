# Baseline report: Qwen4-35B-A3B (UD-IQ1_S) on RTX 4060 Laptop

Status: **measured**. Naive baseline, measurement only. No setting was tuned.

Model: `unsloth/Qwen4-35B-A3B-GGUF`, quant `UD-IQ1_S`, 2 shards. Engine: llama.cpp `b13361`, commit `96ffc6887ffc1661383339799b5ec9133230cc09`.

## 1. Hardware ceilings

| Ceiling | Median | Min | Max | Unit |
|---|---:|---:|---:|---|
| VRAM read bandwidth | 218.33 | 218.32 | 225.09 | GB/s |
| PCIe H2D bandwidth | 12.93 | 12.87 | 13.02 | GB/s |
| RAM read bandwidth | 40.04 | 39.96 | 40.14 | GB/s |
| FP16 tensor peak (FP32 accum) | 29.54 | 29.10 | 29.69 | TFLOP/s |

Device: NVIDIA GeForce RTX 4060 Laptop GPU (CC 8.9), VRAM 7808 MiB (7665 MiB free at start), 16 CPU threads.

GPU state during the ceiling probes (nvidia-smi, before vs after):

| | SM clock (MHz) | Power (W) | Temp (C) | pstate | GPU util (%) |
|---|---:|---:|---:|---|---:|
| before | 210 | 1.63 | 48 | P8 | 0 |
| after | 2610 | 42.01 | 62 | P0 | 100 |

## 2. Model accounting (from the GGUF)

Architecture `qwen4exp`: 40 decoder layers + 1 MTP (nextn) block, 256 routed experts, 8 used per token. Total file size 19.80 GiB (56.38 B parameters).

| Group | Tensors | GiB | Params (M) |
|---|---:|---:|---:|
| ngram_table | 1 | 10.729 | 20,480.5 |
| routed_experts | 120 | 6.891 | 32,212.3 |
| attention_linear | 310 | 0.734 | 1,297.3 |
| token_emb_output | 2 | 0.533 | 1,017.1 |
| mtp_block | 30 | 0.453 | 858.6 |
| other | 289 | 0.380 | 385.0 |
| shared_experts | 160 | 0.081 | 125.9 |

Active per decode token: **3.323 B params** (2.316 B always-on + 1.007 B routed, 3.12% of experts per layer).
FLOPs/token = 2 x active = **6.645 GFLOP**.

| -ncmoe | GPU bytes/token (GiB) | CPU bytes/token (GiB) | Routed experts in RAM (GiB) |
|---:|---:|---:|---:|
| 41 | 1.4588 | 0.2153 | 6.891 |
| 40 | 1.4588 | 0.2153 | 6.891 |
| 36 | 1.4839 | 0.1902 | 6.086 |
| 32 | 1.5090 | 0.1650 | 5.281 |
| 28 | 1.5308 | 0.1433 | 4.586 |
| 24 | 1.5525 | 0.1216 | 3.891 |

Lookups (token embedding, n-gram table) and the MTP block (blk.40, reported unused by llama.cpp) are excluded from FLOPs and bytes per token. The MTP block is 0.453 GiB of the file.

Check against llama.cpp's own buffer report (config A, `-ncmoe 41`, `results/raw/load_ncmoe41.log`): CPU_Mapped expert buffer 7056 MiB = 6.891 GiB here; CUDA0 model buffer 1496.77 MiB against 1.459 GiB of GPU-resident non-expert weights here. The `-ncmoe 24` load (`load_ncmoe24.log`) gives CPU experts 2400 + 1584 MiB = 3.891 GiB here.

## 3. Baseline speed

| run | config | pp512 | pp4096 | tg128 | code tok/s | prose tok/s | TTFT 16K (s) | peak VRAM (MiB) | median GPU clock (MHz) | median power (W) | throttled |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A_cpu_moe_ncmoe41 | A: -ncmoe 41 (all experts in RAM) | 389.05 | 808.58 | 39.46 | - | - | - | 2427 | 2580 | 49.8 | y |
| B_ncmoe24 | B: -ncmoe 24 | 855.89 | 1111.61 | 49.73 | - | - | - | 5499 | 2580 | 40.5 | y |
| C_server_A | A: llama-server -ncmoe 41, -c 32768 --jinja --reasoning-budget 0 --temp 0.2 | - | - | - | 38.59 | 35.08 | 28.72 | 3035 | 2580 | 47.4 | n |

Tokens/s values are medians over 3 repeats (llama-bench `samples_ts`; server `timings`). Ranges are in `results/roofline_points.json`.

Server (run C) detail: code and prose each generated 400 tokens per repeat; the 16K prompt was 16000 tokens. Prefill over the 16K prompt ran at 557.1 tok/s (median).

## 4. Plots

![roofline](plots/roofline_baseline.png)

![decode breakdown](plots/decode_breakdown.png)

## 5. Interpretation

- **Decode is memory-bound, prefill is not.** Decode has an arithmetic intensity of 3.70 FLOP/byte, far below the VRAM ridge point (~135 FLOP/byte). Prefill (pp512, AI 379) sits on the compute side but reaches only 8.8% (run A) and 19.3% (run B) of the FP16 peak.
- **The tier that dominates decode is VRAM, then RAM; PCIe is not in the decode bound.** Predicted decode time splits 55% VRAM / 45% RAM for run A and 70% VRAM / 30% RAM for run B. The decode formula moves no bytes over PCIe, so PCIe does not enter the decode bound.
- **Measured decode is 51% (A) and 54% (B) of the predicted bound.** Predicted bound is 77.2 tok/s for A and 91.8 tok/s for B, against measured 39.5 and 49.7 tok/s. Keeping 16 decoder layers' experts on the GPU (-ncmoe 24 instead of 40) raised tg128 by 26%, as the bound predicts.
- **Throttling is present.** The driver reported software power-cap and thermal-slowdown bits during the runs (nvidia-smi throttle bitmasks seen: 0x4 = software power cap, 0x20 = software thermal slowdown, 0x24 = both; 0x0 and 0x1 mean no throttle / GPU idle). The busy SM clock held at about 2580 MHz against a 2595 MHz maximum; the maximum temperature was 88 C.
- **Probable source of the gap:** the decode model counts only weight bytes at peak bandwidth, so the remainder is most likely per-token work the model does not count (CPU expert kernels that do not reach the measured 40 GB/s, and per-layer synchronisation between CPU and GPU), not a bandwidth shortfall on either link.

## 6. Setup and deviations from the spec

- **Engine version.** The spec named `b12191`. That tag cannot load this architecture (`unknown pre-tokenizer type: 'qwen4'`), so the measurements use `b13361` (the newest release tag, which includes `qwen4exp`). The b12191 checkout is kept in `llama.cpp-b12191-unused/`.
- **`--cpu-moe` replaced.** `llama-bench` at b13361 has no `--cpu-moe`. Run A uses `-ncmoe 41`, which puts the experts of all 40 decoder layers in RAM (llama.cpp ignores the 41st, the MTP block, and loads nothing for it). This is the same placement as `--cpu-moe`.
- **Accounting correction.** An earlier version of `model_bytes.py` counted the MTP block (blk.40) as decoder work. That overstated routed bytes and FLOPs slightly. It is now excluded, and the predicted bounds and efficiencies were recomputed from the corrected numbers. The measured tokens/s did not change.
- **Run B value.** `-ncmoe 24` was the first value in the list tried, and it loaded without running out of memory. Run B therefore uses the lowest value in the list that works.
- **Model size.** The UD-IQ1_S quant is 19.80 GiB across two shards, not the ~47 GB given in a description of the run. The n-gram table (`per_layer_token_embd`) is 10.73 GiB of that.
- **Server warm-up.** One unmeasured request ran before the three recorded repeats (cold mmap pages). Every request used `cache_prompt=false`.
- **Server prompts.** Requests go to `/completion` with `ignore_eos`, so each repeat generates exactly 400 tokens. The chat template is not applied. `bench/prompts/code.txt` and `prose.txt` are short placeholder prompts that were not replaced before this run.
- **Long prompt.** `bench/prompts/long_16k.txt` is 16,000 tokens taken from the engine's own `docs/` at this commit (56 files).
- **Roofline probe.** `tools/roofline_bench.py` and `tools/roofline_kernels.cu` were written for this run, because the script named in the spec was not in the folder. RAM bandwidth is a streaming OpenMP sum, so it is a read-only figure.
- **Power limit.** `nvidia-smi` reports the enforced power cap as 55 W (default 55 W, allowed range 5-90 W), and `power.limit` itself as N/A. The benchmark runs drew about 40-50 W median, so the 55 W cap is the likely source of the software power-cap throttle bit. This was checked with `tools/resource_audit.py` (`results/resource_audit.json`), not with a power-capped run.

