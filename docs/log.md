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
