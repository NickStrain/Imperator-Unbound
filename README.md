# Imperator-Unbound

A hardware-aware LLM inference and low-bit quantization framework built to push
consumer GPUs beyond conventional limits. Massive models. Modest hardware.
Maximum throughput.

This repo, **qwen4-local-bench**, is the measurement harness for that goal. It
answers one question: on the hardware here, how fast does a local Qwen-4 model
actually run, and how close is that to the hardware's limits?

> **Status:** naive baseline measured for Qwen4-35B-A3B UD-IQ1_S on the RTX 4060
> Laptop. See [`results/BASELINE.md`](results/BASELINE.md). `run_llama_bench.sh`
> and `code_gate.py` are still placeholders; the baseline was run by hand with the
> commands recorded in `docs/log.md`.

## Goals

1. Measure the hardware's ceilings (memory bandwidth, compute) with a roofline
   test.
2. Account for model bytes and FLOPs per token, so decode speed can be compared
   with what the hardware allows.
3. Benchmark prompt processing (pp) and token generation (tg) with a fixed
   workload, through `llama-bench` and through the HTTP server.
4. Later: gate output quality with an executable code check, so speed is never
   reported without a correctness check.

## Hardware

Recorded in [`config/hardware.yaml`](config/hardware.yaml). Every result is only
valid for the machine described there. Fill it in before the baseline run.

## Layout

```
qwen4-local-bench/
├── README.md                 project goal, hardware, how to reproduce
├── AGENTS.md                 measurement-only rules for agents
├── .gitignore                models/, llama.cpp/, results/raw/, *.gguf
├── config/
│   ├── hardware.yaml         GPU, CPU, RAM, OS, driver, power mode
│   └── model.yaml            model path, quant, llama.cpp path + commit
├── bench/                    fixed workloads: never edit after the baseline
│   ├── prompts/              code.txt, prose.txt, long_16k.txt
│   └── code_gate/            executable quality check (later)
├── tools/                    scripts that produce every number
│   ├── roofline_bench.py     hardware ceilings
│   ├── model_bytes.py        GGUF bytes by group, FLOPs/token
│   ├── run_llama_bench.sh    runs A and B, saves JSON + nvidia-smi logs
│   ├── run_server_bench.py   run C: code/prose tok/s and TTFT via the API
│   ├── smi_logger.py         nvidia-smi every 1 s -> CSV
│   ├── plot_roofline.py      roofline and decode-breakdown plots
│   └── code_gate.py          quality gate runner (later)
├── results/
│   ├── roofline.json
│   ├── model_bytes.json
│   ├── baseline.tsv          one row per run
│   ├── BASELINE.md           the report
│   ├── plots/                roofline_baseline.png, decode_breakdown.png
│   └── raw/                  llama-bench JSON, server logs, smi_<run>.csv
├── docs/
│   └── log.md                dated notes: what ran, what happened
├── models/                   GGUF files (gitignored)
└── llama.cpp/                engine clone/build (gitignored)
```

## Reproducing

Requirements: an NVIDIA GPU with a working driver (`nvidia-smi`), Python 3,
CMake and a C++ toolchain for llama.cpp.

1. **Pin the environment.** Fill in `config/hardware.yaml`. Set and record the
   power mode, and keep it fixed for the whole run.
2. **Get the engine.** Clone llama.cpp into `llama.cpp/` and check out the
   commit in `config/model.yaml`. Build it with the flags recorded there.
3. **Get the model.** Put the GGUF file under `models/` and record its quant
   and sha256 in `config/model.yaml`.
4. **Measure the ceilings.** `python tools/roofline_bench.py`, then
   `python tools/model_bytes.py`.
5. **Run the benchmarks.** `tools/run_llama_bench.sh` (runs A and B), then
   `python tools/run_server_bench.py` (run C). Each run adds a row to
   `results/baseline.tsv` and writes raw output to `results/raw/`.
6. **Plot and report.** `python tools/plot_roofline.py`, then update
   `results/BASELINE.md`.
7. **Log it.** Add dated notes to `docs/log.md`.

## Rules for the benchmark

- The workloads in `bench/` are fixed. Do not edit them after the baseline.
- Every run is recorded, including failed or unflattering ones.
- Numbers in the report come from the tools and the TSV, not by hand. See
  [`AGENTS.md`](AGENTS.md).

## License

TODO
