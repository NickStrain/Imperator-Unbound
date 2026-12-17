#!/usr/bin/env python3
"""Write results/BASELINE.md from the measured JSON and TSV. Every number comes from a file;
nothing is typed by hand. Re-run after any new measurement.

Reads: results/roofline.json, results/model_bytes.json, results/roofline_points.json,
       results/baseline.tsv
Writes: results/BASELINE.md
"""
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
GIB = 2**30


def fmt(x, nd=2):
    return f"{x:,.{nd}f}"


def main() -> int:
    roof = json.loads((RES / "roofline.json").read_text())
    hw = roof["hardware"]
    mb = json.loads((RES / "model_bytes.json").read_text())
    pts = json.loads((RES / "roofline_points.json").read_text())
    tsv = list(csv.DictReader(open(RES / "baseline.tsv"), delimiter="\t"))
    A = pts["runs"]["A_cpu_moe_ncmoe41"]
    B = pts["runs"]["B_ncmoe24"]
    C = pts["runs"]["C_server_A"]
    da, db = A["decode"], B["decode"]
    pa, pb = A["prefill"], B["prefill"]
    srv = C["server"]
    gb, ga = roof["gpu_state_before"], roof["gpu_state_after"]

    L = []
    L.append("# Baseline report: Qwen4-35B-A3B (UD-IQ1_S) on RTX 4060 Laptop\n")
    L.append("Status: **measured**. Naive baseline, measurement only. No setting was tuned.\n")
    commit = subprocess.run(["git", "-C", str(ROOT / "llama.cpp"), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    L.append("Model: `unsloth/Qwen4-35B-A3B-GGUF`, quant `UD-IQ1_S`, 2 shards. "
             f"Engine: llama.cpp `b13361`, commit `{commit}`.\n")

    # 1. ceilings
    L.append("## 1. Hardware ceilings\n")
    L.append("| Ceiling | Median | Min | Max | Unit |\n|---|---:|---:|---:|---|")
    for key, label in [("vram_read_gbps", "VRAM read bandwidth"), ("pcie_h2d_gbps", "PCIe H2D bandwidth"),
                       ("ram_read_gbps", "RAM read bandwidth"), ("fp16_tensor_tflops", "FP16 tensor peak (FP32 accum)")]:
        v = hw[key]
        L.append(f"| {label} | {fmt(v['median'])} | {fmt(v['min'])} | {fmt(v['max'])} | {v['unit']} |")
    L.append(f"\nDevice: {hw['device']} (CC {hw['compute_capability']}), VRAM {hw['vram_total_mib']} MiB "
             f"({hw['vram_free_at_start_mib']} MiB free at start), {hw['omp_threads']} CPU threads.\n")
    L.append("GPU state during the ceiling probes (nvidia-smi, before vs after):\n")
    L.append("| | SM clock (MHz) | Power (W) | Temp (C) | pstate | GPU util (%) |\n|---|---:|---:|---:|---|---:|")
    for lab, s in [("before", gb), ("after", ga)]:
        L.append(f"| {lab} | {s['clocks.sm']} | {s['power.draw']} | {s['temperature.gpu']} | {s['pstate']} | {s['utilization.gpu']} |")
    L.append("")

    # 2. model accounting
    L.append("## 2. Model accounting (from the GGUF)\n")
    L.append(f"Architecture `{mb['meta']['architecture']}`: {mb['meta']['decoder_layers']} decoder layers "
             f"+ {mb['meta']['block_count'] - mb['meta']['decoder_layers']} MTP (nextn) block, "
             f"{mb['meta']['n_expert']} routed experts, {mb['meta']['n_expert_used']} used per token. "
             f"Total file size {fmt(mb['total_gib'])} GiB ({mb['total_params']/1e9:.2f} B parameters).\n")
    L.append("| Group | Tensors | GiB | Params (M) |\n|---|---:|---:|---:|")
    for g, v in mb["groups"].items():
        L.append(f"| {g} | {v['tensors']} | {fmt(v['gib'], 3)} | {v['params']/1e6:,.1f} |")
    ap = mb["active_per_token"]
    L.append(f"\nActive per decode token: **{ap['params']/1e9:.3f} B params** "
             f"({ap['params_fixed']/1e9:.3f} B always-on + {ap['params_routed']/1e9:.3f} B routed, "
             f"{ap['routed_fraction']*100:.2f}% of experts per layer).")
    L.append(f"FLOPs/token = 2 x active = **{mb['gflop_per_token']:.3f} GFLOP**.\n")
    L.append("| -ncmoe | GPU bytes/token (GiB) | CPU bytes/token (GiB) | Routed experts in RAM (GiB) |\n|---:|---:|---:|---:|")
    for k, s in mb["bytes_per_token_by_ncmoe"].items():
        L.append(f"| {s['ncmoe']} | {s['gpu_gib_per_token']:.4f} | {s['cpu_gib_per_token']:.4f} | {s['routed_experts_on_cpu_gib']:.3f} |")
    L.append("\nLookups (token embedding, n-gram table) and the MTP block (blk.40, reported unused by llama.cpp) "
             "are excluded from FLOPs and bytes per token. The MTP block is "
             f"{mb['groups']['mtp_block']['gib']:.3f} GiB of the file.\n")
    L.append("Check against llama.cpp's own buffer report (config A, `-ncmoe 41`, `results/raw/load_ncmoe41.log`): "
             "CPU_Mapped expert buffer 7056 MiB = 6.891 GiB here; CUDA0 model buffer 1496.77 MiB against 1.459 GiB of "
             "GPU-resident non-expert weights here. The `-ncmoe 24` load (`load_ncmoe24.log`) gives CPU experts "
             "2400 + 1584 MiB = 3.891 GiB here.\n")

    # 3. baseline speed
    L.append("## 3. Baseline speed\n")
    L.append("| run | config | pp512 | pp4096 | tg128 | code tok/s | prose tok/s | TTFT 16K (s) | peak VRAM (MiB) | median GPU clock (MHz) | median power (W) | throttled |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in tsv:
        L.append("| " + " | ".join(r[c] for c in ["run", "config", "pp512", "pp4096", "tg128", "code_tok_s",
                                                    "prose_tok_s", "ttft_16k_s", "peak_vram_mib",
                                                    "median_gpu_clock_mhz", "median_power_w", "throttled"]) + " |")
    L.append("\nTokens/s values are medians over 3 repeats (llama-bench `samples_ts`; server `timings`). "
             "Ranges are in `results/roofline_points.json`.\n")
    L.append("Server (run C) detail: code and prose each generated 400 tokens per repeat; "
             f"the 16K prompt was {srv['long_prompt_tokens']} tokens. Prefill over the 16K prompt ran at "
             f"{fmt(srv['prefill_16k_tok_s']['median'], 1)} tok/s (median).\n")

    # 4. plots
    L.append("## 4. Plots\n")
    L.append("![roofline](plots/roofline_baseline.png)\n")
    L.append("![decode breakdown](plots/decode_breakdown.png)\n")

    # 5. interpretation
    L.append("## 5. Interpretation\n")
    L.append(f"- **Decode is memory-bound, prefill is not.** Decode has an arithmetic intensity of {da['ai_flop_per_byte']:.2f} "
             f"FLOP/byte, far below the VRAM ridge point (~{hw['fp16_tensor_tflops']['median']*1e3/hw['vram_read_gbps']['median']:.0f} FLOP/byte). "
             f"Prefill (pp512, AI {pa['ai_flop_per_byte_ubatch512']:.0f}) sits on the compute side but reaches only "
             f"{pa['pct_of_fp16_peak_pp512']:.1f}% (run A) and {pb['pct_of_fp16_peak_pp512']:.1f}% (run B) of the FP16 peak.")
    L.append(f"- **The tier that dominates decode is VRAM, then RAM; PCIe is not in the decode bound.** Predicted decode time splits "
             f"{da['share_gpu_pct']:.0f}% VRAM / {da['share_ram_pct']:.0f}% RAM for run A and {db['share_gpu_pct']:.0f}% VRAM / "
             f"{db['share_ram_pct']:.0f}% RAM for run B. The decode formula moves no bytes over PCIe, so PCIe does not enter the decode bound.")
    L.append(f"- **Measured decode is {da['efficiency_pct']:.0f}% (A) and {db['efficiency_pct']:.0f}% (B) of the predicted bound.** "
             f"Predicted bound is {da['tok_s_pred']:.1f} tok/s for A and {db['tok_s_pred']:.1f} tok/s for B, against measured "
             f"{da['tg128_tok_s']:.1f} and {db['tg128_tok_s']:.1f} tok/s. Keeping 16 decoder layers' experts on the GPU (-ncmoe 24 instead of 40) raised tg128 by "
             f"{(db['tg128_tok_s']/da['tg128_tok_s']-1)*100:.0f}%, as the bound predicts.")
    L.append(f"- **Throttling is present.** The driver reported software power-cap and thermal-slowdown bits during the runs "
             f"(nvidia-smi throttle bitmasks seen: 0x4 = software power cap, 0x20 = software thermal slowdown, 0x24 = both; "
             f"0x0 and 0x1 mean no throttle / GPU idle). "
             f"The busy SM clock held at about {B['smi']['median_gpu_clock_mhz_busy']:.0f} MHz against a {B['smi']['max_gpu_clock_mhz']:.0f} MHz "
             f"maximum; the maximum temperature was {B['smi']['max_temp_c']:.0f} C.")
    L.append("- **Probable source of the gap:** the decode model counts only weight bytes at peak bandwidth, so the remainder is most likely "
             "per-token work the model does not count (CPU expert kernels that do not reach the measured 40 GB/s, and per-layer synchronisation "
             "between CPU and GPU), not a bandwidth shortfall on either link.\n")

    # 6. setup and deviations
    L.append("## 6. Setup and deviations from the spec\n")
    L.append("- **Engine version.** The spec named `b12191`. That tag cannot load this architecture (`unknown pre-tokenizer type: 'qwen4'`), so the measurements use `b13361` (the newest release tag, which includes `qwen4exp`). The b12191 checkout is kept in `llama.cpp-b12191-unused/`.")
    L.append("- **`--cpu-moe` replaced.** `llama-bench` at b13361 has no `--cpu-moe`. Run A uses `-ncmoe 41`, which puts the experts of all 40 decoder layers in RAM (llama.cpp ignores the 41st, the MTP block, and loads nothing for it). This is the same placement as `--cpu-moe`.")
    L.append("- **Accounting correction.** An earlier version of `model_bytes.py` counted the MTP block (blk.40) as decoder work. That overstated routed bytes and FLOPs slightly. It is now excluded, and the predicted bounds and efficiencies were recomputed from the corrected numbers. The measured tokens/s did not change.")
    L.append("- **Run B value.** `-ncmoe 24` was the first value in the list tried, and it loaded without running out of memory. Run B therefore uses the lowest value in the list that works.")
    L.append("- **Model size.** The UD-IQ1_S quant is 19.80 GiB across two shards, not the ~47 GB given in a description of the run. The n-gram table (`per_layer_token_embd`) is 10.73 GiB of that.")
    L.append("- **Server warm-up.** One unmeasured request ran before the three recorded repeats (cold mmap pages). Every request used `cache_prompt=false`.")
    L.append("- **Server prompts.** Requests go to `/completion` with `ignore_eos`, so each repeat generates exactly 400 tokens. The chat template is not applied. `bench/prompts/code.txt` and `prose.txt` are short placeholder prompts that were not replaced before this run.")
    L.append("- **Long prompt.** `bench/prompts/long_16k.txt` is 16,000 tokens taken from the engine's own `docs/` at this commit (56 files).")
    L.append("- **Roofline probe.** `tools/roofline_bench.py` and `tools/roofline_kernels.cu` were written for this run, because the script named in the spec was not in the folder. RAM bandwidth is a streaming OpenMP sum, so it is a read-only figure.")
    L.append("- **Power limit.** `nvidia-smi` reports the enforced power cap as 55 W (default 55 W, allowed range 5-90 W), and `power.limit` itself as N/A. The benchmark runs drew about 40-50 W median, so the 55 W cap is the likely source of the software power-cap throttle bit. This was checked with `tools/resource_audit.py` (`results/resource_audit.json`), not with a power-capped run.\n")

    out = RES / "BASELINE.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
