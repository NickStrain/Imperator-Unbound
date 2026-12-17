#!/usr/bin/env python3
"""Turn raw measurements into the baseline numbers, roofline points and TSV.

Reads:
  results/roofline.json                     (tools/roofline_bench.py)
  results/model_bytes.json                  (tools/model_bytes.py)
  results/raw/llama_bench_A.json            (llama-bench, -ncmoe 41)
  results/raw/llama_bench_B_ncmoe24.json    (llama-bench, -ncmoe 24)
  results/raw/server_C.json                 (tools/run_server_bench.py)
  results/raw/smi_*.csv                     (tools/smi_logger.py)

Writes:
  results/baseline.tsv        one row per run
  results/roofline_points.json  decode/prefill points, predicted decode bounds, time split

Measurement only: no adjustment of any number.
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RAW = RES / "raw"
GIB = 2**30
UBATCH = 512  # llama-bench default ubatch, used for the prefill arithmetic intensity


def load_bench(path: Path) -> dict:
    """{n_prompt: samples_ts, n_gen: samples_ts} for the rows of a llama-bench JSON."""
    out = {}
    for r in json.loads(path.read_text()):
        key = ("pp", r["n_prompt"]) if r["n_prompt"] else ("tg", r["n_gen"])
        out[key] = {"median": statistics.median(r["samples_ts"]),
                    "min": min(r["samples_ts"]), "max": max(r["samples_ts"]),
                    "values": r["samples_ts"]}
    return out


NOTES = {
    "A_cpu_moe_ncmoe41": "-ncmoe 41 replaces --cpu-moe (not in b13361). Engine b13361. Median of 3 llama-bench repeats. GPU stats use model-resident samples only.",
    "B_ncmoe24": "First value tried in the 40..24 list; loads. Engine b13361. Median of 3. GPU stats use model-resident samples only (stray idle logger rows excluded).",
    "C_server_A": "Server config A (-ncmoe 41). code/prose 400 tokens via /completion ignore_eos, cache_prompt=false, 1 warm-up. TTFT = prompt eval + first token, 16000-token prompt. Prompts are short placeholders.",
}
MODEL_RESIDENT_MIB = 500  # a sample counts toward a run only while the model is loaded in VRAM


def smi_stats(path: Path) -> dict:
    all_rows = list(csv.DictReader(open(path)))
    rows = [r for r in all_rows if float(r["memory.used"]) > MODEL_RESIDENT_MIB]
    if not rows:
        raise SystemExit(f"no samples with the model resident in {path}")
    def col(k):
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (ValueError, KeyError):
                pass
        return vals
    util = col("utilization.gpu")
    clk = col("clocks.sm")
    busy_clk = [c for c, u in zip(clk, util) if u > 50] or clk
    reasons = sorted({r["clocks_throttle_reasons.active"].strip() for r in rows})
    # bits 0x4 SW power cap, 0x20 SW thermal slowdown, 0x8/0x40/0x80 hardware slowdowns
    capped = any(int(x, 16) & (0x4 | 0x8 | 0x20 | 0x40 | 0x80) for x in reasons)
    return {
        "samples": len(rows),
        "samples_total_in_file": len(all_rows),
        "samples_excluded_model_not_resident": len(all_rows) - len(rows),
        "peak_vram_mib": max(col("memory.used")),
        "median_gpu_clock_mhz_busy": statistics.median(busy_clk),
        "max_gpu_clock_mhz": max(clk),
        "median_power_w": statistics.median(col("power.draw")),
        "max_power_w": max(col("power.draw")),
        "max_temp_c": max(col("temperature.gpu")),
        "throttle_reasons_seen": reasons,
        "throttled": capped,
    }


def main() -> int:
    roof = json.loads((RES / "roofline.json").read_text())["hardware"]
    mb = json.loads((RES / "model_bytes.json").read_text())
    vram_bw = roof["vram_read_gbps"]["median"] * 1e9   # bytes/s
    ram_bw = roof["ram_read_gbps"]["median"] * 1e9
    pcie_bw = roof["pcie_h2d_gbps"]["median"] * 1e9
    fp16_peak = roof["fp16_tensor_tflops"]["median"] * 1e3  # GFLOP/s

    flops_tok = mb["flops_per_token"]
    # weights a prefill ubatch touches: every weight that is a matmul (lookups and MTP excluded)
    touched_bytes = mb["total_bytes"] - mb["lookup_bytes_excluded"] - mb["mtp_bytes_excluded"]

    runs = {
        "A_cpu_moe_ncmoe41": {
            "label": "A: -ncmoe 41 (all experts in RAM)",
            "bench": load_bench(RAW / "llama_bench_A.json"),
            "ncmoe": 41, "smi": RAW / "smi_A.csv",
        },
        "B_ncmoe24": {
            "label": "B: -ncmoe 24",
            "bench": load_bench(RAW / "llama_bench_B_ncmoe24.json"),
            "ncmoe": 24, "smi": RAW / "smi_B_ncmoe24.csv",
        },
    }
    server = json.loads((RAW / "server_C.json").read_text())
    smi_c = smi_stats(RAW / "smi_C.csv")

    points = {"ceilings": {
                  "fp16_tensor_gflops": fp16_peak,
                  "vram_bw_gbps": vram_bw / 1e9, "ram_bw_gbps": ram_bw / 1e9,
                  "pcie_h2d_gbps": pcie_bw / 1e9},
              "flops_per_token_gflop": flops_tok / 1e9,
              "weight_bytes_touched_per_prefill_ubatch_gib": touched_bytes / GIB,
              "runs": {}}

    tsv_rows = []
    for key, r in runs.items():
        split = mb["bytes_per_token_by_ncmoe"][str(r["ncmoe"])]
        gpu_b, cpu_b = split["gpu_bytes_per_token"], split["cpu_bytes_per_token"]
        t_gpu = gpu_b / vram_bw
        t_ram = cpu_b / ram_bw
        t_pred = t_gpu + t_ram
        tok_pred = 1.0 / t_pred
        tg = r["bench"][("tg", 128)]["median"]
        bytes_tok = gpu_b + cpu_b
        ai_dec = flops_tok / bytes_tok
        pp512 = r["bench"][("pp", 512)]["median"]
        pp4096 = r["bench"][("pp", 4096)]["median"]
        ai_pf = flops_tok * UBATCH / touched_bytes
        smi = smi_stats(r["smi"])
        points["runs"][key] = {
            "label": r["label"],
            "decode": {
                "ai_flop_per_byte": ai_dec,
                "achieved_gflops": tg * flops_tok / 1e9,
                "tg128_tok_s": tg,
                "gpu_bytes_per_token": gpu_b, "cpu_bytes_per_token": cpu_b,
                "t_gpu_ms": t_gpu * 1e3, "t_ram_ms": t_ram * 1e3, "t_pred_ms": t_pred * 1e3,
                "tok_s_pred": tok_pred,
                "efficiency_pct": 100.0 * tg / tok_pred,
                "measured_ms_per_token": 1e3 / tg,
                "share_gpu_pct": 100.0 * t_gpu / t_pred,
                "share_ram_pct": 100.0 * t_ram / t_pred,
            },
            "prefill": {
                "pp512_tok_s": pp512, "pp4096_tok_s": pp4096,
                "ai_flop_per_byte_ubatch512": ai_pf,
                "achieved_gflops_pp512": pp512 * flops_tok / 1e9,
                "achieved_gflops_pp4096": pp4096 * flops_tok / 1e9,
                "pct_of_fp16_peak_pp512": 100.0 * (pp512 * flops_tok / 1e9) / fp16_peak,
            },
            "bench_ci": {f"{k[0]}{k[1]}": {"median": v["median"], "min": v["min"], "max": v["max"]}
                         for k, v in r["bench"].items()},
            "smi": smi,
        }
        tsv_rows.append({
            "run": key, "config": r["label"],
            "pp512": f"{pp512:.2f}", "pp4096": f"{pp4096:.2f}", "tg128": f"{tg:.2f}",
            "code_tok_s": "-", "prose_tok_s": "-", "ttft_16k_s": "-",
            "peak_vram_mib": f"{smi['peak_vram_mib']:.0f}",
            "median_gpu_clock_mhz": f"{smi['median_gpu_clock_mhz_busy']:.0f}",
            "median_power_w": f"{smi['median_power_w']:.1f}",
            "throttled": "y" if smi["throttled"] else "n",
            "notes": NOTES[key],
        })

    server_summary = server["summary"]
    tsv_rows.append({
        "run": "C_server_A", "config": "A: llama-server -ncmoe 41, -c 32768 --jinja --reasoning-budget 0 --temp 0.2",
        "pp512": "-", "pp4096": "-", "tg128": "-",
        "code_tok_s": f"{server_summary['code_tok_s']['median']:.2f}",
        "prose_tok_s": f"{server_summary['prose_tok_s']['median']:.2f}",
        "ttft_16k_s": f"{server_summary['ttft_16k_s']['median']:.2f}",
        "peak_vram_mib": f"{smi_c['peak_vram_mib']:.0f}",
        "median_gpu_clock_mhz": f"{smi_c['median_gpu_clock_mhz_busy']:.0f}",
        "median_power_w": f"{smi_c['median_power_w']:.1f}",
        "throttled": "y" if smi_c["throttled"] else "n",
        "notes": NOTES["C_server_A"],
    })
    points["runs"]["C_server_A"] = {"label": tsv_rows[-1]["config"], "server": server_summary, "smi": smi_c}
    points["runs"]["C_server_A"]["decode_from_server_tok_s"] = {
        "code": server_summary["code_tok_s"], "prose": server_summary["prose_tok_s"]}

    cols = ["run", "config", "pp512", "pp4096", "tg128", "code_tok_s", "prose_tok_s", "ttft_16k_s",
            "peak_vram_mib", "median_gpu_clock_mhz", "median_power_w", "throttled", "notes"]
    tsv_path = RES / "baseline.tsv"
    with tsv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(tsv_rows)

    (RES / "roofline_points.json").write_text(json.dumps(points, indent=2) + "\n")
    print(tsv_path.read_text())
    for k in ("A_cpu_moe_ncmoe41", "B_ncmoe24"):
        d = points["runs"][k]["decode"]
        p = points["runs"][k]["prefill"]
        print(f"{k}: decode pred {d['tok_s_pred']:.1f} tok/s, measured {d['tg128_tok_s']:.1f}, "
              f"eff {d['efficiency_pct']:.1f}%, gpu/ram share {d['share_gpu_pct']:.0f}/{d['share_ram_pct']:.0f}%, "
              f"AI_dec {d['ai_flop_per_byte']:.2f}, AI_pf {p['ai_flop_per_byte_ubatch512']:.0f}")
    print(f"wrote {tsv_path} and {RES / 'roofline_points.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
