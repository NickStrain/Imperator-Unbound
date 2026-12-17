#!/usr/bin/env python3
"""Plot the roofline baseline from results/roofline_points.json.

Writes:
  results/plots/roofline_baseline.png   log-log roofline: ceilings, decode + prefill points,
                                        predicted decode bound marker
  results/plots/decode_breakdown.png    stacked bar per run: predicted GPU-term and RAM-term
                                        time per token, next to the measured time per token

Usage:
    .venv/bin/python tools/plot_roofline.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PTS = ROOT / "results" / "roofline_points.json"
PLOTS = ROOT / "results" / "plots"


def roofline(pts: dict) -> None:
    c = pts["ceilings"]
    runs = {k: v for k, v in pts["runs"].items() if "decode" in v}
    fig, ax = plt.subplots(figsize=(9, 6.2))

    x = np.logspace(-1, 4, 400)  # arithmetic intensity, FLOP/byte
    peak = c["fp16_tensor_gflops"]
    ax.plot(x, np.minimum(peak, x * c["vram_bw_gbps"]), color="#1f77b4", lw=2,
            label=f"VRAM bandwidth {c['vram_bw_gbps']:.0f} GB/s")
    ax.plot(x, x * c["ram_bw_gbps"], color="#2ca02c", lw=2, ls="--",
            label=f"RAM bandwidth {c['ram_bw_gbps']:.0f} GB/s")
    ax.plot(x, x * c["pcie_h2d_gbps"], color="#9467bd", lw=2, ls=":",
            label=f"PCIe H2D {c['pcie_h2d_gbps']:.1f} GB/s")
    ax.axhline(peak, color="#d62728", lw=2, label=f"FP16 tensor peak {peak/1e3:.1f} TFLOP/s")

    markers = {"A_cpu_moe_ncmoe41": ("o", "#1f77b4"), "B_ncmoe24": ("s", "#ff7f0e")}
    for key, r in runs.items():
        mk, col = markers.get(key, ("^", "k"))
        d, p = r["decode"], r["prefill"]
        ax.scatter([d["ai_flop_per_byte"]], [d["achieved_gflops"]], marker=mk, s=110, color=col,
                   edgecolor="k", zorder=5)
        ax.annotate(f"{r['label'].split(':')[0]} decode  {d['tg128_tok_s']:.1f} tok/s",
                    (d["ai_flop_per_byte"], d["achieved_gflops"]), textcoords="offset points",
                    xytext=(10, -14), fontsize=9)
        ax.scatter([p["ai_flop_per_byte_ubatch512"]], [p["achieved_gflops_pp512"]], marker=mk, s=110,
                   facecolor="white", edgecolor=col, lw=2, zorder=5)
        ax.annotate(f"{r['label'].split(':')[0]} prefill pp512 {p['pp512_tok_s']:.0f} tok/s",
                    (p["ai_flop_per_byte_ubatch512"], p["achieved_gflops_pp512"]),
                    textcoords="offset points", xytext=(-10, 10), fontsize=9, ha="right")
        # predicted decode bound: same AI, height = predicted tok/s x FLOPs/token
        pred_gflops = d["tok_s_pred"] * pts["flops_per_token_gflop"]
        ax.scatter([d["ai_flop_per_byte"]], [pred_gflops], marker="_", s=700, color=col, lw=2.5, zorder=4)
        ax.annotate(f"predicted bound {d['tok_s_pred']:.1f} tok/s", (d["ai_flop_per_byte"], pred_gflops),
                    textcoords="offset points", xytext=(12, 4), fontsize=8, color=col)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.5, 1e4); ax.set_ylim(10, 6e4)
    ax.set_xlabel("arithmetic intensity (FLOP / byte moved)")
    ax.set_ylabel("performance (GFLOP/s)")
    ax.set_title("Qwen4-35B-A3B UD-IQ1_S on RTX 4060 Laptop: naive baseline roofline")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS / "roofline_baseline.png", dpi=150)
    plt.close(fig)


def breakdown(pts: dict) -> None:
    runs = {k: v for k, v in pts["runs"].items() if "decode" in v}
    labels = [v["label"].split(":")[0] + ":" + v["label"].split(":")[1].strip() for v in runs.values()]
    gpu = np.array([v["decode"]["t_gpu_ms"] for v in runs.values()])
    ram = np.array([v["decode"]["t_ram_ms"] for v in runs.values()])
    meas = np.array([v["decode"]["measured_ms_per_token"] for v in runs.values()])
    x = np.arange(len(runs))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.bar(x - w / 2, gpu, w, color="#1f77b4", label="predicted: GPU bytes / VRAM BW")
    ax.bar(x - w / 2, ram, w, bottom=gpu, color="#2ca02c", label="predicted: CPU bytes / RAM BW")
    ax.bar(x + w / 2, meas, w, color="white", edgecolor="k", hatch="//", label="measured: 1 / tg128")
    for i in range(len(runs)):
        ax.text(x[i] - w / 2, gpu[i] + ram[i] + 0.3, f"{gpu[i]+ram[i]:.1f} ms", ha="center", fontsize=9)
        ax.text(x[i] + w / 2, meas[i] + 0.3, f"{meas[i]:.1f} ms", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("time per decoded token (ms)")
    ax.set_title("Decode time per token: predicted terms vs measured")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "decode_breakdown.png", dpi=150)
    plt.close(fig)


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    pts = json.loads(PTS.read_text())
    roofline(pts)
    breakdown(pts)
    print(f"wrote {PLOTS / 'roofline_baseline.png'} and {PLOTS / 'decode_breakdown.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
