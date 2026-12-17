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


def sweep_points(ax, pts: dict) -> None:
    """Expert placement sweep (results/expert_placement.tsv) on the roofline.

    Decode: AI is the same for every placement (the bytes moved per token do not change, only
    where they are read from), so the points stack vertically at one AI. Each point's height is
    achieved GFLOP/s = tg128 x FLOPs/token. The marker shows the predicted bound for that
    placement (GPU term + RAM term, from results/model_bytes.json).
    Prefill: pp512 and pp4096 at the same AI as the baseline prefill point.
    """
    import csv
    tsv = ROOT / "results" / "expert_placement.tsv"
    mb = json.loads((ROOT / "results" / "model_bytes.json").read_text())
    c = pts["ceilings"]
    flops_tok = pts["flops_per_token_gflop"]          # GFLOP per token
    ai_dec = pts["runs"]["A_cpu_moe_ncmoe41"]["decode"]["ai_flop_per_byte"]
    ai_pf = pts["runs"]["A_cpu_moe_ncmoe41"]["prefill"]["ai_flop_per_byte_ubatch512"]
    rows = list(csv.DictReader(open(tsv), delimiter="\t"))
    cmap = plt.get_cmap("viridis")
    ns = [int(r["ncmoe"]) for r in rows]
    lo, hi = min(ns), max(ns)
    for r in rows:
        n = int(r["ncmoe"])
        col = cmap((n - lo) / max(hi - lo, 1))
        tg = float(r["tg128"]); tg_lo = float(r["tg128_min"]); tg_hi = float(r["tg128_max"])
        y = tg * flops_tok
        ax.errorbar([ai_dec], [y], yerr=[[y - tg_lo * flops_tok], [tg_hi * flops_tok - y]],
                    fmt="o", color=col, ms=6, mec="k", capsize=3, zorder=6)
        s = mb["bytes_per_token_by_ncmoe"][str(n)]
        t_pred = s["gpu_bytes_per_token"] / c["vram_bw_gbps"] / 1e9 + s["cpu_bytes_per_token"] / c["ram_bw_gbps"] / 1e9
        ax.scatter([ai_dec], [(1.0 / t_pred) * flops_tok], marker="_", s=200, color=col, lw=2, zorder=5)
        if tg == max(float(q["tg128"]) for q in rows):
            ax.annotate(f"best: -ncmoe {n}, {tg:.1f} tok/s", (ai_dec, y), textcoords="offset points",
                        xytext=(14, 10), fontsize=8, color=col, ha="left",
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        pp = float(r["pp512"]) * flops_tok
        ax.scatter([ai_pf], [pp], marker="^", s=40, color=col, edgecolor="k", lw=0.5, zorder=5)
    ax.plot([], [], "o", color="gray", mec="k", label="sweep decode (tg128, min-max)")
    ax.plot([], [], "_", color="gray", ms=12, mew=2, label="predicted decode bound per placement")
    ax.plot([], [], "^", color="gray", mec="k", label="sweep prefill pp512")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("-ncmoe (layers' experts in RAM)")
    cb.ax.invert_yaxis()


# Measured decode configurations (results/raw/spec_matrix/*.json) for the decode-configuration chart.
# They are NOT placed on the roofline: their bytes per token were not measured, so no arithmetic intensity is claimed.
import glob
import re


def pretty(tag: str) -> str:
    m = re.fullmatch(r"plain_nocache", tag)
    if m:
        return "plain, no cache"
    if tag == "plain_cache1024":
        return "plain, 1024 MiB cache"
    if tag == "plain_cache":
        return "plain, 2048 MiB cache"
    m = re.fullmatch(r"dflash2_(nocache|cache1024)_d(\d)", tag)
    if m:
        return f"DFlash2 d{m[2]}, " + ("no cache" if m[1] == "nocache" else "1024 MiB cache")
    m = re.fullmatch(r"mtp_(nocache|cache\d+)_d(\d)", tag)
    if m:
        return f"MTP d{m[2]}, " + ("no cache" if m[1] == "nocache" else f"{m[1][5:]} MiB cache")
    m = re.fullmatch(r"mtpfile_(Q\d_K|Q8_0)_(nocache|cache1024)_d(\d)", tag)
    if m:
        return f"MTP file {m[1]} d{m[3]}, " + ("no cache" if m[2] == "nocache" else "1024 MiB cache")
    return tag


def family(tag: str) -> str:
    if tag.startswith("plain"):
        return "plain"
    if tag.startswith("dflash2"):
        return "dflash2"
    if tag.startswith("mtpfile"):
        return "mtp_file"
    return "mtp"


FAMILY_COLOUR = {"plain": "#000000", "dflash2": "#ff7f0e", "mtp": "#1f77b4", "mtp_file": "#9467bd"}
FAMILY_NAME = {"plain": "plain decode", "dflash2": "DFlash2", "mtp": "built-in MTP", "mtp_file": "standalone MTP file"}


def decode_configs(pts: dict) -> None:
    """All measured decode configurations as a sorted range chart (tok/s)."""
    rows = []
    for fn in glob.glob(str(ROOT / "results" / "raw" / "spec_matrix" / "*.json")):
        tag = Path(fn).stem
        d = json.loads(Path(fn).read_text())["prompts"]
        tps = [r["decode_tps"] for n in d for r in d[n]]
        rows.append((sum(tps) / len(tps), min(tps), max(tps), tag))
    rows.sort()  # ascending; plotted bottom to top so the best is at the top
    fig, ax = plt.subplots(figsize=(9.5, 0.27 * len(rows) + 1.8))
    for i, (mean, lo, hi, tag) in enumerate(rows):
        fam = family(tag)
        col = FAMILY_COLOUR[fam]
        ax.plot([lo, hi], [i, i], color=col, lw=1.5, alpha=0.6, zorder=2)
        ax.plot([mean], [i], "o", color=col, ms=6, zorder=3)
        ax.text(max(hi, mean) + 0.8, i, f"{mean:.1f}", va="center", fontsize=7.5, color=col)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([pretty(t) for _, _, _, t in rows], fontsize=7.5)
    for x, lab in [(80, "80 tok/s target"), (100, "100"), (120, "120 stretch")]:
        ax.axvline(x, color="grey", ls="--" if x == 80 else ":", lw=1)
        ax.text(x, len(rows) - 0.3, lab, fontsize=7.5, color="grey", ha="center")
    ax.axvline(62.53, color="#ff7f0e", lw=1, alpha=0.5)
    ax.text(63.5, -1.2, "current best: DFlash2 d3 + 1 GiB (62.5)", fontsize=7.5, color="#ff7f0e", ha="left")
    ax.set_xlim(20, 124)
    ax.set_ylim(-1.8, len(rows) + 0.6)
    ax.set_xlabel("decode tok/s (dot = mean of 12 requests; line = min to max)")
    ax.set_title("Qwen4-35B-A3B UD-IQ1_S, RTX 4060 Laptop: all measured decode configurations", fontsize=10)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color=FAMILY_COLOUR[f], lw=1.5, label=FAMILY_NAME[f])
               for f in ["plain", "dflash2", "mtp", "mtp_file"]]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    ax.grid(True, axis="x", alpha=0.25)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.94, bottom=0.07)
    fig.savefig(PLOTS / "decode_configs.png", dpi=150)
    plt.close(fig)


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

    sweep_points(ax, pts)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.5, 1e4); ax.set_ylim(10, 6e4)
    ax.set_xlabel("arithmetic intensity (FLOP / byte moved)")
    ax.set_ylabel("performance (GFLOP/s)")
    ax.set_title("Qwen4-35B-A3B UD-IQ1_S, RTX 4060 Laptop: roofline\n"
                 "ceilings from probe run (SM up to 2610 MHz); placement sweep held at 1545 MHz", fontsize=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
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
    decode_configs(pts)
    print(f"wrote {PLOTS / 'roofline_baseline.png'}, {PLOTS / 'decode_breakdown.png'} and {PLOTS / 'decode_configs.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
