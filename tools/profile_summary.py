#!/usr/bin/env python3
"""Summarise an Nsight Systems trace (sqlite export) for one llama-bench decode run.

Reads the sqlite file written by `nsys profile` (same name as the .nsys-rep, .sqlite extension).
Writes:
  results/profiling.tsv                         key per-token numbers, one metric per row
  results/plots/profile_latency_breakdown.png   per-token time: GPU busy, GPU idle, PCIe copies
  results/plots/profile_gpu_timeline.png        GPU busy fraction over the decode window
  results/plots/profile_cpu_leaf_share.png      where CPU samples land (library level)

Usage:
    .venv/bin/python tools/profile_summary.py results/raw/ncmoe24_cpu_v2025.sqlite --tokens 128 --label config_B_cpu_sampling
"""
import argparse
import csv
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PLOTS = RES / "plots"


def decode_window(c):
    g0, g1, n = c.execute(
        "select min(start), max(end), count(*) from CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchone()
    return g0, g1, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sqlite")
    ap.add_argument("--tokens", type=int, required=True, help="generated tokens in the decode window (tg N)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--tsv", default=str(RES / "profiling.tsv"))
    args = ap.parse_args()

    c = sqlite3.connect(args.sqlite)
    g0, g1, n_graphs = decode_window(c)
    wall_s = (g1 - g0) / 1e9
    busy_s = c.execute("select sum(end-start) from CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchone()[0] / 1e9
    idle_s = wall_s - busy_s

    def h2d(lo, hi):
        return c.execute("select count(*), coalesce(sum(bytes),0), coalesce(sum(end-start),0) from CUPTI_ACTIVITY_KIND_MEMCPY "
                         "where copyKind=1 and start>=? and start<?", (lo, hi)).fetchone()

    def d2h(lo, hi):
        return c.execute("select count(*), coalesce(sum(bytes),0), coalesce(sum(end-start),0) from CUPTI_ACTIVITY_KIND_MEMCPY "
                         "where copyKind=2 and start>=? and start<?", (lo, hi)).fetchone()

    h2d_load = h2d(-1e30, g0)
    h2d_dec = h2d(g0, g1)
    d2h_dec = d2h(g0, g1)

    tot = c.execute("select count(*) from SAMPLING_CALLCHAINS where stackDepth=0").fetchone()[0]
    mods = dict(c.execute("select f.module, count(*) from SAMPLING_CALLCHAINS f where f.stackDepth=0 group by f.module").fetchall())
    mod_names = {k: c.execute("select value from StringIds where id=?", (k,)).fetchone()[0] for k in mods}
    by_lib = {}
    for k, v in mods.items():
        name = str(mod_names[k]).split("/")[-1]
        by_lib[name] = by_lib.get(name, 0) + v
    sym_rows = c.execute("""select s.value, count(*) from SAMPLING_CALLCHAINS f
                            left join StringIds s on s.id=f.symbol where f.stackDepth=0
                            group by f.symbol order by 2 desc limit 200""").fetchall()
    expert_fn = sum(n for v, n in sym_rows if v and str(v).startswith("ggml_vec_dot_"))
    omp_frac = 100.0 * by_lib.get("libgomp.so.1.0.0", 0) / tot
    ggml_frac = 100.0 * by_lib.get("libggml-cpu.so.1.2.0", 0) / tot
    expert_frac = 100.0 * expert_fn / tot

    tok = args.tokens
    row = {
        "label": args.label,
        "decode_wall_ms_per_token": 1e3 * wall_s / tok,
        "gpu_busy_ms_per_token_graphs": 1e3 * busy_s / tok,
        "gpu_idle_ms_per_token": 1e3 * idle_s / tok,
        "gpu_idle_pct": 100.0 * idle_s / wall_s,
        "graph_launches_per_token": n_graphs / tok,
        "h2d_load_MB": h2d_load[1] / 1e6,
        "h2d_decode_MB_per_token": h2d_dec[1] / 1e6 / tok,
        "d2h_decode_MB_per_token": d2h_dec[1] / 1e6 / tok,
        "pcie_copy_ms_per_token": 1e3 * (h2d_dec[2] + d2h_dec[2]) / 1e9 / tok,
        "cpu_samples_leaf": tot,
        "cpu_pct_libgomp_barrier_spin": omp_frac,
        "cpu_pct_libggml_cpu": ggml_frac,
        "cpu_pct_expert_dot_products": expert_frac,
    }
    tsv = Path(args.tsv)
    write_header = not tsv.exists()
    with tsv.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()), delimiter="\t")
        if write_header:
            w.writeheader()
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})

    PLOTS.mkdir(parents=True, exist_ok=True)

    # 1. per-token breakdown (measured, traced run)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    busy = row["gpu_busy_ms_per_token_graphs"]
    idle = row["gpu_idle_ms_per_token"]
    pcie = row["pcie_copy_ms_per_token"]
    ax.bar([0], [busy], color="#1f77b4", label="GPU busy (graph kernels)")
    ax.bar([0], [idle], bottom=[busy], color="#d9d9d9", label="GPU idle (waiting)")
    ax.set_xticks([0]); ax.set_xticklabels([args.label])
    ax.set_ylabel("ms per generated token")
    ax.set_title("Per-token time in the traced decode run (profiling overhead included)")
    ax.text(0, busy / 2, f"{busy:.1f} ms", ha="center", color="white")
    ax.text(0, busy + idle / 2, f"{idle:.1f} ms", ha="center")
    ax.text(0.32, 0, f"PCIe copies: {pcie:.2f} ms/token", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(PLOTS / "profile_latency_breakdown.png", dpi=150); plt.close(fig)

    # 2. GPU busy fraction over the decode window (100 ms bins)
    bins = {}
    for s, e in c.execute("select start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
        b = int((s - g0) / 1e8)
        bins[b] = bins.get(b, 0) + (e - s) / 1e8
    xs = sorted(bins)
    ys = [100.0 * bins[b] for b in xs]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar([b / 10 for b in xs], ys, width=0.09, color="#1f77b4")
    ax.set_ylim(0, 100)
    ax.set_xlabel("time into decode window (s)")
    ax.set_ylabel("GPU busy (%) per 100 ms")
    ax.set_title(f"GPU busy over decode ({row['gpu_idle_pct']:.0f}% idle overall)")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(PLOTS / "profile_gpu_timeline.png", dpi=150); plt.close(fig)

    # 3. CPU leaf-sample share by library
    items = sorted(by_lib.items(), key=lambda kv: -kv[1])[:8]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([k for k, _ in items][::-1], [100.0 * v / tot for _, v in items][::-1], color="#2ca02c")
    ax.set_xlabel("% of CPU leaf samples")
    ax.set_title("Where CPU threads spend time (leaf frame, by library)")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(PLOTS / "profile_cpu_leaf_share.png", dpi=150); plt.close(fig)

    print(f"wrote {tsv} (row '{args.label}'), and 3 plots in {PLOTS}")
    for k, v in row.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
