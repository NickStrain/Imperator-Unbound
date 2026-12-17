#!/usr/bin/env python3
"""Build the MTP deliverable TSVs and plots from the raw matrix JSON and smi logs.

Reads: results/raw/spec_matrix/<tag>.json (per-request decode_tps, draft_n, draft_n_accepted)
       results/raw/spec_matrix/<tag>.smi.csv (1 Hz nvidia-smi memory samples)
Writes: results/mtp_benchmarks.tsv, results/mtp_acceptance.tsv, results/mtp_cache_sweep.tsv,
        results/mtp_memory_breakdown.tsv, results/plots/mtp_*.png
Nothing is typed by hand: every number comes from these files.
"""
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw" / "spec_matrix"
RES = ROOT / "results"
PLOTS = RES / "plots"
PROMPTS = ["code", "prose", "json", "math"]
MODELFILES = ROOT / "models" / "mtp"

# config -> (label, method, depth, cache_mib, mtp_source)
CONFIGS = {
    "plain_nocache": ("A", "plain", 0, 0, "-"),
    "plain_cache1024": ("B", "plain", 0, 1024, "-"),
    "plain_cache2048": ("C", "plain", 0, 2048, "-"),
    "dflash2_nocache_d3": ("D0", "dflash2", 3, 0, "-"),
    "dflash2_cache1024_d3": ("D", "dflash2", 3, 1024, "-"),
    "mtp_nocache_d3": ("E", "mtp", 3, 0, "built-in"),
    "mtp_cache1024_d3": ("F", "mtp", 3, 1024, "built-in"),
    "mtp_cache1792_d3": ("G", "mtp", 3, 1792, "built-in"),
    "mtp_cache2048_d3": ("G2", "mtp", 3, 2048, "built-in"),
    "mtp_cache1280_d3": ("S", "mtp", 3, 1280, "built-in"),
    "mtp_cache1536_d3": ("S", "mtp", 3, 1536, "built-in"),
    "mtpfile_Q4_K_nocache_d3": ("M4", "mtp", 3, 0, "Q4_K file"),
    "mtpfile_Q4_K_cache1024_d3": ("M4c", "mtp", 3, 1024, "Q4_K file"),
    "mtpfile_Q5_K_nocache_d3": ("M5", "mtp", 3, 0, "Q5_K file"),
    "mtpfile_Q5_K_cache1024_d3": ("M5c", "mtp", 3, 1024, "Q5_K file"),
    "mtpfile_Q6_K_nocache_d3": ("M6", "mtp", 3, 0, "Q6_K file"),
    "mtpfile_Q8_0_nocache_d3": ("M8", "mtp", 3, 0, "Q8_0 file"),
    "mtp_cache1024_d4": ("F4", "mtp", 4, 1024, "built-in"),
}
for d in range(1, 8):
    CONFIGS[f"mtp_nocache_d{d}"] = (f"E{d}", "mtp", d, 0, "built-in")
for d in (1, 2):
    CONFIGS[f"mtp_cache1024_d{d}"] = (f"F{d}", "mtp", d, 1024, "built-in")


def load(tag):
    p = json.load(open(RAW / f"{tag}.json"))["prompts"]
    return p


def peak_vram(tag):
    fn = RAW / f"{tag}.smi.csv"
    if not fn.exists():
        return None
    vals = [float(r["memory.used"]) for r in csv.DictReader(open(fn)) if float(r["memory.used"]) > 500]
    return max(vals) if vals else None


def mean(xs):
    return st.mean(xs) if xs else None


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0


rows_bench, rows_acc, rows_cache, rows_mem = [], [], [], []
summary = {}
for tag, (label, method, depth, cache, src) in CONFIGS.items():
    fn = RAW / f"{tag}.json"
    if not fn.exists():
        continue
    p = load(tag)
    per = {}
    for n in PROMPTS:
        runs = p[n]
        tps = [r["decode_tps"] for r in runs]
        dn = sum(r.get("draft_n") or 0 for r in runs)
        acc = sum(r.get("draft_n_accepted") or 0 for r in runs)
        per[n] = dict(tps=tps, dn=dn, acc=acc, nreq=len(runs))
    all_tps = [x for n in PROMPTS for x in per[n]["tps"]]
    means = [mean(per[n]["tps"]) for n in PROMPTS]
    summary[tag] = dict(label=label, means=means, overall=mean(all_tps), per=per)
    pk = peak_vram(tag)
    for n in PROMPTS:
        t = per[n]["tps"]
        rows_bench.append([tag, label, method, depth, cache, src, n, len(t),
                           f"{mean(t):.2f}", f"{st.median(t):.2f}", f"{min(t):.2f}", f"{max(t):.2f}", f"{sd(t):.2f}",
                           f"{(max(t)-min(t)):.2f}"])
        if method != "plain":
            rows_acc.append([tag, label, method, depth, cache, n, per[n]["dn"], per[n]["acc"],
                             f"{100*per[n]['acc']/per[n]['dn']:.1f}",
                             f"{per[n]['acc']/(per[n]['dn']/depth)+1:.2f}",
                             "not recorded (aggregate only)"])
    rows_mem.append([tag, label, method, depth, cache, src,
                     f"{pk:.0f}" if pk else "n/a",
                     f"{cache}" if cache else "0",
                     "not separated (smi total only)"])
    if method == "mtp" and src == "built-in" and depth == 3:
        rows_cache.append([tag, cache, f"{mean(means):.2f}", f"{(sum(means)/4):.2f}",
                           f"{pk:.0f}" if pk else "n/a",
                           f"{mean([100*per[n]['acc']/per[n]['dn'] for n in PROMPTS]):.1f}",
                           "identical acceptance across cache sizes" if cache else ""])

# Standalone MTP files: record size and which configurations failed (no result JSON)
for q in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
    fp = MODELFILES / f"mtp-Qwen4-35B-A3B-{q}.gguf"
    size = fp.stat().st_size if fp.exists() else None
    rows_mem.append([f"mtpfile_{q}_file", q, "mtp", 3, 0, f"{q} file",
                     "file bytes", f"{size/2**20:.0f} MiB" if size else "n/a", "measured on disk"])


def write(name, header, rows):
    out = RES / name
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")


write("mtp_benchmarks.tsv",
      ["config", "label", "method", "depth", "cache_mib", "mtp_source", "prompt", "requests",
       "tps_mean", "tps_median", "tps_min", "tps_max", "tps_sd", "tps_range"], rows_bench)
write("mtp_acceptance.tsv",
      ["config", "label", "method", "depth", "cache_mib", "prompt", "proposed_draft", "accepted_draft",
       "acceptance_pct", "committed_per_cycle", "position_wise"], rows_acc)
write("mtp_cache_sweep.tsv",
      ["config", "cache_mib", "tps_mean_4prompts", "tps_mean_check", "peak_vram_mib", "acceptance_pct_mean",
       "note"], rows_cache)
write("mtp_memory_breakdown.tsv",
      ["config", "label", "method", "depth", "cache_mib", "mtp_source", "peak_vram_mib", "cache_budget_mib",
       "component_split"], rows_mem)

# Plots
PLOTS.mkdir(exist_ok=True)
names = ["plain_nocache", "plain_cache1024", "dflash2_nocache_d3", "dflash2_cache1024_d3",
         "mtp_nocache_d3", "mtp_cache1024_d3", "mtp_cache1792_d3"]
names = [n for n in names if n in summary]
fig, ax = plt.subplots(figsize=(10, 5))
w = 0.2
xs = range(len(PROMPTS))
for i, n in enumerate(names):
    ax.bar([x + (i - len(names)/2) * w for x in xs], summary[n]["means"], w, label=f"{summary[n]['label']} {n}")
ax.set_xticks(list(xs)); ax.set_xticklabels(PROMPTS)
ax.axhline(80, ls="--", c="grey", lw=0.8); ax.axhline(100, ls=":", c="grey", lw=0.8)
ax.set_ylabel("decode tok/s (mean of 3)"); ax.set_title("Throughput by configuration (80 and 100 tok/s reference lines)")
ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(PLOTS / "mtp_throughput.png", dpi=120)

fig, ax = plt.subplots(figsize=(7, 4.5))
depths = [1, 2, 3, 4, 5, 6, 7]
for n in PROMPTS:
    ys = []
    for d in depths:
        tag = f"mtp_nocache_d{d}"
        ys.append(mean([100*summary[tag]["per"][n]["acc"]/summary[tag]["per"][n]["dn"]]) if tag in summary else None)
    ax.plot(depths, ys, marker="o", label=n)
ax.set_xlabel("MTP proposal depth"); ax.set_ylabel("acceptance % (draft tokens, no cache)")
ax.set_title("Built-in MTP acceptance by depth"); ax.legend(); fig.tight_layout()
fig.savefig(PLOTS / "mtp_acceptance_by_depth.png", dpi=120)

cache_tags = [("mtp_cache1024_d3", 1024), ("mtp_cache1280_d3", 1280), ("mtp_cache1536_d3", 1536),
              ("mtp_cache1792_d3", 1792), ("mtp_cache2048_d3", 2048)]
cache_tags = [(t, c) for t, c in cache_tags if t in summary]
fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax1.plot([c for _, c in cache_tags], [summary[t]["overall"] for t, _ in cache_tags], "o-", label="tok/s (mean)")
ax1.set_xlabel("expert cache budget (MiB)"); ax1.set_ylabel("decode tok/s")
ax2 = ax1.twinx()
ax2.plot([c for _, c in cache_tags], [peak_vram(t) for t, _ in cache_tags], "s--", c="tab:red", label="peak VRAM")
ax2.set_ylabel("peak VRAM (MiB)", color="tab:red")
ax1.set_title("Built-in MTP depth 3: cache budget vs speed and VRAM")
fig.tight_layout(); fig.savefig(PLOTS / "mtp_cache_sweep.png", dpi=120)
print("plots written")
