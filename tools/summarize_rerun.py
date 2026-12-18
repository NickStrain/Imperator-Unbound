#!/usr/bin/env python3
"""Summarize the interleaved depth-ladder rerun (RUN_SUFFIX=__rerun) with the SM clock state of each run.
Writes results/mtp_rerun_ladder.tsv. Reads results/raw/spec_matrix/<tag>__rerun.json and .smi.csv.
"""
import csv, glob, json, os, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw" / "spec_matrix"
SUF = "__rerun"
rows = []
for fn in sorted(glob.glob(str(RAW / f"*{SUF}.json"))):
    tag = os.path.basename(fn)[: -len(SUF + ".json")]
    d = json.load(open(fn))["prompts"]
    depth = int(tag.split("_d")[-1]) if "_d" in tag else 0
    tps = [r["decode_tps"] for n in d for r in d[n]]
    per = {}
    for n in d:
        per[n] = st.mean(r["decode_tps"] for r in d[n])
    acc = sum(r.get("draft_n_accepted") or 0 for n in d for r in d[n])
    dn = sum(r.get("draft_n") or 0 for n in d for r in d[n])
    smi = [r for r in csv.DictReader(open(RAW / f"{tag}{SUF}.smi.csv")) if float(r["memory.used"]) > 500]
    clk = [float(r["clocks.sm"]) for r in smi if r["clocks.sm"].strip() not in ("", "[N/A]")]
    pw = [float(r["power.draw"]) for r in smi if r["power.draw"].strip() not in ("", "[N/A]")]
    rows.append([tag, depth, f"{st.mean(tps):.2f}", f"{st.stdev(tps):.2f}", f"{min(tps):.2f}", f"{max(tps):.2f}",
                 f"{per['code']:.2f}", f"{per['prose']:.2f}", f"{per['json']:.2f}", f"{per['math']:.2f}",
                 f"{100*acc/dn:.1f}" if dn else "n/a", f"{st.median(clk):.0f}", f"{min(clk):.0f}",
                 f"{st.median(pw):.1f}"])
rows.sort(key=lambda r: (r[0].startswith("mtp_cache"), r[1], r[0]))
hdr = ["config", "depth", "tps_mean", "tps_sd", "tps_min", "tps_max", "code", "prose", "json", "math",
       "acceptance_pct", "sm_clock_median_mhz", "sm_clock_min_mhz", "power_median_w"]
out = ROOT / "results" / "mtp_rerun_ladder.tsv"
with open(out, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow(hdr); w.writerows(rows)
print("wrote", out, len(rows), "rows")
for r in rows:
    print(f"{r[0]:24s} mean {r[2]:>6s} sd {r[3]:>5s} clk {r[11]:>5s} (min {r[12]:>5s}) pow {r[13]:>5s}  code {r[6]:>6s} prose {r[7]:>6s} json {r[8]:>6s} math {r[9]:>6s}  acc {r[10]}")
