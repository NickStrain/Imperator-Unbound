#!/usr/bin/env python3
"""Record every speculative / expert-cache run in one table: results/spec_runs_all.tsv.

One row per raw result file in results/raw/spec_matrix/*.json (the 2026-12-16/17 matrix and the
__rerun ladder). Columns come from the JSON (throughput, draft counts) and the 1 Hz smi log (SM clock,
power, peak VRAM). Nothing is typed by hand. Run: .venv/bin/python tools/make_spec_record.py
"""
import csv, glob, json, os, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw" / "spec_matrix"
OUT = ROOT / "results" / "spec_runs_all.tsv"

def parse(tag):
    base = tag
    rerun = tag.endswith("__rerun")
    if rerun:
        base = tag[: -len("__rerun")]
    method = "plain" if base.startswith("plain") else "dflash2" if base.startswith("dflash2") else "mtp_file" if base.startswith("mtpfile") else "mtp"
    depth = 0
    if "_d" in base:
        depth = int(base.rsplit("_d", 1)[1])
    cache = 0
    if "cache" in base:
        seg = base.split("cache", 1)[1].split("_")[0]
        cache = int(seg) if seg.isdigit() else 0
    if base == "plain_cache":
        cache = 2048
    return method, depth, cache, rerun

rows = []
for fn in sorted(glob.glob(str(RAW / "*.json"))):
    tag = Path(fn).stem
    d = json.loads(Path(fn).read_text())["prompts"]
    method, depth, cache, rerun = parse(tag)
    tps = [r["decode_tps"] for n in d for r in d[n]]
    dn = sum((r.get("draft_n") or 0) for n in d for r in d[n])
    acc = sum((r.get("draft_n_accepted") or 0) for n in d for r in d[n])
    per = {n: st.mean(r["decode_tps"] for r in d[n]) for n in d}
    smi_fn = RAW / f"{tag}.smi.csv"
    clk = pw = vram = None
    if smi_fn.exists():
        smi = [r for r in csv.DictReader(open(smi_fn)) if float(r["memory.used"]) > 500]
        if smi:
            c = [float(r["clocks.sm"]) for r in smi if r["clocks.sm"].strip() not in ("", "[N/A]")]
            p = [float(r["power.draw"]) for r in smi if r["power.draw"].strip() not in ("", "[N/A]")]
            clk = f"{st.median(c):.0f}" if c else "n/a"
            pw = f"{st.median(p):.1f}" if p else "n/a"
            vram = f"{max(float(r['memory.used']) for r in smi):.0f}"
    rows.append([tag, "rerun_2026-12-17_evening" if rerun else "matrix_2026-12-16", method, depth, cache,
                 len(tps), f"{st.mean(tps):.2f}", f"{st.stdev(tps):.2f}", f"{min(tps):.2f}", f"{max(tps):.2f}",
                 f"{per.get('code', 0):.2f}", f"{per.get('prose', 0):.2f}", f"{per.get('json', 0):.2f}", f"{per.get('math', 0):.2f}",
                 dn, acc, f"{100*acc/dn:.1f}" if dn else "n/a",
                 clk or "n/a", pw or "n/a", vram or "n/a"])
hdr = ["run", "session", "method", "depth", "cache_mib", "requests", "tps_mean", "tps_sd", "tps_min", "tps_max",
       "tps_code", "tps_prose", "tps_json", "tps_math", "draft_proposed", "draft_accepted", "acceptance_pct",
       "sm_clock_median_mhz", "power_median_w", "peak_vram_mib"]
with open(OUT, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow(hdr); w.writerows(rows)
print("wrote", OUT, len(rows), "runs")
