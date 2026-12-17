#!/usr/bin/env python3
"""Summarise the expert placement sweep (tools/run_expert_sweep.sh) into results/expert_placement.tsv.

Per -ncmoe value, from results/raw/sweep/:
  bench_ncmoe<N>.json   llama-bench samples (pp512, pp4096, tg128; 3 repeats each)
  time_ncmoe<N>.txt     /usr/bin/time -v: peak RSS, major/minor page faults, wall clock
  smi_ncmoe<N>.csv      nvidia-smi 1 Hz: VRAM, SM clock, power, throttle reasons
  pre_ncmoe<N>.txt      enforced power cap, temperature, utilisation before the run

Only samples with the model resident in VRAM (>500 MiB) count toward GPU stats.
"""
import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ROOT / "results" / "raw" / "sweep"
OUT = ROOT / "results" / "expert_placement.tsv"
MODEL_RESIDENT_MIB = 500


def bench(n):
    data = json.loads((SWEEP / f"bench_ncmoe{n}.json").read_text())
    out = {}
    for r in data:
        key = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
        s = r["samples_ts"]
        out[key] = (statistics.median(s), min(s), max(s), statistics.stdev(s) if len(s) > 1 else 0.0)
    return out


def timing(n):
    txt = (SWEEP / f"time_ncmoe{n}.txt").read_text()
    def grab(pat):
        m = re.search(pat, txt)
        return int(m.group(1)) if m else None
    return {
        "max_rss_kib": grab(r"Maximum resident set size \(kbytes\): (\d+)"),
        "major_faults": grab(r"Major \(requiring I/O\) page faults: (\d+)"),
        "minor_faults": grab(r"Minor \(reclaiming a frame\) page faults: (\d+)"),
    }


def gpu(n):
    rows = list(csv.DictReader(open(SWEEP / f"smi_ncmoe{n}.csv")))
    rows = [r for r in rows if float(r["memory.used"]) > MODEL_RESIDENT_MIB]
    def col(k):
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (ValueError, KeyError):
                pass
        return vals
    clk = col("clocks.sm")
    util = col("utilization.gpu")
    busy = [c for c, u in zip(clk, util) if u > 50] or clk
    reasons = {r["clocks_throttle_reasons.active"].strip() for r in rows}
    capped_rows = sum(1 for r in rows
                      if int(r["clocks_throttle_reasons.active"].strip(), 16) & (0x4 | 0x8 | 0x20 | 0x40 | 0x80))
    return {
        "samples": len(rows),
        "peak_vram_mib": max(col("memory.used")),
        "median_clock_mhz": statistics.median(busy),
        "median_power_w": statistics.median(col("power.draw")),
        "max_temp_c": max(col("temperature.gpu")),
        "cap_bit_samples": capped_rows,
    }


def pre(n):
    line = (SWEEP / f"pre_ncmoe{n}.txt").read_text().strip().split(",")
    return {"enforced_cap_w": line[0].strip().replace(" W", ""), "temp_c_before": line[1].strip()}


def main() -> int:
    ns = sorted({int(p.name[len("bench_ncmoe"):-len(".json")]) for p in SWEEP.glob("bench_ncmoe*.json")}, reverse=True)
    cols = ["ncmoe", "pp512", "pp512_min", "pp512_max", "pp4096", "pp4096_min", "pp4096_max",
            "tg128", "tg128_min", "tg128_max", "tg128_stdev", "peak_vram_mib", "max_rss_kib",
            "major_faults", "minor_faults", "median_clock_mhz", "median_power_w", "max_temp_c",
            "cap_bit_samples", "enforced_cap_w", "samples", "notes"]
    rows = []
    for n in ns:
        b, t, g, p = bench(n), timing(n), gpu(n), pre(n)
        rows.append({
            "ncmoe": n,
            "pp512": f"{b['pp512'][0]:.2f}", "pp512_min": f"{b['pp512'][1]:.2f}", "pp512_max": f"{b['pp512'][2]:.2f}",
            "pp4096": f"{b['pp4096'][0]:.2f}", "pp4096_min": f"{b['pp4096'][1]:.2f}", "pp4096_max": f"{b['pp4096'][2]:.2f}",
            "tg128": f"{b['tg128'][0]:.2f}", "tg128_min": f"{b['tg128'][1]:.2f}", "tg128_max": f"{b['tg128'][2]:.2f}",
            "tg128_stdev": f"{b['tg128'][3]:.2f}",
            "peak_vram_mib": f"{g['peak_vram_mib']:.0f}",
            "max_rss_kib": t["max_rss_kib"], "major_faults": t["major_faults"], "minor_faults": t["minor_faults"],
            "median_clock_mhz": f"{g['median_clock_mhz']:.0f}",
            "median_power_w": f"{g['median_power_w']:.1f}",
            "max_temp_c": f"{g['max_temp_c']:.0f}",
            "cap_bit_samples": g["cap_bit_samples"],
            "enforced_cap_w": p["enforced_cap_w"],
            "samples": g["samples"],
            "notes": "3 repeats per test; GPU stats from VRAM-resident samples; RSS/faults from /usr/bin/time -v of the whole llama-bench process",
        })
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}")
    for r in rows:
        print(f"ncmoe {r['ncmoe']:>2}: tg128 {r['tg128']:>6} [{r['tg128_min']}-{r['tg128_max']}]  "
              f"pp512 {r['pp512']:>7}  pp4096 {r['pp4096']:>7}  VRAM {r['peak_vram_mib']:>5} MiB  "
              f"RSS {int(r['max_rss_kib'])/1024:>6.0f} MiB  major faults {r['major_faults']}  "
              f"clk {r['median_clock_mhz']}  {r['median_power_w']} W  cap-bit samples {r['cap_bit_samples']}  cap {r['enforced_cap_w']} W")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
