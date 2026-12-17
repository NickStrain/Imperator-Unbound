#!/usr/bin/env python3
"""Snapshot the machine state before a benchmark: memory, swap, pressure, GPU state and
power limits, AC/power profile, and the top processes by CPU and by RSS.

Read-only. Does not stop, renice or change any process or setting.

Writes results/resource_audit.json (overwritten each run, so keep a dated copy if you
need the history: pass --out to write elsewhere).

Usage:
    python tools/resource_audit.py                       # idle snapshot
    python tools/resource_audit.py --out results/raw/audit_before_B.json
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"ERROR: {e}"


def meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k] = int(v.strip().split()[0]) * 1024  # bytes
    keep = ["MemTotal", "MemFree", "MemAvailable", "Cached", "Buffers", "SwapTotal", "SwapFree", "Dirty", "Writeback"]
    return {k: out[k] for k in keep if k in out}


def psi(name: str) -> dict:
    p = Path(f"/proc/pressure/{name}")
    if not p.exists():
        return {}
    res = {}
    for line in p.read_text().splitlines():
        kind, rest = line.split(" ", 1)
        res[kind] = dict(kv.split("=") for kv in rest.split())
    return res


def gpu() -> dict:
    fields = ("name,driver_version,clocks.sm,clocks.max.sm,power.draw,power.limit,power.default_limit,"
              "power.min_limit,power.max_limit,enforced.power.limit,temperature.gpu,pstate,"
              "memory.used,memory.total,utilization.gpu,clocks_throttle_reasons.active")
    out = run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).strip()
    keys = fields.split(",")
    vals = [v.strip() for v in out.split(",")] if out and not out.startswith("ERROR") else []
    return dict(zip(keys, vals)) if vals else {"error": out}


def gpu_processes() -> list:
    out = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
               "--format=csv,noheader,nounits"]).strip()
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            rows.append({"pid": parts[0], "name": parts[1], "vram_mib": parts[2]})
    return rows


def ps_top(sort: str, n: int = 12) -> list:
    # command name goes last so names with spaces cannot shift the numeric columns
    out = run(["ps", "-eo", "pid,pcpu,pmem,rss,stat,comm", f"--sort={sort}"]).splitlines()[1:n + 1]
    rows = []
    for line in out:
        pid, pcpu, pmem, rss, stat, comm = line.split(None, 5)
        rows.append({"pid": int(pid), "comm": comm.strip(), "pcpu": float(pcpu), "pmem": float(pmem),
                     "rss_kib": int(rss), "stat": stat})
    return rows


def ac_state() -> dict:
    out = {}
    base = Path("/sys/class/power_supply")
    if base.exists():
        for d in sorted(base.iterdir()):
            f = d / "online"
            if f.exists():
                out[d.name] = f.read_text().strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "resource_audit.json"))
    args = ap.parse_args()

    snap = {
        "taken_at_unix": int(time.time()),
        "uptime": run(["uptime"]).strip(),
        "memory_bytes": meminfo(),
        "pressure": {"memory": psi("memory"), "io": psi("io"), "cpu": psi("cpu")},
        "gpu": gpu(),
        "gpu_processes": gpu_processes(),
        "power_profile": run(["powerprofilesctl", "get"]).strip() if shutil_which("powerprofilesctl") else "unavailable",
        "ac_online": ac_state(),
        "top_by_cpu": ps_top("-pcpu"),
        "top_by_rss": ps_top("-rss"),
        "zombie_count": sum(1 for p in ps_top("-pcpu", 100000) if p["stat"].startswith("Z")),
        "cpu_count": os.cpu_count(),
        "perf_event_paranoid": Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=2) + "\n")
    m = snap["memory_bytes"]
    print(f"RAM total {m['MemTotal']/2**30:.1f} GiB, available {m['MemAvailable']/2**30:.1f} GiB, "
          f"swap used {(m['SwapTotal']-m['SwapFree'])/2**30:.2f} GiB")
    print(f"GPU {snap['gpu'].get('power.draw')} W draw, enforced cap {snap['gpu'].get('enforced.power.limit')} W, "
          f"max {snap['gpu'].get('power.max_limit')} W, {snap['gpu'].get('temperature.gpu')} C, "
          f"VRAM {snap['gpu'].get('memory.used')} / {snap['gpu'].get('memory.total')} MiB")
    print(f"AC: {snap['ac_online']}, profile: {snap['power_profile']}, perf_event_paranoid={snap['perf_event_paranoid']}")
    print(f"wrote {out}")
    return 0


def shutil_which(name: str):
    import shutil
    return shutil.which(name)


if __name__ == "__main__":
    raise SystemExit(main())
