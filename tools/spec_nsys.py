#!/usr/bin/env python3
"""Nsight Systems capture of one generation request per configuration, with the capture window limited to
the request (manual start/stop), then exported to SQLite for the summary below.

Summary per configuration (inside the window): CUDA kernel time by kernel name (top 12), GPU busy fraction,
memcpy count and bytes by direction, CUDA runtime API time by call (top 8), and the synchronization calls.
Raw reports: results/raw/nsys/<tag>.nsys-rep and <tag>.sqlite. Summary: results/raw/nsys/<tag>.summary.txt.

Usage: .venv/bin/python tools/spec_nsys.py <tag> [<tag> ...]
"""
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NSYS = "/opt/nvidia/nsight-systems/2025.5.2/bin/nsys"
BIN = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
TARGET = ROOT / "models" / "UD-IQ1_S" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
DRAFT = ROOT / "models" / "dflash2" / "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
OUT = ROOT / "results" / "raw" / "nsys"
PROSE = (ROOT / "bench" / "prompts" / "prose.txt").read_text().strip()
PORT = 8130
BASE = ["-m", str(TARGET), "-ngl", "99", "-fa", "1", "-ncmoe", "24", "-c", "4096", "-np", "1",
        "-b", "2048", "-ub", "512", "--port", str(PORT)]
CFG = {
    "dflash2_cache1024_d3": ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "--spec-draft-ngl", "99",
                             "--spec-draft-n-max", "3", "--moe-cache-mib", "1024"],
    "mtp_cache1792_d3": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--moe-cache-mib", "1792"],
}


def summarize(sqlite_path: Path) -> str:
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    tables = {r[0] for r in cur.execute("select name from sqlite_master where type='table'")}
    names = dict(cur.execute("select id, value from StringIds")) if "StringIds" in tables else {}
    lines = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        rows = cur.execute("select shortName, start, end from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
        if rows:
            t0 = min(r[1] for r in rows); t1 = max(r[2] for r in rows)
            busy = sum(r[2] - r[1] for r in rows)
            lines.append(f"kernels: {len(rows)}  window {(t1-t0)/1e6:.1f} ms  kernel busy {busy/1e6:.1f} ms "
                         f"({100*busy/(t1-t0):.1f}% of window, overlapping kernels summed)")
            agg = {}
            for sid, s, e in [(r[0], r[1], r[2]) for r in rows]:
                nm = names.get(sid, str(sid)) if isinstance(sid, int) else str(sid)
                a = agg.setdefault(nm, [0, 0.0]); a[0] += 1; a[1] += (e - s)
            lines.append("top kernels by time:")
            for nm, (n, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:12]:
                lines.append(f"  {t/1e6:9.2f} ms  {n:7d} calls  {nm[:110]}")
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        kinds = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
        lines.append("memcpy:")
        for k, n, b, t in cur.execute("select copyKind, count(*), sum(bytes), sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY group by copyKind"):
            lines.append(f"  {kinds.get(k, k)}: {n} copies, {(b or 0)/1048576:.2f} MiB, {(t or 0)/1e6:.2f} ms")
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        rt = cur.execute("select nameId, end-start from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
        agg = {}
        for nid, d in rt:
            nm = names.get(nid, str(nid))
            a = agg.setdefault(nm, [0, 0.0]); a[0] += 1; a[1] += d
        lines.append("CUDA runtime API (top 8 by time):")
        for nm, (n, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:8]:
            lines.append(f"  {t/1e6:9.2f} ms  {n:7d} calls  {nm}")
        sync = {k: v for k, v in agg.items() if "Synchronize" in k or "EventQuery" in k}
        lines.append("synchronization calls: " + (", ".join(f"{k}: {v[0]} calls {v[1]/1e6:.2f} ms" for k, v in sync.items()) or "none"))
    con.close()
    return "\n".join(lines) or "no CUDA activity tables found"


def run(tag: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    session = f"spec_{tag}"
    rep = OUT / f"{tag}"
    cmd = [NSYS, "launch", f"--session-new={session}", "--trace=cuda,osrt", "--",
           str(BIN)] + BASE + CFG[tag]
    log = open(OUT / f"{tag}.server.log", "w")
    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=True)
    try:
        for _ in range(150):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(2)
        subprocess.run([NSYS, "start", f"--session={session}", "-o", str(rep) + ".nsys-rep", "--force-overwrite=true"],
                       check=True)
        body = json.dumps({"prompt": PROSE, "n_predict": 128, "temperature": 0, "cache_prompt": False}).encode()
        d = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{PORT}/completion", data=body, headers={"Content-Type": "application/json"}), timeout=900))
        print(tag, "request decode tok/s (under profiler):", round(d["timings"]["predicted_per_second"], 2), flush=True)
        subprocess.run([NSYS, "stop", f"--session={session}"], check=True)
    finally:
        subprocess.run([NSYS, "stop", f"--session={session}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-f", f"llama-server.*--port {PORT}"], check=False)
        time.sleep(3)
    subprocess.run([NSYS, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(rep) + ".sqlite",
                    str(rep) + ".nsys-rep"], check=True)
    summary = summarize(Path(str(rep) + ".sqlite"))
    (OUT / f"{tag}.summary.txt").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:] or list(CFG):
        run(t)
