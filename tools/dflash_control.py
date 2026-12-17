#!/usr/bin/env python3
"""Control for the DFlash2 greedy check: does plain decoding itself change output with batch size,
and does a shallower draft (--spec-draft-n-max 1) still diverge? One request per prompt, greedy.
Results: results/raw/dflash_check/control_<tag>.json. Starts and stops its own servers."""
import json, os, subprocess, sys, time, urllib.request, signal
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dflash_check as d

CONFIGS = {
    "plain_ub512": [],                       # default batch sizes, no speculation
    "plain_ub16": ["-b", "16", "-ub", "16"],   # smaller batches, no speculation
    "dflash2_depth1": ["--spec-type", "draft-dflash2", "-md", str(d.DRAFT), "--spec-draft-ngl", "99", "--spec-draft-n-max", "1"],
}

def start(tag, extra):
    args = [str(d.SERVER), "-m", str(d.TARGET), "-ngl", "99", "-fa", "1", "-ncmoe", "24", "-c", "4096",
            "-np", "1", "--port", str(d.PORT)] + extra
    log = open(d.OUT / f"control_server_{tag}.log", "w")
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=d.ROOT)
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{d.PORT}/health", timeout=2)).get("status") == "ok":
                return p
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"{tag} exited early")
        time.sleep(2)
    p.kill(); raise RuntimeError(f"{tag} not healthy")

out = {}
for tag, extra in CONFIGS.items():
    p = start(tag, extra)
    try:
        out[tag] = {n: d.complete(pr)["content"] for n, pr in d.PROMPTS.items()}
        print(tag, "done", flush=True)
    finally:
        d.stop(p)
(d.OUT / "control.json").write_text(json.dumps(out, indent=1))
ref = json.load(open(d.OUT / "results_plain.json"))
for tag in out:
    for n in d.PROMPTS:
        a = ref[n][0]["content"]; b = out[tag][n]
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print(f"{tag:16s} {n:18s} identical_to_plain_default={a == b}  first_diff_char={i}")
