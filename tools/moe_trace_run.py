#!/usr/bin/env python3
"""Record the MoE cache routing trace (LLAMA_MOE_CACHE_TRACE) for one plain and one DFlash2 run.
The trace turns the in-graph cache lookup off, so these runs are for counting selections, not speed.
One request on the prose prompt, 128 tokens, greedy. Traces: results/raw/moe_trace/<tag>.bin."""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
TARGET = ROOT / "models" / "UD-IQ1_S" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
DRAFT = ROOT / "models" / "dflash2" / "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
OUT = ROOT / "results" / "raw" / "moe_trace"
PROSE = (ROOT / "bench" / "prompts" / "prose.txt").read_text().strip()
BASE = ["-m", str(TARGET), "-ngl", "99", "-fa", "1", "-ncmoe", "24", "-c", "4096", "-np", "1",
        "-b", "2048", "-ub", "512", "--port", "8111", "--moe-cache-mib", "1024"]
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
CFG = {"plain_cache1024": [], "mtp_cache1024_d3": MTP,
       "dflash2_cache1024_d3": ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "--spec-draft-ngl", "99", "--spec-draft-n-max", "3"]}
for tag, extra in [(k, v) for k, v in CFG.items() if not sys.argv[1:] or k in sys.argv[1:]]:
    trace = OUT / f"{tag}.bin"
    env = dict(os.environ, LLAMA_MOE_CACHE_TRACE=str(trace))
    log = open(OUT / f"{tag}.server.log", "w")
    p = subprocess.Popen([str(BIN)] + BASE + extra, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    for _ in range(150):
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:8111/health", timeout=2)).get("status") == "ok": break
        except Exception: pass
        time.sleep(2)
    body = json.dumps({"prompt": PROSE, "n_predict": 128, "temperature": 0, "cache_prompt": False}).encode()
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8111/completion", data=body,
                  headers={"Content-Type": "application/json"}), timeout=900))
    p.send_signal(signal.SIGINT)
    try: p.wait(timeout=90)
    except subprocess.TimeoutExpired: p.kill()
    print(tag, "tokens", d["tokens_predicted"], "decode tok/s", round(d["timings"]["predicted_per_second"], 2),
          "trace bytes", trace.stat().st_size if trace.exists() else "missing", flush=True)
