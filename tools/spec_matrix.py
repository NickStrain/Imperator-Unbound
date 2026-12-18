#!/usr/bin/env python3
"""Controlled decoding comparison: ordinary vs DFlash2 (depth sweep), with and without the expert cache.

Every configuration uses the same target, placement (-ncmoe 24), context (4096), batch (-b 2048 -ub 512),
greedy sampling (temperature 0, cache_prompt off), and the same four prompts, 128 new tokens, 3 requests
each after one warm-up request. nvidia-smi is logged every second during each configuration
(tools/smi_logger.py). Results per configuration go to results/raw/spec_matrix/<tag>.json; the server log
goes to <tag>.server.log. The script stops the servers it starts.

Usage: .venv/bin/python tools/spec_matrix.py [tag ...]   (no tags = all configurations)
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
TARGET = ROOT / "models" / "UD-IQ1_S" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
DRAFT = ROOT / "models" / "dflash2" / "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
OUT = ROOT / "results" / "raw" / "spec_matrix"
PORT = 8110
N_PREDICT = 128
REPEATS = 3
CACHE_MIB = 2048

PROMPTS = {
    "code": (ROOT / "bench" / "prompts" / "code.txt").read_text().strip(),
    "prose": (ROOT / "bench" / "prompts" / "prose.txt").read_text().strip(),
    "json": 'Return only a JSON object with keys "name", "year", "tags" (a list of 3 strings) describing the Rust programming language.',
    "math": "A train leaves at 14:20 and travels 186 km at 72 km/h, then stops for 25 minutes and travels 40 km at 80 km/h. What time does it arrive? Show the steps briefly.",
}

BASE = ["-m", str(TARGET), "-ngl", "99", "-fa", "1", "-ncmoe", "24", "-c", "4096", "-np", "1",
        "-b", "2048", "-ub", "512", "--port", str(PORT)]


def configs():
    c = {"plain_nocache": []}
    c["plain_cache"] = ["--moe-cache-mib", str(CACHE_MIB)]
    for d in range(1, 8):
        c[f"dflash2_nocache_d{d}"] = ["--spec-type", "draft-dflash2", "-md", str(DRAFT),
                                      "--spec-draft-ngl", "99", "--spec-draft-n-max", str(d)]
    c["dflash2_cache_d3"] = c["dflash2_nocache_d3"] + ["--moe-cache-mib", str(CACHE_MIB)]  # OOM at 2048 MiB
    # 1024 MiB: the largest size that fits with the draft model (2048 MiB ran out of memory)
    c["plain_cache1024"] = ["--moe-cache-mib", "1024"]
    for d in (1, 2, 3):
        c[f"dflash2_cache1024_d{d}"] = c[f"dflash2_nocache_d{d}"] + ["--moe-cache-mib", "1024"]
    # built-in MTP heads of the target (updated Dec 7 release; the shards match the current Unsloth hashes)
    for d in range(1, 8):
        c[f"mtp_nocache_d{d}"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(d)]
    for d in (1, 2, 3):
        c[f"mtp_cache1024_d{d}"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(d), "--moe-cache-mib", "1024"]
    # built-in MTP cache sweep at depth 3, and depth 4 with the 1 GB cache
    for mib in (1280, 1536, 1792, 2048):
        c[f"mtp_cache{mib}_d3"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--moe-cache-mib", str(mib)]
    c["mtp_cache1024_d4"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--moe-cache-mib", "1024"]
    # depth extension: 5 and 6 with the 1 GB cache, depth 8 with and without it
    c["mtp_cache1024_d7"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "7", "--moe-cache-mib", "1024"]
    c["mtp_cache1024_d5"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5", "--moe-cache-mib", "1024"]
    c["mtp_cache1024_d6"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "6", "--moe-cache-mib", "1024"]
    c["mtp_nocache_d8"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "8"]
    c["mtp_cache1024_d8"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "8", "--moe-cache-mib", "1024"]
    # standalone MTP files (-md), depth 3, with and without the 1 GB cache
    for q in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
        mf = str(ROOT / "models" / "mtp" / f"mtp-Qwen4-35B-A3B-{q}.gguf")
        base = ["--spec-type", "draft-mtp", "-md", mf, "--spec-draft-n-max", "3"]
        c[f"mtpfile_{q}_nocache_d3"] = base
        c[f"mtpfile_{q}_cache1024_d3"] = base + ["--moe-cache-mib", "1024"]
    return c


RUN_SUFFIX = os.environ.get("RUN_SUFFIX", "")  # e.g. "__rerun20261217": keeps earlier raw results intact


def start(tag, extra):
    log = open(OUT / f"{tag}{RUN_SUFFIX}.server.log", "w")
    p = subprocess.Popen([str(BIN)] + BASE + extra, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    for _ in range(150):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                return p
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"{tag}: server exited, see {tag}.server.log")
        time.sleep(2)
    p.kill()
    raise RuntimeError(f"{tag}: server did not become healthy")


def stop(p):
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=90)
    except subprocess.TimeoutExpired:
        p.kill()


def complete(prompt):
    body = json.dumps({"prompt": prompt, "n_predict": N_PREDICT, "temperature": 0,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def run(tag, extra):
    smi = subprocess.Popen([sys.executable, str(ROOT / "tools" / "smi_logger.py"),
                            "--out", str(OUT / f"{tag}{RUN_SUFFIX}.smi.csv")], cwd=ROOT)
    time.sleep(2)
    p = start(tag, extra)
    res = {"tag": tag, "args": extra, "prompts": {}}
    try:
        complete("Warm-up request, not recorded.")
        for name, prompt in PROMPTS.items():
            res["prompts"][name] = []
            for r in range(REPEATS):
                d = complete(prompt)
                t = d["timings"]
                res["prompts"][name].append({
                    "repeat": r + 1, "content": d["content"], "n_predicted": d["tokens_predicted"],
                    "decode_tps": t["predicted_per_second"], "prefill_tps": t["prompt_per_second"],
                    "prompt_n": t["prompt_n"], "predicted_ms": t["predicted_ms"],
                    "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                })
                print(f"{tag} {name} r{r+1}: {t['predicted_per_second']:.2f} tok/s "
                      f"draft {t.get('draft_n_accepted')}/{t.get('draft_n')}", flush=True)
    finally:
        stop(p)
        smi.send_signal(signal.SIGINT)
        try:
            smi.wait(timeout=20)
        except subprocess.TimeoutExpired:
            smi.kill()
    (OUT / f"{tag}{RUN_SUFFIX}.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = configs()
    tags = sys.argv[1:] or list(cfg)
    for tag in tags:
        if tag not in cfg:
            print("unknown tag", tag)
            continue
        print(f"=== {tag} {cfg[tag]} {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
        try:
            run(tag, cfg[tag])
        except Exception as e:
            print(f"FAILED {tag}: {e}", flush=True)
    print("matrix done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
