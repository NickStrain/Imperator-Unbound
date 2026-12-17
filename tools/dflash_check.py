#!/usr/bin/env python3
"""Greedy correctness and throughput check: DFlash2 speculative decoding vs. plain decoding.

Starts llama-server twice (plain, then with --spec-type draft-dflash2), one at a time, with the same
target, placement and context. For each prompt and repeat it requests greedy output (temperature 0,
cache_prompt false) and records the text, timings and draft counters. Both servers are stopped by
this script when done. Output: results/raw/dflash_check/*.json and results/speculative_decoding_check.tsv.

Prompt set: bench/prompts/code.txt and prose.txt are placeholders (see README); the JSON and math
prompts are exploratory and live here, not in bench/.
"""
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
TARGET = ROOT / "models" / "UD-IQ1_S" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
DRAFT = Path(os.environ.get("DRAFT_PATH", str(ROOT / "models" / "dflash2" / "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")))
OUT = ROOT / "results" / "raw" / "dflash_check"
PORT = 8092
N_PREDICT = int(os.environ.get("N_PREDICT", "128"))
REPEATS = int(os.environ.get("REPEATS", "3"))

PROMPTS = {
    "code_placeholder": (ROOT / "bench" / "prompts" / "code.txt").read_text().strip(),
    "prose_placeholder": (ROOT / "bench" / "prompts" / "prose.txt").read_text().strip(),
    "json_exploratory": 'Return only a JSON object with keys "name", "year", "tags" (a list of 3 strings) describing the Rust programming language.',
    "math_exploratory": "A train leaves at 14:20 and travels 186 km at 72 km/h, then stops for 25 minutes and travels 40 km at 80 km/h. What time does it arrive? Show the steps briefly.",
}


def start(spec: bool) -> subprocess.Popen:
    args = [str(SERVER), "-m", str(TARGET), "-ngl", "99", "-fa", "1", "-ncmoe", "24",
            "-c", "4096", "-np", "1", "--port", str(PORT)]
    args += os.environ.get("BATCH_ARGS", "-b 2048 -ub 512").split()  # pinned: ubatch 512 (no echo on prose)
    if spec:
        args += ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "--spec-draft-ngl", "99",
                 "--spec-draft-n-max", "3"]
    tag = ("dflash2" if spec else "plain") + os.environ.get("TAG_SUFFIX", "")
    log = open(OUT / f"server_{tag}.log", "w")
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                return p
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"server exited early, see {OUT}/server_{tag}.log")
        time.sleep(2)
    p.kill()
    raise RuntimeError("server did not become healthy")


def stop(p: subprocess.Popen) -> None:
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()


def complete(prompt: str) -> dict:
    body = json.dumps({"prompt": prompt, "n_predict": N_PREDICT, "temperature": 0,
                       "cache_prompt": False, "ignore_eos": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def run_config(spec: bool) -> dict:
    tag = ("dflash2" if spec else "plain") + os.environ.get("TAG_SUFFIX", "")
    p = start(spec)
    results = {}
    try:
        complete("Warm-up request, not recorded.")
        for name, prompt in PROMPTS.items():
            for r in range(REPEATS):
                d = complete(prompt)
                t = d["timings"]
                results.setdefault(name, []).append({
                    "repeat": r + 1,
                    "content": d["content"],
                    "n_predicted": d["tokens_predicted"],
                    "decode_tps": t["predicted_per_second"],
                    "prefill_tps": t["prompt_per_second"],
                    "draft_n": t.get("draft_n"),
                    "draft_n_accepted": t.get("draft_n_accepted"),
                })
                print(f"{tag} {name} r{r+1}: {t['predicted_per_second']:.2f} tok/s, "
                      f"draft {t.get('draft_n_accepted')}/{t.get('draft_n')}", flush=True)
    finally:
        stop(p)
    (OUT / f"results_{tag}.json").write_text(json.dumps(results, indent=1))
    return results


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plain = run_config(spec=False)
    spec = run_config(spec=True)
    rows = []
    for name in PROMPTS:
        p_tps = [x["decode_tps"] for x in plain[name]]
        s_tps = [x["decode_tps"] for x in spec[name]]
        same = all(plain[name][i]["content"] == spec[name][i]["content"] for i in range(REPEATS))
        drafted = sum(x["draft_n"] or 0 for x in spec[name])
        accepted = sum(x["draft_n_accepted"] or 0 for x in spec[name])
        rows.append({
            "prompt": name,
            "plain_tps_median": round(statistics.median(p_tps), 2),
            "plain_tps_min": round(min(p_tps), 2),
            "plain_tps_max": round(max(p_tps), 2),
            "dflash2_tps_median": round(statistics.median(s_tps), 2),
            "dflash2_tps_min": round(min(s_tps), 2),
            "dflash2_tps_max": round(max(s_tps), 2),
            "speedup_median": round(statistics.median(s_tps) / statistics.median(p_tps), 3),
            "draft_acceptance_pct": round(100 * accepted / drafted, 1) if drafted else "",
            "greedy_identical": "yes" if same else "NO",
            "n_predict": N_PREDICT,
            "repeats": REPEATS,
        })
    tsv = "speculative_decoding_check" + os.environ.get("TAG_SUFFIX", "") + ".tsv"
    with (ROOT / "results" / tsv).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
