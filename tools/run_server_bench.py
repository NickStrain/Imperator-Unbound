#!/usr/bin/env python3
"""Run C: code/prose decode speed and time-to-first-token (TTFT) through llama-server.

Talks to an already-running llama-server (start it separately with config A, see
results/BASELINE.md). Uses the server's own timings, not client-side clocks.

  - code and prose prompts: 400 generated tokens each (ignore_eos), 3 repeats
  - one ~16K-token prompt: 1 generated token, 3 repeats -> TTFT = prompt eval + first token
  - cache_prompt=false on every request so no request reuses an earlier prompt's KV
  - one unmeasured warm-up request before the measured repeats (cold mmap pages)

Usage:
    python tools/run_server_bench.py --build-long      # once: writes bench/prompts/long_16k.txt
    python tools/run_server_bench.py                   # measure; writes results/raw/server_C.json
"""
import argparse
import json
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "bench" / "prompts"
LONG = PROMPTS / "long_16k.txt"
DOCS_DIR = ROOT / "llama.cpp" / "docs"
REPEATS = 3
GEN_TOKENS = 400
LONG_TARGET_TOKENS = 16000


def post(url: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def count_tokens(url: str, text: str) -> int:
    return len(post(url, "/tokenize", {"content": text})["tokens"])


def build_long(url: str) -> None:
    """Build bench/prompts/long_16k.txt from the engine's own docs (fixed at the pinned commit)."""
    files = sorted(DOCS_DIR.rglob("*.md"))
    if not files:
        raise SystemExit(f"no docs found under {DOCS_DIR}")
    corpus = "\n\n".join(f.read_text(errors="ignore") for f in files)
    lo, hi = 0, len(corpus)
    # binary search the character prefix whose token count is closest to the target without exceeding it
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(url, corpus[:mid]) <= LONG_TARGET_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    text = corpus[:lo]
    PROMPTS.mkdir(parents=True, exist_ok=True)
    LONG.write_text(text)
    print(f"wrote {LONG} ({len(text)} chars, {count_tokens(url, text)} tokens) from {len(files)} doc files")


def gen_run(url: str, prompt: str) -> dict:
    res = post(url, "/completion", {
        "prompt": prompt,
        "n_predict": GEN_TOKENS,
        "ignore_eos": True,
        "temperature": 0.2,
        "cache_prompt": False,
    })
    t = res["timings"]
    return {
        "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"], "prompt_tok_s": t["prompt_per_second"],
        "predicted_n": t["predicted_n"], "predicted_ms": t["predicted_ms"], "predicted_tok_s": t["predicted_per_second"],
    }


def ttft_run(url: str, prompt: str) -> dict:
    res = post(url, "/completion", {
        "prompt": prompt, "n_predict": 1, "ignore_eos": True, "temperature": 0.2, "cache_prompt": False,
    })
    t = res["timings"]
    return {
        "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"], "prompt_tok_s": t["prompt_per_second"],
        "first_token_ms": t["predicted_ms"], "ttft_s": (t["prompt_ms"] + t["predicted_ms"]) / 1000.0,
    }


def summarise(runs: list, key: str) -> dict:
    vals = [r[key] for r in runs]
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "values": vals}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--build-long", action="store_true", help="write bench/prompts/long_16k.txt and exit")
    ap.add_argument("--out", default=str(ROOT / "results/raw/server_C.json"))
    args = ap.parse_args()

    if args.build_long:
        build_long(args.url)
        return 0

    code = (PROMPTS / "code.txt").read_text()
    prose = (PROMPTS / "prose.txt").read_text()
    long_prompt = LONG.read_text()

    gen_run(args.url, code)  # warm-up, not recorded
    result = {"tool": "tools/run_server_bench.py", "url": args.url, "gen_tokens": GEN_TOKENS,
              "repeats": REPEATS, "cache_prompt": False, "warmup_runs": 1}
    result["code"] = [gen_run(args.url, code) for _ in range(REPEATS)]
    result["prose"] = [gen_run(args.url, prose) for _ in range(REPEATS)]
    result["long_16k"] = [ttft_run(args.url, long_prompt) for _ in range(REPEATS)]

    result["summary"] = {
        "code_tok_s": summarise(result["code"], "predicted_tok_s"),
        "prose_tok_s": summarise(result["prose"], "predicted_tok_s"),
        "code_predicted_n": [r["predicted_n"] for r in result["code"]],
        "prose_predicted_n": [r["predicted_n"] for r in result["prose"]],
        "long_prompt_tokens": result["long_16k"][0]["prompt_n"],
        "ttft_16k_s": summarise(result["long_16k"], "ttft_s"),
        "prefill_16k_tok_s": summarise(result["long_16k"], "prompt_tok_s"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
