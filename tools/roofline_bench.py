#!/usr/bin/env python3
"""Measure hardware ceilings for the roofline baseline.

Builds tools/roofline_kernels.cu with nvcc, runs it, and writes <out>.json with:
  - VRAM read bandwidth, PCIe H2D bandwidth, RAM read bandwidth, FP16 tensor TFLOP/s
  - GPU state (SM clock, power, temperature, pstate, memory used) before and after

Measurement only: no tuning. Each metric is 3 repeats, reported as median/min/max.

Usage:
    python tools/roofline_bench.py --out results/roofline
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "roofline_kernels.cu"
BUILD_DIR = HERE / "build"
BIN = BUILD_DIR / "roofline_kernels"
SMI_FIELDS = "clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,pstate,memory.used,memory.total,utilization.gpu"


def gpu_state() -> dict:
    """One nvidia-smi snapshot, as a dict."""
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[0]
    vals = [v.strip() for v in out.split(",")]
    keys = SMI_FIELDS.split(",")
    return dict(zip(keys, vals))


def build() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "nvcc", "-O3", "-std=c++17", "-arch=sm_89",
        "-Xcompiler", "-fopenmp", str(SRC),
        "-lcublas", "-o", str(BIN),
    ]
    print("building:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/roofline",
                    help="output prefix; writes <out>.json (default: results/roofline)")
    ap.add_argument("--skip-build", action="store_true", help="reuse an existing binary")
    args = ap.parse_args()

    if not args.skip_build or not BIN.exists():
        build()

    before = gpu_state()
    print("gpu before:", before, flush=True)
    t0 = time.time()
    proc = subprocess.run([str(BIN)], capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"roofline_kernels failed with exit code {proc.returncode}")
    sys.stderr.write(proc.stderr)
    measured = json.loads(proc.stdout)
    after = gpu_state()
    print("gpu after: ", after, flush=True)

    result = {
        "tool": "tools/roofline_bench.py",
        "source": "tools/roofline_kernels.cu",
        "measured_at_unix": int(t0),
        "runtime_s": round(elapsed, 1),
        "hardware": measured,
        "gpu_state_before": before,
        "gpu_state_after": after,
    }
    out_path = Path(args.out).with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
