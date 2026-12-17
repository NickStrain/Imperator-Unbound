#!/usr/bin/env python3
"""Log nvidia-smi once per second to a CSV (clocks, power, temperature, VRAM, pstate).

Runs until SIGTERM/SIGINT or --seconds elapses. Writes header on start and flushes every row.

Usage:
    python tools/smi_logger.py --out results/raw/smi_A.csv &
    kill %1          # stop
"""
import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

FIELDS = ["clocks.sm", "clocks.max.sm", "power.draw", "temperature.gpu", "pstate",
          "memory.used", "utilization.gpu", "clocks_throttle_reasons.active"]
_stop = False


def _handle(signum, frame):
    global _stop
    _stop = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w") as f:
        f.write("t_s," + ",".join(FIELDS) + "\n")
        while not _stop:
            if args.seconds is not None and time.time() - t0 >= args.seconds:
                break
            r = subprocess.run(
                ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True)
            row = r.stdout.strip().splitlines()
            if row:
                vals = [v.strip() for v in row[0].split(",")]
                f.write(f"{time.time()-t0:.1f}," + ",".join(vals) + "\n")
                f.flush()
            time.sleep(max(0.0, args.interval - 0.05))
    return 0


if __name__ == "__main__":
    sys.exit(main())
