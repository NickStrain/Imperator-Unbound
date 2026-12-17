#!/usr/bin/env bash
# Expert placement sweep (measurement only). For each -ncmoe value:
#   - resource audit before the run          -> results/raw/sweep/audit_ncmoe<N>.json
#   - nvidia-smi logged once per second      -> results/raw/sweep/smi_ncmoe<N>.csv
#   - llama-bench, 3 repeats, pp512/pp4096/tg128, wrapped in /usr/bin/time -v
#                                            -> results/raw/sweep/bench_ncmoe<N>.json, time_ncmoe<N>.txt
# Stops at the first configuration that fails (e.g. out of memory) and records it.
# Summarise afterwards with tools/summarize_sweep.py.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BENCH="$ROOT/llama.cpp/build/bin/llama-bench"
MODEL="$ROOT/models/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
OUT="$ROOT/results/raw/sweep"
mkdir -p "$OUT"

VALUES=(41 40 36 32 28 24 22 20 18 16)
[ $# -gt 0 ] && VALUES=("$@")

for N in "${VALUES[@]}"; do
  echo "=== ncmoe $N  $(date -Iseconds)"
  nvidia-smi --query-gpu=enforced.power.limit,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader > "$OUT/pre_ncmoe$N.txt"
  python3 "$ROOT/tools/resource_audit.py" --out "$OUT/audit_ncmoe$N.json" > /dev/null

  python3 "$ROOT/tools/smi_logger.py" --out "$OUT/smi_ncmoe$N.csv" &
  SMI=$!
  sleep 2

  /usr/bin/time -v -o "$OUT/time_ncmoe$N.txt" "$BENCH" \
      -m "$MODEL" -ngl 99 -fa 1 -ncmoe "$N" -p 512,4096 -n 128 -r 3 -o json \
      > "$OUT/bench_ncmoe$N.json" 2> "$OUT/bench_ncmoe$N.stderr"
  RC=$?

  kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
  echo "ncmoe $N exit=$RC"
  if [ $RC -ne 0 ]; then
    echo "FAILED at ncmoe $N (exit $RC): see $OUT/bench_ncmoe$N.stderr"
    echo "$N" > "$OUT/failed_ncmoe.txt"
    break
  fi
  sleep 30   # cool-down between configurations
done
echo "sweep done $(date -Iseconds)"
