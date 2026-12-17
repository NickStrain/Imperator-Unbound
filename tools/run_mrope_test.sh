#!/usr/bin/env bash
# Runs the DFlash2 greedy measurement for the three draft variants, one server at a time.
# baseline: original draft (warning expected)
# A       : + dflash.rope.dimension_sections (metadata only; warning expected to remain)
# C0      : + rope_freqs.weight of ones (fallback skipped; plain NeoX over 128 dims)
set -u
cd "$(dirname "$0")/.."
R=results/raw/dflash_check
run() {
  local tag=$1 draft=$2
  echo "=== $tag  draft=$draft  $(date -Iseconds)"
  DRAFT_PATH="$draft" TAG_SUFFIX="_mrope_$tag" BATCH_ARGS="-b 2048 -ub 512" .venv/bin/python tools/dflash_check.py
  echo "exit=$?"
  grep -h 'has no rope sections' "$R/server_dflash2_mrope_$tag.log" && echo "warning: PRESENT" || echo "warning: absent"
}
run baseline "$PWD/models/dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
run A        "$PWD/models/dflash2/mrope_test/draft_A_sections.gguf"
run C0       "$PWD/models/dflash2/mrope_test/draft_C0_ropefreqs.gguf"
echo "all done $(date -Iseconds)"
