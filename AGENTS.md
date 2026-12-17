# Agent instructions: measurement only

This repo measures inference performance. It does not tune the model or the
engine to improve results.

## Rules
1. **Do not edit `bench/`** after the baseline is taken. Those prompts and
   tests are the fixed workload. If one must change, start a new baseline.
2. **Record every run** as one row in `results/baseline.tsv`, with the raw
   output saved under `results/raw/`. Never discard a run because its numbers
   are unflattering; note the reason in `notes` instead.
3. **Pin the environment.** Before a run, confirm `config/hardware.yaml` and
   `config/model.yaml` match the machine and binaries in use. Record any
   change in `docs/log.md`.
4. **Do not change results by hand.** Numbers in `BASELINE.md` come from the
   tools and the TSV, not from memory or estimates.
5. **Log what happened** in `docs/log.md`, dated: what ran, what failed, what
   was skipped.
