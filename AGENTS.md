# Agent instructions: measurement and optimization

This repo measures inference performance and, where profiling shows a clear
bottleneck, tests optimizations against that baseline. Changes to the model
weights, the routing decisions, or the quantization are still out of scope.
Every optimization must be measured against the baseline in the same way as
any other run, and any failed or negative result is recorded.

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
6. **Do not change the target model or its routing.** No requantization, no
   router score edits, no routing bias. Optimizations may change where weights
   live, how they are transferred, and how speculative decoding is run, as long
   as the target model remains the final authority for output tokens.
7. **Correctness before speed.** A speculative or cached configuration is not
   reported as lossless until its output has been checked against the
   non-speculative greedy output.
8. **Optimization work stays measurable.** Each optimization is a separate
   configuration row in the TSVs, with its flags and source commit recorded.
   Engine changes go in a separate checkout; `llama.cpp/` stays at the pinned
   b13361 commit so the baseline remains reproducible.
