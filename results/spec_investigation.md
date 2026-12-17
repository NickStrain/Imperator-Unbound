# Why DFlash2 shows little speedup: measured investigation (2026-12-16/17)

Hardware: RTX 4060 Laptop 8 GB, 14 GiB RAM, AC power. Target: UD-IQ1_S (shard 1), `-ncmoe 24`, `-c 4096`,
`-np 1`, `-b 2048 -ub 512`, greedy (temperature 0), 128 new tokens, cache_prompt off. Workloads: code, prose
(the two bench placeholders), JSON, math (exploratory). 3 requests each after one warm-up. Table with every
configuration: `results/spec_matrix.tsv`. Raw JSON and server logs: `results/raw/spec_matrix/`.
Commands: `.venv/bin/python tools/spec_matrix.py`, `tools/moe_trace_run.py`, `tools/moe_trace_analyze.py`.

## 1. Is speculation active?
Yes. Every DFlash2 run proposes and verifies drafts. Examples from the matrix: code at depth 1, 54 of 72 proposed draft tokens accepted;
code at depth 3, 73 of 159 accepted. Server timings report `draft_n` and `draft_n_accepted` per request.

## 2. The four controlled experiments (decode tok/s, mean +/- sd over 3 requests)
| experiment | code | prose | JSON | math |
|---|---|---|---|---|
| 1. ordinary decode, no expert cache | 36.2 +/- 4.7 | 41.2 +/- 1.9 | 41.4 +/- 0.9 | 41.8 +/- 0.5 |
| 2. ordinary decode + cache 1024 MiB | 49.8 +/- 2.2 | 48.9 +/- 1.2 | 47.7 +/- 1.8 | 48.1 +/- 2.5 |
| 3. DFlash2 depth 3, no cache | 38.7 +/- 5.0 | 33.4 +/- 1.1 | 39.7 +/- 1.1 | 43.6 +/- 2.3 |
| 4. DFlash2 depth 3 + cache 1024 MiB | 63.5 +/- 6.3 | 56.9 +/- 4.8 | 63.4 +/- 3.2 | 66.3 +/- 3.9 |

Cache 2048 MiB (ordinary decode only): 53.8, 52.8, 52.7, 52.3 tok/s. DFlash2 + cache 2048 MiB ran out of
GPU memory (CUDA OOM at load/first request), so the 1024 MiB size is used for the DFlash2 comparison.

## 3. Depth sweep 1-7, no cache (mean decode tok/s)
| depth | code | prose | JSON | math |
|---|---|---|---|---|
| 1 | 51.7 | 40.2 | 41.5 | 45.6 |
| 2 | 42.8 | 35.4 | 47.6 | 48.2 |
| 3 | 38.7 | 33.4 | 39.7 | 43.6 |
| 4 | 34.1 | 31.1 | 28.2 | 43.6 |
| 5 | 31.1 | 24.6 | 26.3 | 42.0 |
| 6 | 36.4 | 25.0 | 28.5 | 32.9 |
| 7 | 23.4 | 23.6 | 24.8 | 33.8 |
Depth 3 with the cache (above): best depth measured with the cache is 3 (depths 4-7 not run with the cache).

## 4. Cause of the lack of speedup (no cache)
Break-even condition, from measured numbers: a block of drafted positions costs R plain-token times, where
R = (block time) / (plain token time). Speculation pays only when committed tokens per block exceed R.
Measured R (no cache): 1.3 at depth 1, 2.0-2.3 at depth 3, 2.4-3.8 at depth 4-7. So the block cost grows with
depth: draft plus verification of more positions.
Committed tokens per block = accepted + 1 (the target's own token). Measured at depth 3: 1.8-2.7.
Break-even accepted length at depth 3 without the cache is 1.2-1.3; it is met only on code and math, and
not on prose and JSON. That matches the table: DFlash2 is at or below plain on prose and JSON.

Attribution (measured where possible):
- **Low acceptance:** yes, on prose (26% at depth 3) and JSON (39%). Acceptance falls with depth.
- **Expensive verification / draft overhead:** yes. The block cost R rises from 1.3 to 3.8 as depth goes 1 to 7.
  Split of draft time vs verification time: NOT measured (needs a profile; see section 7).
- **Memory traffic:** yes, see section 5.
- **Memory pressure:** yes. Speculation plus a 2 GB cache OOMs. The draft adds about 0.7 GB of VRAM
  (peak 5.8 GB without cache vs 5.1 GB plain; peak 6.8 GB with the 1 GB cache).
- **Synchronization / rollback:** NOT measured here (needs a profile).

## 5. Expert reuse and PCIe traffic (routing trace, `LLAMA_MOE_CACHE_TRACE`)
Traces: one run each, prose prompt, 128 tokens, 1024 MiB cache, 24 CPU-resident layers (`results/raw/moe_trace/`).
The trace disables the in-graph cache lookup, so these runs are for counting, not speed.
- A DFlash2 depth-3 verification block selects 32 experts per layer (4 positions x 8). It loads 19.7 unique
  experts per layer: reuse 1.63x within a block. A single decode token selects 8 unique (reuse 1.00x).
- Expert reuse across positions does happen, and the cache exploits it. But a block commits only about 2.3 tokens.
- Simulated expert upload (LRU model, 62 slots per CPU layer, 0.6875 MiB per expert, not engine-reported):
  plain 26.6 MiB per committed token; DFlash2 depth 3 37.6 MiB per committed token (+41%).
  At 12.93 GB/s that is about 2.0 ms vs 2.8 ms per committed token of PCIe time, if uploads sit on the critical path.
- Simulated hit rate: plain decode 79.7%; DFlash2 verification blocks 83.3%. Hit rates are a model, not engine data.
- The engine does not report cache hits or uploads, so these numbers are simulated from the trace.

## 6. Correctness (outputs compared with plain decoding WITHOUT the cache)
- The cache alone changes the output: plain + cache 1024 differs from plain at character 1 (code), 225 (prose),
  3 (JSON), 185 (math). The cache changes the target's numerics; this is not speculation.
- DFlash2 without the cache differs from plain (see the earlier greedy checks).
- DFlash2 + cache 1024, depth 3: differs from plain on code (character 1), prose (225), JSON (32); identical on math.
- Consequence: any cache or DFlash2 claim must be measured against the matching reference (plain with the same
  cache), and the divergence must be reported. Exact agreement with plain decoding is not a valid bar for the cache.
- Acceptance also depends on the configuration: code depth 2 accepted 1.06 per block without the cache and 1.42 with it.

## 7. What is needed for 80, 100 and 120 tok/s (from measured block times, DFlash2 depth 3 + cache 1024)
Current block time (committed tokens / measured tok/s): code 41.0 ms (2.60 committed), prose 40.1 ms (2.28),
JSON 43.1 ms (2.73), math 41.1 ms (2.73). Plain token with the cache: about 20 ms.
Same acceptance, block time must fall to:
- 80 tok/s: 32.5 ms (code, -21%), 28.5 ms (prose, -29%), 34.2 ms (JSON, -21%), 34.1 ms (math, -17%)
- 100 tok/s: 26.0 ms (code, -37%), 22.8 ms (prose, -43%), 27.3 ms (JSON, -37%), 27.3 ms (math, -34%)
- 120 tok/s: 21.7 ms (code, -47%), 19.0 ms (prose, -53%), 22.8 ms (JSON, -47%), 22.7 ms (math, -45%)
Or, same block time, committed tokens per block must rise to about 3.3 (80), 4.1 (100), 4.9 (120) from about 2.6.
These are arithmetic on measured numbers. Which of draft, verification, sync or rollback costs the block time is NOT
yet measured, so the block-time cut is not yet assigned to a component.

## 8. Not measured / limits
- Draft vs verification latency, sync and rollback overhead: need an Nsight Systems trace of DFlash2 + cache (the earlier
  profile covered only ordinary decode).
- Real cache hit rate and PCIe bytes: the engine does not report them; the trace-based numbers are a simulation.
- RAM use per configuration: not logged (the logger records GPU only).
- Depths 4-7 with the cache: not run.
- Speed noise: the same configuration varied by up to 10 tok/s between requests (e.g. depth 2 code 38.5-45.0),
  so differences under about 5 tok/s are not meaningful at 3 requests.
