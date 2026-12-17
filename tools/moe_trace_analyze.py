#!/usr/bin/env python3
"""Analyze an MoE cache routing trace (LLAMA_MOE_CACHE_TRACE, format "MCT1").

Reports, per trace:
- lookups split into decode-sized (<= 8 tokens: single token or a verification block) and prompt chunks;
- expert selections per decode token and per block, unique experts per layer per block, reuse ratio;
- a SIMULATED per-layer LRU cache hit rate and PCIe bytes per committed token. The engine does not report
  hits; the slot count is an estimate (1024 MiB split over the CPU-resident layers at 0.6875 MiB per expert).
  Treat hit rates here as a model of the cache, not a measurement of the engine's cache.

Usage: .venv/bin/python tools/moe_trace_analyze.py <trace.bin> <committed_tokens> <cache_mib> <n_cpu_layers> [plain_trace.bin]
"""
import struct
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

EXPERT_MIB = 176.0 / 256.0          # routed experts per layer ~176 MiB, 256 experts (results/BASELINE.md)


def read_header(f):
    assert f.read(4) == b"MCT1", "not an MCT1 trace"
    n_layers, n_used, n_groups = struct.unpack("<III", f.read(12))
    for _ in range(n_groups):
        gid, n_expert, n_gl = struct.unpack("<III", f.read(12))
        f.read(4 * n_gl)                    # layer ids of the group
        f.read(8 + 8 + 8 + 8 + 8)           # split, split_sum, host_bytes, dev host_bytes, alignment
        (n_ref,) = struct.unpack("<I", f.read(4))
        f.read(8 * n_ref)                   # strides
    return n_layers, n_used


def records(path):
    with open(path, "rb") as f:
        n_layers, n_used = read_header(f)
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            il, nt, nid = struct.unpack("<iii", hdr)
            ids = struct.unpack(f"<{nid}i", f.read(4 * nid))
            yield il, nt, ids
    # n_layers, n_used returned via attribute below


def main() -> int:
    path = Path(sys.argv[1])
    committed = int(sys.argv[2])
    cache_mib = float(sys.argv[3])
    n_cpu_layers = int(sys.argv[4])
    slots_per_layer = max(1, int(cache_mib / EXPERT_MIB / n_cpu_layers))
    # prompt-processing records: the same prompt gives the same records in every run. Count them from the
    # plain trace (its generation is 1-token lookups) and skip them in each run (argv[5] = plain trace).
    skip = 0
    if len(sys.argv) > 5:
        for il, n_used, ids in records(Path(sys.argv[5])):
            if len(ids) // n_used == 1:
                break
            skip += 1

    with open(path, "rb") as f:
        read_header(f)
    per_layer_lru = defaultdict(OrderedDict)
    stats = defaultdict(lambda: {"blocks": 0, "tokens": 0, "selections": 0, "unique_sum": 0,
                                 "hits": 0, "misses": 0})
    prompt = {"tokens": 0, "lookups": 0}
    started = False   # records before the first generated (1-token) lookup are prompt processing
    for idx, (il, n_used, ids) in enumerate(records(path)):
        if idx < skip:
            prompt["lookups"] += 1
            prompt["tokens"] += len(ids) // n_used
            continue
        # rec[1] is experts per token (n_expert_used); the number of tokens in the lookup is len(ids) / n_used
        nt = len(ids) // n_used
        if nt > 8:
            prompt["tokens"] += nt
            prompt["lookups"] += 1
            continue
        if nt == 1:
            started = True
        kind = "decode_1tok" if nt == 1 else f"verify_{nt}tok"
        s = stats[kind]
        s["blocks"] += 1
        s["tokens"] += nt
        s["selections"] += len(ids)
        s["unique_sum"] += len(set(ids))
        lru = per_layer_lru[il]
        for e in ids:
            if e in lru:
                s["hits"] += 1
                lru.move_to_end(e)
            else:
                s["misses"] += 1
                lru[e] = True
                if len(lru) > slots_per_layer:
                    lru.popitem(last=False)

    print(f"trace: {path.name}  slots/layer (simulated) = {slots_per_layer}  committed tokens = {committed}")
    print(f"prompt-processing lookups excluded: {prompt['lookups']} covering {prompt['tokens']} tokens")
    total_miss = 0
    for kind, s in sorted(stats.items()):
        sel_per_tok = s["selections"] / s["tokens"]
        uniq_per_blk = s["unique_sum"] / s["blocks"]
        reuse = s["selections"] / s["unique_sum"]
        hit = 100.0 * s["hits"] / (s["hits"] + s["misses"])
        total_miss += s["misses"]
        print(f"{kind:12s} blocks={s['blocks']:5d} tokens={s['tokens']:5d} selections/token={sel_per_tok:6.1f} "
              f"unique/layer/block={uniq_per_blk:6.2f} reuse={reuse:5.2f}x  simulated hit={hit:5.1f}%")
    miss_mib = total_miss * EXPERT_MIB
    print(f"simulated misses total={total_miss}  upload per committed token = "
          f"{miss_mib / committed:.2f} MiB  (x {1000/committed:.1f} ms of PCIe at 12.93 GB/s = "
          f"{miss_mib/committed/1024/12.93*1000:.2f} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
