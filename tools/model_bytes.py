#!/usr/bin/env python3
"""GGUF accounting for the roofline baseline: bytes by tensor group, active params,
FLOPs/token and decode bytes/token, read directly from the GGUF files.

Writes results/model_bytes.json and prints tables.

Conventions (from the task spec):
  - routed experts  = tensors named *_exps        (only n_expert_used of n_expert are active)
  - shared experts  = *_shexp                      (always active)
  - attention       = attn_* and ssm_* / indexer / attn_qkv_gate (linear attention)
  - n-gram table    = per_layer_token_embd          (a row lookup, not a matmul)
  - token emb/out   = token_embd (lookup), output (matmul, always active)
  - MTP head        = nextn.*                      (not in the normal decode path, excluded)
  - other           = hc_* hyper-connections, ple_* per-layer-input projections,
                      ffn_gate_inp router, norms, the rest

FLOPs/token = 2 x active matmul params, where active = non-routed matmul weights
              + (n_used / n_expert) x routed-expert params.
              Lookups (token_embd, per_layer_token_embd) and the MTP head are excluded.
bytes/token = the same active weights at stored size, split into:
    gpu_bytes = active weights resident on the GPU
    cpu_bytes = active routed-expert bytes in system RAM
With -ncmoe N, the routed experts of the first N layers live in RAM (llama.cpp convention),
so cpu_bytes covers layers [0, N). --cpu-moe is -ncmoe with N = block_count (all layers).

Usage:
    .venv/bin/python tools/model_bytes.py --ncmoe 41 24
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import gguf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOB = str(ROOT / "models/UD-IQ1_S/*.gguf")
LOOKUP = {"token_embd.weight", "per_layer_token_embd.weight"}


def group_of(name: str) -> str:
    if name.startswith("per_layer_token_embd"):
        return "ngram_table"
    if name.startswith("token_embd") or name.startswith("output.") or name.startswith("output_hc"):
        return "token_emb_output" if name.startswith("token_embd") or name == "output.weight" else "other"
    if ".nextn." in name:
        return "mtp_head"
    if "_exps" in name:
        return "routed_experts"
    if "_shexp" in name:
        return "shared_experts"
    if re.search(r"\.(attn_|ssm_|indexer\.)", name):
        return "attention_linear"
    return "other"


def read_meta(path: str) -> dict:
    r = gguf.GGUFReader(path)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    def field(key):
        f = r.fields.get(f"{arch}.{key}")
        return int(f.parts[f.data[0]][0]) if f is not None else None
    return {
        "architecture": arch,
        "block_count": field("block_count"),
        "nextn_predict_layers": field("nextn_predict_layers") or 0,
        "n_expert": field("expert_count"),
        "n_expert_used": field("expert_used_count"),
        "embedding_length": field("embedding_length"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", default=DEFAULT_GLOB, help="GGUF shard glob")
    ap.add_argument("--ncmoe", type=int, nargs="+", default=None,
                    help="values of -ncmoe to account for (default: block_count = --cpu-moe)")
    ap.add_argument("--out", default=str(ROOT / "results/model_bytes.json"))
    args = ap.parse_args()

    shards = sorted(glob.glob(args.glob))
    if not shards:
        raise SystemExit(f"no GGUF shards match {args.glob}")
    meta = read_meta(shards[0])
    n_layers, n_exp, n_used = meta["block_count"], meta["n_expert"], meta["n_expert_used"]
    # The trailing nextn (MTP) block is not run by the decoder; llama.cpp reports its tensors as
    # "unused" and creates no buffers for them. Decode uses blocks [0, decoder_layers).
    decoder_layers = n_layers - meta["nextn_predict_layers"]
    meta["decoder_layers"] = decoder_layers
    ncmoe_values = args.ncmoe or [decoder_layers]

    groups = defaultdict(lambda: {"bytes": 0, "params": 0, "tensors": 0})
    # per-layer routed-expert bytes/params, for the -ncmoe split
    routed_layer_bytes = defaultdict(int)
    routed_layer_params = defaultdict(int)
    # active (per decode token) matmul weights
    active_fixed_bytes = 0      # non-routed matmul weights, always active
    active_fixed_params = 0
    total_bytes = 0
    total_params = 0
    lookup_bytes = 0
    mtp_bytes = 0

    for shard in shards:
        for t in gguf.GGUFReader(shard).tensors:
            name = t.name
            params = 1
            for d in t.shape:
                params *= int(d)
            nbytes = int(t.n_bytes)
            g = group_of(name)
            m_blk = re.search(r"blk\.(\d+)\.", name)
            if m_blk and int(m_blk.group(1)) >= decoder_layers:
                g = "mtp_block"          # whole nextn block: not on the decode path
            groups[g]["bytes"] += nbytes
            groups[g]["params"] += params
            groups[g]["tensors"] += 1
            total_bytes += nbytes
            total_params += params

            if name in LOOKUP or name.startswith("per_layer_token_embd"):
                lookup_bytes += nbytes
                continue
            if g == "mtp_block":
                mtp_bytes += nbytes
                continue
            if len(t.shape) < 2:          # norms, biases, ssm_a, ssm_dt.bias: negligible, not matmuls
                continue
            if g == "routed_experts":
                m = re.search(r"blk\.(\d+)\.", name)
                layer = int(m.group(1))
                routed_layer_bytes[layer] += nbytes
                routed_layer_params[layer] += params
            else:
                active_fixed_bytes += nbytes
                active_fixed_params += params

    frac = n_used / n_exp
    routed_bytes_all = sum(routed_layer_bytes.values())
    routed_params_all = sum(routed_layer_params.values())
    active_routed_bytes = routed_bytes_all * frac
    active_routed_params = routed_params_all * frac
    active_params = active_fixed_params + active_routed_params
    active_bytes = active_fixed_bytes + active_routed_bytes
    flops_per_token = 2 * active_params

    splits = {}
    for requested in ncmoe_values:
        n = min(max(requested, 0), decoder_layers)   # -ncmoe above decoder_layers is the same as all of them
        cpu_bytes = sum(routed_layer_bytes[l] * frac for l in range(n))
        gpu_bytes = active_bytes - cpu_bytes
        splits[str(requested)] = {
            "ncmoe": requested,
            "decoder_layers_on_cpu": n,
            "gpu_bytes_per_token": int(gpu_bytes),
            "cpu_bytes_per_token": int(cpu_bytes),
            "gpu_gib_per_token": gpu_bytes / 2**30,
            "cpu_gib_per_token": cpu_bytes / 2**30,
            "routed_experts_on_cpu_gib": sum(routed_layer_bytes[l] for l in range(n)) / 2**30,
        }

    result = {
        "tool": "tools/model_bytes.py",
        "shards": [Path(s).name for s in shards],
        "meta": meta,
        "total_bytes": total_bytes,
        "total_gib": total_bytes / 2**30,
        "total_params": total_params,
        "groups": {
            g: {"bytes": v["bytes"], "gib": v["bytes"] / 2**30, "params": v["params"], "tensors": v["tensors"]}
            for g, v in sorted(groups.items(), key=lambda kv: -kv[1]["bytes"])
        },
        "lookup_bytes_excluded": lookup_bytes,
        "mtp_bytes_excluded": mtp_bytes,
        "active_per_token": {
            "params": active_params,
            "params_fixed": active_fixed_params,
            "params_routed": active_routed_params,
            "bytes": active_bytes,
            "gib": active_bytes / 2**30,
            "routed_fraction": frac,
        },
        "flops_per_token": flops_per_token,
        "gflop_per_token": flops_per_token / 1e9,
        "bytes_per_token_by_ncmoe": splits,
        "notes": [
            "Active bytes use stored (quantised) sizes; the IQ1 experts are ~1.8 bpw in the stored file.",
            "Lookups (token_embd, per_layer_token_embd) excluded from FLOPs and bytes per token.",
            "MTP head (nextn.*) excluded: not used in the normal decode path.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")

    print(f"architecture={meta['architecture']} layers={n_layers} experts={n_exp} used={n_used}")
    print(f"\n{'group':<18}{'tensors':>8}{'GiB':>10}{'Mparams':>12}")
    for g, v in result["groups"].items():
        print(f"{g:<18}{v['tensors']:>8}{v['gib']:>10.3f}{v['params']/1e6:>12.1f}")
    print(f"{'TOTAL':<18}{'':>8}{total_bytes/2**30:>10.3f}{total_params/1e6:>12.1f}")
    print(f"\nactive per token: {active_params/1e6:.1f} M params "
          f"({active_fixed_params/1e6:.1f} fixed + {active_routed_params/1e6:.1f} routed), "
          f"{active_bytes/2**30:.3f} GiB stored")
    print(f"FLOPs/token = 2 x active = {flops_per_token/1e9:.3f} GFLOP")
    print(f"\n{'ncmoe':>6}{'gpu GiB/tok':>14}{'cpu GiB/tok':>14}{'experts in RAM GiB':>22}")
    for k, s in splits.items():
        print(f"{s['ncmoe']:>6}{s['gpu_gib_per_token']:>14.4f}{s['cpu_gib_per_token']:>14.4f}"
              f"{s['routed_experts_on_cpu_gib']:>22.3f}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
