#!/usr/bin/env python3
"""Write two copies of the DFlash2 draft GGUF for the M-RoPE test. The original file is never modified.

  A  : adds dflash.rope.dimension_sections = [11, 11, 10, 0] (the target's sections). Metadata only.
  C0 : adds a rope_freqs.weight tensor of 64 ones. The engine's M-RoPE fallback is skipped when this
       tensor exists, so the draft keeps plain NeoX rotation over its own 128 dims.

Writes models/dflash2/mrope_test/draft_A_sections.gguf and draft_C0_ropefreqs.gguf, then reads each
back and checks that every original key and tensor is still present.
"""
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "dflash2" / "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
OUTDIR = ROOT / "models" / "dflash2" / "mrope_test"
SKIP = ("general.architecture", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count")


def field_value(f):
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        et = f.types[1]
        if et == GGUFValueType.STRING:
            return [bytes(f.parts[i]).decode("utf-8") for i in f.data], et
        return [(f.parts[i][0].item() if hasattr(f.parts[i][0], "item") else f.parts[i][0]) for i in f.data], et
    if t == GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8"), t
    v = f.parts[f.data[0]][0]
    return (v.item() if hasattr(v, "item") else v), t


def write(out: Path, extra_kv=None, extra_tensors=None):
    r = GGUFReader(str(SRC))
    w = GGUFWriter(str(out), arch="dflash", endianess=r.endianess)
    for key, f in r.fields.items():
        if key in SKIP:
            continue
        vt = f.types[0]
        if vt == GGUFValueType.ARRAY:
            w.add_key_value(key, f.contents(), GGUFValueType.ARRAY, sub_type=f.types[1])
        else:
            w.add_key_value(key, f.contents(), vt)
    for key, vals in (extra_kv or {}).items():
        w.add_array(key, vals)
    for t in r.tensors:
        w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
    for name, arr in (extra_tensors or {}).items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def check(out: Path):
    src = GGUFReader(str(SRC))
    dst = GGUFReader(str(out))
    src_keys = {k for k in src.fields if k not in SKIP}
    dst_keys = {k for k in dst.fields if k not in SKIP}
    src_t = {t.name for t in src.tensors}
    dst_t = {t.name for t in dst.tensors}
    print(f"{out.name}: kv kept={src_keys <= dst_keys} added_kv={sorted(dst_keys - src_keys)} "
          f"tensors kept={src_t <= dst_t} added_tensors={sorted(dst_t - src_t)} n_tensors={len(dst.tensors)}")


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    a = OUTDIR / "draft_A_sections.gguf"
    c0 = OUTDIR / "draft_C0_ropefreqs.gguf"
    write(a, extra_kv={"dflash.rope.dimension_sections": [11, 11, 10, 0]})
    check(a)
    write(c0, extra_tensors={"rope_freqs.weight": np.ones(64, dtype=np.float32)})
    check(c0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
