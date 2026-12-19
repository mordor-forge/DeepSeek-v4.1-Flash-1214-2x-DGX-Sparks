#!/usr/bin/env python3
"""Create a TensorFold-ready mixed-pack overlay from Mia-AiLab 1214 EXL3 v3.

Pure Python stdlib (zero numpy/torch dependency) so it runs directly on DGX Spark.
Non-destructive: hardlinks the 34 untouched safetensors shards and rewrites only
the 7 shards carrying:
  - 2 row-split engram.wkv linears (dropped F16 .weight -> replaced by EXL3 K=5 shard):
      layers.{1,14}.engram.wkv.{trellis,suh,svh,mul1}
  - 11 whole replicated float linears converted F16 -> BF16 (0024-mixed-pack.patch):
      layers.{2,8,14}.attn.compressor.wgate.weight
      layers.{2,8,14,20}.attn.compressor.wkv.weight
      layers.{2,8,14,20}.attn.indexer.wk.weight
  - 2 Markov head tensors renamed for TensorFold dsv41 plan.zig:
      mtp.2.markov_head.markov_w1.weight -> mtp.2.markov_head.embed.weight
      mtp.2.markov_head.markov_w2.weight -> mtp.2.markov_head.head.weight
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path

DROP_KEYS = {
    "layers.1.engram.wkv.weight",
    "layers.14.engram.wkv.weight",
}

F16_TO_BF16_KEYS = {
    "layers.2.attn.compressor.wgate.weight",
    "layers.8.attn.compressor.wgate.weight",
    "layers.14.attn.compressor.wgate.weight",
    "layers.2.attn.compressor.wkv.weight",
    "layers.8.attn.compressor.wkv.weight",
    "layers.14.attn.compressor.wkv.weight",
    "layers.20.attn.compressor.wkv.weight",
    "layers.2.attn.indexer.wk.weight",
    "layers.8.attn.indexer.wk.weight",
    "layers.14.attn.indexer.wk.weight",
    "layers.20.attn.indexer.wk.weight",
}

RENAME_KEYS = {
    "mtp.2.markov_head.markov_w1.weight": "mtp.2.markov_head.embed.weight",
    "mtp.2.markov_head.markov_w2.weight": "mtp.2.markov_head.head.weight",
}

_F16_TO_BF16_LUT: list[int] | None = None


def _get_lut() -> list[int]:
    global _F16_TO_BF16_LUT
    if _F16_TO_BF16_LUT is None:
        lut = [0] * 65536
        for h in range(65536):
            val = struct.unpack("<e", struct.pack("<H", h))[0]
            if math.isnan(val):
                lut[h] = 0x7FC0
            else:
                u32 = struct.unpack("<I", struct.pack("<f", val))[0]
                bias = 0x7FFF + ((u32 >> 16) & 1)
                lut[h] = (u32 + bias) >> 16
        assert lut[0x3C00] == 0x3F80 and lut[0xC000] == 0xC000
        _F16_TO_BF16_LUT = lut
    return _F16_TO_BF16_LUT


def f16_bytes_to_bf16_bytes(raw: bytes) -> bytes:
    lut = _get_lut()
    src = array.array("H")
    src.frombytes(raw)
    out = array.array("H", (lut[x] for x in src))
    return out.tobytes()


def rewrite_shard(src_path: Path, dst_path: Path) -> tuple[dict[str, str], list[str]]:
    t0 = time.monotonic()
    with src_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        new_hdr: dict[str, object] = {}
        if "__metadata__" in hdr:
            new_hdr["__metadata__"] = hdr["__metadata__"]

        entries = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
        entries.sort(key=lambda kv: kv[1]["data_offsets"][0])

        out_offsets = []
        cur = 0
        key_renames: dict[str, str] = {}
        dropped: list[str] = []
        for k, meta in entries:
            if k in DROP_KEYS:
                dropped.append(k)
                continue
            out_k = RENAME_KEYS.get(k, k)
            if out_k != k:
                key_renames[k] = out_k
            lo, hi = meta["data_offsets"]
            nbytes = hi - lo
            out_dt = "BF16" if k in F16_TO_BF16_KEYS else meta["dtype"]
            if k in F16_TO_BF16_KEYS:
                assert meta["dtype"] == "F16", f"{k}: expected F16, got {meta}"
            new_hdr[out_k] = {"dtype": out_dt, "shape": meta["shape"], "data_offsets": [cur, cur + nbytes]}
            out_offsets.append((k, out_k, lo, nbytes))
            cur += nbytes

        hb = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((8 - len(hb) % 8) % 8)

        part = dst_path.with_name(dst_path.name + ".part")
        with part.open("wb") as out:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            for k, _out_k, lo, nbytes in out_offsets:
                f.seek(base + lo)
                if k in F16_TO_BF16_KEYS:
                    out.write(f16_bytes_to_bf16_bytes(f.read(nbytes)))
                else:
                    rem = nbytes
                    while rem > 0:
                        chunk = f.read(min(rem, 32 << 20))
                        if not chunk:
                            raise EOFError(f"Short read on {src_path} {k}")
                        out.write(chunk)
                        rem -= len(chunk)
            out.flush()
            os.fsync(out.fileno())
        os.replace(part, dst_path)
    print(f"Rewrote {dst_path.name} ({cur / 1024**3:.2f} GiB, dropped={dropped}, renamed={key_renames}) in {time.monotonic()-t0:.1f}s", flush=True)
    return key_renames, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="Mia-AiLab 1214 EXL3 v3 snapshot directory")
    ap.add_argument("--engram-wkv", type=Path, required=True, help="EXL3 K=5 engram.wkv safetensors file")
    ap.add_argument("--dst", type=Path, required=True, help="Output TensorFold overlay directory")
    ap.add_argument("--chat-template", type=Path, default=None, help="Optional TensorFold-compatible chat_template.jinja")
    args = ap.parse_args()

    assert (args.src / "model.safetensors.index.json").is_file()
    assert args.engram_wkv.is_file(), f"Missing {args.engram_wkv}"
    idx = json.loads((args.src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    for sh in shards:
        assert (args.src / sh).is_file(), f"Missing shard {args.src / sh}"

    if args.dst.exists():
        shutil.rmtree(args.dst)
    args.dst.mkdir(parents=True, exist_ok=True)

    skip = {"model.safetensors.index.json"}
    for item in args.src.iterdir():
        if item.name in skip or item.name.endswith((".safetensors", ".part", ".log", ".pid")):
            continue
        dst_item = args.dst / item.name
        if item.is_dir():
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)

    if args.chat_template is not None:
        assert args.chat_template.is_file(), f"Missing chat template {args.chat_template}"
        shutil.copy2(args.chat_template, args.dst / "chat_template.jinja")

    touched = {wm[k] for k in (DROP_KEYS | F16_TO_BF16_KEYS | set(RENAME_KEYS))}
    print(f"Overlaying {len(shards)} shards ({len(touched)} rewritten, {len(shards) - len(touched)} hardlinked)...", flush=True)

    new_wm = dict(wm)
    for sh in shards:
        if sh in touched:
            renames, dropped = rewrite_shard(args.src / sh, args.dst / sh)
            for dk in dropped:
                new_wm.pop(dk, None)
            for old_k, new_k in renames.items():
                new_wm[new_k] = new_wm.pop(old_k)
        else:
            os.link(args.src / sh, args.dst / sh)

    eng_shard_name = "model-00042-of-00042-engram-wkv.safetensors"
    try:
        os.link(args.engram_wkv, args.dst / eng_shard_name)
    except OSError:
        shutil.copy2(args.engram_wkv, args.dst / eng_shard_name)
    with args.engram_wkv.open("rb") as f:
        eh = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    for k in eh:
        if k != "__metadata__":
            new_wm[k] = eng_shard_name

    new_idx = dict(idx)
    new_idx["weight_map"] = new_wm
    (args.dst / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")
    print(f"Overlay ready at {args.dst}: {len(new_wm)} tensors across {len(set(new_wm.values()))} shards", flush=True)


if __name__ == "__main__":
    main()
