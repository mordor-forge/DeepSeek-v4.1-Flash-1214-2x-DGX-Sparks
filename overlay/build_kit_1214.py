#!/usr/bin/env python3
"""Extract all 43 vision routing bias tensors (gate.bias_vl) from DeepSeek-V4.1-Flash-1214."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path


def extract_gate_bias_vl(release_dir: Path, out_path: Path) -> tuple[int, str]:
    idx = json.loads((release_dir / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(k for k in idx if k.endswith(".gate.bias_vl"))
    assert len(keys) == 43, f"Expected 43 gate.bias_vl tensors, found {len(keys)}"

    by_shard: dict[str, list[str]] = {}
    for k in keys:
        by_shard.setdefault(idx[k], []).append(k)

    hdr_out: dict[str, object] = {"__metadata__": {"source": "DeepSeek-V4.1-Flash-1214 gate.bias_vl"}}
    payload = bytearray()
    for shard_name, skeys in sorted(by_shard.items()):
        with (release_dir / shard_name).open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            for k in skeys:
                meta = hdr[k]
                lo, hi = meta["data_offsets"]
                f.seek(base + lo)
                raw = f.read(hi - lo)
                out_lo = len(payload)
                payload.extend(raw)
                hdr_out[k] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [out_lo, len(payload)]}

    hb = json.dumps(hdr_out, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part")
    with part.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return len(keys), sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    n, sha = extract_gate_bias_vl(args.release_dir, args.out)
    print(f"Wrote {n} gate.bias_vl tensors -> {args.out} (sha256={sha[:16]})")


if __name__ == "__main__":
    main()
