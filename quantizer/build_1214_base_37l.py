#!/usr/bin/env python3
"""Stage 3: Build 37 DeepSeek-V4.1-Flash-1214 Direct-FP8 .fp8.tffpw base shards (L00-19, L23-39).

Exact 385-expert fused Direct-FP8 layout (72.36-73.0 GiB/rank):
  - 7 pure 3.0b layers (L18, L19, L35-39): routed gu=3b, dn=3b (m[0]=3, m[11]=0) + 5b shared @384
  - 30 2.33b layers (L00-17, L23-34): routed gu=2b, dn=3b (m[0]=2, m[11]=3) + 5b shared @384
  - Encodes routed w2 (3b) via libencode_r33.so + fused shared expert e=384 (5b, 29.35 dB) via append_shared.
  - Zeroed w1/w3 slots are filled in-place by Stage 5 (build_1214_r60_37l.py).
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import mmap
import os
import statistics
import struct
import subprocess
import time
from pathlib import Path

HDR = struct.Struct("<8I6Q4Q32s")
META = struct.Struct("<II3Q3I3f2I")
MAGIC_TFPW = 0x57504654
VER = 3
ALIGN = 16384
H, I, E = 5120, 1152, 384
N = H * I
NS = N // 16384

EXPECT_RAW_ROUTED_BYTES = E * 3 * (N // 2 + N // 32)
EXPECT_RAW_TOTAL_BYTES = EXPECT_RAW_ROUTED_BYTES + 3 * (N + N // 1024)
EXPECT_FP8_TBL_SHA = "ef5441e9a8b9b644635b5f969c49fb7f545fc12b6703056ee7e87116389cdc7f"
EXPECT_V3_TBL_SHA = "18f891cf5dd8ad551eff1cf04c8723599bfa62d3aa535f25e29fa44c7ee718c8"

PURE_3B_LAYERS = {18, 19, 35, 36, 37, 38, 39}
FULL_ISO_LAYERS = {2, 12, 30}
LAYERS_37 = [39, 0] + [l for l in (list(range(1, 20)) + list(range(23, 39))) if l not in (39, 0)]


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


class MmapSafetensors:
    def __init__(self, path: Path) -> None:
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        hlen = struct.unpack_from("<Q", self.mm, 0)[0]
        self.base = 8 + hlen
        self.hdr = json.loads(self.mm[8 : 8 + hlen])

    def close(self) -> None:
        self.mm.close()
        self.f.close()

    def get_bytes(self, name: str, expect_dtype: str, expect_shape: tuple[int, int]) -> bytes:
        info = self.hdr[name]
        if info["dtype"] != expect_dtype or tuple(info["shape"]) != expect_shape:
            raise ValueError(f"{name}: got {info['dtype']} {info['shape']}, expected {expect_dtype} {expect_shape}")
        lo, hi = info["data_offsets"]
        return self.mm[self.base + lo : self.base + hi]


def load_lib(lib_path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(lib_path))
    lib.r33_enc_create.argtypes = [ct.c_char_p]
    lib.r33_enc_create.restype = ct.c_void_p
    lib.r33_enc_destroy.argtypes = [ct.c_void_p]
    lib.r33_enc_destroy.restype = None
    lib.r33_enc_upload_mxfp4.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_uint32, ct.c_uint32]
    lib.r33_enc_upload_mxfp4.restype = ct.c_int
    lib.r33_enc_slice.argtypes = [
        ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float),
    ]
    lib.r33_enc_slice.restype = ct.c_int
    return lib


def patch_meta_tag(path: Path, new_tag: str) -> None:
    tag_bytes = new_tag.encode("ascii")
    assert len(tag_bytes) <= 32
    with open(path, "r+b") as f:
        f.seek(HDR.size - 32)
        f.write(tag_bytes.ljust(32, b"\x00"))
        f.flush()
        os.fsync(f.fileno())


def validate_385_shard(path: Path, layer: int, gb: int, db: int, shared_bits: int) -> dict:
    expect_w = E * (2 * N * gb // 32 + N * db // 32) + 3 * (N * shared_bits // 32)
    expect_s = (E + 1) * 3 * NS
    off_meta = HDR.size
    off_sc = align_up(off_meta + (E + 1) * META.size)
    off_w = align_up(off_sc + expect_s * 2)
    expect_sz = align_up(off_w + expect_w * 4)

    sz = path.stat().st_size
    assert sz == expect_sz, f"{path}: size {sz} != {expect_sz}"
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            h = HDR.unpack_from(mm, 0)
            assert h[:8] == (MAGIC_TFPW, VER, layer, E + 1, 3 * (E + 1), H, I, 0)
            assert h[8] == EXPECT_RAW_TOTAL_BYTES and h[9] == expect_w and h[10] == expect_s
            assert h[11] == off_meta and h[12] == off_sc and h[13] == off_w and h[14:18] == (0, 0, 0, 0)
            expect_db_field = 0 if gb == db else db
            down_snrs = []
            for e in range(E):
                m = META.unpack_from(mm, h[11] + e * META.size)
                assert m[0] == gb and m[11] == expect_db_field and m[12] == 0
                down_snrs.append(float(m[10]))
            m_sh = META.unpack_from(mm, h[11] + E * META.size)
            assert m_sh[0] == shared_bits and m_sh[11] == 0 and m_sh[12] == 0
            lo_sh, hi_sh = (28.0, 31.0) if shared_bits == 5 else (22.0, 25.0)
            assert all(lo_sh < float(m_sh[8 + p]) < hi_sh for p in range(3))
            assert 16.5 < statistics.mean(down_snrs) < 18.5
            hdr_key = list(h)
            hdr_key[18] = b"\x00" * 32
            return {
                "bytes": sz,
                "header_key_hex": HDR.pack(*hdr_key).hex(),
                "down_3b_snr_mean": round(statistics.mean(down_snrs), 4),
                "shared_snr": [round(float(m_sh[8 + p]), 4) for p in range(3)],
            }
        finally:
            mm.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-dir", type=Path, required=True, help="Official 1214 FP8/MXFP4 release dir")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for 385-expert .fp8.tffpw shards")
    ap.add_argument("--tables-fp8", type=Path, required=True, help="Path to pw_fp8_tables.bin")
    ap.add_argument("--tables-v3", type=Path, required=True, help="Path to pw_v3_tables.bin")
    ap.add_argument("--lib-r33", type=Path, required=True, help="Path to libencode_r33.so")
    ap.add_argument("--append-shared-bin", type=Path, required=True, help="Path to append_shared binary")
    ap.add_argument("--layers", type=str, default="", help="Comma-separated layer list (default: all 37)")
    ap.add_argument("--shared-bits", type=int, default=5)
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else LAYERS_37
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / ".ckpt_s3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    assert sha256_file(args.tables_fp8) == EXPECT_FP8_TBL_SHA
    assert sha256_file(args.tables_v3) == EXPECT_V3_TBL_SHA

    lib = load_lib(args.lib_r33)
    for layer in layers:
        done_file = ckpt_dir / f"L{layer:02d}.s3.done.json"
        if done_file.is_file():
            print(f"[L{layer:02d}] SKIP (cached)", flush=True)
            continue

        t0 = time.monotonic()
        gb = 3 if layer in PURE_3B_LAYERS else 2
        db = 3
        db_field = 0 if gb == db else db
        encode_full_iso = layer in FULL_ISO_LAYERS
        st_path = args.release_dir / f"model-{layer + 3:05d}-of-00048.safetensors"
        tmp384 = [args.out_dir / f"layer_{layer:02d}.rank{r}.tmp384.tffpw" for r in (0, 1)]
        out385 = [args.out_dir / f"layer_{layer:02d}.rank{r}.fp8.tffpw" for r in (0, 1)]

        ctx = lib.r33_enc_create(str(args.tables_fp8).encode())
        assert ctx
        projs = (
            (("w1", 0, 2 * I, H, gb), ("w3", 1, 2 * I, H, gb), ("w2", 2, H, 2 * I, db))
            if encode_full_iso
            else (("w2", 2, H, 2 * I, db),)
        )
        try:
            st = MmapSafetensors(st_path)
            try:
                metas = [[None] * E for _ in (0, 1)]
                total_w, total_s = [], []
                for r in (0, 1):
                    nw = ns = 0
                    for e in range(E):
                        m = [gb, e, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, db_field, 0]
                        for p, b in ((0, gb), (1, gb), (2, db)):
                            m[2 + p], m[5 + p] = nw, ns
                            nw += N * b // 32
                            ns += NS
                        metas[r][e] = m
                    total_w.append(nw)
                    total_s.append(ns)
                w_bufs = [bytearray(total_w[r] * 4) for r in (0, 1)]
                s_bufs = [bytearray(total_s[r] * 2) for r in (0, 1)]
                c_words = (ct.c_uint32 * (N * 4 // 32))()
                c_scales = (ct.c_uint16 * NS)()
                c_snr = ct.c_float(0.0)
                for e in range(E):
                    for pname, p, full_r, full_c, bits in projs:
                        pref = f"layers.{layer}.ffn.experts.{e}.{pname}"
                        w_raw = st.get_bytes(pref + ".weight", "I8", (full_r, full_c // 2))
                        s_raw = st.get_bytes(pref + ".scale", "F8_E8M0", (full_r, full_c // 32))
                        assert lib.r33_enc_upload_mxfp4(ctx, w_raw, s_raw, full_r, full_c) == 0
                        for r in (0, 1):
                            row_c, col_c, roff, coff = (H, I, 0, r * I) if p == 2 else (I, H, r * I, 0)
                            assert lib.r33_enc_slice(ctx, row_c, col_c, roff, coff, full_c, bits, c_words, c_scales, ct.byref(c_snr)) == 0
                            m = metas[r][e]
                            m[8 + p] = float(c_snr.value)
                            nw = N * bits // 32
                            w_bufs[r][m[2 + p] * 4 : (m[2 + p] + nw) * 4] = memoryview(c_words).cast("B")[: nw * 4]
                            s_bufs[r][m[5 + p] * 2 : (m[5 + p] + NS) * 2] = memoryview(c_scales).cast("B")[: NS * 2]
                for r in (0, 1):
                    off_meta = HDR.size
                    meta_bytes = E * META.size
                    off_sc = align_up(off_meta + meta_bytes)
                    off_w = align_up(off_sc + len(s_bufs[r]))
                    total_sz = align_up(off_w + len(w_bufs[r]))
                    tag = f"r60-1214 s3-384 tp2.r{r}".encode("ascii").ljust(32, b"\x00")
                    hdr_bytes = HDR.pack(
                        MAGIC_TFPW, VER, layer, E, 3 * E, H, I, 0,
                        EXPECT_RAW_ROUTED_BYTES, total_w[r], total_s[r],
                        off_meta, off_sc, off_w, 0, 0, 0, 0, tag,
                    )
                    part = tmp384[r].with_name(tmp384[r].name + ".part")
                    with open(part, "wb") as f:
                        f.write(hdr_bytes)
                        f.write(b"".join(META.pack(*m) for m in metas[r]))
                        f.write(b"\x00" * (off_sc - (off_meta + meta_bytes)))
                        f.write(s_bufs[r])
                        f.write(b"\x00" * (off_w - (off_sc + len(s_bufs[r]))))
                        f.write(w_bufs[r])
                        f.write(b"\x00" * (total_sz - (off_w + len(w_bufs[r]))))
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(part, tmp384[r])
            finally:
                st.close()
        finally:
            lib.r33_enc_destroy(ctx)

        ranks_info = {}
        for r in (0, 1):
            subprocess.run(
                [
                    str(args.append_shared_bin),
                    "--in", str(tmp384[r]),
                    "--shard", str(st_path),
                    "--layer", str(layer),
                    "--rank", str(r),
                    "--shared-bits", str(args.shared_bits),
                    "--tables", str(args.tables_v3),
                    "--out", str(out385[r]),
                ],
                check=True,
            )
            patch_meta_tag(out385[r], f"r60-1214 fp8 tp2.r{r}")
            info = validate_385_shard(out385[r], layer, gb, db, args.shared_bits)
            info["sha256"] = sha256_file(out385[r])
            ranks_info[f"rank{r}"] = info
            tmp384[r].unlink()

        assert ranks_info["rank0"]["header_key_hex"] == ranks_info["rank1"]["header_key_hex"]
        done_file.write_text(json.dumps({"layer": layer, "gb": gb, "db": db, "elapsed_s": round(time.monotonic() - t0, 1), "ranks": ranks_info}, indent=2) + "\n")
        print(f"[L{layer:02d}] DONE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
