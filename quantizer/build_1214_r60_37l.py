#!/usr/bin/env python3
"""Stage 5: Reference blk4 BEAM LDLQ w1/w3 encoder across 37 Direct-FP8 layers of DeepSeek-V4.1-Flash-1214.

Applies the causal sub-block BEAM LDLQ recipe onto Stage 3 base shards:
  - Full-rank 1214 Hessians: Hcal = 0.85 * trn(H50k) + 0.15 * trn(H_short)
  - Damping: 0.01 on L00-L19, 0.05 on L23-L39
  - Encoder: r60_beam_ldlq_v3.cu (exact per-coset top-4 candidates, blk4 causal sub-block LDLQ, alpha=1.00):
      * 7 pure 3.0b layers (L18-19, L35-39): BEAM=128, horizon=48
      * 30 2.33b layers (L00-17, L23-34): BEAM=64, horizon=32
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes as ct
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from fp8_codec import (
    EXPERT_META,
    EXPERTS,
    HEADER,
    SCALES,
    WORD_INCREMENT,
    SafetensorsView,
    build_grid3,
    decode_mxfp4,
    decode_r39,
    direct_tables,
    factor_block,
    h_sqnr,
    pack_symbols,
    rotate_any,
    tile_view,
)

PURE_3B_LAYERS = {18, 19, 35, 36, 37, 38, 39}
DEFAULT_LAYERS = [39, 38, 37, 36, 35, 19, 18] + [l for l in (list(range(0, 18)) + list(range(23, 35)))]


def trn(h_mat: np.ndarray) -> np.ndarray:
    return h_mat / (np.trace(h_mat) / h_mat.shape[0])


def prep_expert_cpu(src: SafetensorsView, e: int, alpha: float = 1.00):
    items = []
    for p_idx, pname in ((0, "w1"), (1, "w3")):
        w_full = decode_mxfp4(*src.packed(e, pname))
        for r in (0, 1):
            w_r = np.ascontiguousarray(w_full[r * 1152 : (r + 1) * 1152, :], dtype=np.float32)
            z_raw = rotate_any(w_r)
            rms = np.sqrt(np.mean(tile_view(z_raw).astype(np.float64) ** 2, axis=(2, 3)))
            sc_f16 = np.maximum(rms * alpha, 1e-6).astype(np.float16)
            sc_f32 = np.ascontiguousarray(sc_f16.astype(np.float32))
            items.append((p_idx, r, w_r if (e == 0 and p_idx == 0 and r == 0) else None, z_raw, sc_f16, sc_f32))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-dir", type=Path, required=True, help="Official 1214 FP8/MXFP4 release dir")
    ap.add_argument("--shards-dir", type=Path, required=True, help="Directory holding Stage 3 .fp8.tffpw shards (modified in place)")
    ap.add_argument("--h50k-dir", type=Path, required=True, help="Directory holding layer_XX_hx.f32 (H50k)")
    ap.add_argument("--hsh-dir", type=Path, required=True, help="Directory holding layer_XX_hx.f32 (H_short)")
    ap.add_argument("--tables-fp8", type=Path, required=True, help="Path to pw_fp8_tables.bin")
    ap.add_argument("--cuda-src", type=Path, default=Path(__file__).resolve().with_name("r60_beam_ldlq_v3.cu"))
    ap.add_argument("--lib-out", type=Path, default=Path("/tmp/libr60_beam_ldlq_v3.so"))
    ap.add_argument("--arch", type=str, default="sm_75")
    ap.add_argument("--layers", type=str, default="")
    ap.add_argument("--hsh-weight", type=float, default=0.15)
    ap.add_argument("--beam-k2", type=int, default=64)
    ap.add_argument("--horizon-k2", type=int, default=32)
    ap.add_argument("--beam-k3", type=int, default=128)
    ap.add_argument("--horizon-k3", type=int, default=48)
    args = ap.parse_args()

    target_layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else DEFAULT_LAYERS
    ckpt_dir = args.shards_dir / ".ckpt_r60"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["nvcc", "-O3", f"-arch={args.arch}", "--shared", "-Xcompiler", "-fPIC", str(args.cuda_src), "-o", str(args.lib_out)],
        check=True,
    )
    tables = direct_tables(args.tables_fp8.read_bytes())

    lib = ct.CDLL(str(args.lib_out))
    lib.r60_create.restype = ct.c_void_p
    lib.r60_destroy.argtypes = [ct.c_void_p]
    lib.r60_upload_table.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int]
    lib.r60_upload_table.restype = ct.c_char_p
    lib.r60_upload_grid3.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.r60_upload_grid3.restype = ct.c_char_p
    lib.r60_upload_factor.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.r60_upload_factor.restype = ct.c_char_p
    lib.r60_encode_v3.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 7
    lib.r60_encode_v3.restype = ct.c_char_p

    ctx = lib.r60_create()
    for b in (2, 3, 4):
        t = np.ascontiguousarray(tables[b], dtype=np.float32)
        assert not lib.r60_upload_table(ctx, b, t.ctypes.data, len(t))
    g3 = build_grid3(tables[3])
    assert not lib.r60_upload_grid3(ctx, g3.ctypes.data, g3.size)
    syms = np.empty((1152 // 16, 32, 5120 // 4), dtype=np.uint8)

    try:
        for idx_l, layer in enumerate(target_layers):
            done_file = ckpt_dir / f"L{layer:02d}.r60.done.json"
            if done_file.is_file():
                print(f"[L{layer:02d}] SKIP (cached)", flush=True)
                continue

            t_layer = time.monotonic()
            is_3b = layer in PURE_3B_LAYERS
            beam = args.beam_k3 if is_3b else args.beam_k2
            horizon = args.horizon_k3 if is_3b else args.horizon_k2
            damp = 0.01 if layer < 20 else 0.05
            w_sh = args.hsh_weight
            print(f"\n=== [{idx_l+1}/{len(target_layers)}] [L{layer:02d}] K={'3' if is_3b else '2'} B={beam} h={horizon} damp={damp} ===", flush=True)

            h50 = np.fromfile(args.h50k_dir / f"layer_{layer:02d}_hx.f32", dtype=np.float32).reshape(5120, 5120).astype(np.float64)
            h50 = 0.5 * (h50 + h50.T)
            hsh = np.fromfile(args.hsh_dir / f"layer_{layer:02d}_hx.f32", dtype=np.float32).reshape(5120, 5120).astype(np.float64)
            hsh = 0.5 * (hsh + hsh.T)
            hcal = (1.0 - w_sh) * trn(h50) + w_sh * trn(hsh) if w_sh > 0 else trn(h50)
            _, u4, _ = factor_block(hcal, damp, 4)
            assert not lib.r60_upload_factor(ctx, u4.ctypes.data, 5120)

            st_local = args.release_dir / f"model-{layer + 3:05d}-of-00048.safetensors"
            r0_local = args.shards_dir / f"layer_{layer:02d}.rank0.fp8.tffpw"
            r1_local = args.shards_dir / f"layer_{layer:02d}.rank1.fp8.tffpw"

            src = SafetensorsView(st_local, layer)
            fds = [os.open(str(r0_local), os.O_RDWR), os.open(str(r1_local), os.O_RDWR)]
            try:
                hdrs, metas = [], []
                for r in (0, 1):
                    hdr = HEADER.unpack(os.pread(fds[r], HEADER.size, 0))
                    hdrs.append(hdr)
                    assert hdr[3] == 385
                    metas.append(bytearray(os.pread(fds[r], 385 * EXPERT_META.size, hdr[11])))

                e0_metrics: dict[str, float | int] = {}
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fut_next = pool.submit(prep_expert_cpu, src, 0, 1.00)
                    for e in range(EXPERTS):
                        m_cur = EXPERT_META.unpack_from(metas[0], e * EXPERT_META.size)
                        gb = m_cur[0]
                        assert gb == (3 if is_3b else 2)
                        items = fut_next.result()
                        if e + 1 < EXPERTS:
                            fut_next = pool.submit(prep_expert_cpu, src, e + 1, 1.00)
                        for p_idx, r, w_r_chk, z_raw, sc_f16, sc_f32 in items:
                            err = lib.r60_encode_v3(
                                ctx, z_raw.ctypes.data, sc_f32.ctypes.data, None, syms.ctypes.data,
                                1152, 5120, gb, beam, horizon, 4, 1,
                            )
                            assert not err, f"L{layer} E{e} p{p_idx} r{r}: {err}"
                            words = np.ascontiguousarray(pack_symbols(syms, gb), dtype="<u4")
                            scales = np.ascontiguousarray(sc_f16, dtype="<f2")
                            if e == 0 and p_idx == 0 and r == 0:
                                w_hat = decode_r39(words, scales, gb, tables[gb])
                                h50_sq = h_sqnr(w_r_chk, w_hat, h50)
                                hsh_sq = h_sqnr(w_r_chk, w_hat, hsh)
                                iso_sq = h_sqnr(w_r_chk, w_hat, None)
                                e0_metrics = {"gb": gb, "H50k_dB": round(h50_sq, 3), "Hsh_dB": round(hsh_sq, 3), "Iso_dB": round(iso_sq, 3)}
                                print(f"  [SELF-CHECK L{layer:02d} E0 w1 r0 K{gb}] H50k={h50_sq:.3f} | Hsh={hsh_sq:.3f} | Iso={iso_sq:.3f} dB", flush=True)
                                min_iso = 15.5 if gb == 3 else 9.8
                                assert h50_sq > min_iso and iso_sq > min_iso - 1.5
                            m = EXPERT_META.unpack_from(metas[r], e * EXPERT_META.size)
                            wb, sb = memoryview(words).cast("B"), memoryview(scales).cast("B")
                            assert len(wb) == 4 * WORD_INCREMENT * gb and len(sb) == 2 * SCALES
                            assert os.pwrite(fds[r], wb, hdrs[r][13] + 4 * m[2 + p_idx]) == len(wb)
                            assert os.pwrite(fds[r], sb, hdrs[r][12] + 2 * m[5 + p_idx]) == len(sb)
                for r in (0, 1):
                    os.fsync(fds[r])
                    os.close(fds[r])
                    fds[r] = -1
            finally:
                for fd in fds:
                    if fd >= 0:
                        os.close(fd)

            sha0 = hashlib.file_digest(r0_local.open("rb"), "sha256").hexdigest()
            sha1 = hashlib.file_digest(r1_local.open("rb"), "sha256").hexdigest()
            info = {
                "layer": layer, "gb": 3 if is_3b else 2, "beam": beam, "horizon": horizon,
                "damp": damp, "hsh_weight": w_sh, "e0_self_check": e0_metrics,
                "elapsed_s": round(time.monotonic() - t_layer, 1),
                "sha256_rank0": sha0, "sha256_rank1": sha1,
            }
            done_file.write_text(json.dumps(info, indent=2) + "\n")
            print(f"[L{layer:02d}] DONE in {info['elapsed_s']}s | sha0={sha0[:12]} sha1={sha1[:12]}", flush=True)
    finally:
        lib.r60_destroy(ctx)


if __name__ == "__main__":
    main()
