#!/usr/bin/env python3
"""Encode DeepSeek-V4.1-Flash-1214 layers.{1,14}.engram.wkv into EXL3 mul1 K=5.

Reads F8_E4M3 + 32x32 UE8M0 scales from the official DeepSeek-V4.1-Flash-1214
FP8 release, encodes both matrices into bit-exact ExLlamaV3 K=5 mul1 trellises
([384, 1600, 80] I16, [6144] F16 suh, [25600] F16 svh, [] I32 mul1) using
strip-wise GPU execution (<250 MiB peak VRAM), verifies exact pack/unpack
round-trip + post-refit SQNR >= 28.5 dB, and writes a safetensors shard.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

CODEBOOK_SCALE = 1.24371088
MUL1_MULT = 0x83DCD12D


def hadamard_128(device: torch.device) -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(128.0)
    return torch.from_numpy(np.ascontiguousarray(h, dtype=np.float32)).to(device)


def tensor_core_perm(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    perm = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm[t * 8 + 0] = r0 * 16 + c0
        perm[t * 8 + 1] = r1 * 16 + c0
        perm[t * 8 + 2] = r2 * 16 + c0
        perm[t * 8 + 3] = r3 * 16 + c0
        perm[t * 8 + 4] = r0 * 16 + c1
        perm[t * 8 + 5] = r1 * 16 + c1
        perm[t * 8 + 6] = r2 * 16 + c1
        perm[t * 8 + 7] = r3 * 16 + c1
    p = torch.tensor(perm, dtype=torch.long, device=device)
    return p, torch.argsort(p)


def read_st_tensor(path: Path, key: str) -> tuple[str, list[int], bytes]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        meta = hdr[key]
        lo, hi = meta["data_offsets"]
        f.seek(base + lo)
        return meta["dtype"], meta["shape"], f.read(hi - lo)


def load_fp8_engram_wkv(rel_dir: Path, layer: int) -> torch.Tensor:
    idx = json.loads((rel_dir / "model.safetensors.index.json").read_text())["weight_map"]
    wk = f"layers.{layer}.engram.wkv.weight"
    sk = f"layers.{layer}.engram.wkv.scale"
    dt_w, sh_w, raw_w = read_st_tensor(rel_dir / idx[wk], wk)
    dt_s, sh_s, raw_s = read_st_tensor(rel_dir / idx[sk], sk)
    assert dt_w == "F8_E4M3" and sh_w == [25600, 6144], (dt_w, sh_w)
    assert dt_s == "F8_E8M0" and sh_s == [800, 192], (dt_s, sh_s)
    w_u8 = torch.from_numpy(np.frombuffer(raw_w, dtype=np.uint8).copy()).view(torch.float8_e4m3fn).view(25600, 6144)
    s_u8 = np.frombuffer(raw_s, dtype=np.uint8).reshape(800, 192)
    s_f32 = np.left_shift(s_u8.astype(np.uint32), 23).view(np.float32)
    s_t = torch.from_numpy(s_f32).repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return (w_u8.float() * s_t).T.contiguous()


def had_l(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    k, n = x.shape
    return (h128 @ x.view(k // 128, 128, n)).view(k, n)


def had_r(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    k, n = x.shape
    return (x.view(k, n // 128, 128) @ h128).view(k, n)


def reconstruct_exl3_k5(
    lib: ct.CDLL,
    d_lut: torch.Tensor,
    trellis_cpu: torch.Tensor,
    suh_cpu: torch.Tensor,
    svh_cpu: torch.Tensor,
    h128: torch.Tensor,
    perm_i: torch.Tensor,
) -> torch.Tensor:
    tk, tn, w16 = trellis_cpu.shape
    assert w16 == 80
    dev = d_lut.device
    suh_d = suh_cpu.to(dev, dtype=torch.float32).unsqueeze(1)
    out_cpu = torch.empty((tk * 16, tn * 16), dtype=torch.float32)
    strip_tn = 200
    for t0 in range(0, tn, strip_tn):
        t1 = min(tn, t0 + strip_tn)
        cur_tn = t1 - t0
        tr_d = trellis_cpu[:, t0:t1, :].contiguous().to(dev)
        unpacked = torch.empty((tk, cur_tn, 256), dtype=torch.int16, device=dev)
        assert lib.exl3_unpack_k5(unpacked.data_ptr(), tr_d.data_ptr(), tk * cur_tn) == 0
        del tr_d
        idx_u16 = unpacked.view(torch.uint16).to(torch.int32)
        del unpacked
        vals = d_lut[idx_u16]
        del idx_u16
        vals = vals[:, :, perm_i].view(tk, cur_tn, 16, 16).permute(0, 2, 1, 3).contiguous().view(tk * 16, cur_tn * 16)
        vals = had_l(vals, h128)
        vals *= suh_d
        vals = had_r(vals, h128)
        sv_d = svh_cpu[t0 * 16 : t1 * 16].to(dev, dtype=torch.float32).unsqueeze(0)
        vals *= sv_d
        out_cpu[:, t0 * 16 : t1 * 16].copy_(vals.cpu())
        del vals, sv_d
    torch.cuda.synchronize()
    return out_cpu


def sqnr_db(ref: torch.Tensor, hat: torch.Tensor) -> float:
    err = (ref - hat).double().pow(2).sum().item()
    sig = ref.double().pow(2).sum().item()
    return 10.0 * math.log10(sig / max(err, 1e-30))


def encode_exl3_k5(
    lib: ct.CDLL,
    d_lut: torch.Tensor,
    w_kn_cpu: torch.Tensor,
    h128: torch.Tensor,
    perm: torch.Tensor,
    perm_i: torch.Tensor,
    seed: int,
    min_sqnr_db: float = 28.5,
) -> dict[str, torch.Tensor]:
    dev = d_lut.device
    k, n = w_kn_cpu.shape
    assert k == 6144 and n == 25600
    tk, tn = k // 16, n // 16
    lut_std = float(d_lut.std().item())

    gen = torch.Generator(device="cpu").manual_seed(seed)
    su_sign = torch.where(torch.randint(0, 2, (k,), generator=gen) == 0, -1.0, 1.0)
    sv_sign = torch.where(torch.randint(0, 2, (n,), generator=gen) == 0, -1.0, 1.0)

    col_rms = w_kn_cpu.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)
    sv_cpu = (sv_sign * col_rms).to(torch.float16).float()

    strip_tn = 200
    row_sq_sum = torch.zeros(k, dtype=torch.float64)
    w_had_r_cpu = torch.empty((k, n), dtype=torch.float32)
    for t0 in range(0, tn, strip_tn):
        t1 = min(tn, t0 + strip_tn)
        c0, c1 = t0 * 16, t1 * 16
        w_s = w_kn_cpu[:, c0:c1].to(dev)
        sv_s = sv_cpu[c0:c1].to(dev).unsqueeze(0)
        wr_s = had_r(w_s / sv_s, h128)
        row_sq_sum += wr_s.double().pow(2).sum(dim=1).cpu()
        w_had_r_cpu[:, c0:c1].copy_(wr_s.cpu())
        del w_s, sv_s, wr_s
    row_rms_r = (row_sq_sum / n).sqrt().clamp(min=1e-6).float()
    su_cpu = (su_sign * (row_rms_r * CODEBOOK_SCALE / lut_std)).to(torch.float16).float()
    su_d = su_cpu.to(dev).unsqueeze(1)

    packed_cpu = torch.empty((tk, tn, 80), dtype=torch.int16)
    batch = 256
    d_edges = torch.empty((batch, 256, 2048), dtype=torch.uint8, device=dev)
    t_start = time.monotonic()
    for t0 in range(0, tn, strip_tn):
        t1 = min(tn, t0 + strip_tn)
        cur_tn = t1 - t0
        c0, c1 = t0 * 16, t1 * 16
        wr_s = had_l(w_had_r_cpu[:, c0:c1].to(dev) / su_d, h128)
        tiles = wr_s.view(tk, 16, cur_tn, 16).permute(0, 2, 1, 3).contiguous().view(tk * cur_tn, 256)
        tiles = tiles[:, perm].contiguous()
        del wr_s

        n_tiles = tk * cur_tn
        d_words = torch.empty((n_tiles, 256), dtype=torch.int16, device=dev)
        for s0 in range(0, n_tiles, batch):
            cnt = min(batch, n_tiles - s0)
            rc = lib.exl3_encode_k5(
                tiles[s0 : s0 + cnt].data_ptr(),
                d_lut.data_ptr(),
                d_edges.data_ptr(),
                d_words[s0 : s0 + cnt].data_ptr(),
                cnt,
            )
            assert rc == 0, f"encode_k5 failed rc={rc}"
        del tiles

        p_strip = torch.empty((tk, cur_tn, 80), dtype=torch.int16, device=dev)
        assert lib.exl3_pack_k5(p_strip.data_ptr(), d_words.data_ptr(), n_tiles) == 0
        u_chk = torch.empty((n_tiles, 256), dtype=torch.int16, device=dev)
        assert lib.exl3_unpack_k5(u_chk.data_ptr(), p_strip.data_ptr(), n_tiles) == 0
        torch.cuda.synchronize()
        assert torch.equal(d_words, u_chk), f"Pack/unpack mismatch on strip {t0}:{t1}"
        packed_cpu[:, t0:t1, :].copy_(p_strip.cpu())
        del d_words, u_chk, p_strip
        print(f"    strip {t1:4d}/{tn} tiles ({time.monotonic()-t_start:.1f}s)", flush=True)
    del d_edges, w_had_r_cpu
    torch.cuda.empty_cache()

    suh_cpu = su_cpu.to(torch.float16).contiguous()
    svh_cpu = sv_cpu.to(torch.float16).contiguous()
    w_hat = reconstruct_exl3_k5(lib, d_lut, packed_cpu, suh_cpu, svh_cpu, h128, perm_i)
    sq_before = sqnr_db(w_kn_cpu, w_hat)
    num = (w_kn_cpu * w_hat).double().sum(dim=0)
    den = (w_hat * w_hat).double().sum(dim=0).clamp(min=1e-30)
    svh_cpu = (svh_cpu.double() * (num / den)).to(torch.float16).contiguous()
    del w_hat
    w_hat2 = reconstruct_exl3_k5(lib, d_lut, packed_cpu, suh_cpu, svh_cpu, h128, perm_i)
    sq_after = sqnr_db(w_kn_cpu, w_hat2)
    del w_hat2
    print(f"  Encoded {tk*tn} tiles in {time.monotonic()-t_start:.1f}s | SQNR: {sq_before:.3f} -> {sq_after:.3f} dB", flush=True)
    assert sq_after >= min_sqnr_db, f"SQNR {sq_after:.3f} dB < {min_sqnr_db} dB"
    return {
        "trellis": packed_cpu,
        "suh": suh_cpu,
        "svh": svh_cpu,
        "mul1": torch.tensor(MUL1_MULT, dtype=torch.uint32).view(torch.int32),
    }


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    dt_map = {torch.int16: "I16", torch.float16: "F16", torch.int32: "I32"}
    hdr = {"__metadata__": {"source": "DeepSeek-V4.1-Flash-1214 EXL3 mul1 K=5 engram.wkv"}}
    payload = bytearray()
    for k in sorted(tensors):
        t = tensors[k].contiguous().cpu()
        raw = t.numpy().tobytes()
        lo = len(payload)
        payload.extend(raw)
        hdr[k] = {"dtype": dt_map[t.dtype], "shape": list(t.shape), "data_offsets": [lo, len(payload)]}
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-dir", type=Path, required=True, help="Path to deepseek-ai/DeepSeek-V4.1-Flash-1214 FP8 release")
    ap.add_argument("--out", type=Path, required=True, help="Output safetensors path")
    ap.add_argument("--cuda-src", type=Path, default=Path(__file__).resolve().with_name("exl3_mul1_k5.cu"))
    ap.add_argument("--lib-out", type=Path, default=Path("/tmp/libexl3_mul1_k5.so"))
    ap.add_argument("--arch", type=str, default="sm_75", help="CUDA arch for nvcc (e.g. sm_75, sm_89, sm_121)")
    args = ap.parse_args()

    subprocess.run(
        ["nvcc", "-O3", f"-arch={args.arch}", "--shared", "-Xcompiler", "-fPIC", str(args.cuda_src), "-o", str(args.lib_out)],
        check=True,
    )
    lib = ct.CDLL(str(args.lib_out))
    for fn in ("exl3_build_mul1_lut", "exl3_unpack_k5", "exl3_pack_k5", "exl3_encode_k5"):
        getattr(lib, fn).restype = ct.c_int
    lib.exl3_build_mul1_lut.argtypes = [ct.c_void_p]
    lib.exl3_unpack_k5.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.exl3_pack_k5.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.exl3_encode_k5.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int]

    dev = torch.device("cuda:0")
    d_lut = torch.empty(65536, dtype=torch.float32, device=dev)
    assert lib.exl3_build_mul1_lut(d_lut.data_ptr()) == 0
    torch.cuda.synchronize()
    h128 = hadamard_128(dev)
    perm, perm_i = tensor_core_perm(dev)

    out_tensors: dict[str, torch.Tensor] = {}
    for layer in (1, 14):
        print(f"\n=== Encoding 1214 layers.{layer}.engram.wkv (K=5 EXL3 mul1) ===", flush=True)
        w12 = load_fp8_engram_wkv(args.release_dir, layer)
        enc = encode_exl3_k5(lib, d_lut, w12, h128, perm, perm_i, seed=121400 + layer)
        for suf, t in enc.items():
            out_tensors[f"layers.{layer}.engram.wkv.{suf}"] = t
        del w12
        torch.cuda.empty_cache()

    write_safetensors(args.out, out_tensors)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"\nSaved {args.out} ({args.out.stat().st_size / 1024**2:.1f} MiB, sha256={sha[:16]})", flush=True)


if __name__ == "__main__":
    main()
