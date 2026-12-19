#!/usr/bin/env python3
"""Self-contained Direct-FP8 TFPW codec helpers for DeepSeek-V4.1-Flash-1214."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

HASH_MULT = np.uint32(0x9E3779B1)
TILE = 128
EXPERTS = 384
HIDDEN = 5120
INTER = 1152
WEIGHTS = HIDDEN * INTER
SCALES = WEIGHTS // (TILE * TILE)
WORD_INCREMENT = WEIGHTS // 32
HEADER = struct.Struct("<8I10Q32s")
EXPERT_META = struct.Struct("<II3Q3I3f2I")
TABLE_NAME = "pw_fp8_tables.bin"
MXFP4_LUT = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def hadamard(n: int = 128) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


H128 = hadamard(128)
H128_F32 = np.ascontiguousarray(H128, dtype=np.float32)


def signs(seed: int, n: int, offset: int = 0) -> np.ndarray:
    hashed = (np.arange(offset, offset + n, dtype=np.uint32) ^ np.uint32(seed)) * HASH_MULT
    return np.where(hashed >> 31, -1, 1).astype(np.float32)


def decode_mxfp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    out = np.empty((len(packed), packed.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = MXFP4_LUT[packed & 15]
    out[:, 1::2] = MXFP4_LUT[packed >> 4]
    out.reshape(len(out), -1, 32)[:] *= np.exp2(scales.astype(np.float32) - 127.0)[:, :, None]
    return out


def direct_tables(data: bytes) -> dict[int, np.ndarray]:
    magic, version, _, inv_alpha = struct.unpack_from("<IIff", data)
    assert magic == 0x54385046 and version == 1 and len(data) == 13328
    codes = np.arange(256)
    exp = (codes >> 3) & 15
    mant = codes & 7
    mag = np.where(exp == 0, mant / 512.0, np.ldexp(1.0 + mant / 8.0, exp - 7))
    values = np.where(codes & 128, -mag, mag).astype(np.float32)
    values[[127, 255]] = np.nan
    tables: dict[int, np.ndarray] = {}
    offset = 16
    for bits, n in ((2, 512), (3, 2048), (4, 4096)):
        raw = np.frombuffer(data, np.uint8, count=n * 2, offset=offset).reshape(n, 2)
        tables[bits] = values[raw] * np.float32(inv_alpha)
        offset += n * 2
    return tables


def tile_view(w: np.ndarray) -> np.ndarray:
    rows, cols = w.shape
    return w.reshape(rows // TILE, TILE, cols // TILE, TILE).transpose(0, 2, 1, 3)


def pack_symbols(symbols: np.ndarray, bits: int) -> np.ndarray:
    strips, lanes, columns = symbols.shape
    x = symbols.reshape(strips, lanes, columns // 32, 32).transpose(0, 2, 1, 3)
    words = np.zeros((*x.shape[:3], 2 * bits), dtype=np.uint32)
    width = 2 * bits
    for p in range(32):
        i, shift = divmod(p * width, 32)
        value = x[..., p].astype(np.uint32)
        remaining = 32 - shift - width
        if remaining >= 0:
            words[..., i] |= value << remaining
        else:
            words[..., i] |= value >> -remaining
            words[..., i + 1] |= value << (32 + remaining)
    if bits == 3:
        return np.ascontiguousarray(words.transpose(0, 1, 3, 2)).ravel()
    out = words.reshape(*x.shape[:3], bits // 2, 4).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(out).ravel()


def rotate_any(w_np: np.ndarray) -> np.ndarray:
    rows, cols = w_np.shape
    rs = signs(0x9E3779B9, rows)
    cs = signs(0x12345678, cols)
    w = np.ascontiguousarray(w_np, dtype=np.float32)
    z = (w * cs).reshape(-1, TILE) @ H128_F32
    z = z.reshape(rows, cols) * rs[:, None]
    z = np.matmul(H128_F32, z.reshape(rows // TILE, TILE, cols)).reshape(rows, cols)
    return np.ascontiguousarray(z, dtype=np.float32)


def decode_r39(words: np.ndarray, scales: np.ndarray, bits: int, table: np.ndarray, rank_row_offset: int = 0) -> np.ndarray:
    rb, cb = scales.shape
    rows, cols = rb * TILE, cb * TILE
    strips = rows // 16
    words_per_lane = 2 * bits
    if bits == 3:
        w = words.reshape(strips, cb, words_per_lane, 32).transpose(0, 3, 1, 2)
    else:
        w = words.reshape(strips, cb, bits // 2, 32, 4).transpose(0, 3, 1, 2, 4)
    w = w.reshape(strips, 32, -1)
    lane = np.arange(32, dtype=np.uint32)
    seed = np.uint32(0x13579BDF) ^ (lane * HASH_MULT)
    w = np.concatenate((np.broadcast_to(seed[None, :, None], (strips, 32, 1)), w), axis=2)
    offsets = np.arange(cb * 32 + 1, dtype=np.uint32) * np.uint32(2 * bits)
    i, shift = offsets // 32, offsets % 32
    history = w[:, :, i] << shift
    high = shift != 0
    history[:, :, high] |= w[:, :, i[high] + 1] >> (32 - shift[high])
    log_size = int(math.log2(len(table)))
    lookup = (
        ((history[:, :, 1:] << (log_size - 2 * bits)) ^ ((history[:, :, :-1] * HASH_MULT) >> (32 - log_size)))
        & (len(table) - 1)
    )
    g, t = lane >> 2, lane & 3
    packed = (t & 1) | ((g & 3) << 1) | ((t >> 1) << 3) | ((g >> 2) << 4)
    frag = table[lookup[:, packed]].reshape(strips, 8, 4, cb, 4, 2, 2, 4)
    rotated = frag.transpose(0, 6, 1, 3, 4, 5, 2, 7).reshape(rows, cols)
    rotated = (rotated.reshape(rb, TILE, cb, TILE) * scales[:, None, :, None]).reshape(rb, TILE, cols)
    col_unrot = np.matmul(H128_F32, rotated.astype(np.float32)).reshape(rows, cols)
    rs = signs(0x9E3779B9, rows, rank_row_offset)
    col_unrot = col_unrot * rs[:, None]
    out = (col_unrot.reshape(-1, TILE) @ H128_F32).reshape(rows, cols)
    cs = signs(0x12345678, cols)
    return out * cs


def factor_block(h_real: np.ndarray, damp_frac: float, blk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block-LDL H_r = U D U^T with blk x blk diagonal blocks (blk in {4, 16}) + 2x2 pair metric D2."""
    d = h_real.shape[0]
    nb = d // TILE
    h = 0.5 * (h_real + h_real.T)
    h = h + (damp_frac * (np.trace(h) / d)) * np.eye(d, dtype=np.float64)
    s = signs(0x12345678, d)
    hs = (h * s[:, None]) * s[None, :]
    hr = (hs.reshape(d, nb, TILE) @ H128.T).reshape(d, d)
    hr = np.matmul(H128, hr.reshape(nb, TILE, d)).reshape(d, d)
    hr = 0.5 * (hr + hr.T)
    order = np.arange(d).reshape(d // blk, blk)[::-1].ravel()
    chol = np.linalg.cholesky(hr[np.ix_(order, order)])
    norm = np.zeros_like(chol)
    d2 = np.zeros((d // 2, 3), dtype=np.float64)
    for i in range(0, d, blk):
        sl = slice(i, i + blk)
        norm[i:, sl] = np.linalg.solve(chol[sl, sl].T, chol[i:, sl].T).T
        db = chol[sl, sl] @ chol[sl, sl].T
        c0 = int(order[i])
        for k in range(0, blk, 2):
            pid = (c0 + k) // 2
            d2[pid, 0] = db[k, k]
            d2[pid, 1] = db[k, k + 1]
            d2[pid, 2] = db[k + 1, k + 1]
    u_full = np.ascontiguousarray(norm[np.ix_(order, order)], dtype=np.float32)
    return hr, u_full, np.ascontiguousarray(d2, dtype=np.float32)


def build_grid3(t3: np.ndarray) -> np.ndarray:
    g, kc, lim = 32, 12, 4.8
    step = 2.0 * lim / g
    xs = -lim + (np.arange(g) + 0.5) * step
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    grid3 = np.empty((g * g, 32, kc), dtype=np.uint8)
    for c in range(32):
        sub_pts = t3[c::32]
        d2 = np.sum((pts[:, None, :] - sub_pts[None, :, :]) ** 2, axis=2)
        grid3[:, c, :] = np.argsort(d2, axis=1)[:, :kc].astype(np.uint8)
    return np.ascontiguousarray(grid3)


def h_sqnr(w_true: np.ndarray, w_hat: np.ndarray, h_mat: np.ndarray | None) -> float:
    w = w_true.astype(np.float64)
    e = (w_true - w_hat).astype(np.float64)
    if h_mat is None:
        return 10.0 * math.log10(float(np.sum(w * w)) / max(float(np.sum(e * e)), 1e-30))
    return 10.0 * math.log10(float(np.sum((w @ h_mat) * w)) / max(float(np.sum((e @ h_mat) * e)), 1e-30))


class SafetensorsView:
    def __init__(self, path: Path, layer: int) -> None:
        self.layer = layer
        with path.open("rb") as f:
            (sz,) = struct.unpack("<Q", f.read(8))
            self.fields = json.loads(f.read(sz))
        self.start = 8 + sz
        self.raw = np.memmap(path, mode="r", dtype="u1")

    def packed(self, expert: int, matrix: str) -> list[np.ndarray]:
        rows, cols = (5120, 2304) if matrix == "w2" else (2304, 5120)
        pref = f"layers.{self.layer}.ffn.experts.{expert}.{matrix}."
        res = []
        for name, width in (("weight", cols // 2), ("scale", cols // 32)):
            lo, hi = self.fields[pref + name]["data_offsets"]
            res.append(self.raw[self.start + lo : self.start + hi].reshape(rows, width))
        return res
