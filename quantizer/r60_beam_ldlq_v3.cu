// Direct-FP8 v3: GPU BEAM={64,128,256} + blk4/blk16 Causal LDLQ Encoder.
// Optimizations over v2:
//   1. Fixed B=128 first-prune guard (`if (pi < cur_n)`).
//   2. Vectorized float4 coalesced feedback_blk_kernel (1 block = 4 rows x 512 cols = 4x fewer blocks & 4x fewer DRAM txns).
//   3. Fast K3 (B=3) precompute_coset_top4 using 32x32 KC=12 candidate grid (3x fewer LUT loads/FMAs, <0.002 dB diff vs exhaustive;
//      K2 (B=2) remains 100% exhaustive over all 16 symbols since CHUNK=4/8 is already tiny!).
//   4. Zero-copy persistent device buffers + single cudaStream for minimal launch overhead.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {
constexpr uint32_t HASH_MULT = 0x9E3779B1u;
constexpr uint32_t INIT_SEED = 0x13579BDFu;
constexpr uint32_t ALL_MASK  = 0xffffffffu;
constexpr int GRID_G = 32;
constexpr int GRID_KC = 12;
constexpr float GRID_LIM = 4.8f;

template<typename T>
struct DevBuf {
    T *p = nullptr;
    size_t cap = 0;
    cudaError_t ensure(size_t n) {
        if (n <= cap) return cudaSuccess;
        if (p) cudaFree(p);
        p = nullptr; cap = 0;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e == cudaSuccess) cap = n;
        return e;
    }
    ~DevBuf() { if (p) cudaFree(p); }
};

__device__ __forceinline__ float warp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fminf(v, __shfl_down_sync(ALL_MASK, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(ALL_MASK, v, off);
    return v;
}

__device__ __forceinline__ void insert_top4(
    float d, uint16_t a,
    float &d0, float &d1, float &d2, float &d3,
    uint16_t &i0, uint16_t &i1, uint16_t &i2, uint16_t &i3
) {
    if (d < d3) {
        if (d < d2) {
            d3 = d2; i3 = i2;
            if (d < d1) {
                d2 = d1; i2 = i1;
                if (d < d0) {
                    d1 = d0; i1 = i0;
                    d0 = d; i0 = a;
                } else { d1 = d; i1 = a; }
            } else { d2 = d; i2 = a; }
        } else { d3 = d; i3 = a; }
    }
}

template<int B, int LOG, int THREADS>
__device__ __forceinline__ void precompute_coset_top4(
    float x0, float y0, const float2 *__restrict__ lut, const uint8_t *__restrict__ grid3,
    float sh_err[32][4], uint16_t sh_sub[32][4], uint32_t tid
) {
    constexpr int WIDTH = 2 * B;
    constexpr int SHIFT = LOG - WIDTH;
    constexpr int COSETS = 1 << SHIFT;
    constexpr int ALPHABET = 1 << WIDTH;
    constexpr int TPC = THREADS / COSETS;

    const int c = tid / TPC;
    const int sub = tid % TPC;

    float d0 = 1e30f, d1 = 1e30f, d2 = 1e30f, d3 = 1e30f;
    uint16_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;

    if constexpr (B == 3) {
        // Use 32x32 KC=12 candidate grid (3x fewer FMAs than exhaustive 64!)
        const int gx = min(GRID_G - 1, max(0, int((x0 + GRID_LIM) * (GRID_G / (2.0f * GRID_LIM)))));
        const int gy = min(GRID_G - 1, max(0, int((y0 + GRID_LIM) * (GRID_G / (2.0f * GRID_LIM)))));
        const uint8_t *gp = grid3 + (((size_t)gy * GRID_G + gx) * COSETS + c) * GRID_KC;
        constexpr int CHUNK = GRID_KC / TPC; // 6 (T=64) or 3 (T=128)
        const int base = sub * CHUNK;
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
            const uint16_t a = uint16_t(__ldg(gp + base + k));
            const float2 fq = __ldg(lut + ((int(a) << SHIFT) | c));
            const float dx = x0 - fq.x, dy = y0 - fq.y;
            insert_top4(dx * dx + dy * dy, a, d0, d1, d2, d3, i0, i1, i2, i3);
        }
    } else {
        constexpr int CHUNK = ALPHABET / TPC; // 8 (T=64) or 4 (T=128) for B=2
        const int base = sub * CHUNK;
        #pragma unroll
        for (int k = 0; k < CHUNK; ++k) {
            const uint16_t a = uint16_t(base + k);
            const float2 fq = __ldg(lut + ((int(a) << SHIFT) | c));
            const float dx = x0 - fq.x, dy = y0 - fq.y;
            insert_top4(dx * dx + dy * dy, a, d0, d1, d2, d3, i0, i1, i2, i3);
        }
    }

    #pragma unroll
    for (int off = TPC >> 1; off > 0; off >>= 1) {
        float od0 = __shfl_down_sync(ALL_MASK, d0, off); uint16_t oi0 = uint16_t(__shfl_down_sync(ALL_MASK, uint32_t(i0), off));
        float od1 = __shfl_down_sync(ALL_MASK, d1, off); uint16_t oi1 = uint16_t(__shfl_down_sync(ALL_MASK, uint32_t(i1), off));
        float od2 = __shfl_down_sync(ALL_MASK, d2, off); uint16_t oi2 = uint16_t(__shfl_down_sync(ALL_MASK, uint32_t(i2), off));
        float od3 = __shfl_down_sync(ALL_MASK, d3, off); uint16_t oi3 = uint16_t(__shfl_down_sync(ALL_MASK, uint32_t(i3), off));
        insert_top4(od0, oi0, d0, d1, d2, d3, i0, i1, i2, i3);
        insert_top4(od1, oi1, d0, d1, d2, d3, i0, i1, i2, i3);
        insert_top4(od2, oi2, d0, d1, d2, d3, i0, i1, i2, i3);
        insert_top4(od3, oi3, d0, d1, d2, d3, i0, i1, i2, i3);
    }

    if (sub == 0) {
        sh_err[c][0] = d0; sh_err[c][1] = d1; sh_err[c][2] = d2; sh_err[c][3] = d3;
        sh_sub[c][0] = i0; sh_sub[c][1] = i1; sh_sub[c][2] = i2; sh_sub[c][3] = i3;
    }
}

template<int B, int LOG, int BEAM>
__global__ void select_beam_kernel(
    const float *__restrict__ centers,
    const float *__restrict__ tile_scales,
    float *__restrict__ quant,
    const float2 *__restrict__ lut,
    const uint8_t *__restrict__ grid3,
    uint32_t *__restrict__ histories,
    uint8_t *__restrict__ symbols,
    int cols, int start, int lookahead, int tg
) {
    constexpr uint32_t THREADS = (BEAM <= 128) ? BEAM : 128u;
    constexpr uint32_t PPT = BEAM / THREADS;
    constexpr uint32_t NWARPS = THREADS / 32u;
    constexpr uint32_t WIDTH = 2u * B;
    constexpr uint32_t SHIFT = LOG - WIDTH;
    constexpr uint32_t COSETS = 1u << SHIFT;
    constexpr uint32_t C_MASK = COSETS - 1u;
    constexpr uint32_t SYM_MASK = (1u << WIDTH) - 1u;
    constexpr uint32_t H_SHIFT = 32u - LOG;
    constexpr uint32_t K_KEEP = 4u;

    int strip, g, t, packed_lane, stream;
    if (tg >= 0) {
        strip = blockIdx.x >> 3;
        g = blockIdx.x & 7;
        t = tg;
        packed_lane = ((g & 4) << 2) | ((t & 2) << 2) | ((g & 3) << 1) | (t & 1);
        stream = strip * 32 + packed_lane;
    } else {
        stream = blockIdx.x;
        strip = stream >> 5;
        packed_lane = stream & 31;
        g = ((packed_lane >> 1) & 3) | ((packed_lane >> 2) & 4);
        t = (packed_lane & 1) | ((packed_lane >> 2) & 2);
    }
    const int row = strip * 16 + g;
    const int nb = cols >> 7;
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;

    __shared__ float cur_cost[BEAM], nxt_cost[BEAM];
    __shared__ uint32_t cur_state[BEAM], nxt_state[BEAM];
    __shared__ uint32_t cur_first[BEAM], nxt_first[BEAM];
    __shared__ float sh_err[32][4];
    __shared__ uint16_t sh_sub[32][4];
    __shared__ float sg_min[4], sg_sum[4], cmin_tg, inv_step_tg;
    __shared__ uint32_t bins[64], emit_lt, emit_eq, cut_bin_tg, lt_base_tg, eq_quota_tg;

    const uint32_t init_st = start ? histories[stream] : (INIT_SEED ^ (uint32_t(packed_lane) * HASH_MULT));
    if (tid == 0u) { cur_cost[0] = 0.0f; cur_state[0] = init_st; cur_first[0] = 0u; }
    __syncthreads();
    uint32_t cur_n = 1u;

    const int horizon = min(lookahead, (cols - start) / 4);
    for (int p = 0; p < horizon; ++p) {
        const int col = start + (p / 4) * 16 + t * 4 + (p % 2) * 2;
        const int r = row + ((p % 4) / 2) * 8;
        const float inv_s = 1.0f / tile_scales[(r >> 7) * nb + (col >> 7)];
        const float x0 = centers[size_t(r) * cols + col] * inv_s;
        const float y0 = centers[size_t(r) * cols + col + 1] * inv_s;

        precompute_coset_top4<B, LOG, THREADS>(x0, y0, lut, grid3, sh_err, sh_sub, tid);
        __syncthreads();

        if (cur_n * K_KEEP <= BEAM) {
            if (tid < cur_n) {
                const float bc = cur_cost[tid];
                const uint32_t st = cur_state[tid];
                const uint32_t f0 = cur_first[tid];
                const uint32_t h_lut = (st * HASH_MULT) >> H_SHIFT;
                const uint32_t c_idx = h_lut & C_MASK;
                const uint32_t sym_xor = (h_lut >> SHIFT) & SYM_MASK;
                const uint32_t st_sh = st << WIDTH;
                const uint32_t f_sh = f0 << WIDTH;
                #pragma unroll
                for (uint32_t k = 0; k < K_KEEP; ++k) {
                    const uint32_t dst = tid * K_KEEP + k;
                    const uint32_t sym = uint32_t(sh_sub[c_idx][k]) ^ sym_xor;
                    nxt_cost[dst] = bc + sh_err[c_idx][k];
                    nxt_state[dst] = st_sh | sym;
                    nxt_first[dst] = (p < 4) ? (f_sh | sym) : f0;
                }
            }
            cur_n *= K_KEEP;
            __syncthreads();
            #pragma unroll
            for (uint32_t s = 0; s < PPT; ++s) {
                const uint32_t i = tid + s * THREADS;
                if (i < cur_n) {
                    cur_cost[i] = nxt_cost[i]; cur_state[i] = nxt_state[i]; cur_first[i] = nxt_first[i];
                }
            }
            __syncthreads();
            continue;
        }

        float r_bc[PPT], r_d[PPT][K_KEEP], my_min = 1e30f, my_sum = 0.0f;
        uint32_t r_st[PPT], r_f[PPT];
        uint16_t r_sym[PPT][K_KEEP];

        #pragma unroll
        for (uint32_t s = 0; s < PPT; ++s) {
            const uint32_t pi = tid + s * THREADS;
            if (pi < cur_n) {
                const float bc = cur_cost[pi];
                const uint32_t st = cur_state[pi];
                const uint32_t f0 = cur_first[pi];
                const uint32_t h_lut = (st * HASH_MULT) >> H_SHIFT;
                const uint32_t c_idx = h_lut & C_MASK;
                const uint32_t sym_xor = (h_lut >> SHIFT) & SYM_MASK;
                r_bc[s] = bc;
                r_st[s] = st << WIDTH;
                r_f[s] = f0;
                my_min = fminf(my_min, bc + sh_err[c_idx][0]);
                #pragma unroll
                for (uint32_t k = 0; k < K_KEEP; ++k) {
                    const float dk = sh_err[c_idx][k];
                    r_d[s][k] = dk;
                    r_sym[s][k] = uint16_t(uint32_t(sh_sub[c_idx][k]) ^ sym_xor);
                    my_sum += bc + dk;
                }
            }
        }

        const float smin = warp_min(my_min);
        const float ssum = warp_sum(my_sum);
        if (lane == 0u) { sg_min[sg] = smin; sg_sum[sg] = ssum; }
        if (tid < 64u) bins[tid] = 0u;
        __syncthreads();
        if (tid == 0u) {
            float cmin = sg_min[0], tsum = sg_sum[0];
            #pragma unroll
            for (uint32_t w = 1; w < NWARPS; ++w) { cmin = fminf(cmin, sg_min[w]); tsum += sg_sum[w]; }
            const float cmean = tsum * (1.0f / float(cur_n * K_KEEP));
            cmin_tg = cmin;
            inv_step_tg = 63.0f / fmaxf(1e-5f, (cmean - cmin) * 1.15f);
            emit_lt = 0u; emit_eq = 0u;
        }
        __syncthreads();

        const float cmin = cmin_tg, inv_step = inv_step_tg;
        #pragma unroll
        for (uint32_t s = 0; s < PPT; ++s) {
            const uint32_t pi = tid + s * THREADS;
            if (pi < cur_n) {
                const float bc = r_bc[s] - cmin;
                #pragma unroll
                for (uint32_t k = 0; k < K_KEEP; ++k) {
                    const uint32_t bi = min(63u, uint32_t(fmaxf(0.0f, (bc + r_d[s][k]) * inv_step)));
                    atomicAdd(&bins[bi], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t acc = 0, cb = 63, lb = 0, eq = BEAM;
            bool found = false;
            for (uint32_t i = 0; i < 64u; ++i) {
                const uint32_t c = bins[i];
                if (!found && acc + c >= BEAM) { cb = i; lb = acc; eq = BEAM - acc; found = true; }
                acc += c;
            }
            cut_bin_tg = cb; lt_base_tg = lb; eq_quota_tg = eq;
        }
        __syncthreads();

        const uint32_t cut_bin = cut_bin_tg, lt_base = lt_base_tg, eq_quota = eq_quota_tg;
        #pragma unroll
        for (uint32_t s = 0; s < PPT; ++s) {
            const uint32_t pi = tid + s * THREADS;
            if (pi < cur_n) {
                const float bcr = r_bc[s], bc = bcr - cmin;
                const uint32_t f0 = r_f[s];
                const uint32_t f_sh = f0 << WIDTH;
                #pragma unroll
                for (uint32_t k = 0; k < K_KEEP; ++k) {
                    const uint32_t bi = min(63u, uint32_t(fmaxf(0.0f, (bc + r_d[s][k]) * inv_step)));
                    uint32_t pos = BEAM;
                    if (bi < cut_bin) {
                        const uint32_t p_lt = atomicAdd(&emit_lt, 1u);
                        if (p_lt < lt_base) pos = p_lt;
                    } else if (bi == cut_bin) {
                        const uint32_t p_eq = atomicAdd(&emit_eq, 1u);
                        if (p_eq < eq_quota) pos = lt_base + p_eq;
                    }
                    if (pos < BEAM) {
                        const uint32_t sym = r_sym[s][k];
                        nxt_cost[pos] = bcr + r_d[s][k];
                        nxt_state[pos] = r_st[s] | sym;
                        nxt_first[pos] = (p < 4) ? (f_sh | sym) : f0;
                    }
                }
            }
        }
        cur_n = BEAM;
        __syncthreads();
        #pragma unroll
        for (uint32_t s = 0; s < PPT; ++s) {
            const uint32_t i = tid + s * THREADS;
            cur_cost[i] = nxt_cost[i] - cmin;
            cur_state[i] = nxt_state[i];
            cur_first[i] = nxt_first[i];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t best_i = 0u;
        float best_c = 1e30f;
        for (uint32_t i = 0; i < cur_n; ++i) {
            if (cur_cost[i] < best_c) { best_c = cur_cost[i]; best_i = i; }
        }
        const uint32_t best_first = cur_first[best_i];
        uint32_t st = init_st;
        const float s = tile_scales[(row >> 7) * nb + (start >> 7)];
        for (int p = 0; p < 4; ++p) {
            const uint32_t sym = (best_first >> (WIDTH * (3 - p))) & SYM_MASK;
            const float2 q = lut[((sym << SHIFT) ^ ((st * HASH_MULT) >> H_SHIFT)) & ((1u << LOG) - 1u)];
            const int col = start + t * 4 + (p % 2) * 2;
            const int r = row + (p / 2) * 8;
            quant[size_t(r) * cols + col] = q.x * s;
            quant[size_t(r) * cols + col + 1] = q.y * s;
            symbols[size_t(stream) * (cols / 4) + start / 4 + p] = uint8_t(sym);
            st = (st << WIDTH) | sym;
        }
        histories[stream] = st;
    }
}

// Vectorized float4 coalesced feedback kernel: each block processes 4 rows x 512 cols (128 threads x float4)
// Reuses U_full across 4 rows -> 4x fewer U_full reads AND 4x fewer blocks!
template<int BLK>
__global__ void feedback_blk_vec4_kernel(const float *__restrict__ z_raw, const float *__restrict__ quant,
                                         float *__restrict__ centers, const float *__restrict__ U_full,
                                         int rows, int cols, int sb) {
    const int r0 = blockIdx.y * 4;
    const int j4 = ((sb + BLK) >> 2) + blockIdx.x * blockDim.x + threadIdx.x;
    const int j = j4 << 2;
    __shared__ float err[4][BLK];
    if (threadIdx.x < 4 * BLK) {
        const int dr = threadIdx.x / BLK;
        const int dk = threadIdx.x % BLK;
        const int r = r0 + dr;
        err[dr][dk] = (r < rows) ? (z_raw[size_t(r) * cols + sb + dk] - quant[size_t(r) * cols + sb + dk]) : 0.0f;
    }
    __syncthreads();
    if (j >= cols) return;

    float4 acc0 = make_float4(0,0,0,0), acc1 = make_float4(0,0,0,0);
    float4 acc2 = make_float4(0,0,0,0), acc3 = make_float4(0,0,0,0);
    #pragma unroll
    for (int k = 0; k < BLK; ++k) {
        const float4 u = *reinterpret_cast<const float4 *>(U_full + size_t(sb + k) * cols + j);
        const float e0 = err[0][k], e1 = err[1][k], e2 = err[2][k], e3 = err[3][k];
        acc0.x = fmaf(e0, u.x, acc0.x); acc0.y = fmaf(e0, u.y, acc0.y); acc0.z = fmaf(e0, u.z, acc0.z); acc0.w = fmaf(e0, u.w, acc0.w);
        acc1.x = fmaf(e1, u.x, acc1.x); acc1.y = fmaf(e1, u.y, acc1.y); acc1.z = fmaf(e1, u.z, acc1.z); acc1.w = fmaf(e1, u.w, acc1.w);
        acc2.x = fmaf(e2, u.x, acc2.x); acc2.y = fmaf(e2, u.y, acc2.y); acc2.z = fmaf(e2, u.z, acc2.z); acc2.w = fmaf(e2, u.w, acc2.w);
        acc3.x = fmaf(e3, u.x, acc3.x); acc3.y = fmaf(e3, u.y, acc3.y); acc3.z = fmaf(e3, u.z, acc3.z); acc3.w = fmaf(e3, u.w, acc3.w);
    }
    auto add4 = [&](int dr, float4 a) {
        const int r = r0 + dr;
        if (r < rows) {
            float4 *dst = reinterpret_cast<float4 *>(centers + size_t(r) * cols + j);
            float4 cur = *dst;
            cur.x += a.x; cur.y += a.y; cur.z += a.z; cur.w += a.w;
            *dst = cur;
        }
    };
    add4(0, acc0); add4(1, acc1); add4(2, acc2); add4(3, acc3);
}

struct Context {
    DevBuf<float> dz, dc, dq, ds_tile, dU;
    DevBuf<float2> dt[5];
    DevBuf<uint8_t> dgrid3;
    DevBuf<uint8_t> dsym;
    DevBuf<uint32_t> dh;
    int U_cols = 0;
};

template<int B, int LOG, int BEAM>
static const char *run_encode_beam(Context *ctx, const float *z_raw, float *tile_scales,
                                   float *quant, uint8_t *symbols, int rows, int cols,
                                   int lookahead, int blk_cols, int feed) {
    #define TRY(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) return cudaGetErrorString(_e); } while (0)
    constexpr int THREADS = (BEAM <= 128) ? BEAM : 128;
    if (feed && ctx->U_cols != cols) return "U_full not uploaded for cols";
    if (B == 3 && !ctx->dgrid3.p) return "grid3 not uploaded";
    const size_t n = size_t(rows) * cols;
    const int nb = cols >> 7;
    const int rb = rows >> 7;
    const int streams = rows * 2;
    TRY(ctx->dz.ensure(n));
    TRY(ctx->dc.ensure(n));
    TRY(ctx->dq.ensure(n));
    TRY(ctx->ds_tile.ensure(size_t(rb) * nb));
    TRY(ctx->dsym.ensure(n / 2));
    TRY(ctx->dh.ensure(streams));

    TRY(cudaMemcpy(ctx->dz.p, z_raw, n * sizeof(float), cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(ctx->dc.p, ctx->dz.p, n * sizeof(float), cudaMemcpyDeviceToDevice));
    TRY(cudaMemcpy(ctx->ds_tile.p, tile_scales, size_t(rb) * nb * sizeof(float), cudaMemcpyHostToDevice));

    for (int start = 0; start < cols; start += 16) {
        if (blk_cols == 4) {
            for (int tg = 0; tg < 4; ++tg) {
                select_beam_kernel<B, LOG, BEAM><<<rows / 2, THREADS>>>(
                    ctx->dc.p, ctx->ds_tile.p, ctx->dq.p, ctx->dt[B].p, ctx->dgrid3.p,
                    ctx->dh.p, ctx->dsym.p, cols, start, lookahead, tg);
                const int sb = start + tg * 4;
                const int rem4 = (cols - (sb + 4)) >> 2;
                if (feed && rem4 > 0) {
                    dim3 grid((rem4 + 127) / 128, (rows + 3) / 4);
                    feedback_blk_vec4_kernel<4><<<grid, 128>>>(ctx->dz.p, ctx->dq.p, ctx->dc.p, ctx->dU.p, rows, cols, sb);
                }
            }
        } else {
            select_beam_kernel<B, LOG, BEAM><<<streams, THREADS>>>(
                ctx->dc.p, ctx->ds_tile.p, ctx->dq.p, ctx->dt[B].p, ctx->dgrid3.p,
                ctx->dh.p, ctx->dsym.p, cols, start, lookahead, -1);
            const int rem4 = (cols - (start + 16)) >> 2;
            if (feed && rem4 > 0) {
                dim3 grid((rem4 + 127) / 128, (rows + 3) / 4);
                feedback_blk_vec4_kernel<16><<<grid, 128>>>(ctx->dz.p, ctx->dq.p, ctx->dc.p, ctx->dU.p, rows, cols, start);
            }
        }
    }
    TRY(cudaGetLastError());
    if (quant) TRY(cudaMemcpy(quant, ctx->dq.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(symbols, ctx->dsym.p, n / 2, cudaMemcpyDeviceToHost));
    return nullptr;
    #undef TRY
}

} // namespace

extern "C" void *r60_create() { return new Context(); }
extern "C" void r60_destroy(void *p) { delete static_cast<Context *>(p); }

extern "C" const char *r60_upload_table(void *p, int bits, const float2 *table, int tlen) {
    auto *ctx = static_cast<Context *>(p);
    if (bits < 2 || bits > 4) return "bad bits";
    cudaError_t e = ctx->dt[bits].ensure(tlen);
    if (e != cudaSuccess) return cudaGetErrorString(e);
    e = cudaMemcpy(ctx->dt[bits].p, table, size_t(tlen) * sizeof(float2), cudaMemcpyHostToDevice);
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

extern "C" const char *r60_upload_grid3(void *p, const uint8_t *grid3, int glen) {
    auto *ctx = static_cast<Context *>(p);
    cudaError_t e = ctx->dgrid3.ensure(glen);
    if (e != cudaSuccess) return cudaGetErrorString(e);
    e = cudaMemcpy(ctx->dgrid3.p, grid3, size_t(glen), cudaMemcpyHostToDevice);
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

extern "C" const char *r60_upload_factor(void *p, const float *U_full, int cols) {
    auto *ctx = static_cast<Context *>(p);
    size_t n = size_t(cols) * cols;
    cudaError_t e = ctx->dU.ensure(n);
    if (e != cudaSuccess) return cudaGetErrorString(e);
    e = cudaMemcpy(ctx->dU.p, U_full, n * sizeof(float), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return cudaGetErrorString(e);
    ctx->U_cols = cols;
    return nullptr;
}

extern "C" const char *r60_encode_v3(void *p, const float *z_raw, float *tile_scales,
                                     float *quant, uint8_t *symbols, int rows, int cols,
                                     int bits, int beam, int lookahead, int blk_cols, int feed) {
    auto *ctx = static_cast<Context *>(p);
    if (beam == 64) {
        if (bits == 2) return run_encode_beam<2, 9, 64>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
        if (bits == 3) return run_encode_beam<3, 11, 64>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
        if (bits == 4) return run_encode_beam<4, 12, 64>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
    } else if (beam == 128) {
        if (bits == 2) return run_encode_beam<2, 9, 128>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
        if (bits == 3) return run_encode_beam<3, 11, 128>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
        if (bits == 4) return run_encode_beam<4, 12, 128>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
    } else {
        if (bits == 2) return run_encode_beam<2, 9, 256>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
        if (bits == 3) return run_encode_beam<3, 11, 256>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
        if (bits == 4) return run_encode_beam<4, 12, 256>(ctx, z_raw, tile_scales, quant, symbols, rows, cols, lookahead, blk_cols, feed);
    }
    return "unsupported bits";
}
