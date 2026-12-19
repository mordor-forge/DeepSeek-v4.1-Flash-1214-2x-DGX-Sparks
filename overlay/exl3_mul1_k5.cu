#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

// Exact ExLlamaV3 mul1 codebook (cb == 2) from exllamav3_exllamav3_ext_quant_codebook.cuh
__device__ __forceinline__ float decode_mul1_f(uint32_t x) {
    x *= 0x83DCD12Du;
    uint32_t sum = __dp4a(x, 0x01010101u, 0x6400u);
    __half h = __ushort_as_half((uint16_t)sum);
    __half k_inv = __ushort_as_half(0x1eee);   //  0.00677
    __half k_bias = __ushort_as_half(0xc931);  // -10.39
    return __half2float(__hfma(h, k_inv, k_bias));
}

__global__ void build_mul1_lut_kernel(float* __restrict__ lut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 65536) {
        lut[idx] = decode_mul1_f((uint32_t)idx);
    }
}

__device__ __forceinline__ uint32_t swap16_u32(uint32_t x) {
    return (x >> 16) | (x << 16);
}

// Exact pack_trellis_kernel<K> from exllamav3_exllamav3_ext_quant_pack.cu
template <int K>
__global__ __launch_bounds__(128)
void pack_trellis_k_kernel(uint16_t* __restrict__ g_packed, const uint16_t* __restrict__ g_unpacked, int n_tiles) {
    constexpr int packed_size = 256 * K / 16;
    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    __shared__ uint16_t s_unpacked[256];
    __shared__ uint16_t s_packed[packed_size];
    int t = threadIdx.x;
    const uint16_t* src = g_unpacked + (size_t)tile * 256;
    uint16_t* dst = g_packed + (size_t)tile * packed_size;
    ((uint32_t*)s_unpacked)[t] = ((const uint32_t*)src)[t];
    __syncthreads();
    if (t < 16) {
        int i = 16 * t;
        int j = K * t;
        int k = 32;
        uint32_t buf = 0;
        for (int n = 0; n < 16; ++n) {
            uint32_t v = (uint32_t)s_unpacked[i] & ((1u << K) - 1u);
            k -= K;
            buf |= (v << k);
            if (k <= 16) {
                s_packed[j++] = (uint16_t)(buf >> 16);
                buf <<= 16;
                k += 16;
            }
            ++i;
        }
    }
    __syncthreads();
    if (t < packed_size / 2) {
        ((uint32_t*)dst)[t] = swap16_u32(((uint32_t*)s_packed)[t]);
    }
}

// Exact unpack_trellis_kernel<K> from exllamav3_exllamav3_ext_quant_pack.cu
template <int K>
__global__ __launch_bounds__(128)
void unpack_trellis_k_kernel(uint16_t* __restrict__ g_unpacked, const uint16_t* __restrict__ g_packed, int n_tiles) {
    constexpr int packed_size = 256 * K / 16;
    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    __shared__ uint16_t s_packed[packed_size];
    int t = threadIdx.x;
    const uint16_t* src = g_packed + (size_t)tile * packed_size;
    uint16_t* dst = g_unpacked + (size_t)tile * 256;
    if (t < packed_size / 2) {
        ((uint32_t*)s_packed)[t] = ((const uint32_t*)src)[t];
    }
    __syncthreads();
    int b0 = t * 2 * K + K - 16 + 256 * K;
    int b1 = b0 + K;
    int b2 = b1 + 16;
    int i0 = b0 / 32;
    int i1 = (b2 - 1) / 32;
    int s1 = (i1 + 1) * 32 - b2;
    uint32_t a = ((uint32_t*)s_packed)[i0 % (K * 256 / 32)];
    uint32_t b = ((uint32_t*)s_packed)[i1 % (K * 256 / 32)];
    uint32_t w1 = __funnelshift_r(b, a, s1);
    uint32_t w0 = w1 >> K;
    w0 &= 0xffffu;
    w1 &= 0xffffu;
    ((uint32_t*)dst)[t] = (w1 << 16) | w0;
}

// Exact tail-biting Viterbi encoder for K=5 (2048 states, 32 predecessors per next-state)
// State s_m in [0..2047] = previous 11 bits.
// Next state s_{m+1} = ((s_m << 5) | sym) & 0x7FF.
// Wait: looking backwards from s_{m+1} (11 bits = [top 6 bits = low 6 bits of s_m | low 5 bits = sym]):
//   sym = s_{m+1} & 31
//   s_m = (p << 6) | (s_{m+1} >> 5)   for p in 0..31!
//   word_16 = (s_m << 5) | sym = (p << 11) | s_{m+1}!!
// WHOA!! Notice word_16 = (p << 11) | ns! Every predecessor p in 0..31 maps directly to a unique 16-bit word!
__global__ __launch_bounds__(256)
void viterbi_k5_tailbiting_kernel(
    const float* __restrict__ tiles_in,   // [n_tiles, 256] in tensor_core_perm order
    const float* __restrict__ mul1_lut,   // [65536]
    uint8_t* __restrict__ temp_edges,     // [n_tiles, 256, 2048]
    uint16_t* __restrict__ out_words,     // [n_tiles, 256] exact 16-bit ring windows
    int n_tiles
) {
    int tile = blockIdx.x;
    if (tile >= n_tiles) return;

    __shared__ float s_x[256];
    __shared__ float cost_a[2048];
    __shared__ float cost_b[2048];
    __shared__ int s_anchor;

    int t = threadIdx.x; // 0..255
    s_x[t] = tiles_in[(size_t)tile * 256 + t];
    uint8_t* edges = temp_edges + (size_t)tile * 256 * 2048;

    // ---- Pass 1: Free-start forward pass over steps 0..255 to find steady-state cyclic anchor at m=128 ----
    for (int s = t; s < 2048; s += 256) cost_a[s] = 0.0f;
    __syncthreads();

    float* c_prev = cost_a;
    float* c_curr = cost_b;

    for (int step = 0; step < 256; ++step) {
        float target = s_x[step];
        uint8_t* e_row = edges + (size_t)step * 2048;
        for (int ns = t; ns < 2048; ns += 256) {
            int low6 = ns >> 5;
            float best_c = 1e30f;
            int best_p = 0;
            #pragma unroll 4
            for (int p = 0; p < 32; ++p) {
                int ps = (p << 6) | low6;
                int w16 = (p << 11) | ns;
                float d = mul1_lut[w16] - target;
                float c = c_prev[ps] + d * d;
                if (c < best_c) {
                    best_c = c;
                    best_p = p;
                }
            }
            c_curr[ns] = best_c;
            e_row[ns] = (uint8_t)best_p;
        }
        __syncthreads();
        float* tmp = c_prev; c_prev = c_curr; c_curr = tmp;
    }

    // Thread 0 finds best end state and traces back 128 steps to get exact steady-state anchor s_128
    if (t == 0) {
        int best_s = 0;
        float best_c = c_prev[0];
        for (int s = 1; s < 2048; ++s) {
            if (c_prev[s] < best_c) { best_c = c_prev[s]; best_s = s; }
        }
        int cur = best_s;
        for (int step = 255; step >= 128; --step) {
            int p = (int)edges[(size_t)step * 2048 + cur];
            cur = (p << 6) | (cur >> 5);
        }
        s_anchor = cur; // state entering step 128!
    }
    __syncthreads();

    // ---- Pass 2: Exact tail-biting pass starting at step 128 in state s_anchor, wrapping 128..255, 0..127 -> s_anchor ----
    int anchor = s_anchor;
    for (int s = t; s < 2048; s += 256) cost_a[s] = (s == anchor) ? 0.0f : 1e20f;
    __syncthreads();

    c_prev = cost_a;
    c_curr = cost_b;

    for (int k = 0; k < 256; ++k) {
        int step = (128 + k) & 255;
        float target = s_x[step];
        uint8_t* e_row = edges + (size_t)k * 2048;
        for (int ns = t; ns < 2048; ns += 256) {
            int low6 = ns >> 5;
            float best_c = 1e30f;
            int best_p = 0;
            #pragma unroll 4
            for (int p = 0; p < 32; ++p) {
                int ps = (p << 6) | low6;
                int w16 = (p << 11) | ns;
                float d = mul1_lut[w16] - target;
                float c = c_prev[ps] + d * d;
                if (c < best_c) {
                    best_c = c;
                    best_p = p;
                }
            }
            c_curr[ns] = best_c;
            e_row[ns] = (uint8_t)best_p;
        }
        __syncthreads();
        float* tmp = c_prev; c_prev = c_curr; c_curr = tmp;
    }

    // Thread 0 traces back from anchor at k=255 down to k=0 -> exact tail-biting 16-bit words!
    if (t == 0) {
        uint16_t* dst = out_words + (size_t)tile * 256;
        int cur = anchor;
        for (int k = 255; k >= 0; --k) {
            int step = (128 + k) & 255;
            int p = (int)edges[(size_t)k * 2048 + cur];
            dst[step] = (uint16_t)((p << 11) | cur);
            cur = (p << 6) | (cur >> 5);
        }
    }
}

extern "C" {

int exl3_build_mul1_lut(float* d_lut) {
    build_mul1_lut_kernel<<<256, 256>>>(d_lut);
    return (int)cudaGetLastError();
}

int exl3_unpack_k5(uint16_t* d_unpacked, const uint16_t* d_packed, int n_tiles) {
    unpack_trellis_k_kernel<5><<<n_tiles, 128>>>(d_unpacked, d_packed, n_tiles);
    return (int)cudaGetLastError();
}

int exl3_unpack_k4(uint16_t* d_unpacked, const uint16_t* d_packed, int n_tiles) {
    unpack_trellis_k_kernel<4><<<n_tiles, 128>>>(d_unpacked, d_packed, n_tiles);
    return (int)cudaGetLastError();
}

int exl3_pack_k5(uint16_t* d_packed, const uint16_t* d_unpacked, int n_tiles) {
    pack_trellis_k_kernel<5><<<n_tiles, 128>>>(d_packed, d_unpacked, n_tiles);
    return (int)cudaGetLastError();
}

int exl3_encode_k5(const float* d_tiles, const float* d_lut, uint8_t* d_edges, uint16_t* d_words, int n_tiles) {
    viterbi_k5_tailbiting_kernel<<<n_tiles, 256>>>(d_tiles, d_lut, d_edges, d_words, n_tiles);
    return (int)cudaGetLastError();
}

} // extern "C"
