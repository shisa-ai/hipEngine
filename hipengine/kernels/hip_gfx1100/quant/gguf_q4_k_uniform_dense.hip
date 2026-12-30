// Non-INT8 consumers of the same matrix-ready Q4_K tiles as the fast verifier.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "gguf_q4_k_uniform.h"

namespace {
using F8 = float __attribute__((ext_vector_type(8)));
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using U8 = uint16_t __attribute__((ext_vector_type(8)));

__device__ inline uint16_t rounded(float v) {
    const unsigned u = __float_as_uint(v);
    return (u + 0x7fffU + ((u >> 16) & 1)) >> 16;
}

__device__ inline float bf16(uint16_t x) { return __uint_as_float(unsigned(x) << 16); }

__device__ inline float unpack(unsigned q, int i, float scale, float minimum) {
    const int shift = (i % 4) * 8 + (i / 4) * 4;
    return float((q >> shift) & 15) * scale - minimum;
}

// One row benefits from four waves per strip. Multiple rows amortize
// each weight read across more outputs with two waves per strip.
template<int Rows> constexpr int exact_threads = Rows == 1 ? 128 : 64;

// Preserve the ordinary T16 decode reduction: each lane consumes eight
// consecutive K values in increasing order, then reduce across wave32.
template<int Rows>
__global__ __launch_bounds__(exact_threads<Rows>, 1)
void uniform_exact(const uint16_t* __restrict__ x, const unsigned* __restrict__ tiles,
                   uint16_t* __restrict__ out, int k, int n) {
    constexpr int columns = 16 * 32 / exact_threads<Rows>;
    const int lane = threadIdx.x % 32, first = (threadIdx.x / 32) * columns;
    float acc[Rows][columns] = {};
    const auto strip = tiles + blockIdx.x * uniform_strip_words(k / 256);
    for (int g = 0; g < k / 256; ++g) {
        const auto w = strip + g * uniform_group_words;
        U8 a[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            a[r] = *reinterpret_cast<const U8*>(x + r * k + g * 256 + lane * 8);
        // Decode one factor pair per lane. The first lanes broadcast
        // the factors for the wave's columns, preserving every FP32 bit.
        float sc, mn;
        uniform_products(strip, w, k / 256, g, first + lane % columns, sc, mn);
        using Words = unsigned __attribute__((ext_vector_type(4)));
        const auto codes = reinterpret_cast<const Words*>(w + 16 + lane * 16 + first);
        Words words[columns / 4];
        #pragma unroll
        for (int j = 0; j < columns / 4; ++j) words[j] = codes[j];
        // Issue both vector loads before the longer multirow FMA chain.
        if constexpr (Rows > 1) __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int c = 0; c < columns; ++c) {
            const unsigned q = words[c / 4][c % 4];
            const float scale = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(sc), c));
            const float minimum = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(mn), c));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = unpack(q, i, scale, minimum);
                #pragma unroll
                for (int r = 0; r < Rows; ++r) acc[r][c] = fmaf(bf16(a[r][i]), v, acc[r][c]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int c = 0; c < columns; ++c) {
            float v = acc[r][c];
            #pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_down(v, d, 32);
            if (!lane) out[r * n + blockIdx.x * 16 + first + c] = rounded(0.0f + v);
        }
    }
}

// Four waves decode 16 columns of a K256 slab. Keep the padded stride
// and K16 accumulation order of the ordinary shared-B prefill owner.
template<int Tiles, int Rows, bool HalfInput, int Waves = 8>
__global__ __launch_bounds__(Waves * 32, 1)
void uniform_prefill(const uint16_t* __restrict__ x, const unsigned* __restrict__ tiles,
                     uint16_t* __restrict__ out, int m, int k, int n) {
    constexpr int stride = 272;
    __shared__ __align__(1024) _Float16 slab[Tiles * 16 * stride];
    const int lane = threadIdx.x % 32, col = lane % 16, wave = threadIdx.x / 32;
    const int row = (blockIdx.y * Waves + wave) * Rows * 16;
    F8 acc[Tiles][Rows] = {};
    for (int g = 0; g < k / 256; ++g) {
        #pragma unroll
        for (int first = 0; first < Tiles; first += Waves / 4) {
            const int t = first + threadIdx.x / 128;
            if (t >= Tiles) continue;
            const int strip = min(int(blockIdx.x) * Tiles + t, n / 16 - 1);
            const auto base = tiles + strip * uniform_strip_words(k / 256);
            const auto w = base + g * uniform_group_words;
            const int panel = (threadIdx.x / 16) % 8;
            float scale, minimum;
            uniform_products(base, w, k / 256, g, col, scale, minimum);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned q = w[16 + (panel * 4 + i) * 16 + col];
                H8 h;
                #pragma unroll
                for (int l = 0; l < 8; ++l) h[l] = _Float16(unpack(q, l, scale, minimum));
                *reinterpret_cast<H8*>(slab + (t * 16 + col) * stride + panel * 32 + i * 8) = h;
            }
        }
        __syncthreads();
        // Inactive waves still participate in both slab barriers.
        if (row < m) {
            // Queue four pairs of activation fragments on long FP16 slabs.
            // Clamping only affects rows masked at the final store. It keeps
            // the loads together without a branch between successive pairs.
            constexpr int steps = HalfInput && Rows == 2 ? 4 : 1;
            #pragma unroll 1
            for (int j = 0; j < 16; j += steps) {
                H16 a[steps][Rows] = {};
                #pragma unroll
                for (int s = 0; s < steps; ++s) {
                    #pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        int i = row + r * 16 + col;
                        if constexpr (steps > 1) i = min(i, m - 1);
                        else if (i >= m) continue;
                        const auto src = x + i * k + g * 256 + (j + s) * 16;
                        if constexpr (HalfInput) a[s][r] = *reinterpret_cast<const H16*>(src);
                        else {
                            #pragma unroll
                            for (int l = 0; l < 16; ++l) a[s][r][l] = _Float16(bf16(src[l]));
                        }
                    }
                }
                if constexpr (steps > 1) __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int s = 0; s < steps; ++s) {
                    #pragma unroll
                    for (int t = 0; t < Tiles; ++t) {
                        const auto b = *reinterpret_cast<const H16*>(slab + (t * 16 + col) * stride + (j + s) * 16);
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r)
                            acc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[s][r], b, acc[t][r]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        const int c = (blockIdx.x * Tiles + t) * 16 + col;
        if (c >= n) continue;
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int y = row + 16 * r + 2 * i + lane / 16;
                if (y < m) out[y * n + c] = rounded(acc[t][r][i]);
            }
        }
    }
}
}

extern "C" int uniform_matrix_exact(const uint16_t* x, const unsigned* w, uint16_t* y,
                                    int m, int k, int n, hipStream_t stream) {
    #define ROWS(M) case M: uniform_exact<M><<<n / 16, exact_threads<M>, 0, stream>>>(x, w, y, k, n); break
    switch (m) {
        ROWS(1); ROWS(2); ROWS(3); ROWS(4);
        ROWS(5); ROWS(6); ROWS(7); ROWS(8);
        default: return hipErrorInvalidValue;
    }
    #undef ROWS
    return hipGetLastError();
}

extern "C" int uniform_matrix_prefill(const uint16_t* x, const unsigned* w, uint16_t* y,
                                      int m, int k, int n, int half_input, hipStream_t stream) {
    #define PREFILL(T, R, H) uniform_prefill<T, R, H><<<dim3((n + 16*T - 1) / (16*T), \
        (m + 128*R - 1) / (128*R)), 256, 0, stream>>>(x, w, y, m, k, n)
    if (!half_input) PREFILL(4, 1, false);
    // Short tails expose more parallel work with narrower slabs. Once
    // four waves consume each strip, share activation loads across two.
    else if (m <= 48) uniform_prefill<1, 1, true, 4><<<n / 16, 128, 0, stream>>>(x, w, y, m, k, n);
    else if (m <= 64) PREFILL(2, 1, true);
    else if (n <= 1024) PREFILL(3, 1, true);
    else if (m <= 128) PREFILL(4, 1, true);
    else if (n <= 4096) PREFILL(6, 2, true);
    else if (n <= 6656) PREFILL(5, 2, true);
    else PREFILL(4, 2, true);
    #undef PREFILL
    return hipGetLastError();
}
