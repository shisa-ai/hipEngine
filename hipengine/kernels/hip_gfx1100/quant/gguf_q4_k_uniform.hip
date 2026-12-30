// Uniform GGUF Q4_K: one strip per 16 outputs. Activations have one symmetric
// INT8 scale and one integer sum per 256 values, shared across projections.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "gguf_q4_k_uniform.h"

namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));

__global__ void prepare_groups(const uint16_t* x, signed char* a, int groups) {
    const int lane = threadIdx.x % 32;
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    if (group >= groups) return;
    const int start = group * 256 + lane;
    float values[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        values[j] = __uint_as_float(unsigned(x[start + j * 32]) << 16);
    uniform_write_group(values, a, group, groups);
}

// In the shared decode/prefill layout each byte pairs adjacent outputs.
// Transpose four K rows at a time, retaining both outputs until WMMA.
template<int Pairs, bool Resident>
union WaveStorage {
    unsigned slab[Resident ? 512 : 1];
    float partial[Pairs][32];
};

// Each wave owns disjoint 256-value groups. Issue all operand loads
// before the dependent WMMA chain, as in muse_fractional_q4.
template<int Splits, int Pairs, bool Resident, bool Full, bool Stream = false>
__device__ __forceinline__ void uniform_partials(
    const signed char* a, const int* sums, const float* scales,
    const unsigned* weights, int m, int k, int tile, int first,
    WaveStorage<Pairs, Resident>* storage) {
    const int lane = threadIdx.x % 32, col = lane % 16, wave = threadIdx.x / 32 % Splits;
    const int row = first + col, groups = k / 256;
    float result[Pairs] = {};
    const auto strip = weights + tile * (Resident ? groups * 592 : uniform_strip_words(groups));
    for (int g = wave; g < groups; g += Splits) {
        const auto w = strip + g * (Resident ? 592 : uniform_group_words);
        float scale, minimum;
        if constexpr (Resident) {
            const auto d = reinterpret_cast<const _Float16*>(w);
            const auto meta = reinterpret_cast<const uint8_t*>(w);
            scale = float(d[col]) * meta[64 + col];
            minimum = float(d[16 + col]) * meta[192 + col];
        } else {
            uniform_products(strip, w, groups, g, col, scale, minimum);
        }
        I4 x[16] = {};
        unsigned packed[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (Full || row < m) x[j] = reinterpret_cast<const I4*>(a + row * k + g * 256)[j];
            if constexpr (Resident) {
                packed[j] = w[80 + (j / 4) * 128 + (lane / 2) * 8 + lane % 2 + (j % 4) * 2];
            } else if constexpr (Stream) {
                // Only the packed codes are single-use. Keep activations and factors ordinary.
                packed[2 * j] = __builtin_nontemporal_load(w + 16 * (1 + j * 2) + col);
                packed[2 * j + 1] = __builtin_nontemporal_load(w + 16 * (2 + j * 2) + col);
            } else {
                packed[2 * j] = w[16 * (1 + j * 2) + col];
                packed[2 * j + 1] = w[16 * (2 + j * 2) + col];
            }
        }
        float factor;
        int offset;
        if constexpr (Full) {
            const int i = (first + col) * groups + g;
            factor = scales[i];
            offset = sums[i];
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (Resident) {
            __builtin_amdgcn_wave_barrier();  // Finish reads of the previous group.
            // Lane L owns four K values and four output pairs in each 64-K panel.
            #pragma unroll
            for (int panel = 0; panel < 4; ++panel) {
                const auto q = packed + 4 * panel;
                const unsigned a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
                const unsigned lo01 = __builtin_amdgcn_perm(a1, a0, 0x05010400);
                const unsigned hi01 = __builtin_amdgcn_perm(a1, a0, 0x07030602);
                const unsigned lo23 = __builtin_amdgcn_perm(a3, a2, 0x05010400);
                const unsigned hi23 = __builtin_amdgcn_perm(a3, a2, 0x07030602);
                auto dst = storage[wave].slab + panel * 128 + lane * 4;
                dst[0] = __builtin_amdgcn_perm(lo23, lo01, 0x05040100);
                dst[1] = __builtin_amdgcn_perm(lo23, lo01, 0x07060302);
                dst[2] = __builtin_amdgcn_perm(hi23, hi01, 0x05040100);
                dst[3] = __builtin_amdgcn_perm(hi23, hi01, 0x07060302);
            }
            __builtin_amdgcn_wave_barrier();
        }
        I8 dot = {};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            constexpr unsigned mask = 0x0f0f0f0f;
            I4 b;
            if constexpr (Resident) {
                const auto src = storage[wave].slab + j * 32 + (col / 8) * 4 + (col / 2) % 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) b[i] = (src[i * 8] >> (4 * (col % 2))) & mask;
            } else {
                const unsigned u = packed[2 * j], v = packed[2 * j + 1];
                b = I4{int(u & mask), int((u >> 4) & mask), int(v & mask), int((v >> 4) & mask)};
            }
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x[j], true, b, dot, false);
        }
        #pragma unroll
        for (int j = 0; j < Pairs; ++j) {
            const int r = first + 2 * j + lane / 16;
            if (Full || r < m) {
                const int i = r * groups + g;
                result[j] += (Full ? __shfl(factor, 2 * j + lane / 16, 16) : scales[i]) *
                             (scale * float(dot[j]) - minimum * (Full ? __shfl(offset, 2 * j + lane / 16, 16) : sums[i]));
            }
        }
    }
    // A wave only overwrites its own transpose after all lanes finish reading.
    if constexpr (Resident) __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (int j = 0; j < Pairs; ++j) storage[wave].partial[j][lane] = result[j];
    __syncthreads();
}

__device__ __forceinline__ uint16_t round_bf16(float value) {
    // Match convert/cast.hip's round-to-nearest-even after reduction.
    const unsigned bits = __float_as_uint(value);
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

template<int Splits, int Pairs, bool Resident, bool Full, bool Stream = false, typename Out>
__device__ __forceinline__ void uniform_tile(
    const signed char* a, const int* sums, const float* scales,
    const unsigned* weights, Out* y, int m, int k, int n, int tile,
    WaveStorage<Pairs, Resident>* storage) {
    const int first = blockIdx.y * 16;
    uniform_partials<Splits, Pairs, Resident, Full, Stream>(a, sums, scales, weights, m, k, tile, first, storage);
    const int lane = threadIdx.x % 32, col = lane % 16, wave = threadIdx.x / 32 % Splits;
    for (int j = wave; j < Pairs; j += Splits) {
        const int r = first + 2 * j + lane / 16;
        if (Full || r < m) {
            float total = 0;
            #pragma unroll
            for (int i = 0; i < Splits; ++i) total += storage[i].partial[j][lane];
            if constexpr (sizeof(Out) == 2) {
                y[r * n + tile * 16 + col] = round_bf16(total);
            } else {
                y[r * n + tile * 16 + col] = total;
            }
        }
    }
}

template<int Splits, int Pairs, bool Resident, bool Full = false, bool Stream = false, typename Out = float>
__global__ __launch_bounds__(Splits * 32, 1)
void uniform_project(const signed char* a, const int* sums, const float* scales,
                     const unsigned* weights, Out* y, int m, int k, int n) {
    __shared__ __align__(16) WaveStorage<Pairs, Resident> storage[Splits];
    uniform_tile<Splits, Pairs, Resident, Full, Stream>(a, sums, scales, weights, y, m, k, n, blockIdx.x, storage);
}

// Pair whole aligned tiles instead of interleaving half a tile from each
// matrix. All sixteen waves reach the same barrier in uniform_partials.
__global__ __launch_bounds__(512, 1)
void uniform_project_swiglu(const signed char* a, const unsigned* gate, const unsigned* up,
                             uint16_t* product, int k, int n) {
    __shared__ WaveStorage<8, false> storage[2][8];
    const auto sums = reinterpret_cast<const int*>(a + 16 * k);
    const auto scales = reinterpret_cast<const float*>(sums + 16 * (k / 256));
    const int half = threadIdx.x / 256;
    // Hoist the strip base out of the group loop to limit register pressure.
    const auto weights = (half ? up : gate) + blockIdx.x * uniform_strip_words(k / 256);
    uniform_partials<8, 8, false, true>(a, sums, scales, weights, 16, k, 0, 0, storage[half]);
    if (half) return;
    const int row = threadIdx.x / 16, col = threadIdx.x % 16;
    const int lane = col + 16 * (row % 2);
    float g = 0.f, u = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        g += storage[0][i].partial[row / 2][lane];
        u += storage[1][i].partial[row / 2][lane];
    }
    // Preserve both projection roundings before the BF16 SwiGLU product.
    g = __uint_as_float(unsigned(round_bf16(g)) << 16);
    u = __uint_as_float(unsigned(round_bf16(u)) << 16);
    product[row * n + blockIdx.x * 16 + col] = round_bf16(g * (1.f / (1.f + expf(-g))) * u);
}

// Narrow, equal-width projections of the same rows. Copy the pointers into
// the launch arguments: no device table to update, even for short tails.
struct NarrowBatch {
    const unsigned* weights[16];
    uint16_t* outputs[16];
};

template<int Pairs, bool Full>
__global__ __launch_bounds__(512, 1)
void uniform_project_narrow_batch(const signed char* a, NarrowBatch batch, int m, int k, int n) {
    __shared__ __align__(16) WaveStorage<Pairs, false> storage[16];
    const auto sums = reinterpret_cast<const int*>(a + m * k);
    const auto scales = reinterpret_cast<const float*>(sums + m * (k / 256));
    const int plane = blockIdx.z;
    uniform_tile<16, Pairs, false, Full>(a, sums, scales, batch.weights[plane], batch.outputs[plane],
                                        m, k, n, blockIdx.x, storage);
}

struct Segment {
    const unsigned* weights;
    uint16_t* out;
    int n, start;
};

// The segments are copied into the launch arguments, not read through host
// pointers at replay. Each block follows one path through the tile barrier.
template<int Waves, bool Stream = false>
__global__ __launch_bounds__(Waves * 32, 1)
void uniform_project_group(const signed char* a, int k, Segment p, Segment q, Segment r, Segment s) {
    __shared__ __align__(16) WaveStorage<8, false> storage[Waves];
    const int block = blockIdx.x;
    const Segment seg = block >= s.start ? s : block >= r.start ? r : block >= q.start ? q : p;
    const auto sums = reinterpret_cast<const int*>(a + 16 * k);
    const auto scales = reinterpret_cast<const float*>(sums + 16 * (k / 256));
    const int tile = block - seg.start;
    if constexpr (Waves == 16) {
        if (seg.n > 1024) {
            // Two wide tiles per block, each with its original eight partials.
            const int half = threadIdx.x / 256;
            uniform_tile<8, 8, false, true, Stream>(a, sums, scales, seg.weights, seg.out,
                                                   16, k, seg.n, 2 * tile + half, storage + 8 * half);
            return;
        }
    }
    uniform_tile<Waves, 8, false, true, Stream>(a, sums, scales, seg.weights, seg.out, 16, k, seg.n, tile, storage);
}

template<int Splits, bool Resident = false, bool Stream = false, typename Out = float>
void launch(const signed char* a, const unsigned* w, Out* out,
            int m, int k, int n, hipStream_t stream) {
    const auto sums = reinterpret_cast<const int*>(a + m * k);
    const auto scales = reinterpret_cast<const float*>(sums + m * (k / 256));
    const dim3 grid(n / 16, (m + 15) / 16);
    if (m == 16)
        uniform_project<Splits, 8, Resident, true, Stream><<<grid, Splits * 32, 0, stream>>>(
            a, sums, scales, w, out, m, k, n);
    else if (m <= 8)
        uniform_project<Splits, 4, Resident><<<grid, Splits * 32, 0, stream>>>(a, sums, scales, w, out, m, k, n);
    else
        uniform_project<Splits, 8, Resident><<<grid, Splits * 32, 0, stream>>>(a, sums, scales, w, out, m, k, n);
}
}

extern "C" int uniform_prepare(const uint16_t* x, signed char* a, int m, int k, hipStream_t stream) {
    const int groups = m * (k / 256);
    prepare_groups<<<(groups + 3) / 4, 128, 0, stream>>>(x, a, groups);
    return hipGetLastError();
}

extern "C" int uniform_t16_project_f32(const signed char* a, const unsigned* w, float* out,
                                       int m, int k, int n, hipStream_t stream) {
    if (n <= 1024) launch<16, true>(a, w, out, m, k, n, stream);
    else launch<8, true>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}

extern "C" int uniform_t16_project_bf16(const signed char* a, const unsigned* w, uint16_t* out,
                                        int m, int k, int n, hipStream_t stream) {
    if (n <= 1024) launch<16, true>(a, w, out, m, k, n, stream);
    else launch<8, true>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}

extern "C" int uniform_swiglu_bf16(const signed char* a, const unsigned* gate, const unsigned* up,
                                    uint16_t* product, int k, int n, hipStream_t stream) {
    uniform_project_swiglu<<<n / 16, 512, 0, stream>>>(a, gate, up, product, k, n);
    return hipGetLastError();
}

extern "C" int uniform_narrow_batch_bf16(const signed char* a, const unsigned* const* weights,
                                          uint16_t* const* outputs, int count, int m, int k, int n,
                                          hipStream_t stream) {
    if (!a || !weights || !outputs || count < 2 || count > 16 || m <= 0 || m > 16 ||
        k <= 0 || k % 256 || n <= 0 || n > 1024 || n % 16) return hipErrorInvalidValue;
    NarrowBatch batch{};
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i]) return hipErrorInvalidValue;
        batch.weights[i] = weights[i];
        batch.outputs[i] = outputs[i];
    }
    // Match launch<16>: keep the full tile and the two partial-row schedules.
    const dim3 grid(n / 16, 1, count);
    if (m == 16)
        uniform_project_narrow_batch<8, true><<<grid, 512, 0, stream>>>(a, batch, m, k, n);
    else if (m <= 8)
        uniform_project_narrow_batch<4, false><<<grid, 512, 0, stream>>>(a, batch, m, k, n);
    else
        uniform_project_narrow_batch<8, false><<<grid, 512, 0, stream>>>(a, batch, m, k, n);
    return hipGetLastError();
}

extern "C" int uniform_group_bf16(const signed char* a, const unsigned* const* weights,
                                   uint16_t* const* outputs, const int* widths,
                                   int count, int k, hipStream_t stream) {
    if (count < 2 || count > 4) return hipErrorInvalidValue;
    bool narrow = false;
    for (int i = 0; i < count; ++i) narrow |= widths[i] <= 1024;
    int blocks = 0;
    Segment seg[4] = {};
    for (int i = 0; i < 4; ++i) {
        seg[i].start = blocks;
        if (i >= count) continue;
        const int width = narrow && widths[i] > 1024 ? 32 : 16;
        if (widths[i] <= 0 || widths[i] % width) return hipErrorInvalidValue;
        seg[i] = {weights[i], outputs[i], widths[i], blocks};
        blocks += widths[i] / width;
    }
    // The four-plane Q/K/V/gate group and its output benefit together.
    // The draft's three-plane group retains its ordinary loads.
    if (narrow && count == 4)
        uniform_project_group<16, true><<<blocks, 512, 0, stream>>>(a, k, seg[0], seg[1], seg[2], seg[3]);
    else if (narrow) uniform_project_group<16><<<blocks, 512, 0, stream>>>(a, k, seg[0], seg[1], seg[2], seg[3]);
    else uniform_project_group<8><<<blocks, 256, 0, stream>>>(a, k, seg[0], seg[1], seg[2], seg[3]);
    return hipGetLastError();
}

extern "C" int uniform_project_bf16(const signed char* a, const unsigned* w, uint16_t* out,
                                    int m, int k, int n, hipStream_t stream) {
    if (n <= 1024) launch<16>(a, w, out, m, k, n, stream);
    else launch<8>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}

extern "C" int uniform_attention_output_bf16(const signed char* a, const unsigned* w, uint16_t* out,
                                             int m, int k, int n, hipStream_t stream) {
    if (m != 16 || n <= 1024) return uniform_project_bf16(a, w, out, m, k, n, stream);
    launch<8, false, true>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}

extern "C" int uniform_project_f32(const signed char* a, const unsigned* w, float* out,
                                   int m, int k, int n, hipStream_t stream) {
    if (n <= 1024) launch<16>(a, w, out, m, k, n, stream);
    else launch<8>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}
