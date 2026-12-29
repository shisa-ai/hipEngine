// Uniform GGUF Q4_K: two FP32 factors and 32 four-byte words per column.
// The layout is [N/16, K/256, 34, 16]. Activations have one symmetric
// INT8 scale and one integer sum per 256 values, shared across projections.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));

__global__ void prepare_groups(const uint16_t* x, signed char* a, int* sums,
                               float* scales, int groups) {
    const int lane = threadIdx.x % 32;
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    if (group >= groups) return;
    const int start = group * 256 + lane;
    float values[8], peak = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        values[j] = __uint_as_float(unsigned(x[start + j * 32]) << 16);
        peak = fmaxf(peak, fabsf(values[j]));
    }
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    const float scale = fmaxf(peak / 127.f, 0x1p-24f);
    int sum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q = max(-127, min(127, __float2int_rn(values[j] / scale)));
        a[start + j * 32] = q;
        sum += q;
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
    if (!lane) {
        sums[group] = sum;
        scales[group] = scale;
    }
}

// Each wave owns disjoint 256-value groups. As in muse_fractional_q4,
// issue all operand loads before the dependent WMMA chain. Binding the
// launch size keeps both variants out of private memory on gfx1100.
template<int Splits, int Pairs, bool Resident, bool Full = false, typename Out = float>
__global__ __launch_bounds__(Splits * 32, 1)
void uniform_project(const signed char* a, const int* sums, const float* scales,
                     const unsigned* weights, Out* y, int m, int k, int n) {
    const int lane = threadIdx.x % 32, col = lane % 16, wave = threadIdx.x / 32;
    const int tile = blockIdx.x, first = blockIdx.y * 16;
    const int row = first + col, groups = k / 256;
    // In the shared decode/prefill layout each byte pairs adjacent outputs.
    // Transpose four K rows at a time, retaining both outputs until WMMA.
    union WaveStorage {
        unsigned slab[Resident ? 512 : 1];
        float partial[Pairs][32];
    };
    __shared__ __align__(16) WaveStorage storage[Splits];
    float result[Pairs] = {};
    for (int g = wave; g < groups; g += Splits) {
        const auto w = weights + (tile * groups + g) * (Resident ? 592 : 544);
        float scale, minimum;
        if constexpr (Resident) {
            const auto d = reinterpret_cast<const _Float16*>(w);
            const auto meta = reinterpret_cast<const uint8_t*>(w);
            scale = float(d[col]) * meta[64 + col];
            minimum = float(d[16 + col]) * meta[192 + col];
        } else {
            scale = __uint_as_float(w[col]);
            minimum = __uint_as_float(w[16 + col]);
        }
        I4 x[16] = {};
        unsigned packed[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (Full || row < m) x[j] = reinterpret_cast<const I4*>(a + row * k + g * 256)[j];
            if constexpr (Resident) {
                packed[j] = w[80 + (j / 4) * 128 + (lane / 2) * 8 + lane % 2 + (j % 4) * 2];
            } else {
                packed[2 * j] = w[16 * (2 + j * 2) + col];
                packed[2 * j + 1] = w[16 * (3 + j * 2) + col];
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
    for (int j = wave; j < Pairs; j += Splits) {
        const int r = first + 2 * j + lane / 16;
        if (Full || r < m) {
            float total = 0;
            #pragma unroll
            for (int i = 0; i < Splits; ++i) total += storage[i].partial[j][lane];
            if constexpr (sizeof(Out) == 2) {
                // Match convert/cast.hip's round-to-nearest-even after reduction.
                const unsigned bits = __float_as_uint(total);
                y[r * n + tile * 16 + col] = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
            } else {
                y[r * n + tile * 16 + col] = total;
            }
        }
    }
}

template<int Splits, bool Resident = false, typename Out = float>
void launch(const signed char* a, const unsigned* w, Out* out,
            int m, int k, int n, hipStream_t stream) {
    const auto sums = reinterpret_cast<const int*>(a + m * k);
    const auto scales = reinterpret_cast<const float*>(sums + m * (k / 256));
    const dim3 grid(n / 16, (m + 15) / 16);
    if (m == 16)
        uniform_project<Splits, 8, Resident, true><<<grid, Splits * 32, 0, stream>>>(a, sums, scales, w, out, m, k, n);
    else if (m <= 8)
        uniform_project<Splits, 4, Resident><<<grid, Splits * 32, 0, stream>>>(a, sums, scales, w, out, m, k, n);
    else
        uniform_project<Splits, 8, Resident><<<grid, Splits * 32, 0, stream>>>(a, sums, scales, w, out, m, k, n);
}
}

extern "C" int uniform_prepare(const uint16_t* x, signed char* a, int m, int k, hipStream_t stream) {
    const int groups = m * (k / 256);
    auto sums = reinterpret_cast<int*>(a + m * k);
    auto scales = reinterpret_cast<float*>(sums + groups);
    prepare_groups<<<(groups + 3) / 4, 128, 0, stream>>>(x, a, sums, scales, groups);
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

extern "C" int uniform_project_bf16(const signed char* a, const unsigned* w, uint16_t* out,
                                    int m, int k, int n, hipStream_t stream) {
    if (n <= 1024) launch<16>(a, w, out, m, k, n, stream);
    else launch<8>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}

extern "C" int uniform_project_f32(const signed char* a, const unsigned* w, float* out,
                                   int m, int k, int n, hipStream_t stream) {
    if (n <= 1024) launch<16>(a, w, out, m, k, n, stream);
    else launch<8>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}
