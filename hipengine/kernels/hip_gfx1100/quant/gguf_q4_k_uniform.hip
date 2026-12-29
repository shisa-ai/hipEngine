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
template<int Splits, int Pairs>
__global__ __launch_bounds__(Splits * 32, 1)
void uniform_project(const signed char* a, const int* sums, const float* scales,
                     const unsigned* weights, float* y, int m, int k, int n) {
    const int lane = threadIdx.x % 32, col = lane % 16, wave = threadIdx.x / 32;
    const int tile = blockIdx.x, first = blockIdx.y * 16;
    const int row = first + col, groups = k / 256;
    float result[Pairs] = {};
    for (int g = wave; g < groups; g += Splits) {
        const auto w = weights + (tile * groups + g) * 544 + col;
        const float scale = __uint_as_float(w[0]), minimum = __uint_as_float(w[16]);
        I4 x[16] = {};
        unsigned packed[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (row < m) x[j] = reinterpret_cast<const I4*>(a + row * k + g * 256)[j];
            packed[2 * j] = w[16 * (2 + j * 2)];
            packed[2 * j + 1] = w[16 * (3 + j * 2)];
        }
        __builtin_amdgcn_sched_barrier(0);
        I8 dot = {};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned u = packed[2 * j], v = packed[2 * j + 1];
            constexpr unsigned mask = 0x0f0f0f0f;
            I4 b = {int(u & mask), int((u >> 4) & mask), int(v & mask), int((v >> 4) & mask)};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x[j], true, b, dot, false);
        }
        #pragma unroll
        for (int j = 0; j < Pairs; ++j) {
            const int r = first + 2 * j + lane / 16;
            if (r < m) {
                const int i = r * groups + g;
                result[j] += scales[i] * (scale * float(dot[j]) - minimum * sums[i]);
            }
        }
    }
    __shared__ float partial[Splits][Pairs][32];
    #pragma unroll
    for (int j = 0; j < Pairs; ++j) partial[wave][j][lane] = result[j];
    __syncthreads();
    for (int j = wave; j < Pairs; j += Splits) {
        const int r = first + 2 * j + lane / 16;
        if (r < m) {
            float total = 0;
            #pragma unroll
            for (int i = 0; i < Splits; ++i) total += partial[i][j][lane];
            y[r * n + tile * 16 + col] = total;
        }
    }
}

template<int Splits>
void launch(const signed char* a, const unsigned* w, float* out,
            int m, int k, int n, hipStream_t stream) {
    const auto sums = reinterpret_cast<const int*>(a + m * k);
    const auto scales = reinterpret_cast<const float*>(sums + m * (k / 256));
    const dim3 grid(n / 16, (m + 15) / 16);
    if (m <= 8)
        uniform_project<Splits, 4><<<grid, Splits * 32, 0, stream>>>(a, sums, scales, w, out, m, k, n);
    else
        uniform_project<Splits, 8><<<grid, Splits * 32, 0, stream>>>(a, sums, scales, w, out, m, k, n);
}
}

extern "C" int uniform_prepare(const uint16_t* x, signed char* a, int m, int k, hipStream_t stream) {
    const int groups = m * (k / 256);
    auto sums = reinterpret_cast<int*>(a + m * k);
    auto scales = reinterpret_cast<float*>(sums + groups);
    prepare_groups<<<(groups + 3) / 4, 128, 0, stream>>>(x, a, sums, scales, groups);
    return hipGetLastError();
}

extern "C" int uniform_project_f32(const signed char* a, const unsigned* w, float* out,
                                   int m, int k, int n, hipStream_t stream) {
    if (n <= 1024) launch<16>(a, w, out, m, k, n, stream);
    else launch<8>(a, w, out, m, k, n, stream);
    return hipGetLastError();
}
