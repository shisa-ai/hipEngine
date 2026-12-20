// Fractional Q4 weights, symmetric INT8 activations, 256-element group sums.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));

__global__ void quantize(const float* x, signed char* a, int* sums, float* scales, int k) {
    __shared__ float peaks[256];
    int r = blockIdx.x, t = threadIdx.x;
    x += r * k;
    a += r * k;
    float peak = 0;
    for (int j = t; j < k; j += 256) peak = fmaxf(peak, fabsf(x[j]));
    peaks[t] = peak;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (t < stride) peaks[t] = fmaxf(peaks[t], peaks[t + stride]);
        __syncthreads();
    }
    float scale = __half2float(__float2half_rn(fmaxf(peaks[0] / 127.f, 0x1p-24f)));
    if (!t) scales[r] = scale;
    // One wave per group. Each lane contributes eight codes to the offset term.
    for (int g = t / 32; g < k / 256; g += 8) {
        int sum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int pos = g * 256 + j * 32 + t % 32;
            int q = max(-127, min(127, __float2int_rn(x[pos] / scale)));
            a[pos] = q;
            sum += q;
        }
        for (int i = 16; i; i >>= 1) sum += __shfl_down(sum, i, 32);
        if (!(t % 32)) sums[r * (k / 256) + g] = sum;
    }
}

// Four waves reuse a 64-column weight panel. Ping-pong 32 K columns
// at a time so only the producer-to-consumer barrier is needed. A two-stage
// unroll avoids spilling the four independent output accumulators on gfx1100.
__global__ void prefill(const signed char* a, const int* sums, const float* scales,
                        const unsigned* weights, float* y, int m, int k, int n) {
    __shared__ unsigned panel[2][4][64];
    int t = threadIdx.x, col = t % 16, wave = t / 32;
    int first = blockIdx.y * 64 + wave * 16, row = first + col;
    int tile = blockIdx.x * 4, groups = k / 256;
    float result[4][8] = {};
    for (int g = 0; g < groups; ++g) {
        I8 dot[4] = {};
        unsigned meta[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            meta[b] = weights[(min(tile + b, n / 16 - 1) * groups + g) * 528 + col];
        #pragma unroll 2
        for (int stage = 0; stage < 8; ++stage) {
            auto w = weights + (min(tile + wave, n / 16 - 1) * groups + g) * 528
                     + 16 + stage * 64 + t % 32;
            I4 x0 = {}, x1 = {};
            if (row < m) {
                auto x = reinterpret_cast<const I4*>(a + row * k + g * 256);
                x0 = x[stage * 2];
                x1 = x[stage * 2 + 1];
            }
            panel[stage % 2][wave][t % 32] = w[0];
            panel[stage % 2][wave][t % 32 + 32] = w[32];
            __syncthreads();
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto ptr = panel[stage % 2][b] + j * 32 + col;
                    unsigned u = ptr[0], v = ptr[16];
                    constexpr unsigned mask = 0x0f0f0f0f;
                    I4 q = {int(u & mask), int((u >> 4) & mask), int(v & mask), int((v >> 4) & mask)};
                    dot[b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, j ? x1 : x0, true, q, dot[b], false);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float scale = __half2float(__ushort_as_half(meta[b] & 65535));
            float offset = __half2float(__ushort_as_half(meta[b] >> 16));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int r = first + 2 * j + (t % 32) / 16;
                if (r < m) result[b][j] += scale * (float(dot[b][j]) + offset * sums[r * groups + g]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = first + 2 * j + (t % 32) / 16, c = (tile + b) * 16 + col;
            if (r < m && c < n) y[r * n + c] = result[b][j] * scales[r];
        }
    }
}

template<int Splits>
__global__ void project(const signed char* a, const int* sums, const float* scales,
                        const unsigned* weights, float* y, int m, int k, int n) {
    int lane = threadIdx.x % 32, col = lane % 16;
    int wave = threadIdx.x / 32;
    int tile = blockIdx.x;
    int first = blockIdx.y * 16, row = first + col, groups = k / 256;
    float result[8] = {};
    for (int g = wave; g < groups; g += Splits) {
        auto w = weights + (tile * groups + g) * 33 * 16 + col;
        unsigned header = w[0];
        float scale = __half2float(__ushort_as_half(header & 65535));
        float offset = __half2float(__ushort_as_half(header >> 16));
        // Issue the group's independent loads together. Clang 24 otherwise
        // drains the load queue before each dependent WMMA on gfx1100.
        I4 x[16] = {};
        unsigned packed[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (row < m) x[j] = reinterpret_cast<const I4*>(a + row * k + g * 256)[j];
            packed[2 * j] = w[16 * (1 + j * 2)];
            packed[2 * j + 1] = w[16 * (2 + j * 2)];
        }
        __builtin_amdgcn_sched_barrier(0);
        I8 dot = {};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            unsigned u = packed[2 * j], v = packed[2 * j + 1];
            constexpr unsigned mask = 0x0f0f0f0f;
            I4 b = {int(u & mask), int((u >> 4) & mask), int(v & mask), int((v >> 4) & mask)};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x[j], true, b, dot, false);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = first + 2 * j + lane / 16;
            if (r < m) result[j] += scale * (float(dot[j]) + offset * sums[r * groups + g]);
        }
    }
    if constexpr (Splits > 1) {
        __shared__ float partial[Splits][8][32];
        #pragma unroll
        for (int j = 0; j < 8; ++j) partial[wave][j][lane] = result[j];
        __syncthreads();
        for (int j = wave; j < 8; j += Splits) {
            int r = first + 2 * j + lane / 16;
            if (r < m) {
                float total = 0;
                #pragma unroll
                for (int i = 0; i < Splits; ++i) total += partial[i][j][lane];
                y[r * n + tile * 16 + col] = total * scales[r];
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = first + 2 * j + lane / 16;
            if (r < m) y[r * n + tile * 16 + col] = result[j] * scales[r];
        }
    }
}
}

// The assistant was trained with BF16 activations, including its shared head.
// Reconstruct its weights in registers from the same packed tiles as the target.
using B16 = uint16_t __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));

__device__ inline uint16_t to_bf16(float value) {
    unsigned bits = __float_as_uint(value);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

__global__ void draft_project(const uint16_t* a, const unsigned* weights,
                              uint16_t* y, int m, int k, int n) {
    constexpr int splits = 8;
    int lane = threadIdx.x % 32, col = lane % 16, wave = threadIdx.x / 32;
    int first = blockIdx.y * 16, row = first + col, groups = k / 256;
    F8 result = {};
    for (int g = wave; g < groups; g += splits) {
        auto w = weights + (blockIdx.x * groups + g) * 528 + col;
        unsigned header = w[0];
        float scale = __half2float(__ushort_as_half(header & 65535));
        float offset = __half2float(__ushort_as_half(header >> 16));
        #pragma unroll 2
        for (int j = 0; j < 16; ++j) {
            B16 x = {}, b;
            if (row < m) x = reinterpret_cast<const B16*>(a + row * k + g * 256)[j];
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned word = w[16 * (1 + 2 * j + half)];
                #pragma unroll
                for (int z = 0; z < 8; ++z) {
                    int q = (word >> (8 * (z % 4) + 4 * (z / 4))) & 15;
                    b[8 * half + z] = to_bf16((float(q) + offset) * scale);
                }
            }
            result = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x, b, result);
        }
    }
    __shared__ float partial[splits][8][32];
    #pragma unroll
    for (int j = 0; j < 8; ++j) partial[wave][j][lane] = result[j];
    __syncthreads();
    int r = first + 2 * wave + lane / 16;
    if (r < m) {
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < splits; ++i) sum += partial[i][wave][lane];
        y[r * n + blockIdx.x * 16 + col] = to_bf16(sum);
    }
}

extern "C" int muse_fractional_draft(const uint16_t* a, const unsigned* weights,
    uint16_t* y, int m, int k, int n, hipStream_t stream) {
    draft_project<<<dim3(n / 16, (m + 15) / 16), 256, 0, stream>>>(a, weights, y, m, k, n);
    return hipGetLastError();
}

// Four bytes hold successive even/odd pairs. Transpose the eight nibbles
// into two dot4 words without converting through real-valued weights.
__global__ void pack_tiles(const unsigned* codes, const uint16_t* scales,
                           const uint16_t* offsets, unsigned* out, int groups) {
    int tile = blockIdx.x / groups, g = blockIdx.x % groups;
    int lane = threadIdx.x % 16, r = tile * 16 + lane;
    int index = r * groups + g;
    out += blockIdx.x * 528 + lane;
    if (threadIdx.x < 16) out[0] = unsigned(scales[index]) | (unsigned(offsets[index]) << 16);
    for (int j = threadIdx.x / 16; j < 32; j += 16) {
        unsigned x = codes[index * 32 + j];
        unsigned y = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            y |= ((x >> (4 * b)) & 15) << (8 * b);
            y |= ((x >> (16 + 4 * b)) & 15) << (8 * b + 4);
        }
        out[16 * (1 + j)] = y;
    }
}

extern "C" int muse_fractional_pack(const unsigned* codes, const uint16_t* scales,
    const uint16_t* offsets, unsigned* out, int n, int k, hipStream_t stream) {
    pack_tiles<<<(n / 16) * (k / 256), 256, 0, stream>>>(codes, scales, offsets, out, k / 256);
    return hipGetLastError();
}

__global__ void lookup(const int64_t* ids, const unsigned* weights, uint16_t* out, int k, int n) {
    int row = blockIdx.x;
    int64_t token = ids[row];
    if (token < 0 || token >= n) return;
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        auto tile = weights + ((token / 16) * (k / 256) + c / 256) * 528 + token % 16;
        unsigned header = tile[0];
        float scale = __half2float(__ushort_as_half(header & 65535));
        float offset = __half2float(__ushort_as_half(header >> 16));
        unsigned word = tile[(1 + (c % 256) / 8) * 16];
        int q = (word >> (8 * (c % 4) + 4 * ((c / 4) % 2))) & 15;
        out[row * k + c] = to_bf16((float(q) + offset) * scale);
    }
}

extern "C" int muse_fractional_lookup(const int64_t* ids, const unsigned* weights,
    uint16_t* out, int m, int k, int n, hipStream_t stream) {
    lookup<<<m, 256, 0, stream>>>(ids, weights, out, k, n);
    return hipGetLastError();
}

extern "C" int muse_fractional_prepare(const float* x, signed char* a, int m, int k, hipStream_t stream) {
    int* sums = reinterpret_cast<int*>(a + m * k);
    float* scales = reinterpret_cast<float*>(sums + m * (k / 256));
    quantize<<<m, 256, 0, stream>>>(x, a, sums, scales, k);
    return hipGetLastError();
}

extern "C" int muse_fractional_project(const signed char* a, const unsigned* weights,
    float* out, int m, int k, int n, int exact, hipStream_t stream) {
    auto sums = reinterpret_cast<const int*>(a + m * k);
    auto scales = reinterpret_cast<const float*>(sums + m * (k / 256));
    dim3 grid(n / 16, (m + 15) / 16);
    // Verify must reduce K in the same order as a single decode row.
    if (exact || m <= 16) {
        project<8><<<grid, 256, 0, stream>>>(a, sums, scales, weights, out, m, k, n);
    } else {
        prefill<<<dim3((n + 63) / 64, (m + 63) / 64), 128, 0, stream>>>(
            a, sums, scales, weights, out, m, k, n);
    }
    return hipGetLastError();
}
