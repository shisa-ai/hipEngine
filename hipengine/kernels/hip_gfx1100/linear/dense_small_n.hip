// Small-N BF16 projections through RDNA3 and RDNA3.5 BF16 WMMA.
// For 2-8 rows:
// One 256-thread CTA owns a 16-column output tile; eight warps split K in
// coalesced 128-byte weight chunks, stage the weight and activation chunks in
// shared memory, and reduce their WMMA partial tiles in shared memory with no
// atomics.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

using bf16_t = uint16_t;
using bf16x16_t = bf16_t __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

constexpr int kSmallNWarps = 8;
constexpr int kSmallNMaxRows = 8;
constexpr int kSmallNCols = 16;
constexpr int kSmallNChunk = 64;
constexpr int kSmallNWStride = 72;  // 64 K values + bank-conflict padding

__device__ inline uint16_t float_to_bf16_bits(float value) {
  union {
    float f32;
    uint32_t u32;
  } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

__device__ inline float8_t zero_acc() {
  float8_t acc;
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
  return acc;
}

__device__ inline bf16x16_t load_shared_bf16x16(const bf16_t* ptr) {
  const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
  const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
  bf16x16_t out;
  __builtin_memcpy(&out, &lo, sizeof(lo));
  __builtin_memcpy(reinterpret_cast<char*>(&out) + sizeof(lo), &hi, sizeof(hi));
  return out;
}

template <typename act_t>
__device__ inline bf16x16_t load_global_activation_16(
    const act_t* __restrict__ x, int64_t offset) {
  bf16x16_t out;
  if constexpr (sizeof(act_t) == 2) {
    const uint4 lo = *reinterpret_cast<const uint4*>(x + offset);
    const uint4 hi = *reinterpret_cast<const uint4*>(x + offset + 8);
    __builtin_memcpy(&out, &lo, sizeof(lo));
    __builtin_memcpy(reinterpret_cast<char*>(&out) + sizeof(lo), &hi, sizeof(hi));
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      out[i] = float_to_bf16_bits(static_cast<float>(x[offset + i]));
    }
  }
  return out;
}

__device__ inline bf16x16_t zero_bf16x16() {
  bf16x16_t out;
#pragma unroll
  for (int i = 0; i < 16; ++i) out[i] = 0;
  return out;
}

template <typename out_t>
__device__ inline void store_output(out_t* out, int64_t idx, float value) {
  out[idx] = static_cast<out_t>(value);
}

template <>
__device__ inline void store_output<uint16_t>(uint16_t* out, int64_t idx, float value) {
  out[idx] = float_to_bf16_bits(value);
}

template <typename act_t, typename out_t>
__launch_bounds__(kSmallNWarps * 32, 1)
__global__ void dense_small_n_bf16_w8_kernel(
    const act_t* __restrict__ x,
    const bf16_t* __restrict__ weight,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  __shared__ bf16_t s_w[kSmallNWarps][kSmallNCols][kSmallNWStride];
  __shared__ bf16_t s_x[kSmallNWarps][kSmallNMaxRows][kSmallNChunk];
  __shared__ float s_red[kSmallNWarps][kSmallNCols][kSmallNCols];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int64_t col_base = static_cast<int64_t>(blockIdx.x) * kSmallNCols;
  const int64_t k_chunks = in_features / kSmallNChunk;

  float8_t acc = zero_acc();

  const int load_row = lane >> 3;
  const int load_seg = lane & 7;
  const int x_row = lane >> 2;
  const int x_seg = lane & 3;

  for (int64_t chunk = warp; chunk < k_chunks; chunk += kSmallNWarps) {
    const int64_t k_chunk = chunk * kSmallNChunk;
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int row = iter * 4 + load_row;
      const int64_t global_row = col_base + row;
      uint4 value = make_uint4(0, 0, 0, 0);
      if (global_row < out_features) {
        value = *reinterpret_cast<const uint4*>(
            weight + global_row * in_features + k_chunk + load_seg * 8);
      }
      *reinterpret_cast<uint4*>(&s_w[warp][row][load_seg * 8]) = value;
    }
    {
      bf16x16_t x_value = zero_bf16x16();
      if (x_row < rows) {
        x_value = load_global_activation_16<act_t>(
            x, static_cast<int64_t>(x_row) * in_features + k_chunk + x_seg * 16);
      }
      const uint4 lo = *reinterpret_cast<const uint4*>(&x_value);
      const uint4 hi = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const char*>(&x_value) + sizeof(lo));
      *reinterpret_cast<uint4*>(&s_x[warp][x_row][x_seg * 16]) = lo;
      *reinterpret_cast<uint4*>(&s_x[warp][x_row][x_seg * 16 + 8]) = hi;
    }
    __syncwarp();

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const bf16x16_t a_reg = load_shared_bf16x16(&s_w[warp][lane_lo][kt * 16]);
      const bf16x16_t b_reg = lane_lo < rows
          ? load_shared_bf16x16(&s_x[warp][lane_lo][kt * 16])
          : zero_bf16x16();
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_reg, b_reg, acc);
    }
    __syncwarp();
  }

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s_red[warp][lane_lo][2 * j + lane_hi] = acc[j];
  }
  __syncthreads();

  const int token = tid & 15;
  const int out_col = tid >> 4;
  const int64_t global_col = col_base + out_col;
  if (token < rows && global_col < out_features) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kSmallNWarps; ++w) {
      total += s_red[w][token][out_col];
    }
    store_output<out_t>(out, static_cast<int64_t>(token) * out_features + global_col,
                        total);
  }
}


template <typename act_t, typename out_t>
int launch_small_n(const act_t* x, const bf16_t* weight, out_t* out,
                   int64_t rows, int64_t in_features, int64_t out_features,
                   hipStream_t stream) {
  if (!x || !weight || !out || rows <= 0 || rows > kSmallNMaxRows ||
      in_features <= 0 || (in_features % kSmallNChunk) != 0 ||
      out_features <= 0 || (out_features % kSmallNCols) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t grid = out_features / kSmallNCols;
  if (grid <= 0 || grid > 0x7fffffff) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_small_n_bf16_w8_kernel<act_t, out_t>),
      dim3(static_cast<unsigned int>(grid)), dim3(kSmallNWarps * 32), 0, stream,
      x, weight, out, rows, in_features, out_features);
  return static_cast<int>(hipGetLastError());
}


// A full tile needs no padding or operand staging. Split the reduction
// across 16 waves to keep narrow projections busy even with a single tile
// of activations. Each wave reads whole 128-byte chunks of each weight row.
__global__ __launch_bounds__(512, 1)
void dense_16_split_k(const bf16_t* __restrict__ x, const bf16_t* __restrict__ weight,
                      bf16_t* __restrict__ out, int64_t k, int64_t n) {
  __shared__ float partial[16][8][32];
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int64_t column = blockIdx.x * 16 + lane % 16;
  float8_t acc = {};
  for (int64_t base = wave * 64; base < k; base += 16 * 64) {
    bf16x16_t a[4], b[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[j] = load_global_activation_16(x, (lane % 16) * k + base + j * 16);
      b[j] = load_global_activation_16(weight, column * k + base + j * 16);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[j], b[j], acc);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) partial[wave][j][lane] = acc[j];
  __syncthreads();
  if (wave < 8) {
    float value = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) value += partial[i][wave][lane];
    out[(wave * 2 + lane / 16) * n + column] = float_to_bf16_bits(value);
  }
}

}  // namespace

extern "C" int hipengine_dense_16_split_k_bf16_out(
    const uint16_t* x, const uint16_t* weight, uint16_t* out,
    int64_t rows, int64_t k, int64_t n, hipStream_t stream) {
  if (!x || !weight || !out || rows != 16 || k <= 0 || k % 64 || n <= 0 || n % 16 ||
      n > INT32_MAX || k > INT64_MAX / n) return hipErrorInvalidValue;
  dense_16_split_k<<<n / 16, 512, 0, stream>>>(x, weight, out, k, n);
  return hipGetLastError();
}

extern "C" int hipengine_dense_small_n_bf16_bf16_out(
    const uint16_t* x, const uint16_t* weight, uint16_t* out,
    int64_t rows, int64_t in_features, int64_t out_features, hipStream_t stream) {
  return launch_small_n<uint16_t, uint16_t>(x, weight, out, rows, in_features,
                                             out_features, stream);
}

extern "C" int hipengine_dense_small_n_bf16_f32_out(
    const uint16_t* x, const uint16_t* weight, float* out,
    int64_t rows, int64_t in_features, int64_t out_features, hipStream_t stream) {
  return launch_small_n<uint16_t, float>(x, weight, out, rows, in_features,
                                         out_features, stream);
}

extern "C" int hipengine_dense_small_n_f32_bf16w_f32_out(
    const float* x, const uint16_t* weight, float* out,
    int64_t rows, int64_t in_features, int64_t out_features, hipStream_t stream) {
  return launch_small_n<float, float>(x, weight, out, rows, in_features,
                                      out_features, stream);
}

