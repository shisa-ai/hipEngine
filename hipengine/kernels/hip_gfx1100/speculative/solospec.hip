// SoloSpec two-pass LoRA delta kernels.
//
// Draft-mode projection delta: y += scale * B @ (A @ x), where x is BF16 rows,
// A is [rank, in_features] F32, B is [out_features, rank] F32, y is BF16 rows,
// and both matrix products accumulate in FP32. The first kernel writes the
// low-rank intermediate h [rows, rank] F32; the second adds the scaled delta
// into y in place.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

__device__ inline float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ inline uint16_t f32_to_bf16(float value) {
  union {
    float f32;
    uint32_t u32;
  } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

// One warp computes one rank column for one row:
//   h[row, k] = sum_i x[row, i] * A[k, i]
// Grid: (ceil(rank / warps_per_block), rows), block: warps_per_block * 32.
__global__ void solospec_lora_down_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ a,
    float* __restrict__ h,
    int64_t rows,
    int64_t in_features,
    int64_t rank) {
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int64_t k = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
  if (row >= rows || k >= rank) return;
  const uint16_t* xr = x + row * in_features;
  const float* ak = a + k * in_features;
  float acc = 0.0f;
  for (int64_t i = lane; i < in_features; i += 32) {
    acc += bf16_to_f32(xr[i]) * ak[i];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down(acc, offset);
  }
  if (lane == 0) {
    h[row * rank + k] = acc;
  }
}

// One warp adds eight output columns for one row:
//   y[row, o] = bf16(f32(y[row, o]) + scale * sum_k h[row, k] * B[o, k])
// Grid: (ceil(out_features / (warps_per_block * 8)), rows).
__global__ void solospec_lora_up_kernel(
    const float* __restrict__ h,
    const float* __restrict__ b,
    uint16_t* __restrict__ y,
    int64_t rows,
    int64_t rank,
    int64_t out_features,
    float scale) {
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  if (row >= rows) return;
  const float* hr = h + row * rank;
  uint16_t* yr = y + row * out_features;
  const int64_t o_base =
      (static_cast<int64_t>(blockIdx.x) * warps_per_block + warp) * 8;
  for (int j = 0; j < 8; ++j) {
    const int64_t o = o_base + j;
    if (o >= out_features) break;
    const float* bo = b + o * rank;
    float acc = 0.0f;
    for (int64_t k = lane; k < rank; k += 32) {
      acc += bo[k] * hr[k];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down(acc, offset);
    }
    if (lane == 0) {
      const float base = bf16_to_f32(yr[o]);
      yr[o] = f32_to_bf16(base + scale * acc);
    }
  }
}

}  // namespace

extern "C" int hipengine_solospec_lora_down_bf16_f32(
    const uint16_t* x,
    const float* a,
    float* h,
    int64_t rows,
    int64_t in_features,
    int64_t rank,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || rank <= 0) return hipErrorInvalidValue;
  constexpr int kWarps = 8;
  dim3 grid(static_cast<unsigned>((rank + kWarps - 1) / kWarps),
            static_cast<unsigned>(rows));
  hipLaunchKernelGGL(solospec_lora_down_kernel, grid, dim3(kWarps * 32), 0, stream,
                     x, a, h, rows, in_features, rank);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_solospec_lora_up_add_bf16(
    const float* h,
    const float* b,
    uint16_t* y,
    int64_t rows,
    int64_t rank,
    int64_t out_features,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || rank <= 0 || out_features <= 0) return hipErrorInvalidValue;
  constexpr int kWarps = 8;
  const int64_t cols_per_block = kWarps * 8;
  dim3 grid(static_cast<unsigned>((out_features + cols_per_block - 1) / cols_per_block),
            static_cast<unsigned>(rows));
  hipLaunchKernelGGL(solospec_lora_up_kernel, grid, dim3(kWarps * 32), 0, stream,
                     h, b, y, rows, rank, out_features, scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_solospec_lora_delta_bf16(
    const uint16_t* x,
    const float* a,
    const float* b,
    uint16_t* y,
    float* h,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t rank,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || rank <= 0) {
    return hipErrorInvalidValue;
  }
  constexpr int kWarps = 8;
  dim3 down_grid(static_cast<unsigned>((rank + kWarps - 1) / kWarps),
                 static_cast<unsigned>(rows));
  hipLaunchKernelGGL(solospec_lora_down_kernel, down_grid, dim3(kWarps * 32), 0, stream,
                     x, a, h, rows, in_features, rank);
  int err = static_cast<int>(hipGetLastError());
  if (err != hipSuccess) return err;
  const int64_t cols_per_block = kWarps * 8;
  dim3 up_grid(static_cast<unsigned>((out_features + cols_per_block - 1) / cols_per_block),
               static_cast<unsigned>(rows));
  hipLaunchKernelGGL(solospec_lora_up_kernel, up_grid, dim3(kWarps * 32), 0, stream,
                     h, b, y, rows, rank, out_features, scale);
  return static_cast<int>(hipGetLastError());
}
