// Prefill projections on Q8_0 panels with FP16 matrix products for gfx1151.
//
// Weights stay 8-bit in memory and become FP16 in local memory, once for 128
// rows. Panels hold 16 columns: per 32 inputs, codes [half][column][16], and
// after all codes the FP16 scales [block][column] (hy4_pack_dense_panel).
//
// Packed activations are [head][16 values][row], a vector of 16 FP16 values for
// each row, with rows padded to a multiple of 64. Kernels of the attention block
// hand them on without a round trip through FP32 rows.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using b16 = signed char __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));

constexpr int kRows = 128, kCols = 128, kPad = 40;

__device__ __forceinline__ f8 dot(h16 a, h16 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// One block per (row, head): a power-of-two scale puts the largest input below 512.
__global__ void stage(const float* __restrict__ x, h16* __restrict__ out, float* __restrict__ scale, int rows,
                      int pitch, int heads, int k) {
  __shared__ float peaks[4];
  const int row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  const float* in = x + ((int64_t)row * heads + head) * k;
  float peak = 0.f;
  for (int i = tid; i < k; i += blockDim.x) peak = fmaxf(peak, fabsf(in[i]));
#pragma unroll
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
  if (!(tid & 31)) peaks[tid >> 5] = peak;
  __syncthreads();
  peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
  const int exponent = max(-118, (int)(__float_as_uint(peak) >> 23) - 127 - 8);
  const float inv = __uint_as_float((uint32_t)(127 - exponent) << 23);
  if (!tid) scale[(int64_t)head * rows + row] = __uint_as_float((uint32_t)(127 + exponent) << 23);
  for (int i = tid; i < k / 16; i += blockDim.x) {
    h16 v;
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = in[i * 16 + j] * inv;
    out[((int64_t)head * (k / 16) + i) * pitch + row] = v;
  }
}

__device__ __forceinline__ float sigmoid(float v) {
  const float z = expf(-fabsf(v));
  return v >= 0.f ? 1.f / (1.f + z) : z / (1.f + z);
}

// Inputs of one head are `steps` blocks of 16 apart. Without `scale` they are plain FP16.
// Packed output is FP16, times sigmoid(gate) if there is one.
// Wide: `panels` is an FP32 matrix [heads * n][k] instead.
template <bool Packed, bool Wide>
__global__ __launch_bounds__(256) void gemm(const h16* __restrict__ x, const float* __restrict__ scale,
                                            const _Float16* __restrict__ gate, const uint8_t* __restrict__ panels,
                                            void* __restrict__ out, int rows, int pitch, int heads, int n, int k,
                                            int steps, int out_steps) {
  __shared__ _Float16 lx[2][kRows][kPad], lw[2][kCols][kPad];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15;
  const int head = blockIdx.z, r0 = blockIdx.x * kRows, c0 = blockIdx.y * kCols, nb = k / 32;
  const int at = tid & 127, half = tid >> 7;
  const int64_t panel_bytes = (int64_t)nb * 544;
  const uint8_t* panel = panels + ((int64_t)(head * n + c0) / 16 + at / 16) * panel_bytes;
  const h16* row = x + (int64_t)head * steps * pitch + min(r0 + at, rows - 1);
  const bool in_row = r0 + at < rows, in_col = c0 + at < n;
  const auto load = [&](int b, h16& a, h16& w) {
    a = in_row ? row[(int64_t)(b * 2 + half) * pitch] : h16{};
    w = h16{};
    if constexpr (Wide) {
      if (!in_col) return;
      const float* in = reinterpret_cast<const float*>(panels) + ((int64_t)head * n + c0 + at) * k + b * 32 + half * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) w[j] = in[j];
    } else if (in_col) {
      b16 code;
      __builtin_memcpy(&code, panel + (int64_t)b * 512 + half * 256 + (at & 15) * 16, 16);
      const _Float16 d = reinterpret_cast<const _Float16*>(panel + (int64_t)nb * 512 + b * 32)[at & 15];
      w = __builtin_convertvector(code, h16) * d;
    }
  };
  const auto put = [&](int slot, h16 a, h16 w) {
    *reinterpret_cast<h16*>(&lx[slot][at][half * 16]) = a;
    *reinterpret_cast<h16*>(&lw[slot][at][half * 16]) = w;
  };
  const int m = (wave >> 1) * 32 + col, c = (wave & 1) * 64 + col;
  f8 acc[2][4] = {};
  h16 a, w;
  load(0, a, w);
  put(0, a, w);
  __syncthreads();
  for (int b = 0; b < nb; ++b) {
    const int slot = b & 1;
    if (b + 1 < nb) load(b + 1, a, w);
#pragma unroll
    for (int s = 0; s < 32; s += 16) {
      h16 left[2], right[4];
#pragma unroll
      for (int i = 0; i < 2; ++i) left[i] = *reinterpret_cast<const h16*>(&lx[slot][m + i * 16][s]);
#pragma unroll
      for (int j = 0; j < 4; ++j) right[j] = *reinterpret_cast<const h16*>(&lw[slot][c + j * 16][s]);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = dot(left[i], right[j], acc[i][j]);
    }
    if (b + 1 < nb) put(slot ^ 1, a, w);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int r = r0 + (wave >> 1) * 32 + i * 16 + 2 * l + (lane >> 4);
      if (r >= rows) continue;
      const float d = scale ? scale[(int64_t)head * rows + r] : 1.f;
      if constexpr (Packed) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (c0 + c + j * 16 >= n) continue;
          const int64_t to = ((int64_t)head * out_steps + (c0 + c) / 16 + j) * pitch * 16 + r * 16 + col;
          float v = acc[i][j][l] * d;
          if (gate) v *= sigmoid(gate[to]);
          static_cast<_Float16*>(out)[to] = (_Float16)v;
        }
      } else {
        float* target = static_cast<float*>(out) + ((int64_t)r * heads + head) * n + c0 + c;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (c0 + c + j * 16 < n) target[j * 16] = acc[i][j][l] * d;
      }
    }
}
}  // namespace

extern "C" int hipengine_hy4_dense_fp16_stage(const float* x, h16* out, float* scale, int rows, int pitch, int heads,
                                              int k, hipStream_t stream) {
  if (!x || !out || !scale || rows < 1 || rows > 65535 || pitch < rows || heads < 1 || k < 16 || k % 16)
    return hipErrorInvalidValue;
  stage<<<dim3(rows, heads), 128, 0, stream>>>(x, out, scale, rows, pitch, heads, k);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_dense_fp16_gemm(const h16* x, const float* scale, const _Float16* gate,
                                             const uint8_t* panels, void* out, int rows, int pitch, int heads, int n,
                                             int k, int steps, int out_steps, int packed, int wide, hipStream_t stream) {
  if (!x || !panels || !out || rows < 1 || pitch < rows || heads < 1 || n < 16 || n % 16 || k < 64 || k % 32 ||
      steps < k / 16 || out_steps < n / 16 || (gate && !packed) || (wide && packed))
    return hipErrorInvalidValue;
  const dim3 grid((rows + kRows - 1) / kRows, (n + kCols - 1) / kCols, heads);
  if (wide)
    gemm<false, true><<<grid, 256, 0, stream>>>(x, scale, gate, panels, out, rows, pitch, heads, n, k, steps, out_steps);
  else if (packed)
    gemm<true, false><<<grid, 256, 0, stream>>>(x, scale, gate, panels, out, rows, pitch, heads, n, k, steps, out_steps);
  else
    gemm<false, false><<<grid, 256, 0, stream>>>(x, scale, gate, panels, out, rows, pitch, heads, n, k, steps, out_steps);
  return hipGetLastError();
}

// x [rows][heads][k], out [rows][heads][n]. scratch holds rows * heads * (k FP16 + one FP32).
extern "C" int hipengine_hy4_dense_fp16(const float* x, const uint8_t* panels, float* out, h16* scratch, int rows,
                                        int heads, int n, int k, hipStream_t stream) {
  if (!x || !panels || !out || !scratch || rows < 1 || rows > 65535 || heads < 1 || n < 16 || n % 16 || k < 64 || k % 32)
    return hipErrorInvalidValue;
  float* scale = reinterpret_cast<float*>(scratch + (int64_t)rows * heads * (k / 16));
  const int status = hipengine_hy4_dense_fp16_stage(x, scratch, scale, rows, rows, heads, k, stream);
  return status ? status
                : hipengine_hy4_dense_fp16_gemm(scratch, scale, nullptr, panels, out, rows, rows, heads, n, k, k / 16,
                                                n / 16, 0, 0,                                                stream);
}
