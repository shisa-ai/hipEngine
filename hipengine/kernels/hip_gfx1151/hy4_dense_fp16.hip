// Prefill projections on Q8_0 panels with FP16 matrix products for gfx1151.
//
// Weights stay 8-bit in memory and become FP16 in local memory, once for 128
// rows. Activations go straight to registers, which leaves room for more
// workgroups at a time. Panels hold 16 columns: per 32 inputs, codes [half][column][16], and
// after all codes the FP16 scales [block][column] (hy4_pack_dense_panel).
//
// Packed activations are [head][16 values][row], a vector of 16 FP16 values for
// each row, with rows padded to a multiple of 64. Kernels of the attention block
// hand them on without a round trip through FP32 rows.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));
using f16 = float __attribute__((ext_vector_type(16)));


// 1024 + each byte as FP16: a byte is the low part of the mantissa, and 0x64 the upper half.
__device__ __forceinline__ h16 widen(uint4 w) {
  union { uint32_t u[8]; h16 h; } r;
  const uint32_t in[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r.u[2 * i] = __builtin_amdgcn_perm(0x64646464u, in[i], 0x04010400u);
    r.u[2 * i + 1] = __builtin_amdgcn_perm(0x64646464u, in[i], 0x04030402u);
  }
  return r.h;
}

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
// `Weights` names what `panels` is: those panels, an FP32 matrix [heads * n][k], or the Q8_0 rows of a GGUF file,
// where each column has blocks of an FP16 scale and 32 codes.
enum { kPanels, kFloats, kBlocks, kHalves };  // kHalves: that matrix in FP16, made here for many rows.
// Ten waves per SIMD (at most 144 vector registers) keep five workgroups on each of the 20 processors. Attention
// output has 96 long workgroups for 512 rows: with room for only 80, the last 16 run almost alone.
template <bool Packed, int Weights>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10))) void gemm(const h16* __restrict__ x, const float* __restrict__ scale,
                                            const _Float16* __restrict__ gate, const uint8_t* __restrict__ panels,
                                            void* __restrict__ out, int rows, int in_pitch, int pitch, int heads, int n,
                                            int k, int steps, int out_steps) {
  __shared__ _Float16 lw[2][kCols][kPad];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15;
  // The direction with fewer tiles runs fastest, so that workgroups which run together share what they read.
  const bool flip = (rows + kRows - 1) / kRows > (n + kCols - 1) / kCols;
  const int head = blockIdx.z, r0 = (flip ? blockIdx.y : blockIdx.x) * kRows, c0 = (flip ? blockIdx.x : blockIdx.y) * kCols;
  const int nb = k / 32;
  const int at = tid & 127, half = tid >> 7;
  const int64_t panel_bytes = (int64_t)nb * 544;
  const uint8_t* panel = panels + ((int64_t)(head * n + c0) / 16 + at / 16) * panel_bytes;
  const bool in_col = c0 + at < n;
  uint4 code = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
  _Float16 d = 0;
  const auto load = [&](int b, h16& w) {
    w = h16{};
    if constexpr (Weights == kHalves) {
      if (in_col) w = reinterpret_cast<const h16*>(panels)[(((int64_t)head * n + c0 + at) * nb + b) * 2 + half];
    } else if (in_col) {
      if constexpr (Weights == kBlocks) {
        const uint8_t* block = panels + (((int64_t)head * n + c0 + at) * nb + b) * 34;
        __builtin_memcpy(&d, block, 2);
        __builtin_memcpy(&code, block + 2 + half * 16, 16);
      } else {
        d = reinterpret_cast<const _Float16*>(panel + (int64_t)nb * 512 + b * 32)[at & 15];
        __builtin_memcpy(&code, panel + (int64_t)b * 512 + half * 256 + (at & 15) * 16, 16);
      }
    }
  };
  // Codes become FP16 only here, after the products of the block before: on arrival, every block would wait for memory.
  const auto put = [&](int slot, h16 w) {
    if constexpr (Weights != kHalves) {
      const uint4 bytes = {code.x ^ 0x80808080u, code.y ^ 0x80808080u, code.z ^ 0x80808080u, code.w ^ 0x80808080u};
      w = (widen(bytes) - (_Float16)1152) * d;
    }
    *reinterpret_cast<h16*>(&lw[slot][at][half * 16]) = w;
  };
  const int m = (wave >> 1) * 32 + col, c = (wave & 1) * 64 + col;
  const h16* rows0 = x + (int64_t)head * steps * in_pitch + min(r0 + m, rows - 1);
  const h16* rows1 = x + (int64_t)head * steps * in_pitch + min(r0 + m + 16, rows - 1);
  f8 acc[2][4] = {};
  h16 w, left[2][2];
  const auto input = [&](int b, int s) {
    left[0][s] = rows0[(int64_t)(b * 2 + s) * in_pitch];
    left[1][s] = rows1[(int64_t)(b * 2 + s) * in_pitch];
  };
  // Only local memory needs an order here; __syncthreads would also drop the first-level cache.
  const auto sync = [] {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
  };
  load(0, w);
  input(0, 0);
  input(0, 1);
  put(0, w);
  sync();
  for (int b = 0; b < nb; ++b) {
    const int slot = b & 1;
    if (b + 1 < nb) load(b + 1, w);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      h16 right[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) right[j] = *reinterpret_cast<const h16*>(&lw[slot][c + j * 16][s * 16]);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = dot(left[i][s], right[j], acc[i][j]);
      if (b + 1 < nb) input(b + 1, s);  // Into the registers just used.
    }
    if (b + 1 < nb) put(slot ^ 1, w);
    sync();
  }
  const int64_t origin = ((int64_t)head * out_steps + (c0 + c) / 16) * pitch * 16 + col;
  const auto target = [&](int r, int j) { return origin + ((int64_t)j * pitch + r) * 16; };
  const int top = r0 + (wave >> 1) * 32 + (lane >> 4);
  _Float16 gates[2][8][4];
  if constexpr (Packed) {
    if (gate) {  // All loads before the first use: one at a time, each would wait for memory.
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = top + i * 16 + 2 * l;
            if (r < rows && c0 + c + j * 16 < n) gates[i][l][j] = gate[target(r, j)];
          }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int r = top + i * 16 + 2 * l;
      if (r >= rows) continue;
      const float d = scale ? scale[(int64_t)head * rows + r] : 1.f;
      if constexpr (Packed) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (c0 + c + j * 16 >= n) continue;
          float v = acc[i][j][l] * d;
          if (gate) v *= sigmoid(gates[i][l][j]);
          static_cast<_Float16*>(out)[target(r, j)] = (_Float16)v;
        }
      } else {
        float* line = static_cast<float*>(out) + ((int64_t)r * heads + head) * n + c0 + c;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (c0 + c + j * 16 < n) line[j * 16] = acc[i][j][l] * d;
      }
    }
}

// Tiles of a large product read a weight many times over, and FP32 would double that and keep each block waiting for
// its conversion.
__global__ void halve(const float* __restrict__ in, _Float16* __restrict__ out, int64_t vectors) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += (int64_t)gridDim.x * blockDim.x) {
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = in[i * 16 + j];
    h16 w;
#pragma unroll
    for (int j = 0; j < 16; ++j) w[j] = v[j];
    reinterpret_cast<h16*>(out)[i] = w;
  }
}

// gemm for a few rows, with the same order of operations and so the same bits. Tiles of 128 by 128
// would be about one workgroup for each processor, too few to keep the memory busy: 128 rows of an attention output
// took longer than 512. Here a wave has 16 columns and up to 32 rows to itself.
template <bool Packed, int Groups, int Weights>
__global__ __launch_bounds__(32) void few_rows(const h16* __restrict__ x, const float* __restrict__ scale,
                                               const _Float16* __restrict__ gate, const uint8_t* __restrict__ panels,
                                               void* __restrict__ out, int rows, int in_pitch, int pitch, int heads, int n,
                                               int k, int steps, int out_steps) {
  const int lane = threadIdx.x, col = lane & 15, head = blockIdx.z, panel = head * n / 16 + blockIdx.x;
  const int r0 = blockIdx.y * 32, nb = k / 32;
  // A step of 32 inputs in each layout: where its codes are, and their scale.
  const int64_t column = (int64_t)panel * 16 + col;
  const uint8_t* codes = Weights == kPanels   ? panels + (int64_t)panel * nb * 544 + col * 16
                         : Weights == kBlocks ? panels + column * nb * 34 + 2
                                              : panels + column * k * 4;
  const _Float16* scales = reinterpret_cast<const _Float16*>(
      Weights == kPanels ? panels + (int64_t)panel * nb * 544 + (int64_t)nb * 512 + col * 2 : codes - 2);
  constexpr int kStep = Weights == kPanels ? 512 : Weights == kBlocks ? 34 : 128;
  constexpr int kHalf = Weights == kPanels ? 256 : Weights == kBlocks ? 16 : 64;
  constexpr int kScale = Weights == kPanels ? 16 : 17;
  using Code = std::conditional_t<Weights == kFloats, f16, uint4>;
  const h16* in = x + (int64_t)head * steps * in_pitch;
  Code code[2];
  _Float16 d = 0;
  h16 left[Groups][2];
  const auto load = [&](int b) {
    if constexpr (Weights != kFloats) d = scales[b * kScale];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      __builtin_memcpy(&code[s], codes + (int64_t)b * kStep + s * kHalf, sizeof(Code));
#pragma unroll
      for (int g = 0; g < Groups; ++g) left[g][s] = in[(int64_t)(b * 2 + s) * in_pitch + min(r0 + g * 16 + col, rows - 1)];
    }
  };
  f8 acc[Groups] = {};
  load(0);
  for (int b = 0; b < nb; ++b) {
    const Code now[2] = {code[0], code[1]};
    const _Float16 by = d;
    h16 a[Groups][2];
#pragma unroll
    for (int g = 0; g < Groups; ++g) a[g][0] = left[g][0], a[g][1] = left[g][1];
    if (b + 1 < nb) load(b + 1);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      h16 right;
      if constexpr (Weights == kFloats) {
#pragma unroll
        for (int j = 0; j < 16; ++j) right[j] = now[s][j];
      } else {
        const uint4 bytes = {now[s].x ^ 0x80808080u, now[s].y ^ 0x80808080u, now[s].z ^ 0x80808080u, now[s].w ^ 0x80808080u};
        right = (widen(bytes) - (_Float16)1152) * by;
      }
#pragma unroll
      for (int g = 0; g < Groups; ++g) acc[g] = dot(a[g][s], right, acc[g]);
    }
  }
#pragma unroll
  for (int g = 0; g < Groups; ++g)
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int r = r0 + g * 16 + 2 * l + (lane >> 4);
      if (r >= rows) continue;
      float v = acc[g][l] * (scale ? scale[(int64_t)head * rows + r] : 1.f);
      if constexpr (Packed) {
        const int64_t to = ((int64_t)head * out_steps + blockIdx.x) * pitch * 16 + r * 16 + col;
        if (gate) v *= sigmoid(gate[to]);
        static_cast<_Float16*>(out)[to] = (_Float16)v;
      } else {
        static_cast<float*>(out)[((int64_t)r * heads + head) * n + blockIdx.x * 16 + col] = v;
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
                                             const uint8_t* panels, void* out, _Float16* spare, int rows, int in_pitch,
                                             int pitch, int heads, int n, int k, int steps, int out_steps, int packed,
                                             int weights, hipStream_t stream) {
  if (!x || !panels || !out || rows < 1 || in_pitch < rows || pitch < rows || heads < 1 || n < 16 || n % 16 || k < 64 || k % 32 ||
      steps < k / 16 || out_steps < n / 16 || (gate && !packed) || weights < kPanels || weights > kBlocks || (weights && packed))
    return hipErrorInvalidValue;
  const int down = (rows + kRows - 1) / kRows, across = (n + kCols - 1) / kCols;
  if (rows <= 32 || (weights == kPanels && (int64_t)down * across * heads <= 24)) {
    const dim3 few(n / 16, (rows + 31) / 32, heads);
    const auto launch = [&](auto kernel) {
      kernel<<<few, 32, 0, stream>>>(x, scale, gate, panels, out, rows, in_pitch, pitch, heads, n, k, steps, out_steps);
    };
    const bool one = rows <= 16;
    if (packed)
      launch(one ? few_rows<true, 1, kPanels> : few_rows<true, 2, kPanels>);
    else if (weights == kFloats)
      launch(one ? few_rows<false, 1, kFloats> : few_rows<false, 2, kFloats>);
    else if (weights == kBlocks)
      launch(one ? few_rows<false, 1, kBlocks> : few_rows<false, 2, kBlocks>);
    else
      launch(one ? few_rows<false, 1, kPanels> : few_rows<false, 2, kPanels>);
    return hipGetLastError();
  }
  const dim3 grid(min(down, across), max(down, across), heads);
  if (weights == kFloats) {
    if (!spare) return hipErrorInvalidValue;
    const int64_t vectors = (int64_t)heads * n * k / 16;
    halve<<<(uint32_t)(vectors < 262144 ? (vectors + 255) / 256 : 1024), 256, 0, stream>>>(reinterpret_cast<const float*>(panels), spare, vectors);
    panels = reinterpret_cast<const uint8_t*>(spare);
    gemm<false, kHalves><<<grid, 256, 0, stream>>>(x, scale, gate, panels, out, rows, in_pitch, pitch, heads, n, k, steps, out_steps);
  } else if (weights == kBlocks)
    gemm<false, kBlocks><<<grid, 256, 0, stream>>>(x, scale, gate, panels, out, rows, in_pitch, pitch, heads, n, k, steps, out_steps);
  else if (packed)
    gemm<true, kPanels><<<grid, 256, 0, stream>>>(x, scale, gate, panels, out, rows, in_pitch, pitch, heads, n, k, steps, out_steps);
  else
    gemm<false, kPanels><<<grid, 256, 0, stream>>>(x, scale, gate, panels, out, rows, in_pitch, pitch, heads, n, k, steps, out_steps);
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
                : hipengine_hy4_dense_fp16_gemm(scratch, scale, nullptr, panels, out, nullptr, rows, rows, rows, heads, n, k,
                                                k / 16, n / 16, 0, 0, stream);
}
