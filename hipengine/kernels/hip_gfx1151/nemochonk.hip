// NemoChonk / Mistral Large 5 device kernels for gfx1151 (and gfx1100).
//
// BF16 activations use raw uint16 bit patterns; reductions accumulate in FP32
// and round to BF16 at the same boundaries as the NumPy reference.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define NEMO_BLOCK 256
#define NEMO_WAVE 32
#define NEMO_MAX_KEYS 2048
#define NEMO_CONV_MAX_KERNEL 8
#define NEMO_GDP_MAX_QK 128
#define NEMO_GDP_MAX_V 64
#define NEMO_GDP_PREFILL_WARPS 8
#define NEMO_GDP_PREFILL_MAX_HOUSEHOLDER 6
#define NEMO_HEAD_MAX 256
#define NEMO_ROUTER_MAX_EXPERTS 1024
#define NEMO_SORT_MAX_EXPERTS 1024
#define NEMO_SORT_CHUNK_ROWS 16
#define NEMO_WMMA_SORT_CHUNK_ROWS 64

namespace {

// Issue four independent block-strided loads before running the body in the
// original index order.  The ordered body preserves argmax/top-k tie-breaking
// and per-thread FP accumulation; only the loads are batched.
template <typename Value, typename Body>
__device__ inline void scan_strided4(
    const Value* __restrict__ row,
    int64_t begin,
    int64_t end,
    int64_t stride,
    Body&& body) {
  int64_t i = begin;
  for (; i + 3 * stride < end; i += 4 * stride) {
    const Value x0 = row[i];
    const Value x1 = row[i + stride];
    const Value x2 = row[i + 2 * stride];
    const Value x3 = row[i + 3 * stride];
    body(i, x0);
    body(i + stride, x1);
    body(i + 2 * stride, x2);
    body(i + 3 * stride, x3);
  }
  for (; i < end; i += stride) {
    body(i, row[i]);
  }
}

__device__ inline float bf16_to_f32(uint16_t value) {
  union {
    uint32_t u32;
    float f32;
  } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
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

__device__ inline float bf16_round(float value) {
  return bf16_to_f32(f32_to_bf16(value));
}

__device__ inline float sigmoidf_n(float x) {
  const float z = expf(-fabsf(x));
  return x >= 0.f ? 1.f / (1.f + z) : z / (1.f + z);
}

__device__ inline float warp_sum(float value) {
#pragma unroll
  for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset, NEMO_WAVE);
  }
  return value;
}

__device__ inline float warp_max(float value) {
#pragma unroll
  for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor(value, offset, NEMO_WAVE);
    value = other > value ? other : value;
  }
  return value;
}

// shared needs 33 floats: 32 partials + 1 result.
__device__ inline float block_sum(float value, float* shared) {
  const int lane = threadIdx.x & (NEMO_WAVE - 1);
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  value = warp_sum(value);
  if (lane == 0) shared[warp] = value;
  __syncthreads();
  if (warp == 0) {
    float v = lane < warps ? shared[lane] : 0.f;
    v = warp_sum(v);
    if (lane == 0) shared[32] = v;
  }
  __syncthreads();
  const float out = shared[32];
  __syncthreads();
  return out;
}

__device__ inline float block_max(float value, float* shared) {
  const int lane = threadIdx.x & (NEMO_WAVE - 1);
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  value = warp_max(value);
  if (lane == 0) shared[warp] = value;
  __syncthreads();
  if (warp == 0) {
    float v = lane < warps ? shared[lane] : -INFINITY;
    v = warp_max(v);
    if (lane == 0) shared[32] = v;
  }
  __syncthreads();
  const float out = shared[32];
  __syncthreads();
  return out;
}

__device__ inline float softplusf_n(float x) {
  return x > 20.f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float e2m1_value(int code) {
  const unsigned mag = static_cast<unsigned>(code) & 7u;
  const unsigned bits = mag ? ((mag + 252u - (mag == 1u ? 1u : 0u)) << 22) : 0u;
  return __uint_as_float(bits | ((static_cast<unsigned>(code) & 8u) << 28));
}

__device__ __forceinline__ float e8m0_value(uint8_t e) {
  if (e == 0) return 5.877471754111438e-39f;  // 2^-127
  return __int_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t code) {
  const uint32_t u = static_cast<uint32_t>(code);
  const uint32_t sign = (u & 0x80u) << 24;
  const uint32_t exp = (u >> 3) & 0x0Fu;
  const uint32_t mant = u & 0x07u;
  const float normal = __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
  float sub = static_cast<float>(mant) * 0.001953125f;  // 2^-9
  sub = __uint_as_float(__float_as_uint(sub) | sign);
  return exp == 0 ? sub : normal;
}

__device__ __forceinline__ void e4m3x8_scaled_to_bf16(const uint8_t* src, float scale,
                                                       uint16_t* dst) {
  const uint2 raw = *reinterpret_cast<const uint2*>(src);
  uint32_t out[4];
  const uint32_t words[2] = {raw.x, raw.y};
  for (int w = 0; w < 2; ++w) {
    const uint32_t word = words[w];
    for (int j = 0; j < 2; ++j) {
      const int shift = j * 16;
      const uint8_t c0 = static_cast<uint8_t>((word >> shift) & 0xFFu);
      const uint8_t c1 = static_cast<uint8_t>((word >> (shift + 8)) & 0xFFu);
      const uint32_t lo = static_cast<uint32_t>(f32_to_bf16(e4m3_to_f32(c0) * scale));
      const uint32_t hi = static_cast<uint32_t>(f32_to_bf16(e4m3_to_f32(c1) * scale));
      out[w * 2 + j] = lo | (hi << 16);
    }
  }
  uint4 packed;
  packed.x = out[0];
  packed.y = out[1];
  packed.z = out[2];
  packed.w = out[3];
  *reinterpret_cast<uint4*>(dst) = packed;
}

using nemo_attn_half_t = _Float16;
using nemo_attn_half8_t = nemo_attn_half_t __attribute__((ext_vector_type(8)));
using nemo_attn_half16_t = nemo_attn_half_t __attribute__((ext_vector_type(16)));
using nemo_attn_f32x8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ nemo_attn_half8_t nemo_attn_zero_half8() {
  return nemo_attn_half8_t{
      static_cast<nemo_attn_half_t>(0.0f), static_cast<nemo_attn_half_t>(0.0f),
      static_cast<nemo_attn_half_t>(0.0f), static_cast<nemo_attn_half_t>(0.0f),
      static_cast<nemo_attn_half_t>(0.0f), static_cast<nemo_attn_half_t>(0.0f),
      static_cast<nemo_attn_half_t>(0.0f), static_cast<nemo_attn_half_t>(0.0f)};
}

__device__ __forceinline__ nemo_attn_f32x8_t nemo_attn_zero_f32x8() {
  return nemo_attn_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f,
                           0.0f, 0.0f, 0.0f, 0.0f};
}

// BF16 -> FP16 is exact over FP16's normal range; clamp out-of-range values so
// a masked operand can never become an infinity that poisons a WMMA tile.
__device__ __forceinline__ nemo_attn_half8_t nemo_attn_bf16x8_to_half8(
    const uint16_t* src) {
  constexpr float kFp16Max = 65504.0f;
  const uint4 raw = *reinterpret_cast<const uint4*>(src);
  nemo_attn_half8_t out;
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float lo = __uint_as_float((words[i] & 0xFFFFU) << 16);
    const float hi = __uint_as_float(words[i] & 0xFFFF0000U);
    out[2 * i] = static_cast<nemo_attn_half_t>(
        fminf(fmaxf(lo, -kFp16Max), kFp16Max));
    out[2 * i + 1] = static_cast<nemo_attn_half_t>(
        fminf(fmaxf(hi, -kFp16Max), kFp16Max));
  }
  return out;
}

// Decode eight E4M3 cache values with one block scale into FP16. The strict
// flash kernel rounds each decoded value through BF16 before its FP32 dot; do
// the same here so the WMMA operands match that route, then convert to FP16.
__device__ __forceinline__ void nemo_attn_e4m3x8_scaled_to_half(
    const uint8_t* src, float scale, nemo_attn_half_t* dst) {
  constexpr float kFp16Max = 65504.0f;
  const uint2 raw = *reinterpret_cast<const uint2*>(src);
  nemo_attn_half8_t out;
  const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const uint32_t word = words[w];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int shift = j * 16;
      const uint8_t c0 = static_cast<uint8_t>((word >> shift) & 0xFFu);
      const uint8_t c1 = static_cast<uint8_t>((word >> (shift + 8)) & 0xFFu);
      const float v0 = bf16_to_f32(f32_to_bf16(e4m3_to_f32(c0) * scale));
      const float v1 = bf16_to_f32(f32_to_bf16(e4m3_to_f32(c1) * scale));
      out[w * 4 + j * 2] = static_cast<nemo_attn_half_t>(
          fminf(fmaxf(v0, -kFp16Max), kFp16Max));
      out[w * 4 + j * 2 + 1] = static_cast<nemo_attn_half_t>(
          fminf(fmaxf(v1, -kFp16Max), kFp16Max));
    }
  }
  *reinterpret_cast<nemo_attn_half8_t*>(dst) = out;
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const float ax = fabsf(value);
  if (!(ax < 448.0f)) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.015625f) {  // 2^-6: subnormal range
    const int q = __float2int_rn(ax * 512.0f);  // 2^9
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  const uint32_t mag = bits & 0x7FFFFFFFu;
  const int exp = static_cast<int>((mag >> 23) & 0xFFu) - 127;
  const uint32_t mant = (mag & 0x007FFFFFu) | 0x00800000u;
  uint32_t rounded = (mant + 0x0007FFFFu + ((mant >> 20) & 1u)) >> 20;
  int e = exp;
  if (rounded >= 16u) {
    rounded >>= 1;
    ++e;
  }
  if (e > 8) return static_cast<uint8_t>(sign | 0x7Eu);
  uint8_t code = static_cast<uint8_t>(((e + 7) << 3) | static_cast<int>(rounded - 8u));
  if (code > 0x7Eu) code = 0x7Eu;
  return static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ float ue8m0_scale(float amax, float floor) {
  const float value = fmaxf(amax, floor);
  const float raw = value / 448.0f;
  const uint32_t bits = __float_as_uint(raw);
  return __uint_as_float((bits + 0x007FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ float ue8m0_quant_scale(float scale) {
  return scale == 0.0f ? 0.0f : 1.0f / scale;
}

// Packed strip-major expert-down (W2) decode helper.  The weight bank is
// stored as [expert][strip][row][16B] where strip covers 32 K values; a warp
// still owns two output rows and each lane handles eight consecutive K
// values from one strip, matching the row-major accumulation order.
template <bool TwoRows>
__device__ __forceinline__ void mxfp4_warp_dot_two_rows_packed(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    int expert, int row, int k, int n, int lane,
    float& acc0, float& acc1) {
  acc0 = 0.0f;
  acc1 = 0.0f;
  const int strips = k >> 5;
  const int64_t expert_strip = static_cast<int64_t>(expert) * strips;
  for (int base = 0; base < k; base += 256) {
    const int c0 = base + (lane << 3);
    if (c0 + 8 <= k) {
      const uint64_t raw0 = *reinterpret_cast<const uint64_t*>(x + c0);
      const uint64_t raw1 = *reinterpret_cast<const uint64_t*>(x + c0 + 4);
      const float x0 = bf16_to_f32(static_cast<uint16_t>(raw0));
      const float x1 = bf16_to_f32(static_cast<uint16_t>(raw0 >> 16));
      const float x2 = bf16_to_f32(static_cast<uint16_t>(raw0 >> 32));
      const float x3 = bf16_to_f32(static_cast<uint16_t>(raw0 >> 48));
      const float x4 = bf16_to_f32(static_cast<uint16_t>(raw1));
      const float x5 = bf16_to_f32(static_cast<uint16_t>(raw1 >> 16));
      const float x6 = bf16_to_f32(static_cast<uint16_t>(raw1 >> 32));
      const float x7 = bf16_to_f32(static_cast<uint16_t>(raw1 >> 48));
      const int strip = (base >> 5) + (lane >> 2);
      const int byte_in_strip = (lane & 3) << 2;
      const int64_t row_base = (expert_strip + strip) * n;
      const uint32_t p0 = *reinterpret_cast<const uint32_t*>(
          w + (row_base + row) * 16 + byte_in_strip);
      const float sc0 = e8m0_value(scale[row_base + row]);
      const uint8_t b00 = static_cast<uint8_t>(p0 & 0xFFu);
      const uint8_t b01 = static_cast<uint8_t>((p0 >> 8) & 0xFFu);
      const uint8_t b02 = static_cast<uint8_t>((p0 >> 16) & 0xFFu);
      const uint8_t b03 = static_cast<uint8_t>(p0 >> 24);
      float block0 = 0.0f;
      block0 = fmaf(e2m1_value(b00 & 0x0F), x0, block0);
      block0 = fmaf(e2m1_value(b00 >> 4), x1, block0);
      block0 = fmaf(e2m1_value(b01 & 0x0F), x2, block0);
      block0 = fmaf(e2m1_value(b01 >> 4), x3, block0);
      block0 = fmaf(e2m1_value(b02 & 0x0F), x4, block0);
      block0 = fmaf(e2m1_value(b02 >> 4), x5, block0);
      block0 = fmaf(e2m1_value(b03 & 0x0F), x6, block0);
      block0 = fmaf(e2m1_value(b03 >> 4), x7, block0);
      acc0 = fmaf(sc0, block0, acc0);
      if constexpr (TwoRows) {
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(
            w + (row_base + row + 1) * 16 + byte_in_strip);
        const float sc1 = e8m0_value(scale[row_base + row + 1]);
        const uint8_t b10 = static_cast<uint8_t>(p1 & 0xFFu);
        const uint8_t b11 = static_cast<uint8_t>((p1 >> 8) & 0xFFu);
        const uint8_t b12 = static_cast<uint8_t>((p1 >> 16) & 0xFFu);
        const uint8_t b13 = static_cast<uint8_t>(p1 >> 24);
        float block1 = 0.0f;
        block1 = fmaf(e2m1_value(b10 & 0x0F), x0, block1);
        block1 = fmaf(e2m1_value(b10 >> 4), x1, block1);
        block1 = fmaf(e2m1_value(b11 & 0x0F), x2, block1);
        block1 = fmaf(e2m1_value(b11 >> 4), x3, block1);
        block1 = fmaf(e2m1_value(b12 & 0x0F), x4, block1);
        block1 = fmaf(e2m1_value(b12 >> 4), x5, block1);
        block1 = fmaf(e2m1_value(b13 & 0x0F), x6, block1);
        block1 = fmaf(e2m1_value(b13 >> 4), x7, block1);
        acc1 = fmaf(sc1, block1, acc1);
      }
    }
  }
}

// Decode the eight E2M1 weights packed in one word, low nibble first.
__device__ __forceinline__ void e2m1_decode8(uint32_t p, float (&w)[8]) {
#if defined(__gfx1100__)
  // Look up the top two FP32 bytes for four E2M1 magnitudes at once.
  // The low two bytes are always zero (perm selector 12).
  const uint32_t even = p & 0x07070707u;
  const uint32_t odd = (p >> 4) & 0x07070707u;
  const uint32_t le = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, even);
  const uint32_t lo = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, odd);
  const uint32_t he = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, even)
                      | ((p << 4) & 0x80808080u);
  const uint32_t ho = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, odd)
                      | (p & 0x80808080u);
  w[0] = __uint_as_float(__builtin_amdgcn_perm(he, le, 0x04000c0cu));
  w[1] = __uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x04000c0cu));
  w[2] = __uint_as_float(__builtin_amdgcn_perm(he, le, 0x05010c0cu));
  w[3] = __uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x05010c0cu));
  w[4] = __uint_as_float(__builtin_amdgcn_perm(he, le, 0x06020c0cu));
  w[5] = __uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x06020c0cu));
  w[6] = __uint_as_float(__builtin_amdgcn_perm(he, le, 0x07030c0cu));
  w[7] = __uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x07030c0cu));
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i] = e2m1_value((p >> (4 * i)) & 0x0Fu);
#endif
}

// Eight output rows per warp, four lanes per row.  At a fixed K strip the
// 32 lanes read 32 consecutive 4-byte words from the strip-major
// [expert][strip][row][16B] bank, so the weight read is one coalesced 128B
// transaction instead of eight scattered 16B groups.
__device__ __forceinline__ float mxfp4_lane_row_dot_packed(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    int expert, int row, int k, int n, int sub) {
  const int strips = k >> 5;
  const int64_t expert_strip = static_cast<int64_t>(expert) * strips;
  float acc = 0.0f;
#pragma unroll 4
  for (int strip = 0; strip < strips; ++strip) {
    const int64_t row_base = (expert_strip + strip) * n;
    const uint32_t p = *reinterpret_cast<const uint32_t*>(
        w + (row_base + row) * 16 + (sub << 2));
    const float sc = e8m0_value(scale[row_base + row]);
    const int c0 = (strip << 5) + (sub << 3);
    const uint4 raw = *reinterpret_cast<const uint4*>(x + c0);
    const float x0 = bf16_to_f32(static_cast<uint16_t>(raw.x));
    const float x1 = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
    const float x2 = bf16_to_f32(static_cast<uint16_t>(raw.y));
    const float x3 = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
    const float x4 = bf16_to_f32(static_cast<uint16_t>(raw.z));
    const float x5 = bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
    const float x6 = bf16_to_f32(static_cast<uint16_t>(raw.w));
    const float x7 = bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
#if defined(__gfx1100__)
    // Look up the top two FP32 bytes for four E2M1 magnitudes at once.
    // The low two bytes are always zero (perm selector 12).
    const uint32_t even = p & 0x07070707u;
    const uint32_t odd = (p >> 4) & 0x07070707u;
    const uint32_t le = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, even);
    const uint32_t lo = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, odd);
    const uint32_t he = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, even)
                        | ((p << 4) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, odd)
                        | (p & 0x80808080u);
    float block = 0.0f;
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(he, le, 0x04000c0cu)), x0, block);
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x04000c0cu)), x1, block);
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(he, le, 0x05010c0cu)), x2, block);
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x05010c0cu)), x3, block);
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(he, le, 0x06020c0cu)), x4, block);
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x06020c0cu)), x5, block);
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(he, le, 0x07030c0cu)), x6, block);
    block = fmaf(__uint_as_float(__builtin_amdgcn_perm(ho, lo, 0x07030c0cu)), x7, block);
#else
    const uint8_t b0 = static_cast<uint8_t>(p & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((p >> 8) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((p >> 16) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>(p >> 24);
    float block = 0.0f;
    block = fmaf(e2m1_value(b0 & 0x0F), x0, block);
    block = fmaf(e2m1_value(b0 >> 4), x1, block);
    block = fmaf(e2m1_value(b1 & 0x0F), x2, block);
    block = fmaf(e2m1_value(b1 >> 4), x3, block);
    block = fmaf(e2m1_value(b2 & 0x0F), x4, block);
    block = fmaf(e2m1_value(b2 >> 4), x5, block);
    block = fmaf(e2m1_value(b3 & 0x0F), x6, block);
    block = fmaf(e2m1_value(b3 >> 4), x7, block);
#endif
    acc = fmaf(sc, block, acc);
  }
  return acc;
}

// One warp per output row; each lane owns four consecutive columns (two
// packed bytes), so weight and activation loads are coalesced across the
// warp and no shared-memory reduction is needed.
__device__ __forceinline__ void mxfp4_warp_dot_rows(const uint16_t* x, const uint8_t* wrow,
                                                    const uint8_t* srow, int k, int rows, int lane,
                                                    float* acc) {
  for (int r = 0; r < rows; ++r) acc[r] = 0.0f;
  const int half_bytes = k >> 1;
  for (int base = 0; base < k; base += 128) {
    const int byte_idx = (base >> 1) + (lane << 1);
    if (byte_idx + 1 < half_bytes) {
      const uint16_t packed2 = *reinterpret_cast<const uint16_t*>(wrow + byte_idx);
      const int c0 = base + (lane << 2);
      const float scale = e8m0_value(srow[c0 >> 5]);
      const uint8_t lo = static_cast<uint8_t>(packed2 & 0xFFu);
      const uint8_t hi = static_cast<uint8_t>(packed2 >> 8);
      const float w0 = e2m1_value(lo & 0x0F) * scale;
      const float w1 = e2m1_value(lo >> 4) * scale;
      const float w2 = e2m1_value(hi & 0x0F) * scale;
      const float w3 = e2m1_value(hi >> 4) * scale;
      for (int r = 0; r < rows; ++r) {
        const uint64_t raw = *reinterpret_cast<const uint64_t*>(x + static_cast<int64_t>(r) * k + c0);
        acc[r] = fmaf(w0, bf16_to_f32(static_cast<uint16_t>(raw)), acc[r]);
        acc[r] = fmaf(w1, bf16_to_f32(static_cast<uint16_t>(raw >> 16)), acc[r]);
        acc[r] = fmaf(w2, bf16_to_f32(static_cast<uint16_t>(raw >> 32)), acc[r]);
        acc[r] = fmaf(w3, bf16_to_f32(static_cast<uint16_t>(raw >> 48)), acc[r]);
      }
    }
  }
}

// Two output rows per warp, keeping each row's exact per-lane accumulation
// order while sharing the activation load and adding a second independent
// FMA chain.
template <bool TwoRows>
__device__ __forceinline__ void mxfp4_warp_dot_two_rows(
    const uint16_t* x, const uint8_t* w0, const uint8_t* w1,
    const uint8_t* s0, const uint8_t* s1, int k, int lane,
    float& acc0, float& acc1) {
  acc0 = 0.0f;
  acc1 = 0.0f;
  const int half_bytes = k >> 1;
  for (int base = 0; base < k; base += 256) {
    const int byte_idx = (base >> 1) + (lane << 2);
    if (byte_idx + 3 < half_bytes) {
      const int c0 = base + (lane << 3);
      const uint64_t raw0 = *reinterpret_cast<const uint64_t*>(x + c0);
      const uint64_t raw1 = *reinterpret_cast<const uint64_t*>(x + c0 + 4);
      const float x0 = bf16_to_f32(static_cast<uint16_t>(raw0));
      const float x1 = bf16_to_f32(static_cast<uint16_t>(raw0 >> 16));
      const float x2 = bf16_to_f32(static_cast<uint16_t>(raw0 >> 32));
      const float x3 = bf16_to_f32(static_cast<uint16_t>(raw0 >> 48));
      const float x4 = bf16_to_f32(static_cast<uint16_t>(raw1));
      const float x5 = bf16_to_f32(static_cast<uint16_t>(raw1 >> 16));
      const float x6 = bf16_to_f32(static_cast<uint16_t>(raw1 >> 32));
      const float x7 = bf16_to_f32(static_cast<uint16_t>(raw1 >> 48));
      const uint32_t p0 = *reinterpret_cast<const uint32_t*>(w0 + byte_idx);
      const float sc0 = e8m0_value(s0[c0 >> 5]);
      const uint8_t b00 = static_cast<uint8_t>(p0 & 0xFFu);
      const uint8_t b01 = static_cast<uint8_t>((p0 >> 8) & 0xFFu);
      const uint8_t b02 = static_cast<uint8_t>((p0 >> 16) & 0xFFu);
      const uint8_t b03 = static_cast<uint8_t>(p0 >> 24);
      float block0 = 0.0f;
      block0 = fmaf(e2m1_value(b00 & 0x0F), x0, block0);
      block0 = fmaf(e2m1_value(b00 >> 4), x1, block0);
      block0 = fmaf(e2m1_value(b01 & 0x0F), x2, block0);
      block0 = fmaf(e2m1_value(b01 >> 4), x3, block0);
      block0 = fmaf(e2m1_value(b02 & 0x0F), x4, block0);
      block0 = fmaf(e2m1_value(b02 >> 4), x5, block0);
      block0 = fmaf(e2m1_value(b03 & 0x0F), x6, block0);
      block0 = fmaf(e2m1_value(b03 >> 4), x7, block0);
      acc0 = fmaf(sc0, block0, acc0);
      if constexpr (TwoRows) {
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(w1 + byte_idx);
        const float sc1 = e8m0_value(s1[c0 >> 5]);
        const uint8_t b10 = static_cast<uint8_t>(p1 & 0xFFu);
        const uint8_t b11 = static_cast<uint8_t>((p1 >> 8) & 0xFFu);
        const uint8_t b12 = static_cast<uint8_t>((p1 >> 16) & 0xFFu);
        const uint8_t b13 = static_cast<uint8_t>(p1 >> 24);
        float block1 = 0.0f;
        block1 = fmaf(e2m1_value(b10 & 0x0F), x0, block1);
        block1 = fmaf(e2m1_value(b10 >> 4), x1, block1);
        block1 = fmaf(e2m1_value(b11 & 0x0F), x2, block1);
        block1 = fmaf(e2m1_value(b11 >> 4), x3, block1);
        block1 = fmaf(e2m1_value(b12 & 0x0F), x4, block1);
        block1 = fmaf(e2m1_value(b12 >> 4), x5, block1);
        block1 = fmaf(e2m1_value(b13 & 0x0F), x6, block1);
        block1 = fmaf(e2m1_value(b13 >> 4), x7, block1);
        acc1 = fmaf(sc1, block1, acc1);
      }
    }
  }
}

__device__ __forceinline__ int64_t nemochonk_paged_row(
    const int32_t* block_table, int pos, int block_shift, int max_blocks) {
  if (pos < 0) return -1;
  const int logical = pos >> block_shift;
  if (logical < 0 || logical >= max_blocks) return -1;
  const int physical = block_table[logical];
  if (physical < 0) return -1;
  const int offset = pos & ((1 << block_shift) - 1);
  return (static_cast<int64_t>(physical) << block_shift) + offset;
}

__device__ __forceinline__ int nemochonk_live_count(const int64_t* live_counts) {
  return live_counts == nullptr ? 0 : static_cast<int>(live_counts[0]);
}

}  // namespace

// ---------------------------------------------------------------------------
// Elementwise and normalization
// ---------------------------------------------------------------------------

__global__ void nemochonk_rms_norm_bf16_kernel(const uint16_t* x, const float* weight, uint16_t* out, int rows,
                                               int hidden, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  const uint16_t* xrow = x + static_cast<int64_t>(row) * hidden;
  uint16_t* orow = out + static_cast<int64_t>(row) * hidden;
  float sum = 0.0f;
  for (int d = tid; d < hidden; d += blockDim.x) {
    const float v = bf16_to_f32(xrow[d]);
    sum += v * v;
  }
  const float variance = block_sum(sum, partial) / static_cast<float>(hidden);
  const float inv = rsqrtf(variance + eps);
  for (int d = tid; d < hidden; d += blockDim.x) {
    const float v = bf16_to_f32(xrow[d]);
    orow[d] = f32_to_bf16(v * inv * weight[d]);
  }
}

__global__ void nemochonk_group_rms_norm_gated_bf16_kernel(const uint16_t* x, const uint16_t* gate,
                                                           const float* weight, uint16_t* out, int rows, int heads,
                                                           int head_dim, int gate_stride, float eps) {
  const int row = blockIdx.x / heads;
  const int head = blockIdx.x % heads;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  const int64_t base = (static_cast<int64_t>(row) * heads + head) * head_dim;
  const int64_t gate_base = gate_stride > 0
      ? static_cast<int64_t>(row) * gate_stride + head * head_dim
      : base;
  if (head_dim == 64) {
    const int d = tid;
    const float gv = bf16_to_f32(gate[gate_base + d]);
    const float v = bf16_to_f32(x[base + d]) * (gv * sigmoidf_n(gv));
    const float variance = block_sum(v * v, partial) / 64.0f;
    const float inv = rsqrtf(variance + eps);
    out[base + d] = f32_to_bf16(v * inv * weight[head * 64 + d]);
    return;
  }
  float sum = 0.0f;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    const float v = bf16_to_f32(x[base + d]) * (bf16_to_f32(gate[gate_base + d]) *
                                                  sigmoidf_n(bf16_to_f32(gate[gate_base + d])));
    sum += v * v;
  }
  const float variance = block_sum(sum, partial) / static_cast<float>(head_dim);
  const float inv = rsqrtf(variance + eps);
  for (int d = tid; d < head_dim; d += blockDim.x) {
    const float gv = bf16_to_f32(gate[gate_base + d]);
    const float v = bf16_to_f32(x[base + d]) * (gv * sigmoidf_n(gv));
    out[base + d] = f32_to_bf16(v * inv * weight[head * head_dim + d]);
  }
}

__global__ void nemochonk_layer_norm_bf16_kernel(const uint16_t* x, const float* weight, const float* bias,
                                                 uint16_t* out, int rows, int width, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  const uint16_t* xrow = x + static_cast<int64_t>(row) * width;
  uint16_t* orow = out + static_cast<int64_t>(row) * width;
  float sum = 0.0f;
  for (int d = tid; d < width; d += blockDim.x) sum += bf16_to_f32(xrow[d]);
  const float mean = block_sum(sum, partial) / static_cast<float>(width);
  float var_sum = 0.0f;
  for (int d = tid; d < width; d += blockDim.x) {
    const float delta = bf16_to_f32(xrow[d]) - mean;
    var_sum += delta * delta;
  }
  const float variance = block_sum(var_sum, partial) / static_cast<float>(width);
  const float inv = rsqrtf(variance + eps);
  for (int d = tid; d < width; d += blockDim.x) {
    const float v = (bf16_to_f32(xrow[d]) - mean) * inv;
    orow[d] = f32_to_bf16(v * weight[d] + bias[d]);
  }
}

__device__ inline void nemo_load_bf16x8(const uint16_t* p, float* out) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  out[0] = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
  out[1] = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
  out[2] = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
  out[3] = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
  out[4] = bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
  out[5] = bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
  out[6] = bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
  out[7] = bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
}

__device__ inline void nemo_store_bf16x8(uint16_t* p, const float* in) {
  uint4 raw;
  raw.x = static_cast<uint32_t>(f32_to_bf16(in[0])) |
          (static_cast<uint32_t>(f32_to_bf16(in[1])) << 16);
  raw.y = static_cast<uint32_t>(f32_to_bf16(in[2])) |
          (static_cast<uint32_t>(f32_to_bf16(in[3])) << 16);
  raw.z = static_cast<uint32_t>(f32_to_bf16(in[4])) |
          (static_cast<uint32_t>(f32_to_bf16(in[5])) << 16);
  raw.w = static_cast<uint32_t>(f32_to_bf16(in[6])) |
          (static_cast<uint32_t>(f32_to_bf16(in[7])) << 16);
  *reinterpret_cast<uint4*>(p) = raw;
}

__device__ inline void nemo_load_f32x8(const float* p, float* out) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
  out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

__global__ void nemochonk_wide_read_bf16_kernel(
    const uint16_t* streams, const float* read_logit, const float* norm_weight, uint16_t* out,
    int rows, int hidden, int stream_count, float eps, const float* shortcut_logit,
    const float* shortcut_norm_weight, uint16_t* shortcut_out) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  const uint16_t* srow = streams + static_cast<int64_t>(row) * hidden * stream_count;
  uint16_t* orow = out + static_cast<int64_t>(row) * hidden;
  uint16_t* shortcut_row = shortcut_out == nullptr
                               ? nullptr
                               : shortcut_out + static_cast<int64_t>(row) * hidden;
  const bool has_shortcut = shortcut_row != nullptr;
  float factors[8];
  float shortcut_factors[8];
  for (int s = 0; s < stream_count; ++s) {
    factors[s] = bf16_round(sigmoidf_n(read_logit[s]));
    if (has_shortcut) shortcut_factors[s] = bf16_round(sigmoidf_n(shortcut_logit[s]));
  }
  float sum = 0.0f;
  float shortcut_sum = 0.0f;
  for (int d = tid; d < hidden; d += blockDim.x) {
    float mixed = 0.0f;
    float shortcut_mixed = 0.0f;
    for (int s = 0; s < stream_count; ++s) {
      const float sv = bf16_to_f32(srow[static_cast<int64_t>(s) * hidden + d]);
      mixed += factors[s] * sv;
      if (has_shortcut) shortcut_mixed += shortcut_factors[s] * sv;
    }
    const float rounded = bf16_round(mixed);
    orow[d] = f32_to_bf16(rounded);
    sum += rounded * rounded;
    if (has_shortcut) {
      const float shortcut_rounded = bf16_round(shortcut_mixed);
      shortcut_row[d] = f32_to_bf16(shortcut_rounded);
      shortcut_sum += shortcut_rounded * shortcut_rounded;
    }
  }
  const float variance = block_sum(sum, partial) / static_cast<float>(hidden);
  const float inv = rsqrtf(variance + eps);
  for (int d = tid; d < hidden; d += blockDim.x) {
    const float v = bf16_to_f32(orow[d]);
    orow[d] = f32_to_bf16(v * inv * norm_weight[d]);
  }
  if (has_shortcut) {
    const float shortcut_variance =
        block_sum(shortcut_sum, partial) / static_cast<float>(hidden);
    const float shortcut_inv = rsqrtf(shortcut_variance + eps);
    for (int d = tid; d < hidden; d += blockDim.x) {
      const float v = bf16_to_f32(shortcut_row[d]);
      shortcut_row[d] = f32_to_bf16(v * shortcut_inv * shortcut_norm_weight[d]);
    }
  }
}

__global__ void nemochonk_wide_write_bf16_kernel(
    const uint16_t* streams, const uint16_t* update, const uint16_t* extra_update,
    const float* write_logit, const float* retention_logit, float max_forget, uint16_t* out,
    int rows, int hidden, int stream_count, int has_extra, const float* next_read_logit,
    const float* next_norm_weight, uint16_t* next_normed, const float* next_shortcut_logit,
    const float* next_shortcut_norm_weight, uint16_t* next_shortcut_normed, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  __shared__ float shared_writes[8];
  __shared__ float shared_retentions[8];
  __shared__ float shared_next_factors[8];
  __shared__ float shared_next_shortcut_factors[8];
  const int64_t srow = static_cast<int64_t>(row) * hidden * stream_count;
  const int64_t urow = static_cast<int64_t>(row) * hidden;
  uint16_t* next_row = next_normed == nullptr
                           ? nullptr
                           : next_normed + static_cast<int64_t>(row) * hidden;
  uint16_t* next_shortcut_row = next_shortcut_normed == nullptr
                                    ? nullptr
                                    : next_shortcut_normed + static_cast<int64_t>(row) * hidden;
  const bool has_next = next_row != nullptr;
  const bool has_next_shortcut = next_shortcut_row != nullptr;
  if (tid < stream_count) {
    const int s = tid;
    shared_writes[s] = 2.0f * sigmoidf_n(write_logit[s]);
    shared_retentions[s] = 1.0f - max_forget * sigmoidf_n(-retention_logit[s]);
    if (has_next) shared_next_factors[s] = bf16_round(sigmoidf_n(next_read_logit[s]));
    if (has_next_shortcut) {
      shared_next_shortcut_factors[s] =
          bf16_round(sigmoidf_n(next_shortcut_logit[s]));
    }
  }
  __syncthreads();
  float writes[8];
  float retentions[8];
  float next_factors[8];
  float next_shortcut_factors[8];
  for (int s = 0; s < stream_count; ++s) {
    writes[s] = shared_writes[s];
    retentions[s] = shared_retentions[s];
    if (has_next) next_factors[s] = shared_next_factors[s];
    if (has_next_shortcut) {
      next_shortcut_factors[s] = shared_next_shortcut_factors[s];
    }
  }
  float sum = 0.0f;
  float shortcut_sum = 0.0f;
  for (int d = tid; d < hidden; d += blockDim.x) {
    float combined = bf16_to_f32(update[urow + d]);
    if (has_extra) combined += bf16_to_f32(extra_update[urow + d]);
    float mixed = 0.0f;
    float shortcut_mixed = 0.0f;
    for (int s = 0; s < stream_count; ++s) {
      const float residual = bf16_to_f32(streams[srow + static_cast<int64_t>(s) * hidden + d]);
      const uint16_t bits = f32_to_bf16(fmaf(combined, writes[s], residual * retentions[s]));
      out[srow + static_cast<int64_t>(s) * hidden + d] = bits;
      if (has_next) {
        const float sv = bf16_to_f32(bits);
        mixed += next_factors[s] * sv;
        if (has_next_shortcut) shortcut_mixed += next_shortcut_factors[s] * sv;
      }
    }
    if (has_next) {
      const float rounded = bf16_round(mixed);
      next_row[d] = f32_to_bf16(rounded);
      sum += rounded * rounded;
      if (has_next_shortcut) {
        const float shortcut_rounded = bf16_round(shortcut_mixed);
        next_shortcut_row[d] = f32_to_bf16(shortcut_rounded);
        shortcut_sum += shortcut_rounded * shortcut_rounded;
      }
    }
  }
  if (has_next) {
    const float variance = block_sum(sum, partial) / static_cast<float>(hidden);
    const float inv = rsqrtf(variance + eps);
    for (int d = tid; d < hidden; d += blockDim.x) {
      const float v = bf16_to_f32(next_row[d]);
      next_row[d] = f32_to_bf16(v * inv * next_norm_weight[d]);
    }
    if (has_next_shortcut) {
      const float shortcut_variance =
          block_sum(shortcut_sum, partial) / static_cast<float>(hidden);
      const float shortcut_inv = rsqrtf(shortcut_variance + eps);
      for (int d = tid; d < hidden; d += blockDim.x) {
        const float v = bf16_to_f32(next_shortcut_row[d]);
        next_shortcut_row[d] = f32_to_bf16(v * shortcut_inv * next_shortcut_norm_weight[d]);
      }
    }
  }
}

__global__ void nemochonk_wide_read_vec8_bf16_kernel(
    const uint16_t* streams, const float* read_logit, const float* norm_weight, uint16_t* out,
    int rows, int hidden, int stream_count, float eps, const float* shortcut_logit,
    const float* shortcut_norm_weight, uint16_t* shortcut_out) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  const uint16_t* srow = streams + static_cast<int64_t>(row) * hidden * stream_count;
  uint16_t* orow = out + static_cast<int64_t>(row) * hidden;
  uint16_t* shortcut_row = shortcut_out == nullptr
                               ? nullptr
                               : shortcut_out + static_cast<int64_t>(row) * hidden;
  const bool has_shortcut = shortcut_row != nullptr;
  const int vecs = hidden >> 3;
  const bool active = tid < vecs;
  float factors[8];
  float shortcut_factors[8];
  for (int s = 0; s < stream_count; ++s) {
    factors[s] = bf16_round(sigmoidf_n(read_logit[s]));
    if (has_shortcut) shortcut_factors[s] = bf16_round(sigmoidf_n(shortcut_logit[s]));
  }
  float rounded[8];
  float shortcut_rounded[8];
  float sum = 0.0f;
  float shortcut_sum = 0.0f;
  if (active) {
    const int d = tid << 3;
    float mixed[8] = {};
    float shortcut_mixed[8] = {};
    for (int s = 0; s < stream_count; ++s) {
      float sv[8];
      nemo_load_bf16x8(srow + static_cast<int64_t>(s) * hidden + d, sv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        mixed[j] += factors[s] * sv[j];
        if (has_shortcut) shortcut_mixed[j] += shortcut_factors[s] * sv[j];
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      rounded[j] = bf16_round(mixed[j]);
      sum += rounded[j] * rounded[j];
    }
    if (has_shortcut) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        shortcut_rounded[j] = bf16_round(shortcut_mixed[j]);
        shortcut_sum += shortcut_rounded[j] * shortcut_rounded[j];
      }
    }
  }
  const float variance = block_sum(sum, partial) / static_cast<float>(hidden);
  const float inv = rsqrtf(variance + eps);
  if (active) {
    const int d = tid << 3;
    float w[8];
    float y[8];
    nemo_load_f32x8(norm_weight + d, w);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = rounded[j] * inv * w[j];
    nemo_store_bf16x8(orow + d, y);
  }
  if (has_shortcut) {
    const float shortcut_variance =
        block_sum(shortcut_sum, partial) / static_cast<float>(hidden);
    const float shortcut_inv = rsqrtf(shortcut_variance + eps);
    if (active) {
      const int d = tid << 3;
      float w[8];
      float y[8];
      nemo_load_f32x8(shortcut_norm_weight + d, w);
#pragma unroll
      for (int j = 0; j < 8; ++j) y[j] = shortcut_rounded[j] * shortcut_inv * w[j];
      nemo_store_bf16x8(shortcut_row + d, y);
    }
  }
}

__global__ void nemochonk_wide_write_vec8_bf16_kernel(
    const uint16_t* streams, const uint16_t* update, const uint16_t* extra_update,
    const float* write_logit, const float* retention_logit, float max_forget, uint16_t* out,
    int rows, int hidden, int stream_count, int has_extra, const float* next_read_logit,
    const float* next_norm_weight, uint16_t* next_normed, const float* next_shortcut_logit,
    const float* next_shortcut_norm_weight, uint16_t* next_shortcut_normed, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  __shared__ float shared_writes[8];
  __shared__ float shared_retentions[8];
  __shared__ float shared_next_factors[8];
  __shared__ float shared_next_shortcut_factors[8];
  const int64_t srow = static_cast<int64_t>(row) * hidden * stream_count;
  const int64_t urow = static_cast<int64_t>(row) * hidden;
  uint16_t* next_row = next_normed == nullptr
                           ? nullptr
                           : next_normed + static_cast<int64_t>(row) * hidden;
  uint16_t* next_shortcut_row = next_shortcut_normed == nullptr
                                    ? nullptr
                                    : next_shortcut_normed + static_cast<int64_t>(row) * hidden;
  const bool has_next = next_row != nullptr;
  const bool has_next_shortcut = next_shortcut_row != nullptr;
  const int vecs = hidden >> 3;
  const bool active = tid < vecs;
  if (tid < stream_count) {
    const int s = tid;
    shared_writes[s] = 2.0f * sigmoidf_n(write_logit[s]);
    shared_retentions[s] = 1.0f - max_forget * sigmoidf_n(-retention_logit[s]);
    if (has_next) shared_next_factors[s] = bf16_round(sigmoidf_n(next_read_logit[s]));
    if (has_next_shortcut) {
      shared_next_shortcut_factors[s] =
          bf16_round(sigmoidf_n(next_shortcut_logit[s]));
    }
  }
  __syncthreads();
  float writes[8];
  float retentions[8];
  float next_factors[8];
  float next_shortcut_factors[8];
  for (int s = 0; s < stream_count; ++s) {
    writes[s] = shared_writes[s];
    retentions[s] = shared_retentions[s];
    if (has_next) next_factors[s] = shared_next_factors[s];
    if (has_next_shortcut) {
      next_shortcut_factors[s] = shared_next_shortcut_factors[s];
    }
  }
  float rounded[8];
  float shortcut_rounded[8];
  float sum = 0.0f;
  float shortcut_sum = 0.0f;
  if (active) {
    const int d = tid << 3;
    float combined[8];
    nemo_load_bf16x8(update + urow + d, combined);
    if (has_extra) {
      float extra[8];
      nemo_load_bf16x8(extra_update + urow + d, extra);
#pragma unroll
      for (int j = 0; j < 8; ++j) combined[j] += extra[j];
    }
    float mixed[8] = {};
    float shortcut_mixed[8] = {};
    for (int s = 0; s < stream_count; ++s) {
      float residual[8];
      nemo_load_bf16x8(streams + srow + static_cast<int64_t>(s) * hidden + d, residual);
      uint16_t bits[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        bits[j] = f32_to_bf16(fmaf(combined[j], writes[s], residual[j] * retentions[s]));
      }
      *reinterpret_cast<uint4*>(out + srow + static_cast<int64_t>(s) * hidden + d) =
          make_uint4(
              static_cast<uint32_t>(bits[0]) | (static_cast<uint32_t>(bits[1]) << 16),
              static_cast<uint32_t>(bits[2]) | (static_cast<uint32_t>(bits[3]) << 16),
              static_cast<uint32_t>(bits[4]) | (static_cast<uint32_t>(bits[5]) << 16),
              static_cast<uint32_t>(bits[6]) | (static_cast<uint32_t>(bits[7]) << 16));
      if (has_next) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float sv = bf16_to_f32(bits[j]);
          mixed[j] += next_factors[s] * sv;
          if (has_next_shortcut) shortcut_mixed[j] += next_shortcut_factors[s] * sv;
        }
      }
    }
    if (has_next) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        rounded[j] = bf16_round(mixed[j]);
        sum += rounded[j] * rounded[j];
      }
      if (has_next_shortcut) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          shortcut_rounded[j] = bf16_round(shortcut_mixed[j]);
          shortcut_sum += shortcut_rounded[j] * shortcut_rounded[j];
        }
      }
    }
  }
  if (has_next) {
    const float variance = block_sum(sum, partial) / static_cast<float>(hidden);
    const float inv = rsqrtf(variance + eps);
    if (active) {
      const int d = tid << 3;
      float w[8];
      float y[8];
      nemo_load_f32x8(next_norm_weight + d, w);
#pragma unroll
      for (int j = 0; j < 8; ++j) y[j] = rounded[j] * inv * w[j];
      nemo_store_bf16x8(next_row + d, y);
    }
    if (has_next_shortcut) {
      const float shortcut_variance =
          block_sum(shortcut_sum, partial) / static_cast<float>(hidden);
      const float shortcut_inv = rsqrtf(shortcut_variance + eps);
      if (active) {
        const int d = tid << 3;
        float w[8];
        float y[8];
        nemo_load_f32x8(next_shortcut_norm_weight + d, w);
#pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = shortcut_rounded[j] * shortcut_inv * w[j];
        nemo_store_bf16x8(next_shortcut_row + d, y);
      }
    }
  }
}

__global__ void nemochonk_clamped_relu2_bf16_kernel(const uint16_t* x, uint16_t* out, int64_t count,
                                                    float clamp_scale) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float v = bf16_to_f32(x[index]);
  const float clamped = clamp_scale * tanhf(v / clamp_scale);
  const float relu = clamped > 0.f ? clamped : 0.f;
  out[index] = f32_to_bf16(relu * relu);
}

__global__ void nemochonk_f32_to_bf16_kernel(const float* x, uint16_t* out, int64_t count) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  out[index] = f32_to_bf16(x[index]);
}

__global__ void nemochonk_weighted_accum_f32_kernel(const uint16_t* x, float* accum, float weight, int64_t count) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  accum[index] += weight * bf16_to_f32(x[index]);
}

__global__ void nemochonk_embed_bf16_kernel(const uint16_t* table, const int32_t* ids, uint16_t* out, int tokens,
                                            int hidden) {
  const int t = blockIdx.x;
  const int id = ids[t];
  const uint16_t* src = table + static_cast<int64_t>(id) * hidden;
  uint16_t* dst = out + static_cast<int64_t>(t) * hidden;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) dst[d] = src[d];
}

__global__ void nemochonk_repeat_streams_bf16_kernel(const uint16_t* embed, uint16_t* streams, int tokens,
                                                     int hidden, int stream_count) {
  const int t = blockIdx.x;
  const int total = hidden * stream_count;
  const uint16_t* src = embed + static_cast<int64_t>(t) * hidden;
  uint16_t* dst = streams + static_cast<int64_t>(t) * total;
  for (int i = threadIdx.x; i < total; i += blockDim.x) dst[i] = src[i % hidden];
}

__global__ void nemochonk_copy_rows_bf16_kernel(const uint16_t* src, int64_t src_stride, uint16_t* dst,
                                                int64_t dst_stride, int tokens, int width, int src_offset) {
  const int t = blockIdx.x;
  const uint16_t* s = src + static_cast<int64_t>(t) * src_stride + src_offset;
  uint16_t* d = dst + static_cast<int64_t>(t) * dst_stride;
  for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
}

// ---------------------------------------------------------------------------
// GDP mixer
// ---------------------------------------------------------------------------

// Put every layer's state back to how it was after snapshot ``index`` + 1 rows.
// table: conv history, state, conv snapshots and state snapshots of each layer.
__global__ void nemochonk_gdp_restore_kernel(uint4* const* table, int index, int conv_vectors,
                                             int state_vectors) {
  uint4* const* layer = table + 4 * blockIdx.y;
  const int conv_groups = (conv_vectors + blockDim.x - 1) / blockDim.x;
  const bool conv = blockIdx.x < conv_groups;
  const int vectors = conv ? conv_vectors : state_vectors;
  const int i = (blockIdx.x - (conv ? 0 : conv_groups)) * blockDim.x + threadIdx.x;
  if (i >= vectors) return;
  const uint4* from = layer[conv ? 2 : 3] + static_cast<int64_t>(index) * vectors;
  layer[conv ? 0 : 1][i] = from[i];
}

// Four-channel vectorized path for the production kernel_size=4 GDP
// convolution. Each thread owns four adjacent channels so every token row
// load/store is an 8-byte vector transaction instead of four 2-byte scalar
// transactions; arithmetic and BF16 rounding match the scalar kernel.
__global__ void nemochonk_gdp_conv_vec4_bf16_kernel(
    const uint16_t* __restrict__ mixed,
    const uint16_t* __restrict__ conv_weight,
    uint16_t* __restrict__ history,
    uint16_t* __restrict__ out,
    int tokens,
    int conv_dim,
    int mixed_stride,
    int chunk_tokens) {
  const int d0 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x)) * 4;
  if (d0 >= conv_dim) return;
  const int t0 = static_cast<int>(blockIdx.y) * chunk_tokens;
  if (t0 >= tokens) return;
  const int t1 = min(tokens, t0 + chunk_tokens);
  float win[4][4];
  float wgt[4][4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      wgt[k][c] = bf16_to_f32(conv_weight[(d0 + c) * 4 + k]);
    }
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int p = t0 - 3 + j;
    const uint16_t* h = p >= 0
        ? mixed + static_cast<int64_t>(p) * mixed_stride + d0
        : history + static_cast<int64_t>(j) * conv_dim + d0;
    const uint32_t pair0 = *reinterpret_cast<const uint32_t*>(h);
    const uint32_t pair1 = *reinterpret_cast<const uint32_t*>(h + 2);
    win[j][0] = bf16_to_f32(static_cast<uint16_t>(pair0 & 0xffffu));
    win[j][1] = bf16_to_f32(static_cast<uint16_t>(pair0 >> 16));
    win[j][2] = bf16_to_f32(static_cast<uint16_t>(pair1 & 0xffffu));
    win[j][3] = bf16_to_f32(static_cast<uint16_t>(pair1 >> 16));
  }
  for (int t = t0; t < t1; ++t) {
    const uint16_t* src = mixed + static_cast<int64_t>(t) * mixed_stride + d0;
    const uint32_t pair0 = *reinterpret_cast<const uint32_t*>(src);
    const uint32_t pair1 = *reinterpret_cast<const uint32_t*>(src + 2);
    const float cur[4] = {
        bf16_to_f32(static_cast<uint16_t>(pair0 & 0xffffu)),
        bf16_to_f32(static_cast<uint16_t>(pair0 >> 16)),
        bf16_to_f32(static_cast<uint16_t>(pair1 & 0xffffu)),
        bf16_to_f32(static_cast<uint16_t>(pair1 >> 16)),
    };
    uint16_t bits[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float raw = 0.0f;
      raw += win[0][c] * wgt[0][c];
      raw += win[1][c] * wgt[1][c];
      raw += win[2][c] * wgt[2][c];
      raw += cur[c] * wgt[3][c];
      const float silu = raw * sigmoidf_n(raw);
      bits[c] = f32_to_bf16(silu);
      win[0][c] = win[1][c];
      win[1][c] = win[2][c];
      win[2][c] = cur[c];
    }
    uint16_t* dst = out + static_cast<int64_t>(t) * conv_dim + d0;
    const uint32_t op0 = static_cast<uint32_t>(bits[0]) |
        (static_cast<uint32_t>(bits[1]) << 16);
    const uint32_t op1 = static_cast<uint32_t>(bits[2]) |
        (static_cast<uint32_t>(bits[3]) << 16);
    *reinterpret_cast<uint32_t*>(dst) = op0;
    *reinterpret_cast<uint32_t*>(dst + 2) = op1;
  }
  if (t1 == tokens) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      uint16_t* h = history + static_cast<int64_t>(j) * conv_dim + d0;
      const uint32_t hp0 = static_cast<uint32_t>(f32_to_bf16(win[j][0])) |
          (static_cast<uint32_t>(f32_to_bf16(win[j][1])) << 16);
      const uint32_t hp1 = static_cast<uint32_t>(f32_to_bf16(win[j][2])) |
          (static_cast<uint32_t>(f32_to_bf16(win[j][3])) << 16);
      *reinterpret_cast<uint32_t*>(h) = hp0;
      *reinterpret_cast<uint32_t*>(h + 2) = hp1;
    }
  }
}

// Token-chunked causal depthwise convolution. Each block covers one channel
// tile and a token slice with a kernel_size-1 halo, so the token dimension
// spreads across blocks instead of serializing per channel.
__global__ void nemochonk_gdp_conv_bf16_kernel(const uint16_t* mixed, const uint16_t* conv_weight,
                                               uint16_t* history, uint16_t* out, int tokens, int conv_dim,
                                               int kernel_size, int mixed_stride,
                                               uint16_t* history_snapshots, int snapshot_tokens,
                                               int chunk_tokens) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= conv_dim) return;
  const int t0 = static_cast<int>(blockIdx.y) * chunk_tokens;
  if (t0 >= tokens) return;
  const int t1 = min(tokens, t0 + chunk_tokens);
  float window[NEMO_CONV_MAX_KERNEL];
  float wgt[NEMO_CONV_MAX_KERNEL];
  for (int j = 0; j < kernel_size - 1; ++j) {
    const int p = t0 - (kernel_size - 1) + j;
    window[j] = bf16_to_f32(
        p >= 0 ? mixed[static_cast<int64_t>(p) * mixed_stride + d]
               : history[static_cast<int64_t>(j) * conv_dim + d]);
  }
  for (int k = 0; k < kernel_size; ++k) wgt[k] = bf16_to_f32(conv_weight[static_cast<int64_t>(d) * kernel_size + k]);
  for (int t = t0; t < t1; ++t) {
    window[kernel_size - 1] = bf16_to_f32(mixed[static_cast<int64_t>(t) * mixed_stride + d]);
    float raw = 0.0f;
    for (int k = 0; k < kernel_size; ++k) raw += window[k] * wgt[k];
    const float silu = raw * sigmoidf_n(raw);
    out[static_cast<int64_t>(t) * conv_dim + d] = f32_to_bf16(silu);
    for (int j = 0; j < kernel_size - 1; ++j) window[j] = window[j + 1];
    if (history_snapshots != nullptr && t < snapshot_tokens) {
      const int64_t snap_base = static_cast<int64_t>(t) * (kernel_size - 1) * conv_dim;
      for (int j = 0; j < kernel_size - 1; ++j) {
        history_snapshots[snap_base + static_cast<int64_t>(j) * conv_dim + d] = f32_to_bf16(window[j]);
      }
    }
  }
  if (t1 == tokens) {
    for (int j = 0; j < kernel_size - 1; ++j) {
      history[static_cast<int64_t>(j) * conv_dim + d] = f32_to_bf16(window[j]);
    }
  }
}

__global__ void nemochonk_gdp_recurrence_bf16_kernel(const uint16_t* convolved, const uint16_t* decay_logits,
                                                     const uint16_t* beta_logits, const float* a_log,
                                                     const float* dt_bias, float* state, uint16_t* out, int tokens,
                                                     int v_heads, int qk_dim, int v_dim, int householder,
                                                     int decay_stride, int beta_stride,
                                                     float* state_snapshots, int snapshot_tokens, float decay_min) {
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float state_s[NEMO_GDP_MAX_V * NEMO_GDP_MAX_QK];
  __shared__ float q_norm[NEMO_GDP_MAX_QK];
  __shared__ float k_norm[NEMO_GDP_MAX_QK];
  __shared__ float partial[33];
  const int conv_dim = v_heads * qk_dim + v_heads * householder * (qk_dim + v_dim);
  const int q_base = head * qk_dim;
  const int k_base = v_heads * qk_dim + head * householder * qk_dim;
  const int v_base = v_heads * qk_dim + v_heads * householder * qk_dim + head * householder * v_dim;
  const int out_dim = v_heads * v_dim;
  const int state_head_base = head * v_dim * qk_dim;
  const int state_size = v_dim * qk_dim;
  // Transpose the shared-memory state to [qk][v] so the v threads access
  // consecutive banks instead of colliding on a 128-float row stride.
  for (int i = tid; i < state_size; i += blockDim.x) {
    const int v = i / qk_dim;
    const int j = i - v * qk_dim;
    state_s[j * v_dim + v] = state[state_head_base + i];
  }
  __syncthreads();
  const float a = -expf(a_log[head]);
  const float dtb = dt_bias[head];
  const float qk_scale = rsqrtf(static_cast<float>(qk_dim));
  for (int t = 0; t < tokens; ++t) {
    const int64_t conv_row = static_cast<int64_t>(t) * conv_dim;
    float qsum = 0.0f;
    for (int j = tid; j < qk_dim; j += blockDim.x) {
      const float qv = bf16_to_f32(convolved[conv_row + q_base + j]);
      q_norm[j] = qv;
      qsum += qv * qv;
    }
    const float qtotal = block_sum(qsum, partial);
    const float qscale = rsqrtf(qtotal + 1e-6f) * qk_scale;
    for (int j = tid; j < qk_dim; j += blockDim.x) q_norm[j] *= qscale;
    const float decay_logit = bf16_to_f32(decay_logits[static_cast<int64_t>(t) * decay_stride + head]);
    const float decay = expf(fmaxf(a * softplusf_n(decay_logit + dtb), decay_min));
    __syncthreads();
    for (int h = 0; h < householder; ++h) {
      float ksum = 0.0f;
      for (int j = tid; j < qk_dim; j += blockDim.x) {
        const float kv = bf16_to_f32(convolved[conv_row + k_base + h * qk_dim + j]);
        k_norm[j] = kv;
        ksum += kv * kv;
      }
      const float ktotal = block_sum(ksum, partial);
      const float kscale = rsqrtf(ktotal + 1e-6f);
      for (int j = tid; j < qk_dim; j += blockDim.x) k_norm[j] *= kscale;
      const float beta = sigmoidf_n(
          bf16_to_f32(beta_logits[static_cast<int64_t>(t) * beta_stride + head * householder + h]));
      __syncthreads();
      for (int v = tid; v < v_dim; v += blockDim.x) {
        if (h == 0) {
          for (int j = 0; j < qk_dim; ++j) state_s[j * v_dim + v] *= decay;
        }
        float memory = 0.0f;
        for (int j = 0; j < qk_dim; ++j) memory += state_s[j * v_dim + v] * k_norm[j];
        const float value = bf16_to_f32(convolved[conv_row + v_base + h * v_dim + v]);
        const float delta = (value - memory) * beta;
        float core = 0.0f;
        for (int j = 0; j < qk_dim; ++j) {
          float nv = state_s[j * v_dim + v] + delta * k_norm[j];
          state_s[j * v_dim + v] = nv;
          core += nv * q_norm[j];
        }
        out[static_cast<int64_t>(t) * out_dim + head * v_dim + v] = f32_to_bf16(core);
      }
      __syncthreads();
    }
    if (state_snapshots != nullptr && t < snapshot_tokens) {
      const int64_t total_state = static_cast<int64_t>(v_heads) * v_dim * qk_dim;
      const int64_t snap_base = static_cast<int64_t>(t) * total_state + state_head_base;
      for (int i = tid; i < state_size; i += blockDim.x) {
        const int v = i / qk_dim;
        const int j = i - v * qk_dim;
        state_snapshots[snap_base + i] = state_s[j * v_dim + v];
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < state_size; i += blockDim.x) {
    const int v = i / qk_dim;
    const int j = i - v * qk_dim;
    state[state_head_base + i] = state_s[j * v_dim + v];
  }
}

// ---------------------------------------------------------------------------
// Sparse MQA + indexer
// ---------------------------------------------------------------------------

// Parallel GDP recurrence for prefill: each warp owns one value row, holds
// its 128-wide state row in registers (strided across 32 lanes), and all
// warps in the block share one token's normalized q/k vectors, decay and beta.
template <int ELEMS>
__global__ void nemochonk_gdp_recurrence_prefill_bf16_kernel(
    const uint16_t* convolved, const uint16_t* decay_logits, const uint16_t* beta_logits,
    const float* a_log, const float* dt_bias, float* state, uint16_t* out, int tokens,
    int v_heads, int qk_dim, int v_dim, int householder, int decay_stride, int beta_stride,
    float* state_snapshots, int snapshot_tokens, float decay_min) {
  __shared__ float q_norm[NEMO_GDP_MAX_QK];
  __shared__ float k_norm[NEMO_GDP_PREFILL_MAX_HOUSEHOLDER][NEMO_GDP_MAX_QK];
  __shared__ float beta_s[NEMO_GDP_PREFILL_MAX_HOUSEHOLDER];
  __shared__ float decay_s;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v_groups = (v_dim + NEMO_GDP_PREFILL_WARPS - 1) / NEMO_GDP_PREFILL_WARPS;
  const int head = blockIdx.x / v_groups;
  const int group = blockIdx.x - head * v_groups;
  const int v = group * NEMO_GDP_PREFILL_WARPS + warp;
  const bool active = v < v_dim;
  const int conv_dim = v_heads * qk_dim + v_heads * householder * (qk_dim + v_dim);
  const int q_base = head * qk_dim;
  const int k_base = v_heads * qk_dim + head * householder * qk_dim;
  const int v_base = v_heads * qk_dim + v_heads * householder * qk_dim + head * householder * v_dim;
  const int out_dim = v_heads * v_dim;
  const int state_head_base = head * v_dim * qk_dim;
  constexpr int elems = ELEMS;
  float s[ELEMS] = {};
  if (active) {
    for (int r = 0; r < elems; ++r) {
      const int j = lane + (r << 5);
      if (j < qk_dim) s[r] = state[state_head_base + v * qk_dim + j];
    }
  }
  const float a = -expf(a_log[head]);
  const float dtb = dt_bias[head];
  const float qk_scale = rsqrtf(static_cast<float>(qk_dim));
  const int64_t total_state = static_cast<int64_t>(v_heads) * v_dim * qk_dim;
  for (int t = 0; t < tokens; ++t) {
    const int64_t conv_row = static_cast<int64_t>(t) * conv_dim;
    if (warp == 0) {
      float sum = 0.f;
      for (int r = 0; r < elems; ++r) {
        const int j = lane + (r << 5);
        if (j < qk_dim) {
          const float qv = bf16_to_f32(convolved[conv_row + q_base + j]);
          q_norm[j] = qv;
          sum += qv * qv;
        }
      }
      sum = warp_sum(sum);
      const float qscale = rsqrtf(sum + 1e-6f) * qk_scale;
      for (int r = 0; r < elems; ++r) {
        const int j = lane + (r << 5);
        if (j < qk_dim) q_norm[j] *= qscale;
      }
    } else if (warp <= householder) {
      const int h = warp - 1;
      float sum = 0.f;
      for (int r = 0; r < elems; ++r) {
        const int j = lane + (r << 5);
        if (j < qk_dim) {
          const float kv = bf16_to_f32(convolved[conv_row + k_base + h * qk_dim + j]);
          k_norm[h][j] = kv;
          sum += kv * kv;
        }
      }
      sum = warp_sum(sum);
      const float kscale = rsqrtf(sum + 1e-6f);
      for (int r = 0; r < elems; ++r) {
        const int j = lane + (r << 5);
        if (j < qk_dim) k_norm[h][j] *= kscale;
      }
    } else if (warp == NEMO_GDP_PREFILL_WARPS - 1 && lane == 0) {
      const float decay_logit =
          bf16_to_f32(decay_logits[static_cast<int64_t>(t) * decay_stride + head]);
      decay_s = expf(fmaxf(a * softplusf_n(decay_logit + dtb), decay_min));
      for (int h = 0; h < householder; ++h) {
        beta_s[h] = sigmoidf_n(bf16_to_f32(
            beta_logits[static_cast<int64_t>(t) * beta_stride + head * householder + h]));
      }
    }
    __syncthreads();
    if (active) {
      const float decay = decay_s;
      for (int r = 0; r < elems; ++r) s[r] *= decay;
      for (int h = 0; h < householder; ++h) {
        float mem_part = 0.f;
        float k_local[ELEMS] = {};
        for (int r = 0; r < elems; ++r) {
          const int j = lane + (r << 5);
          if (j < qk_dim) {
            k_local[r] = k_norm[h][j];
            mem_part = fmaf(s[r], k_local[r], mem_part);
          }
        }
        const float memory = warp_sum(mem_part);
        const float value =
            bf16_to_f32(convolved[conv_row + v_base + h * v_dim + v]);
        const float delta = (value - memory) * beta_s[h];
        for (int r = 0; r < elems; ++r) s[r] = fmaf(delta, k_local[r], s[r]);
      }
      float core_part = 0.f;
      for (int r = 0; r < elems; ++r) {
        const int j = lane + (r << 5);
        if (j < qk_dim) core_part = fmaf(s[r], q_norm[j], core_part);
      }
      const float core = warp_sum(core_part);
      if (lane == 0) {
        out[static_cast<int64_t>(t) * out_dim + head * v_dim + v] = f32_to_bf16(core);
      }
      if (state_snapshots != nullptr && t < snapshot_tokens) {
        const int64_t snap_base =
            static_cast<int64_t>(t) * total_state + state_head_base + v * qk_dim;
        for (int r = 0; r < elems; ++r) {
          const int j = lane + (r << 5);
          if (j < qk_dim) state_snapshots[snap_base + j] = s[r];
        }
      }
    }
    __syncthreads();
  }
  if (active) {
    for (int r = 0; r < elems; ++r) {
      const int j = lane + (r << 5);
      if (j < qk_dim) state[state_head_base + v * qk_dim + j] = s[r];
    }
  }
}


__device__ inline float4 gdp_rs_scale4(float4 v, float s) {
  return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ inline float gdp_rs_dot4(float4 a, float4 b) {
  float acc = a.x * b.x;
  acc = fmaf(a.y, b.y, acc);
  acc = fmaf(a.z, b.z, acc);
  return fmaf(a.w, b.w, acc);
}

__device__ inline float4 gdp_rs_load_bf16x4(const uint16_t* p) {
  const uint2 bits = *reinterpret_cast<const uint2*>(p);
  return make_float4(
      bf16_to_f32(static_cast<uint16_t>(bits.x & 0xFFFFu)),
      bf16_to_f32(static_cast<uint16_t>(bits.x >> 16)),
      bf16_to_f32(static_cast<uint16_t>(bits.y & 0xFFFFu)),
      bf16_to_f32(static_cast<uint16_t>(bits.y >> 16)));
}

template <int LANES>
__device__ inline float gdp_rs_group_sum(float value) {
#pragma unroll
  for (int d = 1; d < LANES; d <<= 1) {
    value += __shfl_xor(value, d, 32);
  }
  return value;
}

__device__ inline float gdp_rs_warp_sum(float value) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    value += __shfl_xor(value, d, 32);
  }
  return value;
}

template <int HOUSEHOLDER>
struct GdpRowsplitWindow {
  float4 q;
  float4 k[HOUSEHOLDER];
  float v[HOUSEHOLDER];
  float decay_logit;
  float beta_logits[HOUSEHOLDER];
};

// Row-split GDP prefill recurrence adapted from the Ornith/Qwen4 gfx1151
// layout: four lanes own one value column (32 keys each as eight float4
// vectors), four waves cover 32 columns per block, and a double-buffered
// four-token LDS window hides the global q/k/v/decay/beta loads. The state
// stays in the checkpoint's row-major [head][v][qk] layout; output and
// snapshot writes keep the same layout as the column-warp prefill kernel.
template <int HOUSEHOLDER, int LANES = 8>
__launch_bounds__(128, 2)
__global__ void nemochonk_gdp_recurrence_prefill_rowsplit_bf16_kernel(
    const uint16_t* __restrict__ convolved,
    const uint16_t* __restrict__ decay_logits,
    const uint16_t* __restrict__ beta_logits,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ out,
    int tokens,
    int v_heads,
    int qk_dim,
    int v_dim,
    int decay_stride,
    int beta_stride,
    float* __restrict__ state_snapshots,
    int snapshot_tokens, float decay_min) {
  constexpr int kQK = 128;
  constexpr int kLanesPerRow = LANES;
  constexpr int kKeysPerLane = kQK / kLanesPerRow;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kWaves = 4;
  constexpr int kRowsPerWave = 32 / kLanesPerRow;
  constexpr int kRowsPerBlock = kRowsPerWave * kWaves;
  constexpr int kW = 4;
  constexpr int kAhead = 3;
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int segment = lane & (kLanesPerRow - 1);
  const int row_local = warp * kRowsPerWave + (lane / kLanesPerRow);
  const int row = blockIdx.y * kRowsPerBlock + row_local;
  const int qk_slot = (lane % kVec) * kLanesPerRow + (lane / kVec);
  const bool row_valid = row < v_dim;
  const int conv_dim =
      v_heads * qk_dim + v_heads * HOUSEHOLDER * (qk_dim + v_dim);
  const int q_base = head * qk_dim;
  const int k_base = v_heads * qk_dim + head * HOUSEHOLDER * qk_dim;
  const int v_base = v_heads * qk_dim +
      v_heads * HOUSEHOLDER * qk_dim + head * HOUSEHOLDER * v_dim;
  const int out_dim = v_heads * v_dim;
  const int64_t state_head_base =
      static_cast<int64_t>(head) * v_dim * qk_dim;
  const int64_t total_state =
      static_cast<int64_t>(v_heads) * v_dim * qk_dim;
  const float a = -expf(a_log[head]);
  const float dtb = dt_bias[head];
  const float qk_scale = rsqrtf(static_cast<float>(qk_dim));

  __shared__ float4 s_qk[2][kW][1 + HOUSEHOLDER][32];
  __shared__ float s_v[2][kW][HOUSEHOLDER][32];
  __shared__ float s_decay[2][kW];
  __shared__ float s_beta[2][kW][HOUSEHOLDER];

  float4 s[kVec];
  if (row_valid) {
    const float* state_col =
        state + state_head_base + static_cast<int64_t>(row) * qk_dim +
        segment * kKeysPerLane;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[i] = *reinterpret_cast<const float4*>(state_col + i * 4);
    }
  } else {
#pragma unroll
    for (int i = 0; i < kVec; ++i) s[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  GdpRowsplitWindow<HOUSEHOLDER> r0;
  GdpRowsplitWindow<HOUSEHOLDER> r1;
  GdpRowsplitWindow<HOUSEHOLDER> r2;
  const int last_token = tokens - 1;
  const int v_col = blockIdx.y * kRowsPerBlock + lane;

  const auto load_window = [&](int w, GdpRowsplitWindow<HOUSEHOLDER>& r) {
    const int t = min(w * kW + warp, last_token);
    const int64_t conv_row = static_cast<int64_t>(t) * conv_dim;
    r.q = gdp_rs_load_bf16x4(convolved + conv_row + q_base + lane * 4);
#pragma unroll
    for (int h = 0; h < HOUSEHOLDER; ++h) {
      r.k[h] = gdp_rs_load_bf16x4(
          convolved + conv_row + k_base + h * qk_dim + lane * 4);
      r.v[h] = v_col < v_dim
          ? bf16_to_f32(convolved[conv_row + v_base + h * v_dim + v_col])
          : 0.0f;
    }
    if (lane == 0) {
      r.decay_logit =
          bf16_to_f32(decay_logits[static_cast<int64_t>(t) * decay_stride + head]);
#pragma unroll
      for (int h = 0; h < HOUSEHOLDER; ++h) {
        r.beta_logits[h] = bf16_to_f32(
            beta_logits[static_cast<int64_t>(t) * beta_stride +
                        head * HOUSEHOLDER + h]);
      }
    } else {
      r.decay_logit = 0.0f;
#pragma unroll
      for (int h = 0; h < HOUSEHOLDER; ++h) r.beta_logits[h] = 0.0f;
    }
  };

  const auto commit_window = [&](const GdpRowsplitWindow<HOUSEHOLDER>& r,
                                 int lds) {
    float qsum = gdp_rs_dot4(r.q, r.q);
    qsum = gdp_rs_warp_sum(qsum);
    s_qk[lds][warp][0][qk_slot] =
        gdp_rs_scale4(r.q, rsqrtf(qsum + 1e-6f) * qk_scale);
#pragma unroll
    for (int h = 0; h < HOUSEHOLDER; ++h) {
      float ksum = gdp_rs_dot4(r.k[h], r.k[h]);
      ksum = gdp_rs_warp_sum(ksum);
      s_qk[lds][warp][1 + h][qk_slot] =
          gdp_rs_scale4(r.k[h], rsqrtf(ksum + 1e-6f));
      s_v[lds][warp][h][lane] = r.v[h];
    }
    if (lane == 0) {
      s_decay[lds][warp] = expf(fmaxf(a * softplusf_n(r.decay_logit + dtb), decay_min));
#pragma unroll
      for (int h = 0; h < HOUSEHOLDER; ++h) {
        s_beta[lds][warp][h] = sigmoidf_n(r.beta_logits[h]);
      }
    }
  };

  const int n_windows = (tokens + kW - 1) / kW;
  load_window(0, r0);
  if (n_windows > 1) load_window(1, r1);
  if (n_windows > 2) load_window(2, r2);
  commit_window(r0, 0);
  __syncthreads();

  const auto run_window = [&](int w, GdpRowsplitWindow<HOUSEHOLDER>& cur,
                              const GdpRowsplitWindow<HOUSEHOLDER>& next) {
    if (w >= n_windows) return;
    const int lds = w & 1;
    if (w + kAhead < n_windows) load_window(w + kAhead, cur);
    const int t_end = min(kW, tokens - w * kW);
    for (int tl = 0; tl < t_end; ++tl) {
      const float decay = s_decay[lds][tl];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        s[i].x *= decay;
        s[i].y *= decay;
        s[i].z *= decay;
        s[i].w *= decay;
      }
#pragma unroll
      for (int h = 0; h < HOUSEHOLDER; ++h) {
        float4 kc[kVec];
        float mem = 0.0f;
        const float4* k4 = s_qk[lds][tl][1 + h];
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          kc[i] = k4[i * kLanesPerRow + segment];
          mem += gdp_rs_dot4(s[i], kc[i]);
        }
        mem = gdp_rs_group_sum<LANES>(mem);
        const float value = s_v[lds][tl][h][row_local];
        const float delta = (value - mem) * s_beta[lds][tl][h];
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[i].x = fmaf(delta, kc[i].x, s[i].x);
          s[i].y = fmaf(delta, kc[i].y, s[i].y);
          s[i].z = fmaf(delta, kc[i].z, s[i].z);
          s[i].w = fmaf(delta, kc[i].w, s[i].w);
        }
      }
      const float4* q4 = s_qk[lds][tl][0];
      float core = 0.0f;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        core += gdp_rs_dot4(s[i], q4[i * kLanesPerRow + segment]);
      }
      core = gdp_rs_group_sum<LANES>(core);
      const int t = w * kW + tl;
      if (segment == 0 && row_valid) {
        out[static_cast<int64_t>(t) * out_dim + head * v_dim + row] =
            f32_to_bf16(core);
      }
      if (state_snapshots != nullptr && t < snapshot_tokens && row_valid) {
        float* snap_col = state_snapshots +
            static_cast<int64_t>(t) * total_state + state_head_base +
            static_cast<int64_t>(row) * qk_dim + segment * kKeysPerLane;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          *reinterpret_cast<float4*>(snap_col + i * 4) = s[i];
        }
      }
    }
    if (w + 1 < n_windows) commit_window(next, lds ^ 1);
    __syncthreads();
  };

  for (int w = 0; w < n_windows; w += kAhead) {
    run_window(w, r0, r1);
    run_window(w + 1, r1, r2);
    run_window(w + 2, r2, r0);
  }

  if (row_valid) {
    float* state_col =
        state + state_head_base + static_cast<int64_t>(row) * qk_dim +
        segment * kKeysPerLane;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      *reinterpret_cast<float4*>(state_col + i * 4) = s[i];
    }
  }
}

__global__ void nemochonk_mqa_kv_append_bf16_kernel(const uint16_t* k, const uint16_t* v, uint16_t* k_cache,
                                                    uint16_t* v_cache, int start_pos, int tokens, int width) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  const uint16_t* ksrc = k + static_cast<int64_t>(t) * width;
  const uint16_t* vsrc = v + static_cast<int64_t>(t) * width;
  uint16_t* kdst = k_cache + static_cast<int64_t>(pos) * width;
  uint16_t* vdst = v_cache + static_cast<int64_t>(pos) * width;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    kdst[d] = ksrc[d];
    vdst[d] = vsrc[d];
  }
}

__global__ void nemochonk_indexer_k_append_bf16_kernel(const uint16_t* k, uint16_t* cache, int start_pos,
                                                       int tokens, int width) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  const uint16_t* src = k + static_cast<int64_t>(t) * width;
  uint16_t* dst = cache + static_cast<int64_t>(pos) * width;
  for (int d = threadIdx.x; d < width; d += blockDim.x) dst[d] = src[d];
}

__global__ void nemochonk_indexer_score_bf16_kernel(const uint16_t* q, const uint16_t* k_cache,
                                                    const uint16_t* weights, float* out, int tokens,
                                                    int start_pos, int n_heads, int head_dim, int capacity,
                                                    float weights_scale) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float q_s[1024];
  __shared__ float w_s[16];
  const int p = start_pos + t;
  for (int i = tid; i < n_heads * head_dim; i += blockDim.x) {
    q_s[i] = bf16_to_f32(q[static_cast<int64_t>(t) * n_heads * head_dim + i]);
  }
  for (int h = tid; h < n_heads; h += blockDim.x) {
    w_s[h] = bf16_to_f32(weights[static_cast<int64_t>(t) * n_heads + h]) * weights_scale;
  }
  __syncthreads();
  float* orow = out + static_cast<int64_t>(t) * capacity;
  for (int s = tid; s <= p; s += blockDim.x) {
    const uint16_t* krow = k_cache + static_cast<int64_t>(s) * head_dim;
    float dots[16];
    for (int h = 0; h < n_heads; ++h) dots[h] = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      const float kv = bf16_to_f32(krow[d]);
      for (int h = 0; h < n_heads; ++h) dots[h] = fmaf(q_s[h * head_dim + d], kv, dots[h]);
    }
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
      if (dots[h] > 0.f) score += w_s[h] * dots[h];
    }
    orow[s] = score;
  }
}

__device__ inline uint32_t float_order_key(float value) {
  const uint32_t u = __float_as_uint(value);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Stable top-k selection over one indexer score row. Writes selected indices
// in ascending order with -1 padding, matching stable argsort(-score)[:topk].
__global__ void nemochonk_indexer_topk_f32_kernel(const float* scores, int32_t* indices, int rows,
                                                  int start_pos, int capacity, int topk) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t shared_prefix;
  __shared__ int shared_remaining;
  const int pos = start_pos + row;
  int32_t* orow = indices + static_cast<int64_t>(row) * topk;
  const float* srow = scores + static_cast<int64_t>(row) * capacity;
  if (pos + 1 <= topk) {
    for (int i = tid; i < topk; i += blockDim.x) orow[i] = i <= pos ? i : -1;
    return;
  }
  if (tid == 0) {
    shared_prefix = 0u;
    shared_remaining = topk;
  }
  __syncthreads();
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int b = tid; b < 256; b += blockDim.x) hist[b] = 0u;
    __syncthreads();
    const uint32_t prefix = shared_prefix;
    for (int s = tid; s <= pos; s += blockDim.x) {
      const uint32_t key = float_order_key(srow[s]);
      if (pass == 0 || (key >> (shift + 8)) == prefix) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      const int remaining = shared_remaining;
      int higher = 0;
      int bin = 0;
      for (int b = 255; b >= 0; --b) {
        const int count = static_cast<int>(hist[b]);
        if (higher + count >= remaining) {
          bin = b;
          break;
        }
        higher += count;
      }
      shared_prefix = (prefix << 8) | static_cast<uint32_t>(bin);
      shared_remaining = remaining - higher;
    }
    __syncthreads();
  }
  const uint32_t threshold = shared_prefix;
  int need_equal = shared_remaining;
  if (tid == 0) {
    int outpos = 0;
    for (int s = 0; s <= pos && outpos < topk; ++s) {
      const uint32_t key = float_order_key(srow[s]);
      if (key > threshold) {
        orow[outpos++] = s;
      } else if (key == threshold && need_equal > 0) {
        orow[outpos++] = s;
        --need_equal;
      }
    }
    for (; outpos < topk; ++outpos) orow[outpos] = -1;
  }
}

__global__ void nemochonk_prefix_indices_i32_kernel(int32_t* indices, int tokens, int start_pos,
                                                    int topk) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  int32_t* row = indices + static_cast<int64_t>(t) * topk;
  for (int i = threadIdx.x; i < topk; i += blockDim.x) row[i] = i <= pos ? i : -1;
}

// Greedy argmax over FP32 logits rows, lowest token id on ties.
__global__ void nemochonk_argmax_f32_kernel(const float* logits, int32_t* out,
                                            int rows, int vocab_size) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & (NEMO_WAVE - 1);
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const float* src = logits + static_cast<int64_t>(row) * vocab_size;
  float best = -INFINITY;
  int best_idx = 0;
  auto consume_argmax = [&](int64_t i, float value) {
    const int index = static_cast<int>(i);
    if (value > best || (value == best && index < best_idx)) {
      best = value;
      best_idx = index;
    }
  };
  scan_strided4(src, tid, vocab_size, blockDim.x, consume_argmax);
  for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffffffffffULL, best, offset);
    const int other_idx = __shfl_xor_sync(0xffffffffffffffffULL, best_idx, offset);
    if (other > best || (other == best && other_idx < best_idx)) {
      best = other;
      best_idx = other_idx;
    }
  }
  __shared__ float shared_value[32];
  __shared__ int32_t shared_index[32];
  if (lane == 0) {
    shared_value[warp] = best;
    shared_index[warp] = best_idx;
  }
  __syncthreads();
  if (warp == 0) {
    best = lane < warps ? shared_value[lane] : -INFINITY;
    best_idx = lane < warps ? shared_index[lane] : 0;
    for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffffffffffULL, best, offset);
      const int other_idx = __shfl_xor_sync(0xffffffffffffffffULL, best_idx, offset);
      if (other > best || (other == best && other_idx < best_idx)) {
        best = other;
        best_idx = other_idx;
      }
    }
    if (lane == 0) out[row] = best_idx;
  }
}

__global__ void nemochonk_argmax_partial_f32_kernel(
    const float* logits, float* partial_values, int32_t* partial_indices,
    int rows, int vocab_size, int splits) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & (NEMO_WAVE - 1);
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const int chunk = (vocab_size + splits - 1) / splits;
  const int begin = split * chunk;
  const int end = begin + chunk < vocab_size ? begin + chunk : vocab_size;
  const float* src = logits + static_cast<int64_t>(row) * vocab_size;
  float best = -INFINITY;
  int best_idx = 0;
  auto consume_argmax = [&](int64_t i, float value) {
    const int index = static_cast<int>(i);
    if (value > best || (value == best && index < best_idx)) {
      best = value;
      best_idx = index;
    }
  };
  scan_strided4(src, begin + tid, end, blockDim.x, consume_argmax);
  for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffffffffffULL, best, offset);
    const int other_idx = __shfl_xor_sync(0xffffffffffffffffULL, best_idx, offset);
    if (other > best || (other == best && other_idx < best_idx)) {
      best = other;
      best_idx = other_idx;
    }
  }
  __shared__ float shared_value[32];
  __shared__ int32_t shared_index[32];
  if (lane == 0) {
    shared_value[warp] = best;
    shared_index[warp] = best_idx;
  }
  __syncthreads();
  if (warp == 0) {
    best = lane < warps ? shared_value[lane] : -INFINITY;
    best_idx = lane < warps ? shared_index[lane] : 0;
    for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffffffffffULL, best, offset);
      const int other_idx = __shfl_xor_sync(0xffffffffffffffffULL, best_idx, offset);
      if (other > best || (other == best && other_idx < best_idx)) {
        best = other;
        best_idx = other_idx;
      }
    }
    if (lane == 0) {
      const int slot = row * splits + split;
      partial_values[slot] = best;
      partial_indices[slot] = best_idx;
    }
  }
}

__global__ void nemochonk_argmax_reduce_f32_kernel(
    const float* partial_values, const int32_t* partial_indices, int32_t* out,
    int rows, int splits) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  float best = -INFINITY;
  int best_idx = 0;
  for (int s = lane; s < splits; s += 32) {
    const float value = partial_values[row * splits + s];
    const int idx = partial_indices[row * splits + s];
    if (value > best || (value == best && idx < best_idx)) {
      best = value;
      best_idx = idx;
    }
  }
  for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffffffffffULL, best, offset);
    const int other_idx = __shfl_xor_sync(0xffffffffffffffffULL, best_idx, offset);
    if (other > best || (other == best && other_idx < best_idx)) {
      best = other;
      best_idx = other_idx;
    }
  }
  if (lane == 0) out[row] = best_idx;
}

// Flash MQA prefill attention: eight query heads per block share each staged
// K/V tile in shared memory; every warp keeps its head's online-softmax state
// and output accumulator in registers.
__global__ void nemochonk_mqa_flash_attention_bf16_kernel(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* indices, uint16_t* out, int tokens, int start_pos, int num_heads,
    int head_dim, int topk, float scale, int sparse) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head = blockIdx.y * 8 + warp;
  const bool active_head = head < num_heads;
  const int cols = head_dim >> 3;
  __shared__ uint4 k_tile[32][32];
  __shared__ uint4 v_tile[32][32];
  __shared__ int32_t idx_tile[32];
  float q_reg[8] = {};
  if (active_head && lane < cols) {
    const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + head) * head_dim;
    const uint4 qv = *reinterpret_cast<const uint4*>(qrow + (lane << 3));
    q_reg[0] = bf16_to_f32(static_cast<uint16_t>(qv.x));
    q_reg[1] = bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
    q_reg[2] = bf16_to_f32(static_cast<uint16_t>(qv.y));
    q_reg[3] = bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
    q_reg[4] = bf16_to_f32(static_cast<uint16_t>(qv.z));
    q_reg[5] = bf16_to_f32(static_cast<uint16_t>(qv.z >> 16));
    q_reg[6] = bf16_to_f32(static_cast<uint16_t>(qv.w));
    q_reg[7] = bf16_to_f32(static_cast<uint16_t>(qv.w >> 16));
  }
  float acc[8] = {};
  float m = -INFINITY;
  float l = 0.0f;
  const int total = sparse ? topk : (start_pos + t + 1);
  const int32_t* irow = sparse ? indices + static_cast<int64_t>(t) * topk : nullptr;
  for (int base = 0; base < total; base += 32) {
    const int tile = total - base < 32 ? total - base : 32;
    if (sparse) {
      for (int i = tid; i < 32; i += blockDim.x) {
        idx_tile[i] = i < tile ? irow[base + i] : -1;
      }
      __syncthreads();
    }
    for (int i = tid; i < tile * 32; i += blockDim.x) {
      const int key = i >> 5;
      const int col = i & 31;
      if (col < cols) {
        const int idx = sparse ? idx_tile[key] : (base + key);
        if (idx >= 0) {
          const int64_t row_off = static_cast<int64_t>(idx) * head_dim + (col << 3);
          k_tile[key][col] = *reinterpret_cast<const uint4*>(k_cache + row_off);
          v_tile[key][col] = *reinterpret_cast<const uint4*>(v_cache + row_off);
        }
      }
    }
    __syncthreads();
    if (active_head) {
      for (int key = 0; key < tile; ++key) {
        if (sparse && idx_tile[key] < 0) continue;
        float part = 0.0f;
        if (lane < cols) {
          const uint4 kv = k_tile[key][lane];
          part = fmaf(q_reg[0], bf16_to_f32(static_cast<uint16_t>(kv.x)), part);
          part = fmaf(q_reg[1], bf16_to_f32(static_cast<uint16_t>(kv.x >> 16)), part);
          part = fmaf(q_reg[2], bf16_to_f32(static_cast<uint16_t>(kv.y)), part);
          part = fmaf(q_reg[3], bf16_to_f32(static_cast<uint16_t>(kv.y >> 16)), part);
          part = fmaf(q_reg[4], bf16_to_f32(static_cast<uint16_t>(kv.z)), part);
          part = fmaf(q_reg[5], bf16_to_f32(static_cast<uint16_t>(kv.z >> 16)), part);
          part = fmaf(q_reg[6], bf16_to_f32(static_cast<uint16_t>(kv.w)), part);
          part = fmaf(q_reg[7], bf16_to_f32(static_cast<uint16_t>(kv.w >> 16)), part);
        }
        const float logit = warp_sum(part) * scale;
        float alpha = 1.0f;
        float p = 0.0f;
        if (lane == 0) {
          const float new_m = logit > m ? logit : m;
          alpha = expf(m - new_m);
          p = expf(logit - new_m);
          l = l * alpha + p;
          m = new_m;
        }
        alpha = __shfl_sync(0xffffffffffffffffULL, alpha, 0);
        p = __shfl_sync(0xffffffffffffffffULL, p, 0);
        if (lane < cols) {
          const uint4 vv = v_tile[key][lane];
          acc[0] = acc[0] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x));
          acc[1] = acc[1] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
          acc[2] = acc[2] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y));
          acc[3] = acc[3] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
          acc[4] = acc[4] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z));
          acc[5] = acc[5] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z >> 16));
          acc[6] = acc[6] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w));
          acc[7] = acc[7] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w >> 16));
        }
      }
    }
    __syncthreads();
  }
  float inv_l = 0.0f;
  if (lane == 0) inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  inv_l = __shfl_sync(0xffffffffffffffffULL, inv_l, 0);
  if (active_head && lane < cols) {
    uint16_t* orow =
        out + (static_cast<int64_t>(t) * num_heads + head) * head_dim + (lane << 3);
    uint4 ov;
    ov.x = static_cast<uint32_t>(f32_to_bf16(acc[0] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[1] * inv_l)) << 16);
    ov.y = static_cast<uint32_t>(f32_to_bf16(acc[2] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[3] * inv_l)) << 16);
    ov.z = static_cast<uint32_t>(f32_to_bf16(acc[4] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[5] * inv_l)) << 16);
    ov.w = static_cast<uint32_t>(f32_to_bf16(acc[6] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[7] * inv_l)) << 16);
    *reinterpret_cast<uint4*>(orow) = ov;
  }
}

__global__ void nemochonk_mqa_dense_attention_bf16_kernel(const uint16_t* q, const uint16_t* k_cache,
                                                          const uint16_t* v_cache, uint16_t* out, int tokens,
                                                          int start_pos, int num_heads, int head_dim,
                                                          float scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float q_s[NEMO_HEAD_MAX];
  __shared__ float probs[NEMO_MAX_KEYS];
  __shared__ float partial[33];
  const int p = start_pos + t;
  const int seq = p + 1;
  const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) q_s[d] = bf16_to_f32(qrow[d]);
  __syncthreads();
  float local_max = -INFINITY;
  for (int s = tid; s < seq; s += blockDim.x) {
    const uint16_t* krow = k_cache + static_cast<int64_t>(s) * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += q_s[d] * bf16_to_f32(krow[d]);
    const float logit = dot * scale;
    probs[s] = logit;
    if (logit > local_max) local_max = logit;
  }
  const float max_value = block_max(local_max, partial);
  float local_sum = 0.0f;
  for (int s = tid; s < seq; s += blockDim.x) {
    const float e = expf(probs[s] - max_value);
    probs[s] = e;
    local_sum += e;
  }
  const float sum_value = block_sum(local_sum, partial);
  const float inv = 1.0f / sum_value;
  for (int s = tid; s < seq; s += blockDim.x) probs[s] *= inv;
  __syncthreads();
  uint16_t* orow = out + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < seq; ++s) {
      acc += probs[s] * bf16_to_f32(v_cache[static_cast<int64_t>(s) * head_dim + d]);
    }
    orow[d] = f32_to_bf16(acc);
  }
}

__global__ void nemochonk_mqa_sparse_attention_bf16_kernel(const uint16_t* q, const uint16_t* k_cache,
                                                           const uint16_t* v_cache, const int32_t* indices,
                                                           uint16_t* out, int tokens, int num_heads, int head_dim,
                                                           int topk, float scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float q_s[NEMO_HEAD_MAX];
  __shared__ float probs[NEMO_MAX_KEYS];
  __shared__ int32_t idx_s[NEMO_MAX_KEYS];
  __shared__ float partial[33];
  const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) q_s[d] = bf16_to_f32(qrow[d]);
  for (int i = tid; i < topk; i += blockDim.x) idx_s[i] = indices[static_cast<int64_t>(t) * topk + i];
  __syncthreads();
  float local_max = -INFINITY;
  for (int i = tid; i < topk; i += blockDim.x) {
    const int idx = idx_s[i];
    if (idx < 0) {
      probs[i] = -INFINITY;
      continue;
    }
    const uint16_t* krow = k_cache + static_cast<int64_t>(idx) * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += q_s[d] * bf16_to_f32(krow[d]);
    const float logit = dot * scale;
    probs[i] = logit;
    if (logit > local_max) local_max = logit;
  }
  const float max_value = block_max(local_max, partial);
  float local_sum = 0.0f;
  for (int i = tid; i < topk; i += blockDim.x) {
    const int idx = idx_s[i];
    if (idx < 0) {
      probs[i] = 0.0f;
      continue;
    }
    const float e = expf(probs[i] - max_value);
    probs[i] = e;
    local_sum += e;
  }
  const float sum_value = block_sum(local_sum, partial);
  const float inv = 1.0f / sum_value;
  for (int i = tid; i < topk; i += blockDim.x) {
    if (idx_s[i] >= 0) probs[i] *= inv;
  }
  __syncthreads();
  uint16_t* orow = out + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int i = 0; i < topk; ++i) {
      const int idx = idx_s[i];
      if (idx < 0) continue;
      acc += probs[i] * bf16_to_f32(v_cache[static_cast<int64_t>(idx) * head_dim + d]);
    }
    orow[d] = f32_to_bf16(acc);
  }
}

// ---------------------------------------------------------------------------
// FP8 indexer and KV cache paths
// ---------------------------------------------------------------------------

__global__ void nemochonk_mqa_kv_append_fp8_kernel(
    const uint16_t* k, const uint16_t* v, uint8_t* k_cache, uint8_t* v_cache,
    float* k_scales, float* v_scales, int start_pos, int tokens, int width,
    int blocks, float scale_floor) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  __shared__ float partial[33];
  for (int which = 0; which < 2; ++which) {
    const uint16_t* src = (which ? v : k) + static_cast<int64_t>(t) * width;
    uint8_t* dst = (which ? v_cache : k_cache) + static_cast<int64_t>(pos) * width;
    float* scales = (which ? v_scales : k_scales) + static_cast<int64_t>(pos) * blocks;
    for (int b = 0; b < blocks; ++b) {
      const int start = b * 128;
      const int end = start + 128 < width ? start + 128 : width;
      float local = 0.0f;
      for (int d = start + threadIdx.x; d < end; d += blockDim.x) {
        const float value = fabsf(bf16_to_f32(src[d]));
        if (value > local) local = value;
      }
      const float amax = block_max(local, partial);
      const float scale = ue8m0_scale(amax, scale_floor);
      const float quant_scale = ue8m0_quant_scale(scale);
      for (int d = start + threadIdx.x; d < end; d += blockDim.x) {
        dst[d] = f32_to_e4m3(bf16_to_f32(src[d]) * quant_scale);
      }
      if (threadIdx.x == 0) scales[b] = scale;
    }
  }
}

__global__ void nemochonk_indexer_k_append_fp8_kernel(
    const uint16_t* k, uint8_t* cache, float* scales, int start_pos,
    int tokens, int width, float amax_floor) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  const uint16_t* src = k + static_cast<int64_t>(t) * width;
  uint8_t* dst = cache + static_cast<int64_t>(pos) * width;
  __shared__ float partial[33];
  float local = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float value = fabsf(bf16_to_f32(src[d]));
    if (value > local) local = value;
  }
  const float amax = block_max(local, partial);
  const float scale = ue8m0_scale(amax, amax_floor);
  const float quant_scale = ue8m0_quant_scale(scale);
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    dst[d] = f32_to_e4m3(bf16_to_f32(src[d]) * quant_scale);
  }
  if (threadIdx.x == 0) scales[pos] = scale;
}

__global__ void nemochonk_indexer_k_norm_append_fp8_kernel(
    const uint16_t* raw, const float* weight, const float* bias,
    uint8_t* cache, float* scales, int start_pos, int tokens, int width,
    float eps, float amax_floor) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  const uint16_t* xrow = raw + static_cast<int64_t>(t) * width;
  __shared__ float partial[33];
  __shared__ float vals[NEMO_HEAD_MAX];
  float sum = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    sum += bf16_to_f32(xrow[d]);
  }
  const float mean = block_sum(sum, partial) / static_cast<float>(width);
  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float diff = bf16_to_f32(xrow[d]) - mean;
    var_sum += diff * diff;
  }
  const float variance = block_sum(var_sum, partial) / static_cast<float>(width);
  const float inv = rsqrtf(variance + eps);
  float local = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float normalized = bf16_round(
        (bf16_to_f32(xrow[d]) - mean) * inv * weight[d] + bias[d]);
    vals[d] = normalized;
    const float value = fabsf(normalized);
    if (value > local) local = value;
  }
  const float amax = block_max(local, partial);
  const float scale = ue8m0_scale(amax, amax_floor);
  const float quant_scale = ue8m0_quant_scale(scale);
  uint8_t* dst = cache + static_cast<int64_t>(pos) * width;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    dst[d] = f32_to_e4m3(vals[d] * quant_scale);
  }
  if (threadIdx.x == 0) scales[pos] = scale;
}

__global__ void nemochonk_indexer_score_fp8_kernel(
    const uint16_t* q, const uint8_t* k_cache, const float* k_scales,
    const uint16_t* weights, float* out, int tokens, int start_pos,
    int n_heads, int head_dim, int capacity, float weights_scale,
    float amax_floor) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float q_s[1024];
  __shared__ float w_s[16];
  const int p = start_pos + t;
  for (int i = tid; i < n_heads * head_dim; i += blockDim.x) {
    q_s[i] = bf16_to_f32(q[static_cast<int64_t>(t) * n_heads * head_dim + i]);
  }
  __syncthreads();
  const int warps = blockDim.x >> 5;
  for (int h = warp; h < n_heads; h += warps) {
    float local = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
      const float value = fabsf(q_s[h * head_dim + d]);
      if (value > local) local = value;
    }
    const float amax = warp_max(local);
    const float scale = ue8m0_scale(amax, amax_floor);
    const float quant_scale = ue8m0_quant_scale(scale);
    for (int d = lane; d < head_dim; d += 32) {
      const uint8_t code = f32_to_e4m3(q_s[h * head_dim + d] * quant_scale);
      q_s[h * head_dim + d] = e4m3_to_f32(code);
    }
    if (lane == 0) {
      w_s[h] = bf16_to_f32(weights[static_cast<int64_t>(t) * n_heads + h]) *
               scale * weights_scale;
    }
  }
  __syncthreads();
  float* orow = out + static_cast<int64_t>(t) * capacity;
  for (int s = tid; s <= p; s += blockDim.x) {
    const uint8_t* krow = k_cache + static_cast<int64_t>(s) * head_dim;
    const float kscale = k_scales[s];
    float dots[16];
    for (int h = 0; h < n_heads; ++h) dots[h] = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      const float kv = e4m3_to_f32(krow[d]);
      for (int h = 0; h < n_heads; ++h) {
        dots[h] = fmaf(q_s[h * head_dim + d], kv, dots[h]);
      }
    }
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
      if (dots[h] > 0.0f) score += w_s[h] * (dots[h] * kscale);
    }
    orow[s] = score;
  }
}

__global__ void nemochonk_mqa_flash_attention_fp8_kernel(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int start_pos, int num_heads, int head_dim,
    int topk, float scale, int sparse) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head = blockIdx.y * 8 + warp;
  const bool active_head = head < num_heads;
  const int cols = head_dim >> 3;
  const int blocks = (head_dim + 127) / 128;
  // Dequantize each staged FP8 K/V tile once and share it across all eight
  // query heads in the block.  Power-of-two scales make the BF16 values exact.
  __shared__ uint16_t k_tile[32][NEMO_HEAD_MAX];
  __shared__ uint16_t v_tile[32][NEMO_HEAD_MAX];
  __shared__ int32_t idx_tile[32];
  float q_reg[8] = {};
  if (active_head && lane < cols) {
    const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + head) * head_dim;
    const uint4 qv = *reinterpret_cast<const uint4*>(qrow + (lane << 3));
    q_reg[0] = bf16_to_f32(static_cast<uint16_t>(qv.x));
    q_reg[1] = bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
    q_reg[2] = bf16_to_f32(static_cast<uint16_t>(qv.y));
    q_reg[3] = bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
    q_reg[4] = bf16_to_f32(static_cast<uint16_t>(qv.z));
    q_reg[5] = bf16_to_f32(static_cast<uint16_t>(qv.z >> 16));
    q_reg[6] = bf16_to_f32(static_cast<uint16_t>(qv.w));
    q_reg[7] = bf16_to_f32(static_cast<uint16_t>(qv.w >> 16));
  }
  float acc[8] = {};
  float m = -INFINITY;
  float l = 0.0f;
  const int total = sparse ? topk : (start_pos + t + 1);
  const int32_t* irow = sparse ? indices + static_cast<int64_t>(t) * topk : nullptr;
  for (int base = 0; base < total; base += 32) {
    const int tile = total - base < 32 ? total - base : 32;
    if (sparse) {
      for (int i = tid; i < 32; i += blockDim.x) {
        idx_tile[i] = i < tile ? irow[base + i] : -1;
      }
      __syncthreads();
    }
    for (int i = tid; i < tile * cols; i += blockDim.x) {
      const int key = i / cols;
      const int col = i - key * cols;
      const int idx = sparse ? idx_tile[key] : (base + key);
      if (idx >= 0) {
        const int64_t row_off = static_cast<int64_t>(idx) * head_dim + (col << 3);
        const int blk = col >> 4;
        const float ks = k_scales[static_cast<int64_t>(idx) * blocks + blk];
        const float vs = v_scales[static_cast<int64_t>(idx) * blocks + blk];
        e4m3x8_scaled_to_bf16(k_cache + row_off, ks, k_tile[key] + (col << 3));
        e4m3x8_scaled_to_bf16(v_cache + row_off, vs, v_tile[key] + (col << 3));
      }
    }
    __syncthreads();
    if (active_head) {
      for (int key = 0; key < tile; ++key) {
        if (sparse && idx_tile[key] < 0) continue;
        float part = 0.0f;
        if (lane < cols) {
          const uint4 kv =
              *reinterpret_cast<const uint4*>(k_tile[key] + (lane << 3));
          part = fmaf(q_reg[0], bf16_to_f32(static_cast<uint16_t>(kv.x)), part);
          part = fmaf(q_reg[1], bf16_to_f32(static_cast<uint16_t>(kv.x >> 16)), part);
          part = fmaf(q_reg[2], bf16_to_f32(static_cast<uint16_t>(kv.y)), part);
          part = fmaf(q_reg[3], bf16_to_f32(static_cast<uint16_t>(kv.y >> 16)), part);
          part = fmaf(q_reg[4], bf16_to_f32(static_cast<uint16_t>(kv.z)), part);
          part = fmaf(q_reg[5], bf16_to_f32(static_cast<uint16_t>(kv.z >> 16)), part);
          part = fmaf(q_reg[6], bf16_to_f32(static_cast<uint16_t>(kv.w)), part);
          part = fmaf(q_reg[7], bf16_to_f32(static_cast<uint16_t>(kv.w >> 16)), part);
        }
        const float logit = warp_sum(part) * scale;
        float alpha = 1.0f;
        float p = 0.0f;
        if (lane == 0) {
          const float new_m = logit > m ? logit : m;
          alpha = expf(m - new_m);
          p = expf(logit - new_m);
          l = l * alpha + p;
          m = new_m;
        }
        alpha = __shfl_sync(0xffffffffffffffffULL, alpha, 0);
        p = __shfl_sync(0xffffffffffffffffULL, p, 0);
        if (lane < cols) {
          const uint4 vv =
              *reinterpret_cast<const uint4*>(v_tile[key] + (lane << 3));
          acc[0] = acc[0] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x));
          acc[1] = acc[1] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
          acc[2] = acc[2] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y));
          acc[3] = acc[3] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
          acc[4] = acc[4] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z));
          acc[5] = acc[5] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z >> 16));
          acc[6] = acc[6] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w));
          acc[7] = acc[7] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w >> 16));
        }
      }
    }
    __syncthreads();
  }
  float inv_l = 0.0f;
  if (lane == 0) inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  inv_l = __shfl_sync(0xffffffffffffffffULL, inv_l, 0);
  if (active_head && lane < cols) {
    uint16_t* orow =
        out + (static_cast<int64_t>(t) * num_heads + head) * head_dim + (lane << 3);
    uint4 ov;
    ov.x = static_cast<uint32_t>(f32_to_bf16(acc[0] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[1] * inv_l)) << 16);
    ov.y = static_cast<uint32_t>(f32_to_bf16(acc[2] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[3] * inv_l)) << 16);
    ov.z = static_cast<uint32_t>(f32_to_bf16(acc[4] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[5] * inv_l)) << 16);
    ov.w = static_cast<uint32_t>(f32_to_bf16(acc[6] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[7] * inv_l)) << 16);
    *reinterpret_cast<uint4*>(orow) = ov;
  }
}

__global__ void nemochonk_mqa_dense_attention_fp8_kernel(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, uint16_t* out, int tokens,
    int start_pos, int num_heads, int head_dim, float scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float q_s[NEMO_HEAD_MAX];
  __shared__ float probs[NEMO_MAX_KEYS];
  __shared__ float partial[33];
  const int p = start_pos + t;
  const int seq = p + 1;
  const int blocks = (head_dim + 127) / 128;
  const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) q_s[d] = bf16_to_f32(qrow[d]);
  __syncthreads();
  float local_max = -INFINITY;
  for (int s = tid; s < seq; s += blockDim.x) {
    const uint8_t* krow = k_cache + static_cast<int64_t>(s) * head_dim;
    const float* ksc = k_scales + static_cast<int64_t>(s) * blocks;
    float dot = 0.0f;
    for (int b = 0; b < blocks; ++b) {
      const int start = b * 128;
      const int end = start + 128 < head_dim ? start + 128 : head_dim;
      float part = 0.0f;
      for (int d = start; d < end; ++d) part += q_s[d] * e4m3_to_f32(krow[d]);
      dot += part * ksc[b];
    }
    const float logit = dot * scale;
    probs[s] = logit;
    if (logit > local_max) local_max = logit;
  }
  const float max_value = block_max(local_max, partial);
  float local_sum = 0.0f;
  for (int s = tid; s < seq; s += blockDim.x) {
    const float e = expf(probs[s] - max_value);
    probs[s] = e;
    local_sum += e;
  }
  const float sum_value = block_sum(local_sum, partial);
  const float inv = 1.0f / sum_value;
  for (int s = tid; s < seq; s += blockDim.x) probs[s] *= inv;
  __syncthreads();
  uint16_t* orow = out + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    const int blk = d >> 7;
    float acc = 0.0f;
    for (int s = 0; s < seq; ++s) {
      const float vs = v_scales[static_cast<int64_t>(s) * blocks + blk];
      acc += probs[s] * vs * e4m3_to_f32(v_cache[static_cast<int64_t>(s) * head_dim + d]);
    }
    orow[d] = f32_to_bf16(acc);
  }
}

__global__ void nemochonk_mqa_sparse_attention_fp8_kernel(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int num_heads, int head_dim, int topk,
    float scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float q_s[NEMO_HEAD_MAX];
  __shared__ float probs[NEMO_MAX_KEYS];
  __shared__ int32_t idx_s[NEMO_MAX_KEYS];
  __shared__ float partial[33];
  const int blocks = (head_dim + 127) / 128;
  const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) q_s[d] = bf16_to_f32(qrow[d]);
  for (int i = tid; i < topk; i += blockDim.x) {
    idx_s[i] = indices[static_cast<int64_t>(t) * topk + i];
  }
  __syncthreads();
  float local_max = -INFINITY;
  for (int i = tid; i < topk; i += blockDim.x) {
    const int idx = idx_s[i];
    if (idx < 0) {
      probs[i] = -INFINITY;
      continue;
    }
    const uint8_t* krow = k_cache + static_cast<int64_t>(idx) * head_dim;
    const float* ksc = k_scales + static_cast<int64_t>(idx) * blocks;
    float dot = 0.0f;
    for (int b = 0; b < blocks; ++b) {
      const int start = b * 128;
      const int end = start + 128 < head_dim ? start + 128 : head_dim;
      float part = 0.0f;
      for (int d = start; d < end; ++d) part += q_s[d] * e4m3_to_f32(krow[d]);
      dot += part * ksc[b];
    }
    const float logit = dot * scale;
    probs[i] = logit;
    if (logit > local_max) local_max = logit;
  }
  const float max_value = block_max(local_max, partial);
  float local_sum = 0.0f;
  for (int i = tid; i < topk; i += blockDim.x) {
    if (idx_s[i] < 0) {
      probs[i] = 0.0f;
      continue;
    }
    const float e = expf(probs[i] - max_value);
    probs[i] = e;
    local_sum += e;
  }
  const float sum_value = block_sum(local_sum, partial);
  const float inv = 1.0f / sum_value;
  for (int i = tid; i < topk; i += blockDim.x) {
    if (idx_s[i] >= 0) probs[i] *= inv;
  }
  __syncthreads();
  uint16_t* orow = out + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    const int blk = d >> 7;
    float acc = 0.0f;
    for (int i = 0; i < topk; ++i) {
      const int idx = idx_s[i];
      if (idx < 0) continue;
      const float vs = v_scales[static_cast<int64_t>(idx) * blocks + blk];
      acc += probs[i] * vs *
             e4m3_to_f32(v_cache[static_cast<int64_t>(idx) * head_dim + d]);
    }
    orow[d] = f32_to_bf16(acc);
  }
}


// ---------------------------------------------------------------------------
// Paged sparse MQA + indexer (KVLiveSpans block-table addressing)
// ---------------------------------------------------------------------------

__global__ void nemochonk_set_live_i64_kernel(int64_t* live_counts, int64_t value) {
  if (blockIdx.x == 0 && threadIdx.x == 0) live_counts[0] = value;
}

__global__ void nemochonk_mqa_kv_append_bf16_paged_kernel(
    const uint16_t* k, const uint16_t* v, uint16_t* k_cache, uint16_t* v_cache,
    const int32_t* block_table, const int64_t* live_counts, int start_pos,
    int tokens, int width, int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  if (pos >= nemochonk_live_count(live_counts)) return;
  const int64_t row = nemochonk_paged_row(block_table, pos, block_shift, max_blocks);
  if (row < 0) return;
  const uint16_t* ksrc = k + static_cast<int64_t>(t) * width;
  const uint16_t* vsrc = v + static_cast<int64_t>(t) * width;
  uint16_t* kdst = k_cache + row * width;
  uint16_t* vdst = v_cache + row * width;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    kdst[d] = ksrc[d];
    vdst[d] = vsrc[d];
  }
}

__global__ void nemochonk_indexer_k_append_bf16_paged_kernel(
    const uint16_t* k, uint16_t* cache, const int32_t* block_table,
    const int64_t* live_counts, int start_pos, int tokens, int width,
    int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  if (pos >= nemochonk_live_count(live_counts)) return;
  const int64_t row = nemochonk_paged_row(block_table, pos, block_shift, max_blocks);
  if (row < 0) return;
  const uint16_t* src = k + static_cast<int64_t>(t) * width;
  uint16_t* dst = cache + row * width;
  for (int d = threadIdx.x; d < width; d += blockDim.x) dst[d] = src[d];
}

__global__ void nemochonk_indexer_score_bf16_paged_kernel(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* weights, float* out,
    int tokens, int start_pos, int n_heads, int head_dim, int capacity,
    float weights_scale, const int32_t* block_table, const int64_t* live_counts,
    int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float q_s[1024];
  __shared__ float w_s[16];
  const int p = start_pos + t;
  const int live = nemochonk_live_count(live_counts);
  for (int i = tid; i < n_heads * head_dim; i += blockDim.x) {
    q_s[i] = bf16_to_f32(q[static_cast<int64_t>(t) * n_heads * head_dim + i]);
  }
  for (int h = tid; h < n_heads; h += blockDim.x) {
    w_s[h] = bf16_to_f32(weights[static_cast<int64_t>(t) * n_heads + h]) * weights_scale;
  }
  __syncthreads();
  float* orow = out + static_cast<int64_t>(t) * capacity;
  if (p >= live) return;
  for (int s = tid; s <= p; s += blockDim.x) {
    const int64_t row = nemochonk_paged_row(block_table, s, block_shift, max_blocks);
    if (row < 0) continue;
    const uint16_t* krow = k_cache + row * head_dim;
    float dots[16];
    for (int h = 0; h < n_heads; ++h) dots[h] = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      const float kv = bf16_to_f32(krow[d]);
      for (int h = 0; h < n_heads; ++h) dots[h] = fmaf(q_s[h * head_dim + d], kv, dots[h]);
    }
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
      if (dots[h] > 0.f) score += w_s[h] * dots[h];
    }
    orow[s] = score;
  }
}

__global__ void nemochonk_mqa_flash_attention_bf16_paged_kernel(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* indices, uint16_t* out, int tokens, int start_pos, int num_heads,
    int head_dim, int topk, float scale, int sparse, const int32_t* block_table,
    const int64_t* live_counts, int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head = blockIdx.y * 8 + warp;
  const bool active_head = head < num_heads;
  const int cols = head_dim >> 3;
  __shared__ uint4 k_tile[32][32];
  __shared__ uint4 v_tile[32][32];
  __shared__ int32_t idx_tile[32];
  float q_reg[8] = {};
  if (active_head && lane < cols) {
    const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + head) * head_dim;
    const uint4 qv = *reinterpret_cast<const uint4*>(qrow + (lane << 3));
    q_reg[0] = bf16_to_f32(static_cast<uint16_t>(qv.x));
    q_reg[1] = bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
    q_reg[2] = bf16_to_f32(static_cast<uint16_t>(qv.y));
    q_reg[3] = bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
    q_reg[4] = bf16_to_f32(static_cast<uint16_t>(qv.z));
    q_reg[5] = bf16_to_f32(static_cast<uint16_t>(qv.z >> 16));
    q_reg[6] = bf16_to_f32(static_cast<uint16_t>(qv.w));
    q_reg[7] = bf16_to_f32(static_cast<uint16_t>(qv.w >> 16));
  }
  float acc[8] = {};
  float m = -INFINITY;
  float l = 0.0f;
  const int live = nemochonk_live_count(live_counts);
  const int total = sparse ? topk : (live - tokens + t + 1);
  const int32_t* irow = sparse ? indices + static_cast<int64_t>(t) * topk : nullptr;
  for (int base = 0; base < total; base += 32) {
    const int tile = total - base < 32 ? total - base : 32;
    if (sparse) {
      for (int i = tid; i < 32; i += blockDim.x) {
        idx_tile[i] = i < tile ? irow[base + i] : -1;
      }
      __syncthreads();
    }
    for (int i = tid; i < tile * 32; i += blockDim.x) {
      const int key = i >> 5;
      const int col = i & 31;
      if (col < cols) {
        const int idx = sparse ? idx_tile[key] : (base + key);
        if (idx >= 0) {
          const int64_t row = nemochonk_paged_row(block_table, idx, block_shift, max_blocks);
          if (row >= 0) {
            const int64_t row_off = row * head_dim + (col << 3);
            k_tile[key][col] = *reinterpret_cast<const uint4*>(k_cache + row_off);
            v_tile[key][col] = *reinterpret_cast<const uint4*>(v_cache + row_off);
          }
        }
      }
    }
    __syncthreads();
    if (active_head) {
      for (int key = 0; key < tile; ++key) {
        if (sparse && idx_tile[key] < 0) continue;
        float part = 0.0f;
        if (lane < cols) {
          const uint4 kv = k_tile[key][lane];
          part = fmaf(q_reg[0], bf16_to_f32(static_cast<uint16_t>(kv.x)), part);
          part = fmaf(q_reg[1], bf16_to_f32(static_cast<uint16_t>(kv.x >> 16)), part);
          part = fmaf(q_reg[2], bf16_to_f32(static_cast<uint16_t>(kv.y)), part);
          part = fmaf(q_reg[3], bf16_to_f32(static_cast<uint16_t>(kv.y >> 16)), part);
          part = fmaf(q_reg[4], bf16_to_f32(static_cast<uint16_t>(kv.z)), part);
          part = fmaf(q_reg[5], bf16_to_f32(static_cast<uint16_t>(kv.z >> 16)), part);
          part = fmaf(q_reg[6], bf16_to_f32(static_cast<uint16_t>(kv.w)), part);
          part = fmaf(q_reg[7], bf16_to_f32(static_cast<uint16_t>(kv.w >> 16)), part);
        }
        const float logit = warp_sum(part) * scale;
        float alpha = 1.0f;
        float p = 0.0f;
        if (lane == 0) {
          const float new_m = logit > m ? logit : m;
          alpha = expf(m - new_m);
          p = expf(logit - new_m);
          l = l * alpha + p;
          m = new_m;
        }
        alpha = __shfl_sync(0xffffffffffffffffULL, alpha, 0);
        p = __shfl_sync(0xffffffffffffffffULL, p, 0);
        if (lane < cols) {
          const uint4 vv = v_tile[key][lane];
          acc[0] = acc[0] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x));
          acc[1] = acc[1] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
          acc[2] = acc[2] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y));
          acc[3] = acc[3] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
          acc[4] = acc[4] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z));
          acc[5] = acc[5] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z >> 16));
          acc[6] = acc[6] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w));
          acc[7] = acc[7] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w >> 16));
        }
      }
    }
    __syncthreads();
  }
  float inv_l = 0.0f;
  if (lane == 0) inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  inv_l = __shfl_sync(0xffffffffffffffffULL, inv_l, 0);
  if (active_head && lane < cols) {
    uint16_t* orow =
        out + (static_cast<int64_t>(t) * num_heads + head) * head_dim + (lane << 3);
    uint4 ov;
    ov.x = static_cast<uint32_t>(f32_to_bf16(acc[0] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[1] * inv_l)) << 16);
    ov.y = static_cast<uint32_t>(f32_to_bf16(acc[2] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[3] * inv_l)) << 16);
    ov.z = static_cast<uint32_t>(f32_to_bf16(acc[4] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[5] * inv_l)) << 16);
    ov.w = static_cast<uint32_t>(f32_to_bf16(acc[6] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[7] * inv_l)) << 16);
    *reinterpret_cast<uint4*>(orow) = ov;
  }
}

__global__ void nemochonk_mqa_dense_attention_bf16_paged_kernel(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache, uint16_t* out,
    int tokens, int start_pos, int num_heads, int head_dim, float scale,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float q_s[NEMO_HEAD_MAX];
  __shared__ float probs[NEMO_MAX_KEYS];
  __shared__ float partial[33];
  const int live = nemochonk_live_count(live_counts);
  const int seq = live - tokens + t + 1;
  const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) q_s[d] = bf16_to_f32(qrow[d]);
  __syncthreads();
  float local_max = -INFINITY;
  for (int s = tid; s < seq; s += blockDim.x) {
    const int64_t row = nemochonk_paged_row(block_table, s, block_shift, max_blocks);
    if (row < 0) {
      probs[s] = -INFINITY;
      continue;
    }
    const uint16_t* krow = k_cache + row * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += q_s[d] * bf16_to_f32(krow[d]);
    const float logit = dot * scale;
    probs[s] = logit;
    if (logit > local_max) local_max = logit;
  }
  const float max_value = block_max(local_max, partial);
  float local_sum = 0.0f;
  for (int s = tid; s < seq; s += blockDim.x) {
    const float e = expf(probs[s] - max_value);
    probs[s] = e;
    local_sum += e;
  }
  const float sum_value = block_sum(local_sum, partial);
  const float inv = 1.0f / sum_value;
  for (int s = tid; s < seq; s += blockDim.x) probs[s] *= inv;
  __syncthreads();
  uint16_t* orow = out + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < seq; ++s) {
      const int64_t row = nemochonk_paged_row(block_table, s, block_shift, max_blocks);
      if (row < 0) continue;
      acc += probs[s] * bf16_to_f32(v_cache[row * head_dim + d]);
    }
    orow[d] = f32_to_bf16(acc);
  }
}

__global__ void nemochonk_mqa_sparse_attention_bf16_paged_kernel(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* indices, uint16_t* out, int tokens, int num_heads, int head_dim,
    int topk, float scale, const int32_t* block_table, const int64_t* live_counts,
    int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float q_s[NEMO_HEAD_MAX];
  __shared__ float probs[NEMO_MAX_KEYS];
  __shared__ int32_t idx_s[NEMO_MAX_KEYS];
  __shared__ float partial[33];
  (void)nemochonk_live_count(live_counts);
  const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) q_s[d] = bf16_to_f32(qrow[d]);
  for (int i = tid; i < topk; i += blockDim.x) idx_s[i] = indices[static_cast<int64_t>(t) * topk + i];
  __syncthreads();
  float local_max = -INFINITY;
  for (int i = tid; i < topk; i += blockDim.x) {
    const int idx = idx_s[i];
    if (idx < 0) {
      probs[i] = -INFINITY;
      continue;
    }
    const int64_t row = nemochonk_paged_row(block_table, idx, block_shift, max_blocks);
    if (row < 0) {
      probs[i] = -INFINITY;
      continue;
    }
    const uint16_t* krow = k_cache + row * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += q_s[d] * bf16_to_f32(krow[d]);
    const float logit = dot * scale;
    probs[i] = logit;
    if (logit > local_max) local_max = logit;
  }
  const float max_value = block_max(local_max, partial);
  float local_sum = 0.0f;
  for (int i = tid; i < topk; i += blockDim.x) {
    const int idx = idx_s[i];
    if (idx < 0) {
      probs[i] = 0.0f;
      continue;
    }
    const float e = expf(probs[i] - max_value);
    probs[i] = e;
    local_sum += e;
  }
  const float sum_value = block_sum(local_sum, partial);
  const float inv = 1.0f / sum_value;
  for (int i = tid; i < topk; i += blockDim.x) {
    if (idx_s[i] >= 0) probs[i] *= inv;
  }
  __syncthreads();
  uint16_t* orow = out + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int i = 0; i < topk; ++i) {
      const int idx = idx_s[i];
      if (idx < 0) continue;
      const int64_t row = nemochonk_paged_row(block_table, idx, block_shift, max_blocks);
      if (row < 0) continue;
      acc += probs[i] * bf16_to_f32(v_cache[row * head_dim + d]);
    }
    orow[d] = f32_to_bf16(acc);
  }
}

__global__ void nemochonk_mqa_kv_append_fp8_paged_kernel(
    const uint16_t* k, const uint16_t* v, uint8_t* k_cache, uint8_t* v_cache,
    float* k_scales, float* v_scales, const int32_t* block_table,
    const int64_t* live_counts, int start_pos, int tokens, int width,
    int blocks, float scale_floor, int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  if (pos >= nemochonk_live_count(live_counts)) return;
  const int64_t row = nemochonk_paged_row(block_table, pos, block_shift, max_blocks);
  if (row < 0) return;
  __shared__ float partial[33];
  for (int which = 0; which < 2; ++which) {
    const uint16_t* src = (which ? v : k) + static_cast<int64_t>(t) * width;
    uint8_t* dst = (which ? v_cache : k_cache) + row * width;
    float* scales = (which ? v_scales : k_scales) + row * blocks;
    for (int b = 0; b < blocks; ++b) {
      const int start = b * 128;
      const int end = start + 128 < width ? start + 128 : width;
      float local = 0.0f;
      for (int d = start + threadIdx.x; d < end; d += blockDim.x) {
        const float value = fabsf(bf16_to_f32(src[d]));
        if (value > local) local = value;
      }
      const float amax = block_max(local, partial);
      const float scale = ue8m0_scale(amax, scale_floor);
      const float quant_scale = ue8m0_quant_scale(scale);
      for (int d = start + threadIdx.x; d < end; d += blockDim.x) {
        dst[d] = f32_to_e4m3(bf16_to_f32(src[d]) * quant_scale);
      }
      if (threadIdx.x == 0) scales[b] = scale;
    }
  }
}

__global__ void nemochonk_indexer_k_append_fp8_paged_kernel(
    const uint16_t* k, uint8_t* cache, float* scales, const int32_t* block_table,
    const int64_t* live_counts, int start_pos, int tokens, int width,
    float amax_floor, int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  if (pos >= nemochonk_live_count(live_counts)) return;
  const int64_t row = nemochonk_paged_row(block_table, pos, block_shift, max_blocks);
  if (row < 0) return;
  const uint16_t* src = k + static_cast<int64_t>(t) * width;
  uint8_t* dst = cache + row * width;
  __shared__ float partial[33];
  float local = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float value = fabsf(bf16_to_f32(src[d]));
    if (value > local) local = value;
  }
  const float amax = block_max(local, partial);
  const float scale = ue8m0_scale(amax, amax_floor);
  const float quant_scale = ue8m0_quant_scale(scale);
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    dst[d] = f32_to_e4m3(bf16_to_f32(src[d]) * quant_scale);
  }
  if (threadIdx.x == 0) scales[row] = scale;
}

__global__ void nemochonk_indexer_k_norm_append_fp8_paged_kernel(
    const uint16_t* raw, const float* weight, const float* bias, uint8_t* cache,
    float* scales, const int32_t* block_table, const int64_t* live_counts,
    int start_pos, int tokens, int width, float eps, float amax_floor,
    int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int pos = start_pos + t;
  if (pos >= nemochonk_live_count(live_counts)) return;
  const int64_t row = nemochonk_paged_row(block_table, pos, block_shift, max_blocks);
  if (row < 0) return;
  const uint16_t* xrow = raw + static_cast<int64_t>(t) * width;
  __shared__ float partial[33];
  __shared__ float vals[NEMO_HEAD_MAX];
  float sum = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    sum += bf16_to_f32(xrow[d]);
  }
  const float mean = block_sum(sum, partial) / static_cast<float>(width);
  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float diff = bf16_to_f32(xrow[d]) - mean;
    var_sum += diff * diff;
  }
  const float variance = block_sum(var_sum, partial) / static_cast<float>(width);
  const float inv = rsqrtf(variance + eps);
  float local = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float normalized = bf16_round(
        (bf16_to_f32(xrow[d]) - mean) * inv * weight[d] + bias[d]);
    vals[d] = normalized;
    const float value = fabsf(normalized);
    if (value > local) local = value;
  }
  const float amax = block_max(local, partial);
  const float scale = ue8m0_scale(amax, amax_floor);
  const float quant_scale = ue8m0_quant_scale(scale);
  uint8_t* dst = cache + row * width;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    dst[d] = f32_to_e4m3(vals[d] * quant_scale);
  }
  if (threadIdx.x == 0) scales[row] = scale;
}

// Four E4M3 codes as floats. The shifted magnitude is a float (or denormal) 2^120 times too small, so this is exact.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t codes, float* out) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t code = codes >> (8 * i);
    out[i] = __uint_as_float(((code & 0x80u) << 24) | ((code & 0x7Fu) << 20)) * 0x1p120f;
  }
}

// Keys scored by one workgroup.
#define NEMO_SCORE_KEYS 1024

__global__ void nemochonk_indexer_score_fp8_paged_kernel(
    const uint16_t* q, const uint8_t* k_cache, const float* k_scales,
    const uint16_t* weights, float* out, int tokens, int start_pos, int n_heads,
    int head_dim, int capacity, float weights_scale, float amax_floor,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float q_s[1024];
  __shared__ float w_s[16];
  const int p = start_pos + t;
  const int live = nemochonk_live_count(live_counts);
  for (int i = tid; i < n_heads * head_dim; i += blockDim.x) {
    q_s[i] = bf16_to_f32(q[static_cast<int64_t>(t) * n_heads * head_dim + i]);
  }
  __syncthreads();
  const int warps = blockDim.x >> 5;
  for (int h = warp; h < n_heads; h += warps) {
    float local = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
      const float value = fabsf(q_s[h * head_dim + d]);
      if (value > local) local = value;
    }
    const float amax = warp_max(local);
    const float scale = ue8m0_scale(amax, amax_floor);
    const float quant_scale = ue8m0_quant_scale(scale);
    for (int d = lane; d < head_dim; d += 32) {
      const uint8_t code = f32_to_e4m3(q_s[h * head_dim + d] * quant_scale);
      q_s[h * head_dim + d] = e4m3_to_f32(code);
    }
    if (lane == 0) {
      w_s[h] = bf16_to_f32(weights[static_cast<int64_t>(t) * n_heads + h]) *
               scale * weights_scale;
    }
  }
  __syncthreads();
  float* orow = out + static_cast<int64_t>(t) * capacity;
  if (p >= live) return;
  const int first = blockIdx.y * NEMO_SCORE_KEYS;
  const int end = first + NEMO_SCORE_KEYS < p + 1 ? first + NEMO_SCORE_KEYS : p + 1;
  for (int s = first + tid; s < end; s += blockDim.x) {
    const int64_t row = nemochonk_paged_row(block_table, s, block_shift, max_blocks);
    if (row < 0) continue;
    const uint8_t* krow = k_cache + row * head_dim;
    const float kscale = k_scales[row];
    float dots[16];
    for (int h = 0; h < n_heads; ++h) dots[h] = 0.0f;
    int d = 0;
    for (; d + 4 <= head_dim; d += 4) {
      uint32_t codes;
      float kv[4];
      __builtin_memcpy(&codes, krow + d, 4);
      e4m3x4_to_f32(codes, kv);
      for (int h = 0; h < n_heads; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) dots[h] = fmaf(q_s[h * head_dim + d + i], kv[i], dots[h]);
      }
    }
    for (; d < head_dim; ++d) {
      const float kv = e4m3_to_f32(krow[d]);
      for (int h = 0; h < n_heads; ++h) dots[h] = fmaf(q_s[h * head_dim + d], kv, dots[h]);
    }
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
      if (dots[h] > 0.0f) score += w_s[h] * (dots[h] * kscale);
    }
    orow[s] = score;
  }
}

__global__ void nemochonk_mqa_flash_attention_fp8_paged_kernel(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int start_pos, int num_heads, int head_dim,
    int topk, float scale, int sparse, const int32_t* block_table,
    const int64_t* live_counts, int block_shift, int max_blocks) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head = blockIdx.y * 8 + warp;
  const bool active_head = head < num_heads;
  const int cols = head_dim >> 3;
  const int blocks = (head_dim + 127) / 128;
  __shared__ uint16_t k_tile[32][NEMO_HEAD_MAX];
  __shared__ uint16_t v_tile[32][NEMO_HEAD_MAX];
  __shared__ int32_t idx_tile[32];
  float q_reg[8] = {};
  if (active_head && lane < cols) {
    const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + head) * head_dim;
    const uint4 qv = *reinterpret_cast<const uint4*>(qrow + (lane << 3));
    q_reg[0] = bf16_to_f32(static_cast<uint16_t>(qv.x));
    q_reg[1] = bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
    q_reg[2] = bf16_to_f32(static_cast<uint16_t>(qv.y));
    q_reg[3] = bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
    q_reg[4] = bf16_to_f32(static_cast<uint16_t>(qv.z));
    q_reg[5] = bf16_to_f32(static_cast<uint16_t>(qv.z >> 16));
    q_reg[6] = bf16_to_f32(static_cast<uint16_t>(qv.w));
    q_reg[7] = bf16_to_f32(static_cast<uint16_t>(qv.w >> 16));
  }
  float acc[8] = {};
  float m = -INFINITY;
  float l = 0.0f;
  const int live = nemochonk_live_count(live_counts);
  const int total = sparse ? topk : (live - tokens + t + 1);
  const int32_t* irow = sparse ? indices + static_cast<int64_t>(t) * topk : nullptr;
  for (int base = 0; base < total; base += 32) {
    const int tile = total - base < 32 ? total - base : 32;
    if (sparse) {
      for (int i = tid; i < 32; i += blockDim.x) {
        idx_tile[i] = i < tile ? irow[base + i] : -1;
      }
      __syncthreads();
    }
    for (int i = tid; i < tile * cols; i += blockDim.x) {
      const int key = i / cols;
      const int col = i - key * cols;
      const int idx = sparse ? idx_tile[key] : (base + key);
      if (idx >= 0) {
        const int64_t row = nemochonk_paged_row(block_table, idx, block_shift, max_blocks);
        if (row >= 0) {
          const int64_t row_off = row * head_dim + (col << 3);
          const int blk = col >> 4;
          const float ks = k_scales[row * blocks + blk];
          const float vs = v_scales[row * blocks + blk];
          e4m3x8_scaled_to_bf16(k_cache + row_off, ks, k_tile[key] + (col << 3));
          e4m3x8_scaled_to_bf16(v_cache + row_off, vs, v_tile[key] + (col << 3));
        }
      }
    }
    __syncthreads();
    if (active_head) {
      for (int key = 0; key < tile; ++key) {
        if (sparse && idx_tile[key] < 0) continue;
        float part = 0.0f;
        if (lane < cols) {
          const uint4 kv =
              *reinterpret_cast<const uint4*>(k_tile[key] + (lane << 3));
          part = fmaf(q_reg[0], bf16_to_f32(static_cast<uint16_t>(kv.x)), part);
          part = fmaf(q_reg[1], bf16_to_f32(static_cast<uint16_t>(kv.x >> 16)), part);
          part = fmaf(q_reg[2], bf16_to_f32(static_cast<uint16_t>(kv.y)), part);
          part = fmaf(q_reg[3], bf16_to_f32(static_cast<uint16_t>(kv.y >> 16)), part);
          part = fmaf(q_reg[4], bf16_to_f32(static_cast<uint16_t>(kv.z)), part);
          part = fmaf(q_reg[5], bf16_to_f32(static_cast<uint16_t>(kv.z >> 16)), part);
          part = fmaf(q_reg[6], bf16_to_f32(static_cast<uint16_t>(kv.w)), part);
          part = fmaf(q_reg[7], bf16_to_f32(static_cast<uint16_t>(kv.w >> 16)), part);
        }
        const float logit = warp_sum(part) * scale;
        float alpha = 1.0f;
        float p = 0.0f;
        if (lane == 0) {
          const float new_m = logit > m ? logit : m;
          alpha = expf(m - new_m);
          p = expf(logit - new_m);
          l = l * alpha + p;
          m = new_m;
        }
        alpha = __shfl_sync(0xffffffffffffffffULL, alpha, 0);
        p = __shfl_sync(0xffffffffffffffffULL, p, 0);
        if (lane < cols) {
          const uint4 vv =
              *reinterpret_cast<const uint4*>(v_tile[key] + (lane << 3));
          acc[0] = acc[0] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x));
          acc[1] = acc[1] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
          acc[2] = acc[2] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y));
          acc[3] = acc[3] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
          acc[4] = acc[4] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z));
          acc[5] = acc[5] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.z >> 16));
          acc[6] = acc[6] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w));
          acc[7] = acc[7] * alpha + p * bf16_to_f32(static_cast<uint16_t>(vv.w >> 16));
        }
      }
    }
    __syncthreads();
  }
  float inv_l = 0.0f;
  if (lane == 0) inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  inv_l = __shfl_sync(0xffffffffffffffffULL, inv_l, 0);
  if (active_head && lane < cols) {
    uint16_t* orow =
        out + (static_cast<int64_t>(t) * num_heads + head) * head_dim + (lane << 3);
    uint4 ov;
    ov.x = static_cast<uint32_t>(f32_to_bf16(acc[0] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[1] * inv_l)) << 16);
    ov.y = static_cast<uint32_t>(f32_to_bf16(acc[2] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[3] * inv_l)) << 16);
    ov.z = static_cast<uint32_t>(f32_to_bf16(acc[4] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[5] * inv_l)) << 16);
    ov.w = static_cast<uint32_t>(f32_to_bf16(acc[6] * inv_l)) |
           (static_cast<uint32_t>(f32_to_bf16(acc[7] * inv_l)) << 16);
    *reinterpret_cast<uint4*>(orow) = ov;
  }
}

// WMMA prefill attention for the FP8 paged MQA cache at the production
// geometry: 16 query heads sharing one KV head, head_dim 256, top-k 2048.
// One block owns one query token. Four waves split the 256 output dimensions
// into four 64-dimension groups; each wave computes its partial QK score tile
// with FP16 WMMA (operands are exact BF16 values decoded from the cache),
// publishes the partial through LDS, and accumulates its 64 output dimensions
// with a second WMMA after the online-softmax update. The strict flash kernel
// stays registered as the fallback for other geometries, exact verification,
// and short prompts.
// Pre-decode live FP8 K/V rows to FP16 once per attention call. The decoded
// layout is [logical position][512] with K in [0,256) and V in [256,512),
// applying the same BF16 rounding and FP16 clamp as the inline decode path.
__global__ void nemochonk_decode_kv_fp8_paged_kernel(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    uint16_t* __restrict__ decoded, const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ live_counts, int rows_limit, int block_shift,
    int max_blocks) {
  const int row = static_cast<int>(blockIdx.x) * 2 + (threadIdx.x >> 6);
  if (row >= rows_limit || row >= nemochonk_live_count(live_counts)) return;
  const int chunk = threadIdx.x & 63;
  uint16_t* dst = decoded + static_cast<int64_t>(row) * 512 + chunk * 8;
  const int64_t phys = nemochonk_paged_row(block_table, row, block_shift, max_blocks);
  if (phys < 0) {
    *reinterpret_cast<nemo_attn_half8_t*>(dst) = nemo_attn_zero_half8();
    return;
  }
  if (chunk < 32) {
    const int blk = chunk >> 4;
    const float scale = k_scales[phys * 2 + blk];
    nemo_attn_e4m3x8_scaled_to_half(
        k_cache + phys * 256 + chunk * 8, scale,
        reinterpret_cast<nemo_attn_half_t*>(dst));
  } else {
    const int vchunk = chunk - 32;
    const int blk = vchunk >> 4;
    const float scale = v_scales[phys * 2 + blk];
    nemo_attn_e4m3x8_scaled_to_half(
        v_cache + phys * 256 + vchunk * 8, scale,
        reinterpret_cast<nemo_attn_half_t*>(dst));
  }
}


__device__ __forceinline__ nemo_attn_half16_t nemo_attn_load_rows_half16(
    const nemo_attn_half_t* p, int ld) {
  const uint4* r = reinterpret_cast<const uint4*>(
      p + (static_cast<int>(threadIdx.x) & 15) * ld);
  const uint4 lo = r[0];
  const uint4 hi = r[1];
  const uint32_t raw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  nemo_attn_half16_t out;
  __builtin_memcpy(&out, raw, sizeof(out));
  return out;
}


// Sparse MQA prefill attention, Bc=128 keys per iteration with eight waves.
// Adapted from faf's dsa_mqa_prefill_wmma_kv8_v2_kernel
// (kernels/attention_mqa.hip at 2.1.0/28882c0): Q@K^T loads K directly into
// WMMA fragments with half-wave shuffle packing and register prefetch; P@V
// uses 256B-contiguous V loads and a compact transposed LDS tile. FP16
// operands match the decoded FP8 cache, so decoded and inline paths remain
// bit-identical.
template <bool Decoded>
__global__ void __launch_bounds__(256)
nemochonk_mqa_wmma_sparse_bc128_kernel(
    const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ indices,
    uint16_t* __restrict__ out,
    int tokens,
    int topk,
    float scale,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ live_counts,
    int block_shift,
    int max_blocks,
    const uint16_t* __restrict__ decoded) {
  constexpr int kHeads = 16;
  constexpr int kHeadDim = 256;
  constexpr int kHeadStride = kHeadDim + 8;
  constexpr int kBc = 128;
  constexpr int kBcStride = kBc + 8;
  constexpr int kSubJ = 32;
  const int t = static_cast<int>(blockIdx.x);
  if (t >= tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r_lane = lane & 15;
  const int h_half = lane >> 4;
  const int d_off_q = h_half * 8;
  const int j_local = wid * 16 + r_lane;
  const int k4 = lane & 3;
  const int j4 = (lane >> 2) & 3;
  const int half = lane >> 4;

  __shared__ __align__(16) nemo_attn_half_t s_Q[kHeads][kHeadStride];
  __shared__ __align__(16) nemo_attn_half_t s_P[kHeads][kBcStride];
  __shared__ __align__(16) nemo_attn_half_t s_Vt[128][kSubJ + 8];
  __shared__ int32_t s_key_idx[kBc];
  __shared__ float s_m_wave[8][kHeads];
  __shared__ float s_l_wave[8][kHeads];
  __shared__ float s_m[kHeads];
  __shared__ float s_l[kHeads];
  __shared__ float s_rescale[kHeads];

  // blockIdx.y selects 16 of the token's heads.
  const int64_t head_row = static_cast<int64_t>(t) * gridDim.y * kHeads + blockIdx.y * kHeads;
  const uint16_t* qrow = q + head_row * kHeadDim;
  for (int chunk = tid; chunk < kHeads * (kHeadDim / 8); chunk += 256) {
    const int head = chunk / (kHeadDim / 8);
    const int dim = (chunk - head * (kHeadDim / 8)) * 8;
    *reinterpret_cast<nemo_attn_half8_t*>(&s_Q[head][dim]) =
        nemo_attn_bf16x8_to_half8(qrow + head * kHeadDim + dim);
  }
  if (tid < kHeads) {
    s_m[tid] = -INFINITY;
    s_l[tid] = 0.0f;
    s_rescale[tid] = 1.0f;
  }
  nemo_attn_f32x8_t O_acc[2];
#pragma unroll
  for (int dt = 0; dt < 2; ++dt) O_acc[dt] = nemo_attn_zero_f32x8();
  const int live = nemochonk_live_count(live_counts);
  const int32_t* irow = indices + static_cast<int64_t>(t) * topk;
  __syncthreads();

  for (int j0 = 0; j0 < topk; j0 += kBc) {
    if (tid < kBc) {
      const int idx = j0 + tid;
      int row = -1;
      if (idx < topk) {
        const int raw = irow[idx];
        if (raw >= 0 && raw < live) {
          if constexpr (Decoded) {
            row = raw;
          } else {
            row = static_cast<int>(nemochonk_paged_row(
                block_table, raw, block_shift, max_blocks));
          }
        }
      }
      s_key_idx[tid] = row;
    }
    __syncthreads();

    const int key_row = s_key_idx[j_local];
    const bool key_valid = key_row >= 0;
    auto load_k8 = [&](int dim) -> uint4 {
      uint4 out_raw = make_uint4(0u, 0u, 0u, 0u);
      if (!key_valid) return out_raw;
      const int d = dim + d_off_q;
      if constexpr (Decoded) {
        return *reinterpret_cast<const uint4*>(
            decoded + static_cast<int64_t>(key_row) * 512 + d);
      } else {
        const int blk = d >> 7;
        const float ks = k_scales[static_cast<int64_t>(key_row) * 2 + blk];
        nemo_attn_e4m3x8_scaled_to_half(
            k_cache + static_cast<int64_t>(key_row) * kHeadDim + d,
            ks, reinterpret_cast<nemo_attn_half_t*>(&out_raw));
        return out_raw;
      }
    };
    auto pack_k16 = [&](const uint4& mine) -> nemo_attn_half16_t {
      uint4 peer;
      peer.x = __shfl_xor(mine.x, 16, 32);
      peer.y = __shfl_xor(mine.y, 16, 32);
      peer.z = __shfl_xor(mine.z, 16, 32);
      peer.w = __shfl_xor(mine.w, 16, 32);
      const uint4 lo = h_half ? peer : mine;
      const uint4 hi = h_half ? mine : peer;
      const uint32_t raw[8] = {lo.x, lo.y, lo.z, lo.w,
                               hi.x, hi.y, hi.z, hi.w};
      nemo_attn_half16_t frag;
      __builtin_memcpy(&frag, raw, sizeof(frag));
      return frag;
    };

    nemo_attn_f32x8_t scores = nemo_attn_zero_f32x8();
    {
      uint4 k0 = load_k8(0);
      uint4 k1 = load_k8(16);
#pragma unroll
      for (int k = 0; k < kHeadDim; k += 16) {
        uint4 k_next = make_uint4(0u, 0u, 0u, 0u);
        if (k + 32 < kHeadDim) k_next = load_k8(k + 32);
        const nemo_attn_half16_t a =
            nemo_attn_load_rows_half16(&s_Q[0][k], kHeadStride);
        const nemo_attn_half16_t b = pack_k16(k0);
        scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, scores);
        k0 = k1;
        k1 = k_next;
      }
    }

#pragma unroll
    for (int v = 0; v < 8; ++v) {
      float sc = key_valid ? (scores[v] * scale) : -INFINITY;
      scores[v] = sc;
      float mx = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off, 32));
      }
      if (r_lane == 0) s_m_wave[wid][2 * v + h_half] = mx;
    }
    __syncthreads();

    if (tid < kHeads) {
      const float m_old = s_m[tid];
      float mx = m_old;
#pragma unroll
      for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_m_wave[w][tid]);
      s_rescale[tid] =
          (m_old > -1e30f && mx > -1e30f) ? expf(m_old - mx) : 0.0f;
      s_m[tid] = mx;
    }
    __syncthreads();

#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int row = 2 * v + h_half;
      const float m_new = s_m[row];
      const float p =
          (key_valid && m_new > -1e30f) ? expf(scores[v] - m_new) : 0.0f;
      s_P[row][j_local] = static_cast<nemo_attn_half_t>(p);
      float sm = p;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        sm += __shfl_xor(sm, off, 32);
      }
      if (r_lane == 0) s_l_wave[wid][row] = sm;
    }
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        O_acc[dt][v] *= s_rescale[2 * v + h_half];
      }
    }
    __syncthreads();

    if (tid < kHeads) {
      float ls = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) ls += s_l_wave[w][tid];
      s_l[tid] = s_l[tid] * s_rescale[tid] + ls;
    }

    for (int j_sub = 0; j_sub < kBc; j_sub += kSubJ) {
      const int j_key = j_sub + wid * 4 + k4;
      const int v_row = s_key_idx[j_key];
      const bool v_valid = v_row >= 0;
      const int j_dst = wid * 4;
      auto load_v = [&](int d_half, int d_iter) -> uint4 {
        uint4 out_raw = make_uint4(0u, 0u, 0u, 0u);
        if (!v_valid) return out_raw;
        const int d0 = d_half * 128 + d_iter * 64 + j4 * 16 + half * 8;
        if constexpr (Decoded) {
          return *reinterpret_cast<const uint4*>(
              decoded + static_cast<int64_t>(v_row) * 512 + 256 + d0);
        } else {
          const int blk = d0 >> 7;
          const float vs = v_scales[static_cast<int64_t>(v_row) * 2 + blk];
          nemo_attn_e4m3x8_scaled_to_half(
              v_cache + static_cast<int64_t>(v_row) * kHeadDim + d0,
              vs, reinterpret_cast<nemo_attn_half_t*>(&out_raw));
          return out_raw;
        }
      };
      auto store_vt = [&](int d_iter, const uint4& val) {
        const uint32_t p0 = (k4 & 1) ? val.x : val.y;
        const uint32_t p1 = (k4 & 1) ? val.z : val.w;
        const uint32_t r0 = __shfl_xor(p0, 1, 32);
        const uint32_t r1 = __shfl_xor(p1, 1, 32);
        const uint32_t q_lo0 = (k4 & 1) ? r0 : val.x;
        const uint32_t q_lo1 = (k4 & 1) ? val.y : r0;
        const uint32_t q_hi0 = (k4 & 1) ? r1 : val.z;
        const uint32_t q_hi1 = (k4 & 1) ? val.w : r1;
        const uint32_t s0 = __shfl_xor((k4 & 2) ? q_lo0 : q_hi0, 2, 32);
        const uint32_t s1 = __shfl_xor((k4 & 2) ? q_lo1 : q_hi1, 2, 32);
        const uint32_t k0w = (k4 & 2) ? s0 : q_lo0;
        const uint32_t k1w = (k4 & 2) ? s1 : q_lo1;
        const uint32_t k2w = (k4 & 2) ? q_hi0 : s0;
        const uint32_t k3w = (k4 & 2) ? q_hi1 : s1;
        const uint2 row_even = make_uint2(
            (k0w & 0xFFFFu) | (k1w << 16),
            (k2w & 0xFFFFu) | (k3w << 16));
        const uint2 row_odd = make_uint2(
            (k0w >> 16) | (k1w & 0xFFFF0000u),
            (k2w >> 16) | (k3w & 0xFFFF0000u));
        const int d_row = (d_iter * 64 + j4 * 16 + half * 8) + k4 * 2;
        *reinterpret_cast<uint2*>(&s_Vt[d_row + 0][j_dst]) = row_even;
        *reinterpret_cast<uint2*>(&s_Vt[d_row + 1][j_dst]) = row_odd;
      };
      uint4 v_cur0 = load_v(0, 0);
      uint4 v_cur1 = load_v(0, 1);
#pragma unroll
      for (int d_half = 0; d_half < 2; ++d_half) {
        uint4 v_nxt0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_nxt1 = make_uint4(0u, 0u, 0u, 0u);
        if (d_half == 0) {
          v_nxt0 = load_v(1, 0);
          v_nxt1 = load_v(1, 1);
        }
        store_vt(0, v_cur0);
        store_vt(1, v_cur1);
        __syncthreads();
        const int vt_row = wid * 16;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const nemo_attn_half16_t a =
              nemo_attn_load_rows_half16(&s_P[0][j_sub + c * 16], kBcStride);
          const nemo_attn_half16_t b =
              nemo_attn_load_rows_half16(&s_Vt[vt_row][c * 16], kSubJ + 8);
          O_acc[d_half] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              a, b, O_acc[d_half]);
        }
        __syncthreads();
        v_cur0 = v_nxt0;
        v_cur1 = v_nxt1;
      }
    }
  }

#pragma unroll
  for (int d_half = 0; d_half < 2; ++d_half) {
    const int col = (d_half * 8 + wid) * 16 + r_lane;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int row = 2 * v + h_half;
      const float denom = s_l[row];
      const float val = denom > 0.0f ? O_acc[d_half][v] / denom : 0.0f;
      out[(head_row + row) * kHeadDim + col] =
          f32_to_bf16(val);
    }
  }
}

template <bool Decoded>
__global__ void __launch_bounds__(128, 2)
nemochonk_mqa_wmma_attention_fp8_paged_kernel(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int start_pos, int num_heads, int head_dim,
    int topk, float scale, int sparse, const int32_t* block_table,
    const int64_t* live_counts, int block_shift, int max_blocks,
    const uint16_t* decoded) {
  constexpr int kHeads = 16;
  constexpr int kHeadDim = 256;
  constexpr int kDimGroups = 4;
  constexpr int kDimTilesPerWave = (kHeadDim / 16) / kDimGroups;
  constexpr int kKBatch = 16;
  constexpr int kPad = 8;
  constexpr int kStride = kHeadDim + kPad;
  constexpr int kChunksPerKey = kHeadDim / 8;
  constexpr int kChunksPerBlock = kHeads * kChunksPerKey;
  constexpr int kThreads = 128;
  __shared__ nemo_attn_half_t q_tile[kHeads][kStride];
  __shared__ nemo_attn_half_t k_tile[kKBatch][kStride];
  __shared__ nemo_attn_half_t v_tile[kKBatch][kStride];
  __shared__ float partial_scores[kDimGroups][32][12];
  __shared__ int64_t row_tile[2][kKBatch];

  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int dim_group = wave;
  const int32_t* irow = sparse ? indices + static_cast<int64_t>(t) * topk : nullptr;

  // blockIdx.y selects 16 of the token's heads.
  const int64_t head_row = static_cast<int64_t>(t) * num_heads + blockIdx.y * kHeads;
  const uint16_t* qrow = q + head_row * head_dim;
  for (int chunk = tid; chunk < kChunksPerBlock; chunk += kThreads) {
    const int head = chunk / kChunksPerKey;
    const int dim = (chunk - head * kChunksPerKey) * 8;
    *reinterpret_cast<nemo_attn_half8_t*>(&q_tile[head][dim]) =
        nemo_attn_bf16x8_to_half8(qrow + head * head_dim + dim);
  }

  const int live = nemochonk_live_count(live_counts);
  const int total = sparse ? topk : (live - tokens + t + 1);
  nemo_attn_f32x8_t acc[kDimTilesPerWave];
#pragma unroll
  for (int dt = 0; dt < kDimTilesPerWave; ++dt) acc[dt] = nemo_attn_zero_f32x8();
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  const auto load_row = [&](int pos) -> int64_t {
    int64_t row = -1;
    if (sparse) {
      if (pos < topk) {
        const int idx = irow[pos];
        if constexpr (Decoded) {
          if (idx >= 0 && idx < live) row = idx;
        } else {
          if (idx >= 0) {
            row = nemochonk_paged_row(block_table, idx, block_shift, max_blocks);
          }
        }
      }
    } else if (pos < total) {
      if constexpr (Decoded) {
        row = pos;
      } else {
        row = nemochonk_paged_row(block_table, pos, block_shift, max_blocks);
      }
    }
    return row;
  };
  if (tid < kKBatch) row_tile[0][tid] = load_row(tid);
  __syncthreads();
  nemo_attn_half16_t q_frag[kDimTilesPerWave];
#pragma unroll
  for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
    const int tile = dim_group * kDimTilesPerWave + dt;
    __builtin_memcpy(&q_frag[dt], &q_tile[lane_lo][tile * 16], sizeof(nemo_attn_half16_t));
  }
  int batch_idx = 0;
  for (int base = 0; base < total; base += kKBatch, ++batch_idx) {
    const int cur = batch_idx & 1;
    if (tid < kKBatch) row_tile[cur ^ 1][tid] = load_row(base + kKBatch + tid);

    for (int chunk = tid; chunk < kKBatch * kChunksPerKey; chunk += kThreads) {
      const int key = chunk / kChunksPerKey;
      const int dim = (chunk - key * kChunksPerKey) * 8;
      const int64_t row = row_tile[cur][key];
      nemo_attn_half_t* kd = &k_tile[key][dim];
      nemo_attn_half_t* vd = &v_tile[key][dim];
      if (row >= 0) {
        if constexpr (Decoded) {
          const uint16_t* src = decoded + row * 512 + dim;
          *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(src);
          *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(src + 256);
        } else {
          const int blk = dim >> 7;
          const int64_t row_off = row * kHeadDim + dim;
          const float ks = k_scales[row * 2 + blk];
          const float vs = v_scales[row * 2 + blk];
          nemo_attn_e4m3x8_scaled_to_half(k_cache + row_off, ks, kd);
          nemo_attn_e4m3x8_scaled_to_half(v_cache + row_off, vs, vd);
        }
      } else {
        *reinterpret_cast<nemo_attn_half8_t*>(kd) = nemo_attn_zero_half8();
        *reinterpret_cast<nemo_attn_half8_t*>(vd) = nemo_attn_zero_half8();
      }
    }
    __syncthreads();

    nemo_attn_f32x8_t scores = nemo_attn_zero_f32x8();
#pragma unroll
    for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
      const int tile = dim_group * kDimTilesPerWave + dt;
      nemo_attn_half16_t k_frag;
      __builtin_memcpy(&k_frag, &k_tile[lane_lo][tile * 16], sizeof(k_frag));
      scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k_frag, q_frag[dt], scores);
    }
    *reinterpret_cast<float4*>(&partial_scores[dim_group][lane][0]) =
        make_float4(scores[0], scores[1], scores[2], scores[3]);
    *reinterpret_cast<float4*>(&partial_scores[dim_group][lane][4]) =
        make_float4(scores[4], scores[5], scores[6], scores[7]);
    __syncthreads();

    float4 total0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 total1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int g = 0; g < kDimGroups; ++g) {
      const float4 o0 = *reinterpret_cast<const float4*>(&partial_scores[g][lane][0]);
      const float4 o1 = *reinterpret_cast<const float4*>(&partial_scores[g][lane][4]);
      total0.x += o0.x; total0.y += o0.y; total0.z += o0.z; total0.w += o0.w;
      total1.x += o1.x; total1.y += o1.y; total1.z += o1.z; total1.w += o1.w;
    }
    nemo_attn_f32x8_t total_scores = {
        total0.x, total0.y, total0.z, total0.w,
        total1.x, total1.y, total1.z, total1.w};

    float local_max = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + lane_hi;
      const bool visible = row_tile[cur][key] >= 0;
      const float s = visible ? total_scores[e] * scale : -INFINITY;
      total_scores[e] = s;
      local_max = fmaxf(local_max, s);
    }
    const float batch_max = fmaxf(
        local_max, __shfl_xor_sync(0xffffffffffffffffULL, local_max, 16));
    const bool has_data = isfinite(batch_max);
    const float next_max = has_data ? fmaxf(running_max, batch_max) : 0.0f;
    const float previous_scale = !has_data
        ? 1.0f
        : (isfinite(running_max) ? expf(running_max - next_max) : 0.0f);
    if (previous_scale != 1.0f) {
#pragma unroll
      for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[dt][e] *= previous_scale;
      }
    }

    float probs[8];
    float local_sum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float s = total_scores[e];
      const float p = (has_data && isfinite(s)) ? expf(s - next_max) : 0.0f;
      probs[e] = p;
      local_sum += p;
    }
    float partner[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      partner[e] = __shfl_xor_sync(0xffffffffffffffffULL, probs[e], 16);
    }
    const float batch_sum = local_sum +
        __shfl_xor_sync(0xffffffffffffffffULL, local_sum, 16);
    running_sum = previous_scale * running_sum + batch_sum;
    running_max = has_data ? next_max : running_max;

    nemo_attn_half16_t prob_frag;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int e = k >> 1;
      const float p = ((k & 1) == lane_hi) ? probs[e] : partner[e];
      prob_frag[k] = static_cast<nemo_attn_half_t>(p);
    }

#pragma unroll
    for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
      const int tile = dim_group * kDimTilesPerWave + dt;
      nemo_attn_half16_t v_frag;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        v_frag[k] = v_tile[k][tile * 16 + lane_lo];
      }
      acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          v_frag, prob_frag, acc[dt]);
    }
    __syncthreads();
  }

  __syncthreads();
  const float inv = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
  uint16_t* out_tile = reinterpret_cast<uint16_t*>(&q_tile[0][0]);
#pragma unroll
  for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
    const int tile = dim_group * kDimTilesPerWave + dt;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int head = lane_lo;
      const int dim = tile * 16 + 2 * e + lane_hi;
      out_tile[head * kStride + dim] = f32_to_bf16(acc[dt][e] * inv);
    }
  }
  __syncthreads();
  uint16_t* out_row = out + head_row * head_dim;
  for (int chunk = tid; chunk < kChunksPerBlock; chunk += kThreads) {
    const int head = chunk / kChunksPerKey;
    const int dim = (chunk - head * kChunksPerKey) * 8;
    *reinterpret_cast<uint4*>(out_row + head * head_dim + dim) =
        *reinterpret_cast<const uint4*>(&out_tile[head * kStride + dim]);
  }
}

// Dense causal MQA prefill with four query tokens per workgroup.
// Each token owns four waves that split D256 into 64-dim groups and exchange
// partial scores through LDS, matching the single-token owner's arithmetic
// exactly. K and V tiles share one LDS buffer and are loaded in separate
// passes so four query tokens fit in 64 KiB shared memory; the K/V load and
// FP8 decode are amortized over all active tokens in the block. Sparse
// attention keeps the single-token owner because each query token selects its
// own key list.
__global__ void nemochonk_mqa_wmma_dense4_attention_fp8_paged_kernel(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, uint16_t* out, int tokens,
    int start_pos, int num_heads, int head_dim, float scale,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks) {
  constexpr int kTokenTile = 4;
  constexpr int kHeads = 16;
  constexpr int kHeadDim = 256;
  constexpr int kDimGroups = 4;
  constexpr int kDimTilesPerWave = (kHeadDim / 16) / kDimGroups;
  constexpr int kKBatch = 16;
  constexpr int kPad = 8;
  constexpr int kStride = kHeadDim + kPad;
  constexpr int kChunksPerKey = kHeadDim / 8;
  constexpr int kChunksPerBlock = kHeads * kChunksPerKey;
  constexpr int kThreads = kTokenTile * kDimGroups * 32;
  __shared__ nemo_attn_half_t q_tile[kTokenTile][kHeads][kStride];
  __shared__ nemo_attn_half_t kv_tile[kKBatch][kStride];
  __shared__ float partial_scores[kTokenTile][kDimGroups][32][8];
  __shared__ int64_t row_tile[kKBatch];

  const int block_t = static_cast<int>(blockIdx.x) * kTokenTile;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int token_slot = wave >> 2;
  const int wave_local = wave & 3;
  const int tid_local = tid & 127;
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int dim_group = wave_local;
  const int t = block_t + token_slot;
  const int64_t head_row = static_cast<int64_t>(t) * num_heads + blockIdx.y * kHeads;
  const bool active_token = t < tokens;
  const int live = nemochonk_live_count(live_counts);
  const int token_total = active_token ? (live - tokens + t + 1) : 0;
  const int last_t = block_t + ((block_t + kTokenTile - 1 < tokens)
                                   ? (kTokenTile - 1)
                                   : (tokens - 1 - block_t));
  const int max_total = live - tokens + last_t + 1;

  for (int chunk = tid_local; chunk < kChunksPerBlock; chunk += 128) {
    const int head = chunk / kChunksPerKey;
    const int dim = (chunk - head * kChunksPerKey) * 8;
    if (active_token) {
      const uint16_t* qrow =
          q + (head_row + head) * head_dim + dim;
      *reinterpret_cast<nemo_attn_half8_t*>(&q_tile[token_slot][head][dim]) =
          nemo_attn_bf16x8_to_half8(qrow);
    } else {
      *reinterpret_cast<nemo_attn_half8_t*>(&q_tile[token_slot][head][dim]) =
          nemo_attn_zero_half8();
    }
  }

  nemo_attn_f32x8_t acc[kDimTilesPerWave];
#pragma unroll
  for (int dt = 0; dt < kDimTilesPerWave; ++dt) acc[dt] = nemo_attn_zero_f32x8();
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  for (int base = 0; base < max_total; base += kKBatch) {
    if (tid < kKBatch) {
      const int pos = base + tid;
      int64_t row = -1;
      if (pos < max_total) {
        row = nemochonk_paged_row(block_table, pos, block_shift, max_blocks);
      }
      row_tile[tid] = row;
    }
    __syncthreads();

    for (int chunk = tid; chunk < kKBatch * kChunksPerKey; chunk += kThreads) {
      const int key = chunk / kChunksPerKey;
      const int dim = (chunk - key * kChunksPerKey) * 8;
      const int64_t row = row_tile[key];
      nemo_attn_half_t* kd = &kv_tile[key][dim];
      if (row >= 0) {
        const int blk = dim >> 7;
        const int64_t row_off = row * kHeadDim + dim;
        const float ks = k_scales[row * 2 + blk];
        nemo_attn_e4m3x8_scaled_to_half(k_cache + row_off, ks, kd);
      } else {
        *reinterpret_cast<nemo_attn_half8_t*>(kd) = nemo_attn_zero_half8();
      }
    }
    __syncthreads();

    nemo_attn_f32x8_t scores = nemo_attn_zero_f32x8();
#pragma unroll
    for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
      const int tile = dim_group * kDimTilesPerWave + dt;
      nemo_attn_half16_t k_frag;
      __builtin_memcpy(&k_frag, &kv_tile[lane_lo][tile * 16], sizeof(k_frag));
      nemo_attn_half16_t q_frag;
      __builtin_memcpy(
          &q_frag, &q_tile[token_slot][lane_lo][tile * 16], sizeof(q_frag));
      scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k_frag, q_frag, scores);
    }
    *reinterpret_cast<nemo_attn_f32x8_t*>(
        &partial_scores[token_slot][dim_group][lane][0]) = scores;
    __syncthreads();

    for (int chunk = tid; chunk < kKBatch * kChunksPerKey; chunk += kThreads) {
      const int key = chunk / kChunksPerKey;
      const int dim = (chunk - key * kChunksPerKey) * 8;
      const int64_t row = row_tile[key];
      nemo_attn_half_t* vd = &kv_tile[key][dim];
      if (row >= 0) {
        const int blk = dim >> 7;
        const int64_t row_off = row * kHeadDim + dim;
        const float vs = v_scales[row * 2 + blk];
        nemo_attn_e4m3x8_scaled_to_half(v_cache + row_off, vs, vd);
      } else {
        *reinterpret_cast<nemo_attn_half8_t*>(vd) = nemo_attn_zero_half8();
      }
    }
    __syncthreads();

    nemo_attn_f32x8_t total_scores = nemo_attn_zero_f32x8();
#pragma unroll
    for (int g = 0; g < kDimGroups; ++g) {
      const nemo_attn_f32x8_t other =
          *reinterpret_cast<const nemo_attn_f32x8_t*>(
              &partial_scores[token_slot][g][lane][0]);
#pragma unroll
      for (int e = 0; e < 8; ++e) total_scores[e] += other[e];
    }

    float local_max = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + lane_hi;
      const bool visible =
          row_tile[key] >= 0 && base + key < token_total;
      const float s = visible ? total_scores[e] * scale : -INFINITY;
      total_scores[e] = s;
      local_max = fmaxf(local_max, s);
    }
    const float batch_max = fmaxf(
        local_max, __shfl_xor_sync(0xffffffffffffffffULL, local_max, 16));
    const bool has_data = isfinite(batch_max);
    const float next_max = has_data ? fmaxf(running_max, batch_max) : 0.0f;
    const float previous_scale = !has_data
        ? 1.0f
        : (isfinite(running_max) ? expf(running_max - next_max) : 0.0f);
    if (previous_scale != 1.0f) {
#pragma unroll
      for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[dt][e] *= previous_scale;
      }
    }

    float probs[8];
    float local_sum = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float s = total_scores[e];
      const float p = (has_data && isfinite(s)) ? expf(s - next_max) : 0.0f;
      probs[e] = p;
      local_sum += p;
    }
    float partner[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      partner[e] = __shfl_xor_sync(0xffffffffffffffffULL, probs[e], 16);
    }
    const float batch_sum = local_sum +
        __shfl_xor_sync(0xffffffffffffffffULL, local_sum, 16);
    running_sum = previous_scale * running_sum + batch_sum;
    running_max = has_data ? next_max : running_max;

    nemo_attn_half16_t prob_frag;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int e = k >> 1;
      const float p = ((k & 1) == lane_hi) ? probs[e] : partner[e];
      prob_frag[k] = static_cast<nemo_attn_half_t>(p);
    }

#pragma unroll
    for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
      const int tile = dim_group * kDimTilesPerWave + dt;
      nemo_attn_half16_t v_frag;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const bool visible =
            row_tile[k] >= 0 && base + k < token_total;
        v_frag[k] = visible ? kv_tile[k][tile * 16 + lane_lo]
                            : static_cast<nemo_attn_half_t>(0.0f);
      }
      acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          v_frag, prob_frag, acc[dt]);
    }
    __syncthreads();
  }

  __syncthreads();
  const float inv = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
  uint16_t* out_tile = reinterpret_cast<uint16_t*>(&q_tile[token_slot][0][0]);
  if (active_token) {
#pragma unroll
    for (int dt = 0; dt < kDimTilesPerWave; ++dt) {
      const int tile = dim_group * kDimTilesPerWave + dt;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int head = lane_lo;
        const int dim = tile * 16 + 2 * e + lane_hi;
        out_tile[head * kStride + dim] = f32_to_bf16(acc[dt][e] * inv);
      }
    }
  }
  __syncthreads();
  if (active_token) {
    uint16_t* out_row = out + head_row * head_dim;
    for (int chunk = tid_local; chunk < kChunksPerBlock; chunk += 128) {
      const int head = chunk / kChunksPerKey;
      const int dim = (chunk - head * kChunksPerKey) * 8;
      *reinterpret_cast<uint4*>(out_row + head * head_dim + dim) =
          *reinterpret_cast<const uint4*>(&out_tile[head * kStride + dim]);
    }
  }
}

// Attends to the selected rows, or to every row up to the token when ``indices`` is null.
__global__ void nemochonk_mqa_attention_fp8_paged_kernel(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int num_heads, int head_dim, int topk, float scale,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float q_s[NEMO_HEAD_MAX];
  __shared__ float probs[NEMO_MAX_KEYS];
  __shared__ int32_t row_s[NEMO_MAX_KEYS];  // cache row of each selected key, or -1
  __shared__ float partial[33];
  const int keys = indices ? topk : nemochonk_live_count(live_counts) - tokens + t + 1;
  const int blocks = (head_dim + 127) / 128;
  const uint16_t* qrow = q + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) q_s[d] = bf16_to_f32(qrow[d]);
  for (int i = tid; i < keys; i += blockDim.x) {
    const int idx = indices ? indices[static_cast<int64_t>(t) * topk + i] : i;
    row_s[i] = static_cast<int32_t>(nemochonk_paged_row(block_table, idx, block_shift, max_blocks));
  }
  __syncthreads();
  float local_max = -INFINITY;
  for (int i = tid; i < keys; i += blockDim.x) {
    const int64_t row = row_s[i];
    if (row < 0) {
      probs[i] = -INFINITY;
      continue;
    }
    const uint8_t* krow = k_cache + row * head_dim;
    const float* ksc = k_scales + row * blocks;
    float dot = 0.0f;
    for (int b = 0; b < blocks; ++b) {
      const int start = b * 128;
      const int end = start + 128 < head_dim ? start + 128 : head_dim;
      float part = 0.0f;
      for (int d = start; d < end; d += 4) {
        uint32_t codes;
        float kv[4];
        __builtin_memcpy(&codes, krow + d, 4);
        e4m3x4_to_f32(codes, kv);
#pragma unroll
        for (int c = 0; c < 4; ++c) part += q_s[d + c] * kv[c];
      }
      dot += part * ksc[b];
    }
    const float logit = dot * scale;
    probs[i] = logit;
    if (logit > local_max) local_max = logit;
  }
  const float max_value = block_max(local_max, partial);
  float local_sum = 0.0f;
  for (int i = tid; i < keys; i += blockDim.x) {
    if (row_s[i] < 0) {
      probs[i] = 0.0f;
      continue;
    }
    const float e = expf(probs[i] - max_value);
    probs[i] = e;
    local_sum += e;
  }
  const float sum_value = block_sum(local_sum, partial);
  const float inv = 1.0f / sum_value;
  for (int i = tid; i < keys; i += blockDim.x) {
    if (row_s[i] >= 0) probs[i] *= inv;
  }
  __syncthreads();
  // A wave sums 32 output columns; its lanes split the keys.
  const int col0 = warp * 32, cols = head_dim - col0 < 32 ? head_dim - col0 : 32;
  if (cols <= 0) return;
  float acc[32] = {};
  for (int i = lane; i < keys; i += 32) {
    const int64_t row = row_s[i];
    if (row < 0) continue;
    const float p = probs[i] * v_scales[row * blocks + (col0 >> 7)];
    const uint8_t* from = v_cache + row * head_dim + col0;
    uint32_t codes[8] = {};
    if (cols == 32) {
      __builtin_memcpy(codes, from, 32);
    } else {
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (4 * w < cols) __builtin_memcpy(&codes[w], from + 4 * w, 4);
      }
    }
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      float v[4];
      e4m3x4_to_f32(codes[w], v);
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[4 * w + c] += p * v[c];
    }
  }
  // Each step halves the columns a lane holds, until lane c has the sum of column c.
#pragma unroll
  for (int half = 16; half > 0; half >>= 1) {
    const bool upper = lane & half;
#pragma unroll
    for (int c = 0; c < half; ++c) {
      const float keep = upper ? acc[c + half] : acc[c], give = upper ? acc[c] : acc[c + half];
      acc[c] = keep + __shfl_xor(give, half, NEMO_WAVE);
    }
  }
  if (lane < cols) {
    out[(static_cast<int64_t>(t) * num_heads + h) * head_dim + col0 + lane] = f32_to_bf16(acc[0]);
  }
}

// ---------------------------------------------------------------------------
// MXFP4 routed experts
// ---------------------------------------------------------------------------

__global__ void nemochonk_mxfp4_gemv_bf16_kernel(const uint16_t* x, const uint8_t* w, const uint8_t* scale,
                                                 uint16_t* out, int k, int n) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= n) return;
  const int lane = threadIdx.x & 31;
  float acc[1];
  mxfp4_warp_dot_rows(x, w + static_cast<int64_t>(row) * (k / 2),
                      scale + static_cast<int64_t>(row) * (k / 32), k, 1, lane, acc);
  const float total = warp_sum(acc[0]);
  if (lane == 0) out[row] = f32_to_bf16(total);
}

__global__ void nemochonk_gemv_bf16_f32_multirow_kernel(const uint16_t* x, const uint16_t* weight, float* out,
                                                        int rows, int k, int n) {
  const int col = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  float acc[8];
  for (int r = 0; r < rows; ++r) acc[r] = 0.0f;
  const uint16_t* wrow = weight + static_cast<int64_t>(col) * k;
  for (int j = tid; j < k; j += blockDim.x) {
    const float wv = bf16_to_f32(wrow[j]);
    for (int r = 0; r < rows; ++r) {
      acc[r] += wv * bf16_to_f32(x[static_cast<int64_t>(r) * k + j]);
    }
  }
  for (int r = 0; r < rows; ++r) {
    const float total = block_sum(acc[r], partial);
    if (tid == 0) out[static_cast<int64_t>(r) * n + col] = total;
  }
}


__global__ void nemochonk_add_bf16_kernel(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t count) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  out[index] = f32_to_bf16(bf16_to_f32(a[index]) + bf16_to_f32(b[index]));
}

__global__ void nemochonk_concat_two_bf16_kernel(const uint16_t* a, const uint16_t* b, uint16_t* out,
                                                 int rows, int width) {
  const int row = blockIdx.x;
  const uint16_t* arow = a + static_cast<int64_t>(row) * width;
  const uint16_t* brow = b + static_cast<int64_t>(row) * width;
  uint16_t* orow = out + static_cast<int64_t>(row) * width * 2;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    orow[i] = arow[i];
    orow[width + i] = brow[i];
  }
}


// ---------------------------------------------------------------------------
// GPU router top-k and grouped expert projections for small token batches
// ---------------------------------------------------------------------------

__device__ inline void warp_argmax(float& value, int& index) {
#pragma unroll
  for (int offset = NEMO_WAVE / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor(value, offset, NEMO_WAVE);
    const int other_index = __shfl_xor(index, offset, NEMO_WAVE);
    if (other > value || (other == value && other_index < index)) {
      value = other;
      index = other_index;
    }
  }
}

__device__ inline void block_argmax(float& value, int& index, float* sval, int* sidx) {
  const int lane = threadIdx.x & (NEMO_WAVE - 1);
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  warp_argmax(value, index);
  if (lane == 0) {
    sval[warp] = value;
    sidx[warp] = index;
  }
  __syncthreads();
  if (warp == 0) {
    value = lane < warps ? sval[lane] : -INFINITY;
    index = lane < warps ? sidx[lane] : 0x7fffffff;
    warp_argmax(value, index);
    if (lane == 0) {
      sval[32] = value;
      sidx[32] = index;
    }
  }
  __syncthreads();
  value = sval[32];
  index = sidx[32];
  __syncthreads();
}

__global__ void nemochonk_router_topk_kernel(const float* logits, const float* bias, int32_t* ids,
                                             float* weights, int tokens, int n_experts, int top_k,
                                             int scoring, int use_bias, int bias_space,
                                             float routed_scale) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float scores[NEMO_ROUTER_MAX_EXPERTS];
  __shared__ float keys[NEMO_ROUTER_MAX_EXPERTS];
  __shared__ float partial[33];
  const float* lrow = logits + static_cast<int64_t>(t) * n_experts;
  if (scoring == 1) {
    float local_max = -INFINITY;
    for (int i = tid; i < n_experts; i += blockDim.x) {
      const float v = lrow[i];
      if (v > local_max) local_max = v;
    }
    const float max_value = block_max(local_max, partial);
    float local_sum = 0.0f;
    for (int i = tid; i < n_experts; i += blockDim.x) {
      const float e = expf(lrow[i] - max_value);
      scores[i] = e;
      local_sum += e;
    }
    const float sum_value = block_sum(local_sum, partial);
    for (int i = tid; i < n_experts; i += blockDim.x) scores[i] /= sum_value;
  } else {
    for (int i = tid; i < n_experts; i += blockDim.x) {
      scores[i] = 1.0f / (1.0f + expf(-lrow[i]));
    }
  }
  if (use_bias) {
    if (bias_space == 1) {
      for (int i = tid; i < n_experts; i += blockDim.x) keys[i] = lrow[i] + bias[i];
    } else {
      for (int i = tid; i < n_experts; i += blockDim.x) keys[i] = scores[i] + bias[i];
    }
  } else {
    for (int i = tid; i < n_experts; i += blockDim.x) keys[i] = scores[i];
  }
  __syncthreads();
  if (tid < 32) {
    constexpr int kMaxPerLane = (NEMO_ROUTER_MAX_EXPERTS + 31) / 32;
    float local_keys[kMaxPerLane];
#pragma unroll
    for (int j = 0; j < kMaxPerLane; ++j) {
      const int i = tid + j * 32;
      local_keys[j] = i < n_experts ? keys[i] : -INFINITY;
    }
    int32_t* id_row = ids + static_cast<int64_t>(t) * top_k;
    float* weight_row = weights + static_cast<int64_t>(t) * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float best_key = -INFINITY;
      int best = 0x7fffffff;
#pragma unroll
      for (int j = 0; j < kMaxPerLane; ++j) {
        const int i = tid + j * 32;
        const float key = local_keys[j];
        if (i < n_experts && (key > best_key || (key == best_key && i < best))) {
          best_key = key;
          best = i;
        }
      }
      warp_argmax(best_key, best);
      int selected = best;
      if (selected >= n_experts) selected = 0;
      if (tid == 0) {
        id_row[k] = selected;
        const float score = scores[selected];
        weight_row[k] = score;
        sum += score;
      }
#pragma unroll
      for (int j = 0; j < kMaxPerLane; ++j) {
        if (tid + j * 32 == selected) local_keys[j] = -INFINITY;
      }
    }
    if (tid == 0) {
      for (int k = 0; k < top_k; ++k) {
        weight_row[k] = (weight_row[k] / sum) * routed_scale;
      }
    }
  }
}

__global__ void nemochonk_mxfp4_grouped_relu2_kernel(const uint16_t* x, const uint8_t* w,
                                                     const uint8_t* scale, const int32_t* selected,
                                                     uint16_t* out, int tokens, int top_k, int k, int n,
                                                     float clamp_scale) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
  if (row >= n) return;
  const int slot = blockIdx.y;
  const int t = blockIdx.z;
  const int lane = threadIdx.x & 31;
  const int expert = selected[static_cast<int64_t>(t) * top_k + slot];
  const bool valid1 = row + 1 < n;
  float acc0, acc1;
  if (valid1) {
    mxfp4_warp_dot_two_rows_packed<true>(
        x + static_cast<int64_t>(t) * k, w, scale, expert, row, k, n, lane,
        acc0, acc1);
  } else {
    mxfp4_warp_dot_two_rows_packed<false>(
        x + static_cast<int64_t>(t) * k, w, scale, expert, row, k, n, lane,
        acc0, acc1);
  }
  const float total0 = warp_sum(acc0);
  if (lane == 0) {
    const float rounded = bf16_round(total0);
    const float clamped = clamp_scale * tanhf(rounded / clamp_scale);
    const float relu = clamped > 0.f ? clamped : 0.f;
    out[(static_cast<int64_t>(t) * top_k + slot) * n + row] = f32_to_bf16(relu * relu);
  }
  if (valid1) {
    const float total1 = warp_sum(acc1);
    if (lane == 0) {
      const float rounded = bf16_round(total1);
      const float clamped = clamp_scale * tanhf(rounded / clamp_scale);
      const float relu = clamped > 0.f ? clamped : 0.f;
      out[(static_cast<int64_t>(t) * top_k + slot) * n + row + 1] =
          f32_to_bf16(relu * relu);
    }
  }
}

__global__ void nemochonk_mxfp4_grouped_relu2_1row_kernel(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* selected, uint16_t* out, int tokens, int top_k, int k, int n,
    float clamp_scale) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 32 + warp * 8 + (lane >> 2);
  const int sub = lane & 3;
  const int slot = blockIdx.y;
  const int t = blockIdx.z;
  const int pair = t * top_k + slot;
  const int expert = selected[pair];
  if (expert < 0) return;  // computed on the CPU
  float acc = 0.0f;
  if (row < n) {
    acc = mxfp4_lane_row_dot_packed(
        x + static_cast<int64_t>(t) * k, w, scale, expert, row, k, n, sub);
  }
  acc += __shfl_xor(acc, 1, 32);
  acc += __shfl_xor(acc, 2, 32);
  if (sub == 0 && row < n) {
    const float rounded = bf16_round(acc);
    const float clamped = clamp_scale * tanhf(rounded / clamp_scale);
    const float relu = clamped > 0.f ? clamped : 0.f;
    out[static_cast<int64_t>(pair) * n + row] = f32_to_bf16(relu * relu);
  }
}

// Deduplicated small-batch routed-expert kernels.  Each block handles one
// first-occurrence pair for an expert, scans the pair table for the other
// tokens routed to that expert, and reuses the decoded weight strip across
// all of them.  This avoids a separate sort launch and keeps the per-pair
// accumulation order identical to the grouped single-row path.
// Larger groups raise the register budget of every wave.
constexpr int kDedupRows = 4;

template <int Rows>
struct DedupCount {
  static constexpr int value = Rows;
};

template <int Rows, typename Body>
__device__ __forceinline__ void mxfp4_dedup_dispatch(int rows, Body body) {
  if (rows == Rows) {
    body(DedupCount<Rows>{});
  } else if constexpr (Rows > 1) {
    mxfp4_dedup_dispatch<Rows - 1>(rows, body);
  }
}

template <int Rows>
__device__ __forceinline__ void mxfp4_dedup_relu2_rows(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* pair_local_in, int top_k, int expert, int k, int n,
    int row, int sub, bool active, uint16_t* out, float clamp_scale) {
  int pair_local[Rows];
  int token_local[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    pair_local[r] = pair_local_in[r];
    token_local[r] = pair_local_in[r] / top_k;
  }
  const int strips = k >> 5;
  const int64_t expert_strip = static_cast<int64_t>(expert) * strips;
  float acc[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
  if (active && Rows == 1) {
    acc[0] = mxfp4_lane_row_dot_packed(
        x + static_cast<int64_t>(token_local[0]) * k, w, scale, expert, row, k, n, sub);
  } else if (active) {
#pragma clang loop unroll(disable)
    for (int strip = 0; strip < strips; ++strip) {
      const int64_t row_base = (expert_strip + strip) * n;
      const uint32_t p = *reinterpret_cast<const uint32_t*>(
          w + (row_base + row) * 16 + (sub << 2));
      const float sc = e8m0_value(scale[row_base + row]);
      float weight[8];
      e2m1_decode8(p, weight);
      const int c0 = (strip << 5) + (sub << 3);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(token_local[r]) * k + c0);
        float block = 0.0f;
        block = fmaf(weight[0], bf16_to_f32(static_cast<uint16_t>(raw.x)), block);
        block = fmaf(weight[1], bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), block);
        block = fmaf(weight[2], bf16_to_f32(static_cast<uint16_t>(raw.y)), block);
        block = fmaf(weight[3], bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), block);
        block = fmaf(weight[4], bf16_to_f32(static_cast<uint16_t>(raw.z)), block);
        block = fmaf(weight[5], bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), block);
        block = fmaf(weight[6], bf16_to_f32(static_cast<uint16_t>(raw.w)), block);
        block = fmaf(weight[7], bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), block);
        acc[r] = fmaf(sc, block, acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float v = acc[r];
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    if (active && sub == 0) {
      const float rounded = bf16_round(v);
      const float clamped = clamp_scale * tanhf(rounded / clamp_scale);
      const float relu = clamped > 0.f ? clamped : 0.f;
      out[static_cast<int64_t>(pair_local[r]) * n + row] = f32_to_bf16(relu * relu);
    }
  }
}

template <int Rows>
__device__ __forceinline__ void mxfp4_dedup_accum_rows(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* pair_local_in, const float* weights, int expert, int k,
    int n, int row, int sub, bool active, float* accum) {
  int pair_local[Rows];
  float weight_local[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    pair_local[r] = pair_local_in[r];
    weight_local[r] = weights[pair_local_in[r]];
  }
  const int strips = k >> 5;
  const int64_t expert_strip = static_cast<int64_t>(expert) * strips;
  float acc[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
  if (active && Rows == 1) {
    acc[0] = mxfp4_lane_row_dot_packed(
        x + static_cast<int64_t>(pair_local[0]) * k, w, scale, expert, row, k, n, sub);
  } else if (active) {
#pragma clang loop unroll(disable)
    for (int strip = 0; strip < strips; ++strip) {
      const int64_t row_base = (expert_strip + strip) * n;
      const uint32_t p = *reinterpret_cast<const uint32_t*>(
          w + (row_base + row) * 16 + (sub << 2));
      const float sc = e8m0_value(scale[row_base + row]);
      float weight[8];
      e2m1_decode8(p, weight);
      const int c0 = (strip << 5) + (sub << 3);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(pair_local[r]) * k + c0);
        float block = 0.0f;
        block = fmaf(weight[0], bf16_to_f32(static_cast<uint16_t>(raw.x)), block);
        block = fmaf(weight[1], bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), block);
        block = fmaf(weight[2], bf16_to_f32(static_cast<uint16_t>(raw.y)), block);
        block = fmaf(weight[3], bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), block);
        block = fmaf(weight[4], bf16_to_f32(static_cast<uint16_t>(raw.z)), block);
        block = fmaf(weight[5], bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), block);
        block = fmaf(weight[6], bf16_to_f32(static_cast<uint16_t>(raw.w)), block);
        block = fmaf(weight[7], bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), block);
        acc[r] = fmaf(sc, block, acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float v = acc[r];
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    if (active && sub == 0) {
      accum[static_cast<int64_t>(pair_local[r]) * n + row] =
          weight_local[r] * bf16_round(v);
    }
  }
}

__global__ void __launch_bounds__(128) nemochonk_mxfp4_dedup_relu2_kernel(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* selected, uint16_t* out, int pairs, int top_k, int k,
    int n, float clamp_scale) {
  const int c = blockIdx.y;
  if (c >= pairs) return;
  const int expert = selected[c];
  if (expert < 0) return;  // computed on the CPU
  // Rows sharing an expert run in groups of kDedupRows; the first pair of
  // each group owns it.
  int rank = 0;
  for (int j = 0; j < c; ++j) rank += selected[j] == expert;
  if (rank % kDedupRows) return;
  int pair_local[kDedupRows];
  int rows = 0;
  for (int j = c; j < pairs && rows < kDedupRows; ++j) {
    if (selected[j] == expert) pair_local[rows++] = j;
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 32 + warp * 8 + (lane >> 2);
  const int sub = lane & 3;
  const bool active = row < n;
  mxfp4_dedup_dispatch<kDedupRows>(rows, [&](auto count) {
    mxfp4_dedup_relu2_rows<decltype(count)::value>(x, w, scale, pair_local, top_k, expert, k, n, row, sub, active, out, clamp_scale);
  });
}

__global__ void __launch_bounds__(128) nemochonk_mxfp4_dedup_accum_kernel(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* selected, const float* weights, float* accum, int pairs,
    int k, int n) {
  const int c = blockIdx.y;
  if (c >= pairs) return;
  const int expert = selected[c];
  if (expert < 0) return;  // computed on the CPU
  // Rows sharing an expert run in groups of kDedupRows; the first pair of
  // each group owns it.
  int rank = 0;
  for (int j = 0; j < c; ++j) rank += selected[j] == expert;
  if (rank % kDedupRows) return;
  int pair_local[kDedupRows];
  int rows = 0;
  for (int j = c; j < pairs && rows < kDedupRows; ++j) {
    if (selected[j] == expert) pair_local[rows++] = j;
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 32 + warp * 8 + (lane >> 2);
  const int sub = lane & 3;
  const bool active = row < n;
  mxfp4_dedup_dispatch<kDedupRows>(rows, [&](auto count) {
    mxfp4_dedup_accum_rows<decltype(count)::value>(x, w, scale, pair_local, weights, expert, k, n, row, sub, active, accum);
  });
}

__global__ void nemochonk_mxfp4_grouped_accum_1row_kernel(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* selected, const float* weights, float* accum,
    int tokens, int top_k, int k, int n) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 32 + warp * 8 + (lane >> 2);
  const int sub = lane & 3;
  const int slot = blockIdx.y;
  const int t = blockIdx.z;
  const int pair = t * top_k + slot;
  const int expert = selected[pair];
  if (expert < 0) return;  // computed on the CPU
  float acc = 0.0f;
  if (row < n) {
    acc = mxfp4_lane_row_dot_packed(
        x + static_cast<int64_t>(pair) * k, w, scale, expert, row, k, n, sub);
  }
  acc += __shfl_xor(acc, 1, 32);
  acc += __shfl_xor(acc, 2, 32);
  if (sub == 0 && row < n) {
    accum[static_cast<int64_t>(pair) * n + row] = weights[pair] * bf16_round(acc);
  }
}

__global__ void nemochonk_mxfp4_grouped_accum_kernel(const uint16_t* x, const uint8_t* w,
                                                     const uint8_t* scale, const int32_t* selected,
                                                     const float* weights, float* accum, int tokens,
                                                     int top_k, int k, int n) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
  if (row >= n) return;
  const int slot = blockIdx.y;
  const int t = blockIdx.z;
  const int lane = threadIdx.x & 31;
  const int pair = t * top_k + slot;
  const int expert = selected[pair];
  const bool valid1 = row + 1 < n;
  float acc0, acc1;
  if (valid1) {
    mxfp4_warp_dot_two_rows_packed<true>(
        x + static_cast<int64_t>(pair) * k, w, scale, expert, row, k, n, lane,
        acc0, acc1);
  } else {
    mxfp4_warp_dot_two_rows_packed<false>(
        x + static_cast<int64_t>(pair) * k, w, scale, expert, row, k, n, lane,
        acc0, acc1);
  }
  const float total0 = warp_sum(acc0);
  if (lane == 0) {
    accum[static_cast<int64_t>(pair) * n + row] = weights[pair] * bf16_round(total0);
  }
  if (valid1) {
    const float total1 = warp_sum(acc1);
    if (lane == 0) {
      accum[static_cast<int64_t>(pair) * n + row + 1] = weights[pair] * bf16_round(total1);
    }
  }
}

// Sort routed (token, expert, weight) pairs by expert on device and build
// fixed-size expert chunks for the persistent prefill kernels.
__global__ void nemochonk_sort_pairs_by_expert_kernel(
    const int32_t* selected, const float* weights, int pairs, int n_experts, int top_k,
    int32_t* expert_offsets, int32_t* sorted_tokens, float* sorted_weights,
    int32_t* sorted_orig, int32_t* chunk_expert, int32_t* chunk_start,
    int32_t* chunk_rows, int32_t* chunk_count, int chunk_rows_max) {
  __shared__ int32_t counts[NEMO_SORT_MAX_EXPERTS];
  __shared__ int32_t cursor[NEMO_SORT_MAX_EXPERTS];
  const int tid = threadIdx.x;
  for (int e = tid; e < n_experts; e += blockDim.x) counts[e] = 0;
  __syncthreads();
  for (int i = tid; i < pairs; i += blockDim.x) {
    const int e = selected[i];
    atomicAdd(&counts[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int offset = 0;
    int chunk_count_value = 0;
    for (int e = 0; e < n_experts; ++e) {
      expert_offsets[e] = offset;
      cursor[e] = offset;
      const int count = counts[e];
      for (int start = 0; start < count; start += chunk_rows_max) {
        chunk_expert[chunk_count_value] = e;
        chunk_start[chunk_count_value] = offset + start;
        const int remaining = count - start;
        chunk_rows[chunk_count_value] =
            remaining < chunk_rows_max ? remaining : chunk_rows_max;
        ++chunk_count_value;
      }
      offset += count;
    }
    expert_offsets[n_experts] = offset;
    chunk_count[0] = chunk_count_value;
  }
  __syncthreads();
  for (int i = tid; i < pairs; i += blockDim.x) {
    const int e = selected[i];
    const int pos = atomicAdd(&cursor[e], 1);
    sorted_tokens[pos] = i / top_k;
    sorted_weights[pos] = weights[i];
    sorted_orig[pos] = i;
  }
}

// Persistent sorted-pair expert-up kernel. Each block owns 8 output rows
// (one warp per row). The routed input tile for the active expert chunk is
// staged once in shared memory and reused by all 8 warps, cutting input
// traffic by 8x relative to per-warp loads. Weights are decoded once per
// output row per chunk and reused across up to NEMO_SORT_CHUNK_ROWS tokens.
__global__ void nemochonk_sorted_mxfp4_relu2_kernel(
    const uint16_t* routed_in, const uint8_t* w, const uint8_t* scale,
    const int32_t* sorted_tokens, const int32_t* chunk_expert,
    const int32_t* chunk_start, const int32_t* chunk_rows,
    const int32_t* chunk_count, uint16_t* pair_hidden, int k, int n,
    float clamp_scale) {
  __shared__ uint4 x_tile[NEMO_SORT_CHUNK_ROWS][32];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 16 + warp;
  const bool active = row < n;
  const int worker = blockIdx.y;
  const int workers = gridDim.y;
  const int strips = k >> 5;
  const int num_chunks = chunk_count[0];
  for (int c = worker; c < num_chunks; c += workers) {
    const int expert = chunk_expert[c];
    if (expert < 0) continue;  // read from the other bank
    const int start = chunk_start[c];
    const int rows = chunk_rows[c];
    int tokens_local[NEMO_SORT_CHUNK_ROWS];
    for (int r = 0; r < rows; ++r) tokens_local[r] = sorted_tokens[start + r];
    const int64_t expert_strip = static_cast<int64_t>(expert) * strips;
    float acc[NEMO_SORT_CHUNK_ROWS];
    for (int r = 0; r < rows; ++r) acc[r] = 0.0f;
    for (int base = 0; base < k; base += 256) {
      for (int idx = tid; idx < rows * 32; idx += blockDim.x) {
        const int r = idx >> 5;
        const int lane_col = idx & 31;
        const int col = base + (lane_col << 3);
        if (col + 8 <= k) {
          const uint16_t* src =
              routed_in + static_cast<int64_t>(tokens_local[r]) * k + col;
          x_tile[r][lane_col] = *reinterpret_cast<const uint4*>(src);
        } else {
          x_tile[r][lane_col] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
      const int col = base + (lane << 3);
      if (active && col + 8 <= k) {
        const int strip = (base >> 5) + (lane >> 2);
        const int byte_in_strip = (lane & 3) << 2;
        const int64_t row_base = (expert_strip + strip) * n;
        const uint32_t p = *reinterpret_cast<const uint32_t*>(
            w + (row_base + row) * 16 + byte_in_strip);
        const float sc = e8m0_value(scale[row_base + row]);
        const uint8_t b0 = static_cast<uint8_t>(p & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>((p >> 8) & 0xFFu);
        const uint8_t b2 = static_cast<uint8_t>((p >> 16) & 0xFFu);
        const uint8_t b3 = static_cast<uint8_t>(p >> 24);
        const float w0 = e2m1_value(b0 & 0x0F);
        const float w1 = e2m1_value(b0 >> 4);
        const float w2 = e2m1_value(b1 & 0x0F);
        const float w3 = e2m1_value(b1 >> 4);
        const float w4 = e2m1_value(b2 & 0x0F);
        const float w5 = e2m1_value(b2 >> 4);
        const float w6 = e2m1_value(b3 & 0x0F);
        const float w7 = e2m1_value(b3 >> 4);
        for (int r = 0; r < rows; ++r) {
          const uint4 raw = x_tile[r][lane];
          float block = 0.0f;
          block = fmaf(w0, bf16_to_f32(static_cast<uint16_t>(raw.x)), block);
          block = fmaf(w1, bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), block);
          block = fmaf(w2, bf16_to_f32(static_cast<uint16_t>(raw.y)), block);
          block = fmaf(w3, bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), block);
          block = fmaf(w4, bf16_to_f32(static_cast<uint16_t>(raw.z)), block);
          block = fmaf(w5, bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), block);
          block = fmaf(w6, bf16_to_f32(static_cast<uint16_t>(raw.w)), block);
          block = fmaf(w7, bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), block);
          acc[r] = fmaf(sc, block, acc[r]);
        }
      }
      __syncthreads();
    }
    if (active) {
      for (int r = 0; r < rows; ++r) {
        const float total = warp_sum(acc[r]);
        if (lane == 0) {
          const float rounded = bf16_round(total);
          const float clamped = clamp_scale * tanhf(rounded / clamp_scale);
          const float relu = clamped > 0.f ? clamped : 0.f;
          pair_hidden[static_cast<int64_t>(start + r) * n + row] =
              f32_to_bf16(relu * relu);
        }
      }
    }
  }
}

// Persistent sorted-pair expert-down kernel. Each block owns 8 latent output
// rows and stages the active chunk's hidden tile in shared memory once per
// 256-column K block, reused across all 8 warps.
__global__ void nemochonk_sorted_mxfp4_accum_kernel(
    const uint16_t* pair_hidden, const uint8_t* w, const uint8_t* scale,
    const int32_t* sorted_orig, const float* sorted_weights,
    const int32_t* chunk_expert, const int32_t* chunk_start,
    const int32_t* chunk_rows, const int32_t* chunk_count,
    float* pair_accum, int k, int n) {
  __shared__ uint4 x_tile[NEMO_SORT_CHUNK_ROWS][32];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 16 + warp;
  const bool active = row < n;
  const int worker = blockIdx.y;
  const int workers = gridDim.y;
  const int strips = k >> 5;
  const int num_chunks = chunk_count[0];
  for (int c = worker; c < num_chunks; c += workers) {
    const int expert = chunk_expert[c];
    if (expert < 0) continue;  // read from the other bank
    const int start = chunk_start[c];
    const int rows = chunk_rows[c];
    int orig_local[NEMO_SORT_CHUNK_ROWS];
    float weight_local[NEMO_SORT_CHUNK_ROWS];
    for (int r = 0; r < rows; ++r) {
      orig_local[r] = sorted_orig[start + r];
      weight_local[r] = sorted_weights[start + r];
    }
    const int64_t expert_strip = static_cast<int64_t>(expert) * strips;
    float acc[NEMO_SORT_CHUNK_ROWS];
    for (int r = 0; r < rows; ++r) acc[r] = 0.0f;
    for (int base = 0; base < k; base += 256) {
      for (int idx = tid; idx < rows * 32; idx += blockDim.x) {
        const int r = idx >> 5;
        const int lane_col = idx & 31;
        const int col = base + (lane_col << 3);
        if (col + 8 <= k) {
          const uint16_t* src =
              pair_hidden + static_cast<int64_t>(start + r) * k + col;
          x_tile[r][lane_col] = *reinterpret_cast<const uint4*>(src);
        } else {
          x_tile[r][lane_col] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
      const int col = base + (lane << 3);
      if (active && col + 8 <= k) {
        const int strip = (base >> 5) + (lane >> 2);
        const int byte_in_strip = (lane & 3) << 2;
        const int64_t row_base = (expert_strip + strip) * n;
        const uint32_t p = *reinterpret_cast<const uint32_t*>(
            w + (row_base + row) * 16 + byte_in_strip);
        const float sc = e8m0_value(scale[row_base + row]);
        const uint8_t b0 = static_cast<uint8_t>(p & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>((p >> 8) & 0xFFu);
        const uint8_t b2 = static_cast<uint8_t>((p >> 16) & 0xFFu);
        const uint8_t b3 = static_cast<uint8_t>(p >> 24);
        const float w0 = e2m1_value(b0 & 0x0F);
        const float w1 = e2m1_value(b0 >> 4);
        const float w2 = e2m1_value(b1 & 0x0F);
        const float w3 = e2m1_value(b1 >> 4);
        const float w4 = e2m1_value(b2 & 0x0F);
        const float w5 = e2m1_value(b2 >> 4);
        const float w6 = e2m1_value(b3 & 0x0F);
        const float w7 = e2m1_value(b3 >> 4);
        for (int r = 0; r < rows; ++r) {
          const uint4 raw = x_tile[r][lane];
          float block = 0.0f;
          block = fmaf(w0, bf16_to_f32(static_cast<uint16_t>(raw.x)), block);
          block = fmaf(w1, bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), block);
          block = fmaf(w2, bf16_to_f32(static_cast<uint16_t>(raw.y)), block);
          block = fmaf(w3, bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), block);
          block = fmaf(w4, bf16_to_f32(static_cast<uint16_t>(raw.z)), block);
          block = fmaf(w5, bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), block);
          block = fmaf(w6, bf16_to_f32(static_cast<uint16_t>(raw.w)), block);
          block = fmaf(w7, bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), block);
          acc[r] = fmaf(sc, block, acc[r]);
        }
      }
      __syncthreads();
    }
    if (active) {
      for (int r = 0; r < rows; ++r) {
        const float total = warp_sum(acc[r]);
        if (lane == 0) {
          pair_accum[static_cast<int64_t>(orig_local[r]) * n + row] =
              weight_local[r] * bf16_round(total);
        }
      }
    }
  }
}


typedef uint16_t nemo_bf16x16_t __attribute__((ext_vector_type(16)));
typedef float nemo_f32x8_t __attribute__((ext_vector_type(8)));

// ---------------------------------------------------------------------------
// Grouped MXFP4 MoE prefill panels (P0-5)
// ---------------------------------------------------------------------------
// Adapted from Crucible's NemoChonk PanelBody/PackedW1/PackedW2
// (Apache-2.0, engine/model/nemochonk/kernels/panel.h at v0.51.3/b8d0cec):
// 128-output-column panels, double-buffered swizzled LDS stages, E2M1 -> BF16
// bit-permutation tables, and a BF16 activation LUT.  The routing/task
// layout stays hipEngine's sorted-pair arrays so the exact path and the
// existing W8/BF16 decode paths are untouched.

struct NemoPanelStage {
  uint4 a[4][128];
  uint4 b[4][128];
};

struct NemoPanelW1Stage {
  uint4 a[4][128];
  uint4 b[4][256];
};

struct NemoPanelW2Stage {
  uint4 a[4][128];
  uint4 b[4][384];
};

template <bool Accum>
struct NemoPanelStageSelect;
template <>
struct NemoPanelStageSelect<false> { using type = NemoPanelW2Stage; };
template <>
struct NemoPanelStageSelect<true> { using type = NemoPanelW2Stage; };

__device__ __forceinline__ void nemo_panel_sync() {
  __syncthreads();
}

struct NemoBfTable {
  uint32_t lo0, lo1, hi0, hi1;

  __device__ __forceinline__ explicit NemoBfTable(unsigned e) {
    lo0 = (e & 1u) ? 0xc0800000u : 0x40008000u;
    lo1 = (e & 1u) ? 0xc0804000u : 0x4000c080u;
    if (e < 2u) lo0 = e ? 0xc0804000u : 0x60402000u;
    hi0 = (e >> 1) * 0x01010000u + ((e ? e - 1u : 0u) >> 1) * 256u;
    hi1 = ((e + 1u) >> 1) * 0x0101u + ((e + 2u) >> 1) * 0x01010000u;
  }

  __device__ __forceinline__ static uint32_t Bytes(
      uint32_t a, uint32_t b, uint32_t selectors) {
    return __builtin_amdgcn_perm(b, a, selectors);
  }

  __device__ __forceinline__ void Unpack(
      uint32_t word, uint32_t (&out)[4]) const {
    const uint32_t even = word & 0x07070707u;
    const uint32_t odd = (word >> 4) & 0x07070707u;
    const uint32_t l = Bytes(lo0, lo1, even);
    const uint32_t r = Bytes(lo0, lo1, odd);
    const uint32_t h =
        Bytes(hi0, hi1, even) | ((word << 4) & 0x80808080u);
    const uint32_t s = Bytes(hi0, hi1, odd) | (word & 0x80808080u);
    const uint32_t a = Bytes(l, h, 0x05010400u);
    const uint32_t b = Bytes(r, s, 0x05010400u);
    const uint32_t c = Bytes(l, h, 0x07030602u);
    const uint32_t d = Bytes(r, s, 0x07030602u);
    out[0] = Bytes(a, b, 0x05040100u);
    out[1] = Bytes(a, b, 0x07060302u);
    out[2] = Bytes(c, d, 0x05040100u);
    out[3] = Bytes(c, d, 0x07060302u);
  }
};

template <int Cols>
__device__ __forceinline__ nemo_bf16x16_t nemo_panel_join(
    const uint4 (&plane)[4][Cols], int row, int p) {
  const uint4 pair[2] = {plane[p][row], plane[p + 1][row]};
  nemo_bf16x16_t out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

template <int M>
__device__ __forceinline__ void nemochonk_moe_panel_w1_body(
    const uint16_t* __restrict__ routed_in,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const int32_t* __restrict__ sorted_tokens,
    const uint16_t* __restrict__ activation,
    uint16_t* __restrict__ pair_hidden,
    int32_t start,
    int32_t rows,
    int expert,
    int k,
    int n,
    int slots,
    NemoPanelW2Stage* stages) {
  constexpr int groups = M / 16;
  constexpr int loads = (M * 4 + 383) / 384;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int row_group = warp / 6;
  const int col_group = warp - row_group * 6;
  const int row_base = row_group * 64;
  const int first = static_cast<int>(blockIdx.x) * 384;
  const int c0 = col_group * 64 + (lane & 15);
  const int col = first + t;
  const int strips = k >> 5;
  const int64_t strip_stride = static_cast<int64_t>(strips) * n;
  const uint8_t* __restrict__ wbase =
      w + static_cast<int64_t>(expert) * strip_stride * 16;
  const uint8_t* __restrict__ sbase =
      scale + static_cast<int64_t>(expert) * strip_stride;
  const bool valid_col = col < n;
  const uint16_t* src[loads];
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int r = (t + i * 384) >> 2;
    const int rr = r < rows ? r : (rows - 1);
    const int token = sorted_tokens[start + rr];
    src[i] = routed_in + static_cast<int64_t>(token) * k + (t & 3) * 8;
  }
  nemo_f32x8_t acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }
  auto load_w = [&](int j, uint32_t (&wr)[4]) {
    if (valid_col) {
      const int strip = j >> 5;
      const uint8_t* p = wbase + (static_cast<int64_t>(strip) * n + col) * 16;
      wr[0] = *reinterpret_cast<const uint32_t*>(p);
      wr[1] = *reinterpret_cast<const uint32_t*>(p + 4);
      wr[2] = *reinterpret_cast<const uint32_t*>(p + 8);
      wr[3] = *reinterpret_cast<const uint32_t*>(p + 12);
    } else {
      wr[0] = wr[1] = wr[2] = wr[3] = 0u;
    }
  };
  auto load_a = [&](int j, uint4 (&ar)[loads]) {
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int r = (t + i * 384) >> 2;
      if (r < M) {
        ar[i] = *reinterpret_cast<const uint4*>(src[i] + j);
      } else {
        ar[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  auto store_and_compute = [&](int j, uint32_t (&wr)[4], uint4 (&ar)[loads],
                               bool prefetch) {
    NemoPanelW2Stage& stage = stages[(j >> 5) & 1];
    if (valid_col) {
      const int strip = j >> 5;
      const NemoBfTable lut(sbase[static_cast<int64_t>(strip) * n + col]);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t v[4];
        lut.Unpack(wr[p], v);
        stage.b[p][t] = make_uint4(v[0], v[1], v[2], v[3]);
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        stage.b[p][t] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int r = (t + i * 384) >> 2;
      if (r < M) {
        stage.a[t & 3][r] = ar[i];
      }
    }
    if (prefetch && j + 32 < k) {
      load_w(j + 32, wr);
      load_a(j + 32, ar);
    }
    nemo_panel_sync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      nemo_bf16x16_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bb[h] = nemo_panel_join(stage.b, c0 + 16 * h, p);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (row_base + 16 * i >= M) continue;
        const nemo_bf16x16_t a = nemo_panel_join(
            stage.a, row_base + 16 * i + (lane & 15), p);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a, bb[h], acc[i][h]);
        }
      }
    }
  };
  if constexpr (M <= 112) {
    uint32_t wr[4];
    uint4 ar[loads];
    load_w(0, wr);
    load_a(0, ar);
#pragma unroll 2
    for (int j = 0; j < k; j += 32) {
      store_and_compute(j, wr, ar, true);
    }
  } else {
    uint32_t wr[4];
    uint4 ar[loads];
#pragma unroll 2
    for (int j = 0; j < k; j += 32) {
      load_w(j, wr);
      load_a(j, ar);
      store_and_compute(j, wr, ar, false);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = row_base + 16 * i + 2 * e + (lane >> 4);
      if (r >= rows) continue;
      const int64_t out_pair = start + r;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int dst = first + c0 + 16 * h;
        if (dst < n) {
          const int strip = dst >> 6;
          const int64_t offset =
              (static_cast<int64_t>(strip) * slots + out_pair) * 64 +
              (dst & 63);
          const float total = acc[i][h][e];
          pair_hidden[offset] = activation[f32_to_bf16(total)];
        }
      }
    }
  }
}

template <int M>
__device__ __forceinline__ void nemochonk_moe_panel_w2_body(
    const uint16_t* __restrict__ pair_hidden,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const int32_t* __restrict__ sorted_orig,
    const float* __restrict__ sorted_weights,
    float* __restrict__ pair_accum,
    int32_t start,
    int32_t rows,
    int expert,
    int k,
    int n,
    int slots,
    NemoPanelW2Stage* stages) {
  constexpr int groups = M / 16;
  constexpr int loads = (M * 4 + 383) / 384;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int row_group = warp / 6;
  const int col_group = warp - row_group * 6;
  const int row_base = row_group * 64;
  const int first = static_cast<int>(blockIdx.x) * 384;
  const int c0 = col_group * 64 + (lane & 15);
  const int col = first + t;
  const int strips = k >> 5;
  const int64_t strip_stride = static_cast<int64_t>(strips) * n;
  const uint8_t* __restrict__ wbase =
      w + static_cast<int64_t>(expert) * strip_stride * 16;
  const uint8_t* __restrict__ sbase =
      scale + static_cast<int64_t>(expert) * strip_stride;
  const bool valid_col = col < n;
  int32_t row_index[loads];
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int r = (t + i * 384) >> 2;
    row_index[i] = start + (r < rows ? r : (rows - 1));
  }
  nemo_f32x8_t acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }
#pragma unroll 2
  for (int j = 0; j < k; j += 32) {
    NemoPanelW2Stage& stage = stages[(j >> 5) & 1];
    if (valid_col) {
      const int strip = j >> 5;
      const int64_t woff = (static_cast<int64_t>(strip) * n + col) * 16;
      const uint32_t words[4] = {
          *reinterpret_cast<const uint32_t*>(wbase + woff),
          *reinterpret_cast<const uint32_t*>(wbase + woff + 4),
          *reinterpret_cast<const uint32_t*>(wbase + woff + 8),
          *reinterpret_cast<const uint32_t*>(wbase + woff + 12),
      };
      const NemoBfTable lut(sbase[static_cast<int64_t>(strip) * n + col]);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t v[4];
        lut.Unpack(words[p], v);
        stage.b[p][t] = make_uint4(v[0], v[1], v[2], v[3]);
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        stage.b[p][t] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int strip = j >> 6;
    const int in_strip = j & 63;
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int r = (t + i * 384) >> 2;
      if (r < M) {
        const int64_t offset =
            (static_cast<int64_t>(strip) * slots + row_index[i]) * 64 +
            in_strip + (t & 3) * 8;
        stage.a[t & 3][r] =
            *reinterpret_cast<const uint4*>(pair_hidden + offset);
      }
    }
    nemo_panel_sync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      nemo_bf16x16_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bb[h] = nemo_panel_join(stage.b, c0 + 16 * h, p);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (row_base + 16 * i >= M) continue;
        const nemo_bf16x16_t a = nemo_panel_join(
            stage.a, row_base + 16 * i + (lane & 15), p);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a, bb[h], acc[i][h]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = row_base + 16 * i + 2 * e + (lane >> 4);
      if (r >= rows) continue;
      const int orig = sorted_orig[start + r];
      const float weight = sorted_weights[start + r];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int dst = first + c0 + 16 * h;
        if (dst < n) {
          pair_accum[static_cast<int64_t>(orig) * n + dst] =
              weight * bf16_round(acc[i][h][e]);
        }
      }
    }
  }
}

template <bool Accum, int Threads>
__global__ void __launch_bounds__(Threads) nemochonk_moe_panel_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const int32_t* __restrict__ sorted_rows,
    const int32_t* __restrict__ sorted_orig,
    const float* __restrict__ sorted_weights,
    const uint16_t* __restrict__ activation,
    const int32_t* __restrict__ chunk_expert,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_rows,
    const int32_t* __restrict__ chunk_count,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int k,
    int n,
    int slots) {
  const int task = static_cast<int>(blockIdx.y);
  if (task >= chunk_count[0]) return;
  const int32_t rows = chunk_rows[task];
  if (rows <= 0 || rows > 128) return;
  const int32_t start = chunk_start[task];
  const int expert = chunk_expert[task];
  if (expert < 0) return;  // read from the other bank
  __shared__ typename NemoPanelStageSelect<Accum>::type stages[2];
#define NEMO_PANEL_BODY(M)                                                     \
  if constexpr (Accum) {                                                       \
    nemochonk_moe_panel_w2_body<M>(                                            \
        x, w, scale, sorted_orig, sorted_weights, out_f32,                     \
        start, rows, expert, k, n, slots, stages);                             \
  } else {                                                                     \
    nemochonk_moe_panel_w1_body<M>(                                            \
        x, w, scale, sorted_rows, activation, out_bf16,                        \
        start, rows, expert, k, n, slots, stages);                             \
  }
  if (rows <= 16) { NEMO_PANEL_BODY(16); }
  else if (rows <= 32) { NEMO_PANEL_BODY(32); }
  else if (rows <= 48) { NEMO_PANEL_BODY(48); }
  else if (rows <= 64) { NEMO_PANEL_BODY(64); }
  else if (rows <= 80) { NEMO_PANEL_BODY(80); }
  else if (rows <= 96) { NEMO_PANEL_BODY(96); }
  else if (rows <= 112) { NEMO_PANEL_BODY(112); }
  else { NEMO_PANEL_BODY(128); }
#undef NEMO_PANEL_BODY
}

// 128-column, 128-thread W1 panel variant (Crucible PanelBody geometry):
// single 16 KiB LDS stage raises W1 to four blocks/CU. Keeps hipEngine's BF16
// activation LUT and pair_hidden layout.
struct NemoPanel128Stage {
  uint4 a[4][128];
  uint4 b[4][128];
};

template <int M>
__device__ __forceinline__ void nemochonk_moe_panel128_w1_body(
    const uint16_t* __restrict__ routed_in,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const int32_t* __restrict__ sorted_tokens,
    const uint16_t* __restrict__ activation,
    uint16_t* __restrict__ pair_hidden,
    int32_t start,
    int32_t rows,
    int expert,
    int k,
    int n,
    int slots,
    NemoPanel128Stage& stage) {
  constexpr int groups = M / 16;
  constexpr int loads = (M * 4 + 127) / 128;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int first = static_cast<int>(blockIdx.x) * 128;
  const int c0 = warp * 32 + (lane & 15);
  const int col = first + t;
  const int strips = k >> 5;
  const int64_t strip_stride = static_cast<int64_t>(strips) * n;
  const uint8_t* __restrict__ wbase =
      w + static_cast<int64_t>(expert) * strip_stride * 16;
  const uint8_t* __restrict__ sbase =
      scale + static_cast<int64_t>(expert) * strip_stride;
  const bool valid_col = col < n;
  const uint16_t* src[loads];
#pragma unroll
  for (int i = 0; i < loads; ++i) {
    const int r = (t + i * 128) >> 2;
    const int rr = r < rows ? r : (rows - 1);
    const int token = sorted_tokens[start + rr];
    src[i] = routed_in + static_cast<int64_t>(token) * k + (t & 3) * 8;
  }
  nemo_f32x8_t acc[groups][2];
#pragma unroll
  for (int g = 0; g < groups; ++g) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[g][h][v] = 0.0f;
    }
  }
  for (int j = 0; j < k; j += 32) {
    uint32_t wr[4];
    if (valid_col) {
      const int strip = j >> 5;
      const uint8_t* p = wbase + (static_cast<int64_t>(strip) * n + col) * 16;
      wr[0] = *reinterpret_cast<const uint32_t*>(p);
      wr[1] = *reinterpret_cast<const uint32_t*>(p + 4);
      wr[2] = *reinterpret_cast<const uint32_t*>(p + 8);
      wr[3] = *reinterpret_cast<const uint32_t*>(p + 12);
    } else {
      wr[0] = wr[1] = wr[2] = wr[3] = 0u;
    }
    uint4 ar[loads];
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int r = (t + i * 128) >> 2;
      if (r < M) {
        ar[i] = *reinterpret_cast<const uint4*>(src[i] + j);
      } else {
        ar[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (j) nemo_panel_sync();
    if (valid_col) {
      const int strip = j >> 5;
      const NemoBfTable lut(sbase[static_cast<int64_t>(strip) * n + col]);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t v[4];
        lut.Unpack(wr[p], v);
        stage.b[p][t] = make_uint4(v[0], v[1], v[2], v[3]);
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        stage.b[p][t] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      const int r = (t + i * 128) >> 2;
      if (r < M) stage.a[t & 3][r] = ar[i];
    }
    nemo_panel_sync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      const nemo_bf16x16_t b0 = nemo_panel_join(stage.b, c0, p);
      const nemo_bf16x16_t b1 = nemo_panel_join(stage.b, c0 + 16, p);
#pragma unroll
      for (int g = 0; g < groups; ++g) {
        const nemo_bf16x16_t a =
            nemo_panel_join(stage.a, 16 * g + (lane & 15), p);
        acc[g][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            a, b0, acc[g][0]);
        acc[g][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            a, b1, acc[g][1]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < groups; ++g) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = 16 * g + 2 * e + (lane >> 4);
      if (r >= rows) continue;
      const int64_t out_pair = start + r;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int dst = first + c0 + 16 * h;
        if (dst < n) {
          const int strip = dst >> 6;
          const int64_t offset =
              (static_cast<int64_t>(strip) * slots + out_pair) * 64 +
              (dst & 63);
          pair_hidden[offset] = activation[f32_to_bf16(acc[g][h][e])];
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128) nemochonk_moe_panel128_w1_kernel(
    const uint16_t* __restrict__ routed_in,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const int32_t* __restrict__ sorted_tokens,
    const uint16_t* __restrict__ activation,
    const int32_t* __restrict__ chunk_expert,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_rows,
    const int32_t* __restrict__ chunk_count,
    uint16_t* __restrict__ pair_hidden,
    int k,
    int n,
    int slots) {
  const int task = static_cast<int>(blockIdx.y);
  if (task >= chunk_count[0]) return;
  const int32_t rows = chunk_rows[task];
  if (rows <= 0 || rows > 128) return;
  const int32_t start = chunk_start[task];
  const int expert = chunk_expert[task];
  if (expert < 0) return;  // read from the other bank
  __shared__ NemoPanel128Stage stage;
#define NEMO_PANEL128_W1_BODY(M)                                               \
  nemochonk_moe_panel128_w1_body<M>(                                           \
      routed_in, w, scale, sorted_tokens, activation, pair_hidden,             \
      start, rows, expert, k, n, slots, stage);
  if (rows <= 16) { NEMO_PANEL128_W1_BODY(16); }
  else if (rows <= 32) { NEMO_PANEL128_W1_BODY(32); }
  else if (rows <= 48) { NEMO_PANEL128_W1_BODY(48); }
  else if (rows <= 64) { NEMO_PANEL128_W1_BODY(64); }
  else if (rows <= 80) { NEMO_PANEL128_W1_BODY(80); }
  else if (rows <= 96) { NEMO_PANEL128_W1_BODY(96); }
  else if (rows <= 112) { NEMO_PANEL128_W1_BODY(112); }
  else { NEMO_PANEL128_W1_BODY(128); }
#undef NEMO_PANEL128_W1_BODY
}

__global__ void nemochonk_init_activation_table_kernel(
    uint16_t* __restrict__ table, float clamp_scale) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= 65536) return;
  const float x = bf16_to_f32(static_cast<uint16_t>(i));
  const float clamped = clamp_scale * tanhf(x / clamp_scale);
  const float relu = clamped > 0.0f ? clamped : 0.0f;
  table[i] = f32_to_bf16(relu * relu);
}

extern "C" int hipengine_nemochonk_init_activation_table(
    uint16_t* table, float clamp_scale, hipStream_t stream) {
  if (!table || !(clamp_scale > 0.0f)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  nemochonk_init_activation_table_kernel<<<256, 256, 0, stream>>>(
      table, clamp_scale);
  return static_cast<int>(hipGetLastError());
}

// Repack an MXFP4 expert bank from row-major [expert][row][strip][16B]
// into strip-major [expert][strip][row][16B] for coalesced panel loads.
__global__ void nemochonk_repack_mxfp4_w_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int count,
    int n,
    int strips) {
  __shared__ uint4 tile[32][33];
  const int tid = threadIdx.x;
  const int col0 = static_cast<int>(blockIdx.x) * 32;
  const int strip0 = static_cast<int>(blockIdx.y) * 32;
  const int expert = static_cast<int>(blockIdx.z);
  const int64_t expert_base = static_cast<int64_t>(expert) * n * strips;
  for (int idx = tid; idx < 32 * 32; idx += 256) {
    const int c = idx >> 5;
    const int s = idx & 31;
    const int col = col0 + c;
    const int strip = strip0 + s;
    uint4 value = make_uint4(0u, 0u, 0u, 0u);
    if (col < n && strip < strips) {
      value = *reinterpret_cast<const uint4*>(
          src + (expert_base + static_cast<int64_t>(col) * strips + strip) * 16);
    }
    tile[c][s] = value;
  }
  __syncthreads();
  for (int idx = tid; idx < 32 * 32; idx += 256) {
    const int s = idx >> 5;
    const int c = idx & 31;
    const int col = col0 + c;
    const int strip = strip0 + s;
    if (col < n && strip < strips) {
      *reinterpret_cast<uint4*>(
          dst + (expert_base + static_cast<int64_t>(strip) * n + col) * 16) =
          tile[c][s];
    }
  }
}

__global__ void nemochonk_repack_mxfp4_s_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int count,
    int n,
    int strips) {
  __shared__ uint8_t tile[32][33];
  const int tid = threadIdx.x;
  const int col0 = static_cast<int>(blockIdx.x) * 32;
  const int strip0 = static_cast<int>(blockIdx.y) * 32;
  const int expert = static_cast<int>(blockIdx.z);
  const int64_t expert_base = static_cast<int64_t>(expert) * n * strips;
  for (int idx = tid; idx < 32 * 32; idx += 256) {
    const int c = idx >> 5;
    const int s = idx & 31;
    const int col = col0 + c;
    const int strip = strip0 + s;
    uint8_t value = 0;
    if (col < n && strip < strips) {
      value = src[expert_base + static_cast<int64_t>(col) * strips + strip];
    }
    tile[c][s] = value;
  }
  __syncthreads();
  for (int idx = tid; idx < 32 * 32; idx += 256) {
    const int s = idx >> 5;
    const int c = idx & 31;
    const int col = col0 + c;
    const int strip = strip0 + s;
    if (col < n && strip < strips) {
      dst[expert_base + static_cast<int64_t>(strip) * n + col] = tile[c][s];
    }
  }
}

extern "C" int hipengine_nemochonk_repack_mxfp4_weights(
    const uint8_t* w_src,
    const uint8_t* s_src,
    uint8_t* w_dst,
    uint8_t* s_dst,
    int count,
    int n,
    int k,
    hipStream_t stream) {
  if (!w_src || !s_src || !w_dst || !s_dst || count <= 0 || n <= 0 || k <= 0 ||
      (k & 31) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int strips = k >> 5;
  const dim3 grid(static_cast<unsigned>((n + 31) / 32),
                  static_cast<unsigned>((strips + 31) / 32),
                  static_cast<unsigned>(count));
  nemochonk_repack_mxfp4_w_kernel<<<grid, 256, 0, stream>>>(
      w_src, w_dst, count, n, strips);
  nemochonk_repack_mxfp4_s_kernel<<<grid, 256, 0, stream>>>(
      s_src, s_dst, count, n, strips);
  return static_cast<int>(hipGetLastError());
}

// Every spilled bank shares one pool of slots. Cache metadata and copies are
// ordered with the expert readers on the same stream.
//   state: clock, lookup[keys] (slot + 1), owner[slots] (key + 1), stamp[slots],
//          misses[NEMO_POOL_PAIRS], heat[keys] (FP32), heated[keys] (clock)
// A lookup below zero names a slot whose weights are still on their way.
// A thread proposes the least recently used slot among those congruent to its
// index, and the oldest proposals are evicted. Slots this batch uses are never
// proposed. With pairs <= min(NEMO_POOL_PAIRS, slots) enough threads always
// have one: h hits exhaust at most h of the classes, and at most pairs - h
// slots are needed. Duplicate routes copy only once.
#define NEMO_POOL_PAIRS 256
__global__ void __launch_bounds__(NEMO_POOL_PAIRS) nemo_route_pool(
    int* ids, int* state, int keys, int slots, int pairs, int base) {
  __shared__ int id[NEMO_POOL_PAIRS];
  __shared__ int slot[NEMO_POOL_PAIRS];
  __shared__ int miss[NEMO_POOL_PAIRS];
  __shared__ uint32_t age[NEMO_POOL_PAIRS];
  __shared__ int victim[NEMO_POOL_PAIRS];
  extern __shared__ uint32_t used[];
  const int t = threadIdx.x;
  const uint32_t clock = static_cast<uint32_t>(state[0]) + 1;
  int* lookup = state + 1;
  int* owner = lookup + keys;
  uint32_t* stamp = reinterpret_cast<uint32_t*>(owner + slots);
  int* misses = owner + 2 * slots;
  for (int i = t; i < (slots + 31) / 32; i += NEMO_POOL_PAIRS) used[i] = 0;
  id[t] = t < pairs ? ids[t] : -1;
  __syncthreads();
  int first = t;
  if (t < pairs) {
    for (int j = 0; j < t; ++j) {
      if (id[j] == id[t]) { first = j; break; }
    }
  }
  const bool leads = t < pairs && first == t;
  const int found = leads ? lookup[base + id[t]] : 0;
  if (found) {
    stamp[found - 1] = clock;
    atomicOr(&used[(found - 1) >> 5], 1u << ((found - 1) & 31));
  }
  slot[t] = found;
  miss[t] = leads && !found;
  __syncthreads();
  uint32_t oldest = 0;
  int candidate = -1;
  for (int i = t; i < slots; i += NEMO_POOL_PAIRS) {
    if ((used[i >> 5] >> (i & 31)) & 1u) continue;
    const uint32_t a = clock - stamp[i];
    if (candidate < 0 || a > oldest) { oldest = a; candidate = i; }
  }
  age[t] = oldest;
  victim[t] = -1;
  __syncthreads();
  if (candidate >= 0) {
    int rank = 0;
    for (int j = 0; j < NEMO_POOL_PAIRS; ++j) rank += age[j] > oldest || (age[j] == oldest && j < t);
    victim[rank] = candidate;
  }
  __syncthreads();
  if (miss[t]) {
    int rank = 0;
    for (int j = 0; j < t; ++j) rank += miss[j];
    const int taken = victim[rank];
    const int key = base + id[t];
    if (owner[taken]) lookup[owner[taken] - 1] = 0;
    owner[taken] = key + 1;
    lookup[key] = taken + 1;
    stamp[taken] = clock;
    slot[t] = taken + 1;
  }
  __syncthreads();
  if (t < pairs) {
    ids[t] = slot[first] - 1;
    misses[t] = miss[t] ? id[t] : -1;
  }
  if (t == 0) state[0] = static_cast<int>(clock);
}

// Large batches sort by expert and read each expert once. Send chunks whose
// expert has a slot to the pool and the others to the bank in host memory.
__global__ void nemo_split_chunks_kernel(const int* chunk_expert, const int* chunk_count,
    const int* lookup, int* pooled, int* host) {
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < chunk_count[0]; c += gridDim.x * blockDim.x) {
    const int expert = chunk_expert[c];
    const int slot = lookup[expert];
    pooled[c] = slot - 1;
    host[c] = slot ? -1 : expert;
  }
}

// Four groups keep a PCIe 4.0 x8 link full. More only park waves on host reads
// and take their slots from work running beside the copy.
constexpr int kNemoCopyGroups = 4;

// `columns`: the second matrices lie in the order of the CPU's kernels,
// [strip][part of 128 rows][column][64 bytes]. Row 64 m + 8 j + i of a part is
// nibble j of 32-bit word i of half m (kernels/host_x86/mxfp4_experts.cpp).
// The slots keep [strip][row][16 bytes].
__global__ void nemo_promote_experts(const int* ids, const int* misses,
    const uint4* w1, const uint4* s1, const uint4* w2, const uint4* s2,
    uint4* dest, int slots, int vectors, int pairs, int columns) {
  __shared__ uint32_t block[2][512];
  const int scales = vectors / 16;
  const int64_t plane = static_cast<int64_t>(vectors + scales) * slots;
  const int64_t weights = static_cast<int64_t>(vectors) * slots;
  const int half = threadIdx.x >> 7, r = threadIdx.x & 127;
  for (int pair = 0; pair < pairs; ++pair) {
    const int src = misses[pair];
    if (src < 0) continue;
    const int dst = ids[pair];
    for (int g = blockIdx.x * 256; g < vectors; g += gridDim.x * 256) {
      const int i = g + threadIdx.x;
      if (i >= vectors) break;  // never with columns
      const int64_t from = static_cast<int64_t>(src) * vectors + i;
      const int64_t to = static_cast<int64_t>(dst) * vectors + i;
      const uint4 second = w2[from];
      dest[to] = w1[from];
      if (i < scales) {
        dest[weights + dst * scales + i] = s1[src * scales + i];
        dest[plane + weights + dst * scales + i] = s2[src * scales + i];
      }
      if (!columns) {
        dest[plane + to] = second;
        continue;
      }
      __builtin_memcpy(&block[half][r * 4], &second, 16);
      __syncthreads();
      const int word = (r >> 6) * 8 + (r & 7), shift = (r >> 3 & 7) * 4;
      uint32_t out[4] = {};
#pragma unroll
      for (int c = 0; c < 32; ++c) out[c >> 3] |= (block[half][c * 16 + word] >> shift & 15u) << ((c & 7) * 4);
      dest[plane + to] = make_uint4(out[0], out[1], out[2], out[3]);
      __syncthreads();
    }
  }
}

extern "C" int hipengine_nemo_promote(int* ids, int* state, const uint4* w1,
    const uint4* s1, const uint4* w2, const uint4* s2, uint4* dest,
    int keys, int slots, int pairs, int vectors, int base, int columns, hipStream_t stream) {
  const int words = (slots + 31) / 32;
  if (!ids || !state || !w1 || !s1 || !w2 || !s2 || !dest || pairs < 1 ||
      pairs > slots || pairs > NEMO_POOL_PAIRS || base < 0 || base >= keys ||
      words > 4096 || vectors <= 0 || vectors % (columns ? 256 : 16)) return hipErrorInvalidValue;
  nemo_route_pool<<<1, NEMO_POOL_PAIRS, words * sizeof(uint32_t), stream>>>(
      ids, state, keys, slots, pairs, base);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  nemo_promote_experts<<<kNemoCopyGroups, 256, 0, stream>>>(
      ids, state + 1 + keys + 2 * slots, w1, s1, w2, s2, dest, slots, vectors, pairs, columns);
  return hipGetLastError();
}

// Mailbox of one block, in coherent host memory. Layout shared with
// kernels/host_x86/mxfp4_experts.cpp: then BF16 latent rows, then FP32 sums.
constexpr int kNemoMailTokens = 8, kNemoMailPairs = kNemoMailTokens * 16;
struct NemoMail {
  uint32_t ready, answered, failed, unused[13];
  int expert[kNemoMailPairs];
  float weight[kNemoMailPairs];
};

// Send a small batch's experts to where their weights are. Those with a slot
// get it in `ids`, the others -1 and a place in the mail. Up to `most` of the
// hottest missing ones are given the slots of colder experts: `copies` lists
// slots, then experts, for a copy beside the next blocks. Until this block
// runs again they count as missing.
__global__ void __launch_bounds__(256) nemo_split_routes(
    int* ids, const float* route_weight, const uint16_t* latent, int* state, NemoMail* mail, int* copies,
    int keys, int slots, int pairs, int tokens, int width, int experts, int base, int most,
    uint32_t sequence, float cooling, float margin, float floor) {
  __shared__ int id[256], slot[256], miss[256], victim[256];
  __shared__ float warm[256], cold[256];
  extern __shared__ uint32_t used[];
  const int t = threadIdx.x;
  const uint32_t clock = static_cast<uint32_t>(state[0]) + 1;
  int* lookup = state + 1;
  int* owner = lookup + keys;
  uint32_t* stamp = reinterpret_cast<uint32_t*>(owner + slots);
  float* heat = reinterpret_cast<float*>(owner + 2 * slots + NEMO_POOL_PAIRS);
  uint32_t* heated = reinterpret_cast<uint32_t*>(heat + keys);
  auto warmth = [&](int key) {
    return heat[key] * __expf(-cooling * static_cast<float>(clock - heated[key]));
  };
  // The copies of this block's last turn have landed.
  for (int i = t; i < experts; i += 256) {
    const int l = lookup[base + i];
    if (l < 0) lookup[base + i] = -l;
  }
  for (int i = t; i < (slots + 31) / 32; i += 256) used[i] = 0;
  id[t] = t < pairs ? ids[t] : -1;
  __atomic_thread_fence(__ATOMIC_RELEASE);
  __syncthreads();
  int first = t;
  for (int j = 0; j < t && t < pairs; ++j) {
    if (id[j] == id[t]) { first = j; break; }
  }
  const bool leads = t < pairs && first == t;
  const int found = leads ? lookup[base + id[t]] : 0;
  float mine = -1.0f;
  if (leads) {
    const int key = base + id[t];
    mine = warmth(key) + 1.0f;
    heat[key] = mine;
    heated[key] = clock;
  }
  if (found > 0) {
    stamp[found - 1] = clock;
    atomicOr(&used[(found - 1) >> 5], 1u << ((found - 1) & 31));
  }
  slot[t] = found;
  miss[t] = leads && found <= 0;
  warm[t] = miss[t] ? mine : -1.0f;
  __syncthreads();
  if (most > 0) {
    // Each thread offers its coldest slot, and the coldest offers are taken.
    float least = INFINITY;
    int candidate = -1;
    for (int i = t; i < slots; i += 256) {
      if ((used[i >> 5] >> (i & 31)) & 1u) continue;
      const int key = owner[i] - 1;
      if (key >= 0 && lookup[key] < 0) continue;  // still being filled
      const float h = key < 0 ? -1.0f : warmth(key);
      if (h < least) { least = h; candidate = i; }
    }
    cold[t] = least;
    victim[t] = candidate;
    __syncthreads();
    int wanted = 0, offered = 0;
    for (int j = 0; j < 256; ++j) {
      wanted += warm[j] > warm[t] || (warm[j] == warm[t] && j < t);
      offered += cold[j] < cold[t] || (cold[j] == cold[t] && j < t);
    }
    __shared__ int by_cold[16], by_warm[16];
    if (wanted < most) by_warm[wanted] = miss[t] ? t : -1;
    if (offered < most) by_cold[offered] = candidate < 0 ? -1 : t;
    __syncthreads();
    if (t < most) {
      const int w = by_warm[t], c = by_cold[t];
      int to = -1, from = -1;
      if (w >= 0 && c >= 0 && (cold[c] < 0.0f || warm[w] > margin * cold[c] + floor)) {
        const int key = base + id[w];
        to = victim[c];
        from = id[w];
        if (owner[to]) lookup[owner[to] - 1] = 0;
        owner[to] = key + 1;
        stamp[to] = clock;
        lookup[key] = -(to + 1);
      }
      copies[t] = to;
      copies[most + t] = from;
    }
  }
  if (t < pairs) {
    const int at = slot[first] > 0 ? slot[first] - 1 : -1;
    ids[t] = at;
    mail->expert[t] = at < 0 ? id[t] : -1;
    mail->weight[t] = route_weight[t];
  }
  const uint4* rows = reinterpret_cast<const uint4*>(latent);
  uint4* to = reinterpret_cast<uint4*>(mail + 1);
  for (int i = t; i < tokens * width / 8; i += 256) to[i] = rows[i];
  // Every wave's own writes have to arrive before the number that announces them.
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  __syncthreads();
  if (t == 0) {
    state[0] = static_cast<int>(clock);
    __atomic_store_n(&mail->ready, sequence, __ATOMIC_RELEASE);
  }
}

// The copies of every block have landed: readers that do not know about them may follow.
__global__ void nemo_settle_lookup(int* state, int keys) {
  for (int i = blockIdx.x * 256 + threadIdx.x; i < keys; i += gridDim.x * 256)
    if (state[1 + i] < 0) state[1 + i] = -state[1 + i];
}

// nemochonk_grouped_reduce_rms_norm_bf16_kernel for sums that come from both
// processors, added in the same order.
__global__ void __launch_bounds__(256) nemo_join_experts(
    const float* accum, const int* ids, NemoMail* mail, const float* weight, uint16_t* out,
    int top_k, int width, uint32_t sequence, float eps) {
  __shared__ float partial[33];
  const int token = blockIdx.x, t = threadIdx.x;
  ids += token * top_k;
  const int64_t base = static_cast<int64_t>(token) * top_k * width;
  bool waits = false;
  for (int s = 0; s < top_k; ++s) waits |= ids[s] < 0;
  // Only constant indices, so that the sums stay in registers. With scratch
  // memory the runtime stops the queue before and after every launch.
  float here[4][16];
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int d = t + n * 256;
#pragma unroll
    for (int s = 0; s < 16; ++s)
      here[n][s] = d < width && s < top_k && ids[s] >= 0 ? accum[base + static_cast<int64_t>(s) * width + d] : 0.0f;
  }
  if (waits) {
    if (t == 0) {
      // An answer takes well under a millisecond. Give up before the driver would.
      const auto start = wall_clock64();
      while (__atomic_load_n(&mail->answered, __ATOMIC_ACQUIRE) != sequence) {
        if (wall_clock64() - start > 150000000ll) {  // 1.5 s at 100 MHz
          __atomic_store_n(&mail->failed, 1u, __ATOMIC_RELEASE);
          break;
        }
      }
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const float* sums = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(mail + 1) + static_cast<int64_t>(kNemoMailTokens) * width * 2) + base;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int d = t + n * 256;
#pragma unroll
      for (int s = 0; s < 16; ++s)
        if (d < width && s < top_k && ids[s] < 0) here[n][s] = sums[static_cast<int64_t>(s) * width + d];
    }
  }
  float vals[4], squares = 0.0f;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 16; ++s)
      if (s < top_k) sum += here[n][s];
    vals[n] = bf16_round(sum);
  }
#pragma unroll
  for (int n = 0; n < 4; ++n)
    if (t + n * 256 < width) squares += vals[n] * vals[n];
  const float inv = rsqrtf(block_sum(squares, partial) / static_cast<float>(width) + eps);
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int d = t + n * 256;
    if (d < width) out[static_cast<int64_t>(token) * width + d] = f32_to_bf16(vals[n] * inv * weight[d]);
  }
}

// Sums of a prompt's pairs from the CPU, to where the GPU's own are.
__global__ void nemo_await_sums(NemoMail* mail, uint32_t sequence) {
  const auto start = wall_clock64();
  while (__atomic_load_n(&mail->answered, __ATOMIC_ACQUIRE) != sequence) {
    if (wall_clock64() - start > 150000000ll) {
      __atomic_store_n(&mail->failed, 1u, __ATOMIC_RELEASE);
      return;
    }
  }
}

__global__ void nemo_place_sums(const float* sums, const int* place, float* accum, int width) {
  const int64_t from = static_cast<int64_t>(blockIdx.x) * width, to = static_cast<int64_t>(place[blockIdx.x]) * width;
  for (int d = threadIdx.x * 4; d < width; d += blockDim.x * 4)
    *reinterpret_cast<float4*>(accum + to + d) = *reinterpret_cast<const float4*>(sums + from + d);
}

extern "C" int hipengine_nemo_place_sums(void* mail, const float* sums, const int* place, float* accum,
    int pairs, int width, int sequence, hipStream_t stream) {
  if (!mail || !sums || !place || !accum || pairs < 1 || width < 4 || width % 4) return hipErrorInvalidValue;
  nemo_await_sums<<<1, 1, 0, stream>>>(static_cast<NemoMail*>(mail), static_cast<uint32_t>(sequence));
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  nemo_place_sums<<<pairs, 64, 0, stream>>>(sums, place, accum, width);
  return hipGetLastError();
}

extern "C" int hipengine_nemo_split_routes(int* ids, const float* weights, const uint16_t* latent,
    int* state, void* mail, int* copies, int keys, int slots, int pairs, int tokens, int width,
    int experts, int base, int most, int sequence, float cooling, float margin, float floor, hipStream_t stream) {
  const int words = (slots + 31) / 32;
  if (!ids || !weights || !latent || !state || !mail || !copies || slots < 1 || pairs < 1 || pairs > kNemoMailPairs ||
      tokens < 1 || tokens > kNemoMailTokens || width % 8 || experts < 1 || base < 0 || base + experts > keys ||
      most < 0 || most > 16 || words > 4096) return hipErrorInvalidValue;
  nemo_split_routes<<<1, 256, words * sizeof(uint32_t), stream>>>(
      ids, weights, latent, state, static_cast<NemoMail*>(mail), copies, keys, slots, pairs, tokens, width,
      experts, base, most, static_cast<uint32_t>(sequence), cooling, margin, floor);
  return hipGetLastError();
}

extern "C" int hipengine_nemo_settle_lookup(int* state, int keys, hipStream_t stream) {
  if (!state || keys < 1) return hipErrorInvalidValue;
  nemo_settle_lookup<<<(keys + 255) / 256, 256, 0, stream>>>(state, keys);
  return hipGetLastError();
}

extern "C" int hipengine_nemo_join_experts(const float* accum, const int* ids, void* mail,
    const float* weight, uint16_t* out, int tokens, int top_k, int width, int sequence, float eps, hipStream_t stream) {
  if (!accum || !ids || !mail || !weight || !out || tokens < 1 || tokens > kNemoMailTokens ||
      top_k < 1 || top_k > 16 || width < 1 || width > 1024) return hipErrorInvalidValue;
  nemo_join_experts<<<tokens, 256, 0, stream>>>(accum, ids, static_cast<NemoMail*>(mail), weight, out,
      top_k, width, static_cast<uint32_t>(sequence), eps);
  return hipGetLastError();
}

// Copy experts src[i] of a bank into slots dst[i], both below zero to skip.
extern "C" int hipengine_nemo_copy_experts(const int* dst, const int* src, const uint4* w1,
    const uint4* s1, const uint4* w2, const uint4* s2, uint4* dest,
    int slots, int pairs, int vectors, int columns, hipStream_t stream) {
  if (!dst || !src || !w1 || !s1 || !w2 || !s2 || !dest || slots < 1 || pairs < 1 ||
      pairs > slots || vectors <= 0 || vectors % (columns ? 256 : 16)) return hipErrorInvalidValue;
  nemo_promote_experts<<<kNemoCopyGroups, 256, 0, stream>>>(
      dst, src, w1, s1, w2, s2, dest, slots, vectors, pairs, columns);
  return hipGetLastError();
}

extern "C" int hipengine_nemo_split_chunks(const int* chunk_expert, const int* chunk_count,
    const int* lookup, int* pooled, int* host, int max_chunks, hipStream_t stream) {
  if (!chunk_expert || !chunk_count || !lookup || !pooled || !host || max_chunks < 1)
    return hipErrorInvalidValue;
  nemo_split_chunks_kernel<<<(max_chunks + 255) / 256, 256, 0, stream>>>(
      chunk_expert, chunk_count, lookup, pooled, host);
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_sorted_mxfp4_panel_relu2(
    const uint16_t* routed_in,
    const uint8_t* w,
    const uint8_t* scale,
    const int32_t* sorted_tokens,
    const int32_t* chunk_expert,
    const int32_t* chunk_start,
    const int32_t* chunk_rows,
    const int32_t* chunk_count,
    const uint16_t* activation,
    uint16_t* pair_hidden,
    int k,
    int n,
    int slots,
    int max_chunks,
    hipStream_t stream) {
  if (!routed_in || !w || !scale || !sorted_tokens || !chunk_expert ||
      !chunk_start || !chunk_rows || !chunk_count || !activation ||
      !pair_hidden || k <= 0 || n <= 0 || max_chunks <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned>((n + 127) / 128),
                  static_cast<unsigned>(max_chunks), 1);
  nemochonk_moe_panel128_w1_kernel<<<grid, 128, 0, stream>>>(
      routed_in, w, scale, sorted_tokens, activation, chunk_expert,
      chunk_start, chunk_rows, chunk_count, pair_hidden, k, n, slots);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_sorted_mxfp4_panel_accum(
    const uint16_t* pair_hidden,
    const uint8_t* w,
    const uint8_t* scale,
    const int32_t* sorted_orig,
    const float* sorted_weights,
    const int32_t* chunk_expert,
    const int32_t* chunk_start,
    const int32_t* chunk_rows,
    const int32_t* chunk_count,
    float* pair_accum,
    int k,
    int n,
    int slots,
    int max_chunks,
    hipStream_t stream) {
  if (!pair_hidden || !w || !scale || !sorted_orig || !sorted_weights ||
      !chunk_expert || !chunk_start || !chunk_rows || !chunk_count ||
      !pair_accum || k <= 0 || n <= 0 || max_chunks <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned>((n + 383) / 384),
                  static_cast<unsigned>(max_chunks), 1);
  nemochonk_moe_panel_kernel<true, 384><<<grid, 384, 0, stream>>>(
      pair_hidden, w, scale, nullptr, sorted_orig, sorted_weights, nullptr,
      chunk_expert, chunk_start, chunk_rows, chunk_count, nullptr,
      pair_accum, k, n, slots);
  return static_cast<int>(hipGetLastError());
}

__global__ void nemochonk_grouped_reduce_f32_to_bf16_kernel(const float* accum, uint16_t* out,
                                                            int tokens, int top_k, int width) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  uint16_t* orow = out + static_cast<int64_t>(t) * width;
  for (int d = tid; d < width; d += blockDim.x) {
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) {
      sum += accum[(static_cast<int64_t>(t) * top_k + s) * width + d];
    }
    orow[d] = f32_to_bf16(sum);
  }
}

__global__ void nemochonk_grouped_reduce_rms_norm_bf16_kernel(
    const float* accum, const float* weight, uint16_t* out, int tokens, int top_k,
    int width, float eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float partial[33];
  const int64_t base = static_cast<int64_t>(t) * top_k * width;
  float vals[4];
  int slot = 0;
  for (int d = tid; d < width; d += blockDim.x, ++slot) {
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) {
      sum += accum[base + static_cast<int64_t>(s) * width + d];
    }
    vals[slot] = bf16_to_f32(f32_to_bf16(sum));
  }
  float square_sum = 0.0f;
  slot = 0;
  for (int d = tid; d < width; d += blockDim.x, ++slot) {
    const float v = vals[slot];
    square_sum += v * v;
  }
  const float variance = block_sum(square_sum, partial) / static_cast<float>(width);
  const float inv = rsqrtf(variance + eps);
  uint16_t* orow = out + static_cast<int64_t>(t) * width;
  slot = 0;
  for (int d = tid; d < width; d += blockDim.x, ++slot) {
    orow[d] = f32_to_bf16(vals[slot] * inv * weight[d]);
  }
}


// ---------------------------------------------------------------------------
// Exact greedy LM-head screening
// ---------------------------------------------------------------------------
// The coarse table approximates the BF16 output head with G32 signed Q5
// codes (per-32 BF16 scales) and a residual radius bounds the difference
// from the BF16 head; every candidate whose upper bound cannot beat an exact
// seed score is skipped.  Survivors are rescored with the same 256-thread
// FMA and LDS reduction order as dense_gemv_bf16_f32_out, so the selected
// token matches the full BF16 head exactly.
__global__ void __launch_bounds__(384) nemochonk_screen_pack_kernel(
    const uint16_t* __restrict__ weight,
    uint8_t* __restrict__ codes,
    uint16_t* __restrict__ scales,
    float* __restrict__ radius,
    int vocab,
    int hidden) {
  const int row = blockIdx.x;
  if (row >= vocab) return;
  const int tid = threadIdx.x;
  const int group = tid >> 2;
  const int chunk = tid & 3;
  const int groups = hidden >> 5;
  const uint16_t* wrow = weight + static_cast<size_t>(row) * hidden;
  uint8_t* row_codes = codes + static_cast<size_t>(row) * (hidden * 5 / 8);
  float peak = 0.0f;
  if (group < groups) {
    const uint4 raw = *reinterpret_cast<const uint4*>(
        wrow + group * 32 + chunk * 8);
    const uint16_t words[8] = {
        static_cast<uint16_t>(raw.x),
        static_cast<uint16_t>(raw.x >> 16),
        static_cast<uint16_t>(raw.y),
        static_cast<uint16_t>(raw.y >> 16),
        static_cast<uint16_t>(raw.z),
        static_cast<uint16_t>(raw.z >> 16),
        static_cast<uint16_t>(raw.w),
        static_cast<uint16_t>(raw.w >> 16),
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      peak = fmaxf(peak, fabsf(bf16_to_f32(words[j])));
    }
  }
  peak = fmaxf(peak, __shfl_xor(peak, 1, 32));
  peak = fmaxf(peak, __shfl_xor(peak, 2, 32));
  const uint16_t scale_bits = group < groups ? f32_to_bf16(peak / 15.0f) : 0;
  const float scale = bf16_to_f32(scale_bits);
  float ee = 0.0f;
  float ww = 0.0f;
  if (group < groups) {
    const uint4 raw = *reinterpret_cast<const uint4*>(
        wrow + group * 32 + chunk * 8);
    const uint16_t words[8] = {
        static_cast<uint16_t>(raw.x),
        static_cast<uint16_t>(raw.x >> 16),
        static_cast<uint16_t>(raw.y),
        static_cast<uint16_t>(raw.y >> 16),
        static_cast<uint16_t>(raw.z),
        static_cast<uint16_t>(raw.z >> 16),
        static_cast<uint16_t>(raw.w),
        static_cast<uint16_t>(raw.w >> 16),
    };
    uint32_t low = 0;
    uint32_t high = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = bf16_to_f32(words[j]);
      const int q = scale != 0.0f
          ? static_cast<int>(fminf(15.0f, fmaxf(-15.0f, rintf(w / scale))))
          : 0;
      const uint32_t code = static_cast<uint32_t>(q) & 31u;
      low |= (code & 15u) << (4 * j);
      high |= ((code >> 4) & 1u) << j;
      const float dq = static_cast<float>(q) * scale;
      const float err = w - dq;
      ee += err * err;
      ww += w * w;
    }
    uint8_t* group_codes = row_codes + group * 20;
    *reinterpret_cast<uint32_t*>(group_codes + chunk * 4) = low;
    group_codes[16 + chunk] = static_cast<uint8_t>(high);
    if (chunk == 0) {
      scales[static_cast<size_t>(row) * groups + group] = scale_bits;
    }
  }
  __shared__ float sval[512];
  __shared__ float swe[512];
  sval[tid] = ee;
  swe[tid] = ww;
  __syncthreads();
  for (int s = 256; s > 0; s >>= 1) {
    if (tid < s) {
      const int other = tid + s;
      if (other < 384) {
        sval[tid] += sval[other];
        swe[tid] += swe[other];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    const float te = sval[0];
    const float tw = swe[0];
    radius[row] = (!isfinite(te) || !isfinite(tw))
        ? INFINITY
        : 1.002f * sqrtf(te) + 0.002f * sqrtf(tw);
  }
}

template <int Rows, int V>
__global__ void nemochonk_screen_coarse_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    float* __restrict__ coarse,
    int rows,
    int hidden,
    int vocab) {
  const int v0 = blockIdx.x * V;
  if (v0 >= vocab) return;
  const int tid = threadIdx.x;
  const int row_base = blockIdx.y * Rows;
  const int groups = hidden >> 5;
  const size_t row_bytes = static_cast<size_t>(hidden) * 5 / 8;
  const uint8_t* crow[V];
  const uint16_t* srow[V];
#pragma unroll
  for (int vv = 0; vv < V; ++vv) {
    const int v = v0 + vv;
    if (v < vocab) {
      crow[vv] = codes + static_cast<size_t>(v) * row_bytes;
      srow[vv] = scales + static_cast<size_t>(v) * groups;
    } else {
      crow[vv] = nullptr;
      srow[vv] = nullptr;
    }
  }
  float acc[Rows][V];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int vv = 0; vv < V; ++vv) acc[r][vv] = 0.0f;
  }
  const int vec_stride = 128 * 8;
  const int main_end = (hidden / vec_stride) * vec_stride;
  for (int k = tid * 8; k < main_end; k += vec_stride) {
    uint16_t xv[Rows][8];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const uint16_t* xp =
          x + static_cast<size_t>(row_base + r) * hidden + k;
      __builtin_memcpy(xv[r], xp, sizeof(xv[r]));
    }
    const int g = k >> 5;
    const int chunk = (k >> 3) & 3;
#pragma unroll
    for (int vv = 0; vv < V; ++vv) {
      if (crow[vv] == nullptr) continue;
      const uint8_t* group_codes = crow[vv] + g * 20;
      const uint32_t low =
          *reinterpret_cast<const uint32_t*>(group_codes + chunk * 4);
      const uint32_t high = group_codes[16 + chunk];
      const float sc = bf16_to_f32(srow[vv][g]);
      float wv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const unsigned code =
            ((low >> (4 * j)) & 15u) | (((high >> j) & 1u) << 4);
        const int val = static_cast<int>(code ^ 16u) - 16;
        wv[j] = static_cast<float>(val) * sc;
      }
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[r][vv] = fmaf(bf16_to_f32(xv[r][j]), wv[j], acc[r][vv]);
        }
      }
    }
  }
  for (int k = main_end + tid; k < hidden; k += 128) {
    uint16_t xv[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      xv[r] = x[static_cast<size_t>(row_base + r) * hidden + k];
    }
    const int g = k >> 5;
    const int chunk = (k >> 3) & 3;
    const int elem = k & 7;
#pragma unroll
    for (int vv = 0; vv < V; ++vv) {
      if (crow[vv] == nullptr) continue;
      const uint8_t* group_codes = crow[vv] + g * 20;
      const uint32_t low =
          *reinterpret_cast<const uint32_t*>(group_codes + chunk * 4);
      const uint32_t high = group_codes[16 + chunk];
      const unsigned code =
          ((low >> (4 * elem)) & 15u) | (((high >> elem) & 1u) << 4);
      const int val = static_cast<int>(code ^ 16u) - 16;
      const float wv = static_cast<float>(val) * bf16_to_f32(srow[vv][g]);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        acc[r][vv] = fmaf(bf16_to_f32(xv[r]), wv, acc[r][vv]);
      }
    }
  }
  __shared__ float sdata[Rows][V][128];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int vv = 0; vv < V; ++vv) sdata[r][vv][tid] = acc[r][vv];
  }
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int vv = 0; vv < V; ++vv) {
          sdata[r][vv][tid] += sdata[r][vv][tid + s];
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int vv = 0; vv < V; ++vv) {
        const int v = v0 + vv;
        if (v < vocab) {
          coarse[static_cast<size_t>(row_base + r) * vocab + v] =
              sdata[r][vv][0];
        }
      }
    }
  }
}

__global__ void nemochonk_screen_seed_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const float* __restrict__ coarse,
    float* __restrict__ seed_scores,
    int32_t* __restrict__ seed_ids,
    int rows,
    int hidden,
    int vocab,
    int shards) {
  const int row = blockIdx.y;
  const int shard = blockIdx.x;
  const int tid = threadIdx.x;
  const int begin = static_cast<int>(
      (static_cast<long long>(shard) * vocab) / shards);
  const int end = static_cast<int>(
      (static_cast<long long>(shard + 1) * vocab) / shards);
  __shared__ float sval[256];
  __shared__ int32_t sid[256];
  float best = -INFINITY;
  int32_t best_id = INT32_MAX;
  auto consume_seed = [&](int64_t i, float value) {
    const int32_t index = static_cast<int32_t>(i);
    if (value > best || (value == best && index < best_id)) {
      best = value;
      best_id = index;
    }
  };
  scan_strided4(
      coarse + static_cast<size_t>(row) * vocab, begin + tid, end, 256, consume_seed);
  sval[tid] = best;
  sid[tid] = best_id;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sval[tid + s];
      const int32_t oi = sid[tid + s];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sid[tid])) {
        sval[tid] = ov;
        sid[tid] = oi;
      }
    }
    __syncthreads();
  }
  const int seed = sid[0];
  if (seed < 0 || seed >= vocab) {
    if (tid == 0) {
      seed_scores[static_cast<size_t>(row) * shards + shard] = -INFINITY;
      seed_ids[static_cast<size_t>(row) * shards + shard] = -1;
    }
    return;
  }
  const uint16_t* xp = x + static_cast<size_t>(row) * hidden;
  const uint16_t* wp = weight + static_cast<size_t>(seed) * hidden;
  float acc = 0.0f;
  const int vec_stride = 256 * 8;
  const int main_end = (hidden / vec_stride) * vec_stride;
  for (int k = tid * 8; k < main_end; k += vec_stride) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc = fmaf(bf16_to_f32(xp[k + j]), bf16_to_f32(wp[k + j]), acc);
    }
  }
  for (int k = main_end + tid; k < hidden; k += 256) {
    acc = fmaf(bf16_to_f32(xp[k]), bf16_to_f32(wp[k]), acc);
  }
  sval[tid] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    seed_scores[static_cast<size_t>(row) * shards + shard] = sval[0];
    seed_ids[static_cast<size_t>(row) * shards + shard] = seed;
  }
}

__global__ void nemochonk_screen_prepare_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ seed_scores,
    const int32_t* __restrict__ seed_ids,
    float* __restrict__ cutoff,
    int32_t* __restrict__ seed_best,
    int rows,
    int hidden,
    int shards) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ double dval[256];
  __shared__ float sval[256];
  __shared__ int32_t sid[256];
  const uint16_t* xp = x + static_cast<size_t>(row) * hidden;
  double norm = 0.0;
  for (int k = tid; k < hidden; k += 256) {
    const float value = bf16_to_f32(xp[k]);
    norm += static_cast<double>(value) * static_cast<double>(value);
  }
  dval[tid] = norm;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) dval[tid] += dval[tid + s];
    __syncthreads();
  }
  float peak = -INFINITY;
  int32_t best_id = INT32_MAX;
  for (int s = tid; s < shards; s += 256) {
    const float value = seed_scores[static_cast<size_t>(row) * shards + s];
    const int32_t id = seed_ids[static_cast<size_t>(row) * shards + s];
    if (value > peak || (value == peak && id < best_id)) {
      peak = value;
      best_id = id;
    }
  }
  sval[tid] = peak;
  sid[tid] = best_id;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sval[tid + s];
      const int32_t oi = sid[tid + s];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sid[tid])) {
        sval[tid] = ov;
        sid[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    cutoff[row * 2] = sval[0];
    cutoff[row * 2 + 1] = static_cast<float>(sqrt(dval[0]) * 1.0005);
    seed_best[row] = sid[0];
  }
}

__global__ void nemochonk_screen_rescore_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const float* __restrict__ radius,
    const float* __restrict__ coarse,
    const float* __restrict__ cutoff,
    const int32_t* __restrict__ seed_best,
    int32_t* __restrict__ survivors,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_values,
    int rows,
    int hidden,
    int vocab) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float sdata[1024];
  __shared__ int count;
  const float peak = cutoff[row * 2];
  const float norm = cutoff[row * 2 + 1];
  float best = peak;
  int32_t best_id = seed_best[row];
  const uint16_t* xp = x + static_cast<size_t>(row) * hidden;
  const float* crow = coarse + static_cast<size_t>(row) * vocab;
  int32_t* srow = survivors + static_cast<size_t>(row) * vocab;
  if (tid == 0) count = 0;
  __syncthreads();
  for (int id = tid; id < vocab; id += 1024) {
    const double upper =
        static_cast<double>(crow[id]) +
        static_cast<double>(norm) * static_cast<double>(radius[id]);
    if (!(upper < static_cast<double>(peak))) {
      const int pos = atomicAdd(&count, 1);
      srow[pos] = id;
    }
  }
  __syncthreads();
  const int n = count;
  for (int j = 0; j < n; ++j) {
    const int sid = srow[j];
    const uint16_t* wp = weight + static_cast<size_t>(sid) * hidden;
    float acc = 0.0f;
    const int vec_stride = 1024 * 8;
    const int main_end = (hidden / vec_stride) * vec_stride;
    for (int k = tid * 8; k < main_end; k += vec_stride) {
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        acc = fmaf(bf16_to_f32(xp[k + q]), bf16_to_f32(wp[k + q]), acc);
      }
    }
    for (int k = main_end + tid; k < hidden; k += 1024) {
      acc = fmaf(bf16_to_f32(xp[k]), bf16_to_f32(wp[k]), acc);
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
      if (tid < s) sdata[tid] += sdata[tid + s];
      __syncthreads();
    }
    if (tid == 0) {
      const float value = sdata[0];
      if (value > best || (value == best && sid < best_id)) {
        best = value;
        best_id = sid;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_ids[row] = best_id;
    if (out_values != nullptr) out_values[row] = best;
  }
}

extern "C" int hipengine_nemochonk_lm_head_screen_pack(
    const uint16_t* weight, uint8_t* codes, uint16_t* scales, float* radius,
    int vocab, int hidden, hipStream_t stream) {
  if (vocab <= 0 || hidden <= 0 || (hidden % 32) != 0 || weight == nullptr ||
      codes == nullptr || scales == nullptr || radius == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(nemochonk_screen_pack_kernel,
                     dim3(static_cast<unsigned>(vocab)), dim3(384), 0,
                     stream, weight, codes, scales, radius, vocab, hidden);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_lm_head_screen_argmax(
    const uint16_t* x, const uint16_t* weight, const uint8_t* codes,
    const uint16_t* scales, const float* radius, float* coarse,
    float* seed_scores, int32_t* seed_ids, float* cutoff,
    int32_t* seed_best, int32_t* survivors, int32_t* out_ids,
    float* out_values, int rows, int hidden, int vocab, hipStream_t stream) {
  if (rows <= 0 || rows > 8 || hidden <= 0 || (hidden % 32) != 0 ||
      vocab <= 0 || x == nullptr || weight == nullptr || codes == nullptr ||
      scales == nullptr || radius == nullptr || coarse == nullptr ||
      seed_scores == nullptr || seed_ids == nullptr || cutoff == nullptr ||
      seed_best == nullptr || survivors == nullptr || out_ids == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int shards = vocab < 64 ? vocab : 64;
#define NEMO_SCREEN_COARSE(R)                                                  \
  hipLaunchKernelGGL(                                                          \
      (nemochonk_screen_coarse_kernel<R, 4>),                                  \
      dim3(static_cast<unsigned>((vocab + 3) / 4)), dim3(128), 0,              \
      stream, x, codes, scales, coarse, rows, hidden, vocab)
  switch (rows) {
    case 1: NEMO_SCREEN_COARSE(1); break;
    case 2: NEMO_SCREEN_COARSE(2); break;
    case 3: NEMO_SCREEN_COARSE(3); break;
    case 4: NEMO_SCREEN_COARSE(4); break;
    case 5: NEMO_SCREEN_COARSE(5); break;
    case 6: NEMO_SCREEN_COARSE(6); break;
    case 7: NEMO_SCREEN_COARSE(7); break;
    default: NEMO_SCREEN_COARSE(8); break;
  }
#undef NEMO_SCREEN_COARSE
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return static_cast<int>(status);
  hipLaunchKernelGGL(
      nemochonk_screen_seed_kernel,
      dim3(static_cast<unsigned>(shards), static_cast<unsigned>(rows)),
      dim3(NEMO_BLOCK), 0, stream, x, weight, coarse, seed_scores, seed_ids,
      rows, hidden, vocab, shards);
  status = hipGetLastError();
  if (status != hipSuccess) return static_cast<int>(status);
  hipLaunchKernelGGL(
      nemochonk_screen_prepare_kernel, dim3(static_cast<unsigned>(rows)),
      dim3(NEMO_BLOCK), 0, stream, x, seed_scores, seed_ids, cutoff, seed_best,
      rows, hidden, shards);
  status = hipGetLastError();
  if (status != hipSuccess) return static_cast<int>(status);
  hipLaunchKernelGGL(
      nemochonk_screen_rescore_kernel, dim3(static_cast<unsigned>(rows)),
      dim3(1024), 0, stream, x, weight, radius, coarse, cutoff, seed_best,
      survivors, out_ids, out_values, rows, hidden, vocab);
  return static_cast<int>(hipGetLastError());
}

// ---------------------------------------------------------------------------
// C ABI launchers
// ---------------------------------------------------------------------------

#define NEMO_LAUNCH_1D(fn, blocks, threads, ...)                                      \
  do {                                                                                \
    hipLaunchKernelGGL(fn, dim3(static_cast<unsigned>(blocks)), dim3(threads), 0,     \
                       stream, __VA_ARGS__);                                          \
    return static_cast<int>(hipGetLastError());                                       \
  } while (0)

#define NEMO_LAUNCH_2D(fn, gx, gy, threads, ...)                                      \
  do {                                                                                \
    hipLaunchKernelGGL(fn, dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), \
                       dim3(threads), 0, stream, __VA_ARGS__);                        \
    return static_cast<int>(hipGetLastError());                                       \
  } while (0)

#define NEMO_LAUNCH_3D(fn, gx, gy, gz, threads, ...)                                  \
  do {                                                                                \
    hipLaunchKernelGGL(fn,                                                           \
                       dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy),     \
                            static_cast<unsigned>(gz)),                               \
                       dim3(threads), 0, stream, __VA_ARGS__);                        \
    return static_cast<int>(hipGetLastError());                                       \
  } while (0)

extern "C" int hipengine_nemochonk_rms_norm_bf16(const uint16_t* x, const float* weight, uint16_t* out, int rows,
                                                 int hidden, float eps, hipStream_t stream) {
  if (rows <= 0 || hidden <= 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_rms_norm_bf16_kernel, rows, NEMO_BLOCK, x, weight, out, rows, hidden, eps);
}

extern "C" int hipengine_nemochonk_group_rms_norm_gated_bf16(const uint16_t* x, const uint16_t* gate,
                                                             const float* weight, uint16_t* out, int rows,
                                                             int heads, int head_dim, int gate_stride,
                                                             float eps, hipStream_t stream) {
  if (rows <= 0 || heads <= 0 || head_dim <= 0 || gate_stride < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_group_rms_norm_gated_bf16_kernel, rows * heads, 64, x, gate, weight, out, rows, heads,
                 head_dim, gate_stride, eps);
}

extern "C" int hipengine_nemochonk_layer_norm_bf16(const uint16_t* x, const float* weight, const float* bias,
                                                   uint16_t* out, int rows, int width, float eps,
                                                   hipStream_t stream) {
  if (rows <= 0 || width <= 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_layer_norm_bf16_kernel, rows, NEMO_BLOCK, x, weight, bias, out, rows, width, eps);
}

extern "C" int hipengine_nemochonk_wide_read_bf16(
    const uint16_t* streams, const float* read_logit, const float* norm_weight, uint16_t* out,
    int rows, int hidden, int stream_count, float eps, const float* shortcut_logit,
    const float* shortcut_norm_weight, uint16_t* shortcut_out, hipStream_t stream) {
  if (rows <= 0 || hidden <= 0 || stream_count <= 0 || stream_count > 8 || streams == nullptr ||
      read_logit == nullptr || norm_weight == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (shortcut_out != nullptr &&
      (shortcut_logit == nullptr || shortcut_norm_weight == nullptr)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if ((hidden & 7) == 0 && hidden <= 8192) {
    int threads = ((hidden >> 3) + 31) & ~31;
    if (threads > 1024) threads = 1024;
    hipLaunchKernelGGL(nemochonk_wide_read_vec8_bf16_kernel,
                       dim3(static_cast<unsigned>(rows), 1, 1),
                       dim3(static_cast<unsigned>(threads), 1, 1), 0, stream, streams,
                       read_logit, norm_weight, out, rows, hidden, stream_count, eps,
                       shortcut_logit, shortcut_norm_weight, shortcut_out);
    return static_cast<int>(hipGetLastError());
  }
  NEMO_LAUNCH_1D(nemochonk_wide_read_bf16_kernel, rows, NEMO_BLOCK, streams, read_logit, norm_weight, out,
                 rows, hidden, stream_count, eps, shortcut_logit, shortcut_norm_weight, shortcut_out);
}

extern "C" int hipengine_nemochonk_wide_write_bf16(
    const uint16_t* streams, const uint16_t* update, const uint16_t* extra_update,
    const float* write_logit, const float* retention_logit, float max_forget, uint16_t* out,
    int rows, int hidden, int stream_count, int has_extra, const float* next_read_logit,
    const float* next_norm_weight, uint16_t* next_normed, const float* next_shortcut_logit,
    const float* next_shortcut_norm_weight, uint16_t* next_shortcut_normed, float eps,
    hipStream_t stream) {
  if (rows <= 0 || hidden <= 0 || stream_count <= 0 || stream_count > 8 || streams == nullptr ||
      update == nullptr || write_logit == nullptr || retention_logit == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (has_extra && extra_update == nullptr) return static_cast<int>(hipErrorInvalidValue);
  if (next_normed != nullptr && (next_read_logit == nullptr || next_norm_weight == nullptr)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (next_shortcut_normed != nullptr) {
    if (next_normed == nullptr || next_shortcut_logit == nullptr ||
        next_shortcut_norm_weight == nullptr) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  }
  if ((hidden & 7) == 0 && hidden <= 8192) {
    int threads = ((hidden >> 3) + 31) & ~31;
    if (threads > 1024) threads = 1024;
    hipLaunchKernelGGL(nemochonk_wide_write_vec8_bf16_kernel,
                       dim3(static_cast<unsigned>(rows), 1, 1),
                       dim3(static_cast<unsigned>(threads), 1, 1), 0, stream, streams, update,
                       extra_update, write_logit, retention_logit, max_forget, out, rows,
                       hidden, stream_count, has_extra, next_read_logit, next_norm_weight,
                       next_normed, next_shortcut_logit, next_shortcut_norm_weight,
                       next_shortcut_normed, eps);
    return static_cast<int>(hipGetLastError());
  }
  NEMO_LAUNCH_1D(nemochonk_wide_write_bf16_kernel, rows, 1024, streams, update, extra_update,
                 write_logit, retention_logit, max_forget, out, rows, hidden, stream_count,
                 has_extra, next_read_logit, next_norm_weight, next_normed,
                 next_shortcut_logit, next_shortcut_norm_weight, next_shortcut_normed, eps);
}

extern "C" int hipengine_nemochonk_clamped_relu2_bf16(const uint16_t* x, uint16_t* out, int64_t count,
                                                      float clamp_scale, hipStream_t stream) {
  if (count < 0) return static_cast<int>(hipErrorInvalidValue);
  const int64_t blocks = (count + NEMO_BLOCK - 1) / NEMO_BLOCK;
  if (blocks == 0) return static_cast<int>(hipSuccess);
  NEMO_LAUNCH_1D(nemochonk_clamped_relu2_bf16_kernel, blocks, NEMO_BLOCK, x, out, count, clamp_scale);
}

extern "C" int hipengine_nemochonk_f32_to_bf16(const float* x, uint16_t* out, int64_t count, hipStream_t stream) {
  if (count < 0) return static_cast<int>(hipErrorInvalidValue);
  const int64_t blocks = (count + NEMO_BLOCK - 1) / NEMO_BLOCK;
  if (blocks == 0) return static_cast<int>(hipSuccess);
  NEMO_LAUNCH_1D(nemochonk_f32_to_bf16_kernel, blocks, NEMO_BLOCK, x, out, count);
}

extern "C" int hipengine_nemochonk_weighted_accum_f32(const uint16_t* x, float* accum, float weight,
                                                      int64_t count, hipStream_t stream) {
  if (count < 0) return static_cast<int>(hipErrorInvalidValue);
  const int64_t blocks = (count + NEMO_BLOCK - 1) / NEMO_BLOCK;
  if (blocks == 0) return static_cast<int>(hipSuccess);
  NEMO_LAUNCH_1D(nemochonk_weighted_accum_f32_kernel, blocks, NEMO_BLOCK, x, accum, weight, count);
}

extern "C" int hipengine_nemochonk_embed_bf16(const uint16_t* table, const int32_t* ids, uint16_t* out,
                                              int tokens, int hidden, hipStream_t stream) {
  if (tokens <= 0 || hidden <= 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_embed_bf16_kernel, tokens, NEMO_BLOCK, table, ids, out, tokens, hidden);
}

extern "C" int hipengine_nemochonk_repeat_streams_bf16(const uint16_t* embed, uint16_t* streams, int tokens,
                                                       int hidden, int stream_count, hipStream_t stream) {
  if (tokens <= 0 || hidden <= 0 || stream_count <= 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_repeat_streams_bf16_kernel, tokens, NEMO_BLOCK, embed, streams, tokens, hidden,
                 stream_count);
}

extern "C" int hipengine_nemochonk_copy_rows_bf16(const uint16_t* src, int64_t src_stride, uint16_t* dst,
                                                  int64_t dst_stride, int tokens, int width, int src_offset,
                                                  hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || src_stride <= 0 || dst_stride <= 0 || src_offset < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_copy_rows_bf16_kernel, tokens, NEMO_BLOCK, src, src_stride, dst, dst_stride, tokens,
                 width, src_offset);
}

extern "C" int hipengine_nemochonk_gdp_restore(uint4* const* table, int layers, int index,
                                               int conv_bytes, int state_bytes, hipStream_t stream) {
  if (table == nullptr || layers <= 0 || index < 0 || conv_bytes <= 0 || state_bytes <= 0 ||
      conv_bytes % 16 || state_bytes % 16) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int conv = conv_bytes / 16, state = state_bytes / 16;
  NEMO_LAUNCH_2D(nemochonk_gdp_restore_kernel,
                 (conv + NEMO_BLOCK - 1) / NEMO_BLOCK + (state + NEMO_BLOCK - 1) / NEMO_BLOCK, layers,
                 NEMO_BLOCK, table, index, conv, state);
}

extern "C" int hipengine_nemochonk_gdp_conv_bf16(const uint16_t* mixed, const uint16_t* conv_weight,
                                                 uint16_t* history, uint16_t* out, int tokens, int conv_dim,
                                                 int kernel_size, int mixed_stride,
                                                 uint16_t* history_snapshots, int snapshot_tokens,
                                                 hipStream_t stream) {
  if (tokens <= 0 || conv_dim <= 0 || kernel_size < 2 || kernel_size > NEMO_CONV_MAX_KERNEL ||
      mixed_stride < conv_dim) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int chunk_tokens = 256;
  const int chunks = (tokens + chunk_tokens - 1) / chunk_tokens;
  if (kernel_size == 4 && history_snapshots == nullptr &&
      (conv_dim % 4) == 0 && (mixed_stride % 4) == 0) {
    const int blocks = (conv_dim / 4 + NEMO_BLOCK - 1) / NEMO_BLOCK;
    hipLaunchKernelGGL(nemochonk_gdp_conv_vec4_bf16_kernel,
                       dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(chunks), 1),
                       dim3(NEMO_BLOCK, 1, 1), 0, stream, mixed, conv_weight, history, out,
                       tokens, conv_dim, mixed_stride, chunk_tokens);
    return static_cast<int>(hipGetLastError());
  }
  const int blocks = (conv_dim + NEMO_BLOCK - 1) / NEMO_BLOCK;
  hipLaunchKernelGGL(nemochonk_gdp_conv_bf16_kernel,
                     dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(chunks), 1),
                     dim3(NEMO_BLOCK, 1, 1), 0, stream, mixed, conv_weight, history, out, tokens,
                     conv_dim, kernel_size, mixed_stride, history_snapshots, snapshot_tokens,
                     chunk_tokens);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_gdp_recurrence_bf16(
    const uint16_t* convolved, const uint16_t* decay_logits, const uint16_t* beta_logits, const float* a_log,
    const float* dt_bias, float* state, uint16_t* out, int tokens, int v_heads, int qk_dim, int v_dim,
    int householder, int decay_stride, int beta_stride, float* state_snapshots, int snapshot_tokens, float decay_min,
    hipStream_t stream) {
  if (tokens <= 0 || v_heads <= 0 || qk_dim <= 0 || qk_dim > NEMO_GDP_MAX_QK || v_dim <= 0 ||
      v_dim > NEMO_GDP_MAX_V || householder <= 0 || decay_stride < v_heads ||
      beta_stride < v_heads * householder) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_gdp_recurrence_bf16_kernel, v_heads, NEMO_GDP_MAX_V, convolved, decay_logits,
                 beta_logits, a_log, dt_bias, state, out, tokens, v_heads, qk_dim, v_dim, householder,
                 decay_stride, beta_stride, state_snapshots, snapshot_tokens, decay_min);
}

extern "C" int hipengine_nemochonk_gdp_recurrence_prefill_bf16(
    const uint16_t* convolved, const uint16_t* decay_logits, const uint16_t* beta_logits,
    const float* a_log, const float* dt_bias, float* state, uint16_t* out, int tokens,
    int v_heads, int qk_dim, int v_dim, int householder, int decay_stride, int beta_stride,
    float* state_snapshots, int snapshot_tokens, float decay_min, hipStream_t stream) {
  if (tokens <= 0 || v_heads <= 0 || qk_dim <= 0 || qk_dim > NEMO_GDP_MAX_QK ||
      v_dim <= 0 || v_dim > NEMO_GDP_MAX_V || householder <= 0 ||
      householder > NEMO_GDP_PREFILL_MAX_HOUSEHOLDER || decay_stride < v_heads ||
      beta_stride < v_heads * householder || convolved == nullptr ||
      decay_logits == nullptr || beta_logits == nullptr || a_log == nullptr ||
      dt_bias == nullptr || state == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (qk_dim == 128 && householder >= 1 && householder <= 6) {
    const int gy = (v_dim + 15) / 16;
#define NEMO_LAUNCH_GDP_ROWSPLIT(H)                                                \
  do {                                                                             \
    hipLaunchKernelGGL(                                                            \
        (nemochonk_gdp_recurrence_prefill_rowsplit_bf16_kernel<H, 8>),             \
        dim3(static_cast<unsigned>(v_heads), static_cast<unsigned>(gy)),           \
        dim3(128), 0, stream, convolved, decay_logits, beta_logits, a_log,         \
        dt_bias, state, out, tokens, v_heads, qk_dim, v_dim, decay_stride,         \
        beta_stride, state_snapshots, snapshot_tokens, decay_min);                            \
    return static_cast<int>(hipGetLastError());                                    \
  } while (0)
    switch (householder) {
      case 1: NEMO_LAUNCH_GDP_ROWSPLIT(1);
      case 2: NEMO_LAUNCH_GDP_ROWSPLIT(2);
      case 3: NEMO_LAUNCH_GDP_ROWSPLIT(3);
      case 4: NEMO_LAUNCH_GDP_ROWSPLIT(4);
      case 5: NEMO_LAUNCH_GDP_ROWSPLIT(5);
      case 6: NEMO_LAUNCH_GDP_ROWSPLIT(6);
    }
#undef NEMO_LAUNCH_GDP_ROWSPLIT
  }
  const int v_groups = (v_dim + NEMO_GDP_PREFILL_WARPS - 1) / NEMO_GDP_PREFILL_WARPS;
  const int elems = (qk_dim + 31) >> 5;
  const int blocks = v_heads * v_groups;
  const int threads = NEMO_GDP_PREFILL_WARPS * NEMO_WAVE;
  if (elems == 4) {
    NEMO_LAUNCH_1D(nemochonk_gdp_recurrence_prefill_bf16_kernel<4>, blocks, threads,
                   convolved, decay_logits, beta_logits, a_log, dt_bias, state, out, tokens,
                   v_heads, qk_dim, v_dim, householder, decay_stride, beta_stride,
                   state_snapshots, snapshot_tokens, decay_min);
  }
  if (elems == 3) {
    NEMO_LAUNCH_1D(nemochonk_gdp_recurrence_prefill_bf16_kernel<3>, blocks, threads,
                   convolved, decay_logits, beta_logits, a_log, dt_bias, state, out, tokens,
                   v_heads, qk_dim, v_dim, householder, decay_stride, beta_stride,
                   state_snapshots, snapshot_tokens, decay_min);
  }
  if (elems == 2) {
    NEMO_LAUNCH_1D(nemochonk_gdp_recurrence_prefill_bf16_kernel<2>, blocks, threads,
                   convolved, decay_logits, beta_logits, a_log, dt_bias, state, out, tokens,
                   v_heads, qk_dim, v_dim, householder, decay_stride, beta_stride,
                   state_snapshots, snapshot_tokens, decay_min);
  }
  if (elems == 1) {
    NEMO_LAUNCH_1D(nemochonk_gdp_recurrence_prefill_bf16_kernel<1>, blocks, threads,
                   convolved, decay_logits, beta_logits, a_log, dt_bias, state, out, tokens,
                   v_heads, qk_dim, v_dim, householder, decay_stride, beta_stride,
                   state_snapshots, snapshot_tokens, decay_min);
  }
  return static_cast<int>(hipErrorInvalidValue);
}

extern "C" int hipengine_nemochonk_mqa_kv_append_bf16(const uint16_t* k, const uint16_t* v, uint16_t* k_cache,
                                                      uint16_t* v_cache, int start_pos, int tokens, int width,
                                                      hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_mqa_kv_append_bf16_kernel, tokens, NEMO_BLOCK, k, v, k_cache, v_cache, start_pos,
                 tokens, width);
}

extern "C" int hipengine_nemochonk_indexer_k_append_bf16(const uint16_t* k, uint16_t* cache, int start_pos,
                                                         int tokens, int width, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_indexer_k_append_bf16_kernel, tokens, NEMO_BLOCK, k, cache, start_pos, tokens, width);
}

extern "C" int hipengine_nemochonk_indexer_score_bf16(const uint16_t* q, const uint16_t* k_cache,
                                                      const uint16_t* weights, float* out, int tokens,
                                                      int start_pos, int n_heads, int head_dim, int capacity,
                                                      float weights_scale, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || n_heads <= 0 || n_heads > 16 || head_dim <= 0 ||
      n_heads * head_dim > 1024 || capacity <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_score_bf16_kernel, tokens, NEMO_BLOCK, q, k_cache, weights, out, tokens,
                 start_pos, n_heads, head_dim, capacity, weights_scale);
}

extern "C" int hipengine_nemochonk_indexer_topk_f32(const float* scores, int32_t* indices, int rows,
                                                     int start_pos, int capacity, int topk,
                                                     hipStream_t stream) {
  if (rows <= 0 || start_pos < 0 || capacity <= 0 || topk <= 0 || scores == nullptr ||
      indices == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_topk_f32_kernel, rows, NEMO_BLOCK, scores, indices, rows,
                 start_pos, capacity, topk);
}

extern "C" int hipengine_nemochonk_argmax_f32(
    const float* logits, int32_t* out, int rows, int vocab_size,
    float* partial_values, int32_t* partial_indices, int splits, hipStream_t stream) {
  if (rows <= 0 || vocab_size <= 0 || logits == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (partial_values == nullptr || partial_indices == nullptr || splits <= 1) {
    NEMO_LAUNCH_1D(nemochonk_argmax_f32_kernel, rows, NEMO_BLOCK, logits, out, rows,
                   vocab_size);
  }
  const int chunk = (vocab_size + splits - 1) / splits;
  if (chunk <= 0 || splits > 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(splits), 1);
  dim3 block(NEMO_BLOCK, 1, 1);
  hipLaunchKernelGGL(nemochonk_argmax_partial_f32_kernel, grid, block, 0, stream,
                     logits, partial_values, partial_indices, rows, vocab_size, splits);
  hipLaunchKernelGGL(nemochonk_argmax_reduce_f32_kernel, dim3(static_cast<unsigned>(rows)),
                     dim3(NEMO_WAVE), 0, stream, partial_values, partial_indices, out,
                     rows, splits);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_prefix_indices_i32(int32_t* indices, int tokens, int start_pos,
                                                      int topk, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || topk <= 0 || indices == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_prefix_indices_i32_kernel, tokens, NEMO_BLOCK, indices, tokens,
                 start_pos, topk);
}

extern "C" int hipengine_nemochonk_mqa_flash_attention_bf16(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* indices, uint16_t* out, int tokens, int start_pos, int num_heads,
    int head_dim, int topk, float scale, int sparse, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 ||
      head_dim > NEMO_HEAD_MAX || (head_dim % 8) != 0 || q == nullptr ||
      k_cache == nullptr || v_cache == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    if (indices == nullptr || topk <= 0 || topk > NEMO_MAX_KEYS) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  } else if (start_pos + tokens > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int head_groups = (num_heads + 7) / 8;
  dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(head_groups), 1);
  dim3 block(NEMO_BLOCK, 1, 1);
  hipLaunchKernelGGL(nemochonk_mqa_flash_attention_bf16_kernel, grid, block, 0, stream,
                     q, k_cache, v_cache, indices, out, tokens, start_pos, num_heads,
                     head_dim, topk, scale, sparse);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_mqa_dense_attention_bf16(const uint16_t* q, const uint16_t* k_cache,
                                                            const uint16_t* v_cache, uint16_t* out, int tokens,
                                                            int start_pos, int num_heads, int head_dim, float scale,
                                                            hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 || head_dim > NEMO_HEAD_MAX ||
      start_pos + tokens > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_dense_attention_bf16_kernel, tokens, num_heads, NEMO_BLOCK, q, k_cache, v_cache,
                 out, tokens, start_pos, num_heads, head_dim, scale);
}

extern "C" int hipengine_nemochonk_mqa_sparse_attention_bf16(const uint16_t* q, const uint16_t* k_cache,
                                                             const uint16_t* v_cache, const int32_t* indices,
                                                             uint16_t* out, int tokens, int num_heads,
                                                             int head_dim, int topk, float scale,
                                                             hipStream_t stream) {
  if (tokens <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > NEMO_HEAD_MAX || topk <= 0 ||
      topk > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_sparse_attention_bf16_kernel, tokens, num_heads, NEMO_BLOCK, q, k_cache, v_cache,
                 indices, out, tokens, num_heads, head_dim, topk, scale);
}

extern "C" int hipengine_nemochonk_mqa_kv_append_fp8(
    const uint16_t* k, const uint16_t* v, uint8_t* k_cache, uint8_t* v_cache,
    float* k_scales, float* v_scales, int start_pos, int tokens, int width,
    int blocks, float scale_floor, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0 || blocks <= 0 || k == nullptr ||
      v == nullptr || k_cache == nullptr || v_cache == nullptr || k_scales == nullptr ||
      v_scales == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_mqa_kv_append_fp8_kernel, tokens, NEMO_BLOCK, k, v, k_cache,
                 v_cache, k_scales, v_scales, start_pos, tokens, width, blocks, scale_floor);
}

extern "C" int hipengine_nemochonk_indexer_k_append_fp8(
    const uint16_t* k, uint8_t* cache, float* scales, int start_pos, int tokens,
    int width, float amax_floor, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0 || k == nullptr || cache == nullptr ||
      scales == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_k_append_fp8_kernel, tokens, NEMO_BLOCK, k, cache,
                 scales, start_pos, tokens, width, amax_floor);
}

extern "C" int hipengine_nemochonk_indexer_k_norm_append_fp8(
    const uint16_t* raw, const float* weight, const float* bias, uint8_t* cache,
    float* scales, int start_pos, int tokens, int width, float eps,
    float amax_floor, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || width > NEMO_HEAD_MAX || start_pos < 0 ||
      raw == nullptr || weight == nullptr || bias == nullptr || cache == nullptr ||
      scales == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_k_norm_append_fp8_kernel, tokens, NEMO_BLOCK, raw,
                 weight, bias, cache, scales, start_pos, tokens, width, eps, amax_floor);
}

extern "C" int hipengine_nemochonk_indexer_score_fp8(
    const uint16_t* q, const uint8_t* k_cache, const float* k_scales,
    const uint16_t* weights, float* out, int tokens, int start_pos, int n_heads,
    int head_dim, int capacity, float weights_scale, float amax_floor,
    hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || n_heads <= 0 || n_heads > 16 || head_dim <= 0 ||
      n_heads * head_dim > 1024 || capacity <= 0 || q == nullptr || k_cache == nullptr ||
      k_scales == nullptr || weights == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_score_fp8_kernel, tokens, NEMO_BLOCK, q, k_cache,
                 k_scales, weights, out, tokens, start_pos, n_heads, head_dim, capacity,
                 weights_scale, amax_floor);
}

extern "C" int hipengine_nemochonk_mqa_flash_attention_fp8(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int start_pos, int num_heads, int head_dim,
    int topk, float scale, int sparse, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 ||
      head_dim > NEMO_HEAD_MAX || (head_dim % 8) != 0 || q == nullptr ||
      k_cache == nullptr || v_cache == nullptr || k_scales == nullptr ||
      v_scales == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    if (indices == nullptr || topk <= 0 || topk > NEMO_MAX_KEYS) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  } else if (start_pos + tokens > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int head_groups = (num_heads + 7) / 8;
  dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(head_groups), 1);
  dim3 block(NEMO_BLOCK, 1, 1);
  hipLaunchKernelGGL(nemochonk_mqa_flash_attention_fp8_kernel, grid, block, 0, stream,
                     q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens,
                     start_pos, num_heads, head_dim, topk, scale, sparse);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_mqa_dense_attention_fp8(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, uint16_t* out, int tokens,
    int start_pos, int num_heads, int head_dim, float scale, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 ||
      head_dim > NEMO_HEAD_MAX || start_pos + tokens > NEMO_MAX_KEYS ||
      q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      k_scales == nullptr || v_scales == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_dense_attention_fp8_kernel, tokens, num_heads, NEMO_BLOCK,
                 q, k_cache, v_cache, k_scales, v_scales, out, tokens, start_pos,
                 num_heads, head_dim, scale);
}

extern "C" int hipengine_nemochonk_mqa_sparse_attention_fp8(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int num_heads, int head_dim, int topk, float scale,
    hipStream_t stream) {
  if (tokens <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > NEMO_HEAD_MAX ||
      topk <= 0 || topk > NEMO_MAX_KEYS || q == nullptr || k_cache == nullptr ||
      v_cache == nullptr || k_scales == nullptr || v_scales == nullptr ||
      indices == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_sparse_attention_fp8_kernel, tokens, num_heads, NEMO_BLOCK,
                 q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens,
                 num_heads, head_dim, topk, scale);
}

extern "C" int hipengine_nemochonk_set_live_i64(int64_t* live_counts, int64_t value,
                                                   hipStream_t stream) {
  if (live_counts == nullptr) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_set_live_i64_kernel, 1, 1, live_counts, value);
}

extern "C" int hipengine_nemochonk_mqa_kv_append_bf16_paged(
    const uint16_t* k, const uint16_t* v, uint16_t* k_cache, uint16_t* v_cache,
    const int32_t* block_table, const int64_t* live_counts, int start_pos,
    int tokens, int width, int block_shift, int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0 || block_shift < 0 ||
      block_shift > 30 || max_blocks <= 0 || k == nullptr || v == nullptr ||
      k_cache == nullptr || v_cache == nullptr || block_table == nullptr ||
      live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_mqa_kv_append_bf16_paged_kernel, tokens, NEMO_BLOCK,
                 k, v, k_cache, v_cache, block_table, live_counts, start_pos,
                 tokens, width, block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_indexer_k_append_bf16_paged(
    const uint16_t* k, uint16_t* cache, const int32_t* block_table,
    const int64_t* live_counts, int start_pos, int tokens, int width,
    int block_shift, int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0 || block_shift < 0 ||
      block_shift > 30 || max_blocks <= 0 || k == nullptr || cache == nullptr ||
      block_table == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_k_append_bf16_paged_kernel, tokens, NEMO_BLOCK,
                 k, cache, block_table, live_counts, start_pos, tokens, width,
                 block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_indexer_score_bf16_paged(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* weights, float* out,
    int tokens, int start_pos, int n_heads, int head_dim, int capacity,
    float weights_scale, const int32_t* block_table, const int64_t* live_counts,
    int block_shift, int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || n_heads <= 0 || n_heads > 16 || head_dim <= 0 ||
      n_heads * head_dim > 1024 || capacity <= 0 || block_shift < 0 ||
      block_shift > 30 || max_blocks <= 0 || q == nullptr || k_cache == nullptr ||
      weights == nullptr || out == nullptr || block_table == nullptr ||
      live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_score_bf16_paged_kernel, tokens, NEMO_BLOCK,
                 q, k_cache, weights, out, tokens, start_pos, n_heads, head_dim,
                 capacity, weights_scale, block_table, live_counts, block_shift,
                 max_blocks);
}

extern "C" int hipengine_nemochonk_mqa_flash_attention_bf16_paged(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* indices, uint16_t* out, int tokens, int start_pos, int num_heads,
    int head_dim, int topk, float scale, int sparse, const int32_t* block_table,
    const int64_t* live_counts, int block_shift, int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 ||
      head_dim > NEMO_HEAD_MAX || (head_dim % 8) != 0 || block_shift < 0 ||
      block_shift > 30 || max_blocks <= 0 || q == nullptr || k_cache == nullptr ||
      v_cache == nullptr || out == nullptr || block_table == nullptr ||
      live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    if (indices == nullptr || topk <= 0 || topk > NEMO_MAX_KEYS) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  } else if (start_pos + tokens > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int head_groups = (num_heads + 7) / 8;
  dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(head_groups), 1);
  dim3 block(NEMO_BLOCK, 1, 1);
  hipLaunchKernelGGL(nemochonk_mqa_flash_attention_bf16_paged_kernel, grid, block, 0, stream,
                     q, k_cache, v_cache, indices, out, tokens, start_pos, num_heads,
                     head_dim, topk, scale, sparse, block_table, live_counts,
                     block_shift, max_blocks);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_mqa_dense_attention_bf16_paged(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache, uint16_t* out,
    int tokens, int start_pos, int num_heads, int head_dim, float scale,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 ||
      head_dim > NEMO_HEAD_MAX || start_pos + tokens > NEMO_MAX_KEYS ||
      block_shift < 0 || block_shift > 30 || max_blocks <= 0 || q == nullptr ||
      k_cache == nullptr || v_cache == nullptr || out == nullptr ||
      block_table == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_dense_attention_bf16_paged_kernel, tokens, num_heads,
                 NEMO_BLOCK, q, k_cache, v_cache, out, tokens, start_pos, num_heads,
                 head_dim, scale, block_table, live_counts, block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_mqa_sparse_attention_bf16_paged(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* indices, uint16_t* out, int tokens, int num_heads, int head_dim,
    int topk, float scale, const int32_t* block_table, const int64_t* live_counts,
    int block_shift, int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > NEMO_HEAD_MAX ||
      topk <= 0 || topk > NEMO_MAX_KEYS || block_shift < 0 || block_shift > 30 ||
      max_blocks <= 0 || q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      indices == nullptr || out == nullptr || block_table == nullptr ||
      live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_sparse_attention_bf16_paged_kernel, tokens, num_heads,
                 NEMO_BLOCK, q, k_cache, v_cache, indices, out, tokens, num_heads,
                 head_dim, topk, scale, block_table, live_counts, block_shift,
                 max_blocks);
}

extern "C" int hipengine_nemochonk_mqa_kv_append_fp8_paged(
    const uint16_t* k, const uint16_t* v, uint8_t* k_cache, uint8_t* v_cache,
    float* k_scales, float* v_scales, const int32_t* block_table,
    const int64_t* live_counts, int start_pos, int tokens, int width,
    int blocks, float scale_floor, int block_shift, int max_blocks,
    hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0 || blocks <= 0 ||
      block_shift < 0 || block_shift > 30 || max_blocks <= 0 || k == nullptr ||
      v == nullptr || k_cache == nullptr || v_cache == nullptr ||
      k_scales == nullptr || v_scales == nullptr || block_table == nullptr ||
      live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_mqa_kv_append_fp8_paged_kernel, tokens, NEMO_BLOCK,
                 k, v, k_cache, v_cache, k_scales, v_scales, block_table,
                 live_counts, start_pos, tokens, width, blocks, scale_floor,
                 block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_indexer_k_append_fp8_paged(
    const uint16_t* k, uint8_t* cache, float* scales, const int32_t* block_table,
    const int64_t* live_counts, int start_pos, int tokens, int width,
    float amax_floor, int block_shift, int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || start_pos < 0 || block_shift < 0 ||
      block_shift > 30 || max_blocks <= 0 || k == nullptr || cache == nullptr ||
      scales == nullptr || block_table == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_k_append_fp8_paged_kernel, tokens, NEMO_BLOCK,
                 k, cache, scales, block_table, live_counts, start_pos, tokens,
                 width, amax_floor, block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_indexer_k_norm_append_fp8_paged(
    const uint16_t* raw, const float* weight, const float* bias, uint8_t* cache,
    float* scales, const int32_t* block_table, const int64_t* live_counts,
    int start_pos, int tokens, int width, float eps, float amax_floor,
    int block_shift, int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || width > NEMO_HEAD_MAX || start_pos < 0 ||
      block_shift < 0 || block_shift > 30 || max_blocks <= 0 || raw == nullptr ||
      weight == nullptr || bias == nullptr || cache == nullptr || scales == nullptr ||
      block_table == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_indexer_k_norm_append_fp8_paged_kernel, tokens, NEMO_BLOCK,
                 raw, weight, bias, cache, scales, block_table, live_counts,
                 start_pos, tokens, width, eps, amax_floor, block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_indexer_score_fp8_paged(
    const uint16_t* q, const uint8_t* k_cache, const float* k_scales,
    const uint16_t* weights, float* out, int tokens, int start_pos, int n_heads,
    int head_dim, int capacity, float weights_scale, float amax_floor,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || n_heads <= 0 || n_heads > 16 || head_dim <= 0 ||
      n_heads * head_dim > 1024 || capacity <= 0 || block_shift < 0 ||
      block_shift > 30 || max_blocks <= 0 || q == nullptr || k_cache == nullptr ||
      k_scales == nullptr || weights == nullptr || out == nullptr ||
      block_table == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int groups = (start_pos + tokens + NEMO_SCORE_KEYS - 1) / NEMO_SCORE_KEYS;
  NEMO_LAUNCH_2D(nemochonk_indexer_score_fp8_paged_kernel, tokens, groups, NEMO_BLOCK,
                 q, k_cache, k_scales, weights, out, tokens, start_pos, n_heads,
                 head_dim, capacity, weights_scale, amax_floor, block_table,
                 live_counts, block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_mqa_flash_attention_fp8_paged(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int start_pos, int num_heads, int head_dim,
    int topk, float scale, int sparse, const int32_t* block_table,
    const int64_t* live_counts, int block_shift, int max_blocks,
    hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 ||
      head_dim > NEMO_HEAD_MAX || (head_dim % 8) != 0 || block_shift < 0 ||
      block_shift > 30 || max_blocks <= 0 || q == nullptr || k_cache == nullptr ||
      v_cache == nullptr || k_scales == nullptr || v_scales == nullptr ||
      out == nullptr || block_table == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    if (indices == nullptr || topk <= 0 || topk > NEMO_MAX_KEYS) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  } else if (start_pos + tokens > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int head_groups = (num_heads + 7) / 8;
  dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(head_groups), 1);
  dim3 block(NEMO_BLOCK, 1, 1);
  hipLaunchKernelGGL(nemochonk_mqa_flash_attention_fp8_paged_kernel, grid, block, 0, stream,
                     q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens,
                     start_pos, num_heads, head_dim, topk, scale, sparse, block_table,
                     live_counts, block_shift, max_blocks);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_mqa_wmma_attention_fp8_paged(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int start_pos, int num_heads, int head_dim,
    int topk, float scale, int sparse, const int32_t* block_table,
    const int64_t* live_counts, int block_shift, int max_blocks,
    hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || num_heads % 16 != 0 || head_dim != 256 ||
      block_shift < 0 || block_shift > 30 || max_blocks <= 0 || q == nullptr ||
      k_cache == nullptr || v_cache == nullptr || k_scales == nullptr ||
      v_scales == nullptr || out == nullptr || block_table == nullptr ||
      live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    if (indices == nullptr || topk <= 0 || topk > NEMO_MAX_KEYS) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  } else if (start_pos + tokens > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    dim3 grid(static_cast<unsigned>(tokens), num_heads / 16, 1);
    dim3 block(256, 1, 1);
    hipLaunchKernelGGL((nemochonk_mqa_wmma_sparse_bc128_kernel<false>),
                       grid, block, 0, stream, q, k_cache, v_cache, k_scales,
                       v_scales, indices, out, tokens, topk, scale, block_table,
                       live_counts, block_shift, max_blocks, nullptr);
    return static_cast<int>(hipGetLastError());
  }
  if (!sparse && tokens >= 32) {
    dim3 grid(static_cast<unsigned>((tokens + 3) / 4), num_heads / 16, 1);
    dim3 block(512, 1, 1);
    hipLaunchKernelGGL(nemochonk_mqa_wmma_dense4_attention_fp8_paged_kernel,
                       grid, block, 0, stream, q, k_cache, v_cache, k_scales,
                       v_scales, out, tokens, start_pos, num_heads, head_dim,
                       scale, block_table, live_counts, block_shift, max_blocks);
  } else {
    dim3 grid(static_cast<unsigned>(tokens), num_heads / 16, 1);
    dim3 block(128, 1, 1);
    hipLaunchKernelGGL((nemochonk_mqa_wmma_attention_fp8_paged_kernel<false>),
                       grid, block, 0, stream, q, k_cache, v_cache, k_scales,
                       v_scales, indices, out, tokens, start_pos, num_heads,
                       head_dim, topk, scale, sparse, block_table, live_counts,
                       block_shift, max_blocks, nullptr);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_decode_kv_fp8_paged(
    const uint8_t* k_cache, const uint8_t* v_cache, const float* k_scales,
    const float* v_scales, uint16_t* decoded, const int32_t* block_table,
    const int64_t* live_counts, int rows_limit, int block_shift, int max_blocks,
    hipStream_t stream) {
  if (rows_limit <= 0) return 0;
  if (!k_cache || !v_cache || !k_scales || !v_scales || !decoded ||
      !block_table || !live_counts || block_shift < 0 || block_shift > 30 ||
      max_blocks <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int blocks = (rows_limit + 1) / 2;
  nemochonk_decode_kv_fp8_paged_kernel<<<blocks, 128, 0, stream>>>(
      k_cache, v_cache, k_scales, v_scales, decoded, block_table, live_counts,
      rows_limit, block_shift, max_blocks);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_mqa_wmma_attention_decoded_paged(
    const uint16_t* q, const uint16_t* decoded, const int32_t* indices,
    uint16_t* out, int tokens, int start_pos, int num_heads, int head_dim,
    int topk, float scale, int sparse, const int64_t* live_counts,
    hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || num_heads % 16 != 0 || head_dim != 256 ||
      topk < 0 || topk > NEMO_MAX_KEYS || q == nullptr || decoded == nullptr ||
      out == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    if (indices == nullptr || topk <= 0) return static_cast<int>(hipErrorInvalidValue);
  } else if (start_pos + tokens > NEMO_MAX_KEYS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (sparse) {
    const dim3 grid(static_cast<unsigned>(tokens), num_heads / 16, 1);
    const dim3 block(256, 1, 1);
    hipLaunchKernelGGL((nemochonk_mqa_wmma_sparse_bc128_kernel<true>),
                       grid, block, 0, stream, q, nullptr, nullptr, nullptr,
                       nullptr, indices, out, tokens, topk, scale, nullptr,
                       live_counts, 0, 0, decoded);
    return static_cast<int>(hipGetLastError());
  }
  const dim3 grid(static_cast<unsigned>(tokens), num_heads / 16, 1);
  const dim3 block(128, 1, 1);
  hipLaunchKernelGGL((nemochonk_mqa_wmma_attention_fp8_paged_kernel<true>),
                     grid, block, 0, stream, q, nullptr, nullptr, nullptr,
                     nullptr, indices, out, tokens, start_pos, num_heads,
                     head_dim, topk, scale, sparse, nullptr, live_counts, 0, 0,
                     decoded);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_mqa_dense_attention_fp8_paged(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, uint16_t* out, int tokens,
    int start_pos, int num_heads, int head_dim, float scale,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || start_pos < 0 || num_heads <= 0 || head_dim <= 0 ||
      head_dim > NEMO_HEAD_MAX || head_dim % 4 != 0 || start_pos + tokens > NEMO_MAX_KEYS ||
      block_shift < 0 || block_shift > 30 || max_blocks <= 0 || q == nullptr ||
      k_cache == nullptr || v_cache == nullptr || k_scales == nullptr ||
      v_scales == nullptr || out == nullptr || block_table == nullptr ||
      live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_attention_fp8_paged_kernel, tokens, num_heads,
                 NEMO_BLOCK, q, k_cache, v_cache, k_scales, v_scales, nullptr, out,
                 tokens, num_heads, head_dim, 0, scale, block_table, live_counts,
                 block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_mqa_sparse_attention_fp8_paged(
    const uint16_t* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* indices,
    uint16_t* out, int tokens, int num_heads, int head_dim, int topk, float scale,
    const int32_t* block_table, const int64_t* live_counts, int block_shift,
    int max_blocks, hipStream_t stream) {
  if (tokens <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > NEMO_HEAD_MAX || head_dim % 4 != 0 ||
      topk <= 0 || topk > NEMO_MAX_KEYS || block_shift < 0 || block_shift > 30 ||
      max_blocks <= 0 || q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      k_scales == nullptr || v_scales == nullptr || indices == nullptr ||
      out == nullptr || block_table == nullptr || live_counts == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_2D(nemochonk_mqa_attention_fp8_paged_kernel, tokens, num_heads,
                 NEMO_BLOCK, q, k_cache, v_cache, k_scales, v_scales, indices, out,
                 tokens, num_heads, head_dim, topk, scale, block_table,
                 live_counts, block_shift, max_blocks);
}

extern "C" int hipengine_nemochonk_mxfp4_gemv_bf16(const uint16_t* x, const uint8_t* w, const uint8_t* scale,
                                                   uint16_t* out, int k, int n, hipStream_t stream) {
  if (k <= 0 || n <= 0 || (k % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_mxfp4_gemv_bf16_kernel, (n + 3) / 4, 128, x, w, scale, out, k, n);
}

extern "C" int hipengine_nemochonk_gemv_bf16_f32_multirow(const uint16_t* x, const uint16_t* weight, float* out,
                                                         int rows, int k, int n, hipStream_t stream) {
  if (rows <= 0 || rows > 8 || k <= 0 || n <= 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_gemv_bf16_f32_multirow_kernel, n, NEMO_BLOCK, x, weight, out, rows, k, n);
}

extern "C" int hipengine_nemochonk_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t count,
                                            hipStream_t stream) {
  if (count < 0) return static_cast<int>(hipErrorInvalidValue);
  const int64_t blocks = (count + NEMO_BLOCK - 1) / NEMO_BLOCK;
  if (blocks == 0) return static_cast<int>(hipSuccess);
  NEMO_LAUNCH_1D(nemochonk_add_bf16_kernel, blocks, NEMO_BLOCK, a, b, out, count);
}

extern "C" int hipengine_nemochonk_concat_two_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out,
                                                   int rows, int width, hipStream_t stream) {
  if (rows <= 0 || width <= 0) return static_cast<int>(hipErrorInvalidValue);
  NEMO_LAUNCH_1D(nemochonk_concat_two_bf16_kernel, rows, NEMO_BLOCK, a, b, out, rows, width);
}

extern "C" int hipengine_nemochonk_router_topk(const float* logits, const float* bias, int32_t* ids,
                                                 float* weights, int tokens, int n_experts, int top_k,
                                                 int scoring, int use_bias, int bias_space,
                                                 float routed_scale, hipStream_t stream) {
  if (tokens <= 0 || n_experts <= 0 || n_experts > NEMO_ROUTER_MAX_EXPERTS || top_k <= 0 ||
      top_k > n_experts || (scoring != 0 && scoring != 1) || (use_bias && bias == nullptr) ||
      (bias_space != 0 && bias_space != 1) || logits == nullptr || ids == nullptr ||
      weights == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_router_topk_kernel, tokens, NEMO_BLOCK, logits, bias, ids, weights, tokens,
                 n_experts, top_k, scoring, use_bias, bias_space, routed_scale);
}

extern "C" int hipengine_nemochonk_mxfp4_grouped_relu2(const uint16_t* x, const uint8_t* w,
                                                        const uint8_t* scale, const int32_t* selected,
                                                        uint16_t* out, int tokens, int top_k, int k, int n,
                                                        float clamp_scale, hipStream_t stream) {
  if (tokens <= 0 || tokens > 65535 || top_k <= 0 || top_k > 65535 || k <= 0 || n <= 0 ||
      (k % 32) != 0 || x == nullptr || w == nullptr || scale == nullptr || selected == nullptr ||
      out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_3D(nemochonk_mxfp4_grouped_relu2_1row_kernel, (n + 31) / 32, top_k, tokens, 128,
                 x, w, scale, selected, out, tokens, top_k, k, n, clamp_scale);
}

extern "C" int hipengine_nemochonk_mxfp4_grouped_accum(const uint16_t* x, const uint8_t* w,
                                                        const uint8_t* scale, const int32_t* selected,
                                                        const float* weights, float* accum, int tokens,
                                                        int top_k, int k, int n, hipStream_t stream) {
  if (tokens <= 0 || tokens > 65535 || top_k <= 0 || top_k > 65535 || k <= 0 || n <= 0 ||
      (k % 32) != 0 || x == nullptr || w == nullptr || scale == nullptr || selected == nullptr ||
      weights == nullptr || accum == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_3D(nemochonk_mxfp4_grouped_accum_1row_kernel, (n + 31) / 32, top_k, tokens, 128, x,
                 w, scale, selected, weights, accum, tokens, top_k, k, n);
}

extern "C" int hipengine_nemochonk_mxfp4_dedup_relu2(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* selected, uint16_t* out, int pairs, int top_k, int k,
    int n, float clamp_scale, hipStream_t stream) {
  if (pairs <= 0 || top_k <= 0 || k <= 0 || n <= 0 || (k % 32) != 0 ||
      x == nullptr || w == nullptr || scale == nullptr || selected == nullptr ||
      out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  dim3 grid(static_cast<unsigned>((n + 31) / 32),
            static_cast<unsigned>(pairs), 1);
  nemochonk_mxfp4_dedup_relu2_kernel<<<grid, 128, 0, stream>>>(
      x, w, scale, selected, out, pairs, top_k, k, n, clamp_scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_mxfp4_dedup_accum(
    const uint16_t* x, const uint8_t* w, const uint8_t* scale,
    const int32_t* selected, const float* weights, float* accum, int pairs,
    int k, int n, hipStream_t stream) {
  if (pairs <= 0 || k <= 0 || n <= 0 || (k % 32) != 0 || x == nullptr ||
      w == nullptr || scale == nullptr || selected == nullptr ||
      weights == nullptr || accum == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  dim3 grid(static_cast<unsigned>((n + 31) / 32),
            static_cast<unsigned>(pairs), 1);
  nemochonk_mxfp4_dedup_accum_kernel<<<grid, 128, 0, stream>>>(
      x, w, scale, selected, weights, accum, pairs, k, n);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_sort_pairs_by_expert(
    const int32_t* selected, const float* weights, int pairs, int n_experts, int top_k,
    int32_t* expert_offsets, int32_t* sorted_tokens, float* sorted_weights,
    int32_t* sorted_orig, int32_t* chunk_expert, int32_t* chunk_start,
    int32_t* chunk_rows, int32_t* chunk_count, int chunk_rows_max, hipStream_t stream) {
  if (pairs <= 0 || n_experts <= 0 || n_experts > NEMO_SORT_MAX_EXPERTS || top_k <= 0 ||
      chunk_rows_max <= 0 || chunk_rows_max > 128 ||
      selected == nullptr || weights == nullptr || expert_offsets == nullptr ||
      sorted_tokens == nullptr || sorted_weights == nullptr || sorted_orig == nullptr ||
      chunk_expert == nullptr || chunk_start == nullptr || chunk_rows == nullptr ||
      chunk_count == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_sort_pairs_by_expert_kernel, 1, NEMO_BLOCK, selected, weights, pairs,
                 n_experts, top_k, expert_offsets, sorted_tokens, sorted_weights, sorted_orig,
                 chunk_expert, chunk_start, chunk_rows, chunk_count, chunk_rows_max);
}

extern "C" int hipengine_nemochonk_sorted_mxfp4_relu2(
    const uint16_t* routed_in, const uint8_t* w, const uint8_t* scale,
    const int32_t* sorted_tokens, const int32_t* chunk_expert,
    const int32_t* chunk_start, const int32_t* chunk_rows,
    const int32_t* chunk_count, uint16_t* pair_hidden, int k, int n,
    float clamp_scale, hipStream_t stream) {
  if (k <= 0 || n <= 0 || (k % 32) != 0 || routed_in == nullptr || w == nullptr ||
      scale == nullptr || sorted_tokens == nullptr || chunk_expert == nullptr ||
      chunk_start == nullptr || chunk_rows == nullptr || chunk_count == nullptr ||
      pair_hidden == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  dim3 grid((n + 15) / 16, 4, 1);
  dim3 block(512, 1, 1);
  nemochonk_sorted_mxfp4_relu2_kernel<<<grid, block, 0, stream>>>(
      routed_in, w, scale, sorted_tokens, chunk_expert, chunk_start, chunk_rows,
      chunk_count, pair_hidden, k, n, clamp_scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_sorted_mxfp4_accum(
    const uint16_t* pair_hidden, const uint8_t* w, const uint8_t* scale,
    const int32_t* sorted_orig, const float* sorted_weights,
    const int32_t* chunk_expert, const int32_t* chunk_start,
    const int32_t* chunk_rows, const int32_t* chunk_count,
    float* pair_accum, int k, int n, hipStream_t stream) {
  if (k <= 0 || n <= 0 || (k % 32) != 0 || pair_hidden == nullptr || w == nullptr ||
      scale == nullptr || sorted_orig == nullptr || sorted_weights == nullptr ||
      chunk_expert == nullptr || chunk_start == nullptr || chunk_rows == nullptr ||
      chunk_count == nullptr || pair_accum == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  dim3 grid((n + 15) / 16, 32, 1);
  dim3 block(512, 1, 1);
  nemochonk_sorted_mxfp4_accum_kernel<<<grid, block, 0, stream>>>(
      pair_hidden, w, scale, sorted_orig, sorted_weights, chunk_expert, chunk_start,
      chunk_rows, chunk_count, pair_accum, k, n);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_grouped_reduce_f32_to_bf16(const float* accum, uint16_t* out,
                                                               int tokens, int top_k, int width,
                                                               hipStream_t stream) {
  if (tokens <= 0 || top_k <= 0 || width <= 0 || accum == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_grouped_reduce_f32_to_bf16_kernel, tokens, NEMO_BLOCK, accum, out, tokens,
                 top_k, width);
}

extern "C" int hipengine_nemochonk_grouped_reduce_rms_norm_bf16(
    const float* accum, const float* weight, uint16_t* out, int tokens, int top_k,
    int width, float eps, hipStream_t stream) {
  if (tokens <= 0 || top_k <= 0 || width <= 0 || width > NEMO_BLOCK * 4 ||
      accum == nullptr || weight == nullptr || out == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  NEMO_LAUNCH_1D(nemochonk_grouped_reduce_rms_norm_bf16_kernel, tokens, NEMO_BLOCK,
                 accum, weight, out, tokens, top_k, width, eps);
}
