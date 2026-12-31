// W4A16 prefill GEMM for raw dense GGUF IQ weights on RDNA3.
//
// Structure mirrors gguf_q6_k_prefill_wmma_kernel in
// hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_prefill.hip: 32 threads (one
// wave32) per block, a TILE_M x TILE_N output tile built with
// __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, raw GGUF bytes as the sole
// resident representation, and activations read straight from the caller's
// row-major buffer. Only the inner dequant differs, and it uses the same
// expressions as the bit-exact strict dense kernel (gguf_iq_dense.hip).
//
// Why this exists beside the integer MMQ route: that route quantizes
// activations to int8 with one scale per 32, which costs about 5.3e-03
// relative error against an f32 reference. Expanding both operands into fp16
// instead measures 2.1e-04 on the same tensors - 25x tighter - because fp16
// keeps an 11-bit mantissa on each side where int8 keeps seven bits on one.
// (bf16 would be the wrong choice at 1.6e-03: its 8-bit mantissa puts error
// back onto the weights, which the integer path keeps exact.)
//
// Codec math: llama.cpp@17252c769a63c1cb650ce98ae309cf4de0da7778
// ggml/src/ggml-quants.c; grid tables from ggml-common.h (MIT).

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
#include "gguf_iq_dense_tables.h"
#include "gguf_iq2_xs_dense_table.h"
#include "gguf_iq3_s_grid.h"
#include "gguf_iq2_xxs_table.h"
#include "gguf_iq1_m_table.h"

using half_t = _Float16;
typedef half_t __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

constexpr int QK_K = 256;
constexpr int K_TILE = 16;  // WMMA inner-K size

__device__ inline float bf16_bits_to_float(uint16_t value) {
  union { uint32_t u32; float f32; } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

__device__ inline uint16_t float_to_bf16_bits(float value) {
  union { float f32; uint32_t u32; } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

__device__ inline float fp16_bytes_to_float(const uint8_t* ptr) {
  union { uint16_t u16; half_t f16; } in;
  in.u16 = static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
  return static_cast<float>(in.f16);
}

template <typename scalar_t>
__device__ inline float scalar_to_float(scalar_t v) { return static_cast<float>(v); }
template <>
__device__ inline float scalar_to_float<uint16_t>(uint16_t v) { return bf16_bits_to_float(v); }

template <typename out_t>
__device__ inline void store_output(out_t* out, int64_t idx, float value) {
  out[idx] = static_cast<out_t>(value);
}
template <>
__device__ inline void store_output<uint16_t>(uint16_t* out, int64_t idx, float value) {
  out[idx] = float_to_bf16_bits(value);
}

template <typename scalar_t>
__device__ inline half16_t load_act_half16(const scalar_t* p) {
  half16_t out;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    out[i] = static_cast<half_t>(scalar_to_float<scalar_t>(p[i]));
  return out;
}
template <>
__device__ inline half16_t load_act_half16<half_t>(const half_t* p) {
  return *reinterpret_cast<const half16_t*>(p);
}

// Same retained choice as the strict dense kernel: the 16-byte codebook stays
// a __constant__ table, because replacing it with packed immediates measured
// slower there (it trades an L1-resident byte load for ~7 VALU).
__device__ __constant__ int8_t iq4_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ inline int iq_sign_bits(int i) { return i | ((__popc(i) & 1) << 7); }
__device__ inline float iq2_xs_magnitude(int code) {
  return float((0x2B2B1908u >> (8 * code)) & 0xffu);
}
__device__ inline uint16_t iq1_m_sc(const uint8_t* b, int idx) {
  const int o = 48 + 2 * idx;
  return uint16_t(b[o]) | (uint16_t(b[o + 1]) << 8);
}
__device__ inline float iq1_m_d(const uint8_t* b) {
  const uint16_t sc0 = iq1_m_sc(b, 0);
  const uint16_t sc1 = iq1_m_sc(b, 1);
  const uint16_t sc2 = iq1_m_sc(b, 2);
  const uint16_t sc3 = iq1_m_sc(b, 3);
  const uint16_t bits = uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00f0)
      | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
  union { uint16_t u; _Float16 h; } v;
  v.u = bits;
  return float(v.h);
}
__device__ inline float iq2_xxs_weight(const uint8_t* b, int k) {
  const int g = k >> 5, j = k & 31, l = j >> 3;
  const int index = b[2 + 8 * g + l];
  const uint8_t* p = b + 2 + 8 * g + 4;
  const uint32_t aux = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
                     | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  const float db = (fp16_bytes_to_float(b) * (0.5f + float(aux >> 28))) * 0.25f;
  const int code = (iq2xxs_grid_packed[index] >> (2 * (j & 7))) & 3;
  const float mag = db * iq2_xs_magnitude(code);
  const int signs = iq_sign_bits(int((aux >> (7 * l)) & 127));
  return mag * ((signs & (1 << (j & 7))) ? -1.0f : 1.0f);
}
__device__ inline float iq1_m_weight(const uint8_t* b, int k) {
  const int g = k >> 5, pos = k & 31;
  const int l = pos >> 3, j = pos & 7;
  const int p = 4 * g + l;
  const int qh = int(b[32 + (p >> 1)]);
  const int idx = int(b[p]) | (((qh >> (4 * (p & 1))) & 7) << 8);
  const int code = (iq1s_grid_packed[idx] >> (2 * j)) & 3;
  const uint16_t sc = iq1_m_sc(b, g >> 1);
  const int scale = (sc >> (6 * (g & 1) + 3 * (l >> 1))) & 7;
  const float dl = iq1_m_d(b) * float(2 * scale + 1);
  const float delta = (qh & (8 << (4 * (p & 1)))) ? -0.125f : 0.125f;
  return dl * (float(code - 1) + delta);
}

// Per-element decode, expression-for-expression the strict dense kernel's
// weight<Q>() so the two routes agree on the codec. QTYPE numbering matches
// gguf_iq_dense.hip: 0 IQ4_XS, 1 IQ4_NL, 2 IQ3_S, 3 Q3_K, 4 IQ3_XXS,
// 5 IQ2_S, 6 IQ2_XS, 7 IQ2_XXS, 8 IQ1_M.
template <int Q>
__device__ inline float iq_weight(const uint8_t* b, int k) {
  if constexpr (Q == 1) {
    int code = (b[2 + (k & 15)] >> (4 * (k >> 4))) & 15;
    return fp16_bytes_to_float(b) * float(iq4_values[code]);
  } else if constexpr (Q == 0) {
    int g = k >> 5, j = k & 31;
    int hi = int(b[2]) | (int(b[3]) << 8);
    int scale = (((b[4 + g / 2] >> (4 * (g & 1))) & 15) | (((hi >> (2 * g)) & 3) << 4)) - 32;
    int code = (b[8 + g * 16 + (j & 15)] >> (4 * (j >> 4))) & 15;
    return (fp16_bytes_to_float(b) * float(scale)) * float(iq4_values[code]);
  } else if constexpr (Q == 4) {
    int g = k >> 5, j = k & 31;
    const uint8_t* p = b + 66 + 4 * g;
    uint32_t aux = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                   (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    int index = b[2 + g * 8 + j / 4];
    int signs = iq_sign_bits((aux >> (7 * (j / 8))) & 127);
    float d = (fp16_bytes_to_float(b) * (0.5f + float(aux >> 28))) * 0.5f;
    float mag = d * float(iq3_xxs_grid[index * 4 + (j & 3)]);
    return mag * ((signs & (1 << (j & 7))) ? -1.0f : 1.0f);
  } else if constexpr (Q == 6) {
    int g = k >> 5, j = k & 31, slot = j >> 3;
    const uint8_t* p = b + 2 + 2 * (g * 4 + slot);
    int word = int(p[0]) | (int(p[1]) << 8);
    int code = (IQ2_XS_GRID_PACKED[word & 511] >> (2 * (j & 7))) & 3;
    int scale = (b[66 + g] >> (4 * (j >> 4))) & 15;
    float d = (fp16_bytes_to_float(b) * (0.5f + float(scale))) * 0.25f;
    float mag = d * iq2_xs_magnitude(code);
    return mag * ((iq_sign_bits(word >> 9) & (1 << (j & 7))) ? -1.0f : 1.0f);
  } else if constexpr (Q == 5) {
    int g = k >> 5, j = k & 31, slot = j >> 3;
    int index = b[2 + g * 4 + slot] | (((b[66 + g] >> (2 * slot)) & 3) << 8);
    int scale = (b[74 + g] >> (4 * (j >> 4))) & 15;
    float d = (fp16_bytes_to_float(b) * (0.5f + float(scale))) * 0.25f;
    float mag = d * float(iq2_s_grid[index * 8 + (j & 7)]);
    return mag * ((b[34 + g * 4 + slot] & (1 << (j & 7))) ? -1.0f : 1.0f);
  } else if constexpr (Q == 3) {
    int group = k >> 4;
    int scale = ((b[96 + (group & 7)] >> (4 * (group >> 3))) & 15) |
                (((b[104 + (group & 3)] >> (2 * (group >> 2))) & 3) << 4);
    int q = (b[32 + (k >> 7) * 32 + (k & 31)] >> (2 * ((k & 127) >> 5))) & 3;
    q -= (b[k & 31] & (1 << (k >> 5))) ? 0 : 4;
    return (fp16_bytes_to_float(b + 108) * float(scale - 32)) * float(q);
  } else if constexpr (Q == 7) {
    return iq2_xxs_weight(b, k);
  } else if constexpr (Q == 8) {
    return iq1_m_weight(b, k);
  } else {
    int g = k >> 5, j = k & 31, grid_slot = j >> 2;
    int index = b[2 + g * 8 + grid_slot] | (((b[66 + g] >> grid_slot) & 1) << 8);
    int scale = 1 + 2 * ((b[106 + g / 2] >> (4 * (g & 1))) & 15);
    float mag = (fp16_bytes_to_float(b) * float(scale)) * float(iq3_grid[index * 4 + (j & 3)]);
    return mag * ((b[74 + g * 4 + j / 8] & (1 << (j & 7))) ? -1.0f : 1.0f);
  }
}

template <int Q>
constexpr int iq_block_bytes() {
  return Q == 0 ? 136 : (Q == 1 ? 18 : (Q == 2 ? 110 : (Q == 3 ? 110 :
         (Q == 4 ? 98 : (Q == 5 ? 82 : (Q == 6 ? 74 : (Q == 7 ? 66 : 56)))))));
}
// IQ4_NL stores 32 elements per block; every other supported quant stores 256.
template <int Q>
constexpr int iq_block_elements() { return Q == 1 ? 32 : QK_K; }

// TILE_M output columns x TILE_N activation rows per wave32 block. Each
// decoded weight fragment is reused across TILE_N rows, which is the whole
// point: the strict GEMV reuses it across eight.
template <int Q, typename scalar_t, typename out_t, int TILE_M, int TILE_N>
__launch_bounds__(32, 4)
__global__ void gguf_iq_prefill_wmma_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  constexpr int TM = TILE_M / 16;
  constexpr int TN = TILE_N / 16;
  constexpr int BLOCK_BYTES = iq_block_bytes<Q>();
  constexpr int BLOCK_ELEMS = iq_block_elements<Q>();

  const int out_start = blockIdx.x * TILE_M;
  const int row_start = blockIdx.y * TILE_N;
  const int tid = threadIdx.x;
  if (row_start >= rows || out_start >= out_features) return;

  const int blocks_per_row = in_features / BLOCK_ELEMS;
  const int64_t row_bytes = int64_t(blocks_per_row) * BLOCK_BYTES;

  int safe_out[TM];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    const int col = out_start + tm * 16 + (tid & 15);
    safe_out[tm] = col < out_features ? col : out_features - 1;
  }
  int safe_token[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int row = row_start + tn * 16 + (tid & 15);
    safe_token[tn] = row < rows ? row : rows - 1;
  }

  float8_t acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm)
#pragma unroll
    for (int tn = 0; tn < TN; ++tn)
      acc[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};

  // The hi+lo split path (Q3_K, IQ2_S, IQ2_XS). The WMMA products of fp16
  // operands are exact in the f32 accumulator - verified against an f64 dot
  // of fp16-rounded weights on a real tensor (2026-09-09, W7900: the kernel
  // and the simulation's bf16-ULP distance distributions match to the third
  // decimal, 10.4% of outputs >=1 ULP both) - so a second pass over the
  // fp16 rounding residual restores the weight to ~22 mantissa bits and the
  // route's intrinsic error drops under the bf16 output floor. Unsplit, the
  // route's entire noise is that rounding: it is what breaches the
  // production-referenced mean for Q3_K (2/3 probe contexts over 1e-3, one
  // absolute-ceiling row; the accumulation order contributes nothing). The
  // originally routed four quants keep the single-pass path: they pass the
  // gate as shipped and the split would double their WMMA cost.
  constexpr bool SPLIT_LO = (Q == 3 || Q == 5 || Q == 6 || Q == 7 || Q == 8);
  for (int k_base = 0; k_base < in_features; k_base += K_TILE) {
    half16_t b_reg[TN];
#pragma unroll
    for (int tn = 0; tn < TN; ++tn)
      b_reg[tn] = load_act_half16<scalar_t>(
          x + int64_t(safe_token[tn]) * in_features + k_base);

#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
      const uint8_t* row_ptr = qweight + int64_t(safe_out[tm]) * row_bytes;
      half16_t a_hi;
      [[maybe_unused]] half16_t a_lo;
#pragma unroll
      for (int kk = 0; kk < K_TILE; ++kk) {
        const int k = k_base + kk;
        const uint8_t* block = row_ptr + int64_t(k / BLOCK_ELEMS) * BLOCK_BYTES;
        const float wv = iq_weight<Q>(block, k % BLOCK_ELEMS);
        const half_t hi = static_cast<half_t>(wv);
        a_hi[kk] = hi;
        if constexpr (SPLIT_LO)
          a_lo[kk] = static_cast<half_t>(wv - static_cast<float>(hi));
      }
#pragma unroll
      for (int tn = 0; tn < TN; ++tn)
        acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            a_hi, b_reg[tn], acc[tm][tn]);
      if constexpr (SPLIT_LO) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
          acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              a_lo, b_reg[tn], acc[tm][tn]);
      }
    }
  }

#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int out_row = row_start + tn * 16 + (tid & 15);
    if (out_row >= rows) continue;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = out_start + tm * 16 + 2 * j + (tid >> 4);
        if (col < out_features)
          store_output<out_t>(out, int64_t(out_row) * out_features + col,
                              float(acc[tm][tn][j]));
      }
  }
}

// Swept 2026-09-09 on IQ4_XS 512x(5120->17408), gfx1151. Row reuse dominates:
// each decoded weight fragment is shared across TILE_N activation rows, so the
// cost falls steeply as TILE_N grows and rises with TILE_M.
//   64x16 33.3 ms   64x32 24.7   32x32 20.8   32x64 17.2
//   16x64 12.0      16x96 12.6   16x128 11.4  32x128 15.1   128x16 42.2
// 16x128 is the retained shape on gfx1151; past it the curve is flat.
// The Python build wrapper (gguf_iq_wmma_prefill.py _flags/_retained_tiles)
// always passes explicit tiles: gfx1100 builds use 16x64 through 64 rows
// and 32x64 above (re-swept 2026-09-09 on the 7900 XTX and W7900, 18-20%
// under 16x128 at 512 rows on both cards and 2.4x at 8 rows), gfx1151 keeps
// 16x128. These #defaults only apply to direct .hip compilation.
#ifndef IQ_WMMA_TILE_M
#define IQ_WMMA_TILE_M 16
#endif
#ifndef IQ_WMMA_TILE_N
#define IQ_WMMA_TILE_N 128
#endif

template <int Q>
int launch_iq_wmma_prefill(const void* x, const void* w, void* out,
                           int rows, int in_features, int out_features,
                           hipStream_t stream) {
  if (!x || !w || !out || rows <= 0 || in_features <= 0 || out_features <= 0)
    return int(hipErrorInvalidValue);
  if (in_features % iq_block_elements<Q>()) return int(hipErrorInvalidValue);
  dim3 grid((out_features + IQ_WMMA_TILE_M - 1) / IQ_WMMA_TILE_M,
            (rows + IQ_WMMA_TILE_N - 1) / IQ_WMMA_TILE_N);
  hipLaunchKernelGGL(
      (gguf_iq_prefill_wmma_kernel<Q, uint16_t, uint16_t,
                                   IQ_WMMA_TILE_M, IQ_WMMA_TILE_N>),
      grid, dim3(32), 0, stream,
      static_cast<const uint16_t*>(x), static_cast<const uint8_t*>(w),
      static_cast<uint16_t*>(out), rows, in_features, out_features);
  return int(hipGetLastError());
}

// Cooperative shared-LDS multi-wave W4A16 prefill (2026-09-10 review
// follow-up): one 256-thread block owns 32 output columns x 256 activation
// rows; all eight waves decode the 32x256-K weight slab into LDS once per
// K-block, then consume it with the one-wave owner's exact K16 WMMA
// association. The one-wave owner re-decodes the same column slab once per
// 64-row tile - at 512 rows that is 8x redundant decode, and the IQ element
// decode (codebook lookups, per-32 scales) is expensive enough to dominate.
// The per-element arithmetic is identical (the same iq_weight<Q> value, the
// same fp16 rounding incl. the hi+lo split path) and the k-tile sequence per
// output is unchanged, so the kernel is bit-exact with the one-wave owner.
template <int Q, typename scalar_t, typename out_t,
          int OUT_TILES_PER_BLOCK = 2, int ROW_TILES_PER_WAVE = 2,
          int WAVES_PER_BLOCK = 8>
__launch_bounds__(WAVES_PER_BLOCK * 32, 1)
__global__ void gguf_iq_prefill_wmma_coop_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  constexpr int TM = OUT_TILES_PER_BLOCK;
  constexpr int TN = ROW_TILES_PER_WAVE;
  constexpr int BLOCK_BYTES = iq_block_bytes<Q>();
  constexpr int BLOCK_ELEMS = iq_block_elements<Q>();
  constexpr int OUT_COLS = TM * 16;
  constexpr int ROWS_PER_WAVE = TN * 16;
  constexpr int ROWS_PER_BLOCK = WAVES_PER_BLOCK * ROWS_PER_WAVE;
  constexpr int THREADS = WAVES_PER_BLOCK * 32;
  // Column-owner decode mapping: OUT_COLS columns share THREADS threads,
  // each owning SEG consecutive K of one column (SEG must be a multiple of
  // 32 so a thread's elements stay on 32-element scale-group boundaries).
  static_assert(THREADS % OUT_COLS == 0, "columns must divide the threads");
  constexpr int THREADS_PER_COL = THREADS / OUT_COLS;
  constexpr int SEG = QK_K / THREADS_PER_COL;
  static_assert(SEG % 32 == 0, "segment must span whole scale groups");

  // +16 halves of padding makes the column stride 272 halves = 544 B:
  // 17 x 32 B, so every row stays 32 B aligned for the half16 vector
  // loads in the WMMA phase (one LDS vector per b fragment instead of
  // sixteen 2 B scalars).
  constexpr int SLAB_STRIDE = QK_K + 16;
  __shared__ __align__(1024) half_t slab_hi[OUT_COLS][SLAB_STRIDE];
  __shared__ __align__(1024) half_t slab_lo[OUT_COLS][SLAB_STRIDE];
  // IQ4_XS fused codebook LUT (the strict decode kernel's trick): the
  // per-element __constant__ iq4_values[code] load is a divergent scalar
  // access that costs ~24% of a decode-bound kernel. s_cb[byte] is the low
  // nibble's codebook value, s_cb[256 + byte] the high one, fusing the
  // nibble extract and the codebook into one LDS read. Values are
  // entry-for-entry iq4_values.
  __shared__ float s_cb[512];
  if constexpr (Q == 0) {
    for (int i = threadIdx.x; i < 512; i += THREADS) {
      const int byte = i & 255;
      const int nib = i >= 256 ? (byte >> 4) : (byte & 15);
      s_cb[i] = float(iq4_values[nib]);
    }
    __syncthreads();
  } else if constexpr (Q == 1) {
    // IQ4_NL: the same divergent __constant__ iq4_values[code] access;
    // a plain 16-entry LDS copy.
    for (int i = threadIdx.x; i < 16; i += THREADS)
      s_cb[i] = float(iq4_values[i]);
    __syncthreads();
  }

  const int out_start = static_cast<int>(blockIdx.x) * OUT_COLS;
  const int row_start = static_cast<int>(blockIdx.y) * ROWS_PER_BLOCK;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane16 = tid & 15;
  const int half_id = (tid & 31) >> 4;
  constexpr bool SPLIT_LO = (Q == 3 || Q == 5 || Q == 6 || Q == 7 || Q == 8);
  const int64_t blocks_per_row = in_features / BLOCK_ELEMS;
  const int64_t row_bytes = int64_t(blocks_per_row) * BLOCK_BYTES;

  int safe_out[TM];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    const int col = out_start + tm * 16 + lane16;
    safe_out[tm] = col < out_features ? col : out_features - 1;
  }
  int safe_token[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int row = row_start + wave * ROWS_PER_WAVE + tn * 16 + lane16;
    safe_token[tn] = row < rows ? row : rows - 1;
  }

  float8_t acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm)
#pragma unroll
    for (int tn = 0; tn < TN; ++tn)
      acc[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};

  const int dec_col = tid / THREADS_PER_COL;
  const int dec_k0 = (tid % THREADS_PER_COL) * SEG;
  const uint8_t* dec_row =
      qweight + int64_t(out_start + dec_col < out_features
                             ? out_start + dec_col
                             : out_features - 1) * row_bytes;

  const bool wave_active = row_start + wave * ROWS_PER_WAVE < rows;
  constexpr bool DOUBLE_BUFFER = !SPLIT_LO && OUT_COLS == 64;
  if constexpr (DOUBLE_BUFFER) {
    // Double-buffered half-width units: the decode of unit u+1 (into the
    // other slab) is issued before the WMMA phase of unit u consumes the
    // current one, hiding the decode's global-load latency behind the
    // arithmetic it feeds. Two OUT_COLS x 144-half slabs fit the 64 KB LDS
    // budget where two full-width ones do not. The per-element decode and
    // the K16 WMMA association are unchanged, so the kernel stays bit-exact
    // with the single-buffered owner.
    constexpr int UNIT_K = QK_K / 2;
    constexpr int SEG_U = UNIT_K / THREADS_PER_COL;
    static_assert(SEG_U % 32 == 0, "unit segment must span whole groups");
    __shared__ __align__(1024) half_t buf[2][OUT_COLS][UNIT_K + 16];
    const int64_t total_units = in_features / UNIT_K;
    // dec_k0 is scaled for the full QK_K block (SEG per thread); the unit
    // only spans UNIT_K, so scale the thread's segment offset to the unit.
    const int dec_k0_u = (tid % THREADS_PER_COL) * SEG_U;
    auto decode_unit = [&](int64_t u, half_t (*slab)[UNIT_K + 16]) {
      const int64_t k_base = u * UNIT_K;
      if constexpr (Q == 0) {
        static_assert(BLOCK_BYTES == 136 && BLOCK_ELEMS == 256);
        const uint8_t* block = dec_row + (k_base >> 8) * BLOCK_BYTES;
        const float d = fp16_bytes_to_float(block);
        const int hi_word = int(block[2]) | (int(block[3]) << 8);
#pragma unroll
        for (int s = 0; s < SEG_U / 32; ++s) {
          // g is block-local: the block owns 8 scale groups.
          const int g = int(((k_base + dec_k0_u) >> 5) & 7) + s;
          const int scale =
              (((block[4 + g / 2] >> (4 * (g & 1))) & 15) |
               (((hi_word >> (2 * g)) & 3) << 4)) - 32;
          const float ds = d * float(scale);
          const uint8_t* codes = block + 8 + g * 16;
#pragma unroll
          for (int kk = 0; kk < 32; ++kk) {
            slab[dec_col][dec_k0_u + s * 32 + kk] = static_cast<half_t>(
                ds * s_cb[((kk >> 4) << 8) + codes[kk & 15]]);
          }
        }
      } else if constexpr (Q == 1) {
        static_assert(BLOCK_BYTES == 18 && BLOCK_ELEMS == 32);
#pragma unroll
        for (int s = 0; s < SEG_U / 32; ++s) {
          const uint8_t* block =
              dec_row + int64_t((k_base + dec_k0_u) >> 5) * BLOCK_BYTES +
              int64_t(s) * BLOCK_BYTES;
          const float d = fp16_bytes_to_float(block);
#pragma unroll
          for (int kk = 0; kk < 32; ++kk) {
            const int code = (block[2 + (kk & 15)] >> (4 * (kk >> 4))) & 15;
            slab[dec_col][dec_k0_u + s * 32 + kk] =
                static_cast<half_t>(d * s_cb[code]);
          }
        }
      } else {
#pragma unroll
        for (int kk = 0; kk < SEG_U; ++kk) {
          const int k = dec_k0_u + kk;
          const uint8_t* block =
              dec_row + int64_t((k_base + k) / BLOCK_ELEMS) * BLOCK_BYTES;
          const float wv = iq_weight<Q>(block, (k_base + k) % BLOCK_ELEMS);
          slab[dec_col][k] = static_cast<half_t>(wv);
          (void)0;
        }
      }
    };
    auto wmma_unit = [&](int64_t u, const half_t (*slab)[UNIT_K + 16]) {
      if (!wave_active) return;
      const int64_t block_k_base = u * UNIT_K;
#pragma unroll 1
      for (int kt = 0; kt < UNIT_K / K_TILE; ++kt) {
        const int k_off = kt * K_TILE;
        half16_t a_reg[TN];
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
          const int64_t input_row =
              row_start + wave * ROWS_PER_WAVE + tn * 16 + lane16;
          const bool valid_row = input_row < rows;
          a_reg[tn] = load_act_half16<scalar_t>(
              x + int64_t(valid_row ? input_row : 0) * in_features +
                  block_k_base + k_off);
          if (!valid_row) a_reg[tn] = half16_t{};
        }
#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
          const half16_t b_reg = *reinterpret_cast<const half16_t*>(
              &slab[tm * 16 + lane16][k_off]);
#pragma unroll
          for (int tn = 0; tn < TN; ++tn)
            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_reg, acc[tm][tn]);
        }
      }
    };
    decode_unit(0, buf[0]);
    __syncthreads();
    for (int64_t u = 0; u < total_units; ++u) {
      if (u + 1 < total_units) decode_unit(u + 1, buf[(u + 1) & 1]);
      wmma_unit(u, buf[u & 1]);
      __syncthreads();
    }
  } else {
  for (int64_t blk = 0; blk < blocks_per_row * BLOCK_ELEMS / QK_K; ++blk) {
    const int64_t k_blk = int64_t(blk) * QK_K;
    if constexpr (Q == 0) {
      // IQ4_XS column-owner fast path: dec_k0 is 32-aligned and k_blk is
      // 256-aligned, so this thread's SEG elements span whole scale groups
      // of one 136-byte block (BLOCK_ELEMS == QK_K for IQ4_XS). The generic
      // iq_weight path cannot prove that invariant (dec_k0 is a runtime
      // value), so its per-element form re-loads d, the hi word and the
      // scale byte per element.
      static_assert(BLOCK_BYTES == 136 && BLOCK_ELEMS == 256);
      const uint8_t* block = dec_row + (k_blk >> 8) * BLOCK_BYTES;
      const float d = fp16_bytes_to_float(block);
      const int hi_word = int(block[2]) | (int(block[3]) << 8);
      const int g0 = dec_k0 >> 5;
#pragma unroll
      for (int s = 0; s < SEG / 32; ++s) {
        const int g = g0 + s;
        const int scale =
            (((block[4 + g / 2] >> (4 * (g & 1))) & 15) |
             (((hi_word >> (2 * g)) & 3) << 4)) - 32;
        const float ds = d * float(scale);
        const uint8_t* codes = block + 8 + g * 16;
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
          slab_hi[dec_col][dec_k0 + s * 32 + kk] = static_cast<half_t>(
              ds * s_cb[((kk >> 4) << 8) + codes[kk & 15]]);
        }
      }
    } else if constexpr (Q == 1) {
      // IQ4_NL fast path: dec_k0 is 32-aligned and BLOCK_ELEMS == 32, so
      // each 32-element sub-segment spans exactly one 18-byte block with
      // one shared fp16 d. The generic form re-loads d per element.
      static_assert(BLOCK_BYTES == 18 && BLOCK_ELEMS == 32);
#pragma unroll
      for (int s = 0; s < SEG / 32; ++s) {
        const uint8_t* block =
            dec_row + int64_t((k_blk + dec_k0) >> 5) * BLOCK_BYTES +
            int64_t(s) * BLOCK_BYTES;
        const float d = fp16_bytes_to_float(block);
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
          const int code = (block[2 + (kk & 15)] >> (4 * (kk >> 4))) & 15;
          slab_hi[dec_col][dec_k0 + s * 32 + kk] =
              static_cast<half_t>(d * s_cb[code]);
        }
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < SEG; ++kk) {
        const int k = dec_k0 + kk;
        const uint8_t* block =
            dec_row + int64_t((k_blk + k) / BLOCK_ELEMS) * BLOCK_BYTES;
        const float wv = iq_weight<Q>(block, (k_blk + k) % BLOCK_ELEMS);
        const half_t hi = static_cast<half_t>(wv);
        slab_hi[dec_col][k] = hi;
        if constexpr (SPLIT_LO)
          slab_lo[dec_col][k] =
              static_cast<half_t>(wv - static_cast<float>(hi));
      }
    }
    __syncthreads();

    const int64_t block_k_base = k_blk;
    if (wave_active) {
#pragma unroll 1
    for (int kt = 0; kt < QK_K / K_TILE; ++kt) {
      const int k_off = kt * K_TILE;
      half16_t a_reg[TN];
#pragma unroll
      for (int tn = 0; tn < TN; ++tn) {
        const int64_t input_row =
            row_start + wave * ROWS_PER_WAVE + tn * 16 + lane16;
        const bool valid_row = input_row < rows;
        a_reg[tn] = load_act_half16<scalar_t>(
            x + int64_t(valid_row ? input_row : 0) * in_features +
                block_k_base + k_off);
        if (!valid_row) a_reg[tn] = half16_t{};
      }
#pragma unroll
      for (int tm = 0; tm < TM; ++tm) {
        const half16_t b_reg =
            *reinterpret_cast<const half16_t*>(
                &slab_hi[tm * 16 + lane16][k_off]);
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
          acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              a_reg[tn], b_reg, acc[tm][tn]);
        if constexpr (SPLIT_LO) {
          const half16_t b_lo =
              *reinterpret_cast<const half16_t*>(
                  &slab_lo[tm * 16 + lane16][k_off]);
#pragma unroll
          for (int tn = 0; tn < TN; ++tn)
            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_lo, acc[tm][tn]);
        }
      }
    }
    }  // wave_active
    __syncthreads();
  }
  }

#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    const int col = out_start + tm * 16 + lane16;
    if (col >= out_features) continue;
#pragma unroll
    for (int tn = 0; tn < TN; ++tn)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        // Q5-family fragment convention: this kernel passes
        // wmma(activations, weights), so the C fragment maps
        // col <- lane16 and row <- (half_id + 2j) - the mirror of the
        // one-wave owner's store, which pairs with its swapped operands.
        const int out_row =
            row_start + wave * ROWS_PER_WAVE + tn * 16 + half_id + j * 2;
        if (out_row < rows)
          store_output<out_t>(out, int64_t(out_row) * out_features + col,
                              float(acc[tm][tn][j]));
      }
  }
}

template <int Q, int OUT_TILES, int WAVES, typename scalar_t = uint16_t,
          int ROW_TILES = 2>
int launch_iq_wmma_prefill_coop(const void* x, const void* w, void* out,
                                 int rows, int in_features, int out_features,
                                 hipStream_t stream) {
  if (!x || !w || !out || rows <= 0 || in_features <= 0 || out_features <= 0)
    return int(hipErrorInvalidValue);
  if (in_features % iq_block_elements<Q>()) return int(hipErrorInvalidValue);
  if (in_features % QK_K) return int(hipErrorInvalidValue);
  dim3 grid((out_features + OUT_TILES * 16 - 1) / (OUT_TILES * 16),
            (rows + WAVES * ROW_TILES * 16 - 1) / (WAVES * ROW_TILES * 16));
  hipLaunchKernelGGL(
      (gguf_iq_prefill_wmma_coop_kernel<Q, scalar_t, uint16_t, OUT_TILES,
                                        ROW_TILES, WAVES>),
      grid, dim3(WAVES * 32), 0, stream,
      static_cast<const scalar_t*>(x), static_cast<const uint8_t*>(w),
      static_cast<uint16_t*>(out), rows, in_features, out_features);
  return int(hipGetLastError());
}

}  // namespace

extern "C" int hipengine_gguf_iq_wmma_prefill_bf16_bf16_out(
    const void* x, const void* w, void* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    int quant, void* stream) {
  const int r = int(rows), k = int(in_features), n = int(out_features);
  switch (quant) {
    case 0: return launch_iq_wmma_prefill<0>(x, w, out, r, k, n, (hipStream_t)stream);
    case 1: return launch_iq_wmma_prefill<1>(x, w, out, r, k, n, (hipStream_t)stream);
    case 2: return launch_iq_wmma_prefill<2>(x, w, out, r, k, n, (hipStream_t)stream);
    case 3: return launch_iq_wmma_prefill<3>(x, w, out, r, k, n, (hipStream_t)stream);
    case 4: return launch_iq_wmma_prefill<4>(x, w, out, r, k, n, (hipStream_t)stream);
    case 5: return launch_iq_wmma_prefill<5>(x, w, out, r, k, n, (hipStream_t)stream);
    case 6: return launch_iq_wmma_prefill<6>(x, w, out, r, k, n, (hipStream_t)stream);
    case 7: return launch_iq_wmma_prefill<7>(x, w, out, r, k, n, (hipStream_t)stream);
    case 8: return launch_iq_wmma_prefill<8>(x, w, out, r, k, n, (hipStream_t)stream);
    default: return int(hipErrorInvalidValue);
  }
}

extern "C" int hipengine_gguf_iq_wmma_prefill_coop_bf16_bf16_out(
    const void* x, const void* w, void* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    int quant, void* stream) {
  const int r = int(rows), k = int(in_features), n = int(out_features);
  switch (quant) {
    case 0: return launch_iq_wmma_prefill_coop<0, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 1: return launch_iq_wmma_prefill_coop<1, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 2: return launch_iq_wmma_prefill_coop<2, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 3: return launch_iq_wmma_prefill_coop<3, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 4: return launch_iq_wmma_prefill_coop<4, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 5: return launch_iq_wmma_prefill_coop<5, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 6: return launch_iq_wmma_prefill_coop<6, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 7: return launch_iq_wmma_prefill_coop<7, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 8: return launch_iq_wmma_prefill_coop<8, 2, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    default: return int(hipErrorInvalidValue);
  }
}

// 64-column variant: only the single-slab quants (the hi+lo split path
// needs two 34.8 KB slabs, over the 64 KB LDS budget at this width).
extern "C" int hipengine_gguf_iq_wmma_prefill_coop64_bf16_bf16_out(
    const void* x, const void* w, void* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    int quant, void* stream) {
  const int r = int(rows), k = int(in_features), n = int(out_features);
  switch (quant) {
    case 0: return launch_iq_wmma_prefill_coop<0, 4, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 1: return launch_iq_wmma_prefill_coop<1, 4, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 2: return launch_iq_wmma_prefill_coop<2, 4, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    case 4: return launch_iq_wmma_prefill_coop<4, 4, 8>(x, w, out, r, k, n, (hipStream_t)stream);
    default: return int(hipErrorInvalidValue);
  }
}

// Same IQ4_XS reduction and output, with caller-staged FP16 activations.
extern "C" int hipengine_gguf_iq_wmma_prefill_coop64_fp16_in_bf16_out(
    const void* x, const void* w, void* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    int quant, void* stream) {
  if (quant != 0) return int(hipErrorInvalidValue);
  return launch_iq_wmma_prefill_coop<0, 4, 8, half_t>(
      x, w, out, int(rows), int(in_features), int(out_features), (hipStream_t)stream);
}

// Same IQ4_XS reduction and output with one M16 row tile per wave instead of
// two. The gfx1151 policy runs it from 8 to 64 rows, where the two-row-tile
// owner leaves most of its row tiles idle (Radeon 8060S, 2026-11-24,
// Qwen3.8-27B UD-Q4_K_M): bit-identical and 0.67-0.93x its time on every
// screened shape.
extern "C" int hipengine_gguf_iq_wmma_prefill_coop64_r1_bf16_bf16_out(
    const void* x, const void* w, void* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    int quant, void* stream) {
  if (quant != 0) return int(hipErrorInvalidValue);
  return launch_iq_wmma_prefill_coop<0, 4, 8, uint16_t, 1>(
      x, w, out, int(rows), int(in_features), int(out_features), (hipStream_t)stream);
}

// Operation-complete dense IQ4_XS gate/up prefill dual: the raw-IQ port of
// the Q5 T16 dual. One 256-thread block owns a 32-column x 256-row tile for
// BOTH matrices; each activation K16 fragment feeds both matrices' WMMA
// chains, and the two LDS weight slabs are decoded once per block by all
// threads with the IQ4_XS fast path (one 136-byte block per 32-K scale
// group, d hoisted, fused LDS codebook). The epilogue rounds both
// accumulators to bf16 before the SiLU exactly like the unfused pair of
// singles, so the route is bit-exact with the two-singles path.
template <int Q = 0, typename scalar_t = uint16_t,
          int ROW_TILES_PER_WAVE = 2, int WAVES_PER_BLOCK = 8>
__launch_bounds__(WAVES_PER_BLOCK * 32, 1)
__global__ void gguf_iq_prefill_wmma_dual_silu_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int MATRICES = 2;
  constexpr int OUT_TILES_PER_BLOCK = 2;
  constexpr int OUT_COLS_PER_BLOCK = OUT_TILES_PER_BLOCK * 16;
  constexpr int ROWS_PER_WAVE = ROW_TILES_PER_WAVE * 16;
  constexpr int ROWS_PER_BLOCK = WAVES_PER_BLOCK * ROWS_PER_WAVE;
  constexpr int BLOCK_BYTES = iq_block_bytes<Q>();
  constexpr int BLOCK_ELEMS = iq_block_elements<Q>();
  constexpr int SLAB_STRIDE = QK_K + 16;
  union SharedStorage {
    half_t weights[MATRICES][OUT_COLS_PER_BLOCK * SLAB_STRIDE];
    uint16_t rounded[MATRICES][ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK];
  };
  __shared__ __align__(1024) SharedStorage shared;
  __shared__ float s_cb[512];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane16 = tid & 15;
  const int half_id = (tid & 31) >> 4;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int64_t block_row_base =
      static_cast<int64_t>(blockIdx.y) * ROWS_PER_BLOCK;
  const int64_t row_base = block_row_base + wave * ROWS_PER_WAVE;
  const int64_t blocks_per_row = in_features / BLOCK_ELEMS;
  const int64_t row_bytes = blocks_per_row * BLOCK_BYTES;
  const int64_t out_tiles = out_features / 16;
  const bool wave_active = row_base < rows;

  for (int i = tid; i < 512; i += WAVES_PER_BLOCK * 32) {
    const int byte = i & 255;
    const int nib = i >= 256 ? (byte >> 4) : (byte & 15);
    s_cb[i] = float(iq4_values[nib]);
  }
  __syncthreads();

  float8_t acc_a[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
  float8_t acc_b[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm)
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
      acc_a[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
      acc_b[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

  // Decode mapping: 32 (matrix, column-pair) units x 8 threads each; a
  // thread owns 32 consecutive K of one column pair - exactly one IQ4_XS
  // scale group of one 136-byte block.
  constexpr int NUM_DECODE_PAIRS = MATRICES * OUT_COLS_PER_BLOCK / 2;
  constexpr int DECODE_TPP = WAVES_PER_BLOCK * 32 / NUM_DECODE_PAIRS;
  static_assert(DECODE_TPP == 8, "8 threads per column pair");
  const int decode_pair = tid / DECODE_TPP;
  const int matrix = decode_pair / (OUT_COLS_PER_BLOCK / 2);
  const int col_pair = decode_pair % (OUT_COLS_PER_BLOCK / 2);
  const int col0 = col_pair * 2;
  const int k_segment = (tid % DECODE_TPP) * 32;
  // Each column clamps independently: for an incomplete 32-column block
  // the pair's second column can be == out_features, and reading its block
  // stream would run one row past the weight tensor. The decoded values
  // are garbage for out-of-range columns and never stored (the epilogue
  // guards result_col < out_features).
  const uint8_t* dec_base = matrix == 0 ? qweight_a : qweight_b;
  int64_t dec_col_offset[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int64_t col = col_tile_base * 16 + col0 + c;
    dec_col_offset[c] = (col < out_features ? col : out_features - 1) *
                        row_bytes;
  }

  for (int64_t blk = 0; blk < blocks_per_row * BLOCK_ELEMS / QK_K; ++blk) {
    const int64_t k_blk = blk * QK_K;
    {
      // Raw IQ4_XS blocks are per output column: the pair's two columns
      // have separate 136-byte block streams.
      static_assert(BLOCK_BYTES == 136 && BLOCK_ELEMS == 256);
      const int g = k_segment >> 5;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint8_t* block =
            dec_base + dec_col_offset[c] + (k_blk >> 8) * BLOCK_BYTES;
        const float d = fp16_bytes_to_float(block);
        const int hi_word = int(block[2]) | (int(block[3]) << 8);
        const int scale =
            (((block[4 + g / 2] >> (4 * (g & 1))) & 15) |
             (((hi_word >> (2 * g)) & 3) << 4)) - 32;
        const float ds = d * float(scale);
        const uint8_t* codes = block + 8 + g * 16;
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
          shared.weights[matrix][(col0 + c) * SLAB_STRIDE + k_segment + kk] =
              static_cast<half_t>(
                  ds * s_cb[((kk >> 4) << 8) + codes[kk & 15]]);
        }
      }
    }
    __syncthreads();

    if (wave_active) {
      const int64_t block_k_base = k_blk;
#pragma unroll 1
      for (int kt = 0; kt < QK_K / K_TILE; ++kt) {
        const int k_off = kt * K_TILE;
        half16_t a_reg[ROW_TILES_PER_WAVE];
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
          const int64_t input_row = row_base + tn * 16 + lane16;
          const bool valid_row = input_row < rows;
          a_reg[tn] = load_act_half16<scalar_t>(
              x + int64_t(valid_row ? input_row : 0) * in_features +
                  block_k_base + k_off);
          if (!valid_row) a_reg[tn] = half16_t{};
        }
#pragma unroll
        for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
          const int index = (tm * 16 + lane16) * SLAB_STRIDE + k_off;
          const half16_t b_a =
              *reinterpret_cast<const half16_t*>(&shared.weights[0][index]);
          const half16_t b_b =
              *reinterpret_cast<const half16_t*>(&shared.weights[1][index]);
#pragma unroll
          for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
            acc_a[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_a, acc_a[tm][tn]);
            acc_b[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_b, acc_b[tm][tn]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (wave_active) {
#pragma unroll
    for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
      const int local_col = tm * 16 + lane16;
      const int64_t out_col = col_tile_base * 16 + local_col;
      if (out_col >= out_features) continue;
#pragma unroll
      for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int local_row =
              wave * ROWS_PER_WAVE + tn * 16 + half_id + j * 2;
          const int64_t out_row = block_row_base + local_row;
          if (out_row < rows) {
            const int index = local_row * OUT_COLS_PER_BLOCK + local_col;
            shared.rounded[0][index] = float_to_bf16_bits(acc_a[tm][tn][j]);
            shared.rounded[1][index] = float_to_bf16_bits(acc_b[tm][tn][j]);
          }
        }
    }
  }
  __syncthreads();

  constexpr int RESULT_COUNT = ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK;
  for (int index = tid; index < RESULT_COUNT; index += WAVES_PER_BLOCK * 32) {
    const int local_row = index / OUT_COLS_PER_BLOCK;
    const int local_col = index - local_row * OUT_COLS_PER_BLOCK;
    const int64_t out_row = block_row_base + local_row;
    const int64_t result_col = col_tile_base * 16 + local_col;
    if (out_row < rows && result_col < out_features) {
      const float gate = bf16_bits_to_float(shared.rounded[0][index]);
      const float up = bf16_bits_to_float(shared.rounded[1][index]);
      const float sig = 1.0f / (1.0f + expf(-gate));
      out[out_row * out_features + result_col] =
          float_to_bf16_bits(gate * sig * up);
    }
  }
}

namespace {

int launch_iq_wmma_prefill_dual_silu(
    const void* x, const void* wa, const void* wb, void* out,
    int rows, int in_features, int out_features, hipStream_t stream) {
  if (!x || !wa || !wb || !out || rows <= 0 || in_features <= 0 ||
      out_features <= 0 || in_features % QK_K || out_features % 16)
    return int(hipErrorInvalidValue);
  dim3 grid((out_features + 31) / 32, (rows + 255) / 256);
  hipLaunchKernelGGL(
      (gguf_iq_prefill_wmma_dual_silu_kernel<0, uint16_t, 2, 8>),
      grid, dim3(256), 0, stream,
      static_cast<const uint16_t*>(x), static_cast<const uint8_t*>(wa),
      static_cast<const uint8_t*>(wb), static_cast<uint16_t*>(out), rows,
      in_features, out_features);
  return int(hipGetLastError());
}

}  // namespace

extern "C" int hipengine_gguf_iq_wmma_prefill_dual_silu_bf16_bf16_out(
    const void* x, const void* wa, const void* wb, void* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    void* stream) {
  return launch_iq_wmma_prefill_dual_silu(
      x, wa, wb, out, int(rows), int(in_features), int(out_features),
      (hipStream_t)stream);
}
