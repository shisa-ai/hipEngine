// Batched WMMA prefill GEMM for GGUF Q8_0 weights on gfx1100.
//
// Mirrors the structure of awq_fusedw4_prefill_fp16_kernel (see
// hipengine/kernels/hip_gfx1100/quant/paro_awq_gemv.hip): 32 threads per
// block (one wave32), each block computes a (AWQ_TILE_M x AWQ_TILE_N)
// output tile via __builtin_amdgcn_wmma_f32_16x16x16_f16_w32. The only
// algorithmic difference from the AWQ template is the inner K-tile dequant
// block, which here reads GGUF Q8_0 raw bytes (34 bytes per 32-K block:
// fp16 d + int8 qs[32]).
//
// See docs/GGUF.md "P8: real batched prefill GEMM" for the wider plan and
// the reference kernel catalog this file ports from.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

using half_t = _Float16;
typedef half_t __attribute__((ext_vector_type(16))) half16_t;
typedef uint16_t __attribute__((ext_vector_type(16))) bf16x16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

constexpr int Q8_0_BLOCK = 32;
constexpr int Q8_0_BLOCK_BYTES = 34;  // 2 byte fp16 d + 32 byte int8 qs
constexpr int K_TILE = 16;            // WMMA inner-K size
constexpr int K_TILES_PER_BLOCK = Q8_0_BLOCK / K_TILE;  // == 2

// ---- scalar conversion helpers (same shape as in gguf_k_gemv.hip) -------

__device__ inline float bf16_bits_to_float(uint16_t value) {
  union {
    uint32_t u32;
    float f32;
  } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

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

__device__ inline float fp16_bytes_to_float(const uint8_t* ptr) {
  uint16_t bits = static_cast<uint16_t>(ptr[0]) |
                  (static_cast<uint16_t>(ptr[1]) << 8);
  union {
    uint16_t u16;
    half_t f16;
  } in;
  in.u16 = bits;
  return static_cast<float>(in.f16);
}

template <typename scalar_t>
__device__ inline float scalar_to_float(scalar_t v) {
  return static_cast<float>(v);
}

template <>
__device__ inline float scalar_to_float<uint16_t>(uint16_t v) {
  return bf16_bits_to_float(v);
}

template <typename out_t>
__device__ inline void store_output(out_t* out, int64_t idx, float value) {
  out[idx] = static_cast<out_t>(value);
}

template <>
__device__ inline void store_output<uint16_t>(uint16_t* out, int64_t idx, float value) {
  out[idx] = float_to_bf16_bits(value);
}

// If FP16 operand narrowing overflows, recompute from the original input and
// raw Q8 bytes in FP32. Never clamp finite BF16/F32 values to the FP16 range.
template <typename scalar_t>
__device__ inline float finite_or_repair_raw_q8(
    float value, const scalar_t* x, const uint8_t* weights,
    int row, int col, int in_features) {
  if ((__float_as_uint(value) & 0x7f800000U) != 0x7f800000U) return value;
  const int blocks = in_features / Q8_0_BLOCK;
  const uint8_t* weight_row = weights +
      static_cast<int64_t>(col) * blocks * Q8_0_BLOCK_BYTES;
  const scalar_t* input = x + static_cast<int64_t>(row) * in_features;
  float sum = 0.0f;
  for (int block = 0; block < blocks; ++block) {
    const uint8_t* raw = weight_row + block * Q8_0_BLOCK_BYTES;
    const float scale = fp16_bytes_to_float(raw);
    const int8_t* quants = reinterpret_cast<const int8_t*>(raw + 2);
    for (int k = 0; k < Q8_0_BLOCK; ++k) {
      sum = fmaf(scalar_to_float(input[block * Q8_0_BLOCK + k]),
                 scale * static_cast<float>(quants[k]), sum);
    }
  }
  return sum;
}

// Load 16 K-elements from an activation row into a half16_t WMMA b operand.
// For fp16 input this is a single packed vector load. For bf16 / f32 input,
// each lane converts element-by-element. Per-K-tile lookups are 16 elements
// in row-contiguous memory; address arithmetic is identical across types.
template <typename scalar_t>
__device__ inline half16_t load_act_half16(const scalar_t* p) {
  half16_t out;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    out[i] = static_cast<half_t>(scalar_to_float<scalar_t>(p[i]));
  }
  return out;
}

template <>
__device__ inline half16_t load_act_half16<half_t>(const half_t* p) {
  // Fast path: direct vector load. Caller guarantees 16-element alignment
  // along the K axis (in_features % 32 == 0 and row stride == in_features).
  return *reinterpret_cast<const half16_t*>(p);
}

// -------------------------------------------------------------------------
// gguf_q8_0_prefill_wmma_kernel
//
// One block (wave32) computes a TM x TN tile of `out`, where
//   AWQ_TILE_M = TM rows of out_features (output columns of the GEMM),
//   AWQ_TILE_N = TN rows of `rows` (token rows / activation rows).
// `qweight` is raw Q8_0 byte stream: per output row `c`,
//   row_bytes = (in_features / 32) * 34
//   block b at offset c * row_bytes + b * 34
//     [0..1]  fp16 d
//     [2..33] int8 qs[32]
// -------------------------------------------------------------------------
template <typename scalar_t, typename out_t, int AWQ_TILE_M, int AWQ_TILE_N>
__launch_bounds__(32, 8)
__global__ void gguf_q8_0_prefill_wmma_kernel(
    const scalar_t* __restrict__ x,        // [rows, in_features]
    const uint8_t* __restrict__ qweight,   // [out_features, in_features]_q8_0
    out_t* __restrict__ out,               // [rows, out_features]
    int rows,
    int in_features,
    int out_features) {
  constexpr int TM = AWQ_TILE_M / 16;
  constexpr int TN = AWQ_TILE_N / 16;
  const int out_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int tid = threadIdx.x;
  const int row_start = row_tile * AWQ_TILE_N;
  const int out_start = out_tile * AWQ_TILE_M;
  if (row_start >= rows || out_start >= out_features) return;

  const int blocks_per_row = in_features / Q8_0_BLOCK;
  const int64_t row_bytes = static_cast<int64_t>(blocks_per_row) * Q8_0_BLOCK_BYTES;

  // Per-TM: which output column each WMMA lane writes / reads.
  // The PARO lane convention is reused unchanged: lanes 0..15 and 16..31
  // share the same 16 output columns but hold complementary acc slots.
  int my_out[TM];
  int safe_out[TM];
  #pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    my_out[tm] = out_start + tm * 16 + (tid & 15);
    safe_out[tm] = (my_out[tm] < out_features) ? my_out[tm] : (out_features - 1);
  }

  // Per-TN: which row each WMMA lane gathers activations from.
  int my_token[TN];
  int safe_token[TN];
  #pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    my_token[tn] = row_start + tn * 16 + (tid & 15);
    safe_token[tn] = (my_token[tn] < rows) ? my_token[tn] : (rows - 1);
  }

  // Output accumulators, one float8_t per (TM, TN) WMMA tile.
  float8_t acc[TM][TN];
  #pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      acc[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  // Iterate over Q8_0 blocks along the K axis. Each block carries
  // K_TILES_PER_BLOCK == 2 K-tiles of 16 elements.
  for (int blk = 0; blk < blocks_per_row; ++blk) {
    // Per-TM: pointer to this column's Q8_0 block in the raw byte stream
    // (one block has 1 fp16 d + 32 int8 qs).
    const uint8_t* block_ptr[TM];
    half_t d_h[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
      block_ptr[tm] = qweight + static_cast<int64_t>(safe_out[tm]) * row_bytes +
                      static_cast<int64_t>(blk) * Q8_0_BLOCK_BYTES;
      d_h[tm] = static_cast<half_t>(fp16_bytes_to_float(block_ptr[tm]));
    }

    const int g_k_base = blk * Q8_0_BLOCK;

    #pragma unroll
    for (int kt = 0; kt < K_TILES_PER_BLOCK; ++kt) {
      const int k_off = kt * K_TILE;

      // Activation tile: each WMMA b operand spans 16 K-elements of one
      // row. Lanes within a wave each hold the b operand for a distinct
      // token row in the TN partition.
      half16_t b_reg[TN];
      #pragma unroll
      for (int tn = 0; tn < TN; ++tn) {
        const scalar_t* x_row =
            x + static_cast<int64_t>(safe_token[tn]) * in_features;
        b_reg[tn] = load_act_half16<scalar_t>(x_row + g_k_base + k_off);
      }

      // Weight tile: a single half16_t per TM holding 16 dequantized K
      // weights of this column. Read 16 int8 quants from this column's
      // current Q8_0 block, multiply by the per-block fp16 scale.
      half16_t a_reg;
      #pragma unroll
      for (int tm = 0; tm < TM; ++tm) {
        const int8_t* qs =
            reinterpret_cast<const int8_t*>(block_ptr[tm] + 2);
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          a_reg[kk] =
              d_h[tm] * static_cast<half_t>(static_cast<float>(qs[k_off + kk]));
        }
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
          acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              a_reg, b_reg[tn], acc[tm][tn]);
        }
      }
    }
  }

  // Store back into out[row, col]. PARO's lane-to-output-slot mapping
  // (8 floats per lane, 2 cols per j-step, tid >> 4 selects half-wave)
  // is reused verbatim.
  #pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int out_row = row_start + tn * 16 + (tid & 15);
    if (out_row >= rows) continue;
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = out_start + tm * 16 + 2 * j + (tid >> 4);
        if (col < out_features) {
          const int64_t idx =
              static_cast<int64_t>(out_row) * out_features + col;
          store_output<out_t>(out, idx, finite_or_repair_raw_q8(
              static_cast<float>(acc[tm][tn][j]), x, qweight,
              out_row, col, in_features));
        }
      }
    }
  }
}

// -------------------------------------------------------------------------
// Launcher. Picks the templated kernel by (tile_m, tile_n).
// Supported tiles match the PARO defaults so the dispatch heuristic is
// reusable: TM in {16, 32, 64}, TN in {16, 32}.
// -------------------------------------------------------------------------
template <typename scalar_t, typename out_t>
int launch_gguf_q8_0_prefill_wmma(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % Q8_0_BLOCK) != 0 ||
      (tile_m != 16 && tile_m != 32 && tile_m != 64) ||
      (tile_n != 16 && tile_n != 32 && tile_n != 64)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>((out_features + tile_m - 1) / tile_m),
      static_cast<unsigned int>((rows + tile_n - 1) / tile_n));

#define HIPENGINE_LAUNCH_Q8_0_WMMA(TM, TN) \
  hipLaunchKernelGGL( \
      (gguf_q8_0_prefill_wmma_kernel<scalar_t, out_t, TM, TN>), \
      grid, \
      block, \
      0, \
      stream, \
      x, \
      qweight, \
      out, \
      static_cast<int>(rows), \
      static_cast<int>(in_features), \
      static_cast<int>(out_features)); \
  return static_cast<int>(hipGetLastError())

  if (tile_m == 16 && tile_n == 16) { HIPENGINE_LAUNCH_Q8_0_WMMA(16, 16); }
  if (tile_m == 32 && tile_n == 16) { HIPENGINE_LAUNCH_Q8_0_WMMA(32, 16); }
  if (tile_m == 16 && tile_n == 32) { HIPENGINE_LAUNCH_Q8_0_WMMA(16, 32); }
  if (tile_m == 32 && tile_n == 32) { HIPENGINE_LAUNCH_Q8_0_WMMA(32, 32); }
  if (tile_m == 64 && tile_n == 16) { HIPENGINE_LAUNCH_Q8_0_WMMA(64, 16); }
  if (tile_m == 16 && tile_n == 64) { HIPENGINE_LAUNCH_Q8_0_WMMA(16, 64); }
  if (tile_m == 32 && tile_n == 64) { HIPENGINE_LAUNCH_Q8_0_WMMA(32, 64); }
  if (tile_m == 64 && tile_n == 32) { HIPENGINE_LAUNCH_Q8_0_WMMA(64, 32); }
  // (64, 64) passes the range check above -- 64 is a legal value for both axes --
  // but is not instantiated: it wants 4096 accumulators, 128 floats per lane
  // against (32, 64)'s 64. It used to fall through to the unguarded (64, 32)
  // launch below, so a caller asking for it silently got a different tile.
  // Rejecting it here is the difference between a wrong answer and an error.
  return static_cast<int>(hipErrorInvalidValue);
#undef HIPENGINE_LAUNCH_Q8_0_WMMA
}

// -------------------------------------------------------------------------
// P9.C1 dual gate+up variant for the shared-expert prefill path.
//
// Same per-block compute as ``gguf_q8_0_prefill_wmma_kernel`` but with two
// weight tensors. The output is the row-major concatenated layout
// ``[rows, out_features_a + out_features_b]`` that ``silu_mul_dual_out_*``
// consumes directly (matching the P9.B3 decode-side dual). Each col_tile
// targets either the gate (``qweight_a``) or the up (``qweight_b``)
// weights based on ``out_tile * AWQ_TILE_M >= out_features_a``; callers
// must align ``out_features_a`` and ``out_features_b`` to ``AWQ_TILE_M``.
// -------------------------------------------------------------------------
template <typename scalar_t, typename out_t, int AWQ_TILE_M, int AWQ_TILE_N>
__launch_bounds__(32, 8)
__global__ void gguf_q8_0_prefill_dual_wmma_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features_a,
    int out_features_b) {
  constexpr int TM = AWQ_TILE_M / 16;
  constexpr int TN = AWQ_TILE_N / 16;
  const int out_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int tid = threadIdx.x;
  const int row_start = row_tile * AWQ_TILE_N;
  const int out_start = out_tile * AWQ_TILE_M;
  const int out_features_total = out_features_a + out_features_b;
  if (row_start >= rows || out_start >= out_features_total) return;

  const bool use_b = out_start >= out_features_a;
  const int local_out_start = use_b ? (out_start - out_features_a) : out_start;
  const int local_out_features = use_b ? out_features_b : out_features_a;
  const uint8_t* __restrict__ qweight = use_b ? qweight_b : qweight_a;

  const int blocks_per_row = in_features / Q8_0_BLOCK;
  const int64_t row_bytes = static_cast<int64_t>(blocks_per_row) * Q8_0_BLOCK_BYTES;

  int my_out[TM];
  int safe_out[TM];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    my_out[tm] = local_out_start + tm * 16 + (tid & 15);
    safe_out[tm] = (my_out[tm] < local_out_features) ? my_out[tm] : (local_out_features - 1);
  }

  int my_token[TN];
  int safe_token[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    my_token[tn] = row_start + tn * 16 + (tid & 15);
    safe_token[tn] = (my_token[tn] < rows) ? my_token[tn] : (rows - 1);
  }

  float8_t acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      acc[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  for (int blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* block_ptr[TM];
    half_t d_h[TM];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
      block_ptr[tm] = qweight + static_cast<int64_t>(safe_out[tm]) * row_bytes +
                      static_cast<int64_t>(blk) * Q8_0_BLOCK_BYTES;
      d_h[tm] = static_cast<half_t>(fp16_bytes_to_float(block_ptr[tm]));
    }

    const int g_k_base = blk * Q8_0_BLOCK;

#pragma unroll
    for (int kt = 0; kt < K_TILES_PER_BLOCK; ++kt) {
      const int k_off = kt * K_TILE;

      half16_t b_reg[TN];
#pragma unroll
      for (int tn = 0; tn < TN; ++tn) {
        const scalar_t* x_row =
            x + static_cast<int64_t>(safe_token[tn]) * in_features;
        b_reg[tn] = load_act_half16<scalar_t>(x_row + g_k_base + k_off);
      }

      half16_t a_reg;
#pragma unroll
      for (int tm = 0; tm < TM; ++tm) {
        const int8_t* qs =
            reinterpret_cast<const int8_t*>(block_ptr[tm] + 2);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          a_reg[kk] =
              d_h[tm] * static_cast<half_t>(static_cast<float>(qs[k_off + kk]));
        }
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
          acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              a_reg, b_reg[tn], acc[tm][tn]);
        }
      }
    }
  }

#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int out_row = row_start + tn * 16 + (tid & 15);
    if (out_row >= rows) continue;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int local_col = local_out_start + tm * 16 + 2 * j + (tid >> 4);
        if (local_col < local_out_features) {
          const int concat_col = use_b ? (out_features_a + local_col) : local_col;
          const int64_t idx =
              static_cast<int64_t>(out_row) * out_features_total + concat_col;
          store_output<out_t>(out, idx, finite_or_repair_raw_q8(
              static_cast<float>(acc[tm][tn][j]), x, qweight,
              out_row, local_col, in_features));
        }
      }
    }
  }
}

template <typename scalar_t, typename out_t>
int launch_gguf_q8_0_prefill_dual_wmma(
    const scalar_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features_a <= 0 || out_features_b <= 0 ||
      (in_features % Q8_0_BLOCK) != 0 ||
      (tile_m != 16 && tile_m != 32 && tile_m != 64) ||
      (tile_n != 16 && tile_n != 32 && tile_n != 64) ||
      (out_features_a % tile_m) != 0 || (out_features_b % tile_m) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_features_total = out_features_a + out_features_b;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>((out_features_total + tile_m - 1) / tile_m),
      static_cast<unsigned int>((rows + tile_n - 1) / tile_n));

#define HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(TM, TN) \
  hipLaunchKernelGGL( \
      (gguf_q8_0_prefill_dual_wmma_kernel<scalar_t, out_t, TM, TN>), \
      grid, \
      block, \
      0, \
      stream, \
      x, \
      qweight_a, \
      qweight_b, \
      out, \
      static_cast<int>(rows), \
      static_cast<int>(in_features), \
      static_cast<int>(out_features_a), \
      static_cast<int>(out_features_b)); \
  return static_cast<int>(hipGetLastError())

  if (tile_m == 16 && tile_n == 16) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(16, 16); }
  if (tile_m == 32 && tile_n == 16) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(32, 16); }
  if (tile_m == 16 && tile_n == 32) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(16, 32); }
  if (tile_m == 32 && tile_n == 32) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(32, 32); }
  if (tile_m == 64 && tile_n == 16) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(64, 16); }
  if (tile_m == 16 && tile_n == 64) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(16, 64); }
  if (tile_m == 32 && tile_n == 64) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(32, 64); }
  if (tile_m == 64 && tile_n == 32) { HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA(64, 32); }
  // Same as the single-output launcher above: the range check admits (64, 64)
  // and this chain does not implement it. It used to run (64, 32) instead.
  return static_cast<int>(hipErrorInvalidValue);
#undef HIPENGINE_LAUNCH_Q8_0_DUAL_WMMA
}

// -------------------------------------------------------------------------
// q8_0_selected_grouped_wmma_prefill kernel (#19 R9)
//
// Grouped selected-expert down projection for Q8_0 expert weights: one
// wave32 block computes a TILE_M x TILE_N output tile for ONE expert,
// selected per row-tile via the device-side tile_expert /
// expert_start_wmma arrays built by qwen35_moe_wmma_tile_map (the same
// contract as the promoted Q5_1 grouped WMMA down route). The weight
// slab for expert e starts at weights + e * out_features * row_bytes
// with row_bytes = (in_features / 32) * 34 (2-byte fp16 d + 32 int8 qs
// per block, no min term).
// -------------------------------------------------------------------------
template <int TILE_M, int TILE_N, bool BLOCK_SCALE = false, bool GUARD = false>
__launch_bounds__(32, 8)
__global__ void q8_0_selected_grouped_wmma_prefill_bf16_bf16_kernel(
    const uint16_t* __restrict__ input,            // [compact, in_features] bf16
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ weights,           // [experts, out, in] q8_0
    uint16_t* __restrict__ output,                 // [compact, out_features] bf16
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t row_bytes,
    int* risk_count = nullptr,
    int* risk_indices = nullptr) {
  constexpr int TM = TILE_M / 16;
  constexpr int TN = TILE_N / 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int out_start = static_cast<int>(blockIdx.x) * TILE_M;
  const int64_t row_tile = static_cast<int64_t>(blockIdx.y);
  if (out_start >= out_features) return;
  const int64_t expert = tile_expert[row_tile];
  if (expert < 0 || expert >= num_experts) return;
  const int64_t compact_start = expert_start_compact[expert];
  const int64_t compact_end = expert_start_compact[expert + 1];
  const int64_t expert_rows = compact_end - compact_start;
  const int64_t local_start = row_tile * 16 - expert_start_wmma[expert];
  if (expert_rows <= 0 || compact_start < 0 || compact_end > compact_rows) return;

  int my_out[TM];
  int safe_out[TM];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    my_out[tm] = out_start + tm * 16 + (tid & 15);
    safe_out[tm] = my_out[tm] < out_features ? my_out[tm] : out_features - 1;
  }
  int64_t local_row[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    local_row[tn] = local_start + tn * 16 + (tid & 15);
  }

  float8_t acc[TM][TN];
  float8_t magnitude[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      acc[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (GUARD) magnitude[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }
  const int blocks_per_row = static_cast<int>(in_features / Q8_0_BLOCK);
  for (int blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* block_ptr[TM];
    half_t d_h[TM];
    float x_abs[TN] = {};
    float8_t block_acc[TM][TN];
    if constexpr (BLOCK_SCALE) {
#pragma unroll
      for (int tm = 0; tm < TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
          block_acc[tm][tn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
      block_ptr[tm] =
          weights + (expert * out_features + safe_out[tm]) * row_bytes +
          static_cast<int64_t>(blk) * Q8_0_BLOCK_BYTES;
      d_h[tm] = static_cast<half_t>(fp16_bytes_to_float(block_ptr[tm]));
    }
#pragma unroll
    for (int kt = 0; kt < K_TILES_PER_BLOCK; ++kt) {
      const int k_off = kt * K_TILE;
      const int64_t k_base =
          static_cast<int64_t>(blk) * Q8_0_BLOCK + k_off;
      half16_t b_reg[TN];
      bf16x16_t b_bits[TN];
#pragma unroll
      for (int tn = 0; tn < TN; ++tn) {
        const int64_t bounded = local_row[tn] < expert_rows
            ? local_row[tn] : expert_rows - 1;
        const int64_t row = compact_start + bounded;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          if constexpr (BLOCK_SCALE) {
            b_bits[tn][kk] = input[row * in_features + k_base + kk];
            if constexpr (GUARD)
              x_abs[tn] += fabsf(bf16_bits_to_float(b_bits[tn][kk]));
          } else {
            b_reg[tn][kk] = static_cast<half_t>(bf16_bits_to_float(
                input[row * in_features + k_base + kk]));
          }
        }
      }
#pragma unroll
      for (int tm = 0; tm < TM; ++tm) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr[tm] + 2);
        half16_t a_reg;
        bf16x16_t a_bits;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          if constexpr (BLOCK_SCALE) {
            // Every int8 code is exactly representable in BF16.
            a_bits[kk] = static_cast<uint16_t>(
                __float_as_uint(static_cast<float>(qs[k_off + kk])) >> 16);
          } else {
            a_reg[kk] =
                d_h[tm] * static_cast<half_t>(static_cast<float>(qs[k_off + kk]));
          }
        }
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
          if constexpr (BLOCK_SCALE) {
            block_acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                a_bits, b_bits[tn], block_acc[tm][tn]);
          } else {
            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg, b_reg[tn], acc[tm][tn]);
          }
        }
      }
    }
    if constexpr (BLOCK_SCALE) {
      // WMMA accumulator columns differ from A-fragment lane ownership.
#pragma unroll
      for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float scale = __shfl(static_cast<float>(d_h[tm]), 2 * j + (tid >> 4));
#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            acc[tm][tn][j] += block_acc[tm][tn][j] * scale;
            if constexpr (GUARD)
              magnitude[tm][tn][j] += x_abs[tn] * (127.0f * fabsf(scale));
          }
        }
      }
    }
  }
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    if (local_row[tn] >= expert_rows) continue;
    const int64_t out_row = compact_start + local_row[tn];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = out_start + tm * 16 + 2 * j + (tid >> 4);
        if (col < out_features) {
          float value = acc[tm][tn][j];
          if constexpr (!BLOCK_SCALE) {
            // The GeGLU result can exceed FP16 range. Repair only the affected
            // dots, using the compact activation row and this expert's slab.
            value = finite_or_repair_raw_q8(
                value, input, weights + expert * out_features * row_bytes,
                out_row, col, in_features);
          }
          output[out_row * out_features + col] = float_to_bf16_bits(value);
          if constexpr (GUARD) {
            const uint32_t mid_bits = (__float_as_uint(value) & 0xffff0000U) | 0x8000U;
            const float distance = fabsf(value - __uint_as_float(mid_bits));
            // Empirical rounding-risk screen; full profile gates remain binding.
            const float error = 4.0f * 0x1p-23f * magnitude[tm][tn][j];
            if (!isfinite(value) || !isfinite(error) || distance <= error) {
              const int slot = atomicAdd(risk_count, 1);
              risk_indices[slot] = static_cast<int>(out_row * out_features + col);
            }
          }
        }
      }
    }
  }
}

__global__ void q8_0_selected_sparse_repair_kernel(
    const uint16_t* x, const int64_t* starts, const uint8_t* weights,
    uint16_t* output, const int* count, const int* indices,
    int capacity, int experts, int hidden, int outputs) {
  __shared__ float sums[4];
  const int total = min(*count, capacity);
  for (int64_t slot = blockIdx.x; slot < total; slot += gridDim.x) {
    const int index = indices[slot];
    const int row = index / outputs;
    const int col = index % outputs;
    int lo = 0, hi = experts;
    while (lo + 1 < hi) {
      const int mid = (lo + hi) / 2;
      if (starts[mid] <= row) lo = mid;
      else hi = mid;
    }
    const uint8_t* weight_row = weights +
        (static_cast<int64_t>(lo) * outputs + col) * (hidden / 32) * 34;
    float partial = 0.0f;
    // Unrolled for the same reason as the Q4_K dual and Q5_1 repairs: a
    // runtime trip count serializes the loads behind one dependent round trip.
    // The accumulation order is unchanged, so the repaired value is
    // bit-identical.
#pragma unroll 4
    for (int k = threadIdx.x; k < hidden; k += 128) {
      const uint8_t* block = weight_row + (k / 32) * 34;
      const float weight = fp16_bytes_to_float(block) *
          static_cast<float>(reinterpret_cast<const int8_t*>(block + 2)[k & 31]);
      partial += bf16_bits_to_float(x[static_cast<int64_t>(row) * hidden + k]) * weight;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
      partial += __shfl_down(partial, offset);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = partial;
    __syncthreads();
    if (threadIdx.x == 0) {
      float result = 0.0f;
      for (int wave = 0; wave < 4; ++wave) result += sums[wave];
      output[index] = float_to_bf16_bits(result);
    }
    __syncthreads();
  }
}

}  // namespace

// -------------------------------------------------------------------------
// C ABI exports. Naming matches the existing gguf_k_gemv.hip pattern:
//
//   hipengine_gguf_q8_0_wmma_prefill_<in>_<out>_out
//
// The Python registry binds these under the kernel keys
//   ("hip_gfx1100", "linear", "gguf_q8_0", "wmma_prefill_<in>_<out>_out").
// -------------------------------------------------------------------------

extern "C" int hipengine_gguf_q8_0_selected_grouped_wmma_prefill_compact_bf16_bf16_out(
    const void* input,
    const void* expert_start_compact,
    const void* expert_start_wmma,
    const void* tile_expert,
    const void* weights,
    void* output,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  if (!input || !expert_start_compact || !expert_start_wmma || !tile_expert ||
      !weights || !output || compact_rows <= 0 || num_experts <= 0 ||
      in_features <= 0 || (in_features % 32) || out_features <= 0 ||
      wmma_total_rows <= 0 || (wmma_total_rows % 16)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int tile_m = 32;
  constexpr int tile_n = 16;
  const int64_t row_bytes = (in_features / 32) * Q8_0_BLOCK_BYTES;
  hipLaunchKernelGGL(
      (q8_0_selected_grouped_wmma_prefill_bf16_bf16_kernel<tile_m, tile_n>),
      dim3(static_cast<uint32_t>((out_features + tile_m - 1) / tile_m),
           static_cast<uint32_t>(wmma_total_rows / tile_n)),
      dim3(32), 0, stream,
      static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start_compact),
      static_cast<const int64_t*>(expert_start_wmma),
      static_cast<const int64_t*>(tile_expert),
      static_cast<const uint8_t*>(weights),
      static_cast<uint16_t*>(output),
      compact_rows, num_experts, in_features, out_features, row_bytes);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_selected_grouped_blockscale_prefill_bf16_bf16_out(
    const void* input, const void* expert_start_compact,
    const void* expert_start_wmma, const void* tile_expert,
    const void* weights, void* output, int64_t compact_rows,
    int64_t num_experts, int64_t in_features, int64_t out_features,
    int64_t wmma_total_rows, hipStream_t stream) {
  if (!input || !expert_start_compact || !expert_start_wmma || !tile_expert ||
      !weights || !output || compact_rows <= 0 || num_experts <= 0 ||
      in_features <= 0 || (in_features % 32) || out_features <= 0 ||
      wmma_total_rows <= 0 || (wmma_total_rows % 16))
    return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(
      (q8_0_selected_grouped_wmma_prefill_bf16_bf16_kernel<32, 16, true>),
      dim3(static_cast<uint32_t>((out_features + 31) / 32),
           static_cast<uint32_t>(wmma_total_rows / 16)),
      dim3(32), 0, stream,
      static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start_compact),
      static_cast<const int64_t*>(expert_start_wmma),
      static_cast<const int64_t*>(tile_expert),
      static_cast<const uint8_t*>(weights), static_cast<uint16_t*>(output),
      compact_rows, num_experts, in_features, out_features,
      (in_features / 32) * Q8_0_BLOCK_BYTES);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_selected_grouped_blockscale_guarded(
    const void* input, const void* starts, const void* wmma_starts,
    const void* tiles, const void* weights, void* output,
    void* risk_count, void* risk_indices, int64_t capacity,
    int64_t rows, int64_t experts, int64_t hidden, int64_t outputs,
    int64_t total_rows, hipStream_t stream) {
  if (!input || !starts || !wmma_starts || !tiles || !weights || !output ||
      !risk_count || !risk_indices || rows <= 0 || experts <= 0 ||
      hidden <= 0 || hidden % 32 || outputs <= 0 || total_rows <= 0 ||
      total_rows % 16 || rows > INT32_MAX || experts > INT32_MAX ||
      hidden > INT32_MAX || outputs > INT32_MAX || total_rows > INT32_MAX ||
      capacity < rows * outputs || capacity > INT32_MAX)
    return static_cast<int>(hipErrorInvalidValue);
  hipError_t error = hipMemsetAsync(risk_count, 0, sizeof(int), stream);
  if (error != hipSuccess) return static_cast<int>(error);
  hipLaunchKernelGGL(
      (q8_0_selected_grouped_wmma_prefill_bf16_bf16_kernel<32, 16, true, true>),
      dim3(static_cast<uint32_t>((outputs + 31) / 32),
           static_cast<uint32_t>(total_rows / 16)), dim3(32), 0, stream,
      static_cast<const uint16_t*>(input), static_cast<const int64_t*>(starts),
      static_cast<const int64_t*>(wmma_starts), static_cast<const int64_t*>(tiles),
      static_cast<const uint8_t*>(weights), static_cast<uint16_t*>(output),
      rows, experts, hidden, outputs, (hidden / 32) * 34,
      static_cast<int*>(risk_count), static_cast<int*>(risk_indices));
  error = hipGetLastError();
  if (error != hipSuccess) return static_cast<int>(error);
  hipLaunchKernelGGL(q8_0_selected_sparse_repair_kernel,
      dim3(static_cast<uint32_t>(capacity < 4096 ? capacity : 4096)), dim3(128), 0, stream,
      static_cast<const uint16_t*>(input), static_cast<const int64_t*>(starts),
      static_cast<const uint8_t*>(weights), static_cast<uint16_t*>(output),
      static_cast<const int*>(risk_count), static_cast<const int*>(risk_indices),
      static_cast<int>(capacity), static_cast<int>(experts),
      static_cast<int>(hidden), static_cast<int>(outputs));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<uint16_t, uint16_t>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_bf16_fp16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<uint16_t, half_t>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<uint16_t, float>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_fp16_bf16_out(
    const half_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<half_t, uint16_t>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_fp16_fp16_out(
    const half_t* x,
    const uint8_t* qweight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<half_t, half_t>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_dual_gate_up_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_dual_wmma<uint16_t, uint16_t>(
      x, qweight_a, qweight_b, out, rows, in_features,
      out_features_a, out_features_b, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_dual_gate_up_fp16_fp16_out(
    const half_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_dual_wmma<half_t, half_t>(
      x, qweight_a, qweight_b, out, rows, in_features,
      out_features_a, out_features_b, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_fp16_f32_out(
    const half_t* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<half_t, float>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_f32_bf16_out(
    const float* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<float, uint16_t>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_f32_fp16_out(
    const float* x,
    const uint8_t* qweight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<float, half_t>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

extern "C" int hipengine_gguf_q8_0_wmma_prefill_f32_f32_out(
    const float* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_gguf_q8_0_prefill_wmma<float, float>(
      x, qweight, out, rows, in_features, out_features, tile_m, tile_n, stream);
}

// -------------------------------------------------------------------------
// P1 device-driven grouped Q8_0 down owner.
//
// Replaces the Q8 path's ``group_expert_start`` D2H copy + Python loop over
// 512 experts with a single device-driven launch that reads ``expert_start``
// on-device and iterates experts internally (fixed worker grid, no host
// roundtrip). Mirrors the Q5_1 ``q5_1_selected_grouped_prefill_bf16_bf16_kernel``
// device-driven grouped dataflow.
//
// ABI:
//   input[compact_rows, in_features]          (bf16)
//   expert_start[num_experts + 1]             (int64, on device)
//   weights[experts, out_features, in_features]_q8_0  (raw bytes)
//   output[compact_rows, out_features]        (bf16)
// -------------------------------------------------------------------------
__device__ inline float q8_0_dequant(const uint8_t* block, int index) {
  // block_q8_0: 2-byte fp16 scale d, then 32 int8 quants.
  const float d = fp16_bytes_to_float(block);
  const int8_t q = static_cast<int8_t>(block[2 + index]);
  return d * static_cast<float>(q);
}

template <int ROW_BATCH, int OUT_BATCH>
__global__ void q8_0_selected_grouped_prefill_bf16_bf16_kernel(
    const uint16_t* __restrict__ input,
    const int64_t* __restrict__ expert_start,
    const uint8_t* __restrict__ weights,
    uint16_t* __restrict__ output,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t row_bytes) {
  extern __shared__ float partial[];
  const int64_t out_base = blockIdx.x * OUT_BATCH;
  if (out_base >= out_features) return;
  for (int64_t expert = blockIdx.y; expert < num_experts; expert += gridDim.y) {
    const int64_t start = expert_start[expert];
    const int64_t end = expert_start[expert + 1];
    if (start < 0 || end < start || end > compact_rows || start == end) continue;
#pragma unroll
    for (int out_offset = 0; out_offset < OUT_BATCH; ++out_offset) {
      const int64_t out = out_base + out_offset;
      if (out >= out_features) break;
      const uint8_t* weight_row = weights
          + (expert * out_features + out) * row_bytes;
      for (int64_t base = start; base < end; base += ROW_BATCH) {
        float value[ROW_BATCH] = {};
        for (int64_t column = threadIdx.x; column < in_features;
             column += blockDim.x) {
          const int64_t block_index = column / Q8_0_BLOCK;
          const int within = static_cast<int>(column & (Q8_0_BLOCK - 1));
          const uint8_t* block = weight_row + block_index * Q8_0_BLOCK_BYTES;
          const float weight = q8_0_dequant(block, within);
#pragma unroll
          for (int row = 0; row < ROW_BATCH; ++row) {
            const int64_t compact_row = base + row;
            if (compact_row < end) {
              value[row] += bf16_bits_to_float(
                  input[compact_row * in_features + column]) * weight;
            }
          }
        }
#pragma unroll
        for (int row = 0; row < ROW_BATCH; ++row) {
          partial[row * blockDim.x + threadIdx.x] = value[row];
        }
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
          if (threadIdx.x < stride) {
#pragma unroll
            for (int row = 0; row < ROW_BATCH; ++row) {
              partial[row * blockDim.x + threadIdx.x] +=
                  partial[row * blockDim.x + threadIdx.x + stride];
            }
          }
          __syncthreads();
        }
        if (threadIdx.x == 0) {
#pragma unroll
          for (int row = 0; row < ROW_BATCH; ++row) {
            const int64_t compact_row = base + row;
            if (compact_row < end) {
              output[compact_row * out_features + out] =
                  float_to_bf16_bits(partial[row * blockDim.x]);
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

extern "C" int hipengine_gguf_q8_0_selected_grouped_prefill_compact_bf16_bf16_out(
    const void* input,
    const void* expert_start,
    const void* weights,
    void* output,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!input || !expert_start || !weights || !output || compact_rows <= 0 ||
      num_experts <= 0 || in_features <= 0 || (in_features % Q8_0_BLOCK) ||
      out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  constexpr int row_batch = 8;
  const int64_t row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  hipLaunchKernelGGL(
      (q8_0_selected_grouped_prefill_bf16_bf16_kernel<row_batch, 1>),
      dim3(static_cast<uint32_t>(out_features), static_cast<uint32_t>(num_experts)),
      dim3(threads), row_batch * threads * sizeof(float), stream,
      static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start),
      static_cast<const uint8_t*>(weights), static_cast<uint16_t*>(output),
      compact_rows, num_experts, in_features, out_features, row_bytes);
  return static_cast<int>(hipGetLastError());
}
