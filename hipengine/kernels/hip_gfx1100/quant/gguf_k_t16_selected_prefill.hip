// Compact selected-MoE WMMA prefill for GGUF Q4_K/Q5_K/Q6_K T16 tile layouts.
//
// P10.B2 / P10.B3: ports the structure of gguf_k_selected_prefill.hip
// (raw Q5_K/Q6_K selected single-output WMMA prefill) to consume the
// resident T16 tile layout defined in hipengine/quant/gguf_t16.py:
//
//   Q4T16 tiles[E, out_tiles16, blocks_per_row, 2368]
//   Q5T16 tiles[E, out_tiles16, blocks_per_row, 2880]
//   Q6T16 tiles[E, out_tiles16, blocks_per_row, 3360]
//
// One wave32 block computes a 16x16 output tile for one compact selected-MoE
// row tile.  Accumulation stays FP32, input WMMA operands are half, output is
// BF16/FP16 to match the raw-Q5/Q6 kernel.  Tile dispatch shape matches the
// existing raw 16x16 legacy variant (no TM/TN expansion), keeping the
// compact MoE scheduler ABI shared with Q4T16 selected-dual.

#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS
#define HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS 2
#endif

namespace {

using half_t = _Float16;
typedef half_t __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

constexpr int QK_K = 256;
constexpr int T16_COLS = 16;
constexpr int Q4_SUBBLOCK = 32;
constexpr int Q4_SUBBLOCKS = 8;
constexpr int Q6_GROUPS16 = 16;
constexpr int K_TILE = 16;
constexpr int K_TILES_PER_SUBBLOCK = Q4_SUBBLOCK / K_TILE;  // == 2
constexpr int K_TILES_PER_BLOCK = QK_K / K_TILE;            // == 16

// ---- Q4T16 layout (matches hipengine/quant/gguf_q4_k.py) ----------------
constexpr int Q4_T16_D_OFFSET = 0;
constexpr int Q4_T16_DMIN_OFFSET = Q4_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q4_T16_SCALE_OFFSET = Q4_T16_DMIN_OFFSET + T16_COLS * 2;
constexpr int Q4_T16_MIN_OFFSET = Q4_T16_SCALE_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q4_T16_Q_OFFSET = Q4_T16_MIN_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q4_T16_BLOCK_BYTES = Q4_T16_Q_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 2);
constexpr int Q4_QMICRO_T16_D_OFFSET = 0;
constexpr int Q4_QMICRO_T16_DMIN_OFFSET =
    Q4_QMICRO_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q4_QMICRO_T16_META_OFFSET =
    Q4_QMICRO_T16_DMIN_OFFSET + T16_COLS * 2;
constexpr int Q4_QMICRO_T16_Q_OFFSET =
    Q4_QMICRO_T16_META_OFFSET + 2 * Q4_SUBBLOCKS * (T16_COLS / 4) * 3;
constexpr int Q4_QMICRO_T16_BLOCK_BYTES =
    Q4_QMICRO_T16_Q_OFFSET +
    Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 2);
constexpr int Q4_EXPANDED_META_BYTES = 2 * Q4_SUBBLOCKS * T16_COLS;

// ---- Q5T16 layout (matches hipengine/quant/gguf_t16.py) ----------------
constexpr int Q5_T16_D_OFFSET = 0;
constexpr int Q5_T16_DMIN_OFFSET = Q5_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q5_T16_SCALE_OFFSET = Q5_T16_DMIN_OFFSET + T16_COLS * 2;
constexpr int Q5_T16_MIN_OFFSET = Q5_T16_SCALE_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q5_T16_QL_OFFSET = Q5_T16_MIN_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q5_T16_QH_OFFSET = Q5_T16_QL_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 2);
constexpr int Q5_T16_BLOCK_BYTES = Q5_T16_QH_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 8);
constexpr int Q5_QMICRO_T16_D_OFFSET = 0;
constexpr int Q5_QMICRO_T16_DMIN_OFFSET = Q5_QMICRO_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q5_QMICRO_T16_META_OFFSET = Q5_QMICRO_T16_DMIN_OFFSET + T16_COLS * 2;
constexpr int Q5_QMICRO_T16_QL_OFFSET = Q5_QMICRO_T16_META_OFFSET + 2 * Q4_SUBBLOCKS * (T16_COLS / 4) * 3;
constexpr int Q5_QMICRO_T16_QH_OFFSET = Q5_QMICRO_T16_QL_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 2);
constexpr int Q5_QMICRO_T16_BLOCK_BYTES = Q5_QMICRO_T16_QH_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 8);

// ---- Q6T16 layout (matches hipengine/quant/gguf_t16.py) ----------------
constexpr int Q6_T16_D_OFFSET = 0;
constexpr int Q6_T16_SCALE_OFFSET = Q6_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q6_T16_QL_OFFSET = Q6_T16_SCALE_OFFSET + Q6_GROUPS16 * T16_COLS;
constexpr int Q6_T16_QH_OFFSET = Q6_T16_QL_OFFSET + QK_K * (T16_COLS / 2);
constexpr int Q6_T16_BLOCK_BYTES = Q6_T16_QH_OFFSET + QK_K * (T16_COLS / 4);

// ---- scalar conversion helpers (identical to gguf_q4_k_t16_selected_prefill.hip) ----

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

__device__ inline float fp16_bits_to_float(uint16_t bits) {
  union {
    uint16_t u16;
    half_t f16;
  } in;
  in.u16 = bits;
  return static_cast<float>(in.f16);
}

__device__ inline float fp16_bytes_to_float(const uint8_t* ptr) {
  const uint16_t bits = static_cast<uint16_t>(ptr[0]) |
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

template <typename scalar_t>
__device__ inline scalar_t float_to_scalar(float v) {
  return static_cast<scalar_t>(v);
}

template <>
__device__ inline uint16_t float_to_scalar<uint16_t>(float v) {
  return float_to_bf16_bits(v);
}

__device__ inline float8_t zero_float8() {
  return float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

__device__ inline void compensated_wmma_accumulate(
    const half16_t a,
    const half16_t b,
    float8_t* sum,
    float8_t* compensation) {
  const float8_t partial = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
      a, b, zero_float8());
  const float8_t corrected = partial - *compensation;
  const float8_t next_sum = *sum + corrected;
  *compensation = (next_sum - *sum) - corrected;
  *sum = next_sum;
}

template <typename scalar_t>
__device__ inline half16_t load_compact_row_half16(
    const scalar_t* __restrict__ x,
    int64_t compact_row,
    int64_t in_features,
    int64_t k_base,
    bool valid_row) {
  half16_t out;
  if (valid_row) {
    const scalar_t* __restrict__ row = x + compact_row * in_features + k_base;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      out[i] = static_cast<half_t>(scalar_to_float<scalar_t>(row[i]));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = static_cast<half_t>(0.0f);
  }
  return out;
}

template <>
__device__ inline half16_t load_compact_row_half16<uint16_t>(
    const uint16_t* __restrict__ x,
    int64_t compact_row,
    int64_t in_features,
    int64_t k_base,
    bool valid_row) {
  if (!valid_row) {
    half16_t out;
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = static_cast<half_t>(0.0f);
    return out;
  }
  const uint16_t* __restrict__ ptr =
      x + compact_row * in_features + k_base;
  const uint4 a = *reinterpret_cast<const uint4*>(ptr);
  const uint4 b = *reinterpret_cast<const uint4*>(ptr + 8);
  const uint32_t words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  union {
    uint32_t u[8];
    half16_t h;
  } out;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t w = words[i];
    union {
      uint32_t u;
      float f;
    } lo, hi;
    lo.u = w << 16;
    hi.u = w & 0xFFFF0000u;
    union {
      half_t h[2];
      uint32_t u;
    } pair;
    pair.h[0] = static_cast<half_t>(lo.f);
    pair.h[1] = static_cast<half_t>(hi.f);
    out.u[i] = pair.u;
  }
  return out.h;
}

template <>
__device__ inline half16_t load_compact_row_half16<half_t>(
    const half_t* __restrict__ x,
    int64_t compact_row,
    int64_t in_features,
    int64_t k_base,
    bool valid_row) {
  if (!valid_row) {
    half16_t out;
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = static_cast<half_t>(0.0f);
    return out;
  }
  return *reinterpret_cast<const half16_t*>(x + compact_row * in_features + k_base);
}

template <int qtype, bool qmicro = false>
__host__ __device__ constexpr int qtype_block_bytes() {
  if constexpr (qtype == 4) {
    return Q4_T16_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    return qmicro ? Q5_QMICRO_T16_BLOCK_BYTES : Q5_T16_BLOCK_BYTES;
  } else {
    return Q6_T16_BLOCK_BYTES;
  }
}

__device__ inline const uint8_t* k_t16_tile_ptr(
    const uint8_t* __restrict__ tiles,
    int64_t expert_id,
    int64_t out_tile,
    int64_t block_idx,
    int64_t out_tiles,
    int64_t blocks_per_row,
    int tile_bytes) {
  const int64_t tile_index = (expert_id * out_tiles + out_tile) * blocks_per_row + block_idx;
  return tiles + tile_index * static_cast<int64_t>(tile_bytes);
}

// Q4T16 dequant: same 4-bit value and per-subblock scale/min math as GGUF
// block_q4_K, with columns transposed into the T16 replacement layout.
__device__ inline uint8_t q4_t16_quant(
    const uint8_t* __restrict__ tile,
    int subblock,
    int lane32,
    int col) {
  const uint8_t packed = tile[Q4_T16_Q_OFFSET +
                              (subblock * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) +
                              (col >> 1)];
  return (col & 1) ? (packed >> 4) : (packed & 0x0Fu);
}

__device__ inline uint8_t q4_qmicro_t16_quant(
    const uint8_t* __restrict__ tile,
    int subblock,
    int lane32,
    int col) {
  const uint8_t packed = tile[Q4_QMICRO_T16_Q_OFFSET +
                              (subblock * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) +
                              (col >> 1)];
  return (col & 1) ? (packed >> 4) : (packed & 0x0Fu);
}

// Q5T16 dequant: ``col`` is the column inside the 16-col tile slab; the kernel
// pre-loads d/dmin/scale/min once per (subblock, col) so the hot WMMA inner
// loop only does the K-tile-local low / high nibble assembly.
__device__ inline uint8_t qmicro_coefficient(
    const uint8_t* __restrict__ tile,
    int plane,
    int subblock,
    int col) {
  const int record = ((plane * Q4_SUBBLOCKS + subblock) * (T16_COLS / 4)) + (col >> 2);
  const uint8_t* __restrict__ ptr = tile + Q5_QMICRO_T16_META_OFFSET + record * 3;
  const uint32_t word = static_cast<uint32_t>(ptr[0]) |
                        (static_cast<uint32_t>(ptr[1]) << 8) |
                        (static_cast<uint32_t>(ptr[2]) << 16);
  return static_cast<uint8_t>((word >> (6 * (col & 3))) & 0x3Fu);
}

// Load one packed record for an adjacent even column pair. Both coefficients
// always reside in the same 24-bit quartet, so this avoids independently
// reconstructing the same record twice in dense dual-Q4 prefill.
__device__ inline uint32_t qmicro_unpack_record(
    const uint8_t* __restrict__ ptr) {
  const uint32_t word = static_cast<uint32_t>(ptr[0]) |
                        (static_cast<uint32_t>(ptr[1]) << 8) |
                        (static_cast<uint32_t>(ptr[2]) << 16);
  return (word & 0x3Fu) |
         (((word >> 6) & 0x3Fu) << 8) |
         (((word >> 12) & 0x3Fu) << 16) |
         (((word >> 18) & 0x3Fu) << 24);
}

__device__ inline uint16_t qmicro_coefficient_pair(
    const uint8_t* __restrict__ tile,
    int plane,
    int subblock,
    int even_col) {
  const int record =
      ((plane * Q4_SUBBLOCKS + subblock) * (T16_COLS / 4)) +
      (even_col >> 2);
  const uint8_t* __restrict__ ptr =
      tile + Q4_QMICRO_T16_META_OFFSET + record * 3;
  const uint32_t word = static_cast<uint32_t>(ptr[0]) |
                        (static_cast<uint32_t>(ptr[1]) << 8) |
                        (static_cast<uint32_t>(ptr[2]) << 16);
  const uint32_t pair = (word >> (6 * (even_col & 3))) & 0xFFFu;
  return static_cast<uint16_t>(
      (pair & 0x3Fu) | (((pair >> 6) & 0x3Fu) << 8));
}

template <bool qmicro = false>
__device__ inline uint8_t q5_t16_quant(
    const uint8_t* __restrict__ tile,
    int subblock,
    int lane32,
    int col) {
  constexpr int ql_offset = qmicro ? Q5_QMICRO_T16_QL_OFFSET : Q5_T16_QL_OFFSET;
  constexpr int qh_offset = qmicro ? Q5_QMICRO_T16_QH_OFFSET : Q5_T16_QH_OFFSET;
  const uint8_t low_packed = tile[ql_offset +
                                  (subblock * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) +
                                  (col >> 1)];
  const uint8_t low = (col & 1) ? (low_packed >> 4) : (low_packed & 0x0Fu);
  const uint8_t high_packed = tile[qh_offset +
                                   (subblock * Q4_SUBBLOCK + lane32) * (T16_COLS / 8) +
                                   (col >> 3)];
  const uint8_t high = (high_packed >> (col & 7)) & 0x01u;
  return low | (high << 4);
}

// Q6T16 dequant: signed 6-bit values with per-group16 int8 scales (no min).
__device__ inline int q6_t16_quant(
    const uint8_t* __restrict__ tile,
    int k_in_block,
    int col) {
  const uint8_t low_packed = tile[Q6_T16_QL_OFFSET + k_in_block * (T16_COLS / 2) + (col >> 1)];
  const uint8_t low = (col & 1) ? (low_packed >> 4) : (low_packed & 0x0Fu);
  const uint8_t high_packed = tile[Q6_T16_QH_OFFSET + k_in_block * (T16_COLS / 4) + (col >> 2)];
  const uint8_t high = (high_packed >> (2 * (col & 3))) & 0x03u;
  return static_cast<int>(low | (high << 4)) - 32;
}

bool valid_selected_k_t16_common(
    const void* x,
    const void* expert_start_compact,
    const void* expert_start_wmma,
    const void* tile_expert,
    const void* tiles,
    const void* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    int64_t wmma_total_rows) {
  return x != nullptr && expert_start_compact != nullptr && expert_start_wmma != nullptr &&
      tile_expert != nullptr && tiles != nullptr && out != nullptr &&
      compact_rows > 0 && in_features > 0 && out_features > 0 &&
      (out_features % T16_COLS) == 0 &&
      num_experts > 0 && wmma_total_rows > 0 && (wmma_total_rows % 16) == 0 &&
      (in_features % QK_K) == 0;
}

// One wave32 block computes a 16x16 tile of one compact selected-MoE down
// projection output.  Lane mapping mirrors the raw Q5/Q6 selected legacy
// kernel: lane16 indexes the column within the tile, half_id selects which
// row-half stores from the float8 accumulator on writeback.
template <typename scalar_t, int qtype, bool qmicro = false>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_k_t16_selected_wmma_prefill_compact_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ tiles,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    int64_t wmma_total_rows) {
  static_assert(qtype == 4 || qtype == 5 || qtype == 6, "qtype must be 4, 5, or 6");
  const int col_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane16 = tid & 15;
  const int half_id = tid >> 4;

  const int64_t col_start = static_cast<int64_t>(col_tile) * 16;
  if (col_start >= out_features) return;

  const int64_t expert_id = tile_expert[row_tile];
  if (expert_id < 0 || expert_id >= num_experts) return;

  const int64_t compact_base = expert_start_compact[expert_id];
  const int64_t expert_count = expert_start_compact[expert_id + 1] - compact_base;
  const int64_t wmma_base = expert_start_wmma[expert_id];
  const int64_t row_start_in_wmma = static_cast<int64_t>(row_tile) * 16;
  const int64_t tile_row_in_expert = row_start_in_wmma - wmma_base;

  const int64_t out_col = col_start + lane16;
  const int64_t local_row = tile_row_in_expert + lane16;
  const bool valid_row = local_row < expert_count;
  const int64_t compact_row = valid_row ? (compact_base + local_row) : 0;
  const bool valid_col = out_col < out_features;
  const int col_in_slab = static_cast<int>(out_col & (T16_COLS - 1));
  const int64_t out_tile_index = out_col / T16_COLS;

  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;
  constexpr int tile_bytes = qtype_block_bytes<qtype, qmicro>();

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* __restrict__ tile = valid_col
        ? k_t16_tile_ptr(tiles, expert_id, out_tile_index, blk, out_tiles, blocks_per_row, tile_bytes)
        : tiles;
    const int64_t g_k_base = blk * QK_K;

    // HIP 7.2 over-unrolls these gfx1100 outer quant-block loops and spills
    // the live WMMA fragments. Keep only the inner K16 work unrolled there;
    // gfx1151 retains the independently validated fully-unrolled schedule.
    if constexpr (qtype == 4) {
      const float d_f = valid_col ? fp16_bytes_to_float(tile + Q4_T16_D_OFFSET + col_in_slab * 2) : 0.0f;
      const float dmin_f = valid_col ? fp16_bytes_to_float(tile + Q4_T16_DMIN_OFFSET + col_in_slab * 2) : 0.0f;
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
        const float scale_f = valid_col
            ? d_f * static_cast<float>(tile[Q4_T16_SCALE_OFFSET + sb * T16_COLS + col_in_slab])
            : 0.0f;
        const float min_f = valid_col
            ? dmin_f * static_cast<float>(tile[Q4_T16_MIN_OFFSET + sb * T16_COLS + col_in_slab])
            : 0.0f;
#pragma unroll
        for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
          const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
          const int64_t k_base = g_k_base + k_off;
          const half16_t a_reg = load_compact_row_half16<scalar_t>(
              x, compact_row, in_features, k_base, valid_row);
          half16_t b_reg;
          if (valid_col) {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
              const int lane32 = kt * K_TILE + kk;
              const uint8_t q = q4_t16_quant(tile, sb, lane32, col_in_slab);
              b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
            }
          } else {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
          }
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
        }
      }
    } else if constexpr (qtype == 5) {
      constexpr int d_offset = qmicro ? Q5_QMICRO_T16_D_OFFSET : Q5_T16_D_OFFSET;
      constexpr int dmin_offset = qmicro ? Q5_QMICRO_T16_DMIN_OFFSET : Q5_T16_DMIN_OFFSET;
      const float d_f = valid_col ? fp16_bytes_to_float(tile + d_offset + col_in_slab * 2) : 0.0f;
      const float dmin_f = valid_col ? fp16_bytes_to_float(tile + dmin_offset + col_in_slab * 2) : 0.0f;
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
        const uint8_t scale = valid_col
            ? (qmicro
                   ? qmicro_coefficient(tile, 0, sb, col_in_slab)
                   : tile[Q5_T16_SCALE_OFFSET + sb * T16_COLS + col_in_slab])
            : 0;
        const uint8_t minv = valid_col
            ? (qmicro
                   ? qmicro_coefficient(tile, 1, sb, col_in_slab)
                   : tile[Q5_T16_MIN_OFFSET + sb * T16_COLS + col_in_slab])
            : 0;
        const float scale_f = d_f * static_cast<float>(scale);
        const float min_f = dmin_f * static_cast<float>(minv);
#pragma unroll
        for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
          const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
          const int64_t k_base = g_k_base + k_off;
          const half16_t a_reg = load_compact_row_half16<scalar_t>(
              x, compact_row, in_features, k_base, valid_row);
          half16_t b_reg;
          if (valid_col) {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
              const int lane32 = kt * K_TILE + kk;
              const uint8_t q = q5_t16_quant<qmicro>(tile, sb, lane32, col_in_slab);
              b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
            }
          } else {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
          }
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
        }
      }
    } else {  // qtype == 6
      const float d_f = valid_col ? fp16_bytes_to_float(tile + Q6_T16_D_OFFSET + col_in_slab * 2) : 0.0f;
      const int8_t* __restrict__ scales =
          reinterpret_cast<const int8_t*>(tile + Q6_T16_SCALE_OFFSET);
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
      for (int kt = 0; kt < K_TILES_PER_BLOCK; ++kt) {
        const int k_off = kt * K_TILE;
        const int64_t k_base = g_k_base + k_off;
        const half16_t a_reg = load_compact_row_half16<scalar_t>(
            x, compact_row, in_features, k_base, valid_row);
        half16_t b_reg;
        if (valid_col) {
          // 16 consecutive K-elements fall into one group16, sharing one scale.
          const int g16 = k_off >> 4;
          const float scale_f = d_f * static_cast<float>(scales[g16 * T16_COLS + col_in_slab]);
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int k_in_block = k_off + kk;
            const int q = q6_t16_quant(tile, k_in_block, col_in_slab);
            b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q));
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
      }
    }
  }

  if (out_col < out_features) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t local_out_row = tile_row_in_expert + half_id + j * 2;
      if (local_out_row < expert_count) {
        const int64_t compact_out_row = compact_base + local_out_row;
        if (compact_out_row < compact_rows) {
          out[compact_out_row * out_features + out_col] = float_to_scalar<scalar_t>(acc[j]);
        }
      }
    }
  }
}

// R12 ladder step 1 (down leg): same design as the gate+up
// ``pair32_nwave`` kernel -- a NUM_WAVES-wave block that stages one 32-row
// activation tile in LDS, and two 16-row tiles per wave so each dequantized
// Q4_K/Q5_K/Q6_K column fragment feeds two WMMA accumulators.
//
// The shipping down owner launches one wave32 per (16-row, 16-column) tile and
// dequantizes the weight column once per 16-row tile.  Pairing two adjacent
// row tiles halves the dequant work and the weight traffic whenever both tiles
// resolve to the same expert; when the compact padding puts them in different
// experts, each tile is dequantized against its own expert's column tile (the
// branch is uniform across the wave).
//
// Arithmetic contract: bit-identical to
// ``gguf_k_t16_selected_wmma_prefill_compact_kernel``.  Each output accumulator
// keeps the baseline K traversal order and the baseline operand order
// (activation first, weight second).
// 64-row-tile selected down owner: one block covers a 64-row expert tile
// and 64 output columns, staging activation and dequantized weight in LDS
// for eight waves (16x32 output tile per wave).  K order and operand order
// match the baseline selected kernel, so results stay byte-identical.
template <typename scalar_t, int qtype, bool qmicro = false>
__launch_bounds__(256, 2)
__global__ void gguf_k_t16_selected_wmma_prefill_tile64_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ tiles,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    int64_t wmma_total_rows) {
  static_assert(qtype == 4 || qtype == 5 || qtype == 6, "qtype must be 4, 5, or 6");
  constexpr int TILE_ROWS = 64;
  constexpr int BLOCK_COLS = 64;
  constexpr int STRIDE = 72;
  constexpr int K_STEP = 64;
  constexpr int K_TILES = K_STEP / K_TILE;
  constexpr int tile_bytes = qtype_block_bytes<qtype, qmicro>();
  __shared__ half_t xs[TILE_ROWS * STRIDE];
  __shared__ half_t ws[BLOCK_COLS * STRIDE];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half_id = lane >> 4;
  const int64_t out_origin = static_cast<int64_t>(blockIdx.x) * BLOCK_COLS;
  const int64_t row_tile = static_cast<int64_t>(blockIdx.y);
  const int64_t row_tiles_total = wmma_total_rows / TILE_ROWS;
  if (out_origin >= out_features || row_tile >= row_tiles_total) return;
  const int64_t expert = tile_expert[row_tile];
  if (expert < 0 || expert >= num_experts) return;
  const int64_t compact_base = expert_start_compact[expert];
  const int64_t expert_count = expert_start_compact[expert + 1] - compact_base;
  const int64_t tile_row_in_expert = row_tile * TILE_ROWS - expert_start_wmma[expert];
  const int64_t valid_rows64 = expert_count - tile_row_in_expert;
  const int valid_rows = valid_rows64 <= 0 ? 0 : (valid_rows64 >= TILE_ROWS ? TILE_ROWS : static_cast<int>(valid_rows64));
  if (valid_rows <= 0) return;

  const int32_t blocks_per_row = static_cast<int32_t>(in_features / QK_K);
  const int32_t out_tiles = static_cast<int32_t>(out_features / T16_COLS);
  const int stage_idx = tid >> 2;
  const int stage_kt = tid & 3;
  const int64_t global_col = out_origin + stage_idx;
  const bool local_valid = global_col < out_features;
  const int32_t out_tile_idx = static_cast<int32_t>(global_col / T16_COLS);
  const int col_in_tile = static_cast<int>(global_col & (T16_COLS - 1));
  const uint8_t* tile_base = local_valid
      ? tiles + (static_cast<int64_t>(expert) * out_tiles + out_tile_idx) *
                blocks_per_row * tile_bytes
      : tiles;

  float8_t acc[2];
#pragma unroll
  for (int tm = 0; tm < 2; ++tm) {
    acc[tm] = float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }
  const int wave_row_group = wave >> 1;
  const int wave_col_group = wave & 1;
  const int a_row = wave_row_group * 16 + lane16;
  const int w_col0 = wave_col_group * 32 + lane16;
  const int w_col1 = w_col0 + 16;

  for (int64_t k_base = 0; k_base < in_features; k_base += K_STEP) {
    if constexpr ((qtype == 4 || qtype == 6) && !qmicro) {
      if (tid < 128) {
        const int warp_tile = tid >> 5;
        const int lane = tid & 31;
        const int sb_local = lane >> 4;
        const int rp = lane & 15;
        const int tile_col_base = warp_tile * 16;
        const int64_t tile_global_col = out_origin + tile_col_base;
        const bool tile_valid = tile_global_col < out_features;
        const int32_t block_idx = static_cast<int32_t>(k_base / QK_K);
        const int32_t k_in_block = static_cast<int32_t>(k_base % QK_K);
        const int32_t base_sb = k_in_block / Q4_SUBBLOCK;
        const int32_t sb = base_sb + sb_local;
        const int k0 = sb_local * 32 + 2 * rp;
        if (tile_valid) {
          const int32_t out_tile_idx = static_cast<int32_t>(
              tile_global_col / T16_COLS);
          const uint8_t* __restrict__ base =
              tiles + ((static_cast<int64_t>(expert) * out_tiles + out_tile_idx) *
                           blocks_per_row + block_idx) * tile_bytes;
          if constexpr (qtype == 4) {
            const uint4 chunk = *reinterpret_cast<const uint4*>(
                base + Q4_T16_Q_OFFSET +
                (sb * Q4_SUBBLOCK + 2 * rp) * (T16_COLS / 2));
            const uint4 d_lo = *reinterpret_cast<const uint4*>(
                base + Q4_T16_D_OFFSET);
            const uint4 d_hi = *reinterpret_cast<const uint4*>(
                base + Q4_T16_D_OFFSET + 16);
            const uint4 m_lo = *reinterpret_cast<const uint4*>(
                base + Q4_T16_DMIN_OFFSET);
            const uint4 m_hi = *reinterpret_cast<const uint4*>(
                base + Q4_T16_DMIN_OFFSET + 16);
            const uint4 sc4 = *reinterpret_cast<const uint4*>(
                base + Q4_T16_SCALE_OFFSET + sb * T16_COLS);
            const uint4 mn4 = *reinterpret_cast<const uint4*>(
                base + Q4_T16_MIN_OFFSET + sb * T16_COLS);
            const uint32_t dw[8] = {
                d_lo.x, d_lo.y, d_lo.z, d_lo.w,
                d_hi.x, d_hi.y, d_hi.z, d_hi.w,
            };
            const uint32_t mw[8] = {
                m_lo.x, m_lo.y, m_lo.z, m_lo.w,
                m_hi.x, m_hi.y, m_hi.z, m_hi.w,
            };
            const uint32_t sw[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
            const uint32_t nw[4] = {mn4.x, mn4.y, mn4.z, mn4.w};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
              const uint16_t d_bits = static_cast<uint16_t>(
                  dw[j >> 1] >> (16 * (j & 1)));
              const uint16_t m_bits = static_cast<uint16_t>(
                  mw[j >> 1] >> (16 * (j & 1)));
              const float d_f = fp16_bits_to_float(d_bits);
              const float min_d_f = fp16_bits_to_float(m_bits);
              const uint8_t scale = static_cast<uint8_t>(
                  sw[j >> 2] >> (8 * (j & 3)));
              const uint8_t minv = static_cast<uint8_t>(
                  nw[j >> 2] >> (8 * (j & 3)));
              const float sf = d_f * static_cast<float>(scale);
              const float mf = min_d_f * static_cast<float>(minv);
              const uint32_t w0 = (j < 8) ? chunk.x : chunk.y;
              const uint32_t w1 = (j < 8) ? chunk.z : chunk.w;
              const int sh = 4 * (j & 7);
              const float q0 = static_cast<float>((w0 >> sh) & 0x0Fu);
              const float q1 = static_cast<float>((w1 >> sh) & 0x0Fu);
              union {
                half_t h[2];
                uint32_t u;
              } pair;
              pair.h[0] = static_cast<half_t>(sf * q0 - mf);
              pair.h[1] = static_cast<half_t>(sf * q1 - mf);
              *reinterpret_cast<uint32_t*>(
                  &ws[(tile_col_base + j) * STRIDE + k0]) = pair.u;
            }
          } else {
            const int32_t k_in_block = static_cast<int32_t>(k_base % QK_K);
            const int32_t k_abs = k_in_block + sb_local * 32 + 2 * rp;
            const uint4 ql = *reinterpret_cast<const uint4*>(
                base + Q6_T16_QL_OFFSET + k_abs * (T16_COLS / 2));
            const uint2 qh = *reinterpret_cast<const uint2*>(
                base + Q6_T16_QH_OFFSET + k_abs * (T16_COLS / 4));
            const uint4 d_lo = *reinterpret_cast<const uint4*>(
                base + Q6_T16_D_OFFSET);
            const uint4 d_hi = *reinterpret_cast<const uint4*>(
                base + Q6_T16_D_OFFSET + 16);
            const int32_t g16 = k_abs >> 4;
            const uint4 sc4 = *reinterpret_cast<const uint4*>(
                base + Q6_T16_SCALE_OFFSET + g16 * T16_COLS);
            const uint32_t dw[8] = {
                d_lo.x, d_lo.y, d_lo.z, d_lo.w,
                d_hi.x, d_hi.y, d_hi.z, d_hi.w,
            };
            const uint32_t sw[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
              const uint16_t d_bits = static_cast<uint16_t>(
                  dw[j >> 1] >> (16 * (j & 1)));
              const float d_f = fp16_bits_to_float(d_bits);
              const int8_t scale = static_cast<int8_t>(
                  static_cast<uint8_t>(sw[j >> 2] >> (8 * (j & 3))));
              const float sf = d_f * static_cast<float>(scale);
              const uint32_t w0 = (j < 8) ? ql.x : ql.y;
              const uint32_t w1 = (j < 8) ? ql.z : ql.w;
              const int sh = 4 * (j & 7);
              const int lo0 = (w0 >> sh) & 0x0Fu;
              const int lo1 = (w1 >> sh) & 0x0Fu;
              const int hi0 = (qh.x >> (2 * j)) & 0x03u;
              const int hi1 = (qh.y >> (2 * j)) & 0x03u;
              const float q0 = static_cast<float>((lo0 | (hi0 << 4)) - 32);
              const float q1 = static_cast<float>((lo1 | (hi1 << 4)) - 32);
              union {
                half_t h[2];
                uint32_t u;
              } pair;
              pair.h[0] = static_cast<half_t>(sf * q0);
              pair.h[1] = static_cast<half_t>(sf * q1);
              *reinterpret_cast<uint32_t*>(
                  &ws[(tile_col_base + j) * STRIDE + k0]) = pair.u;
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<uint32_t*>(
                &ws[(tile_col_base + j) * STRIDE + k0]) = 0u;
          }
        }
      } else {
        const int worker = tid - 128;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int item = worker + pass * 128;
          const int row_local = item >> 2;
          const int row_kt = item & 3;
          const bool ok = row_local < valid_rows;
          const int64_t crow = ok ? compact_base + tile_row_in_expert + row_local : 0;
          const half16_t frag = load_compact_row_half16<scalar_t>(
              x, crow, in_features, k_base + row_kt * K_TILE, ok);
          __builtin_memcpy(&xs[row_local * STRIDE + row_kt * K_TILE], &frag,
                           sizeof(half16_t));
        }
      }
    } else {
      {
        const int row_local = stage_idx;
        const bool ok = row_local < valid_rows;
        const int64_t crow = ok ? compact_base + tile_row_in_expert + row_local : 0;
        const half16_t frag = load_compact_row_half16<scalar_t>(
            x, crow, in_features, k_base + stage_kt * K_TILE, ok);
        __builtin_memcpy(&xs[row_local * STRIDE + stage_kt * K_TILE], &frag, sizeof(half16_t));
      }
      if (local_valid) {
        const int32_t block_idx = static_cast<int32_t>(k_base / QK_K);
        const int32_t k_in_block = static_cast<int32_t>(k_base % QK_K);
        const uint8_t* __restrict__ tile = tile_base + block_idx * tile_bytes;
        half16_t wfrag;
        if constexpr (qtype == 4 || qtype == 5) {
          constexpr int d_offset = qtype == 4
              ? Q4_T16_D_OFFSET
              : (qmicro ? Q5_QMICRO_T16_D_OFFSET : Q5_T16_D_OFFSET);
          constexpr int dmin_offset = qtype == 4
              ? Q4_T16_DMIN_OFFSET
              : (qmicro ? Q5_QMICRO_T16_DMIN_OFFSET : Q5_T16_DMIN_OFFSET);
          const int32_t kt_index = (k_in_block / K_TILE) + stage_kt;
          const int32_t sb = kt_index / K_TILES_PER_SUBBLOCK;
          const int32_t kt = kt_index % K_TILES_PER_SUBBLOCK;
          const float d_f = fp16_bytes_to_float(tile + d_offset + col_in_tile * 2);
          const float dmin_f = fp16_bytes_to_float(tile + dmin_offset + col_in_tile * 2);
          const uint8_t scale = qtype == 4
              ? tile[Q4_T16_SCALE_OFFSET + sb * T16_COLS + col_in_tile]
              : (qmicro ? qmicro_coefficient(tile, 0, sb, col_in_tile)
                        : tile[Q5_T16_SCALE_OFFSET + sb * T16_COLS + col_in_tile]);
          const uint8_t minv = qtype == 4
              ? tile[Q4_T16_MIN_OFFSET + sb * T16_COLS + col_in_tile]
              : (qmicro ? qmicro_coefficient(tile, 1, sb, col_in_tile)
                        : tile[Q5_T16_MIN_OFFSET + sb * T16_COLS + col_in_tile]);
          const float scale_f = d_f * static_cast<float>(scale);
          const float min_f = dmin_f * static_cast<float>(minv);
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int lane32 = kt * K_TILE + kk;
            const uint8_t q = qtype == 4
                ? q4_t16_quant(tile, sb, lane32, col_in_tile)
                : q5_t16_quant<qmicro>(tile, sb, lane32, col_in_tile);
            wfrag[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
          }
        } else {
          const float d_f = fp16_bytes_to_float(tile + Q6_T16_D_OFFSET + col_in_tile * 2);
          const int8_t* __restrict__ scales =
              reinterpret_cast<const int8_t*>(tile + Q6_T16_SCALE_OFFSET);
          const int g16 = (k_in_block / K_TILE) + stage_kt;
          const float scale_f = d_f * static_cast<float>(scales[g16 * T16_COLS + col_in_tile]);
          const int k_off = k_in_block + stage_kt * K_TILE;
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int q = q6_t16_quant(tile, k_off + kk, col_in_tile);
            wfrag[kk] = static_cast<half_t>(scale_f * static_cast<float>(q));
          }
        }
        __builtin_memcpy(&ws[stage_idx * STRIDE + stage_kt * K_TILE], &wfrag, sizeof(half16_t));
      } else {
        half16_t zfrag;
#pragma unroll
        for (int i = 0; i < 16; ++i) zfrag[i] = static_cast<half_t>(0.0f);
        __builtin_memcpy(&ws[stage_idx * STRIDE + stage_kt * K_TILE], &zfrag, sizeof(half16_t));
      }
    }
    __syncthreads();
    if (wave_row_group * 16 < valid_rows) {
#pragma unroll 1
      for (int kt = 0; kt < K_TILES; ++kt) {
        half16_t afrag;
        half16_t wfrag0;
        half16_t wfrag1;
        __builtin_memcpy(&afrag, &xs[a_row * STRIDE + kt * K_TILE], sizeof(half16_t));
        __builtin_memcpy(&wfrag0, &ws[w_col0 * STRIDE + kt * K_TILE], sizeof(half16_t));
        __builtin_memcpy(&wfrag1, &ws[w_col1 * STRIDE + kt * K_TILE], sizeof(half16_t));
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afrag, wfrag0, acc[0]);
        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afrag, wfrag1, acc[1]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int tm = 0; tm < 2; ++tm) {
    const int64_t col = out_origin + wave_col_group * 32 + tm * 16 + lane16;
    if (col >= out_features) continue;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int local_row = wave_row_group * 16 + half_id + j * 2;
      if (local_row < valid_rows) {
        const int64_t compact_row = compact_base + tile_row_in_expert + local_row;
        if (compact_row < compact_rows) {
          out[compact_row * out_features + col] = float_to_scalar<scalar_t>(acc[tm][j]);
        }
      }
    }
  }
}

template <typename scalar_t, int qtype, bool qmicro = false, int NUM_WAVES = 4>
__launch_bounds__(NUM_WAVES * 32, 8 / NUM_WAVES)
__global__ void gguf_k_t16_selected_wmma_prefill_pair32_nwave_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ tiles,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    int64_t wmma_total_rows) {
  static_assert(qtype == 4 || qtype == 5 || qtype == 6, "qtype must be 4, 5, or 6");
  constexpr int TN = 2;  // 16-row tiles per wave (32 rows)
  constexpr int BLOCK_COLS = NUM_WAVES * 16;
  constexpr int tile_bytes = qtype_block_bytes<qtype, qmicro>();

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int wave_lane = tid & 31;
  const int lane16 = wave_lane & 15;
  const int half_id = wave_lane >> 4;

  const int64_t block_col_start = static_cast<int64_t>(blockIdx.x) * BLOCK_COLS;
  const int64_t row_tile0 = static_cast<int64_t>(blockIdx.y) * TN;
  const int64_t row_tiles_total = wmma_total_rows / 16;
  // Block-uniform guards: every thread in the block must reach __syncthreads().
  if (block_col_start >= out_features) return;
  if (row_tile0 >= row_tiles_total) return;

  const int64_t col_start = block_col_start + static_cast<int64_t>(wave) * 16;
  const int64_t out_col = col_start + lane16;
  const bool valid_col = out_col < out_features;
  const int col_in_slab = lane16;
  const int32_t out_tile_index = static_cast<int32_t>(col_start / T16_COLS);

  const int64_t row_tile_of[TN] = {row_tile0, row_tile0 + 1};
  int32_t expert_id[TN];
  int32_t compact_base[TN];
  int32_t expert_count[TN];
  int32_t tile_row_in_expert[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int64_t e = (row_tile_of[tn] < row_tiles_total) ? tile_expert[row_tile_of[tn]] : -1;
    expert_id[tn] = static_cast<int32_t>(e);
    if (e < 0 || e >= num_experts) {
      compact_base[tn] = 0;
      expert_count[tn] = 0;
      tile_row_in_expert[tn] = 0;
    } else {
      compact_base[tn] = static_cast<int32_t>(expert_start_compact[e]);
      expert_count[tn] =
          static_cast<int32_t>(expert_start_compact[e + 1] - expert_start_compact[e]);
      tile_row_in_expert[tn] =
          static_cast<int32_t>(row_tile_of[tn] * 16 - expert_start_wmma[e]);
    }
  }
  const bool expert0_valid = expert_id[0] >= 0 && expert_id[0] < num_experts;
  const bool expert1_valid = expert_id[1] >= 0 && expert_id[1] < num_experts;
  const bool same_expert = expert0_valid && expert1_valid && (expert_id[0] == expert_id[1]);

  const int32_t blocks_per_row = static_cast<int32_t>(in_features / QK_K);
  const int32_t out_tiles = static_cast<int32_t>(out_features / T16_COLS);
  const uint8_t* tile_base0 = (valid_col && expert0_valid)
      ? tiles + (static_cast<int64_t>(expert_id[0]) * out_tiles + out_tile_index) *
                    blocks_per_row * tile_bytes
      : tiles;
  const uint8_t* tile_base1 = (valid_col && expert1_valid)
      ? tiles + (static_cast<int64_t>(expert_id[1]) * out_tiles + out_tile_index) *
                    blocks_per_row * tile_bytes
      : tiles;

  constexpr int STAGE_ROWS = TN * 16;
  constexpr int STAGE_K_TILES = 4;
  __shared__ half16_t activation_tile[STAGE_K_TILES * STAGE_ROWS];

  float8_t acc[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    acc[tn] = float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int32_t blk = 0; blk < blocks_per_row; ++blk) {
    const int32_t g_k_base = blk * QK_K;
    const uint8_t* __restrict__ tile0 = tile_base0 + blk * tile_bytes;
    const uint8_t* __restrict__ tile1 = tile_base1 + blk * tile_bytes;
    if constexpr (qtype == 4 || qtype == 5) {
      constexpr int d_offset = qtype == 4
          ? Q4_T16_D_OFFSET
          : (qmicro ? Q5_QMICRO_T16_D_OFFSET : Q5_T16_D_OFFSET);
      constexpr int dmin_offset = qtype == 4
          ? Q4_T16_DMIN_OFFSET
          : (qmicro ? Q5_QMICRO_T16_DMIN_OFFSET : Q5_T16_DMIN_OFFSET);
      const float d_f = valid_col ? fp16_bytes_to_float(tile0 + d_offset + col_in_slab * 2) : 0.0f;
      const float dmin_f =
          valid_col ? fp16_bytes_to_float(tile0 + dmin_offset + col_in_slab * 2) : 0.0f;
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
        const uint8_t scale = valid_col
            ? (qtype == 4
                   ? tile0[Q4_T16_SCALE_OFFSET + sb * T16_COLS + col_in_slab]
                   : (qmicro ? qmicro_coefficient(tile0, 0, sb, col_in_slab)
                             : tile0[Q5_T16_SCALE_OFFSET + sb * T16_COLS + col_in_slab]))
            : 0;
        const uint8_t minv = valid_col
            ? (qtype == 4
                   ? tile0[Q4_T16_MIN_OFFSET + sb * T16_COLS + col_in_slab]
                   : (qmicro ? qmicro_coefficient(tile0, 1, sb, col_in_slab)
                             : tile0[Q5_T16_MIN_OFFSET + sb * T16_COLS + col_in_slab]))
            : 0;
        const float scale_f = d_f * static_cast<float>(scale);
        const float min_f = dmin_f * static_cast<float>(minv);
#pragma unroll
        for (int stage = tid; stage < STAGE_ROWS * STAGE_K_TILES;
             stage += blockDim.x) {
          const int kt_s = stage & (STAGE_K_TILES - 1);
          const int row_s = stage / STAGE_K_TILES;
          const int tn_s = row_s >> 4;
          const int lr = row_s & 15;
          const bool ok =
              (tile_row_in_expert[tn_s] + lr) < expert_count[tn_s];
          const int32_t crow = ok
              ? (compact_base[tn_s] + tile_row_in_expert[tn_s] + lr)
              : 0;
          activation_tile[kt_s * STAGE_ROWS + row_s] =
              load_compact_row_half16<scalar_t>(
                  x,
                  crow,
                  in_features,
                  g_k_base + sb * Q4_SUBBLOCK + kt_s * K_TILE,
                  ok);
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
          half16_t a_reg[TN];
#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            a_reg[tn] =
                activation_tile[kt * STAGE_ROWS + tn * 16 + lane16];
          }
          half16_t b_reg;
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int lane32 = kt * K_TILE + kk;
            const uint8_t q = (qtype == 4)
                ? q4_t16_quant(tile0, sb, lane32, col_in_slab)
                : q5_t16_quant<qmicro>(tile0, sb, lane32, col_in_slab);
            b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
          }
          acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg[0], b_reg, acc[0]);
          if (same_expert) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg[1], b_reg, acc[1]);
          } else {
            half16_t b_reg1;
            if (valid_col && expert1_valid) {
              // Different experts: the second row tile needs its own column
              // tile coefficients, exactly as the baseline would load them.
              const float d1_f =
                  fp16_bytes_to_float(tile1 + d_offset + col_in_slab * 2);
              const float dmin1_f =
                  fp16_bytes_to_float(tile1 + dmin_offset + col_in_slab * 2);
              const uint8_t scale1 = (qtype == 4)
                  ? tile1[Q4_T16_SCALE_OFFSET + sb * T16_COLS + col_in_slab]
                  : (qmicro ? qmicro_coefficient(tile1, 0, sb, col_in_slab)
                            : tile1[Q5_T16_SCALE_OFFSET + sb * T16_COLS + col_in_slab]);
              const uint8_t minv1 = (qtype == 4)
                  ? tile1[Q4_T16_MIN_OFFSET + sb * T16_COLS + col_in_slab]
                  : (qmicro ? qmicro_coefficient(tile1, 1, sb, col_in_slab)
                            : tile1[Q5_T16_MIN_OFFSET + sb * T16_COLS + col_in_slab]);
              const float scale_f1 = d1_f * static_cast<float>(scale1);
              const float min_f1 = dmin1_f * static_cast<float>(minv1);
#pragma unroll
              for (int kk = 0; kk < 16; ++kk) {
                const int lane32 = kt * K_TILE + kk;
                const uint8_t q = (qtype == 4)
                    ? q4_t16_quant(tile1, sb, lane32, col_in_slab)
                    : q5_t16_quant<qmicro>(tile1, sb, lane32, col_in_slab);
                b_reg1[kk] = static_cast<half_t>(scale_f1 * static_cast<float>(q) - min_f1);
              }
            } else {
#pragma unroll
              for (int kk = 0; kk < 16; ++kk) b_reg1[kk] = static_cast<half_t>(0.0f);
            }
            acc[1] =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg[1], b_reg1, acc[1]);
          }
        }
        __syncthreads();
      }
    } else {  // qtype == 6
      constexpr int Q6_GROUP_KTILES = STAGE_K_TILES;
      constexpr int Q6_QL_TILE_BYTES = Q6_GROUP_KTILES * K_TILE * (T16_COLS / 2);
      constexpr int Q6_QH_TILE_BYTES = Q6_GROUP_KTILES * K_TILE * (T16_COLS / 4);
      constexpr int Q6_QL_KTILE_BYTES = K_TILE * (T16_COLS / 2);
      constexpr int Q6_QH_KTILE_BYTES = K_TILE * (T16_COLS / 4);
      __shared__ uint8_t q6_ql_stage[NUM_WAVES * 2 * Q6_QL_TILE_BYTES];
      __shared__ uint8_t q6_qh_stage[NUM_WAVES * 2 * Q6_QH_TILE_BYTES];
      uint8_t* const wave_ql = q6_ql_stage + wave * (2 * Q6_QL_TILE_BYTES);
      uint8_t* const wave_qh = q6_qh_stage + wave * (2 * Q6_QH_TILE_BYTES);
      const bool col0_valid = valid_col && expert0_valid;
      const bool col1_valid = valid_col && expert1_valid;
      const float d_f = col0_valid
          ? fp16_bytes_to_float(tile0 + Q6_T16_D_OFFSET + col_in_slab * 2)
          : 0.0f;
      const float d1_f = (!same_expert && col1_valid)
          ? fp16_bytes_to_float(tile1 + Q6_T16_D_OFFSET + col_in_slab * 2)
          : 0.0f;
      const int8_t* __restrict__ scales =
          reinterpret_cast<const int8_t*>(tile0 + Q6_T16_SCALE_OFFSET);
      const int8_t* __restrict__ scales1 =
          reinterpret_cast<const int8_t*>(tile1 + Q6_T16_SCALE_OFFSET);
      const int q_shift = (col_in_slab & 1) * 4;
      const int qh_shift = (col_in_slab & 3) * 2;
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
      for (int group = 0; group < K_TILES_PER_BLOCK / STAGE_K_TILES; ++group) {
#pragma unroll
        for (int stage = tid; stage < STAGE_ROWS * STAGE_K_TILES;
             stage += blockDim.x) {
          const int kt_s = stage & (STAGE_K_TILES - 1);
          const int row_s = stage / STAGE_K_TILES;
          const int tn_s = row_s >> 4;
          const int lr = row_s & 15;
          const bool ok =
              (tile_row_in_expert[tn_s] + lr) < expert_count[tn_s];
          const int32_t crow = ok
              ? (compact_base[tn_s] + tile_row_in_expert[tn_s] + lr)
              : 0;
          activation_tile[kt_s * STAGE_ROWS + row_s] =
              load_compact_row_half16<scalar_t>(
                  x,
                  crow,
                  in_features,
                  g_k_base + (group * STAGE_K_TILES + kt_s) * K_TILE,
                  ok);
        }
        // Stage this 64-K group's Q6 low/high bytes in K-major LDS order.
        // Lanes 0-15 cover expert 0's tile and lanes 16-31 expert 1's tile.
        if (!same_expert || wave_lane < 16) {
          const int half = wave_lane >> 4;
          const int lane_chunk = wave_lane & 15;
          const uint8_t* __restrict__ src_tile = half ? tile1 : tile0;
          const uint8_t* __restrict__ ql_src = src_tile + Q6_T16_QL_OFFSET +
              group * (Q6_GROUP_KTILES * K_TILE * (T16_COLS / 2)) +
              lane_chunk * 32;
          const uint4 ql0 = *reinterpret_cast<const uint4*>(ql_src);
          const uint4 ql1 = *reinterpret_cast<const uint4*>(ql_src + 16);
          const uint8_t* qb0 = reinterpret_cast<const uint8_t*>(&ql0);
          const uint8_t* qb1 = reinterpret_cast<const uint8_t*>(&ql1);
          const int k0 = lane_chunk * 4;
          const int kt_s = k0 >> 4;
          const int kin = k0 & 15;
          uint8_t* __restrict__ dst_ql = wave_ql +
              half * Q6_QL_TILE_BYTES + kt_s * Q6_QL_KTILE_BYTES + kin;
#pragma unroll
          for (int b = 0; b < T16_COLS / 2; ++b) {
            const uint32_t word = static_cast<uint32_t>(qb0[b]) |
                                  (static_cast<uint32_t>(qb0[8 + b]) << 8) |
                                  (static_cast<uint32_t>(qb1[b]) << 16) |
                                  (static_cast<uint32_t>(qb1[8 + b]) << 24);
            *reinterpret_cast<uint32_t*>(dst_ql + b * K_TILE) = word;
          }
          const uint8_t* __restrict__ qh_src = src_tile + Q6_T16_QH_OFFSET +
              group * (Q6_GROUP_KTILES * K_TILE * (T16_COLS / 4)) +
              lane_chunk * 16;
          const uint4 qh0 = *reinterpret_cast<const uint4*>(qh_src);
          const uint8_t* qhb = reinterpret_cast<const uint8_t*>(&qh0);
          uint8_t* __restrict__ dst_qh = wave_qh +
              half * Q6_QH_TILE_BYTES + kt_s * Q6_QH_KTILE_BYTES + kin;
#pragma unroll
          for (int b = 0; b < T16_COLS / 4; ++b) {
            const uint32_t word = static_cast<uint32_t>(qhb[b]) |
                                  (static_cast<uint32_t>(qhb[4 + b]) << 8) |
                                  (static_cast<uint32_t>(qhb[8 + b]) << 16) |
                                  (static_cast<uint32_t>(qhb[12 + b]) << 24);
            *reinterpret_cast<uint32_t*>(dst_qh + b * K_TILE) = word;
          }
        }
        __syncthreads();
#pragma unroll
        for (int kt_s = 0; kt_s < STAGE_K_TILES; ++kt_s) {
          const int kt = group * STAGE_K_TILES + kt_s;
          const int g16 = kt;
          half16_t a_reg[TN];
#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            a_reg[tn] =
                activation_tile[kt_s * STAGE_ROWS + tn * 16 + lane16];
          }
          const float scale_f = col0_valid
              ? d_f * static_cast<float>(scales[g16 * T16_COLS + col_in_slab])
              : 0.0f;
          const uint8_t* __restrict__ ql_tile = wave_ql +
              kt_s * Q6_QL_KTILE_BYTES + (col_in_slab >> 1) * K_TILE;
          const uint8_t* __restrict__ qh_tile = wave_qh +
              kt_s * Q6_QH_KTILE_BYTES + (col_in_slab >> 2) * K_TILE;
          const uint4 qlv = *reinterpret_cast<const uint4*>(ql_tile);
          const uint4 qhv = *reinterpret_cast<const uint4*>(qh_tile);
          const uint32_t qlw[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
          const uint32_t qhw[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
          half16_t b_reg;
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const uint32_t low =
                (qlw[kk >> 2] >> (((kk & 3) * 8) + q_shift)) & 0x0Fu;
            const uint32_t high =
                (qhw[kk >> 2] >> (((kk & 3) * 8) + qh_shift)) & 0x03u;
            const int q = static_cast<int>(low | (high << 4)) - 32;
            b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q));
          }
          acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg[0], b_reg, acc[0]);
          if (same_expert) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg[1], b_reg, acc[1]);
          } else {
            half16_t b_reg1;
            if (col1_valid) {
              const float scale_f1 =
                  d1_f * static_cast<float>(scales1[g16 * T16_COLS + col_in_slab]);
              const uint8_t* __restrict__ ql_tile1 = wave_ql +
                  Q6_QL_TILE_BYTES + kt_s * Q6_QL_KTILE_BYTES +
                  (col_in_slab >> 1) * K_TILE;
              const uint8_t* __restrict__ qh_tile1 = wave_qh +
                  Q6_QH_TILE_BYTES + kt_s * Q6_QH_KTILE_BYTES +
                  (col_in_slab >> 2) * K_TILE;
              const uint4 qlv1 = *reinterpret_cast<const uint4*>(ql_tile1);
              const uint4 qhv1 = *reinterpret_cast<const uint4*>(qh_tile1);
              const uint32_t qlw1[4] = {qlv1.x, qlv1.y, qlv1.z, qlv1.w};
              const uint32_t qhw1[4] = {qhv1.x, qhv1.y, qhv1.z, qhv1.w};
#pragma unroll
              for (int kk = 0; kk < 16; ++kk) {
                const uint32_t low =
                    (qlw1[kk >> 2] >> (((kk & 3) * 8) + q_shift)) & 0x0Fu;
                const uint32_t high =
                    (qhw1[kk >> 2] >> (((kk & 3) * 8) + qh_shift)) & 0x03u;
                const int q = static_cast<int>(low | (high << 4)) - 32;
                b_reg1[kk] = static_cast<half_t>(scale_f1 * static_cast<float>(q));
              }
            } else {
#pragma unroll
              for (int kk = 0; kk < 16; ++kk) b_reg1[kk] = static_cast<half_t>(0.0f);
            }
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg[1], b_reg1, acc[1]);
          }
        }
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    if (out_col >= out_features) continue;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int32_t local_out_row = tile_row_in_expert[tn] + half_id + j * 2;
      if (local_out_row < expert_count[tn]) {
        const int32_t compact_out_row = compact_base[tn] + local_out_row;
        if (compact_out_row < compact_rows) {
          out[static_cast<int64_t>(compact_out_row) * out_features + out_col] =
              float_to_scalar<scalar_t>(acc[tn][j]);
        }
      }
    }
  }
}

// Dense one-expert Q4T16 prefill over the same bytes and arithmetic as the
// selected producer above. One wave owns OUT_TILES 16-column output tiles and
// a compile-time number of independent 16-row tiles. The default keeps three
// out tiles/48 columns and four row tiles/64 rows; the strict small-M sibling
// instantiates one row tile to avoid invalid-row work; the 16-column
// instantiation triples in-flight block count for latency-bound low-M slabs.
// Every output retains the same K16 WMMA association and BF16 store.
template <bool qmicro = false, int ROW_TILES_PER_BLOCK = 4, int OUT_TILES_PER_BLOCK_ = 3, typename scalar_t = uint16_t>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q4_t16_dense_wmma_prefill_bf16_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int OUT_TILES_PER_BLOCK = OUT_TILES_PER_BLOCK_;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int64_t row_base =
      static_cast<int64_t>(blockIdx.y) * ROW_TILES_PER_BLOCK * 16;
  const int lane16 = threadIdx.x & 15;
  const int half_id = threadIdx.x >> 4;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;

  float8_t acc[OUT_TILES_PER_BLOCK][ROW_TILES_PER_BLOCK];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
      acc[tm][tn] = zero_float8();
    }
  }
  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* tile[OUT_TILES_PER_BLOCK];
    float d_f[OUT_TILES_PER_BLOCK];
    float dmin_f[OUT_TILES_PER_BLOCK];
#pragma unroll
    for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
      const int64_t col_tile = col_tile_base + tm;
      const int64_t safe_col_tile =
          col_tile < out_tiles ? col_tile : out_tiles - 1;
      tile[tm] = k_t16_tile_ptr(
          tiles,
          0,
          safe_col_tile,
          blk,
          out_tiles,
          blocks_per_row,
          qmicro ? Q4_QMICRO_T16_BLOCK_BYTES : Q4_T16_BLOCK_BYTES);
      d_f[tm] = fp16_bytes_to_float(
          tile[tm] + Q4_T16_D_OFFSET + lane16 * 2);
      dmin_f[tm] = fp16_bytes_to_float(
          tile[tm] + Q4_T16_DMIN_OFFSET + lane16 * 2);
    }
    const int64_t block_k_base = blk * QK_K;
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
      float scale_f[OUT_TILES_PER_BLOCK];
      float min_f[OUT_TILES_PER_BLOCK];
#pragma unroll
      for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
        const uint8_t scale = qmicro
            ? qmicro_coefficient(tile[tm], 0, sb, lane16)
            : tile[tm][Q4_T16_SCALE_OFFSET + sb * T16_COLS + lane16];
        const uint8_t min_value = qmicro
            ? qmicro_coefficient(tile[tm], 1, sb, lane16)
            : tile[tm][Q4_T16_MIN_OFFSET + sb * T16_COLS + lane16];
        scale_f[tm] = d_f[tm] * static_cast<float>(scale);
        min_f[tm] = dmin_f[tm] * static_cast<float>(min_value);
      }
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
        half16_t a_reg[ROW_TILES_PER_BLOCK];
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
          const int64_t input_row = row_base + tn * 16 + lane16;
          const bool valid_row = input_row < rows;
          a_reg[tn] = load_compact_row_half16<scalar_t>(
              x,
              valid_row ? input_row : 0,
              in_features,
              block_k_base + k_off,
              valid_row);
        }
#pragma unroll
        for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
          half16_t b_reg;
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int lane32 = kt * K_TILE + kk;
            const uint8_t q = qmicro
                ? q4_qmicro_t16_quant(tile[tm], sb, lane32, lane16)
                : q4_t16_quant(tile[tm], sb, lane32, lane16);
            b_reg[kk] = static_cast<half_t>(
                scale_f[tm] * static_cast<float>(q) - min_f[tm]);
          }
#pragma unroll
          for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_reg, acc[tm][tn]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
    const int64_t out_col =
        (col_tile_base + tm) * T16_COLS + lane16;
    if (out_col >= out_features) {
      continue;
    }
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t out_row = row_base + tn * 16 + half_id + j * 2;
        if (out_row < rows) {
          out[out_row * out_features + out_col] =
              float_to_scalar<uint16_t>(acc[tm][tn][j]);
        }
      }
    }
  }
}

// Parameterized cooperative dense Q4T16 producer. The geometry and activation
// scalar are package-selected; the optional inactive-wave skip preserves the
// independently qualified gfx1100 row64 tail without changing main's default
// gfx1151 instantiations.
template <
    int OUT_TILES_PER_BLOCK_ = 3,
    int WAVES_PER_BLOCK_ = 4,
    int ROW_TILES_PER_WAVE_ = 4,
    typename scalar_t = uint16_t,
    bool SKIP_INACTIVE_WAVES = false>
__launch_bounds__((WAVES_PER_BLOCK_ > 4 ? 256 : 128), 1)
__global__ void gguf_q4_t16_dense_wmma_prefill_shared_b_bf16_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int OUT_TILES_PER_BLOCK = OUT_TILES_PER_BLOCK_;
  constexpr int ROW_TILES_PER_WAVE = ROW_TILES_PER_WAVE_;
  constexpr int WAVES_PER_BLOCK = WAVES_PER_BLOCK_;
  constexpr int OUT_COLS_PER_BLOCK = OUT_TILES_PER_BLOCK * T16_COLS;
  constexpr int ROWS_PER_WAVE = ROW_TILES_PER_WAVE * 16;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int wave = threadIdx.x >> 5;
  const int lane16 = threadIdx.x & 15;
  const int half_id = (threadIdx.x & 31) >> 4;
  const int64_t row_base =
      static_cast<int64_t>(blockIdx.y) * WAVES_PER_BLOCK * ROWS_PER_WAVE +
      wave * ROWS_PER_WAVE;
  // All four waves cooperate on the decoded weight slab, but waves whose
  // complete row tile is outside the logical matrix need not issue zero-input
  // WMMA instructions. Keep them resident so every thread reaches the LDS
  // barriers while eliding only arithmetic and publication they cannot own.
  const bool active_wave = row_base < rows;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;

  // Padded slab stride: 272 halves = 544 B = 17 x 32 B keeps every
  // column row 32 B aligned for the vectorized b-fragment loads and breaks
  // the 256-half stride's 16-way LDS bank conflict.
  constexpr int SLAB_STRIDE = QK_K + 16;
  __shared__ __align__(1024) half_t weight_tile[SLAB_STRIDE *
                                                  OUT_COLS_PER_BLOCK];
  float8_t acc[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
      acc[tm][tn] = zero_float8();
    }
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    for (int decode_pair = threadIdx.x >> 2;
         decode_pair < OUT_COLS_PER_BLOCK / 2; decode_pair += WAVES_PER_BLOCK * 8) {
      const int tm = decode_pair / (T16_COLS / 2);
      const int tile_pair = decode_pair % (T16_COLS / 2);
      const int tile_col0 = tile_pair * 2;
      const int64_t col_tile = col_tile_base + tm;
      const int64_t safe_col_tile =
          col_tile < out_tiles ? col_tile : out_tiles - 1;
      const uint8_t* __restrict__ tile = k_t16_tile_ptr(
          tiles,
          0,
          safe_col_tile,
          blk,
          out_tiles,
          blocks_per_row,
          Q4_T16_BLOCK_BYTES);
      const float d0 = fp16_bytes_to_float(
          tile + Q4_T16_D_OFFSET + tile_col0 * 2);
      const float d1 = fp16_bytes_to_float(
          tile + Q4_T16_D_OFFSET + (tile_col0 + 1) * 2);
      const float dmin0 = fp16_bytes_to_float(
          tile + Q4_T16_DMIN_OFFSET + tile_col0 * 2);
      const float dmin1 = fp16_bytes_to_float(
          tile + Q4_T16_DMIN_OFFSET + (tile_col0 + 1) * 2);
      const int k_segment = (threadIdx.x & 3) * 8;
#pragma unroll
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
        const uint16_t scale_pair =
            *reinterpret_cast<const uint16_t*>(
                tile + Q4_T16_SCALE_OFFSET +
                sb * T16_COLS + tile_col0);
        const uint16_t min_pair =
            *reinterpret_cast<const uint16_t*>(
                tile + Q4_T16_MIN_OFFSET +
                sb * T16_COLS + tile_col0);
        const float scale0 =
            d0 * static_cast<float>(scale_pair & 0xFFu);
        const float scale1 =
            d1 * static_cast<float>(scale_pair >> 8);
        const float min0 =
            dmin0 * static_cast<float>(min_pair & 0xFFu);
        const float min1 =
            dmin1 * static_cast<float>(min_pair >> 8);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const int lane32 = k_segment + kk;
          const uint8_t packed = tile[
              Q4_T16_Q_OFFSET +
              (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) +
              tile_pair];
          const int k = sb * Q4_SUBBLOCK + lane32;
          const int col0 = decode_pair * 2;
          weight_tile[col0 * SLAB_STRIDE + k] =
              static_cast<half_t>(
                  scale0 * static_cast<float>(packed & 0x0Fu) - min0);
          weight_tile[(col0 + 1) * SLAB_STRIDE + k] =
              static_cast<half_t>(
                  scale1 * static_cast<float>(packed >> 4) - min1);
        }
      }
    }
    __syncthreads();

    if (!SKIP_INACTIVE_WAVES || active_wave) {
      const int64_t block_k_base = blk * QK_K;
#pragma unroll 1
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
#pragma unroll
        for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
          const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
          half16_t a_reg[ROW_TILES_PER_WAVE];
#pragma unroll
          for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
            const int64_t input_row = row_base + tn * 16 + lane16;
            const bool valid_row = input_row < rows;
            a_reg[tn] = load_compact_row_half16<scalar_t>(
                x,
                valid_row ? input_row : 0,
                in_features,
                block_k_base + k_off,
                valid_row);
          }
#pragma unroll
          for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
            const half16_t b_reg =
                *reinterpret_cast<const half16_t*>(
                    &weight_tile[(tm * T16_COLS + lane16) * SLAB_STRIDE +
                                 k_off]);
#pragma unroll
            for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
              acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  a_reg[tn], b_reg, acc[tm][tn]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
    const int64_t out_col =
        (col_tile_base + tm) * T16_COLS + lane16;
    if (out_col >= out_features) {
      continue;
    }
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t out_row = row_base + tn * 16 + half_id + j * 2;
        if (out_row < rows) {
          out[out_row * out_features + out_col] =
              float_to_scalar<uint16_t>(acc[tm][tn][j]);
        }
      }
    }
  }
}

// Exact unequal-width same-input Q4T16 pair. The paired kernel owns the
// complete B-width prefix in 32-column x 256-row blocks and reuses every K16
// activation fragment across independent A/B weights. A's remaining columns
// run through the singleton's 48-column x 256-row geometry with an explicit
// output stride. Both outputs preserve the retained per-projection K16 WMMA
// sequence and direct BF16 publication boundary.
__launch_bounds__(128, 1)
__global__ void gguf_q4_t16_dense_unequal_dual_wmma_prefill_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    uint16_t* __restrict__ out_a,
    uint16_t* __restrict__ out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  constexpr int MATRICES = 2;
  constexpr int OUT_TILES_PER_BLOCK = 2;
  constexpr int ROW_TILES_PER_WAVE = 4;
  constexpr int WAVES_PER_BLOCK = 4;
  constexpr int OUT_COLS_PER_BLOCK = OUT_TILES_PER_BLOCK * T16_COLS;
  constexpr int ROWS_PER_WAVE = ROW_TILES_PER_WAVE * 16;
  // Unpadded slab stride: the 272-half padding that breaks the LDS bank
  // conflict also grows this dual's LDS from exactly 32 KB (two blocks
  // per CU) to 34.8 KB (one block), and the occupancy loss measured 0.60x
  // the two-singles path on the plain Q4_K_M gate/up shapes. The
  // unpadded 256-half stride still keeps every column row 32 B aligned,
  // so the vectorized b-fragment loads stay legal; only the bank-conflict
  // padding is given up.
  constexpr int SLAB_STRIDE = QK_K;
  __shared__ __align__(1024) half_t
      weights[MATRICES][SLAB_STRIDE * OUT_COLS_PER_BLOCK];

  const int wave = threadIdx.x >> 5;
  const int lane16 = threadIdx.x & 15;
  const int half_id = (threadIdx.x & 31) >> 4;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int64_t row_base =
      static_cast<int64_t>(blockIdx.y) * WAVES_PER_BLOCK * ROWS_PER_WAVE +
      wave * ROWS_PER_WAVE;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles_a = out_features_a / T16_COLS;
  const int64_t out_tiles_b = out_features_b / T16_COLS;

  float8_t acc_a[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
  float8_t acc_b[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
      acc_a[tm][tn] = zero_float8();
      acc_b[tm][tn] = zero_float8();
    }
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int decode_pair = threadIdx.x >> 2;
    const int matrix = decode_pair / (OUT_COLS_PER_BLOCK / 2);
    const int matrix_pair = decode_pair % (OUT_COLS_PER_BLOCK / 2);
    const int tm = matrix_pair / (T16_COLS / 2);
    const int tile_pair = matrix_pair % (T16_COLS / 2);
    const int tile_col0 = tile_pair * 2;
    const uint8_t* __restrict__ tiles = matrix == 0 ? tiles_a : tiles_b;
    const int64_t out_tiles = matrix == 0 ? out_tiles_a : out_tiles_b;
    const uint8_t* __restrict__ tile = k_t16_tile_ptr(
        tiles, 0, col_tile_base + tm, blk, out_tiles, blocks_per_row,
        Q4_T16_BLOCK_BYTES);
    const float d0 = fp16_bytes_to_float(
        tile + Q4_T16_D_OFFSET + tile_col0 * 2);
    const float d1 = fp16_bytes_to_float(
        tile + Q4_T16_D_OFFSET + (tile_col0 + 1) * 2);
    const float dmin0 = fp16_bytes_to_float(
        tile + Q4_T16_DMIN_OFFSET + tile_col0 * 2);
    const float dmin1 = fp16_bytes_to_float(
        tile + Q4_T16_DMIN_OFFSET + (tile_col0 + 1) * 2);
    const int k_segment = (threadIdx.x & 3) * 8;
#pragma unroll
    for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
      const uint16_t scale_pair = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_SCALE_OFFSET + sb * T16_COLS + tile_col0);
      const uint16_t min_pair = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_MIN_OFFSET + sb * T16_COLS + tile_col0);
      const float scale0 = d0 * static_cast<float>(scale_pair & 0xFFu);
      const float scale1 = d1 * static_cast<float>(scale_pair >> 8);
      const float min0 = dmin0 * static_cast<float>(min_pair & 0xFFu);
      const float min1 = dmin1 * static_cast<float>(min_pair >> 8);
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int lane32 = k_segment + kk;
        const uint8_t packed = tile[
            Q4_T16_Q_OFFSET +
            (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) + tile_pair];
        const int k = sb * Q4_SUBBLOCK + lane32;
        const int col0 = tm * T16_COLS + tile_col0;
        weights[matrix][col0 * SLAB_STRIDE + k] = static_cast<half_t>(
            scale0 * static_cast<float>(packed & 0x0Fu) - min0);
        weights[matrix][(col0 + 1) * SLAB_STRIDE + k] = static_cast<half_t>(
            scale1 * static_cast<float>(packed >> 4) - min1);
      }
    }
    __syncthreads();

    const int64_t block_k_base = blk * QK_K;
#pragma unroll 1
    for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
        half16_t a_reg[ROW_TILES_PER_WAVE];
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
          const int64_t input_row = row_base + tn * 16 + lane16;
          const bool valid_row = input_row < rows;
          a_reg[tn] = load_compact_row_half16<uint16_t>(
              x, valid_row ? input_row : 0, in_features,
              block_k_base + k_off, valid_row);
        }
#pragma unroll
        for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
          const int index =
              (tm * T16_COLS + lane16) * SLAB_STRIDE + k_off;
          const half16_t b_a =
              *reinterpret_cast<const half16_t*>(&weights[0][index]);
          const half16_t b_b =
              *reinterpret_cast<const half16_t*>(&weights[1][index]);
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

#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
    const int64_t out_col =
        (col_tile_base + tm) * T16_COLS + lane16;
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t out_row = row_base + tn * 16 + half_id + j * 2;
        if (out_row < rows) {
          out_a[out_row * out_features_a + out_col] =
              float_to_bf16_bits(acc_a[tm][tn][j]);
          out_b[out_row * out_features_b + out_col] =
              float_to_bf16_bits(acc_b[tm][tn][j]);
        }
      }
    }
  }
}

__launch_bounds__(128, 1)
__global__ void gguf_q4_t16_dense_wmma_prefill_shared_b_tail_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ tiles,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t col_start) {
  constexpr int OUT_TILES_PER_BLOCK = 3;
  constexpr int ROW_TILES_PER_WAVE = 4;
  constexpr int WAVES_PER_BLOCK = 4;
  constexpr int OUT_COLS_PER_BLOCK = OUT_TILES_PER_BLOCK * T16_COLS;
  constexpr int ROWS_PER_WAVE = ROW_TILES_PER_WAVE * 16;
  const int64_t col_tile_base =
      col_start / T16_COLS +
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int wave = threadIdx.x >> 5;
  const int lane16 = threadIdx.x & 15;
  const int half_id = (threadIdx.x & 31) >> 4;
  const int64_t row_base =
      static_cast<int64_t>(blockIdx.y) * WAVES_PER_BLOCK * ROWS_PER_WAVE +
      wave * ROWS_PER_WAVE;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;

  // Padded slab stride: 272 halves = 544 B = 17 x 32 B keeps every
  // column row 32 B aligned for the vectorized b-fragment loads and breaks
  // the 256-half stride's 16-way LDS bank conflict.
  constexpr int SLAB_STRIDE = QK_K + 16;
  __shared__ __align__(1024) half_t weight_tile[SLAB_STRIDE *
                                                  OUT_COLS_PER_BLOCK];
  float8_t acc[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
      acc[tm][tn] = zero_float8();
    }
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int decode_pair = threadIdx.x >> 2;
    if (decode_pair < OUT_COLS_PER_BLOCK / 2) {
      const int tm = decode_pair / (T16_COLS / 2);
      const int tile_pair = decode_pair % (T16_COLS / 2);
      const int tile_col0 = tile_pair * 2;
      const int64_t col_tile = col_tile_base + tm;
      const int64_t safe_col_tile =
          col_tile < out_tiles ? col_tile : out_tiles - 1;
      const uint8_t* __restrict__ tile = k_t16_tile_ptr(
          tiles, 0, safe_col_tile, blk, out_tiles, blocks_per_row,
          Q4_T16_BLOCK_BYTES);
      const float d0 = fp16_bytes_to_float(
          tile + Q4_T16_D_OFFSET + tile_col0 * 2);
      const float d1 = fp16_bytes_to_float(
          tile + Q4_T16_D_OFFSET + (tile_col0 + 1) * 2);
      const float dmin0 = fp16_bytes_to_float(
          tile + Q4_T16_DMIN_OFFSET + tile_col0 * 2);
      const float dmin1 = fp16_bytes_to_float(
          tile + Q4_T16_DMIN_OFFSET + (tile_col0 + 1) * 2);
      const int k_segment = (threadIdx.x & 3) * 8;
#pragma unroll
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
        const uint16_t scale_pair = *reinterpret_cast<const uint16_t*>(
            tile + Q4_T16_SCALE_OFFSET + sb * T16_COLS + tile_col0);
        const uint16_t min_pair = *reinterpret_cast<const uint16_t*>(
            tile + Q4_T16_MIN_OFFSET + sb * T16_COLS + tile_col0);
        const float scale0 = d0 * static_cast<float>(scale_pair & 0xFFu);
        const float scale1 = d1 * static_cast<float>(scale_pair >> 8);
        const float min0 = dmin0 * static_cast<float>(min_pair & 0xFFu);
        const float min1 = dmin1 * static_cast<float>(min_pair >> 8);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const int lane32 = k_segment + kk;
          const uint8_t packed = tile[
              Q4_T16_Q_OFFSET +
              (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) + tile_pair];
          const int k = sb * Q4_SUBBLOCK + lane32;
          const int col0 = tm * T16_COLS + tile_col0;
          weight_tile[col0 * SLAB_STRIDE + k] = static_cast<half_t>(
              scale0 * static_cast<float>(packed & 0x0Fu) - min0);
          weight_tile[(col0 + 1) * SLAB_STRIDE + k] = static_cast<half_t>(
              scale1 * static_cast<float>(packed >> 4) - min1);
        }
      }
    }
    __syncthreads();

    const int64_t block_k_base = blk * QK_K;
#pragma unroll 1
    for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
        half16_t a_reg[ROW_TILES_PER_WAVE];
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
          const int64_t input_row = row_base + tn * 16 + lane16;
          const bool valid_row = input_row < rows;
          a_reg[tn] = load_compact_row_half16<uint16_t>(
              x, valid_row ? input_row : 0, in_features,
              block_k_base + k_off, valid_row);
        }
#pragma unroll
        for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
          const half16_t b_reg =
              *reinterpret_cast<const half16_t*>(
                  &weight_tile[(tm * T16_COLS + lane16) * SLAB_STRIDE +
                               k_off]);
#pragma unroll
          for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_reg, acc[tm][tn]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
    const int64_t out_col =
        (col_tile_base + tm) * T16_COLS + lane16;
    if (out_col >= out_features) continue;
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t out_row = row_base + tn * 16 + half_id + j * 2;
        if (out_row < rows) {
          out[out_row * out_features + out_col] =
              float_to_bf16_bits(acc[tm][tn][j]);
        }
      }
    }
  }
}

// Expand both compact metadata streams once per operation. The consumer below
// reuses these 256-byte coefficient planes across every 256-row workgroup while
// retaining the sole qmicro quant payload.
__launch_bounds__(128, 4)
__global__ void gguf_q4_qmicro_expand_dual_metadata_kernel(
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    uint8_t* __restrict__ metadata_a,
    uint8_t* __restrict__ metadata_b,
    int64_t tile_count) {
  const int64_t tile_index = blockIdx.x;
  const int tid = threadIdx.x;
  if (tile_index >= tile_count || tid >= 2 * 64) return;
  const bool matrix_b = tid >= 64;
  const int record = tid & 63;
  const uint8_t* __restrict__ source_tiles = matrix_b ? tiles_b : tiles_a;
  uint8_t* __restrict__ destination = matrix_b ? metadata_b : metadata_a;
  const uint8_t* __restrict__ source =
      source_tiles + tile_index * Q4_QMICRO_T16_BLOCK_BYTES +
      Q4_QMICRO_T16_META_OFFSET + record * 3;
  const int plane = record / (Q4_SUBBLOCKS * (T16_COLS / 4));
  const int within_plane = record % (Q4_SUBBLOCKS * (T16_COLS / 4));
  const int subblock = within_plane / (T16_COLS / 4);
  const int quartet = within_plane % (T16_COLS / 4);
  uint32_t* __restrict__ output = reinterpret_cast<uint32_t*>(
      destination + tile_index * Q4_EXPANDED_META_BYTES +
      plane * Q4_SUBBLOCKS * T16_COLS + subblock * T16_COLS +
      quartet * 4);
  *output = qmicro_unpack_record(source);
}

// Low-M operation-complete Q4T16 gate/up. Two waves own the same 16x16
// output/row tile, one matrix per wave. Both waves preserve the parent's K16
// WMMA sequence and independent BF16 projection boundary; the final SiLU reads
// the two rounded shared tiles. This removes the 256-row generic body's idle
// waves and accumulator footprint at verifier R12/R16.
__launch_bounds__(64, 1)
__global__ void gguf_q4_t16_dense_dual_wmma_smallm_silu_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int MATRICES = 2;
  constexpr int ROWS_PER_BLOCK = 16;
  constexpr int OUT_COLS_PER_BLOCK = T16_COLS;
  // Unpadded slab stride: the 272-half padding that breaks the LDS bank
  // conflict also grows this dual's LDS from exactly 32 KB (two blocks
  // per CU) to 34.8 KB (one block), and the occupancy loss measured 0.60x
  // the two-singles path on the plain Q4_K_M gate/up shapes. The
  // unpadded 256-half stride still keeps every column row 32 B aligned,
  // so the vectorized b-fragment loads stay legal; only the bank-conflict
  // padding is given up.
  constexpr int SLAB_STRIDE = QK_K;
  union SharedStorage {
    half_t weights[MATRICES][SLAB_STRIDE * OUT_COLS_PER_BLOCK];
    uint16_t rounded[MATRICES][ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK];
  };
  __shared__ SharedStorage shared;

  const int wave = threadIdx.x >> 5;
  const int lane16 = threadIdx.x & 15;
  const int half_id = (threadIdx.x & 31) >> 4;
  const int64_t col_tile = static_cast<int64_t>(blockIdx.x);
  const int64_t block_row_base =
      static_cast<int64_t>(blockIdx.y) * ROWS_PER_BLOCK;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;
  float8_t acc = zero_float8();

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int decode_pair = threadIdx.x >> 2;
    const int matrix = decode_pair / (T16_COLS / 2);
    const int tile_pair = decode_pair % (T16_COLS / 2);
    const int tile_col0 = tile_pair * 2;
    const uint8_t* __restrict__ tiles = matrix == 0 ? tiles_a : tiles_b;
    const uint8_t* __restrict__ tile = k_t16_tile_ptr(
        tiles, 0, col_tile, blk, out_tiles, blocks_per_row,
        Q4_T16_BLOCK_BYTES);
    const float d0 = fp16_bytes_to_float(
        tile + Q4_T16_D_OFFSET + tile_col0 * 2);
    const float d1 = fp16_bytes_to_float(
        tile + Q4_T16_D_OFFSET + (tile_col0 + 1) * 2);
    const float dmin0 = fp16_bytes_to_float(
        tile + Q4_T16_DMIN_OFFSET + tile_col0 * 2);
    const float dmin1 = fp16_bytes_to_float(
        tile + Q4_T16_DMIN_OFFSET + (tile_col0 + 1) * 2);
    const int k_segment = (threadIdx.x & 3) * 8;
#pragma unroll
    for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
      const uint16_t scale_pair = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_SCALE_OFFSET + sb * T16_COLS + tile_col0);
      const uint16_t min_pair = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_MIN_OFFSET + sb * T16_COLS + tile_col0);
      const float scale0 = d0 * static_cast<float>(scale_pair & 0xFFu);
      const float scale1 = d1 * static_cast<float>(scale_pair >> 8);
      const float min0 = dmin0 * static_cast<float>(min_pair & 0xFFu);
      const float min1 = dmin1 * static_cast<float>(min_pair >> 8);
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int lane32 = k_segment + kk;
        const uint8_t packed = tile[
            Q4_T16_Q_OFFSET +
            (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) + tile_pair];
        const int k = sb * Q4_SUBBLOCK + lane32;
        shared.weights[matrix][tile_col0 * QK_K + k] =
            static_cast<half_t>(
                scale0 * static_cast<float>(packed & 0x0Fu) - min0);
        shared.weights[matrix][(tile_col0 + 1) * QK_K + k] =
            static_cast<half_t>(
                scale1 * static_cast<float>(packed >> 4) - min1);
      }
    }
    __syncthreads();

    const int64_t block_k_base = blk * QK_K;
#pragma unroll 1
    for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
        const int64_t input_row = block_row_base + lane16;
        const bool valid_row = input_row < rows;
        const half16_t a = load_compact_row_half16<uint16_t>(
            x, valid_row ? input_row : 0, in_features,
            block_k_base + k_off, valid_row);
        half16_t b;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          b[kk] = shared.weights[wave][lane16 * QK_K + k_off + kk];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
      }
    }
    __syncthreads();
  }

  const int64_t out_col = col_tile * T16_COLS + lane16;
  if (out_col < out_features) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int local_row = half_id + j * 2;
      const int64_t out_row = block_row_base + local_row;
      if (out_row < rows) {
        shared.rounded[wave][local_row * T16_COLS + lane16] =
            float_to_bf16_bits(acc[j]);
      }
    }
  }
  __syncthreads();

  constexpr int RESULT_COUNT = ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK;
  for (int index = threadIdx.x; index < RESULT_COUNT; index += blockDim.x) {
    const int local_row = index / OUT_COLS_PER_BLOCK;
    const int local_col = index - local_row * OUT_COLS_PER_BLOCK;
    const int64_t out_row = block_row_base + local_row;
    const int64_t result_col = col_tile * T16_COLS + local_col;
    if (out_row < rows && result_col < out_features) {
      const float gate = bf16_bits_to_float(shared.rounded[0][index]);
      const float up = bf16_bits_to_float(shared.rounded[1][index]);
      const float sig = 1.0f / (1.0f + expf(-gate));
      out[out_row * out_features + result_col] =
          float_to_bf16_bits(gate * sig * up);
    }
  }
}

// Operation-complete dense Q4T16 gate/up prefill. Four waves own one 32-column
// x 256-row tile. Each wave loads each activation K16 fragment once, then
// applies independently decoded gate and up fragments with the retained WMMA
// K16 association. The two 16-KiB weight slabs share LDS; after the final K
// block that storage holds independently rounded BF16 gate/up tiles so SiLU
// observes the exact unfused projection boundary without global intermediates.
template <
    bool qmicro = false,
    bool external_meta = false,
    int row_tiles_per_wave = 4,
    int active_waves_per_block = 4>
__launch_bounds__(128, 1)
__global__ void gguf_q4_t16_dense_dual_wmma_prefill_silu_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    const uint8_t* __restrict__ metadata_a,
    const uint8_t* __restrict__ metadata_b,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int MATRICES = 2;
  constexpr int OUT_TILES_PER_BLOCK = 2;
  constexpr int ROW_TILES_PER_WAVE = row_tiles_per_wave;
  constexpr int WAVES_PER_BLOCK = active_waves_per_block;
  static_assert(
      ROW_TILES_PER_WAVE >= 1 && ROW_TILES_PER_WAVE <= 4,
      "dense dual WMMA row tiles per wave must be in [1, 4]");
  static_assert(
      WAVES_PER_BLOCK >= 1 && WAVES_PER_BLOCK <= 4,
      "dense dual WMMA active waves per block must be in [1, 4]");
  constexpr int OUT_COLS_PER_BLOCK = OUT_TILES_PER_BLOCK * T16_COLS;
  constexpr int ROWS_PER_WAVE = ROW_TILES_PER_WAVE * 16;
  constexpr int ROWS_PER_BLOCK = WAVES_PER_BLOCK * ROWS_PER_WAVE;
  // Unpadded slab stride: the 272-half padding that breaks the LDS bank
  // conflict also grows this dual's LDS from exactly 32 KB (two blocks
  // per CU) to 34.8 KB (one block), and the occupancy loss measured 0.60x
  // the two-singles path on the plain Q4_K_M gate/up shapes. The
  // unpadded 256-half stride still keeps every column row 32 B aligned,
  // so the vectorized b-fragment loads stay legal; only the bank-conflict
  // padding is given up.
  constexpr int SLAB_STRIDE = QK_K;
  union SharedStorage {
    half_t weights[MATRICES][SLAB_STRIDE * OUT_COLS_PER_BLOCK];
    uint16_t rounded[MATRICES][ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK];
  };
  __shared__ SharedStorage shared;

  const int wave = threadIdx.x >> 5;
  const int lane16 = threadIdx.x & 15;
  const int half_id = (threadIdx.x & 31) >> 4;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int64_t block_row_base =
      static_cast<int64_t>(blockIdx.y) * ROWS_PER_BLOCK;
  const int64_t row_base = block_row_base + wave * ROWS_PER_WAVE;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;

  float8_t acc_a[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
  float8_t acc_b[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
      acc_a[tm][tn] = zero_float8();
      acc_b[tm][tn] = zero_float8();
    }
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int decode_pair = threadIdx.x >> 2;
    if (decode_pair < MATRICES * (OUT_COLS_PER_BLOCK / 2)) {
      const int matrix = decode_pair / (OUT_COLS_PER_BLOCK / 2);
      const int matrix_pair = decode_pair % (OUT_COLS_PER_BLOCK / 2);
      const int tm = matrix_pair / (T16_COLS / 2);
      const int tile_pair = matrix_pair % (T16_COLS / 2);
      const int tile_col0 = tile_pair * 2;
      const uint8_t* __restrict__ tiles = matrix == 0 ? tiles_a : tiles_b;
      constexpr int tile_bytes = qmicro
          ? Q4_QMICRO_T16_BLOCK_BYTES
          : Q4_T16_BLOCK_BYTES;
      const int64_t tile_index =
          (col_tile_base + tm) * blocks_per_row + blk;
      const uint8_t* __restrict__ tile = k_t16_tile_ptr(
          tiles, 0, col_tile_base + tm, blk, out_tiles, blocks_per_row,
          tile_bytes);
      const uint8_t* __restrict__ expanded_metadata = nullptr;
      if constexpr (external_meta) {
        expanded_metadata = (matrix == 0 ? metadata_a : metadata_b) +
            tile_index * Q4_EXPANDED_META_BYTES;
      }
      const float d0 = fp16_bytes_to_float(
          tile + Q4_T16_D_OFFSET + tile_col0 * 2);
      const float d1 = fp16_bytes_to_float(
          tile + Q4_T16_D_OFFSET + (tile_col0 + 1) * 2);
      const float dmin0 = fp16_bytes_to_float(
          tile + Q4_T16_DMIN_OFFSET + tile_col0 * 2);
      const float dmin1 = fp16_bytes_to_float(
          tile + Q4_T16_DMIN_OFFSET + (tile_col0 + 1) * 2);
      const int k_segment = (threadIdx.x & 3) * 8;
#pragma unroll
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
        const uint16_t scale_pair = qmicro
            ? (external_meta
                   ? *reinterpret_cast<const uint16_t*>(
                         expanded_metadata + sb * T16_COLS + tile_col0)
                   : qmicro_coefficient_pair(tile, 0, sb, tile_col0))
            : *reinterpret_cast<const uint16_t*>(
                  tile + Q4_T16_SCALE_OFFSET + sb * T16_COLS + tile_col0);
        const uint16_t min_pair = qmicro
            ? (external_meta
                   ? *reinterpret_cast<const uint16_t*>(
                         expanded_metadata + Q4_SUBBLOCKS * T16_COLS +
                         sb * T16_COLS + tile_col0)
                   : qmicro_coefficient_pair(tile, 1, sb, tile_col0))
            : *reinterpret_cast<const uint16_t*>(
                  tile + Q4_T16_MIN_OFFSET + sb * T16_COLS + tile_col0);
        const float scale0 = d0 * static_cast<float>(scale_pair & 0xFFu);
        const float scale1 = d1 * static_cast<float>(scale_pair >> 8);
        const float min0 = dmin0 * static_cast<float>(min_pair & 0xFFu);
        const float min1 = dmin1 * static_cast<float>(min_pair >> 8);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const int lane32 = k_segment + kk;
          constexpr int q_offset = qmicro
              ? Q4_QMICRO_T16_Q_OFFSET
              : Q4_T16_Q_OFFSET;
          const uint8_t packed = tile[
              q_offset +
              (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) + tile_pair];
          const int k = sb * Q4_SUBBLOCK + lane32;
          const int col0 = tm * T16_COLS + tile_col0;
          shared.weights[matrix][col0 * SLAB_STRIDE + k] = static_cast<half_t>(
              scale0 * static_cast<float>(packed & 0x0Fu) - min0);
          shared.weights[matrix][(col0 + 1) * SLAB_STRIDE + k] =
              static_cast<half_t>(
                  scale1 * static_cast<float>(packed >> 4) - min1);
        }
      }
    }
    __syncthreads();

    if (wave < WAVES_PER_BLOCK) {
      const int64_t block_k_base = blk * QK_K;
#pragma unroll 1
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
#pragma unroll
        for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
          const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
          half16_t a_reg[ROW_TILES_PER_WAVE];
#pragma unroll
          for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
            const int64_t input_row = row_base + tn * 16 + lane16;
            const bool valid_row = input_row < rows;
            a_reg[tn] = load_compact_row_half16<uint16_t>(
                x, valid_row ? input_row : 0, in_features,
                block_k_base + k_off, valid_row);
          }
#pragma unroll
          for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
            const int index =
                (tm * T16_COLS + lane16) * SLAB_STRIDE + k_off;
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
    }
    __syncthreads();
  }

  if (wave < WAVES_PER_BLOCK) {
#pragma unroll
    for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
      const int local_col = tm * T16_COLS + lane16;
      const int64_t out_col = col_tile_base * T16_COLS + local_col;
      if (out_col < out_features) {
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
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
    }
  }
  __syncthreads();

  constexpr int RESULT_COUNT = ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK;
  for (int index = threadIdx.x; index < RESULT_COUNT; index += blockDim.x) {
    const int local_row = index / OUT_COLS_PER_BLOCK;
    const int local_col = index - local_row * OUT_COLS_PER_BLOCK;
    const int64_t out_row = block_row_base + local_row;
    const int64_t result_col = col_tile_base * T16_COLS + local_col;
    if (out_row < rows && result_col < out_features) {
      const float gate = bf16_bits_to_float(shared.rounded[0][index]);
      const float up = bf16_bits_to_float(shared.rounded[1][index]);
      const float sig = 1.0f / (1.0f + expf(-gate));
      out[out_row * out_features + result_col] =
          float_to_bf16_bits(gate * sig * up);
    }
  }
}

// Dense one-expert Q5T16 prefill over the same bytes and arithmetic as the
// selected producer above. One wave owns OUT_TILES 16-column output tiles x
// ROW_TILES 16-row tiles, preserving each output's K16 WMMA association
// while amortizing activation and weight transport in both matrix
// dimensions. The default keeps 32 columns x 64 rows; the low-VGPR
// instantiations shrink the accumulator footprint for latency-bound slabs.
template <int ROW_TILES_PER_BLOCK_ = 4, int OUT_TILES_PER_BLOCK_ = 2, typename scalar_t = uint16_t>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q5_t16_dense_wmma_prefill_bf16_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int ROW_TILES_PER_BLOCK = ROW_TILES_PER_BLOCK_;
  constexpr int OUT_TILES_PER_BLOCK = OUT_TILES_PER_BLOCK_;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int64_t row_base =
      static_cast<int64_t>(blockIdx.y) * ROW_TILES_PER_BLOCK * 16;
  const int lane16 = threadIdx.x & 15;
  const int half_id = threadIdx.x >> 4;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;

  float8_t acc[OUT_TILES_PER_BLOCK][ROW_TILES_PER_BLOCK];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
      acc[tm][tn] = zero_float8();
    }
  }
  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* tile[OUT_TILES_PER_BLOCK];
    float d_f[OUT_TILES_PER_BLOCK];
    float dmin_f[OUT_TILES_PER_BLOCK];
#pragma unroll
    for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
      const int64_t col_tile = col_tile_base + tm;
      const int64_t safe_col_tile =
          col_tile < out_tiles ? col_tile : out_tiles - 1;
      tile[tm] = k_t16_tile_ptr(
          tiles,
          0,
          safe_col_tile,
          blk,
          out_tiles,
          blocks_per_row,
          Q5_T16_BLOCK_BYTES);
      d_f[tm] = fp16_bytes_to_float(
          tile[tm] + Q5_T16_D_OFFSET + lane16 * 2);
      dmin_f[tm] = fp16_bytes_to_float(
          tile[tm] + Q5_T16_DMIN_OFFSET + lane16 * 2);
    }
    const int64_t block_k_base = blk * QK_K;
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
      float scale_f[OUT_TILES_PER_BLOCK];
      float min_f[OUT_TILES_PER_BLOCK];
#pragma unroll
      for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
        scale_f[tm] = d_f[tm] * static_cast<float>(
            tile[tm][Q5_T16_SCALE_OFFSET + sb * T16_COLS + lane16]);
        min_f[tm] = dmin_f[tm] * static_cast<float>(
            tile[tm][Q5_T16_MIN_OFFSET + sb * T16_COLS + lane16]);
      }
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
        half16_t a_reg[ROW_TILES_PER_BLOCK];
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
          const int64_t input_row = row_base + tn * 16 + lane16;
          const bool valid_row = input_row < rows;
          a_reg[tn] = load_compact_row_half16<scalar_t>(
              x,
              valid_row ? input_row : 0,
              in_features,
              block_k_base + k_off,
              valid_row);
        }
#pragma unroll
        for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
          half16_t b_reg;
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int lane32 = kt * K_TILE + kk;
            const uint8_t q = q5_t16_quant(
                tile[tm], sb, lane32, lane16);
            b_reg[kk] = static_cast<half_t>(
                scale_f[tm] * static_cast<float>(q) - min_f[tm]);
          }
#pragma unroll
          for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_reg, acc[tm][tn]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
    const int64_t out_col =
        (col_tile_base + tm) * T16_COLS + lane16;
    if (out_col >= out_features) {
      continue;
    }
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_BLOCK; ++tn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t out_row = row_base + tn * 16 + half_id + j * 2;
        if (out_row < rows) {
          out[out_row * out_features + out_col] =
              float_to_scalar<uint16_t>(acc[tm][tn][j]);
        }
      }
    }
  }
}

// Operation-complete dense Q5T16 gate/up prefill - the Q5 port of the Q4
// dual (gguf_q4_t16_dense_dual_wmma_prefill_silu_bf16_kernel). Four waves
// own one 32-column x 256-row tile; each activation K16 fragment feeds both
// matrices' WMMA chains, and the two 16-KiB LDS weight slabs are decoded once
// per block by all 128 threads (the single-wave owner re-decodes the same
// column slab once per 64-row block). After the final K block the LDS holds
// independently rounded BF16 gate/up tiles so SiLU observes the exact
// unfused projection boundary without global intermediates. The Q5 decode
// (q5_t16_quant: ql nibble | qh bit, per-column scale/min bytes) replaces
// the Q4 packed nibble and packed coefficient pairs.
template <
    int row_tiles_per_wave = 2,
    int active_waves_per_block = 8,
    int threads_per_block = 256>
__launch_bounds__(threads_per_block, 1)
__global__ void gguf_q5_k_t16_dense_dual_wmma_prefill_silu_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int MATRICES = 2;
  constexpr int OUT_TILES_PER_BLOCK = 2;
  constexpr int ROW_TILES_PER_WAVE = row_tiles_per_wave;
  constexpr int WAVES_PER_BLOCK = active_waves_per_block;
  static_assert(
      ROW_TILES_PER_WAVE >= 1 && ROW_TILES_PER_WAVE <= 4,
      "dense dual WMMA row tiles per wave must be in [1, 4]");
  static_assert(
      WAVES_PER_BLOCK >= 1 && WAVES_PER_BLOCK <= 8,
      "dense dual WMMA active waves per block must be in [1, 8]");
  static_assert(
      threads_per_block % 32 == 0 &&
          WAVES_PER_BLOCK * 32 <= threads_per_block,
      "dense dual WMMA thread count must be wave-aligned");
  // The Q5 decode is ~2x the Q4 decode per element (ql + qh bytes), so the
  // decode phase needs the wider block: 256 threads spread the same work
  // over half the per-thread elements the Q4 dual's 128-thread decode pays,
  // which is what keeps the phase-separated loop off the critical path.
  constexpr int NUM_DECODE_PAIRS = MATRICES * OUT_TILES_PER_BLOCK *
      (T16_COLS / 2);
  constexpr int DECODE_TPP = threads_per_block / NUM_DECODE_PAIRS;
  static_assert(
      Q4_SUBBLOCK % DECODE_TPP == 0,
      "decode threads per pair must divide the subblock K count");
  constexpr int OUT_COLS_PER_BLOCK = OUT_TILES_PER_BLOCK * T16_COLS;
  constexpr int ROWS_PER_WAVE = ROW_TILES_PER_WAVE * 16;
  constexpr int ROWS_PER_BLOCK = WAVES_PER_BLOCK * ROWS_PER_WAVE;
  // Unpadded slab stride: the 272-half padding that breaks the LDS bank
  // conflict also grows this dual's LDS from exactly 32 KB (two blocks
  // per CU) to 34.8 KB (one block), and the occupancy loss measured 0.60x
  // the two-singles path on the plain Q4_K_M gate/up shapes. The
  // unpadded 256-half stride still keeps every column row 32 B aligned,
  // so the vectorized b-fragment loads stay legal; only the bank-conflict
  // padding is given up.
  constexpr int SLAB_STRIDE = QK_K;
  union SharedStorage {
    half_t weights[MATRICES][SLAB_STRIDE * OUT_COLS_PER_BLOCK];
    uint16_t rounded[MATRICES][ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK];
  };
  __shared__ SharedStorage shared;

  const int wave = threadIdx.x >> 5;
  const int lane16 = threadIdx.x & 15;
  const int half_id = (threadIdx.x & 31) >> 4;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int64_t block_row_base =
      static_cast<int64_t>(blockIdx.y) * ROWS_PER_BLOCK;
  const int64_t row_base = block_row_base + wave * ROWS_PER_WAVE;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;

  float8_t acc_a[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
  float8_t acc_b[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
      acc_a[tm][tn] = zero_float8();
      acc_b[tm][tn] = zero_float8();
    }
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int decode_pair = threadIdx.x / DECODE_TPP;
    if (decode_pair < NUM_DECODE_PAIRS) {
      const int matrix = decode_pair / (OUT_COLS_PER_BLOCK / 2);
      const int matrix_pair = decode_pair % (OUT_COLS_PER_BLOCK / 2);
      const int tm = matrix_pair / (T16_COLS / 2);
      const int tile_pair = matrix_pair % (T16_COLS / 2);
      const int tile_col0 = tile_pair * 2;
      const uint8_t* __restrict__ tiles = matrix == 0 ? tiles_a : tiles_b;
      const uint8_t* __restrict__ tile = k_t16_tile_ptr(
          tiles, 0, col_tile_base + tm, blk, out_tiles, blocks_per_row,
          Q5_T16_BLOCK_BYTES);
      const float d0 = fp16_bytes_to_float(
          tile + Q5_T16_D_OFFSET + tile_col0 * 2);
      const float d1 = fp16_bytes_to_float(
          tile + Q5_T16_D_OFFSET + (tile_col0 + 1) * 2);
      const float dmin0 = fp16_bytes_to_float(
          tile + Q5_T16_DMIN_OFFSET + tile_col0 * 2);
      const float dmin1 = fp16_bytes_to_float(
          tile + Q5_T16_DMIN_OFFSET + (tile_col0 + 1) * 2);
      const int k_segment =
          (threadIdx.x % DECODE_TPP) * (Q4_SUBBLOCK / DECODE_TPP);
      const int col0 = tm * T16_COLS + tile_col0;
#pragma unroll
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
        const float scale0 = d0 * static_cast<float>(
            tile[Q5_T16_SCALE_OFFSET + sb * T16_COLS + tile_col0]);
        const float scale1 = d1 * static_cast<float>(
            tile[Q5_T16_SCALE_OFFSET + sb * T16_COLS + tile_col0 + 1]);
        const float min0 = dmin0 * static_cast<float>(
            tile[Q5_T16_MIN_OFFSET + sb * T16_COLS + tile_col0]);
        const float min1 = dmin1 * static_cast<float>(
            tile[Q5_T16_MIN_OFFSET + sb * T16_COLS + tile_col0 + 1]);
#pragma unroll
        for (int kk = 0; kk < Q4_SUBBLOCK / DECODE_TPP; ++kk) {
          const int lane32 = k_segment + kk;
          const int k = sb * Q4_SUBBLOCK + lane32;
          const uint8_t q0 =
              q5_t16_quant(tile, sb, lane32, tile_col0);
          const uint8_t q1 =
              q5_t16_quant(tile, sb, lane32, tile_col0 + 1);
          shared.weights[matrix][col0 * SLAB_STRIDE + k] = static_cast<half_t>(
              scale0 * static_cast<float>(q0) - min0);
          shared.weights[matrix][(col0 + 1) * SLAB_STRIDE + k] =
              static_cast<half_t>(
                  scale1 * static_cast<float>(q1) - min1);
        }
      }
    }
    __syncthreads();

    if (wave < WAVES_PER_BLOCK) {
      const int64_t block_k_base = blk * QK_K;
#pragma unroll 1
      for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
#pragma unroll
        for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
          const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
          half16_t a_reg[ROW_TILES_PER_WAVE];
#pragma unroll
          for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
            const int64_t input_row = row_base + tn * 16 + lane16;
            const bool valid_row = input_row < rows;
            a_reg[tn] = load_compact_row_half16<uint16_t>(
                x, valid_row ? input_row : 0, in_features,
                block_k_base + k_off, valid_row);
          }
#pragma unroll
          for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
            const int index =
                (tm * T16_COLS + lane16) * SLAB_STRIDE + k_off;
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
    }
    __syncthreads();
  }

  if (wave < WAVES_PER_BLOCK) {
#pragma unroll
    for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
      const int local_col = tm * T16_COLS + lane16;
      const int64_t out_col = col_tile_base * T16_COLS + local_col;
      if (out_col < out_features) {
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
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
    }
  }
  __syncthreads();

  constexpr int RESULT_COUNT = ROWS_PER_BLOCK * OUT_COLS_PER_BLOCK;
  for (int index = threadIdx.x; index < RESULT_COUNT; index += blockDim.x) {
    const int local_row = index / OUT_COLS_PER_BLOCK;
    const int local_col = index - local_row * OUT_COLS_PER_BLOCK;
    const int64_t out_row = block_row_base + local_row;
    const int64_t result_col = col_tile_base * T16_COLS + local_col;
    if (out_row < rows && result_col < out_features) {
      const float gate = bf16_bits_to_float(shared.rounded[0][index]);
      const float up = bf16_bits_to_float(shared.rounded[1][index]);
      const float sig = 1.0f / (1.0f + expf(-gate));
      out[out_row * out_features + result_col] =
          float_to_bf16_bits(gate * sig * up);
    }
  }
}

// Shared-weight Q5T16 companion for high-M slabs. One workgroup decodes one
// 32-column output slab into LDS, then eight waves consume three independent
// M16 tiles each. This preserves the parent kernel's K16 WMMA order while
// reducing the rows288 weight sweep from five workgroups to one.
template <int WAVES_PER_BLOCK, int ROW_TILES_PER_WAVE, int OUT_TILES_PER_BLOCK,
          typename scalar_t = uint16_t, bool PAIR_COLUMNS = false>
__global__ __launch_bounds__((WAVES_PER_BLOCK > 4 ? 256 : 128), 1)
void gguf_q5_t16_dense_wmma_prefill_shared_bf16_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int OUT_COLS_PER_BLOCK = OUT_TILES_PER_BLOCK * T16_COLS;
  constexpr int ROWS_PER_WAVE = ROW_TILES_PER_WAVE * 16;
  constexpr int ROWS_PER_BLOCK = WAVES_PER_BLOCK * ROWS_PER_WAVE;
  // Padded slab stride: 272 halves = 544 B = 17 x 32 B keeps every
  // column row 32 B aligned for the vectorized b-fragment loads and breaks
  // the 256-half stride's 16-way LDS bank conflict.
  constexpr int SLAB_STRIDE = QK_K + 16;
  __shared__ __align__(1024) half_t weight_tile[OUT_COLS_PER_BLOCK *
                                                 SLAB_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane16 = tid & 15;
  const int half_id = (tid & 31) >> 4;
  const int64_t col_tile_base =
      static_cast<int64_t>(blockIdx.x) * OUT_TILES_PER_BLOCK;
  const int64_t row_base =
      static_cast<int64_t>(blockIdx.y) * ROWS_PER_BLOCK +
      wave * ROWS_PER_WAVE;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t out_tiles = out_features / T16_COLS;

  float8_t acc[OUT_TILES_PER_BLOCK][ROW_TILES_PER_WAVE];
#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
      acc[tm][tn] = zero_float8();
    }
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    if constexpr (PAIR_COLUMNS) {
      // A thread decodes one K16 fragment for two adjacent columns, reusing
      // both packed planes. Half staging and WMMA order are unchanged.
      constexpr int K_FRAGMENTS = QK_K / K_TILE;
      static_assert(WAVES_PER_BLOCK * 32 == OUT_COLS_PER_BLOCK / 2 * K_FRAGMENTS);
      const int local_col = (tid / K_FRAGMENTS) * 2;
      const int local_kt = tid % K_FRAGMENTS;
      const int sb = local_kt / K_TILES_PER_SUBBLOCK;
      const int k_off = local_kt * K_TILE;
      const int col = local_col % T16_COLS;
      const int64_t col_tile = col_tile_base + local_col / T16_COLS;
      const int64_t safe_col_tile = col_tile < out_tiles ? col_tile : out_tiles - 1;
      const uint8_t* tile = k_t16_tile_ptr(
          tiles, 0, safe_col_tile, blk, out_tiles, blocks_per_row, Q5_T16_BLOCK_BYTES);
      float scale[2], min_value[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = col + c;
        const float d = fp16_bytes_to_float(tile + Q5_T16_D_OFFSET + n * 2);
        const float dmin = fp16_bytes_to_float(tile + Q5_T16_DMIN_OFFSET + n * 2);
        scale[c] = d * static_cast<float>(tile[Q5_T16_SCALE_OFFSET + sb * T16_COLS + n]);
        min_value[c] = dmin * static_cast<float>(tile[Q5_T16_MIN_OFFSET + sb * T16_COLS + n]);
      }
#pragma unroll
      for (int kk = 0; kk < K_TILE; ++kk) {
        const int k = k_off + kk;
        const uint8_t ql = tile[Q5_T16_QL_OFFSET + k * (T16_COLS / 2) + (col >> 1)];
        const uint8_t qh = tile[Q5_T16_QH_OFFSET + k * (T16_COLS / 8) + (col >> 3)];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int q = ((ql >> (c * 4)) & 15) | (((qh >> ((col & 7) + c)) & 1) << 4);
          weight_tile[(local_col + c) * SLAB_STRIDE + k] =
              static_cast<half_t>(scale[c] * static_cast<float>(q) - min_value[c]);
        }
      }
    } else {
      constexpr int DECODE_UNITS = OUT_COLS_PER_BLOCK * Q4_SUBBLOCKS *
                                   K_TILES_PER_SUBBLOCK;
      for (int decode_unit = tid; decode_unit < DECODE_UNITS;
           decode_unit += blockDim.x) {
        const int local_col = decode_unit /
                              (Q4_SUBBLOCKS * K_TILES_PER_SUBBLOCK);
        const int local_kt = decode_unit %
                             (Q4_SUBBLOCKS * K_TILES_PER_SUBBLOCK);
        const int sb = local_kt / K_TILES_PER_SUBBLOCK;
        const int kt = local_kt % K_TILES_PER_SUBBLOCK;
        const int tm = local_col / T16_COLS;
        const int col = local_col % T16_COLS;
        const int64_t col_tile = col_tile_base + tm;
        const int64_t safe_col_tile =
            col_tile < out_tiles ? col_tile : out_tiles - 1;
        const uint8_t* __restrict__ tile = k_t16_tile_ptr(
            tiles, 0, safe_col_tile, blk, out_tiles, blocks_per_row,
            Q5_T16_BLOCK_BYTES);
        const float d = fp16_bytes_to_float(
            tile + Q5_T16_D_OFFSET + col * 2);
        const float dmin = fp16_bytes_to_float(
            tile + Q5_T16_DMIN_OFFSET + col * 2);
        const float scale = d * static_cast<float>(
            tile[Q5_T16_SCALE_OFFSET + sb * T16_COLS + col]);
        const float min_value = dmin * static_cast<float>(
            tile[Q5_T16_MIN_OFFSET + sb * T16_COLS + col]);
        const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
#pragma unroll
        for (int kk = 0; kk < K_TILE; ++kk) {
          const int q = q5_t16_quant(tile, sb, kt * K_TILE + kk, col);
          weight_tile[local_col * SLAB_STRIDE + k_off + kk] =
              static_cast<half_t>(scale * static_cast<float>(q) - min_value);
        }
      }
    }
    __syncthreads();

    const int64_t block_k_base = blk * QK_K;
#if defined(__gfx1100__)
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int kt = 0; kt < Q4_SUBBLOCKS * K_TILES_PER_SUBBLOCK; ++kt) {
      const int k_off = kt * K_TILE;
      half16_t a[ROW_TILES_PER_WAVE];
#pragma unroll
      for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
        const int64_t input_row = row_base + tn * 16 + lane16;
        const bool valid_row = input_row < rows;
        a[tn] = load_compact_row_half16<scalar_t>(
            x, valid_row ? input_row : 0, in_features,
            block_k_base + k_off, valid_row);
      }
#pragma unroll
      for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
        const half16_t b = *reinterpret_cast<const half16_t*>(
            &weight_tile[(tm * T16_COLS + lane16) * SLAB_STRIDE + k_off]);
#pragma unroll
        for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
          acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              a[tn], b, acc[tm][tn]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int tm = 0; tm < OUT_TILES_PER_BLOCK; ++tm) {
    const int64_t out_col = (col_tile_base + tm) * T16_COLS + lane16;
    if (out_col >= out_features) continue;
#pragma unroll
    for (int tn = 0; tn < ROW_TILES_PER_WAVE; ++tn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t out_row = row_base + tn * 16 + half_id + j * 2;
        if (out_row < rows) {
          out[out_row * out_features + out_col] =
              float_to_scalar<uint16_t>(acc[tm][tn][j]);
        }
      }
    }
  }
}

// Quality-safe Laguna candidate: each block owns one natural expert and one
// 16-column output tile, then walks that expert's compact rows in M16 tiles.
// This consumes the resident no-D2H active-expert metadata directly, avoids a
// padded-row prefix/table, and Kahan-accumulates independent K16 WMMA partials.
template <typename scalar_t, int qtype>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_k_t16_selected_expert_major_wmma_comp_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ active_experts,
    const int64_t* __restrict__ active_count_ptr,
    const uint8_t* __restrict__ tiles,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts) {
  static_assert(qtype == 4 || qtype == 6, "expert-major path supports Q4 or Q6");
  const int64_t out_tiles = out_features / T16_COLS;
  const int64_t active_idx = static_cast<int64_t>(blockIdx.x) / out_tiles;
  const int64_t col_tile = static_cast<int64_t>(blockIdx.x) - active_idx * out_tiles;
  const int64_t active_count = active_count_ptr[0];
  if (active_idx >= active_count || active_count <= 0 || active_count > num_experts) return;

  const int64_t expert_id = active_experts[active_idx];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int64_t begin = expert_start_compact[expert_id];
  const int64_t end = expert_start_compact[expert_id + 1];
  if (begin < 0 || begin >= end || end > compact_rows) return;

  const int lane16 = threadIdx.x & 15;
  const int half_id = threadIdx.x >> 4;
  const int64_t out_col = col_tile * T16_COLS + lane16;
  const int col_in_slab = lane16;
  constexpr int q_block_values = QK_K;
  const int64_t blocks_per_row = in_features / q_block_values;
  constexpr int tile_bytes = qtype_block_bytes<qtype>();

  for (int64_t row_base = begin; row_base < end; row_base += 16) {
    const int64_t local_row = row_base + lane16;
    const bool valid_row = local_row < end;
    const int64_t compact_row = valid_row ? local_row : 0;
    float8_t sum = zero_float8();
    float8_t compensation = zero_float8();

    for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
      const uint8_t* __restrict__ tile = k_t16_tile_ptr(
          tiles, expert_id, col_tile, blk, out_tiles, blocks_per_row, tile_bytes);
      const int64_t g_k_base = blk * static_cast<int64_t>(q_block_values);

      if constexpr (qtype == 4) {
        const float d_f = fp16_bytes_to_float(
            tile + Q4_T16_D_OFFSET + col_in_slab * 2);
        const float dmin_f = fp16_bytes_to_float(
            tile + Q4_T16_DMIN_OFFSET + col_in_slab * 2);
#pragma unroll
        for (int sb = 0; sb < Q4_SUBBLOCKS; ++sb) {
          const float scale_f = d_f * static_cast<float>(
              tile[Q4_T16_SCALE_OFFSET + sb * T16_COLS + col_in_slab]);
          const float min_f = dmin_f * static_cast<float>(
              tile[Q4_T16_MIN_OFFSET + sb * T16_COLS + col_in_slab]);
#pragma unroll
          for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
            const int k_off = sb * Q4_SUBBLOCK + kt * K_TILE;
            const half16_t a_reg = load_compact_row_half16<scalar_t>(
                x, compact_row, in_features, g_k_base + k_off, valid_row);
            half16_t b_reg;
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
              const int lane32 = kt * K_TILE + kk;
              const uint8_t q = q4_t16_quant(
                  tile, sb, lane32, col_in_slab);
              b_reg[kk] = static_cast<half_t>(
                  scale_f * static_cast<float>(q) - min_f);
            }
            compensated_wmma_accumulate(
                a_reg, b_reg, &sum, &compensation);
          }
        }
      } else if constexpr (qtype == 6) {
        const float d_f = fp16_bytes_to_float(
            tile + Q6_T16_D_OFFSET + col_in_slab * 2);
        const int8_t* __restrict__ scales =
            reinterpret_cast<const int8_t*>(tile + Q6_T16_SCALE_OFFSET);
#pragma unroll
        for (int kt = 0; kt < K_TILES_PER_BLOCK; ++kt) {
          const int k_off = kt * K_TILE;
          const half16_t a_reg = load_compact_row_half16<scalar_t>(
              x, compact_row, in_features, g_k_base + k_off, valid_row);
          const int g16 = k_off >> 4;
          const float scale_f = d_f * static_cast<float>(
              scales[g16 * T16_COLS + col_in_slab]);
          half16_t b_reg;
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int q = q6_t16_quant(tile, k_off + kk, col_in_slab);
            b_reg[kk] = static_cast<half_t>(
                scale_f * static_cast<float>(q));
          }
          compensated_wmma_accumulate(
              a_reg, b_reg, &sum, &compensation);
        }
      }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t out_row = row_base + half_id + j * 2;
      if (out_row < end) {
        out[out_row * out_features + out_col] =
            float_to_scalar<scalar_t>(sum[j]);
      }
    }
  }
}

template <typename scalar_t, int qtype>
int launch_k_t16_selected_expert_major_comp(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* active_experts,
    const int64_t* active_count,
    const uint8_t* tiles,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    hipStream_t stream) {
  constexpr int q_block_values = QK_K;
  if (x == nullptr || expert_start_compact == nullptr ||
      active_experts == nullptr || active_count == nullptr || tiles == nullptr ||
      out == nullptr || compact_rows <= 0 || in_features <= 0 ||
      (in_features % q_block_values) != 0 || out_features <= 0 ||
      (out_features % T16_COLS) != 0 || num_experts <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_tiles = out_features / T16_COLS;
  const dim3 block(32);
  const dim3 grid(static_cast<unsigned int>(num_experts * out_tiles));
  hipLaunchKernelGGL(
      (gguf_k_t16_selected_expert_major_wmma_comp_kernel<scalar_t, qtype>),
      grid, block, 0, stream, x, expert_start_compact, active_experts,
      active_count, tiles, out, compact_rows, in_features, out_features,
      num_experts);
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, int qtype, bool qmicro = false>
int launch_k_t16_selected(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* tiles,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  if (!valid_selected_k_t16_common(
          x,
          expert_start_compact,
          expert_start_wmma,
          tile_expert,
          tiles,
          out,
          compact_rows,
          in_features,
          out_features,
          num_experts,
          wmma_total_rows)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t row_tiles = wmma_total_rows / 16;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>((out_features + 15) / 16),
      static_cast<unsigned int>(row_tiles));
  hipLaunchKernelGGL(
      (gguf_k_t16_selected_wmma_prefill_compact_kernel<scalar_t, qtype, qmicro>),
      grid,
      block,
      0,
      stream,
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      tiles,
      out,
      compact_rows,
      in_features,
      out_features,
      num_experts,
      wmma_total_rows);
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, int qtype, bool qmicro = false>
int launch_k_t16_selected_tile64(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* tiles,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  if (!valid_selected_k_t16_common(
          x, expert_start_compact, expert_start_wmma, tile_expert, tiles,
          out, compact_rows, in_features, out_features, num_experts,
          wmma_total_rows)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(256);
  const dim3 grid(
      static_cast<unsigned int>((out_features + 63) / 64),
      static_cast<unsigned int>((wmma_total_rows + 63) / 64));
  hipLaunchKernelGGL(
      (gguf_k_t16_selected_wmma_prefill_tile64_kernel<scalar_t, qtype, qmicro>),
      grid, block, 0, stream, x, expert_start_compact, expert_start_wmma,
      tile_expert, tiles, out, compact_rows, in_features, out_features,
      num_experts, wmma_total_rows);
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, int qtype, bool qmicro = false, int NUM_WAVES = 4>
int launch_k_t16_selected_pair32_nwave(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* tiles,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  if (!valid_selected_k_t16_common(
          x,
          expert_start_compact,
          expert_start_wmma,
          tile_expert,
          tiles,
          out,
          compact_rows,
          in_features,
          out_features,
          num_experts,
          wmma_total_rows)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t row_tiles = wmma_total_rows / 16;
  constexpr int BLOCK_COLS = NUM_WAVES * 16;
  const dim3 block(NUM_WAVES * 32);
  const dim3 grid(
      static_cast<unsigned int>((out_features + BLOCK_COLS - 1) / BLOCK_COLS),
      static_cast<unsigned int>((row_tiles + 1) / 2));
  hipLaunchKernelGGL(
      (gguf_k_t16_selected_wmma_prefill_pair32_nwave_kernel<
          scalar_t, qtype, qmicro, NUM_WAVES>),
      grid,
      block,
      0,
      stream,
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      tiles,
      out,
      compact_rows,
      in_features,
      out_features,
      num_experts,
      wmma_total_rows);
  return static_cast<int>(hipGetLastError());
}

template <bool qmicro = false, typename scalar_t = uint16_t>
int launch_q4_t16_dense_wmma_prefill_bf16(
    const scalar_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features <= 0 || (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int Q4_DENSE_TILE_COLS = 3 * T16_COLS;
  constexpr int Q4_DENSE_TILE_ROWS = 4 * 16;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + Q4_DENSE_TILE_COLS - 1) / Q4_DENSE_TILE_COLS),
      static_cast<unsigned int>(
          (rows + Q4_DENSE_TILE_ROWS - 1) / Q4_DENSE_TILE_ROWS));
  hipLaunchKernelGGL(
      (gguf_q4_t16_dense_wmma_prefill_bf16_kernel<qmicro, 4, 3, scalar_t>),
      grid,
      block,
      0,
      stream,
      x,
      tiles,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

template <int LOWVGPR_ROW_TILES, typename scalar_t = uint16_t>
static int launch_q4_t16_dense_wmma_prefill_lowvgpr_impl(
    const scalar_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream);

int launch_q4_t16_dense_wmma_prefill_lowvgpr_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  // Low-VGPR 32-row-block owner for latency-bound low-M slabs.
  return launch_q4_t16_dense_wmma_prefill_lowvgpr_impl<2>(
      x, tiles, out, rows, in_features, out_features, stream);
}

int launch_q4_t16_dense_wmma_prefill_lowvgpr48_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  // Low-VGPR 48-row-block owner: one row-block for slabs up to 48 rows.
  return launch_q4_t16_dense_wmma_prefill_lowvgpr_impl<3>(
      x, tiles, out, rows, in_features, out_features, stream);
}

template <int LOWVGPR_ROW_TILES, typename scalar_t>
static int launch_q4_t16_dense_wmma_prefill_lowvgpr_impl(
    const scalar_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features <= 0 || (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>(out_features / T16_COLS),
      static_cast<unsigned int>(
          (rows + LOWVGPR_ROW_TILES * 16 - 1) / (LOWVGPR_ROW_TILES * 16)));
  hipLaunchKernelGGL(
      (gguf_q4_t16_dense_wmma_prefill_bf16_kernel<false, LOWVGPR_ROW_TILES, 1, scalar_t>),
      grid,
      block,
      0,
      stream,
      x,
      tiles,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

int launch_q4_t16_dense_wmma_smallm_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles == nullptr || out == nullptr || rows <= 0 ||
      rows > 16 || in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features <= 0 || (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int Q4_DENSE_TILE_COLS = 3 * T16_COLS;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + Q4_DENSE_TILE_COLS - 1) / Q4_DENSE_TILE_COLS),
      1);
  hipLaunchKernelGGL(
      (gguf_q4_t16_dense_wmma_prefill_bf16_kernel<false, 1>),
      grid,
      block,
      0,
      stream,
      x,
      tiles,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

template <
    int Q4_SHARED_OUT_TILES = 3,
    int Q4_SHARED_WAVES = 4,
    int Q4_SHARED_ROW_TILES = 4,
    typename scalar_t = uint16_t,
    bool SKIP_INACTIVE_WAVES = false>
int launch_q4_t16_dense_wmma_prefill_shared_b_impl(
    const scalar_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features <= 0 || (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int Q4_DENSE_TILE_COLS = Q4_SHARED_OUT_TILES * T16_COLS;
  constexpr int Q4_DENSE_TILE_ROWS =
      Q4_SHARED_WAVES * Q4_SHARED_ROW_TILES * 16;
  const dim3 block(Q4_SHARED_WAVES * 32);
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + Q4_DENSE_TILE_COLS - 1) / Q4_DENSE_TILE_COLS),
      static_cast<unsigned int>(
          (rows + Q4_DENSE_TILE_ROWS - 1) / Q4_DENSE_TILE_ROWS));
  hipLaunchKernelGGL(
      (gguf_q4_t16_dense_wmma_prefill_shared_b_bf16_kernel<
          Q4_SHARED_OUT_TILES, Q4_SHARED_WAVES, Q4_SHARED_ROW_TILES,
          scalar_t, SKIP_INACTIVE_WAVES>),
      grid,
      block,
      0,
      stream,
      x,
      tiles,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

int launch_q4_t16_dense_wmma_prefill_shared_b_row64_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int Q4_DENSE_TILE_ROWS = 4 * 1 * 16;
  if ((rows % Q4_DENSE_TILE_ROWS) == 0) {
    return launch_q4_t16_dense_wmma_prefill_shared_b_impl<
        3, 4, 1, uint16_t, false>(
        x, tiles, out, rows, in_features, out_features, stream);
  }
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<
      3, 4, 1, uint16_t, true>(
      x, tiles, out, rows, in_features, out_features, stream);
}

int launch_q4_t16_dense_dual_wmma_smallm_silu_bf16(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles_a == nullptr || tiles_b == nullptr ||
      out == nullptr || rows < 2 || rows > 16 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(64);
  const dim3 grid(
      static_cast<unsigned int>(out_features / T16_COLS),
      static_cast<unsigned int>((rows + 15) / 16));
  hipLaunchKernelGGL(
      gguf_q4_t16_dense_dual_wmma_smallm_silu_bf16_kernel,
      grid,
      block,
      0,
      stream,
      x,
      tiles_a,
      tiles_b,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

template <
    bool qmicro = false,
    bool external_meta = false,
    int row_tiles_per_wave = 4,
    int active_waves_per_block = 4>
int launch_q4_t16_dense_dual_wmma_prefill_silu_bf16(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint8_t* metadata_a,
    uint8_t* metadata_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles_a == nullptr || tiles_b == nullptr ||
      out == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % (2 * T16_COLS)) != 0 ||
      (external_meta && (metadata_a == nullptr || metadata_b == nullptr))) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if constexpr (external_meta) {
    const int64_t tile_count =
        (out_features / T16_COLS) * (in_features / QK_K);
    const dim3 metadata_block(128);
    const dim3 metadata_grid(static_cast<unsigned int>(tile_count));
    hipLaunchKernelGGL(
        gguf_q4_qmicro_expand_dual_metadata_kernel,
        metadata_grid,
        metadata_block,
        0,
        stream,
        tiles_a,
        tiles_b,
        metadata_a,
        metadata_b,
        tile_count);
    const hipError_t metadata_status = hipGetLastError();
    if (metadata_status != hipSuccess) {
      return static_cast<int>(metadata_status);
    }
  }
  constexpr int Q4_DENSE_TILE_COLS = 2 * T16_COLS;
  constexpr int Q4_DENSE_TILE_ROWS =
      active_waves_per_block * row_tiles_per_wave * 16;
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + Q4_DENSE_TILE_COLS - 1) / Q4_DENSE_TILE_COLS),
      static_cast<unsigned int>(
          (rows + Q4_DENSE_TILE_ROWS - 1) / Q4_DENSE_TILE_ROWS));
  hipLaunchKernelGGL(
      (gguf_q4_t16_dense_dual_wmma_prefill_silu_bf16_kernel<
          qmicro, external_meta, row_tiles_per_wave, active_waves_per_block>),
      grid,
      block,
      0,
      stream,
      x,
      tiles_a,
      tiles_b,
      metadata_a,
      metadata_b,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

int launch_q4_t16_dense_unequal_dual_wmma_prefill_bf16(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    hipStream_t stream) {
  if (x == nullptr || tiles_a == nullptr || tiles_b == nullptr ||
      out_a == nullptr || out_b == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features_a < out_features_b ||
      out_features_b <= 0 || (out_features_a % (2 * T16_COLS)) != 0 ||
      (out_features_b % (2 * T16_COLS)) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int PAIRED_TILE_COLS = 2 * T16_COLS;
  constexpr int TAIL_TILE_COLS = 3 * T16_COLS;
  constexpr int TILE_ROWS = 4 * 4 * 16;
  const dim3 block(128);
  const dim3 paired_grid(
      static_cast<unsigned int>(out_features_b / PAIRED_TILE_COLS),
      static_cast<unsigned int>((rows + TILE_ROWS - 1) / TILE_ROWS));
  hipLaunchKernelGGL(
      gguf_q4_t16_dense_unequal_dual_wmma_prefill_bf16_kernel,
      paired_grid,
      block,
      0,
      stream,
      x,
      tiles_a,
      tiles_b,
      out_a,
      out_b,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  const hipError_t pair_status = hipGetLastError();
  if (pair_status != hipSuccess) return static_cast<int>(pair_status);

  const int64_t tail_features = out_features_a - out_features_b;
  if (tail_features > 0) {
    const dim3 tail_grid(
        static_cast<unsigned int>(
            (tail_features + TAIL_TILE_COLS - 1) / TAIL_TILE_COLS),
        static_cast<unsigned int>((rows + TILE_ROWS - 1) / TILE_ROWS));
    hipLaunchKernelGGL(
        gguf_q4_t16_dense_wmma_prefill_shared_b_tail_bf16_kernel,
        tail_grid,
        block,
        0,
        stream,
        x,
        tiles_a,
        out_a,
        rows,
        in_features,
        out_features_a,
        out_features_b);
  }
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t = uint16_t>
int launch_q5_t16_dense_wmma_prefill_bf16(
    const scalar_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features <= 0 || (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int Q5_DENSE_TILE_COLS = 2 * T16_COLS;
  constexpr int Q5_DENSE_TILE_ROWS = 4 * 16;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + Q5_DENSE_TILE_COLS - 1) / Q5_DENSE_TILE_COLS),
      static_cast<unsigned int>(
          (rows + Q5_DENSE_TILE_ROWS - 1) / Q5_DENSE_TILE_ROWS));
  hipLaunchKernelGGL(
      (gguf_q5_t16_dense_wmma_prefill_bf16_kernel<4, 2, scalar_t>),
      grid,
      block,
      0,
      stream,
      x,
      tiles,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

template <
    int row_tiles_per_wave = 2,
    int active_waves_per_block = 8,
    int threads_per_block = 256>
int launch_q5_k_t16_dense_dual_wmma_prefill_silu_bf16(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles_a == nullptr || tiles_b == nullptr ||
      out == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % (2 * T16_COLS)) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int Q5_DENSE_TILE_COLS = 2 * T16_COLS;
  constexpr int Q5_DENSE_TILE_ROWS =
      active_waves_per_block * row_tiles_per_wave * 16;
  const dim3 block(threads_per_block);
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + Q5_DENSE_TILE_COLS - 1) / Q5_DENSE_TILE_COLS),
      static_cast<unsigned int>(
          (rows + Q5_DENSE_TILE_ROWS - 1) / Q5_DENSE_TILE_ROWS));
  hipLaunchKernelGGL(
      (gguf_q5_k_t16_dense_dual_wmma_prefill_silu_bf16_kernel<
          row_tiles_per_wave, active_waves_per_block, threads_per_block>),
      grid,
      block,
      0,
      stream,
      x,
      tiles_a,
      tiles_b,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

template <int WAVES = 8, int ROW_TILES = 3, int OUT_TILES = 2,
          typename scalar_t = uint16_t, bool PAIR_COLUMNS = false>
int launch_q5_t16_dense_wmma_prefill_shared_bf16(
    const scalar_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features <= 0 || (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(WAVES * 32);
  const dim3 grid(
      static_cast<unsigned int>((out_features + OUT_TILES * T16_COLS - 1) /
                                (OUT_TILES * T16_COLS)),
      static_cast<unsigned int>((rows + WAVES * ROW_TILES * 16 - 1) /
                                (WAVES * ROW_TILES * 16)));
  hipLaunchKernelGGL(
      (gguf_q5_t16_dense_wmma_prefill_shared_bf16_kernel<
          WAVES, ROW_TILES, OUT_TILES, scalar_t, PAIR_COLUMNS>),
      grid, block, 0, stream, x, tiles, out, rows, in_features, out_features);
  return static_cast<int>(hipGetLastError());
}

int launch_q5_t16_dense_wmma_prefill_shared8r3_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<8, 3>(
      x, tiles, out, rows, in_features, out_features, stream);
}

int launch_q5_t16_dense_wmma_prefill_shared8r2_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  // 256-row blocks: no tail waste at the 512-row prefill shape.
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<8, 2>(
      x, tiles, out, rows, in_features, out_features, stream);
}

int launch_q5_t16_dense_wmma_prefill_shared8r2w64_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  // 64-column sweep candidate: halves the redundant activation traffic.
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<8, 2, 4>(
      x, tiles, out, rows, in_features, out_features, stream);
}

int launch_q5_t16_dense_wmma_prefill_shared8r4_bf16(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  // 512-row blocks: one decode pass per column tile at the 512-row shape.
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<8, 4>(
      x, tiles, out, rows, in_features, out_features, stream);
}

template <int Q5_LOWVGPR_ROW_TILES, typename scalar_t = uint16_t>
static int launch_q5_t16_dense_wmma_prefill_lowvgpr_impl(
    const scalar_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || tiles == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features <= 0 || (out_features % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Low-VGPR instantiation for latency-bound low-M slabs: one 16-column
  // out tile per 32-thread block with a 16/24-float accumulator; identical
  // per-tile K16 WMMA order to the 32-column owner.
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>(out_features / T16_COLS),
      static_cast<unsigned int>(
          (rows + Q5_LOWVGPR_ROW_TILES * 16 - 1) /
              (Q5_LOWVGPR_ROW_TILES * 16)));
  hipLaunchKernelGGL(
      (gguf_q5_t16_dense_wmma_prefill_bf16_kernel<Q5_LOWVGPR_ROW_TILES, 1, scalar_t>),
      grid,
      block,
      0,
      stream,
      x,
      tiles,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

}  // namespace

#define HIPENGINE_GGUF_K_T16_SELECTED_WMMA_EXPORT(NAME, QTYPE) \
extern "C" int hipengine_##NAME##_selected_wmma_prefill_compact_bf16_bf16_out( \
    const uint16_t* x, \
    const int64_t* expert_start_compact, \
    const int64_t* expert_start_wmma, \
    const int64_t* tile_expert, \
    const uint8_t* tiles, \
    uint16_t* out, \
    int64_t compact_rows, \
    int64_t in_features, \
    int64_t out_features, \
    int64_t num_experts, \
    int64_t wmma_total_rows, \
    hipStream_t stream) { \
  return launch_k_t16_selected<uint16_t, QTYPE>( \
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out, \
      compact_rows, in_features, out_features, num_experts, wmma_total_rows, stream); \
} \
extern "C" int hipengine_##NAME##_selected_wmma_prefill_compact_fp16_fp16_out( \
    const half_t* x, \
    const int64_t* expert_start_compact, \
    const int64_t* expert_start_wmma, \
    const int64_t* tile_expert, \
    const uint8_t* tiles, \
    half_t* out, \
    int64_t compact_rows, \
    int64_t in_features, \
    int64_t out_features, \
    int64_t num_experts, \
    int64_t wmma_total_rows, \
    hipStream_t stream) { \
  return launch_k_t16_selected<half_t, QTYPE>( \
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out, \
      compact_rows, in_features, out_features, num_experts, wmma_total_rows, stream); \
}

HIPENGINE_GGUF_K_T16_SELECTED_WMMA_EXPORT(gguf_q4_k_t16, 4)
HIPENGINE_GGUF_K_T16_SELECTED_WMMA_EXPORT(gguf_q5_k_t16, 5)
HIPENGINE_GGUF_K_T16_SELECTED_WMMA_EXPORT(gguf_q6_k_t16, 6)

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_bf16<false>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1: F16-staged activation sibling (x bits are IEEE half). Identical
// weights, schedule, and BF16 store; only the activation operand encoding
// differs, so the per-element BF16->F16 WMMA converts disappear in favor of
// one vectorized half16 load per row tile.
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_bf16<false, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_smallm_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_smallm_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_lowvgpr_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_lowvgpr_impl<2, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_lowvgpr48_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_lowvgpr_impl<3, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_qmicro_t16_wmma_prefill_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_bf16<true>(
      x, tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<3, 4>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// 64-column sweep candidate (2026-09-10): the Q5 wide-N sweep showed
// doubling the columns per block halves the redundant activation traffic
// and amortizes each a-fragment load over twice the WMMA work.
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b_w64_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<4, 8, 2>(
      x, tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b_row64_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_row64_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1: F16-staged activation sibling of the shared-B owner (x bits are
// IEEE half). Wide projections use the 8-wave <5,8,2> tile (more threads
// decode the slab, wider N amortizes activation re-reads); narrow outputs
// keep the <3,4,4> default because wide-N underfills them.
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (out_features >= 1024) {
    return launch_q4_t16_dense_wmma_prefill_shared_b_impl<5, 8, 2, half_t>(
        reinterpret_cast<const half_t*>(x),
        tiles,
        out,
        rows,
        in_features,
        out_features,
        stream);
  }
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<3, 4, 4, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

// 32-column-block twin of the F16-staged shared-b owner. The gfx1151 router
// selects it from its measured shape-and-row table (Radeon 8060S, 2026-11-24):
// bit-identical to the ladder's owner and 0.52-0.98x its time on five
// Qwen3.8-27B UD-Q4_K_M shapes between 69 and 256 rows.
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b2t2_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<2, 8, 2, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b2r1_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<2, 2, 1>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// One wave per 16-column, 16-row tile: twice the work groups of shared_b2r1 for a matrix with few
// outputs. For up to 16 rows; the arithmetic per output is the same.
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b1r1_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<1, 1, 1>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b2r1_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<2, 2, 1, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<3, 8, 3>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<3, 8, 3, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<2, 2>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b2w2_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<2, 2, 4, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b2w4_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<2, 4>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q4_k_t16_wmma_prefill_shared_b2w4_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_wmma_prefill_shared_b_impl<2, 4, 4, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

// F16-staged shared-B prefill owners selected by shape and row band.
// Every tile geometry keeps the same per-output K16 WMMA association, so
// their BF16 outputs are bit-identical; the owner only changes block shape,
// wave count, row-tile count, and inactive-wave elision.
#define HIPENGINE_Q4_F16_SHARED_OWNER(NAME, OUT_TILES, WAVES, ROW_TILES) \
  extern "C" int NAME( \
      const uint16_t* x, const uint8_t* tiles, uint16_t* out, \
      int64_t rows, int64_t in_features, int64_t out_features, \
      hipStream_t stream) { \
    return launch_q4_t16_dense_wmma_prefill_shared_b_impl< \
        OUT_TILES, WAVES, ROW_TILES, half_t, true>( \
        reinterpret_cast<const half_t*>(x), tiles, out, rows, in_features, \
        out_features, stream); \
  }
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b3w8r1s_fp16_in_bf16_out,
    3, 8, 1)
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b4w8r1s_fp16_in_bf16_out,
    4, 8, 1)
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b5w8r1s_fp16_in_bf16_out,
    5, 8, 1)
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b3w8r2s_fp16_in_bf16_out,
    3, 8, 2)
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b4w8r2s_fp16_in_bf16_out,
    4, 8, 2)
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b5w8r2s_fp16_in_bf16_out,
    5, 8, 2)
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b6w8r2s_fp16_in_bf16_out,
    6, 8, 2)
HIPENGINE_Q4_F16_SHARED_OWNER(
    hipengine_gguf_q4_k_t16_wmma_prefill_shared_b3w8r3s_fp16_in_bf16_out,
    3, 8, 3)
#undef HIPENGINE_Q4_F16_SHARED_OWNER

extern "C" int hipengine_gguf_q4_k_t16_dense_dual_wmma_smallm_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_smallm_silu_bf16(
      x, tiles_a, tiles_b, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_dense_dual_wmma_prefill_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_prefill_silu_bf16<false, false>(
      x, tiles_a, tiles_b, nullptr, nullptr, out, rows, in_features,
      out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_dense_dual_wmma_prefill_row32_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_prefill_silu_bf16<false, false, 1, 2>(
      x, tiles_a, tiles_b, nullptr, nullptr, out, rows, in_features,
      out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_dense_dual_wmma_prefill_row48_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_prefill_silu_bf16<false, false, 1, 3>(
      x, tiles_a, tiles_b, nullptr, nullptr, out, rows, in_features,
      out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_dense_dual_wmma_prefill_row64_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_prefill_silu_bf16<false, false, 1>(
      x, tiles_a, tiles_b, nullptr, nullptr, out, rows, in_features,
      out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_dense_dual_wmma_prefill_row128_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_prefill_silu_bf16<false, false, 2>(
      x, tiles_a, tiles_b, nullptr, nullptr, out, rows, in_features,
      out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_qmicro_t16_dense_dual_wmma_prefill_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_prefill_silu_bf16<true, false>(
      x, tiles_a, tiles_b, nullptr, nullptr, out, rows, in_features,
      out_features, stream);
}

extern "C" int
hipengine_gguf_q4_k_qmicro_t16_dense_dual_wmma_prefill_expanded_meta_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint8_t* metadata_a,
    uint8_t* metadata_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q4_t16_dense_dual_wmma_prefill_silu_bf16<true, true>(
      x, tiles_a, tiles_b, metadata_a, metadata_b, out, rows, in_features,
      out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_t16_dense_unequal_dual_wmma_prefill_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    hipStream_t stream) {
  return launch_q4_t16_dense_unequal_dual_wmma_prefill_bf16(
      x, tiles_a, tiles_b, out_a, out_b, rows, in_features, out_features_a,
      out_features_b, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1: F16-staged activation sibling of the Q5 dense owner (x bits are
// IEEE half).
extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_bf16<half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles,
      out,
      rows,
      in_features,
      out_features,
      stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared8r3_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared8r3_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

// Shared-LDS single-matrix retiles measured on the W7900/XTX for the 512-row
// prefill shapes (2026-09-10, alongside the Q5 dual).
extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared8r2_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared8r2_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared8r2w64_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared8r2w64_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared8r4_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared8r4_bf16(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared8r3_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<8, 3, 2, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared8r3_pair_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<8, 3, 2, half_t, true>(
      reinterpret_cast<const half_t*>(x),
      tiles, out, rows, in_features, out_features, stream);
}

// One M16 row tile per wave: a block covers 128 rows, so each wave carries a
// quarter of the accumulator registers of the 8r3 form and the 256-row serving
// chunk runs two blocks per 32-column slab. Same decode, K order and WMMA
// arithmetic per output as 8r3 (bit-identical on every screened shape); on the
// Radeon 8060S (2026-11-24, Qwen3.8-27B UD-Q4_K_M, 256 rows) it took
// 0.88-0.93x the time of the pair-column 8r3 owner.
extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared8r1_pair_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<8, 1, 2, half_t, true>(
      reinterpret_cast<const half_t*>(x),
      tiles, out, rows, in_features, out_features, stream);
}

// Small blocks for the row counts of target checks: 32 rows by 16 columns, and 64 by 32. The decode,
// K order and WMMA arithmetic per output are those of 8r3.
extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared2r1n1_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<2, 1, 1>(
      x, tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_shared4r1_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_shared_bf16<4, 1>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// Q5T16 gate/up dual fused-SiLU prefill (2026-09-10, UD impact-list task 4):
// the Q4 dual's structure with the Q5 tile decode. The default is the exact
// 256-row parent; the row32/48/64/128 retiles cover the smaller-M slabs.
extern "C" int hipengine_gguf_q5_k_t16_dense_dual_wmma_prefill_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_k_t16_dense_dual_wmma_prefill_silu_bf16<2, 8, 256>(
      x, tiles_a, tiles_b, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_dense_dual_wmma_prefill_row32_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_k_t16_dense_dual_wmma_prefill_silu_bf16<1, 2, 128>(
      x, tiles_a, tiles_b, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_dense_dual_wmma_prefill_row48_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_k_t16_dense_dual_wmma_prefill_silu_bf16<1, 3, 128>(
      x, tiles_a, tiles_b, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_dense_dual_wmma_prefill_row64_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_k_t16_dense_dual_wmma_prefill_silu_bf16<1, 4, 128>(
      x, tiles_a, tiles_b, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_dense_dual_wmma_prefill_row128_silu_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles_a,
    const uint8_t* tiles_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_k_t16_dense_dual_wmma_prefill_silu_bf16<1, 8, 256>(
      x, tiles_a, tiles_b, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_lowvgpr_impl<2>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_lowvgpr_impl<2, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_lowvgpr_impl<3>(
      x, tiles, out, rows, in_features, out_features, stream);
}

// B2 P1 F16-staged sibling (x bits are IEEE half).
extern "C" int hipengine_gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out(
    const uint16_t* x,
    const uint8_t* tiles,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q5_t16_dense_wmma_prefill_lowvgpr_impl<3, half_t>(
      reinterpret_cast<const half_t*>(x),
      tiles, out, rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q5_k_qmicro_t16_selected_wmma_prefill_compact_bf16_bf16_out(
    const uint16_t* x, const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma, const int64_t* tile_expert,
    const uint8_t* tiles, uint16_t* out, int64_t compact_rows,
    int64_t in_features, int64_t out_features, int64_t num_experts,
    int64_t wmma_total_rows, hipStream_t stream) {
  return launch_k_t16_selected<uint16_t, 5, true>(
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out,
      compact_rows, in_features, out_features, num_experts, wmma_total_rows,
      stream);
}

extern "C" int hipengine_gguf_q5_k_qmicro_t16_selected_wmma_prefill_compact_fp16_fp16_out(
    const half_t* x, const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma, const int64_t* tile_expert,
    const uint8_t* tiles, half_t* out, int64_t compact_rows,
    int64_t in_features, int64_t out_features, int64_t num_experts,
    int64_t wmma_total_rows, hipStream_t stream) {
  return launch_k_t16_selected<half_t, 5, true>(
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out,
      compact_rows, in_features, out_features, num_experts, wmma_total_rows,
      stream);
}

#define HIPENGINE_GGUF_K_T16_SELECTED_PAIR32_EXPORT(NAME, QTYPE, QMICRO) \
extern "C" int hipengine_##NAME##_selected_wmma_prefill_pair32_nwave_bf16_bf16_out( \
    const uint16_t* x, \
    const int64_t* expert_start_compact, \
    const int64_t* expert_start_wmma, \
    const int64_t* tile_expert, \
    const uint8_t* tiles, \
    uint16_t* out, \
    int64_t compact_rows, \
    int64_t in_features, \
    int64_t out_features, \
    int64_t num_experts, \
    int64_t wmma_total_rows, \
    hipStream_t stream) { \
  return launch_k_t16_selected_pair32_nwave<uint16_t, QTYPE, QMICRO>( \
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out, \
      compact_rows, in_features, out_features, num_experts, wmma_total_rows, stream); \
} \
extern "C" int hipengine_##NAME##_selected_wmma_prefill_pair32_nwave_fp16_fp16_out( \
    const half_t* x, \
    const int64_t* expert_start_compact, \
    const int64_t* expert_start_wmma, \
    const int64_t* tile_expert, \
    const uint8_t* tiles, \
    half_t* out, \
    int64_t compact_rows, \
    int64_t in_features, \
    int64_t out_features, \
    int64_t num_experts, \
    int64_t wmma_total_rows, \
    hipStream_t stream) { \
  return launch_k_t16_selected_pair32_nwave<half_t, QTYPE, QMICRO>( \
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out, \
      compact_rows, in_features, out_features, num_experts, wmma_total_rows, stream); \
}

HIPENGINE_GGUF_K_T16_SELECTED_PAIR32_EXPORT(gguf_q4_k_t16, 4, false)
HIPENGINE_GGUF_K_T16_SELECTED_PAIR32_EXPORT(gguf_q5_k_t16, 5, false)
HIPENGINE_GGUF_K_T16_SELECTED_PAIR32_EXPORT(gguf_q5_k_qmicro_t16, 5, true)
HIPENGINE_GGUF_K_T16_SELECTED_PAIR32_EXPORT(gguf_q6_k_t16, 6, false)

#define HIPENGINE_GGUF_K_T16_SELECTED_TILE64_EXPORT(NAME, QTYPE, QMICRO) \
extern "C" int hipengine_##NAME##_selected_wmma_prefill_tile64_bf16_bf16_out( \
    const uint16_t* x, \
    const int64_t* expert_start_compact, \
    const int64_t* expert_start_wmma, \
    const int64_t* tile_expert, \
    const uint8_t* tiles, \
    uint16_t* out, \
    int64_t compact_rows, \
    int64_t in_features, \
    int64_t out_features, \
    int64_t num_experts, \
    int64_t wmma_total_rows, \
    hipStream_t stream) { \
  return launch_k_t16_selected_tile64<uint16_t, QTYPE, QMICRO>( \
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out, \
      compact_rows, in_features, out_features, num_experts, wmma_total_rows, stream); \
} \
extern "C" int hipengine_##NAME##_selected_wmma_prefill_tile64_fp16_fp16_out( \
    const half_t* x, \
    const int64_t* expert_start_compact, \
    const int64_t* expert_start_wmma, \
    const int64_t* tile_expert, \
    const uint8_t* tiles, \
    half_t* out, \
    int64_t compact_rows, \
    int64_t in_features, \
    int64_t out_features, \
    int64_t num_experts, \
    int64_t wmma_total_rows, \
    hipStream_t stream) { \
  return launch_k_t16_selected_tile64<half_t, QTYPE, QMICRO>( \
      x, expert_start_compact, expert_start_wmma, tile_expert, tiles, out, \
      compact_rows, in_features, out_features, num_experts, wmma_total_rows, stream); \
}

HIPENGINE_GGUF_K_T16_SELECTED_TILE64_EXPORT(gguf_q4_k_t16, 4, false)
HIPENGINE_GGUF_K_T16_SELECTED_TILE64_EXPORT(gguf_q5_k_t16, 5, false)
HIPENGINE_GGUF_K_T16_SELECTED_TILE64_EXPORT(gguf_q5_k_qmicro_t16, 5, true)
HIPENGINE_GGUF_K_T16_SELECTED_TILE64_EXPORT(gguf_q6_k_t16, 6, false)

#define HIPENGINE_GGUF_K_T16_EXPERT_MAJOR_COMP_EXPORT(NAME, QTYPE) \
extern "C" int hipengine_##NAME##_selected_expert_major_wmma_comp_bf16_bf16_out( \
    const uint16_t* x, \
    const int64_t* expert_start_compact, \
    const int64_t* active_experts, \
    const int64_t* active_count, \
    const uint8_t* tiles, \
    uint16_t* out, \
    int64_t compact_rows, \
    int64_t in_features, \
    int64_t out_features, \
    int64_t num_experts, \
    hipStream_t stream) { \
  return launch_k_t16_selected_expert_major_comp<uint16_t, QTYPE>( \
      x, expert_start_compact, active_experts, active_count, tiles, out, \
      compact_rows, in_features, out_features, num_experts, stream); \
}

HIPENGINE_GGUF_K_T16_EXPERT_MAJOR_COMP_EXPORT(gguf_q4_k_t16, 4)
HIPENGINE_GGUF_K_T16_EXPERT_MAJOR_COMP_EXPORT(gguf_q6_k_t16, 6)
