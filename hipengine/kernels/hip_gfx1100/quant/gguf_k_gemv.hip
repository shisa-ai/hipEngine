// GGUF Q8_0/Q5_K/Q6_K raw-byte GEMV and exact Q8 prefill kernels.
// These preserve GGML quant math and are separate from PARO/AWQ kernels.

#include <hip/hip_runtime.h>

#include <stdint.h>
#include <type_traits>

namespace {

using half_t = _Float16;
constexpr int QK_K = 256;
constexpr int Q8_0_BLOCK = 32;
constexpr int Q8_0_BLOCK_BYTES = 34;
constexpr int Q8_1_BLOCK = 32;
constexpr int Q5_K_BLOCK_BYTES = 176;
constexpr int Q6_K_BLOCK_BYTES = 210;

struct gguf_q8_1_block {
  half_t d;
  half_t s;
  int8_t qs[Q8_1_BLOCK];
};

static_assert(sizeof(gguf_q8_1_block) == 36, "GGUF q8_1 block layout must match GGML");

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
__device__ inline float scalar_to_float(scalar_t value) {
  return static_cast<float>(value);
}

template <>
__device__ inline float scalar_to_float<uint16_t>(uint16_t value) {
  return bf16_bits_to_float(value);
}

template <typename out_t>
__device__ inline void store_output(out_t* out, int64_t idx, float value) {
  out[idx] = static_cast<out_t>(value);
}

template <>
__device__ inline void store_output<uint16_t>(uint16_t* out, int64_t idx, float value) {
  out[idx] = float_to_bf16_bits(value);
}

__device__ inline float round_to_bf16_float(float value) {
  return bf16_bits_to_float(float_to_bf16_bits(value));
}

__device__ inline uint8_t q4_k_scale(const uint8_t* scales, int subblock) {
  if (subblock < 4) {
    return scales[subblock] & 0x3Fu;
  }
  const int idx = subblock - 4;
  return (scales[8 + idx] & 0x0Fu) | ((scales[idx] >> 2) & 0x30u);
}

__device__ inline uint8_t q4_k_min(const uint8_t* scales, int subblock) {
  if (subblock < 4) {
    return scales[4 + subblock] & 0x3Fu;
  }
  const int idx = subblock - 4;
  return (scales[8 + idx] >> 4) | ((scales[4 + idx] >> 2) & 0x30u);
}

__device__ inline float q8_0_weight(const uint8_t* row, int k) {
  const int block_idx = k / Q8_0_BLOCK;
  const int lane = k & (Q8_0_BLOCK - 1);
  const uint8_t* block = row + static_cast<int64_t>(block_idx) * Q8_0_BLOCK_BYTES;
  const float d = fp16_bytes_to_float(block);
  const int8_t q = reinterpret_cast<const int8_t*>(block + 2)[lane];
  return d * static_cast<float>(q);
}

__device__ inline float q8_0_weight_wave_scale(const uint8_t* row, int k) {
  const int block_idx = __builtin_amdgcn_readfirstlane(k / Q8_0_BLOCK);
  const uint8_t* block = row + static_cast<int64_t>(block_idx) * Q8_0_BLOCK_BYTES;
  const float d = fp16_bytes_to_float(block);
  const int8_t q = reinterpret_cast<const int8_t*>(block + 2)[k & 31];
  return d * static_cast<float>(q);
}

__device__ inline uint8_t q5_k_quant(const uint8_t* block, int subblock, int lane) {
  const uint8_t* qh = block + 16;
  const uint8_t* qs = block + 48;
  const uint8_t packed = qs[(subblock >> 1) * 32 + lane];
  const uint8_t ql = (subblock & 1) ? (packed >> 4) : (packed & 0x0Fu);
  const uint8_t high = (qh[lane] >> subblock) & 0x01u;
  return ql | (high << 4);
}

__device__ inline float q5_k_weight(const uint8_t* row, int k) {
  const int block_idx = k / QK_K;
  const int within = k - block_idx * QK_K;
  const int subblock = within >> 5;
  const int lane = within & 31;
  const uint8_t* block = row + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
  const float d = fp16_bytes_to_float(block);
  const float dmin = fp16_bytes_to_float(block + 2);
  const uint8_t* scales = block + 4;
  const uint8_t q = q5_k_quant(block, subblock, lane);
  const float scale = static_cast<float>(q4_k_scale(scales, subblock));
  const float minv = static_cast<float>(q4_k_min(scales, subblock));
  return d * scale * static_cast<float>(q) - dmin * minv;
}

__device__ inline float q6_k_weight(const uint8_t* row, int k) {
  const int block_idx = k / QK_K;
  const int within = k - block_idx * QK_K;
  const int group32 = within >> 5;
  const int lane = within & 31;
  const uint8_t* block = row + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
  const uint8_t* ql = block;
  const uint8_t* qh = block + 128;
  const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
  const float d = fp16_bytes_to_float(block + 208);

  const int base64 = (group32 >= 4) ? 64 : 0;
  const bool low_nibble = (group32 & 2) == 0;
  const int ql_group = group32 & 1;
  const uint8_t ql_byte = ql[base64 + ql_group * 32 + lane];
  const uint8_t low = low_nibble ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
  const int qh_base = (group32 >= 4) ? 32 : 0;
  const uint8_t high = (qh[qh_base + lane] >> (2 * (group32 & 3))) & 0x03u;
  const int q = static_cast<int>(low | (high << 4)) - 32;
  const int scale = static_cast<int>(scales[within >> 4]);
  return d * static_cast<float>(scale * q);
}

__device__ __forceinline__ int q6_k_quant_from_block(
    const uint8_t* __restrict__ block,
    int within) {
  const int group32 = within >> 5;
  const int lane = within & 31;
  const uint8_t* __restrict__ qh = block + 128;
  const int base64 = group32 >= 4 ? 64 : 0;
  const bool low_nibble = (group32 & 2) == 0;
  const int ql_index = base64 + (group32 & 1) * 32 + lane;
  const uint8_t ql_byte = block[ql_index];
  const uint8_t low = low_nibble ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
  const int qh_index = (group32 >= 4 ? 32 : 0) + lane;
  const int qh_shift = 2 * (group32 & 3);
  const uint8_t high = (qh[qh_index] >> qh_shift) & 0x03u;
  return static_cast<int>(low | (high << 4)) - 32;
}

__device__ inline int gguf_k_dp4a_u8_s8(uint32_t a, uint32_t b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
#else
  const int8_t b0 = static_cast<int8_t>(b & 0xFFu);
  const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFFu);
  const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFFu);
  const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFFu);
  return c + static_cast<int>(a & 0xFFu) * static_cast<int>(b0) +
         static_cast<int>((a >> 8) & 0xFFu) * static_cast<int>(b1) +
         static_cast<int>((a >> 16) & 0xFFu) * static_cast<int>(b2) +
         static_cast<int>((a >> 24) & 0xFFu) * static_cast<int>(b3);
#endif
}

__device__ inline uint32_t q5_k_pack4_unsigned(const uint8_t* block, int subblock, int lane4) {
  const uint8_t* qh = block + 16;
  const uint8_t* qs = block + 48;
  uint32_t low = *reinterpret_cast<const uint32_t*>(qs + (subblock >> 1) * 32 + lane4);
  low = (subblock & 1) ? ((low >> 4) & 0x0F0F0F0Fu) : (low & 0x0F0F0F0Fu);
  const uint32_t high_bits = *reinterpret_cast<const uint32_t*>(qh + lane4);
  const uint32_t high = ((high_bits >> subblock) & 0x01010101u) << 4;
  return low | high;
}

__device__ inline uint32_t q6_k_pack4_unsigned(const uint8_t* block, int group32, int lane4) {
  const uint8_t* ql = block;
  const uint8_t* qh = block + 128;
  const int base64 = (group32 >= 4) ? 64 : 0;
  const bool low_nibble = (group32 & 2) == 0;
  const int ql_group = group32 & 1;
  uint32_t low = *reinterpret_cast<const uint32_t*>(ql + base64 + ql_group * 32 + lane4);
  low = low_nibble ? (low & 0x0F0F0F0Fu) : ((low >> 4) & 0x0F0F0F0Fu);
  const int qh_base = (group32 >= 4) ? 32 : 0;
  const uint32_t high_bits = *reinterpret_cast<const uint32_t*>(qh + qh_base + lane4);
  const uint32_t high = ((high_bits >> (2 * (group32 & 3))) & 0x03030303u) << 4;
  return low | high;
}

__device__ inline float q5_k_q8_1_dp4a_term(
    const uint8_t* block,
    int subblock,
    int lane4,
    uint32_t x_pack,
    int q8_sum,
    float xd) {
  const float d = fp16_bytes_to_float(block);
  const float dmin = fp16_bytes_to_float(block + 2);
  const uint8_t* scales = block + 4;
  const int dot = gguf_k_dp4a_u8_s8(q5_k_pack4_unsigned(block, subblock, lane4), x_pack, 0);
  return xd * (d * static_cast<float>(q4_k_scale(scales, subblock)) * static_cast<float>(dot) -
               dmin * static_cast<float>(q4_k_min(scales, subblock)) * static_cast<float>(q8_sum));
}

__device__ inline float q6_k_q8_1_dp4a_term(
    const uint8_t* block,
    int group32,
    int lane4,
    int scale_index,
    uint32_t x_pack,
    int q8_sum,
    float xd) {
  const int dot_u = gguf_k_dp4a_u8_s8(q6_k_pack4_unsigned(block, group32, lane4), x_pack, 0);
  const int dot = dot_u - 32 * q8_sum;
  const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
  const float d = fp16_bytes_to_float(block + 208);
  return xd * d * static_cast<float>(scales[scale_index]) * static_cast<float>(dot);
}

__device__ inline float reduce_block_sum(float acc) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down(acc, offset);
  }
  __shared__ float wave_sums[8];
  if (lane == 0) {
    wave_sums[wave] = acc;
  }
  __syncthreads();
  float total = 0.0f;
  if (tid == 0) {
    const int waves = (blockDim.x + 31) >> 5;
    for (int i = 0; i < waves; ++i) {
      total += wave_sums[i];
    }
  }
  return total;
}

#define GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, r0, r1, r2, r3, r4, r5, r6, r7) \
  for (int offset = 16; offset > 0; offset >>= 1) { \
    acc0 += __shfl_down(acc0, offset); \
    acc1 += __shfl_down(acc1, offset); \
    acc2 += __shfl_down(acc2, offset); \
    acc3 += __shfl_down(acc3, offset); \
    acc4 += __shfl_down(acc4, offset); \
    acc5 += __shfl_down(acc5, offset); \
    acc6 += __shfl_down(acc6, offset); \
    acc7 += __shfl_down(acc7, offset); \
  } \
  __shared__ float xchg[8 * 8]; \
  const int sub_id = tid >> 5; \
  const int sub_lane = tid & 31; \
  if (sub_lane == 0) { \
    xchg[sub_id * 8 + 0] = acc0; \
    xchg[sub_id * 8 + 1] = acc1; \
    xchg[sub_id * 8 + 2] = acc2; \
    xchg[sub_id * 8 + 3] = acc3; \
    xchg[sub_id * 8 + 4] = acc4; \
    xchg[sub_id * 8 + 5] = acc5; \
    xchg[sub_id * 8 + 6] = acc6; \
    xchg[sub_id * 8 + 7] = acc7; \
  } \
  __syncthreads(); \
  float r0 = 0.0f; \
  float r1 = 0.0f; \
  float r2 = 0.0f; \
  float r3 = 0.0f; \
  float r4 = 0.0f; \
  float r5 = 0.0f; \
  float r6 = 0.0f; \
  float r7 = 0.0f; \
  if (tid == 0) { \
    const int sub_groups = blockDim.x >> 5; \
    for (int g = 0; g < sub_groups; ++g) { \
      r0 += xchg[g * 8 + 0]; \
      r1 += xchg[g * 8 + 1]; \
      r2 += xchg[g * 8 + 2]; \
      r3 += xchg[g * 8 + 3]; \
      r4 += xchg[g * 8 + 4]; \
      r5 += xchg[g * 8 + 5]; \
      r6 += xchg[g * 8 + 6]; \
      r7 += xchg[g * 8 + 7]; \
    } \
  }

__device__ inline int gguf_k_row_bytes(int qtype, int in_features) {
  if (qtype == 8) {
    return (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  }
  if (qtype == 5) {
    return (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  }
  return (in_features / QK_K) * Q6_K_BLOCK_BYTES;
}

template <typename scalar_t, typename out_t, int COL_TILE, int ROW_TILE>
__launch_bounds__(128, (COL_TILE * ROW_TILE <= 32 ? 2 : 1))
__global__ void gguf_q8_0_exact_prefill_tiled_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  static_assert(
      COL_TILE * ROW_TILE == 16 || COL_TILE * ROW_TILE == 32 ||
          COL_TILE * ROW_TILE == 64,
      "exact Q8 prefill supports the bounded 16/32/64-accumulator candidates");
  const int out_col_base = static_cast<int>(blockIdx.x) * COL_TILE;
  const int row_base = static_cast<int>(blockIdx.y) * ROW_TILE;
  const int tid = threadIdx.x;
  if (out_col_base >= out_features || row_base >= rows) return;

  const int row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  const uint8_t* weight_rows[COL_TILE];
#pragma unroll
  for (int col = 0; col < COL_TILE; ++col) {
    weight_rows[col] = qweight + static_cast<int64_t>(out_col_base + col) * row_bytes;
  }

  const scalar_t* x_rows[ROW_TILE];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
    const int safe_row = min(row_base + row, rows - 1);
    x_rows[row] = x + static_cast<int64_t>(safe_row) * in_features;
  }

  float acc[ROW_TILE][COL_TILE];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      acc[row][col] = 0.0f;
    }
  }

  for (int k = tid; k < in_features; k += blockDim.x) {
    float weights[COL_TILE];
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      weights[col] = q8_0_weight(weight_rows[col], k);
    }
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      const float xv = scalar_to_float<scalar_t>(x_rows[row][k]);
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        acc[row][col] += xv * weights[col];
      }
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        acc[row][col] += __shfl_down(acc[row][col], offset);
      }
    }
  }

  __shared__ float wave_sums[4][ROW_TILE][COL_TILE];
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        wave_sums[wave][row][col] = acc[row][col];
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      if (row_base + row >= rows) continue;
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        float total = 0.0f;
#pragma unroll
        for (int group = 0; group < 4; ++group) {
          total += wave_sums[group][row][col];
        }
        store_output<out_t>(
            out,
            static_cast<int64_t>(row_base + row) * out_features + out_col_base + col,
            total);
      }
    }
  }
}

template <typename scalar_t, typename out_t, int qtype, bool selected = false>
__launch_bounds__(256, 2)
__global__ void gguf_k_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features,
    const int32_t* __restrict__ ids,
    const float* __restrict__ scales,
    int experts) {
  const int out_col = blockIdx.x;
  const int row = blockIdx.y;
  if (out_col >= out_features || row >= rows) return;

  int row_bytes = 0;
  if constexpr (qtype == 8) {
    row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    row_bytes = (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  } else {
    row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  }
  const int64_t output_index = static_cast<int64_t>(row) * out_features + out_col;
  int64_t weight_index = out_col;
  if constexpr (selected) {
    const int expert = ids[row];
    if (expert < 0 || expert >= experts) {
      if (threadIdx.x == 0) store_output<out_t>(out, output_index, 0.0f);
      return;
    }
    weight_index += static_cast<int64_t>(expert) * out_features;
  }
  const uint8_t* __restrict__ weight_row = qweight + weight_index * row_bytes;
  const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;

  float acc = 0.0f;
#if defined(__gfx1151__)
  if constexpr (selected && (qtype == 5 || qtype == 8)) {
    if (blockDim.x == 128) {
      if constexpr (qtype == 5) {
        // One wave decodes the whole Q5_K block. Keep four independent
        // partials to reproduce the 128-thread reduction in wave order.
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        float partial[4] = {};
        #pragma unroll 3
        for (int b = 0; b < in_features / QK_K; ++b) {
          const auto* block = weight_row + static_cast<int64_t>(b) * Q5_K_BLOCK_BYTES;
          const float d = fp16_bytes_to_float(block);
          const float dm = fp16_bytes_to_float(block + 2);
          #pragma unroll
          for (int group = 0; group < 8; ++group) {
            const float w = d * q4_k_scale(block + 4, group) * q5_k_quant(block, group, lane)
                          - dm * q4_k_min(block + 4, group);
            partial[group & 3] += scalar_to_float<scalar_t>(x_row[b * QK_K + lane + 32 * group]) * w;
          }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          for (int shift = 16; shift; shift >>= 1) partial[i] += __shfl_down(partial[i], shift);
          acc += partial[i];
        }
        if (lane == 0) store_output<out_t>(out, output_index, scales ? acc * scales[row] : acc);
        return;
      } else {
        #pragma unroll 4
        for (int k = threadIdx.x; k < in_features; k += 128) {
          acc += scalar_to_float<scalar_t>(x_row[k]) * q8_0_weight(weight_row, k);
        }
      }
      const float sum = reduce_block_sum(acc);
      if (threadIdx.x == 0) store_output<out_t>(out, output_index, scales ? sum * scales[row] : sum);
      return;
    }
  }
#endif
  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
    float wv;
    if constexpr (qtype == 8) {
      wv = q8_0_weight(weight_row, k);
    } else if constexpr (qtype == 5) {
      wv = q5_k_weight(weight_row, k);
    } else {
      wv = q6_k_weight(weight_row, k);
    }
    acc += xv * wv;
  }
  const float total = reduce_block_sum(acc);
  if (threadIdx.x == 0) {
    if constexpr (selected) {
      store_output<out_t>(out, output_index, scales ? total * scales[row] : total);
    } else {
      store_output<out_t>(out, output_index, total);
    }
  }
}

// Each route shares the decoded weight but keeps the selected parent's K
// order and the same wave sums, added in ascending wave order.
template <int qtype, int output_tile = 1, bool shared_input = false>
__launch_bounds__(128, 2)
__global__ void gguf_k_selected_tile4_f32_kernel(
    const float* x, const uint8_t* weights, float* out, const int32_t* tiles,
    const float* scales, int rows, int experts, int inputs, int outputs, int routes_per_input) {
  constexpr int tile_width = 4;
  constexpr int waves = 4;
  const int out_col = blockIdx.x * output_tile;
  const int tid = threadIdx.x;
  const int32_t* tile = tiles + blockIdx.y * (tile_width + 1);
  const int expert = tile[0], first = tile[1];
  if (expert < 0 || expert >= experts || first < 0 || first >= rows) return;
  const int64_t row_bytes = qtype == 8 ? int64_t(inputs / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES
                                       : int64_t(inputs / QK_K) * Q5_K_BLOCK_BYTES;
  const uint8_t* w = weights + (int64_t(expert) * outputs + out_col) * row_bytes;
  const float* xrows[tile_width];
  int routes[tile_width];
  float acc[output_tile][tile_width] = {};
  #pragma unroll
  for (int r = 0; r < tile_width; ++r) {
    routes[r] = tile[r + 1];
    const int row = routes[r] >= 0 && routes[r] < rows ? routes[r] : first;
    xrows[r] = x + int64_t(shared_input ? row / routes_per_input : row) * inputs;
  }
  for (int k = tid; k < inputs; k += blockDim.x) {
    float wv[output_tile];
    #pragma unroll
    for (int c = 0; c < output_tile; ++c) {
      const uint8_t* wc = w + c * row_bytes;
      wv[c] = qtype == 8 ? q8_0_weight(wc, k) : q5_k_weight(wc, k);
    }
    #pragma unroll
    for (int r = 0; r < tile_width; ++r) {
      const float xv = xrows[r][k];
      #pragma unroll
      for (int c = 0; c < output_tile; ++c) acc[c][r] += xv * wv[c];
    }
  }
  __shared__ float wave_sums[output_tile][tile_width][waves];
  #pragma unroll
  for (int c = 0; c < output_tile; ++c) {
    #pragma unroll
    for (int r = 0; r < tile_width; ++r) {
      for (int offset = 16; offset > 0; offset >>= 1) acc[c][r] += __shfl_down(acc[c][r], offset);
      if ((tid & 31) == 0) wave_sums[c][r][tid >> 5] = acc[c][r];
    }
  }
  __syncthreads();
  if (tid < tile_width && routes[tid] >= 0 && routes[tid] < rows) {
    const int row = routes[tid];
    #pragma unroll
    for (int c = 0; c < output_tile; ++c) {
      float total = 0.0f;
      #pragma unroll
      for (int wave = 0; wave < waves; ++wave) total += wave_sums[c][tid][wave];
      out[int64_t(row) * outputs + out_col + c] = scales ? total * scales[row] : total;
    }
  }
}

// Small-B weight-load-amortized variant of gguf_k_prefill_out_kernel.  One
// block per output column, ROW_TILE row accumulators, each weight element
// dequantized exactly once and reused across all rows.  See the Q4_K
// gguf_q4_k_prefill_out_rowtile_kernel for the rationale (per-row reload vs
// amortized HBM weight streaming at the verifier's small B).  Bit-identical to
// gguf_k_prefill_out_kernel per row (same k order, same wave/cross-wave sums).
template <typename scalar_t, typename out_t, int qtype, int ROW_TILE>
__launch_bounds__(256, 2)
__global__ void gguf_k_prefill_out_rowtile_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  if (out_col >= out_features) return;

  int row_bytes = 0;
  if constexpr (qtype == 8) {
    row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    row_bytes = (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  } else {
    row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  }
  const uint8_t* __restrict__ weight_row =
      qweight + static_cast<int64_t>(out_col) * row_bytes;

  float acc[ROW_TILE];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
    acc[r] = 0.0f;
  }

  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    float wv;
    if constexpr (qtype == 8) {
      wv = q8_0_weight(weight_row, k);
    } else if constexpr (qtype == 5) {
      wv = q5_k_weight(weight_row, k);
    } else {
      wv = q6_k_weight(weight_row, k);
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(r) * in_features;
      acc[r] = fmaf(scalar_to_float<scalar_t>(x_row[k]), wv, acc[r]);
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc[r] += __shfl_down(acc[r], offset);
    }
  }
  __shared__ float red[8][ROW_TILE];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      red[wave][r] = acc[r];
    }
  }
  __syncthreads();
  if (threadIdx.x < ROW_TILE) {
    const int r = threadIdx.x;
    const int waves = (blockDim.x + 31) >> 5;
    float total = 0.0f;
    for (int w = 0; w < waves; ++w) {
      total += red[w][r];
    }
    store_output<out_t>(out, static_cast<int64_t>(r) * out_features + out_col, total);
  }
}

// Large-prefill sibling of the exact small-B rowtile above. Grid Y owns fixed
// ROW_BATCH slabs, so every encoded weight value is reconstructed once and
// reused across four/eight/sixteen/thirty-two prompt rows. Each valid row
// keeps the scalar kernel's thread-local K order and wave/cross-wave reduction
// tree exactly.
template <typename scalar_t, typename out_t, int qtype, int ROW_BATCH>
__launch_bounds__(256, 2)
__global__ void gguf_k_prefill_out_rowbatch_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  const int row_base = blockIdx.y * ROW_BATCH;
  if (out_col >= out_features || row_base >= rows) return;

  int row_bytes = 0;
  if constexpr (qtype == 8) {
    row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    row_bytes = (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  } else {
    row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  }
  const uint8_t* __restrict__ weight_row =
      qweight + static_cast<int64_t>(out_col) * row_bytes;

  float acc[ROW_BATCH];
#pragma unroll
  for (int r = 0; r < ROW_BATCH; ++r) {
    acc[r] = 0.0f;
  }

  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    float wv;
    if constexpr (qtype == 8) {
      wv = q8_0_weight(weight_row, k);
    } else if constexpr (qtype == 5) {
      wv = q5_k_weight(weight_row, k);
    } else {
      wv = q6_k_weight(weight_row, k);
    }
#pragma unroll
    for (int r = 0; r < ROW_BATCH; ++r) {
      const int row = row_base + r;
      if (row < rows) {
        const scalar_t* __restrict__ x_row =
            x + static_cast<int64_t>(row) * in_features;
        acc[r] = fmaf(scalar_to_float<scalar_t>(x_row[k]), wv, acc[r]);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_BATCH; ++r) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc[r] += __shfl_down(acc[r], offset);
    }
  }
  __shared__ float red[8][ROW_BATCH];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < ROW_BATCH; ++r) {
      red[wave][r] = acc[r];
    }
  }
  __syncthreads();
  if (threadIdx.x < ROW_BATCH) {
    const int r = threadIdx.x;
    const int row = row_base + r;
    if (row < rows) {
      const int waves = (blockDim.x + 31) >> 5;
      float total = 0.0f;
      for (int w = 0; w < waves; ++w) {
        total += red[w][r];
      }
      store_output<out_t>(
          out, static_cast<int64_t>(row) * out_features + out_col, total);
    }
  }
}

// WPF-1T exact output-column screen. Keep the RB32 accumulator product fixed
// at 32 while sharing each converted activation across adjacent output columns.
// Every output retains local128 K ownership, ordered FMAs, wave32 shuffles, and
// serial wave-0..3 accumulation from the retained rowbatch kernel.
template <
    typename scalar_t,
    typename out_t,
    int qtype,
    int COL_TILE,
    int ROW_BATCH, bool WAVE_SCALE = false>
__launch_bounds__(128, 2)
__global__ void gguf_k_prefill_out_coltile_rowbatch_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  static_assert(
      COL_TILE * ROW_BATCH == 32 || COL_TILE * ROW_BATCH == 64,
      "exact coltile screens require 32 or 64 accumulators");
  const int out_col_base = static_cast<int>(blockIdx.x) * COL_TILE;
  const int row_base = static_cast<int>(blockIdx.y) * ROW_BATCH;
  const int tid = threadIdx.x;
  if (out_col_base >= out_features || row_base >= rows) return;

  int row_bytes = 0;
  if constexpr (qtype == 8) {
    row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    row_bytes = (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  } else {
    row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  }
  const uint8_t* weight_rows[COL_TILE];
#pragma unroll
  for (int col = 0; col < COL_TILE; ++col) {
    weight_rows[col] =
        qweight + static_cast<int64_t>(out_col_base + col) * row_bytes;
  }

  float acc[ROW_BATCH][COL_TILE] = {};
  for (int k = tid; k < in_features; k += blockDim.x) {
    float weights[COL_TILE];
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      if constexpr (qtype == 8) {
        weights[col] = WAVE_SCALE ? q8_0_weight_wave_scale(weight_rows[col], k)
                                  : q8_0_weight(weight_rows[col], k);
      } else if constexpr (qtype == 5) {
        weights[col] = q5_k_weight(weight_rows[col], k);
      } else {
        weights[col] = q6_k_weight(weight_rows[col], k);
      }
    }
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
      const int row = row_base + row_idx;
      if (row < rows) {
        const scalar_t* __restrict__ x_row =
            x + static_cast<int64_t>(row) * in_features;
        const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
        for (int col = 0; col < COL_TILE; ++col) {
          acc[row_idx][col] = fmaf(xv, weights[col], acc[row_idx][col]);
        }
      }
    }
  }

#pragma unroll
  for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        acc[row_idx][col] += __shfl_down(acc[row_idx][col], offset);
      }
    }
  }
  __shared__ float wave_sums[4][ROW_BATCH][COL_TILE];
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        wave_sums[wave][row_idx][col] = acc[row_idx][col];
      }
    }
  }
  __syncthreads();

  if (tid < ROW_BATCH * COL_TILE) {
    const int row_idx = tid / COL_TILE;
    const int col = tid - row_idx * COL_TILE;
    const int row = row_base + row_idx;
    if (row < rows) {
      float total = 0.0f;
#pragma unroll
      for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
        total += wave_sums[wave_idx][row_idx][col];
      }
      store_output<out_t>(
          out,
          static_cast<int64_t>(row) * out_features + out_col_base + col,
          total);
    }
  }
}

// One K iteration's operands for the pipelined coltile chain: the dequantized
// weights for every column tile and the activation value for every row in the
// batch. Split out so the pipelined kernel can issue it for iteration k+1 while
// iteration k is still being accumulated. The arithmetic is identical to the
// inline form in gguf_k_prefill_out_coltile_rowbatch_kernel; only the point at
// which the loads are issued differs.
template <typename scalar_t, int qtype, int COL_TILE, int ROW_BATCH,
          bool WAVE_SCALE, typename index_t = int64_t,
          bool FULL_ROWS = false>
__device__ __forceinline__ void gguf_k_coltile_load_stage(
    float (&w)[COL_TILE],
    float (&xv)[ROW_BATCH],
    const uint8_t* const (&weight_rows)[COL_TILE],
    const scalar_t* __restrict__ x,
    const bool (&row_ok)[ROW_BATCH],
    int row_base,
    int in_features,
    int k) {
#pragma unroll
  for (int col = 0; col < COL_TILE; ++col) {
    if constexpr (qtype == 8) {
      w[col] = WAVE_SCALE ? q8_0_weight_wave_scale(weight_rows[col], k)
                          : q8_0_weight(weight_rows[col], k);
    } else if constexpr (qtype == 5) {
      w[col] = q5_k_weight(weight_rows[col], k);
    } else {
      w[col] = q6_k_weight(weight_rows[col], k);
    }
  }
#pragma unroll
  for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
    if constexpr (FULL_ROWS) {
      // Complete four-row group: every row is valid, so the activation index is
      // computed directly in ``index_t`` (int32 for the checked sibling) with no
      // per-row validity select.
      xv[row_idx] = scalar_to_float<scalar_t>(
          x[static_cast<index_t>(row_base + row_idx) * in_features + k]);
    } else {
      xv[row_idx] = row_ok[row_idx]
          ? scalar_to_float<scalar_t>(
                x[static_cast<index_t>(row_base + row_idx) * in_features + k])
          : 0.0f;
    }
  }
}

// Two-stage software pipeline over K for the exact coltile chain. The only
// difference from gguf_k_prefill_out_coltile_rowbatch_kernel is that the next
// iteration's weight and activation loads are issued before the current
// iteration's FMAs retire, so the global-load latency overlaps arithmetic
// instead of stalling the wave. Per-output arithmetic is untouched: each
// accumulator still receives its FMAs in ascending k order, the wave shuffle
// tree and the ordered four-wave publication are the same.
// Declared here because the DPP wave reduction below is defined after the kernels
// that want to use it.
template <int ROW_BATCH, int COL_TILE>
__device__ inline void h7c_reduce_wave_accumulators_dpp(
    float (&acc)[ROW_BATCH][COL_TILE]);

template <
    typename scalar_t,
    typename out_t,
    int qtype,
    int COL_TILE,
    int ROW_BATCH, bool WAVE_SCALE = false,
    bool DPP_REDUCTION = false, typename index_t = int64_t,
    bool FULL_ROWS = false, int K = 0, int N = 0, int PAIR_UNROLL = 1,
    bool GROUP4 = false>
__launch_bounds__(128, 2)
__global__ void gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int runtime_k,
    int runtime_n) {
  const int in_features = K ? K : runtime_k;
  const int out_features = N ? N : runtime_n;
  static_assert(
      COL_TILE * ROW_BATCH == 32 || COL_TILE * ROW_BATCH == 64,
      "exact coltile screens require 32 or 64 accumulators");
  unsigned col_tile = blockIdx.x;
  unsigned row_tile = blockIdx.y;
  if constexpr (GROUP4) {
    // Four adjacent row tiles share one column tile's weights. The last
    // band uses its actual height so every output tile is visited once.
    static_assert(FULL_ROWS && COL_TILE == 8 && ROW_BATCH == 8);
    constexpr unsigned col_tiles = 8192 / COL_TILE;
    constexpr unsigned band_tiles = 4 * col_tiles;
    const unsigned id = blockIdx.x + blockIdx.y * col_tiles;
    const unsigned first = (id / band_tiles) * 4;
    const unsigned within = id % band_tiles;
    const unsigned remaining = rows / ROW_BATCH - first;
    if (remaining >= 4) {
      col_tile = within / 4;
      row_tile = first + within % 4;
    } else {
      col_tile = within / remaining;
      row_tile = first + within % remaining;
    }
  }
  const int out_col_base = static_cast<int>(col_tile) * COL_TILE;
  const int row_base = static_cast<int>(row_tile) * ROW_BATCH;
  const int tid = threadIdx.x;
  // ``FULL_ROWS`` admits only complete row groups inside complete bounds,
  // so the column tile and the row batch are both whole and the generic
  // out-of-range early return is provably dead.
  if constexpr (!FULL_ROWS) {
    if (out_col_base >= out_features || row_base >= rows) return;
  }

  int row_bytes = 0;
  if constexpr (qtype == 8) {
    row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    row_bytes = (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  } else {
    row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  }
  const uint8_t* weight_rows[COL_TILE];
#pragma unroll
  for (int col = 0; col < COL_TILE; ++col) {
    weight_rows[col] =
        qweight + static_cast<index_t>(out_col_base + col) * row_bytes;
  }

  // Row validity does not depend on k, so it is decided once. Invalid rows keep
  // a zero activation and their accumulators are never published.
  bool row_ok[ROW_BATCH];
#pragma unroll
  for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
    row_ok[row_idx] = (row_base + row_idx) < rows;
  }

  float acc[ROW_BATCH][COL_TILE] = {};
  float wa[COL_TILE];
  float xa[ROW_BATCH];
  float wb[COL_TILE];
  float xb[ROW_BATCH];

  if constexpr (K != 0) {
    // Complete 128-lane pairs allow unconditional loads without changing
    // the ascending per-lane order of the FMA operations.
    constexpr int stride = 128;
    static_assert(FULL_ROWS && K % (2 * stride) == 0);
    const auto load = [&](auto& w, auto& v, int k) {
      gguf_k_coltile_load_stage<scalar_t, qtype, COL_TILE, ROW_BATCH, WAVE_SCALE,
                                index_t, FULL_ROWS>(w, v, weight_rows, x, row_ok, row_base, K, k);
    };
    const auto accumulate = [&](const auto& w, const auto& v) {
#if defined(__gfx1151__)
      if constexpr (qtype == 8 && K == 512 && N == 2048 && ROW_BATCH == 8 && COL_TILE == 8) {
        // Column-first issue order preserves the K order for each output.
#pragma unroll
        for (int c = 0; c < COL_TILE; ++c) {
#pragma unroll
          for (int r = 0; r < ROW_BATCH; ++r) acc[r][c] = fmaf(v[r], w[c], acc[r][c]);
        }
      } else
#endif
      {
#pragma unroll
        for (int r = 0; r < ROW_BATCH; ++r) {
#pragma unroll
          for (int c = 0; c < COL_TILE; ++c) acc[r][c] = fmaf(v[r], w[c], acc[r][c]);
        }
      }
    };
    load(wa, xa, tid);
#pragma unroll PAIR_UNROLL
    for (int pair = 0; pair < K / (2 * stride) - 1; ++pair) {
      load(wb, xb, tid + (2 * pair + 1) * stride);
      accumulate(wa, xa);
      load(wa, xa, tid + (2 * pair + 2) * stride);
      accumulate(wb, xb);
    }
    load(wb, xb, tid + K - stride);
    accumulate(wa, xa);
    accumulate(wb, xb);
  } else {
    const int stride = static_cast<int>(blockDim.x);
    int k = tid;
    bool have_a = k < in_features;
    if (have_a) {
      gguf_k_coltile_load_stage<scalar_t, qtype, COL_TILE, ROW_BATCH, WAVE_SCALE,
                                index_t, FULL_ROWS>(
          wa, xa, weight_rows, x, row_ok, row_base, in_features, k);
    }
    while (have_a) {
      const int k_b = k + stride;
      const bool have_b = k_b < in_features;
      if (have_b) {
        gguf_k_coltile_load_stage<
            scalar_t, qtype, COL_TILE, ROW_BATCH, WAVE_SCALE, index_t, FULL_ROWS>(
            wb, xb, weight_rows, x, row_ok, row_base, in_features, k_b);
      }
#pragma unroll
      for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
        for (int col = 0; col < COL_TILE; ++col) {
          acc[row_idx][col] = fmaf(xa[row_idx], wa[col], acc[row_idx][col]);
        }
      }
      if (!have_b) break;

      const int k_a = k_b + stride;
      const bool have_a_next = k_a < in_features;
      if (have_a_next) {
        gguf_k_coltile_load_stage<
            scalar_t, qtype, COL_TILE, ROW_BATCH, WAVE_SCALE, index_t, FULL_ROWS>(
            wa, xa, weight_rows, x, row_ok, row_base, in_features, k_a);
      }
#pragma unroll
      for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
        for (int col = 0; col < COL_TILE; ++col) {
          acc[row_idx][col] = fmaf(xb[row_idx], wb[col], acc[row_idx][col]);
        }
      }
      k = k_a;
      have_a = have_a_next;
    }
  }

  // The reduction is the largest single opcode class in this kernel: the five
  // ``__shfl_down`` levels compile to ``ds_bpermute_b32``, which is an LDS access,
  // and the static stream carries 160 of them per thread against 32 accumulators
  // plus 113 ``s_waitcnt lgkmcnt`` instructions. ``DPP_REDUCTION`` swaps the tree for
  // the VALU-only DPP reduction the q6_k prefill kernels already use (one
  // ``v_permlanex16``, three ``v_mov_dpp`` row shifts, one ``v_add_f32_dpp``), which
  // removes every LDS round trip from the epilogue. It folds lanes 16-31 into 0-15
  // before the row shifts instead of reducing 16,8,4,2,1 across all 32 lanes, so the
  // per-output summation order changes and this variant is NOT bit-identical to its
  // parent; it is a production-profile candidate, not a strict one. See
  // benchmarks/results/2026-10-04-qwen4exp-q8-prefill-dpp-reduction/.
  if constexpr (DPP_REDUCTION) {
    h7c_reduce_wave_accumulators_dpp<ROW_BATCH, COL_TILE>(acc);
  } else {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        for (int offset = 16; offset > 0; offset >>= 1) {
          acc[row_idx][col] += __shfl_down(acc[row_idx][col], offset);
        }
      }
    }
  }
  __shared__ float wave_sums[4][ROW_BATCH][COL_TILE];
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        wave_sums[wave][row_idx][col] = acc[row_idx][col];
      }
    }
  }
  __syncthreads();

  if (tid < ROW_BATCH * COL_TILE) {
    const int row_idx = tid / COL_TILE;
    const int col = tid - row_idx * COL_TILE;
    const int row = row_base + row_idx;
    if (FULL_ROWS || row < rows) {
      float total = 0.0f;
#pragma unroll
      for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
        total += wave_sums[wave_idx][row_idx][col];
      }
      store_output<out_t>(
          out,
          static_cast<index_t>(row) * out_features + out_col_base + col,
          total);
    }
  }
}

// Six groups share the aligned code tile and decoded scales. Stage each
// directly from GGUF; the lane, FMA and reduction order are unchanged.
__global__ __launch_bounds__(768) void q8_0_prefill_block_stage6_aligned_codes_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ w,
    float* __restrict__ out, int n, int rows) {
  constexpr int K = 2048, Cols = 8, Rows = 8, Groups = 6;
  constexpr int Blocks = K / Q8_0_BLOCK;
  constexpr int RowBytes = Blocks * Q8_0_BLOCK_BYTES;
  alignas(16) __shared__ uint8_t codes[Cols * Blocks * Q8_0_BLOCK];
  __shared__ float scales[Cols][Blocks];
  __shared__ float sums[Groups][4][Rows][Cols];
  const int tid = threadIdx.x, worker = tid % 128, group = tid / 128;
  const int col0 = blockIdx.x * Cols, row0 = (blockIdx.y * Groups + group) * Rows;
  const auto* raw = w + col0 * RowBytes;
  static_assert(Cols * Blocks == 512 && Q8_0_BLOCK == 32);
  // Groups in the padded final tile still participate in the barriers.
  // Read a valid eight-row group and skip publication for those lanes.
#if defined(__gfx1151__)
  const int activation_row0 = __builtin_amdgcn_readfirstlane(row0 < rows ? row0 : rows - Rows);
#endif
  for (int i = tid; i < Cols * Blocks; i += 128 * Groups)
    scales[i / Blocks][i % Blocks] = fp16_bytes_to_float(raw + i * Q8_0_BLOCK_BYTES);
  using halfwords = uint16_t __attribute__((ext_vector_type(4)));
  for (int i = tid; i < Cols * Blocks * 4; i += 128 * Groups) {
    const auto* p = raw + (i / 4) * Q8_0_BLOCK_BYTES + 2 + (i % 4) * 8;
    halfwords v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), 8);
    __builtin_memcpy(__builtin_assume_aligned(codes + i * 8, 8), &v, 8);
  }
  __syncthreads();
  float acc[Rows][Cols] = {};
  const auto load_weights = [&](int ki, float (&weights)[Cols]) {
    const int block = __builtin_amdgcn_readfirstlane(ki / Q8_0_BLOCK);
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
      const auto* q = codes + (c * Blocks + block) * Q8_0_BLOCK;
      weights[c] = scales[c][block] * static_cast<float>(
          reinterpret_cast<const int8_t*>(q)[ki & (Q8_0_BLOCK - 1)]);
    }
  };
#if defined(__gfx1151__)
  const auto load_pair = [&](int ki, float (&a)[Rows], float (&b)[Rows]) {
    static_assert(Rows == 8 && K == 2048 && sizeof(float) == 4);
    // Read both K steps with one wait before exposing the destination
    // registers to the compiler. The second step is 128 floats ahead.
    asm volatile(
        "global_load_b32 %0, %16, %17\n\t"
        "global_load_b32 %1, %16, %18\n\t"
        "global_load_b32 %2, %16, %19\n\t"
        "global_load_b32 %3, %16, %20\n\t"
        "global_load_b32 %4, %16, %21\n\t"
        "global_load_b32 %5, %16, %22\n\t"
        "global_load_b32 %6, %16, %23\n\t"
        "global_load_b32 %7, %16, %24\n\t"
        "global_load_b32 %8, %16, %17 offset:512\n\t"
        "global_load_b32 %9, %16, %18 offset:512\n\t"
        "global_load_b32 %10, %16, %19 offset:512\n\t"
        "global_load_b32 %11, %16, %20 offset:512\n\t"
        "global_load_b32 %12, %16, %21 offset:512\n\t"
        "global_load_b32 %13, %16, %22 offset:512\n\t"
        "global_load_b32 %14, %16, %23 offset:512\n\t"
        "global_load_b32 %15, %16, %24 offset:512\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(a[0]), "=&v"(a[1]), "=&v"(a[2]), "=&v"(a[3]),
          "=&v"(a[4]), "=&v"(a[5]), "=&v"(a[6]), "=&v"(a[7]),
          "=&v"(b[0]), "=&v"(b[1]), "=&v"(b[2]), "=&v"(b[3]),
          "=&v"(b[4]), "=&v"(b[5]), "=&v"(b[6]), "=&v"(b[7])
        : "v"(ki * 4),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 0) * K)),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 1) * K)),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 2) * K)),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 3) * K)),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 4) * K)),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 5) * K)),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 6) * K)),
          "s"(reinterpret_cast<uint64_t>(x + (activation_row0 + 7) * K))
        : "memory");
  };
#else
  const auto load = [&](int ki, float (&weights)[Cols], float (&input)[Rows]) {
    load_weights(ki, weights);
#pragma unroll
    for (int r = 0; r < Rows; ++r) input[r] = x[((row0 < rows ? row0 : rows - Rows) + r) * K + ki];
  };
#endif
  const auto update = [&](const float (&weights)[Cols], const float (&input)[Rows]) {
#if defined(__gfx1151__)
    // Pair independent rows for instruction scheduling; each output keeps its K order.
#pragma unroll
    for (int r = 0; r < Rows; r += 2) {
#pragma unroll
      for (int c = 0; c < Cols; ++c) {
        acc[r][c] = fmaf(input[r], weights[c], acc[r][c]);
        acc[r + 1][c] = fmaf(input[r + 1], weights[c], acc[r + 1][c]);
      }
    }
#else
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int c = 0; c < Cols; ++c) acc[r][c] = fmaf(input[r], weights[c], acc[r][c]);
    }
#endif
  };
  float wa[Cols], wb[Cols], xa[Rows], xb[Rows];
#if defined(__gfx1151__)
#pragma unroll 1
  for (int ki = worker; ki < K; ki += 256) {
    load_pair(ki, xa, xb);
    load_weights(ki, wa);
    update(wa, xa);
    load_weights(ki + 128, wb);
    update(wb, xb);
  }
#else
  load(worker, wa, xa);
#pragma unroll 1
  for (int ki = worker; ki < K - 256; ki += 256) {
    load(ki + 128, wb, xb);
    update(wa, xa);
    load(ki + 256, wa, xa);
    update(wb, xb);
  }
  load(K - 128 + worker, wb, xb);
  update(wa, xa);
  update(wb, xb);
#endif
  h7c_reduce_wave_accumulators_dpp<Rows, Cols>(acc);
  if ((worker & 31) == 0) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int c = 0; c < Cols; ++c) sums[group][worker / 32][r][c] = acc[r][c];
    }
  }
  __syncthreads();
  if (row0 < rows && worker < Rows * Cols) {
    const int r = worker / Cols, c = worker % Cols;
    float total = 0.0f;
#pragma unroll
    for (int wave = 0; wave < 4; ++wave) total += sums[group][wave][r][c];
    out[(row0 + r) * n + col0 + c] = total;
  }
}

// Qwen4Exp GR up projection plus sigmoid-gated branch mean. Every output keeps
// the retained Q8 coltile8/rowbatch4 K ownership, FMA order, wave shuffle, and
// serial wave publication. The eight output slots are remapped to two hidden
// columns across four branches so the publication threads can emit the exact
// materialized sigmoid gate and branch-ordered mean.
// Dense iu8-WMMA Q8_0 projection with in-kernel three-plane residual
// activation staging (fp32 scales; T1 production-correctness candidate for
// the GR up owner). The raw signed Q8_0 codes are the integer B operand
// (weight path has no requantization at all; Q8_0 has no min-offset term).
constexpr int GR_IU8_ACT_PLANES = 3;
constexpr int GR_IU8_LDS_ROW_STRIDE = 256 + 16;  // bank-conflict padding
typedef int __attribute__((vector_size(8 * sizeof(int)))) gr_iu8_int32x8;
typedef int __attribute__((vector_size(4 * sizeof(int)))) gr_iu8_int32x4;

__global__ __launch_bounds__(128, 2)
void q8_0_iu8_wmma_prefill_f32_f32_kernel(
    const float* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    float* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  __shared__ int8_t lds_q8a[GR_IU8_ACT_PLANES * 16 * GR_IU8_LDS_ROW_STRIDE];
  __shared__ float lds_da[GR_IU8_ACT_PLANES * 16 * 8];
  __shared__ int lds_sumq8a[GR_IU8_ACT_PLANES * 16 * 8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t col_base = static_cast<int64_t>(blockIdx.x) * 128;
  const int row_tile = blockIdx.y;

  const int row_base = row_tile * 16;
  const int row_end = min(row_base + 16, rows);

  const int64_t global_col = col_base + warp * 32 + lane;
  const bool col_valid = global_col < out_features;
  const int64_t blocks_per_row = in_features / 32;
  const int64_t row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
  const uint8_t* block_base = col_valid
      ? (qweight + global_col * row_bytes)
      : nullptr;

  float sum[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    sum[r] = 0.0f;
  }

  // A-operand lane -> activation row (hardware permutation).
  int a_row = -1;
  if ((lane & 1) == 0 && lane < 16) {
    a_row = lane >> 1;
  } else if ((lane & 1) == 1 && lane >= 17) {
    a_row = (lane - 17) >> 1;
  }

  const int64_t chunks = (in_features + 255) / 256;
  for (int64_t chunk = 0; chunk < chunks; ++chunk) {
    // Cooperative activation staging: thread -> (actrow = tid/8, sub = tid%8),
    // one 32-element block per (actrow, sub).
    {
      const int actrow = tid >> 3;
      const int sub = tid & 7;
      const int64_t col0 = chunk * 256 + static_cast<int64_t>(sub) * 32;
      const int local_row = actrow;
      const bool row_valid = row_base + local_row < row_end;
      const bool sub_valid = col0 + 32 <= in_features;
      const int64_t row = row_valid ? (row_base + local_row) : 0;
      const float* row_ptr = sub_valid
          ? (x + row * in_features + col0)
          : nullptr;
      float vals[32];
      float amax = 0.0f;
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const float v = (row_valid && sub_valid) ? row_ptr[l] : 0.0f;
        vals[l] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      float work[32];
#pragma unroll
      for (int l = 0; l < 32; ++l) work[l] = vals[l];
#pragma unroll
      for (int plane = 0; plane < GR_IU8_ACT_PLANES; ++plane) {
        float plane_max = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l)
          plane_max = fmaxf(plane_max, fabsf(work[l]));
        const float da = plane_max > 0.0f ? plane_max / 127.0f : 0.0f;
        lds_da[plane * 16 * 8 + actrow * 8 + sub] = da;
        int8_t* dst = lds_q8a + plane * 16 * GR_IU8_LDS_ROW_STRIDE +
                      actrow * GR_IU8_LDS_ROW_STRIDE + sub * 32;
        int qsum = 0;
        if (da > 0.0f) {
          const float inv = 1.0f / da;
#pragma unroll
          for (int l = 0; l < 32; ++l) {
            int q = __float2int_rn(work[l] * inv);
            q = max(-127, min(127, q));
            dst[l] = static_cast<int8_t>(q);
            qsum += q;
            work[l] = fmaf(-static_cast<float>(q), da, work[l]);
          }
        } else {
#pragma unroll
          for (int l = 0; l < 32; ++l) dst[l] = 0;
        }
        lds_sumq8a[plane * 16 * 8 + actrow * 8 + sub] = qsum;
      }
    }
    __syncthreads();

#pragma unroll 1
    for (int sub = 0; sub < 8; ++sub) {
      const int64_t col0 = chunk * 256 + static_cast<int64_t>(sub) * 32;
      const bool sub_valid = col0 + 32 <= in_features;
      const uint8_t* block_ptr = sub_valid && col_valid
          ? (block_base + (col0 / 32) * Q8_0_BLOCK_BYTES)
          : nullptr;
      // Raw signed Q8_0 codes as the integer B operand.
      int8_t wq8[32];
      if (block_ptr != nullptr) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + 2);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
          wq8[l] = qs[l];
        }
      } else {
#pragma unroll
        for (int l = 0; l < 32; ++l) wq8[l] = 0;
      }
      const float dsub = block_ptr != nullptr
          ? fp16_bytes_to_float(block_ptr) : 0.0f;

#pragma unroll
      for (int g = 0; g < 2; ++g) {
        gr_iu8_int32x8 acc[GR_IU8_ACT_PLANES];
#pragma unroll
        for (int plane = 0; plane < GR_IU8_ACT_PLANES; ++plane) {
          acc[plane] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
#pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
          signed char bbytes[16];
#pragma unroll
          for (int j = 0; j < 16; ++j) bbytes[j] = wq8[khalf * 16 + j];
          gr_iu8_int32x4 b_frag;
          {
            int32_t words[4];
            memcpy(words, bbytes, 16);
            b_frag = (gr_iu8_int32x4){words[0], words[1], words[2], words[3]};
          }
#pragma unroll
          for (int plane = 0; plane < GR_IU8_ACT_PLANES; ++plane) {
            signed char abytes[16];
            if (a_row >= 0) {
              const int8_t* src = lds_q8a +
                  plane * 16 * GR_IU8_LDS_ROW_STRIDE +
                  (g * 8 + a_row) * GR_IU8_LDS_ROW_STRIDE +
                  sub * 32 + khalf * 16;
#pragma unroll
              for (int j = 0; j < 16; ++j) abytes[j] = src[j];
            } else {
#pragma unroll
              for (int j = 0; j < 16; ++j) abytes[j] = 0;
            }
            gr_iu8_int32x4 a_frag;
            {
              int32_t words[4];
              memcpy(words, abytes, 16);
              a_frag = (gr_iu8_int32x4){words[0], words[1], words[2], words[3]};
            }
            acc[plane] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, a_frag, true, b_frag, acc[plane], true);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = g * 8 + i;
          float main_sum = 0.0f;
#pragma unroll
          for (int plane = 0; plane < GR_IU8_ACT_PLANES; ++plane) {
            const float da = lds_da[plane * 16 * 8 + r * 8 + sub];
            const int* cr = reinterpret_cast<const int*>(&acc[plane]);
            main_sum += da * static_cast<float>(cr[i]);
          }
          sum[r] += dsub * main_sum;
        }
      }
    }
    __syncthreads();
  }

  if (!col_valid) return;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int64_t row = row_base + r;
    if (row < row_end) {
      out[row * out_features + global_col] = sum[r];
    }
  }
}

// WRITE_GATE=false suppresses the ``gate`` store only. The gate values are
// already in registers and already feed ``mixed``, so ``mixed`` is bit-identical
// either way: this is a strict variant, not a T1/T2 arithmetic change. It exists
// because no production consumer reads the GR result's gate field (census in
// ``docs/QWEN4EXP-OPTIMIZATION-LEDGER.md`` HC-3); the only reader in the tree is
// a unit test on a synthetic result.
// ``ROW_BATCH`` is a template parameter rather than a constant so the row reuse of
// the dequantized weight can be widened without touching any arithmetic: the
// per-output K order, the shuffle tree, the four-wave LDS publication, the serial
// wave sum and the epilogue are unchanged, so every ROW_BATCH instantiation is
// bit-identical. 4 is the production value.
//
// MEASURED DEAD - DO NOT WIDEN (2026-10-04). ROW_BATCH 8 with HIDDEN_TILE 2 keeps
// every operand load count per FMA at the parent's and halves only the weight
// decodes per output (8 decodes per k-step per thread for 64 FMAs instead of 32),
// yet it runs at 0.833-0.844x and ROW_BATCH 16 at 0.430-0.437x against the
// production wave-scale parent, on two real Q8_0 banks at rows 512/1024, 20
// order-balanced pairs per case, bit-identical throughout. The mechanism is
// occupancy, not spills: ``acc[ROW_BATCH][4][2]`` is a direct register cost, and a
// static census of this profile gives VGPR 72/130/256 and 28/15/8 waves per CU
// (87.5%/46.9%/25.0%) at widths 4/8/16, scratch 0. The kernel is latency-bound and
// 130 VGPR crosses the 128-VGPR granule. This also refutes the weight-traffic
// reading of this kernel's cost: halving a DRAM-served 256x re-read cannot cost
// 16%. The 2026-09-06 ``gr-row-reuse`` rejection (0.848x) measured ROW_BATCH 8 with
// HIDDEN_TILE 1, a *constant* 32-accumulator budget that halved weight decodes while
// doubling activation loads; this parameterization removes that confound and the
// width still loses. Reopen only on a machine class where 130 VGPR still buys 32
// waves/CU, or with a body change that lowers the accumulator cost.
// Evidence: benchmarks/results/2026-10-04-qwen4exp-gr-row-batch-width/
template <bool WAVE_SCALE = false, bool WRITE_GATE = true, int ROW_BATCH = 4,
          bool DPP_REDUCTION = false, int FULL_K = 0, bool PARALLEL_GATE = false>
__launch_bounds__(128, 2)
__global__ void q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32_kernel(
    const float* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ normalized,
    float* __restrict__ gate,
    float* __restrict__ mixed,
    int rows,
    int in_features,
    int branches,
    int hidden) {
  static_assert(ROW_BATCH > 0 && ROW_BATCH % 4 == 0, "ROW_BATCH must be a positive multiple of 4");
  constexpr int HIDDEN_TILE = 2;
  constexpr int BRANCHES = 4;
  const int hidden_base = static_cast<int>(blockIdx.x) * HIDDEN_TILE;
  const int row_base = static_cast<int>(blockIdx.y) * ROW_BATCH;
  const int tid = threadIdx.x;
  if constexpr (FULL_K == 0) {
    if (hidden_base >= hidden || row_base >= rows || branches != BRANCHES) return;
  }
  // The rank-256 launch checks the complete tile, K and H on the host.
  const int width = FULL_K == 256 ? 2048 : hidden;
  const int row_bytes = ((FULL_K == 256 ? FULL_K : in_features) / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  const uint8_t* weight_rows[BRANCHES][HIDDEN_TILE];
#pragma unroll
  for (int branch = 0; branch < BRANCHES; ++branch) {
#pragma unroll
    for (int col = 0; col < HIDDEN_TILE; ++col) {
      const int output = branch * width + hidden_base + col;
      weight_rows[branch][col] =
          qweight + static_cast<int64_t>(output) * row_bytes;
    }
  }
  float acc[ROW_BATCH][BRANCHES][HIDDEN_TILE] = {};
  // Rank 256 takes exactly two ordered FMAs per lane. The compiler can
  // unroll this fixed trip count; the generic and K320 paths keep their loop.
  if constexpr (FULL_K == 256) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int k = tid + tile * 128;
      float weights[BRANCHES][HIDDEN_TILE];
#pragma unroll
      for (int branch = 0; branch < BRANCHES; ++branch) {
#pragma unroll
        for (int col = 0; col < HIDDEN_TILE; ++col) {
          weights[branch][col] = q8_0_weight_wave_scale(weight_rows[branch][col], k);
        }
      }
#pragma unroll
      for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
        const float xv = x[(row_base + row_idx) * 256 + k];
#pragma unroll
        for (int branch = 0; branch < BRANCHES; ++branch) {
#pragma unroll
          for (int col = 0; col < HIDDEN_TILE; ++col) {
            acc[row_idx][branch][col] = fmaf(xv, weights[branch][col], acc[row_idx][branch][col]);
          }
        }
      }
    }
  } else {
    for (int k = tid; k < (FULL_K ? FULL_K : in_features); k += blockDim.x) {
      float weights[BRANCHES][HIDDEN_TILE];
#pragma unroll
      for (int branch = 0; branch < BRANCHES; ++branch) {
#pragma unroll
        for (int col = 0; col < HIDDEN_TILE; ++col) {
          weights[branch][col] = WAVE_SCALE ? q8_0_weight_wave_scale(weight_rows[branch][col], k)
                                           : q8_0_weight(weight_rows[branch][col], k);
        }
      }
#pragma unroll
      for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
        const int row = row_base + row_idx;
        if (FULL_K != 0 || row < rows) {
          const float xv = x[static_cast<int64_t>(row) * in_features + k];
#pragma unroll
          for (int branch = 0; branch < BRANCHES; ++branch) {
#pragma unroll
            for (int col = 0; col < HIDDEN_TILE; ++col) {
              acc[row_idx][branch][col] =
                  fmaf(xv, weights[branch][col], acc[row_idx][branch][col]);
            }
          }
        }
      }
    }
  }
  // Only lane zero is published. The DPP helper preserves its ordered
  // shuffle16/8/4/2/1 sum; FMAs and the four-wave epilogue stay unchanged.
  if constexpr (DPP_REDUCTION) {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
      h7c_reduce_wave_accumulators_dpp<BRANCHES, HIDDEN_TILE>(acc[row_idx]);
    }
  } else {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
      for (int branch = 0; branch < BRANCHES; ++branch) {
#pragma unroll
        for (int col = 0; col < HIDDEN_TILE; ++col) {
          for (int offset = 16; offset > 0; offset >>= 1) {
            acc[row_idx][branch][col] +=
                __shfl_down(acc[row_idx][branch][col], offset);
          }
        }
      }
    }
  }
  __shared__ float wave_sums[4][ROW_BATCH][BRANCHES][HIDDEN_TILE];
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
      for (int branch = 0; branch < BRANCHES; ++branch) {
#pragma unroll
        for (int col = 0; col < HIDDEN_TILE; ++col) {
          wave_sums[wave][row_idx][branch][col] = acc[row_idx][branch][col];
        }
      }
    }
  }
  __syncthreads();
  if constexpr (PARALLEL_GATE) {
    static_assert(FULL_K == 256 && ROW_BATCH == 4 && WRITE_GATE && DPP_REDUCTION);
    constexpr int outputs = ROW_BATCH * BRANCHES * HIDDEN_TILE;
    static_assert(outputs == 32 && BRANCHES == 4 && HIDDEN_TILE == 2);
    if (tid < outputs) {
      const int r = tid / (BRANCHES * HIDDEN_TILE);
      const int b = (tid / HIDDEN_TILE) % BRANCHES;
      const int c = tid % HIDDEN_TILE;
      const int row = row_base + r;
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) total += wave_sums[w][r][b][c];
      const float sigmoid_gate = 1.0f / (1.0f + expf(-total));
      const int base = (row * BRANCHES) * 2048 + hidden_base + c;
      gate[base + b * 2048] = sigmoid_gate;
      // Each group of eight lanes owns one row. Keep the whole wave active
      // for the exchange, then let the two branch-zero lanes fold in order.
      const int branch_zero_lane = tid & ~6;
      const float g1 = __shfl(sigmoid_gate, branch_zero_lane + 2, 32);
      const float g2 = __shfl(sigmoid_gate, branch_zero_lane + 4, 32);
      const float g3 = __shfl(sigmoid_gate, branch_zero_lane + 6, 32);
      // Load one normalized input per lane and keep the ordered FMA fold
      // on the branch-zero lanes.
      const float in = normalized[base + b * 2048];
      const float in1 = __shfl(in, branch_zero_lane + 2, 32);
      const float in2 = __shfl(in, branch_zero_lane + 4, 32);
      const float in3 = __shfl(in, branch_zero_lane + 6, 32);
      if (b == 0) {
        float value = 0.0f;
        value += in * sigmoid_gate;
        value += in1 * g1;
        value += in2 * g2;
        value += in3 * g3;
        mixed[row * 2048 + hidden_base + c] = value / static_cast<float>(BRANCHES);
      }
    }
  } else if (tid < ROW_BATCH * HIDDEN_TILE) {
    const int row_idx = tid / HIDDEN_TILE;
    const int col = tid - row_idx * HIDDEN_TILE;
    if constexpr (FULL_K != 0) {
      const int row = row_base + row_idx;
      float value = 0.0f;
#pragma unroll
      for (int branch = 0; branch < BRANCHES; ++branch) {
        float total = 0.0f;
#pragma unroll
        for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
          total += wave_sums[wave_idx][row_idx][branch][col];
        }
        const auto index = (FULL_K == 256 ? row * BRANCHES * 2048 :
            static_cast<int64_t>(row) * BRANCHES * width) + branch * width + hidden_base + col;
        const float sigmoid_gate = 1.0f / (1.0f + expf(-total));
        if (WRITE_GATE) {
          gate[index] = sigmoid_gate;
        }
        value += normalized[index] * sigmoid_gate;
      }
      const auto index = (FULL_K == 256 ? row * 2048 : static_cast<int64_t>(row) * width)
          + hidden_base + col;
      mixed[index] = value / static_cast<float>(BRANCHES);
    } else {
      const int row = row_base + row_idx;
      if (row < rows && hidden_base + col < hidden) {
      float value = 0.0f;
#pragma unroll
      for (int branch = 0; branch < BRANCHES; ++branch) {
        float total = 0.0f;
#pragma unroll
        for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
          total += wave_sums[wave_idx][row_idx][branch][col];
        }
        const int64_t index = static_cast<int64_t>(row) * BRANCHES * hidden
            + branch * hidden + hidden_base + col;
        const float sigmoid_gate = 1.0f / (1.0f + expf(-total));
        if (WRITE_GATE) {
          gate[index] = sigmoid_gate;
        }
        value += normalized[index] * sigmoid_gate;
      }
      mixed[static_cast<int64_t>(row) * hidden + hidden_base + col] =
          value / static_cast<float>(BRANCHES);
      }
    }
  }
}

// WPF-H7C preserves the raw-Q6 coltile kernel's ordered FMAs, four-wave LDS
// publication, serial wave sum, output layout, and ABI. Only the exact
// shuffle16->8->4->2->1 wave tree changes instruction form.
__device__ inline float h7c_permlanex16_f32(float value) {
  union FloatBits {
    float value;
    uint32_t bits;
  } data;
  data.value = value;
  data.bits = __builtin_amdgcn_permlanex16(
      data.bits, data.bits, 0x76543210U, 0xFEDCBA98U, false, false);
  return data.value;
}

template <int DPP_CTRL>
__device__ inline float h7c_dpp_move_f32(float value) {
  union FloatBits {
    float value;
    int bits;
  } data;
  data.value = value;
  data.bits = __builtin_amdgcn_mov_dpp(
      data.bits, DPP_CTRL, 0xF, 0xF, true);
  return data.value;
}

__device__ inline float h7c_dpp_add_row_shl1_f32(float value) {
  float result;
  asm volatile(
      "v_add_f32_dpp %0, %1, %1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
      : "=v"(result)
      : "v"(value));
  return result;
}

template <int ROW_BATCH, int COL_TILE>
__device__ inline void h7c_reduce_wave_accumulators_dpp(
    float (&acc)[ROW_BATCH][COL_TILE]) {
#pragma unroll
  for (int row = 0; row < ROW_BATCH; ++row) {
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      acc[row][col] += h7c_permlanex16_f32(acc[row][col]);
    }
  }
#pragma unroll
  for (int row = 0; row < ROW_BATCH; ++row) {
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      acc[row][col] += h7c_dpp_move_f32<0x108>(acc[row][col]);
    }
  }
#pragma unroll
  for (int row = 0; row < ROW_BATCH; ++row) {
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      acc[row][col] += h7c_dpp_move_f32<0x104>(acc[row][col]);
    }
  }
#pragma unroll
  for (int row = 0; row < ROW_BATCH; ++row) {
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      acc[row][col] += h7c_dpp_move_f32<0x102>(acc[row][col]);
    }
  }
#pragma unroll
  for (int row = 0; row < ROW_BATCH; ++row) {
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      acc[row][col] = h7c_dpp_add_row_shl1_f32(acc[row][col]);
    }
  }
}

template <typename out_t, int COL_TILE, int ROW_BATCH>
__launch_bounds__(128, 2)
__global__ void gguf_q6_k_prefill_out_coltile_rowbatch_dpp_wave_reduction_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  static_assert(
      COL_TILE * ROW_BATCH == 32,
      "H7C preserves constant-32-accumulator output tiles");
  const int out_col_base = static_cast<int>(blockIdx.x) * COL_TILE;
  const int row_base = static_cast<int>(blockIdx.y) * ROW_BATCH;
  const int tid = threadIdx.x;
  if (out_col_base >= out_features || row_base >= rows) return;

  const int row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  const uint8_t* weight_rows[COL_TILE];
#pragma unroll
  for (int col = 0; col < COL_TILE; ++col) {
    weight_rows[col] =
        qweight + static_cast<int64_t>(out_col_base + col) * row_bytes;
  }

  float acc[ROW_BATCH][COL_TILE] = {};
  for (int k = tid; k < in_features; k += blockDim.x) {
    float weights[COL_TILE];
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      weights[col] = q6_k_weight(weight_rows[col], k);
    }
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
      const int row = row_base + row_idx;
      if (row < rows) {
        const uint16_t* __restrict__ x_row =
            x + static_cast<int64_t>(row) * in_features;
        const float xv = scalar_to_float<uint16_t>(x_row[k]);
#pragma unroll
        for (int col = 0; col < COL_TILE; ++col) {
          acc[row_idx][col] = fmaf(xv, weights[col], acc[row_idx][col]);
        }
      }
    }
  }

  h7c_reduce_wave_accumulators_dpp<ROW_BATCH, COL_TILE>(acc);
  __shared__ float wave_sums[4][ROW_BATCH][COL_TILE];
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        wave_sums[wave][row_idx][col] = acc[row_idx][col];
      }
    }
  }
  __syncthreads();

  if (tid < ROW_BATCH * COL_TILE) {
    const int row_idx = tid / COL_TILE;
    const int col = tid - row_idx * COL_TILE;
    const int row = row_base + row_idx;
    if (row < rows) {
      float total = 0.0f;
#pragma unroll
      for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
        total += wave_sums[wave_idx][row_idx][col];
      }
      store_output<out_t>(
          out,
          static_cast<int64_t>(row) * out_features + out_col_base + col,
          total);
    }
  }
}

// WPF-H7I: H7C-equivalent raw-Q6 math for exactly-full natural-M512
// row groups. The outer group guard and final store guard remain so this
// sibling differs only by removing the inner live-row compute predicate.
template <typename out_t, int COL_TILE, int ROW_BATCH>
__launch_bounds__(128, 2)
__global__ void gguf_q6_k_prefill_out_coltile_rowbatch_dpp_wave_reduction_full_group_compute_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  static_assert(
      COL_TILE * ROW_BATCH == 32,
      "H7I preserves H7C's constant-32-accumulator output tiles");
  const int out_col_base = static_cast<int>(blockIdx.x) * COL_TILE;
  const int row_base = static_cast<int>(blockIdx.y) * ROW_BATCH;
  const int tid = threadIdx.x;
  if (out_col_base >= out_features || row_base >= rows) return;

  const int row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  const uint8_t* weight_rows[COL_TILE];
#pragma unroll
  for (int col = 0; col < COL_TILE; ++col) {
    weight_rows[col] =
        qweight + static_cast<int64_t>(out_col_base + col) * row_bytes;
  }

  float acc[ROW_BATCH][COL_TILE] = {};
  for (int k = tid; k < in_features; k += blockDim.x) {
    float weights[COL_TILE];
#pragma unroll
    for (int col = 0; col < COL_TILE; ++col) {
      weights[col] = q6_k_weight(weight_rows[col], k);
    }
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
      const int row = row_base + row_idx;
      const uint16_t* __restrict__ x_row =
          x + static_cast<int64_t>(row) * in_features;
      const float xv = scalar_to_float<uint16_t>(x_row[k]);
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        acc[row_idx][col] = fmaf(xv, weights[col], acc[row_idx][col]);
      }
    }
  }

  h7c_reduce_wave_accumulators_dpp<ROW_BATCH, COL_TILE>(acc);
  __shared__ float wave_sums[4][ROW_BATCH][COL_TILE];
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
#pragma unroll
    for (int row_idx = 0; row_idx < ROW_BATCH; ++row_idx) {
#pragma unroll
      for (int col = 0; col < COL_TILE; ++col) {
        wave_sums[wave][row_idx][col] = acc[row_idx][col];
      }
    }
  }
  __syncthreads();

  if (tid < ROW_BATCH * COL_TILE) {
    const int row_idx = tid / COL_TILE;
    const int col = tid - row_idx * COL_TILE;
    const int row = row_base + row_idx;
    if (row < rows) {
      float total = 0.0f;
#pragma unroll
      for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
        total += wave_sums[wave_idx][row_idx][col];
      }
      store_output<out_t>(
          out,
          static_cast<int64_t>(row) * out_features + out_col_base + col,
          total);
    }
  }
}

template <typename scalar_t, typename out_t, int qtype, bool fixed = false>
__launch_bounds__(256, 2)
__global__ void gguf_k_selected_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  const int row = blockIdx.y;
  if (out_col >= out_features || row >= rows) return;

  const int64_t expert_id = selected[row];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int lanes_per_x_row = rows / x_rows;
  const int x_row = (x_rows == 1) ? 0 : (row / lanes_per_x_row);
  int row_bytes = 0;
  if constexpr (qtype == 8) {
    row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    row_bytes = (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  } else {
    row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  }
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ weight_row =
      qweight + expert_id * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const scalar_t* __restrict__ x_row_ptr =
      x + static_cast<int64_t>(x_row) * in_features;

  float acc = 0.0f;
  const auto accumulate = [&](int k) {
    const float xv = scalar_to_float<scalar_t>(x_row_ptr[k]);
    float wv;
    if constexpr (qtype == 8) {
      wv = q8_0_weight(weight_row, k);
    } else if constexpr (qtype == 5) {
      wv = q5_k_weight(weight_row, k);
    } else {
      wv = q6_k_weight(weight_row, k);
    }
    acc += xv * wv;
  };
  float total = 0.0f;
  if constexpr (fixed) {
    // The decode launcher fixes K2048 and 128 threads. Preserve each
    // lane's accumulation, the lane-zero tree, and the serial wave sum.
#pragma unroll 4
    for (int i = 0; i < 16; ++i) accumulate(threadIdx.x + 128 * i);
    float wave_acc[1][1] = {{acc}};
    h7c_reduce_wave_accumulators_dpp<1, 1>(wave_acc);
    __shared__ float wave_sums[4];
    if ((threadIdx.x & 31) == 0) wave_sums[threadIdx.x >> 5] = wave_acc[0][0];
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int wave = 0; wave < 4; ++wave) total += wave_sums[wave];
    }
  } else {
    for (int k = threadIdx.x; k < in_features; k += blockDim.x) accumulate(k);
    total = reduce_block_sum(acc);
  }
  if (threadIdx.x == 0) {
    store_output<out_t>(out, static_cast<int64_t>(row) * out_features + out_col, total);
  }
}

// One wave owns each expert/output pair. Each lane holds the four logical
// wave partials and visits its original K positions before ordered publication.
__launch_bounds__(32, 4)
__global__ void q5_gate_k2048_block_t32_decode_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ w, uint16_t* __restrict__ y) {
  const int64_t expert = selected[blockIdx.y];
  if (expert < 0 || expert >= 256) return;
  const int lane = threadIdx.x;
  const int col = blockIdx.x;
  const uint8_t* weights = w + (static_cast<int>(expert) * 512 + col) * 8 * Q5_K_BLOCK_BYTES;
  float acc[1][4] = {};
#pragma unroll 2
  for (int b = 0; b < 8; ++b) {
    const uint8_t* block = weights + b * Q5_K_BLOCK_BYTES;
    const uint16_t* xb = x + b * QK_K;
    const float d = fp16_bytes_to_float(block);
    const float dm = fp16_bytes_to_float(block + 2);
    const auto* scales = block + 4;
    const unsigned high = block[16 + lane];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Both subblocks use the same packed byte and high-bit field.
      const unsigned byte = block[48 + i * 32 + lane];
      const int s0 = 2 * i;
      const int s1 = s0 + 1;
      const float q0 = (byte & 15u) | (((high >> s0) & 1u) << 4);
      const float q1 = (byte >> 4) | (((high >> s1) & 1u) << 4);
      const float w0 = d * static_cast<float>(q4_k_scale(scales, s0)) * q0
          - dm * static_cast<float>(q4_k_min(scales, s0));
      const float w1 = d * static_cast<float>(q4_k_scale(scales, s1)) * q1
          - dm * static_cast<float>(q4_k_min(scales, s1));
      acc[0][s0 & 3] += scalar_to_float<uint16_t>(xb[s0 * 32 + lane]) * w0;
      acc[0][s1 & 3] += scalar_to_float<uint16_t>(xb[s1 * 32 + lane]) * w1;
    }
  }
  h7c_reduce_wave_accumulators_dpp<1, 4>(acc);
  if (lane == 0) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) total += acc[0][i];
    store_output<uint16_t>(y, blockIdx.y * 512 + col, total);
  }
}

// One wave materializes the pack8 parent's four logical K partitions.
template <int Q, int C>
__launch_bounds__(32, 4)
__global__ void down_k512_block_t32_decode_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ w, uint16_t* __restrict__ out) {
  constexpr int B = Q == 5 ? Q5_K_BLOCK_BYTES : Q6_K_BLOCK_BYTES;
  const int row = blockIdx.y;
  const int64_t expert = selected[row];
  if (expert < 0 || expert >= 256) return;
  const int col = blockIdx.x * C;
  const int lane = threadIdx.x;
  const auto* input = x + row * 512;
  const auto* weight = w + (static_cast<int>(expert) * 2048 + col) * B * 2;
  float acc[4][C] = {};
#pragma unroll
  for (int b = 0; b < 2; ++b) {
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const auto* block = weight + (c * 2 + b) * B;
      if constexpr (Q == 5) {
        const float d = fp16_bytes_to_float(block);
        const float dm = fp16_bytes_to_float(block + 2);
        const unsigned high = block[16 + lane];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const unsigned byte = block[48 + (s / 2) * 32 + lane];
          const unsigned nibble = (byte >> ((s & 1) * 4)) & 15;
          const float q = nibble | (((high >> s) & 1u) << 4);
          const float v = d * static_cast<float>(q4_k_scale(block + 4, s)) * q
                          - dm * static_cast<float>(q4_k_min(block + 4, s));
          acc[s & 3][c] += scalar_to_float<uint16_t>(input[b * 256 + s * 32 + lane]) * v;
        }
      } else {
        const float d = fp16_bytes_to_float(block + 208);
        const auto* scales = reinterpret_cast<const int8_t*>(block + 192);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const unsigned lo = block[(s / 4) * 64 + (s & 1) * 32 + lane];
          const unsigned hi = block[128 + (s / 4) * 32 + lane];
          const int q = static_cast<int>(((lo >> ((s & 2) * 2)) & 15u)
                        | (((hi >> (2 * (s & 3))) & 3u) << 4)) - 32;
          const float v = d * static_cast<float>(scales[s * 2 + (lane >> 4)] * q);
          acc[s & 3][c] += scalar_to_float<uint16_t>(input[b * 256 + s * 32 + lane]) * v;
        }
      }
    }
  }
  h7c_reduce_wave_accumulators_dpp<4, C>(acc);
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < C; ++c) {
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < 4; ++p) sum += acc[p][c];
      store_output<uint16_t>(out, row * 2048 + col + c, sum);
    }
  }
}

// PF-1 fork (b) T0 candidate: grouped selected down prefill. One block serves
// every selected lane of one (expert, out_col) pair. ROW_BATCH=1 retains the
// original serial-lane owner; ROW_BATCH=4 reuses each decoded weight across
// four rows without changing their independent accumulation sequences.
// Per-output arithmetic is identical to
// gguf_k_selected_prefill_out_kernel: the same per-thread k sequence
// (k = threadIdx.x; k += blockDim.x), the same ordered ``acc += xv * wv``
// accumulation, and the same reduce_block_sum wave-shuffle + serial wave
// publication, so output bits must equal the block-per-output owner
// (RED-pinned in tests/test_qwen4exp_pf1_forkb_selected_down.py). Rows whose
// expert is invalid never appear in the group map and stay unwritten, exactly
// like the owner's invalid-expert early return.
//
// lane_to_row maps each sorted group position to the x/out row it serves.
// When the caller's x and out buffers are already in sorted-lane order (the
// qwen4-exp grouped-prefill scratch layout), pass nullptr and row = lane.
template <typename scalar_t, typename out_t, int ROW_BATCH = 1, bool BUNDLE = false, bool REGISTER_WEIGHTS = false>
__launch_bounds__(256, 2)
__global__ void gguf_k_selected_grouped_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start,
    const int64_t* __restrict__ lane_to_row,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  const int expert_id = blockIdx.y;
  if (out_col >= out_features || expert_id >= num_experts) return;
  const int lane_begin = static_cast<int>(expert_start[expert_id]);
  const int lane_end = static_cast<int>(expert_start[expert_id + 1]);
  if (lane_begin >= lane_end) return;
  const int lanes_per_x_row = rows / x_rows;
  const int row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ weight_row =
      qweight + static_cast<int64_t>(expert_id) * expert_bytes +
      static_cast<int64_t>(out_col) * row_bytes;

  float cached[REGISTER_WEIGHTS ? 5 : 1];
  if constexpr (REGISTER_WEIGHTS) {
#pragma unroll
    for (int step=0; step<5; ++step)
      cached[step] = q8_0_weight(weight_row,threadIdx.x+step*128);
  }
  for (int base = lane_begin; base < lane_end; base += ROW_BATCH) {
    int row[ROW_BATCH];
    int x_row[ROW_BATCH];
#pragma unroll
    for (int r = 0; r < ROW_BATCH; ++r) {
      const int lane = base + r;
      row[r] = lane < lane_end
          ? (lane_to_row ? static_cast<int>(lane_to_row[lane]) : lane) : 0;
      x_row[r] = (x_rows == 1) ? 0 : (row[r] / lanes_per_x_row);
    }
    float acc[ROW_BATCH] = {};
    if constexpr (REGISTER_WEIGHTS) {
#pragma unroll
      for (int step=0; step<5; ++step) {
        const int k=threadIdx.x+step*128;
#pragma unroll
        for (int r=0; r<ROW_BATCH; ++r)
          if (base+r<lane_end)
            acc[r] += scalar_to_float<scalar_t>(
                x[static_cast<int64_t>(x_row[r])*in_features+k])*cached[step];
      }
    } else {
    for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
      const float wv = q8_0_weight(weight_row, k);
#pragma unroll
      for (int r = 0; r < ROW_BATCH; ++r) {
        if (base + r < lane_end) {
          const float xv = scalar_to_float<scalar_t>(
              x[static_cast<int64_t>(x_row[r]) * in_features + k]);
          acc[r] += xv * wv;
        }
      }
    }
    }
    if constexpr (BUNDLE) {
      __shared__ float sums[ROW_BATCH][8];
#pragma unroll
      for (int r = 0; r < ROW_BATCH; ++r) {
        for (int offset = 16; offset > 0; offset >>= 1)
          acc[r] += __shfl_down(acc[r], offset);
        if ((threadIdx.x & 31) == 0) sums[r][threadIdx.x >> 5] = acc[r];
      }
      __syncthreads();
      if (threadIdx.x < ROW_BATCH) {
        const int r = threadIdx.x;
        float total = 0.0f;
        for (int wave = 0; wave < (blockDim.x + 31) / 32; ++wave)
          total += sums[r][wave];
        if (base + r < lane_end)
          store_output<out_t>(out, static_cast<int64_t>(row[r])*out_features+out_col, total);
      }
      __syncthreads();
    } else {
#pragma unroll
    for (int r = 0; r < ROW_BATCH; ++r) {
      const float total = reduce_block_sum(acc[r]);
      if (threadIdx.x == 0 && base + r < lane_end) {
        store_output<out_t>(
            out, static_cast<int64_t>(row[r]) * out_features + out_col, total);
      }
      // Retire the shared reduction scratch before publishing the next row.
      __syncthreads();
    }
    }
  }
}

// Preserve selected GEMV's per-row arithmetic while amortizing weight
// decoding over four lanes belonging to the same expert.
template <int qtype>
__launch_bounds__(256, 2)
__global__ void gguf_k_selected_grouped_row4_bf16_kernel(
    const uint16_t* __restrict__ x,
    const int64_t* __restrict__ expert_start,
    const int64_t* __restrict__ lane_to_row,
    const uint8_t* __restrict__ weights,
    uint16_t* __restrict__ output,
    int x_rows, int rows, int experts, int in_features, int out_features) {
  const int out_col = blockIdx.x;
  const int expert = blockIdx.y;
  if (out_col >= out_features || expert >= experts) return;
  const int begin = static_cast<int>(expert_start[expert]);
  const int end = static_cast<int>(expert_start[expert + 1]);
  if (begin < 0 || begin >= end || end > rows) return;
  static_assert(qtype == 5 || qtype == 6);
  const int row_bytes = (in_features / QK_K) *
      (qtype == 5 ? Q5_K_BLOCK_BYTES : Q6_K_BLOCK_BYTES);
  const uint8_t* weight_row = weights
      + (static_cast<int64_t>(expert) * out_features + out_col) * row_bytes;
  const int lanes_per_x_row = rows / x_rows;
  for (int base = begin; base < end; base += 4) {
    int dest[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      dest[r] = base + r < end
          ? (lane_to_row ? static_cast<int>(lane_to_row[base + r]) : base + r)
          : -1;
    }
    float acc[4] = {};
    for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
      const float wv = qtype == 5 ? q5_k_weight(weight_row, k)
                                  : q6_k_weight(weight_row, k);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (dest[r] >= 0 && dest[r] < rows) {
          const int x_row = dest[r] / lanes_per_x_row;
          const float xv = scalar_to_float<uint16_t>(
              x[static_cast<int64_t>(x_row) * in_features + k]);
          acc[r] += xv * wv;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float total = reduce_block_sum(acc[r]);
      if (threadIdx.x == 0 && dest[r] >= 0 && dest[r] < rows) {
        store_output<uint16_t>(
            output, static_cast<int64_t>(dest[r]) * out_features + out_col, total);
      }
      __syncthreads();
    }
  }
}

// K512 down projection: keep the four weights owned by each thread across
// row groups and batch the wave publications without changing either sum order.
template <int qtype, int tile_rows, bool mapped, int cols = 1, bool dpp = false,
          bool coalesced = false, bool pingpong = false>
__launch_bounds__(128, 4)
__global__ void gguf_k_selected_grouped_k512_reuse_kernel(
    const uint16_t* __restrict__ x,
    const int64_t* __restrict__ expert_start,
    const int64_t* __restrict__ lane_to_row,
    const uint8_t* __restrict__ weights,
    uint16_t* __restrict__ output, int rows, int out_features) {
  const int col = blockIdx.x * cols;
  const int expert = blockIdx.y;
  const int begin = static_cast<int>(expert_start[expert]);
  const int end = static_cast<int>(expert_start[expert + 1]);
  if (begin < 0 || begin >= end || end > rows) return;
  const int tid = threadIdx.x;
  constexpr int k = 512;
  constexpr int bytes = 2 * (qtype == 6 ? Q6_K_BLOCK_BYTES : Q5_K_BLOCK_BYTES);
  const uint8_t* w = weights + (static_cast<int64_t>(expert) * out_features + col) * bytes;
  float val[cols][4];
#pragma unroll
  for (int c = 0; c < cols; ++c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int at = tid + 128 * i;
      val[c][i] = qtype == 6 ? q6_k_weight(w + c * bytes, at) : q5_k_weight(w + c * bytes, at);
    }
  }
  __shared__ float buffers[pingpong ? 2 : 1][tile_rows][cols][4];
  int buffer = 0;
  for (int base = begin; base < end; base += tile_rows) {
    auto& sums = buffers[buffer];
    float acc[tile_rows][cols] = {};
    if constexpr (!mapped && coalesced &&
                  ((qtype == 6 && tile_rows == 4 && cols == 8) ||
                   (qtype == 5 && tile_rows == 8 && cols == 4 && pingpong))) {
      const auto accumulate_row = [&](int r, int row) {
        const uint16_t* src = x + static_cast<int64_t>(row) * k + tid;
        if constexpr (qtype == 6 && tile_rows == 4 && cols == 8 && dpp && !pingpong) {
          // Issue the row's four independent loads before its ordered FMAs.
          float a0 = scalar_to_float<uint16_t>(src[0]);
          float a1 = scalar_to_float<uint16_t>(src[128]);
          float a2 = scalar_to_float<uint16_t>(src[256]);
          float a3 = scalar_to_float<uint16_t>(src[384]);
          asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
          const float a[4] = {a0, a1, a2, a3};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int c = 0; c < cols; ++c) acc[r][c] += a[i] * val[c][i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float act = scalar_to_float<uint16_t>(src[128 * i]);
#pragma unroll
            for (int c = 0; c < cols; ++c) acc[r][c] += act * val[c][i];
          }
        }
      };
      // The validated bucket bounds cover every row in a complete tile.
      if (end - base >= tile_rows) {
#pragma unroll
        for (int r = 0; r < tile_rows; ++r) accumulate_row(r, base + r);
      } else {
        const int remaining = end - base;
#pragma unroll
        for (int r = 0; r < tile_rows; ++r) {
          if (r < remaining) accumulate_row(r, base + r);
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < tile_rows; ++r) {
        const int row = base + r < end
            ? (mapped ? static_cast<int>(lane_to_row[base + r]) : base + r) : -1;
        if (row >= 0 && row < rows) {
          const uint16_t* src = x + static_cast<int64_t>(row) * k + tid;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float act = scalar_to_float<uint16_t>(src[128 * i]);
#pragma unroll
            for (int c = 0; c < cols; ++c) acc[r][c] += act * val[c][i];
          }
        }
      }
    }
    // Only lane zero is published; the DPP tree preserves its sum order.
    if constexpr (dpp) h7c_reduce_wave_accumulators_dpp<tile_rows, cols>(acc);
#pragma unroll
    for (int r = 0; r < tile_rows; ++r) {
#pragma unroll
      for (int c = 0; c < cols; ++c) {
        if constexpr (!dpp) {
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) acc[r][c] += __shfl_down(acc[r][c], offset);
        }
        if ((tid & 31) == 0) sums[r][c][tid >> 5] = acc[r][c];
      }
    }
    __syncthreads();
    if constexpr (coalesced) {
      // One lane per output lets adjacent lanes publish adjacent columns.
      // Each lane still adds the same four wave sums in order.
      const int r = tid / cols, c = tid % cols;
      if (r < tile_rows && base + r < end) {
        const int row = mapped ? static_cast<int>(lane_to_row[base + r]) : base + r;
        if (row >= 0 && row < rows) {
          float total = 0.0f;
#pragma unroll
          for (int wave = 0; wave < 4; ++wave) total += sums[r][c][wave];
          store_output<uint16_t>(output, static_cast<int64_t>(row) * out_features + col + c, total);
        }
      }
    } else if (tid < tile_rows && base + tid < end) {
      const int row = mapped ? static_cast<int>(lane_to_row[base + tid]) : base + tid;
      if (row >= 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < cols; ++c) {
          float total = 0.0f;
#pragma unroll
          for (int wave = 0; wave < 4; ++wave) total += sums[tid][c][wave];
          store_output<uint16_t>(output, static_cast<int64_t>(row) * out_features + col + c, total);
        }
      }
    }
    // The next tile's publication barrier retires reads before this buffer
    // is reused. With one buffer, readers need a separate barrier here.
    if constexpr (pingpong) buffer ^= 1;
    else __syncthreads();
  }
}

template <typename scalar_t, typename out_t, int qtype>
__launch_bounds__(256, 2)
__global__ void gguf_k_selected_silu_prefill_out_kernel(
    const scalar_t* __restrict__ gate,
    const scalar_t* __restrict__ up,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  const int row = blockIdx.y;
  if (out_col >= out_features || row >= rows) return;

  const int64_t expert_id = selected[row];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int lanes_per_x_row = rows / x_rows;
  const int x_row = (x_rows == 1) ? 0 : (row / lanes_per_x_row);
  int row_bytes = 0;
  if constexpr (qtype == 8) {
    row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  } else if constexpr (qtype == 5) {
    row_bytes = (in_features / QK_K) * Q5_K_BLOCK_BYTES;
  } else {
    row_bytes = (in_features / QK_K) * Q6_K_BLOCK_BYTES;
  }
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ weight_row =
      qweight + expert_id * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const scalar_t* __restrict__ gate_row =
      gate + static_cast<int64_t>(x_row) * in_features;
  const scalar_t* __restrict__ up_row =
      up + static_cast<int64_t>(x_row) * in_features;

  float acc = 0.0f;
  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    const float gv = scalar_to_float<scalar_t>(gate_row[k]);
    const float uv = scalar_to_float<scalar_t>(up_row[k]);
    const float silu = gv / (1.0f + expf(-gv));
    const float xv = round_to_bf16_float(silu * uv);
    float wv;
    if constexpr (qtype == 8) {
      wv = q8_0_weight(weight_row, k);
    } else if constexpr (qtype == 5) {
      wv = q5_k_weight(weight_row, k);
    } else {
      wv = q6_k_weight(weight_row, k);
    }
    acc += xv * wv;
  }
  const float total = reduce_block_sum(acc);
  if (threadIdx.x == 0) {
    store_output<out_t>(out, static_cast<int64_t>(row) * out_features + out_col, total);
  }
}

template <typename scalar_t, typename out_t, int qtype, bool convolve = false, bool grouped = false>
__device__ __forceinline__ void pack8_project(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features,
    int out_packed, int out_pack, float* history = nullptr, const float* taps = nullptr,
    int width = 0, float scale = 0) {
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  if (out_pack >= out_packed || row >= rows) return;

  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(qtype, in_features);
  const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
  const uint8_t* __restrict__ w0 = qweight + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 = qweight + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 = qweight + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 = qweight + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 = qweight + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 = qweight + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 = qweight + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 = qweight + static_cast<int64_t>(out_col + 7) * row_bytes;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  if constexpr (grouped) {
    #pragma unroll 2
    for (int k = tid; k < in_features; k += 128) {
      const float xv = x_row[k];
      acc0 += xv * q8_0_weight(w0, k);
      acc1 += xv * q8_0_weight(w1, k);
      acc2 += xv * q8_0_weight(w2, k);
      acc3 += xv * q8_0_weight(w3, k);
      acc4 += xv * q8_0_weight(w4, k);
      acc5 += xv * q8_0_weight(w5, k);
      acc6 += xv * q8_0_weight(w6, k);
      acc7 += xv * q8_0_weight(w7, k);
    }
  } else for (int k = tid; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
    if constexpr (qtype == 8) {
      acc0 += xv * q8_0_weight(w0, k);
      acc1 += xv * q8_0_weight(w1, k);
      acc2 += xv * q8_0_weight(w2, k);
      acc3 += xv * q8_0_weight(w3, k);
      acc4 += xv * q8_0_weight(w4, k);
      acc5 += xv * q8_0_weight(w5, k);
      acc6 += xv * q8_0_weight(w6, k);
      acc7 += xv * q8_0_weight(w7, k);
    } else if constexpr (qtype == 5) {
      acc0 += xv * q5_k_weight(w0, k);
      acc1 += xv * q5_k_weight(w1, k);
      acc2 += xv * q5_k_weight(w2, k);
      acc3 += xv * q5_k_weight(w3, k);
      acc4 += xv * q5_k_weight(w4, k);
      acc5 += xv * q5_k_weight(w5, k);
      acc6 += xv * q5_k_weight(w6, k);
      acc7 += xv * q5_k_weight(w7, k);
    } else {
      acc0 += xv * q6_k_weight(w0, k);
      acc1 += xv * q6_k_weight(w1, k);
      acc2 += xv * q6_k_weight(w2, k);
      acc3 += xv * q6_k_weight(w3, k);
      acc4 += xv * q6_k_weight(w4, k);
      acc5 += xv * q6_k_weight(w5, k);
      acc6 += xv * q6_k_weight(w6, k);
      acc7 += xv * q6_k_weight(w7, k);
    }
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if constexpr (convolve) {
    // One lane per channel sums the four wave partials in the original order.
    if (tid >= 8) return;
    float raw = 0;
    for (int g = 0; g < 4; ++g) raw += xchg[g * 8 + tid];
    const int ch = out_col + tid;
#if defined(__gfx1151__)
    if (width == 4) {
      // Load all prior samples before shifting history. Keep the tap order.
      const size_t k = size_t(ch) * 4;
      const float h0 = history[k], h1 = history[k + 1], h2 = history[k + 2];
      const float t0 = taps[k], t1 = taps[k + 1], t2 = taps[k + 2], t3 = taps[k + 3];
      history[k] = raw;
      history[k + 1] = h0;
      history[k + 2] = h1;
      history[k + 3] = h2;
      float sum = 0;
      sum += raw * t0;
      sum += h0 * t1;
      sum += h1 * t2;
      sum += h2 * t3;
      out[ch] = (raw + sum) * scale;
      return;
    }
#endif
    float carry = raw, sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (j >= width) break;
      const size_t k = size_t(ch) * width + j;
      const float previous = history[k];
      history[k] = carry;
      sum += carry * taps[k];
      carry = previous;
    }
    out[ch] = (raw + sum) * scale;
  } else if (tid == 0) {
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base + 0, r0);
    store_output<out_t>(out, out_base + 1, r1);
    store_output<out_t>(out, out_base + 2, r2);
    store_output<out_t>(out, out_base + 3, r3);
    store_output<out_t>(out, out_base + 4, r4);
    store_output<out_t>(out, out_base + 5, r5);
    store_output<out_t>(out, out_base + 6, r6);
    store_output<out_t>(out, out_base + 7, r7);
  }
}

__global__ __launch_bounds__(128) void gguf_q8_0_pack8_conv(
    const float* x, const uint8_t* w, float* y, float* history, const float* taps,
    int n, int m, int width, float scale) {
  pack8_project<float, float, 8, true>(x, w, y, 1, n, m, m / 8, blockIdx.x, history, taps, width, scale);
}

template <typename scalar_t, typename out_t, int qtype>
__launch_bounds__(256, 2)
__global__ void gguf_k_pack8_prefill_out_kernel(
    const scalar_t* x, const uint8_t* qweight, out_t* out,
    int rows, int in_features, int out_features, int out_packed) {
  pack8_project<scalar_t, out_t, qtype>(x, qweight, out, rows, in_features, out_features, out_packed, blockIdx.x);
}

struct Pack8Projection {
  const float* x;
  const uint8_t* w;
  float* y;
  int packs;
};

__launch_bounds__(128)
__global__ void gguf_q8_0_group4_pack8_kernel(
    Pack8Projection a, Pack8Projection b, Pack8Projection c, Pack8Projection d, int width) {
  int i = blockIdx.x;
  if (i >= a.packs) {
    i -= a.packs;
    a = b;
    if (i >= b.packs) {
      i -= b.packs;
      a = c;
      if (i >= c.packs) {
        i -= c.packs;
        a = d;
      }
    }
  }
  pack8_project<float, float, 8>(a.x, a.w, a.y, 1, width, 8 * a.packs, a.packs, i);
}

__global__ void gguf_q8_0_group5_pack8_kernel(
    Pack8Projection a, Pack8Projection b, Pack8Projection c, Pack8Projection d, Pack8Projection e, int width) {
  int i = blockIdx.x;
  if (i >= a.packs) { i -= a.packs; a = b;
    if (i >= a.packs) { i -= a.packs; a = c;
      if (i >= a.packs) { i -= a.packs; a = d;
        if (i >= a.packs) { i -= a.packs; a = e; }
      }
    }
  }
  pack8_project<float, float, 8, false, true>(a.x, a.w, a.y, 1, width, 8 * a.packs, a.packs, i);
}

// gguf_k_pack8_prefill_out_kernel for ROWS rows at once: one block owns eight
// output columns, each weight element is dequantized once and applied to every
// row. Each row keeps pack8's per-thread k order, statement form and reduction
// tree (and so the row-tile kernel's), so every output is the bits the one-row
// pack8 GEMV and the row-tile kernel produce. For the 2..8-row verifier.
template <typename scalar_t, typename out_t, int qtype, int ROWS,
          bool STORE_SHARED = false>
__device__ __forceinline__ void gguf_k_pack8_rows_block(
    const scalar_t* __restrict__ x, const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out, int in_features, int out_features, int out_pack,
    float* shared_totals = nullptr) {
  const int tid = threadIdx.x;
  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(qtype, in_features);
  const uint8_t* __restrict__ w[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    w[j] = qweight + static_cast<int64_t>(out_col + j) * row_bytes;
  }
  float acc[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[r][j] = 0.0f;
  }
  for (int k = tid; k < in_features; k += blockDim.x) {
    float wv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if constexpr (qtype == 8) {
        wv[j] = q8_0_weight(w[j], k);
      } else if constexpr (qtype == 5) {
        wv[j] = q5_k_weight(w[j], k);
      } else {
        wv[j] = q6_k_weight(w[j], k);
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float xv = scalar_to_float<scalar_t>(x[static_cast<int64_t>(r) * in_features + k]);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[r][j] += xv * wv[j];
    }
  }
  // Keep the pack8 tree, but exchange all rows at one barrier. Each
  // output has its own thread summing the wave totals in ascending order.
  h7c_reduce_wave_accumulators_dpp<ROWS, 8>(acc);
  __shared__ float sums[8][ROWS * 8];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int j = 0; j < 8; ++j) sums[tid >> 5][8 * r + j] = acc[r][j];
    }
  }
  __syncthreads();
  if (tid < ROWS * 8) {
    float total = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) total += sums[w][tid];
    if constexpr (STORE_SHARED) {
      shared_totals[tid] = total;
    } else {
      const int64_t index = static_cast<int64_t>(tid >> 3) * out_features + out_col + (tid & 7);
      store_output<out_t>(out, index, total);
    }
  }
}

template <typename scalar_t, typename out_t, int qtype, int ROWS>
__launch_bounds__(256, 2)
__global__ void gguf_k_pack8_rows_out_kernel(
    const scalar_t* x, const uint8_t* qweight, out_t* out,
    int in_features, int out_features, int out_packed) {
  if (blockIdx.x < out_packed) {
    gguf_k_pack8_rows_block<scalar_t, out_t, qtype, ROWS>(
        x, qweight, out, in_features, out_features, blockIdx.x);
  }
}

// QKV and gate use the verifier's pack8 tree. One additional block per
// coefficient and row reproduces dense_gemv_out_kernel's 256-thread tree.
constexpr int GDN_QKV_PACKS = 8192 / 8;
constexpr int GDN_INPUT_PACKS = GDN_QKV_PACKS + 4096 / 8;

template <int ROWS>
__global__ void q8_gdn_verify_inputs_kernel(
    const float* x, const uint8_t* qkv, const uint8_t* gate,
    float* qkv_out, float* gate_out, const float* alpha, const float* beta,
    float* alpha_out, float* beta_out) {
  const int block = blockIdx.x;
  if (block < GDN_INPUT_PACKS) {
    const bool first = block < GDN_QKV_PACKS;
    gguf_k_pack8_rows_block<float, float, 8, ROWS>(
        x, first ? qkv : gate, first ? qkv_out : gate_out, 2048,
        first ? 8192 : 4096, first ? block : block - GDN_QKV_PACKS);
    return;
  }
  const int id = block - GDN_INPUT_PACKS;
  const int row = id / 64, col = id % 32, tid = threadIdx.x;
  const float* weight = (id & 32 ? beta : alpha) + col * 2048;
  float acc[2] = {};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k = tid * 8 + half * 1024 + j;
      acc[half] = fmaf(x[row * 2048 + k], weight[k], acc[half]);
    }
  }
  __shared__ float partial[128];
  partial[tid] = acc[0] + acc[1];
  __syncthreads();
#pragma unroll
  for (int stride = 64; stride; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) (id & 32 ? beta_out : alpha_out)[row * 32 + col] = partial[0];
}

// QKV/gate/coefficients plus the exact K4 verify conv. The QKV blocks keep
// their pack8 projection totals in shared memory and run the same per-channel
// history update as qwen4_exp_conv_verify_kernel, removing one launch and the
// qkv_out round trip while preserving its arithmetic and state-row snapshots.
template <int ROWS>
__global__ void q8_gdn_verify_inputs_conv_kernel(
    const float* x, const uint8_t* qkv, const uint8_t* gate,
    float* gate_out, const float* alpha, const float* beta,
    float* alpha_out, float* beta_out, float4* conv_state,
    const float4* conv_weight, float* conv_out, float4* state_rows) {
  const int block = blockIdx.x;
  __shared__ float qkv_totals[ROWS * 8];
  if (block < GDN_INPUT_PACKS) {
    if (block < GDN_QKV_PACKS) {
      gguf_k_pack8_rows_block<float, float, 8, ROWS, true>(
          x, qkv, nullptr, 2048, 8192, block, qkv_totals);
      __syncthreads();
      if (threadIdx.x < 8) {
        const int channel = block * 8 + threadIdx.x;
        const float4 w = conv_weight[channel];
        float4 history = conv_state[channel];
#pragma unroll
        for (int row = 0; row < ROWS; ++row) {
          const int index = row * 8192 + channel;
          history = make_float4(history.y, history.z, history.w,
                                qkv_totals[row * 8 + threadIdx.x]);
          float acc = 0.0f;
          acc += history.x * w.x;
          acc += history.y * w.y;
          acc += history.z * w.z;
          acc += history.w * w.w;
          conv_out[index] = acc / (1.0f + expf(-acc));
          state_rows[index] = history;
        }
        conv_state[channel] = history;
      }
    } else {
      gguf_k_pack8_rows_block<float, float, 8, ROWS>(
          x, gate, gate_out, 2048, 4096, block - GDN_QKV_PACKS);
    }
    return;
  }
  const int id = block - GDN_INPUT_PACKS;
  const int row = id / 64, col = id % 32, tid = threadIdx.x;
  const float* weight = (id & 32 ? beta : alpha) + col * 2048;
  float acc[2] = {};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k = tid * 8 + half * 1024 + j;
      acc[half] = fmaf(x[row * 2048 + k], weight[k], acc[half]);
    }
  }
  __shared__ float partial[128];
  partial[tid] = acc[0] + acc[1];
  __syncthreads();
#pragma unroll
  for (int stride = 64; stride; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) (id & 32 ? beta_out : alpha_out)[row * 32 + col] = partial[0];
}

// Shared expert down projection plus the verifier's routed/shared combine.
// The 512->2048 pack8 projection keeps its per-column totals in shared memory
// and immediately applies weighted_lanes_gated_bf16_kernel's arithmetic,
// removing the shared_down F32 round trip and the combine launch.
template <int ROWS>
__global__ void q8_shared_down_combine_kernel(
    const float* x, const uint8_t* weight,
    const uint16_t* routed_values, const float* routing_weights,
    const int64_t* sorted_lanes, const float* gate_logits,
    uint16_t* output) {
  constexpr int K = 512;
  constexpr int N = 2048;
  const int tid = threadIdx.x;
  __shared__ float totals[ROWS * 8];
  __shared__ int inverse[32];
  if (tid < ROWS * 8) inverse[sorted_lanes[tid]] = tid;
  gguf_k_pack8_rows_block<float, float, 8, ROWS, true>(
      x, weight, nullptr, K, N, blockIdx.x, totals);
  __syncthreads();
  if (tid < ROWS * 8) {
    const int token = tid >> 3;
    const int col = blockIdx.x * 8 + (tid & 7);
    const int offset = token * N + col;
    const float gate = 1.0f / (1.0f + expf(-gate_logits[token]));
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int row = inverse[token * 8 + k];
      sum = fmaf(bf16_bits_to_float(routed_values[row * N + col]),
                 routing_weights[row], sum);
    }
    const float routed = round_to_bf16_float(sum);
    const float rounded = round_to_bf16_float(totals[tid]);
    output[offset] = float_to_bf16_bits(routed + gate * rounded);
  }
}

// The narrow shared expert uses the same K traversal and wave sum order as
// pack8 above. Pair two gate columns with their up columns before SiLU.
template <int ROWS>
__global__ __launch_bounds__((ROWS == 1 ? 256 : 128), 2) void q8_shared_verify_gate_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ gate,
    const uint8_t* __restrict__ up, float* __restrict__ output,
    const float* __restrict__ scalar, float* __restrict__ logits) {
  constexpr int K = 2048, N = 512;
  // Match the single-row pack8 reduction tree, not the narrower verifier's.
  constexpr int threads = ROWS == 1 ? 256 : 128;
  if (blockIdx.x >= N / 2) {
    // Reproduce the 256-thread dense projection's first reduction level
    // locally, then use its tree order for the remaining 128 partials.
    const int row = blockIdx.x - N / 2;
    const int tid = threadIdx.x;
    float lo = 0.0f, hi = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k = tid * 8 + j;
      lo = fmaf(x[row * K + k], scalar[k], lo);
      if constexpr (threads == 128)
        hi = fmaf(x[row * K + k + K / 2], scalar[k + K / 2], hi);
    }
    __shared__ float partial[threads];
    partial[tid] = threads == 128 ? lo + hi : lo;
    __syncthreads();
    for (int stride = threads / 2; stride; stride >>= 1) {
      if (tid < stride) partial[tid] += partial[tid + stride];
      __syncthreads();
    }
    if (tid == 0) logits[row] = partial[0];
    return;
  }
  constexpr int row_bytes = K / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
  const int tid = threadIdx.x, col = blockIdx.x * 2;
  float acc[ROWS][4] = {};
  for (int k = tid; k < K; k += threads) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto* w = (j < 2 ? gate : up) + (col + j % 2) * row_bytes;
      const float v = q8_0_weight(w, k);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) acc[r][j] += x[r * K + k] * v;
    }
  }
  h7c_reduce_wave_accumulators_dpp<ROWS, 4>(acc);
  __shared__ float sums[threads / 32][ROWS][4];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int j = 0; j < 4; ++j) sums[tid / 32][r][j] = acc[r][j];
    }
  }
  __syncthreads();
  if (tid < 2 * ROWS) {
    const int r = tid / 2, c = tid % 2;
    float a = 0.0f, b = 0.0f;
#pragma unroll
    for (int i = 0; i < threads / 32; ++i) {
      a += sums[i][r][c];
      b += sums[i][r][2 + c];
    }
    output[r * N + col + c] = a / (1.0f + expf(-a)) * b;
  }
}

// ---- Qwen4Exp decode-shaped hyper-connection read ------------------------
//
// At one row the read chain is six launches: grouped norm, the pack8 down
// GEMV, scaled SiLU, the pack8 up GEMV, the four-column inject GEMV and the
// sigmoid gated mean. The two kernels below fold the SiLU and the inject GEMV
// into the down launch and the gated mean into the up launch, so the chain is
// three launches (the grouped norm stays its own) and the gate logits are
// never stored:
//
//   qwen4_exp_gr_down_pack8_decode: blocks 0..n-1 are the pack8 GEMV over the
//     normalized plane with the scaled SiLU applied to their eight outputs;
//     one extra block computes the inject logits in the scalar GEMV's order.
//   qwen4_exp_gr_up_mean_pack8_decode: a block's eight pack8 rows are two
//     hidden columns of each of the four branches, so its eight sums are the
//     gate logits of two outputs, which thread 0 folds through the sigmoid
//     gated mean.
//
// Thread partition, per-thread accumulation and reduction are those of
// gguf_k_pack8_prefill_out_kernel at the same block size, so the outputs are
// the bits of the six-launch chain. (A variant that also rebuilt the norm in
// every block's LDS, for two launches, was bit-identical and 1.4% slower end
// to end: 41 blocks each redo the norm.)
__launch_bounds__(256, 2)
__global__ void qwen4_exp_gr_down_pack8_decode_kernel(
    const float* __restrict__ normalized,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ inject_weight,
    float* __restrict__ low_rank_out,
    float* __restrict__ inject_out,
    int width,
    int low_rank,
    float silu_scale) {
  const int tid = threadIdx.x;
  const int64_t row = blockIdx.y;
  const float* __restrict__ x_row = normalized + row * width;
  const int out_pack = blockIdx.x;
  if (out_pack >= (low_rank >> 3)) {
    // Inject logits: thread t owns k = 8 t + 2048 j, eight sequential FMAs
    // per step, then the 256-wide halving tree (dense_gemv_out_kernel).
    __shared__ float sdata[4][256];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (inject_weight != nullptr) {
      const int main_end = (width / 2048) * 2048;
      for (int k_base = tid * 8; k_base < main_end; k_base += 2048) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float xv = x_row[k_base + j];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            acc[b] = fmaf(xv, inject_weight[static_cast<int64_t>(b) * width + k_base + j], acc[b]);
          }
        }
      }
      for (int k = main_end + tid; k < width; k += 256) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          acc[b] = fmaf(x_row[k], inject_weight[static_cast<int64_t>(b) * width + k], acc[b]);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) sdata[b][tid] = acc[b];
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
#pragma unroll
        for (int b = 0; b < 4; ++b) sdata[b][tid] += sdata[b][tid + stride];
      }
      __syncthreads();
    }
    if (tid < 4) {
      inject_out[row * 4 + tid] = sdata[tid][0];
    }
    return;
  }

  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(8, width);
  const uint8_t* __restrict__ w0 = qweight + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 = qweight + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 = qweight + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 = qweight + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 = qweight + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 = qweight + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 = qweight + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 = qweight + static_cast<int64_t>(out_col + 7) * row_bytes;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int k = tid; k < width; k += blockDim.x) {
    const float xv = x_row[k];
    acc0 += xv * q8_0_weight(w0, k);
    acc1 += xv * q8_0_weight(w1, k);
    acc2 += xv * q8_0_weight(w2, k);
    acc3 += xv * q8_0_weight(w3, k);
    acc4 += xv * q8_0_weight(w4, k);
    acc5 += xv * q8_0_weight(w5, k);
    acc6 += xv * q8_0_weight(w6, k);
    acc7 += xv * q8_0_weight(w7, k);
  }
  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const float sums[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    const int64_t out_base = row * low_rank + out_col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = sums[i] * silu_scale;
      low_rank_out[out_base + i] = value / (1.0f + expf(-value));
    }
  }
}

__launch_bounds__(128, 2)
__global__ void qwen4_exp_gr_up_mean_pack8_decode_kernel(
    const float* __restrict__ low_rank_in,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ normalized,
    float* __restrict__ mixed,
    int hidden,
    int low_rank) {
  const int tid = threadIdx.x;
  const int64_t row = blockIdx.y;
  const int c0 = blockIdx.x * 2;
  const int row_bytes = gguf_k_row_bytes(8, low_rank);
  const float* __restrict__ x_row = low_rank_in + row * low_rank;
  // Accumulator 2 b + i is branch b, column c0 + i.
  const uint8_t* __restrict__ w0 = qweight + (static_cast<int64_t>(0) * hidden + c0) * row_bytes;
  const uint8_t* __restrict__ w1 = w0 + row_bytes;
  const uint8_t* __restrict__ w2 = qweight + (static_cast<int64_t>(1) * hidden + c0) * row_bytes;
  const uint8_t* __restrict__ w3 = w2 + row_bytes;
  const uint8_t* __restrict__ w4 = qweight + (static_cast<int64_t>(2) * hidden + c0) * row_bytes;
  const uint8_t* __restrict__ w5 = w4 + row_bytes;
  const uint8_t* __restrict__ w6 = qweight + (static_cast<int64_t>(3) * hidden + c0) * row_bytes;
  const uint8_t* __restrict__ w7 = w6 + row_bytes;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int k = tid; k < low_rank; k += blockDim.x) {
    const float xv = x_row[k];
    acc0 += xv * q8_0_weight(w0, k);
    acc1 += xv * q8_0_weight(w1, k);
    acc2 += xv * q8_0_weight(w2, k);
    acc3 += xv * q8_0_weight(w3, k);
    acc4 += xv * q8_0_weight(w4, k);
    acc5 += xv * q8_0_weight(w5, k);
    acc6 += xv * q8_0_weight(w6, k);
    acc7 += xv * q8_0_weight(w7, k);
  }
  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const float logits[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    const int64_t base = row * 4 * hidden;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int column = c0 + i;
      float value = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float gate = 1.0f / (1.0f + expf(-logits[2 * b + i]));
        value += normalized[base + static_cast<int64_t>(b) * hidden + column] * gate;
      }
      mixed[row * hidden + column] = value / 4.0f;
    }
  }
}

// Rank-256 GR down and inject in one launch per row grid. Each physical lane
// owns two logical lanes so both outputs keep the pack8 parent's FMA order.
__global__ __launch_bounds__(128, 2) void qwen4_exp_gr_down_k256_col2_dpp_decode_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ weight,
    const float* __restrict__ inject_weight, float* __restrict__ low_rank_out,
    float* __restrict__ inject_out) {
  constexpr int K = 8192;
  x += blockIdx.y * K;
  low_rank_out += blockIdx.y * 256;
  inject_out += blockIdx.y * 4;
  constexpr int row_bytes = K / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
  const int tid = threadIdx.x;
  if (blockIdx.x == 128) {
    __shared__ float partial[4][256];
#pragma unroll
    for (int group = 0; group < 2; ++group) {
      const int logical = tid + group * 128;
      float acc[4] = {};
      if (inject_weight) {
        for (int base = logical * 8; base < K; base += 2048) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = x[base + j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              acc[b] = fmaf(v, inject_weight[b * K + base + j], acc[b]);
            }
          }
        }
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) partial[b][logical] = acc[b];
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
#pragma unroll
        for (int b = 0; b < 4; ++b) partial[b][tid] += partial[b][tid + stride];
      }
      __syncthreads();
    }
    if (tid < 4) inject_out[tid] = partial[tid][0];
    return;
  }
  const int col = blockIdx.x * 2;
  const auto* w = weight + col * row_bytes;
  float acc[2][2] = {};
  for (int base = 0; base < K; base += 256) {
#pragma unroll
    for (int group = 0; group < 2; ++group) {
      const int k = base + group * 128 + tid;
      const float v = x[k];
#pragma unroll
      for (int c = 0; c < 2; ++c) acc[group][c] += v * q8_0_weight(w + c * row_bytes, k);
    }
  }
  h7c_reduce_wave_accumulators_dpp<2, 2>(acc);
  __shared__ float wave[8][2];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int group = 0; group < 2; ++group) {
#pragma unroll
      for (int c = 0; c < 2; ++c) wave[group * 4 + tid / 32][c] = acc[group][c];
    }
  }
  __syncthreads();
  if (tid == 0) {
    float total[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
      for (int c = 0; c < 2; ++c) total[c] += wave[i][c];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float v = total[c] * 0.25f;
      low_rank_out[col + c] = v / (1.0f + expf(-v));
    }
  }
}

// Shared-row form: dequantize each down weight once and apply it to every row.
// Per-row k order, DPP wave tree and eight-wave sum order match the single-row
// kernel above, including the fused inject-logit branch.
template <int ROWS>
__global__ __launch_bounds__(128, 2) void qwen4_exp_gr_down_k256_col2_dpp_shared_rows_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ weight,
    const float* __restrict__ inject_weight, float* __restrict__ low_rank_out,
    float* __restrict__ inject_out) {
  constexpr int K = 8192;
  constexpr int row_bytes = K / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
  const int tid = threadIdx.x;
  if (blockIdx.x == 256) {
    __shared__ float partial[ROWS][4][256];
#pragma unroll
    for (int group = 0; group < 2; ++group) {
      const int logical = tid + group * 128;
      float acc[ROWS][4] = {};
      if (inject_weight) {
        for (int base = logical * 8; base < K; base += 2048) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int k = base + j;
            float wv[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) wv[b] = inject_weight[b * K + k];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
              const float v = x[r * K + k];
#pragma unroll
              for (int b = 0; b < 4; ++b) acc[r][b] = fmaf(v, wv[b], acc[r][b]);
            }
          }
        }
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int b = 0; b < 4; ++b) partial[r][b][logical] = acc[r][b];
      }
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            partial[r][b][tid] += partial[r][b][tid + stride];
          }
        }
      }
      __syncthreads();
    }
    if (tid < 4) {
#pragma unroll
      for (int r = 0; r < ROWS; ++r) inject_out[r * 4 + tid] = partial[r][tid][0];
    }
    return;
  }
  const int col = blockIdx.x;
  const auto* w = weight + col * row_bytes;
  float acc[ROWS][2][1] = {};
  for (int base = 0; base < K; base += 256) {
#pragma unroll
    for (int group = 0; group < 2; ++group) {
      const int k = base + group * 128 + tid;
      const float wv = q8_0_weight(w, k);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float v = x[r * K + k];
        acc[r][group][0] += v * wv;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    h7c_reduce_wave_accumulators_dpp<2, 1>(acc[r]);
  }
  __shared__ float wave[ROWS][8][1];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int group = 0; group < 2; ++group) {
        wave[r][group * 4 + tid / 32][0] = acc[r][group][0];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float total = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) total += wave[r][i][0];
      const float v = total * 0.25f;
      low_rank_out[r * 256 + col] = v / (1.0f + expf(-v));
    }
  }
}

// One workgroup produces two hidden columns across four branches of one row.
// Keep the parent's logical waves and their serial publication order; DPP
// uses the same in-wave 16, 8, 4, 2, 1 addition tree.
__global__ __launch_bounds__(128, 2) void qwen4_exp_gr_up_mean_k256_dpp_decode_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ weight,
    const float* __restrict__ normalized, float* __restrict__ output) {
  constexpr int K = 256;
  constexpr int N = 2048;
  x += blockIdx.y * K;
  normalized += blockIdx.y * 4 * N;
  output += blockIdx.y * N;
  constexpr int row_bytes = K / 32 * 34;
  const int col = blockIdx.x * 2;
  float acc[1][8] = {};
#pragma unroll
  for (int base = 0; base < K; base += 128) {
    const int k = base + threadIdx.x;
    const float v = x[k];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        acc[0][2 * b + c] += v * q8_0_weight(weight + (b * N + col + c) * row_bytes, k);
      }
    }
  }
  h7c_reduce_wave_accumulators_dpp<1, 8>(acc);
  const int tid = threadIdx.x;
  __shared__ float wave[4][8];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) wave[tid / 32][i] = acc[0][i];
  }
  __syncthreads();
  if (tid == 0) {
    float total[8] = {};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (int i = 0; i < 8; ++i) total[i] += wave[w][i];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float v = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float gate = 1.0f / (1.0f + expf(-total[2 * b + c]));
        v += normalized[b * N + col + c] * gate;
      }
      output[col + c] = v / 4.0f;
    }
  }
}

// Narrow verifier: dequantize each weight once for the whole block of rows.
// Each (row, column) has its own final writer, preserving both the ordered
// four-wave sum and the branch order of the one-row kernel above.
template <int ROWS>
__global__ __launch_bounds__(128, 2) void gr_up_mean_k256_shared_rows_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ weight,
    const float* __restrict__ normalized, float* __restrict__ output) {
  constexpr int K = 256, N = 2048;
  constexpr int row_bytes = K / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
  const int tid = threadIdx.x, col = blockIdx.x * 2;
  float acc[ROWS][8] = {};
#pragma unroll
  for (int k = tid; k < K; k += 128) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = q8_0_weight(weight + (j / 2 * N + col + j % 2) * row_bytes, k);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) acc[r][j] += x[r * K + k] * w;
    }
  }
  h7c_reduce_wave_accumulators_dpp<ROWS, 8>(acc);
  __shared__ float wave[4][ROWS][8];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int j = 0; j < 8; ++j) wave[tid / 32][r][j] = acc[r][j];
    }
  }
  __syncthreads();
  if (tid < ROWS * 2) {
    const int r = tid / 2, c = tid % 2;
    float sum = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      float total = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) total += wave[i][r][2 * b + c];
      const float gate = 1.0f / (1.0f + expf(-total));
      sum += normalized[(r * 4 + b) * N + col + c] * gate;
    }
    output[r * N + col + c] = sum / 4.0f;
  }
}

// Fused GR decode: write+norm, down+inject, and up+gated-mean in one
// persistent launch. Two software grid barriers separate the stages; the
// caller supplies 256 zeroed bytes with the arrival counter at barrier[0] and
// the generation word 64 bytes away at barrier[16]. The block helpers preserve
// the standalone kernels' exact arithmetic: the 128-thread write+norm
// reproduces the 256-thread reduction tree by combining logical lanes tid and
// tid+128 first, matching its stride-128 addition. Inject logits are one
// (row, branch) task per block so they hide under the down columns, and the
// down loop uses unroll 4 with wave-scale loads to keep eight blocks per CU.
template <typename BlockT>
__device__ __forceinline__ void gr_fused_write_norm_group(
    const uint16_t* __restrict__ residual, const BlockT* __restrict__ block,
    const float* __restrict__ logits, uint16_t* __restrict__ next,
    const float* __restrict__ weight, float* __restrict__ normalized,
    float eps, int group, int tid) {
  const int branch = group % 4;
  const int row = group / 4;
  const float scatter = 2.0f / (1.0f + expf(-logits[group] * 0.25f));
  float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col0 = tid + i * 256;
    const int index0 = group * 2048 + col0;
    const BlockT input0 = block[row * 2048 + col0];
    float value0;
    if constexpr (sizeof(BlockT) == 2) value0 = bf16_bits_to_float(input0);
    else value0 = input0;
    const uint16_t rounded0 = float_to_bf16_bits(
        bf16_bits_to_float(residual[index0]) + scatter * value0);
    next[index0] = rounded0;
    const float stored0 = bf16_bits_to_float(rounded0);
    sum0 += stored0 * stored0;

    const int col1 = tid + 128 + i * 256;
    const int index1 = group * 2048 + col1;
    const BlockT input1 = block[row * 2048 + col1];
    float value1;
    if constexpr (sizeof(BlockT) == 2) value1 = bf16_bits_to_float(input1);
    else value1 = input1;
    const uint16_t rounded1 = float_to_bf16_bits(
        bf16_bits_to_float(residual[index1]) + scatter * value1);
    next[index1] = rounded1;
    const float stored1 = bf16_bits_to_float(rounded1);
    sum1 += stored1 * stored1;
  }
  __shared__ float partial[128];
  partial[tid] = sum0 + sum1;
  __syncthreads();
  for (int stride = 64; stride; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(partial[0] / 2048.0f + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col0 = tid + i * 256;
    const int index0 = group * 2048 + col0;
    normalized[index0] = bf16_bits_to_float(next[index0]) * inv *
        weight[branch * 2048 + col0];
    const int col1 = tid + 128 + i * 256;
    const int index1 = group * 2048 + col1;
    normalized[index1] = bf16_bits_to_float(next[index1]) * inv *
        weight[branch * 2048 + col1];
  }
  __syncthreads();
}

template <int ROWS>
__device__ __forceinline__ void gr_fused_down_column(
    const float* __restrict__ x, const uint8_t* __restrict__ weight,
    float* __restrict__ low_rank_out, int col, int tid) {
  constexpr int K = 8192;
  constexpr int row_bytes = K / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
  const auto* w = weight + col * row_bytes;
  float acc[ROWS][2][1] = {};
#pragma unroll 4
  for (int base = 0; base < K; base += 256) {
#pragma unroll
    for (int group = 0; group < 2; ++group) {
      const int k = base + group * 128 + tid;
      const float wv = q8_0_weight_wave_scale(w, k);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float v = x[r * K + k];
        acc[r][group][0] += v * wv;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    h7c_reduce_wave_accumulators_dpp<2, 1>(acc[r]);
  }
  __shared__ float wave[ROWS][8][1];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int group = 0; group < 2; ++group) {
        wave[r][group * 4 + tid / 32][0] = acc[r][group][0];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float total = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) total += wave[r][i][0];
      const float v = total * 0.25f;
      low_rank_out[r * 256 + col] = v / (1.0f + expf(-v));
    }
  }
  __syncthreads();
}

template <int ROWS>
__device__ __forceinline__ void gr_fused_inject_one(
    const float* __restrict__ x, const float* __restrict__ inject_weight,
    float* __restrict__ inject_out, int rb, int tid) {
  constexpr int K = 8192;
  __shared__ float partial[128];
  const int r = rb >> 2;
  const int b = rb & 3;
  float acc0 = 0.0f, acc1 = 0.0f;
  if (inject_weight) {
    const float* __restrict__ xrow = x + r * K;
    const float* __restrict__ w = inject_weight + b * K;
    for (int base = tid * 8; base < K; base += 2048) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int k = base + j;
        acc0 = fmaf(xrow[k], w[k], acc0);
      }
    }
    for (int base = (tid + 128) * 8; base < K; base += 2048) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int k = base + j;
        acc1 = fmaf(xrow[k], w[k], acc1);
      }
    }
  }
  partial[tid] = acc0 + acc1;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) inject_out[r * 4 + b] = partial[0];
  __syncthreads();
}

template <int ROWS>
__device__ __forceinline__ void gr_fused_up_tile(
    const float* __restrict__ x, const uint8_t* __restrict__ weight,
    const float* __restrict__ normalized, float* __restrict__ output,
    int col, int tid) {
  constexpr int K = 256, N = 2048;
  constexpr int row_bytes = K / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
  float acc[ROWS][8] = {};
#pragma unroll
  for (int k = tid; k < K; k += 128) {
    float xv[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) xv[r] = x[r * K + k];
#pragma unroll
    for (int branch_col = 0; branch_col < 8; ++branch_col) {
      const float w = q8_0_weight_wave_scale(
          weight + (branch_col / 2 * N + col + branch_col % 2) * row_bytes, k);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) acc[r][branch_col] += xv[r] * w;
    }
  }
  h7c_reduce_wave_accumulators_dpp<ROWS, 8>(acc);
  __shared__ float wave[4][ROWS][8];
  if ((tid & 31) == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int j = 0; j < 8; ++j) wave[tid / 32][r][j] = acc[r][j];
    }
  }
  __syncthreads();
  if (tid < ROWS * 2) {
    const int r = tid / 2, c = tid % 2;
    float sum = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      float total = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) total += wave[i][r][2 * b + c];
      const float gate = 1.0f / (1.0f + expf(-total));
      sum += normalized[(r * 4 + b) * N + col + c] * gate;
    }
    output[r * N + col + c] = sum / 4.0f;
  }
  __syncthreads();
}

__device__ __forceinline__ void gr_fused_grid_barrier(
    unsigned int* barrier, unsigned int& gen) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int prior = __hip_atomic_fetch_add(
        &barrier[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (prior + 1u == gridDim.x) {
      (void)__hip_atomic_load(&barrier[0], __ATOMIC_ACQUIRE,
                              __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(&barrier[0], 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(&barrier[16], gen + 1u, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while (__hip_atomic_load(&barrier[16], __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT) == gen) {
#if defined(__gfx1100__) || defined(__gfx1151__)
        __builtin_amdgcn_s_sleep(1);
#endif
      }
      (void)__hip_atomic_load(&barrier[16], __ATOMIC_ACQUIRE,
                              __HIP_MEMORY_SCOPE_AGENT);
    }
    gen += 1u;
  }
  __syncthreads();
}

template <int ROWS, typename BlockT>
__global__ __launch_bounds__(128, 2)
void qwen4_exp_gr_decode_fused_kernel(
    const uint16_t* __restrict__ residual, const BlockT* __restrict__ block,
    const float* __restrict__ logits, uint16_t* __restrict__ next,
    const float* __restrict__ norm_weight, float* __restrict__ normalized,
    float eps, const uint8_t* __restrict__ down_weight,
    const float* __restrict__ inject_weight, float* __restrict__ low_rank_out,
    float* __restrict__ inject_out, const uint8_t* __restrict__ up_weight,
    float* __restrict__ mixed_out, unsigned int* __restrict__ barrier) {
  const int tid = threadIdx.x;
  unsigned int gen = 0;
  if (tid == 0) gen = __hip_atomic_load(&barrier[16], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  for (int group = blockIdx.x; group < 4 * ROWS; group += gridDim.x) {
    gr_fused_write_norm_group<BlockT>(
        residual, block, logits, next, norm_weight, normalized, eps, group, tid);
  }
  gr_fused_grid_barrier(barrier, gen);
  for (int task = blockIdx.x; task < 256 + ROWS * 4; task += gridDim.x) {
    if (task < 256) {
      gr_fused_down_column<ROWS>(
          normalized, down_weight, low_rank_out, task, tid);
    } else {
      gr_fused_inject_one<ROWS>(
          normalized, inject_weight, inject_out, task - 256, tid);
    }
  }
  gr_fused_grid_barrier(barrier, gen);
  for (int tile = blockIdx.x; tile < 1024; tile += gridDim.x) {
    gr_fused_up_tile<ROWS>(
        low_rank_out, up_weight, normalized, mixed_out, tile * 2, tid);
  }
}

// Decode-only raw-Q6 projection pair. One flattened output-pack range covers
// equal-width K/V and Laguna layer-47's unequal query/gate without idle blocks;
// every workgroup preserves the established pack8 singleton's K traversal,
// reduction tree, and F32 store.
template <typename scalar_t, typename out_t>
__launch_bounds__(256, 2)
__global__ void gguf_q6_k_pair_pack8_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int rows,
    int in_features,
    int out_features_a,
    int out_features_b) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int packs_a = out_features_a >> 3;
  const int flat_pack = blockIdx.x;
  const bool projection_b = flat_pack >= packs_a;
  const int out_pack = projection_b ? flat_pack - packs_a : flat_pack;
  const int out_features = projection_b ? out_features_b : out_features_a;
  const uint8_t* __restrict__ qweight = projection_b ? qweight_b : qweight_a;
  out_t* __restrict__ out = projection_b ? out_b : out_a;
  const int tid = threadIdx.x;
  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(6, in_features);
  const scalar_t* __restrict__ x_row =
      x + static_cast<int64_t>(row) * in_features;
  const uint8_t* __restrict__ w0 =
      qweight + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 =
      qweight + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 =
      qweight + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 =
      qweight + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 =
      qweight + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 =
      qweight + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 =
      qweight + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 =
      qweight + static_cast<int64_t>(out_col + 7) * row_bytes;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int k = tid; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
    acc0 += xv * q6_k_weight(w0, k);
    acc1 += xv * q6_k_weight(w1, k);
    acc2 += xv * q6_k_weight(w2, k);
    acc3 += xv * q6_k_weight(w3, k);
    acc4 += xv * q6_k_weight(w4, k);
    acc5 += xv * q6_k_weight(w5, k);
    acc6 += xv * q6_k_weight(w6, k);
    acc7 += xv * q6_k_weight(w7, k);
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base + 0, r0);
    store_output<out_t>(out, out_base + 1, r1);
    store_output<out_t>(out, out_base + 2, r2);
    store_output<out_t>(out, out_base + 3, r3);
    store_output<out_t>(out, out_base + 4, r4);
    store_output<out_t>(out, out_base + 5, r5);
    store_output<out_t>(out, out_base + 6, r6);
    store_output<out_t>(out, out_base + 7, r7);
  }
}

// Exact Q6_K sibling for mixed projection blocks. Cooperative metadata staging
// replaces each lane's repeated d/scale loads while preserving the retained
// local128 [t, t+128] accumulation and reduction order byte-for-byte.
template <typename scalar_t, typename out_t>
__device__ __forceinline__ void gguf_q6_k_pack8_fixed_meta_decode_out_block(
    const scalar_t* __restrict__ x_row,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int out_pack,
    int in_features,
    float* __restrict__ block_scales) {
  const int tid = threadIdx.x;
  const int out_col = out_pack << 3;
  const int blocks_per_row = in_features / QK_K;
  const int row_bytes = blocks_per_row * Q6_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_rows[8];
#pragma unroll
  for (int channel = 0; channel < 8; ++channel) {
    weight_rows[channel] =
        qweight + static_cast<int64_t>(out_col + channel) * row_bytes;
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int block_idx = 0; block_idx < blocks_per_row; ++block_idx) {
    const int meta_channel = tid >> 4;
    const int scale_index = tid & 15;
    const uint8_t* __restrict__ meta_block =
        weight_rows[meta_channel] +
        static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const float d = fp16_bytes_to_float(meta_block + 208);
    const int8_t* __restrict__ scales =
        reinterpret_cast<const int8_t*>(meta_block + 192);
    block_scales[tid] = d * static_cast<float>(scales[scale_index]);
    __syncthreads();

    const int k_base = block_idx * QK_K;
    const uint8_t* __restrict__ ql0 =
        weight_rows[0] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ ql1 =
        weight_rows[1] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ ql2 =
        weight_rows[2] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ ql3 =
        weight_rows[3] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ ql4 =
        weight_rows[4] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ ql5 =
        weight_rows[5] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ ql6 =
        weight_rows[6] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ ql7 =
        weight_rows[7] + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ qh0 = ql0 + 128;
    const uint8_t* __restrict__ qh1 = ql1 + 128;
    const uint8_t* __restrict__ qh2 = ql2 + 128;
    const uint8_t* __restrict__ qh3 = ql3 + 128;
    const uint8_t* __restrict__ qh4 = ql4 + 128;
    const uint8_t* __restrict__ qh5 = ql5 + 128;
    const uint8_t* __restrict__ qh6 = ql6 + 128;
    const uint8_t* __restrict__ qh7 = ql7 + 128;

    for (int within = tid; within < QK_K; within += blockDim.x) {
      const int group32 = within >> 5;
      const int lane = within & 31;
      const int scale = within >> 4;
      const int base64 = group32 >= 4 ? 64 : 0;
      const bool low_nibble = (group32 & 2) == 0;
      const int ql_index = base64 + (group32 & 1) * 32 + lane;
      const int qh_index = (group32 >= 4 ? 32 : 0) + lane;
      const int qh_shift = 2 * (group32 & 3);
      const float xv = scalar_to_float<scalar_t>(x_row[k_base + within]);

      const uint8_t lb0 = ql0[ql_index];
      const uint8_t lb1 = ql1[ql_index];
      const uint8_t lb2 = ql2[ql_index];
      const uint8_t lb3 = ql3[ql_index];
      const uint8_t lb4 = ql4[ql_index];
      const uint8_t lb5 = ql5[ql_index];
      const uint8_t lb6 = ql6[ql_index];
      const uint8_t lb7 = ql7[ql_index];
      const uint8_t l0 = low_nibble ? (lb0 & 0x0Fu) : (lb0 >> 4);
      const uint8_t l1 = low_nibble ? (lb1 & 0x0Fu) : (lb1 >> 4);
      const uint8_t l2 = low_nibble ? (lb2 & 0x0Fu) : (lb2 >> 4);
      const uint8_t l3 = low_nibble ? (lb3 & 0x0Fu) : (lb3 >> 4);
      const uint8_t l4 = low_nibble ? (lb4 & 0x0Fu) : (lb4 >> 4);
      const uint8_t l5 = low_nibble ? (lb5 & 0x0Fu) : (lb5 >> 4);
      const uint8_t l6 = low_nibble ? (lb6 & 0x0Fu) : (lb6 >> 4);
      const uint8_t l7 = low_nibble ? (lb7 & 0x0Fu) : (lb7 >> 4);
      const uint8_t h0 = (qh0[qh_index] >> qh_shift) & 0x03u;
      const uint8_t h1 = (qh1[qh_index] >> qh_shift) & 0x03u;
      const uint8_t h2 = (qh2[qh_index] >> qh_shift) & 0x03u;
      const uint8_t h3 = (qh3[qh_index] >> qh_shift) & 0x03u;
      const uint8_t h4 = (qh4[qh_index] >> qh_shift) & 0x03u;
      const uint8_t h5 = (qh5[qh_index] >> qh_shift) & 0x03u;
      const uint8_t h6 = (qh6[qh_index] >> qh_shift) & 0x03u;
      const uint8_t h7 = (qh7[qh_index] >> qh_shift) & 0x03u;
      const float q0 =
          static_cast<float>(static_cast<int>(l0 | (h0 << 4)) - 32);
      const float q1 =
          static_cast<float>(static_cast<int>(l1 | (h1 << 4)) - 32);
      const float q2 =
          static_cast<float>(static_cast<int>(l2 | (h2 << 4)) - 32);
      const float q3 =
          static_cast<float>(static_cast<int>(l3 | (h3 << 4)) - 32);
      const float q4 =
          static_cast<float>(static_cast<int>(l4 | (h4 << 4)) - 32);
      const float q5 =
          static_cast<float>(static_cast<int>(l5 | (h5 << 4)) - 32);
      const float q6 =
          static_cast<float>(static_cast<int>(l6 | (h6 << 4)) - 32);
      const float q7 =
          static_cast<float>(static_cast<int>(l7 | (h7 << 4)) - 32);

      acc0 = fmaf(xv, block_scales[0 * 16 + scale] * q0, acc0);
      acc1 = fmaf(xv, block_scales[1 * 16 + scale] * q1, acc1);
      acc2 = fmaf(xv, block_scales[2 * 16 + scale] * q2, acc2);
      acc3 = fmaf(xv, block_scales[3 * 16 + scale] * q3, acc3);
      acc4 = fmaf(xv, block_scales[4 * 16 + scale] * q4, acc4);
      acc5 = fmaf(xv, block_scales[5 * 16 + scale] * q5, acc5);
      acc6 = fmaf(xv, block_scales[6 * 16 + scale] * q6, acc6);
      acc7 = fmaf(xv, block_scales[7 * 16 + scale] * q7, acc7);
    }
    __syncthreads();
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    store_output<out_t>(out, out_col + 0, r0);
    store_output<out_t>(out, out_col + 1, r1);
    store_output<out_t>(out, out_col + 2, r2);
    store_output<out_t>(out, out_col + 3, r3);
    store_output<out_t>(out, out_col + 4, r4);
    store_output<out_t>(out, out_col + 5, r5);
    store_output<out_t>(out, out_col + 6, r6);
    store_output<out_t>(out, out_col + 7, r7);
  }
}

// Decode-specialized raw Q5_K pack8. The legacy generic pack8 body decodes
// d/dmin and the packed 6-bit scale/min fields independently for every K
// element and output channel. This schedule hoists those 8x8 coefficients once
// per Q5_K superblock while preserving each thread's K order and the existing
// wave/cross-wave reduction exactly.
template <typename scalar_t, typename out_t>
__device__ __forceinline__ void gguf_q5_k_pack8_decode_out_block(
    const scalar_t* __restrict__ x_row,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int row,
    int out_pack,
    int in_features,
    int out_features,
    float* __restrict__ block_scales,
    float* __restrict__ block_mins) {
  const int tid = threadIdx.x;
  const int out_col = out_pack << 3;
  const int blocks_per_row = in_features / QK_K;
  const int row_bytes = blocks_per_row * Q5_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_rows[8];
#pragma unroll
  for (int channel = 0; channel < 8; ++channel) {
    weight_rows[channel] = qweight + static_cast<int64_t>(out_col + channel) * row_bytes;
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int block_idx = 0; block_idx < blocks_per_row; ++block_idx) {
    if (tid < 64) {
      const int channel = tid >> 3;
      const int subblock = tid & 7;
      const uint8_t* __restrict__ block =
          weight_rows[channel] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
      const uint8_t* __restrict__ scales = block + 4;
      block_scales[tid] = fp16_bytes_to_float(block) *
                          static_cast<float>(q4_k_scale(scales, subblock));
      block_mins[tid] = fp16_bytes_to_float(block + 2) *
                        static_cast<float>(q4_k_min(scales, subblock));
    }
    __syncthreads();

    const int k_base = block_idx * QK_K;
    const uint8_t* __restrict__ b0 = weight_rows[0] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ b1 = weight_rows[1] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ b2 = weight_rows[2] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ b3 = weight_rows[3] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ b4 = weight_rows[4] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ b5 = weight_rows[5] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ b6 = weight_rows[6] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ b7 = weight_rows[7] + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    for (int k = tid; k < QK_K; k += blockDim.x) {
      const int subblock = k >> 5;
      const int lane = k & 31;
      const float xv = scalar_to_float<scalar_t>(x_row[k_base + k]);
      acc0 += xv * (block_scales[0 * 8 + subblock] * static_cast<float>(q5_k_quant(b0, subblock, lane)) - block_mins[0 * 8 + subblock]);
      acc1 += xv * (block_scales[1 * 8 + subblock] * static_cast<float>(q5_k_quant(b1, subblock, lane)) - block_mins[1 * 8 + subblock]);
      acc2 += xv * (block_scales[2 * 8 + subblock] * static_cast<float>(q5_k_quant(b2, subblock, lane)) - block_mins[2 * 8 + subblock]);
      acc3 += xv * (block_scales[3 * 8 + subblock] * static_cast<float>(q5_k_quant(b3, subblock, lane)) - block_mins[3 * 8 + subblock]);
      acc4 += xv * (block_scales[4 * 8 + subblock] * static_cast<float>(q5_k_quant(b4, subblock, lane)) - block_mins[4 * 8 + subblock]);
      acc5 += xv * (block_scales[5 * 8 + subblock] * static_cast<float>(q5_k_quant(b5, subblock, lane)) - block_mins[5 * 8 + subblock]);
      acc6 += xv * (block_scales[6 * 8 + subblock] * static_cast<float>(q5_k_quant(b6, subblock, lane)) - block_mins[6 * 8 + subblock]);
      acc7 += xv * (block_scales[7 * 8 + subblock] * static_cast<float>(q5_k_quant(b7, subblock, lane)) - block_mins[7 * 8 + subblock]);
    }
    __syncthreads();
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base + 0, r0);
    store_output<out_t>(out, out_base + 1, r1);
    store_output<out_t>(out, out_base + 2, r2);
    store_output<out_t>(out, out_base + 3, r3);
    store_output<out_t>(out, out_base + 4, r4);
    store_output<out_t>(out, out_base + 5, r5);
    store_output<out_t>(out, out_base + 6, r6);
    store_output<out_t>(out, out_base + 7, r7);
  }
}

template <typename scalar_t, typename out_t>
__launch_bounds__(128, 4)
__global__ void gguf_q5_k_pack8_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  __shared__ float block_scales[8 * 8];
  __shared__ float block_mins[8 * 8];
  gguf_q5_k_pack8_decode_out_block(
      x + static_cast<int64_t>(row) * in_features,
      qweight,
      out,
      row,
      blockIdx.x,
      in_features,
      out_features,
      block_scales,
      block_mins);
}

// Decode-specialized raw Q5_K wave32x2. One native wave owns two adjacent
// outputs while each physical lane reconstructs the four logical local128
// threads used by gguf_q5_k_pack8_decode_out_block. The four accumulator
// groups therefore preserve every baseline [t, t+128] K sequence and the
// final logical-wave 0..3 addition order without LDS or block barriers.
template <typename scalar_t, typename out_t>
__device__ __forceinline__ void gguf_q5_k_wave32x2_decode_out_block(
    const scalar_t* __restrict__ x_row,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int row,
    int out_pair,
    int in_features,
    int out_features) {
  const int lane = threadIdx.x;
  const int out_col = out_pair << 1;
  const int blocks_per_row = in_features / QK_K;
  const int row_bytes = blocks_per_row * Q5_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_row0 =
      qweight + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* __restrict__ weight_row1 = weight_row0 + row_bytes;

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  for (int block_idx = 0; block_idx < blocks_per_row; ++block_idx) {
    const uint8_t* __restrict__ block0 =
        weight_row0 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ block1 =
        weight_row1 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;

    float lane_scale = 0.0f;
    float lane_min = 0.0f;
    if (lane < 16) {
      const bool second_output = lane >= 8;
      const int subblock = lane & 7;
      const uint8_t* __restrict__ block = second_output ? block1 : block0;
      const uint8_t* __restrict__ scales = block + 4;
      lane_scale = fp16_bytes_to_float(block) *
                   static_cast<float>(q4_k_scale(scales, subblock));
      lane_min = fp16_bytes_to_float(block + 2) *
                 static_cast<float>(q4_k_min(scales, subblock));
    }

    const int k_base = block_idx * QK_K;
#define GGUF_Q5_K_WAVE32X2_GROUP(GROUP, ACC0, ACC1) \
    { \
      constexpr int subblock0 = GROUP; \
      constexpr int subblock1 = GROUP + 4; \
      const float scale0_0 = __shfl(lane_scale, subblock0, 32); \
      const float min0_0 = __shfl(lane_min, subblock0, 32); \
      const float scale0_1 = __shfl(lane_scale, 8 + subblock0, 32); \
      const float min0_1 = __shfl(lane_min, 8 + subblock0, 32); \
      const int k0 = lane + 32 * GROUP; \
      const float x0 = scalar_to_float<scalar_t>(x_row[k_base + k0]); \
      ACC0 += x0 * (scale0_0 * static_cast<float>(q5_k_quant(block0, subblock0, lane)) - min0_0); \
      ACC1 += x0 * (scale0_1 * static_cast<float>(q5_k_quant(block1, subblock0, lane)) - min0_1); \
      const float scale1_0 = __shfl(lane_scale, subblock1, 32); \
      const float min1_0 = __shfl(lane_min, subblock1, 32); \
      const float scale1_1 = __shfl(lane_scale, 8 + subblock1, 32); \
      const float min1_1 = __shfl(lane_min, 8 + subblock1, 32); \
      const int k1 = k0 + 128; \
      const float x1 = scalar_to_float<scalar_t>(x_row[k_base + k1]); \
      ACC0 += x1 * (scale1_0 * static_cast<float>(q5_k_quant(block0, subblock1, lane)) - min1_0); \
      ACC1 += x1 * (scale1_1 * static_cast<float>(q5_k_quant(block1, subblock1, lane)) - min1_1); \
    }
    GGUF_Q5_K_WAVE32X2_GROUP(0, acc00, acc10);
    GGUF_Q5_K_WAVE32X2_GROUP(1, acc01, acc11);
    GGUF_Q5_K_WAVE32X2_GROUP(2, acc02, acc12);
    GGUF_Q5_K_WAVE32X2_GROUP(3, acc03, acc13);
#undef GGUF_Q5_K_WAVE32X2_GROUP
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc00 += __shfl_down(acc00, offset);
    acc01 += __shfl_down(acc01, offset);
    acc02 += __shfl_down(acc02, offset);
    acc03 += __shfl_down(acc03, offset);
    acc10 += __shfl_down(acc10, offset);
    acc11 += __shfl_down(acc11, offset);
    acc12 += __shfl_down(acc12, offset);
    acc13 += __shfl_down(acc13, offset);
  }
  if (lane == 0) {
    float total0 = 0.0f;
    total0 += acc00;
    total0 += acc01;
    total0 += acc02;
    total0 += acc03;
    float total1 = 0.0f;
    total1 += acc10;
    total1 += acc11;
    total1 += acc12;
    total1 += acc13;
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base, total0);
    store_output<out_t>(out, out_base + 1, total1);
  }
}

__device__ __forceinline__ uint32_t gguf_q5_k_uniform_u32(
    const uint8_t* __restrict__ ptr) {
  const uint32_t value = *reinterpret_cast<const uint32_t*>(ptr);
  return static_cast<uint32_t>(
      __builtin_amdgcn_readfirstlane(static_cast<int>(value)));
}

__device__ __forceinline__ float gguf_q5_k_fp16_bits_to_float(uint16_t bits) {
  union {
    uint16_t u16;
    half_t f16;
  } in;
  in.u16 = bits;
  return static_cast<float>(in.f16);
}

template <int INDEX>
__device__ __forceinline__ uint8_t gguf_q5_k_fixed_meta_byte(
    uint32_t word0,
    uint32_t word1,
    uint32_t word2) {
  static_assert(INDEX >= 0 && INDEX < 12, "Q5_K metadata byte index");
  const uint32_t word = INDEX < 4 ? word0 : (INDEX < 8 ? word1 : word2);
  return static_cast<uint8_t>((word >> (8 * (INDEX & 3))) & 0xFFu);
}

template <int SUBBLOCK>
__device__ __forceinline__ uint8_t gguf_q5_k_fixed_scale(
    uint32_t word0,
    uint32_t word1,
    uint32_t word2) {
  static_assert(SUBBLOCK >= 0 && SUBBLOCK < 8, "Q5_K scale subblock");
  if constexpr (SUBBLOCK < 4) {
    return gguf_q5_k_fixed_meta_byte<SUBBLOCK>(word0, word1, word2) & 0x3Fu;
  } else {
    constexpr int idx = SUBBLOCK - 4;
    return (gguf_q5_k_fixed_meta_byte<8 + idx>(word0, word1, word2) & 0x0Fu) |
           ((gguf_q5_k_fixed_meta_byte<idx>(word0, word1, word2) >> 2) & 0x30u);
  }
}

template <int SUBBLOCK>
__device__ __forceinline__ uint8_t gguf_q5_k_fixed_min(
    uint32_t word0,
    uint32_t word1,
    uint32_t word2) {
  static_assert(SUBBLOCK >= 0 && SUBBLOCK < 8, "Q5_K min subblock");
  if constexpr (SUBBLOCK < 4) {
    return gguf_q5_k_fixed_meta_byte<4 + SUBBLOCK>(word0, word1, word2) & 0x3Fu;
  } else {
    constexpr int idx = SUBBLOCK - 4;
    return (gguf_q5_k_fixed_meta_byte<8 + idx>(word0, word1, word2) >> 4) |
           ((gguf_q5_k_fixed_meta_byte<4 + idx>(word0, word1, word2) >> 2) & 0x30u);
  }
}

// Exact D12 sibling that reads each fixed-address d/dmin/scale/min metadata
// word wave-uniformly. The eight accumulator chains, their K order, the four
// independent shuffle reductions, and the final group additions are unchanged.
// This candidate removes only the retained lane-distributed coefficient
// publication exchanges; raw weights and c=1 output-pair ownership are intact.
template <typename scalar_t, typename out_t>
__device__ __forceinline__ void gguf_q5_k_wave32x2_fixed_meta_decode_out_block(
    const scalar_t* __restrict__ x_row,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int row,
    int out_pair,
    int in_features,
    int out_features) {
  const int lane = threadIdx.x & 31;
  const int out_col = out_pair << 1;
  const int blocks_per_row = in_features / QK_K;
  const int row_bytes = blocks_per_row * Q5_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_row0 =
      qweight + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* __restrict__ weight_row1 = weight_row0 + row_bytes;

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  for (int block_idx = 0; block_idx < blocks_per_row; ++block_idx) {
    const uint8_t* __restrict__ block0 =
        weight_row0 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ block1 =
        weight_row1 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;

    const uint32_t meta0_head = gguf_q5_k_uniform_u32(block0);
    const uint32_t meta0_word0 = gguf_q5_k_uniform_u32(block0 + 4);
    const uint32_t meta0_word1 = gguf_q5_k_uniform_u32(block0 + 8);
    const uint32_t meta0_word2 = gguf_q5_k_uniform_u32(block0 + 12);
    const uint32_t meta1_head = gguf_q5_k_uniform_u32(block1);
    const uint32_t meta1_word0 = gguf_q5_k_uniform_u32(block1 + 4);
    const uint32_t meta1_word1 = gguf_q5_k_uniform_u32(block1 + 8);
    const uint32_t meta1_word2 = gguf_q5_k_uniform_u32(block1 + 12);
    const float d0 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta0_head));
    const float dmin0 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta0_head >> 16));
    const float d1 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta1_head));
    const float dmin1 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta1_head >> 16));

    const int k_base = block_idx * QK_K;
#define GGUF_Q5_K_WAVE32X2_FIXED_META_GROUP(GROUP, ACC0, ACC1) \
    { \
      constexpr int subblock0 = GROUP; \
      constexpr int subblock1 = GROUP + 4; \
      const float scale0_0 = d0 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock0>(meta0_word0, meta0_word1, meta0_word2)); \
      const float min0_0 = dmin0 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock0>(meta0_word0, meta0_word1, meta0_word2)); \
      const float scale0_1 = d1 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock0>(meta1_word0, meta1_word1, meta1_word2)); \
      const float min0_1 = dmin1 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock0>(meta1_word0, meta1_word1, meta1_word2)); \
      const int k0 = lane + 32 * GROUP; \
      const float x0 = scalar_to_float<scalar_t>(x_row[k_base + k0]); \
      ACC0 += x0 * (scale0_0 * static_cast<float>(q5_k_quant(block0, subblock0, lane)) - min0_0); \
      ACC1 += x0 * (scale0_1 * static_cast<float>(q5_k_quant(block1, subblock0, lane)) - min0_1); \
      const float scale1_0 = d0 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock1>(meta0_word0, meta0_word1, meta0_word2)); \
      const float min1_0 = dmin0 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock1>(meta0_word0, meta0_word1, meta0_word2)); \
      const float scale1_1 = d1 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock1>(meta1_word0, meta1_word1, meta1_word2)); \
      const float min1_1 = dmin1 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock1>(meta1_word0, meta1_word1, meta1_word2)); \
      const int k1 = k0 + 128; \
      const float x1 = scalar_to_float<scalar_t>(x_row[k_base + k1]); \
      ACC0 += x1 * (scale1_0 * static_cast<float>(q5_k_quant(block0, subblock1, lane)) - min1_0); \
      ACC1 += x1 * (scale1_1 * static_cast<float>(q5_k_quant(block1, subblock1, lane)) - min1_1); \
    }
    GGUF_Q5_K_WAVE32X2_FIXED_META_GROUP(0, acc00, acc10);
    GGUF_Q5_K_WAVE32X2_FIXED_META_GROUP(1, acc01, acc11);
    GGUF_Q5_K_WAVE32X2_FIXED_META_GROUP(2, acc02, acc12);
    GGUF_Q5_K_WAVE32X2_FIXED_META_GROUP(3, acc03, acc13);
#undef GGUF_Q5_K_WAVE32X2_FIXED_META_GROUP
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc00 += __shfl_down(acc00, offset);
    acc01 += __shfl_down(acc01, offset);
    acc02 += __shfl_down(acc02, offset);
    acc03 += __shfl_down(acc03, offset);
    acc10 += __shfl_down(acc10, offset);
    acc11 += __shfl_down(acc11, offset);
    acc12 += __shfl_down(acc12, offset);
    acc13 += __shfl_down(acc13, offset);
  }
  if (lane == 0) {
    float total0 = 0.0f;
    total0 += acc00;
    total0 += acc01;
    total0 += acc02;
    total0 += acc03;
    float total1 = 0.0f;
    total1 += acc10;
    total1 += acc11;
    total1 += acc12;
    total1 += acc13;
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base, total0);
    store_output<out_t>(out, out_base + 1, total1);
  }
}

// Exact paired-output SWAR sibling. The two output rows keep their original
// independent FP32 arithmetic while Q5 nibble/high-bit reconstruction shares
// integer operations across the low/high bytes of one VGPR.
__device__ __forceinline__ uint32_t gguf_q5_k_swar_pair_u8(
    const uint8_t* __restrict__ row0,
    const uint8_t* __restrict__ row1,
    int offset) {
  return static_cast<uint32_t>(row0[offset]) |
         (static_cast<uint32_t>(row1[offset]) << 8);
}

template <int SUBBLOCK>
__device__ __forceinline__ uint32_t gguf_q5_k_swar_quant_pair(
    uint32_t qh_pair,
    uint32_t packed_pair) {
  static_assert(SUBBLOCK >= 0 && SUBBLOCK < 8, "Q5_K SWAR subblock");
  const uint32_t low = (SUBBLOCK & 1)
      ? ((packed_pair >> 4) & 0x0F0Fu)
      : (packed_pair & 0x0F0Fu);
  const uint32_t high = ((qh_pair >> SUBBLOCK) & 0x0101u) << 4;
  return low | high;
}

template <typename scalar_t, typename out_t>
__device__ __forceinline__ void gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out_block(
    const scalar_t* __restrict__ x_row,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int row,
    int out_pair,
    int in_features,
    int out_features) {
  const int lane = threadIdx.x & 31;
  const int out_col = out_pair << 1;
  const int blocks_per_row = in_features / QK_K;
  const int row_bytes = blocks_per_row * Q5_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_row0 =
      qweight + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* __restrict__ weight_row1 = weight_row0 + row_bytes;

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  for (int block_idx = 0; block_idx < blocks_per_row; ++block_idx) {
    const uint8_t* __restrict__ block0 =
        weight_row0 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ block1 =
        weight_row1 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;

    const uint32_t meta0_head = gguf_q5_k_uniform_u32(block0);
    const uint32_t meta0_word0 = gguf_q5_k_uniform_u32(block0 + 4);
    const uint32_t meta0_word1 = gguf_q5_k_uniform_u32(block0 + 8);
    const uint32_t meta0_word2 = gguf_q5_k_uniform_u32(block0 + 12);
    const uint32_t meta1_head = gguf_q5_k_uniform_u32(block1);
    const uint32_t meta1_word0 = gguf_q5_k_uniform_u32(block1 + 4);
    const uint32_t meta1_word1 = gguf_q5_k_uniform_u32(block1 + 8);
    const uint32_t meta1_word2 = gguf_q5_k_uniform_u32(block1 + 12);
    const float d0 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta0_head));
    const float dmin0 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta0_head >> 16));
    const float d1 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta1_head));
    const float dmin1 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(meta1_head >> 16));
    const uint32_t qh_pair = gguf_q5_k_swar_pair_u8(block0, block1, 16 + lane);
    const uint32_t packed_pair01 =
        gguf_q5_k_swar_pair_u8(block0, block1, 48 + lane);
    const uint32_t packed_pair23 =
        gguf_q5_k_swar_pair_u8(block0, block1, 80 + lane);
    const uint32_t packed_pair45 =
        gguf_q5_k_swar_pair_u8(block0, block1, 112 + lane);
    const uint32_t packed_pair67 =
        gguf_q5_k_swar_pair_u8(block0, block1, 144 + lane);

    const int k_base = block_idx * QK_K;
#define GGUF_Q5_K_WAVE32X2_SWAR_PAIR_FIXED_META_GROUP(GROUP, ACC0, ACC1) \
    { \
      constexpr int subblock0 = GROUP; \
      constexpr int subblock1 = GROUP + 4; \
      const float scale0_0 = d0 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock0>(meta0_word0, meta0_word1, meta0_word2)); \
      const float min0_0 = dmin0 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock0>(meta0_word0, meta0_word1, meta0_word2)); \
      const float scale0_1 = d1 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock0>(meta1_word0, meta1_word1, meta1_word2)); \
      const float min0_1 = dmin1 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock0>(meta1_word0, meta1_word1, meta1_word2)); \
      const uint32_t quant_pair0 = gguf_q5_k_swar_quant_pair<subblock0>( \
          qh_pair, GROUP < 2 ? packed_pair01 : packed_pair23); \
      const int k0 = lane + 32 * GROUP; \
      const float x0 = scalar_to_float<scalar_t>(x_row[k_base + k0]); \
      ACC0 += x0 * (scale0_0 * static_cast<float>(quant_pair0 & 0xFFu) - min0_0); \
      ACC1 += x0 * (scale0_1 * static_cast<float>((quant_pair0 >> 8) & 0xFFu) - min0_1); \
      const float scale1_0 = d0 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock1>(meta0_word0, meta0_word1, meta0_word2)); \
      const float min1_0 = dmin0 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock1>(meta0_word0, meta0_word1, meta0_word2)); \
      const float scale1_1 = d1 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock1>(meta1_word0, meta1_word1, meta1_word2)); \
      const float min1_1 = dmin1 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock1>(meta1_word0, meta1_word1, meta1_word2)); \
      const uint32_t quant_pair1 = gguf_q5_k_swar_quant_pair<subblock1>( \
          qh_pair, GROUP < 2 ? packed_pair45 : packed_pair67); \
      const int k1 = k0 + 128; \
      const float x1 = scalar_to_float<scalar_t>(x_row[k_base + k1]); \
      ACC0 += x1 * (scale1_0 * static_cast<float>(quant_pair1 & 0xFFu) - min1_0); \
      ACC1 += x1 * (scale1_1 * static_cast<float>((quant_pair1 >> 8) & 0xFFu) - min1_1); \
    }
    GGUF_Q5_K_WAVE32X2_SWAR_PAIR_FIXED_META_GROUP(0, acc00, acc10);
    GGUF_Q5_K_WAVE32X2_SWAR_PAIR_FIXED_META_GROUP(1, acc01, acc11);
    GGUF_Q5_K_WAVE32X2_SWAR_PAIR_FIXED_META_GROUP(2, acc02, acc12);
    GGUF_Q5_K_WAVE32X2_SWAR_PAIR_FIXED_META_GROUP(3, acc03, acc13);
#undef GGUF_Q5_K_WAVE32X2_SWAR_PAIR_FIXED_META_GROUP
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc00 += __shfl_down(acc00, offset);
    acc01 += __shfl_down(acc01, offset);
    acc02 += __shfl_down(acc02, offset);
    acc03 += __shfl_down(acc03, offset);
    acc10 += __shfl_down(acc10, offset);
    acc11 += __shfl_down(acc11, offset);
    acc12 += __shfl_down(acc12, offset);
    acc13 += __shfl_down(acc13, offset);
  }
  if (lane == 0) {
    float total0 = 0.0f;
    total0 += acc00;
    total0 += acc01;
    total0 += acc02;
    total0 += acc03;
    float total1 = 0.0f;
    total1 += acc10;
    total1 += acc11;
    total1 += acc12;
    total1 += acc13;
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base, total0);
    store_output<out_t>(out, out_base + 1, total1);
  }
}

// Exact local32 Q6 sibling for the retained local128 fixed-metadata pack. One
// wave owns two adjacent outputs and carries the four original wave partitions
// independently. Each partition replays its original [tid, tid+128] FMA order,
// uses the same wave tree, and lane zero adds wave totals in order 0..3.
template <typename scalar_t, typename out_t>
__device__ __forceinline__ void gguf_q6_k_wave32x2_fixed_meta_decode_out_block(
    const scalar_t* __restrict__ x_row,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int out_pair,
    int in_features,
    int out_features) {
  const int lane = threadIdx.x & 31;
  const int out_col = out_pair << 1;
  const int blocks_per_row = in_features / QK_K;
  const int row_bytes = blocks_per_row * Q6_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_row0 =
      qweight + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* __restrict__ weight_row1 = weight_row0 + row_bytes;

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  for (int block_idx = 0; block_idx < blocks_per_row; ++block_idx) {
    const uint8_t* __restrict__ block0 =
        weight_row0 + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ block1 =
        weight_row1 + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ meta_block = lane < 16 ? block0 : block1;
    const int8_t* __restrict__ scales =
        reinterpret_cast<const int8_t*>(meta_block + 192);
    const float d = fp16_bytes_to_float(meta_block + 208);
    const float lane_scale =
        d * static_cast<float>(scales[lane & 15]);
    const int k_base = block_idx * QK_K;

#define GGUF_Q6_K_WAVE32X2_FIXED_META_PART(PART, ACC0, ACC1) \
    { \
      const int within0 = lane + 32 * PART; \
      const int scale_index0 = within0 >> 4; \
      const float scale0 = __shfl(lane_scale, scale_index0, 32); \
      const float scale1 = __shfl(lane_scale, 16 + scale_index0, 32); \
      const float x0 = scalar_to_float<scalar_t>(x_row[k_base + within0]); \
      ACC0 = fmaf( \
          x0, \
          scale0 * static_cast<float>(q6_k_quant_from_block(block0, within0)), \
          ACC0); \
      ACC1 = fmaf( \
          x0, \
          scale1 * static_cast<float>(q6_k_quant_from_block(block1, within0)), \
          ACC1); \
      const int within1 = within0 + 128; \
      const int scale_index1 = within1 >> 4; \
      const float scale2 = __shfl(lane_scale, scale_index1, 32); \
      const float scale3 = __shfl(lane_scale, 16 + scale_index1, 32); \
      const float x1 = scalar_to_float<scalar_t>(x_row[k_base + within1]); \
      ACC0 = fmaf( \
          x1, \
          scale2 * static_cast<float>(q6_k_quant_from_block(block0, within1)), \
          ACC0); \
      ACC1 = fmaf( \
          x1, \
          scale3 * static_cast<float>(q6_k_quant_from_block(block1, within1)), \
          ACC1); \
    }
    GGUF_Q6_K_WAVE32X2_FIXED_META_PART(0, acc00, acc10);
    GGUF_Q6_K_WAVE32X2_FIXED_META_PART(1, acc01, acc11);
    GGUF_Q6_K_WAVE32X2_FIXED_META_PART(2, acc02, acc12);
    GGUF_Q6_K_WAVE32X2_FIXED_META_PART(3, acc03, acc13);
#undef GGUF_Q6_K_WAVE32X2_FIXED_META_PART
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc00 += __shfl_down(acc00, offset);
    acc01 += __shfl_down(acc01, offset);
    acc02 += __shfl_down(acc02, offset);
    acc03 += __shfl_down(acc03, offset);
    acc10 += __shfl_down(acc10, offset);
    acc11 += __shfl_down(acc11, offset);
    acc12 += __shfl_down(acc12, offset);
    acc13 += __shfl_down(acc13, offset);
  }
  if (lane == 0) {
    float total0 = 0.0f;
    total0 += acc00;
    total0 += acc01;
    total0 += acc02;
    total0 += acc03;
    float total1 = 0.0f;
    total1 += acc10;
    total1 += acc11;
    total1 += acc12;
    total1 += acc13;
    store_output<out_t>(out, out_col, total0);
    store_output<out_t>(out, out_col + 1, total1);
  }
}

template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q6_k_wave32x2_fixed_meta_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int in_features,
    int out_features) {
  gguf_q6_k_wave32x2_fixed_meta_decode_out_block(
      x,
      qweight,
      out,
      blockIdx.x,
      in_features,
      out_features);
}

template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_k_wave32x2_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  gguf_q5_k_wave32x2_decode_out_block(
      x + static_cast<int64_t>(row) * in_features,
      qweight,
      out,
      row,
      blockIdx.x,
      in_features,
      out_features);
}

template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_k_unequal_pair_wave32x2_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int in_features,
    int out_features_a,
    int out_features_b) {
  const int pairs_a = out_features_a >> 1;
  const int flat_pair = blockIdx.x;
  const bool projection_b = flat_pair >= pairs_a;
  const int out_pair = projection_b ? flat_pair - pairs_a : flat_pair;
  gguf_q5_k_wave32x2_decode_out_block(
      x,
      projection_b ? qweight_b : qweight_a,
      projection_b ? out_b : out_a,
      0,
      out_pair,
      in_features,
      projection_b ? out_features_b : out_features_a);
}

template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_k_wave32x2_fixed_meta_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  gguf_q5_k_wave32x2_fixed_meta_decode_out_block(
      x + static_cast<int64_t>(row) * in_features,
      qweight,
      out,
      row,
      blockIdx.x,
      in_features,
      out_features);
}

template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_k_unequal_pair_wave32x2_fixed_meta_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int in_features,
    int out_features_a,
    int out_features_b) {
  const int pairs_a = out_features_a >> 1;
  const int flat_pair = blockIdx.x;
  const bool projection_b = flat_pair >= pairs_a;
  const int out_pair = projection_b ? flat_pair - pairs_a : flat_pair;
  gguf_q5_k_wave32x2_fixed_meta_decode_out_block(
      x,
      projection_b ? qweight_b : qweight_a,
      projection_b ? out_b : out_a,
      0,
      out_pair,
      in_features,
      projection_b ? out_features_b : out_features_a);
}

template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out_block(
      x + static_cast<int64_t>(row) * in_features,
      qweight,
      out,
      row,
      blockIdx.x,
      in_features,
      out_features);
}

template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_k_unequal_pair_wave32x2_swar_pair_fixed_meta_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int in_features,
    int out_features_a,
    int out_features_b) {
  const int pairs_a = out_features_a >> 1;
  const int flat_pair = blockIdx.x;
  const bool projection_b = flat_pair >= pairs_a;
  const int out_pair = projection_b ? flat_pair - pairs_a : flat_pair;
  gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out_block(
      x,
      projection_b ? qweight_b : qweight_a,
      projection_b ? out_b : out_a,
      0,
      out_pair,
      in_features,
      projection_b ? out_features_b : out_features_a);
}

// One c=1 dispatch covers Laguna's mixed raw-Q5/raw-Q6 attention projections.
// Q5 blocks contain four independent wave32 output-pair owners and preserve the
// retained fixed-metadata arithmetic. Q6 blocks retain the generic local128
// pack8 traversal/reduction. The flattened grid is role-agnostic: host-side
// four-axis wrappers provide the production Q5 query/gate ordering.
template <typename scalar_t, typename out_t>
__launch_bounds__(128, 2)
__global__ void gguf_q5_q6_mixed_attention_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ q5_weight_a,
    const uint8_t* __restrict__ q5_weight_b,
    const uint8_t* __restrict__ q6_weight_a,
    const uint8_t* __restrict__ q6_weight_b,
    out_t* __restrict__ q5_out_a,
    out_t* __restrict__ q5_out_b,
    out_t* __restrict__ q6_out_a,
    out_t* __restrict__ q6_out_b,
    int in_features,
    int q5_features_a,
    int q5_features_b,
    int q6_features_a,
    int q6_features_b) {
  const int q5_blocks = (q5_features_a + q5_features_b) >> 3;
  const int flat_block = blockIdx.x;
  if (flat_block < q5_blocks) {
    const int wave = threadIdx.x >> 5;
    const int flat_pair = (flat_block << 2) + wave;
    const int pairs_a = q5_features_a >> 1;
    const bool projection_b = flat_pair >= pairs_a;
    const int out_pair = projection_b ? flat_pair - pairs_a : flat_pair;
    gguf_q5_k_wave32x2_fixed_meta_decode_out_block(
        x,
        projection_b ? q5_weight_b : q5_weight_a,
        projection_b ? q5_out_b : q5_out_a,
        0,
        out_pair,
        in_features,
        projection_b ? q5_features_b : q5_features_a);
    return;
  }

  const int flat_pack = flat_block - q5_blocks;
  const int packs_a = q6_features_a >> 3;
  const bool projection_b = flat_pack >= packs_a;
  const int out_pack = projection_b ? flat_pack - packs_a : flat_pack;
  const int out_features = projection_b ? q6_features_b : q6_features_a;
  const uint8_t* __restrict__ qweight =
      projection_b ? q6_weight_b : q6_weight_a;
  out_t* __restrict__ out = projection_b ? q6_out_b : q6_out_a;
  const int tid = threadIdx.x;
  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(6, in_features);
  const uint8_t* __restrict__ w0 =
      qweight + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 =
      qweight + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 =
      qweight + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 =
      qweight + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 =
      qweight + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 =
      qweight + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 =
      qweight + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 =
      qweight + static_cast<int64_t>(out_col + 7) * row_bytes;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int k = tid; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x[k]);
    acc0 += xv * q6_k_weight(w0, k);
    acc1 += xv * q6_k_weight(w1, k);
    acc2 += xv * q6_k_weight(w2, k);
    acc3 += xv * q6_k_weight(w3, k);
    acc4 += xv * q6_k_weight(w4, k);
    acc5 += xv * q6_k_weight(w5, k);
    acc6 += xv * q6_k_weight(w6, k);
    acc7 += xv * q6_k_weight(w7, k);
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    store_output<out_t>(out, out_col + 0, r0);
    store_output<out_t>(out, out_col + 1, r1);
    store_output<out_t>(out, out_col + 2, r2);
    store_output<out_t>(out, out_col + 3, r3);
    store_output<out_t>(out, out_col + 4, r4);
    store_output<out_t>(out, out_col + 5, r5);
    store_output<out_t>(out, out_col + 6, r6);
    store_output<out_t>(out, out_col + 7, r7);
  }
}

// Default-off sibling of the retained mixed projection. Q5 blocks are
// unchanged; Q6 blocks use the exact cooperative fixed-metadata schedule.
template <typename scalar_t, typename out_t>
__launch_bounds__(128, 2)
__global__ void gguf_q5_q6_mixed_q6_fixed_meta_attention_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ q5_weight_a,
    const uint8_t* __restrict__ q5_weight_b,
    const uint8_t* __restrict__ q6_weight_a,
    const uint8_t* __restrict__ q6_weight_b,
    out_t* __restrict__ q5_out_a,
    out_t* __restrict__ q5_out_b,
    out_t* __restrict__ q6_out_a,
    out_t* __restrict__ q6_out_b,
    int in_features,
    int q5_features_a,
    int q5_features_b,
    int q6_features_a,
    int q6_features_b) {
  const int q5_blocks = (q5_features_a + q5_features_b) >> 3;
  const int flat_block = blockIdx.x;
  if (flat_block < q5_blocks) {
    const int wave = threadIdx.x >> 5;
    const int flat_pair = (flat_block << 2) + wave;
    const int pairs_a = q5_features_a >> 1;
    const bool projection_b = flat_pair >= pairs_a;
    const int out_pair = projection_b ? flat_pair - pairs_a : flat_pair;
    gguf_q5_k_wave32x2_fixed_meta_decode_out_block(
        x,
        projection_b ? q5_weight_b : q5_weight_a,
        projection_b ? q5_out_b : q5_out_a,
        0,
        out_pair,
        in_features,
        projection_b ? q5_features_b : q5_features_a);
    return;
  }

  const int flat_pack = flat_block - q5_blocks;
  const int packs_a = q6_features_a >> 3;
  const bool projection_b = flat_pack >= packs_a;
  const int out_pack = projection_b ? flat_pack - packs_a : flat_pack;
  __shared__ float q6_block_scales[8 * 16];
  gguf_q6_k_pack8_fixed_meta_decode_out_block(
      x,
      projection_b ? q6_weight_b : q6_weight_a,
      projection_b ? q6_out_b : q6_out_a,
      out_pack,
      in_features,
      q6_block_scales);
}

// All-local32 sibling of the retained Q5/Q6 fixed-metadata mixed projection.
// Grid threads and wave count are unchanged: every Q5 pair or Q6 pair is one
// independent workgroup, while the local128 fallback remains separately
// registered for runtime admission and rollback.
template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_q6_mixed_local32_fixed_meta_attention_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ q5_weight_a,
    const uint8_t* __restrict__ q5_weight_b,
    const uint8_t* __restrict__ q6_weight_a,
    const uint8_t* __restrict__ q6_weight_b,
    out_t* __restrict__ q5_out_a,
    out_t* __restrict__ q5_out_b,
    out_t* __restrict__ q6_out_a,
    out_t* __restrict__ q6_out_b,
    int in_features,
    int q5_features_a,
    int q5_features_b,
    int q6_features_a,
    int q6_features_b) {
  const int q5_pairs = (q5_features_a + q5_features_b) >> 1;
  const int flat_pair = blockIdx.x;
  if (flat_pair < q5_pairs) {
    const int pairs_a = q5_features_a >> 1;
    const bool projection_b = flat_pair >= pairs_a;
    const int out_pair = projection_b ? flat_pair - pairs_a : flat_pair;
    gguf_q5_k_wave32x2_fixed_meta_decode_out_block(
        x,
        projection_b ? q5_weight_b : q5_weight_a,
        projection_b ? q5_out_b : q5_out_a,
        0,
        out_pair,
        in_features,
        projection_b ? q5_features_b : q5_features_a);
    return;
  }

  const int q6_flat_pair = flat_pair - q5_pairs;
  const int q6_pairs_a = q6_features_a >> 1;
  const bool projection_b = q6_flat_pair >= q6_pairs_a;
  const int out_pair = projection_b ? q6_flat_pair - q6_pairs_a : q6_flat_pair;
  gguf_q6_k_wave32x2_fixed_meta_decode_out_block(
      x,
      projection_b ? q6_weight_b : q6_weight_a,
      projection_b ? q6_out_b : q6_out_a,
      out_pair,
      in_features,
      projection_b ? q6_features_b : q6_features_a);
}

// SWAR-Q5 sibling of the retained all-local32 mixed projection. Q6 workgroups,
// flattened pair ownership, grid size, and all output boundaries are unchanged.
template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_q6_mixed_local32_q5_swar_pair_fixed_meta_attention_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ q5_weight_a,
    const uint8_t* __restrict__ q5_weight_b,
    const uint8_t* __restrict__ q6_weight_a,
    const uint8_t* __restrict__ q6_weight_b,
    out_t* __restrict__ q5_out_a,
    out_t* __restrict__ q5_out_b,
    out_t* __restrict__ q6_out_a,
    out_t* __restrict__ q6_out_b,
    int in_features,
    int q5_features_a,
    int q5_features_b,
    int q6_features_a,
    int q6_features_b) {
  const int q5_pairs = (q5_features_a + q5_features_b) >> 1;
  const int flat_pair = blockIdx.x;
  if (flat_pair < q5_pairs) {
    const int pairs_a = q5_features_a >> 1;
    const bool projection_b = flat_pair >= pairs_a;
    const int out_pair = projection_b ? flat_pair - pairs_a : flat_pair;
    gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out_block(
        x,
        projection_b ? q5_weight_b : q5_weight_a,
        projection_b ? q5_out_b : q5_out_a,
        0,
        out_pair,
        in_features,
        projection_b ? q5_features_b : q5_features_a);
    return;
  }

  const int q6_flat_pair = flat_pair - q5_pairs;
  const int q6_pairs_a = q6_features_a >> 1;
  const bool projection_b = q6_flat_pair >= q6_pairs_a;
  const int out_pair = projection_b ? q6_flat_pair - q6_pairs_a : q6_flat_pair;
  gguf_q6_k_wave32x2_fixed_meta_decode_out_block(
      x,
      projection_b ? q6_weight_b : q6_weight_a,
      projection_b ? q6_out_b : q6_out_a,
      out_pair,
      in_features,
      projection_b ? q6_features_b : q6_features_a);
}

// One local32 wave carries one exact Q5 output pair and one exact Q6 output
// pair, reusing each BF16 activation register. All accumulator chains,
// per-chain FMA order, wave trees, and final 0..3 partition additions match
// the retained independent local32 helpers.
template <typename scalar_t, typename out_t>
__device__ __forceinline__ void gguf_q5_q6_wave32x2_pair_reuse_fixed_meta_decode_out_block(
    const scalar_t* __restrict__ x_row,
    const uint8_t* __restrict__ q5_weight,
    const uint8_t* __restrict__ q6_weight,
    out_t* __restrict__ q5_out,
    out_t* __restrict__ q6_out,
    int q5_out_pair,
    int q6_out_pair,
    int in_features,
    int q5_out_features,
    int q6_out_features) {
  const int lane = threadIdx.x & 31;
  const int q5_out_col = q5_out_pair << 1;
  const int q6_out_col = q6_out_pair << 1;
  const int blocks_per_row = in_features / QK_K;
  const int q5_row_bytes = blocks_per_row * Q5_K_BLOCK_BYTES;
  const int q6_row_bytes = blocks_per_row * Q6_K_BLOCK_BYTES;
  const uint8_t* __restrict__ q5_row0 =
      q5_weight + static_cast<int64_t>(q5_out_col) * q5_row_bytes;
  const uint8_t* __restrict__ q5_row1 = q5_row0 + q5_row_bytes;
  const uint8_t* __restrict__ q6_row0 =
      q6_weight + static_cast<int64_t>(q6_out_col) * q6_row_bytes;
  const uint8_t* __restrict__ q6_row1 = q6_row0 + q6_row_bytes;

  float q5_acc00 = 0.0f, q5_acc01 = 0.0f, q5_acc02 = 0.0f, q5_acc03 = 0.0f;
  float q5_acc10 = 0.0f, q5_acc11 = 0.0f, q5_acc12 = 0.0f, q5_acc13 = 0.0f;
  float q6_acc00 = 0.0f, q6_acc01 = 0.0f, q6_acc02 = 0.0f, q6_acc03 = 0.0f;
  float q6_acc10 = 0.0f, q6_acc11 = 0.0f, q6_acc12 = 0.0f, q6_acc13 = 0.0f;
  for (int block_idx = 0; block_idx < blocks_per_row; ++block_idx) {
    const uint8_t* __restrict__ q5_block0 =
        q5_row0 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ q5_block1 =
        q5_row1 + static_cast<int64_t>(block_idx) * Q5_K_BLOCK_BYTES;
    const uint8_t* __restrict__ q6_block0 =
        q6_row0 + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;
    const uint8_t* __restrict__ q6_block1 =
        q6_row1 + static_cast<int64_t>(block_idx) * Q6_K_BLOCK_BYTES;

    const uint32_t q5_meta0_head = gguf_q5_k_uniform_u32(q5_block0);
    const uint32_t q5_meta0_word0 = gguf_q5_k_uniform_u32(q5_block0 + 4);
    const uint32_t q5_meta0_word1 = gguf_q5_k_uniform_u32(q5_block0 + 8);
    const uint32_t q5_meta0_word2 = gguf_q5_k_uniform_u32(q5_block0 + 12);
    const uint32_t q5_meta1_head = gguf_q5_k_uniform_u32(q5_block1);
    const uint32_t q5_meta1_word0 = gguf_q5_k_uniform_u32(q5_block1 + 4);
    const uint32_t q5_meta1_word1 = gguf_q5_k_uniform_u32(q5_block1 + 8);
    const uint32_t q5_meta1_word2 = gguf_q5_k_uniform_u32(q5_block1 + 12);
    const float q5_d0 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(q5_meta0_head));
    const float q5_dmin0 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(q5_meta0_head >> 16));
    const float q5_d1 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(q5_meta1_head));
    const float q5_dmin1 = gguf_q5_k_fp16_bits_to_float(
        static_cast<uint16_t>(q5_meta1_head >> 16));

    const uint8_t* __restrict__ q6_meta_block = lane < 16 ? q6_block0 : q6_block1;
    const int8_t* __restrict__ q6_scales =
        reinterpret_cast<const int8_t*>(q6_meta_block + 192);
    const float q6_d = fp16_bytes_to_float(q6_meta_block + 208);
    const float q6_lane_scale =
        q6_d * static_cast<float>(q6_scales[lane & 15]);
    const int k_base = block_idx * QK_K;

#define GGUF_Q5_Q6_PAIR_REUSE_GROUP(GROUP, Q5_ACC0, Q5_ACC1, Q6_ACC0, Q6_ACC1) \
    { \
      constexpr int subblock0 = GROUP; \
      constexpr int subblock1 = GROUP + 4; \
      const float q5_scale0_0 = q5_d0 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock0>(q5_meta0_word0, q5_meta0_word1, q5_meta0_word2)); \
      const float q5_min0_0 = q5_dmin0 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock0>(q5_meta0_word0, q5_meta0_word1, q5_meta0_word2)); \
      const float q5_scale0_1 = q5_d1 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock0>(q5_meta1_word0, q5_meta1_word1, q5_meta1_word2)); \
      const float q5_min0_1 = q5_dmin1 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock0>(q5_meta1_word0, q5_meta1_word1, q5_meta1_word2)); \
      const int within0 = lane + 32 * GROUP; \
      const int q6_scale_index0 = within0 >> 4; \
      const float q6_scale0 = __shfl(q6_lane_scale, q6_scale_index0, 32); \
      const float q6_scale1 = __shfl(q6_lane_scale, 16 + q6_scale_index0, 32); \
      const float x0 = scalar_to_float<scalar_t>(x_row[k_base + within0]); \
      Q5_ACC0 += x0 * (q5_scale0_0 * static_cast<float>( \
          q5_k_quant(q5_block0, subblock0, lane)) - q5_min0_0); \
      Q5_ACC1 += x0 * (q5_scale0_1 * static_cast<float>( \
          q5_k_quant(q5_block1, subblock0, lane)) - q5_min0_1); \
      Q6_ACC0 = fmaf( \
          x0, q6_scale0 * static_cast<float>( \
              q6_k_quant_from_block(q6_block0, within0)), Q6_ACC0); \
      Q6_ACC1 = fmaf( \
          x0, q6_scale1 * static_cast<float>( \
              q6_k_quant_from_block(q6_block1, within0)), Q6_ACC1); \
      const float q5_scale1_0 = q5_d0 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock1>(q5_meta0_word0, q5_meta0_word1, q5_meta0_word2)); \
      const float q5_min1_0 = q5_dmin0 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock1>(q5_meta0_word0, q5_meta0_word1, q5_meta0_word2)); \
      const float q5_scale1_1 = q5_d1 * static_cast<float>( \
          gguf_q5_k_fixed_scale<subblock1>(q5_meta1_word0, q5_meta1_word1, q5_meta1_word2)); \
      const float q5_min1_1 = q5_dmin1 * static_cast<float>( \
          gguf_q5_k_fixed_min<subblock1>(q5_meta1_word0, q5_meta1_word1, q5_meta1_word2)); \
      const int within1 = within0 + 128; \
      const int q6_scale_index1 = within1 >> 4; \
      const float q6_scale2 = __shfl(q6_lane_scale, q6_scale_index1, 32); \
      const float q6_scale3 = __shfl(q6_lane_scale, 16 + q6_scale_index1, 32); \
      const float x1 = scalar_to_float<scalar_t>(x_row[k_base + within1]); \
      Q5_ACC0 += x1 * (q5_scale1_0 * static_cast<float>( \
          q5_k_quant(q5_block0, subblock1, lane)) - q5_min1_0); \
      Q5_ACC1 += x1 * (q5_scale1_1 * static_cast<float>( \
          q5_k_quant(q5_block1, subblock1, lane)) - q5_min1_1); \
      Q6_ACC0 = fmaf( \
          x1, q6_scale2 * static_cast<float>( \
              q6_k_quant_from_block(q6_block0, within1)), Q6_ACC0); \
      Q6_ACC1 = fmaf( \
          x1, q6_scale3 * static_cast<float>( \
              q6_k_quant_from_block(q6_block1, within1)), Q6_ACC1); \
    }
    GGUF_Q5_Q6_PAIR_REUSE_GROUP(0, q5_acc00, q5_acc10, q6_acc00, q6_acc10);
    GGUF_Q5_Q6_PAIR_REUSE_GROUP(1, q5_acc01, q5_acc11, q6_acc01, q6_acc11);
    GGUF_Q5_Q6_PAIR_REUSE_GROUP(2, q5_acc02, q5_acc12, q6_acc02, q6_acc12);
    GGUF_Q5_Q6_PAIR_REUSE_GROUP(3, q5_acc03, q5_acc13, q6_acc03, q6_acc13);
#undef GGUF_Q5_Q6_PAIR_REUSE_GROUP
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    q5_acc00 += __shfl_down(q5_acc00, offset);
    q5_acc01 += __shfl_down(q5_acc01, offset);
    q5_acc02 += __shfl_down(q5_acc02, offset);
    q5_acc03 += __shfl_down(q5_acc03, offset);
    q5_acc10 += __shfl_down(q5_acc10, offset);
    q5_acc11 += __shfl_down(q5_acc11, offset);
    q5_acc12 += __shfl_down(q5_acc12, offset);
    q5_acc13 += __shfl_down(q5_acc13, offset);
    q6_acc00 += __shfl_down(q6_acc00, offset);
    q6_acc01 += __shfl_down(q6_acc01, offset);
    q6_acc02 += __shfl_down(q6_acc02, offset);
    q6_acc03 += __shfl_down(q6_acc03, offset);
    q6_acc10 += __shfl_down(q6_acc10, offset);
    q6_acc11 += __shfl_down(q6_acc11, offset);
    q6_acc12 += __shfl_down(q6_acc12, offset);
    q6_acc13 += __shfl_down(q6_acc13, offset);
  }
  if (lane == 0) {
    float q5_total0 = 0.0f;
    q5_total0 += q5_acc00;
    q5_total0 += q5_acc01;
    q5_total0 += q5_acc02;
    q5_total0 += q5_acc03;
    float q5_total1 = 0.0f;
    q5_total1 += q5_acc10;
    q5_total1 += q5_acc11;
    q5_total1 += q5_acc12;
    q5_total1 += q5_acc13;
    float q6_total0 = 0.0f;
    q6_total0 += q6_acc00;
    q6_total0 += q6_acc01;
    q6_total0 += q6_acc02;
    q6_total0 += q6_acc03;
    float q6_total1 = 0.0f;
    q6_total1 += q6_acc10;
    q6_total1 += q6_acc11;
    q6_total1 += q6_acc12;
    q6_total1 += q6_acc13;
    store_output<out_t>(q5_out, q5_out_col, q5_total0);
    store_output<out_t>(q5_out, q5_out_col + 1, q5_total1);
    store_output<out_t>(q6_out, q6_out_col, q6_total0);
    store_output<out_t>(q6_out, q6_out_col + 1, q6_total1);
  }
}

// The first Q6-pair waves consume corresponding Q5 pairs; excess Q5 pairs
// retain their independently measured fixed-metadata helper. Host validation
// guarantees that the Q5 pair count covers the Q6 pair count.
template <typename scalar_t, typename out_t>
__launch_bounds__(32, 8)
__global__ void gguf_q5_q6_mixed_pair_reuse_local32_fixed_meta_attention_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ q5_weight_a,
    const uint8_t* __restrict__ q5_weight_b,
    const uint8_t* __restrict__ q6_weight_a,
    const uint8_t* __restrict__ q6_weight_b,
    out_t* __restrict__ q5_out_a,
    out_t* __restrict__ q5_out_b,
    out_t* __restrict__ q6_out_a,
    out_t* __restrict__ q6_out_b,
    int in_features,
    int q5_features_a,
    int q5_features_b,
    int q6_features_a,
    int q6_features_b) {
  const int q5_pairs_a = q5_features_a >> 1;
  const int q5_pairs = (q5_features_a + q5_features_b) >> 1;
  const int flat_pair = blockIdx.x;
  const bool q5_projection_b = flat_pair >= q5_pairs_a;
  const int q5_out_pair = q5_projection_b ? flat_pair - q5_pairs_a : flat_pair;
  const uint8_t* __restrict__ q5_weight =
      q5_projection_b ? q5_weight_b : q5_weight_a;
  out_t* __restrict__ q5_out = q5_projection_b ? q5_out_b : q5_out_a;
  const int q5_out_features =
      q5_projection_b ? q5_features_b : q5_features_a;

  const int q6_pairs = (q6_features_a + q6_features_b) >> 1;
  if (flat_pair < q6_pairs) {
    const int q6_pairs_a = q6_features_a >> 1;
    const bool q6_projection_b = flat_pair >= q6_pairs_a;
    const int q6_out_pair = q6_projection_b ? flat_pair - q6_pairs_a : flat_pair;
    gguf_q5_q6_wave32x2_pair_reuse_fixed_meta_decode_out_block(
        x,
        q5_weight,
        q6_projection_b ? q6_weight_b : q6_weight_a,
        q5_out,
        q6_projection_b ? q6_out_b : q6_out_a,
        q5_out_pair,
        q6_out_pair,
        in_features,
        q5_out_features,
        q6_projection_b ? q6_features_b : q6_features_a);
    return;
  }

  if (flat_pair < q5_pairs) {
    gguf_q5_k_wave32x2_fixed_meta_decode_out_block(
        x,
        q5_weight,
        q5_out,
        0,
        q5_out_pair,
        in_features,
        q5_out_features);
  }
}

// Laguna layer 47 reverses the raw-Q6 role onto query/gate while K/V are Q8_0.
// One local128 flattened range preserves the retained generic Q6 pair and Q8
// singleton arithmetic while contracting their three launches into one.
template <typename scalar_t, typename out_t>
__launch_bounds__(128, 2)
__global__ void gguf_q6_q8_mixed_attention_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ q6_weight_a,
    const uint8_t* __restrict__ q6_weight_b,
    const uint8_t* __restrict__ q8_weight_a,
    const uint8_t* __restrict__ q8_weight_b,
    out_t* __restrict__ q6_out_a,
    out_t* __restrict__ q6_out_b,
    out_t* __restrict__ q8_out_a,
    out_t* __restrict__ q8_out_b,
    int in_features,
    int q6_features_a,
    int q6_features_b,
    int q8_features_a,
    int q8_features_b) {
  const int q6_packs = (q6_features_a + q6_features_b) >> 3;
  const int flat_pack = blockIdx.x;
  const bool q8_projection = flat_pack >= q6_packs;
  const int family_pack = q8_projection ? flat_pack - q6_packs : flat_pack;
  const int packs_a = (q8_projection ? q8_features_a : q6_features_a) >> 3;
  const bool projection_b = family_pack >= packs_a;
  const int out_pack = projection_b ? family_pack - packs_a : family_pack;
  const int out_features = q8_projection
      ? (projection_b ? q8_features_b : q8_features_a)
      : (projection_b ? q6_features_b : q6_features_a);
  const uint8_t* __restrict__ qweight = q8_projection
      ? (projection_b ? q8_weight_b : q8_weight_a)
      : (projection_b ? q6_weight_b : q6_weight_a);
  out_t* __restrict__ out = q8_projection
      ? (projection_b ? q8_out_b : q8_out_a)
      : (projection_b ? q6_out_b : q6_out_a);
  const int tid = threadIdx.x;
  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(q8_projection ? 8 : 6, in_features);
  const uint8_t* __restrict__ w0 =
      qweight + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 =
      qweight + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 =
      qweight + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 =
      qweight + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 =
      qweight + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 =
      qweight + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 =
      qweight + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 =
      qweight + static_cast<int64_t>(out_col + 7) * row_bytes;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int k = tid; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x[k]);
    if (q8_projection) {
      acc0 += xv * q8_0_weight(w0, k);
      acc1 += xv * q8_0_weight(w1, k);
      acc2 += xv * q8_0_weight(w2, k);
      acc3 += xv * q8_0_weight(w3, k);
      acc4 += xv * q8_0_weight(w4, k);
      acc5 += xv * q8_0_weight(w5, k);
      acc6 += xv * q8_0_weight(w6, k);
      acc7 += xv * q8_0_weight(w7, k);
    } else {
      acc0 += xv * q6_k_weight(w0, k);
      acc1 += xv * q6_k_weight(w1, k);
      acc2 += xv * q6_k_weight(w2, k);
      acc3 += xv * q6_k_weight(w3, k);
      acc4 += xv * q6_k_weight(w4, k);
      acc5 += xv * q6_k_weight(w5, k);
      acc6 += xv * q6_k_weight(w6, k);
      acc7 += xv * q6_k_weight(w7, k);
    }
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    store_output<out_t>(out, out_col + 0, r0);
    store_output<out_t>(out, out_col + 1, r1);
    store_output<out_t>(out, out_col + 2, r2);
    store_output<out_t>(out, out_col + 3, r3);
    store_output<out_t>(out, out_col + 4, r4);
    store_output<out_t>(out, out_col + 5, r5);
    store_output<out_t>(out, out_col + 6, r6);
    store_output<out_t>(out, out_col + 7, r7);
  }
}

// Layer-47 sibling: Q6 query/gate blocks use cooperative fixed metadata while
// Q8 K/V blocks preserve the retained singleton-equivalent arithmetic.
template <typename scalar_t, typename out_t>
__launch_bounds__(128, 2)
__global__ void gguf_q6_q8_mixed_q6_fixed_meta_attention_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ q6_weight_a,
    const uint8_t* __restrict__ q6_weight_b,
    const uint8_t* __restrict__ q8_weight_a,
    const uint8_t* __restrict__ q8_weight_b,
    out_t* __restrict__ q6_out_a,
    out_t* __restrict__ q6_out_b,
    out_t* __restrict__ q8_out_a,
    out_t* __restrict__ q8_out_b,
    int in_features,
    int q6_features_a,
    int q6_features_b,
    int q8_features_a,
    int q8_features_b) {
  const int q6_packs = (q6_features_a + q6_features_b) >> 3;
  const int flat_pack = blockIdx.x;
  const bool q8_projection = flat_pack >= q6_packs;
  const int family_pack = q8_projection ? flat_pack - q6_packs : flat_pack;
  const int packs_a = (q8_projection ? q8_features_a : q6_features_a) >> 3;
  const bool projection_b = family_pack >= packs_a;
  const int out_pack = projection_b ? family_pack - packs_a : family_pack;
  if (!q8_projection) {
    __shared__ float q6_block_scales[8 * 16];
    gguf_q6_k_pack8_fixed_meta_decode_out_block(
        x,
        projection_b ? q6_weight_b : q6_weight_a,
        projection_b ? q6_out_b : q6_out_a,
        out_pack,
        in_features,
        q6_block_scales);
    return;
  }

  const uint8_t* __restrict__ qweight =
      projection_b ? q8_weight_b : q8_weight_a;
  out_t* __restrict__ out = projection_b ? q8_out_b : q8_out_a;
  const int tid = threadIdx.x;
  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(8, in_features);
  const uint8_t* __restrict__ w0 =
      qweight + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 =
      qweight + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 =
      qweight + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 =
      qweight + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 =
      qweight + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 =
      qweight + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 =
      qweight + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 =
      qweight + static_cast<int64_t>(out_col + 7) * row_bytes;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int k = tid; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x[k]);
    acc0 += xv * q8_0_weight(w0, k);
    acc1 += xv * q8_0_weight(w1, k);
    acc2 += xv * q8_0_weight(w2, k);
    acc3 += xv * q8_0_weight(w3, k);
    acc4 += xv * q8_0_weight(w4, k);
    acc5 += xv * q8_0_weight(w5, k);
    acc6 += xv * q8_0_weight(w6, k);
    acc7 += xv * q8_0_weight(w7, k);
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    store_output<out_t>(out, out_col + 0, r0);
    store_output<out_t>(out, out_col + 1, r1);
    store_output<out_t>(out, out_col + 2, r2);
    store_output<out_t>(out, out_col + 3, r3);
    store_output<out_t>(out, out_col + 4, r4);
    store_output<out_t>(out, out_col + 5, r5);
    store_output<out_t>(out, out_col + 6, r6);
    store_output<out_t>(out, out_col + 7, r7);
  }
}

// Decode-only projection pair. blockIdx.y selects gate/up, so each workgroup
// executes the exact singleton body above while one launch provides enough
// independent K3072/N1024 blocks to fill the W7900.
template <typename scalar_t, typename out_t>
__launch_bounds__(128, 4)
__global__ void gguf_q5_k_pair_pack8_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int rows,
    int in_features,
    int out_features) {
  const int projection = blockIdx.y;
  const int row = blockIdx.z;
  if (projection >= 2 || row >= rows) return;
  const uint8_t* __restrict__ qweight = projection == 0 ? qweight_a : qweight_b;
  out_t* __restrict__ out = projection == 0 ? out_a : out_b;
  __shared__ float block_scales[8 * 8];
  __shared__ float block_mins[8 * 8];
  gguf_q5_k_pack8_decode_out_block(
      x + static_cast<int64_t>(row) * in_features,
      qweight,
      out,
      row,
      blockIdx.x,
      in_features,
      out_features,
      block_scales,
      block_mins);
}

// Decode-only unequal-width projection pair. Flattening both output-pack
// ranges avoids the idle workgroups that a rectangular projection grid would
// create for Laguna's wide attention query plus tiny per-head gate.
template <typename scalar_t, typename out_t>
__launch_bounds__(128, 4)
__global__ void gguf_q5_k_unequal_pair_pack8_decode_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int rows,
    int in_features,
    int out_features_a,
    int out_features_b) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int packs_a = out_features_a >> 3;
  const int flat_pack = blockIdx.x;
  const bool projection_b = flat_pack >= packs_a;
  const int out_pack = projection_b ? flat_pack - packs_a : flat_pack;
  const uint8_t* __restrict__ qweight = projection_b ? qweight_b : qweight_a;
  out_t* __restrict__ out = projection_b ? out_b : out_a;
  const int out_features = projection_b ? out_features_b : out_features_a;
  __shared__ float block_scales[8 * 8];
  __shared__ float block_mins[8 * 8];
  gguf_q5_k_pack8_decode_out_block(
      x + static_cast<int64_t>(row) * in_features,
      qweight,
      out,
      row,
      out_pack,
      in_features,
      out_features,
      block_scales,
      block_mins);
}

template <typename scalar_t, typename out_t, int qtype>
__launch_bounds__(256, 2)
__global__ void gguf_k_selected_pack8_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features,
    int out_packed) {
  const int out_pack = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  if (out_pack >= out_packed || row >= rows) return;

  const int64_t expert_id = selected[row];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int lanes_per_x_row = rows / x_rows;
  const int x_row = (x_rows == 1) ? 0 : (row / lanes_per_x_row);
  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(qtype, in_features);
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ expert_base = qweight + expert_id * expert_bytes;
  const scalar_t* __restrict__ x_row_ptr = x + static_cast<int64_t>(x_row) * in_features;
  const uint8_t* __restrict__ w0 = expert_base + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 = expert_base + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 = expert_base + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 = expert_base + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 = expert_base + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 = expert_base + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 = expert_base + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 = expert_base + static_cast<int64_t>(out_col + 7) * row_bytes;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  for (int k = tid; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row_ptr[k]);
    if constexpr (qtype == 8) {
      acc0 += xv * q8_0_weight(w0, k);
      acc1 += xv * q8_0_weight(w1, k);
      acc2 += xv * q8_0_weight(w2, k);
      acc3 += xv * q8_0_weight(w3, k);
      acc4 += xv * q8_0_weight(w4, k);
      acc5 += xv * q8_0_weight(w5, k);
      acc6 += xv * q8_0_weight(w6, k);
      acc7 += xv * q8_0_weight(w7, k);
    } else if constexpr (qtype == 5) {
      acc0 += xv * q5_k_weight(w0, k);
      acc1 += xv * q5_k_weight(w1, k);
      acc2 += xv * q5_k_weight(w2, k);
      acc3 += xv * q5_k_weight(w3, k);
      acc4 += xv * q5_k_weight(w4, k);
      acc5 += xv * q5_k_weight(w5, k);
      acc6 += xv * q5_k_weight(w6, k);
      acc7 += xv * q5_k_weight(w7, k);
    } else {
      acc0 += xv * q6_k_weight(w0, k);
      acc1 += xv * q6_k_weight(w1, k);
      acc2 += xv * q6_k_weight(w2, k);
      acc3 += xv * q6_k_weight(w3, k);
      acc4 += xv * q6_k_weight(w4, k);
      acc5 += xv * q6_k_weight(w5, k);
      acc6 += xv * q6_k_weight(w6, k);
      acc7 += xv * q6_k_weight(w7, k);
    }
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base + 0, r0);
    store_output<out_t>(out, out_base + 1, r1);
    store_output<out_t>(out, out_base + 2, r2);
    store_output<out_t>(out, out_base + 3, r3);
    store_output<out_t>(out, out_base + 4, r4);
    store_output<out_t>(out, out_base + 5, r5);
    store_output<out_t>(out, out_base + 6, r6);
    store_output<out_t>(out, out_base + 7, r7);
  }
}

// Head projections visit every head once per token, in token-major order.
// Reuse the decoded weights for adjacent tokens while retaining the pack8 sum order.
__launch_bounds__(128, 2)
__global__ void gguf_q8_0_head_pairrows_f32_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ qweight,
    float* __restrict__ out, int tokens, int heads, int in_features, int out_features) {
  const int tid = threadIdx.x;
  const int col = blockIdx.x * 8;
  const int head = blockIdx.y;
  const int token = blockIdx.z * 2;
  const bool paired = token + 1 < tokens;
  const int64_t row = static_cast<int64_t>(token) * heads + head;
  const float* x0 = x + row * in_features;
  const float* x1 = paired ? x0 + static_cast<int64_t>(heads) * in_features : x0;
  const int row_bytes = gguf_k_row_bytes(8, in_features);
  const uint8_t* weights = qweight + (static_cast<int64_t>(head) * out_features + col) * row_bytes;
  float a[8] = {}, b[8] = {};
  for (int k = tid; k < in_features; k += blockDim.x) {
    const float v0 = x0[k];
    const float v1 = paired ? x1[k] : 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float w = q8_0_weight(weights + c * row_bytes, k);
      a[c] += v0 * w;
      if (paired) b[c] += v1 * w;
    }
  }
  __shared__ float sums[4][2][8];
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      a[c] += __shfl_down(a[c], offset);
      if (paired) b[c] += __shfl_down(b[c], offset);
    }
    if ((tid & 31) == 0) {
      sums[tid >> 5][0][c] = a[c];
      if (paired) sums[tid >> 5][1][c] = b[c];
    }
  }
  __syncthreads();
  if (tid == 0) {
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      float r0 = 0.0f, r1 = 0.0f;
      for (int wave = 0; wave < 4; ++wave) {
        r0 += sums[wave][0][c];
        if (paired) r1 += sums[wave][1][c];
      }
      out[row * out_features + col + c] = r0;
      if (paired) out[(row + heads) * out_features + col + c] = r1;
    }
  }
}

// Four-token sibling of the paired head projection. The launcher admits only
// complete tiles so all four rows can share the same decoded weights.
__global__ void gguf_q8_0_head_fourrows_f32_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ qweight,
    float* __restrict__ out, int heads, int in_features, int out_features) {
  const int tid = threadIdx.x;
  const int col = blockIdx.x * 8;
  const int head = blockIdx.y;
  const int token = blockIdx.z * 4;
  const int64_t row = static_cast<int64_t>(token) * heads + head;
  const float* first = x + row * in_features;
  const int64_t stride = static_cast<int64_t>(heads) * in_features;
  const int64_t row_bytes = gguf_k_row_bytes(8, in_features);
  const uint8_t* weights = qweight + (static_cast<int64_t>(head) * out_features + col) * row_bytes;
  float acc[4][8] = {};
  for (int k = tid; k < in_features; k += blockDim.x) {
    float input[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) input[r] = first[r * stride + k];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float w = q8_0_weight(weights + c * row_bytes, k);
      #pragma unroll
      for (int r = 0; r < 4; ++r) acc[r][c] += input[r] * w;
    }
  }
  __shared__ float sums[4][4][8];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      for (int offset = 16; offset > 0; offset >>= 1) acc[r][c] += __shfl_down(acc[r][c], offset);
      if ((tid & 31) == 0) sums[tid >> 5][r][c] = acc[r][c];
    }
  }
  __syncthreads();
  if (tid == 0) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      #pragma unroll
      for (int c = 0; c < 8; ++c) {
        float value = 0.0f;
        for (int wave = 0; wave < 4; ++wave) value += sums[wave][r][c];
        out[(row + r * static_cast<int64_t>(heads)) * out_features + col + c] = value;
      }
    }
  }
}

template <typename out_t, int qtype>
__launch_bounds__(256, 2)
__global__ void gguf_k_selected_pack8_q8_1_dp4a_prefill_out_kernel(
    const gguf_q8_1_block* __restrict__ xq,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features,
    int out_packed,
    int q8_blocks_per_row) {
  static_assert(qtype == 5 || qtype == 6, "q8_1 selected-pack8 dp4a supports Q5_K/Q6_K");
  const int out_pack = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  if (out_pack >= out_packed || row >= rows) return;

  const int64_t expert_id = selected[row];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int lanes_per_x_row = rows / x_rows;
  const int x_row = (x_rows == 1) ? 0 : (row / lanes_per_x_row);
  const int out_col = out_pack << 3;
  const int row_bytes = gguf_k_row_bytes(qtype, in_features);
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ expert_base = qweight + expert_id * expert_bytes;
  const gguf_q8_1_block* __restrict__ xq_row =
      xq + static_cast<int64_t>(x_row) * q8_blocks_per_row;
  const uint8_t* __restrict__ w0 = expert_base + static_cast<int64_t>(out_col + 0) * row_bytes;
  const uint8_t* __restrict__ w1 = expert_base + static_cast<int64_t>(out_col + 1) * row_bytes;
  const uint8_t* __restrict__ w2 = expert_base + static_cast<int64_t>(out_col + 2) * row_bytes;
  const uint8_t* __restrict__ w3 = expert_base + static_cast<int64_t>(out_col + 3) * row_bytes;
  const uint8_t* __restrict__ w4 = expert_base + static_cast<int64_t>(out_col + 4) * row_bytes;
  const uint8_t* __restrict__ w5 = expert_base + static_cast<int64_t>(out_col + 5) * row_bytes;
  const uint8_t* __restrict__ w6 = expert_base + static_cast<int64_t>(out_col + 6) * row_bytes;
  const uint8_t* __restrict__ w7 = expert_base + static_cast<int64_t>(out_col + 7) * row_bytes;
  constexpr int block_bytes = (qtype == 5) ? Q5_K_BLOCK_BYTES : Q6_K_BLOCK_BYTES;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  const int groups4 = in_features >> 2;
  for (int group = tid; group < groups4; group += blockDim.x) {
    const int k4 = group << 2;
    const int block_idx = k4 / QK_K;
    const int within = k4 - block_idx * QK_K;
    const int subblock = within >> 5;
    const int lane4 = within & 31;
    const int q8_index = block_idx * 8 + subblock;

    const gguf_q8_1_block* __restrict__ xb = xq_row + q8_index;
    const uint32_t x_pack = *reinterpret_cast<const uint32_t*>(xb->qs + lane4);
    const int q8_sum = gguf_k_dp4a_u8_s8(0x01010101u, x_pack, 0);
    const float xd = static_cast<float>(xb->d);

    const uint8_t* __restrict__ b0 = w0 + static_cast<int64_t>(block_idx) * block_bytes;
    const uint8_t* __restrict__ b1 = w1 + static_cast<int64_t>(block_idx) * block_bytes;
    const uint8_t* __restrict__ b2 = w2 + static_cast<int64_t>(block_idx) * block_bytes;
    const uint8_t* __restrict__ b3 = w3 + static_cast<int64_t>(block_idx) * block_bytes;
    const uint8_t* __restrict__ b4 = w4 + static_cast<int64_t>(block_idx) * block_bytes;
    const uint8_t* __restrict__ b5 = w5 + static_cast<int64_t>(block_idx) * block_bytes;
    const uint8_t* __restrict__ b6 = w6 + static_cast<int64_t>(block_idx) * block_bytes;
    const uint8_t* __restrict__ b7 = w7 + static_cast<int64_t>(block_idx) * block_bytes;
    if constexpr (qtype == 5) {
      acc0 += q5_k_q8_1_dp4a_term(b0, subblock, lane4, x_pack, q8_sum, xd);
      acc1 += q5_k_q8_1_dp4a_term(b1, subblock, lane4, x_pack, q8_sum, xd);
      acc2 += q5_k_q8_1_dp4a_term(b2, subblock, lane4, x_pack, q8_sum, xd);
      acc3 += q5_k_q8_1_dp4a_term(b3, subblock, lane4, x_pack, q8_sum, xd);
      acc4 += q5_k_q8_1_dp4a_term(b4, subblock, lane4, x_pack, q8_sum, xd);
      acc5 += q5_k_q8_1_dp4a_term(b5, subblock, lane4, x_pack, q8_sum, xd);
      acc6 += q5_k_q8_1_dp4a_term(b6, subblock, lane4, x_pack, q8_sum, xd);
      acc7 += q5_k_q8_1_dp4a_term(b7, subblock, lane4, x_pack, q8_sum, xd);
    } else {
      const int scale_index = within >> 4;
      acc0 += q6_k_q8_1_dp4a_term(b0, subblock, lane4, scale_index, x_pack, q8_sum, xd);
      acc1 += q6_k_q8_1_dp4a_term(b1, subblock, lane4, scale_index, x_pack, q8_sum, xd);
      acc2 += q6_k_q8_1_dp4a_term(b2, subblock, lane4, scale_index, x_pack, q8_sum, xd);
      acc3 += q6_k_q8_1_dp4a_term(b3, subblock, lane4, scale_index, x_pack, q8_sum, xd);
      acc4 += q6_k_q8_1_dp4a_term(b4, subblock, lane4, scale_index, x_pack, q8_sum, xd);
      acc5 += q6_k_q8_1_dp4a_term(b5, subblock, lane4, scale_index, x_pack, q8_sum, xd);
      acc6 += q6_k_q8_1_dp4a_term(b6, subblock, lane4, scale_index, x_pack, q8_sum, xd);
      acc7 += q6_k_q8_1_dp4a_term(b7, subblock, lane4, scale_index, x_pack, q8_sum, xd);
    }
  }

  GGUF_K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                      r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const int64_t out_base = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out, out_base + 0, r0);
    store_output<out_t>(out, out_base + 1, r1);
    store_output<out_t>(out, out_base + 2, r2);
    store_output<out_t>(out, out_base + 3, r3);
    store_output<out_t>(out, out_base + 4, r4);
    store_output<out_t>(out, out_base + 5, r5);
    store_output<out_t>(out, out_base + 6, r6);
    store_output<out_t>(out, out_base + 7, r7);
  }
}

template <typename scalar_t, typename out_t, int qtype>
__launch_bounds__(256, 2)
__global__ void gguf_k_dual_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int rows,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  const int row = blockIdx.y;
  if (out_col >= out_features || row >= rows) return;

  const int row_bytes = gguf_k_row_bytes(qtype, in_features);
  const uint8_t* __restrict__ weight_a = qweight_a + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* __restrict__ weight_b = qweight_b + static_cast<int64_t>(out_col) * row_bytes;
  const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;

  float acc_a = 0.0f;
  float acc_b = 0.0f;
  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
    if constexpr (qtype == 8) {
      acc_a += xv * q8_0_weight(weight_a, k);
      acc_b += xv * q8_0_weight(weight_b, k);
    } else if constexpr (qtype == 5) {
      acc_a += xv * q5_k_weight(weight_a, k);
      acc_b += xv * q5_k_weight(weight_b, k);
    } else {
      acc_a += xv * q6_k_weight(weight_a, k);
      acc_b += xv * q6_k_weight(weight_b, k);
    }
  }
  const float total_a = reduce_block_sum(acc_a);
  __syncthreads();
  const float total_b = reduce_block_sum(acc_b);
  if (threadIdx.x == 0) {
    const int64_t out_idx = static_cast<int64_t>(row) * out_features + out_col;
    store_output<out_t>(out_a, out_idx, total_a);
    store_output<out_t>(out_b, out_idx, total_b);
  }
}

template <typename scalar_t, typename out_t, int qtype>
int launch_gguf_k_dual_gemv_out(
    const scalar_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr || out_a == nullptr ||
      out_b == nullptr || rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  gguf_k_dual_prefill_out_kernel<scalar_t, out_t, qtype><<<grid, block, 0, stream>>>(
      x,
      qweight_a,
      qweight_b,
      out_a,
      out_b,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t, int qtype>
int launch_gguf_k_pack8_gemv_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || out_features <= 0 || (out_features % 8) != 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows));
  gguf_k_pack8_prefill_out_kernel<scalar_t, out_t, qtype><<<grid, block, 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features),
      static_cast<int>(out_packed));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q6_k_pair_pack8_decode_out(
    const uint16_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features_a <= 0 || out_features_b <= 0 ||
      (out_features_a % 8) != 0 || (out_features_b % 8) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(
      static_cast<unsigned int>((out_features_a + out_features_b) / 8),
      static_cast<unsigned int>(rows));
  gguf_q6_k_pair_pack8_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(128), 0, stream>>>(
          x,
          qweight_a,
          qweight_b,
          out_a,
          out_b,
          static_cast<int>(rows),
          static_cast<int>(in_features),
          static_cast<int>(out_features_a),
          static_cast<int>(out_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_pack8_decode_out(
    const uint16_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % 8) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(
      static_cast<unsigned int>(out_features / 8),
      static_cast<unsigned int>(rows));
  gguf_q5_k_pack8_decode_out_kernel<uint16_t, out_t><<<grid, dim3(128), 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_pair_pack8_decode_out(
    const uint16_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features <= 0 || (out_features % 8) != 0 ||
      threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(
      static_cast<unsigned int>(out_features / 8),
      2,
      static_cast<unsigned int>(rows));
  gguf_q5_k_pair_pack8_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(128), 0, stream>>>(
          x,
          qweight_a,
          qweight_b,
          out_a,
          out_b,
          static_cast<int>(rows),
          static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_unequal_pair_pack8_decode_out(
    const uint16_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features_a <= 0 || out_features_b <= 0 ||
      (out_features_a % 8) != 0 || (out_features_b % 8) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(
      static_cast<unsigned int>((out_features_a + out_features_b) / 8),
      static_cast<unsigned int>(rows));
  gguf_q5_k_unequal_pair_pack8_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(128), 0, stream>>>(
          x,
          qweight_a,
          qweight_b,
          out_a,
          out_b,
          static_cast<int>(rows),
          static_cast<int>(in_features),
          static_cast<int>(out_features_a),
          static_cast<int>(out_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_wave32x2_decode_out(
    const uint16_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows != 1 ||
      in_features <= 0 || (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % 2) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(out_features / 2));
  gguf_q5_k_wave32x2_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(32), 0, stream>>>(
          x,
          qweight,
          out,
          1,
          static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_unequal_pair_wave32x2_decode_out(
    const uint16_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || rows != 1 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features_a <= 0 || out_features_b <= 0 ||
      (out_features_a % 2) != 0 || (out_features_b % 2) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b) / 2));
  gguf_q5_k_unequal_pair_wave32x2_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(32), 0, stream>>>(
          x,
          qweight_a,
          qweight_b,
          out_a,
          out_b,
          static_cast<int>(in_features),
          static_cast<int>(out_features_a),
          static_cast<int>(out_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_wave32x2_fixed_meta_decode_out(
    const uint16_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows != 1 ||
      in_features <= 0 || (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % 2) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(out_features / 2));
  gguf_q5_k_wave32x2_fixed_meta_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(32), 0, stream>>>(
          x,
          qweight,
          out,
          1,
          static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q6_k_wave32x2_fixed_meta_decode_out(
    const uint16_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows != 1 ||
      in_features <= 0 || (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % 2) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(out_features / 2));
  gguf_q6_k_wave32x2_fixed_meta_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(32), 0, stream>>>(
          x,
          qweight,
          out,
          static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_unequal_pair_wave32x2_fixed_meta_decode_out(
    const uint16_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || rows != 1 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features_a <= 0 || out_features_b <= 0 ||
      (out_features_a % 2) != 0 || (out_features_b % 2) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b) / 2));
  gguf_q5_k_unequal_pair_wave32x2_fixed_meta_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(32), 0, stream>>>(
          x,
          qweight_a,
          qweight_b,
          out_a,
          out_b,
          static_cast<int>(in_features),
          static_cast<int>(out_features_a),
          static_cast<int>(out_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out(
    const uint16_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows != 1 ||
      in_features <= 0 || (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % 2) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(out_features / 2));
  gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out_kernel<uint16_t, out_t>
      <<<grid, dim3(32), 0, stream>>>(
          x,
          qweight,
          out,
          1,
          static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_k_unequal_pair_wave32x2_swar_pair_fixed_meta_decode_out(
    const uint16_t* x,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || rows != 1 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features_a <= 0 || out_features_b <= 0 ||
      (out_features_a % 2) != 0 || (out_features_b % 2) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b) / 2));
  gguf_q5_k_unequal_pair_wave32x2_swar_pair_fixed_meta_decode_out_kernel<
      uint16_t, out_t><<<grid, dim3(32), 0, stream>>>(
          x,
          qweight_a,
          qweight_b,
          out_a,
          out_b,
          static_cast<int>(in_features),
          static_cast<int>(out_features_a),
          static_cast<int>(out_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_q6_mixed_attention_decode_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    out_t* q5_out_a,
    out_t* q5_out_b,
    out_t* q6_out_a,
    out_t* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  if (x == nullptr || q5_weight_a == nullptr || q5_weight_b == nullptr ||
      q6_weight_a == nullptr || q6_weight_b == nullptr || q5_out_a == nullptr ||
      q5_out_b == nullptr || q6_out_a == nullptr || q6_out_b == nullptr ||
      rows != 1 || in_features <= 0 || (in_features % QK_K) != 0 ||
      q5_features_a <= 0 || q5_features_b <= 0 || q6_features_a <= 0 ||
      q6_features_b <= 0 || (q5_features_a % 8) != 0 ||
      (q5_features_b % 8) != 0 || (q6_features_a % 8) != 0 ||
      (q6_features_b % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q5_blocks = (q5_features_a + q5_features_b) / 8;
  const int64_t q6_blocks = (q6_features_a + q6_features_b) / 8;
  gguf_q5_q6_mixed_attention_decode_out_kernel<uint16_t, out_t>
      <<<dim3(static_cast<unsigned int>(q5_blocks + q6_blocks)), dim3(128), 0, stream>>>(
          x,
          q5_weight_a,
          q5_weight_b,
          q6_weight_a,
          q6_weight_b,
          q5_out_a,
          q5_out_b,
          q6_out_a,
          q6_out_b,
          static_cast<int>(in_features),
          static_cast<int>(q5_features_a),
          static_cast<int>(q5_features_b),
          static_cast<int>(q6_features_a),
          static_cast<int>(q6_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_q6_mixed_q6_fixed_meta_attention_decode_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    out_t* q5_out_a,
    out_t* q5_out_b,
    out_t* q6_out_a,
    out_t* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  if (x == nullptr || q5_weight_a == nullptr || q5_weight_b == nullptr ||
      q6_weight_a == nullptr || q6_weight_b == nullptr || q5_out_a == nullptr ||
      q5_out_b == nullptr || q6_out_a == nullptr || q6_out_b == nullptr ||
      rows != 1 || in_features <= 0 || (in_features % QK_K) != 0 ||
      q5_features_a <= 0 || q5_features_b <= 0 || q6_features_a <= 0 ||
      q6_features_b <= 0 || (q5_features_a % 8) != 0 ||
      (q5_features_b % 8) != 0 || (q6_features_a % 8) != 0 ||
      (q6_features_b % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q5_blocks = (q5_features_a + q5_features_b) / 8;
  const int64_t q6_blocks = (q6_features_a + q6_features_b) / 8;
  gguf_q5_q6_mixed_q6_fixed_meta_attention_decode_out_kernel<uint16_t, out_t>
      <<<dim3(static_cast<unsigned int>(q5_blocks + q6_blocks)), dim3(128), 0, stream>>>(
          x,
          q5_weight_a,
          q5_weight_b,
          q6_weight_a,
          q6_weight_b,
          q5_out_a,
          q5_out_b,
          q6_out_a,
          q6_out_b,
          static_cast<int>(in_features),
          static_cast<int>(q5_features_a),
          static_cast<int>(q5_features_b),
          static_cast<int>(q6_features_a),
          static_cast<int>(q6_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_q6_mixed_local32_fixed_meta_attention_decode_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    out_t* q5_out_a,
    out_t* q5_out_b,
    out_t* q6_out_a,
    out_t* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  if (x == nullptr || q5_weight_a == nullptr || q5_weight_b == nullptr ||
      q6_weight_a == nullptr || q6_weight_b == nullptr || q5_out_a == nullptr ||
      q5_out_b == nullptr || q6_out_a == nullptr || q6_out_b == nullptr ||
      rows != 1 || in_features <= 0 || (in_features % QK_K) != 0 ||
      q5_features_a <= 0 || q5_features_b <= 0 || q6_features_a <= 0 ||
      q6_features_b <= 0 || (q5_features_a % 8) != 0 ||
      (q5_features_b % 8) != 0 || (q6_features_a % 8) != 0 ||
      (q6_features_b % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q5_pairs = (q5_features_a + q5_features_b) / 2;
  const int64_t q6_pairs = (q6_features_a + q6_features_b) / 2;
  gguf_q5_q6_mixed_local32_fixed_meta_attention_decode_out_kernel<uint16_t, out_t>
      <<<dim3(static_cast<unsigned int>(q5_pairs + q6_pairs)), dim3(32), 0, stream>>>(
          x,
          q5_weight_a,
          q5_weight_b,
          q6_weight_a,
          q6_weight_b,
          q5_out_a,
          q5_out_b,
          q6_out_a,
          q6_out_b,
          static_cast<int>(in_features),
          static_cast<int>(q5_features_a),
          static_cast<int>(q5_features_b),
          static_cast<int>(q6_features_a),
          static_cast<int>(q6_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_q6_mixed_local32_q5_swar_pair_fixed_meta_attention_decode_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    out_t* q5_out_a,
    out_t* q5_out_b,
    out_t* q6_out_a,
    out_t* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  if (x == nullptr || q5_weight_a == nullptr || q5_weight_b == nullptr ||
      q6_weight_a == nullptr || q6_weight_b == nullptr || q5_out_a == nullptr ||
      q5_out_b == nullptr || q6_out_a == nullptr || q6_out_b == nullptr ||
      rows != 1 || in_features <= 0 || (in_features % QK_K) != 0 ||
      q5_features_a <= 0 || q5_features_b <= 0 || q6_features_a <= 0 ||
      q6_features_b <= 0 || (q5_features_a % 8) != 0 ||
      (q5_features_b % 8) != 0 || (q6_features_a % 8) != 0 ||
      (q6_features_b % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q5_pairs = (q5_features_a + q5_features_b) / 2;
  const int64_t q6_pairs = (q6_features_a + q6_features_b) / 2;
  gguf_q5_q6_mixed_local32_q5_swar_pair_fixed_meta_attention_decode_out_kernel<
      uint16_t, out_t>
      <<<dim3(static_cast<unsigned int>(q5_pairs + q6_pairs)), dim3(32), 0, stream>>>(
          x,
          q5_weight_a,
          q5_weight_b,
          q6_weight_a,
          q6_weight_b,
          q5_out_a,
          q5_out_b,
          q6_out_a,
          q6_out_b,
          static_cast<int>(in_features),
          static_cast<int>(q5_features_a),
          static_cast<int>(q5_features_b),
          static_cast<int>(q6_features_a),
          static_cast<int>(q6_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q5_q6_mixed_pair_reuse_local32_fixed_meta_attention_decode_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    out_t* q5_out_a,
    out_t* q5_out_b,
    out_t* q6_out_a,
    out_t* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  if (x == nullptr || q5_weight_a == nullptr || q5_weight_b == nullptr ||
      q6_weight_a == nullptr || q6_weight_b == nullptr || q5_out_a == nullptr ||
      q5_out_b == nullptr || q6_out_a == nullptr || q6_out_b == nullptr ||
      rows != 1 || in_features <= 0 || (in_features % QK_K) != 0 ||
      q5_features_a <= 0 || q5_features_b <= 0 || q6_features_a <= 0 ||
      q6_features_b <= 0 || (q5_features_a % 8) != 0 ||
      (q5_features_b % 8) != 0 || (q6_features_a % 8) != 0 ||
      (q6_features_b % 8) != 0 ||
      (q5_features_a + q5_features_b) < (q6_features_a + q6_features_b)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q5_pairs = (q5_features_a + q5_features_b) / 2;
  gguf_q5_q6_mixed_pair_reuse_local32_fixed_meta_attention_decode_out_kernel<uint16_t, out_t>
      <<<dim3(static_cast<unsigned int>(q5_pairs)), dim3(32), 0, stream>>>(
          x,
          q5_weight_a,
          q5_weight_b,
          q6_weight_a,
          q6_weight_b,
          q5_out_a,
          q5_out_b,
          q6_out_a,
          q6_out_b,
          static_cast<int>(in_features),
          static_cast<int>(q5_features_a),
          static_cast<int>(q5_features_b),
          static_cast<int>(q6_features_a),
          static_cast<int>(q6_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q6_q8_mixed_attention_decode_out(
    const uint16_t* x,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    const uint8_t* q8_weight_a,
    const uint8_t* q8_weight_b,
    out_t* q6_out_a,
    out_t* q6_out_b,
    out_t* q8_out_a,
    out_t* q8_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q6_features_a,
    int64_t q6_features_b,
    int64_t q8_features_a,
    int64_t q8_features_b,
    hipStream_t stream) {
  if (x == nullptr || q6_weight_a == nullptr || q6_weight_b == nullptr ||
      q8_weight_a == nullptr || q8_weight_b == nullptr || q6_out_a == nullptr ||
      q6_out_b == nullptr || q8_out_a == nullptr || q8_out_b == nullptr ||
      rows != 1 || in_features <= 0 || (in_features % QK_K) != 0 ||
      q6_features_a <= 0 || q6_features_b <= 0 || q8_features_a <= 0 ||
      q8_features_b <= 0 || (q6_features_a % 8) != 0 ||
      (q6_features_b % 8) != 0 || (q8_features_a % 8) != 0 ||
      (q8_features_b % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q6_blocks = (q6_features_a + q6_features_b) / 8;
  const int64_t q8_blocks = (q8_features_a + q8_features_b) / 8;
  gguf_q6_q8_mixed_attention_decode_out_kernel<uint16_t, out_t>
      <<<dim3(static_cast<unsigned int>(q6_blocks + q8_blocks)), dim3(128), 0, stream>>>(
          x,
          q6_weight_a,
          q6_weight_b,
          q8_weight_a,
          q8_weight_b,
          q6_out_a,
          q6_out_b,
          q8_out_a,
          q8_out_b,
          static_cast<int>(in_features),
          static_cast<int>(q6_features_a),
          static_cast<int>(q6_features_b),
          static_cast<int>(q8_features_a),
          static_cast<int>(q8_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q6_q8_mixed_q6_fixed_meta_attention_decode_out(
    const uint16_t* x,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    const uint8_t* q8_weight_a,
    const uint8_t* q8_weight_b,
    out_t* q6_out_a,
    out_t* q6_out_b,
    out_t* q8_out_a,
    out_t* q8_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q6_features_a,
    int64_t q6_features_b,
    int64_t q8_features_a,
    int64_t q8_features_b,
    hipStream_t stream) {
  if (x == nullptr || q6_weight_a == nullptr || q6_weight_b == nullptr ||
      q8_weight_a == nullptr || q8_weight_b == nullptr || q6_out_a == nullptr ||
      q6_out_b == nullptr || q8_out_a == nullptr || q8_out_b == nullptr ||
      rows != 1 || in_features <= 0 || (in_features % QK_K) != 0 ||
      q6_features_a <= 0 || q6_features_b <= 0 || q8_features_a <= 0 ||
      q8_features_b <= 0 || (q6_features_a % 8) != 0 ||
      (q6_features_b % 8) != 0 || (q8_features_a % 8) != 0 ||
      (q8_features_b % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q6_blocks = (q6_features_a + q6_features_b) / 8;
  const int64_t q8_blocks = (q8_features_a + q8_features_b) / 8;
  gguf_q6_q8_mixed_q6_fixed_meta_attention_decode_out_kernel<uint16_t, out_t>
      <<<dim3(static_cast<unsigned int>(q6_blocks + q8_blocks)), dim3(128), 0, stream>>>(
          x,
          q6_weight_a,
          q6_weight_b,
          q8_weight_a,
          q8_weight_b,
          q6_out_a,
          q6_out_b,
          q8_out_a,
          q8_out_b,
          static_cast<int>(in_features),
          static_cast<int>(q6_features_a),
          static_cast<int>(q6_features_b),
          static_cast<int>(q8_features_a),
          static_cast<int>(q8_features_b));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t, int COL_TILE, int ROW_TILE>
int launch_gguf_q8_0_exact_prefill_tiled_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 1 ||
      in_features <= 0 || (in_features % Q8_0_BLOCK) != 0 || out_features <= 0 ||
      (out_features % COL_TILE) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>(out_features / COL_TILE),
      static_cast<unsigned int>((rows + ROW_TILE - 1) / ROW_TILE));
  gguf_q8_0_exact_prefill_tiled_out_kernel<scalar_t, out_t, COL_TILE, ROW_TILE>
      <<<grid, block, 0, stream>>>(
          x,
          qweight,
          out,
          static_cast<int>(rows),
          static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t, int qtype>
int launch_gguf_k_selected_pack8_gemv_out(
    const scalar_t* x,
    const int64_t* selected,
    const uint8_t* qweight,
    out_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (x == nullptr || selected == nullptr || qweight == nullptr || out == nullptr ||
      x_rows <= 0 || rows <= 0 || (rows % x_rows) != 0 || num_experts <= 0 ||
      in_features <= 0 || out_features <= 0 || (out_features % 8) != 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows));
  gguf_k_selected_pack8_prefill_out_kernel<scalar_t, out_t, qtype><<<grid, block, 0, stream>>>(
      x,
      selected,
      qweight,
      out,
      static_cast<int>(x_rows),
      static_cast<int>(rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features),
      static_cast<int>(out_packed));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t, int qtype>
int launch_gguf_k_selected_pack8_q8_1_dp4a_gemv_out(
    const gguf_q8_1_block* xq,
    const int64_t* selected,
    const uint8_t* qweight,
    out_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  static_assert(qtype == 5 || qtype == 6, "q8_1 selected-pack8 dp4a supports Q5_K/Q6_K");
  if (xq == nullptr || selected == nullptr || qweight == nullptr || out == nullptr ||
      x_rows <= 0 || rows <= 0 || (rows % x_rows) != 0 || num_experts <= 0 ||
      in_features <= 0 || out_features <= 0 || (in_features % QK_K) != 0 ||
      (out_features % 8) != 0 || (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const int64_t q8_blocks_per_row = in_features / Q8_1_BLOCK;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows));
  gguf_k_selected_pack8_q8_1_dp4a_prefill_out_kernel<out_t, qtype><<<grid, block, 0, stream>>>(
      xq,
      selected,
      qweight,
      out,
      static_cast<int>(x_rows),
      static_cast<int>(rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features),
      static_cast<int>(out_packed),
      static_cast<int>(q8_blocks_per_row));
  return static_cast<int>(hipGetLastError());
}


template <typename scalar_t, typename out_t, int qtype, bool selected = false>
int launch_gguf_k_gemv_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream, const int32_t* ids = nullptr, const float* scales = nullptr, int experts = 0) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || out_features <= 0 || !valid_shape ||
      (selected && (!ids || experts <= 0 || rows > 65535)) ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  gguf_k_prefill_out_kernel<scalar_t, out_t, qtype, selected><<<grid, block, 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features), ids, scales, experts);
  return static_cast<int>(hipGetLastError());
}

// Dispatch the row-tile kernel by exact row count (small-B verifier path).
// Supports rows in [2, 8]; rows==1 / rows>8 route to per-row / WMMA elsewhere.
template <typename scalar_t, typename out_t, int qtype>
int launch_gguf_k_gemv_rowtile_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (x == nullptr || qweight == nullptr || out == nullptr || rows < 2 || rows > 8 ||
      in_features <= 0 || out_features <= 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features));
  const int r = static_cast<int>(rows);
  const int infe = static_cast<int>(in_features);
  const int outf = static_cast<int>(out_features);
  if ((out_features % 8) == 0) {
    // Eight columns per block, same bits (see gguf_k_pack8_rows_out_kernel).
    const dim3 pack_grid(static_cast<unsigned int>(out_features >> 3));
    const int packed = static_cast<int>(out_features >> 3);
#define GGUF_K_PACK8_ROWS_CASE(N)                                             \
  case N:                                                                     \
    gguf_k_pack8_rows_out_kernel<scalar_t, out_t, qtype, N>                   \
        <<<pack_grid, block, 0, stream>>>(x, qweight, out, infe, outf, packed); \
    break;
    switch (r) {
      GGUF_K_PACK8_ROWS_CASE(2)
      GGUF_K_PACK8_ROWS_CASE(3)
      GGUF_K_PACK8_ROWS_CASE(4)
      GGUF_K_PACK8_ROWS_CASE(5)
      GGUF_K_PACK8_ROWS_CASE(6)
      GGUF_K_PACK8_ROWS_CASE(7)
      GGUF_K_PACK8_ROWS_CASE(8)
      default:
        return static_cast<int>(hipErrorInvalidValue);
    }
#undef GGUF_K_PACK8_ROWS_CASE
    return static_cast<int>(hipGetLastError());
  }
#define GGUF_K_ROWTILE_CASE(N)                                                \
  case N:                                                                     \
    gguf_k_prefill_out_rowtile_kernel<scalar_t, out_t, qtype, N>              \
        <<<grid, block, 0, stream>>>(x, qweight, out, r, infe, outf);         \
    break;
  switch (r) {
    GGUF_K_ROWTILE_CASE(2)
    GGUF_K_ROWTILE_CASE(3)
    GGUF_K_ROWTILE_CASE(4)
    GGUF_K_ROWTILE_CASE(5)
    GGUF_K_ROWTILE_CASE(6)
    GGUF_K_ROWTILE_CASE(7)
    GGUF_K_ROWTILE_CASE(8)
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
#undef GGUF_K_ROWTILE_CASE
  return static_cast<int>(hipGetLastError());
}

// Dispatch fixed-grid-Y row batching for arbitrary positive prefill lengths.
template <typename scalar_t, typename out_t, int qtype, int ROW_BATCH>
int launch_gguf_k_gemv_rowbatch_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || out_features <= 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(
      static_cast<unsigned int>(out_features),
      static_cast<unsigned int>((rows + ROW_BATCH - 1) / ROW_BATCH));
  gguf_k_prefill_out_rowbatch_kernel<scalar_t, out_t, qtype, ROW_BATCH>
      <<<grid, block, 0, stream>>>(
          x,
          qweight,
          out,
          static_cast<int>(rows),
          static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <
    typename scalar_t,
    typename out_t,
    int qtype,
    int COL_TILE,
    int ROW_BATCH, bool WAVE_SCALE = false>
int launch_gguf_k_gemv_coltile_rowbatch_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                        : ((in_features % QK_K) == 0);
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || !valid_shape || out_features <= 0 ||
      (out_features % COL_TILE) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>(out_features / COL_TILE),
      static_cast<unsigned int>((rows + ROW_BATCH - 1) / ROW_BATCH));
  gguf_k_prefill_out_coltile_rowbatch_kernel<
      scalar_t,
      out_t,
      qtype,
      COL_TILE,
      ROW_BATCH, WAVE_SCALE><<<grid, block, 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

// Complete signed-int32 range admission for the checked dense coltile sibling.
// The kernel narrows weight/activation/output offsets to int32, so every product
// that forms one of those offsets plus the grid dimensions must fit before it is
// safe to launch. Scalar dimensions are validated first, so the packed row byte
// count can never overflow signed int64 for a block-aligned near-INT64_MAX
// in_features. Host dimensions stay int64 on the public ABI.
static bool gguf_k_coltile_checked_int32_admissible(
    int64_t rows, int64_t in_features, int64_t out_features,
    int64_t block_size, int64_t block_bytes, int64_t col_tile,
    int64_t row_batch) {
  const int64_t kInt32Max = static_cast<int64_t>(INT32_MAX);
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || block_size <= 0 ||
      block_bytes <= 0 || col_tile <= 0 || row_batch <= 0) {
    return false;
  }
  if (rows > kInt32Max || in_features > kInt32Max ||
      out_features > kInt32Max || row_batch > kInt32Max) {
    return false;
  }
  if (in_features % block_size != 0 || out_features % col_tile != 0 ||
      rows % row_batch != 0) {
    return false;
  }
  if (rows > kInt32Max - (row_batch - 1)) {
    return false;
  }
  // Float activation and output byte ranges. in_features/out_features are
  // already <= INT32_MAX, so the *4 cannot overflow int64.
  if (rows > kInt32Max / (in_features * 4)) {
    return false;
  }
  if (rows > kInt32Max / (out_features * 4)) {
    return false;
  }
  // Packed raw-weight byte range, formed only after the range checks above.
  const int64_t blocks_per_row = in_features / block_size;
  if (blocks_per_row > kInt32Max / block_bytes) {
    return false;
  }
  const int64_t row_bytes = blocks_per_row * block_bytes;
  if (out_features > kInt32Max / row_bytes) {
    return false;
  }
  return true;
}

template <
    typename scalar_t,
    typename out_t,
    int qtype,
    int COL_TILE,
    int ROW_BATCH, bool WAVE_SCALE = false,
    bool DPP_REDUCTION = false, typename index_t = int64_t,
    bool FULL_ROWS = false>
int launch_gguf_k_gemv_coltile_rowbatch_pipelined_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                        : ((in_features % QK_K) == 0);
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || !valid_shape || out_features <= 0 ||
      (out_features % COL_TILE) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if constexpr (std::is_same<index_t, int>::value) {
    const int64_t checked_block_size = (qtype == 8) ? Q8_0_BLOCK : QK_K;
    const int64_t checked_block_bytes =
        (qtype == 8) ? Q8_0_BLOCK_BYTES
                     : ((qtype == 5) ? Q5_K_BLOCK_BYTES : Q6_K_BLOCK_BYTES);
    if (!gguf_k_coltile_checked_int32_admissible(
            rows, in_features, out_features, checked_block_size,
            checked_block_bytes, COL_TILE, ROW_BATCH)) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  }
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>(out_features / COL_TILE),
      static_cast<unsigned int>((rows + ROW_BATCH - 1) / ROW_BATCH));
  gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel<
      scalar_t,
      out_t,
      qtype,
      COL_TILE,
      ROW_BATCH, WAVE_SCALE, DPP_REDUCTION, index_t,
      FULL_ROWS><<<grid, block, 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t, int COL_TILE, int ROW_BATCH>
int launch_gguf_q6_k_gemv_coltile_rowbatch_dpp_wave_reduction_out(
    const uint16_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % COL_TILE) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>(out_features / COL_TILE),
      static_cast<unsigned int>((rows + ROW_BATCH - 1) / ROW_BATCH));
  gguf_q6_k_prefill_out_coltile_rowbatch_dpp_wave_reduction_kernel<
      out_t,
      COL_TILE,
      ROW_BATCH><<<grid, block, 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t, int COL_TILE, int ROW_BATCH>
int launch_gguf_q6_k_gemv_coltile_rowbatch_dpp_wave_reduction_full_group_compute_out(
    const uint16_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows != 512 ||
      in_features <= 0 || (in_features % QK_K) != 0 || out_features <= 0 ||
      (out_features % COL_TILE) != 0 || (rows % ROW_BATCH) != 0 ||
      threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>(out_features / COL_TILE),
      static_cast<unsigned int>(rows / ROW_BATCH));
  gguf_q6_k_prefill_out_coltile_rowbatch_dpp_wave_reduction_full_group_compute_kernel<
      out_t,
      COL_TILE,
      ROW_BATCH><<<grid, block, 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t, int qtype>
int launch_gguf_k_selected_gemv_out(
    const scalar_t* x,
    const int64_t* selected,
    const uint8_t* qweight,
    out_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (x == nullptr || selected == nullptr || qweight == nullptr || out == nullptr ||
      x_rows <= 0 || rows <= 0 || (rows % x_rows) != 0 || num_experts <= 0 ||
      in_features <= 0 || out_features <= 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  // Each routed down row owns its input, just as in the singleton launch.
  // The one-wave kernel retains the logical 128-thread accumulation order.
  if constexpr (qtype == 6 && std::is_same_v<scalar_t, uint16_t> &&
                std::is_same_v<out_t, uint16_t>) {
    if (x_rows == rows && rows > 8 && rows <= 64 && num_experts == 256 &&
        in_features == 512 && out_features == 2048 && threads == 128) {
      down_k512_block_t32_decode_kernel<6, 1><<<grid, 32, 0, stream>>>(
          x, selected, qweight, out);
      return static_cast<int>(hipGetLastError());
    }
  }
  gguf_k_selected_prefill_out_kernel<scalar_t, out_t, qtype><<<grid, block, 0, stream>>>(
      x,
      selected,
      qweight,
      out,
      static_cast<int>(x_rows),
      static_cast<int>(rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t, int ROW_BATCH = 1, bool BUNDLE = false, bool REGISTER_WEIGHTS = false>
int launch_gguf_k_selected_grouped_gemv_out(
    const scalar_t* x,
    const int64_t* expert_start,
    const int64_t* lane_to_row,
    const uint8_t* qweight,
    out_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (in_features % Q8_0_BLOCK) == 0;
  if (x == nullptr || expert_start == nullptr || qweight == nullptr ||
      out == nullptr || x_rows <= 0 ||
      rows <= 0 || (rows % x_rows) != 0 || num_experts <= 0 ||
      in_features <= 0 || out_features <= 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256) ||
      (REGISTER_WEIGHTS && (threads != 128 || in_features != 640))) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(
      static_cast<unsigned int>(out_features),
      static_cast<unsigned int>(num_experts));
  gguf_k_selected_grouped_prefill_out_kernel<scalar_t, out_t, ROW_BATCH, BUNDLE, REGISTER_WEIGHTS><<<grid, block, 0, stream>>>(
      x,
      expert_start,
      lane_to_row,
      qweight,
      out,
      static_cast<int>(x_rows),
      static_cast<int>(rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t, int qtype>
int launch_gguf_k_selected_silu_gemv_out(
    const scalar_t* gate,
    const scalar_t* up,
    const int64_t* selected,
    const uint8_t* qweight,
    out_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  const bool valid_shape = (qtype == 8) ? ((in_features % Q8_0_BLOCK) == 0)
                                       : ((in_features % QK_K) == 0);
  if (gate == nullptr || up == nullptr || selected == nullptr || qweight == nullptr ||
      out == nullptr || x_rows <= 0 || rows <= 0 || (rows % x_rows) != 0 ||
      num_experts <= 0 || in_features <= 0 || out_features <= 0 || !valid_shape ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  gguf_k_selected_silu_prefill_out_kernel<scalar_t, out_t, qtype><<<grid, block, 0, stream>>>(
      gate,
      up,
      selected,
      qweight,
      out,
      static_cast<int>(x_rows),
      static_cast<int>(rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

static int launch_q8_0_iu8_wmma_prefill_f32_f32(
    const float* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || (in_features % 32) != 0 || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t row_tiles = (rows + 15) / 16;
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>((out_features + 127) / 128),
      static_cast<unsigned int>(row_tiles));
  hipLaunchKernelGGL(
      (q8_0_iu8_wmma_prefill_f32_f32_kernel),
      grid, block, 0, stream,
      x, qweight, out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

// Same per-thread FMA order, wave reduction tree, and ordered wave sum as
// raw pack8. Fixed K folds row strides; the pipeline overlaps adjacent loads
// without regrouping any products.
template <int K, int Threads, bool WaveScale, bool Pipeline = false>
__global__ __launch_bounds__(Threads, 2) void gguf_q8_0_pack8_fixed_dpp_decode_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y) {
  constexpr int Cols = 8, Waves = Threads / 32;
  constexpr int RowBytes = K / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int col = blockIdx.x * Cols;
  const uint8_t* base = w + col * RowBytes;
  float acc[1][Cols] = {};
  const auto load = [&](int k, float (&weights)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
      if constexpr (WaveScale) weights[c] = q8_0_weight_wave_scale(base + c * RowBytes, k);
      else weights[c] = q8_0_weight(base + c * RowBytes, k);
    }
  };
  const auto add = [&](float v, const float (&weights)[Cols]) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) acc[0][c] += v * weights[c];
  };
  if constexpr (Pipeline) {
    static_assert(K % (2 * Threads) == 0);
    float wa[Cols], wb[Cols];
    load(tid, wa);
    float xa = x[tid];
#pragma unroll 1
    for (int p = 0; p < K / (2 * Threads) - 1; ++p) {
      const int i = tid + 2 * p * Threads;
      load(i + Threads, wb);
      const float xb = x[i + Threads];
      add(xa, wa);
      load(i + 2 * Threads, wa);
      xa = x[i + 2 * Threads];
      add(xb, wb);
    }
    load(tid + K - Threads, wb);
    const float xb = x[tid + K - Threads];
    add(xa, wa);
    add(xb, wb);
  } else {
#pragma unroll 1
    for (int i = tid; i < K; i += Threads) {
      float weights[Cols];
      load(i, weights);
      add(x[i], weights);
    }
  }
  h7c_reduce_wave_accumulators_dpp<1, Cols>(acc);
#if defined(__gfx1151__)
  // Narrow projections benefit from one publisher per output. Preserve the
  // order of the wave sums, and use consecutive sums for the eight-wave tile.
  if constexpr (K == 512 || Threads == 256) {
    __shared__ float partials[Waves * Cols];
    const auto slot = [](int g, int c) {
      if constexpr (Threads == 256) return c * Waves + g;
      else return g * Cols + c;
    };
    if (lane == 0) {
#pragma unroll
      for (int c = 0; c < Cols; ++c) partials[slot(wave, c)] = acc[0][c];
    }
    __syncthreads();
    if (tid < Cols) {
      float v = 0.0f;
#pragma unroll
      for (int g = 0; g < Waves; ++g) v += partials[slot(g, tid)];
      y[col + tid] = v;
    }
    return;
  }
#endif
  __shared__ float sums[Waves][Cols];
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) sums[wave][c] = acc[0][c];
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
      float v = 0.0f;
#pragma unroll
      for (int g = 0; g < Waves; ++g) v += sums[g][c];
      y[col + c] = v;
    }
  }
}

// The two K128 steps within each Q6_K block share the super-scale.
// Preserve the parent lane's increasing K order and ordered wave sum.
template<int Rows, int Cols>
__global__ __launch_bounds__(128, 2) void q6_k_vocab_k2048_pair_dpp_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ w, float* __restrict__ y, int n) {
  constexpr int K = 2048, Blocks = K / QK_K;
  static_assert(Rows * Cols <= 128);
  constexpr int RowBytes = Blocks * Q6_K_BLOCK_BYTES;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int c0 = blockIdx.x * Cols;
  const auto* base = w + c0 * RowBytes;
  float acc[Rows][Cols] = {};
#pragma unroll 1
  for (int b = 0; b < Blocks; ++b) {
    float x0[Rows], x1[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      x0[r] = x[r * K + b * QK_K + tid];
      x1[r] = x[r * K + b * QK_K + tid + 128];
    }
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
      const auto* block = base + c * RowBytes + b * Q6_K_BLOCK_BYTES;
      const float d = fp16_bytes_to_float(block + 208);
      const auto* scales = reinterpret_cast<const int8_t*>(block + 192);
      const int q0 = q6_k_quant_from_block(block, tid);
      const int q1 = q6_k_quant_from_block(block, tid + 128);
      const float w0 = d * static_cast<float>(static_cast<int>(scales[tid >> 4]) * q0);
      const float w1 = d * static_cast<float>(static_cast<int>(scales[(tid >> 4) + 8]) * q1);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        acc[r][c] += x0[r] * w0;
        acc[r][c] += x1[r] * w1;
      }
    }
  }
  h7c_reduce_wave_accumulators_dpp<Rows, Cols>(acc);
  __shared__ float sums[4][Rows * Cols];
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int c = 0; c < Cols; ++c) sums[wave][r * Cols + c] = acc[r][c];
    }
  }
  __syncthreads();
  if (tid < Rows * Cols) {
    float total = 0.0f;
#pragma unroll
    for (int wave_idx = 0; wave_idx < 4; ++wave_idx) total += sums[wave_idx][tid];
    y[(tid / Cols) * n + c0 + tid % Cols] = total;
  }
}

// Reuse each decoded Q5_K group across 128 tokens. Four waves each own
// 64 tokens x 32 outputs. BF16 staging retains the input exponent range.
__global__ void q5_k_wmma128_kernel(const uint16_t* x, const uint8_t* w,
                                    uint16_t* y, int rows, int k, int n) {
  using Fragment = uint16_t __attribute__((ext_vector_type(16)));
  using Acc = float __attribute__((ext_vector_type(8)));
  __shared__ uint16_t xs[128][40];
  __shared__ uint16_t ws[64][40];
  const int tid = threadIdx.x, lane = tid & 15;
  const int m0 = blockIdx.y * 128, n0 = blockIdx.x * 64;
  const int wm = (tid / 64) * 64, wn = ((tid / 32) & 1) * 32;
  Acc acc[4][2] = {};
  for (int base = 0; base < k; base += 32) {
    const int row = min(m0 + tid, rows - 1);
    const int col = min(n0 + tid / 2, n - 1);
    const uint8_t* block = w + (int64_t(col) * (k / 256) + base / 256) * Q5_K_BLOCK_BYTES;
    const int group = (base / 32) & 7;
    const float scale = fp16_bytes_to_float(block) * q4_k_scale(block + 4, group);
    const float bias = fp16_bytes_to_float(block + 2) * q4_k_min(block + 4, group);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int i = (tid & 1) * 16 + j;
      ws[tid / 2][i] = float_to_bf16_bits(scale * q5_k_quant(block, group, i) - bias);
      xs[tid][j] = x[int64_t(row) * k + base + j];
      xs[tid][16 + j] = x[int64_t(row) * k + base + 16 + j];
    }
    __syncthreads();
    #pragma unroll
    for (int offset = 0; offset < 32; offset += 16) {
      Fragment a[2], b[4];
      #pragma unroll
      for (int i = 0; i < 2; ++i)
        __builtin_memcpy(&a[i], &ws[wn + i * 16 + lane][offset], sizeof(Fragment));
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        __builtin_memcpy(&b[i], &xs[wm + i * 16 + lane][offset], sizeof(Fragment));
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[j], b[i], acc[i][j]);
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = m0 + wm + i * 16 + lane;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      #pragma unroll
      for (int v = 0; v < 8; ++v) {
        const int col = n0 + wn + j * 16 + v * 2 + ((tid >> 4) & 1);
        if (row < rows && col < n) y[int64_t(row) * n + col] = float_to_bf16_bits(acc[i][j][v]);
      }
    }
  }
}


// Small-M hyper-connection verify kernels: rows 2..8 share one Q8_0 weight
// stream across the token rows with wave32 WMMA, while T=1 keeps the exact
// decode owner. Down splits K into deterministic partial buffers (no atomics)
// and reduces them in fixed split order; up computes all four branches for a
// hidden-column tile so the sigmoid-gated mean stays in registers.
using gr_half16_t = half_t __attribute__((ext_vector_type(16)));
using gr_float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gr_half16_t gr_load_act_half16(const float* p) {
  gr_half16_t out;
#pragma unroll
  for (int i = 0; i < 16; ++i) out[i] = static_cast<half_t>(p[i]);
  return out;
}

__device__ __forceinline__ gr_half16_t gr_dequant_q8_half16(
    const uint8_t* block, int k_off) {
  gr_half16_t out;
  const half_t d = static_cast<half_t>(fp16_bytes_to_float(block));
  const int8_t* qs = reinterpret_cast<const int8_t*>(block + 2);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    out[i] = static_cast<half_t>(d * static_cast<half_t>(
        static_cast<float>(qs[k_off + i])));
  }
  return out;
}

__device__ __forceinline__ float gr_wmma_finite_or_repair_q8(
    float value, const float* x, const uint8_t* qweight,
    int row, int col, int in_features) {
  if ((__float_as_uint(value) & 0x7f800000U) != 0x7f800000U) return value;
  const int blocks = in_features / Q8_0_BLOCK;
  const uint8_t* weight_row = qweight +
      static_cast<int64_t>(col) * blocks * Q8_0_BLOCK_BYTES;
  const float* input = x + static_cast<int64_t>(row) * in_features;
  float sum = 0.0f;
  for (int block = 0; block < blocks; ++block) {
    const uint8_t* raw = weight_row + block * Q8_0_BLOCK_BYTES;
    const float scale = fp16_bytes_to_float(raw);
    const int8_t* quants = reinterpret_cast<const int8_t*>(raw + 2);
    for (int k = 0; k < Q8_0_BLOCK; ++k) {
      sum = fmaf(input[block * Q8_0_BLOCK + k],
                 scale * static_cast<float>(quants[k]), sum);
    }
  }
  return sum;
}

__global__ __launch_bounds__(32, 8)
void qwen4_exp_gr_down_wmma_partial_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ qweight,
    float* __restrict__ partial, int rows, int in_features, int low_rank,
    int split_k) {
  const int tid = threadIdx.x;
  const int out_start = blockIdx.x * 16;
  const int split = blockIdx.y;
  const int row = tid & 15;
  const int half = tid >> 4;
  const int blocks_per_row = in_features / Q8_0_BLOCK;
  const int64_t row_bytes =
      static_cast<int64_t>(blocks_per_row) * Q8_0_BLOCK_BYTES;
  const int b0 = (split * blocks_per_row) / split_k;
  const int b1 = ((split + 1) * blocks_per_row) / split_k;
  const int safe_row = row < rows ? row : 0;
  const int safe_col = out_start + (tid & 15);
  const uint8_t* w_base = qweight + static_cast<int64_t>(safe_col) * row_bytes;
  const float* x_row = x + static_cast<int64_t>(safe_row) * in_features;
  gr_float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int blk = b0; blk < b1; ++blk) {
    const uint8_t* block_ptr =
        w_base + static_cast<int64_t>(blk) * Q8_0_BLOCK_BYTES;
    const int g_k_base = blk * Q8_0_BLOCK;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int k_off = kt * 16;
      const gr_half16_t b_reg = gr_load_act_half16(x_row + g_k_base + k_off);
      const gr_half16_t a_reg = gr_dequant_q8_half16(block_ptr, k_off);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
    }
  }
  if (row < rows) {
    const int64_t base =
        (static_cast<int64_t>(split) * rows + row) * low_rank + out_start;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = 2 * j + half;
      if (out_start + col < low_rank) partial[base + col] = acc[j];
    }
  }
}

__global__ __launch_bounds__(128, 4)
void qwen4_exp_gr_down_wmma_reduce_silu_kernel(
    const float* __restrict__ partial, const float* __restrict__ x,
    const uint8_t* __restrict__ qweight, float* __restrict__ low_rank_out,
    int rows, int in_features, int low_rank, int split_k, float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * low_rank) return;
  const int row = idx / low_rank;
  const int col = idx - row * low_rank;
  float sum = 0.0f;
  for (int split = 0; split < split_k; ++split) {
    sum += partial[(static_cast<int64_t>(split) * rows + row) * low_rank + col];
  }
  sum = gr_wmma_finite_or_repair_q8(sum, x, qweight, row, col, in_features);
  const float value = sum * scale;
  low_rank_out[idx] = value / (1.0f + expf(-value));
}

}  // namespace

extern "C" int hipengine_gguf_q5_k_wmma128_bf16_bf16_out(
    const uint16_t* x, const uint8_t* w, uint16_t* y, int64_t rows,
    int64_t k, int64_t n, int64_t threads, hipStream_t stream) {
  if (!x || !w || !y || rows <= 0 || rows > 128 * 65535 || k <= 0 || k % 256 ||
      k > INT32_MAX || n <= 0 || n > INT32_MAX || threads != 128) return hipErrorInvalidValue;
  hipLaunchKernelGGL(q5_k_wmma128_kernel, dim3((n + 63) / 64, (rows + 127) / 128),
                     dim3(128), 0, stream, x, w, y, int(rows), int(k), int(n));
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q6_k_vocab_pack8_k2048_pair_dpp_f32_f32_out(
    const float* x, const uint8_t* w, float* y, int64_t rows, int64_t k,
    int64_t n, int64_t threads, hipStream_t stream) {
  if (!x || !w || !y || rows != 1 || k != 2048 || n <= 0 || n % 8 ||
      n > INT32_MAX / (8 * Q6_K_BLOCK_BYTES) || threads != 128) {
    return hipErrorInvalidValue;
  }
  hipLaunchKernelGGL((q6_k_vocab_k2048_pair_dpp_kernel<1, 8>), dim3(n / 8), dim3(128),
                     0, stream, x, w, y, n);
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q6_k_vocab_verify_pair_dpp_f32_f32_out(
    const float* x, const uint8_t* w, float* y, int64_t rows, int64_t k,
    int64_t n, int64_t threads, hipStream_t stream) {
  if (!x || !w || !y || rows < 2 || rows > 4 || k != 2048 || n <= 0 || n % 8 ||
      n > INT32_MAX / (8 * Q6_K_BLOCK_BYTES) || threads != 128) {
    return hipErrorInvalidValue;
  }
  // Four rows use a smaller column tile to limit live accumulators.
  if (rows == 4) {
    q6_k_vocab_k2048_pair_dpp_kernel<4, 4><<<n / 4, 128, 0, stream>>>(x, w, y, n);
  } else if (rows == 3) {
    q6_k_vocab_k2048_pair_dpp_kernel<3, 8><<<n / 8, 128, 0, stream>>>(x, w, y, n);
  } else {
    q6_k_vocab_k2048_pair_dpp_kernel<2, 8><<<n / 8, 128, 0, stream>>>(x, w, y, n);
  }
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_pack8_gemv_fixed_dpp_f32_f32_out(
    const float* x, const uint8_t* w, float* y, int64_t rows, int64_t k,
    int64_t n, int64_t threads, hipStream_t stream) {
  if (!x || !w || !y || rows != 1) return hipErrorInvalidValue;
  if (k == 2048 && threads == 128 && (n == 8192 || n == 4096)) {
    hipLaunchKernelGGL((gguf_q8_0_pack8_fixed_dpp_decode_kernel<2048, 128, true, true>),
                       dim3(n / 8), dim3(128), 0, stream, x, w, y);
  } else if (k == 4096 && n == 2048 && threads == 128) {
    hipLaunchKernelGGL((gguf_q8_0_pack8_fixed_dpp_decode_kernel<4096, 128, false>),
                       dim3(256), dim3(128), 0, stream, x, w, y);
  } else if (k == 2048 && n == 512 && threads == 256) {
    hipLaunchKernelGGL((gguf_q8_0_pack8_fixed_dpp_decode_kernel<2048, 256, true, true>),
                       dim3(64), dim3(256), 0, stream, x, w, y);
  } else if (k == 512 && n == 2048 && threads == 128) {
    hipLaunchKernelGGL((gguf_q8_0_pack8_fixed_dpp_decode_kernel<512, 128, true>),
                       dim3(256), dim3(128), 0, stream, x, w, y);
  } else {
    return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_pack8_conv_f32_f32_out(
    const float* x, const uint8_t* w, float* y, float* history, const float* taps,
    int n, int m, int width, float scale, hipStream_t stream) {
  if (!x || !w || !y || !history || !taps || n <= 0 || n % 32 || m <= 0 || m % 8 || width <= 0 || width > 16)
    return hipErrorInvalidValue;
  gguf_q8_0_pack8_conv<<<m / 8, 128, 0, stream>>>(x, w, y, history, taps, n, m, width, scale);
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_group5_pack8_f32_f32_out(
    const float* x0, const uint8_t* w0, float* y0, int m0,
    const float* x1, const uint8_t* w1, float* y1, int m1,
    const float* x2, const uint8_t* w2, float* y2, int m2,
    const float* x3, const uint8_t* w3, float* y3, int m3,
    const float* x4, const uint8_t* w4, float* y4, int m4, int width, hipStream_t stream) {
  const int blocks = m0 / 8 + m1 / 8 + m2 / 8 + m3 / 8 + m4 / 8;
  gguf_q8_0_group5_pack8_kernel<<<blocks, 128, 0, stream>>>(
      Pack8Projection{x0, w0, y0, m0 / 8}, Pack8Projection{x1, w1, y1, m1 / 8},
      Pack8Projection{x2, w2, y2, m2 / 8}, Pack8Projection{x3, w3, y3, m3 / 8},
      Pack8Projection{x4, w4, y4, m4 / 8}, width);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_group4_pack8_f32_f32_out(
    const float* x0, const uint8_t* w0, float* y0, int m0,
    const float* x1, const uint8_t* w1, float* y1, int m1,
    const float* x2, const uint8_t* w2, float* y2, int m2,
    const float* x3, const uint8_t* w3, float* y3, int m3, int width, hipStream_t stream) {
  const int blocks = m0 / 8 + m1 / 8 + m2 / 8 + m3 / 8;
  gguf_q8_0_group4_pack8_kernel<<<blocks, 128, 0, stream>>>(
      Pack8Projection{x0, w0, y0, m0 / 8}, Pack8Projection{x1, w1, y1, m1 / 8},
      Pack8Projection{x2, w2, y2, m2 / 8}, Pack8Projection{x3, w3, y3, m3 / 8}, width);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_iu8_wmma_prefill_f32_f32(
    const void* x,
    const void* qweight,
    void* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_q8_0_iu8_wmma_prefill_f32_f32(
      static_cast<const float*>(x),
      static_cast<const uint8_t*>(qweight),
      static_cast<float*>(out),
      rows, in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q8_0_iu8_wmma_prefill_f32_f32_t(
    const void* x,
    const void* qweight,
    void* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  (void)threads;  // fixed 128-thread launch; accepted for ABI compatibility
  return launch_q8_0_iu8_wmma_prefill_f32_f32(
      static_cast<const float*>(x),
      static_cast<const uint8_t*>(qweight),
      static_cast<float*>(out),
      rows, in_features, out_features, stream);
}

template <int qtype, bool shared_input = false>
static int launch_selected_tile4(const float* x, const uint8_t* weights, float* out, const int32_t* tiles,
                                 const float* scales, int tile_count, int rows, int experts, int inputs,
                                 int outputs, int routes_per_input, hipStream_t stream) {
  constexpr int block_size = qtype == 8 ? Q8_0_BLOCK : QK_K;
  if (!x || !weights || !out || !tiles || tile_count <= 0 || tile_count > 65535 || rows <= 0 ||
      experts <= 0 || inputs <= 0 || inputs % block_size || outputs <= 0 ||
      routes_per_input <= 0 || rows % routes_per_input) return hipErrorInvalidValue;
  if (outputs >= 2048 && outputs % 2 == 0) {
    gguf_k_selected_tile4_f32_kernel<qtype, 2, shared_input><<<dim3(outputs / 2, tile_count), 128, 0, stream>>>(
        x, weights, out, tiles, scales, rows, experts, inputs, outputs, routes_per_input);
    return hipGetLastError();
  }
  gguf_k_selected_tile4_f32_kernel<qtype, 1, shared_input><<<dim3(outputs, tile_count), 128, 0, stream>>>(
      x, weights, out, tiles, scales, rows, experts, inputs, outputs, routes_per_input);
  return hipGetLastError();
}

#define HIPENGINE_GGUF_K_SELECTED_RAW_F32(NAME, QTYPE) \
extern "C" int hipengine_##NAME##_selected_raw_f32_f32_out( \
    const float* x, const uint8_t* weights, float* out, const int32_t* ids, const float* scales, \
    int64_t rows, int experts, int64_t inputs, int64_t outputs, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<float, float, QTYPE, true>( \
      x, weights, out, rows, inputs, outputs, threads, stream, ids, scales, experts); \
} \
extern "C" int hipengine_##NAME##_selected_tile4_raw_f32_f32_out( \
    const float* x, const uint8_t* weights, float* out, const int32_t* tiles, const float* scales, \
    int tile_count, int rows, int experts, int inputs, int outputs, hipStream_t stream) { \
  return launch_selected_tile4<QTYPE>(x, weights, out, tiles, scales, tile_count, rows, experts, inputs, \
                                       outputs, 1, stream); \
} \
extern "C" int hipengine_##NAME##_selected_tile4_shared_input_raw_f32_f32_out( \
    const float* x, const uint8_t* weights, float* out, const int32_t* tiles, const float* scales, \
    int tile_count, int rows, int experts, int inputs, int outputs, int routes_per_input, hipStream_t stream) { \
  return launch_selected_tile4<QTYPE, true>(x, weights, out, tiles, scales, tile_count, rows, experts, inputs, \
                                             outputs, routes_per_input, stream); \
}

HIPENGINE_GGUF_K_SELECTED_RAW_F32(gguf_q8_0, 8)
HIPENGINE_GGUF_K_SELECTED_RAW_F32(gguf_q5_k, 5)
#undef HIPENGINE_GGUF_K_SELECTED_RAW_F32

#define HIPENGINE_GGUF_K_EXPORTS(NAME, QTYPE) \
extern "C" int hipengine_##NAME##_gemv_f32_f32_out( \
    const float* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<float, float, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_f32_fp16_out( \
    const float* x, const uint8_t* qweight, half_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<float, half_t, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_fp16_f32_out( \
    const half_t* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<half_t, float, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_fp16_fp16_out( \
    const half_t* x, const uint8_t* qweight, half_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<half_t, half_t, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_bf16_f32_out( \
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<uint16_t, float, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_bf16_fp16_out( \
    const uint16_t* x, const uint8_t* qweight, half_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<uint16_t, half_t, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_bf16_bf16_out( \
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_out<uint16_t, uint16_t, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_dual_gemv_f32_f32_out( \
    const float* x, const uint8_t* qweight_a, const uint8_t* qweight_b, \
    float* out_a, float* out_b, int64_t rows, int64_t in_features, \
    int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_dual_gemv_out<float, float, QTYPE>( \
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_dual_gemv_bf16_bf16_out( \
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b, \
    uint16_t* out_a, uint16_t* out_b, int64_t rows, int64_t in_features, \
    int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_dual_gemv_out<uint16_t, uint16_t, QTYPE>( \
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_pack8_gemv_f32_f32_out( \
    const float* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_pack8_gemv_out<float, float, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_pack8_gemv_bf16_f32_out( \
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_pack8_gemv_out<uint16_t, float, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_pack8_gemv_bf16_bf16_out( \
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_pack8_gemv_out<uint16_t, uint16_t, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_selected_pack8_gemv_bf16_bf16_out( \
    const uint16_t* x, const int64_t* selected, const uint8_t* qweight, uint16_t* out, \
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features, \
    int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_selected_pack8_gemv_out<uint16_t, uint16_t, QTYPE>( \
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_selected_gemv_bf16_bf16_out( \
    const uint16_t* x, const int64_t* selected, const uint8_t* qweight, uint16_t* out, \
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features, \
    int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_selected_gemv_out<uint16_t, uint16_t, QTYPE>( \
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_selected_silu_gemv_bf16_bf16_out( \
    const uint16_t* gate, const uint16_t* up, const int64_t* selected, const uint8_t* qweight, uint16_t* out, \
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features, \
    int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_selected_silu_gemv_out<uint16_t, uint16_t, QTYPE>( \
      gate, up, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_rowtile_bf16_bf16_out( \
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_rowtile_out<uint16_t, uint16_t, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_rowtile_bf16_f32_out( \
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_rowtile_out<uint16_t, float, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_rowtile_f32_f32_out( \
    const float* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_rowtile_out<float, float, QTYPE>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
}

HIPENGINE_GGUF_K_EXPORTS(gguf_q8_0, 8)
HIPENGINE_GGUF_K_EXPORTS(gguf_q5_k, 5)
HIPENGINE_GGUF_K_EXPORTS(gguf_q6_k, 6)

extern "C" int hipengine_gguf_q8_0_selected_pack8_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_selected_pack8_gemv_out<float, float, 8>(
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_head_pairrows_f32(
    const float* x, const uint8_t* qweight, float* out, int64_t tokens,
    int64_t heads, int64_t in_features, int64_t out_features, hipStream_t stream) {
  if (!x || !qweight || !out || tokens < 1 || tokens > 131070 || heads < 1 || heads > 65535 ||
      in_features < 32 || in_features > INT32_MAX / 2 || in_features % 32 ||
      out_features < 8 || out_features > INT32_MAX || out_features % 8) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(out_features / 8, heads, (tokens + 1) / 2);
  gguf_q8_0_head_pairrows_f32_kernel<<<grid, 128, 0, stream>>>(
      x, qweight, out, static_cast<int>(tokens), static_cast<int>(heads),
      static_cast<int>(in_features), static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_head_fourrows_f32(
    const float* x, const uint8_t* qweight, float* out, int64_t tokens,
    int64_t heads, int64_t in_features, int64_t out_features, hipStream_t stream) {
  if (!x || !qweight || !out || tokens < 4 || tokens > 131068 || tokens % 4 ||
      heads < 1 || heads > 65535 || in_features < 32 || in_features > INT32_MAX / 2 ||
      in_features % 32 || out_features < 8 || out_features > INT32_MAX || out_features % 8) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t row_bytes = (in_features / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES;
  const int64_t rows = tokens * heads;
  if (in_features > INT64_MAX / sizeof(float) / rows ||
      out_features > INT64_MAX / sizeof(float) / rows ||
      out_features > INT64_MAX / heads / row_bytes) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(out_features / 8, heads, tokens / 4);
  gguf_q8_0_head_fourrows_f32_kernel<<<grid, 128, 0, stream>>>(
      x, qweight, out, static_cast<int>(heads), static_cast<int>(in_features), static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q5_k_selected_k2048_dpp_decode_bf16_bf16_out(
    const uint16_t* x, const int64_t* selected, const uint8_t* qweight, uint16_t* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  if (!x || !selected || !qweight || !out || x_rows != 1 || rows != 8 ||
      experts != 256 || in_features != 2048 || out_features != 512 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL((gguf_k_selected_prefill_out_kernel<uint16_t, uint16_t, 5, true>),
      dim3(512, 8), dim3(128), 0, stream, x, selected, qweight, out, 1, 8, 256, 2048, 512);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q5_k_selected_k2048_block_t32_decode_bf16_bf16_out(
    const uint16_t* x, const int64_t* selected, const uint8_t* qweight, uint16_t* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  // The selected-GEMV ABI still requests 128 logical threads.
  if (!x || !selected || !qweight || !out || x_rows != 1 || rows != 8 ||
      experts != 256 || in_features != 2048 || out_features != 512 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(q5_gate_k2048_block_t32_decode_kernel, dim3(512, 8),
      dim3(32), 0, stream, x, selected, qweight, out);
  return static_cast<int>(hipGetLastError());
}

#define DOWN_K512_BLOCK_ENTRY(Q, C) \
extern "C" int hipengine_gguf_q##Q##_k_selected_k512_block_t32_decode_bf16_bf16_out( \
    const uint16_t* x, const int64_t* selected, const uint8_t* weight, uint16_t* out, \
    int64_t x_rows, int64_t rows, int64_t experts, int64_t k, int64_t n, \
    int64_t threads, hipStream_t stream) { \
  if (!x || !selected || !weight || !out || x_rows != 8 || rows != 8 || \
      experts != 256 || k != 512 || n != 2048 || threads != 128) { \
    return static_cast<int>(hipErrorInvalidValue); \
  } \
  hipLaunchKernelGGL((down_k512_block_t32_decode_kernel<Q, C>), \
      dim3(2048 / C, 8), dim3(32), 0, stream, x, selected, weight, out); \
  return static_cast<int>(hipGetLastError()); \
}
DOWN_K512_BLOCK_ENTRY(5, 2)
DOWN_K512_BLOCK_ENTRY(6, 1)
#undef DOWN_K512_BLOCK_ENTRY

extern "C" int hipengine_gguf_q8_0_selected_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_selected_gemv_out<float, float, 8>(
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream);
}

template <int qtype>
static int launch_gguf_k_selected_grouped_row4_bf16(
    const uint16_t* x, const int64_t* expert_start, const int64_t* lane_to_row,
    const uint8_t* weights, uint16_t* output,
    int64_t x_rows, int64_t rows, int64_t experts,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  if (!x || !expert_start || !weights || !output || x_rows <= 0 ||
      rows <= 0 || rows % x_rows != 0 || experts <= 0 ||
      in_features <= 0 || in_features % QK_K != 0 || out_features <= 0 ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(out_features),
                  static_cast<unsigned int>(experts));
  gguf_k_selected_grouped_row4_bf16_kernel<qtype><<<grid, threads, 0, stream>>>(
      x, expert_start, lane_to_row, weights, output, x_rows, rows, experts,
      in_features, out_features);
  return static_cast<int>(hipGetLastError());
}

#define DEFINE_SELECTED_GROUPED_ROW4(QUANT, QTYPE)                              \
extern "C" int hipengine_gguf_##QUANT##_selected_grouped_row4_gemv_bf16_bf16_out( \
    const uint16_t* x, const int64_t* expert_start, const int64_t* lane_to_row, \
    const uint8_t* weights, uint16_t* output,                                  \
    int64_t x_rows, int64_t rows, int64_t experts, int64_t in_features,          \
    int64_t out_features, int64_t threads, hipStream_t stream) {                \
  return launch_gguf_k_selected_grouped_row4_bf16<QTYPE>(                        \
      x, expert_start, lane_to_row, weights, output, x_rows, rows, experts,       \
      in_features, out_features, threads, stream);                             \
}

DEFINE_SELECTED_GROUPED_ROW4(q5_k, 5)
DEFINE_SELECTED_GROUPED_ROW4(q6_k, 6)
#undef DEFINE_SELECTED_GROUPED_ROW4

template <int qtype, int tile_rows, int cols, bool dpp, bool coalesced = false>
static void launch_k512_reuse(
    const uint16_t* x, const int64_t* starts, const int64_t* map,
    const uint8_t* weights, uint16_t* output, int rows, int experts,
    int out_features, hipStream_t stream) {
  const dim3 grid(out_features / cols, experts);
  if (map) {
    gguf_k_selected_grouped_k512_reuse_kernel<qtype, tile_rows, true, cols, dpp, coalesced><<<grid, 128, 0, stream>>>(
        x, starts, map, weights, output, rows, out_features);
  } else {
    gguf_k_selected_grouped_k512_reuse_kernel<qtype, tile_rows, false, cols, dpp, coalesced><<<grid, 128, 0, stream>>>(
        x, starts, map, weights, output, rows, out_features);
  }
}

template <int qtype, int cols, bool dpp, bool coalesced = false>
static int launch_gguf_k_selected_grouped_k512_reuse(
    const uint16_t* x, const int64_t* starts, const int64_t* map,
    const uint8_t* weights, uint16_t* output, int64_t x_rows, int64_t rows,
    int64_t experts, int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  if (!x || !starts || !weights || !output || rows <= 0 || rows != x_rows ||
      rows > INT32_MAX - 8 || experts <= 0 || experts > 65535 ||
      in_features != 512 || out_features <= 0 || out_features > INT32_MAX ||
      out_features % cols != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Keep the eight-column tile at four rows (32 accumulators per lane).
  if constexpr (cols == 8) {
    launch_k512_reuse<qtype, 4, cols, dpp, coalesced>(x, starts, map, weights, output, rows, experts, out_features, stream);
  } else if (rows >= 8192) {
    launch_k512_reuse<qtype, 8, cols, dpp>(x, starts, map, weights, output, rows, experts, out_features, stream);
  } else {
    launch_k512_reuse<qtype, 4, cols, dpp>(x, starts, map, weights, output, rows, experts, out_features, stream);
  }
  return static_cast<int>(hipGetLastError());
}

#define DEFINE_SELECTED_GROUPED_K512_REUSE(QUANT, QTYPE, TILE, COLS, DPP)              \
extern "C" int hipengine_gguf_##QUANT##_selected_grouped_k512_##TILE##_gemv_bf16_bf16_out( \
    const uint16_t* x, const int64_t* expert_start, const int64_t* lane_to_row,    \
    const uint8_t* weights, uint16_t* output,                                    \
    int64_t x_rows, int64_t rows, int64_t experts, int64_t in_features,          \
    int64_t out_features, int64_t threads, hipStream_t stream) {                 \
  return launch_gguf_k_selected_grouped_k512_reuse<QTYPE, COLS, DPP>(                  \
      x, expert_start, lane_to_row, weights, output, x_rows, rows, experts,      \
      in_features, out_features, threads, stream);                              \
}

DEFINE_SELECTED_GROUPED_K512_REUSE(q5_k, 5, reuse, 1, false)
DEFINE_SELECTED_GROUPED_K512_REUSE(q5_k, 5, col4, 4, false)
DEFINE_SELECTED_GROUPED_K512_REUSE(q5_k, 5, col4_dpp, 4, true)
DEFINE_SELECTED_GROUPED_K512_REUSE(q6_k, 6, reuse, 1, false)
DEFINE_SELECTED_GROUPED_K512_REUSE(q6_k, 6, col4, 4, false)
DEFINE_SELECTED_GROUPED_K512_REUSE(q6_k, 6, col4_dpp, 4, true)
DEFINE_SELECTED_GROUPED_K512_REUSE(q6_k, 6, col8_dpp, 8, true)
#undef DEFINE_SELECTED_GROUPED_K512_REUSE

extern "C" int hipengine_gguf_q5_k_selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out(
    const uint16_t* x, const int64_t* starts, const int64_t* map,
    const uint8_t* weights, uint16_t* output, int64_t x_rows, int64_t rows,
    int64_t experts, int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  if (!x || !starts || !weights || !output || map || rows < 8192 || rows != x_rows ||
      rows > INT32_MAX - 8 || experts <= 0 || experts > 65535 || in_features != 512 ||
      out_features <= 0 || out_features > INT32_MAX || out_features % 4 != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(out_features / 4, experts);
  gguf_k_selected_grouped_k512_reuse_kernel<5, 8, false, 4, true, true, true><<<grid, 128, 0, stream>>>(
      x, starts, nullptr, weights, output, rows, out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q6_k_selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out(
    const uint16_t* x, const int64_t* expert_start, const int64_t* lane_to_row,
    const uint8_t* weights, uint16_t* output, int64_t x_rows, int64_t rows,
    int64_t experts, int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_selected_grouped_k512_reuse<6, 8, true, true>(
      x, expert_start, lane_to_row, weights, output, x_rows, rows, experts,
      in_features, out_features, threads, stream);
}

// PF-1 fork (b) T0 candidate: grouped selected down (Q8_0 only). Consumes the
// per-expert group map (exclusive expert_start[num_experts+1] prefix plus the
// sorted lane_to_row permutation) that the M2 routing infrastructure already
// produces; per-output bits must equal selected_gemv_bf16_bf16_out.
extern "C" int hipengine_gguf_q8_0_selected_grouped_gemv_bf16_bf16_out(
    const uint16_t* x, const int64_t* expert_start, const int64_t* lane_to_row,
    const uint8_t* qweight, uint16_t* out, int64_t x_rows, int64_t rows,
    int64_t num_experts, int64_t in_features, int64_t out_features,
    int64_t threads, hipStream_t stream) {
  return launch_gguf_k_selected_grouped_gemv_out<uint16_t, uint16_t>(
      x, expert_start, lane_to_row, qweight, out, x_rows, rows, num_experts,
      in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_selected_grouped_row4_gemv_bf16_bf16_out(
    const uint16_t* x, const int64_t* expert_start, const int64_t* lane_to_row,
    const uint8_t* qweight, uint16_t* out, int64_t x_rows, int64_t rows,
    int64_t num_experts, int64_t in_features, int64_t out_features,
    int64_t threads, hipStream_t stream) {
  return launch_gguf_k_selected_grouped_gemv_out<uint16_t, uint16_t, 4>(
      x, expert_start, lane_to_row, qweight, out, x_rows, rows, num_experts,
      in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_selected_grouped_row4_bundle_gemv_bf16_bf16_out(
    const uint16_t* x, const int64_t* expert_start, const int64_t* lane_to_row,
    const uint8_t* qweight, uint16_t* out, int64_t x_rows, int64_t rows,
    int64_t num_experts, int64_t in_features, int64_t out_features,
    int64_t threads, hipStream_t stream) {
  return launch_gguf_k_selected_grouped_gemv_out<uint16_t, uint16_t, 4, true>(
      x, expert_start, lane_to_row, qweight, out, x_rows, rows, num_experts,
      in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_selected_grouped_row4_register_gemv_bf16_bf16_out(
    const uint16_t* x,const int64_t* starts,const int64_t* map,const uint8_t* w,
    uint16_t* out,int64_t xr,int64_t rows,int64_t experts,int64_t k,int64_t n,
    int64_t threads,hipStream_t stream) {
  return launch_gguf_k_selected_grouped_gemv_out<uint16_t,uint16_t,4,true,true>(
      x,starts,map,w,out,xr,rows,experts,k,n,threads,stream);
}

#define HIPENGINE_GGUF_K_ROWBATCH_EXPORTS(NAME, QTYPE, ROW_BATCH) \
extern "C" int hipengine_##NAME##_gemv_rowbatch##ROW_BATCH##_bf16_bf16_out( \
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_rowbatch_out<uint16_t, uint16_t, QTYPE, ROW_BATCH>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_rowbatch##ROW_BATCH##_bf16_f32_out( \
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_rowbatch_out<uint16_t, float, QTYPE, ROW_BATCH>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
}

HIPENGINE_GGUF_K_ROWBATCH_EXPORTS(gguf_q5_k, 5, 8)
HIPENGINE_GGUF_K_ROWBATCH_EXPORTS(gguf_q5_k, 5, 32)
HIPENGINE_GGUF_K_ROWBATCH_EXPORTS(gguf_q6_k, 6, 8)
HIPENGINE_GGUF_K_ROWBATCH_EXPORTS(gguf_q6_k, 6, 32)

#undef HIPENGINE_GGUF_K_ROWBATCH_EXPORTS

#define HIPENGINE_GGUF_Q8_F32_ROWBATCH_EXPORT(ROW_BATCH) \
extern "C" int hipengine_gguf_q8_0_gemv_rowbatch##ROW_BATCH##_f32_f32_out( \
    const float* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_rowbatch_out<float, float, 8, ROW_BATCH>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
}

HIPENGINE_GGUF_Q8_F32_ROWBATCH_EXPORT(4)
HIPENGINE_GGUF_Q8_F32_ROWBATCH_EXPORT(8)
HIPENGINE_GGUF_Q8_F32_ROWBATCH_EXPORT(16)
HIPENGINE_GGUF_Q8_F32_ROWBATCH_EXPORT(32)

#undef HIPENGINE_GGUF_Q8_F32_ROWBATCH_EXPORT

template <bool WAVE_SCALE, bool WRITE_GATE = true, int ROW_BATCH = 4,
          bool DPP_REDUCTION = false, int FULL_K = 0, bool PARALLEL_GATE = false>
int launch_q8_gr_up_scale(
    const float* x,
    const uint8_t* qweight,
    const float* normalized,
    float* gate,
    float* mixed,
    int64_t rows,
    int64_t in_features,
    int64_t branches,
    int64_t hidden,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || normalized == nullptr ||
      (WRITE_GATE && gate == nullptr) || mixed == nullptr || rows <= 0 ||
      in_features <= 0 ||
      in_features % Q8_0_BLOCK != 0 || branches != 4 || hidden <= 0 ||
      hidden % 2 != 0 ||
      (FULL_K == 320 && (in_features != 320 || hidden != 2560 || rows % ROW_BATCH != 0)) ||
      (FULL_K == 256 && (in_features != 256 || hidden != 2048 || rows > 4096 || rows % ROW_BATCH != 0)) ||
      threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32_kernel<WAVE_SCALE, WRITE_GATE,
                                                                      ROW_BATCH, DPP_REDUCTION, FULL_K, PARALLEL_GATE>),
      dim3(
          static_cast<unsigned int>(hidden / 2),
          static_cast<unsigned int>((rows + ROW_BATCH - 1) / ROW_BATCH)),
      dim3(128),
      0,
      stream,
      x,
      qweight,
      normalized,
      gate,
      mixed,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(branches),
      static_cast<int>(hidden));
  return static_cast<int>(hipGetLastError());
}

#define Q8_GR_SCALE_ENTRY(NAME, WAVE, GATE, RB) \
extern "C" int NAME(const float* x, const uint8_t* qweight, const float* normalized, \
    float* gate, float* mixed, int64_t rows, int64_t in_features, int64_t branches, \
    int64_t hidden, int64_t threads, hipStream_t stream) { \
  return launch_q8_gr_up_scale<WAVE, GATE, RB>(x, qweight, normalized, gate, mixed, rows, \
      in_features, branches, hidden, threads, stream); \
}
#define Q8_GR_FULL_ENTRY(NAME, K) \
extern "C" int NAME(const float* x, const uint8_t* qweight, const float* normalized, \
    float* gate, float* mixed, int64_t rows, int64_t in_features, int64_t branches, \
    int64_t hidden, int64_t threads, hipStream_t stream) { \
  return launch_q8_gr_up_scale<true, true, 4, true, K>(x, qweight, normalized, gate, mixed, rows, \
      in_features, branches, hidden, threads, stream); \
}
// The strict hyper-connection read above 256 rows launches this entry.
Q8_GR_SCALE_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32, false, true, 4)
Q8_GR_SCALE_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_f32, true, true, 4)
Q8_GR_FULL_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32, 320)
Q8_GR_FULL_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_f32, 256)
#undef Q8_GR_FULL_ENTRY

extern "C" int hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32(
    const float* x, const uint8_t* qweight, const float* normalized,
    float* gate, float* mixed, int64_t rows, int64_t in_features, int64_t branches,
    int64_t hidden, int64_t threads, hipStream_t stream) {
  return launch_q8_gr_up_scale<true, true, 4, true, 256, true>(
      x, qweight, normalized, gate, mixed, rows, in_features, branches, hidden, threads, stream);
}

// dead gate store removed. ``gate`` may be null.
Q8_GR_SCALE_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_no_gate_f32, false, false, 4)
// Widened row reuse, kept only as the measured record of a rejected lever: bit-identical
// to the rowbatch4 parent at every shape (the per-output reduction order is unchanged)
// and slower at every shape measured (0.833-0.844x at RB8, 0.430-0.437x at RB16), because
// the wider accumulator array costs occupancy. Not registered for production; see the
// template comment above and benchmarks/results/2026-10-04-qwen4exp-gr-row-batch-width/.
Q8_GR_SCALE_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch8_f32, false, true, 8)
Q8_GR_SCALE_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch8_wave_scale_f32, true, true, 8)
Q8_GR_SCALE_ENTRY(hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch16_wave_scale_f32, true, true, 16)
#undef Q8_GR_SCALE_ENTRY

extern "C" int hipengine_gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_f32(
    const float* x, const uint8_t* qweight, const float* normalized,
    float* gate, float* mixed, int64_t rows, int64_t in_features, int64_t branches,
    int64_t hidden, int64_t threads, hipStream_t stream) {
  return launch_q8_gr_up_scale<true, true, 4, true>(
      x, qweight, normalized, gate, mixed, rows, in_features, branches, hidden,
      threads, stream);
}

#define HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT(COL_TILE, ROW_BATCH) \
extern "C" int hipengine_gguf_q8_0_gemv_coltile##COL_TILE##_rowbatch##ROW_BATCH##_f32_f32_out( \
    const float* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_coltile_rowbatch_out< \
      float, float, 8, COL_TILE, ROW_BATCH>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
}

HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT(4, 8)
HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT(8, 4)
HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT(8, 8)
HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT(16, 2)
HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT(16, 4)
HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT(32, 1)

#undef HIPENGINE_GGUF_Q8_F32_COLTILE_EXPORT

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_gemv_coltile_rowbatch_out<float, float, 8, 8, 4, true>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_gemv_coltile_rowbatch_pipelined_out<
      float, float, 8, 8, 4, true>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_gemv_coltile_rowbatch_pipelined_out<
      float, float, 8, 8, 4, true, true>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

// Diagnostic checked-int32/full-four-row sibling of the DPP leaf. The weight,
// activation and output offsets are narrowed to int32 and the per-row validity
// control is removed, but only after the launcher admits a complete four-row
// group inside complete int32 byte/element bounds. Q8 scale decode, ascending
// per-lane K FMA order, DPP reduction, four-wave publication and F32 output are
// unchanged, so every admitted shape is bit-identical to the DPP parent. Tails
// and overflows keep the generic DPP parent.
extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_gemv_coltile_rowbatch_pipelined_out<
      float, float, 8, 8, 4, true, true, int, true>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_gemv_coltile_rowbatch_pipelined_out<
      float, float, 8, 8, 8, true, true, int, true>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  if (!x || !qweight || !out || rows < 512 || rows > 4096 || rows % 8 ||
      out_features != 2048 || (in_features != 512 && in_features != 4096) || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Every supported shape fits int32 byte/element indexing and complete tiles.
  const dim3 grid(2048 / 8, static_cast<unsigned int>(rows / 8));
  if (in_features == 512) {
    hipLaunchKernelGGL((gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel<
        float, float, 8, 8, 8, true, true, int, true, 512, 2048, 1>),
        grid, dim3(128), 0, stream, x, qweight, out, rows, in_features, out_features);
  } else {
    hipLaunchKernelGGL((gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel<
        float, float, 8, 8, 8, true, true, int, true, 4096, 2048, 2>),
        grid, dim3(128), 0, stream, x, qweight, out, rows, in_features, out_features);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  if (!x || !qweight || !out || rows < 2048 || rows > 4096 || rows % 8 ||
      in_features != 2048 || out_features != 8192 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(8192 / 8, static_cast<unsigned int>(rows / 8));
  hipLaunchKernelGGL((gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel<
      float, float, 8, 8, 8, true, true, int, true, 0, 0, 1, true>),
      grid, dim3(128), 0, stream, x, qweight, out, rows, in_features, out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch8_dpp_block_stage4_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  if (!x || !qweight || !out || rows < 1024 || rows > 4096 || rows % 32 ||
      in_features != 2048 || (out_features != 4096 && out_features != 8192) || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (reinterpret_cast<uintptr_t>(qweight) & 15) {
    if (rows >= 2048 && out_features == 8192) {
      return hipengine_gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out(
          x, qweight, out, rows, in_features, out_features, threads, stream);
    }
    return hipengine_gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out(
        x, qweight, out, rows, in_features, out_features, threads, stream);
  }
  hipLaunchKernelGGL(q8_0_prefill_block_stage6_aligned_codes_kernel,
                     dim3(out_features / 8, (rows + 47) / 48), dim3(768), 0, stream,
                     x, qweight, out, static_cast<int>(out_features), static_cast<int>(rows));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile8_rowbatch4_pipelined_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_gemv_coltile_rowbatch_pipelined_out<
      float, float, 8, 8, 4, false>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_gemv_coltile4_rowbatch8_pipelined_f32_f32_out(
    const float* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_k_gemv_coltile_rowbatch_pipelined_out<
      float, float, 8, 4, 8, false>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

#define HIPENGINE_GGUF_K_COLTILE_ROWBATCH_EXPORTS( \
    NAME, QTYPE, COL_TILE, ROW_BATCH) \
extern "C" int hipengine_##NAME##_gemv_coltile##COL_TILE##_rowbatch##ROW_BATCH##_bf16_bf16_out( \
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_coltile_rowbatch_out< \
      uint16_t, uint16_t, QTYPE, COL_TILE, ROW_BATCH>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
} \
extern "C" int hipengine_##NAME##_gemv_coltile##COL_TILE##_rowbatch##ROW_BATCH##_bf16_f32_out( \
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows, \
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_gemv_coltile_rowbatch_out< \
      uint16_t, float, QTYPE, COL_TILE, ROW_BATCH>( \
      x, qweight, out, rows, in_features, out_features, threads, stream); \
}

HIPENGINE_GGUF_K_COLTILE_ROWBATCH_EXPORTS(gguf_q5_k, 5, 2, 16)
HIPENGINE_GGUF_K_COLTILE_ROWBATCH_EXPORTS(gguf_q5_k, 5, 4, 8)
HIPENGINE_GGUF_K_COLTILE_ROWBATCH_EXPORTS(gguf_q6_k, 6, 2, 16)
HIPENGINE_GGUF_K_COLTILE_ROWBATCH_EXPORTS(gguf_q6_k, 6, 4, 8)

#undef HIPENGINE_GGUF_K_COLTILE_ROWBATCH_EXPORTS

extern "C" int hipengine_gguf_q6_k_gemv_dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  if ((in_features != 9216 && in_features != 12288) || out_features != 3072) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return launch_gguf_q6_k_gemv_coltile_rowbatch_dpp_wave_reduction_out<
      uint16_t, 4, 8>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q6_k_gemv_dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  if (in_features != 3072 || out_features != 9216) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return launch_gguf_q6_k_gemv_coltile_rowbatch_dpp_wave_reduction_out<
      float, 2, 16>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile4_rowbatch8_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  if ((in_features != 9216 && in_features != 12288) || out_features != 3072) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return launch_gguf_q6_k_gemv_coltile_rowbatch_dpp_wave_reduction_full_group_compute_out<
      uint16_t, 4, 8>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q6_k_gemv_dpp_wave_reduction_full_group_compute_coltile2_rowbatch16_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  if (in_features != 3072 || out_features != 9216) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return launch_gguf_q6_k_gemv_coltile_rowbatch_dpp_wave_reduction_full_group_compute_out<
      float, 2, 16>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q6_k_pair_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    float* out_a, float* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q6_k_pair_pack8_decode_out<float>(
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features_a,
      out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q6_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q6_k_wave32x2_fixed_meta_decode_out<uint16_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_q6_mixed_attention_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    float* q5_out_a,
    float* q5_out_b,
    float* q6_out_a,
    float* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  return launch_gguf_q5_q6_mixed_attention_decode_out<float>(
      x, q5_weight_a, q5_weight_b, q6_weight_a, q6_weight_b, q5_out_a,
      q5_out_b, q6_out_a, q6_out_b, rows, in_features, q5_features_a,
      q5_features_b, q6_features_a, q6_features_b, stream);
}

extern "C" int hipengine_gguf_q5_q6_mixed_q6_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    float* q5_out_a,
    float* q5_out_b,
    float* q6_out_a,
    float* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  return launch_gguf_q5_q6_mixed_q6_fixed_meta_attention_decode_out<float>(
      x, q5_weight_a, q5_weight_b, q6_weight_a, q6_weight_b, q5_out_a,
      q5_out_b, q6_out_a, q6_out_b, rows, in_features, q5_features_a,
      q5_features_b, q6_features_a, q6_features_b, stream);
}

extern "C" int hipengine_gguf_q5_q6_mixed_local32_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    float* q5_out_a,
    float* q5_out_b,
    float* q6_out_a,
    float* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  return launch_gguf_q5_q6_mixed_local32_fixed_meta_attention_decode_out<float>(
      x, q5_weight_a, q5_weight_b, q6_weight_a, q6_weight_b, q5_out_a,
      q5_out_b, q6_out_a, q6_out_b, rows, in_features, q5_features_a,
      q5_features_b, q6_features_a, q6_features_b, stream);
}

extern "C" int hipengine_gguf_q5_q6_mixed_local32_q5_swar_pair_fixed_meta_attention_gemv_decode_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    float* q5_out_a,
    float* q5_out_b,
    float* q6_out_a,
    float* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  return launch_gguf_q5_q6_mixed_local32_q5_swar_pair_fixed_meta_attention_decode_out<float>(
      x, q5_weight_a, q5_weight_b, q6_weight_a, q6_weight_b, q5_out_a,
      q5_out_b, q6_out_a, q6_out_b, rows, in_features, q5_features_a,
      q5_features_b, q6_features_a, q6_features_b, stream);
}

extern "C" int hipengine_gguf_q5_q6_mixed_pair_reuse_local32_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* q5_weight_a,
    const uint8_t* q5_weight_b,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    float* q5_out_a,
    float* q5_out_b,
    float* q6_out_a,
    float* q6_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q5_features_a,
    int64_t q5_features_b,
    int64_t q6_features_a,
    int64_t q6_features_b,
    hipStream_t stream) {
  return launch_gguf_q5_q6_mixed_pair_reuse_local32_fixed_meta_attention_decode_out<float>(
      x, q5_weight_a, q5_weight_b, q6_weight_a, q6_weight_b, q5_out_a,
      q5_out_b, q6_out_a, q6_out_b, rows, in_features, q5_features_a,
      q5_features_b, q6_features_a, q6_features_b, stream);
}

extern "C" int hipengine_gguf_q6_q8_mixed_q6_fixed_meta_attention_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    const uint8_t* q8_weight_a,
    const uint8_t* q8_weight_b,
    float* q6_out_a,
    float* q6_out_b,
    float* q8_out_a,
    float* q8_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q6_features_a,
    int64_t q6_features_b,
    int64_t q8_features_a,
    int64_t q8_features_b,
    hipStream_t stream) {
  return launch_gguf_q6_q8_mixed_q6_fixed_meta_attention_decode_out<float>(
      x, q6_weight_a, q6_weight_b, q8_weight_a, q8_weight_b, q6_out_a,
      q6_out_b, q8_out_a, q8_out_b, rows, in_features, q6_features_a,
      q6_features_b, q8_features_a, q8_features_b, stream);
}

extern "C" int hipengine_gguf_q6_q8_mixed_attention_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* q6_weight_a,
    const uint8_t* q6_weight_b,
    const uint8_t* q8_weight_a,
    const uint8_t* q8_weight_b,
    float* q6_out_a,
    float* q6_out_b,
    float* q8_out_a,
    float* q8_out_b,
    int64_t rows,
    int64_t in_features,
    int64_t q6_features_a,
    int64_t q6_features_b,
    int64_t q8_features_a,
    int64_t q8_features_b,
    hipStream_t stream) {
  return launch_gguf_q6_q8_mixed_attention_decode_out<float>(
      x, q6_weight_a, q6_weight_b, q8_weight_a, q8_weight_b, q6_out_a,
      q6_out_b, q8_out_a, q8_out_b, rows, in_features, q6_features_a,
      q6_features_b, q8_features_a, q8_features_b, stream);
}

extern "C" int hipengine_gguf_q5_k_pack8_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q5_k_pack8_decode_out<uint16_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q5_k_pack8_decode_out<float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pair_pack8_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    uint16_t* out_a, uint16_t* out_b, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q5_k_pair_pack8_decode_out<uint16_t>(
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features,
      threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pair_pack8_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    float* out_a, float* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_unequal_pair_pack8_decode_out<float>(
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features_a,
      out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_wave32x2_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q5_k_wave32x2_decode_out<uint16_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_wave32x2_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q5_k_wave32x2_decode_out<float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pair_wave32x2_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    float* out_a, float* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_unequal_pair_wave32x2_decode_out<float>(
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features_a,
      out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q5_k_wave32x2_fixed_meta_decode_out<uint16_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_wave32x2_fixed_meta_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q5_k_wave32x2_fixed_meta_decode_out<float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    uint16_t* out_a, uint16_t* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_unequal_pair_wave32x2_fixed_meta_decode_out<uint16_t>(
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features_a,
      out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pair_wave32x2_fixed_meta_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    float* out_a, float* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_unequal_pair_wave32x2_fixed_meta_decode_out<float>(
      x, qweight_a, qweight_b, out_a, out_b, rows, in_features, out_features_a,
      out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out<uint16_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight, float* out, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_wave32x2_swar_pair_fixed_meta_decode_out<float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    uint16_t* out_a, uint16_t* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_unequal_pair_wave32x2_swar_pair_fixed_meta_decode_out<
      uint16_t>(x, qweight_a, qweight_b, out_a, out_b, rows, in_features,
                out_features_a, out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q5_k_pair_wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_f32_out(
    const uint16_t* x, const uint8_t* qweight_a, const uint8_t* qweight_b,
    float* out_a, float* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q5_k_unequal_pair_wave32x2_swar_pair_fixed_meta_decode_out<
      float>(x, qweight_a, qweight_b, out_a, out_b, rows, in_features,
             out_features_a, out_features_b, threads, stream);
}

#define HIPENGINE_GGUF_K_SELECTED_PACK8_DP4A_EXPORT(NAME, QTYPE) \
extern "C" int hipengine_##NAME##_selected_pack8_gemv_q8_1_dp4a_bf16_bf16_out( \
    const void* xq, const int64_t* selected, const uint8_t* qweight, uint16_t* out, \
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features, \
    int64_t out_features, int64_t threads, hipStream_t stream) { \
  return launch_gguf_k_selected_pack8_q8_1_dp4a_gemv_out<uint16_t, QTYPE>( \
      reinterpret_cast<const gguf_q8_1_block*>(xq), selected, qweight, out, x_rows, \
      rows, num_experts, in_features, out_features, threads, stream); \
}

HIPENGINE_GGUF_K_SELECTED_PACK8_DP4A_EXPORT(gguf_q5_k, 5)
HIPENGINE_GGUF_K_SELECTED_PACK8_DP4A_EXPORT(gguf_q6_k, 6)

// The exact Q8_0 prefill's tile space. COL_TILE columns share one thread's
// accumulator registers and ROW_TILE rows are accumulated together, with the
// product bounded to 16/32/64 by the kernel's static_assert. The shape is a
// launch shape and not an arithmetic choice: the k-loop stride is blockDim.x and
// the per-(row, column) shuffle tree and four-wave sum are unchanged, so every
// shape in the space is bit-identical to every other.
//
// Measured 2026-09-27 at the dense route's own geometries, which were recorded
// from a live 512-token forward (in 2816 out 2112 over 60 calls, in 2816 out
// 4096 over 25): col4 row16 is 2.32 against the col16 row4 shape's 3.18 ms at
// the first and 4.10 against 5.19 ms at the second, 1.37x and 1.27x, with 0 of
// 1,081,344 and 0 of 2,097,152 bf16 outputs differing. Row tile dominates - at
// col4, row1 7.90 ms, row2 4.49, row4 3.18, row8 2.42, row16 2.32 - because a
// block's weight bytes are re-read once per row tile. col8 row8 is second at
// 2.42 and 4.29 ms.
extern "C" int hipengine_gguf_q8_0_exact_prefill_tile4x16_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q8_0_exact_prefill_tiled_out<uint16_t, uint16_t, 4, 16>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_exact_prefill_tile8x2_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q8_0_exact_prefill_tiled_out<uint16_t, uint16_t, 8, 2>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_exact_prefill_tile8x4_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q8_0_exact_prefill_tiled_out<uint16_t, uint16_t, 8, 4>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_exact_prefill_tile16x4_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q8_0_exact_prefill_tiled_out<uint16_t, uint16_t, 16, 4>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

// Decode-shaped hyper-connection read after the grouped norm: low_rank[rows,
// low_rank] (scaled SiLU applied) and inject[rows, 4] (zeros without an
// inject weight) from the FP32 normalized plane.
extern "C" int hipengine_qwen4_exp_gr_down_pack8_decode(
    const void* normalized, const void* qweight, const void* inject_weight,
    void* low_rank_out, void* inject_out, int64_t rows, int64_t width,
    int64_t low_rank, float silu_scale, hipStream_t stream) {
  if (!normalized || !qweight || !low_rank_out || !inject_out || rows <= 0 ||
      rows > 65535 || width <= 0 || (width % Q8_0_BLOCK) != 0 ||
      width > INT32_MAX || low_rank <= 0 || (low_rank % 8) != 0 ||
      low_rank > 65534 * 8) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(low_rank / 8 + 1),
                  static_cast<unsigned int>(rows));
  qwen4_exp_gr_down_pack8_decode_kernel<<<grid, dim3(256), 0, stream>>>(
      static_cast<const float*>(normalized), static_cast<const uint8_t*>(qweight),
      static_cast<const float*>(inject_weight), static_cast<float*>(low_rank_out),
      static_cast<float*>(inject_out), static_cast<int>(width),
      static_cast<int>(low_rank), silu_scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_verify_inputs(
    const float* x, const uint8_t* qkv, const uint8_t* gate,
    float* qkv_out, float* gate_out, const float* alpha, const float* beta,
    float* alpha_out, float* beta_out, int64_t rows, hipStream_t stream) {
  if (!x || !qkv || !gate || !qkv_out || !gate_out || !alpha || !beta ||
      !alpha_out || !beta_out) return hipErrorInvalidValue;
#define GDN_INPUT_CASE(R) \
  case R: q8_gdn_verify_inputs_kernel<R><<<GDN_INPUT_PACKS + 64 * R, 128, 0, stream>>>( \
      x, qkv, gate, qkv_out, gate_out, alpha, beta, alpha_out, beta_out); break
  switch (rows) {
    GDN_INPUT_CASE(1);
    GDN_INPUT_CASE(2);
    GDN_INPUT_CASE(3);
    GDN_INPUT_CASE(4);
    default: return hipErrorInvalidValue;
  }
#undef GDN_INPUT_CASE
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_gdn_verify_inputs_conv(
    const float* x, const uint8_t* qkv, const uint8_t* gate,
    float* gate_out, const float* alpha, const float* beta,
    float* alpha_out, float* beta_out, float* conv_state,
    const float* conv_weight, float* conv_out, float* state_rows,
    int64_t rows, hipStream_t stream) {
  if (!x || !qkv || !gate || !gate_out || !alpha || !beta || !alpha_out ||
      !beta_out || !conv_state || !conv_weight || !conv_out || !state_rows)
    return hipErrorInvalidValue;
  const uintptr_t vectors = reinterpret_cast<uintptr_t>(conv_state) |
      reinterpret_cast<uintptr_t>(conv_weight) |
      reinterpret_cast<uintptr_t>(state_rows);
  if ((vectors % alignof(float4)) != 0) return hipErrorInvalidValue;
#define GDN_INPUT_CONV_CASE(R) \
  case R: \
    q8_gdn_verify_inputs_conv_kernel<R><<<GDN_INPUT_PACKS + 64 * R, 128, 0, \
                                          stream>>>( \
        x, qkv, gate, gate_out, alpha, beta, alpha_out, beta_out, \
        reinterpret_cast<float4*>(conv_state), \
        reinterpret_cast<const float4*>(conv_weight), conv_out, \
        reinterpret_cast<float4*>(state_rows)); \
    break
  switch (rows) {
    GDN_INPUT_CONV_CASE(2);
    GDN_INPUT_CONV_CASE(3);
    GDN_INPUT_CONV_CASE(4);
    default: return hipErrorInvalidValue;
  }
#undef GDN_INPUT_CONV_CASE
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_shared_down_combine(
    const float* x, const uint8_t* weight, const uint16_t* routed_values,
    const float* routing_weights, const int64_t* sorted_lanes,
    const float* gate_logits, uint16_t* output, int64_t rows,
    hipStream_t stream) {
  if (!x || !weight || !routed_values || !routing_weights || !sorted_lanes ||
      !gate_logits || !output) return hipErrorInvalidValue;
#define SHARED_DOWN_COMBINE_CASE(R)                                          \
  case R:                                                                    \
    q8_shared_down_combine_kernel<R><<<2048 / 8, 128, 0, stream>>>(          \
        x, weight, routed_values, routing_weights, sorted_lanes,             \
        gate_logits, output);                                                \
    break
  switch (rows) {
    SHARED_DOWN_COMBINE_CASE(2);
    SHARED_DOWN_COMBINE_CASE(3);
    SHARED_DOWN_COMBINE_CASE(4);
    default: return hipErrorInvalidValue;
  }
#undef SHARED_DOWN_COMBINE_CASE
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_shared_verify_gate(
    const float* x, const uint8_t* gate, const uint8_t* up, float* output,
    const float* scalar, float* logits, int64_t rows, hipStream_t stream) {
  if (!x || !gate || !up || !output || bool(scalar) != bool(logits)) return hipErrorInvalidValue;
  const int blocks = 256 + (scalar ? rows : 0);
  switch (rows) {
    case 1: q8_shared_verify_gate_kernel<1><<<blocks, 256, 0, stream>>>(x, gate, up, output, scalar, logits); break;
    case 2: q8_shared_verify_gate_kernel<2><<<blocks, 128, 0, stream>>>(x, gate, up, output, scalar, logits); break;
    case 3: q8_shared_verify_gate_kernel<3><<<blocks, 128, 0, stream>>>(x, gate, up, output, scalar, logits); break;
    case 4: q8_shared_verify_gate_kernel<4><<<blocks, 128, 0, stream>>>(x, gate, up, output, scalar, logits); break;
    default: return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_gr_down_k256_col2_dpp_decode(
    const float* normalized, const uint8_t* weight, const float* inject_weight,
    float* low_rank_out, float* inject_out, int64_t rows, int64_t width,
    int64_t low_rank, float scale, hipStream_t stream) {
  if (!normalized || !weight || !low_rank_out || !inject_out || rows <= 0 || rows > 65535 ||
      width != 8192 || low_rank != 256 || scale != 0.25f) return hipErrorInvalidValue;
  if (rows == 2) {
    qwen4_exp_gr_down_k256_col2_dpp_shared_rows_kernel<2><<<257, 128, 0, stream>>>(
        normalized, weight, inject_weight, low_rank_out, inject_out);
  } else if (rows == 3) {
    qwen4_exp_gr_down_k256_col2_dpp_shared_rows_kernel<3><<<257, 128, 0, stream>>>(
        normalized, weight, inject_weight, low_rank_out, inject_out);
  } else if (rows == 4) {
    qwen4_exp_gr_down_k256_col2_dpp_shared_rows_kernel<4><<<257, 128, 0, stream>>>(
        normalized, weight, inject_weight, low_rank_out, inject_out);
  } else {
    qwen4_exp_gr_down_k256_col2_dpp_decode_kernel<<<dim3(129, rows), 128, 0, stream>>>(
        normalized, weight, inject_weight, low_rank_out, inject_out);
  }
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_gr_up_mean_k256_dpp_decode(
    const float* low_rank_in, const uint8_t* weight, const float* normalized,
    float* mixed, int64_t rows, int64_t branches, int64_t hidden,
    int64_t low_rank, hipStream_t stream) {
  if (!low_rank_in || !weight || !normalized || !mixed || rows <= 0 || rows > 65535 ||
      branches != 4 || hidden != 2048 || low_rank != 256) return hipErrorInvalidValue;
  if (rows == 2) {
    gr_up_mean_k256_shared_rows_kernel<2><<<1024, 128, 0, stream>>>(
        low_rank_in, weight, normalized, mixed);
  } else if (rows == 3) {
    gr_up_mean_k256_shared_rows_kernel<3><<<1024, 128, 0, stream>>>(
        low_rank_in, weight, normalized, mixed);
  } else if (rows == 4) {
    gr_up_mean_k256_shared_rows_kernel<4><<<1024, 128, 0, stream>>>(
        low_rank_in, weight, normalized, mixed);
  } else {
    qwen4_exp_gr_up_mean_k256_dpp_decode_kernel<<<dim3(1024, rows), 128, 0, stream>>>(
        low_rank_in, weight, normalized, mixed);
  }
  return hipGetLastError();
}

static int gr_fused_grid_for(
    int rows, bool block_bf16, const void* kernel) {
  static int cache[2][5] = {};
  const int slot = block_bf16 ? 1 : 0;
  if (rows >= 2 && rows <= 4 && cache[slot][rows] > 0) {
    return cache[slot][rows];
  }
  int occ = 0, mp = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &occ, kernel, 128, 0) != hipSuccess || occ <= 0) {
    return 0;
  }
  if (hipDeviceGetAttribute(
          &mp, hipDeviceAttributeMultiprocessorCount, 0) != hipSuccess ||
      mp <= 0) {
    return 0;
  }
  int grid = occ * mp;
  if (grid > 1024) grid = 1024;
  if (grid < 1) grid = 1;
  if (rows >= 1 && rows <= 4) cache[slot][rows] = grid;
  return grid;
}

extern "C" int hipengine_qwen4_exp_gr_decode_fused(
    const uint16_t* residual, const void* block, const float* logits,
    uint16_t* next, const float* norm_weight, float* normalized, float eps,
    const uint8_t* down_weight, const float* inject_weight,
    float* low_rank_out, float* inject_out, const uint8_t* up_weight,
    float* mixed_out, unsigned int* barrier, int64_t rows, int64_t block_bf16,
    hipStream_t stream) {
  if (!residual || !block || !logits || !next || !norm_weight || !normalized ||
      !down_weight || !low_rank_out || !inject_out || !up_weight ||
      !mixed_out || !barrier || rows < 1 || rows > 4 ||
      (block_bf16 != 0 && block_bf16 != 1)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
#define GR_FUSED_LAUNCH(R, B, BF)                                            \
  do {                                                                       \
    const int grid = gr_fused_grid_for(                                       \
        R, BF, reinterpret_cast<const void*>(                                 \
                   qwen4_exp_gr_decode_fused_kernel<R, B>));                  \
    if (grid <= 0) return static_cast<int>(hipErrorInvalidValue);            \
    qwen4_exp_gr_decode_fused_kernel<R, B><<<grid, 128, 0, stream>>>(        \
        residual, static_cast<const B*>(block), logits, next, norm_weight,   \
        normalized, eps, down_weight, inject_weight, low_rank_out,           \
        inject_out, up_weight, mixed_out, barrier);                           \
  } while (0)
  switch (rows) {
    case 1:
      if (block_bf16) GR_FUSED_LAUNCH(1, uint16_t, true);
      else GR_FUSED_LAUNCH(1, float, false);
      break;
    case 2:
      if (block_bf16) GR_FUSED_LAUNCH(2, uint16_t, true);
      else GR_FUSED_LAUNCH(2, float, false);
      break;
    case 3:
      if (block_bf16) GR_FUSED_LAUNCH(3, uint16_t, true);
      else GR_FUSED_LAUNCH(3, float, false);
      break;
    default:
      if (block_bf16) GR_FUSED_LAUNCH(4, uint16_t, true);
      else GR_FUSED_LAUNCH(4, float, false);
      break;
  }
#undef GR_FUSED_LAUNCH
  return static_cast<int>(hipGetLastError());
}

// Decode-shaped hyper-connection read, last launch: mixed[rows, hidden].
extern "C" int hipengine_qwen4_exp_gr_up_mean_pack8_decode(
    const void* low_rank_in, const void* qweight, const void* normalized,
    void* mixed, int64_t rows, int64_t branches, int64_t hidden,
    int64_t low_rank, hipStream_t stream) {
  if (!low_rank_in || !qweight || !normalized || !mixed || rows <= 0 ||
      rows > 65535 || branches != 4 || hidden <= 0 || (hidden % 2) != 0 ||
      hidden > INT32_MAX / 4 || low_rank <= 0 || (low_rank % Q8_0_BLOCK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned int>(hidden / 2), static_cast<unsigned int>(rows));
  qwen4_exp_gr_up_mean_pack8_decode_kernel<<<grid, dim3(128), 0, stream>>>(
      static_cast<const float*>(low_rank_in), static_cast<const uint8_t*>(qweight),
      static_cast<const float*>(normalized), static_cast<float*>(mixed),
      static_cast<int>(hidden), static_cast<int>(low_rank));
  return static_cast<int>(hipGetLastError());
}



// Small-M WMMA GR down (rows 2..8): deterministic split-K partials reduced in
// fixed split order, then scaled SiLU. Inject logits use the shared FP32 GEMV
// launcher in the Python wrapper so the weight is streamed with 256 threads.
extern "C" int hipengine_qwen4_exp_gr_down_wmma_small_m(
    const float* normalized, const uint8_t* qweight, float* low_rank_out,
    float* partial, int64_t rows, int64_t in_features, int64_t low_rank,
    int64_t split_k, float scale, hipStream_t stream) {
  if (!normalized || !qweight || !low_rank_out || !partial ||
      rows < 2 || rows > 8 || in_features <= 0 || (in_features % Q8_0_BLOCK) != 0 ||
      low_rank <= 0 || (low_rank % 16) != 0 || low_rank > INT32_MAX ||
      in_features > INT32_MAX || split_k <= 0 || split_k > 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int blocks_per_row = static_cast<int>(in_features / Q8_0_BLOCK);
  if (split_k > blocks_per_row) return static_cast<int>(hipErrorInvalidValue);
  const dim3 grid(static_cast<unsigned int>(low_rank / 16),
                  static_cast<unsigned int>(split_k));
  qwen4_exp_gr_down_wmma_partial_kernel<<<grid, dim3(32), 0, stream>>>(
      normalized, qweight, partial, static_cast<int>(rows),
      static_cast<int>(in_features), static_cast<int>(low_rank),
      static_cast<int>(split_k));
  const int64_t count = rows * low_rank;
  qwen4_exp_gr_down_wmma_reduce_silu_kernel<<<
      static_cast<unsigned int>((count + 127) / 128), dim3(128), 0, stream>>>(
      partial, normalized, qweight, low_rank_out, static_cast<int>(rows),
      static_cast<int>(in_features), static_cast<int>(low_rank),
      static_cast<int>(split_k), scale);
  return static_cast<int>(hipGetLastError());
}
