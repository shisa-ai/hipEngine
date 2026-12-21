// GGUF block_q4_K GEMV spike.  This kernel consumes raw GGUF Q4_K tensor
// bytes directly and preserves GGML Q4_K scale/min math; it is intentionally
// separate from PARO/AWQ kernels.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

using half_t = _Float16;
constexpr int QK_K = 256;
constexpr int Q4_K_BLOCK_BYTES = 144;
constexpr int Q8_1_BLOCK = 32;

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

__device__ inline uint8_t gguf_q4_k_scale(const uint8_t* scales, int subblock) {
  if (subblock < 4) {
    return scales[subblock] & 0x3Fu;
  }
  const int idx = subblock - 4;
  return (scales[8 + idx] & 0x0Fu) | ((scales[idx] >> 2) & 0x30u);
}

__device__ inline uint8_t gguf_q4_k_min(const uint8_t* scales, int subblock) {
  if (subblock < 4) {
    return scales[4 + subblock] & 0x3Fu;
  }
  const int idx = subblock - 4;
  return (scales[8 + idx] >> 4) | ((scales[4 + idx] >> 2) & 0x30u);
}

__device__ inline float gguf_q4_k_weight(const uint8_t* row, int k) {
  const int block_idx = k / QK_K;
  const int within = k - block_idx * QK_K;
  const int subblock = within >> 5;
  const int lane = within & 31;
  const uint8_t* block = row + static_cast<int64_t>(block_idx) * Q4_K_BLOCK_BYTES;
  const float d = fp16_bytes_to_float(block);
  const float dmin = fp16_bytes_to_float(block + 2);
  const uint8_t* scales = block + 4;
  const uint8_t* qs = block + 16;
  const int pair = subblock >> 1;
  const uint8_t packed = qs[pair * 32 + lane];
  const uint8_t q = (subblock & 1) ? (packed >> 4) : (packed & 0x0Fu);
  const float scale = static_cast<float>(gguf_q4_k_scale(scales, subblock));
  const float minv = static_cast<float>(gguf_q4_k_min(scales, subblock));
  return d * scale * static_cast<float>(q) - dmin * minv;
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

__device__ inline float warp_reduce_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset);
  }
  return value;
}

__device__ inline float warp_reduce_max(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down(value, offset));
  }
  return value;
}

__device__ inline int gguf_q4_k_dp4a(uint32_t a, uint32_t b, int c) {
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

__device__ inline uint32_t gguf_q4_k_pack4(const uint8_t* qs, int subblock, int lane4) {
  const int pair = subblock >> 1;
  const uint32_t packed = *reinterpret_cast<const uint32_t*>(qs + pair * 32 + lane4);
  return (subblock & 1) ? ((packed >> 4) & 0x0F0F0F0Fu) : (packed & 0x0F0F0F0Fu);
}

__device__ inline int pack8_shift_for_lane(int lane) {
  const int packed_pos = (lane & 1) ? (4 + (lane >> 1)) : (lane >> 1);
  return packed_pos * 4;
}

#define GGUF_Q4K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, r0, r1, r2, r3, r4, r5, r6, r7) \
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

template <typename scalar_t, typename out_t>
__launch_bounds__(256, 2)
__global__ void gguf_q4_k_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  const int row = blockIdx.y;
  if (out_col >= out_features || row >= rows) return;

  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_row =
      qweight + static_cast<int64_t>(out_col) * row_bytes;
  const scalar_t* __restrict__ x_row =
      x + static_cast<int64_t>(row) * in_features;

  float acc = 0.0f;
  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
    const float wv = gguf_q4_k_weight(weight_row, k);
    acc += xv * wv;
  }
  const float total = reduce_block_sum(acc);
  if (threadIdx.x == 0) {
    store_output<out_t>(out, static_cast<int64_t>(row) * out_features + out_col, total);
  }
}

// Small-B weight-load-amortized variant of gguf_q4_k_prefill_out_kernel.
//
// The per-row kernel above launches one block per (out_col, row), so the Q4_K
// weight column is re-dequantized once *per row* — at the verifier's B=4
// continuation block that streams the whole weight from HBM 4x.  This kernel
// launches one block per out_col and accumulates into ROW_TILE row
// accumulators, dequantizing each weight element exactly once and reusing it
// across all rows.  Activations are tiny and stay L2-resident, so HBM weight
// traffic drops ~ROW_TILE-fold.  ROW_TILE is the exact row count (dispatched
// per-rows), so there are no in-loop row guards.
//
// Numerics: each row's k-iteration order and the within-wave shfl reduction
// match the per-row kernel, and the cross-wave sum walks waves 0..waves-1 in
// the same order, so per-row outputs are bit-identical to the per-row kernel.
template <typename scalar_t, typename out_t, int ROW_TILE>
__launch_bounds__(256, 2)
__global__ void gguf_q4_k_prefill_out_rowtile_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  if (out_col >= out_features) return;

  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_row =
      qweight + static_cast<int64_t>(out_col) * row_bytes;

  float acc[ROW_TILE];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
    acc[r] = 0.0f;
  }

  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    const float wv = gguf_q4_k_weight(weight_row, k);  // dequantize once
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(r) * in_features;
      acc[r] = fmaf(scalar_to_float<scalar_t>(x_row[k]), wv, acc[r]);
    }
  }

  // Within-wave reduce every accumulator, then one cross-wave pass.  The first
  // ROW_TILE threads each finalize one row's output column.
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

template <typename scalar_t, typename out_t>
__launch_bounds__(256, 2)
__global__ void gguf_q4_k_selected_prefill_out_kernel(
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
  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ weight_row =
      qweight + expert_id * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const scalar_t* __restrict__ x_row_ptr =
      x + static_cast<int64_t>(x_row) * in_features;

  float acc = 0.0f;
  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row_ptr[k]);
    const float wv = gguf_q4_k_weight(weight_row, k);
    acc += xv * wv;
  }
  const float total = reduce_block_sum(acc);
  if (threadIdx.x == 0) {
    store_output<out_t>(out, static_cast<int64_t>(row) * out_features + out_col, total);
  }
}

// Grouped variant of gguf_q4_k_selected_prefill_out_kernel: one block per
// (expert, out_col) instead of one per (out_col, row).
//
// The per-row kernel launches out_features * rows blocks, and a prefill block's
// compact rows are spread over a handful of experts, so each expert's weight
// row is re-dequantized once per row that selected it. This kernel walks the
// expert's own compact rows in batches of ROW_BATCH, dequantizing each weight
// element once per column and reusing it across the batch's rows; activations
// stay in L1/L2. That is the same reuse the Q5_1 grouped family does for the
// down projection, applied to the Q4_K gate/up.
//
// Numerics: each row's k-iteration order (k = threadIdx.x, threadIdx.x +
// blockDim.x, ...) and its within-wave shfl reduction are the per-row kernel's,
// and the cross-wave sum walks waves 0..waves-1 in the same order, so every
// output is bit-identical to gguf_q4_k_selected_prefill_out_kernel at the same
// block size. The k-stride is the block size, so the launcher must pass the
// block size the selected path uses.
template <int ROW_BATCH>
__launch_bounds__(128, 2)
__global__ void gguf_q4_k_selected_grouped_prefill_out_kernel(
    const uint16_t* __restrict__ x,
    const int64_t* __restrict__ expert_start,
    const uint8_t* __restrict__ qweight,
    uint16_t* __restrict__ out,
    int compact_rows,
    int num_experts,
    int in_features,
    int out_features) {
  const int out_col = blockIdx.x;
  const int expert = blockIdx.y;
  if (out_col >= out_features || expert >= num_experts) return;

  const int start = static_cast<int>(expert_start[expert]);
  const int end = static_cast<int>(expert_start[expert + 1]);
  if (start < 0 || end > compact_rows || start >= end) return;

  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_row =
      qweight + (static_cast<int64_t>(expert) * out_features + out_col) * row_bytes;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int waves = blockDim.x >> 5;
  __shared__ float wave_sums[8][ROW_BATCH];

  for (int base = start; base < end; base += ROW_BATCH) {
    float value[ROW_BATCH];
#pragma unroll
    for (int r = 0; r < ROW_BATCH; ++r) {
      value[r] = 0.0f;
    }
    for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
      const float wv = gguf_q4_k_weight(weight_row, k);
#pragma unroll
      for (int r = 0; r < ROW_BATCH; ++r) {
        const int row = base + r;
        if (row < end) {
          value[r] += scalar_to_float<uint16_t>(
              x[static_cast<int64_t>(row) * in_features + k]) * wv;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < ROW_BATCH; ++r) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        value[r] += __shfl_down(value[r], offset);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < ROW_BATCH; ++r) {
        wave_sums[wave][r] = value[r];
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < ROW_BATCH; ++r) {
        const int row = base + r;
        if (row >= end) continue;
        float total = 0.0f;
        for (int i = 0; i < waves; ++i) {
          total += wave_sums[i][r];
        }
        store_output<uint16_t>(
            out, static_cast<int64_t>(row) * out_features + out_col, total);
      }
    }
    __syncthreads();
  }
}

// Grouped variant of gguf_q4_k_selected_prefill_out_kernel with the expert's
// activation rows staged in shared memory and each output column's per-sub-block
// weight metadata precomputed once per (column, k-chunk).
//
// The plain grouped kernel re-reads an activation element from L2 once per
// output column and recomputes a Q4_K scale/min pair per weight element it
// touches, which on a prefill block is out_features times the activation bytes
// and one branchy metadata extraction per FMA group. Staging the rows in shared
// memory cuts the activation traffic by OUT_TILE, and hoisting `d * scale` and
// `dmin * min` into shared per 32-element sub-block turns the inner dequant into
// one byte load, one shared pair and two flops. Both are exact rewrites of the
// same expressions, so the numbers are unchanged, not merely close.
//
// Numerics: each output keeps this file's per-row association - the k-iteration
// order (k = threadIdx.x, threadIdx.x + blockDim.x, ...) and the 32-lane shfl
// tree plus thread 0's wave-total sum - so outputs are bit-identical to
// gguf_q4_k_selected_prefill_out_kernel at the same block size, which the
// launcher must therefore pass.
template <int ROW_BATCH, int OUT_TILE, int K_TILE>
__launch_bounds__(128, 2)
__global__ void gguf_q4_k_selected_grouped_prefill_staged_kernel(
    const uint16_t* __restrict__ x,
    const int64_t* __restrict__ expert_start,
    const uint8_t* __restrict__ qweight,
    uint16_t* __restrict__ out,
    int compact_rows,
    int num_experts,
    int in_features,
    int out_features) {
  constexpr int SUBS = K_TILE / 32;
  const int out_base = blockIdx.x * OUT_TILE;
  const int expert = blockIdx.y;
  if (out_base >= out_features || expert >= num_experts) return;

  const int start = static_cast<int>(expert_start[expert]);
  const int end = static_cast<int>(expert_start[expert + 1]);
  if (start < 0 || end > compact_rows || start >= end) return;

  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const uint8_t* __restrict__ weight_base =
      qweight + (static_cast<int64_t>(expert) * out_features + out_base) * row_bytes;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int waves = blockDim.x >> 5;
  const int chunks = in_features / K_TILE;
  __shared__ float x_tile[ROW_BATCH][K_TILE];
  __shared__ float weight_scale[OUT_TILE][SUBS];
  __shared__ float weight_min[OUT_TILE][SUBS];
  __shared__ float wave_sums[OUT_TILE][8][ROW_BATCH];

  for (int base = start; base < end; base += ROW_BATCH) {
    float acc[OUT_TILE][ROW_BATCH];
#pragma unroll
    for (int o = 0; o < OUT_TILE; ++o) {
#pragma unroll
      for (int r = 0; r < ROW_BATCH; ++r) {
        acc[o][r] = 0.0f;
      }
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const int k0 = chunk * K_TILE;
      for (int i = threadIdx.x; i < ROW_BATCH * K_TILE; i += 128) {
        const int r = i / K_TILE;
        const int kk = i - r * K_TILE;
        const int row = base + r;
        x_tile[r][kk] =
            (row < end)
                ? scalar_to_float<uint16_t>(
                      x[static_cast<int64_t>(row) * in_features + k0 + kk])
                : 0.0f;
      }
      if (threadIdx.x < OUT_TILE * SUBS) {
        const int o = threadIdx.x / SUBS;
        const int s = threadIdx.x - o * SUBS;
        const int out_col = out_base + o;
        const int k = k0 + s * 32;
        if (out_col < out_features) {
          const int sub = (k % QK_K) >> 5;
          const uint8_t* block = weight_base +
                                 static_cast<int64_t>(o) * row_bytes +
                                 (k / QK_K) * Q4_K_BLOCK_BYTES;
          weight_scale[o][s] = fp16_bytes_to_float(block) *
                               static_cast<float>(gguf_q4_k_scale(block + 4, sub));
          weight_min[o][s] = fp16_bytes_to_float(block + 2) *
                             static_cast<float>(gguf_q4_k_min(block + 4, sub));
        } else {
          weight_scale[o][s] = 0.0f;
          weight_min[o][s] = 0.0f;
        }
      }
      __syncthreads();
      for (int k = k0 + threadIdx.x; k < k0 + K_TILE; k += 128) {
        const int kk = k - k0;
        const int s = kk >> 5;
        const int within = k & (QK_K - 1);
        const uint8_t* __restrict__ qs =
            weight_base + (k / QK_K) * Q4_K_BLOCK_BYTES + 16;
        float x_value[ROW_BATCH];
#pragma unroll
        for (int r = 0; r < ROW_BATCH; ++r) {
          x_value[r] = x_tile[r][kk];
        }
#pragma unroll
        for (int o = 0; o < OUT_TILE; ++o) {
          const uint8_t packed = qs[static_cast<int64_t>(o) * row_bytes +
                                    (((within >> 5) >> 1) * 32 + (within & 31))];
          const int q = (within & 32) ? (packed >> 4) : (packed & 0x0fu);
          const float wv =
              weight_scale[o][s] * static_cast<float>(q) - weight_min[o][s];
#pragma unroll
          for (int r = 0; r < ROW_BATCH; ++r) {
            acc[o][r] += x_value[r] * wv;
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int o = 0; o < OUT_TILE; ++o) {
#pragma unroll
      for (int r = 0; r < ROW_BATCH; ++r) {
        float value = acc[o][r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          value += __shfl_down(value, offset);
        }
        if (lane == 0) {
          wave_sums[o][wave][r] = value;
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int o = 0; o < OUT_TILE; ++o) {
        const int out_col = out_base + o;
        if (out_col >= out_features) break;
#pragma unroll
        for (int r = 0; r < ROW_BATCH; ++r) {
          const int row = base + r;
          if (row >= end) continue;
          float total = 0.0f;
          for (int i = 0; i < waves; ++i) {
            total += wave_sums[o][i][r];
          }
          store_output<uint16_t>(
              out, static_cast<int64_t>(row) * out_features + out_col, total);
        }
      }
    }
    __syncthreads();
  }
}

template <typename scalar_t, typename out_t, bool FUSE_SILU = false>
__launch_bounds__(256, 2)
__global__ void gguf_q4_k_selected_dual_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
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
  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ weight_a =
      qweight_a + expert_id * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* __restrict__ weight_b =
      qweight_b + expert_id * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const scalar_t* __restrict__ x_row_ptr =
      x + static_cast<int64_t>(x_row) * in_features;

  float acc_a = 0.0f;
  float acc_b = 0.0f;
  for (int k = threadIdx.x; k < in_features; k += blockDim.x) {
    const float xv = scalar_to_float<scalar_t>(x_row_ptr[k]);
    acc_a += xv * gguf_q4_k_weight(weight_a, k);
    acc_b += xv * gguf_q4_k_weight(weight_b, k);
  }
  const float total_a = reduce_block_sum(acc_a);
  // reduce_block_sum's shared scratch is safe for single-use kernels; a dual
  // kernel needs an extra barrier so nonzero lanes do not overwrite the scratch
  // for acc_b while lane 0 is still summing acc_a wave totals.
  __syncthreads();
  const float total_b = reduce_block_sum(acc_b);
  if (threadIdx.x == 0) {
    const int64_t out_idx = static_cast<int64_t>(row) * out_features + out_col;
    if constexpr (FUSE_SILU) {
      const float gate = bf16_bits_to_float(float_to_bf16_bits(total_a));
      const float up = bf16_bits_to_float(float_to_bf16_bits(total_b));
      const float sig = 1.0f / (1.0f + expf(-gate));
      store_output<out_t>(out_a, out_idx, gate * sig * up);
    } else {
      store_output<out_t>(out_a, out_idx, total_a);
      store_output<out_t>(out_b, out_idx, total_b);
    }
  }
}

template <typename scalar_t>
__launch_bounds__(64, 4)
__global__ void gguf_q4_k_selected_dual_silu_logical128_t64_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features) {
  __shared__ float wave_sums[8];
  const int out_col = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (out_col >= out_features || row >= rows) return;
  const int64_t expert = selected[row];
  if (expert < 0 || expert >= num_experts) return;
  const int rows_per_input = rows / x_rows;
  const int input_row = row / rows_per_input;
  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const int64_t weight_offset =
      expert * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* weight_a = qweight_a + weight_offset;
  const uint8_t* weight_b = qweight_b + weight_offset;
  float acc_a0 = 0.0f;
  float acc_b0 = 0.0f;
  float acc_a1 = 0.0f;
  float acc_b1 = 0.0f;
  const int logical0 = static_cast<int>(threadIdx.x);
  const int logical1 = logical0 + 64;
  for (int k = logical0; k < in_features; k += 128) {
    const float xv = scalar_to_float<scalar_t>(
        x[static_cast<int64_t>(input_row) * in_features + k]);
    acc_a0 += xv * gguf_q4_k_weight(weight_a, k);
    acc_b0 += xv * gguf_q4_k_weight(weight_b, k);
  }
  for (int k = logical1; k < in_features; k += 128) {
    const float xv = scalar_to_float<scalar_t>(
        x[static_cast<int64_t>(input_row) * in_features + k]);
    acc_a1 += xv * gguf_q4_k_weight(weight_a, k);
    acc_b1 += xv * gguf_q4_k_weight(weight_b, k);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc_a0 += __shfl_down(acc_a0, offset, 32);
    acc_b0 += __shfl_down(acc_b0, offset, 32);
    acc_a1 += __shfl_down(acc_a1, offset, 32);
    acc_b1 += __shfl_down(acc_b1, offset, 32);
  }
  if (lane == 0) {
    wave_sums[wave] = acc_a0;
    wave_sums[wave + 2] = acc_a1;
    wave_sums[wave + 4] = acc_b0;
    wave_sums[wave + 6] = acc_b1;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total_a = 0.0f;
    float total_b = 0.0f;
#pragma unroll
    for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
      total_a += wave_sums[wave_idx];
      total_b += wave_sums[wave_idx + 4];
    }
    const float gate = bf16_bits_to_float(float_to_bf16_bits(total_a));
    const float up = bf16_bits_to_float(float_to_bf16_bits(total_b));
    const float sig = 1.0f / (1.0f + expf(-gate));
    out[static_cast<int64_t>(row) * out_features + out_col] =
        float_to_bf16_bits(gate * sig * up);
  }
}

template <typename scalar_t>
__launch_bounds__(32, 8)
__global__ void gguf_quantize_q8_1_kernel(
    const scalar_t* __restrict__ x,
    gguf_q8_1_block* __restrict__ xq,
    int rows,
    int in_features,
    int q8_blocks_per_row) {
  const int q8_block = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  if (q8_block >= q8_blocks_per_row || row >= rows || lane >= Q8_1_BLOCK) return;

  const int k = q8_block * Q8_1_BLOCK + lane;
  const float xv = (k < in_features)
      ? scalar_to_float<scalar_t>(x[static_cast<int64_t>(row) * in_features + k])
      : 0.0f;
  float amax = warp_reduce_max(fabsf(xv));
  float sum = warp_reduce_sum(xv);
  amax = __shfl(amax, 0);
  sum = __shfl(sum, 0);
  const float d = amax / 127.0f;
  int q = (amax == 0.0f) ? 0 : static_cast<int>(roundf(xv / d));
  q = max(-128, min(127, q));

  gguf_q8_1_block* block =
      xq + static_cast<int64_t>(row) * q8_blocks_per_row + q8_block;
  block->qs[lane] = static_cast<int8_t>(q);
  if (lane == 0) {
    block->d = static_cast<half_t>(d);
    block->s = static_cast<half_t>(sum);
  }
}

// Two-plane residual Q8_1 packer. Plane 0 is byte-identical to the
// ordinary Q8_1 quantizer. Plane 1 quantizes the BF16 input minus the exact
// FP16-scale reconstruction consumed by the dp4a projection.
template <typename scalar_t>
__launch_bounds__(32, 8)
__global__ void gguf_quantize_q8_1x2_kernel(
    const scalar_t* __restrict__ x,
    gguf_q8_1_block* __restrict__ xq,
    int rows,
    int in_features,
    int q8_blocks_per_row) {
  const int q8_block = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  if (q8_block >= q8_blocks_per_row || row >= rows || lane >= Q8_1_BLOCK) return;

  const int k = q8_block * Q8_1_BLOCK + lane;
  const float xv = (k < in_features)
      ? scalar_to_float<scalar_t>(x[static_cast<int64_t>(row) * in_features + k])
      : 0.0f;
  float amax0 = warp_reduce_max(fabsf(xv));
  float sum0 = warp_reduce_sum(xv);
  amax0 = __shfl(amax0, 0);
  sum0 = __shfl(sum0, 0);
  const float d0 = amax0 / 127.0f;
  int q0 = (amax0 == 0.0f) ? 0 : static_cast<int>(roundf(xv / d0));
  q0 = max(-128, min(127, q0));
  const half_t d0_half = static_cast<half_t>(d0);
  const float residual =
      xv - static_cast<float>(d0_half) * static_cast<float>(q0);

  float amax1 = warp_reduce_max(fabsf(residual));
  float sum1 = warp_reduce_sum(residual);
  amax1 = __shfl(amax1, 0);
  sum1 = __shfl(sum1, 0);
  const float d1 = amax1 / 127.0f;
  int q1 = (amax1 == 0.0f)
      ? 0
      : static_cast<int>(roundf(residual / d1));
  q1 = max(-128, min(127, q1));

  const int64_t plane_stride =
      static_cast<int64_t>(rows) * q8_blocks_per_row;
  const int64_t block_index =
      static_cast<int64_t>(row) * q8_blocks_per_row + q8_block;
  gguf_q8_1_block* block0 = xq + block_index;
  gguf_q8_1_block* block1 = xq + plane_stride + block_index;
  block0->qs[lane] = static_cast<int8_t>(q0);
  block1->qs[lane] = static_cast<int8_t>(q1);
  if (lane == 0) {
    block0->d = d0_half;
    block0->s = static_cast<half_t>(sum0);
    block1->d = static_cast<half_t>(d1);
    block1->s = static_cast<half_t>(sum1);
  }
}

template <typename out_t>
__launch_bounds__(256, 2)
__global__ void gguf_q4_k_selected_dual_q8_1_dp4a_prefill_out_kernel(
    const gguf_q8_1_block* __restrict__ xq,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features,
    int q8_blocks_per_row) {
  const int out_col = blockIdx.x;
  const int row = blockIdx.y;
  if (out_col >= out_features || row >= rows) return;

  const int64_t expert_id = selected[row];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int lanes_per_x_row = rows / x_rows;
  const int x_row = (x_rows == 1) ? 0 : (row / lanes_per_x_row);
  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* __restrict__ weight_a =
      qweight_a + expert_id * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* __restrict__ weight_b =
      qweight_b + expert_id * expert_bytes + static_cast<int64_t>(out_col) * row_bytes;
  const gguf_q8_1_block* __restrict__ xq_row =
      xq + static_cast<int64_t>(x_row) * q8_blocks_per_row;

  float acc_a = 0.0f;
  float acc_b = 0.0f;
  const int groups4 = in_features >> 2;
  for (int group = threadIdx.x; group < groups4; group += blockDim.x) {
    const int k4 = group << 2;
    const int block_idx = k4 / QK_K;
    const int within = k4 - block_idx * QK_K;
    const int subblock = within >> 5;
    const int lane4 = within & 31;
    const int q8_index = block_idx * 8 + subblock;

    const gguf_q8_1_block* __restrict__ xb = xq_row + q8_index;
    const uint32_t x_pack = *reinterpret_cast<const uint32_t*>(xb->qs + lane4);
    const float xd = static_cast<float>(xb->d);

    const uint8_t* __restrict__ block_a =
        weight_a + static_cast<int64_t>(block_idx) * Q4_K_BLOCK_BYTES;
    const uint8_t* __restrict__ block_b =
        weight_b + static_cast<int64_t>(block_idx) * Q4_K_BLOCK_BYTES;
    const float d_a = fp16_bytes_to_float(block_a);
    const float dmin_a = fp16_bytes_to_float(block_a + 2);
    const float d_b = fp16_bytes_to_float(block_b);
    const float dmin_b = fp16_bytes_to_float(block_b + 2);
    const uint8_t* scales_a = block_a + 4;
    const uint8_t* scales_b = block_b + 4;
    const uint8_t* qs_a = block_a + 16;
    const uint8_t* qs_b = block_b + 16;

    const uint32_t q4_a = gguf_q4_k_pack4(qs_a, subblock, lane4);
    const uint32_t q4_b = gguf_q4_k_pack4(qs_b, subblock, lane4);
    const int dot_a = gguf_q4_k_dp4a(q4_a, x_pack, 0);
    const int dot_b = gguf_q4_k_dp4a(q4_b, x_pack, 0);
    const int q8_sum = gguf_q4_k_dp4a(0x01010101u, x_pack, 0);

    const float scale_a = static_cast<float>(gguf_q4_k_scale(scales_a, subblock));
    const float min_a = static_cast<float>(gguf_q4_k_min(scales_a, subblock));
    const float scale_b = static_cast<float>(gguf_q4_k_scale(scales_b, subblock));
    const float min_b = static_cast<float>(gguf_q4_k_min(scales_b, subblock));
    acc_a += xd * (d_a * scale_a * static_cast<float>(dot_a) -
                   dmin_a * min_a * static_cast<float>(q8_sum));
    acc_b += xd * (d_b * scale_b * static_cast<float>(dot_b) -
                   dmin_b * min_b * static_cast<float>(q8_sum));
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

__launch_bounds__(64, 4)
__global__ void gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64_kernel(
    const gguf_q8_1_block* __restrict__ xq,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features,
    int q8_blocks_per_row) {
  __shared__ float wave_sums[8];
  const int out_col = blockIdx.x;
  const int row = blockIdx.y;
  if (out_col >= out_features || row >= rows) return;
  const int64_t expert_id = selected[row];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int lanes_per_x_row = rows / x_rows;
  const int x_row = (x_rows == 1) ? 0 : (row / lanes_per_x_row);
  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* weight_a = qweight_a + expert_id * expert_bytes
      + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* weight_b = qweight_b + expert_id * expert_bytes
      + static_cast<int64_t>(out_col) * row_bytes;
  const gguf_q8_1_block* xq_row =
      xq + static_cast<int64_t>(x_row) * q8_blocks_per_row;
  float acc_a[2] = {};
  float acc_b[2] = {};
  const int groups4 = in_features >> 2;
#pragma unroll
  for (int logical_slot = 0; logical_slot < 2; ++logical_slot) {
    const int logical = threadIdx.x + logical_slot * 64;
    for (int group = logical; group < groups4; group += 128) {
      const int k4 = group << 2;
      const int block_idx = k4 / QK_K;
      const int within = k4 - block_idx * QK_K;
      const int subblock = within >> 5;
      const int lane4 = within & 31;
      const int q8_index = block_idx * 8 + subblock;
      const gguf_q8_1_block* xb = xq_row + q8_index;
      const uint32_t x_pack =
          *reinterpret_cast<const uint32_t*>(xb->qs + lane4);
      const float xd = static_cast<float>(xb->d);
      const uint8_t* block_a =
          weight_a + static_cast<int64_t>(block_idx) * Q4_K_BLOCK_BYTES;
      const uint8_t* block_b =
          weight_b + static_cast<int64_t>(block_idx) * Q4_K_BLOCK_BYTES;
      const float d_a = fp16_bytes_to_float(block_a);
      const float dmin_a = fp16_bytes_to_float(block_a + 2);
      const float d_b = fp16_bytes_to_float(block_b);
      const float dmin_b = fp16_bytes_to_float(block_b + 2);
      const uint8_t* scales_a = block_a + 4;
      const uint8_t* scales_b = block_b + 4;
      const uint32_t q4_a = gguf_q4_k_pack4(block_a + 16, subblock, lane4);
      const uint32_t q4_b = gguf_q4_k_pack4(block_b + 16, subblock, lane4);
      const int dot_a = gguf_q4_k_dp4a(q4_a, x_pack, 0);
      const int dot_b = gguf_q4_k_dp4a(q4_b, x_pack, 0);
      const int q8_sum = gguf_q4_k_dp4a(0x01010101u, x_pack, 0);
      const float scale_a =
          static_cast<float>(gguf_q4_k_scale(scales_a, subblock));
      const float min_a =
          static_cast<float>(gguf_q4_k_min(scales_a, subblock));
      const float scale_b =
          static_cast<float>(gguf_q4_k_scale(scales_b, subblock));
      const float min_b =
          static_cast<float>(gguf_q4_k_min(scales_b, subblock));
      acc_a[logical_slot] += xd * (
          d_a * scale_a * static_cast<float>(dot_a)
          - dmin_a * min_a * static_cast<float>(q8_sum));
      acc_b[logical_slot] += xd * (
          d_b * scale_b * static_cast<float>(dot_b)
          - dmin_b * min_b * static_cast<float>(q8_sum));
    }
  }
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
#pragma unroll
  for (int logical_slot = 0; logical_slot < 2; ++logical_slot) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc_a[logical_slot] += __shfl_down(acc_a[logical_slot], offset, 32);
      acc_b[logical_slot] += __shfl_down(acc_b[logical_slot], offset, 32);
    }
  }
  if (lane == 0) {
    wave_sums[wave] = acc_a[0];
    wave_sums[wave + 2] = acc_a[1];
    wave_sums[wave + 4] = acc_b[0];
    wave_sums[wave + 6] = acc_b[1];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total_a = 0.0f;
    float total_b = 0.0f;
#pragma unroll
    for (int wave_idx = 0; wave_idx < 4; ++wave_idx) {
      total_a += wave_sums[wave_idx];
      total_b += wave_sums[wave_idx + 4];
    }
    const float gate = bf16_bits_to_float(float_to_bf16_bits(total_a));
    const float up = bf16_bits_to_float(float_to_bf16_bits(total_b));
    const float sig = 1.0f / (1.0f + expf(-gate));
    out[static_cast<int64_t>(row) * out_features + out_col] =
        float_to_bf16_bits(gate * sig * up);
  }
}

// #22 R11 candidate: warp-per-expert Q4_K dual+SiLU decode GEMV.
//
// One 256-thread block per output column; warp w serves expert row w
// (decode top-k rows <= 8). Lanes stride the 4-element groups by 32
// (vs the incumbent's 128 logicals over two 64-thread slots), giving
// each lane ~20 groups of memory-level parallel work with the same
// per-group DP4A arithmetic; warp shuffle reductions, no barriers.
__launch_bounds__(384, 2)
__global__ void gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_kernel(
    const gguf_q8_1_block* __restrict__ xq,
    const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ out,
    int x_rows,
    int rows,
    int num_experts,
    int in_features,
    int out_features,
    int q8_blocks_per_row) {
  const int out_col = blockIdx.x;
  if (out_col >= out_features) return;
  const int warp = threadIdx.x >> 5;
  if (warp >= rows) return;
  const int lane = threadIdx.x & 31;
  const int64_t expert_id = selected[warp];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int lanes_per_x_row = rows / x_rows;
  const int x_row = (x_rows == 1) ? 0 : (warp / lanes_per_x_row);
  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = static_cast<int64_t>(out_features) * row_bytes;
  const uint8_t* weight_a = qweight_a + expert_id * expert_bytes
      + static_cast<int64_t>(out_col) * row_bytes;
  const uint8_t* weight_b = qweight_b + expert_id * expert_bytes
      + static_cast<int64_t>(out_col) * row_bytes;
  const gguf_q8_1_block* xq_row =
      xq + static_cast<int64_t>(x_row) * q8_blocks_per_row;
  float acc_a = 0.0f;
  float acc_b = 0.0f;
  // Lane-owned 32-element subblocks: each lane iterates subblocks strided
  // by 32 (2-3 per lane at in=2560), hoisting the per-block fp16 pair,
  // the 6-bit scale/min, and vector-loading the 16-byte qs region plus
  // the 32-byte q8_1 activation once per subblock. The per-group DP4A
  // expression matches the incumbent exactly; only the partition and
  // reduction order differ (T1).
  const int subblocks = in_features >> 5;
  for (int sub = lane; sub < subblocks; sub += 32) {
    const int block_idx = sub >> 3;
    const int sub8 = sub & 7;
    const uint8_t* block_a =
        weight_a + static_cast<int64_t>(block_idx) * Q4_K_BLOCK_BYTES;
    const uint8_t* block_b =
        weight_b + static_cast<int64_t>(block_idx) * Q4_K_BLOCK_BYTES;
    const float d_a = fp16_bytes_to_float(block_a);
    const float dmin_a = fp16_bytes_to_float(block_a + 2);
    const float d_b = fp16_bytes_to_float(block_b);
    const float dmin_b = fp16_bytes_to_float(block_b + 2);
    const float scale_a =
        static_cast<float>(gguf_q4_k_scale(block_a + 4, sub8));
    const float min_a =
        static_cast<float>(gguf_q4_k_min(block_a + 4, sub8));
    const float scale_b =
        static_cast<float>(gguf_q4_k_scale(block_b + 4, sub8));
    const float min_b =
        static_cast<float>(gguf_q4_k_min(block_b + 4, sub8));
    const gguf_q8_1_block* xb = xq_row + sub;
    const float xd = static_cast<float>(xb->d);
    const uint4 xw0 = *reinterpret_cast<const uint4*>(xb->qs);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(xb->qs + 16);
    const uint4 qs_a0 =
        *reinterpret_cast<const uint4*>(block_a + 16 + (sub8 >> 1) * 32);
    const uint4 qs_a1 =
        *reinterpret_cast<const uint4*>(block_a + 16 + (sub8 >> 1) * 32 + 16);
    const uint4 qs_b0 =
        *reinterpret_cast<const uint4*>(block_b + 16 + (sub8 >> 1) * 32);
    const uint4 qs_b1 =
        *reinterpret_cast<const uint4*>(block_b + 16 + (sub8 >> 1) * 32 + 16);
    const uint32_t* xq32 = reinterpret_cast<const uint32_t*>(&xw0);
    const uint32_t* xq32b = reinterpret_cast<const uint32_t*>(&xw1);
    const uint32_t* qsa0 = reinterpret_cast<const uint32_t*>(&qs_a0);
    const uint32_t* qsa1 = reinterpret_cast<const uint32_t*>(&qs_a1);
    const uint32_t* qsb0 = reinterpret_cast<const uint32_t*>(&qs_b0);
    const uint32_t* qsb1 = reinterpret_cast<const uint32_t*>(&qs_b1);
    const uint32_t nib_mask =
        (sub8 & 1) ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
    const int nib_shift = (sub8 & 1) ? 4 : 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t x_pack = (j < 4) ? xq32[j] : xq32b[j - 4];
      const uint32_t qa = (j < 4) ? qsa0[j] : qsa1[j - 4];
      const uint32_t qb = (j < 4) ? qsb0[j] : qsb1[j - 4];
      const uint32_t q4_a = (qa & nib_mask) >> nib_shift;
      const uint32_t q4_b = (qb & nib_mask) >> nib_shift;
      const int dot_a = gguf_q4_k_dp4a(q4_a, x_pack, 0);
      const int dot_b = gguf_q4_k_dp4a(q4_b, x_pack, 0);
      const int q8_sum = gguf_q4_k_dp4a(0x01010101u, x_pack, 0);
      acc_a += xd * (
          d_a * scale_a * static_cast<float>(dot_a)
          - dmin_a * min_a * static_cast<float>(q8_sum));
      acc_b += xd * (
          d_b * scale_b * static_cast<float>(dot_b)
          - dmin_b * min_b * static_cast<float>(q8_sum));
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc_a += __shfl_down(acc_a, offset, 32);
    acc_b += __shfl_down(acc_b, offset, 32);
  }
  if (lane == 0) {
    const float gate = bf16_bits_to_float(float_to_bf16_bits(acc_a));
    const float up = bf16_bits_to_float(float_to_bf16_bits(acc_b));
    const float sig = 1.0f / (1.0f + expf(-gate));
    out[static_cast<int64_t>(warp) * out_features + out_col] =
        float_to_bf16_bits(gate * sig * up);
  }
}

template <typename scalar_t, typename out_t>
__launch_bounds__(256, 2)
__global__ void gguf_q4_k_selected_pack8_prefill_out_kernel(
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
  const int row_bytes = (in_features / QK_K) * Q4_K_BLOCK_BYTES;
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
    acc0 += xv * gguf_q4_k_weight(w0, k);
    acc1 += xv * gguf_q4_k_weight(w1, k);
    acc2 += xv * gguf_q4_k_weight(w2, k);
    acc3 += xv * gguf_q4_k_weight(w3, k);
    acc4 += xv * gguf_q4_k_weight(w4, k);
    acc5 += xv * gguf_q4_k_weight(w5, k);
    acc6 += xv * gguf_q4_k_weight(w6, k);
    acc7 += xv * gguf_q4_k_weight(w7, k);
  }

  GGUF_Q4K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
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

template <int I, bool AlignedHeader>
__device__ inline void q4_k_wavecol_scale_min(
    const uint8_t* scales, const uint32_t (&header)[4], int half, float& scale, float& minv) {
  if constexpr (AlignedHeader) {
    const uint32_t s = header[1] >> (8 * I);
    const uint32_t m = header[2] >> (8 * I);
    const uint32_t sm = header[3] >> (8 * I);
    scale = static_cast<float>(half ? (sm & 15u) | ((s >> 2) & 48u) : s & 63u);
    minv = static_cast<float>(half ? ((sm >> 4) & 15u) | ((m >> 2) & 48u) : m & 63u);
  } else {
    scale = static_cast<float>(gguf_q4_k_scale(scales, 4 * half + I));
    minv = static_cast<float>(gguf_q4_k_min(scales, 4 * half + I));
  }
}

template <bool UniformHeader>
__device__ inline const uint8_t* q4_k_wavecol_header_address(const uint8_t* block) {
#if defined(__gfx1151__)
  // Each wave32 works on one column and shares its block header.
  if constexpr (UniformHeader) {
    if (warpSize == 32) {
      const auto address = reinterpret_cast<uintptr_t>(block);
      const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address));
      const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32));
      return reinterpret_cast<const uint8_t*>((static_cast<uintptr_t>(hi) << 32) | lo);
    }
  }
#endif
  return block;
}

// One physical wave per column, retaining the reference's four logical waves.
// For each block, logical waves (0,1) and (2,3) share the packed nibble bytes.
// Keep twelve logical additions per lane at K=1536 in the original order.
template <bool AlignedHeader, bool UniformHeader = false, int FixedBlocks = 0>
__launch_bounds__(128, 2)
__global__ void gguf_q4_k_selected_wavecol_f32_kernel(
    const float* __restrict__ x, const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ qweight, float* __restrict__ out,
    int x_rows, int rows, int num_experts, int in_features, int out_features) {
  const int row = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (col >= out_features || row >= rows) return;
  const int64_t expert = selected[row];
  if (expert < 0 || expert >= num_experts) return;
  const int blocks = FixedBlocks ? FixedBlocks : in_features / QK_K;
  const int source_row = row / (rows / x_rows);
  const float* xv = x + static_cast<int64_t>(source_row) * in_features;
  const uint8_t* weight = qweight + (expert * out_features + col) * blocks * Q4_K_BLOCK_BYTES;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll (FixedBlocks ? 6 : 1)
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* block = weight + static_cast<int64_t>(b) * Q4_K_BLOCK_BYTES;
    uint32_t header[4];
    float d, dm;
    if constexpr (AlignedHeader) {
      const auto* header_address = q4_k_wavecol_header_address<UniformHeader>(block);
      __builtin_memcpy(header, __builtin_assume_aligned(header_address, 16), sizeof(header));
      union { uint16_t u16; half_t f16; } d_bits, dm_bits;
      d_bits.u16 = static_cast<uint16_t>(header[0]);
      dm_bits.u16 = static_cast<uint16_t>(header[0] >> 16);
      d = static_cast<float>(d_bits.f16);
      dm = static_cast<float>(dm_bits.f16);
    } else {
      d = fp16_bytes_to_float(block);
      dm = fp16_bytes_to_float(block + 2);
    }
    const uint8_t* scales = block + 4;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float s0, s1, s2, s3, m0, m1, m2, m3;
      q4_k_wavecol_scale_min<0, AlignedHeader>(scales, header, half, s0, m0);
      q4_k_wavecol_scale_min<1, AlignedHeader>(scales, header, half, s1, m1);
      q4_k_wavecol_scale_min<2, AlignedHeader>(scales, header, half, s2, m2);
      q4_k_wavecol_scale_min<3, AlignedHeader>(scales, header, half, s3, m3);
      const uint8_t q01 = block[16 + half * 64 + lane];
      const uint8_t q23 = block[48 + half * 64 + lane];
      const float* v = xv + b * QK_K + half * 128 + lane;
      // Keep the same dequantization expression and multiply-add in both paths.
      a0 += v[0] * (d * s0 * (q01 & 15) - dm * m0);
      a1 += v[32] * (d * s1 * (q01 >> 4) - dm * m1);
      a2 += v[64] * (d * s2 * (q23 & 15) - dm * m2);
      a3 += v[96] * (d * s3 * (q23 >> 4) - dm * m3);
    }
  }
  a0 = warp_reduce_sum(a0);
  a1 = warp_reduce_sum(a1);
  a2 = warp_reduce_sum(a2);
  a3 = warp_reduce_sum(a3);
  if (lane == 0) {
    out[static_cast<int64_t>(row) * out_features + col] = (((0.0f + a0) + a1) + a2) + a3;
  }
}

// H7C-style exchange and row shifts preserve the shuffle tree at lane zero.
template <int Shift>
__device__ inline float q4_pairrows_dpp_shift(float value) {
  const int bits = __builtin_bit_cast(int, value);
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(bits, 0x100 + Shift, 0xF, 0xF, true));
}

template <bool Dpp>
__device__ inline float q4_pairrows_reduce(float value) {
#if defined(__gfx1151__)
  if constexpr (Dpp) {
    if (warpSize == 32) {
      const auto bits = __builtin_bit_cast(uint32_t, value);
      value += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
          bits, bits, 0x76543210U, 0xFEDCBA98U, false, false));
      value += q4_pairrows_dpp_shift<8>(value);
      value += q4_pairrows_dpp_shift<4>(value);
      value += q4_pairrows_dpp_shift<2>(value);
      float result;
      asm volatile(
          "v_add_f32_dpp %0, %1, %1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
          : "=v"(result) : "v"(value));
      return result;
    }
  }
#endif
  return warp_reduce_sum(value);
}

template <int Sub>
__device__ inline float q4_k_gate_decode_weight(const uint8_t* block, float d, float dm, int lane) {
  const auto* scales = block + 4;
  const uint8_t packed = block[16 + (Sub / 2) * 32 + lane];
  const float q = (Sub & 1) ? packed >> 4 : packed & 15;
  return d * static_cast<float>(gguf_q4_k_scale(scales, Sub)) * q
      - dm * static_cast<float>(gguf_q4_k_min(scales, Sub));
}

template <int Sub, int Part>
__device__ inline void q4_k_gate_decode_accumulate(
    const uint16_t* x, const uint8_t* a, const uint8_t* b,
    float da, float dma, float db, float dmb, int lane, float (&aa)[4], float (&bb)[4]) {
  const float v = bf16_bits_to_float(x[Sub * 32 + lane]);
  aa[Part] += v * q4_k_gate_decode_weight<Sub>(a, da, dma, lane);
  bb[Part] += v * q4_k_gate_decode_weight<Sub>(b, db, dmb, lane);
}

// One physical wave materializes the parent's four logical waves. Each
// partial consumes the same K positions in order, and lane zero publishes
// the same serial wave sum, BF16 boundaries and SiLU result.
__launch_bounds__(32, 4)
__global__ void q4_k_selected_dual_silu_logical128_k2048_t32_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ b,
    uint16_t* __restrict__ out) {
  const int64_t expert = selected[blockIdx.y];
  if (expert < 0 || expert >= 256) return;
  const int offset = (static_cast<int>(expert) * 512 + blockIdx.x) * 8 * Q4_K_BLOCK_BYTES;
  a += offset;
  b += offset;
  const int lane = threadIdx.x;
  float aa[4] = {}, bb[4] = {};
#pragma unroll 2
  for (int block = 0; block < 8; ++block) {
    const uint8_t* wa = a + block * Q4_K_BLOCK_BYTES;
    const uint8_t* wb = b + block * Q4_K_BLOCK_BYTES;
    const float da = fp16_bytes_to_float(wa), dma = fp16_bytes_to_float(wa + 2);
    const float db = fp16_bytes_to_float(wb), dmb = fp16_bytes_to_float(wb + 2);
    const uint16_t* xb = x + block * QK_K;
    q4_k_gate_decode_accumulate<0, 0>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
    q4_k_gate_decode_accumulate<1, 1>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
    q4_k_gate_decode_accumulate<2, 2>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
    q4_k_gate_decode_accumulate<3, 3>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
    q4_k_gate_decode_accumulate<4, 0>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
    q4_k_gate_decode_accumulate<5, 1>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
    q4_k_gate_decode_accumulate<6, 2>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
    q4_k_gate_decode_accumulate<7, 3>(xb, wa, wb, da, dma, db, dmb, lane, aa, bb);
  }
#pragma unroll
  for (int part = 0; part < 4; ++part) {
    aa[part] = q4_pairrows_reduce<true>(aa[part]);
    bb[part] = q4_pairrows_reduce<true>(bb[part]);
  }
  if (lane != 0) return;
  float total_a = 0.0f, total_b = 0.0f;
#pragma unroll
  for (int part = 0; part < 4; ++part) {
    total_a += aa[part];
    total_b += bb[part];
  }
  const float gate = bf16_bits_to_float(float_to_bf16_bits(total_a));
  const float up = bf16_bits_to_float(float_to_bf16_bits(total_b));
  const float sig = 1.0f / (1.0f + expf(-gate));
  out[blockIdx.y * 512 + blockIdx.x] = float_to_bf16_bits(gate * sig * up);
}

// PartnerMode: -1 checks at runtime, 0 is a singleton, 1 has a partner.
// Each accumulator follows the single-route wave-column reduction order.
template <int PartnerMode, bool AlignedHeader, bool ShiftRows, int FixedBlocks,
          bool UniformHeader, bool Dpp, bool HoistHeader>
__device__ __forceinline__ void q4_pairrows_project_column(
    const float* __restrict__ x, const uint8_t* __restrict__ qweight,
    float* __restrict__ out, int row_index_arg, int k, int n,
    int lane, int col, int expert, int first, int second) {
  const bool has_second = PartnerMode < 0 ? second >= 0 : PartnerMode == 1;
  const int row1 = ShiftRows ? first >> row_index_arg : first / row_index_arg;
  const int row2 = !has_second ? row1 :
      (ShiftRows ? second >> row_index_arg : second / row_index_arg);
  const float* x1 = x + static_cast<int64_t>(row1) * k;
  const float* x2 = x + static_cast<int64_t>(row2) * k;
  const int blocks = FixedBlocks ? FixedBlocks : k / QK_K;
  const uint8_t* weight = qweight + (static_cast<int64_t>(expert) * n + col) * blocks * Q4_K_BLOCK_BYTES;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
  const auto* header_base = HoistHeader ? q4_k_wavecol_header_address<UniformHeader>(weight) : weight;
#pragma unroll (FixedBlocks ? 2 : 1)
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* block = weight + static_cast<int64_t>(b) * Q4_K_BLOCK_BYTES;
    uint32_t header[4];
    float d, dm;
    if constexpr (AlignedHeader) {
      // The quantized payload continues to use the lane-local address.
      const auto* header_address = HoistHeader
          ? header_base + static_cast<int64_t>(b) * Q4_K_BLOCK_BYTES
          : q4_k_wavecol_header_address<UniformHeader>(block);
      __builtin_memcpy(header, __builtin_assume_aligned(header_address, 16), sizeof(header));
      union { uint16_t u16; half_t f16; } d_bits, dm_bits;
      d_bits.u16 = static_cast<uint16_t>(header[0]);
      dm_bits.u16 = static_cast<uint16_t>(header[0] >> 16);
      d = static_cast<float>(d_bits.f16);
      dm = static_cast<float>(dm_bits.f16);
    } else {
      d = fp16_bytes_to_float(block);
      dm = fp16_bytes_to_float(block + 2);
    }
    const uint8_t* scales = block + 4;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint8_t q01 = block[16 + half * 64 + lane], q23 = block[48 + half * 64 + lane];
      const int i = b * QK_K + half * 128 + lane;
      float s0, s1, s2, s3, m0, m1, m2, m3;
      q4_k_wavecol_scale_min<0, AlignedHeader>(scales, header, half, s0, m0);
      q4_k_wavecol_scale_min<1, AlignedHeader>(scales, header, half, s1, m1);
      q4_k_wavecol_scale_min<2, AlignedHeader>(scales, header, half, s2, m2);
      q4_k_wavecol_scale_min<3, AlignedHeader>(scales, header, half, s3, m3);
      const float w0 = d * s0 * (q01 & 15) - dm * m0;
      const float w1 = d * s1 * (q01 >> 4) - dm * m1;
      const float w2 = d * s2 * (q23 & 15) - dm * m2;
      const float w3 = d * s3 * (q23 >> 4) - dm * m3;
      a0 += x1[i] * w0;
      a1 += x1[i + 32] * w1;
      a2 += x1[i + 64] * w2;
      a3 += x1[i + 96] * w3;
      if (has_second) {
        b0 += x2[i] * w0;
        b1 += x2[i + 32] * w1;
        b2 += x2[i + 64] * w2;
        b3 += x2[i + 96] * w3;
      }
    }
  }
  a0 = q4_pairrows_reduce<Dpp>(a0); a1 = q4_pairrows_reduce<Dpp>(a1);
  a2 = q4_pairrows_reduce<Dpp>(a2); a3 = q4_pairrows_reduce<Dpp>(a3);
  if (lane == 0) out[static_cast<int64_t>(first) * n + col] = (((0.0f + a0) + a1) + a2) + a3;
  if (has_second) {
    b0 = q4_pairrows_reduce<Dpp>(b0); b1 = q4_pairrows_reduce<Dpp>(b1);
    b2 = q4_pairrows_reduce<Dpp>(b2); b3 = q4_pairrows_reduce<Dpp>(b3);
    if (lane == 0) out[static_cast<int64_t>(second) * n + col] = (((0.0f + b0) + b1) + b2) + b3;
  }
}

// Each map entry is (expert, original route, second route or -1).
template <bool AlignedHeader, bool ShiftRows, int FixedBlocks = 0, bool UniformHeader = false,
          bool Dpp = false, bool HoistHeader = false, bool RouteBranch = false>
__launch_bounds__(128, 2)
__global__ void gguf_q4_k_selected_wavecol_pairrows_f32_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ map,
    const uint8_t* __restrict__ qweight, float* __restrict__ out,
    int row_index_arg, int rows, int experts, int k, int n) {
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (col >= n) return;
  const int32_t* entry = map + 3 * blockIdx.y;
  const int expert = entry[0], first = entry[1], second = entry[2];
  if (expert < 0 || expert >= experts || first < 0 || first >= rows ||
      second < -1 || second >= rows || second == first) return;
  if constexpr (RouteBranch) {
    // Every wave in the workgroup reads the same route entry.
    if (second >= 0) {
      q4_pairrows_project_column<1, AlignedHeader, ShiftRows, FixedBlocks, UniformHeader, Dpp, HoistHeader>(
          x, qweight, out, row_index_arg, k, n, lane, col, expert, first, second);
    } else {
      q4_pairrows_project_column<0, AlignedHeader, ShiftRows, FixedBlocks, UniformHeader, Dpp, HoistHeader>(
          x, qweight, out, row_index_arg, k, n, lane, col, expert, first, second);
    }
  } else {
    q4_pairrows_project_column<-1, AlignedHeader, ShiftRows, FixedBlocks, UniformHeader, Dpp, HoistHeader>(
        x, qweight, out, row_index_arg, k, n, lane, col, expert, first, second);
  }
}

template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_selected_dual_gemv_out(
    const scalar_t* x,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || selected == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || x_rows <= 0 || rows <= 0 ||
      (rows % x_rows) != 0 || num_experts <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % QK_K) != 0 || (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  gguf_q4_k_selected_dual_prefill_out_kernel<scalar_t, out_t, false><<<grid, block, 0, stream>>>(
      x,
      selected,
      qweight_a,
      qweight_b,
      out_a,
      out_b,
      static_cast<int>(x_rows),
      static_cast<int>(rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t>
int launch_gguf_q4_k_selected_dual_silu_gemv_out(
    const scalar_t* x,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || selected == nullptr || qweight_a == nullptr ||
      qweight_b == nullptr || out == nullptr || x_rows <= 0 || rows <= 0 ||
      (rows % x_rows) != 0 || num_experts <= 0 || in_features <= 0 ||
      out_features <= 0 || (in_features % QK_K) != 0 ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(
      static_cast<unsigned int>(out_features),
      static_cast<unsigned int>(rows));
  gguf_q4_k_selected_dual_prefill_out_kernel<scalar_t, uint16_t, true>
      <<<grid, block, 0, stream>>>(
          x, selected, qweight_a, qweight_b, out, out,
          static_cast<int>(x_rows), static_cast<int>(rows),
          static_cast<int>(num_experts), static_cast<int>(in_features),
          static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

int launch_gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64(
    const gguf_q8_1_block* xq,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!xq || !selected || !qweight_a || !qweight_b || !out || x_rows <= 0 ||
      rows <= 0 || rows % x_rows || num_experts <= 0 || in_features <= 0 ||
      in_features % QK_K || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q8_blocks_per_row = in_features / Q8_1_BLOCK;
  hipLaunchKernelGGL(
      gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64_kernel,
      dim3(static_cast<unsigned int>(out_features),
           static_cast<unsigned int>(rows)), dim3(64), 0, stream,
      xq, selected, qweight_a, qweight_b, out,
      static_cast<int>(x_rows), static_cast<int>(rows),
      static_cast<int>(num_experts), static_cast<int>(in_features),
      static_cast<int>(out_features), static_cast<int>(q8_blocks_per_row));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t>
int launch_gguf_q4_k_selected_dual_silu_logical128_t64(
    const scalar_t* x,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!x || !selected || !qweight_a || !qweight_b || !out || x_rows <= 0 ||
      rows <= 0 || rows % x_rows || num_experts <= 0 || in_features <= 0 ||
      in_features % QK_K || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      gguf_q4_k_selected_dual_silu_logical128_t64_kernel<scalar_t>,
      dim3(static_cast<unsigned int>(out_features),
           static_cast<unsigned int>(rows)),
      dim3(64), 0, stream, x, selected, qweight_a, qweight_b, out,
      static_cast<int>(x_rows), static_cast<int>(rows),
      static_cast<int>(num_experts), static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t>
int launch_gguf_quantize_q8_1(
    const scalar_t* x,
    gguf_q8_1_block* xq,
    int64_t rows,
    int64_t in_features,
    hipStream_t stream) {
  if (x == nullptr || xq == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % Q8_1_BLOCK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q8_blocks_per_row = in_features / Q8_1_BLOCK;
  const dim3 block(Q8_1_BLOCK);
  const dim3 grid(
      static_cast<unsigned int>(q8_blocks_per_row),
      static_cast<unsigned int>(rows));
  gguf_quantize_q8_1_kernel<scalar_t><<<grid, block, 0, stream>>>(
      x,
      xq,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(q8_blocks_per_row));
  return static_cast<int>(hipGetLastError());
}

// Interleaved activation layout for the rowtile Q8_1x2 dp4a owner.
//
// Row-major Q8_1 blocks place each row's 32 quantized bytes in a separate
// 36-byte struct. The rowtile kernel reads the same four-byte chunk of every
// row at each lane, so row-major costs one global load per row per plane and
// cannot use vector loads across rows. This layout groups one four-byte chunk
// of every row in the launch's layout_rows (4 or 8) contiguously, followed by
// the per-row FP32 dequant scales:
//
//   plane: [q8_index][chunk 0..7][row 0..layout_rows-1][4 bytes]
//          then [q8_index][row 0..layout_rows-1][float scale]
//
// Each block is 36 * layout_rows bytes, matching the row-major plane stride.
// The arithmetic is byte-identical to gguf_quantize_q8_1x2_kernel; only the
// destination offsets differ. Padding rows >= rows are written as zeros so
// vector loads of the full layout_rows group never read stale workspace.
template <typename scalar_t>
__launch_bounds__(32, 8)
__global__ void gguf_quantize_q8_1x2_interleaved_kernel(
    const scalar_t* __restrict__ x,
    uint8_t* __restrict__ xq,
    int rows,
    int layout_rows,
    int in_features,
    int q8_blocks_per_row) {
  const int q8_block = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  if (q8_block >= q8_blocks_per_row || row >= layout_rows ||
      lane >= Q8_1_BLOCK) {
    return;
  }

  const int k = q8_block * Q8_1_BLOCK + lane;
  const float xv = (row < rows && k < in_features)
      ? scalar_to_float<scalar_t>(x[static_cast<int64_t>(row) * in_features + k])
      : 0.0f;
  float amax0 = warp_reduce_max(fabsf(xv));
  amax0 = __shfl(amax0, 0);
  const float d0 = amax0 / 127.0f;
  int q0 = (amax0 == 0.0f) ? 0 : static_cast<int>(roundf(xv / d0));
  q0 = max(-128, min(127, q0));
  const half_t d0_half = static_cast<half_t>(d0);
  const float residual =
      xv - static_cast<float>(d0_half) * static_cast<float>(q0);

  float amax1 = warp_reduce_max(fabsf(residual));
  amax1 = __shfl(amax1, 0);
  const float d1 = amax1 / 127.0f;
  int q1 = (amax1 == 0.0f)
      ? 0
      : static_cast<int>(roundf(residual / d1));
  q1 = max(-128, min(127, q1));

  const int64_t block_bytes = static_cast<int64_t>(36) * layout_rows;
  const int64_t plane_stride = static_cast<int64_t>(q8_blocks_per_row) * block_bytes;
  const int64_t block_offset = static_cast<int64_t>(q8_block) * block_bytes;
  const int chunk = lane >> 2;
  const int byte_in_chunk = lane & 3;
  const int64_t qs_offset =
      block_offset + static_cast<int64_t>(chunk) * layout_rows * 4 +
      static_cast<int64_t>(row) * 4 + byte_in_chunk;
  const int64_t d_offset =
      block_offset + static_cast<int64_t>(layout_rows) * 32 +
      static_cast<int64_t>(row) * 4;
  xq[qs_offset] = static_cast<uint8_t>(q0);
  xq[plane_stride + qs_offset] = static_cast<uint8_t>(q1);
  if (lane == 0) {
    *reinterpret_cast<float*>(xq + d_offset) = static_cast<float>(d0_half);
    *reinterpret_cast<float*>(xq + plane_stride + d_offset) =
        static_cast<float>(static_cast<half_t>(d1));
  }
}

template <typename scalar_t>
int launch_gguf_quantize_q8_1x2(
    const scalar_t* x,
    gguf_q8_1_block* xq,
    int64_t rows,
    int64_t in_features,
    hipStream_t stream) {
  if (x == nullptr || xq == nullptr || rows <= 0 || in_features <= 0 ||
      (in_features % Q8_1_BLOCK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q8_blocks_per_row = in_features / Q8_1_BLOCK;
  const dim3 block(Q8_1_BLOCK);
  const dim3 grid(
      static_cast<unsigned int>(q8_blocks_per_row),
      static_cast<unsigned int>(rows));
  gguf_quantize_q8_1x2_kernel<scalar_t><<<grid, block, 0, stream>>>(
      x,
      xq,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(q8_blocks_per_row));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t>
int launch_gguf_quantize_q8_1x2_interleaved(
    const scalar_t* x,
    void* xq,
    int64_t rows,
    int64_t layout_rows,
    int64_t in_features,
    hipStream_t stream) {
  if (x == nullptr || xq == nullptr || rows <= 0 || layout_rows <= 0 ||
      rows > layout_rows || (layout_rows != 4 && layout_rows != 8) ||
      in_features <= 0 || (in_features % Q8_1_BLOCK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q8_blocks_per_row = in_features / Q8_1_BLOCK;
  const dim3 block(Q8_1_BLOCK);
  const dim3 grid(
      static_cast<unsigned int>(q8_blocks_per_row),
      static_cast<unsigned int>(layout_rows));
  gguf_quantize_q8_1x2_interleaved_kernel<scalar_t><<<grid, block, 0, stream>>>(
      x,
      reinterpret_cast<uint8_t*>(xq),
      static_cast<int>(rows),
      static_cast<int>(layout_rows),
      static_cast<int>(in_features),
      static_cast<int>(q8_blocks_per_row));
  return static_cast<int>(hipGetLastError());
}

template <typename out_t>
int launch_gguf_q4_k_selected_dual_q8_1_dp4a_gemv_out(
    const gguf_q8_1_block* xq,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    out_t* out_a,
    out_t* out_b,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (xq == nullptr || selected == nullptr || qweight_a == nullptr || qweight_b == nullptr ||
      out_a == nullptr || out_b == nullptr || x_rows <= 0 || rows <= 0 ||
      (rows % x_rows) != 0 || num_experts <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % QK_K) != 0 || (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q8_blocks_per_row = in_features / Q8_1_BLOCK;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  gguf_q4_k_selected_dual_q8_1_dp4a_prefill_out_kernel<out_t><<<grid, block, 0, stream>>>(
      xq,
      selected,
      qweight_a,
      qweight_b,
      out_a,
      out_b,
      static_cast<int>(x_rows),
      static_cast<int>(rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features),
      static_cast<int>(q8_blocks_per_row));
  return static_cast<int>(hipGetLastError());
}


template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_selected_pack8_gemv_out(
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
  if (x == nullptr || selected == nullptr || qweight == nullptr || out == nullptr ||
      x_rows <= 0 || rows <= 0 || (rows % x_rows) != 0 || num_experts <= 0 ||
      in_features <= 0 || out_features <= 0 || (in_features % QK_K) != 0 ||
      (out_features % 8) != 0 || (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows));
  gguf_q4_k_selected_pack8_prefill_out_kernel<scalar_t, out_t><<<grid, block, 0, stream>>>(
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


template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_gemv_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || out_features <= 0 || (in_features % QK_K) != 0 ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  gguf_q4_k_prefill_out_kernel<scalar_t, out_t><<<grid, block, 0, stream>>>(
      x,
      qweight,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

// Dispatch the row-tile kernel by exact row count (small-B verifier path).
// Supports rows in [2, 8]; callers must route rows==1 / rows>8 elsewhere.
template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_gemv_rowtile_out(
    const scalar_t* x,
    const uint8_t* qweight,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || out == nullptr || rows < 2 || rows > 8 ||
      in_features <= 0 || out_features <= 0 || (in_features % QK_K) != 0 ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features));
  const int r = static_cast<int>(rows);
  const int infe = static_cast<int>(in_features);
  const int outf = static_cast<int>(out_features);
#define GGUF_Q4K_ROWTILE_CASE(N)                                              \
  case N:                                                                     \
    gguf_q4_k_prefill_out_rowtile_kernel<scalar_t, out_t, N>                  \
        <<<grid, block, 0, stream>>>(x, qweight, out, r, infe, outf);         \
    break;
  switch (r) {
    GGUF_Q4K_ROWTILE_CASE(2)
    GGUF_Q4K_ROWTILE_CASE(3)
    GGUF_Q4K_ROWTILE_CASE(4)
    GGUF_Q4K_ROWTILE_CASE(5)
    GGUF_Q4K_ROWTILE_CASE(6)
    GGUF_Q4K_ROWTILE_CASE(7)
    GGUF_Q4K_ROWTILE_CASE(8)
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
#undef GGUF_Q4K_ROWTILE_CASE
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_selected_gemv_out(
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
  if (x == nullptr || selected == nullptr || qweight == nullptr || out == nullptr ||
      x_rows <= 0 || rows <= 0 || (rows % x_rows) != 0 || num_experts <= 0 ||
      in_features <= 0 || out_features <= 0 || (in_features % QK_K) != 0 ||
      (threads != 64 && threads != 128 && threads != 256)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows));
  gguf_q4_k_selected_prefill_out_kernel<scalar_t, out_t><<<grid, block, 0, stream>>>(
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

template <typename scalar_t, typename out_t, bool kFuseResidual>
__launch_bounds__(128, 4)
__global__ void gguf_q4_k_pack8_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    const out_t* __restrict__ residual,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features,
    int out_packed) {
  const int64_t out_pack = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  if (out_pack >= out_packed || row >= rows) return;

  const int64_t out_col = out_pack << 3;
  const int64_t x_base = row * static_cast<int64_t>(in_features);
  const int64_t qw_base = out_pack * static_cast<int64_t>(in_features);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  float acc4 = 0.0f;
  float acc5 = 0.0f;
  float acc6 = 0.0f;
  float acc7 = 0.0f;

  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end;
       k_base += vec_stride) {
    const int64_t group32 = k_base >> 5;
    const float* __restrict__ scale_ptr = scales + group32 * out_features + out_col;
    const float* __restrict__ min_ptr = mins + group32 * out_features + out_col;
    const uint4 qw0 = *reinterpret_cast<const uint4*>(qweight + qw_base + k_base);
    const uint4 qw1 = *reinterpret_cast<const uint4*>(qweight + qw_base + k_base + 4);
    const float4 sf0 = *reinterpret_cast<const float4*>(scale_ptr);
    const float4 sf1 = *reinterpret_cast<const float4*>(scale_ptr + 4);
    const float4 mf0 = *reinterpret_cast<const float4*>(min_ptr);
    const float4 mf1 = *reinterpret_cast<const float4*>(min_ptr + 4);
    const uint32_t pw[8] = {qw0.x, qw0.y, qw0.z, qw0.w,
                            qw1.x, qw1.y, qw1.z, qw1.w};
    const float sv[8] = {sf0.x, sf0.y, sf0.z, sf0.w,
                         sf1.x, sf1.y, sf1.z, sf1.w};
    const float mv[8] = {mf0.x, mf0.y, mf0.z, mf0.w,
                         mf1.x, mf1.y, mf1.z, mf1.w};
    float xv8[8];
    if constexpr (sizeof(scalar_t) == 2) {
      const uint4 xr = *reinterpret_cast<const uint4*>(x + x_base + k_base);
      const scalar_t* xs = reinterpret_cast<const scalar_t*>(&xr);
#pragma unroll
      for (int j = 0; j < 8; ++j) xv8[j] = scalar_to_float<scalar_t>(xs[j]);
    } else {
      const float4 xf0 = *reinterpret_cast<const float4*>(x + x_base + k_base);
      const float4 xf1 = *reinterpret_cast<const float4*>(x + x_base + k_base + 4);
      xv8[0] = xf0.x; xv8[1] = xf0.y; xv8[2] = xf0.z; xv8[3] = xf0.w;
      xv8[4] = xf1.x; xv8[5] = xf1.y; xv8[6] = xf1.z; xv8[7] = xf1.w;
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float xv = xv8[j];
      const uint32_t pwj = pw[j];
      const float q0 = static_cast<float>((pwj >> pack8_shift_for_lane(0)) & 0x0Fu);
      const float q1 = static_cast<float>((pwj >> pack8_shift_for_lane(1)) & 0x0Fu);
      const float q2 = static_cast<float>((pwj >> pack8_shift_for_lane(2)) & 0x0Fu);
      const float q3 = static_cast<float>((pwj >> pack8_shift_for_lane(3)) & 0x0Fu);
      const float q4 = static_cast<float>((pwj >> pack8_shift_for_lane(4)) & 0x0Fu);
      const float q5 = static_cast<float>((pwj >> pack8_shift_for_lane(5)) & 0x0Fu);
      const float q6 = static_cast<float>((pwj >> pack8_shift_for_lane(6)) & 0x0Fu);
      const float q7 = static_cast<float>((pwj >> pack8_shift_for_lane(7)) & 0x0Fu);
      acc0 = fmaf(xv, q0 * sv[0] - mv[0], acc0);
      acc1 = fmaf(xv, q1 * sv[1] - mv[1], acc1);
      acc2 = fmaf(xv, q2 * sv[2] - mv[2], acc2);
      acc3 = fmaf(xv, q3 * sv[3] - mv[3], acc3);
      acc4 = fmaf(xv, q4 * sv[4] - mv[4], acc4);
      acc5 = fmaf(xv, q5 * sv[5] - mv[5], acc5);
      acc6 = fmaf(xv, q6 * sv[6] - mv[6], acc6);
      acc7 = fmaf(xv, q7 * sv[7] - mv[7], acc7);
    }
  }

  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const int64_t group32 = in_col >> 5;
    const uint32_t pw = static_cast<uint32_t>(qweight[qw_base + in_col]);
    const float* __restrict__ scale_ptr = scales + group32 * out_features + out_col;
    const float* __restrict__ min_ptr = mins + group32 * out_features + out_col;
    const float xv = scalar_to_float<scalar_t>(x[x_base + in_col]);
    acc0 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(0)) & 0x0Fu) * scale_ptr[0] - min_ptr[0], acc0);
    acc1 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(1)) & 0x0Fu) * scale_ptr[1] - min_ptr[1], acc1);
    acc2 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(2)) & 0x0Fu) * scale_ptr[2] - min_ptr[2], acc2);
    acc3 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(3)) & 0x0Fu) * scale_ptr[3] - min_ptr[3], acc3);
    acc4 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(4)) & 0x0Fu) * scale_ptr[4] - min_ptr[4], acc4);
    acc5 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(5)) & 0x0Fu) * scale_ptr[5] - min_ptr[5], acc5);
    acc6 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(6)) & 0x0Fu) * scale_ptr[6] - min_ptr[6], acc6);
    acc7 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(7)) & 0x0Fu) * scale_ptr[7] - min_ptr[7], acc7);
  }

  GGUF_Q4K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                        r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const int64_t out_base = row * static_cast<int64_t>(out_features) + out_col;
    if constexpr (kFuseResidual) {
      const float values[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
#pragma unroll
      for (int col = 0; col < 8; ++col) {
        const int64_t out_index = out_base + col;
        const uint16_t projected = float_to_bf16_bits(values[col]);
        out[out_index] = float_to_bf16_bits(
            bf16_bits_to_float(projected) +
            bf16_bits_to_float(static_cast<uint16_t>(residual[out_index])));
      }
    } else {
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
}

// Single-row resident-pack8 decode with scales/mins staged once per block in
// shared memory. The K traversal, FMA order, reduction tree and BF16 store are
// identical to gguf_q4_k_pack8_prefill_out_kernel at the same block size.
template <typename scalar_t, typename out_t>
__launch_bounds__(128, 4)
__global__ void gguf_q4_k_pack8_preload_out_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features,
    int out_packed) {
  const int64_t out_pack = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  if (out_pack >= out_packed || row >= rows) return;

  const int64_t out_col = out_pack << 3;
  const int64_t x_base = row * static_cast<int64_t>(in_features);
  const int64_t qw_base = out_pack * static_cast<int64_t>(in_features);

  extern __shared__ float smem[];
  const int groups = in_features >> 5;
  float* __restrict__ s_scale = smem;
  float* __restrict__ s_min = smem + groups * 8;
  const int total = groups * 8;
  for (int idx = tid; idx < total; idx += blockDim.x) {
    const int g = idx >> 3;
    const int c = idx & 7;
    s_scale[idx] = scales[g * out_features + out_col + c];
    s_min[idx] = mins[g * out_features + out_col + c];
  }
  __syncthreads();

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end;
       k_base += vec_stride) {
    const int64_t group32 = k_base >> 5;
    const float* __restrict__ scale_ptr = s_scale + group32 * 8;
    const float* __restrict__ min_ptr = s_min + group32 * 8;
    const uint4 qw0 = *reinterpret_cast<const uint4*>(qweight + qw_base + k_base);
    const uint4 qw1 = *reinterpret_cast<const uint4*>(qweight + qw_base + k_base + 4);
    const float4 sf0 = *reinterpret_cast<const float4*>(scale_ptr);
    const float4 sf1 = *reinterpret_cast<const float4*>(scale_ptr + 4);
    const float4 mf0 = *reinterpret_cast<const float4*>(min_ptr);
    const float4 mf1 = *reinterpret_cast<const float4*>(min_ptr + 4);
    const uint32_t pw[8] = {qw0.x, qw0.y, qw0.z, qw0.w,
                            qw1.x, qw1.y, qw1.z, qw1.w};
    const float sv[8] = {sf0.x, sf0.y, sf0.z, sf0.w,
                         sf1.x, sf1.y, sf1.z, sf1.w};
    const float mv[8] = {mf0.x, mf0.y, mf0.z, mf0.w,
                         mf1.x, mf1.y, mf1.z, mf1.w};
    float xv8[8];
    if constexpr (sizeof(scalar_t) == 2) {
      const uint4 xr = *reinterpret_cast<const uint4*>(x + x_base + k_base);
      const scalar_t* xs = reinterpret_cast<const scalar_t*>(&xr);
#pragma unroll
      for (int j = 0; j < 8; ++j) xv8[j] = scalar_to_float<scalar_t>(xs[j]);
    } else {
      const float4 xf0 = *reinterpret_cast<const float4*>(x + x_base + k_base);
      const float4 xf1 = *reinterpret_cast<const float4*>(x + x_base + k_base + 4);
      xv8[0] = xf0.x; xv8[1] = xf0.y; xv8[2] = xf0.z; xv8[3] = xf0.w;
      xv8[4] = xf1.x; xv8[5] = xf1.y; xv8[6] = xf1.z; xv8[7] = xf1.w;
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float xv = xv8[j];
      const uint32_t pwj = pw[j];
      const float q0 = static_cast<float>((pwj >> pack8_shift_for_lane(0)) & 0x0Fu);
      const float q1 = static_cast<float>((pwj >> pack8_shift_for_lane(1)) & 0x0Fu);
      const float q2 = static_cast<float>((pwj >> pack8_shift_for_lane(2)) & 0x0Fu);
      const float q3 = static_cast<float>((pwj >> pack8_shift_for_lane(3)) & 0x0Fu);
      const float q4 = static_cast<float>((pwj >> pack8_shift_for_lane(4)) & 0x0Fu);
      const float q5 = static_cast<float>((pwj >> pack8_shift_for_lane(5)) & 0x0Fu);
      const float q6 = static_cast<float>((pwj >> pack8_shift_for_lane(6)) & 0x0Fu);
      const float q7 = static_cast<float>((pwj >> pack8_shift_for_lane(7)) & 0x0Fu);
      acc0 = fmaf(xv, q0 * sv[0] - mv[0], acc0);
      acc1 = fmaf(xv, q1 * sv[1] - mv[1], acc1);
      acc2 = fmaf(xv, q2 * sv[2] - mv[2], acc2);
      acc3 = fmaf(xv, q3 * sv[3] - mv[3], acc3);
      acc4 = fmaf(xv, q4 * sv[4] - mv[4], acc4);
      acc5 = fmaf(xv, q5 * sv[5] - mv[5], acc5);
      acc6 = fmaf(xv, q6 * sv[6] - mv[6], acc6);
      acc7 = fmaf(xv, q7 * sv[7] - mv[7], acc7);
    }
  }

  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const int64_t group32 = in_col >> 5;
    const uint32_t pw = static_cast<uint32_t>(qweight[qw_base + in_col]);
    const float* __restrict__ scale_ptr = s_scale + group32 * 8;
    const float* __restrict__ min_ptr = s_min + group32 * 8;
    const float xv = scalar_to_float<scalar_t>(x[x_base + in_col]);
    acc0 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(0)) & 0x0Fu) * scale_ptr[0] - min_ptr[0], acc0);
    acc1 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(1)) & 0x0Fu) * scale_ptr[1] - min_ptr[1], acc1);
    acc2 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(2)) & 0x0Fu) * scale_ptr[2] - min_ptr[2], acc2);
    acc3 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(3)) & 0x0Fu) * scale_ptr[3] - min_ptr[3], acc3);
    acc4 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(4)) & 0x0Fu) * scale_ptr[4] - min_ptr[4], acc4);
    acc5 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(5)) & 0x0Fu) * scale_ptr[5] - min_ptr[5], acc5);
    acc6 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(6)) & 0x0Fu) * scale_ptr[6] - min_ptr[6], acc6);
    acc7 = fmaf(xv, static_cast<float>((pw >> pack8_shift_for_lane(7)) & 0x0Fu) * scale_ptr[7] - min_ptr[7], acc7);
  }

  GGUF_Q4K_PACK8_REDUCE(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                        r0, r1, r2, r3, r4, r5, r6, r7);
  if (tid == 0) {
    const int64_t out_base = row * static_cast<int64_t>(out_features) + out_col;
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

struct pack8_row_acc {
  float a0;
  float a1;
  float a2;
  float a3;
  float a4;
  float a5;
  float a6;
  float a7;
};

// Exact small-B sibling of gguf_q4_k_pack8_prefill_out_kernel. One local32
// block still owns eight output columns, but keeps one independent accumulator
// set per verifier row so qweight/scales/mins are loaded only once. For every
// row, the k traversal, fmaf sequence, wave shuffle tree, zero-seeded wave sum,
// and BF16 store match the retained grid-y kernel exactly.
template <typename scalar_t, typename out_t, int ROW_TILE>
__launch_bounds__(32, 1)
__global__ void gguf_q4_k_pack8_rowtile_out_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    out_t* __restrict__ out,
    int in_features,
    int out_features,
    int out_packed) {
  const int64_t out_pack = blockIdx.x;
  const int tid = threadIdx.x;
  if (out_pack >= out_packed) return;

  const int64_t out_col = out_pack << 3;
  const int64_t qw_base = out_pack * static_cast<int64_t>(in_features);
  pack8_row_acc acc[ROW_TILE];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
    acc[r] = pack8_row_acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }

  constexpr int kThreads = 32;
  constexpr int kValuesPerThread = 8;
  constexpr int kStride = kThreads * kValuesPerThread;
  for (int64_t k_base = static_cast<int64_t>(tid) * kValuesPerThread;
       k_base < in_features;
       k_base += kStride) {
    const int64_t group32 = k_base >> 5;
    const float* __restrict__ scale_ptr = scales + group32 * out_features + out_col;
    const float* __restrict__ min_ptr = mins + group32 * out_features + out_col;
    const float s0 = scale_ptr[0];
    const float s1 = scale_ptr[1];
    const float s2 = scale_ptr[2];
    const float s3 = scale_ptr[3];
    const float s4 = scale_ptr[4];
    const float s5 = scale_ptr[5];
    const float s6 = scale_ptr[6];
    const float s7 = scale_ptr[7];
    const float m0 = min_ptr[0];
    const float m1 = min_ptr[1];
    const float m2 = min_ptr[2];
    const float m3 = min_ptr[3];
    const float m4 = min_ptr[4];
    const float m5 = min_ptr[5];
    const float m6 = min_ptr[6];
    const float m7 = min_ptr[7];

#pragma unroll
    for (int j = 0; j < kValuesPerThread; ++j) {
      const uint32_t pw = static_cast<uint32_t>(qweight[qw_base + k_base + j]);
      const float w0 = static_cast<float>((pw >> pack8_shift_for_lane(0)) & 0x0Fu) * s0 - m0;
      const float w1 = static_cast<float>((pw >> pack8_shift_for_lane(1)) & 0x0Fu) * s1 - m1;
      const float w2 = static_cast<float>((pw >> pack8_shift_for_lane(2)) & 0x0Fu) * s2 - m2;
      const float w3 = static_cast<float>((pw >> pack8_shift_for_lane(3)) & 0x0Fu) * s3 - m3;
      const float w4 = static_cast<float>((pw >> pack8_shift_for_lane(4)) & 0x0Fu) * s4 - m4;
      const float w5 = static_cast<float>((pw >> pack8_shift_for_lane(5)) & 0x0Fu) * s5 - m5;
      const float w6 = static_cast<float>((pw >> pack8_shift_for_lane(6)) & 0x0Fu) * s6 - m6;
      const float w7 = static_cast<float>((pw >> pack8_shift_for_lane(7)) & 0x0Fu) * s7 - m7;
#pragma unroll
      for (int r = 0; r < ROW_TILE; ++r) {
        const float xv = scalar_to_float<scalar_t>(
            x[static_cast<int64_t>(r) * in_features + k_base + j]);
        acc[r].a0 = fmaf(xv, w0, acc[r].a0);
        acc[r].a1 = fmaf(xv, w1, acc[r].a1);
        acc[r].a2 = fmaf(xv, w2, acc[r].a2);
        acc[r].a3 = fmaf(xv, w3, acc[r].a3);
        acc[r].a4 = fmaf(xv, w4, acc[r].a4);
        acc[r].a5 = fmaf(xv, w5, acc[r].a5);
        acc[r].a6 = fmaf(xv, w6, acc[r].a6);
        acc[r].a7 = fmaf(xv, w7, acc[r].a7);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc[r].a0 += __shfl_down(acc[r].a0, offset);
      acc[r].a1 += __shfl_down(acc[r].a1, offset);
      acc[r].a2 += __shfl_down(acc[r].a2, offset);
      acc[r].a3 += __shfl_down(acc[r].a3, offset);
      acc[r].a4 += __shfl_down(acc[r].a4, offset);
      acc[r].a5 += __shfl_down(acc[r].a5, offset);
      acc[r].a6 += __shfl_down(acc[r].a6, offset);
      acc[r].a7 += __shfl_down(acc[r].a7, offset);
    }
  }

  __shared__ float xchg[4 * 8];
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      xchg[r * 8 + 0] = acc[r].a0;
      xchg[r * 8 + 1] = acc[r].a1;
      xchg[r * 8 + 2] = acc[r].a2;
      xchg[r * 8 + 3] = acc[r].a3;
      xchg[r * 8 + 4] = acc[r].a4;
      xchg[r * 8 + 5] = acc[r].a5;
      xchg[r * 8 + 6] = acc[r].a6;
      xchg[r * 8 + 7] = acc[r].a7;
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
      float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
      r0 += xchg[r * 8 + 0];
      r1 += xchg[r * 8 + 1];
      r2 += xchg[r * 8 + 2];
      r3 += xchg[r * 8 + 3];
      r4 += xchg[r * 8 + 4];
      r5 += xchg[r * 8 + 5];
      r6 += xchg[r * 8 + 6];
      r7 += xchg[r * 8 + 7];
      const int64_t out_base = static_cast<int64_t>(r) * out_features + out_col;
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
}

// Exact dense-FFN fusion for two resident Q4_K rowtiles plus separate SiLU.
// Wave 0 owns gate and wave 1 owns up; each independently preserves the
// local32 rowtile K/FMA/shuffle tree. Wave leaders reproduce the zero-seeded
// BF16 projection boundary in LDS before wave 0 executes the unchanged
// BF16-load SiLU formula.
template <typename scalar_t, int ROW_TILE>
__launch_bounds__(64, 1)
__global__ void gguf_q4_k_pack8_dual_rowtile_silu_out_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ qweight_a,
    const float* __restrict__ scales_a,
    const float* __restrict__ mins_a,
    const int32_t* __restrict__ qweight_b,
    const float* __restrict__ scales_b,
    const float* __restrict__ mins_b,
    uint16_t* __restrict__ out,
    int in_features,
    int out_features,
    int out_packed) {
  const int64_t out_pack = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  if (out_pack >= out_packed) return;

  const int32_t* __restrict__ qweight = wave == 0 ? qweight_a : qweight_b;
  const float* __restrict__ scales = wave == 0 ? scales_a : scales_b;
  const float* __restrict__ mins = wave == 0 ? mins_a : mins_b;
  const int64_t out_col = out_pack << 3;
  const int64_t qw_base = out_pack * static_cast<int64_t>(in_features);
  pack8_row_acc acc[ROW_TILE];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
    acc[r] = pack8_row_acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }

  constexpr int kValuesPerThread = 8;
  constexpr int kStride = 32 * kValuesPerThread;
  for (int64_t k_base = static_cast<int64_t>(lane) * kValuesPerThread;
       k_base < in_features;
       k_base += kStride) {
    const int64_t group32 = k_base >> 5;
    const float* __restrict__ scale_ptr = scales + group32 * out_features + out_col;
    const float* __restrict__ min_ptr = mins + group32 * out_features + out_col;
    const float s0 = scale_ptr[0];
    const float s1 = scale_ptr[1];
    const float s2 = scale_ptr[2];
    const float s3 = scale_ptr[3];
    const float s4 = scale_ptr[4];
    const float s5 = scale_ptr[5];
    const float s6 = scale_ptr[6];
    const float s7 = scale_ptr[7];
    const float m0 = min_ptr[0];
    const float m1 = min_ptr[1];
    const float m2 = min_ptr[2];
    const float m3 = min_ptr[3];
    const float m4 = min_ptr[4];
    const float m5 = min_ptr[5];
    const float m6 = min_ptr[6];
    const float m7 = min_ptr[7];

#pragma unroll
    for (int j = 0; j < kValuesPerThread; ++j) {
      const uint32_t pw = static_cast<uint32_t>(qweight[qw_base + k_base + j]);
      const float w0 = static_cast<float>((pw >> pack8_shift_for_lane(0)) & 0x0Fu) * s0 - m0;
      const float w1 = static_cast<float>((pw >> pack8_shift_for_lane(1)) & 0x0Fu) * s1 - m1;
      const float w2 = static_cast<float>((pw >> pack8_shift_for_lane(2)) & 0x0Fu) * s2 - m2;
      const float w3 = static_cast<float>((pw >> pack8_shift_for_lane(3)) & 0x0Fu) * s3 - m3;
      const float w4 = static_cast<float>((pw >> pack8_shift_for_lane(4)) & 0x0Fu) * s4 - m4;
      const float w5 = static_cast<float>((pw >> pack8_shift_for_lane(5)) & 0x0Fu) * s5 - m5;
      const float w6 = static_cast<float>((pw >> pack8_shift_for_lane(6)) & 0x0Fu) * s6 - m6;
      const float w7 = static_cast<float>((pw >> pack8_shift_for_lane(7)) & 0x0Fu) * s7 - m7;
#pragma unroll
      for (int r = 0; r < ROW_TILE; ++r) {
        const float xv = scalar_to_float<scalar_t>(
            x[static_cast<int64_t>(r) * in_features + k_base + j]);
        acc[r].a0 = fmaf(xv, w0, acc[r].a0);
        acc[r].a1 = fmaf(xv, w1, acc[r].a1);
        acc[r].a2 = fmaf(xv, w2, acc[r].a2);
        acc[r].a3 = fmaf(xv, w3, acc[r].a3);
        acc[r].a4 = fmaf(xv, w4, acc[r].a4);
        acc[r].a5 = fmaf(xv, w5, acc[r].a5);
        acc[r].a6 = fmaf(xv, w6, acc[r].a6);
        acc[r].a7 = fmaf(xv, w7, acc[r].a7);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc[r].a0 += __shfl_down(acc[r].a0, offset);
      acc[r].a1 += __shfl_down(acc[r].a1, offset);
      acc[r].a2 += __shfl_down(acc[r].a2, offset);
      acc[r].a3 += __shfl_down(acc[r].a3, offset);
      acc[r].a4 += __shfl_down(acc[r].a4, offset);
      acc[r].a5 += __shfl_down(acc[r].a5, offset);
      acc[r].a6 += __shfl_down(acc[r].a6, offset);
      acc[r].a7 += __shfl_down(acc[r].a7, offset);
    }
  }

  __shared__ uint16_t projected[2][4][8];
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
      v0 += acc[r].a0;
      v1 += acc[r].a1;
      v2 += acc[r].a2;
      v3 += acc[r].a3;
      v4 += acc[r].a4;
      v5 += acc[r].a5;
      v6 += acc[r].a6;
      v7 += acc[r].a7;
      projected[wave][r][0] = float_to_bf16_bits(v0);
      projected[wave][r][1] = float_to_bf16_bits(v1);
      projected[wave][r][2] = float_to_bf16_bits(v2);
      projected[wave][r][3] = float_to_bf16_bits(v3);
      projected[wave][r][4] = float_to_bf16_bits(v4);
      projected[wave][r][5] = float_to_bf16_bits(v5);
      projected[wave][r][6] = float_to_bf16_bits(v6);
      projected[wave][r][7] = float_to_bf16_bits(v7);
    }
  }
  __syncthreads();

  if (tid < ROW_TILE * 8) {
    const int row = tid >> 3;
    const int col = tid & 7;
    const float gate = bf16_bits_to_float(projected[0][row][col]);
    const float up = bf16_bits_to_float(projected[1][row][col]);
    const float sig = 1.0f / (1.0f + expf(-gate));
    out[static_cast<int64_t>(row) * out_features + out_col + col] =
        float_to_bf16_bits(gate * sig * up);
  }
}

// Exact populated-prefill extension of the small-B rowtile above. Each wave
// owns COL_PACKS adjacent resident output packs and a fixed ROW_TILE token
// chunk. Independent rows/columns are interleaved only around the retained
// per-output arithmetic: every accumulator sees the same contiguous-8 K
// traversal, FP32 fmaf sequence, wave32 tree, zero-seeded final sum, and BF16
// store as gguf_q4_k_pack8_prefill_out_kernel.
template <typename scalar_t, typename out_t, int COL_PACKS, int ROW_TILE>
__launch_bounds__(32, 1)
__global__ void gguf_q4_k_pack8_exact_prefill_tiled_out_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    out_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features,
    int out_packed) {
  static_assert(COL_PACKS == 1 || COL_PACKS == 2, "bounded output-pack tile");
  static_assert(
      ROW_TILE == 2 || ROW_TILE == 4 || ROW_TILE == 8,
      "bounded token-row tile");

  const int out_pack_base = static_cast<int>(blockIdx.x) * COL_PACKS;
  const int row_base = static_cast<int>(blockIdx.y) * ROW_TILE;
  const int tid = threadIdx.x;
  if (out_pack_base >= out_packed || row_base >= rows) return;

  float acc[ROW_TILE][COL_PACKS][8];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int p = 0; p < COL_PACKS; ++p) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        acc[r][p][c] = 0.0f;
      }
    }
  }

  constexpr int kValuesPerThread = 8;
  constexpr int kStride = 32 * kValuesPerThread;
  for (int64_t k_base = static_cast<int64_t>(tid) * kValuesPerThread;
       k_base < in_features;
       k_base += kStride) {
    const int64_t group32 = k_base >> 5;
    float scale_tile[COL_PACKS][8];
    float min_tile[COL_PACKS][8];
#pragma unroll
    for (int p = 0; p < COL_PACKS; ++p) {
      const int out_col = (out_pack_base + p) << 3;
      const float* __restrict__ scale_ptr =
          scales + group32 * out_features + out_col;
      const float* __restrict__ min_ptr =
          mins + group32 * out_features + out_col;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        scale_tile[p][c] = scale_ptr[c];
        min_tile[p][c] = min_ptr[c];
      }
    }

#pragma unroll
    for (int j = 0; j < kValuesPerThread; ++j) {
      float x_tile[ROW_TILE];
#pragma unroll
      for (int r = 0; r < ROW_TILE; ++r) {
        const int row = row_base + r;
        const int safe_row = row < rows ? row : rows - 1;
        x_tile[r] = scalar_to_float<scalar_t>(
            x[static_cast<int64_t>(safe_row) * in_features + k_base + j]);
      }
#pragma unroll
      for (int p = 0; p < COL_PACKS; ++p) {
        const int out_pack = out_pack_base + p;
        const int64_t q_index =
            static_cast<int64_t>(out_pack) * in_features + k_base + j;
        const uint32_t packed = static_cast<uint32_t>(qweight[q_index]);
        float weight_tile[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const float q = static_cast<float>(
              (packed >> pack8_shift_for_lane(c)) & 0x0Fu);
          weight_tile[c] = q * scale_tile[p][c] - min_tile[p][c];
        }
#pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            acc[r][p][c] = fmaf(x_tile[r], weight_tile[c], acc[r][p][c]);
          }
        }
      }
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
      for (int p = 0; p < COL_PACKS; ++p) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          acc[r][p][c] += __shfl_down(acc[r][p][c], offset);
        }
      }
    }
  }

  __shared__ float xchg[ROW_TILE][COL_PACKS][8];
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
      for (int p = 0; p < COL_PACKS; ++p) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          xchg[r][p][c] = acc[r][p][c];
        }
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row_base + r;
      if (row >= rows) continue;
#pragma unroll
      for (int p = 0; p < COL_PACKS; ++p) {
        const int out_pack = out_pack_base + p;
        if (out_pack >= out_packed) continue;
        const int out_col = out_pack << 3;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          float total = 0.0f;
          total += xchg[r][p][c];
          store_output<out_t>(
              out,
              static_cast<int64_t>(row) * out_features + out_col + c,
              total);
        }
      }
    }
  }
}

template <typename scalar_t, bool kFuseSilu>
__launch_bounds__(128, 2)
__global__ void gguf_q4_k_pack8_dual_prefill_out_kernel(
    const scalar_t* __restrict__ x,
    const int32_t* __restrict__ qweight_a,
    const float* __restrict__ scales_a,
    const float* __restrict__ mins_a,
    const int32_t* __restrict__ qweight_b,
    const float* __restrict__ scales_b,
    const float* __restrict__ mins_b,
    scalar_t* __restrict__ out_a,
    scalar_t* __restrict__ out_b,
    scalar_t* __restrict__ out_silu,
    int rows,
    int in_features,
    int out_features,
    int out_packed) {
  const int64_t out_pack = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  if (out_pack >= out_packed || row >= rows) return;

  const int64_t out_col = out_pack << 3;
  const int64_t x_base = row * static_cast<int64_t>(in_features);
  const int64_t qw_base = out_pack * static_cast<int64_t>(in_features);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
  uint16_t gate0 = 0, gate1 = 0, gate2 = 0, gate3 = 0;
  uint16_t gate4 = 0, gate5 = 0, gate6 = 0, gate7 = 0;

  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    const int64_t group32 = k_base >> 5;
    const float* __restrict__ sa = scales_a + group32 * out_features + out_col;
    const float* __restrict__ ma = mins_a + group32 * out_features + out_col;
    const float* __restrict__ sb = scales_b + group32 * out_features + out_col;
    const float* __restrict__ mb = mins_b + group32 * out_features + out_col;
    const float sa0 = sa[0], sa1 = sa[1], sa2 = sa[2], sa3 = sa[3];
    const float sa4 = sa[4], sa5 = sa[5], sa6 = sa[6], sa7 = sa[7];
    const float ma0 = ma[0], ma1 = ma[1], ma2 = ma[2], ma3 = ma[3];
    const float ma4 = ma[4], ma5 = ma[5], ma6 = ma[6], ma7 = ma[7];
    const float sb0 = sb[0], sb1 = sb[1], sb2 = sb[2], sb3 = sb[3];
    const float sb4 = sb[4], sb5 = sb[5], sb6 = sb[6], sb7 = sb[7];
    const float mb0 = mb[0], mb1 = mb[1], mb2 = mb[2], mb3 = mb[3];
    const float mb4 = mb[4], mb5 = mb[5], mb6 = mb[6], mb7 = mb[7];

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float xv = scalar_to_float<scalar_t>(x[x_base + k_base + j]);
      const uint32_t pwa = static_cast<uint32_t>(qweight_a[qw_base + k_base + j]);
      const uint32_t pwb = static_cast<uint32_t>(qweight_b[qw_base + k_base + j]);
      const float qa0 = static_cast<float>((pwa >> pack8_shift_for_lane(0)) & 0x0Fu);
      const float qa1 = static_cast<float>((pwa >> pack8_shift_for_lane(1)) & 0x0Fu);
      const float qa2 = static_cast<float>((pwa >> pack8_shift_for_lane(2)) & 0x0Fu);
      const float qa3 = static_cast<float>((pwa >> pack8_shift_for_lane(3)) & 0x0Fu);
      const float qa4 = static_cast<float>((pwa >> pack8_shift_for_lane(4)) & 0x0Fu);
      const float qa5 = static_cast<float>((pwa >> pack8_shift_for_lane(5)) & 0x0Fu);
      const float qa6 = static_cast<float>((pwa >> pack8_shift_for_lane(6)) & 0x0Fu);
      const float qa7 = static_cast<float>((pwa >> pack8_shift_for_lane(7)) & 0x0Fu);
      const float qb0 = static_cast<float>((pwb >> pack8_shift_for_lane(0)) & 0x0Fu);
      const float qb1 = static_cast<float>((pwb >> pack8_shift_for_lane(1)) & 0x0Fu);
      const float qb2 = static_cast<float>((pwb >> pack8_shift_for_lane(2)) & 0x0Fu);
      const float qb3 = static_cast<float>((pwb >> pack8_shift_for_lane(3)) & 0x0Fu);
      const float qb4 = static_cast<float>((pwb >> pack8_shift_for_lane(4)) & 0x0Fu);
      const float qb5 = static_cast<float>((pwb >> pack8_shift_for_lane(5)) & 0x0Fu);
      const float qb6 = static_cast<float>((pwb >> pack8_shift_for_lane(6)) & 0x0Fu);
      const float qb7 = static_cast<float>((pwb >> pack8_shift_for_lane(7)) & 0x0Fu);
      a0 = fmaf(xv, qa0 * sa0 - ma0, a0); a1 = fmaf(xv, qa1 * sa1 - ma1, a1);
      a2 = fmaf(xv, qa2 * sa2 - ma2, a2); a3 = fmaf(xv, qa3 * sa3 - ma3, a3);
      a4 = fmaf(xv, qa4 * sa4 - ma4, a4); a5 = fmaf(xv, qa5 * sa5 - ma5, a5);
      a6 = fmaf(xv, qa6 * sa6 - ma6, a6); a7 = fmaf(xv, qa7 * sa7 - ma7, a7);
      b0 = fmaf(xv, qb0 * sb0 - mb0, b0); b1 = fmaf(xv, qb1 * sb1 - mb1, b1);
      b2 = fmaf(xv, qb2 * sb2 - mb2, b2); b3 = fmaf(xv, qb3 * sb3 - mb3, b3);
      b4 = fmaf(xv, qb4 * sb4 - mb4, b4); b5 = fmaf(xv, qb5 * sb5 - mb5, b5);
      b6 = fmaf(xv, qb6 * sb6 - mb6, b6); b7 = fmaf(xv, qb7 * sb7 - mb7, b7);
    }
  }

  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const int64_t group32 = in_col >> 5;
    const uint32_t pwa = static_cast<uint32_t>(qweight_a[qw_base + in_col]);
    const uint32_t pwb = static_cast<uint32_t>(qweight_b[qw_base + in_col]);
    const float* __restrict__ sa = scales_a + group32 * out_features + out_col;
    const float* __restrict__ ma = mins_a + group32 * out_features + out_col;
    const float* __restrict__ sb = scales_b + group32 * out_features + out_col;
    const float* __restrict__ mb = mins_b + group32 * out_features + out_col;
    const float xv = scalar_to_float<scalar_t>(x[x_base + in_col]);
    a0 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(0)) & 0x0Fu) * sa[0] - ma[0], a0);
    a1 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(1)) & 0x0Fu) * sa[1] - ma[1], a1);
    a2 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(2)) & 0x0Fu) * sa[2] - ma[2], a2);
    a3 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(3)) & 0x0Fu) * sa[3] - ma[3], a3);
    a4 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(4)) & 0x0Fu) * sa[4] - ma[4], a4);
    a5 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(5)) & 0x0Fu) * sa[5] - ma[5], a5);
    a6 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(6)) & 0x0Fu) * sa[6] - ma[6], a6);
    a7 = fmaf(xv, static_cast<float>((pwa >> pack8_shift_for_lane(7)) & 0x0Fu) * sa[7] - ma[7], a7);
    b0 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(0)) & 0x0Fu) * sb[0] - mb[0], b0);
    b1 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(1)) & 0x0Fu) * sb[1] - mb[1], b1);
    b2 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(2)) & 0x0Fu) * sb[2] - mb[2], b2);
    b3 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(3)) & 0x0Fu) * sb[3] - mb[3], b3);
    b4 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(4)) & 0x0Fu) * sb[4] - mb[4], b4);
    b5 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(5)) & 0x0Fu) * sb[5] - mb[5], b5);
    b6 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(6)) & 0x0Fu) * sb[6] - mb[6], b6);
    b7 = fmaf(xv, static_cast<float>((pwb >> pack8_shift_for_lane(7)) & 0x0Fu) * sb[7] - mb[7], b7);
  }

  {
    GGUF_Q4K_PACK8_REDUCE(a0, a1, a2, a3, a4, a5, a6, a7, ar0, ar1, ar2, ar3, ar4, ar5, ar6, ar7);
    if (tid == 0) {
      if constexpr (kFuseSilu) {
        gate0 = float_to_bf16_bits(ar0); gate1 = float_to_bf16_bits(ar1);
        gate2 = float_to_bf16_bits(ar2); gate3 = float_to_bf16_bits(ar3);
        gate4 = float_to_bf16_bits(ar4); gate5 = float_to_bf16_bits(ar5);
        gate6 = float_to_bf16_bits(ar6); gate7 = float_to_bf16_bits(ar7);
      } else {
        const int64_t out_base = row * static_cast<int64_t>(out_features) + out_col;
        store_output<scalar_t>(out_a, out_base + 0, ar0); store_output<scalar_t>(out_a, out_base + 1, ar1);
        store_output<scalar_t>(out_a, out_base + 2, ar2); store_output<scalar_t>(out_a, out_base + 3, ar3);
        store_output<scalar_t>(out_a, out_base + 4, ar4); store_output<scalar_t>(out_a, out_base + 5, ar5);
        store_output<scalar_t>(out_a, out_base + 6, ar6); store_output<scalar_t>(out_a, out_base + 7, ar7);
      }
    }
  }
  __syncthreads();
  {
    GGUF_Q4K_PACK8_REDUCE(b0, b1, b2, b3, b4, b5, b6, b7, br0, br1, br2, br3, br4, br5, br6, br7);
    if (tid == 0) {
      const int64_t out_base = row * static_cast<int64_t>(out_features) + out_col;
      if constexpr (kFuseSilu) {
        const float g0 = bf16_bits_to_float(gate0), u0 = bf16_bits_to_float(float_to_bf16_bits(br0));
        const float g1 = bf16_bits_to_float(gate1), u1 = bf16_bits_to_float(float_to_bf16_bits(br1));
        const float g2 = bf16_bits_to_float(gate2), u2 = bf16_bits_to_float(float_to_bf16_bits(br2));
        const float g3 = bf16_bits_to_float(gate3), u3 = bf16_bits_to_float(float_to_bf16_bits(br3));
        const float g4 = bf16_bits_to_float(gate4), u4 = bf16_bits_to_float(float_to_bf16_bits(br4));
        const float g5 = bf16_bits_to_float(gate5), u5 = bf16_bits_to_float(float_to_bf16_bits(br5));
        const float g6 = bf16_bits_to_float(gate6), u6 = bf16_bits_to_float(float_to_bf16_bits(br6));
        const float g7 = bf16_bits_to_float(gate7), u7 = bf16_bits_to_float(float_to_bf16_bits(br7));
        const float sig0 = 1.0f / (1.0f + expf(-g0));
        const float sig1 = 1.0f / (1.0f + expf(-g1));
        const float sig2 = 1.0f / (1.0f + expf(-g2));
        const float sig3 = 1.0f / (1.0f + expf(-g3));
        const float sig4 = 1.0f / (1.0f + expf(-g4));
        const float sig5 = 1.0f / (1.0f + expf(-g5));
        const float sig6 = 1.0f / (1.0f + expf(-g6));
        const float sig7 = 1.0f / (1.0f + expf(-g7));
        store_output<scalar_t>(out_silu, out_base + 0, g0 * sig0 * u0);
        store_output<scalar_t>(out_silu, out_base + 1, g1 * sig1 * u1);
        store_output<scalar_t>(out_silu, out_base + 2, g2 * sig2 * u2);
        store_output<scalar_t>(out_silu, out_base + 3, g3 * sig3 * u3);
        store_output<scalar_t>(out_silu, out_base + 4, g4 * sig4 * u4);
        store_output<scalar_t>(out_silu, out_base + 5, g5 * sig5 * u5);
        store_output<scalar_t>(out_silu, out_base + 6, g6 * sig6 * u6);
        store_output<scalar_t>(out_silu, out_base + 7, g7 * sig7 * u7);
      } else {
        store_output<scalar_t>(out_b, out_base + 0, br0); store_output<scalar_t>(out_b, out_base + 1, br1);
        store_output<scalar_t>(out_b, out_base + 2, br2); store_output<scalar_t>(out_b, out_base + 3, br3);
        store_output<scalar_t>(out_b, out_base + 4, br4); store_output<scalar_t>(out_b, out_base + 5, br5);
        store_output<scalar_t>(out_b, out_base + 6, br6); store_output<scalar_t>(out_b, out_base + 7, br7);
      }
    }
  }
}

template <typename scalar_t, bool kFuseSilu>
int launch_gguf_q4_k_pack8_dual_gemv_out(
    const scalar_t* x,
    const int32_t* qweight_a,
    const float* scales_a,
    const float* mins_a,
    const int32_t* qweight_b,
    const float* scales_b,
    const float* mins_b,
    scalar_t* out_a,
    scalar_t* out_b,
    scalar_t* out_silu,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || scales_a == nullptr || mins_a == nullptr ||
      qweight_b == nullptr || scales_b == nullptr || mins_b == nullptr ||
      (kFuseSilu ? out_silu == nullptr : (out_a == nullptr || out_b == nullptr)) ||
      rows <= 0 || in_features <= 0 || out_features <= 0 || (in_features % QK_K) != 0 ||
      (out_features % 8) != 0 || (threads != 32 && threads != 64 && threads != 128)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows));
  gguf_q4_k_pack8_dual_prefill_out_kernel<scalar_t, kFuseSilu><<<grid, block, 0, stream>>>(
      x, qweight_a, scales_a, mins_a, qweight_b, scales_b, mins_b, out_a, out_b, out_silu,
      static_cast<int>(rows), static_cast<int>(in_features), static_cast<int>(out_features), static_cast<int>(out_packed));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_pack8_gemv_out(
    const scalar_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || scales == nullptr || mins == nullptr ||
      out == nullptr || rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % QK_K) != 0 || (out_features % 8) != 0 ||
      (threads != 32 && threads != 64 && threads != 128)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows));
  gguf_q4_k_pack8_prefill_out_kernel<scalar_t, out_t, false><<<grid, block, 0, stream>>>(
      x,
      qweight,
      scales,
      mins,
      nullptr,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features),
      static_cast<int>(out_packed));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_pack8_preload_out(
    const scalar_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || scales == nullptr || mins == nullptr ||
      out == nullptr || rows != 1 || in_features <= 0 || out_features <= 0 ||
      (in_features % QK_K) != 0 || (out_features % 8) != 0 || threads != 128 ||
      in_features > 16384) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows));
  const size_t shmem = static_cast<size_t>(in_features >> 5) * 8 * 2 * sizeof(float);
  gguf_q4_k_pack8_preload_out_kernel<scalar_t, out_t><<<grid, block, shmem, stream>>>(
      x, qweight, scales, mins, out, static_cast<int>(rows),
      static_cast<int>(in_features), static_cast<int>(out_features),
      static_cast<int>(out_packed));
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t>
int launch_gguf_q4_k_pack8_rowtile_out(
    const scalar_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || scales == nullptr || mins == nullptr ||
      out == nullptr || rows < 2 || rows > 4 || in_features <= 0 ||
      out_features <= 0 || (in_features % QK_K) != 0 ||
      (out_features % 8) != 0 || threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(32);
  const dim3 grid(static_cast<unsigned int>(out_packed));
#define GGUF_Q4K_PACK8_ROWTILE_CASE(N)                                       \
  case N:                                                                     \
    gguf_q4_k_pack8_rowtile_out_kernel<scalar_t, out_t, N>                   \
        <<<grid, block, 0, stream>>>(                                         \
            x, qweight, scales, mins, out, static_cast<int>(in_features),    \
            static_cast<int>(out_features), static_cast<int>(out_packed));   \
    break;
  switch (static_cast<int>(rows)) {
    GGUF_Q4K_PACK8_ROWTILE_CASE(2)
    GGUF_Q4K_PACK8_ROWTILE_CASE(3)
    GGUF_Q4K_PACK8_ROWTILE_CASE(4)
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
#undef GGUF_Q4K_PACK8_ROWTILE_CASE
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t>
int launch_gguf_q4_k_pack8_dual_rowtile_silu_out(
    const scalar_t* x,
    const int32_t* qweight_a,
    const float* scales_a,
    const float* mins_a,
    const int32_t* qweight_b,
    const float* scales_b,
    const float* mins_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight_a == nullptr || scales_a == nullptr || mins_a == nullptr ||
      qweight_b == nullptr || scales_b == nullptr || mins_b == nullptr ||
      out == nullptr || rows < 2 || rows > 4 || in_features <= 0 ||
      out_features <= 0 || (in_features % QK_K) != 0 ||
      (out_features % 8) != 0 || threads != 64) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(64);
  const dim3 grid(static_cast<unsigned int>(out_packed));
#define GGUF_Q4K_PACK8_DUAL_ROWTILE_SILU_CASE(N)                            \
  case N:                                                                     \
    gguf_q4_k_pack8_dual_rowtile_silu_out_kernel<scalar_t, N>               \
        <<<grid, block, 0, stream>>>(                                         \
            x, qweight_a, scales_a, mins_a, qweight_b, scales_b, mins_b,     \
            out, static_cast<int>(in_features), static_cast<int>(out_features), \
            static_cast<int>(out_packed));                                   \
    break;
  switch (static_cast<int>(rows)) {
    GGUF_Q4K_PACK8_DUAL_ROWTILE_SILU_CASE(2)
    GGUF_Q4K_PACK8_DUAL_ROWTILE_SILU_CASE(3)
    GGUF_Q4K_PACK8_DUAL_ROWTILE_SILU_CASE(4)
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
#undef GGUF_Q4K_PACK8_DUAL_ROWTILE_SILU_CASE
  return static_cast<int>(hipGetLastError());
}

template <typename scalar_t, typename out_t, int COL_PACKS, int ROW_TILE>
int launch_gguf_q4_k_pack8_exact_prefill_tiled_out(
    const scalar_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    out_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  constexpr int kColTile = COL_PACKS * 8;
  if (x == nullptr || qweight == nullptr || scales == nullptr || mins == nullptr ||
      out == nullptr || rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % QK_K) != 0 || (out_features % kColTile) != 0 ||
      threads != 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>(out_packed / COL_PACKS),
      static_cast<unsigned int>((rows + ROW_TILE - 1) / ROW_TILE));
  gguf_q4_k_pack8_exact_prefill_tiled_out_kernel<
      scalar_t, out_t, COL_PACKS, ROW_TILE><<<grid, block, 0, stream>>>(
      x,
      qweight,
      scales,
      mins,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features),
      static_cast<int>(out_packed));
  return static_cast<int>(hipGetLastError());
}

}  // namespace

extern "C" int hipengine_gguf_q4_k_gemv_f32_f32_out(
    const float* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_out<float, float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_rowtile_f32_f32_out(
    const float* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_rowtile_out<float, float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_rowtile_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_rowtile_out<uint16_t, float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_rowtile_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_rowtile_out<uint16_t, uint16_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_f32_fp16_out(
    const float* x,
    const uint8_t* qweight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_out<float, half_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_fp16_f32_out(
    const half_t* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_out<half_t, float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_fp16_fp16_out(
    const half_t* x,
    const uint8_t* qweight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_out<half_t, half_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_bf16_f32_out(
    const uint16_t* x,
    const uint8_t* qweight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_out<uint16_t, float>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_bf16_fp16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_out<uint16_t, half_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_gemv_bf16_bf16_out(
    const uint16_t* x,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_gemv_out<uint16_t, uint16_t>(
      x, qweight, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q4_k_selected_gemv_out<float, float>(
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* selected,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_selected_gemv_out<uint16_t, uint16_t>(
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream);
}

// One launch covers every expert: block (out_col, expert) walks that expert's
// compact rows in batches of eight, so each weight element is dequantized once
// per column instead of once per row. The block size is the per-row kernel's,
// because it is also the k-stride, and matching it is what keeps the output
// bit-identical.
extern "C" int hipengine_gguf_q4_k_selected_grouped_prefill_compact_rowbatch8_bf16_bf16_out(
    const void* x,
    const void* expert_start,
    const void* qweight,
    void* out,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || expert_start == nullptr || qweight == nullptr || out == nullptr ||
      compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features <= 0 ||
      compact_rows > INT32_MAX || num_experts > INT32_MAX ||
      in_features > INT32_MAX || out_features > INT32_MAX) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 128;
  constexpr int row_batch = 8;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(
      static_cast<unsigned int>(out_features),
      static_cast<unsigned int>(num_experts));
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_grouped_prefill_out_kernel<row_batch>),
      grid, block, 0, stream,
      static_cast<const uint16_t*>(x),
      static_cast<const int64_t*>(expert_start),
      static_cast<const uint8_t*>(qweight),
      static_cast<uint16_t*>(out),
      static_cast<int>(compact_rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

// Same contract as the plain grouped launcher, plus the staged activation tile:
// grid.x covers OUT_TILE output columns per block so the block's staged rows are
// reused across them. out_features does not have to be a multiple of OUT_TILE;
// the tail block guards the columns past the end. The block size is the per-row
// kernel's because it is also the k-stride, and matching it is what keeps the
// output bit-identical.
// Same contract as the plain grouped launcher, plus the staged activation tile:
// grid.x covers OUT_TILE output columns per block so the block's staged rows are
// reused across them. out_features does not have to be a multiple of OUT_TILE;
// the tail block guards the columns past the end. The block size is the per-row
// kernel's because it is also the k-stride, and matching it is what keeps the
// output bit-identical.
//
// The tile shape is a launch shape and not an arithmetic choice: the
// per-(column, row) shuffle tree and the wave-sum order are unchanged, so every
// shape is bit-identical to every other. Measured 2026-09-27 at this route's own
// geometry (in 2816, out 1408, 128 experts, 4096 rows, grid 176 x 128, 567
// passes at row_batch 8): row_batch 4 with out_tile 8 is 32.52 ms against the
// row_batch 8 shape's 35.75 ms, 1.10x, with 0 of 11,534,336 bf16 outputs
// differing. The rest of the sweep is worse - out_tile 4 is 1.44-1.57x slower at
// either row batch, row_batch 2 is 1.22x, out_tile 16 is 1.02x, row_batch 16 is
// 2.05x, and out_tile 2 is 2.17x.
extern "C" int hipengine_gguf_q4_k_selected_grouped_prefill_staged_out8_bf16_bf16_out(
    const void* x,
    const void* expert_start,
    const void* qweight,
    void* out,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (x == nullptr || expert_start == nullptr || qweight == nullptr || out == nullptr ||
      compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      (in_features % QK_K) != 0 || out_features <= 0 ||
      compact_rows > INT32_MAX || num_experts > INT32_MAX ||
      in_features > INT32_MAX || out_features > INT32_MAX) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 128;
  constexpr int row_batch = 4;
  constexpr int out_tile = 8;
  constexpr int k_tile = 256;
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(
      static_cast<unsigned int>((out_features + out_tile - 1) / out_tile),
      static_cast<unsigned int>(num_experts));
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_grouped_prefill_staged_kernel<row_batch, out_tile, k_tile>),
      grid, block, 0, stream,
      static_cast<const uint16_t*>(x),
      static_cast<const int64_t*>(expert_start),
      static_cast<const uint8_t*>(qweight),
      static_cast<uint16_t*>(out),
      static_cast<int>(compact_rows),
      static_cast<int>(num_experts),
      static_cast<int>(in_features),
      static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_selected_dual_gemv_out<uint16_t, uint16_t>(
      x, selected, qweight_a, qweight_b, out_a, out_b, x_rows, rows, num_experts,
      in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_silu_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_selected_dual_silu_gemv_out<uint16_t>(
      x, selected, qweight_a, qweight_b, out, x_rows, rows, num_experts,
      in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out(
    const void* xq,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    void* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!xq || !selected || !qweight_a || !qweight_b || !out ||
      x_rows <= 0 || rows <= 0 || rows > 12 || num_experts <= 0 ||
      in_features <= 0 || (in_features % QK_K) || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int q8_blocks_per_row = (in_features + 31) / 32;
  const uint32_t warps = static_cast<uint32_t>(rows);
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_kernel),
      dim3(static_cast<uint32_t>(out_features)), dim3(warps * 32), 0, stream,
      reinterpret_cast<const gguf_q8_1_block*>(xq), selected, qweight_a,
      qweight_b, static_cast<uint16_t*>(out),
      static_cast<int>(x_rows), static_cast<int>(rows),
      static_cast<int>(num_experts), static_cast<int>(in_features),
      static_cast<int>(out_features), q8_blocks_per_row);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64_gemv_bf16_bf16_out(
    const void* xq,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_gguf_q4_k_selected_dual_q8_1_dp4a_silu_logical128_t64(
      reinterpret_cast<const gguf_q8_1_block*>(xq), selected, qweight_a,
      qweight_b, out, x_rows, rows, num_experts, in_features, out_features,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_silu_logical128_t64_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  return launch_gguf_q4_k_selected_dual_silu_logical128_t64<uint16_t>(
      x, selected, qweight_a, qweight_b, out, x_rows, rows, num_experts,
      in_features, out_features, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out(
    const uint16_t* x, const int64_t* selected,
    const uint8_t* qweight_a, const uint8_t* qweight_b, uint16_t* out,
    int64_t x_rows, int64_t rows, int64_t num_experts,
    int64_t in_features, int64_t out_features, hipStream_t stream) {
  if (!x || !selected || !qweight_a || !qweight_b || !out ||
      x_rows != 1 || rows != 8 || num_experts != 256 ||
      in_features != 2048 || out_features != 512) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(q4_k_selected_dual_silu_logical128_k2048_t32_kernel,
      dim3(512, 8), dim3(32), 0, stream, x, selected, qweight_a, qweight_b, out);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_quantize_bf16_q8_1(
    const uint16_t* x,
    void* xq,
    int64_t rows,
    int64_t in_features,
    hipStream_t stream) {
  return launch_gguf_quantize_q8_1<uint16_t>(
      x, reinterpret_cast<gguf_q8_1_block*>(xq), rows, in_features, stream);
}

extern "C" int hipengine_gguf_q4_k_quantize_bf16_q8_1x2(
    const uint16_t* x,
    void* xq,
    int64_t rows,
    int64_t in_features,
    hipStream_t stream) {
  return launch_gguf_quantize_q8_1x2<uint16_t>(
      x, reinterpret_cast<gguf_q8_1_block*>(xq), rows, in_features, stream);
}

extern "C" int hipengine_gguf_q4_k_quantize_bf16_q8_1x2_interleaved(
    const uint16_t* x,
    void* xq,
    int64_t rows,
    int64_t layout_rows,
    int64_t in_features,
    hipStream_t stream) {
  return launch_gguf_quantize_q8_1x2_interleaved<uint16_t>(
      x, xq, rows, layout_rows, in_features, stream);
}

extern "C" int hipengine_gguf_q4_k_quantize_f32_q8_1(
    const float* x,
    void* xq,
    int64_t rows,
    int64_t in_features,
    hipStream_t stream) {
  return launch_gguf_quantize_q8_1<float>(
      x, reinterpret_cast<gguf_q8_1_block*>(xq), rows, in_features, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_gemv_q8_1_dp4a_bf16_bf16_out(
    const void* xq,
    const int64_t* selected,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_selected_dual_q8_1_dp4a_gemv_out<uint16_t>(
      reinterpret_cast<const gguf_q8_1_block*>(xq),
      selected,
      qweight_a,
      qweight_b,
      out_a,
      out_b,
      x_rows,
      rows,
      num_experts,
      in_features,
      out_features,
      threads,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_pack8_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q4_k_selected_pack8_gemv_out<float, float>(
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream);
}

template <bool UniformHeader = false, bool FixedDecode = false>
static int launch_gguf_q4_k_selected_wavecol(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream, bool allow_aligned) {
  if (!x || !selected || !qweight || !out || x_rows <= 0 || rows <= 0 ||
      rows % x_rows != 0 || num_experts <= 0 || in_features <= 0 ||
      in_features % QK_K != 0 || out_features <= 0 || threads != 128 ||
      rows > INT32_MAX || num_experts > INT32_MAX ||
      in_features > INT32_MAX || out_features > INT32_MAX) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  static_assert(Q4_K_BLOCK_BYTES % 16 == 0, "Q4_K headers must retain base alignment");
  const auto kernel = allow_aligned && reinterpret_cast<uintptr_t>(qweight) % 16 == 0
      ? (FixedDecode && in_features == 6 * QK_K
          ? gguf_q4_k_selected_wavecol_f32_kernel<true, UniformHeader, 6>
          : gguf_q4_k_selected_wavecol_f32_kernel<true, UniformHeader>)
      : gguf_q4_k_selected_wavecol_f32_kernel<false>;
  const dim3 grid(static_cast<unsigned int>((out_features + 3) / 4), static_cast<unsigned int>(rows));
  hipLaunchKernelGGL(kernel, grid, dim3(128), 0, stream,
                    x, selected, qweight, out, static_cast<int>(x_rows), static_cast<int>(rows),
                    static_cast<int>(num_experts), static_cast<int>(in_features), static_cast<int>(out_features));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol(x, selected, qweight, out, x_rows, rows, num_experts,
                                          in_features, out_features, threads, stream, false);
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_aligned_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol(x, selected, qweight, out, x_rows, rows, num_experts,
                                          in_features, out_features, threads, stream, true);
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol<true>(x, selected, qweight, out, x_rows, rows, num_experts,
                                                in_features, out_features, threads, stream, true);
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_uniform_fixed_gemv_f32_f32_out(
    const float* x, const int64_t* selected, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol<true, true>(x, selected, qweight, out, x_rows, rows, num_experts,
                                                      in_features, out_features, threads, stream, true);
}

template <bool UniformHeader, bool Dpp = false, bool HoistHeader = false, bool RouteBranch = false>
static int launch_gguf_q4_k_selected_wavecol_pairrows_f32(
    const float* x, const int32_t* map, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t k, int64_t n,
    int64_t pairs, hipStream_t stream) {
  if (!x || !map || !qweight || !out || x_rows <= 0 || rows <= 0 || rows > INT32_MAX ||
      rows % x_rows || experts <= 0 || experts > INT32_MAX || k <= 0 || k > INT32_MAX || k % QK_K ||
      n <= 0 || n > INT32_MAX || pairs <= 0 || pairs > 65535 || pairs > rows || pairs < (rows + 1) / 2 ||
      experts * n > INT64_MAX / (k / QK_K * Q4_K_BLOCK_BYTES)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  static_assert(Q4_K_BLOCK_BYTES % 16 == 0, "Q4_K headers must retain base alignment");
  // Validation above ensures a positive fanout that fits in an int.
  const auto fanout = static_cast<unsigned int>(rows / x_rows);
  const bool aligned = reinterpret_cast<uintptr_t>(qweight) % 16 == 0;
  // Preserve the byte-load fallback; specialize the common aligned route.
  const bool shift_rows = aligned && (fanout & (fanout - 1u)) == 0;
  const auto kernel = shift_rows
      ? (k == 6 * QK_K
            ? gguf_q4_k_selected_wavecol_pairrows_f32_kernel<true, true, 6, UniformHeader, Dpp, HoistHeader, RouteBranch>
            : gguf_q4_k_selected_wavecol_pairrows_f32_kernel<true, true>)
      : aligned ? gguf_q4_k_selected_wavecol_pairrows_f32_kernel<true, false>
                : gguf_q4_k_selected_wavecol_pairrows_f32_kernel<false, false>;
  const int row_index_arg = shift_rows ? __builtin_ctz(fanout) : static_cast<int>(fanout);
  const dim3 grid(static_cast<unsigned int>((n + 3) / 4), static_cast<unsigned int>(pairs));
  hipLaunchKernelGGL(kernel, grid, dim3(128), 0, stream,
                    x, map, qweight, out, row_index_arg, static_cast<int>(rows),
                    static_cast<int>(experts), static_cast<int>(k), static_cast<int>(n));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_pairrows_f32(
    const float* x, const int32_t* map, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t k, int64_t n,
    int64_t pairs, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol_pairrows_f32<false>(
      x, map, qweight, out, x_rows, rows, experts, k, n, pairs, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_f32(
    const float* x, const int32_t* map, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t k, int64_t n,
    int64_t pairs, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol_pairrows_f32<true>(
      x, map, qweight, out, x_rows, rows, experts, k, n, pairs, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32(
    const float* x, const int32_t* map, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t k, int64_t n,
    int64_t pairs, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol_pairrows_f32<true, true>(
      x, map, qweight, out, x_rows, rows, experts, k, n, pairs, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32(
    const float* x, const int32_t* map, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t k, int64_t n,
    int64_t pairs, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol_pairrows_f32<true, true, true>(
      x, map, qweight, out, x_rows, rows, experts, k, n, pairs, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_wavecol_pairrows_routebranch_f32(
    const float* x, const int32_t* map, const uint8_t* qweight, float* out,
    int64_t x_rows, int64_t rows, int64_t experts, int64_t k, int64_t n,
    int64_t pairs, hipStream_t stream) {
  return launch_gguf_q4_k_selected_wavecol_pairrows_f32<true, true, true, true>(
      x, map, qweight, out, x_rows, rows, experts, k, n, pairs, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_pack8_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* selected,
    const uint8_t* qweight,
    uint16_t* out,
    int64_t x_rows,
    int64_t rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_selected_pack8_gemv_out<uint16_t, uint16_t>(
      x, selected, qweight, out, x_rows, rows, num_experts, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_f32_f32_out(
    const float* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_gemv_out<float, float>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_f32_fp16_out(
    const float* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_gemv_out<float, half_t>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_fp16_f32_out(
    const half_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_gemv_out<half_t, float>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_fp16_fp16_out(
    const half_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_gemv_out<half_t, half_t>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_dual_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int32_t* qweight_a,
    const float* scales_a,
    const float* mins_a,
    const int32_t* qweight_b,
    const float* scales_b,
    const float* mins_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_dual_gemv_out<uint16_t, false>(
      x,
      qweight_a,
      scales_a,
      mins_a,
      qweight_b,
      scales_b,
      mins_b,
      out_a,
      out_b,
      nullptr,
      rows,
      in_features,
      out_features,
      threads,
      stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_dual_silu_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int32_t* qweight_a,
    const float* scales_a,
    const float* mins_a,
    const int32_t* qweight_b,
    const float* scales_b,
    const float* mins_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_dual_gemv_out<uint16_t, true>(
      x,
      qweight_a,
      scales_a,
      mins_a,
      qweight_b,
      scales_b,
      mins_b,
      nullptr,
      nullptr,
      out,
      rows,
      in_features,
      out_features,
      threads,
      stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_bf16_f32_out(
    const uint16_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_gemv_out<uint16_t, float>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_bf16_fp16_out(
    const uint16_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_gemv_out<uint16_t, half_t>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_bf16_bf16_out(
    const uint16_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_gemv_out<uint16_t, uint16_t>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_preload_bf16_bf16_out(
    const uint16_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_preload_out<uint16_t, uint16_t>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_gemv_bf16_residual_bf16_out(
    const uint16_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    const uint16_t* residual,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || qweight == nullptr || scales == nullptr || mins == nullptr ||
      residual == nullptr || out == nullptr || rows <= 0 || in_features <= 0 ||
      out_features <= 0 || (in_features % QK_K) != 0 ||
      (out_features % 8) != 0 ||
      (threads != 32 && threads != 64 && threads != 128)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_packed = out_features >> 3;
  gguf_q4_k_pack8_prefill_out_kernel<uint16_t, uint16_t, true><<<
      dim3(static_cast<unsigned int>(out_packed), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)), 0, stream>>>(
      x,
      qweight,
      scales,
      mins,
      residual,
      out,
      static_cast<int>(rows),
      static_cast<int>(in_features),
      static_cast<int>(out_features),
      static_cast<int>(out_packed));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_pack8_rowtile_bf16_bf16_out(
    const uint16_t* x,
    const int32_t* qweight,
    const float* scales,
    const float* mins,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_rowtile_out<uint16_t, uint16_t>(
      x, qweight, scales, mins, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q4_k_pack8_dual_rowtile_silu_bf16_bf16_out(
    const uint16_t* x,
    const int32_t* qweight_a,
    const float* scales_a,
    const float* mins_a,
    const int32_t* qweight_b,
    const float* scales_b,
    const float* mins_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  return launch_gguf_q4_k_pack8_dual_rowtile_silu_out<uint16_t>(
      x, qweight_a, scales_a, mins_a, qweight_b, scales_b, mins_b, out,
      rows, in_features, out_features, threads, stream);
}

#define HIPENGINE_Q4_PACK8_EXACT_PREFILL_EXPORT(NAME, COL_PACKS, ROW_TILE)    \
  extern "C" int hipengine_gguf_q4_k_pack8_exact_prefill_##NAME##_bf16_bf16_out( \
      const uint16_t* x,                                                      \
      const int32_t* qweight,                                                 \
      const float* scales,                                                    \
      const float* mins,                                                      \
      uint16_t* out,                                                          \
      int64_t rows,                                                           \
      int64_t in_features,                                                    \
      int64_t out_features,                                                   \
      int64_t threads,                                                        \
      hipStream_t stream) {                                                   \
    return launch_gguf_q4_k_pack8_exact_prefill_tiled_out<                   \
        uint16_t, uint16_t, COL_PACKS, ROW_TILE>(                             \
        x, qweight, scales, mins, out, rows, in_features, out_features,       \
        threads, stream);                                                     \
  }

HIPENGINE_Q4_PACK8_EXACT_PREFILL_EXPORT(tile8x8, 1, 8)

#undef HIPENGINE_Q4_PACK8_EXACT_PREFILL_EXPORT
