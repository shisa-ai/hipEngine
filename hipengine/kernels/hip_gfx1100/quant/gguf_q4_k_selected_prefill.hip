// Grouped/selected MoE WMMA prefill for raw GGUF Q4_K gate+up experts.
//
// P8.4 implementation note: this file mirrors
// gemm_awq_selected_dual_pack8_wmma_compact_kernel from
// hipengine/kernels/hip_gfx1100/wmma/paro_awq_wmma.hip. It consumes the
// exact compact-MoE ABI produced by qwen35_moe_group_count/prefix,
// qwen35_moe_group_scatter_gather, and qwen35_moe_wmma_tile_map:
//
//   x                    [compact_rows, in_features]
//   expert_start_compact [num_experts + 1]
//   expert_start_wmma    [num_experts + 1]
//   tile_expert          [wmma_total_rows / 16]
//
// The only algorithmic change from the AWQ/PARO template is the inner K-loop
// weight dequant: AWQ's qweight/qzeros/scales triple is replaced by raw GGUF
// block_q4_K bytes in rank-3 expert tensors [E, out_features, row_bytes].
// There is no new scheduler ABI and no resident weight sidecar/repack.

#include <hip/hip_runtime.h>
#include <cfloat>
#include <stdint.h>
#include <type_traits>
#include "gguf_k_token_activation.h"

#ifndef HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS
#define HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS 2
#endif

namespace {

using half_t = _Float16;
typedef half_t __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

constexpr int QK_K = 256;
constexpr int Q4_K_BLOCK_BYTES = 144;
constexpr int Q4_K_SCALE_BYTES = 12;
constexpr int Q4_K_QS_OFFSET = 2 + 2 + Q4_K_SCALE_BYTES;
constexpr int Q4_K_SUBBLOCK = 32;
constexpr int Q4_K_SUBBLOCKS = QK_K / Q4_K_SUBBLOCK;          // == 8
// Q5_K shares Q4_K's superblock prefix -- d, dmin, and the same 12-byte 6-bit
// scale packing -- and the same 4-bit nibble order in ``qs``. It adds a 32-byte
// ``qh`` slab, one high bit per weight, between the scales and ``qs``, so both
// quants decode through one path selected by the kernel's Q5K parameter.
constexpr int Q5_K_BLOCK_BYTES = 176;
constexpr int Q5_K_QH_OFFSET = 2 + 2 + Q4_K_SCALE_BYTES;
constexpr int Q5_K_QS_OFFSET = Q5_K_QH_OFFSET + 32;
constexpr int K_TILE = 16;                                    // WMMA K
constexpr int K_TILES_PER_SUBBLOCK = Q4_K_SUBBLOCK / K_TILE;  // == 2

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

__device__ inline uint8_t gguf_q4_k_quant(
    const uint8_t* qs,
    int subblock,
    int lane32) {
  const int pair = subblock >> 1;
  const uint8_t packed = qs[pair * 32 + lane32];
  return (subblock & 1) ? (packed >> 4) : (packed & 0x0Fu);
}

// Q5_K's fifth bit for weight ``lane`` of subblock ``s`` is bit ``s`` of
// ``qh[lane]``; ``qh`` is not advanced between subblocks.
__device__ inline uint8_t gguf_q5_k_high_bit(
    const uint8_t* __restrict__ qh,
    int subblock,
    int lane) {
  return static_cast<uint8_t>(((qh[lane] >> subblock) & 1u) << 4);
}

template <bool Q5K = false>
__device__ inline float gguf_q4_k_weight(
    const uint8_t* __restrict__ row,
    int64_t column) {
  const int64_t block_index = column / QK_K;
  const int within = static_cast<int>(column % QK_K);
  const int subblock = within >> 5;
  const int lane = within & 31;
  const uint8_t* block =
      row + block_index * (Q5K ? Q5_K_BLOCK_BYTES : Q4_K_BLOCK_BYTES);
  const float d = fp16_bytes_to_float(block);
  const float dmin = fp16_bytes_to_float(block + 2);
  const uint8_t* scales = block + 4;
  const uint8_t* qs = block + (Q5K ? Q5_K_QS_OFFSET : Q4_K_QS_OFFSET);
  uint8_t q = gguf_q4_k_quant(qs, subblock, lane);
  if constexpr (Q5K) {
    q = static_cast<uint8_t>(
        q | gguf_q5_k_high_bit(block + Q5_K_QH_OFFSET, subblock, lane));
  }
  return d * static_cast<float>(gguf_q4_k_scale(scales, subblock))
      * static_cast<float>(q)
      - dmin * static_cast<float>(gguf_q4_k_min(scales, subblock));
}

struct q4_k_weight_pair {
  float first;
  float second;
};

template <bool Q5K = false>
__device__ inline q4_k_weight_pair gguf_q4_k_weight_pair128(
    const uint8_t* __restrict__ row,
    int64_t block_index,
    int lane128,
    const float* __restrict__ d_scales,
    const float* __restrict__ dmin_mins) {
  const int subblock = lane128 >> 5;
  const int lane = lane128 & 31;
  const uint8_t* block =
      row + block_index * (Q5K ? Q5_K_BLOCK_BYTES : Q4_K_BLOCK_BYTES);
  const uint8_t* qs = block + (Q5K ? Q5_K_QS_OFFSET : Q4_K_QS_OFFSET);
  const int paired_subblock = subblock + 4;
  uint8_t q0 = gguf_q4_k_quant(qs, subblock, lane);
  uint8_t q1 = gguf_q4_k_quant(qs, paired_subblock, lane);
  if constexpr (Q5K) {
    const uint8_t* qh = block + Q5_K_QH_OFFSET;
    q0 = static_cast<uint8_t>(q0 | gguf_q5_k_high_bit(qh, subblock, lane));
    q1 = static_cast<uint8_t>(q1 | gguf_q5_k_high_bit(qh, paired_subblock, lane));
  }
  const int meta_base = static_cast<int>(block_index) * Q4_K_SUBBLOCKS;
  return {
      d_scales[meta_base + subblock] * static_cast<float>(q0)
          - dmin_mins[meta_base + subblock],
      d_scales[meta_base + paired_subblock] * static_cast<float>(q1)
          - dmin_mins[meta_base + paired_subblock],
  };
}

__device__ inline float reduce_block_sum_strict(float value, float* wave_sums) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset);
  }
  if (lane == 0) wave_sums[wave] = value;
  __syncthreads();
  float total = 0.0f;
  if (threadIdx.x == 0) {
    const int waves = (blockDim.x + 31) >> 5;
    for (int current = 0; current < waves; ++current) total += wave_sums[current];
  }
  __syncthreads();
  return total;
}

// Exact grouped counterpart of the selected dual scalar prefill kernel. The
// column assignment and wave/block reduction tree are unchanged; only Q4_K
// weight dequantization is shared across up to eight rows of one expert.
// ``AMORTIZE_INPUT`` swaps the loop nest so a CTA covers ``OUT_BATCH`` output
// columns of one expert with the row batch outermost. Without it each CTA owns a
// single output column and re-reads the expert's whole input slice, which makes
// input traffic ``out_features * rows * in_features * 2`` bytes -- 65 GB for one
// Gemma fused gate_up call, 23x the weight traffic -- and leaves the kernel at
// roughly one 2-byte load per FMA. With it the input values for the row batch
// are loaded once per k-block and reused across the output columns. The change
// is layout only: a thread still owns columns ``t, t+128, ...`` in ascending
// order and the reduction tree is still the same 128-thread one per output, so
// every output's summation order is unchanged.
template <int ROW_BATCH, int OUT_BATCH, bool PAIR_BLOCK_WEIGHTS = false,
          bool BUNDLED_PUBLICATION = false, bool AMORTIZE_INPUT = false,
          bool Q5K = false>
__global__ __launch_bounds__(128, 2)
void gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel(
    const uint16_t* __restrict__ input,
    const int64_t* __restrict__ expert_start,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ output_a,
    uint16_t* __restrict__ output_b,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t output_row_stride,
    int64_t expert_stride_rows) {
  __shared__ float wave_sums[BUNDLED_PUBLICATION ? 2 * ROW_BATCH * 4 : 8];
  constexpr int MAX_Q4_BLOCKS = 16;
  constexpr int META_STRIDE = MAX_Q4_BLOCKS * Q4_K_SUBBLOCKS;
  // The amortized nest keeps one metadata slab per output column the CTA owns.
  constexpr int META_SLOTS = AMORTIZE_INPUT ? OUT_BATCH : 1;
  __shared__ float d_scales_a[META_SLOTS * META_STRIDE];
  __shared__ float dmin_mins_a[META_SLOTS * META_STRIDE];
  __shared__ float d_scales_b[META_SLOTS * META_STRIDE];
  __shared__ float dmin_mins_b[META_SLOTS * META_STRIDE];
  const int64_t q4_blocks = in_features / QK_K;
  if (q4_blocks > MAX_Q4_BLOCKS) return;
  const int64_t out_base = blockIdx.x * OUT_BATCH;
  if (out_base >= out_features) return;
  const int64_t row_bytes =
      (in_features / QK_K) * (Q5K ? Q5_K_BLOCK_BYTES : Q4_K_BLOCK_BYTES);
  // A fused ``gate_up`` tensor stores both halves in one allocation, so the
  // expert stride is the sum of the two widths while each half still indexes
  // from its own origin, and both halves write into one row of the fused
  // output. Zero keeps the two-tensor convention: each side's own width.
  const int64_t expert_bytes =
      (expert_stride_rows > 0 ? expert_stride_rows : out_features) * row_bytes;
  const int64_t out_stride =
      output_row_stride > 0 ? output_row_stride : out_features;
  // Launching gridDim.y == num_experts preserves the original one-expert CTA.
  // A smaller fixed worker grid iterates experts without changing any output's
  // column assignment or strict 128-thread reduction tree.
  for (int64_t expert = blockIdx.y; expert < num_experts; expert += gridDim.y) {
    const int64_t start = expert_start[expert];
    const int64_t end = expert_start[expert + 1];
    if (start < 0 || end < start || end > compact_rows || start == end) continue;
    if constexpr (AMORTIZE_INPUT) {
      static_assert(PAIR_BLOCK_WEIGHTS,
                    "the amortized nest is defined for the paired weight walk");
      const int64_t out_count = out_features - out_base < OUT_BATCH
          ? out_features - out_base : OUT_BATCH;
      const uint8_t* weight_a[OUT_BATCH];
      const uint8_t* weight_b[OUT_BATCH];
#pragma unroll
      for (int out_offset = 0; out_offset < OUT_BATCH; ++out_offset) {
        const int64_t out = out_base + out_offset;
        weight_a[out_offset] = qweight_a + expert * expert_bytes + out * row_bytes;
        weight_b[out_offset] = qweight_b + expert * expert_bytes + out * row_bytes;
      }
      if (PAIR_BLOCK_WEIGHTS) {
        const int64_t metadata_count = q4_blocks * Q4_K_SUBBLOCKS;
        for (int64_t metadata = threadIdx.x;
             metadata < out_count * metadata_count; metadata += blockDim.x) {
          const int out_offset = static_cast<int>(metadata / metadata_count);
          const int64_t local = metadata % metadata_count;
          const int64_t block_index = local / Q4_K_SUBBLOCKS;
          const int subblock = static_cast<int>(local % Q4_K_SUBBLOCKS);
          const uint8_t* block_a =
              weight_a[out_offset] +
              block_index * (Q5K ? Q5_K_BLOCK_BYTES : Q4_K_BLOCK_BYTES);
          const uint8_t* block_b =
              weight_b[out_offset] +
              block_index * (Q5K ? Q5_K_BLOCK_BYTES : Q4_K_BLOCK_BYTES);
          const float d_a = fp16_bytes_to_float(block_a);
          const float dmin_a = fp16_bytes_to_float(block_a + 2);
          const float d_b = fp16_bytes_to_float(block_b);
          const float dmin_b = fp16_bytes_to_float(block_b + 2);
          const int slot = out_offset * META_STRIDE + static_cast<int>(local);
          d_scales_a[slot] = d_a * static_cast<float>(
              gguf_q4_k_scale(block_a + 4, subblock));
          dmin_mins_a[slot] = dmin_a * static_cast<float>(
              gguf_q4_k_min(block_a + 4, subblock));
          d_scales_b[slot] = d_b * static_cast<float>(
              gguf_q4_k_scale(block_b + 4, subblock));
          dmin_mins_b[slot] = dmin_b * static_cast<float>(
              gguf_q4_k_min(block_b + 4, subblock));
        }
        __syncthreads();
      }
      for (int64_t base = start; base < end; base += ROW_BATCH) {
        float acc_a[OUT_BATCH][ROW_BATCH] = {};
        float acc_b[OUT_BATCH][ROW_BATCH] = {};
        for (int64_t block_index = 0; block_index < q4_blocks; ++block_index) {
          const int64_t column0 = block_index * QK_K + threadIdx.x;
          const int64_t column1 = column0 + 128;
          float value0[ROW_BATCH];
          float value1[ROW_BATCH];
#pragma unroll
          for (int row = 0; row < ROW_BATCH; ++row) {
            const int64_t compact_row = base + row;
            // A row past the expert's end would read a neighbouring expert's
            // slice, so the load is guarded. The zero it substitutes can only
            // reach an accumulator whose store is guarded by the same test.
            const bool live = compact_row < end;
            value0[row] = live
                ? bf16_bits_to_float(input[compact_row * in_features + column0])
                : 0.0f;
            value1[row] = live
                ? bf16_bits_to_float(input[compact_row * in_features + column1])
                : 0.0f;
          }
#pragma unroll
          for (int out_offset = 0; out_offset < OUT_BATCH; ++out_offset) {
            if (out_offset < out_count) {
              const q4_k_weight_pair wa = gguf_q4_k_weight_pair128<Q5K>(
                  weight_a[out_offset], block_index, threadIdx.x,
                  d_scales_a + out_offset * META_STRIDE,
                  dmin_mins_a + out_offset * META_STRIDE);
              const q4_k_weight_pair wb = gguf_q4_k_weight_pair128<Q5K>(
                  weight_b[out_offset], block_index, threadIdx.x,
                  d_scales_b + out_offset * META_STRIDE,
                  dmin_mins_b + out_offset * META_STRIDE);
#pragma unroll
              for (int row = 0; row < ROW_BATCH; ++row) {
                acc_a[out_offset][row] += value0[row] * wa.first;
                acc_b[out_offset][row] += value0[row] * wb.first;
                acc_a[out_offset][row] += value1[row] * wa.second;
                acc_b[out_offset][row] += value1[row] * wb.second;
              }
            }
          }
        }
#pragma unroll
        for (int out_offset = 0; out_offset < OUT_BATCH; ++out_offset) {
          if (out_offset >= out_count) break;
          const int64_t out = out_base + out_offset;
          if constexpr (BUNDLED_PUBLICATION) {
#pragma unroll
            for (int row = 0; row < ROW_BATCH; ++row) {
#pragma unroll
              for (int offset = 16; offset > 0; offset >>= 1) {
                acc_a[out_offset][row] += __shfl_down(acc_a[out_offset][row], offset);
                acc_b[out_offset][row] += __shfl_down(acc_b[out_offset][row], offset);
              }
              if ((threadIdx.x & 31) == 0) {
                const int wave = threadIdx.x >> 5;
                wave_sums[row * 4 + wave] = acc_a[out_offset][row];
                wave_sums[(ROW_BATCH + row) * 4 + wave] = acc_b[out_offset][row];
              }
            }
            __syncthreads();
            if (threadIdx.x < 2 * ROW_BATCH) {
              const int row = threadIdx.x % ROW_BATCH;
              float total = 0.0f;
#pragma unroll
              for (int wave = 0; wave < 4; ++wave) {
                total += wave_sums[threadIdx.x * 4 + wave];
              }
              if (base + row < end) {
                uint16_t* target = threadIdx.x < ROW_BATCH ? output_a : output_b;
                target[(base + row) * out_stride + out] = float_to_bf16_bits(total);
              }
            }
            __syncthreads();
          } else {
#pragma unroll
            for (int row = 0; row < ROW_BATCH; ++row) {
              const float total =
                  reduce_block_sum_strict(acc_a[out_offset][row], wave_sums);
              if (threadIdx.x == 0 && base + row < end) {
                output_a[(base + row) * out_stride + out] = float_to_bf16_bits(total);
              }
              __syncthreads();
            }
#pragma unroll
            for (int row = 0; row < ROW_BATCH; ++row) {
              const float total =
                  reduce_block_sum_strict(acc_b[out_offset][row], wave_sums);
              if (threadIdx.x == 0 && base + row < end) {
                output_b[(base + row) * out_stride + out] = float_to_bf16_bits(total);
              }
              __syncthreads();
            }
          }
        }
      }
    } else {
#pragma unroll
    for (int out_offset = 0; out_offset < OUT_BATCH; ++out_offset) {
      const int64_t out = out_base + out_offset;
      if (out >= out_features) break;
      const uint8_t* weight_a = qweight_a + expert * expert_bytes + out * row_bytes;
      const uint8_t* weight_b = qweight_b + expert * expert_bytes + out * row_bytes;
      if (PAIR_BLOCK_WEIGHTS) {
        const int64_t metadata_count = q4_blocks * Q4_K_SUBBLOCKS;
        for (int64_t metadata = threadIdx.x; metadata < metadata_count;
             metadata += blockDim.x) {
          const int64_t block_index = metadata / Q4_K_SUBBLOCKS;
          const int subblock = static_cast<int>(metadata % Q4_K_SUBBLOCKS);
          const uint8_t* block_a = weight_a + block_index * Q4_K_BLOCK_BYTES;
          const uint8_t* block_b = weight_b + block_index * Q4_K_BLOCK_BYTES;
          const float d_a = fp16_bytes_to_float(block_a);
          const float dmin_a = fp16_bytes_to_float(block_a + 2);
          const float d_b = fp16_bytes_to_float(block_b);
          const float dmin_b = fp16_bytes_to_float(block_b + 2);
          d_scales_a[metadata] = d_a * static_cast<float>(
              gguf_q4_k_scale(block_a + 4, subblock));
          dmin_mins_a[metadata] = dmin_a * static_cast<float>(
              gguf_q4_k_min(block_a + 4, subblock));
          d_scales_b[metadata] = d_b * static_cast<float>(
              gguf_q4_k_scale(block_b + 4, subblock));
          dmin_mins_b[metadata] = dmin_b * static_cast<float>(
              gguf_q4_k_min(block_b + 4, subblock));
        }
        __syncthreads();
      }
      for (int64_t base = start; base < end; base += ROW_BATCH) {
        float acc_a[ROW_BATCH] = {};
        float acc_b[ROW_BATCH] = {};
        if (PAIR_BLOCK_WEIGHTS) {
          for (int64_t block_index = 0; block_index < in_features / QK_K;
               ++block_index) {
            const int64_t column0 = block_index * QK_K + threadIdx.x;
            const int64_t column1 = column0 + 128;
            const q4_k_weight_pair wa = gguf_q4_k_weight_pair128<Q5K>(
                weight_a, block_index, threadIdx.x, d_scales_a, dmin_mins_a);
            const q4_k_weight_pair wb = gguf_q4_k_weight_pair128<Q5K>(
                weight_b, block_index, threadIdx.x, d_scales_b, dmin_mins_b);
#pragma unroll
            for (int row = 0; row < ROW_BATCH; ++row) {
              const int64_t compact_row = base + row;
              if (compact_row < end) {
                const float value0 = bf16_bits_to_float(
                    input[compact_row * in_features + column0]);
                acc_a[row] += value0 * wa.first;
                acc_b[row] += value0 * wb.first;
                const float value1 = bf16_bits_to_float(
                    input[compact_row * in_features + column1]);
                acc_a[row] += value1 * wa.second;
                acc_b[row] += value1 * wb.second;
              }
            }
          }
        } else {
          for (int64_t column = threadIdx.x; column < in_features;
               column += blockDim.x) {
            const float wa = gguf_q4_k_weight<Q5K>(weight_a, column);
            const float wb = gguf_q4_k_weight<Q5K>(weight_b, column);
#pragma unroll
            for (int row = 0; row < ROW_BATCH; ++row) {
              const int64_t compact_row = base + row;
              if (compact_row < end) {
                const float value = bf16_bits_to_float(
                    input[compact_row * in_features + column]);
                acc_a[row] += value * wa;
                acc_b[row] += value * wb;
              }
            }
          }
        }
        if constexpr (BUNDLED_PUBLICATION) {
#pragma unroll
          for (int row = 0; row < ROW_BATCH; ++row) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
              acc_a[row] += __shfl_down(acc_a[row], offset);
              acc_b[row] += __shfl_down(acc_b[row], offset);
            }
            if ((threadIdx.x & 31) == 0) {
              const int wave = threadIdx.x >> 5;
              wave_sums[row * 4 + wave] = acc_a[row];
              wave_sums[(ROW_BATCH + row) * 4 + wave] = acc_b[row];
            }
          }
          __syncthreads();
          if (threadIdx.x < 2 * ROW_BATCH) {
            const int row = threadIdx.x % ROW_BATCH;
            float total = 0.0f;
#pragma unroll
            for (int wave = 0; wave < 4; ++wave) {
              total += wave_sums[threadIdx.x * 4 + wave];
            }
            if (base + row < end) {
              uint16_t* target = threadIdx.x < ROW_BATCH ? output_a : output_b;
              target[(base + row) * out_stride + out] = float_to_bf16_bits(total);
            }
          }
          __syncthreads();
        } else {
#pragma unroll
        for (int row = 0; row < ROW_BATCH; ++row) {
          const float total = reduce_block_sum_strict(acc_a[row], wave_sums);
          if (threadIdx.x == 0 && base + row < end) {
            output_a[(base + row) * out_stride + out] = float_to_bf16_bits(total);
          }
          __syncthreads();
        }
#pragma unroll
        for (int row = 0; row < ROW_BATCH; ++row) {
          const float total = reduce_block_sum_strict(acc_b[row], wave_sums);
          if (threadIdx.x == 0 && base + row < end) {
            output_b[(base + row) * out_stride + out] = float_to_bf16_bits(total);
          }
          __syncthreads();
        }
        }
      }
    }
    }
  }
}

__global__ __launch_bounds__(128, 2)
void gguf_q4_k_selected_dual_grouped_pair2_bf16_kernel(
    const uint16_t* __restrict__ input,
    const int64_t* __restrict__ expert_start,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ output_a,
    uint16_t* __restrict__ output_b,
    int64_t compact_rows, int64_t num_experts,
    int64_t in_features, int64_t out_features) {
  __shared__ float scales[4][128];
  __shared__ float mins[4][128];
  __shared__ float sums[4][8][4];
  const int blocks = in_features / QK_K;
  const int metadata_count = blocks * Q4_K_SUBBLOCKS;
  const int64_t row_bytes = blocks * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = out_features * row_bytes;
  const int64_t out_base = blockIdx.x * 4;
  for (int64_t expert = blockIdx.y; expert < num_experts; expert += gridDim.y) {
    const int64_t start = expert_start[expert];
    const int64_t end = expert_start[expert + 1];
    if (start < 0 || end <= start || end > compact_rows) continue;
    for (int pair_offset = 0; pair_offset < 4; pair_offset += 2) {
      const int64_t out = out_base + pair_offset;
      if (out >= out_features) break;
      const uint8_t* weights[4];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        // The odd output tail loads valid metadata but never publishes it.
        const int64_t column = out + p < out_features ? out + p : out;
        weights[2 * p] = qweight_a + expert * expert_bytes + column * row_bytes;
        weights[2 * p + 1] = qweight_b + expert * expert_bytes + column * row_bytes;
      }
      for (int index = threadIdx.x; index < 4 * metadata_count; index += 128) {
        const int bank = index / metadata_count;
        const int metadata = index % metadata_count;
        const int subblock = metadata % Q4_K_SUBBLOCKS;
        const uint8_t* block = weights[bank] +
            (metadata / Q4_K_SUBBLOCKS) * Q4_K_BLOCK_BYTES;
        scales[bank][metadata] = fp16_bytes_to_float(block) *
            static_cast<float>(gguf_q4_k_scale(block + 4, subblock));
        mins[bank][metadata] = fp16_bytes_to_float(block + 2) *
            static_cast<float>(gguf_q4_k_min(block + 4, subblock));
      }
      __syncthreads();
      for (int64_t base = start; base < end; base += 8) {
        float acc[4][8] = {};
        for (int block = 0; block < blocks; ++block) {
          q4_k_weight_pair w[4];
#pragma unroll
          for (int bank = 0; bank < 4; ++bank)
            w[bank] = gguf_q4_k_weight_pair128(
                weights[bank], block, threadIdx.x, scales[bank], mins[bank]);
#pragma unroll
          for (int row = 0; row < 8; ++row) {
            if (base + row < end) {
              const int64_t offset = (base + row) * in_features +
                  block * QK_K + threadIdx.x;
              const float x0 = bf16_bits_to_float(input[offset]);
              const float x1 = bf16_bits_to_float(input[offset + 128]);
#pragma unroll
              for (int bank = 0; bank < 4; ++bank) {
                acc[bank][row] += x0 * w[bank].first;
                acc[bank][row] += x1 * w[bank].second;
              }
            }
          }
        }
#pragma unroll
        for (int bank = 0; bank < 4; ++bank) {
#pragma unroll
          for (int row = 0; row < 8; ++row) {
#pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1)
              acc[bank][row] += __shfl_down(acc[bank][row], delta);
            if ((threadIdx.x & 31) == 0)
              sums[bank][row][threadIdx.x >> 5] = acc[bank][row];
          }
        }
        __syncthreads();
        if (threadIdx.x < 32) {
          const int bank = threadIdx.x / 8;
          const int row = threadIdx.x % 8;
          float total = 0.0f;
#pragma unroll
          for (int wave = 0; wave < 4; ++wave)
            total += sums[bank][row][wave];
          if (base + row < end && out + bank / 2 < out_features) {
            uint16_t* output = bank % 2 ? output_b : output_a;
            output[(base + row) * out_features + out + bank / 2] =
                float_to_bf16_bits(total);
          }
        }
        __syncthreads();
      }
    }
  }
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

// One wave32 block computes a 16x16 tile of the compact selected-MoE output.
// The output is row-major [compact_rows, out_features_a + out_features_b],
// matching the PARO compact dual WMMA kernel. Gate columns occupy the first
// out_features_a columns; up columns occupy the second out_features_b columns.
template <typename scalar_t>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q4_k_selected_dual_wmma_prefill_compact_legacy_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts) {
  const int col_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t col_start = static_cast<int64_t>(col_tile) * 16;
  const int64_t out_features_total = out_features_a + out_features_b;
  if (col_start >= out_features_total) return;

  const int64_t expert_id = tile_expert[row_tile];
  if (expert_id < 0 || expert_id >= num_experts) return;

  const int64_t compact_base = expert_start_compact[expert_id];
  const int64_t expert_count = expert_start_compact[expert_id + 1] - compact_base;
  const int64_t wmma_base = expert_start_wmma[expert_id];
  const int64_t row_start_in_wmma = static_cast<int64_t>(row_tile) * 16;
  const int64_t tile_row_in_expert = row_start_in_wmma - wmma_base;

  const bool use_b = col_start >= out_features_a;
  const int64_t local_col_start = use_b ? (col_start - out_features_a) : col_start;
  const int64_t local_out_features = use_b ? out_features_b : out_features_a;
  const uint8_t* __restrict__ qweight = use_b ? qweight_b : qweight_a;

  const int t_col = tid & 15;
  const int t_row_in_tile = tid & 15;
  const int64_t out_col = local_col_start + t_col;
  const int64_t local_row = tile_row_in_expert + t_row_in_tile;
  const bool valid_row = local_row < expert_count;
  const int64_t compact_row = valid_row ? (compact_base + local_row) : 0;
  const bool valid_col = out_col < local_out_features;

  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = local_out_features * row_bytes;
  const uint8_t* __restrict__ expert_base = qweight + expert_id * expert_bytes;
  const uint8_t* __restrict__ weight_row =
      valid_col ? (expert_base + out_col * row_bytes) : expert_base;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* __restrict__ block_ptr = weight_row + blk * Q4_K_BLOCK_BYTES;
    const float d_f = valid_col ? fp16_bytes_to_float(block_ptr) : 0.0f;
    const float dmin_f = valid_col ? fp16_bytes_to_float(block_ptr + 2) : 0.0f;
    const uint8_t* __restrict__ scales = block_ptr + 4;
    const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
    const int64_t g_k_base = blk * QK_K;

#pragma unroll
    for (int sb = 0; sb < Q4_K_SUBBLOCKS; ++sb) {
      const float scale_f = valid_col ? d_f * static_cast<float>(gguf_q4_k_scale(scales, sb)) : 0.0f;
      const float min_f = valid_col ? dmin_f * static_cast<float>(gguf_q4_k_min(scales, sb)) : 0.0f;
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_K_SUBBLOCK + kt * K_TILE;
        const int64_t k_base = g_k_base + k_off;
        const half16_t a_reg = load_compact_row_half16<scalar_t>(
            x, compact_row, in_features, k_base, valid_row);
        half16_t b_reg;
        if (valid_col) {
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int lane32 = kt * K_TILE + kk;
            const uint8_t q = gguf_q4_k_quant(qs, sb, lane32);
            b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
      }
    }
  }

  const int half_id = tid >> 4;
  const int64_t global_out_col = col_start + t_col;
  if (global_out_col < out_features_total) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t local_out_row = tile_row_in_expert + half_id + j * 2;
      if (local_out_row < expert_count) {
        const int64_t compact_out_row = compact_base + local_out_row;
        if (compact_out_row < compact_rows) {
          out[compact_out_row * out_features_total + global_out_col] =
              float_to_scalar<scalar_t>(acc[j]);
        }
      }
    }
  }
}


// One wave32 block computes an AWQ_TILE_M x AWQ_TILE_N tile bundle of the
// compact selected-MoE output. Each bundle is made from 16x16 WMMA tiles. The
// output is row-major [compact_rows, out_features_a + out_features_b], matching
// the PARO compact dual WMMA kernel. Gate columns occupy the first
// out_features_a columns; up columns occupy the second out_features_b columns.
//
// P9.C1 turns the P8.4 one-16x16-tile block into a tunable multi-tile block.
// Larger TILE_M amortises compact activation loads across 2-4 output columns;
// TILE_N=32 can combine two neighbouring WMMA row tiles but still handles the
// case where those row tiles belong to different experts by resolving expert
// metadata per TN tile.
//
// ``COMP`` selects the compensated weight path. The plain path rounds each
// dequantised weight straight to fp16, which costs ~2^-11 relative accuracy on
// every weight and leaves a measurable tail divergence against the strict f32
// dequant. COMP splits the weight into ``hi = fp16(w)`` and
// ``lo = fp16(w - hi)`` and issues a second WMMA per k-tile, so the
// represented weight is accurate to ~2^-22 while the activation operand stays
// exact (bf16 is a subset of fp16). The two halves share one activation
// fragment, so the extra cost is one WMMA and three ALU ops per weight; the
// kernels run far below WMMA issue rate, so the second op is close to free.
template <typename scalar_t, int AWQ_TILE_M, int AWQ_TILE_N, bool COMP = false>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q4_k_selected_dual_wmma_prefill_compact_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t expert_stride_rows) {
  constexpr int TM = AWQ_TILE_M / 16;
  constexpr int TN = AWQ_TILE_N / 16;
  const int col_tile = blockIdx.x;
  const int row_tile_group = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane16 = tid & 15;
  const int half_id = tid >> 4;

  const int64_t col_start = static_cast<int64_t>(col_tile) * AWQ_TILE_M;
  const int64_t out_features_total = out_features_a + out_features_b;
  if (col_start >= out_features_total) return;

  const int64_t row_tile_base = static_cast<int64_t>(row_tile_group) * TN;
  const int64_t tile_count = wmma_total_rows / 16;

  int64_t expert_id[TN];
  int64_t compact_base[TN];
  int64_t expert_count[TN];
  int64_t tile_row_in_expert[TN];
  bool valid_expert[TN];
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int64_t row_tile = row_tile_base + tn;
    if (row_tile < tile_count) {
      expert_id[tn] = tile_expert[row_tile];
      valid_expert[tn] = (expert_id[tn] >= 0 && expert_id[tn] < num_experts);
    } else {
      expert_id[tn] = -1;
      valid_expert[tn] = false;
    }
    if (valid_expert[tn]) {
      compact_base[tn] = expert_start_compact[expert_id[tn]];
      expert_count[tn] = expert_start_compact[expert_id[tn] + 1] - compact_base[tn];
      const int64_t wmma_base = expert_start_wmma[expert_id[tn]];
      const int64_t row_start_in_wmma = (row_tile_base + tn) * 16;
      tile_row_in_expert[tn] = row_start_in_wmma - wmma_base;
    } else {
      compact_base[tn] = 0;
      expert_count[tn] = 0;
      tile_row_in_expert[tn] = 0;
    }
  }

  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;

  float8_t acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      acc[tm][tn] = float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int64_t g_k_base = blk * QK_K;
#pragma unroll
    for (int sb = 0; sb < Q4_K_SUBBLOCKS; ++sb) {
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_K_SUBBLOCK + kt * K_TILE;
        const int64_t k_base = g_k_base + k_off;

        half16_t a_reg[TN];
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
          const int64_t local_row = tile_row_in_expert[tn] + lane16;
          const bool valid_row = valid_expert[tn] && local_row < expert_count[tn];
          const int64_t compact_row = valid_row ? (compact_base[tn] + local_row) : 0;
          a_reg[tn] = load_compact_row_half16<scalar_t>(
              x, compact_row, in_features, k_base, valid_row);
        }

#pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
          const int64_t global_col_base = col_start + tm * 16;
          const bool use_b = global_col_base >= out_features_a;
          const int64_t local_col_base = use_b ? (global_col_base - out_features_a) : global_col_base;
          const int64_t local_out_features = use_b ? out_features_b : out_features_a;
          const uint8_t* __restrict__ qweight = use_b ? qweight_b : qweight_a;
          const int64_t local_col = local_col_base + lane16;
          const bool col_in_bounds = (global_col_base + lane16) < out_features_total &&
              local_col < local_out_features;

#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            const bool valid_col = col_in_bounds && valid_expert[tn];
            // ``expert_stride_rows`` is zero for the two-tensor layout, where
            // each side is its own allocation and the expert stride is that
            // side's own width. A fused ``gate_up`` tensor stores both sides in
            // one allocation, so its stride is the sum of the two widths while
            // each side still indexes from its own half.
            const int64_t expert_rows =
                expert_stride_rows > 0 ? expert_stride_rows : local_out_features;
            const int64_t expert_bytes = expert_rows * row_bytes;
            const uint8_t* __restrict__ expert_base =
                valid_col ? (qweight + expert_id[tn] * expert_bytes) : qweight;
            const uint8_t* __restrict__ block_ptr =
                valid_col ? (expert_base + local_col * row_bytes + blk * Q4_K_BLOCK_BYTES) : qweight;
            const float d_f = valid_col ? fp16_bytes_to_float(block_ptr) : 0.0f;
            const float dmin_f = valid_col ? fp16_bytes_to_float(block_ptr + 2) : 0.0f;
            const uint8_t* __restrict__ scales = block_ptr + 4;
            const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
            const float scale_f = valid_col ? d_f * static_cast<float>(gguf_q4_k_scale(scales, sb)) : 0.0f;
            const float min_f = valid_col ? dmin_f * static_cast<float>(gguf_q4_k_min(scales, sb)) : 0.0f;
            half16_t b_reg;
            half16_t b_lo;
            if (valid_col) {
#pragma unroll
              for (int kk = 0; kk < 16; ++kk) {
                const int lane32 = kt * K_TILE + kk;
                const uint8_t q = gguf_q4_k_quant(qs, sb, lane32);
                const float w = scale_f * static_cast<float>(q) - min_f;
                const half_t hi = static_cast<half_t>(w);
                b_reg[kk] = hi;
                if (COMP) {
                  b_lo[kk] = static_cast<half_t>(w - static_cast<float>(hi));
                }
              }
            } else {
#pragma unroll
              for (int kk = 0; kk < 16; ++kk) {
                b_reg[kk] = static_cast<half_t>(0.0f);
                b_lo[kk] = static_cast<half_t>(0.0f);
              }
            }
            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_reg[tn], b_reg, acc[tm][tn]);
            if (COMP) {
              acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  a_reg[tn], b_lo, acc[tm][tn]);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    if (!valid_expert[tn]) continue;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
      const int64_t global_out_col = col_start + tm * 16 + lane16;
      if (global_out_col >= out_features_total) continue;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t local_out_row = tile_row_in_expert[tn] + half_id + j * 2;
        if (local_out_row < expert_count[tn]) {
          const int64_t compact_out_row = compact_base[tn] + local_out_row;
          if (compact_out_row < compact_rows) {
            out[compact_out_row * out_features_total + global_out_col] =
                float_to_scalar<scalar_t>(acc[tm][tn][j]);
          }
        }
      }
    }
  }
}


bool valid_selected_dual_common(
    const void* x,
    const void* expert_start_compact,
    const void* expert_start_wmma,
    const void* tile_expert,
    const void* qweight_a,
    const void* qweight_b,
    const void* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t tile_m,
    int64_t tile_n);


// P9.C5 prototype: Q4_K side metadata (predecoded scale/min) 32x16 kernel.
//
// Sidecar layout is fp16 row-major:
//   [num_experts, out_features, blocks_per_row, Q4_K_SUBBLOCKS, 2]
// where the last dimension is (scale_f, min_f). Raw qweight is still used for
// q nibbles, preserving GGUF Q4_K math while avoiding per-WMMA-tile scale/min
// bitfield decode and d/dmin half conversion.
template <typename scalar_t>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta32_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    const half_t* __restrict__ sidemeta_a,
    const half_t* __restrict__ sidemeta_b,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows) {
  const int col_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane16 = tid & 15;
  const int half_id = tid >> 4;

  const int64_t col_start = static_cast<int64_t>(col_tile) * 32;
  const int64_t out_features_total = out_features_a + out_features_b;
  if (col_start >= out_features_total) return;

  const int64_t expert_id = tile_expert[row_tile];
  if (expert_id < 0 || expert_id >= num_experts) return;

  const int64_t compact_base = expert_start_compact[expert_id];
  const int64_t expert_count = expert_start_compact[expert_id + 1] - compact_base;
  const int64_t wmma_base = expert_start_wmma[expert_id];
  const int64_t row_start_in_wmma = static_cast<int64_t>(row_tile) * 16;
  const int64_t tile_row_in_expert = row_start_in_wmma - wmma_base;

  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;

  float8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int64_t g_k_base = blk * QK_K;
#pragma unroll
    for (int sb = 0; sb < Q4_K_SUBBLOCKS; ++sb) {
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_K_SUBBLOCK + kt * K_TILE;
        const int64_t k_base = g_k_base + k_off;
        const int64_t local_row = tile_row_in_expert + lane16;
        const bool valid_row = local_row < expert_count;
        const int64_t compact_row = valid_row ? (compact_base + local_row) : 0;
        const half16_t a_reg = load_compact_row_half16<scalar_t>(
            x, compact_row, in_features, k_base, valid_row);

#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
          const int64_t global_col_base = col_start + tm * 16;
          const bool use_b = global_col_base >= out_features_a;
          const int64_t local_col_base = use_b ? (global_col_base - out_features_a) : global_col_base;
          const int64_t local_out_features = use_b ? out_features_b : out_features_a;
          const uint8_t* __restrict__ qweight = use_b ? qweight_b : qweight_a;
          const half_t* __restrict__ sidemeta = use_b ? sidemeta_b : sidemeta_a;
          const int64_t local_col = local_col_base + lane16;
          const bool valid_col = (global_col_base + lane16) < out_features_total &&
              local_col < local_out_features;
          const int64_t expert_bytes = local_out_features * row_bytes;
          const uint8_t* __restrict__ expert_base =
              valid_col ? (qweight + expert_id * expert_bytes) : qweight;
          const uint8_t* __restrict__ block_ptr =
              valid_col ? (expert_base + local_col * row_bytes + blk * Q4_K_BLOCK_BYTES) : qweight;
          const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
          const int64_t meta_idx =
              (((expert_id * local_out_features + local_col) * blocks_per_row + blk) *
                   Q4_K_SUBBLOCKS + sb) * 2;
          const float scale_f = valid_col ? static_cast<float>(sidemeta[meta_idx]) : 0.0f;
          const float min_f = valid_col ? static_cast<float>(sidemeta[meta_idx + 1]) : 0.0f;
          half16_t b_reg;
          if (valid_col) {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
              const int lane32 = kt * K_TILE + kk;
              const uint8_t q = gguf_q4_k_quant(qs, sb, lane32);
              b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
            }
          } else {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
          }
          if (tm == 0) {
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc0);
          } else {
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc1);
          }
        }
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < 2; ++tm) {
    const int64_t global_out_col = col_start + tm * 16 + lane16;
    if (global_out_col >= out_features_total) continue;
    const float8_t acc = (tm == 0) ? acc0 : acc1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t local_out_row = tile_row_in_expert + half_id + j * 2;
      if (local_out_row < expert_count) {
        const int64_t compact_out_row = compact_base + local_out_row;
        if (compact_out_row < compact_rows) {
          out[compact_out_row * out_features_total + global_out_col] =
              float_to_scalar<scalar_t>(acc[j]);
        }
      }
    }
  }
}

template <typename scalar_t>
int launch_selected_dual_sidemeta32(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    const half_t* sidemeta_a,
    const half_t* sidemeta_b,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  if (!valid_selected_dual_common(
          x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a, qweight_b, out,
          compact_rows, in_features, out_features_a, out_features_b, num_experts,
          wmma_total_rows, 32, 16) || sidemeta_a == nullptr || sidemeta_b == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_features_total = out_features_a + out_features_b;
  const int64_t row_tiles = wmma_total_rows / 16;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>((out_features_total + 31) / 32),
      static_cast<unsigned int>(row_tiles));
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta32_kernel<scalar_t>),
      grid,
      block,
      0,
      stream,
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      sidemeta_a,
      sidemeta_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows);
  return static_cast<int>(hipGetLastError());
}

// P9.C4 prototype: hot/full-tile hybrid for Q4_K selected dual.
//
// The full-tile kernel processes only row tiles from hot experts whose 16 rows
// are all real rows (not WMMA padding). It keeps the retained Q4 32x16 column
// grouping but removes per-row validity checks in the hot path. A companion
// tail/cold kernel computes every row tile not handled by the hot kernel using
// the legacy 16x16 implementation style. Together they preserve the compact
// selected-MoE ABI and produce the same output as the normal selected dual
// kernel without duplicate stores.
template <typename scalar_t>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile32_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t hot_threshold) {
  const int col_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane16 = tid & 15;
  const int half_id = tid >> 4;

  const int64_t col_start = static_cast<int64_t>(col_tile) * 32;
  const int64_t out_features_total = out_features_a + out_features_b;
  if (col_start >= out_features_total) return;

  const int64_t expert_id = tile_expert[row_tile];
  if (expert_id < 0 || expert_id >= num_experts) return;
  const int64_t compact_base = expert_start_compact[expert_id];
  const int64_t expert_count = expert_start_compact[expert_id + 1] - compact_base;
  if (expert_count < hot_threshold) return;
  const int64_t wmma_base = expert_start_wmma[expert_id];
  const int64_t row_start_in_wmma = static_cast<int64_t>(row_tile) * 16;
  const int64_t tile_row_in_expert = row_start_in_wmma - wmma_base;
  if (tile_row_in_expert < 0 || tile_row_in_expert + 15 >= expert_count) return;

  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;

  float8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const int64_t g_k_base = blk * QK_K;
#pragma unroll
    for (int sb = 0; sb < Q4_K_SUBBLOCKS; ++sb) {
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_K_SUBBLOCK + kt * K_TILE;
        const int64_t k_base = g_k_base + k_off;
        const int64_t compact_row = compact_base + tile_row_in_expert + lane16;
        const half16_t a_reg = load_compact_row_half16<scalar_t>(
            x, compact_row, in_features, k_base, true);

#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
          const int64_t global_col_base = col_start + tm * 16;
          const bool use_b = global_col_base >= out_features_a;
          const int64_t local_col_base = use_b ? (global_col_base - out_features_a) : global_col_base;
          const int64_t local_out_features = use_b ? out_features_b : out_features_a;
          const uint8_t* __restrict__ qweight = use_b ? qweight_b : qweight_a;
          const int64_t local_col = local_col_base + lane16;
          const bool valid_col = (global_col_base + lane16) < out_features_total &&
              local_col < local_out_features;
          const int64_t expert_bytes = local_out_features * row_bytes;
          const uint8_t* __restrict__ expert_base =
              valid_col ? (qweight + expert_id * expert_bytes) : qweight;
          const uint8_t* __restrict__ block_ptr =
              valid_col ? (expert_base + local_col * row_bytes + blk * Q4_K_BLOCK_BYTES) : qweight;
          const float d_f = valid_col ? fp16_bytes_to_float(block_ptr) : 0.0f;
          const float dmin_f = valid_col ? fp16_bytes_to_float(block_ptr + 2) : 0.0f;
          const uint8_t* __restrict__ scales = block_ptr + 4;
          const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
          const float scale_f = valid_col ? d_f * static_cast<float>(gguf_q4_k_scale(scales, sb)) : 0.0f;
          const float min_f = valid_col ? dmin_f * static_cast<float>(gguf_q4_k_min(scales, sb)) : 0.0f;
          half16_t b_reg;
          if (valid_col) {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
              const int lane32 = kt * K_TILE + kk;
              const uint8_t q = gguf_q4_k_quant(qs, sb, lane32);
              b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
            }
          } else {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
          }
          if (tm == 0) {
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc0);
          } else {
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc1);
          }
        }
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < 2; ++tm) {
    const int64_t global_out_col = col_start + tm * 16 + lane16;
    if (global_out_col >= out_features_total) continue;
    const float8_t acc = (tm == 0) ? acc0 : acc1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t local_out_row = tile_row_in_expert + half_id + j * 2;
      const int64_t compact_out_row = compact_base + local_out_row;
      out[compact_out_row * out_features_total + global_out_col] =
          float_to_scalar<scalar_t>(acc[j]);
    }
  }
}

template <typename scalar_t>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q4_k_selected_dual_wmma_prefill_compact_tailcold16_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t hot_threshold) {
  const int col_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t col_start = static_cast<int64_t>(col_tile) * 16;
  const int64_t out_features_total = out_features_a + out_features_b;
  if (col_start >= out_features_total) return;

  const int64_t expert_id = tile_expert[row_tile];
  if (expert_id < 0 || expert_id >= num_experts) return;

  const int64_t compact_base = expert_start_compact[expert_id];
  const int64_t expert_count = expert_start_compact[expert_id + 1] - compact_base;
  const int64_t wmma_base = expert_start_wmma[expert_id];
  const int64_t row_start_in_wmma = static_cast<int64_t>(row_tile) * 16;
  const int64_t tile_row_in_expert = row_start_in_wmma - wmma_base;
  if (expert_count >= hot_threshold && tile_row_in_expert >= 0 &&
      tile_row_in_expert + 15 < expert_count) {
    return;
  }

  const bool use_b = col_start >= out_features_a;
  const int64_t local_col_start = use_b ? (col_start - out_features_a) : col_start;
  const int64_t local_out_features = use_b ? out_features_b : out_features_a;
  const uint8_t* __restrict__ qweight = use_b ? qweight_b : qweight_a;

  const int t_col = tid & 15;
  const int t_row_in_tile = tid & 15;
  const int64_t out_col = local_col_start + t_col;
  const int64_t local_row = tile_row_in_expert + t_row_in_tile;
  const bool valid_row = local_row < expert_count;
  const int64_t compact_row = valid_row ? (compact_base + local_row) : 0;
  const bool valid_col = out_col < local_out_features;

  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = local_out_features * row_bytes;
  const uint8_t* __restrict__ expert_base = qweight + expert_id * expert_bytes;
  const uint8_t* __restrict__ weight_row =
      valid_col ? (expert_base + out_col * row_bytes) : expert_base;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* __restrict__ block_ptr = weight_row + blk * Q4_K_BLOCK_BYTES;
    const float d_f = valid_col ? fp16_bytes_to_float(block_ptr) : 0.0f;
    const float dmin_f = valid_col ? fp16_bytes_to_float(block_ptr + 2) : 0.0f;
    const uint8_t* __restrict__ scales = block_ptr + 4;
    const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
    const int64_t g_k_base = blk * QK_K;

#pragma unroll
    for (int sb = 0; sb < Q4_K_SUBBLOCKS; ++sb) {
      const float scale_f = valid_col ? d_f * static_cast<float>(gguf_q4_k_scale(scales, sb)) : 0.0f;
      const float min_f = valid_col ? dmin_f * static_cast<float>(gguf_q4_k_min(scales, sb)) : 0.0f;
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_K_SUBBLOCK + kt * K_TILE;
        const int64_t k_base = g_k_base + k_off;
        const half16_t a_reg = load_compact_row_half16<scalar_t>(
            x, compact_row, in_features, k_base, valid_row);
        half16_t b_reg;
        if (valid_col) {
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int lane32 = kt * K_TILE + kk;
            const uint8_t q = gguf_q4_k_quant(qs, sb, lane32);
            b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
      }
    }
  }

  const int half_id = tid >> 4;
  const int64_t global_out_col = col_start + t_col;
  if (global_out_col < out_features_total) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t local_out_row = tile_row_in_expert + half_id + j * 2;
      if (local_out_row < expert_count) {
        const int64_t compact_out_row = compact_base + local_out_row;
        if (compact_out_row < compact_rows) {
          out[compact_out_row * out_features_total + global_out_col] =
              float_to_scalar<scalar_t>(acc[j]);
        }
      }
    }
  }
}


template <typename scalar_t>
__launch_bounds__(32, HIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS)
__global__ void gguf_q4_k_selected_dual_wmma_prefill_compact_tail_by_expert16_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts) {
  const int col_tile = blockIdx.x;
  const int64_t expert_id = static_cast<int64_t>(blockIdx.y);
  const int tid = threadIdx.x;
  if (expert_id < 0 || expert_id >= num_experts) return;

  const int64_t compact_base = expert_start_compact[expert_id];
  const int64_t expert_count = expert_start_compact[expert_id + 1] - compact_base;
  const int64_t residual = expert_count & 15;
  if (expert_count <= 0 || residual == 0) return;

  const int64_t tile_row_in_expert = expert_count - residual;
  const int64_t col_start = static_cast<int64_t>(col_tile) * 16;
  const int64_t out_features_total = out_features_a + out_features_b;
  if (col_start >= out_features_total) return;

  const bool use_b = col_start >= out_features_a;
  const int64_t local_col_start = use_b ? (col_start - out_features_a) : col_start;
  const int64_t local_out_features = use_b ? out_features_b : out_features_a;
  const uint8_t* __restrict__ qweight = use_b ? qweight_b : qweight_a;

  const int t_col = tid & 15;
  const int t_row_in_tile = tid & 15;
  const int64_t out_col = local_col_start + t_col;
  const int64_t local_row = tile_row_in_expert + t_row_in_tile;
  const bool valid_row = local_row < expert_count;
  const int64_t compact_row = valid_row ? (compact_base + local_row) : 0;
  const bool valid_col = out_col < local_out_features;

  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
  const int64_t expert_bytes = local_out_features * row_bytes;
  const uint8_t* __restrict__ expert_base = qweight + expert_id * expert_bytes;
  const uint8_t* __restrict__ weight_row =
      valid_col ? (expert_base + out_col * row_bytes) : expert_base;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* __restrict__ block_ptr = weight_row + blk * Q4_K_BLOCK_BYTES;
    const float d_f = valid_col ? fp16_bytes_to_float(block_ptr) : 0.0f;
    const float dmin_f = valid_col ? fp16_bytes_to_float(block_ptr + 2) : 0.0f;
    const uint8_t* __restrict__ scales = block_ptr + 4;
    const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
    const int64_t g_k_base = blk * QK_K;

#pragma unroll
    for (int sb = 0; sb < Q4_K_SUBBLOCKS; ++sb) {
      const float scale_f = valid_col ? d_f * static_cast<float>(gguf_q4_k_scale(scales, sb)) : 0.0f;
      const float min_f = valid_col ? dmin_f * static_cast<float>(gguf_q4_k_min(scales, sb)) : 0.0f;
#pragma unroll
      for (int kt = 0; kt < K_TILES_PER_SUBBLOCK; ++kt) {
        const int k_off = sb * Q4_K_SUBBLOCK + kt * K_TILE;
        const int64_t k_base = g_k_base + k_off;
        const half16_t a_reg = load_compact_row_half16<scalar_t>(
            x, compact_row, in_features, k_base, valid_row);
        half16_t b_reg;
        if (valid_col) {
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            const int lane32 = kt * K_TILE + kk;
            const uint8_t q = gguf_q4_k_quant(qs, sb, lane32);
            b_reg[kk] = static_cast<half_t>(scale_f * static_cast<float>(q) - min_f);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) b_reg[kk] = static_cast<half_t>(0.0f);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
      }
    }
  }

  const int half_id = tid >> 4;
  const int64_t global_out_col = col_start + t_col;
  if (global_out_col < out_features_total) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t local_out_row = tile_row_in_expert + half_id + j * 2;
      if (local_out_row < expert_count) {
        const int64_t compact_out_row = compact_base + local_out_row;
        if (compact_out_row < compact_rows) {
          out[compact_out_row * out_features_total + global_out_col] =
              float_to_scalar<scalar_t>(acc[j]);
        }
      }
    }
  }
}

template <typename scalar_t>
int launch_selected_dual_hot_fulltile32_tailcold16(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t hot_threshold,
    hipStream_t stream) {
  if (!valid_selected_dual_common(
          x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a, qweight_b, out,
          compact_rows, in_features, out_features_a, out_features_b, num_experts,
          wmma_total_rows, 32, 16) || hot_threshold <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_features_total = out_features_a + out_features_b;
  const int64_t row_tiles = wmma_total_rows / 16;
  const dim3 block(32);
  const dim3 grid_hot(
      static_cast<unsigned int>((out_features_total + 31) / 32),
      static_cast<unsigned int>(row_tiles));
  const dim3 grid_tail(
      static_cast<unsigned int>((out_features_total + 15) / 16),
      static_cast<unsigned int>(row_tiles));
  const dim3 grid_tail_by_expert(
      static_cast<unsigned int>((out_features_total + 15) / 16),
      static_cast<unsigned int>(num_experts));
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile32_kernel<scalar_t>),
      grid_hot,
      block,
      0,
      stream,
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      hot_threshold);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return static_cast<int>(err);
  if (hot_threshold <= 1) {
    hipLaunchKernelGGL(
        (gguf_q4_k_selected_dual_wmma_prefill_compact_tail_by_expert16_kernel<scalar_t>),
        grid_tail_by_expert,
        block,
        0,
        stream,
        x,
        expert_start_compact,
        expert_start_wmma,
        qweight_a,
        qweight_b,
        out,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts);
  } else {
    hipLaunchKernelGGL(
        (gguf_q4_k_selected_dual_wmma_prefill_compact_tailcold16_kernel<scalar_t>),
        grid_tail,
        block,
        0,
        stream,
        x,
        expert_start_compact,
        expert_start_wmma,
        tile_expert,
        qweight_a,
        qweight_b,
        out,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        hot_threshold);
  }
  return static_cast<int>(hipGetLastError());
}

bool valid_selected_dual_common(
    const void* x,
    const void* expert_start_compact,
    const void* expert_start_wmma,
    const void* tile_expert,
    const void* qweight_a,
    const void* qweight_b,
    const void* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t tile_m,
    int64_t tile_n) {
  return x != nullptr && expert_start_compact != nullptr && expert_start_wmma != nullptr &&
      tile_expert != nullptr && qweight_a != nullptr && qweight_b != nullptr && out != nullptr &&
      compact_rows > 0 && in_features > 0 && out_features_a > 0 && out_features_b > 0 &&
      (out_features_a % 16) == 0 && (out_features_b % 16) == 0 &&
      num_experts > 0 && wmma_total_rows > 0 && (wmma_total_rows % 16) == 0 &&
      (in_features % QK_K) == 0 &&
      (tile_m == 16 || tile_m == 32 || tile_m == 64) &&
      (tile_n == 16 || tile_n == 32);
}

template <typename scalar_t, bool COMP = false>
int launch_selected_dual(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t expert_stride_rows,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  if (!valid_selected_dual_common(
          x,
          expert_start_compact,
          expert_start_wmma,
          tile_expert,
          qweight_a,
          qweight_b,
          out,
          compact_rows,
          in_features,
          out_features_a,
          out_features_b,
          num_experts,
          wmma_total_rows,
          tile_m,
          tile_n)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_features_total = out_features_a + out_features_b;
  const int64_t row_tiles = wmma_total_rows / 16;
  const int64_t tile_n_tiles = tile_n / 16;
  const dim3 block(32);
  const dim3 grid(
      static_cast<unsigned int>((out_features_total + tile_m - 1) / tile_m),
      static_cast<unsigned int>((row_tiles + tile_n_tiles - 1) / tile_n_tiles));

#define HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL(TM, TN) \
  hipLaunchKernelGGL( \
      (gguf_q4_k_selected_dual_wmma_prefill_compact_kernel<scalar_t, TM, TN, COMP>), \
      grid, \
      block, \
      0, \
      stream, \
      x, \
      expert_start_compact, \
      expert_start_wmma, \
      tile_expert, \
      qweight_a, \
      qweight_b, \
      out, \
      compact_rows, \
      in_features, \
      out_features_a, \
      out_features_b, \
      num_experts, \
      wmma_total_rows, \
      expert_stride_rows); \
  return static_cast<int>(hipGetLastError())

  // The legacy one-tile kernel has no compensated path; COMP falls through to
  // the multi-tile kernel, which covers the same 16x16 tile.
  if (!COMP && tile_m == 16 && tile_n == 16) {
    hipLaunchKernelGGL(
        (gguf_q4_k_selected_dual_wmma_prefill_compact_legacy_kernel<scalar_t>),
        grid,
        block,
        0,
        stream,
        x,
        expert_start_compact,
        expert_start_wmma,
        tile_expert,
        qweight_a,
        qweight_b,
        out,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts);
    return static_cast<int>(hipGetLastError());
  }
  if (tile_m == 16 && tile_n == 16) { HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL(16, 16); }
  if (tile_m == 32 && tile_n == 16) { HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL(32, 16); }
  if (tile_m == 16 && tile_n == 32) { HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL(16, 32); }
  if (tile_m == 32 && tile_n == 32) { HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL(32, 32); }
  if (tile_m == 64 && tile_n == 16) { HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL(64, 16); }
  HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL(64, 32);
#undef HIPENGINE_LAUNCH_Q4K_SELECTED_DUAL
}

// ---------------------------------------------------------------------------
// iu8-WMMA selected dual gate/up prefill (llama.cpp mul_mat_q arithmetic
// class; lineage ggml-org/llama.cpp@17252c769 ggml/src/ggml-cuda/mmq.cuh,
// mma.cuh RDNA3 int path). Activations and Q4_K weights are requantized per
// 32-k subblock to signed int8, multiplied through the RDNA3.5 iu8 wave-MMA
// (empirically pinned ABI: one call computes D[32m][8n] += sum_{k<16}
// B[m][k]*A[n][k]; second-operand thread m holds row m's k bytes, first
// operand uses even lanes {0..14} and odd lanes {17..31} with per-row-half
// column replication, identity byte->k on both sides) and rescaled in f32 at
// every subblock boundary. 128-thread blocks stage the 16-row activation
// tile in LDS; each warp owns 32 output columns (one per lane).
// ---------------------------------------------------------------------------
typedef int __attribute__((vector_size(4 * sizeof(int)))) iu8_int32x4;
typedef int __attribute__((vector_size(8 * sizeof(int)))) iu8_int32x8;

constexpr int IU8_LDS_ROW_STRIDE = QK_K + 16;  // bank-conflict padding

template <typename scalar_t>
__launch_bounds__(128, 2)
__global__ void gguf_q4_k_selected_dual_wmma_iu8_prefill_kernel(
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    scalar_t* __restrict__ out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows) {
  constexpr int IU8_ACT_PLANES = 3;  // residual quantization planes (ds4 class)
  __shared__ int8_t lds_q8a[IU8_ACT_PLANES * 16 * IU8_LDS_ROW_STRIDE];
  __shared__ float lds_da[IU8_ACT_PLANES * 16 * Q4_K_SUBBLOCKS];
  __shared__ int lds_sumq8a[IU8_ACT_PLANES * 16 * Q4_K_SUBBLOCKS];
  __shared__ int64_t meta[4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t out_features_total = out_features_a + out_features_b;
  const int64_t col_base = static_cast<int64_t>(blockIdx.x) * 128;
  const int64_t row_tile = blockIdx.y;

  if (tid == 0) {
    const int64_t expert = tile_expert[row_tile];
    const bool valid = expert >= 0 && expert < num_experts;
    meta[0] = valid ? expert : -1;
    meta[1] = valid ? expert_start_compact[expert] : 0;
    meta[2] = valid ? (expert_start_compact[expert + 1] - meta[1]) : 0;
    meta[3] = valid ? (row_tile * 16 - expert_start_wmma[expert]) : 0;
  }
  __syncthreads();
  const int64_t expert_id = meta[0];
  if (expert_id < 0) return;
  const int64_t compact_base = meta[1];
  const int64_t expert_count = meta[2];
  const int64_t tile_row_in_expert = meta[3];

  const int64_t global_col = col_base + warp * 32 + lane;
  const bool col_valid = global_col < out_features_total;
  const bool use_b = col_valid && global_col >= out_features_a;
  const int64_t local_col = use_b ? (global_col - out_features_a) : global_col;
  const int64_t local_out_features = use_b ? out_features_b : out_features_a;
  const uint8_t* qweight = use_b ? qweight_b : qweight_a;
  const int64_t blocks_per_row = in_features / QK_K;
  const int64_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
  const bool wcol_valid = col_valid && local_col < local_out_features;
  const uint8_t* block_base = wcol_valid
      ? (qweight + expert_id * (local_out_features * row_bytes) +
         local_col * row_bytes)
      : nullptr;

  float sum[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) sum[r] = 0.0f;

  // A-operand lane -> activation row (hardware permutation).
  int a_row = -1;
  if ((lane & 1) == 0 && lane < 16) {
    a_row = lane >> 1;
  } else if ((lane & 1) == 1 && lane >= 17) {
    a_row = (lane - 17) >> 1;
  }

  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    // Cooperative activation staging: thread -> (actrow = tid/8, sub = tid%8).
    {
      const int actrow = tid >> 3;
      const int sub = tid & 7;
      const int64_t local_row = tile_row_in_expert + actrow;
      const bool row_valid = local_row < expert_count;
      const int64_t compact_row = row_valid ? (compact_base + local_row) : 0;
      const scalar_t* row_ptr =
          x + compact_row * in_features + blk * QK_K + sub * Q4_K_SUBBLOCK;
      float vals[32];
      float amax = 0.0f;
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const float v = row_valid ? scalar_to_float(row_ptr[l]) : 0.0f;
        vals[l] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      float work[32];
#pragma unroll
      for (int l = 0; l < 32; ++l) work[l] = vals[l];
#pragma unroll
      for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
        float plane_max = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) plane_max = fmaxf(plane_max, fabsf(work[l]));
        const float da = plane_max > 0.0f ? plane_max / 127.0f : 0.0f;
        lds_da[plane * 16 * Q4_K_SUBBLOCKS + actrow * Q4_K_SUBBLOCKS + sub] = da;
        int8_t* dst = lds_q8a + plane * 16 * IU8_LDS_ROW_STRIDE +
                      actrow * IU8_LDS_ROW_STRIDE + sub * Q4_K_SUBBLOCK;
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
        lds_sumq8a[plane * 16 * Q4_K_SUBBLOCKS + actrow * Q4_K_SUBBLOCKS + sub] = qsum;
      }
    }
    __syncthreads();

    const uint8_t* block_ptr = block_base + blk * Q4_K_BLOCK_BYTES;
    // Hoist the per-block metadata decode out of the sub loop: d/dmin and
    // all eight subblock scale/min values are read once per K block.
    float d_f = 0.0f, dmin_f = 0.0f;
    float sub_d[Q4_K_SUBBLOCKS];
    float sub_m[Q4_K_SUBBLOCKS];
    {
      if (wcol_valid) {
        d_f = fp16_bytes_to_float(block_ptr);
        dmin_f = fp16_bytes_to_float(block_ptr + 2);
        const uint8_t* scales = block_ptr + 4;
#pragma unroll
        for (int sub = 0; sub < Q4_K_SUBBLOCKS; ++sub) {
          sub_d[sub] = d_f * static_cast<float>(gguf_q4_k_scale(scales, sub));
          sub_m[sub] = dmin_f * static_cast<float>(gguf_q4_k_min(scales, sub));
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < Q4_K_SUBBLOCKS; ++sub) {
          sub_d[sub] = 0.0f;
          sub_m[sub] = 0.0f;
        }
      }
    }
#pragma unroll 1
    for (int sub = 0; sub < Q4_K_SUBBLOCKS; ++sub) {
      // Weight bytes are the raw Q4_K nibble values q (0..15) exactly; the
      // min-offset term is reconstructed per subblock from the staged
      // activation q8 sums (llama mul_mat_q ds-trick), so the weight path has
      // no requantization error at all.
      int8_t wq8[32];
      if (wcol_valid) {
        const uint8_t* qs = block_ptr + Q4_K_QS_OFFSET;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
          wq8[l] = static_cast<int8_t>(gguf_q4_k_quant(qs, sub, l));
        }
      } else {
#pragma unroll
        for (int l = 0; l < 32; ++l) wq8[l] = 0;
      }
      const float dsub = sub_d[sub];
      const float msub = sub_m[sub];

#pragma unroll
      for (int g = 0; g < 2; ++g) {
        iu8_int32x8 acc[IU8_ACT_PLANES];
#pragma unroll
        for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
          acc[plane] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
#pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
          signed char bbytes[16];
#pragma unroll
          for (int j = 0; j < 16; ++j) bbytes[j] = wq8[khalf * 16 + j];
          iu8_int32x4 b_frag;
          {
            int32_t words[4];
            memcpy(words, bbytes, 16);
            b_frag = (iu8_int32x4){words[0], words[1], words[2], words[3]};
          }
#pragma unroll
          for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
            signed char abytes[16];
            if (a_row >= 0) {
              const int8_t* src = lds_q8a + plane * 16 * IU8_LDS_ROW_STRIDE +
                                  (g * 8 + a_row) * IU8_LDS_ROW_STRIDE +
                                  sub * Q4_K_SUBBLOCK + khalf * 16;
#pragma unroll
              for (int j = 0; j < 16; ++j) abytes[j] = src[j];
            } else {
#pragma unroll
              for (int j = 0; j < 16; ++j) abytes[j] = 0;
            }
            iu8_int32x4 a_frag;
            {
              int32_t words[4];
              memcpy(words, abytes, 16);
              a_frag = (iu8_int32x4){words[0], words[1], words[2], words[3]};
            }
            acc[plane] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, a_frag, true, b_frag, acc[plane], true);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = g * 8 + i;
          float main_sum = 0.0f;
          float act_sum = 0.0f;
#pragma unroll
          for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
            const float da = lds_da[plane * 16 * Q4_K_SUBBLOCKS + r * Q4_K_SUBBLOCKS + sub];
            const int asumb = lds_sumq8a[plane * 16 * Q4_K_SUBBLOCKS + r * Q4_K_SUBBLOCKS + sub];
            const int* cr = reinterpret_cast<const int*>(&acc[plane]);
            main_sum += da * static_cast<float>(cr[i]);
            act_sum += da * static_cast<float>(asumb);
          }
          sum[r] += dsub * main_sum - msub * act_sum;
        }
      }
    }
    __syncthreads();
  }

  if (!col_valid) return;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int64_t local_row = tile_row_in_expert + r;
    if (local_row < expert_count) {
      const int64_t compact_row = compact_base + local_row;
      if (compact_row < compact_rows) {
        out[compact_row * out_features_total + global_col] =
            float_to_scalar<scalar_t>(sum[r]);
      }
    }
  }
}

template <typename scalar_t>
static int launch_selected_dual_wmma_iu8(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    scalar_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  if (!valid_selected_dual_common(
          x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
          qweight_b, out, compact_rows, in_features, out_features_a,
          out_features_b, num_experts, wmma_total_rows, 64, 16)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if ((out_features_a % 128) != 0 || (out_features_b % 128) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_features_total = out_features_a + out_features_b;
  const int64_t row_tiles = wmma_total_rows / 16;
  const dim3 block(128);
  const dim3 grid(
      static_cast<unsigned int>((out_features_total + 127) / 128),
      static_cast<unsigned int>(row_tiles));
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_wmma_iu8_prefill_kernel<scalar_t>),
      grid, block, 0, stream,
      x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
      qweight_b, out, compact_rows, in_features, out_features_a,
      out_features_b, num_experts, wmma_total_rows);
  return static_cast<int>(hipGetLastError());
}

// Distance from an F32 value to the nearest BF16 rounding boundary
// (0 means the value sits exactly on a boundary). Shared lineage with
// gguf_q8_0_mmq_prefill.hip; kept local so the two translation units stay
// independently buildable.
__device__ inline float q4_pair_bf16_rounding_boundary_distance(float value) {
  if (!isfinite(value)) return INFINITY;
  const uint16_t center_bits = float_to_bf16_bits(value);
  uint16_t lower_bits;
  uint16_t upper_bits;
  if ((center_bits & 0x7FFFU) == 0) {
    lower_bits = 0x8001U;
    upper_bits = 0x0001U;
  } else if ((center_bits & 0x8000U) != 0) {
    lower_bits = static_cast<uint16_t>(center_bits + 1U);
    upper_bits = static_cast<uint16_t>(center_bits - 1U);
  } else {
    lower_bits = static_cast<uint16_t>(center_bits - 1U);
    upper_bits = static_cast<uint16_t>(center_bits + 1U);
  }
  const float center = bf16_bits_to_float(center_bits);
  const float lower_boundary =
      0.5f * (bf16_bits_to_float(lower_bits) + center);
  const float upper_boundary =
      0.5f * (center + bf16_bits_to_float(upper_bits));
  return fmaxf(0.0f, fminf(value - lower_boundary, upper_boundary - value));
}

// Rows each warp owns. A lane carries three fp32 accumulators per (row,
// column) pair, so a warp can span at most 16 rows before the register file
// runs out: a 32-row M tile therefore uses twice the warps (two row groups of
// four column groups) instead of twice the per-lane row state. The two row
// groups read the same weight slice, so the second read is served by L1/L2.
constexpr int Q4_K_IU8_WARP_ROWS = 16;
template <int TILE_ROWS>
constexpr int q4_k_iu8_warps() {
  return (TILE_ROWS / Q4_K_IU8_WARP_ROWS) * 4;
}

template <bool NARROW_INDEX>
using q4_iu8_index_t = typename std::conditional<NARROW_INDEX, int, int64_t>::type;

template <typename scalar_t, int ACT_PLANES = 3, int TILE_ROWS = 16,
          bool NARROW_INDEX = false, bool TOKEN_PACKED = false,
          bool WORD_PACKED_WEIGHTS = false>
__launch_bounds__(q4_k_iu8_warps<TILE_ROWS>() * 32,
                  TILE_ROWS == Q4_K_IU8_WARP_ROWS ? 2 : 1)
__global__ void gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_kernel(
    const scalar_t* __restrict__ x,
    const KTokenActivation* __restrict__ packed,
    const int64_t* __restrict__ sorted_lanes,
    const int64_t* __restrict__ expert_start_compact,
    const int64_t* __restrict__ expert_start_wmma,
    const int64_t* __restrict__ tile_expert,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    scalar_t* __restrict__ out,
    int* __restrict__ risk_count,
    int* __restrict__ risk_indices,
    q4_iu8_index_t<NARROW_INDEX> max_risks,
    float risk_multiplier,
    q4_iu8_index_t<NARROW_INDEX> compact_rows,
    q4_iu8_index_t<NARROW_INDEX> in_features,
    q4_iu8_index_t<NARROW_INDEX> out_features_a,
    q4_iu8_index_t<NARROW_INDEX> out_features_b,
    q4_iu8_index_t<NARROW_INDEX> num_experts,
    q4_iu8_index_t<NARROW_INDEX> wmma_total_rows) {
  using index_t = q4_iu8_index_t<NARROW_INDEX>;
  constexpr int IU8_ACT_PLANES = ACT_PLANES;  // residual quantization planes (ds4 class)
  // Rows whose raw 32-element activation subblock amax falls below this
  // floor are always queued: at tiny activation scales the fp32
  // intermediates of the iu8 chain enter the subnormal range and the Kahan
  // bound no longer dominates the true error (measured onset between
  // 2^-100 and 2^-110; the 2^-80 floor keeps a >=2^20 margin and never
  // fires on real activations). Nonfinite activations are queued too:
  // fmaxf ignores them, so the staging would otherwise silently drop them.
  constexpr float IU8_ATRISK_AMAX_FLOOR = 0x1p-80f;
  __shared__ int lds_row_atrisk[TILE_ROWS];
  __shared__ int8_t lds_q8a[IU8_ACT_PLANES * TILE_ROWS * IU8_LDS_ROW_STRIDE];
  __shared__ float lds_da[IU8_ACT_PLANES * TILE_ROWS * Q4_K_SUBBLOCKS];
  __shared__ int lds_sumq8a[IU8_ACT_PLANES * TILE_ROWS * Q4_K_SUBBLOCKS];
  __shared__ index_t meta[4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  // Four column groups per row group: warps 0-3 cover the block's 128 columns
  // for the tile's first Q4_K_IU8_WARP_ROWS rows, warps 4-7 the next ones.
  const int warp_col = warp & 3;
  const int row_group = warp >> 2;
  const index_t out_features_total = out_features_a + out_features_b;
  const index_t col_base = static_cast<index_t>(blockIdx.x) * 128;
  const index_t row_tile = blockIdx.y;

  if (tid == 0) {
    const int64_t expert = tile_expert[row_tile];
    bool valid = expert >= 0 && expert < num_experts;
    if constexpr (NARROW_INDEX) {
      // Maps retain their int64 ABI. Check device values before narrowing;
      // an unsafe tile publishes no outputs rather than wrapping an address.
      if (valid) {
        const int64_t start = expert_start_compact[expert];
        const int64_t end = expert_start_compact[expert + 1];
        const int64_t padded_start = expert_start_wmma[expert];
        valid = start >= 0 && end >= start && end <= compact_rows &&
                padded_start >= 0 && padded_start <= row_tile * TILE_ROWS;
      }
    }
    meta[0] = valid ? static_cast<index_t>(expert) : -1;
    meta[1] = valid ? static_cast<index_t>(expert_start_compact[expert]) : 0;
    meta[2] = valid ? static_cast<index_t>(expert_start_compact[expert + 1] - meta[1]) : 0;
    meta[3] = valid ? static_cast<index_t>(row_tile * TILE_ROWS - expert_start_wmma[expert]) : 0;
  }
  if (tid < TILE_ROWS) {
    lds_row_atrisk[tid] = 0;
  }
  __syncthreads();
  const index_t expert_id = meta[0];
  if (expert_id < 0) return;
  const index_t compact_base = meta[1];
  const index_t expert_count = meta[2];
  const index_t tile_row_in_expert = meta[3];

  const index_t global_col = col_base + warp_col * 32 + lane;
  const bool col_valid = global_col < out_features_total;
  const bool use_b = col_valid && global_col >= out_features_a;
  const index_t local_col = use_b ? (global_col - out_features_a) : global_col;
  const index_t local_out_features = use_b ? out_features_b : out_features_a;
  const uint8_t* qweight = use_b ? qweight_b : qweight_a;
  const index_t blocks_per_row = in_features / QK_K;
  const index_t row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
  const bool wcol_valid = col_valid && local_col < local_out_features;
  const uint8_t* block_base = wcol_valid
      ? (qweight + expert_id * (local_out_features * row_bytes) +
         local_col * row_bytes)
      : nullptr;

  float sum[Q4_K_IU8_WARP_ROWS];
  float kahan_err[Q4_K_IU8_WARP_ROWS];
  float abs_terms[Q4_K_IU8_WARP_ROWS];
#pragma unroll
  for (int r = 0; r < TILE_ROWS; ++r) {
    sum[r] = 0.0f;
    kahan_err[r] = 0.0f;
    abs_terms[r] = 0.0f;
  }

  // A-operand lane -> activation row (hardware permutation).
  int a_row = -1;
  if ((lane & 1) == 0 && lane < 16) {
    a_row = lane >> 1;
  } else if ((lane & 1) == 1 && lane >= 17) {
    a_row = (lane - 17) >> 1;
  }

  for (index_t blk = 0; blk < blocks_per_row; ++blk) {
    // Cooperative activation staging: thread -> (actrow = tid/8, sub = tid%8).
    // 128 threads cover 16 rows per pass, so a wider M tile stages in passes;
    // every pass writes before the single sync below.
#pragma unroll
    for (int rp = 0; rp < TILE_ROWS / (q4_k_iu8_warps<TILE_ROWS>() * 4); ++rp) {
      const int actrow = rp * (q4_k_iu8_warps<TILE_ROWS>() * 4) + (tid >> 3);
      const int sub = tid & 7;
      const index_t local_row = tile_row_in_expert + actrow;
      const bool row_valid = local_row < expert_count;
      const index_t compact_row = row_valid ? (compact_base + local_row) : 0;
      if constexpr (TOKEN_PACKED) {
        static_assert(ACT_PLANES == 3 && TILE_ROWS == 16);
        stage_k_token_activation<TILE_ROWS, IU8_LDS_ROW_STRIDE>(
            packed, sorted_lanes, row_valid, compact_row, in_features, blk, sub,
            actrow, lds_row_atrisk, lds_q8a, lds_da, lds_sumq8a);
        continue;
      }
      const scalar_t* row_ptr =
          x + compact_row * in_features + blk * QK_K + sub * Q4_K_SUBBLOCK;
      float vals[32];
      float amax = 0.0f;
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const float v = row_valid ? scalar_to_float(row_ptr[l]) : 0.0f;
        vals[l] = v;
        amax = fmaxf(amax, fabsf(v));
        if (!isfinite(v)) {
          lds_row_atrisk[actrow] = 1;
        }
      }
      if (row_valid && amax > 0.0f && amax < IU8_ATRISK_AMAX_FLOOR) {
        lds_row_atrisk[actrow] = 1;
      }
      float work[32];
#pragma unroll
      for (int l = 0; l < 32; ++l) work[l] = vals[l];
#pragma unroll
      for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
        float plane_max = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) plane_max = fmaxf(plane_max, fabsf(work[l]));
        const float da = plane_max > 0.0f ? plane_max / 127.0f : 0.0f;
        lds_da[plane * TILE_ROWS * Q4_K_SUBBLOCKS + actrow * Q4_K_SUBBLOCKS + sub] = da;
        int8_t* dst = lds_q8a + plane * TILE_ROWS * IU8_LDS_ROW_STRIDE +
                      actrow * IU8_LDS_ROW_STRIDE + sub * Q4_K_SUBBLOCK;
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
        lds_sumq8a[plane * TILE_ROWS * Q4_K_SUBBLOCKS + actrow * Q4_K_SUBBLOCKS + sub] = qsum;
      }
    }
    __syncthreads();

    const uint8_t* block_ptr = block_base + blk * Q4_K_BLOCK_BYTES;
    // Hoist the per-block metadata decode out of the sub loop: d/dmin and
    // all eight subblock scale/min values are read once per K block.
    float d_f = 0.0f, dmin_f = 0.0f;
    float sub_d[Q4_K_SUBBLOCKS];
    float sub_m[Q4_K_SUBBLOCKS];
    {
      if (wcol_valid) {
        d_f = fp16_bytes_to_float(block_ptr);
        dmin_f = fp16_bytes_to_float(block_ptr + 2);
        const uint8_t* scales = block_ptr + 4;
#pragma unroll
        for (int sub = 0; sub < Q4_K_SUBBLOCKS; ++sub) {
          sub_d[sub] = d_f * static_cast<float>(gguf_q4_k_scale(scales, sub));
          sub_m[sub] = dmin_f * static_cast<float>(gguf_q4_k_min(scales, sub));
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < Q4_K_SUBBLOCKS; ++sub) {
          sub_d[sub] = 0.0f;
          sub_m[sub] = 0.0f;
        }
      }
    }
    uint32_t words[2][4]{};
#pragma unroll 1
    for (int sub = 0; sub < Q4_K_SUBBLOCKS; ++sub) {
      // Weight bytes are the raw Q4_K nibble values q (0..15) exactly; the
      // min-offset term is reconstructed per subblock from the staged
      // activation q8 sums (llama mul_mat_q ds-trick), so the weight path has
      // no requantization error at all.
      int8_t wq8[32];
      iu8_int32x4 packed_fragments[2]{};
      if constexpr (WORD_PACKED_WEIGHTS) {
        if (wcol_valid) {
          static_assert(Q4_K_BLOCK_BYTES % 4 == 0 && Q4_K_QS_OFFSET % 4 == 0);
          // Adjacent subblocks use opposite nibbles of the same 32 bytes.
          if ((sub & 1) == 0) {
            const uint8_t* qs = block_ptr + Q4_K_QS_OFFSET + (sub >> 1) * 32;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              __builtin_memcpy(words[half], __builtin_assume_aligned(qs + half * 16, 4), 8);
              __builtin_memcpy(words[half] + 2, __builtin_assume_aligned(qs + half * 16 + 8, 4), 8);
            }
          }
#pragma unroll
          for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              packed_fragments[half][i] = (words[half][i] >> ((sub & 1) * 4)) & 0x0f0f0f0fu;
            }
          }
        }
      } else if (wcol_valid) {
        const uint8_t* qs = block_ptr + Q4_K_QS_OFFSET;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
          wq8[l] = static_cast<int8_t>(gguf_q4_k_quant(qs, sub, l));
        }
      } else {
#pragma unroll
        for (int l = 0; l < 32; ++l) wq8[l] = 0;
      }
      const float dsub = sub_d[sub];
      const float msub = sub_m[sub];

#pragma unroll
      for (int g = 0; g < Q4_K_IU8_WARP_ROWS / 8; ++g) {
        iu8_int32x8 acc[IU8_ACT_PLANES];
#pragma unroll
        for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
          acc[plane] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
#pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
          iu8_int32x4 b_frag;
          if constexpr (WORD_PACKED_WEIGHTS) {
            b_frag = packed_fragments[khalf];
          } else {
            signed char bbytes[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) bbytes[j] = wq8[khalf * 16 + j];
            int32_t words[4];
            memcpy(words, bbytes, 16);
            b_frag = (iu8_int32x4){words[0], words[1], words[2], words[3]};
          }
#pragma unroll
          for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
            signed char abytes[16];
            if (a_row >= 0) {
              const int8_t* src = lds_q8a + plane * TILE_ROWS * IU8_LDS_ROW_STRIDE +
                                  (row_group * Q4_K_IU8_WARP_ROWS + g * 8 + a_row) *
                                      IU8_LDS_ROW_STRIDE +
                                  sub * Q4_K_SUBBLOCK + khalf * 16;
#pragma unroll
              for (int j = 0; j < 16; ++j) abytes[j] = src[j];
            } else {
#pragma unroll
              for (int j = 0; j < 16; ++j) abytes[j] = 0;
            }
            iu8_int32x4 a_frag;
            {
              int32_t words[4];
              memcpy(words, abytes, 16);
              a_frag = (iu8_int32x4){words[0], words[1], words[2], words[3]};
            }
            acc[plane] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, a_frag, true, b_frag, acc[plane], true);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = g * 8 + i;
          const int lds_row = row_group * Q4_K_IU8_WARP_ROWS + r;
          float main_sum = 0.0f;
          float act_sum = 0.0f;
#pragma unroll
          for (int plane = 0; plane < IU8_ACT_PLANES; ++plane) {
            const float da = lds_da[plane * TILE_ROWS * Q4_K_SUBBLOCKS +
                                   lds_row * Q4_K_SUBBLOCKS + sub];
            const int asumb = lds_sumq8a[plane * TILE_ROWS * Q4_K_SUBBLOCKS +
                                        lds_row * Q4_K_SUBBLOCKS + sub];
            const int* cr = reinterpret_cast<const int*>(&acc[plane]);
            main_sum += da * static_cast<float>(cr[i]);
            act_sum += da * static_cast<float>(asumb);
          }
          const float term = dsub * main_sum - msub * act_sum;
          const float updated = sum[r] + term;
          kahan_err[r] += (sum[r] - updated) + term;
          sum[r] = updated;
          abs_terms[r] += fabsf(term);
        }
      }
    }
    __syncthreads();
  }

  if (!col_valid) return;
#pragma unroll
  for (int g = 0; g < Q4_K_IU8_WARP_ROWS / 8; ++g) {
  for (int i = 0; i < 8; ++i) {
    // The lane's state index is lane-local; the tile row and the at-risk flag
    // both carry the row group's offset.
    const int r = g * 8 + i;
    const int tile_row = row_group * Q4_K_IU8_WARP_ROWS + r;
    const index_t local_row = tile_row_in_expert + tile_row;
    if (local_row < expert_count) {
      const index_t compact_row = compact_base + local_row;
      if (compact_row < compact_rows) {
        const float value = sum[r];
        out[compact_row * out_features_total + global_col] =
            float_to_scalar<scalar_t>(value);
        // Nonfinite values are always queued: the iu8 activation planes
        // discard NaN/Inf (fmaxf ignores them), so the published value can
        // differ from the exact parent; the sparse repair restores the
        // parent's propagated nonfinite result.
        const float bound = risk_multiplier *
            (fabsf(kahan_err[r]) + FLT_EPSILON * abs_terms[r]);
        const bool at_risk = lds_row_atrisk[tile_row] != 0 ||
            !isfinite(value) ||
            q4_pair_bf16_rounding_boundary_distance(value) < bound;
        if (at_risk) {
          const int slot = atomicAdd(risk_count, 1);
          if (slot < max_risks) {
            risk_indices[slot] = static_cast<int>(
                compact_row * out_features_total + global_col);
          }
        }
      }
    }
  }
  }
}

// Sparse exact repair for the iu8-WMMA selected dual gate/up prefill.
//
// For each queued at-risk output index (compact_row * out_features_total +
// global_col), recompute the value with the exact arithmetic of
// gguf_q4_k_selected_dual_grouped_pair2_bf16_kernel: 128 threads each
// accumulate x0 * w.first + x1 * w.second over all 256-weight blocks with
// the same per-thread K ownership (k = tid and k = 128 + tid per block),
// then the identical shuffle 16..1 wave tree and the serial wave-0..3
// publication sum. One 128-thread block per risk slot, grid-strided.
__launch_bounds__(128, 2)
__global__ void gguf_q4_k_selected_dual_sparse_exact_repair_bf16_kernel(
    const uint16_t* __restrict__ input,
    const int64_t* __restrict__ expert_start,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ out,
    const int* __restrict__ risk_count,
    const int* __restrict__ risk_indices,
    int64_t max_risks,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts) {
  __shared__ float wave_sums[4];
  const int64_t out_features_total = out_features_a + out_features_b;
  const int count = static_cast<int>(
      max(static_cast<int64_t>(*risk_count), static_cast<int64_t>(0)));
  const int bounded = static_cast<int>(
      min(static_cast<int64_t>(count), max_risks));
  const int blocks_per_row = static_cast<int>(in_features / QK_K);
  const int64_t row_bytes =
      static_cast<int64_t>(blocks_per_row) * Q4_K_BLOCK_BYTES;
  for (int slot = static_cast<int>(blockIdx.x); slot < bounded;
       slot += static_cast<int>(gridDim.x)) {
    const int64_t idx = risk_indices[slot];
    if (idx < 0 || idx >= compact_rows * out_features_total) continue;
    const int64_t compact_row = idx / out_features_total;
    const int64_t global_col = idx - compact_row * out_features_total;
    if (global_col >= out_features_total) continue;
    // Locate the owning expert with a binary search over group starts.
    int64_t lo = 0;
    int64_t hi = num_experts;  // first start greater than compact_row
    while (lo < hi) {
      const int64_t mid = (lo + hi) >> 1;
      if (expert_start[mid] <= compact_row) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int64_t expert = lo - 1;
    if (expert < 0 || expert >= num_experts) continue;
    if (compact_row < expert_start[expert] ||
        compact_row >= expert_start[expert + 1]) {
      continue;
    }
    const bool use_b = global_col >= out_features_a;
    const int64_t local_col =
        use_b ? (global_col - out_features_a) : global_col;
    const int64_t local_out_features = use_b ? out_features_b : out_features_a;
    if (local_col >= local_out_features) continue;
    const uint8_t* __restrict__ weight_row =
        (use_b ? qweight_b : qweight_a) +
        expert * (local_out_features * row_bytes) + local_col * row_bytes;
    const uint16_t* x_row = input + compact_row * in_features;

    float acc = 0.0f;
    const int subblock = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int paired_subblock = subblock + 4;
    // Unrolled so the block's 10 (K=2560) iterations can issue their weight
    // and activation loads together instead of one dependent round trip at a
    // time. The accumulation order is unchanged, so the repaired value is
    // bit-identical; see the RED suite in
    // tests/test_gpu_qwen4exp_q4_iu8_exact.py.
#pragma unroll 4
    for (int block = 0; block < blocks_per_row; ++block) {
      const uint8_t* __restrict__ block_ptr =
          weight_row + static_cast<int64_t>(block) * Q4_K_BLOCK_BYTES;
      const float ds = fp16_bytes_to_float(block_ptr) *
          static_cast<float>(gguf_q4_k_scale(block_ptr + 4, subblock));
      const float dm = fp16_bytes_to_float(block_ptr + 2) *
          static_cast<float>(gguf_q4_k_min(block_ptr + 4, subblock));
      const float dsp = fp16_bytes_to_float(block_ptr) *
          static_cast<float>(gguf_q4_k_scale(block_ptr + 4, paired_subblock));
      const float dmp = fp16_bytes_to_float(block_ptr + 2) *
          static_cast<float>(gguf_q4_k_min(block_ptr + 4, paired_subblock));
      const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
      const uint8_t q0 = gguf_q4_k_quant(qs, subblock, lane);
      const uint8_t q1 = gguf_q4_k_quant(qs, paired_subblock, lane);
      const float x0 = bf16_bits_to_float(
          x_row[static_cast<int64_t>(block) * QK_K + threadIdx.x]);
      const float x1 = bf16_bits_to_float(
          x_row[static_cast<int64_t>(block) * QK_K + 128 + threadIdx.x]);
      acc += x0 * (ds * static_cast<float>(q0) - dm);
      acc += x1 * (dsp * static_cast<float>(q1) - dmp);
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      acc += __shfl_down(acc, delta);
    }
    if ((threadIdx.x & 31) == 0) {
      wave_sums[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float total = 0.0f;
#pragma unroll
      for (int wave = 0; wave < 4; ++wave) {
        total += wave_sums[wave];
      }
      out[compact_row * out_features_total + global_col] =
          float_to_bf16_bits(total);
    }
    __syncthreads();
  }
}

// Each wave computes one independent correction. Its four accumulators own
// the same logical lanes as the parent workgroup, in the same K order.
__global__ __launch_bounds__(32) void gguf_q4_k_sparse_exact_repair_wave32_kernel(
    const uint16_t* __restrict__ input, const int64_t* __restrict__ starts,
    const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
    uint16_t* __restrict__ output, const int* __restrict__ count,
    const int* __restrict__ indices, int capacity, int rows) {
  constexpr int K = 2048, N = 1024, RowBytes = K / QK_K * Q4_K_BLOCK_BYTES;
  const int lane = threadIdx.x;
  const int bound = min(max(*count, 0), capacity);
  const int stride = gridDim.x;
  for (int slot = blockIdx.x; slot < bound; slot += stride) {
    const int idx = indices[slot];
    if (idx < 0 || idx >= rows * N) continue;
    const int row = idx / N, col = idx % N;
    int lo = 0, hi = 256;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (starts[mid] <= row) lo = mid + 1;
      else hi = mid;
    }
    const int expert = lo - 1;
    if (expert < 0 || row < starts[expert] || row >= starts[expert + 1]) continue;
    const auto* weight = (col >= 512 ? up : gate) + (expert * 512 + (col & 511)) * RowBytes;
    const auto* x = input + row * K;
    float acc[4] = {};
#pragma unroll 4
    for (int i = 0; i < K / QK_K; ++i) {
      const auto* block = weight + i * Q4_K_BLOCK_BYTES;
      const auto* scales = block + 4;
      const auto* qs = block + Q4_K_QS_OFFSET;
      const float d = fp16_bytes_to_float(block);
      const float dmin = fp16_bytes_to_float(block + 2);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int k = i * QK_K + 32 * v + lane;
        const int paired = v + 4;
        const float ds = d * static_cast<float>(gguf_q4_k_scale(scales, v));
        const float dm = dmin * static_cast<float>(gguf_q4_k_min(scales, v));
        const float dsp = d * static_cast<float>(gguf_q4_k_scale(scales, paired));
        const float dmp = dmin * static_cast<float>(gguf_q4_k_min(scales, paired));
        const uint8_t q0 = gguf_q4_k_quant(qs, v, lane);
        const uint8_t q1 = gguf_q4_k_quant(qs, paired, lane);
        acc[v] += bf16_bits_to_float(x[k]) * (ds * static_cast<float>(q0) - dm);
        acc[v] += bf16_bits_to_float(x[k + 128]) * (dsp * static_cast<float>(q1) - dmp);
      }
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[v] += __shfl_down(acc[v], delta);
    }
    if (lane == 0) {
      float total = 0.0f;
#pragma unroll
      for (int v = 0; v < 4; ++v) total += acc[v];
      output[idx] = float_to_bf16_bits(total);
    }
  }
}

// Row-bucketed form of the same exact repair.
//
// The per-slot kernel above reads one full activation row (in_features bf16)
// and one weight row for every queued element, so its cost is
// ``elements * (in_features * 2 + row_bytes)`` bytes of DRAM traffic. At the
// measured 0.712% repair rate the activation row is 78% of that, and the same
// row is re-read once per queued column of the row. Measured on the admitted
// gate/up shape: 3.05 ms per launch at 201 GB/s, invariant in grid size from
// 17920 to 262144 blocks, i.e. bandwidth-bound rather than latency-bound
// (benchmarks/results/2026-09-17-qwen4exp-iu8-repair-cost-structure).
//
// This pair of kernels keeps the arithmetic identical and changes only which
// bytes are read: ``..._risk_bitmap_kernel`` folds the flat risk queue into a
// per-row column bitmap, and ``..._row_bitmap_repair_bf16_kernel`` gives each
// compact row one block, stages that row's activations in LDS once, and then
// runs the same per-element reduction for each set bit. Traffic becomes
// ``rows * in_features * 2 + elements * row_bytes``.
//
// The bitmap is idempotent: a duplicated queue entry sets one bit and is
// repaired once, which the per-slot kernel cannot do.
__global__ void gguf_q4_k_selected_dual_risk_bitmap_kernel(
    const int* __restrict__ risk_count,
    const int* __restrict__ risk_indices,
    unsigned int* __restrict__ row_bits,
    int64_t max_risks,
    int64_t out_features_total) {
  const int count = static_cast<int>(
      max(static_cast<int64_t>(*risk_count), static_cast<int64_t>(0)));
  const int bounded = static_cast<int>(
      min(static_cast<int64_t>(count), max_risks));
  const int words_per_row =
      static_cast<int>((out_features_total + 31) >> 5);
  for (int slot = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
       slot < bounded;
       slot += static_cast<int>(gridDim.x) * blockDim.x) {
    const int64_t idx = risk_indices[slot];
    if (idx < 0) continue;
    const int64_t compact_row = idx / out_features_total;
    const int64_t global_col = idx - compact_row * out_features_total;
    if (global_col >= out_features_total) continue;
    const int64_t word =
        compact_row * words_per_row + (global_col >> 5);
    atomicOr(&row_bits[word],
             1u << static_cast<unsigned int>(global_col & 31));
  }
}

__launch_bounds__(128)
__global__ void gguf_q4_k_selected_dual_row_bitmap_repair_bf16_kernel(
    const uint16_t* __restrict__ input,
    const int64_t* __restrict__ expert_start,
    const uint8_t* __restrict__ qweight_a,
    const uint8_t* __restrict__ qweight_b,
    uint16_t* __restrict__ out,
    const unsigned int* __restrict__ row_bits,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts) {
  extern __shared__ float x_s[];
  __shared__ float wave_sums[4];
  const int64_t compact_row = blockIdx.x;
  if (compact_row >= compact_rows) return;
  const int64_t out_features_total = out_features_a + out_features_b;
  const int words_per_row =
      static_cast<int>((out_features_total + 31) >> 5);
  const unsigned int* row_words =
      row_bits + compact_row * words_per_row;

  // One expert lookup per row instead of one per element.
  int64_t lo = 0;
  int64_t hi = num_experts;
  while (lo < hi) {
    const int64_t mid = (lo + hi) >> 1;
    if (expert_start[mid] <= compact_row) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int64_t expert = lo - 1;
  if (expert < 0 || expert >= num_experts) return;
  if (compact_row < expert_start[expert] ||
      compact_row >= expert_start[expert + 1]) {
    return;
  }

  const uint16_t* x_row = input + compact_row * in_features;
  for (int64_t i = threadIdx.x; i < in_features; i += blockDim.x) {
    x_s[i] = bf16_bits_to_float(x_row[i]);
  }
  __syncthreads();

  const int blocks_per_row = static_cast<int>(in_features / QK_K);
  const int64_t row_bytes =
      static_cast<int64_t>(blocks_per_row) * Q4_K_BLOCK_BYTES;
  const int subblock = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int paired_subblock = subblock + 4;

  for (int word = 0; word < words_per_row; ++word) {
    unsigned int bits = row_words[word];
    while (bits != 0u) {
      const int bit = __builtin_ctz(bits);
      bits &= bits - 1u;
      const int64_t global_col =
          static_cast<int64_t>(word) * 32 + bit;
      if (global_col >= out_features_total) continue;
      const bool use_b = global_col >= out_features_a;
      const int64_t local_col =
          use_b ? (global_col - out_features_a) : global_col;
      const int64_t local_out_features =
          use_b ? out_features_b : out_features_a;
      if (local_col >= local_out_features) continue;
      const uint8_t* __restrict__ weight_row =
          (use_b ? qweight_b : qweight_a) +
          expert * (local_out_features * row_bytes) + local_col * row_bytes;

      float acc = 0.0f;
#pragma unroll 4
      for (int block = 0; block < blocks_per_row; ++block) {
        const uint8_t* __restrict__ block_ptr =
            weight_row + static_cast<int64_t>(block) * Q4_K_BLOCK_BYTES;
        const float ds = fp16_bytes_to_float(block_ptr) *
            static_cast<float>(gguf_q4_k_scale(block_ptr + 4, subblock));
        const float dm = fp16_bytes_to_float(block_ptr + 2) *
            static_cast<float>(gguf_q4_k_min(block_ptr + 4, subblock));
        const float dsp = fp16_bytes_to_float(block_ptr) *
            static_cast<float>(gguf_q4_k_scale(block_ptr + 4, paired_subblock));
        const float dmp = fp16_bytes_to_float(block_ptr + 2) *
            static_cast<float>(gguf_q4_k_min(block_ptr + 4, paired_subblock));
        const uint8_t* __restrict__ qs = block_ptr + Q4_K_QS_OFFSET;
        const uint8_t q0 = gguf_q4_k_quant(qs, subblock, lane);
        const uint8_t q1 = gguf_q4_k_quant(qs, paired_subblock, lane);
        const float x0 =
            x_s[static_cast<int64_t>(block) * QK_K + threadIdx.x];
        const float x1 =
            x_s[static_cast<int64_t>(block) * QK_K + 128 + threadIdx.x];
        acc += x0 * (ds * static_cast<float>(q0) - dm);
        acc += x1 * (dsp * static_cast<float>(q1) - dmp);
      }
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        acc += __shfl_down(acc, delta);
      }
      if ((threadIdx.x & 31) == 0) {
        wave_sums[threadIdx.x >> 5] = acc;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
          total += wave_sums[wave];
        }
        out[compact_row * out_features_total + global_col] =
            float_to_bf16_bits(total);
      }
      __syncthreads();
    }
  }
}

// Bounds apply to complete byte ranges, not just element offsets. Inputs and
// maps retain their public int64 dimensions/entries; only checked device
// address/control intermediates use int32. Division checks avoid overflow.
static bool q4_iu8_narrow_index_admissible(
    int64_t rows, int64_t k, int64_t a, int64_t b,
    int64_t experts, int64_t padded) {
  if (rows <= 0 || k <= 0 || a <= 0 || b <= 0 || experts <= 0 ||
      padded <= 0 || rows > INT32_MAX || k > INT32_MAX ||
      a > INT32_MAX || b > INT32_MAX || experts > INT32_MAX ||
      padded > INT32_MAX || k % 256 || a % 128 || b % 128 ||
      padded % 16 || padded < rows || padded > rows + 15 * experts ||
      a > INT32_MAX - b) return false;
  const int64_t row_bytes = (k / 256) * Q4_K_BLOCK_BYTES;
  const int64_t out_cols = a + b;
  return rows <= INT32_MAX / 2 / k &&
         rows <= INT32_MAX / 2 / out_cols &&
         experts <= INT32_MAX / row_bytes / a &&
         experts <= INT32_MAX / row_bytes / b &&
         experts + 1 <= INT32_MAX / 8 &&
         padded / 16 <= INT32_MAX / 8;
}

template <typename scalar_t, int ACT_PLANES = 3, int TILE_ROWS = 16,
          bool NARROW_INDEX = false, bool TOKEN_PACKED = false>
static int launch_selected_dual_wmma_iu8_risk(
    const scalar_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    scalar_t* out,
    int* risk_count,
    int* risk_indices,
    int64_t max_risks,
    float risk_multiplier,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream, KTokenActivation* packed = nullptr,
    const int64_t* sorted_lanes = nullptr) {
  if constexpr (NARROW_INDEX) {
    static_assert(ACT_PLANES == 3 && TILE_ROWS == 16,
                  "narrow sibling is only qualified for the 3-plane16-row body");
    if (!q4_iu8_narrow_index_admissible(
            compact_rows, in_features, out_features_a, out_features_b,
            num_experts, wmma_total_rows) || max_risks > INT32_MAX / 4) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  }
  if (!valid_selected_dual_common(
          x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
          qweight_b, out, compact_rows, in_features, out_features_a,
          out_features_b, num_experts, wmma_total_rows, 64, TILE_ROWS)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if ((out_features_a % 128) != 0 || (out_features_b % 128) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if ((wmma_total_rows % TILE_ROWS) != 0) {
    // The tile map pads to a multiple of the tile height. A row count that is
    // only 16-aligned would truncate row_tiles and silently drop every row
    // past the last whole tile, so a mismatch is an error, not a shorter grid.
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (risk_count == nullptr || risk_indices == nullptr || max_risks < 0 ||
      max_risks > INT32_MAX || risk_multiplier < 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t out_features_total = out_features_a + out_features_b;
  const int64_t row_tiles = wmma_total_rows / TILE_ROWS;
  const dim3 block(q4_k_iu8_warps<TILE_ROWS>() * 32);
  const dim3 grid(
      static_cast<unsigned int>((out_features_total + 127) / 128),
      static_cast<unsigned int>(row_tiles));
  if constexpr (TOKEN_PACKED) {
    if (packed == nullptr || sorted_lanes == nullptr || compact_rows % 8 != 0 ||
        compact_rows > 32768 || in_features != 2048 || out_features_a != 512 ||
        out_features_b != 512 || num_experts != 256) {
      return static_cast<int>(hipErrorInvalidValue);
    }
    const int count = static_cast<int>((compact_rows / 8) * (2048 / 32));
    hipLaunchKernelGGL(gguf_k_pack_token_iu8, dim3((count + 127) / 128),
                       dim3(128), 0, stream, x, packed, count);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
  }
  using index_t = q4_iu8_index_t<NARROW_INDEX>;
  const auto launch = [&](auto word_packed) {
    hipLaunchKernelGGL(
        (gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_kernel<
            scalar_t, ACT_PLANES, TILE_ROWS, NARROW_INDEX, TOKEN_PACKED, decltype(word_packed)::value>),
        grid, block, 0, stream,
        x, packed, sorted_lanes, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
        qweight_b, out, risk_count, risk_indices,
        static_cast<index_t>(max_risks), risk_multiplier,
        static_cast<index_t>(compact_rows), static_cast<index_t>(in_features),
        static_cast<index_t>(out_features_a), static_cast<index_t>(out_features_b),
        static_cast<index_t>(num_experts), static_cast<index_t>(wmma_total_rows));
    return static_cast<int>(hipGetLastError());
  };
  if constexpr (TOKEN_PACKED) {
    // Block and row strides preserve word alignment in both weight banks.
    if (((reinterpret_cast<uintptr_t>(qweight_a) | reinterpret_cast<uintptr_t>(qweight_b)) & 3u) == 0) {
      return launch(std::true_type{});
    }
  }
  return launch(std::false_type{});
}

static int launch_selected_dual_sparse_exact_repair_bf16(
    const uint16_t* input,
    const int64_t* expert_start,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    const int* risk_count,
    const int* risk_indices,
    int64_t max_risks,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t grid_blocks,
    hipStream_t stream) {
  if (input == nullptr || expert_start == nullptr || qweight_a == nullptr ||
      qweight_b == nullptr || out == nullptr || risk_count == nullptr ||
      risk_indices == nullptr || max_risks < 0 || compact_rows <= 0 ||
      num_experts <= 0 || in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features_a <= 0 || out_features_b <= 0 || grid_blocks <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_sparse_exact_repair_bf16_kernel),
      dim3(static_cast<unsigned int>(grid_blocks)), dim3(128), 0, stream,
      input, expert_start, qweight_a, qweight_b, out, risk_count,
      risk_indices, max_risks, compact_rows, in_features, out_features_a,
      out_features_b, num_experts);
  return static_cast<int>(hipGetLastError());
}
}  // namespace

extern "C" int hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_bf16_bf16_out(
    const void* input,
    const void* expert_start,
    const void* qweight_a,
    const void* qweight_b,
    void* output_a,
    void* output_b,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    int64_t output_row_stride,
    int64_t expert_stride_rows,
    hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      (in_features % QK_K) || out_features <= 0 ||
      output_row_stride < 0 || expert_stride_rows < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int row_batch = 8;
  constexpr int threads = 128;
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel<row_batch, 1>),
      dim3(static_cast<uint32_t>(out_features), static_cast<uint32_t>(num_experts)),
      dim3(threads), 0, stream,
      static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start),
      static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b),
      static_cast<uint16_t*>(output_a), static_cast<uint16_t*>(output_b),
      compact_rows, num_experts, in_features, out_features,
      output_row_stride, expert_stride_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_bf16_bf16_out(
    const void* input,
    const void* expert_start,
    const void* qweight_a,
    const void* qweight_b,
    void* output_a,
    void* output_b,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      (in_features % QK_K) || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int row_batch = 8;
  constexpr int out_batch = 4;
  constexpr int threads = 128;
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel<row_batch, out_batch>),
      dim3(static_cast<uint32_t>((out_features + out_batch - 1) / out_batch),
           static_cast<uint32_t>(num_experts)),
      dim3(threads), 0, stream,
      static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start),
      static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b),
      static_cast<uint16_t*>(output_a), static_cast<uint16_t*>(output_b),
      compact_rows, num_experts, in_features, out_features, 0, 0);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out(
    const void* input,
    const void* expert_start,
    const void* qweight_a,
    const void* qweight_b,
    void* output_a,
    void* output_b,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      (in_features % QK_K) || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int row_batch = 8;
  constexpr int out_batch = 4;
  constexpr int expert_workers = 64;
  constexpr int threads = 128;
  const int64_t worker_count = num_experts < expert_workers ? num_experts : expert_workers;
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel<row_batch, out_batch, true>),
      dim3(static_cast<uint32_t>((out_features + out_batch - 1) / out_batch),
           static_cast<uint32_t>(worker_count)),
      dim3(threads), 0, stream,
      static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start),
      static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b),
      static_cast<uint16_t*>(output_a), static_cast<uint16_t*>(output_b),
      compact_rows, num_experts, in_features, out_features, 0, 0);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out(
    const void* input, const void* expert_start,
    const void* qweight_a, const void* qweight_b, void* output_a, void* output_b,
    int64_t compact_rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      in_features % QK_K || in_features > 4096 || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel<8, 4, true, true>),
      dim3(static_cast<uint32_t>((out_features + 3) / 4),
           static_cast<uint32_t>(num_experts < 64 ? num_experts : 64)),
      dim3(128), 0, stream, static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start), static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b), static_cast<uint16_t*>(output_a),
      static_cast<uint16_t*>(output_b), compact_rows, num_experts, in_features, out_features, 0, 0);
  return static_cast<int>(hipGetLastError());
}

// Q5_K's amortized dual owner: the same kernel and the same 128-thread tree per
// output, with each weight's fifth bit taken from the block's ``qh`` slab and the
// 176-byte superblock stride in place of Q4_K's 144. The grouped and selected
// families were measured bit-identical for Q8_0 at Gemma's down geometry (0 of
// 23068672 elements differ), so this is an exact owner for the two layers whose
// Q5_K experts otherwise fall back to the per-row selected GEMV.
extern "C" int hipengine_gguf_q5_k_selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out(
    const void* input, const void* expert_start,
    const void* qweight_a, const void* qweight_b, void* output_a, void* output_b,
    int64_t compact_rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t output_row_stride, int64_t expert_stride_rows,
    hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      in_features % QK_K || in_features > 4096 || out_features <= 0 ||
      output_row_stride < 0 || expert_stride_rows < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel<8, 4, true, true, true, true>),
      dim3(static_cast<uint32_t>((out_features + 3) / 4),
           static_cast<uint32_t>(num_experts)),
      dim3(128), 0, stream, static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start), static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b), static_cast<uint16_t*>(output_a),
      static_cast<uint16_t*>(output_b), compact_rows, num_experts, in_features,
      out_features, output_row_stride, expert_stride_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_amortized_bundle_bf16_bf16_out(
    const void* input, const void* expert_start,
    const void* qweight_a, const void* qweight_b, void* output_a, void* output_b,
    int64_t compact_rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, int64_t output_row_stride, int64_t expert_stride_rows,
    hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      in_features % QK_K || in_features > 4096 || out_features <= 0 ||
      output_row_stride < 0 || expert_stride_rows < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Four output columns per CTA, so the input row batch is loaded once per
  // k-block and reused four times instead of once per column. Wider blocks were
  // measured and rejected: <4, 8> and <8, 8> both halve the input traffic this
  // amortizes and both run slower (11756 us and 14971 us against 7742 us), the
  // first at an identical 64-float accumulator footprint. Input traffic is
  // therefore not the binding constraint here; the nest is latency/issue-bound.
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel<8, 4, true, true, true>),
      dim3(static_cast<uint32_t>((out_features + 3) / 4),
           static_cast<uint32_t>(num_experts)),
      dim3(128), 0, stream, static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start), static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b), static_cast<uint16_t*>(output_a),
      static_cast<uint16_t*>(output_b), compact_rows, num_experts, in_features,
      out_features, output_row_stride, expert_stride_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_grouped_pair2_bf16_bf16_out(
    const void* input, const void* expert_start,
    const void* qweight_a, const void* qweight_b, void* output_a, void* output_b,
    int64_t compact_rows, int64_t num_experts, int64_t in_features,
    int64_t out_features, hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      in_features % QK_K || in_features > 4096 || out_features <= 0)
    return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(gguf_q4_k_selected_dual_grouped_pair2_bf16_kernel,
      dim3(static_cast<uint32_t>((out_features + 3) / 4),
           static_cast<uint32_t>(num_experts < 64 ? num_experts : 64)),
      dim3(128), 0, stream, static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start), static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b), static_cast<uint16_t*>(output_a),
      static_cast<uint16_t*>(output_b), compact_rows, num_experts, in_features, out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_m1_bf16_bf16_out(
    const void* input,
    const void* expert_start,
    const void* qweight_a,
    const void* qweight_b,
    void* output_a,
    void* output_b,
    int64_t compact_rows,
    int64_t num_experts,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  // PF-3 M1 candidate: identical template, grid, and 128-thread strict
  // reduction tree as the production expertgrid64 owner, instantiated with
  // PAIR_BLOCK_WEIGHTS=false. The per-thread column order (column = tid,
  // stride 128) and the direct gguf_q4_k_weight fp32 dequant match the
  // owner's PAIR=true math bit-for-bit; only the shared-metadata predecode
  // phase and its __syncthreads barrier are removed from the schedule.
  if (!input || !expert_start || !qweight_a || !qweight_b || !output_a ||
      !output_b || compact_rows <= 0 || num_experts <= 0 || in_features <= 0 ||
      (in_features % QK_K) || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int row_batch = 8;
  constexpr int out_batch = 4;
  constexpr int expert_workers = 64;
  constexpr int threads = 128;
  const int64_t worker_count = num_experts < expert_workers ? num_experts : expert_workers;
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_grouped_rowbatch_bf16_kernel<row_batch, out_batch, false>),
      dim3(static_cast<uint32_t>((out_features + out_batch - 1) / out_batch),
           static_cast<uint32_t>(worker_count)),
      dim3(threads), 0, stream,
      static_cast<const uint16_t*>(input),
      static_cast<const int64_t*>(expert_start),
      static_cast<const uint8_t*>(qweight_a),
      static_cast<const uint8_t*>(qweight_b),
      static_cast<uint16_t*>(output_a), static_cast<uint16_t*>(output_b),
      compact_rows, num_experts, in_features, out_features, 0, 0);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t expert_stride_rows,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_selected_dual<uint16_t>(
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows,
      expert_stride_rows,
      tile_m,
      tile_n,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_comp_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t expert_stride_rows,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_selected_dual<uint16_t, true>(
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows,
      expert_stride_rows,
      tile_m,
      tile_n,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_fp16_fp16_out(
    const half_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    half_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t expert_stride_rows,
    int64_t tile_m,
    int64_t tile_n,
    hipStream_t stream) {
  return launch_selected_dual<half_t>(
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows,
      expert_stride_rows,
      tile_m,
      tile_n,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t hot_threshold,
    hipStream_t stream) {
  return launch_selected_dual_hot_fulltile32_tailcold16<uint16_t>(
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows,
      hot_threshold,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_fp16_fp16_out(
    const half_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    half_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    int64_t hot_threshold,
    hipStream_t stream) {
  return launch_selected_dual_hot_fulltile32_tailcold16<half_t>(
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows,
      hot_threshold,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    const half_t* sidemeta_a,
    const half_t* sidemeta_b,
    uint16_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  return launch_selected_dual_sidemeta32<uint16_t>(
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      sidemeta_a,
      sidemeta_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_fp16_fp16_out(
    const half_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    const half_t* sidemeta_a,
    const half_t* sidemeta_b,
    half_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  return launch_selected_dual_sidemeta32<half_t>(
      x,
      expert_start_compact,
      expert_start_wmma,
      tile_expert,
      qweight_a,
      qweight_b,
      sidemeta_a,
      sidemeta_b,
      out,
      compact_rows,
      in_features,
      out_features_a,
      out_features_b,
      num_experts,
      wmma_total_rows,
      stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  return launch_selected_dual_wmma_iu8<uint16_t>(
      x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
      qweight_b, out, compact_rows, in_features, out_features_a,
      out_features_b, num_experts, wmma_total_rows, stream);
}

// Risk-collecting iu8-WMMA selected dual prefill. The output published for
// every non-queued element is identical to the plain iu8 kernel; at-risk
// elements (BF16 rounding boundary within risk_multiplier *
// (|kahan_err| + FLT_EPSILON * sum|term|)) are queued by linear output
// index for the sparse exact repair pass. The caller must zero risk_count
// before each launch.
extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int* risk_count,
    int* risk_indices,
    int64_t max_risks,
    float risk_multiplier,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  return launch_selected_dual_wmma_iu8_risk<uint16_t>(
      x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
      qweight_b, out, risk_count, risk_indices, max_risks, risk_multiplier,
      compact_rows, in_features, out_features_a, out_features_b, num_experts,
      wmma_total_rows, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_token_packed_bf16(
    const uint16_t* x, const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma, const int64_t* tile_expert,
    const uint8_t* qweight_a, const uint8_t* qweight_b, uint16_t* out,
    int* risk_count, int* risk_indices, int64_t max_risks, float risk_multiplier,
    int64_t compact_rows, int64_t in_features, int64_t out_features_a,
    int64_t out_features_b, int64_t num_experts, int64_t wmma_total_rows,
    hipStream_t stream, void* workspace, const int64_t* sorted_lanes) {
  return launch_selected_dual_wmma_iu8_risk<uint16_t, 3, 16, false, true>(
      x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
      qweight_b, out, risk_count, risk_indices, max_risks, risk_multiplier,
      compact_rows, in_features, out_features_a, out_features_b, num_experts,
      wmma_total_rows, stream, static_cast<KTokenActivation*>(workspace), sorted_lanes);
}

// Diagnostic checked-index sibling. No production selector points here.
extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_narrow_prefill_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int* risk_count,
    int* risk_indices,
    int64_t max_risks,
    float risk_multiplier,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  return launch_selected_dual_wmma_iu8_risk<uint16_t, 3, 16, true>(
      x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
      qweight_b, out, risk_count, risk_indices, max_risks, risk_multiplier,
      compact_rows, in_features, out_features_a, out_features_b, num_experts,
      wmma_total_rows, stream);
}

// 32-row M tile: same kernel, same arithmetic, one weight read per 32 rows
// instead of per 16. The routed-MoE main kernel is bound by expert-weight
// traffic (sum over experts of ceil(rows/16) tiles x 1.843 MB per gate/up
// launch, measured at a constant 104-126 GB/s), so doubling the tile height
// halves the tiles whenever an expert holds 16 or fewer rows per tile. Each
// output row's K-loop order, iu8 planes, Kahan accumulation and risk bound are
// unchanged, so the result is bit-identical to the 16-row owner; the tile map
// must be a 32-row one (hipengine_qwen35_moe_mmq32_tile_map).
extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int* risk_count,
    int* risk_indices,
    int64_t max_risks,
    float risk_multiplier,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  return launch_selected_dual_wmma_iu8_risk<uint16_t, 3, 32>(
      x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
      qweight_b, out, risk_count, risk_indices, max_risks, risk_multiplier,
      compact_rows, in_features, out_features_a, out_features_b, num_experts,
      wmma_total_rows, stream);
}

// #29 R13 plane-count screen: two-plane iu8 risk chain (same kernel,
// same risk criterion and repair path - more rows flagged, fewer WMMA
// passes).
extern "C" int hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_p2_prefill_bf16_bf16_out(
    const uint16_t* x,
    const int64_t* expert_start_compact,
    const int64_t* expert_start_wmma,
    const int64_t* tile_expert,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    int* risk_count,
    int* risk_indices,
    int64_t max_risks,
    float risk_multiplier,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t wmma_total_rows,
    hipStream_t stream) {
  return launch_selected_dual_wmma_iu8_risk<uint16_t, 2>(
      x, expert_start_compact, expert_start_wmma, tile_expert, qweight_a,
      qweight_b, out, risk_count, risk_indices, max_risks, risk_multiplier,
      compact_rows, in_features, out_features_a, out_features_b, num_experts,
      wmma_total_rows, stream);
}

// Sparse exact repair for at-risk iu8-WMMA selected dual outputs. Each
// queued index is recomputed with the grouped pair2 parent's exact
// arithmetic and reduction tree, overwriting the published BF16 value.
extern "C" int hipengine_gguf_q4_k_selected_dual_sparse_exact_repair_bf16(
    const uint16_t* input,
    const int64_t* expert_start,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    const int* risk_count,
    const int* risk_indices,
    int64_t max_risks,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t grid_blocks,
    hipStream_t stream) {
  return launch_selected_dual_sparse_exact_repair_bf16(
      input, expert_start, qweight_a, qweight_b, out, risk_count,
      risk_indices, max_risks, compact_rows, in_features, out_features_a,
      out_features_b, num_experts, grid_blocks, stream);
}

extern "C" int hipengine_gguf_q4_k_selected_dual_sparse_exact_repair_k2048_wave32_bf16(
    const uint16_t* input,
    const int64_t* expert_start,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    const int* risk_count,
    const int* risk_indices,
    int64_t max_risks,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    int64_t grid_blocks,
    hipStream_t stream) {
  if (!input || !expert_start || !qweight_a || !qweight_b || !out || !risk_count || !risk_indices ||
      compact_rows <= 0 || compact_rows > 32768 || in_features != 2048 ||
      out_features_a != 512 || out_features_b != 512 || num_experts != 256 ||
      max_risks < 0 || max_risks > compact_rows * 1024 || grid_blocks <= 0 ||
      grid_blocks > (INT32_MAX - 32768 * 1024) / 4) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(gguf_q4_k_sparse_exact_repair_wave32_kernel,
      dim3(static_cast<unsigned int>(grid_blocks * 4)), dim3(32), 0, stream,
      input, expert_start, qweight_a, qweight_b, out, risk_count, risk_indices,
      static_cast<int>(max_risks), static_cast<int>(compact_rows));
  return static_cast<int>(hipGetLastError());
}

// Row-bucketed exact repair: fold the flat risk queue into a per-row column
// bitmap, then repair each row with one LDS-staged activation row. Same
// arithmetic as ``..._sparse_exact_repair_bf16``, less DRAM traffic.
extern "C" int hipengine_gguf_q4_k_selected_dual_risk_bitmap(
    const int* risk_count,
    const int* risk_indices,
    unsigned int* row_bits,
    int64_t max_risks,
    int64_t compact_rows,
    int64_t out_features_total,
    int64_t grid_blocks,
    hipStream_t stream) {
  if (risk_count == nullptr || risk_indices == nullptr || row_bits == nullptr ||
      max_risks < 0 || compact_rows <= 0 || out_features_total <= 0 ||
      grid_blocks <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const dim3 block(threads);
  const dim3 grid(static_cast<unsigned int>(grid_blocks));
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_risk_bitmap_kernel),
      grid, block, 0, stream,
      risk_count, risk_indices, row_bits, max_risks, out_features_total);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_q4_k_selected_dual_row_bitmap_repair_bf16(
    const uint16_t* input,
    const int64_t* expert_start,
    const uint8_t* qweight_a,
    const uint8_t* qweight_b,
    uint16_t* out,
    const unsigned int* row_bits,
    int64_t compact_rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t num_experts,
    hipStream_t stream) {
  if (input == nullptr || expert_start == nullptr || qweight_a == nullptr ||
      qweight_b == nullptr || out == nullptr || row_bits == nullptr ||
      compact_rows <= 0 || in_features <= 0 || (in_features % QK_K) != 0 ||
      out_features_a <= 0 || out_features_b <= 0 || num_experts <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const size_t shared_bytes =
      static_cast<size_t>(in_features) * sizeof(float);
  hipLaunchKernelGGL(
      (gguf_q4_k_selected_dual_row_bitmap_repair_bf16_kernel),
      dim3(static_cast<unsigned int>(compact_rows)), dim3(128), shared_bytes,
      stream, input, expert_start, qweight_a, qweight_b, out, row_bits,
      compact_rows, in_features, out_features_a, out_features_b, num_experts);
  return static_cast<int>(hipGetLastError());
}
