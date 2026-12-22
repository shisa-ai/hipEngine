// Ported from nano-vllm-amd/csrc/amd/qwen35_expert.hip @ 59195ed.
// Qwen3.5 paged full-attention context-tensor decode body is preserved; public wrapper uses hipEngine KVLiveSpans.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>

typedef uint32_t uint32x4 __attribute__((ext_vector_type(4)));
using half_t = _Float16;

namespace {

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

__device__ inline float sigmoid_f32(float value) {
  return 1.0f / (1.0f + expf(-value));
}

__device__ inline float softplus_f32(float value) {
  return value > 20.0f ? value : log1pf(expf(value));
}

template <typename scalar_t>
__device__ inline float scalar_to_float_qwen35(scalar_t value) {
  return static_cast<float>(value);
}

__device__ inline float normalized_hadamard_group32(float value) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float peer = __shfl_xor(value, mask, 32);
    value = (lane & mask) ? (peer - value) : (value + peer);
  }
  return value * 0.1767766952966369f;
}

__device__ __forceinline__ void qwen35_full_attn_decode_impl(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    int64_t context_len,
    int64_t score_capacity,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    float* shared) {
  if (context_len <= 0 || context_len > score_capacity) {
    return;
  }
  float* scores = shared;
  float* partial = scores + score_capacity;
  const int64_t q_head = blockIdx.x;
  if (q_head >= num_q_heads) {
    return;
  }
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const int64_t q_offset = q_head * head_dim;

  float local_max = -3.4028234663852886e38f;
  for (int64_t token = threadIdx.x; token < context_len; token += blockDim.x) {
    float acc = 0.0f;
    const int64_t k_offset = (token * num_kv_heads + kv_head) * head_dim;
    for (int64_t dim = 0; dim < head_dim; ++dim) {
      acc += query[q_offset + dim] * bf16_bits_to_float(key_cache[k_offset + dim]);
    }
    const float score = acc * scale;
    scores[token] = score;
    local_max = fmaxf(local_max, score);
  }
  partial[threadIdx.x] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = partial[0];
  // barrier before reusing partial: every thread must have read the
  // pass-1 row max before any thread overwrites partial with its
  // partial exponential sum.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t token = threadIdx.x; token < context_len; token += blockDim.x) {
    local_sum += expf(scores[token] - max_score);
  }
  partial[threadIdx.x] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_denom = 1.0f / fmaxf(partial[0], 1.0e-20f);

  for (int64_t token = threadIdx.x; token < context_len; token += blockDim.x) {
    scores[token] = expf(scores[token] - max_score) * inv_denom;
  }
  __syncthreads();

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < context_len; ++token) {
      const int64_t v_offset = (token * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[token] * bf16_bits_to_float(value_cache[v_offset]);
    }
    out[q_offset + dim] = acc;
  }
}

__global__ void qwen35_full_attn_decode_context_tensor_kernel(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int64_t* context_len_ptr,
    int64_t max_context_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale) {
  extern __shared__ float shared[];
  qwen35_full_attn_decode_impl(
      query,
      key_cache,
      value_cache,
      out,
      context_len_ptr[0],
      max_context_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale,
      shared);
}

// Packed dot product for paged attention key cache.
// Loads 8 bf16 values at a time via 128-bit vector loads (v_load_dwordx4).
// Requires head_dim divisible by 8 and k_offset aligned to 16 bytes.
__device__ __forceinline__ float paged_key_dot_vec8(
    const float* __restrict__ q_shared,
    const uint16_t* __restrict__ key_cache,
    int64_t k_offset,
    int64_t head_dim) {
  float acc = 0.0f;
  const uint32x4* k_vec = reinterpret_cast<const uint32x4*>(key_cache + k_offset);
  const int64_t vec_iters = head_dim >> 3;  // head_dim / 8
  for (int64_t i = 0; i < vec_iters; ++i) {
    const uint32x4 packed = k_vec[i];
    const int64_t dim_base = i << 3;  // i * 8
    // Each uint32 holds 2 bf16 values (lo + hi).
    acc += q_shared[dim_base + 0] * bf16_bits_to_float(static_cast<uint16_t>(packed[0] & 0xFFFFu));
    acc += q_shared[dim_base + 1] * bf16_bits_to_float(static_cast<uint16_t>(packed[0] >> 16));
    acc += q_shared[dim_base + 2] * bf16_bits_to_float(static_cast<uint16_t>(packed[1] & 0xFFFFu));
    acc += q_shared[dim_base + 3] * bf16_bits_to_float(static_cast<uint16_t>(packed[1] >> 16));
    acc += q_shared[dim_base + 4] * bf16_bits_to_float(static_cast<uint16_t>(packed[2] & 0xFFFFu));
    acc += q_shared[dim_base + 5] * bf16_bits_to_float(static_cast<uint16_t>(packed[2] >> 16));
    acc += q_shared[dim_base + 6] * bf16_bits_to_float(static_cast<uint16_t>(packed[3] & 0xFFFFu));
    acc += q_shared[dim_base + 7] * bf16_bits_to_float(static_cast<uint16_t>(packed[3] >> 16));
  }
  return acc;
}

__global__ void qwen35_paged_full_attn_decode_context_tensor_kernel(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const int32_t* block_table,
    const int64_t* context_len_ptr,
    float* out,
    int64_t max_context_len,
    int64_t block_size,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale) {
  const int64_t context_len = context_len_ptr[0];
  if (context_len <= 0 || context_len > max_context_len) {
    return;
  }
  extern __shared__ float shared[];
  float* scores = shared;
  float* warp_buf = scores + context_len;
  const int num_warps = blockDim.x / warpSize;
  float* q_shared = warp_buf + num_warps;
  const int64_t q_head = blockIdx.x;
  if (q_head >= num_q_heads) {
    return;
  }
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const int64_t q_offset = q_head * head_dim;
  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    q_shared[dim] = query[q_offset + dim];
  }
  __syncthreads();

  // Warp-per-token cooperative dot product. Derive the number of logical
  // warps from the compiled warpSize instead of assuming a fixed wave width.
  float local_max = -3.4028234663852886e38f;
  for (int64_t token = warp_id; token < context_len; token += num_warps) {
    const int64_t logical_block = token >> 8;
    const int64_t block_offset = token & 255;
    const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
    const int64_t token_offset = (physical_block << 8) + block_offset;
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc = 0.0f;
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      acc += q_shared[dim + 0] * bf16_bits_to_float(key_cache[k_offset + dim + 0]);
      acc += q_shared[dim + 1] * bf16_bits_to_float(key_cache[k_offset + dim + 1]);
      acc += q_shared[dim + 2] * bf16_bits_to_float(key_cache[k_offset + dim + 2]);
      acc += q_shared[dim + 3] * bf16_bits_to_float(key_cache[k_offset + dim + 3]);
    }
    // Warp shuffle reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
      acc += __shfl_down(acc, offset);
    }
    if (lane_id == 0) {
      const float score = acc * scale;
      scores[token] = score;
      local_max = fmaxf(local_max, score);
    }
  }
  // Warp-level max reduction
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    float other = __shfl_down(local_max, offset);
    local_max = fmaxf(local_max, other);
  }
  if (lane_id == 0) {
    warp_buf[warp_id] = local_max;
  }
  __syncthreads();
  // Cross-warp max (serial, negligible). Publish through shared memory so every
  // lane-0 softmax writer uses the same global max, not its private warp_buf[0].
  if (threadIdx.x == 0) {
    float max_score = warp_buf[0];
    for (int i = 1; i < num_warps; ++i) {
      max_score = fmaxf(max_score, warp_buf[i]);
    }
    warp_buf[0] = max_score;
  }
  __syncthreads();
  const float max_score = warp_buf[0];
  // Every warp must read the row max before warp 0 reuses warp_buf[0] for its
  // partial exponential sum.
  __syncthreads();

  // Softmax sum - same warp-per-token pattern
  float local_sum = 0.0f;
  for (int64_t token = warp_id; token < context_len; token += num_warps) {
    if (lane_id == 0) {
      const float val = expf(scores[token] - max_score);
      scores[token] = val;
      local_sum += val;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    local_sum += __shfl_down(local_sum, offset);
  }
  if (lane_id == 0) {
    warp_buf[warp_id] = local_sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total_sum = warp_buf[0];
    for (int i = 1; i < num_warps; ++i) {
      total_sum += warp_buf[i];
    }
    warp_buf[0] = 1.0f / fmaxf(total_sum, 1.0e-20f);
  }
  __syncthreads();
  const float inv_denom = warp_buf[0];

  for (int64_t token = warp_id; token < context_len; token += num_warps) {
    if (lane_id == 0) {
      scores[token] *= inv_denom;
    }
  }
  __syncthreads();

  // Value cache weighted sum - keep existing pattern (already coalesced)
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < context_len; ++token) {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      const int64_t v_offset = (((physical_block << 8) + block_offset) * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[token] * bf16_bits_to_float(value_cache[v_offset]);
    }
    out[q_offset + dim] = acc;
  }
}


__global__ void qwen35_full_attn_gate_mul_bf16_kernel(
    const float* attn,
    const uint16_t* gate,
    uint16_t* out,
    int64_t total) {
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const float gated = attn[idx] * sigmoid_f32(bf16_bits_to_float(gate[idx]));
    out[idx] = float_to_bf16_bits(gated);
  }
}

__global__ void qwen35_full_attn_gate_mul_fp16_kernel(
    const float* attn,
    const half_t* gate,
    half_t* out,
    int64_t total) {
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const float gated = attn[idx] * sigmoid_f32(static_cast<float>(gate[idx]));
    out[idx] = static_cast<half_t>(gated);
  }
}

// The gfx1151 fixed-256 route precomputes each token's physical KV element
// offset once in shared memory and assigns adjacent value dimensions to each
// active thread. The generic route keeps its existing dynamic launch geometry,
// inline addressing, and one value dimension per thread.
template <
    bool PRECOMPUTE_TOKEN_OFFSETS,
    int VALUE_VECTOR = 1,
    bool SHARED_BLOCK_TABLE = false,
    typename OffsetT = int64_t,
    int QK_TOKENS = 1>
__global__ void qwen35_paged_full_attn_decode_context_tensor_batch_kernel(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const int32_t* block_table,
    const int64_t* context_len_ptr,
    float* out,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  if (row >= rows) {
    return;
  }
  const int64_t context_len = context_len_ptr[row];
  if (context_len <= 0 || context_len > max_context_len) {
    return;
  }
  extern __shared__ float shared[];
  float* scores = shared;
  float* warp_buf = scores + context_len;
  const int num_warps = blockDim.x / warpSize;
  float* q_shared = warp_buf + num_warps;
  // For c=2 long-context Qwen decode, the 1024-thread launch would otherwise
  // leave most threads idle while one thread per dim scans all values.
  // Keep tiny primitive fixtures on the exact c1-style accumulation order.
  const int raw_value_groups = (head_dim >= 128 && context_len >= 128) ? static_cast<int>(blockDim.x / static_cast<unsigned int>(head_dim)) : 0;
  const int value_groups = (blockDim.x >= 512 && raw_value_groups > 1) ? raw_value_groups : 1;
  float* value_partials = q_shared + head_dim;
  const uintptr_t offset_align_mask = alignof(OffsetT) - 1;
  const uintptr_t token_offset_base =
      (reinterpret_cast<uintptr_t>(
           value_partials + static_cast<int64_t>(value_groups) * head_dim) +
       offset_align_mask) &
      ~offset_align_mask;
  OffsetT* token_offsets = reinterpret_cast<OffsetT*>(token_offset_base);
  const int64_t q_head = blockIdx.x;
  if (q_head >= num_q_heads) {
    return;
  }
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const int64_t q_offset = (row * num_q_heads + q_head) * head_dim;
  const int32_t* row_block_table =
      block_table + (SHARED_BLOCK_TABLE ? 0 : row * block_table_len);
  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    q_shared[dim] = query[q_offset + dim];
  }
  if constexpr (PRECOMPUTE_TOKEN_OFFSETS) {
    // One entry per token. The table is deliberately not compressed to one entry
    // per block: rebuilding an address from an incrementally tracked (block,
    // offset) pair puts the address on a serial recurrence that every load
    // depends on, and measured 1.41x slower even with twice the occupancy. See
    // the campaign worklog entry and docs/REFACTOR.md.
    for (int64_t token = threadIdx.x; token < context_len; token += blockDim.x) {
      const int64_t logical_block = token / block_size;
      const int64_t block_offset = token - logical_block * block_size;
      const int64_t physical_block =
          static_cast<int64_t>(row_block_table[logical_block]);
      token_offsets[token] = static_cast<OffsetT>(
          (physical_block * block_size + block_offset) * num_kv_heads * head_dim);
    }
  }
  __syncthreads();

  // Single source of truth for a token's physical KV element offset. The
  // precompute route reads the shared table; the generic route rebuilds the
  // address inline. Both routes must agree exactly.
  const auto token_offset_of = [&](int64_t token) -> int64_t {
    if constexpr (PRECOMPUTE_TOKEN_OFFSETS) {
      return static_cast<int64_t>(token_offsets[token]);
    } else {
      const int64_t logical_block = token / block_size;
      const int64_t block_offset = token - logical_block * block_size;
      const int64_t physical_block =
          static_cast<int64_t>(row_block_table[logical_block]);
      return (physical_block * block_size + block_offset) * num_kv_heads * head_dim;
    }
  };

  float local_max = -3.4028234663852886e38f;
  if constexpr (QK_TOKENS >= 2) {
    // Score QK_TOKENS tokens per iteration so the dot-product and shuffle chains
    // have that many independent chains to overlap. Each token keeps its original
    // arithmetic: same dimension order, same reduction tree, and the per-warp max
    // fold stays order-independent. The exp/sum pass keeps its own token-to-warp
    // map, so the denominator is unchanged and the result stays byte-identical.
    constexpr int QK_N = QK_TOKENS;
    static_assert(QK_N == 2 || QK_N == 4, "QK_TOKENS supports 2 or 4");
    const int64_t qk_stride = static_cast<int64_t>(num_warps) * QK_N;
    const int64_t token_first = static_cast<int64_t>(warp_id) * QK_N;
    for (int64_t token = token_first; token < context_len; token += qk_stride) {
      int64_t k_offset[QK_N];
#pragma unroll
      for (int i = 0; i < QK_N; ++i) {
        // Tokens past the end still address a live cache line so the read is in
        // bounds; the lane discards their scores below.
        const int64_t t = ((token + i) < context_len) ? (token + i) : token;
        k_offset[i] = token_offset_of(t) + kv_head * head_dim;
      }
      float acc[QK_N];
#pragma unroll
      for (int i = 0; i < QK_N; ++i) {
        acc[i] = 0.0f;
      }
      for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
#pragma unroll
        for (int i = 0; i < QK_N; ++i) {
          acc[i] += q_shared[dim + 0] * bf16_bits_to_float(key_cache[k_offset[i] + dim + 0]);
          acc[i] += q_shared[dim + 1] * bf16_bits_to_float(key_cache[k_offset[i] + dim + 1]);
          acc[i] += q_shared[dim + 2] * bf16_bits_to_float(key_cache[k_offset[i] + dim + 2]);
          acc[i] += q_shared[dim + 3] * bf16_bits_to_float(key_cache[k_offset[i] + dim + 3]);
        }
      }
      for (int offset = warpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int i = 0; i < QK_N; ++i) {
          acc[i] += __shfl_down(acc[i], offset);
        }
      }
      if (lane_id == 0) {
#pragma unroll
        for (int i = 0; i < QK_N; ++i) {
          if ((token + i) < context_len) {
            const float score = acc[i] * scale;
            scores[token + i] = score;
            local_max = fmaxf(local_max, score);
          }
        }
      }
    }
  } else {
    for (int64_t token = warp_id; token < context_len; token += num_warps) {
      const int64_t k_offset = token_offset_of(token) + kv_head * head_dim;
      float acc = 0.0f;
      for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
        acc += q_shared[dim + 0] * bf16_bits_to_float(key_cache[k_offset + dim + 0]);
        acc += q_shared[dim + 1] * bf16_bits_to_float(key_cache[k_offset + dim + 1]);
        acc += q_shared[dim + 2] * bf16_bits_to_float(key_cache[k_offset + dim + 2]);
        acc += q_shared[dim + 3] * bf16_bits_to_float(key_cache[k_offset + dim + 3]);
      }
      for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        acc += __shfl_down(acc, offset);
      }
      if (lane_id == 0) {
        const float score = acc * scale;
        scores[token] = score;
        local_max = fmaxf(local_max, score);
      }
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    float other = __shfl_down(local_max, offset);
    local_max = fmaxf(local_max, other);
  }
  if (lane_id == 0) {
    warp_buf[warp_id] = local_max;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float max_score = warp_buf[0];
    for (int i = 1; i < num_warps; ++i) {
      max_score = fmaxf(max_score, warp_buf[i]);
    }
    warp_buf[0] = max_score;
  }
  __syncthreads();
  const float max_score = warp_buf[0];
  // Every warp must read the row max before warp 0 reuses warp_buf[0] for its
  // partial exponential sum.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t token = warp_id; token < context_len; token += num_warps) {
    if (lane_id == 0) {
      const float val = expf(scores[token] - max_score);
      scores[token] = val;
      local_sum += val;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    local_sum += __shfl_down(local_sum, offset);
  }
  if (lane_id == 0) {
    warp_buf[warp_id] = local_sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total_sum = warp_buf[0];
    for (int i = 1; i < num_warps; ++i) {
      total_sum += warp_buf[i];
    }
    warp_buf[0] = 1.0f / fmaxf(total_sum, 1.0e-20f);
  }
  __syncthreads();
  const float inv_denom = warp_buf[0];

  if (value_groups == 1) {
    for (int64_t token = warp_id; token < context_len; token += num_warps) {
      if (lane_id == 0) {
        scores[token] *= inv_denom;
      }
    }
    __syncthreads();
  }

  if (value_groups > 1) {
    const int64_t value_thread_count = static_cast<int64_t>(value_groups) * head_dim;
    if (static_cast<int64_t>(threadIdx.x) < value_thread_count) {
      const int64_t dim = static_cast<int64_t>(threadIdx.x) % head_dim;
      const int group = static_cast<int>(static_cast<int64_t>(threadIdx.x) / head_dim);
      float acc = 0.0f;
      for (int64_t token = group; token < context_len; token += value_groups) {
        const int64_t token_offset = token_offset_of(token);
        const int64_t v_offset = token_offset + kv_head * head_dim + dim;
        acc += (scores[token] * inv_denom) * bf16_bits_to_float(value_cache[v_offset]);
      }
      value_partials[static_cast<int64_t>(group) * head_dim + dim] = acc;
    }
    __syncthreads();
    if (threadIdx.x < head_dim) {
      float acc = 0.0f;
      for (int group = 0; group < value_groups; ++group) {
        acc += value_partials[static_cast<int64_t>(group) * head_dim + threadIdx.x];
      }
      out[q_offset + threadIdx.x] = acc;
    }
  } else {
    for (int64_t dim_base = static_cast<int64_t>(threadIdx.x) * VALUE_VECTOR;
         dim_base < head_dim;
         dim_base += static_cast<int64_t>(blockDim.x) * VALUE_VECTOR) {
      float acc[VALUE_VECTOR] = {};
      for (int64_t token = 0; token < context_len; ++token) {
        const int64_t token_offset = token_offset_of(token);
        const int64_t v_offset = token_offset + kv_head * head_dim + dim_base;
#pragma unroll
        for (int i = 0; i < VALUE_VECTOR; ++i) {
          acc[i] += scores[token] * bf16_bits_to_float(value_cache[v_offset + i]);
        }
      }
#pragma unroll
      for (int i = 0; i < VALUE_VECTOR; ++i) {
        out[q_offset + dim_base + i] = acc[i];
      }
    }
  }
}

__global__ void qwen35_paged_full_attn_decode_context_tensor_batch_c1_exact_kernel(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const int32_t* block_table,
    const int64_t* context_len_ptr,
    float* out,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  if (row >= rows) {
    return;
  }
  const int64_t context_len = context_len_ptr[row];
  if (context_len <= 0 || context_len > max_context_len) {
    return;
  }

  extern __shared__ float shared[];
  float* scores = shared;
  // Match qwen35_full_attn_decode_impl exactly: its reduction scratch begins
  // after score_capacity, not after the row's live context length.
  float* partial = scores + max_context_len;
  const int64_t q_head = blockIdx.x;
  if (q_head >= num_q_heads) {
    return;
  }
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const int64_t q_offset = (row * num_q_heads + q_head) * head_dim;

  float local_max = -3.4028234663852886e38f;
  for (int64_t token = threadIdx.x; token < context_len; token += blockDim.x) {
    const int64_t logical_block = token / block_size;
    const int64_t block_offset = token - logical_block * block_size;
    const int64_t physical_block = static_cast<int64_t>(block_table[row * block_table_len + logical_block]);
    const int64_t token_offset = physical_block * block_size + block_offset;
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc = 0.0f;
    for (int64_t dim = 0; dim < head_dim; ++dim) {
      acc += query[q_offset + dim] * bf16_bits_to_float(key_cache[k_offset + dim]);
    }
    const float score = acc * scale;
    scores[token] = score;
    local_max = fmaxf(local_max, score);
  }
  partial[threadIdx.x] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = partial[0];
  // barrier before reusing partial: every thread must have read the
  // pass-1 row max before any thread overwrites partial with its
  // partial exponential sum.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t token = threadIdx.x; token < context_len; token += blockDim.x) {
    local_sum += expf(scores[token] - max_score);
  }
  partial[threadIdx.x] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_denom = 1.0f / fmaxf(partial[0], 1.0e-20f);

  for (int64_t token = threadIdx.x; token < context_len; token += blockDim.x) {
    scores[token] = expf(scores[token] - max_score) * inv_denom;
  }
  __syncthreads();

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < context_len; ++token) {
      const int64_t logical_block = token / block_size;
      const int64_t block_offset = token - logical_block * block_size;
      const int64_t physical_block = static_cast<int64_t>(block_table[row * block_table_len + logical_block]);
      const int64_t token_offset = physical_block * block_size + block_offset;
      const int64_t v_offset = (token_offset * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[token] * bf16_bits_to_float(value_cache[v_offset]);
    }
    out[q_offset + dim] = acc;
  }
}


__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_kernel(
    const float* __restrict__ query,         // [1, num_q_heads, head_dim]
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ context_len_ptr,  // device scalar
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    float scale) {
  const int64_t q_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  if (q_head >= num_q_heads || split_idx >= num_splits) {
    return;
  }

  const int64_t context_len = *context_len_ptr;
  const int64_t token_start = split_idx * chunk_size;
  const int64_t kv_head = (q_head * num_kv_heads) / num_q_heads;
  const int64_t q_offset = q_head * head_dim;
  const int64_t partial_idx = q_head * num_splits + split_idx;

  if (token_start >= context_len) {
    if (threadIdx.x == 0) {
      partial_m[partial_idx] = -3.4028234663852886e38f;
      partial_l[partial_idx] = 0.0f;
    }
    if (static_cast<int64_t>(threadIdx.x) < head_dim) {
      partial_out[partial_idx * head_dim + threadIdx.x] = 0.0f;
    }
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;
  float* partial = scores + chunk_size;
  float* q_shared = partial + blockDim.x;

  for (int64_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    q_shared[i] = query[q_offset + i];
  }
  __syncthreads();

  float local_max = -3.4028234663852886e38f;
  for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
    const int64_t token = token_start + lt;
    const int64_t logical_block = token / block_size;
    const int64_t block_offset = token - logical_block * block_size;
    const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
    const int64_t token_offset = physical_block * block_size + block_offset;
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    const float acc = paged_key_dot_vec8(q_shared, key_cache, k_offset, head_dim);
    const float score = acc * scale;
    scores[lt] = score;
    local_max = fmaxf(local_max, score);
  }
  partial[threadIdx.x] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float chunk_max = partial[0];
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
    const float e = expf(scores[lt] - chunk_max);
    scores[lt] = e;
    local_sum += e;
  }
  partial[threadIdx.x] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float chunk_sum = partial[0];
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc = 0.0f;
    for (int64_t lt = 0; lt < chunk_len; ++lt) {
      const int64_t token = token_start + lt;
      const int64_t logical_block = token / block_size;
      const int64_t block_offset = token - logical_block * block_size;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      const int64_t v_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[lt] * bf16_bits_to_float(value_cache[v_offset]);
    }
    partial_out[partial_idx * head_dim + dim] = acc;
  }

  if (threadIdx.x == 0) {
    partial_m[partial_idx] = chunk_max;
    partial_l[partial_idx] = chunk_sum;
  }
}


__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_warp_kernel(
    const float* __restrict__ query,         // [rows, 16, 256]
    const uint16_t* __restrict__ key_cache,  // [num_blocks, 256, 2, 256]
    const uint16_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t rows,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_table_len,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t num_q_heads = 16;
  constexpr int64_t num_kv_heads = 2;
  constexpr int64_t block_size = 256;
  const int64_t q_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  const int64_t row = blockIdx.z;
  if (q_head >= num_q_heads || split_idx >= num_splits || row >= rows) {
    return;
  }

  const int64_t context_len = context_len_ptr[row];
  const int64_t token_start = split_idx * chunk_size;
  const int64_t kv_head = q_head >> 3;
  const int64_t q_offset = (row * num_q_heads + q_head) * head_dim;
  const int64_t partial_idx = (row * num_q_heads + q_head) * num_splits + split_idx;
  const int32_t* __restrict__ block_table = block_tables + row * block_table_len;

  if (token_start >= context_len) {
    if (threadIdx.x == 0) {
      partial_m[partial_idx] = -3.4028234663852886e38f;
      partial_l[partial_idx] = 0.0f;
    }
    if (static_cast<int64_t>(threadIdx.x) < head_dim) {
      partial_out[partial_idx * head_dim + threadIdx.x] = 0.0f;
    }
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;
  float* partial = scores + chunk_size;
  float* q_shared = partial + blockDim.x;
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  q_shared[threadIdx.x] = query[q_offset + threadIdx.x];
  if (threadIdx.x == 0) {
    const int64_t start_block = token_start >> 8;
    const int64_t blocks_in_chunk = (chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[start_block];
    // The fast path addresses tokens relative to the start of a page.
    bool contiguous_blocks = (token_start & 255) == 0;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[start_block + b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const int num_warps = blockDim.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);

  float local_max = -3.4028234663852886e38f;
  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    const int64_t token = token_start + lt;
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + lt;
    } else {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc = 0.0f;
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      acc += q_shared[dim + 0] * bf16_bits_to_float(key_cache[k_offset + dim + 0]);
      acc += q_shared[dim + 1] * bf16_bits_to_float(key_cache[k_offset + dim + 1]);
      acc += q_shared[dim + 2] * bf16_bits_to_float(key_cache[k_offset + dim + 2]);
      acc += q_shared[dim + 3] * bf16_bits_to_float(key_cache[k_offset + dim + 3]);
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      acc += __shfl_down(acc, offset);
    }
    if (lane_id == 0) {
      const float score = acc * scale;
      scores[lt] = score;
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      local_max = fmaxf(local_max, score);
    }
  }
  if (lane_id == 0) {
    partial[warp_id] = local_max;
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    float warp_max = (threadIdx.x < num_warps) ? partial[threadIdx.x] : -3.4028234663852886e38f;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
    }
    if (threadIdx.x == 0) {
      partial[0] = warp_max;
    }
  }
  __syncthreads();
  const float chunk_max = partial[0];
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
    const float e = expf(scores[lt] - chunk_max);
    scores[lt] = e;
    local_sum += e;
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    local_sum += __shfl_down(local_sum, offset);
  }
  if (lane_id == 0) {
    partial[warp_id] = local_sum;
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    float warp_sum = (threadIdx.x < num_warps) ? partial[threadIdx.x] : 0.0f;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      warp_sum += __shfl_down(warp_sum, offset);
    }
    if (threadIdx.x == 0) {
      partial[0] = warp_sum;
    }
  }
  __syncthreads();
  const float chunk_sum = partial[0];
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc = 0.0f;
    for (int64_t lt = 0; lt < chunk_len; ++lt) {
      const int64_t v_offset = (static_cast<int64_t>(token_offsets[lt]) * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[lt] * bf16_bits_to_float(value_cache[v_offset]);
    }
    partial_out[partial_idx * head_dim + dim] = acc;
  }

  if (threadIdx.x == 0) {
    partial_m[partial_idx] = chunk_max;
    partial_l[partial_idx] = chunk_sum;
  }
}

template <int64_t q_per_kv, int64_t num_q_heads, int64_t num_kv_heads>
__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_kernel(
    const float* __restrict__ query,         // [1, num_q_heads, 256]
    const uint16_t* __restrict__ key_cache,  // [num_blocks, 256, num_kv_heads, 256]
    const uint16_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t chunk_size,
    int64_t num_splits,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t block_size = 256;
  const int64_t kv_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  if (kv_head >= num_kv_heads || split_idx >= num_splits) {
    return;
  }

  const int64_t context_len = *context_len_ptr;
  const int64_t token_start = split_idx * chunk_size;
  const int64_t q_base = kv_head * q_per_kv;

  if (token_start >= context_len) {
    if (threadIdx.x == 0) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_m[partial_idx] = -3.4028234663852886e38f;
        partial_l[partial_idx] = 0.0f;
      }
    }
    if (static_cast<int64_t>(threadIdx.x) < head_dim) {
      const int64_t dim = threadIdx.x;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_out[partial_idx * head_dim + dim] = 0.0f;
      }
    }
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;                         // [8, chunk_size]
  const int num_warps = blockDim.x / warpSize;
  float* partial = scores + q_per_kv * chunk_size; // [8, num_warps]
  float* q_shared = partial + q_per_kv * num_warps; // [8, 256]
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + q_per_kv * head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  for (int64_t h = 0; h < q_per_kv; ++h) {
    q_shared[h * head_dim + threadIdx.x] = query[(q_base + h) * head_dim + threadIdx.x];
  }
  if (threadIdx.x == 0) {
    const int64_t start_block = token_start >> 8;
    const int64_t blocks_in_chunk = (chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[start_block];
    // A partial first page requires explicit token offsets for both K and V.
    bool contiguous_blocks = (token_start & 255) == 0;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[start_block + b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);

  float local_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_max[h] = -3.4028234663852886e38f;
  }

  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    const int64_t token = token_start + lt;
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + lt;
    } else {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      const float k0 = bf16_bits_to_float(key_cache[k_offset + dim + 0]);
      const float k1 = bf16_bits_to_float(key_cache[k_offset + dim + 1]);
      const float k2 = bf16_bits_to_float(key_cache[k_offset + dim + 2]);
      const float k3 = bf16_bits_to_float(key_cache[k_offset + dim + 3]);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float* q = q_shared + h * head_dim + dim;
        acc[h] += q[0] * k0;
        acc[h] += q[1] * k1;
        acc[h] += q[2] * k2;
        acc[h] += q[3] * k3;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] += __shfl_down(acc[h], offset);
      }
    }
    if (lane_id == 0) {
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float score = acc[h] * scale;
        scores[h * chunk_size + lt] = score;
        local_max[h] = fmaxf(local_max[h], score);
      }
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_max[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_max = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x]
                                                 : -3.4028234663852886e38f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_max;
      }
    }
  }
  __syncthreads();

  float chunk_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_max[h] = partial[h * num_warps];
  }
  __syncthreads();

  float local_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_sum[h] = 0.0f;
    for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
      const float e = expf(scores[h * chunk_size + lt] - chunk_max[h]);
      scores[h * chunk_size + lt] = e;
      local_sum[h] += e;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      local_sum[h] += __shfl_down(local_sum[h], offset);
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_sum[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_sum = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down(warp_sum, offset);
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_sum;
      }
    }
  }
  __syncthreads();

  float chunk_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_sum[h] = partial[h * num_warps];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    if (contiguous_blocks) {
      const int64_t v_base = ((base_physical_block << 8) * num_kv_heads + kv_head) * head_dim + dim;
      constexpr int64_t v_stride = num_kv_heads * head_dim;
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const float v = bf16_bits_to_float(value_cache[v_base + lt * v_stride]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    } else {
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t v_offset =
            (static_cast<int64_t>(token_offsets[lt]) * num_kv_heads + kv_head) * head_dim + dim;
        const float v = bf16_bits_to_float(value_cache[v_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    }
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_out[partial_idx * head_dim + dim] = acc[h];
    }
  }

  if (threadIdx.x == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_m[partial_idx] = chunk_max[h];
      partial_l[partial_idx] = chunk_sum[h];
    }
  }
}


template <int64_t q_per_kv, int64_t num_q_heads, int64_t num_kv_heads>
__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_batch_kernel(
    const float* __restrict__ query,         // [rows, num_q_heads, 256]
    const uint16_t* __restrict__ key_cache,  // [num_blocks, 256, num_kv_heads, 256]
    const uint16_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,         // [rows, num_q_heads, num_splits, 256]
    float* __restrict__ partial_m,           // [rows, num_q_heads, num_splits]
    float* __restrict__ partial_l,           // [rows, num_q_heads, num_splits]
    int64_t rows,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_table_len,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t block_size = 256;
  const int64_t kv_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  const int64_t row = blockIdx.z;
  if (kv_head >= num_kv_heads || split_idx >= num_splits || row >= rows) {
    return;
  }

  const int64_t context_len = context_len_ptr[row];
  const int64_t token_start = split_idx * chunk_size;
  const int64_t q_base = kv_head * q_per_kv;
  const int32_t* __restrict__ block_table = block_tables + row * block_table_len;

  if (token_start >= context_len) {
    // Empty split: the batch gate reducer bounds each row by its live count,
    // so invalid partials are never read and need no sentinel zeroing.
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;                          // [8, chunk_size]
  const int num_warps = blockDim.x / warpSize;
  float* partial = scores + q_per_kv * chunk_size;  // [8, num_warps]
  float* q_shared = partial + q_per_kv * num_warps; // [8, 256]
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + q_per_kv * head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  for (int64_t h = 0; h < q_per_kv; ++h) {
    q_shared[h * head_dim + threadIdx.x] = query[(row * num_q_heads + q_base + h) * head_dim + threadIdx.x];
  }
  if (threadIdx.x == 0) {
    const int64_t start_block = token_start >> 8;
    const int64_t blocks_in_chunk = (chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[start_block];
    // A partial first page requires explicit token offsets for both K and V.
    bool contiguous_blocks = (token_start & 255) == 0;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[start_block + b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);

  float local_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_max[h] = -3.4028234663852886e38f;
  }

  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    const int64_t token = token_start + lt;
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + lt;
    } else {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      const float k0 = bf16_bits_to_float(key_cache[k_offset + dim + 0]);
      const float k1 = bf16_bits_to_float(key_cache[k_offset + dim + 1]);
      const float k2 = bf16_bits_to_float(key_cache[k_offset + dim + 2]);
      const float k3 = bf16_bits_to_float(key_cache[k_offset + dim + 3]);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float* q = q_shared + h * head_dim + dim;
        acc[h] += q[0] * k0;
        acc[h] += q[1] * k1;
        acc[h] += q[2] * k2;
        acc[h] += q[3] * k3;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] += __shfl_down(acc[h], offset);
      }
    }
    if (lane_id == 0) {
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float score = acc[h] * scale;
        scores[h * chunk_size + lt] = score;
        local_max[h] = fmaxf(local_max[h], score);
      }
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_max[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_max = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x]
                                                 : -3.4028234663852886e38f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_max;
      }
    }
  }
  __syncthreads();

  float chunk_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_max[h] = partial[h * num_warps];
  }
  __syncthreads();

  float local_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_sum[h] = 0.0f;
    for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
      const float e = expf(scores[h * chunk_size + lt] - chunk_max[h]);
      scores[h * chunk_size + lt] = e;
      local_sum[h] += e;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      local_sum[h] += __shfl_down(local_sum[h], offset);
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_sum[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_sum = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down(warp_sum, offset);
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_sum;
      }
    }
  }
  __syncthreads();

  float chunk_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_sum[h] = partial[h * num_warps];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    if (contiguous_blocks) {
      const int64_t v_base = ((base_physical_block << 8) * num_kv_heads + kv_head) * head_dim + dim;
      constexpr int64_t v_stride = num_kv_heads * head_dim;
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const float v = bf16_bits_to_float(value_cache[v_base + lt * v_stride]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    } else {
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t v_offset =
            (static_cast<int64_t>(token_offsets[lt]) * num_kv_heads + kv_head) * head_dim + dim;
        const float v = bf16_bits_to_float(value_cache[v_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    }
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = ((row * num_q_heads + q_base + h) * num_splits) + split_idx;
      partial_out[partial_idx * head_dim + dim] = acc[h];
    }
  }

  if (threadIdx.x == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = ((row * num_q_heads + q_base + h) * num_splits) + split_idx;
      partial_m[partial_idx] = chunk_max[h];
      partial_l[partial_idx] = chunk_sum[h];
    }
  }
}

template <int64_t q_per_kv, int64_t num_q_heads, int64_t num_kv_heads>
__global__ void qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_direct_kernel(
    const float* __restrict__ query,         // [rows, num_q_heads, 256]
    const uint16_t* __restrict__ key_cache,  // [num_blocks, 256, num_kv_heads, 256]
    const uint16_t* __restrict__ value_cache,
    const half_t* __restrict__ gate,         // [rows, num_q_heads, 256] view-compatible
    half_t* __restrict__ out,                // [rows, num_q_heads * 256]
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_len_ptr,
    int64_t rows,
    int64_t chunk_size,
    int64_t block_table_len,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t block_size = 256;
  const int64_t kv_head = blockIdx.x;
  const int64_t row = blockIdx.y;
  if (kv_head >= num_kv_heads || row >= rows) {
    return;
  }

  const int64_t context_len = context_len_ptr[row];
  const int64_t q_base = kv_head * q_per_kv;
  const int32_t* __restrict__ block_table = block_tables + row * block_table_len;

  if (context_len <= 0) {
    if (static_cast<int64_t>(threadIdx.x) < head_dim) {
      const int64_t dim = threadIdx.x;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        out[(row * num_q_heads + q_base + h) * head_dim + dim] = static_cast<half_t>(0.0f);
      }
    }
    return;
  }

  const int64_t chunk_len = (context_len < chunk_size) ? context_len : chunk_size;

  extern __shared__ float shared[];
  float* scores = shared;                          // [8, chunk_size]
  const int num_warps = blockDim.x / warpSize;
  float* partial = scores + q_per_kv * chunk_size;  // [8, num_warps]
  float* q_shared = partial + q_per_kv * num_warps; // [8, 256]
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + q_per_kv * head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  for (int64_t h = 0; h < q_per_kv; ++h) {
    q_shared[h * head_dim + threadIdx.x] = query[(row * num_q_heads + q_base + h) * head_dim + threadIdx.x];
  }
  if (threadIdx.x == 0) {
    const int64_t blocks_in_chunk = (chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[0];
    bool contiguous_blocks = true;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);

  float local_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_max[h] = -3.4028234663852886e38f;
  }

  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + lt;
    } else {
      const int64_t logical_block = lt >> 8;
      const int64_t block_offset = lt & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      const float k0 = bf16_bits_to_float(key_cache[k_offset + dim + 0]);
      const float k1 = bf16_bits_to_float(key_cache[k_offset + dim + 1]);
      const float k2 = bf16_bits_to_float(key_cache[k_offset + dim + 2]);
      const float k3 = bf16_bits_to_float(key_cache[k_offset + dim + 3]);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float* q = q_shared + h * head_dim + dim;
        acc[h] += q[0] * k0;
        acc[h] += q[1] * k1;
        acc[h] += q[2] * k2;
        acc[h] += q[3] * k3;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] += __shfl_down(acc[h], offset);
      }
    }
    if (lane_id == 0) {
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float score = acc[h] * scale;
        scores[h * chunk_size + lt] = score;
        local_max[h] = fmaxf(local_max[h], score);
      }
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_max[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_max = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x]
                                                 : -3.4028234663852886e38f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_max;
      }
    }
  }
  __syncthreads();

  float chunk_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_max[h] = partial[h * num_warps];
  }
  __syncthreads();

  float local_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_sum[h] = 0.0f;
    for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
      const float e = expf(scores[h * chunk_size + lt] - chunk_max[h]);
      scores[h * chunk_size + lt] = e;
      local_sum[h] += e;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      local_sum[h] += __shfl_down(local_sum[h], offset);
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_sum[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_sum = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down(warp_sum, offset);
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_sum;
      }
    }
  }
  __syncthreads();

  float chunk_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_sum[h] = partial[h * num_warps];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    if (contiguous_blocks) {
      const int64_t v_base = ((base_physical_block << 8) * num_kv_heads + kv_head) * head_dim + dim;
      constexpr int64_t v_stride = num_kv_heads * head_dim;
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const float v = bf16_bits_to_float(value_cache[v_base + lt * v_stride]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    } else {
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t v_offset =
            (static_cast<int64_t>(token_offsets[lt]) * num_kv_heads + kv_head) * head_dim + dim;
        const float v = bf16_bits_to_float(value_cache[v_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    }
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t q_head = q_base + h;
      const int64_t gate_idx = (row * num_q_heads + q_head) * gate_stride1 + dim * gate_stride2;
      const float gate_v = scalar_to_float_qwen35(gate[gate_idx]);
      const float inv_l = 1.0f / fmaxf(chunk_sum[h], 1.0e-20f);
      out[(row * num_q_heads + q_head) * head_dim + dim] =
          static_cast<half_t>((acc[h] * inv_l) * sigmoid_f32(gate_v));
    }
  }
}


__global__ void qwen35_paged_full_attn_decode_split_k_reduce_kernel(
    const float* __restrict__ partial_out,   // [num_q_heads, num_splits, head_dim]
    const float* __restrict__ partial_m,     // [num_q_heads, num_splits]
    const float* __restrict__ partial_l,     // [num_q_heads, num_splits]
    float* __restrict__ out,                 // [1, num_q_heads, head_dim]
    int64_t num_splits,
    int64_t head_dim) {
  const int64_t q_head = blockIdx.x;

  extern __shared__ float sred[];
  float* sm = sred;                    // [num_splits]
  float* sl = sred + num_splits;       // [num_splits]
  float* sw = sl + num_splits;         // [num_splits], normalized split weights

  // Cooperatively load m and l partials into LDS.
  for (int64_t i = threadIdx.x; i < num_splits; i += blockDim.x) {
    sm[i] = partial_m[q_head * num_splits + i];
    sl[i] = partial_l[q_head * num_splits + i];
  }
  __syncthreads();

  // Each thread handles one output dim.
  if (static_cast<int64_t>(threadIdx.x) >= head_dim) {
    return;
  }
  const int64_t dim = threadIdx.x;

  // Compute the split rescale weights once per head. The previous version
  // recomputed exp(m_i - m_global) for every output dimension.
  if (threadIdx.x == 0) {
    float m_global = -3.4028234663852886e38f;
    for (int64_t s = 0; s < num_splits; ++s) {
      m_global = fmaxf(m_global, sm[s]);
    }
    float l_global = 0.0f;
    for (int64_t s = 0; s < num_splits; ++s) {
      const float li = sl[s];
      const float weight = (li > 0.0f) ? expf(sm[s] - m_global) : 0.0f;
      sw[s] = weight;
      l_global += li * weight;
    }
    const float inv_l = 1.0f / fmaxf(l_global, 1.0e-20f);
    for (int64_t s = 0; s < num_splits; ++s) {
      sw[s] *= inv_l;
    }
  }
  __syncthreads();

  // o_global = (sum_i o_i * exp(m_i - m_global)) / l_global
  float acc = 0.0f;
  for (int64_t s = 0; s < num_splits; ++s) {
    acc += partial_out[(q_head * num_splits + s) * head_dim + dim] * sw[s];
  }
  out[q_head * head_dim + dim] = acc;
}


template <bool SHORT_BLOCK256>
__global__ void qwen35_paged_full_attn_prefill_gqa_gate_fp16_kernel(
    const float* __restrict__ query,       // [rows, num_q_heads, head_dim]
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const half_t* __restrict__ gate,       // [rows, num_q_heads, head_dim] view-compatible
    half_t* __restrict__ out,              // [rows, num_q_heads * head_dim]
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_counts,
    const int64_t* __restrict__ row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale) {
  const int64_t q_head = blockIdx.x;
  // Longest causal prefix first; per-row work is unchanged.
  const int64_t row =
      static_cast<int64_t>(gridDim.y) - 1 - static_cast<int64_t>(blockIdx.y);
  if (q_head >= num_q_heads || row >= rows) {
    return;
  }
  int64_t context_len = context_counts[row];
  if (context_len <= 0) {
    return;
  }
  context_len = context_len > max_context_len ? max_context_len : context_len;
  const int64_t causal_position = row_positions ? row_positions[row] : (context_counts[row] - 1);
  if (causal_position < 0) {
    return;
  }
  const int64_t causal_len = causal_position + 1;
  const int64_t visible_len = context_len < causal_len ? context_len : causal_len;
  if (visible_len <= 0) {
    return;
  }

  extern __shared__ float shared[];
  float* scores = shared;
  float* partial = scores + max_context_len;
  float* q_shared = partial + blockDim.x;
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const float* q = query + (row * num_q_heads + q_head) * head_dim;
  const int32_t* row_table = block_tables + row * block_table_len;
  const bool block_size_256 = block_size == 256;
  int64_t short_physical_block0 = -1;
  int64_t short_physical_block1 = -1;
  if constexpr (SHORT_BLOCK256) {
    short_physical_block0 = block_table_len > 0 ? static_cast<int64_t>(row_table[0]) : -1;
    short_physical_block1 = block_table_len > 1 ? static_cast<int64_t>(row_table[1]) : -1;
  }

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    q_shared[dim] = bf16_bits_to_float(float_to_bf16_bits(q[dim]));
  }
  __syncthreads();

  float local_max = -3.4028234663852886e38f;
  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    int64_t block_offset;
    int64_t physical_block;
    if constexpr (SHORT_BLOCK256) {
      const int64_t logical_block = token >> 8;
      block_offset = token & 255;
      physical_block = (logical_block == 0) ? short_physical_block0 : short_physical_block1;
    } else {
      const int64_t logical_block = block_size_256 ? (token >> 8) : (token / block_size);
      if (logical_block >= block_table_len) {
        scores[token] = -3.4028234663852886e38f;
        continue;
      }
      block_offset = block_size_256 ? (token & 255) : (token - logical_block * block_size);
      physical_block = static_cast<int64_t>(row_table[logical_block]);
    }
    if (physical_block < 0) {
      scores[token] = -3.4028234663852886e38f;
      continue;
    }
    const int64_t k_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim;
    float acc = 0.0f;
    if ((head_dim & 7) == 0) {
      acc = paged_key_dot_vec8(q_shared, key_cache, k_offset, head_dim);
    } else {
      for (int64_t dim = 0; dim < head_dim; ++dim) {
        acc += q_shared[dim] * bf16_bits_to_float(key_cache[k_offset + dim]);
      }
    }
    const float score = acc * scale;
    scores[token] = score;
    local_max = fmaxf(local_max, score);
  }
  partial[threadIdx.x] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = partial[0];
  // barrier before reusing partial: every thread must have read the
  // pass-1 row max before any thread overwrites partial with its
  // partial exponential sum.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    const float value = expf(scores[token] - max_score);
    scores[token] = value;
    local_sum += value;
  }
  partial[threadIdx.x] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_denom = 1.0f / fmaxf(partial[0], 1.0e-20f);

  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    scores[token] *= inv_denom;
  }
  __syncthreads();

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < visible_len; ++token) {
      int64_t block_offset;
      int64_t physical_block;
      if constexpr (SHORT_BLOCK256) {
        const int64_t logical_block = token >> 8;
        block_offset = token & 255;
        physical_block = (logical_block == 0) ? short_physical_block0 : short_physical_block1;
      } else {
        const int64_t logical_block = block_size_256 ? (token >> 8) : (token / block_size);
        if (logical_block >= block_table_len) {
          continue;
        }
        block_offset = block_size_256 ? (token & 255) : (token - logical_block * block_size);
        physical_block = static_cast<int64_t>(row_table[logical_block]);
      }
      if (physical_block < 0) {
        continue;
      }
      const int64_t v_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[token] * bf16_bits_to_float(value_cache[v_offset]);
    }
    const int64_t gate_idx = (row * num_q_heads + q_head) * gate_stride1 + dim * gate_stride2;
    const float gate_v = static_cast<float>(gate[gate_idx]);
    const float attn_bf16 = bf16_bits_to_float(float_to_bf16_bits(acc));
    out[(row * num_q_heads + q_head) * head_dim + dim] = static_cast<half_t>(attn_bf16 * sigmoid_f32(gate_v));
  }
}

template <typename scale_t, int64_t quant_group_dim, bool use_hadamard, bool out_bf16 = false>
__global__ void qwen35_paged_full_attn_prefill_gqa_gate_int8_groupwise_kernel(
    const float* __restrict__ query,       // [rows, num_q_heads, head_dim]
    const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache,
    const scale_t* __restrict__ k_scale,   // [num_blocks, block_size, num_kv_heads]
    const scale_t* __restrict__ v_scale,
    const half_t* __restrict__ gate,       // [rows, num_q_heads, head_dim] view-compatible
    uint16_t* __restrict__ out,            // [rows, num_q_heads * head_dim] fp16 or bf16 bits
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_counts,
    const int64_t* __restrict__ row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale) {
  const int64_t q_head = blockIdx.x;
  // Longest causal prefix first; per-row work is unchanged.
  const int64_t row =
      static_cast<int64_t>(gridDim.y) - 1 - static_cast<int64_t>(blockIdx.y);
  if (q_head >= num_q_heads || row >= rows || head_dim > static_cast<int64_t>(blockDim.x)) {
    return;
  }
  int64_t context_len = context_counts[row];
  if (context_len <= 0) {
    return;
  }
  context_len = context_len > max_context_len ? max_context_len : context_len;
  const int64_t causal_position = row_positions ? row_positions[row] : (context_counts[row] - 1);
  if (causal_position < 0) {
    return;
  }
  const int64_t causal_len = causal_position + 1;
  const int64_t visible_len = context_len < causal_len ? context_len : causal_len;
  if (visible_len <= 0) {
    return;
  }

  extern __shared__ float shared[];
  float* partial = shared;                  // [threads]
  float* q_shared = partial + blockDim.x;    // [head_dim <= threads]
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const float* q = query + (row * num_q_heads + q_head) * head_dim;
  const int32_t* row_table = block_tables + row * block_table_len;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);

  if (tid < head_dim) {
    float q_value = bf16_bits_to_float(float_to_bf16_bits(q[tid]));
    if constexpr (use_hadamard) {
      q_value = normalized_hadamard_group32(q_value);
    }
    q_shared[tid] = q_value;
  }
  __syncthreads();

  float m = -3.4028234663852886e38f;
  float l = 0.0f;
  float out_acc = 0.0f;

  for (int64_t token = 0; token < visible_len; ++token) {
    const int64_t logical_block = token / block_size;
    int64_t block_offset = 0;
    int64_t physical_block = -1;
    bool valid_token = logical_block < block_table_len;
    if (valid_token) {
      block_offset = token - logical_block * block_size;
      physical_block = static_cast<int64_t>(row_table[logical_block]);
      valid_token = physical_block >= 0;
    }
    const int64_t token_offset = (physical_block * block_size + block_offset);
    constexpr int64_t scale_groups = 256 / quant_group_dim;
    const int64_t scale_base = (token_offset * num_kv_heads + kv_head) * scale_groups;
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;

    float local_dot = 0.0f;
    if (valid_token) {
      for (int64_t dim = tid; dim < head_dim; dim += blockDim.x) {
        const float key_s = scalar_to_float_qwen35(k_scale[scale_base + (dim / quant_group_dim)]);
        local_dot += q_shared[dim] * (static_cast<float>(key_cache[k_offset + dim]) * key_s);
      }
    }
    partial[tid] = local_dot;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        partial[threadIdx.x] += partial[threadIdx.x + stride];
      }
      __syncthreads();
    }

    const float score = valid_token ? (partial[0] * scale) : -3.4028234663852886e38f;
    const float new_m = fmaxf(m, score);
    const float old_weight = (m <= -3.0e38f) ? 0.0f : expf(m - new_m);
    const float token_weight = (score <= -3.0e38f) ? 0.0f : expf(score - new_m);
    if (tid < head_dim) {
      const int64_t v_offset = k_offset + tid;
      const float value_s = valid_token
          ? scalar_to_float_qwen35(v_scale[scale_base + (tid / quant_group_dim)])
          : 0.0f;
      const float value = valid_token ? (static_cast<float>(value_cache[v_offset]) * value_s) : 0.0f;
      out_acc = out_acc * old_weight + token_weight * value;
    }
    l = l * old_weight + token_weight;
    m = new_m;
    __syncthreads();
  }

  if constexpr (use_hadamard) {
    out_acc = normalized_hadamard_group32(out_acc);
  }
  if (tid < head_dim) {
    const float inv_l = 1.0f / fmaxf(l, 1.0e-20f);
    const int64_t gate_idx = (row * num_q_heads + q_head) * gate_stride1 + tid * gate_stride2;
    const float gate_v = static_cast<float>(gate[gate_idx]);
    const float attn_bf16 = bf16_bits_to_float(float_to_bf16_bits(out_acc * inv_l));
    const float gated = attn_bf16 * sigmoid_f32(gate_v);
    const int64_t out_idx = (row * num_q_heads + q_head) * head_dim + tid;
    if constexpr (out_bf16) {
      out[out_idx] = float_to_bf16_bits(gated);
    } else {
      union {
        half_t f;
        uint16_t u;
      } fp16_bits;
      fp16_bits.f = static_cast<half_t>(gated);
      out[out_idx] = fp16_bits.u;
    }
  }
}

// GQA-grouped flash prefill: one block per (kv head, query row), one warp
// per q head of the six-head group. Every warp strides the SAME token
// sequence so the six q heads of a group share each int8 K/V row, and a
// cooperative 16-byte-vector staging pass loads a 32-token K/V tile into
// LDS once per tile (one global round trip) instead of per token per
// warp - removing both the 6x-per-q-head traffic amplification and the
// dependent global-load chain that serialized the earlier kernels.
// Online softmax keeps the running max/sum and the eight per-lane output
// accumulators in registers: no score workspace, no split-K partials,
// and no reduce pass at any context length. Shipped for the 24 q head /
// 4 kv head / 256 dim geometry (head_dim = 32 lanes x 8 int8 values).
template <typename scale_t, int q_per_kv, int num_q_heads, int num_kv_heads, bool out_bf16>
__global__ void qwen35_paged_full_attn_prefill_gqa_gate_int8_flash_kernel(
    const float* __restrict__ query,       // [rows, num_q_heads, head_dim]
    const int8_t* __restrict__ key_cache,  // [blocks, block_size, kv_heads, head_dim]
    const int8_t* __restrict__ value_cache,
    const scale_t* __restrict__ k_scale,   // [blocks, block_size, kv_heads]
    const scale_t* __restrict__ v_scale,
    const half_t* __restrict__ gate,       // [rows, num_q_heads, head_dim]
    uint16_t* __restrict__ out,            // [rows, num_q_heads * head_dim]
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_counts,
    const int64_t* __restrict__ row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale) {
  static_assert(q_per_kv * num_kv_heads == num_q_heads, "GQA group must tile the q heads");
  constexpr int head_dim_const = 256;
  constexpr int kStage = 32;   // staged tokens per cooperative tile
  constexpr int kLaneBytes = 8;  // 8 int8 values per lane (256 dims / 32 lanes)
  if (head_dim != head_dim_const) {
    return;
  }
  const int64_t kv_head = blockIdx.x;
  // Longest causal prefix first; per-row work is unchanged.
  const int64_t row =
      static_cast<int64_t>(gridDim.y) - 1 - static_cast<int64_t>(blockIdx.y);
  if (kv_head >= num_kv_heads || row >= rows) {
    return;
  }
  int64_t context_len = context_counts[row];
  if (context_len <= 0) {
    return;
  }
  context_len = context_len > max_context_len ? max_context_len : context_len;
  const int64_t causal_position = row_positions ? row_positions[row] : (context_counts[row] - 1);
  if (causal_position < 0) {
    return;
  }
  const int64_t causal_len = causal_position + 1;
  const int64_t visible_len = context_len < causal_len ? context_len : causal_len;
  if (visible_len <= 0) {
    return;
  }

  extern __shared__ float shared[];
  float* q_shared = shared;  // [q_per_kv, head_dim] (fp32, BF16-rounded query)
  const int q_head = kv_head * q_per_kv + static_cast<int>(threadIdx.x) / warpSize;
  const int lane_id = threadIdx.x % warpSize;
  const int32_t* row_table = block_tables + row * block_table_len;
  const int dim0 = lane_id * kLaneBytes;

  // Staged-token scratch follows q_shared in LDS: K and V tiles as packed
  // 32-bit words (four int8 values each), the per-token scales, and the
  // resolved K/V byte offset per staged token (-1 = skipped token).
  constexpr int words_per_row = head_dim_const / 4;
  uint32_t* k_staged = reinterpret_cast<uint32_t*>(q_shared + q_per_kv * head_dim_const);
  uint32_t* v_staged = k_staged + kStage * words_per_row;
  float* ks_staged = reinterpret_cast<float*>(v_staged + kStage * words_per_row);
  float* vs_staged = ks_staged + kStage;
  int* plane_staged = reinterpret_cast<int*>(vs_staged + kStage);

  const int group_base = static_cast<int>(kv_head) * q_per_kv;
  for (int idx = static_cast<int>(threadIdx.x); idx < q_per_kv * head_dim_const; idx += static_cast<int>(blockDim.x)) {
    const int h = idx / head_dim_const;
    const int d = idx % head_dim_const;
    q_shared[idx] = bf16_bits_to_float(
        float_to_bf16_bits(query[(row * num_q_heads + group_base + h) * head_dim + d]));
  }
  __syncthreads();

  const float* q_lane0 = q_shared + (threadIdx.x / warpSize) * head_dim_const + dim0;
  const float* q_lane1 = q_lane0 + 4;

  float run_max = -3.4028234663852886e38f;
  float run_sum = 0.0f;
  float vacc[2][4];
  for (int j = 0; j < 4; ++j) {
    vacc[0][j] = 0.0f;
    vacc[1][j] = 0.0f;
  }

  for (int64_t tile = 0; tile < visible_len; tile += kStage) {
    const int64_t tile_last = (tile + kStage < visible_len) ? (tile + kStage) : visible_len;
    const int staged_count = static_cast<int>(tile_last - tile);
    // Phase 1: one thread per staged token resolves the block table and
    // loads the scales (one global round trip, <= kStage threads).
    if (static_cast<int>(threadIdx.x) < kStage) {
      const int st = static_cast<int>(threadIdx.x);
      if (st < staged_count) {
        const int64_t token = tile + st;
        const int64_t logical_block = token >> 8;  // block_size fixed at 256
        int64_t physical_block = -1;
        if (logical_block < block_table_len) {
          physical_block = static_cast<int64_t>(row_table[logical_block]);
        }
        if (physical_block >= 0) {
          const int64_t token_offset = (physical_block << 8) | (token & 255);
          const int64_t scale_index = token_offset * num_kv_heads + kv_head;
          ks_staged[st] = static_cast<float>(k_scale[scale_index]);
          vs_staged[st] = static_cast<float>(v_scale[scale_index]);
          plane_staged[st] = static_cast<int>(
              (token_offset * num_kv_heads + kv_head) * head_dim_const);
        } else {
          ks_staged[st] = 0.0f;
          vs_staged[st] = 0.0f;
          plane_staged[st] = -1;
        }
      } else {
        ks_staged[st] = 0.0f;
        vs_staged[st] = 0.0f;
        plane_staged[st] = -1;
      }
    }
    __syncthreads();
    // Phase 2: 16-byte vector loads of the K/V rows (256 B per staged
    // token per array), one global round trip for the whole tile.
    constexpr int vec_words = 4;  // 16 B per vector load
    for (int v = static_cast<int>(threadIdx.x);
         v < kStage * (words_per_row / vec_words);
         v += static_cast<int>(blockDim.x)) {
      const int st = v / (words_per_row / vec_words);
      const int vec = v % (words_per_row / vec_words);
      const int kv_plane = plane_staged[st];
      uint4 k_vec = make_uint4(0u, 0u, 0u, 0u);
      uint4 v_vec = make_uint4(0u, 0u, 0u, 0u);
      if (kv_plane >= 0) {
        const int8_t* kbase = key_cache + static_cast<int64_t>(kv_plane) + vec * vec_words * 4;
        const int8_t* vbase = value_cache + static_cast<int64_t>(kv_plane) + vec * vec_words * 4;
        k_vec = *reinterpret_cast<const uint4*>(kbase);
        v_vec = *reinterpret_cast<const uint4*>(vbase);
      }
      *reinterpret_cast<uint4*>(&k_staged[st * words_per_row + vec * vec_words]) = k_vec;
      *reinterpret_cast<uint4*>(&v_staged[st * words_per_row + vec * vec_words]) = v_vec;
    }
    __syncthreads();

    for (int st = 0; st < staged_count; ++st) {
      const int kv_plane = plane_staged[st];
      if (kv_plane < 0) {
        continue;
      }
      const uint32_t k_p0 = k_staged[st * words_per_row + dim0 / 4];
      const uint32_t k_p1 = k_staged[st * words_per_row + dim0 / 4 + 1];
      float dot = 0.0f;
      dot += q_lane0[0] * static_cast<float>(static_cast<int8_t>(k_p0 & 0xFF));
      dot += q_lane0[1] * static_cast<float>(static_cast<int8_t>((k_p0 >> 8) & 0xFF));
      dot += q_lane0[2] * static_cast<float>(static_cast<int8_t>((k_p0 >> 16) & 0xFF));
      dot += q_lane0[3] * static_cast<float>(static_cast<int8_t>(k_p0 >> 24));
      dot += q_lane1[0] * static_cast<float>(static_cast<int8_t>(k_p1 & 0xFF));
      dot += q_lane1[1] * static_cast<float>(static_cast<int8_t>((k_p1 >> 8) & 0xFF));
      dot += q_lane1[2] * static_cast<float>(static_cast<int8_t>((k_p1 >> 16) & 0xFF));
      dot += q_lane1[3] * static_cast<float>(static_cast<int8_t>(k_p1 >> 24));
      #pragma unroll
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        dot += __shfl_down(dot, offset);
      }
      const float score = __shfl(dot, 0) * ks_staged[st] * scale;
      const float new_max = fmaxf(run_max, score);
      if (new_max != run_max) {
        const float correction = expf(run_max - new_max);
        run_sum *= correction;
        for (int j = 0; j < 4; ++j) {
          vacc[0][j] *= correction;
          vacc[1][j] *= correction;
        }
        run_max = new_max;
      }
      const float p = expf(score - run_max);
      run_sum += p;
      const float v_s = vs_staged[st];
      const uint32_t v_p0 = v_staged[st * words_per_row + dim0 / 4];
      const uint32_t v_p1 = v_staged[st * words_per_row + dim0 / 4 + 1];
      vacc[0][0] += p * (static_cast<float>(static_cast<int8_t>(v_p0 & 0xFF)) * v_s);
      vacc[0][1] += p * (static_cast<float>(static_cast<int8_t>((v_p0 >> 8) & 0xFF)) * v_s);
      vacc[0][2] += p * (static_cast<float>(static_cast<int8_t>((v_p0 >> 16) & 0xFF)) * v_s);
      vacc[0][3] += p * (static_cast<float>(static_cast<int8_t>(v_p0 >> 24)) * v_s);
      vacc[1][0] += p * (static_cast<float>(static_cast<int8_t>(v_p1 & 0xFF)) * v_s);
      vacc[1][1] += p * (static_cast<float>(static_cast<int8_t>((v_p1 >> 8) & 0xFF)) * v_s);
      vacc[1][2] += p * (static_cast<float>(static_cast<int8_t>((v_p1 >> 16) & 0xFF)) * v_s);
      vacc[1][3] += p * (static_cast<float>(static_cast<int8_t>(v_p1 >> 24)) * v_s);
    }
    __syncthreads();
  }

  const float inv_sum = 1.0f / fmaxf(run_sum, 1.0e-20f);
  const int64_t gate_base = (row * num_q_heads + q_head) * gate_stride1 + dim0 * gate_stride2;
  const int64_t out_base = (row * num_q_heads + q_head) * head_dim + dim0;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float* qv = q_lane0 + half * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gate_v = static_cast<float>(gate[gate_base + (half * 4 + j) * gate_stride2]);
      const float gated = vacc[half][j] * inv_sum * sigmoid_f32(gate_v);
      if constexpr (out_bf16) {
        out[out_base + half * 4 + j] = float_to_bf16_bits(gated);
      } else {
        union {
          half_t f;
          uint16_t u;
        } fp16_bits;
        fp16_bits.f = static_cast<half_t>(gated);
        out[out_base + half * 4 + j] = fp16_bits.u;
      }
    }
  }
}

// WMMA flash prefill for the direct INT8 route, adapted from the in-tree
// Laguna F16-WMMA flash-attention structure (llama.cpp fattn-mma-f16
// lineage): one block per (kv head, eight query rows), three waves of
// sixteen (query row, q head) columns, and K48 token batches whose K/V
// halves are dequantized into a reused LDS tile. The score tiles are
// computed with RDNA3 wave32 WMMA (fp16 operands, fp32 accumulate);
// Q is pre-scaled by 1/sqrt(256) (exact power of two) and K by its
// per-token/head scale during staging, so the WMMA dot reproduces the
// reference dequantize-then-dot contract. Probabilities and the PV
// accumulation follow the Laguna f16-accumulate structure. Shipped for
// the 24 q head / 4 kv head / 256 dim geometry with fp32 per-token/head
// scales, paged-uniform spans, the fp16 sigmoid gate, and a BF16 output.
namespace {

using half2_t = half_t __attribute__((ext_vector_type(2)));
using half8_t = half_t __attribute__((ext_vector_type(8)));
using half16_t = half_t __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

constexpr int INT8_WMMA_QUERY_ROWS = 8;
constexpr int INT8_WMMA_GQA_HEADS = 6;
constexpr int INT8_WMMA_Q_HEADS = 24;
constexpr int INT8_WMMA_KV_HEADS = 4;
constexpr int INT8_WMMA_HEAD_DIM = 256;
constexpr int INT8_WMMA_K_BATCH = 48;
constexpr int INT8_WMMA_COLUMNS =
    INT8_WMMA_QUERY_ROWS * INT8_WMMA_GQA_HEADS;  // 48
constexpr int INT8_WMMA_WAVES = 3;
constexpr int INT8_WMMA_STRIDE = INT8_WMMA_HEAD_DIM + 8;  // halves per row

__device__ __forceinline__ float int8_wmma_lane_xor16(float value) {
  return __shfl_xor(value, 16, 32);
}

__global__ void __launch_bounds__(32 * INT8_WMMA_WAVES, 1)
qwen35_paged_full_attn_prefill_gqa_gate_int8_wmma_kernel(
    const float* __restrict__ query,       // [rows, 24, 256]
    const int8_t* __restrict__ key_cache,  // [tokens, 4, 256]
    const int8_t* __restrict__ value_cache,
    const float* __restrict__ k_scale,     // [tokens, 4]
    const float* __restrict__ v_scale,
    const half_t* __restrict__ gate,       // [rows, 24, 256] fp16
    uint16_t* __restrict__ out,            // [rows, 24 * 256] bf16 bits
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_counts,
    const int64_t* __restrict__ row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_table_len,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale) {
  const int lane = static_cast<int>(threadIdx.x);
  const int wave = static_cast<int>(threadIdx.y);
  const int linear_tid = wave * 32 + lane;
  const int64_t kv_head = blockIdx.x;
  // Longest causal query tile first; per-tile work is unchanged.
  const int query_tile =
      static_cast<int>(gridDim.y - 1 - blockIdx.y);
  if (query_tile * INT8_WMMA_QUERY_ROWS >= static_cast<int>(rows)) {
    return;
  }
  const int jc = wave * 16 + (lane & 15);
  const int query_local = jc / INT8_WMMA_GQA_HEADS;
  const int gqa_local = jc - query_local * INT8_WMMA_GQA_HEADS;
  const int query_row = query_tile * INT8_WMMA_QUERY_ROWS + query_local;
  const bool valid_query = query_row < static_cast<int>(rows);
  const int q_head =
      static_cast<int>(kv_head) * INT8_WMMA_GQA_HEADS + gqa_local;

  extern __shared__ half_t wmma_shared[];
  // q_tile persists in LDS: at head_dim 256 the Laguna register-fragment
  // layout would need 128 registers per thread, so the B operand is
  // re-read from LDS per dim tile instead.
  half_t* q_tile = wmma_shared;  // [COLUMNS][STRIDE]
  half_t* kv_tile = q_tile + INT8_WMMA_COLUMNS * INT8_WMMA_STRIDE;
  float* ks_staged =
      reinterpret_cast<float*>(kv_tile + INT8_WMMA_K_BATCH * INT8_WMMA_STRIDE);
  float* vs_staged = ks_staged + INT8_WMMA_K_BATCH;
  int* plane_staged = reinterpret_cast<int*>(vs_staged + INT8_WMMA_K_BATCH);

  // Stage the (query row, q head) columns of Q as pre-scaled fp16. The
  // query is BF16-rounded first (the route's reference contract) and the
  // 1/sqrt(256) pre-scale is an exact power of two in fp16.
  for (int pack = linear_tid;
       pack < INT8_WMMA_COLUMNS * (INT8_WMMA_HEAD_DIM / 2);
       pack += 32 * INT8_WMMA_WAVES) {
    const int tile_jc = pack / (INT8_WMMA_HEAD_DIM / 2);
    const int dim = (pack - tile_jc * (INT8_WMMA_HEAD_DIM / 2)) * 2;
    const int tile_query_local = tile_jc / INT8_WMMA_GQA_HEADS;
    const int tile_gqa_local =
        tile_jc - tile_query_local * INT8_WMMA_GQA_HEADS;
    const int tile_row =
        query_tile * INT8_WMMA_QUERY_ROWS + tile_query_local;
    const int tile_head =
        static_cast<int>(kv_head) * INT8_WMMA_GQA_HEADS + tile_gqa_local;
    float v0 = 0.0f;
    float v1 = 0.0f;
    if (tile_row < static_cast<int>(rows)) {
      const float* src = query +
          (static_cast<int64_t>(tile_row) * INT8_WMMA_Q_HEADS + tile_head) *
              INT8_WMMA_HEAD_DIM +
          dim;
      v0 = bf16_bits_to_float(float_to_bf16_bits(src[0]));
      v1 = bf16_bits_to_float(float_to_bf16_bits(src[1]));
    }
    q_tile[tile_jc * INT8_WMMA_STRIDE + dim] = static_cast<half_t>(v0 * scale);
    q_tile[tile_jc * INT8_WMMA_STRIDE + dim + 1] =
        static_cast<half_t>(v1 * scale);
  }
  __syncthreads();

  half2_t output_acc[INT8_WMMA_HEAD_DIM / 32][8];
#pragma unroll
  for (int tile = 0; tile < INT8_WMMA_HEAD_DIM / 32; ++tile) {
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      output_acc[tile][element] = half2_t{static_cast<half_t>(0.0f),
                                          static_cast<half_t>(0.0f)};
    }
  }
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  int64_t visible_bound = 0;
  for (int r = 0; r < INT8_WMMA_QUERY_ROWS; ++r) {
    const int64_t row = query_tile * INT8_WMMA_QUERY_ROWS + r;
    if (row >= rows) {
      break;
    }
    const int64_t count = context_counts[row];
    if (count <= 0) {
      continue;
    }
    const int64_t position =
        row_positions ? row_positions[row] : (count - 1);
    const int64_t causal = position + 1;
    const int64_t visible = count < causal ? count : causal;
    if (visible > visible_bound) {
      visible_bound = visible;
    }
  }
  if (visible_bound <= 0 || visible_bound > max_context_len) {
    if (visible_bound <= 0) {
      return;
    }
    visible_bound = max_context_len;
  }
  const int32_t* row_table_lo =
      block_tables +
      (query_tile * INT8_WMMA_QUERY_ROWS) * block_table_len;

  const int k_batches = static_cast<int>(
      (visible_bound + INT8_WMMA_K_BATCH - 1) / INT8_WMMA_K_BATCH);
  for (int batch = 0; batch < k_batches; ++batch) {
    const int k_base = batch * INT8_WMMA_K_BATCH;
    if (linear_tid < INT8_WMMA_K_BATCH) {
      const int token = k_base + linear_tid;
      int plane = -1;
      float k_s = 0.0f;
      float v_s = 0.0f;
      if (token < static_cast<int>(visible_bound)) {
        const int logical_block = token >> 8;
        if (logical_block < static_cast<int>(block_table_len)) {
          const int physical_block =
              static_cast<int>(row_table_lo[logical_block]);
          if (physical_block >= 0) {
            const int token_offset = (physical_block << 8) | (token & 255);
            const int scale_index =
                token_offset * INT8_WMMA_KV_HEADS + static_cast<int>(kv_head);
            plane = (token_offset * INT8_WMMA_KV_HEADS +
                     static_cast<int>(kv_head)) * INT8_WMMA_HEAD_DIM;
            k_s = k_scale[scale_index];
            v_s = v_scale[scale_index];
          }
        }
      }
      plane_staged[linear_tid] = plane;
      ks_staged[linear_tid] = k_s;
      vs_staged[linear_tid] = v_s;
    }
    __syncthreads();

    // Stage K dequantized to fp16 (int8 x per-token/head scale); the
    // zero rows keep unmapped tokens out of the WMMA dot.
    for (int pack = linear_tid;
         pack < INT8_WMMA_K_BATCH * (INT8_WMMA_HEAD_DIM / 8);
         pack += 32 * INT8_WMMA_WAVES) {
      const int key_local = pack / (INT8_WMMA_HEAD_DIM / 8);
      const int dim = (pack - key_local * (INT8_WMMA_HEAD_DIM / 8)) * 8;
      const int plane = plane_staged[key_local];
      half_t values[8];
      if (plane >= 0) {
        const float k_s = ks_staged[key_local];
        const int8_t* kptr = key_cache + plane + dim;
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          values[element] =
              static_cast<half_t>(static_cast<float>(kptr[element]) * k_s);
        }
      } else {
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          values[element] = static_cast<half_t>(0.0f);
        }
      }
      *reinterpret_cast<half8_t*>(
          &kv_tile[key_local * INT8_WMMA_STRIDE + dim]) =
          *reinterpret_cast<const half8_t*>(values);
    }
    __syncthreads();

    // Score tiles: A = K fragment, B = Q fragment, fp32 accumulate.
    float8_t scores[INT8_WMMA_K_BATCH / 16];
#pragma unroll
    for (int key_tile = 0; key_tile < INT8_WMMA_K_BATCH / 16; ++key_tile) {
      scores[key_tile] = float8_t{0.0f, 0.0f, 0.0f, 0.0f,
                                  0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int dim_tile = 0; dim_tile < INT8_WMMA_HEAD_DIM / 16; ++dim_tile) {
        half16_t key_fragment;
        const int key_local = key_tile * 16 + (lane & 15);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          key_fragment[k] =
              kv_tile[key_local * INT8_WMMA_STRIDE + dim_tile * 16 + k];
        }
        half16_t query_fragment;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          query_fragment[k] =
              q_tile[jc * INT8_WMMA_STRIDE + dim_tile * 16 + k];
        }
        scores[key_tile] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            key_fragment, query_fragment, scores[key_tile]);
      }
    }
    __syncthreads();

    // Visibility: mask scores of tokens beyond this column's causal
    // position (per query row) or of unmapped blocks.
    const int64_t query_position =
        valid_query
            ? (row_positions ? row_positions[query_row]
                             : (context_counts[query_row] - 1))
            : INT64_MIN;
    float local_max = -INFINITY;
#pragma unroll
    for (int key_tile = 0; key_tile < INT8_WMMA_K_BATCH / 16; ++key_tile) {
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const int key_local = key_tile * 16 + 2 * element + (lane >> 4);
        const int token = k_base + key_local;
        const bool visible =
            valid_query && token < static_cast<int>(visible_bound) &&
            static_cast<int64_t>(token) <= query_position &&
            plane_staged[key_local] >= 0;
        if (!visible) {
          scores[key_tile][element] = -INFINITY;
        }
        local_max = fmaxf(local_max, scores[key_tile][element]);
      }
    }
    const float batch_max = fmaxf(local_max, int8_wmma_lane_xor16(local_max));
    const bool has_data = isfinite(batch_max);
    const float next_max = has_data ? fmaxf(running_max, batch_max) : 0.0f;
    const float previous_scale =
        !has_data ? 1.0f
                  : isfinite(running_max) ? expf(running_max - next_max) : 0.0f;
#pragma unroll
    for (int tile = 0; tile < INT8_WMMA_HEAD_DIM / 32; ++tile) {
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        output_acc[tile][element][0] = static_cast<half_t>(
            static_cast<float>(output_acc[tile][element][0]) * previous_scale);
        output_acc[tile][element][1] = static_cast<half_t>(
            static_cast<float>(output_acc[tile][element][1]) * previous_scale);
      }
    }

    float local_sum = 0.0f;
#pragma unroll
    for (int key_tile = 0; key_tile < INT8_WMMA_K_BATCH / 16; ++key_tile) {
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const float score = scores[key_tile][element];
        const float probability =
            has_data && isfinite(score) ? expf(score - next_max) : 0.0f;
        scores[key_tile][element] = probability;
        local_sum += probability;
      }
    }
    const float batch_sum = local_sum + int8_wmma_lane_xor16(local_sum);
    running_sum = previous_scale * running_sum + batch_sum;
    running_max = has_data ? next_max : running_max;

    // Stage V dequantized to fp16 into the same reused tile.
    for (int pack = linear_tid;
         pack < INT8_WMMA_K_BATCH * (INT8_WMMA_HEAD_DIM / 8);
         pack += 32 * INT8_WMMA_WAVES) {
      const int key_local = pack / (INT8_WMMA_HEAD_DIM / 8);
      const int dim = (pack - key_local * (INT8_WMMA_HEAD_DIM / 8)) * 8;
      const int plane = plane_staged[key_local];
      half_t values[8];
      if (plane >= 0) {
        const float v_s = vs_staged[key_local];
        const int8_t* vptr = value_cache + plane + dim;
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          values[element] =
              static_cast<half_t>(static_cast<float>(vptr[element]) * v_s);
        }
      } else {
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          values[element] = static_cast<half_t>(0.0f);
        }
      }
      *reinterpret_cast<half8_t*>(
          &kv_tile[key_local * INT8_WMMA_STRIDE + dim]) =
          *reinterpret_cast<const half8_t*>(values);
    }
    __syncthreads();

#pragma unroll
    for (int key_tile = 0; key_tile < INT8_WMMA_K_BATCH / 16; ++key_tile) {
      half2_t probability_pairs[8];
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const float own = scores[key_tile][element];
        const float partner = int8_wmma_lane_xor16(own);
        probability_pairs[element][lane >> 4] = static_cast<half_t>(own);
        probability_pairs[element][(lane >> 4) ^ 1] =
            static_cast<half_t>(partner);
      }
      const half16_t probability_fragment =
          *reinterpret_cast<const half16_t*>(probability_pairs);
#pragma unroll
      for (int dim_tile = 0; dim_tile < INT8_WMMA_HEAD_DIM / 32; ++dim_tile) {
        half2_t value_pairs[16];
        const int dim0 = dim_tile * 32 + 2 * (lane & 15);
        const int dim1 = dim0 + 1;
#pragma unroll
        for (int element = 0; element < 8; ++element) {
          const int key_row = key_tile * 16 + 2 * element;
          value_pairs[element] =
              half2_t{kv_tile[key_row * INT8_WMMA_STRIDE + dim0],
                      kv_tile[(key_row + 1) * INT8_WMMA_STRIDE + dim0]};
          value_pairs[element + 8] =
              half2_t{kv_tile[key_row * INT8_WMMA_STRIDE + dim1],
                      kv_tile[(key_row + 1) * INT8_WMMA_STRIDE + dim1]};
        }
        const half16_t* value_fragments =
            reinterpret_cast<const half16_t*>(value_pairs);
        half16_t accumulator =
            *reinterpret_cast<const half16_t*>(output_acc[dim_tile]);
        accumulator = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(
            value_fragments[0], probability_fragment, accumulator, 0);
        accumulator = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(
            value_fragments[1], probability_fragment, accumulator, 1);
        *reinterpret_cast<half16_t*>(output_acc[dim_tile]) = accumulator;
      }
    }
    __syncthreads();
  }

  if (valid_query && running_sum != 0.0f) {
    const float inverse_sum = 1.0f / running_sum;
    const int64_t gate_base =
        (static_cast<int64_t>(query_row) * INT8_WMMA_Q_HEADS + q_head) *
        gate_stride1;
    const int64_t out_base =
        (static_cast<int64_t>(query_row) * INT8_WMMA_Q_HEADS + q_head) *
            INT8_WMMA_HEAD_DIM;
#pragma unroll
    for (int dim_tile = 0; dim_tile < INT8_WMMA_HEAD_DIM / 32; ++dim_tile) {
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const int dim = dim_tile * 32 + 4 * element + 2 * (lane >> 4);
        const float g0 =
            static_cast<float>(gate[gate_base + dim * gate_stride2]);
        const float g1 = static_cast<float>(
            gate[gate_base + (dim + 1) * gate_stride2]);
        const float o0 =
            static_cast<float>(output_acc[dim_tile][element][0]) * inverse_sum;
        const float o1 =
            static_cast<float>(output_acc[dim_tile][element][1]) * inverse_sum;
        out[out_base + dim] = float_to_bf16_bits(o0 * sigmoid_f32(g0));
        out[out_base + dim + 1] = float_to_bf16_bits(o1 * sigmoid_f32(g1));
      }
    }
  }
}

}  // namespace

// Tree-aware variant of qwen35_paged_full_attn_prefill_gqa_gate_fp16_kernel.// Tree-aware variant of qwen35_paged_full_attn_prefill_gqa_gate_fp16_kernel.// Tree-aware variant of qwen35_paged_full_attn_prefill_gqa_gate_fp16_kernel.
// Identical to the chain kernel except for the per-row ancestor mask applied
// to verifier rows whose K/V live at global positions [tree_committed_count,
// tree_committed_count + rows).  Positions strictly below tree_committed_count
// are committed context shared by all verifier rows; the mask only filters
// the verifier K/V block.  The mask layout is [rows, rows] uint8 with
// ancestor_mask[row * rows + j] == 1 iff verifier row `j` is an ancestor of
// verifier row `row` in the tree (a row is its own ancestor).
template <bool SHORT_BLOCK256>
__global__ void qwen35_paged_full_attn_prefill_gqa_gate_tree_fp16_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const half_t* __restrict__ gate,
    half_t* __restrict__ out,
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_counts,
    const int64_t* __restrict__ row_positions,
    const uint8_t* __restrict__ ancestor_mask,
    const int64_t* __restrict__ tree_committed_count_ptr,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale) {
  const int64_t q_head = blockIdx.x;
  // Longest causal prefix first; per-row work is unchanged.
  const int64_t row =
      static_cast<int64_t>(gridDim.y) - 1 - static_cast<int64_t>(blockIdx.y);
  if (q_head >= num_q_heads || row >= rows) {
    return;
  }
  // Device-resident so HIP-graph replays see the per-cycle committed count
  // (#107: a by-value count is frozen at capture).
  const int64_t tree_committed_count = tree_committed_count_ptr[0];
  int64_t context_len = context_counts[row];
  if (context_len <= 0) {
    return;
  }
  context_len = context_len > max_context_len ? max_context_len : context_len;
  const int64_t causal_position = row_positions ? row_positions[row] : (context_counts[row] - 1);
  if (causal_position < 0) {
    return;
  }
  const int64_t causal_len = causal_position + 1;
  const int64_t visible_len = context_len < causal_len ? context_len : causal_len;
  if (visible_len <= 0) {
    return;
  }

  extern __shared__ float shared[];
  float* scores = shared;
  float* partial = scores + max_context_len;
  float* q_shared = partial + blockDim.x;
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const float* q = query + (row * num_q_heads + q_head) * head_dim;
  const int32_t* row_table = block_tables + row * block_table_len;
  const uint8_t* row_mask = ancestor_mask + row * rows;
  const bool block_size_256 = block_size == 256;
  int64_t short_physical_block0 = -1;
  int64_t short_physical_block1 = -1;
  if constexpr (SHORT_BLOCK256) {
    short_physical_block0 = block_table_len > 0 ? static_cast<int64_t>(row_table[0]) : -1;
    short_physical_block1 = block_table_len > 1 ? static_cast<int64_t>(row_table[1]) : -1;
  }

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    q_shared[dim] = bf16_bits_to_float(float_to_bf16_bits(q[dim]));
  }
  __syncthreads();

  float local_max = -3.4028234663852886e38f;
  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    // Tree mask: only the verifier-row segment [tree_committed_count,
    // tree_committed_count + rows) is filtered.  Committed context positions
    // [0, tree_committed_count) are visible to every row.
    if (token >= tree_committed_count) {
      const int64_t row_offset = token - tree_committed_count;
      if (row_offset >= rows || row_mask[row_offset] == 0) {
        scores[token] = -3.4028234663852886e38f;
        continue;
      }
    }
    int64_t block_offset;
    int64_t physical_block;
    if constexpr (SHORT_BLOCK256) {
      const int64_t logical_block = token >> 8;
      block_offset = token & 255;
      physical_block = (logical_block == 0) ? short_physical_block0 : short_physical_block1;
    } else {
      const int64_t logical_block = block_size_256 ? (token >> 8) : (token / block_size);
      if (logical_block >= block_table_len) {
        scores[token] = -3.4028234663852886e38f;
        continue;
      }
      block_offset = block_size_256 ? (token & 255) : (token - logical_block * block_size);
      physical_block = static_cast<int64_t>(row_table[logical_block]);
    }
    if (physical_block < 0) {
      scores[token] = -3.4028234663852886e38f;
      continue;
    }
    const int64_t k_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim;
    float acc = 0.0f;
    if ((head_dim & 7) == 0) {
      acc = paged_key_dot_vec8(q_shared, key_cache, k_offset, head_dim);
    } else {
      for (int64_t dim = 0; dim < head_dim; ++dim) {
        acc += q_shared[dim] * bf16_bits_to_float(key_cache[k_offset + dim]);
      }
    }
    const float score = acc * scale;
    scores[token] = score;
    local_max = fmaxf(local_max, score);
  }
  partial[threadIdx.x] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = partial[0];
  // barrier before reusing partial: every thread must have read the
  // pass-1 row max before any thread overwrites partial with its
  // partial exponential sum.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    const float value = expf(scores[token] - max_score);
    scores[token] = value;
    local_sum += value;
  }
  partial[threadIdx.x] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_denom = 1.0f / fmaxf(partial[0], 1.0e-20f);

  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    scores[token] *= inv_denom;
  }
  __syncthreads();

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < visible_len; ++token) {
      // Masked positions already have scores[token] == 0 after the softmax
      // (exp(-INF) == 0), so they contribute nothing to the V sum.  Skip the
      // V load when the mask is zero to avoid touching cache lines that may
      // belong to sibling-tree rows.
      if (token >= tree_committed_count) {
        const int64_t row_offset = token - tree_committed_count;
        if (row_offset >= rows || row_mask[row_offset] == 0) {
          continue;
        }
      }
      int64_t block_offset;
      int64_t physical_block;
      if constexpr (SHORT_BLOCK256) {
        const int64_t logical_block = token >> 8;
        block_offset = token & 255;
        physical_block = (logical_block == 0) ? short_physical_block0 : short_physical_block1;
      } else {
        const int64_t logical_block = block_size_256 ? (token >> 8) : (token / block_size);
        if (logical_block >= block_table_len) {
          continue;
        }
        block_offset = block_size_256 ? (token & 255) : (token - logical_block * block_size);
        physical_block = static_cast<int64_t>(row_table[logical_block]);
      }
      if (physical_block < 0) {
        continue;
      }
      const int64_t v_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[token] * bf16_bits_to_float(value_cache[v_offset]);
    }
    const int64_t gate_idx = (row * num_q_heads + q_head) * gate_stride1 + dim * gate_stride2;
    const float gate_v = static_cast<float>(gate[gate_idx]);
    const float attn_bf16 = bf16_bits_to_float(float_to_bf16_bits(acc));
    out[(row * num_q_heads + q_head) * head_dim + dim] = static_cast<half_t>(attn_bf16 * sigmoid_f32(gate_v));
  }
}

__global__ void qwen35_paged_full_attn_prefill_varlen_gqa_gate_fp16_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const half_t* __restrict__ gate,
    half_t* __restrict__ out,
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_counts,
    const int64_t* __restrict__ row_positions,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_k,
    int64_t rows,
    int64_t segments,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale) {
  const int64_t q_head = blockIdx.x;
  // Longest causal prefix first; per-row work is unchanged.
  const int64_t row =
      static_cast<int64_t>(gridDim.y) - 1 - static_cast<int64_t>(blockIdx.y);
  if (q_head >= num_q_heads || row >= rows) {
    return;
  }

  int64_t segment = -1;
  for (int64_t idx = 0; idx < segments; ++idx) {
    const int64_t start = static_cast<int64_t>(cu_seqlens_q[idx]);
    const int64_t end = static_cast<int64_t>(cu_seqlens_q[idx + 1]);
    if (row >= start && row < end) {
      segment = idx;
      break;
    }
  }
  if (segment < 0) {
    return;
  }
  const int64_t q_start = static_cast<int64_t>(cu_seqlens_q[segment]);
  const int64_t k_prev = static_cast<int64_t>(cu_seqlens_k[segment]);
  const int64_t k_end = static_cast<int64_t>(cu_seqlens_k[segment + 1]);
  const int64_t k_len = k_end - k_prev;
  if (k_len <= 0) {
    return;
  }

  int64_t context_len = context_counts[row];
  if (context_len <= 0) {
    return;
  }
  context_len = context_len > max_context_len ? max_context_len : context_len;
  const int64_t causal_position = row_positions ? row_positions[row] : (context_counts[row] - 1);
  if (causal_position < 0) {
    return;
  }
  const int64_t segment_position_start = row_positions ? row_positions[q_start] : 0;
  const int64_t segment_visible_limit = segment_position_start + k_len;
  int64_t visible_len = context_len < (causal_position + 1) ? context_len : (causal_position + 1);
  visible_len = visible_len < segment_visible_limit ? visible_len : segment_visible_limit;
  if (visible_len <= 0) {
    return;
  }

  extern __shared__ float shared[];
  float* scores = shared;
  float* partial = scores + max_context_len;
  float* q_shared = partial + blockDim.x;
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const float* q = query + (row * num_q_heads + q_head) * head_dim;
  const int32_t* row_table = block_tables + row * block_table_len;

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    q_shared[dim] = bf16_bits_to_float(float_to_bf16_bits(q[dim]));
  }
  __syncthreads();

  float local_max = -3.4028234663852886e38f;
  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    const int64_t logical_block = token / block_size;
    if (logical_block >= block_table_len) {
      scores[token] = -3.4028234663852886e38f;
      continue;
    }
    const int64_t block_offset = token - logical_block * block_size;
    const int64_t physical_block = static_cast<int64_t>(row_table[logical_block]);
    if (physical_block < 0) {
      scores[token] = -3.4028234663852886e38f;
      continue;
    }
    const int64_t k_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim;
    float acc = 0.0f;
    if ((head_dim & 7) == 0) {
      acc = paged_key_dot_vec8(q_shared, key_cache, k_offset, head_dim);
    } else {
      for (int64_t dim = 0; dim < head_dim; ++dim) {
        acc += q_shared[dim] * bf16_bits_to_float(key_cache[k_offset + dim]);
      }
    }
    const float score = acc * scale;
    scores[token] = score;
    local_max = fmaxf(local_max, score);
  }
  partial[threadIdx.x] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = partial[0];
  // barrier before reusing partial: every thread must have read the
  // pass-1 row max before any thread overwrites partial with its
  // partial exponential sum.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    const float value = expf(scores[token] - max_score);
    scores[token] = value;
    local_sum += value;
  }
  partial[threadIdx.x] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_denom = 1.0f / fmaxf(partial[0], 1.0e-20f);

  for (int64_t token = threadIdx.x; token < visible_len; token += blockDim.x) {
    scores[token] *= inv_denom;
  }
  __syncthreads();

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < visible_len; ++token) {
      const int64_t logical_block = token / block_size;
      if (logical_block >= block_table_len) {
        continue;
      }
      const int64_t block_offset = token - logical_block * block_size;
      const int64_t physical_block = static_cast<int64_t>(row_table[logical_block]);
      if (physical_block < 0) {
        continue;
      }
      const int64_t v_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[token] * bf16_bits_to_float(value_cache[v_offset]);
    }
    const int64_t gate_idx = (row * num_q_heads + q_head) * gate_stride1 + dim * gate_stride2;
    const float gate_v = static_cast<float>(gate[gate_idx]);
    const float attn_bf16 = bf16_bits_to_float(float_to_bf16_bits(acc));
    out[(row * num_q_heads + q_head) * head_dim + dim] = static_cast<half_t>(attn_bf16 * sigmoid_f32(gate_v));
  }
}


template <typename scalar_t>
__global__ void qwen35_paged_full_attn_decode_split_k_reduce_gate_kernel(
    const float* __restrict__ partial_out,   // [num_q_heads, num_splits, head_dim]
    const float* __restrict__ partial_m,     // [num_q_heads, num_splits]
    const float* __restrict__ partial_l,     // [num_q_heads, num_splits]
    const scalar_t* __restrict__ gate,       // [1, num_q_heads, head_dim] view-compatible
    scalar_t* __restrict__ out,              // [1, num_q_heads * head_dim]
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2) {
  const int64_t q_head = blockIdx.x;

  extern __shared__ float sred[];
  float* sm = sred;
  float* sl = sred + num_splits;
  float* sw = sl + num_splits;
  float* scalar = sw + num_splits;

  for (int64_t i = threadIdx.x; i < num_splits; i += blockDim.x) {
    sm[i] = partial_m[q_head * num_splits + i];
    sl[i] = partial_l[q_head * num_splits + i];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) >= head_dim) {
    return;
  }
  const int64_t dim = threadIdx.x;

  // Keep the original one-thread schedule through 256 splits: the extra
  // barriers cost more than the independent work at short and mid contexts.
  if (num_splits <= blockDim.x) {
    if (threadIdx.x == 0) {
      float m_global = -3.4028234663852886e38f;
      for (int64_t s = 0; s < num_splits; ++s) {
        m_global = fmaxf(m_global, sm[s]);
      }
      float l_global = 0.0f;
      for (int64_t s = 0; s < num_splits; ++s) {
        const float li = sl[s];
        const float weight = (li > 0.0f) ? expf(sm[s] - m_global) : 0.0f;
        sw[s] = weight;
        l_global += li * weight;
      }
      const float inv_l = 1.0f / fmaxf(l_global, 1.0e-20f);
      for (int64_t s = 0; s < num_splits; ++s) {
        sw[s] *= inv_l;
      }
    }
    __syncthreads();
  } else {
    // Parallelize only the independent exponentials and normalization
    // multiplies. The max, denominator sum, and final output accumulation stay
    // serial and in the original split order so the BF16/FP16 result is exact.
    if (threadIdx.x == 0) {
      float m_global = -3.4028234663852886e38f;
      for (int64_t s = 0; s < num_splits; ++s) {
        m_global = fmaxf(m_global, sm[s]);
      }
      scalar[0] = m_global;
    }
    __syncthreads();

    const float m_global = scalar[0];
    for (int64_t s = threadIdx.x; s < num_splits; s += blockDim.x) {
      const float li = sl[s];
      sw[s] = (li > 0.0f) ? expf(sm[s] - m_global) : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      float l_global = 0.0f;
      for (int64_t s = 0; s < num_splits; ++s) {
        l_global += sl[s] * sw[s];
      }
      scalar[0] = 1.0f / fmaxf(l_global, 1.0e-20f);
    }
    __syncthreads();

    const float inv_l = scalar[0];
    for (int64_t s = threadIdx.x; s < num_splits; s += blockDim.x) {
      sw[s] *= inv_l;
    }
    __syncthreads();
  }

  float acc = 0.0f;
  for (int64_t s = 0; s < num_splits; ++s) {
    acc += partial_out[(q_head * num_splits + s) * head_dim + dim] * sw[s];
  }

  const int64_t gate_idx = q_head * gate_stride1 + dim * gate_stride2;
  const float gate_v = scalar_to_float_qwen35(gate[gate_idx]);
  out[q_head * head_dim + dim] = static_cast<scalar_t>(acc * sigmoid_f32(gate_v));
}


__global__ void qwen35_paged_full_attn_decode_split_k_prepare_weights_kernel(
    float* __restrict__ partial_m,           // [num_q_heads, num_splits], overwritten with normalized weights
    const float* __restrict__ partial_l,     // [num_q_heads, num_splits]
    int64_t num_splits) {
  const int64_t q_head = blockIdx.x;
  const int64_t base = q_head * num_splits;
  __shared__ float reduction[256];

  float local_max = -3.4028234663852886e38f;
  for (int64_t s = threadIdx.x; s < num_splits; s += blockDim.x) {
    local_max = fmaxf(local_max, partial_m[base + s]);
  }
  reduction[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float m_global = reduction[0];

  float local_l = 0.0f;
  for (int64_t s = threadIdx.x; s < num_splits; s += blockDim.x) {
    const float li = partial_l[base + s];
    const float weight = (li > 0.0f) ? expf(partial_m[base + s] - m_global) : 0.0f;
    partial_m[base + s] = weight;
    local_l += li * weight;
  }
  reduction[threadIdx.x] = local_l;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_l = 1.0f / fmaxf(reduction[0], 1.0e-20f);
  for (int64_t s = threadIdx.x; s < num_splits; s += blockDim.x) {
    partial_m[base + s] *= inv_l;
  }
}


template <typename scalar_t>
__global__ void qwen35_paged_full_attn_decode_split_k_parallel_output_gate_kernel(
    const float* __restrict__ partial_out,   // [num_q_heads, num_splits, head_dim]
    const float* __restrict__ split_weights, // [num_q_heads, num_splits]
    const scalar_t* __restrict__ gate,       // [1, num_q_heads, head_dim] view-compatible
    scalar_t* __restrict__ out,              // [1, num_q_heads * head_dim]
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2) {
  constexpr int dims_per_block = 32;
  constexpr int split_workers = 8;
  const int lane = threadIdx.x % dims_per_block;
  const int worker = threadIdx.x / dims_per_block;
  const int64_t q_head = blockIdx.x;
  const int64_t dim = static_cast<int64_t>(blockIdx.y) * dims_per_block + lane;
  const int64_t splits_per_worker = (num_splits + split_workers - 1) / split_workers;
  const int64_t split_begin = static_cast<int64_t>(worker) * splits_per_worker;
  const int64_t split_end = min(num_splits, split_begin + splits_per_worker);
  const int64_t split_base = q_head * num_splits;

  float acc = 0.0f;
  if (dim < head_dim) {
    for (int64_t s = split_begin; s < split_end; ++s) {
      acc += partial_out[(split_base + s) * head_dim + dim] * split_weights[split_base + s];
    }
  }
  __shared__ float partial[split_workers * dims_per_block];
  partial[worker * dims_per_block + lane] = acc;
  __syncthreads();

  if (worker == 0 && dim < head_dim) {
    float total = partial[lane];
#pragma unroll
    for (int split_worker = 1; split_worker < split_workers; ++split_worker) {
      total += partial[split_worker * dims_per_block + lane];
    }
    const int64_t gate_idx = q_head * gate_stride1 + dim * gate_stride2;
    const float gate_v = scalar_to_float_qwen35(gate[gate_idx]);
    out[q_head * head_dim + dim] = static_cast<scalar_t>(total * sigmoid_f32(gate_v));
  }
}


template <typename scalar_t>
__global__ void qwen35_paged_full_attn_decode_split_k_reduce_gate_batch_kernel(
    const float* __restrict__ partial_out,   // [rows, num_q_heads, num_splits, head_dim]
    const float* __restrict__ partial_m,     // [rows, num_q_heads, num_splits]
    const float* __restrict__ partial_l,     // [rows, num_q_heads, num_splits]
    const scalar_t* __restrict__ gate,       // [rows, num_q_heads, head_dim] view-compatible
    scalar_t* __restrict__ out,              // [rows, num_q_heads * head_dim]
    int64_t rows,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    const int64_t* __restrict__ context_len_ptr,
    int64_t chunk_size) {
  const int64_t q_head = blockIdx.x;
  const int64_t row = blockIdx.y;
  if (row >= rows) {
    return;
  }

  // Valid splits form the prefix [0, ceil(context_len/chunk_size)). Batch
  // context kernels leave invalid partials unwritten, so never read them.
  // A null bounds pointer keeps the legacy whole-num_splits behavior.
  int64_t valid_splits = num_splits;
  if (context_len_ptr != nullptr && chunk_size > 0) {
    const int64_t need = (context_len_ptr[row] + chunk_size - 1) / chunk_size;
    valid_splits = need < num_splits ? need : num_splits;
  }

  extern __shared__ float sred[];
  float* sm = sred;
  float* sl = sred + num_splits;
  float* sw = sl + num_splits;
  const int64_t partial_base = (row * gridDim.x + q_head) * num_splits;

  for (int64_t i = threadIdx.x; i < valid_splits; i += blockDim.x) {
    sm[i] = partial_m[partial_base + i];
    sl[i] = partial_l[partial_base + i];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) >= head_dim) {
    return;
  }
  const int64_t dim = threadIdx.x;

  if (threadIdx.x == 0) {
    float m_global = -3.4028234663852886e38f;
    for (int64_t s = 0; s < valid_splits; ++s) {
      m_global = fmaxf(m_global, sm[s]);
    }
    float l_global = 0.0f;
    for (int64_t s = 0; s < valid_splits; ++s) {
      const float li = sl[s];
      const float weight = (li > 0.0f) ? expf(sm[s] - m_global) : 0.0f;
      sw[s] = weight;
      l_global += li * weight;
    }
    const float inv_l = 1.0f / fmaxf(l_global, 1.0e-20f);
    for (int64_t s = 0; s < valid_splits; ++s) {
      sw[s] *= inv_l;
    }
  }
  __syncthreads();

  float acc = 0.0f;
  for (int64_t s = 0; s < valid_splits; ++s) {
    acc += partial_out[(partial_base + s) * head_dim + dim] * sw[s];
  }

  const int64_t gate_idx = (row * gridDim.x + q_head) * gate_stride1 + dim * gate_stride2;
  const float gate_v = scalar_to_float_qwen35(gate[gate_idx]);
  out[(row * gridDim.x + q_head) * head_dim + dim] = static_cast<scalar_t>(acc * sigmoid_f32(gate_v));
}


template <typename scalar_t>
__global__ void qwen35_paged_full_attn_decode_split_k_reduce_gate_batch_strided_kernel(
    const float* __restrict__ partial_out,   // [rows, num_q_heads, num_splits, head_dim]
    const float* __restrict__ partial_m,     // [rows, num_q_heads, num_splits]
    const float* __restrict__ partial_l,     // [rows, num_q_heads, num_splits]
    const scalar_t* __restrict__ gate,
    scalar_t* __restrict__ out,
    int64_t rows,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_row_stride,
    int64_t gate_head_stride,
    int64_t gate_dim_stride,
    int64_t out_row_stride,
    int64_t out_head_stride,
    int64_t out_dim_stride,
    const int64_t* __restrict__ context_len_ptr,
    int64_t chunk_size) {
  const int64_t q_head = blockIdx.x;
  const int64_t row = blockIdx.y;
  if (row >= rows) {
    return;
  }

  // Valid splits form the prefix [0, ceil(context_len/chunk_size)); see the
  // non-strided batch reducer. Null bounds pointer keeps legacy behavior.
  int64_t valid_splits = num_splits;
  if (context_len_ptr != nullptr && chunk_size > 0) {
    const int64_t need = (context_len_ptr[row] + chunk_size - 1) / chunk_size;
    valid_splits = need < num_splits ? need : num_splits;
  }

  extern __shared__ float sred[];
  float* sm = sred;
  float* sl = sred + num_splits;
  float* sw = sl + num_splits;
  const int64_t partial_base = (row * gridDim.x + q_head) * num_splits;

  for (int64_t i = threadIdx.x; i < valid_splits; i += blockDim.x) {
    sm[i] = partial_m[partial_base + i];
    sl[i] = partial_l[partial_base + i];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) >= head_dim) {
    return;
  }
  const int64_t dim = threadIdx.x;

  if (threadIdx.x == 0) {
    float m_global = -3.4028234663852886e38f;
    for (int64_t s = 0; s < valid_splits; ++s) {
      m_global = fmaxf(m_global, sm[s]);
    }
    float l_global = 0.0f;
    for (int64_t s = 0; s < valid_splits; ++s) {
      const float li = sl[s];
      const float weight = (li > 0.0f) ? expf(sm[s] - m_global) : 0.0f;
      sw[s] = weight;
      l_global += li * weight;
    }
    const float inv_l = 1.0f / fmaxf(l_global, 1.0e-20f);
    for (int64_t s = 0; s < valid_splits; ++s) {
      sw[s] *= inv_l;
    }
  }
  __syncthreads();

  float acc = 0.0f;
  for (int64_t s = 0; s < valid_splits; ++s) {
    acc += partial_out[(partial_base + s) * head_dim + dim] * sw[s];
  }

  const int64_t gate_idx =
      row * gate_row_stride + q_head * gate_head_stride + dim * gate_dim_stride;
  const int64_t out_idx =
      row * out_row_stride + q_head * out_head_stride + dim * out_dim_stride;
  const float gate_v = scalar_to_float_qwen35(gate[gate_idx]);
  out[out_idx] = static_cast<scalar_t>(acc * sigmoid_f32(gate_v));
}


bool valid_dense_attn_shape(
    int64_t max_context_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim) {
  return max_context_len > 0 && num_q_heads > 0 && num_kv_heads > 0 &&
      (num_q_heads % num_kv_heads) == 0 && head_dim > 0 && head_dim <= 256;
}

bool valid_paged_attn_shape(
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim) {
  return max_context_len > 0 && block_size == 256 && block_table_len > 0 &&
      num_q_heads > 0 && num_kv_heads > 0 && (num_q_heads % num_kv_heads) == 0 &&
      head_dim > 0 && head_dim <= 256 && ((max_context_len + block_size - 1) / block_size) <= block_table_len;
}


__global__ void qwen35_full_attn_gate_mul_bf16_to_bf16_kernel(
    const uint16_t* attn,
    const uint16_t* gate,
    uint16_t* out,
    int64_t total) {
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const float gated = bf16_bits_to_float(attn[idx]) * sigmoid_f32(bf16_bits_to_float(gate[idx]));
    out[idx] = float_to_bf16_bits(gated);
  }
}

template <typename scale_t, int64_t q_per_kv, int64_t num_q_heads, int64_t num_kv_heads>
__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_kernel(
    const float* __restrict__ query,         // [1, num_q_heads, 256]
    const int8_t* __restrict__ key_cache,    // [num_blocks, 256, num_kv_heads, 256]
    const int8_t* __restrict__ value_cache,
    const scale_t* __restrict__ k_scale,     // [num_blocks, 256, num_kv_heads]
    const scale_t* __restrict__ v_scale,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t chunk_size,
    int64_t num_splits,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t block_size = 256;
  const int64_t kv_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  if (kv_head >= num_kv_heads || split_idx >= num_splits) {
    return;
  }

  const int64_t context_len = *context_len_ptr;
  const int64_t token_start = split_idx * chunk_size;
  const int64_t q_base = kv_head * q_per_kv;

  if (token_start >= context_len) {
    if (threadIdx.x == 0) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_m[partial_idx] = -3.4028234663852886e38f;
        partial_l[partial_idx] = 0.0f;
      }
    }
    if (static_cast<int64_t>(threadIdx.x) < head_dim) {
      const int64_t dim = threadIdx.x;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_out[partial_idx * head_dim + dim] = 0.0f;
      }
    }
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;                          // [q_per_kv, chunk_size]
  const int num_warps = blockDim.x / warpSize;
  float* partial = scores + q_per_kv * chunk_size;  // [q_per_kv, num_warps]
  float* q_shared = partial + q_per_kv * num_warps; // [q_per_kv, 256]
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + q_per_kv * head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  for (int64_t h = 0; h < q_per_kv; ++h) {
    q_shared[h * head_dim + threadIdx.x] = query[(q_base + h) * head_dim + threadIdx.x];
  }
  if (threadIdx.x == 0) {
    const int64_t start_block = token_start >> 8;
    const int64_t start_block_offset = token_start & 255;
    const int64_t blocks_in_chunk = (start_block_offset + chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[start_block];
    bool contiguous_blocks = true;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[start_block + b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);
  const int64_t contiguous_token_base = (token_start >> 8) << 8;

  float local_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_max[h] = -3.4028234663852886e38f;
  }

  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    const int64_t token = token_start + lt;
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + (token - contiguous_token_base);
    } else {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    const int64_t scale_offset = token_offset * num_kv_heads + kv_head;
    const float key_s = scalar_to_float_qwen35(k_scale[scale_offset]);
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      const float k0 = static_cast<float>(key_cache[k_offset + dim + 0]) * key_s;
      const float k1 = static_cast<float>(key_cache[k_offset + dim + 1]) * key_s;
      const float k2 = static_cast<float>(key_cache[k_offset + dim + 2]) * key_s;
      const float k3 = static_cast<float>(key_cache[k_offset + dim + 3]) * key_s;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float* q = q_shared + h * head_dim + dim;
        acc[h] += q[0] * k0;
        acc[h] += q[1] * k1;
        acc[h] += q[2] * k2;
        acc[h] += q[3] * k3;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] += __shfl_down(acc[h], offset);
      }
    }
    if (lane_id == 0) {
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float score = acc[h] * scale;
        scores[h * chunk_size + lt] = score;
        local_max[h] = fmaxf(local_max[h], score);
      }
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_max[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_max = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x]
                                                 : -3.4028234663852886e38f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_max;
      }
    }
  }
  __syncthreads();

  float chunk_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_max[h] = partial[h * num_warps];
  }
  __syncthreads();

  float local_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_sum[h] = 0.0f;
    for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
      const float e = expf(scores[h * chunk_size + lt] - chunk_max[h]);
      scores[h * chunk_size + lt] = e;
      local_sum[h] += e;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      local_sum[h] += __shfl_down(local_sum[h], offset);
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_sum[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_sum = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down(warp_sum, offset);
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_sum;
      }
    }
  }
  __syncthreads();

  float chunk_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_sum[h] = partial[h * num_warps];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    if (contiguous_blocks) {
      const int64_t v_base = ((base_physical_block << 8) * num_kv_heads + kv_head) * head_dim + dim;
      constexpr int64_t v_stride = num_kv_heads * head_dim;
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t local_token_offset = token_start + lt - contiguous_token_base;
        const int64_t token_offset = (base_physical_block << 8) + local_token_offset;
        const int64_t scale_offset = token_offset * num_kv_heads + kv_head;
        const float v = static_cast<float>(value_cache[v_base + local_token_offset * v_stride]) * scalar_to_float_qwen35(v_scale[scale_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    } else {
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t token_offset = static_cast<int64_t>(token_offsets[lt]);
        const int64_t v_offset = (token_offset * num_kv_heads + kv_head) * head_dim + dim;
        const int64_t scale_offset = token_offset * num_kv_heads + kv_head;
        const float v = static_cast<float>(value_cache[v_offset]) * scalar_to_float_qwen35(v_scale[scale_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    }
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_out[partial_idx * head_dim + dim] = acc[h];
    }
  }

  if (threadIdx.x == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_m[partial_idx] = chunk_max[h];
      partial_l[partial_idx] = chunk_sum[h];
    }
  }
}

template <typename scale_t, int64_t q_per_kv, int64_t num_q_heads, int64_t num_kv_heads, bool shared_table = false>
__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_batch_kernel(
    const float* __restrict__ query,         // strided [rows, num_q_heads, 256]
    const int8_t* __restrict__ key_cache,    // [num_blocks, 256, num_kv_heads, 256]
    const int8_t* __restrict__ value_cache,
    const scale_t* __restrict__ k_scale,     // [num_blocks, 256, num_kv_heads]
    const scale_t* __restrict__ v_scale,
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t rows,
    int64_t query_row_stride,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_table_len,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t block_size = 256;
  const int64_t kv_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  const int64_t row = blockIdx.z;
  if (kv_head >= num_kv_heads || split_idx >= num_splits || row >= rows) {
    return;
  }

  const int64_t context_len = context_len_ptr[row];
  const int64_t token_start = split_idx * chunk_size;
  const int64_t q_base = kv_head * q_per_kv;
  const int32_t* __restrict__ block_table = block_tables + (shared_table ? 0 : row * block_table_len);

  if (token_start >= context_len) {
    // Empty split: the strided batch gate reducer bounds each row by its live
    // count, so invalid partials are never read and need no sentinel zeroing.
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;                          // [q_per_kv, chunk_size]
  const int num_warps = blockDim.x / warpSize;
  float* partial = scores + q_per_kv * chunk_size;  // [q_per_kv, num_warps]
  float* q_shared = partial + q_per_kv * num_warps; // [q_per_kv, 256]
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + q_per_kv * head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  for (int64_t h = 0; h < q_per_kv; ++h) {
    q_shared[h * head_dim + threadIdx.x] = query[row * query_row_stride + (q_base + h) * head_dim + threadIdx.x];
  }
  if (threadIdx.x == 0) {
    const int64_t start_block = token_start >> 8;
    const int64_t start_block_offset = token_start & 255;
    const int64_t blocks_in_chunk = (start_block_offset + chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[start_block];
    bool contiguous_blocks = true;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[start_block + b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);
  const int64_t contiguous_token_base = (token_start >> 8) << 8;

  float local_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_max[h] = -3.4028234663852886e38f;
  }

  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    const int64_t token = token_start + lt;
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + (token - contiguous_token_base);
    } else {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    const int64_t scale_offset = token_offset * num_kv_heads + kv_head;
    const float key_s = scalar_to_float_qwen35(k_scale[scale_offset]);
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      const float k0 = static_cast<float>(key_cache[k_offset + dim + 0]) * key_s;
      const float k1 = static_cast<float>(key_cache[k_offset + dim + 1]) * key_s;
      const float k2 = static_cast<float>(key_cache[k_offset + dim + 2]) * key_s;
      const float k3 = static_cast<float>(key_cache[k_offset + dim + 3]) * key_s;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float* q = q_shared + h * head_dim + dim;
        acc[h] += q[0] * k0;
        acc[h] += q[1] * k1;
        acc[h] += q[2] * k2;
        acc[h] += q[3] * k3;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] += __shfl_down(acc[h], offset);
      }
    }
    if (lane_id == 0) {
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float score = acc[h] * scale;
        scores[h * chunk_size + lt] = score;
        local_max[h] = fmaxf(local_max[h], score);
      }
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_max[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_max = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x]
                                                 : -3.4028234663852886e38f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_max;
      }
    }
  }
  __syncthreads();

  float chunk_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_max[h] = partial[h * num_warps];
  }
  __syncthreads();

  float local_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_sum[h] = 0.0f;
    for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
      const float e = expf(scores[h * chunk_size + lt] - chunk_max[h]);
      scores[h * chunk_size + lt] = e;
      local_sum[h] += e;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      local_sum[h] += __shfl_down(local_sum[h], offset);
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_sum[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_sum = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down(warp_sum, offset);
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_sum;
      }
    }
  }
  __syncthreads();

  float chunk_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_sum[h] = partial[h * num_warps];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    if (contiguous_blocks) {
      const int64_t v_base = ((base_physical_block << 8) * num_kv_heads + kv_head) * head_dim + dim;
      constexpr int64_t v_stride = num_kv_heads * head_dim;
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t local_token_offset = token_start + lt - contiguous_token_base;
        const int64_t token_offset = (base_physical_block << 8) + local_token_offset;
        const int64_t scale_offset = token_offset * num_kv_heads + kv_head;
        const float v = static_cast<float>(value_cache[v_base + local_token_offset * v_stride]) * scalar_to_float_qwen35(v_scale[scale_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    } else {
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t token_offset = static_cast<int64_t>(token_offsets[lt]);
        const int64_t v_offset = (token_offset * num_kv_heads + kv_head) * head_dim + dim;
        const int64_t scale_offset = token_offset * num_kv_heads + kv_head;
        const float v = static_cast<float>(value_cache[v_offset]) * scalar_to_float_qwen35(v_scale[scale_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    }
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = ((row * num_q_heads + q_base + h) * num_splits) + split_idx;
      partial_out[partial_idx * head_dim + dim] = acc[h];
    }
  }

  if (threadIdx.x == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = ((row * num_q_heads + q_base + h) * num_splits) + split_idx;
      partial_m[partial_idx] = chunk_max[h];
      partial_l[partial_idx] = chunk_sum[h];
    }
  }
}

template <
    typename scale_t,
    int64_t q_per_kv,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t quant_group_dim,
    bool use_hadamard>
__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_groupwise_kernel(
    const float* __restrict__ query,         // [1, num_q_heads, 256]
    const int8_t* __restrict__ key_cache,    // [num_blocks, 256, num_kv_heads, 256]
    const int8_t* __restrict__ value_cache,
    const scale_t* __restrict__ k_scale,     // [num_blocks, 256, num_kv_heads, scale_groups]
    const scale_t* __restrict__ v_scale,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t chunk_size,
    int64_t num_splits,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t block_size = 256;
  const int64_t kv_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  if (kv_head >= num_kv_heads || split_idx >= num_splits) {
    return;
  }

  const int64_t context_len = *context_len_ptr;
  const int64_t token_start = split_idx * chunk_size;
  const int64_t q_base = kv_head * q_per_kv;

  if (token_start >= context_len) {
    if (threadIdx.x == 0) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_m[partial_idx] = -3.4028234663852886e38f;
        partial_l[partial_idx] = 0.0f;
      }
    }
    if (static_cast<int64_t>(threadIdx.x) < head_dim) {
      const int64_t dim = threadIdx.x;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_out[partial_idx * head_dim + dim] = 0.0f;
      }
    }
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;                          // [q_per_kv, chunk_size]
  const int num_warps = blockDim.x / warpSize;
  float* partial = scores + q_per_kv * chunk_size;  // [q_per_kv, num_warps]
  float* q_shared = partial + q_per_kv * num_warps; // [q_per_kv, 256]
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + q_per_kv * head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  for (int64_t h = 0; h < q_per_kv; ++h) {
    float q_value = query[(q_base + h) * head_dim + threadIdx.x];
    if constexpr (use_hadamard) {
      q_value = normalized_hadamard_group32(q_value);
    }
    q_shared[h * head_dim + threadIdx.x] = q_value;
  }
  if (threadIdx.x == 0) {
    const int64_t start_block = token_start >> 8;
    const int64_t start_block_offset = token_start & 255;
    const int64_t blocks_in_chunk = (start_block_offset + chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[start_block];
    bool contiguous_blocks = true;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[start_block + b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);
  const int64_t contiguous_token_base = (token_start >> 8) << 8;

  float local_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_max[h] = -3.4028234663852886e38f;
  }

  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    const int64_t token = token_start + lt;
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + (token - contiguous_token_base);
    } else {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    constexpr int64_t scale_groups = head_dim / quant_group_dim;
    const int64_t scale_base = (token_offset * num_kv_heads + kv_head) * scale_groups;
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      const float key_s = scalar_to_float_qwen35(k_scale[scale_base + (dim / quant_group_dim)]);
      const float k0 = static_cast<float>(key_cache[k_offset + dim + 0]) * key_s;
      const float k1 = static_cast<float>(key_cache[k_offset + dim + 1]) * key_s;
      const float k2 = static_cast<float>(key_cache[k_offset + dim + 2]) * key_s;
      const float k3 = static_cast<float>(key_cache[k_offset + dim + 3]) * key_s;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float* q = q_shared + h * head_dim + dim;
        acc[h] += q[0] * k0;
        acc[h] += q[1] * k1;
        acc[h] += q[2] * k2;
        acc[h] += q[3] * k3;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] += __shfl_down(acc[h], offset);
      }
    }
    if (lane_id == 0) {
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float score = acc[h] * scale;
        scores[h * chunk_size + lt] = score;
        local_max[h] = fmaxf(local_max[h], score);
      }
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_max[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_max = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x]
                                                 : -3.4028234663852886e38f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_max;
      }
    }
  }
  __syncthreads();

  float chunk_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_max[h] = partial[h * num_warps];
  }
  __syncthreads();

  float local_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_sum[h] = 0.0f;
    for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
      const float e = expf(scores[h * chunk_size + lt] - chunk_max[h]);
      scores[h * chunk_size + lt] = e;
      local_sum[h] += e;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      local_sum[h] += __shfl_down(local_sum[h], offset);
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_sum[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_sum = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down(warp_sum, offset);
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_sum;
      }
    }
  }
  __syncthreads();

  float chunk_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_sum[h] = partial[h * num_warps];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    if (contiguous_blocks) {
      const int64_t v_base = ((base_physical_block << 8) * num_kv_heads + kv_head) * head_dim + dim;
      constexpr int64_t v_stride = num_kv_heads * head_dim;
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t local_token_offset = token_start + lt - contiguous_token_base;
        const int64_t token_offset = (base_physical_block << 8) + local_token_offset;
        constexpr int64_t scale_groups = head_dim / quant_group_dim;
        const int64_t scale_offset =
            (token_offset * num_kv_heads + kv_head) * scale_groups + (dim / quant_group_dim);
        const float v = static_cast<float>(value_cache[v_base + local_token_offset * v_stride]) * scalar_to_float_qwen35(v_scale[scale_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    } else {
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t token_offset = static_cast<int64_t>(token_offsets[lt]);
        const int64_t v_offset = (token_offset * num_kv_heads + kv_head) * head_dim + dim;
        constexpr int64_t scale_groups = head_dim / quant_group_dim;
        const int64_t scale_offset =
            (token_offset * num_kv_heads + kv_head) * scale_groups + (dim / quant_group_dim);
        const float v = static_cast<float>(value_cache[v_offset]) * scalar_to_float_qwen35(v_scale[scale_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    }
    if constexpr (use_hadamard) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] = normalized_hadamard_group32(acc[h]);
      }
    }
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_out[partial_idx * head_dim + dim] = acc[h];
    }
  }

  if (threadIdx.x == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_m[partial_idx] = chunk_max[h];
      partial_l[partial_idx] = chunk_sum[h];
    }
  }
}

template <typename scale_t, int64_t q_per_kv, int64_t num_q_heads, int64_t num_kv_heads>
__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_key_bf16_value_kernel(
    const float* __restrict__ query,         // [1, num_q_heads, 256]
    const int8_t* __restrict__ key_cache,    // [num_blocks, 256, num_kv_heads, 256]
    const uint16_t* __restrict__ value_cache,
    const scale_t* __restrict__ k_scale,     // [num_blocks, 256, num_kv_heads]
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t chunk_size,
    int64_t num_splits,
    float scale) {
  constexpr int64_t head_dim = 256;
  constexpr int64_t block_size = 256;
  const int64_t kv_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  if (kv_head >= num_kv_heads || split_idx >= num_splits) {
    return;
  }

  const int64_t context_len = *context_len_ptr;
  const int64_t token_start = split_idx * chunk_size;
  const int64_t q_base = kv_head * q_per_kv;

  if (token_start >= context_len) {
    if (threadIdx.x == 0) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_m[partial_idx] = -3.4028234663852886e38f;
        partial_l[partial_idx] = 0.0f;
      }
    }
    if (static_cast<int64_t>(threadIdx.x) < head_dim) {
      const int64_t dim = threadIdx.x;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_out[partial_idx * head_dim + dim] = 0.0f;
      }
    }
    return;
  }

  const int64_t token_end_raw = token_start + chunk_size;
  const int64_t token_end = (token_end_raw < context_len) ? token_end_raw : context_len;
  const int64_t chunk_len = token_end - token_start;

  extern __shared__ float shared[];
  float* scores = shared;                          // [q_per_kv, chunk_size]
  const int num_warps = blockDim.x / warpSize;
  float* partial = scores + q_per_kv * chunk_size;  // [q_per_kv, num_warps]
  float* q_shared = partial + q_per_kv * num_warps; // [q_per_kv, 256]
  int32_t* token_offsets = reinterpret_cast<int32_t*>(q_shared + q_per_kv * head_dim);
  int32_t* split_meta = token_offsets + chunk_size;

  for (int64_t h = 0; h < q_per_kv; ++h) {
    q_shared[h * head_dim + threadIdx.x] = query[(q_base + h) * head_dim + threadIdx.x];
  }
  if (threadIdx.x == 0) {
    const int64_t start_block = token_start >> 8;
    const int64_t start_block_offset = token_start & 255;
    const int64_t blocks_in_chunk = (start_block_offset + chunk_len + block_size - 1) >> 8;
    const int32_t base_physical_block = block_table[start_block];
    bool contiguous_blocks = true;
    for (int64_t b = 1; b < blocks_in_chunk; ++b) {
      if (block_table[start_block + b] != base_physical_block + static_cast<int32_t>(b)) {
        contiguous_blocks = false;
        break;
      }
    }
    split_meta[0] = contiguous_blocks ? 1 : 0;
    split_meta[1] = base_physical_block;
  }
  __syncthreads();

  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const bool contiguous_blocks = split_meta[0] != 0;
  const int64_t base_physical_block = static_cast<int64_t>(split_meta[1]);
  const int64_t contiguous_token_base = (token_start >> 8) << 8;

  float local_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_max[h] = -3.4028234663852886e38f;
  }

  for (int64_t lt = warp_id; lt < chunk_len; lt += num_warps) {
    const int64_t token = token_start + lt;
    int64_t token_offset;
    if (contiguous_blocks) {
      token_offset = (base_physical_block << 8) + (token - contiguous_token_base);
    } else {
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical_block = static_cast<int64_t>(block_table[logical_block]);
      token_offset = (physical_block << 8) + block_offset;
    }
    const int64_t scale_offset = token_offset * num_kv_heads + kv_head;
    const float key_s = scalar_to_float_qwen35(k_scale[scale_offset]);
    const int64_t k_offset = (token_offset * num_kv_heads + kv_head) * head_dim;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      const float k0 = static_cast<float>(key_cache[k_offset + dim + 0]) * key_s;
      const float k1 = static_cast<float>(key_cache[k_offset + dim + 1]) * key_s;
      const float k2 = static_cast<float>(key_cache[k_offset + dim + 2]) * key_s;
      const float k3 = static_cast<float>(key_cache[k_offset + dim + 3]) * key_s;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float* q = q_shared + h * head_dim + dim;
        acc[h] += q[0] * k0;
        acc[h] += q[1] * k1;
        acc[h] += q[2] * k2;
        acc[h] += q[3] * k3;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        acc[h] += __shfl_down(acc[h], offset);
      }
    }
    if (lane_id == 0) {
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const float score = acc[h] * scale;
        scores[h * chunk_size + lt] = score;
        local_max[h] = fmaxf(local_max[h], score);
      }
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_max[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_max = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x]
                                                 : -3.4028234663852886e38f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_max = fmaxf(warp_max, __shfl_down(warp_max, offset));
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_max;
      }
    }
  }
  __syncthreads();

  float chunk_max[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_max[h] = partial[h * num_warps];
  }
  __syncthreads();

  float local_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    local_sum[h] = 0.0f;
    for (int64_t lt = threadIdx.x; lt < chunk_len; lt += blockDim.x) {
      const float e = expf(scores[h * chunk_size + lt] - chunk_max[h]);
      scores[h * chunk_size + lt] = e;
      local_sum[h] += e;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      local_sum[h] += __shfl_down(local_sum[h], offset);
    }
  }
  if (lane_id == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      partial[h * num_warps + warp_id] = local_sum[h];
    }
  }
  __syncthreads();

  if (threadIdx.x < warpSize) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      float warp_sum = (threadIdx.x < num_warps) ? partial[h * num_warps + threadIdx.x] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down(warp_sum, offset);
      }
      if (threadIdx.x == 0) {
        partial[h * num_warps] = warp_sum;
      }
    }
  }
  __syncthreads();

  float chunk_sum[q_per_kv];
  for (int64_t h = 0; h < q_per_kv; ++h) {
    chunk_sum[h] = partial[h * num_warps];
  }
  __syncthreads();

  if (static_cast<int64_t>(threadIdx.x) < head_dim) {
    const int64_t dim = threadIdx.x;
    float acc[q_per_kv];
    for (int64_t h = 0; h < q_per_kv; ++h) {
      acc[h] = 0.0f;
    }
    if (contiguous_blocks) {
      const int64_t v_base = ((base_physical_block << 8) * num_kv_heads + kv_head) * head_dim + dim;
      constexpr int64_t v_stride = num_kv_heads * head_dim;
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t local_token_offset = token_start + lt - contiguous_token_base;
        const float v = bf16_bits_to_float(value_cache[v_base + local_token_offset * v_stride]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    } else {
      for (int64_t lt = 0; lt < chunk_len; ++lt) {
        const int64_t token_offset = static_cast<int64_t>(token_offsets[lt]);
        const int64_t v_offset = (token_offset * num_kv_heads + kv_head) * head_dim + dim;
        const float v = bf16_bits_to_float(value_cache[v_offset]);
        for (int64_t h = 0; h < q_per_kv; ++h) {
          acc[h] += scores[h * chunk_size + lt] * v;
        }
      }
    }
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_out[partial_idx * head_dim + dim] = acc[h];
    }
  }

  if (threadIdx.x == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_m[partial_idx] = chunk_max[h];
      partial_l[partial_idx] = chunk_sum[h];
    }
  }
}

template <bool SHORT_BLOCK256, bool GLOBAL_SCORES = false>
__global__ void qwen35_paged_full_attn_prefill_gqa_gate_bf16_kernel(
    const float* __restrict__ query,       // [rows, num_q_heads, head_dim]
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const uint16_t* __restrict__ gate,     // [rows, num_q_heads, head_dim] BF16 view-compatible
    uint16_t* __restrict__ out,            // [rows, num_q_heads * head_dim] BF16
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ context_counts,
    const int64_t* __restrict__ row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    float* __restrict__ score_workspace,
    int64_t score_stride) {
  const int64_t q_head = blockIdx.x;
  // Longest causal prefix first; per-row work is unchanged.
  const int64_t row =
      static_cast<int64_t>(gridDim.y) - 1 - static_cast<int64_t>(blockIdx.y);
  if (q_head >= num_q_heads || row >= rows) {
    return;
  }
  int64_t context_len = context_counts[row];
  if (context_len <= 0) {
    return;
  }
  context_len = context_len > max_context_len ? max_context_len : context_len;
  const int64_t causal_position = row_positions ? row_positions[row] : (context_counts[row] - 1);
  if (causal_position < 0) {
    return;
  }
  const int64_t causal_len = causal_position + 1;
  const int64_t visible_len = context_len < causal_len ? context_len : causal_len;
  if (visible_len <= 0) {
    return;
  }

  extern __shared__ float shared[];
  // Only score storage changes: keep the same warp partition, reductions,
  // normalization and value accumulation as the shared-score parent.
  float* scores = GLOBAL_SCORES
      ? score_workspace + (row * num_q_heads + q_head) * score_stride
      : shared;
  float* warp_buf = GLOBAL_SCORES ? shared : scores + visible_len;
  const int num_warps = blockDim.x / warpSize;
  float* q_shared = warp_buf + num_warps;
  const int64_t kv_group = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / kv_group;
  const float* q = query + (row * num_q_heads + q_head) * head_dim;
  const int32_t* row_table = block_tables + row * block_table_len;
  const int lane_id = threadIdx.x % warpSize;
  const int warp_id = threadIdx.x / warpSize;

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    q_shared[dim] = q[dim];
  }
  __syncthreads();

  float local_max = -3.4028234663852886e38f;
  for (int64_t token = warp_id; token < visible_len; token += num_warps) {
    int64_t block_offset;
    int64_t physical_block;
    if constexpr (SHORT_BLOCK256) {
      const int64_t logical_block = token >> 8;
      block_offset = token & 255;
      physical_block = (logical_block == 0)
          ? (block_table_len > 0 ? static_cast<int64_t>(row_table[0]) : -1)
          : (block_table_len > 1 ? static_cast<int64_t>(row_table[1]) : -1);
    } else {
      const int64_t logical_block = (block_size == 256) ? (token >> 8) : (token / block_size);
      if (logical_block >= block_table_len) {
        if (lane_id == 0) {
          scores[token] = -3.4028234663852886e38f;
        }
        continue;
      }
      block_offset = (block_size == 256) ? (token & 255) : (token - logical_block * block_size);
      physical_block = static_cast<int64_t>(row_table[logical_block]);
    }
    if (physical_block < 0) {
      if (lane_id == 0) {
        scores[token] = -3.4028234663852886e38f;
      }
      continue;
    }
    const int64_t k_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim;
    float acc = 0.0f;
    for (int64_t dim = lane_id * 4; dim < head_dim; dim += warpSize * 4) {
      acc += q_shared[dim + 0] * bf16_bits_to_float(key_cache[k_offset + dim + 0]);
      acc += q_shared[dim + 1] * bf16_bits_to_float(key_cache[k_offset + dim + 1]);
      acc += q_shared[dim + 2] * bf16_bits_to_float(key_cache[k_offset + dim + 2]);
      acc += q_shared[dim + 3] * bf16_bits_to_float(key_cache[k_offset + dim + 3]);
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
      acc += __shfl_down(acc, offset);
    }
    if (lane_id == 0) {
      const float score = acc * scale;
      scores[token] = score;
      local_max = fmaxf(local_max, score);
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    float other = __shfl_down(local_max, offset);
    local_max = fmaxf(local_max, other);
  }
  if (lane_id == 0) {
    warp_buf[warp_id] = local_max;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float max_score = warp_buf[0];
    for (int i = 1; i < num_warps; ++i) {
      max_score = fmaxf(max_score, warp_buf[i]);
    }
    warp_buf[0] = max_score;
  }
  __syncthreads();
  const float max_score = warp_buf[0];
  // Every warp must read the row max before warp 0 reuses warp_buf[0] for its
  // partial exponential sum.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t token = warp_id; token < visible_len; token += num_warps) {
    if (lane_id == 0) {
      const float val = expf(scores[token] - max_score);
      scores[token] = val;
      local_sum += val;
    }
  }
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    local_sum += __shfl_down(local_sum, offset);
  }
  if (lane_id == 0) {
    warp_buf[warp_id] = local_sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total_sum = warp_buf[0];
    for (int i = 1; i < num_warps; ++i) {
      total_sum += warp_buf[i];
    }
    warp_buf[0] = 1.0f / fmaxf(total_sum, 1.0e-20f);
  }
  __syncthreads();
  const float inv_denom = warp_buf[0];

  for (int64_t token = warp_id; token < visible_len; token += num_warps) {
    if (lane_id == 0) {
      scores[token] *= inv_denom;
    }
  }
  __syncthreads();

  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < visible_len; ++token) {
      int64_t block_offset;
      int64_t physical_block;
      if constexpr (SHORT_BLOCK256) {
        const int64_t logical_block = token >> 8;
        block_offset = token & 255;
        physical_block = (logical_block == 0)
            ? (block_table_len > 0 ? static_cast<int64_t>(row_table[0]) : -1)
            : (block_table_len > 1 ? static_cast<int64_t>(row_table[1]) : -1);
      } else {
        const int64_t logical_block = (block_size == 256) ? (token >> 8) : (token / block_size);
        if (logical_block >= block_table_len) {
          continue;
        }
        block_offset = (block_size == 256) ? (token & 255) : (token - logical_block * block_size);
        physical_block = static_cast<int64_t>(row_table[logical_block]);
      }
      if (physical_block < 0) {
        continue;
      }
      const int64_t v_offset = ((physical_block * block_size + block_offset) * num_kv_heads + kv_head) * head_dim + dim;
      acc += scores[token] * bf16_bits_to_float(value_cache[v_offset]);
    }
    const int64_t gate_idx = (row * num_q_heads + q_head) * gate_stride1 + dim * gate_stride2;
    const float gated = acc * sigmoid_f32(bf16_bits_to_float(gate[gate_idx]));
    out[(row * num_q_heads + q_head) * head_dim + dim] = float_to_bf16_bits(gated);
  }
}

bool valid_qwen35_gqa_split_shape(
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim) {
  const bool supported_gqa =
      (num_q_heads == 16 && num_kv_heads == 2) ||
      (num_q_heads == 24 && num_kv_heads == 4);
  return valid_paged_attn_shape(
             chunk_size * num_splits,
             block_size,
             block_table_len,
             num_q_heads,
             num_kv_heads,
             head_dim) &&
      chunk_size > 0 && num_splits > 0 && block_size == 256 &&
      supported_gqa && head_dim == 256;
}

template <typename scale_t>
int launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const scale_t* k_scale,
    const scale_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_qwen35_gqa_split_shape(chunk_size, num_splits, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * threads + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
  if (num_q_heads == 16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_kernel<scale_t, 8, 16, 2>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_kernel<scale_t, 6, 24, 4>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  }
  return static_cast<int>(hipGetLastError());
}

template <typename scale_t, bool shared_table = false>
int launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_batch(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const scale_t* k_scale,
    const scale_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t query_row_stride,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || query_row_stride < num_q_heads * head_dim ||
      !valid_qwen35_gqa_split_shape(
          chunk_size,
          num_splits,
          block_size,
          block_table_len,
          num_q_heads,
          num_kv_heads,
          head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * threads + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
#define HIPENGINE_LAUNCH_INT8_GQA_CONTEXT_BATCH(Q_PER_KV, Q_HEADS, KV_HEADS) \
  hipLaunchKernelGGL( \
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_batch_kernel<scale_t, Q_PER_KV, Q_HEADS, KV_HEADS, shared_table>), \
      dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits), static_cast<unsigned int>(rows)), \
      dim3(threads), \
      shared_bytes, \
      stream, \
      query, \
      key_cache, \
      value_cache, \
      k_scale, \
      v_scale, \
      base_offsets, \
      live_counts, \
      partial_out, \
      partial_m, \
      partial_l, \
      rows, \
      query_row_stride, \
      chunk_size, \
      num_splits, \
      block_table_len, \
      scale)
  if (num_q_heads == 16) {
    HIPENGINE_LAUNCH_INT8_GQA_CONTEXT_BATCH(8, 16, 2);
  } else {
    HIPENGINE_LAUNCH_INT8_GQA_CONTEXT_BATCH(6, 24, 4);
  }
#undef HIPENGINE_LAUNCH_INT8_GQA_CONTEXT_BATCH
  return static_cast<int>(hipGetLastError());
}

template <typename scale_t>
int launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_block16(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const scale_t* k_scale,
    const scale_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_qwen35_gqa_split_shape(chunk_size, num_splits, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * threads + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
  if (num_q_heads == 16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_groupwise_kernel<scale_t, 8, 16, 2, 16, false>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_groupwise_kernel<scale_t, 6, 24, 4, 16, false>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  }
  return static_cast<int>(hipGetLastError());
}

template <typename scale_t>
int launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_hadamard_group32(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const scale_t* k_scale,
    const scale_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_qwen35_gqa_split_shape(
          chunk_size,
          num_splits,
          block_size,
          block_table_len,
          num_q_heads,
          num_kv_heads,
          head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * threads + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
  if (num_q_heads == 16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_groupwise_kernel<scale_t, 8, 16, 2, 32, true>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_groupwise_kernel<scale_t, 6, 24, 4, 32, true>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  }
  return static_cast<int>(hipGetLastError());
}

template <typename scale_t>
int launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_key_bf16_value(
    const float* query,
    const int8_t* key_cache,
    const uint16_t* value_cache,
    const scale_t* k_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_qwen35_gqa_split_shape(chunk_size, num_splits, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * threads + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
  if (num_q_heads == 16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_key_bf16_value_kernel<scale_t, 8, 16, 2>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_key_bf16_value_kernel<scale_t, 6, 24, 4>),
        dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)),
        dim3(threads),
        shared_bytes,
        stream,
        query,
        key_cache,
        value_cache,
        k_scale,
        base_offsets,
        live_counts,
        partial_out,
        partial_m,
        partial_l,
        chunk_size,
        num_splits,
        scale);
  }
  return static_cast<int>(hipGetLastError());
}

// INT8-WMMA GQA decode attention over the retained per-token/head INT8 K/V
// cache. Q is quantized per query row and P per softmax row after folding the
// V per-token scale into P; both QK and PV use wave32 int8 WMMA with int32
// accumulators and FP32 rescale. Shared memory stays around 24 KiB at the
// production 256-token chunk.
using qwen35_i8_wmma_i32x4 = int __attribute__((ext_vector_type(4)));
using qwen35_i8_wmma_i32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ qwen35_i8_wmma_i32x4 qwen35_i8_wmma_load16(
    const int8_t* p) {
  const int* words = reinterpret_cast<const int*>(p);
  return qwen35_i8_wmma_i32x4{words[0], words[1], words[2], words[3]};
}

__device__ __forceinline__ qwen35_i8_wmma_i32x8 qwen35_i8_wmma_mma(
    qwen35_i8_wmma_i32x4 a,
    qwen35_i8_wmma_i32x4 b,
    qwen35_i8_wmma_i32x8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

template <typename scale_t, int64_t q_per_kv, int64_t num_q_heads, int64_t num_kv_heads>
__global__ void qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_wmma_kernel(
    const float* __restrict__ query,
    const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache,
    const scale_t* __restrict__ k_scale,
    const scale_t* __restrict__ v_scale,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ context_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int64_t chunk_size,
    int64_t num_splits,
    float scale) {
  constexpr int64_t kHeadDim = 256;
  constexpr int64_t kBlockSize = 256;
  constexpr int64_t kVStride = 24;
  const int64_t kv_head = blockIdx.x;
  const int64_t split_idx = blockIdx.y;
  if (kv_head >= num_kv_heads || split_idx >= num_splits) {
    return;
  }
  const int64_t context_len = *context_len_ptr;
  const int64_t token_start = split_idx * chunk_size;
  const int64_t q_base = kv_head * q_per_kv;
  if (token_start >= context_len) {
    if (threadIdx.x == 0) {
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_m[partial_idx] = -3.4028234663852886e38f;
        partial_l[partial_idx] = 0.0f;
      }
    }
    if (static_cast<int64_t>(threadIdx.x) < kHeadDim) {
      const int64_t dim = threadIdx.x;
      for (int64_t h = 0; h < q_per_kv; ++h) {
        const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
        partial_out[partial_idx * kHeadDim + dim] = 0.0f;
      }
    }
    return;
  }
  const int64_t token_end = (token_start + chunk_size < context_len)
      ? token_start + chunk_size : context_len;
  const int64_t chunk_len = token_end - token_start;
  const int64_t chunk_pad = (chunk_size + 15) & ~static_cast<int64_t>(15);

  extern __shared__ unsigned char shared_raw[];
  float* scores = reinterpret_cast<float*>(shared_raw);
  int8_t* p_i8 = reinterpret_cast<int8_t*>(scores + q_per_kv * chunk_size);
  int8_t* q_i8 = p_i8 + 16 * chunk_pad;
  int8_t* v_tile = q_i8 + 16 * kHeadDim;
  int32_t* token_offsets = reinterpret_cast<int32_t*>(v_tile + kHeadDim * kVStride);
  float* k_scales = reinterpret_cast<float*>(token_offsets + chunk_size);
  float* v_scales = k_scales + chunk_size;
  float* q_scales = v_scales + chunk_size;
  float* p_scales = q_scales + 16;
  float* chunk_max = p_scales + 16;
  float* chunk_sum = chunk_max + 16;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int lane16 = lane & 15;
  const int half_id = lane >> 4;

  for (int lt = tid; lt < chunk_size; lt += blockDim.x) {
    if (lt < chunk_len) {
      const int64_t token = token_start + lt;
      const int64_t logical_block = token >> 8;
      const int64_t block_offset = token & 255;
      const int64_t physical = block_table[logical_block];
      const int64_t token_offset = (physical << 8) + block_offset;
      token_offsets[lt] = static_cast<int32_t>(token_offset);
      const int64_t scale_idx = token_offset * num_kv_heads + kv_head;
      k_scales[lt] = scalar_to_float_qwen35(k_scale[scale_idx]);
      v_scales[lt] = scalar_to_float_qwen35(v_scale[scale_idx]);
    } else {
      token_offsets[lt] = 0;
      k_scales[lt] = 0.0f;
      v_scales[lt] = 0.0f;
    }
  }
  for (int index = tid; index < 16 * chunk_pad; index += blockDim.x) {
    p_i8[index] = 0;
  }
  for (int index = tid; index < (16 - q_per_kv) * kHeadDim; index += blockDim.x) {
    q_i8[q_per_kv * kHeadDim + index] = 0;
  }
  if (tid < 16) {
    q_scales[tid] = 0.0f;
    p_scales[tid] = 0.0f;
    chunk_max[tid] = -3.4028234663852886e38f;
    chunk_sum[tid] = 0.0f;
  }
  __syncthreads();

  // Quantize each query row to int8 with its own absmax scale.
  if (warp < q_per_kv) {
    const int64_t row = warp;
    float values[8];
    float max_abs = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int64_t dim = lane + k * 32;
      const float value = query[(q_base + row) * kHeadDim + dim];
      values[k] = value;
      max_abs = fmaxf(max_abs, fabsf(value));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_xor(max_abs, offset));
    }
    const float q_scale = max_abs > 0.0f ? max_abs / 127.0f : 0.0f;
    if (lane == 0) q_scales[row] = q_scale;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int64_t dim = lane + k * 32;
      int code = 0;
      if (q_scale > 0.0f) {
        const float scaled = rintf(values[k] / q_scale);
        code = static_cast<int>(fminf(fmaxf(scaled, -127.0f), 127.0f));
      }
      q_i8[row * kHeadDim + dim] = static_cast<int8_t>(code);
    }
  }
  __syncthreads();

  // QK: one warp scores one 16-token key tile against all query rows.
  const int64_t key_tiles = (chunk_len + 15) / 16;
  for (int64_t tile = warp; tile < key_tiles; tile += 8) {
    qwen35_i8_wmma_i32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      qwen35_i8_wmma_i32x4 a_vec;
      if (lane16 < q_per_kv) {
        a_vec = qwen35_i8_wmma_load16(q_i8 + lane16 * kHeadDim + ks * 16);
      } else {
        a_vec = qwen35_i8_wmma_i32x4{0, 0, 0, 0};
      }
      const int64_t token_local = tile * 16 + lane16;
      qwen35_i8_wmma_i32x4 b_vec;
      if (token_local < chunk_len) {
        const int64_t token_offset = token_offsets[token_local];
        const int8_t* key_ptr = key_cache +
            (token_offset * num_kv_heads + kv_head) * kHeadDim + ks * 16;
        b_vec = qwen35_i8_wmma_load16(key_ptr);
      } else {
        b_vec = qwen35_i8_wmma_i32x4{0, 0, 0, 0};
      }
      acc = qwen35_i8_wmma_mma(a_vec, b_vec, acc);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t row = half_id + 2 * j;
      const int64_t token_local = tile * 16 + lane16;
      if (row < q_per_kv && token_local < chunk_len) {
        scores[row * chunk_size + token_local] =
            static_cast<float>(acc[j]) * q_scales[row] *
            k_scales[token_local] * scale;
      }
    }
  }
  __syncthreads();

  // Softmax and per-row P quantization, folding each key's V scale into P.
  if (warp < q_per_kv) {
    const int64_t row = warp;
    float local_max = -3.4028234663852886e38f;
    for (int64_t lt = lane; lt < chunk_len; lt += 32) {
      local_max = fmaxf(local_max, scores[row * chunk_size + lt]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_max = fmaxf(local_max, __shfl_xor(local_max, offset));
    }
    if (lane == 0) chunk_max[row] = local_max;
    float local_sum = 0.0f;
    float local_absmax = 0.0f;
    for (int64_t lt = lane; lt < chunk_len; lt += 32) {
      const float e = expf(scores[row * chunk_size + lt] - local_max);
      const float p_scaled = e * v_scales[lt];
      scores[row * chunk_size + lt] = p_scaled;
      local_sum += e;
      local_absmax = fmaxf(local_absmax, fabsf(p_scaled));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_sum += __shfl_xor(local_sum, offset);
      local_absmax = fmaxf(local_absmax, __shfl_xor(local_absmax, offset));
    }
    const float p_scale = local_absmax > 0.0f ? local_absmax / 127.0f : 0.0f;
    if (lane == 0) {
      chunk_sum[row] = local_sum;
      p_scales[row] = p_scale;
    }
    for (int64_t lt = lane; lt < chunk_len; lt += 32) {
      int code = 0;
      if (p_scale > 0.0f) {
        const float scaled = rintf(scores[row * chunk_size + lt] / p_scale);
        code = static_cast<int>(fminf(fmaxf(scaled, 0.0f), 127.0f));
      }
      p_i8[row * chunk_pad + lt] = static_cast<int8_t>(code);
    }
  }
  __syncthreads();

  // PV: stage a transposed V token tile once and share it across all warps.
  qwen35_i8_wmma_i32x8 out_acc[2] = {
      {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
  const int64_t dt0 = warp;
  const int64_t dt1 = warp + 8;
  for (int64_t kt = 0; kt < key_tiles; ++kt) {
    const int token_local = tid >> 4;
    const int d16 = (tid & 15) * 16;
    const int64_t token_index = kt * 16 + token_local;
    if (token_index < chunk_len) {
      const int64_t token_offset = token_offsets[token_index];
      const int8_t* value_ptr = value_cache +
          (token_offset * num_kv_heads + kv_head) * kHeadDim + d16;
#pragma unroll
      for (int b = 0; b < 16; ++b) {
        v_tile[(d16 + b) * kVStride + token_local] = value_ptr[b];
      }
    } else {
#pragma unroll
      for (int b = 0; b < 16; ++b) {
        v_tile[(d16 + b) * kVStride + token_local] = 0;
      }
    }
    __syncthreads();
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int64_t dt = pair == 0 ? dt0 : dt1;
      qwen35_i8_wmma_i32x4 a_vec;
      if (lane16 < q_per_kv) {
        a_vec = qwen35_i8_wmma_load16(
            p_i8 + lane16 * chunk_pad + kt * 16);
      } else {
        a_vec = qwen35_i8_wmma_i32x4{0, 0, 0, 0};
      }
      const int64_t dim = dt * 16 + lane16;
      const qwen35_i8_wmma_i32x4 b_vec =
          qwen35_i8_wmma_load16(v_tile + dim * kVStride);
      out_acc[pair] = qwen35_i8_wmma_mma(a_vec, b_vec, out_acc[pair]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int64_t dt = pair == 0 ? dt0 : dt1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t row = half_id + 2 * j;
      if (row < q_per_kv) {
        const int64_t dim = dt * 16 + lane16;
        const int64_t partial_idx = (q_base + row) * num_splits + split_idx;
        partial_out[partial_idx * kHeadDim + dim] =
            static_cast<float>(out_acc[pair][j]) * p_scales[row];
      }
    }
  }
  if (tid == 0) {
    for (int64_t h = 0; h < q_per_kv; ++h) {
      const int64_t partial_idx = (q_base + h) * num_splits + split_idx;
      partial_m[partial_idx] = chunk_max[h];
      partial_l[partial_idx] = chunk_sum[h];
    }
  }
}

template <typename scale_t>
int launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_wmma(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const scale_t* k_scale,
    const scale_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_qwen35_gqa_split_shape(
          chunk_size, num_splits, block_size, block_table_len,
          num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const int64_t chunk_pad = (chunk_size + 15) & ~static_cast<int64_t>(15);
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size) * sizeof(float) +
      static_cast<size_t>(16 * chunk_pad) +
      static_cast<size_t>(16 * head_dim) +
      static_cast<size_t>(head_dim * 24) +
      static_cast<size_t>(chunk_size) * sizeof(int32_t) +
      static_cast<size_t>(chunk_size) * sizeof(float) * 2 +
      static_cast<size_t>(16 * 4) * sizeof(float);
  if (shared_bytes > 64 * 1024) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (num_q_heads == 16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(
            qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_wmma_kernel<
                scale_t, 8, 16, 2>),
        dim3(static_cast<unsigned int>(num_kv_heads),
             static_cast<unsigned int>(num_splits)),
        dim3(256), shared_bytes, stream,
        query, key_cache, value_cache, k_scale, v_scale, base_offsets,
        live_counts, partial_out, partial_m, partial_l, chunk_size,
        num_splits, scale);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(
            qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_wmma_kernel<
                scale_t, 6, 24, 4>),
        dim3(static_cast<unsigned int>(num_kv_heads),
             static_cast<unsigned int>(num_splits)),
        dim3(256), shared_bytes, stream,
        query, key_cache, value_cache, k_scale, v_scale, base_offsets,
        live_counts, partial_out, partial_m, partial_l, chunk_size,
        num_splits, scale);
  }
  return static_cast<int>(hipGetLastError());
}

}  // namespace


extern "C" int hipengine_qwen35_full_attn_gate_mul_bf16(
    const float* attn,
    const uint16_t* gate,
    uint16_t* out,
    int64_t total,
    hipStream_t stream) {
  if (total <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  hipLaunchKernelGGL(
      qwen35_full_attn_gate_mul_bf16_kernel,
      dim3(static_cast<unsigned int>(blocks)),
      dim3(threads),
      0,
      stream,
      attn,
      gate,
      out,
      total);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_full_attn_gate_mul_fp16(
    const float* attn,
    const half_t* gate,
    half_t* out,
    int64_t total,
    hipStream_t stream) {
  if (total <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  hipLaunchKernelGGL(
      qwen35_full_attn_gate_mul_fp16_kernel,
      dim3(static_cast<unsigned int>(blocks)),
      dim3(threads),
      0,
      stream,
      attn,
      gate,
      out,
      total);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_full_attn_decode_context_bf16(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int64_t* context_len,
    int64_t max_context_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_dense_attn_shape(max_context_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const size_t shared_bytes = static_cast<size_t>(max_context_len + threads) * sizeof(float);
  hipLaunchKernelGGL(
      qwen35_full_attn_decode_context_tensor_kernel,
      dim3(static_cast<unsigned int>(num_q_heads)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      out,
      context_len,
      max_context_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_context_bf16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_paged_attn_shape(chunk_size * num_splits, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim) ||
      chunk_size <= 0 || num_splits <= 0 || (head_dim % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const size_t shared_bytes = static_cast<size_t>(chunk_size + threads + head_dim) * sizeof(float);
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_decode_split_k_ctx_tensor_kernel,
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(num_splits)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      partial_out,
      partial_m,
      partial_l,
      chunk_size,
      num_splits,
      num_q_heads,
      num_kv_heads,
      head_dim,
      block_size,
      scale);
  return static_cast<int>(hipGetLastError());
}


extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_warp_context_bf16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_paged_attn_shape(chunk_size * num_splits, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim) ||
      chunk_size <= 0 || num_splits <= 0 || block_size != 256 || num_q_heads != 16 || num_kv_heads != 2 || head_dim != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const size_t shared_bytes = static_cast<size_t>(chunk_size + threads + head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_decode_split_k_ctx_tensor_warp_kernel,
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(num_splits)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      partial_out,
      partial_m,
      partial_l,
      1,
      chunk_size,
      num_splits,
      block_table_len,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_warp_context_batch_bf16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 ||
      !valid_paged_attn_shape(chunk_size * num_splits, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim) ||
      chunk_size <= 0 || num_splits <= 0 || block_size != 256 || num_q_heads != 16 ||
      num_kv_heads != 2 || head_dim != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const size_t shared_bytes = static_cast<size_t>(chunk_size + threads + head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_decode_split_k_ctx_tensor_warp_kernel,
      dim3(
          static_cast<unsigned int>(num_q_heads),
          static_cast<unsigned int>(num_splits),
          static_cast<unsigned int>(rows)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      partial_out,
      partial_m,
      partial_l,
      rows,
      chunk_size,
      num_splits,
      block_table_len,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_bf16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_qwen35_gqa_split_shape(
          chunk_size,
          num_splits,
          block_size,
          block_table_len,
          num_q_heads,
          num_kv_heads,
          head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * (threads / 32) + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
#define HIPENGINE_LAUNCH_GQA_CONTEXT(Q_PER_KV, Q_HEADS, KV_HEADS) \
  hipLaunchKernelGGL( \
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_kernel<Q_PER_KV, Q_HEADS, KV_HEADS>), \
      dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits)), \
      dim3(threads), \
      shared_bytes, \
      stream, \
      query, \
      key_cache, \
      value_cache, \
      base_offsets, \
      live_counts, \
      partial_out, \
      partial_m, \
      partial_l, \
      chunk_size, \
      num_splits, \
      scale)
  if (num_q_heads == 16) {
    HIPENGINE_LAUNCH_GQA_CONTEXT(8, 16, 2);
  } else {
    HIPENGINE_LAUNCH_GQA_CONTEXT(6, 24, 4);
  }
#undef HIPENGINE_LAUNCH_GQA_CONTEXT
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_batch_bf16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 ||
      !valid_qwen35_gqa_split_shape(
          chunk_size,
          num_splits,
          block_size,
          block_table_len,
          num_q_heads,
          num_kv_heads,
          head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * (threads / 32) + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
#define HIPENGINE_LAUNCH_GQA_CONTEXT_BATCH(Q_PER_KV, Q_HEADS, KV_HEADS) \
  hipLaunchKernelGGL( \
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_batch_kernel<Q_PER_KV, Q_HEADS, KV_HEADS>), \
      dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(num_splits), static_cast<unsigned int>(rows)), \
      dim3(threads), \
      shared_bytes, \
      stream, \
      query, \
      key_cache, \
      value_cache, \
      base_offsets, \
      live_counts, \
      partial_out, \
      partial_m, \
      partial_l, \
      rows, \
      chunk_size, \
      num_splits, \
      block_table_len, \
      scale)
  if (num_q_heads == 16) {
    HIPENGINE_LAUNCH_GQA_CONTEXT_BATCH(8, 16, 2);
  } else {
    HIPENGINE_LAUNCH_GQA_CONTEXT_BATCH(6, 24, 4);
  }
#undef HIPENGINE_LAUNCH_GQA_CONTEXT_BATCH
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_direct_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const half_t* gate,
    half_t* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 ||
      !valid_paged_attn_shape(chunk_size * num_splits, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim) ||
      chunk_size <= 0 || num_splits != 1 || block_size != 256 || num_q_heads != 16 ||
      num_kv_heads != 2 || head_dim != 256 || gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int64_t q_per_kv = 8;
  const size_t shared_bytes =
      static_cast<size_t>(q_per_kv * chunk_size + q_per_kv * (threads / 64) + q_per_kv * head_dim) * sizeof(float) +
      static_cast<size_t>(chunk_size + 2) * sizeof(int32_t);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_gqa_gate_fp16_batch_direct_kernel<8, 16, 2>),
      dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      gate,
      out,
      base_offsets,
      live_counts,
      rows,
      chunk_size,
      block_table_len,
      gate_stride1,
      gate_stride2,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_reduce_f32(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    float* out,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    hipStream_t stream) {
  if (num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int reduce_threads = static_cast<int>(head_dim);
  const size_t shared_bytes = static_cast<size_t>(num_splits) * 3 * sizeof(float);
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_decode_split_k_reduce_kernel,
      dim3(static_cast<unsigned int>(num_q_heads)),
      dim3(reduce_threads),
      shared_bytes,
      stream,
      partial_out,
      partial_m,
      partial_l,
      out,
      num_splits,
      head_dim);
  return static_cast<int>(hipGetLastError());
}


extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_fp16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const half_t* gate,
    half_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || max_context_len <= 0 || block_size <= 0 || block_table_len <= 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || gate_stride1 <= 0 || gate_stride2 <= 0 ||
      (num_q_heads % num_kv_heads) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Keep short prefill rows at one RDNA3 wave; 4K rows need the retained
  // 64-thread path for value-loop throughput. The earlier 256-thread launch was
  // repeat-nondeterministic on gfx1100 for identical inputs. Shared scratch must
  // reserve score slots, one reduction slot per thread, and one cached query head.
  const int threads = max_context_len <= 1024 ? 32 : 64;
  const size_t shared = static_cast<size_t>(max_context_len + threads + head_dim) * sizeof(float);
  const bool use_short_block256 = block_size == 256 && max_context_len <= 512;
#define HIPENGINE_LAUNCH_PREFILL_GQA(SHORT) \
  hipLaunchKernelGGL( \
      (qwen35_paged_full_attn_prefill_gqa_gate_fp16_kernel<SHORT>), \
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)), \
      dim3(threads), \
      shared, \
      stream, \
      query, \
      key_cache, \
      value_cache, \
      gate, \
      out, \
      block_tables, \
      context_counts, \
      row_positions, \
      rows, \
      max_context_len, \
      block_size, \
      block_table_len, \
      num_q_heads, \
      num_kv_heads, \
      head_dim, \
      gate_stride1, \
      gate_stride2, \
      scale)
  if (use_short_block256) {
    HIPENGINE_LAUNCH_PREFILL_GQA(true);
  } else {
    HIPENGINE_LAUNCH_PREFILL_GQA(false);
  }
#undef HIPENGINE_LAUNCH_PREFILL_GQA
  return static_cast<int>(hipGetLastError());
}

template <typename scale_t, int64_t quant_group_dim = 256, bool use_hadamard = false, bool out_bf16 = false>
int launch_qwen35_paged_full_attn_prefill_gqa_gate_int8(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const scale_t* k_scale,
    const scale_t* v_scale,
    const half_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || max_context_len <= 0 || block_size <= 0 || block_table_len <= 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 ||
      gate_stride1 <= 0 || gate_stride2 <= 0 || (num_q_heads % num_kv_heads) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const size_t shared = static_cast<size_t>(threads + head_dim) * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_prefill_gqa_gate_int8_groupwise_kernel<scale_t, quant_group_dim, use_hadamard, out_bf16>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared,
      stream,
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      gate_stride1,
      gate_stride2,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    const half_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_prefill_gqa_gate_int8<float>(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      gate_stride1,
      gate_stride2,
      scale,
      stream);
}

// BF16-output sibling for the GGUF resident (BF16-pipeline) route: the
// gated attention output is stored as BF16 bits so the attn_output
// projection consumes the same activation dtype as every other owner of
// the full_gated scratch buffer. The fp16-output symbols above remain
// the PARO (fp16-pipeline) contract.
extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_bf16out_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    const half_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_prefill_gqa_gate_int8<float, 256, false, true>(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      gate_stride1,
      gate_stride2,
      scale,
      stream);
}


int launch_qwen35_paged_full_attn_prefill_gqa_gate_int8_flash(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    const half_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || max_context_len <= 0 || block_size != 256 || block_table_len <= 0 ||
      num_q_heads != 24 || num_kv_heads != 4 || head_dim != 256 || gate_stride1 <= 0 ||
      gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 6 * 32;
  // LDS: q heads (6 x 256 f32) + staged K/V tiles (32 tokens x 256 int8
  // each) + per-token scales and plane offsets for the staged tile.
  const size_t shared =
      static_cast<size_t>(6 * head_dim) * sizeof(float) +
      static_cast<size_t>(2 * 32 * head_dim) +
      static_cast<size_t>(3 * 32) * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_prefill_gqa_gate_int8_flash_kernel<float, 6, 24, 4, true>),
      dim3(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared,
      stream,
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      head_dim,
      gate_stride1,
      gate_stride2,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_bf16out_wmma_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    const half_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || max_context_len <= 0 || block_size != 256 ||
      block_table_len <= 0 || num_q_heads != 24 || num_kv_heads != 4 ||
      head_dim != 256 || gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int query_rows = 8;
  const int64_t tiles = (rows + query_rows - 1) / query_rows;
  // LDS: persistent Q tile + reused K/V tile (48 x 264 halves each) plus
  // the staged scales and plane offsets.
  const size_t shared =
      static_cast<size_t>(2 * 48 * 264) * sizeof(half_t) +
      static_cast<size_t>(3 * 48) * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_prefill_gqa_gate_int8_wmma_kernel),
      dim3(4, static_cast<unsigned int>(tiles)),
      dim3(32, 3),
      shared,
      stream,
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      rows,
      max_context_len,
      block_table_len,
      gate_stride1,
      gate_stride2,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_f32_bf16out_flash_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    const half_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_prefill_gqa_gate_int8_flash(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      gate_stride1,
      gate_stride2,
      scale,
      stream);
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_scale_fp16_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const half_t* k_scale,
    const half_t* v_scale,
    const half_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_prefill_gqa_gate_int8<half_t>(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      gate_stride1,
      gate_stride2,
      scale,
      stream);
}

#define DEFINE_HADAMARD_GROUP32_PREFILL(SUFFIX, SCALE_T)                                      \
extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_int8_hadamard_group32_scale_##SUFFIX##_spans(\
    const float* query, const int8_t* key_cache, const int8_t* value_cache,                    \
    const SCALE_T* k_scale, const SCALE_T* v_scale, const half_t* gate, uint16_t* out,         \
    const int32_t* block_tables, const int64_t* context_counts, const int64_t* row_positions,  \
    int64_t rows, int64_t max_context_len, int64_t block_size, int64_t block_table_len,        \
    int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim, int64_t gate_stride1,         \
    int64_t gate_stride2, float scale, hipStream_t stream) {                                   \
  return launch_qwen35_paged_full_attn_prefill_gqa_gate_int8<SCALE_T, 32, true>(               \
      query, key_cache, value_cache, k_scale, v_scale, gate, out, block_tables,                \
      context_counts, row_positions, rows, max_context_len, block_size, block_table_len,       \
      num_q_heads, num_kv_heads, head_dim, gate_stride1, gate_stride2, scale, stream);          \
}

DEFINE_HADAMARD_GROUP32_PREFILL(f32, float)
DEFINE_HADAMARD_GROUP32_PREFILL(fp16, half_t)
#undef DEFINE_HADAMARD_GROUP32_PREFILL

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_tree_fp16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const half_t* gate,
    half_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    const uint8_t* ancestor_mask,
    const int64_t* tree_committed_count_ptr,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || max_context_len <= 0 || block_size <= 0 || block_table_len <= 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || gate_stride1 <= 0 || gate_stride2 <= 0 ||
      (num_q_heads % num_kv_heads) != 0 || tree_committed_count_ptr == nullptr || ancestor_mask == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Same thread/shared sizing as the chain GQA gate kernel.
  const int threads = max_context_len <= 1024 ? 32 : 64;
  const size_t shared = static_cast<size_t>(max_context_len + threads + head_dim) * sizeof(float);
  const bool use_short_block256 = block_size == 256 && max_context_len <= 512;
#define HIPENGINE_LAUNCH_PREFILL_GQA_TREE(SHORT) \
  hipLaunchKernelGGL( \
      (qwen35_paged_full_attn_prefill_gqa_gate_tree_fp16_kernel<SHORT>), \
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)), \
      dim3(threads), \
      shared, \
      stream, \
      query, \
      key_cache, \
      value_cache, \
      gate, \
      out, \
      block_tables, \
      context_counts, \
      row_positions, \
      ancestor_mask, \
      tree_committed_count_ptr, \
      rows, \
      max_context_len, \
      block_size, \
      block_table_len, \
      num_q_heads, \
      num_kv_heads, \
      head_dim, \
      gate_stride1, \
      gate_stride2, \
      scale)
  if (use_short_block256) {
    HIPENGINE_LAUNCH_PREFILL_GQA_TREE(true);
  } else {
    HIPENGINE_LAUNCH_PREFILL_GQA_TREE(false);
  }
#undef HIPENGINE_LAUNCH_PREFILL_GQA_TREE
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_varlen_gqa_gate_fp16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const half_t* gate,
    half_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    const int32_t* cu_seqlens_q,
    const int32_t* cu_seqlens_k,
    int64_t rows,
    int64_t segments,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || segments <= 0 || max_context_len <= 0 || block_size <= 0 || block_table_len <= 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || gate_stride1 <= 0 || gate_stride2 <= 0 ||
      (num_q_heads % num_kv_heads) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Match the single-request short-row one-wave policy and keep enough scratch
  // for reduction slots plus the cached query head on short varlen rows.
  const int threads = max_context_len <= 1024 ? 32 : 64;
  const size_t shared = static_cast<size_t>(max_context_len + threads + head_dim) * sizeof(float);
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_prefill_varlen_gqa_gate_fp16_kernel,
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared,
      stream,
      query,
      key_cache,
      value_cache,
      gate,
      out,
      block_tables,
      context_counts,
      row_positions,
      cu_seqlens_q,
      cu_seqlens_k,
      rows,
      segments,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      gate_stride1,
      gate_stride2,
      scale);
  return static_cast<int>(hipGetLastError());
}


extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_bf16(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    const uint16_t* gate,
    uint16_t* out,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    hipStream_t stream) {
  if (num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024 ||
      gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int reduce_threads = static_cast<int>(head_dim);
  const size_t shared_bytes = (static_cast<size_t>(num_splits) * 3 + 1) * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_reduce_gate_kernel<hip_bfloat16>),
      dim3(static_cast<unsigned int>(num_q_heads)),
      dim3(reduce_threads),
      shared_bytes,
      stream,
      partial_out,
      partial_m,
      partial_l,
      reinterpret_cast<const hip_bfloat16*>(gate),
      reinterpret_cast<hip_bfloat16*>(out),
      num_splits,
      head_dim,
      gate_stride1,
      gate_stride2);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_parallel_reduce_gate_bf16(
    const float* partial_out,
    float* partial_m,
    const float* partial_l,
    const uint16_t* gate,
    uint16_t* out,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    hipStream_t stream) {
  if (num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024 ||
      gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_decode_split_k_prepare_weights_kernel,
      dim3(static_cast<unsigned int>(num_q_heads)),
      dim3(256),
      0,
      stream,
      partial_m,
      partial_l,
      num_splits);
  const hipError_t prepare_error = hipGetLastError();
  if (prepare_error != hipSuccess) {
    return static_cast<int>(prepare_error);
  }
  constexpr int reduce_threads = 256;
  constexpr int dims_per_block = 32;
  const int dim_blocks =
      (static_cast<int>(head_dim) + dims_per_block - 1) / dims_per_block;
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_parallel_output_gate_kernel<hip_bfloat16>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(dim_blocks)),
      dim3(reduce_threads),
      0,
      stream,
      partial_out,
      partial_m,
      reinterpret_cast<const hip_bfloat16*>(gate),
      reinterpret_cast<hip_bfloat16*>(out),
      num_splits,
      head_dim,
      gate_stride1,
      gate_stride2);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_fp16(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    const half_t* gate,
    half_t* out,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    hipStream_t stream) {
  if (num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024 ||
      gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int reduce_threads = static_cast<int>(head_dim);
  const size_t shared_bytes = (static_cast<size_t>(num_splits) * 3 + 1) * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_reduce_gate_kernel<half_t>),
      dim3(static_cast<unsigned int>(num_q_heads)),
      dim3(reduce_threads),
      shared_bytes,
      stream,
      partial_out,
      partial_m,
      partial_l,
      gate,
      out,
      num_splits,
      head_dim,
      gate_stride1,
      gate_stride2);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_bf16_batch(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    const uint16_t* gate,
    uint16_t* out,
    int64_t rows,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    const int64_t* context_len_ptr,
    int64_t chunk_size,
    hipStream_t stream) {
  if (rows <= 0 || num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024 ||
      gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int reduce_threads = static_cast<int>(head_dim);
  const size_t shared_bytes = static_cast<size_t>(num_splits) * 3 * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_reduce_gate_batch_kernel<hip_bfloat16>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(reduce_threads),
      shared_bytes,
      stream,
      partial_out,
      partial_m,
      partial_l,
      reinterpret_cast<const hip_bfloat16*>(gate),
      reinterpret_cast<hip_bfloat16*>(out),
      rows,
      num_splits,
      head_dim,
      gate_stride1,
      gate_stride2,
      context_len_ptr,
      chunk_size);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_bf16_batch_strided(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    const uint16_t* gate,
    uint16_t* out,
    int64_t rows,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_row_stride,
    int64_t gate_head_stride,
    int64_t gate_dim_stride,
    int64_t out_row_stride,
    int64_t out_head_stride,
    int64_t out_dim_stride,
    const int64_t* context_len_ptr,
    int64_t chunk_size,
    hipStream_t stream) {
  if (rows <= 0 || num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024 ||
      gate_row_stride <= 0 || gate_head_stride <= 0 || gate_dim_stride <= 0 ||
      out_row_stride <= 0 || out_head_stride <= 0 || out_dim_stride <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int reduce_threads = static_cast<int>(head_dim);
  const size_t shared_bytes = static_cast<size_t>(num_splits) * 3 * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_reduce_gate_batch_strided_kernel<hip_bfloat16>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(reduce_threads),
      shared_bytes,
      stream,
      partial_out,
      partial_m,
      partial_l,
      reinterpret_cast<const hip_bfloat16*>(gate),
      reinterpret_cast<hip_bfloat16*>(out),
      rows,
      num_splits,
      head_dim,
      gate_row_stride,
      gate_head_stride,
      gate_dim_stride,
      out_row_stride,
      out_head_stride,
      out_dim_stride,
      context_len_ptr,
      chunk_size);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_fp16_batch(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    const half_t* gate,
    half_t* out,
    int64_t rows,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    const int64_t* context_len_ptr,
    int64_t chunk_size,
    hipStream_t stream) {
  if (rows <= 0 || num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024 ||
      gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int reduce_threads = static_cast<int>(head_dim);
  const size_t shared_bytes = static_cast<size_t>(num_splits) * 3 * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_reduce_gate_batch_kernel<half_t>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(reduce_threads),
      shared_bytes,
      stream,
      partial_out,
      partial_m,
      partial_l,
      gate,
      out,
      rows,
      num_splits,
      head_dim,
      gate_stride1,
      gate_stride2,
      context_len_ptr,
      chunk_size);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_reduce_gate_f32(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    const float* gate,
    float* out,
    int64_t num_q_heads,
    int64_t num_splits,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    hipStream_t stream) {
  if (num_q_heads <= 0 || num_splits <= 0 || head_dim <= 0 || head_dim > 1024 ||
      gate_stride1 <= 0 || gate_stride2 <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int reduce_threads = static_cast<int>(head_dim);
  const size_t shared_bytes = (static_cast<size_t>(num_splits) * 3 + 1) * sizeof(float);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(qwen35_paged_full_attn_decode_split_k_reduce_gate_kernel<float>),
      dim3(static_cast<unsigned int>(num_q_heads)),
      dim3(reduce_threads),
      shared_bytes,
      stream,
      partial_out,
      partial_m,
      partial_l,
      gate,
      out,
      num_splits,
      head_dim,
      gate_stride1,
      gate_stride2);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (!valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const size_t shared_bytes = static_cast<size_t>(max_context_len + 8 + head_dim) * sizeof(float);
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_decode_context_tensor_kernel,
      dim3(static_cast<unsigned int>(num_q_heads)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      out,
      max_context_len,
      block_size,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // c=2 decode is dominated by fixed launch/context overhead. Give the
  // small-row, sub-1K context batch path more warps so each head processes
  // more context tokens concurrently while larger retained rows keep the
  // existing 256-thread shape.
  const int threads = (rows <= 2 && max_context_len < 1024) ? 1024 : 256;
  const int max_warps = threads / 32;
  const int raw_value_groups = (head_dim >= 128 && max_context_len >= 128) ? static_cast<int>(threads / head_dim) : 0;
  const int value_groups = (threads >= 512 && raw_value_groups > 1) ? raw_value_groups : 1;
  const size_t shared_bytes = static_cast<size_t>(max_context_len + max_warps + head_dim + value_groups * head_dim) * sizeof(float);
  hipLaunchKernelGGL(
      (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<false>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      out,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Preserve the generic batch reduction retained by gfx1151 while fixing its
  // reduction geometry at the c4/c8-proven 256-thread shape. Precompute the
  // physical KV element offset once per token so all value dimensions avoid
  // repeated division and block-table address construction; each active value
  // thread accumulates two adjacent dimensions without changing either token
  // order. The generic
  // entrypoint intentionally keeps its rows<=2 1024-thread PARO fast path.
  constexpr int threads = 256;
  constexpr int max_warps = threads / 32;
  constexpr int value_groups = 1;
  const size_t float_bytes = static_cast<size_t>(
      max_context_len + max_warps + head_dim + value_groups * head_dim) *
      sizeof(float);
  const size_t shared_bytes = float_bytes + 7u +
      static_cast<size_t>(max_context_len) * sizeof(int64_t);
  if ((head_dim % 2) == 0) {
    hipLaunchKernelGGL(
        (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<true, 2>),
        dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
        dim3(threads), shared_bytes, stream, query, key_cache, value_cache,
        base_offsets, live_counts, out, rows, max_context_len, block_size,
        block_table_len, num_q_heads, num_kv_heads, head_dim, scale);
  } else {
    hipLaunchKernelGGL(
        (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<true, 1>),
        dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
        dim3(threads), shared_bytes, stream, query, key_cache, value_cache,
        base_offsets, live_counts, out, rows, max_context_len, block_size,
        block_table_len, num_q_heads, num_kv_heads, head_dim, scale);
  }
  return static_cast<int>(hipGetLastError());
}

// True when every element offset the per-token table can hold fits int32. The
// widest offset is an index into the KV cache, so it is bounded by the cache
// element count. A non-positive capacity means the caller cannot bound it.
static bool fullattn_context_offsets_fit_int32(int64_t kv_capacity_tokens,
                                               int64_t num_kv_heads,
                                               int64_t head_dim) {
  const int64_t kv_stride = num_kv_heads * head_dim;
  if (kv_capacity_tokens <= 0 || kv_stride <= 0) {
    return false;
  }
  if (kv_capacity_tokens > (INT32_MAX / kv_stride)) {
    return false;
  }
  return (kv_capacity_tokens * kv_stride) <= INT32_MAX;
}

// Test-visible view of the int32-offset guard so the boundary can be asserted
// directly instead of inferred from a timing difference.
extern "C" int hipengine_qwen35_fullattn_context_offsets_fit_int32(
    int64_t kv_capacity_tokens, int64_t num_kv_heads, int64_t head_dim) {
  return fullattn_context_offsets_fit_int32(kv_capacity_tokens, num_kv_heads, head_dim)
             ? 1
             : 0;
}

// Promoted full-attention context route. Two byte-identical levers over the
// original fixed256 shape:
//
//   * the per-token physical-offset table is stored as int32 instead of int64,
//     which drops the dynamic shared-memory request from 25,607 to 17,223 bytes
//     at max_context_len 2048 and lifts residency from 2 to 3 blocks per CU;
//   * the QK phase scores four tokens per iteration so the dot-product and
//     shuffle chains each have four independent chains to overlap.
//
// Neither lever changes any floating-point operation: each token keeps its
// original dimension order and reduction tree, the per-warp max fold stays
// order-independent, and the exp/sum pass keeps its own token-to-warp map, so
// the denominator is bit-identical. The int32 table is used only when the whole
// offset range provably fits, which is decided from the KV cache element count
// the caller supplies; otherwise the int64 table is used.
extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_promoted_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    int64_t kv_capacity_tokens,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  constexpr int max_warps = threads / 32;
  constexpr int value_groups = 1;
  const size_t float_bytes = static_cast<size_t>(
      max_context_len + max_warps + head_dim + value_groups * head_dim) *
      sizeof(float);
  // Every stored offset is an element index into the KV cache, so the widest
  // value the table can hold is kv_capacity_tokens * num_kv_heads * head_dim.
  // Use int32 only when that range provably fits; otherwise the int64 table.
  const bool offsets_fit_int32 =
      fullattn_context_offsets_fit_int32(kv_capacity_tokens, num_kv_heads, head_dim);
  const size_t shared_int64 =
      float_bytes + 7u + static_cast<size_t>(max_context_len) * sizeof(int64_t);
  const size_t shared_int32 =
      float_bytes + 7u + static_cast<size_t>(max_context_len) * sizeof(int32_t);
  const dim3 grid(static_cast<unsigned int>(num_q_heads),
                  static_cast<unsigned int>(rows));
  const dim3 block(threads);
  const bool even_head_dim = (head_dim % 2) == 0;
#define HIPENGINE_FULLATTN_PROMOTED_LAUNCH(VV, OFFSET_T, SHARED)                          \
  hipLaunchKernelGGL(                                                                    \
      (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<true, VV, false,         \
                                                                 OFFSET_T, 4>),           \
      grid, block, SHARED, stream, query, key_cache, value_cache, base_offsets,           \
      live_counts, out, rows, max_context_len, block_size, block_table_len, num_q_heads,   \
      num_kv_heads, head_dim, scale)
  if (offsets_fit_int32) {
    if (even_head_dim) {
      HIPENGINE_FULLATTN_PROMOTED_LAUNCH(2, int32_t, shared_int32);
    } else {
      HIPENGINE_FULLATTN_PROMOTED_LAUNCH(1, int32_t, shared_int32);
    }
  } else {
    if (even_head_dim) {
      HIPENGINE_FULLATTN_PROMOTED_LAUNCH(2, int64_t, shared_int64);
    } else {
      HIPENGINE_FULLATTN_PROMOTED_LAUNCH(1, int64_t, shared_int64);
    }
  }
#undef HIPENGINE_FULLATTN_PROMOTED_LAUNCH
  return static_cast<int>(hipGetLastError());
}

// Measurement-only selector for the QK unroll depth. Each variant is a separate
// compile-time instantiation so the microbench can compare them in one session
// without adding one exported symbol per depth. The winning depth is folded into
// the promoted route and this entry point is removed; see docs/REFACTOR.md.
extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_experiment_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    int64_t variant,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  constexpr int max_warps = threads / 32;
  constexpr int value_groups = 1;
  const size_t float_bytes = static_cast<size_t>(
      max_context_len + max_warps + head_dim + value_groups * head_dim) *
      sizeof(float);
  const size_t shared_int32 =
      float_bytes + 7u + static_cast<size_t>(max_context_len) * sizeof(int32_t);
  const size_t shared_int64 =
      float_bytes + 7u + static_cast<size_t>(max_context_len) * sizeof(int64_t);
  const dim3 grid(static_cast<unsigned int>(num_q_heads),
                  static_cast<unsigned int>(rows));
  const dim3 block(threads);
  const bool even_head_dim = (head_dim % 2) == 0;
#define HIPENGINE_FULLATTN_QK_EXPERIMENT_LAUNCH(VV, OFFSET_T, QK_TOKENS, SHARED)          \
  hipLaunchKernelGGL(                                                                    \
      (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<true, VV, false,         \
                                                                 OFFSET_T, QK_TOKENS>),   \
      grid, block, SHARED, stream, query, key_cache, value_cache, base_offsets,           \
      live_counts, out, rows, max_context_len, block_size, block_table_len, num_q_heads,   \
      num_kv_heads, head_dim, scale)
  if (!even_head_dim) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  switch (variant) {
    case 0:  // two-token unroll, int32 offsets
      HIPENGINE_FULLATTN_QK_EXPERIMENT_LAUNCH(2, int32_t, 2, shared_int32);
      break;
    case 1:  // four-token unroll, int32 offsets: the promoted route
      HIPENGINE_FULLATTN_QK_EXPERIMENT_LAUNCH(2, int32_t, 4, shared_int32);
      break;
    case 2:  // four-token unroll, int64 offsets
      HIPENGINE_FULLATTN_QK_EXPERIMENT_LAUNCH(2, int64_t, 4, shared_int64);
      break;
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
#undef HIPENGINE_FULLATTN_QK_EXPERIMENT_LAUNCH
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_threads_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Thread-geometry sweep entrypoint for the fixed256 context-batch leaf: same
  // PRECOMPUTE_TOKEN_OFFSETS + VALUE_VECTOR body, block width taken at runtime.
  // Host-side value_groups must mirror the kernel's runtime formula so shared
  // memory covers the split-K value partials when threads >= 2*head_dim.
  // Note: threads > 256 changes the score/denominator warp reduction tree and
  // the value accumulation order, so the result is NOT byte-exact vs the
  // 256-thread c1-exact leaf; this is a production-geometry probe, not a strict
  // variant. threads must be a power of two within [32, 1024].
  if (threads < 32 || threads > 1024 || (threads & (threads - 1)) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int max_warps = static_cast<int>(threads) / 32;
  const int raw_value_groups = (head_dim >= 128 && max_context_len >= 128) ? static_cast<int>(threads / head_dim) : 0;
  const int value_groups = (threads >= 512 && raw_value_groups > 1) ? raw_value_groups : 1;
  const size_t float_bytes = static_cast<size_t>(
      max_context_len + max_warps + head_dim + value_groups * head_dim) *
      sizeof(float);
  const size_t shared_bytes = float_bytes + 7u +
      static_cast<size_t>(max_context_len) * sizeof(int64_t);
  if ((head_dim % 2) == 0) {
    hipLaunchKernelGGL(
        (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<true, 2>),
        dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
        dim3(static_cast<unsigned int>(threads)), shared_bytes, stream, query, key_cache, value_cache,
        base_offsets, live_counts, out, rows, max_context_len, block_size,
        block_table_len, num_q_heads, num_kv_heads, head_dim, scale);
  } else {
    hipLaunchKernelGGL(
        (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<true, 1>),
        dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
        dim3(static_cast<unsigned int>(threads)), shared_bytes, stream, query, key_cache, value_cache,
        base_offsets, live_counts, out, rows, max_context_len, block_size,
        block_table_len, num_q_heads, num_kv_heads, head_dim, scale);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_q3_c1_exact_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Retain the UD-Q3_K_M branch's 256-thread generic reduction exactly. Main's
  // c1-exact leaf below is a separate Q4 width-transition contract.
  constexpr int threads = 256;
  constexpr int max_warps = threads / 32;
  constexpr int value_groups = 1;
  const size_t shared_bytes = static_cast<size_t>(
      max_context_len + max_warps + head_dim + value_groups * head_dim) *
      sizeof(float);
  hipLaunchKernelGGL(
      (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<false, 1>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      out,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_shared_native_exact_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(
          max_context_len, block_size, block_table_len,
          num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Native chain verification appends every candidate row to one resident
  // request. Preserve the retained 256-thread generic arithmetic while making
  // every query row read that one physical page table through its own live
  // count. The ordinary batch entrypoint keeps one page table per row.
  constexpr int threads = 256;
  constexpr int max_warps = threads / 32;
  constexpr int value_groups = 1;
  const size_t shared_bytes = static_cast<size_t>(
      max_context_len + max_warps + head_dim + value_groups * head_dim) *
      sizeof(float);
  hipLaunchKernelGGL(
      (qwen35_paged_full_attn_decode_context_tensor_batch_kernel<false, 1, true>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      out,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_context_bf16_batch_c1_exact_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    float* out,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  if (rows <= 0 || !valid_paged_attn_shape(max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const size_t shared_bytes = static_cast<size_t>(max_context_len + threads) * sizeof(float);
  hipLaunchKernelGGL(
      qwen35_paged_full_attn_decode_context_tensor_batch_c1_exact_kernel,
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(threads),
      shared_bytes,
      stream,
      query,
      key_cache,
      value_cache,
      base_offsets,
      live_counts,
      out,
      rows,
      max_context_len,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_full_attn_gate_mul_bf16_to_bf16(
    const uint16_t* attn,
    const uint16_t* gate,
    uint16_t* out,
    int64_t total,
    hipStream_t stream) {
  if (total <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  hipLaunchKernelGGL(
      qwen35_full_attn_gate_mul_bf16_to_bf16_kernel,
      dim3(static_cast<unsigned int>(blocks)),
      dim3(threads),
      0,
      stream,
      attn,
      gate,
      out,
      total);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_scale_f32_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8<float>(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      partial_out,
      partial_m,
      partial_l,
      base_offsets,
      live_counts,
      chunk_size,
      num_splits,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale,
      stream);
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_scale_fp16_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const half_t* k_scale,
    const half_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8<half_t>(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      partial_out,
      partial_m,
      partial_l,
      base_offsets,
      live_counts,
      chunk_size,
      num_splits,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale,
      stream);
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_wmma_scale_f32_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_wmma<float>(
      query, key_cache, value_cache, k_scale, v_scale, partial_out, partial_m,
      partial_l, base_offsets, live_counts, chunk_size, num_splits,
      block_size, block_table_len, num_q_heads, num_kv_heads, head_dim,
      scale, stream);
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_wmma_scale_fp16_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const half_t* k_scale,
    const half_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_wmma<half_t>(
      query, key_cache, value_cache, k_scale, v_scale, partial_out, partial_m,
      partial_l, base_offsets, live_counts, chunk_size, num_splits,
      block_size, block_table_len, num_q_heads, num_kv_heads, head_dim,
      scale, stream);
}

#define DEFINE_INT8_GQA_BATCH_ATTN(SUFFIX, SCALE_T, MODE, SHARED_TABLE)                        \
extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_scale_##SUFFIX##_##MODE##_spans(\
    const float* query, const int8_t* key_cache, const int8_t* value_cache,                    \
    const SCALE_T* k_scale, const SCALE_T* v_scale, float* partial_out, float* partial_m,      \
    float* partial_l, const int32_t* base_offsets, const int64_t* live_counts, int64_t rows,   \
    int64_t query_row_stride, int64_t chunk_size, int64_t num_splits, int64_t block_size,     \
    int64_t block_table_len, int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,     \
    float scale, hipStream_t stream) {                                                         \
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_batch<SCALE_T, SHARED_TABLE>( \
      query, key_cache, value_cache, k_scale, v_scale, partial_out, partial_m, partial_l,      \
      base_offsets, live_counts, rows, query_row_stride, chunk_size, num_splits, block_size,   \
      block_table_len, num_q_heads, num_kv_heads, head_dim, scale, stream);                    \
}

DEFINE_INT8_GQA_BATCH_ATTN(f32, float, batch, false)
DEFINE_INT8_GQA_BATCH_ATTN(fp16, half_t, batch, false)
DEFINE_INT8_GQA_BATCH_ATTN(f32, float, verify_chain, true)
DEFINE_INT8_GQA_BATCH_ATTN(fp16, half_t, verify_chain, true)
#undef DEFINE_INT8_GQA_BATCH_ATTN

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_block16_scale_f32_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const float* k_scale,
    const float* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_block16<float>(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      partial_out,
      partial_m,
      partial_l,
      base_offsets,
      live_counts,
      chunk_size,
      num_splits,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale,
      stream);
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_block16_scale_fp16_spans(
    const float* query,
    const int8_t* key_cache,
    const int8_t* value_cache,
    const half_t* k_scale,
    const half_t* v_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_block16<half_t>(
      query,
      key_cache,
      value_cache,
      k_scale,
      v_scale,
      partial_out,
      partial_m,
      partial_l,
      base_offsets,
      live_counts,
      chunk_size,
      num_splits,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale,
      stream);
}

#define DEFINE_HADAMARD_GROUP32_ATTN(SUFFIX, SCALE_T)                                         \
extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_hadamard_group32_scale_##SUFFIX##_spans(\
    const float* query, const int8_t* key_cache, const int8_t* value_cache,                    \
    const SCALE_T* k_scale, const SCALE_T* v_scale, float* partial_out, float* partial_m,       \
    float* partial_l, const int32_t* base_offsets, const int64_t* live_counts,                 \
    int64_t chunk_size, int64_t num_splits, int64_t block_size, int64_t block_table_len,       \
    int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim, float scale,                  \
    hipStream_t stream) {                                                                        \
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_hadamard_group32<SCALE_T>(\
      query, key_cache, value_cache, k_scale, v_scale, partial_out, partial_m, partial_l,       \
      base_offsets, live_counts, chunk_size, num_splits, block_size, block_table_len,           \
      num_q_heads, num_kv_heads, head_dim, scale, stream);                                      \
}

DEFINE_HADAMARD_GROUP32_ATTN(f32, float)
DEFINE_HADAMARD_GROUP32_ATTN(fp16, half_t)
#undef DEFINE_HADAMARD_GROUP32_ATTN

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_key_bf16_value_scale_f32_spans(
    const float* query,
    const int8_t* key_cache,
    const uint16_t* value_cache,
    const float* k_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_key_bf16_value<float>(
      query,
      key_cache,
      value_cache,
      k_scale,
      partial_out,
      partial_m,
      partial_l,
      base_offsets,
      live_counts,
      chunk_size,
      num_splits,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale,
      stream);
}

extern "C" int hipengine_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_key_bf16_value_scale_fp16_spans(
    const float* query,
    const int8_t* key_cache,
    const uint16_t* value_cache,
    const half_t* k_scale,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    const int32_t* base_offsets,
    const int64_t* live_counts,
    int64_t chunk_size,
    int64_t num_splits,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream) {
  return launch_qwen35_paged_full_attn_decode_split_k_gqa_context_int8_key_bf16_value<half_t>(
      query,
      key_cache,
      value_cache,
      k_scale,
      partial_out,
      partial_m,
      partial_l,
      base_offsets,
      live_counts,
      chunk_size,
      num_splits,
      block_size,
      block_table_len,
      num_q_heads,
      num_kv_heads,
      head_dim,
      scale,
      stream);
}

int launch_qwen35_paged_full_attn_prefill_gqa_gate_bf16(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const uint16_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    int threads,
    hipStream_t stream) {
  if (rows <= 0 || max_context_len <= 0 || block_size <= 0 || block_table_len <= 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || gate_stride1 <= 0 || gate_stride2 <= 0 ||
      (num_q_heads % num_kv_heads) != 0 || threads <= 0 || (threads % 32) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const size_t shared = static_cast<size_t>(max_context_len + threads + head_dim) * sizeof(float);
  const bool use_short_block256 = block_size == 256 && max_context_len <= 512;
#define HIPENGINE_LAUNCH_PREFILL_GQA_BF16(SHORT) \
  hipLaunchKernelGGL( \
      (qwen35_paged_full_attn_prefill_gqa_gate_bf16_kernel<SHORT, false>), \
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)), \
      dim3(threads), \
      shared, \
      stream, \
      query, \
      key_cache, \
      value_cache, \
      gate, \
      out, \
      block_tables, \
      context_counts, \
      row_positions, \
      rows, \
      max_context_len, \
      block_size, \
      block_table_len, \
      num_q_heads, \
      num_kv_heads, \
      head_dim, \
      gate_stride1, \
      gate_stride2, \
      scale, \
      nullptr, \
      0)
  if (use_short_block256) {
    HIPENGINE_LAUNCH_PREFILL_GQA_BF16(true);
  } else {
    HIPENGINE_LAUNCH_PREFILL_GQA_BF16(false);
  }
#undef HIPENGINE_LAUNCH_PREFILL_GQA_BF16
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_bf16_global_scores_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const uint16_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream,
    float* score_workspace,
    int64_t score_stride) {
  if (rows <= 0 || max_context_len <= 0 || block_size <= 0 || block_table_len <= 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 ||
      (head_dim % 4) != 0 || gate_stride1 <= 0 || gate_stride2 <= 0 ||
      (num_q_heads % num_kv_heads) != 0 || score_workspace == nullptr ||
      score_stride < max_context_len) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int threads = max_context_len <= 1024 ? 32 : 64;
  const size_t shared = static_cast<size_t>(threads + head_dim) * sizeof(float);
  hipLaunchKernelGGL(
      (qwen35_paged_full_attn_prefill_gqa_gate_bf16_kernel<false, true>),
      dim3(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows)),
      dim3(threads), shared, stream,
      query, key_cache, value_cache, gate, out, block_tables, context_counts, row_positions,
      rows, max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads,
      head_dim, gate_stride1, gate_stride2, scale, score_workspace, score_stride);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const uint16_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  const int threads = max_context_len <= 1024 ? 32 : 64;
  return launch_qwen35_paged_full_attn_prefill_gqa_gate_bf16(
      query, key_cache, value_cache, gate, out, block_tables, context_counts, row_positions,
      rows, max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim,
      gate_stride1, gate_stride2, scale, threads, stream);
}

extern "C" int hipengine_qwen35_paged_full_attn_prefill_gqa_gate_bf16_decode_order_spans(
    const float* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const uint16_t* gate,
    uint16_t* out,
    const int32_t* block_tables,
    const int64_t* context_counts,
    const int64_t* row_positions,
    int64_t rows,
    int64_t max_context_len,
    int64_t block_size,
    int64_t block_table_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t gate_stride1,
    int64_t gate_stride2,
    float scale,
    hipStream_t stream) {
  // The resident decode kernel uses 256 threads (eight wave32s).  Preserve
  // that score/softmax partition for every prompt row so earlier hidden rows,
  // not only the final row, remain on the c=1 arithmetic contract.
  return launch_qwen35_paged_full_attn_prefill_gqa_gate_bf16(
      query, key_cache, value_cache, gate, out, block_tables, context_counts, row_positions,
      rows, max_context_len, block_size, block_table_len, num_q_heads, num_kv_heads, head_dim,
      gate_stride1, gate_stride2, scale, 256, stream);
}

namespace {

// Two query heads from one KV group share K/V loads. Each retains the
// fixed256 score tree, denominator fold and ordered value accumulation.
template <int Heads>
__global__ void qwen4_qsa_dense_head_pair_kernel(
    const float* query, const uint16_t* key_cache, const uint16_t* value_cache,
    const int32_t* pages, const int64_t* live, float* out, int page_count,
    int max_context) {
  static_assert(Heads == 2);
  constexpr int Dim = 256, QueryHeads = 16, WarpCount = 8, QK = 4;
  const int row = blockIdx.y;
  const int head = blockIdx.x * Heads;
  const int kv = head / 8;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int64_t live_count = live[row];
  if (live_count <= 0 || live_count > max_context) return;
  const int context = static_cast<int>(live_count);
  const int32_t* table = pages + static_cast<int64_t>(row) * page_count;
  const int out_base = (row * QueryHeads + head) * Dim;
  extern __shared__ float storage[];
  float* scores = storage;
  float* warp_buf = scores + context * Heads;
  float* q = warp_buf + WarpCount * Heads;
  int32_t* offsets = reinterpret_cast<int32_t*>(q + Dim * Heads);
  for (int i = tid; i < context; i += 256) {
    offsets[i] = ((table[i / 256] * 256 + i % 256) * 2 + kv) * Dim;
  }
#pragma unroll
  for (int h = 0; h < Heads; ++h) q[h * Dim + tid] = query[out_base + h * Dim + tid];
  __syncthreads();

  float lmax[Heads];
#pragma unroll
  for (int h = 0; h < Heads; ++h) lmax[h] = -3.4028234663852886e38f;
  for (int token = wave * QK; token < context; token += WarpCount * QK) {
    int base[QK];
#pragma unroll
    for (int i = 0; i < QK; ++i) base[i] = offsets[token+i < context ? token+i : token];
    float acc[QK][Heads] = {};
    for (int d = lane * 4; d < Dim; d += 128) {
#pragma unroll
      for (int i = 0; i < QK; ++i) {
        const float k0 = bf16_bits_to_float(key_cache[base[i]+d]);
        const float k1 = bf16_bits_to_float(key_cache[base[i]+d+1]);
        const float k2 = bf16_bits_to_float(key_cache[base[i]+d+2]);
        const float k3 = bf16_bits_to_float(key_cache[base[i]+d+3]);
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
          acc[i][h] += q[h*Dim+d] * k0;
          acc[i][h] += q[h*Dim+d+1] * k1;
          acc[i][h] += q[h*Dim+d+2] * k2;
          acc[i][h] += q[h*Dim+d+3] * k3;
        }
      }
    }
    for (int o = 16; o > 0; o /= 2) {
#pragma unroll
      for (int i = 0; i < QK; ++i)
#pragma unroll
        for (int h = 0; h < Heads; ++h) acc[i][h] += __shfl_down(acc[i][h], o);
    }
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < QK; ++i) if (token+i < context) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
          const float s = acc[i][h] * 0.0625f;
          scores[h*context+token+i] = s;
          lmax[h] = fmaxf(lmax[h],s);
        }
      }
    }
  }
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
    for (int o = 16; o > 0; o /= 2) lmax[h] = fmaxf(lmax[h],__shfl_down(lmax[h],o));
    if (lane == 0) warp_buf[h*WarpCount+wave] = lmax[h];
  }
  __syncthreads();
  if (tid < Heads) {
    float s = warp_buf[tid*WarpCount];
    for (int i = 1; i < WarpCount; ++i) s = fmaxf(s,warp_buf[tid*WarpCount+i]);
    warp_buf[tid*WarpCount] = s;
  }
  __syncthreads();
  float sums[Heads] = {};
  for (int token = wave; token < context; token += WarpCount) if (lane == 0) {
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      const float e = expf(scores[h*context+token]-warp_buf[h*WarpCount]);
      scores[h*context+token] = e;
      sums[h] += e;
    }
  }
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
    for (int o = 16; o > 0; o /= 2) sums[h] += __shfl_down(sums[h],o);
  }
  // Keep the stock denominator fold in wave-index order. Use q storage only
  // after all K scores have been published and all warps read the maxima.
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < Heads; ++h) q[h*WarpCount+wave] = sums[h];
  }
  __syncthreads();
  if (tid < Heads) {
    float s = q[tid*WarpCount];
    for (int i = 1; i < WarpCount; ++i) s += q[tid*WarpCount+i];
    warp_buf[tid*WarpCount] = 1.0f / fmaxf(s,1.0e-20f);
  }
  __syncthreads();
  for (int token = wave; token < context; token += WarpCount) if (lane == 0) {
#pragma unroll
    for (int h = 0; h < Heads; ++h) scores[h*context+token] *= warp_buf[h*WarpCount];
  }
  __syncthreads();
  if (tid < Dim / 2) {
    float acc[Heads][2] = {};
    for (int token = 0; token < context; ++token) {
      const int base = offsets[token] + tid*2;
      const float v0 = bf16_bits_to_float(value_cache[base]);
      const float v1 = bf16_bits_to_float(value_cache[base+1]);
#pragma unroll
      for (int h = 0; h < Heads; ++h) {
        const float p = scores[h*context+token];
        acc[h][0] += p*v0;
        acc[h][1] += p*v1;
      }
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      out[out_base+h*Dim+tid*2] = acc[h][0];
      out[out_base+h*Dim+tid*2+1] = acc[h][1];
    }
  }
}

}  // namespace

extern "C" int hipengine_qwen4_qsa_dense_head_pair_spans(
    const float* query, const uint16_t* key, const uint16_t* value, float* out,
    const int32_t* pages, const int64_t* live, int64_t rows, int64_t max_context,
    int64_t page_count, int64_t capacity, hipStream_t stream) {
  if (!query || !key || !value || !out || !pages || !live || rows < 320 ||
      rows > 768 || max_context != rows || page_count < (rows + 255) / 256 ||
      page_count > INT32_MAX || capacity < rows || capacity > INT32_MAX / 512) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int heads = 2;
  hipLaunchKernelGGL((qwen4_qsa_dense_head_pair_kernel<heads>),
      dim3(16 / heads, rows), dim3(256),
      (max_context * (heads + 1) + heads * (8 + 256)) * sizeof(float),
      stream, query, key, value, pages, live, out, static_cast<int>(page_count),
      static_cast<int>(max_context));
  return static_cast<int>(hipGetLastError());
}
