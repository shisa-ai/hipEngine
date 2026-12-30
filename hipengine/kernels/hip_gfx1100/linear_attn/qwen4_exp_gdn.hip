// hipEngine-native strict Qwen4Exp GDN decode recurrence with sigmoid output gate.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <stdint.h>
#include <type_traits>

namespace {

__device__ inline float sigmoid_f32(float value) {
  return 1.0f / (1.0f + __expf(-value));
}

__device__ inline float silu_f32(float value) {
  return value / (1.0f + __expf(-value));
}

// Qwen4-Exp uses a sigmoid GDN output gate. A sibling checkpoint declaring the
// Qwen3.5-family contract selects SiLU through a separately cached build.
#if defined(HIPENGINE_QWEN4_GDN_OUTPUT_GATE_SILU) && HIPENGINE_QWEN4_GDN_OUTPUT_GATE_SILU
__device__ inline float qwen4_exp_output_gate_f32(float value) {
  return silu_f32(value);
}
#else
__device__ inline float qwen4_exp_output_gate_f32(float value) {
  return sigmoid_f32(value);
}
#endif

__device__ inline float softplus_f32(float value) {
  if (value > 20.0f) return value;
  const float ex = __expf(value);
  return ex < 1.0e-3f ? ex * (1.0f - 0.5f * ex) : __logf(1.0f + ex);
}

__global__ void qwen4_exp_gdn_decode_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ output_gate,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    const float* __restrict__ norm_weight,
    float* __restrict__ recurrent_state,
    float* __restrict__ output,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim) {
  extern __shared__ float shared[];
  float* query = shared;
  float* key = query + head_k_dim;
  float* reductions = key + head_k_dim;
  float* core = reductions + blockDim.x;
  float* norm_reductions = core + head_v_dim;

  const int64_t v_head = blockIdx.x;
  if (v_head >= num_v_heads) {
    return;
  }
  const int64_t k_head = v_head % num_k_heads;
  const int64_t key_width = num_k_heads * head_k_dim;
  const int64_t q_offset = k_head * head_k_dim;
  const int64_t k_offset = key_width + q_offset;
  const int64_t v_offset = 2 * key_width + v_head * head_v_dim;
  float q_sumsq = 0.0f;
  float k_sumsq = 0.0f;
  for (int64_t column = threadIdx.x; column < head_k_dim; column += blockDim.x) {
    const float q_value = conv[q_offset + column];
    const float k_value = conv[k_offset + column];
    query[column] = q_value;
    key[column] = k_value;
    q_sumsq += q_value * q_value;
    k_sumsq += k_value * k_value;
  }
  reductions[threadIdx.x] = q_sumsq;
  norm_reductions[threadIdx.x] = k_sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      reductions[threadIdx.x] += reductions[threadIdx.x + stride];
      norm_reductions[threadIdx.x] += norm_reductions[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float q_scale = rsqrtf(reductions[0] + 1.0e-6f)
      * rsqrtf(static_cast<float>(head_k_dim));
  const float k_scale = rsqrtf(norm_reductions[0] + 1.0e-6f);
  const float beta = sigmoid_f32(beta_logits[v_head]);
  const float decay = __expf(a[v_head] * softplus_f32(alpha[v_head] + dt_bias[v_head]));
  const int64_t value_index = threadIdx.x;
  float core_value = 0.0f;
  if (value_index < head_v_dim) {
    const int64_t state_col = v_head * head_k_dim * head_v_dim + value_index;
    float memory = 0.0f;
    for (int64_t column = 0; column < head_k_dim; ++column) {
      memory += key[column] * k_scale
          * recurrent_state[state_col + column * head_v_dim] * decay;
    }
    const float delta = (conv[v_offset + value_index] - memory) * beta;
    for (int64_t column = 0; column < head_k_dim; ++column) {
      const int64_t state_index = state_col + column * head_v_dim;
      const float next = recurrent_state[state_index] * decay
          + key[column] * k_scale * delta;
      recurrent_state[state_index] = next;
      core_value += query[column] * q_scale * next;
    }
    core[value_index] = core_value;
    norm_reductions[threadIdx.x] = core_value * core_value;
  } else {
    norm_reductions[threadIdx.x] = 0.0f;
  }
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      norm_reductions[threadIdx.x] += norm_reductions[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (value_index < head_v_dim) {
    const int64_t index = v_head * head_v_dim + value_index;
    const float inv_rms = rsqrtf(norm_reductions[0] / static_cast<float>(head_v_dim) + 1.0e-6f);
    output[index] = core[value_index] * inv_rms * norm_weight[value_index]
        * qwen4_exp_output_gate_f32(output_gate[index]);
  }
}

__global__ void qwen4_exp_gdn_prefill_prepare_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    float* __restrict__ query,
    float* __restrict__ key,
    float* __restrict__ value,
    float* __restrict__ beta,
    float* __restrict__ decay,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim) {
  extern __shared__ float partial[];
  float* q_partial = partial;
  float* k_partial = q_partial + blockDim.x;
  const int64_t token = blockIdx.x;
  const int64_t head = blockIdx.y;
  if (token >= tokens) return;
  const int64_t key_width = num_k_heads * head_k_dim;
  const int64_t value_width = num_v_heads * head_v_dim;
  const int64_t qkv_width = 2 * key_width + value_width;
  const int64_t conv_base = token * qkv_width;
  if (head < num_k_heads) {
    const int64_t q_base = conv_base + head * head_k_dim;
    const int64_t k_base = conv_base + key_width + head * head_k_dim;
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (int64_t idx = threadIdx.x; idx < head_k_dim; idx += blockDim.x) {
      const float qv = conv[q_base + idx];
      const float kv = conv[k_base + idx];
      q_sum += qv * qv;
      k_sum += kv * kv;
    }
    q_partial[threadIdx.x] = q_sum;
    k_partial[threadIdx.x] = k_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        q_partial[threadIdx.x] += q_partial[threadIdx.x + stride];
        k_partial[threadIdx.x] += k_partial[threadIdx.x + stride];
      }
      __syncthreads();
    }
    // The reused peer recurrence applies 1/sqrt(128) to its output, matching
    // strict Qwen4Exp's query-side factor. Prepare only unit-normalizes Q here.
    const float q_scale = rsqrtf(q_partial[0] + 1.0e-6f);
    const float k_scale = rsqrtf(k_partial[0] + 1.0e-6f);
    const int64_t out_base = (token * num_k_heads + head) * head_k_dim;
    for (int64_t idx = threadIdx.x; idx < head_k_dim; idx += blockDim.x) {
      query[out_base + idx] = conv[q_base + idx] * q_scale;
      key[out_base + idx] = conv[k_base + idx] * k_scale;
    }
  }
  if (head < num_v_heads) {
    const int64_t out_base = (token * num_v_heads + head) * head_v_dim;
    const int64_t value_base = conv_base + 2 * key_width + head * head_v_dim;
    for (int64_t idx = threadIdx.x; idx < head_v_dim; idx += blockDim.x) {
      value[out_base + idx] = conv[value_base + idx];
    }
    if (threadIdx.x == 0) {
      const int64_t scalar = token * num_v_heads + head;
      beta[scalar] = sigmoid_f32(beta_logits[scalar]);
      decay[scalar] = __expf(
          a[head] * softplus_f32(alpha[scalar] + dt_bias[head]));
    }
  }
}

__global__ void qwen4_exp_gdn_prefill_sigmoid_gate_f32_kernel(
    float* __restrict__ core,
    const float* __restrict__ output_gate,
    const float* __restrict__ norm_weight,
    int64_t tokens,
    int64_t num_v_heads,
    int64_t head_v_dim) {
  extern __shared__ float partial[];
  const int64_t group = blockIdx.x;
  if (group >= tokens * num_v_heads) return;
  const int64_t base = group * head_v_dim;
  float sumsq = 0.0f;
  for (int64_t idx = threadIdx.x; idx < head_v_dim; idx += blockDim.x) {
    const float v = core[base + idx];
    sumsq += v * v;
  }
  partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(
      partial[0] / static_cast<float>(head_v_dim) + 1.0e-6f);
  for (int64_t idx = threadIdx.x; idx < head_v_dim; idx += blockDim.x) {
    core[base + idx] = core[base + idx] * inv_rms * norm_weight[idx]
        * qwen4_exp_output_gate_f32(output_gate[base + idx]);
  }
}

__device__ __forceinline__ void exact_norm128_wave_reduce(int t, const float* values, float* result) {
  float sum = (values[t] + values[t+64]) + (values[t+32] + values[t+96]);
  for (int stride = 16; stride > 0; stride >>= 1)
    sum += __shfl_down(sum, stride, 32);
  if (t == 0) *result = sum;
}

__device__ __forceinline__ void exact_norm128_wave_reduce(int t, float* values) {
  exact_norm128_wave_reduce(t, values, values);
}

__device__ inline void exact_norm128_wave_tail(float* values) {
  if (threadIdx.x < 32) exact_norm128_wave_reduce(threadIdx.x, values);
  __syncthreads();
}

template <bool REGISTER_STATE = false, bool WAVE_NORM = false,
          bool NARROW_INDEX = false, bool PRESCALE = false>
__global__ void __launch_bounds__(REGISTER_STATE ? 128 : 1024)
qwen4_exp_gdn_prefill_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ output_gate,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    const float* __restrict__ norm_weight,
    float* __restrict__ recurrent_state,
    float* __restrict__ output,
    std::conditional_t<NARROW_INDEX, int32_t, int64_t> tokens,
    std::conditional_t<NARROW_INDEX, int32_t, int64_t> num_k_heads,
    std::conditional_t<NARROW_INDEX, int32_t, int64_t> num_v_heads,
    std::conditional_t<NARROW_INDEX, int32_t, int64_t> head_k_dim,
    std::conditional_t<NARROW_INDEX, int32_t, int64_t> head_v_dim) {
  using index_t = std::conditional_t<NARROW_INDEX, int32_t, int64_t>;
  if constexpr (REGISTER_STATE) {
    head_k_dim = 128;
    head_v_dim = 128;
  }
  extern __shared__ float shared[];
  float* query = shared;
  float* key = query + head_k_dim;
  float* reductions = key + head_k_dim;
  float* core = reductions + blockDim.x;
  float* norm_reductions = core + head_v_dim;

  const index_t v_head = blockIdx.x;
  if (v_head >= num_v_heads) {
    return;
  }
  const index_t k_head = v_head % num_k_heads;
  const index_t key_width = num_k_heads * head_k_dim;
  const index_t qkv_width = 2 * key_width + num_v_heads * head_v_dim;
  const index_t q_offset = k_head * head_k_dim;
  const index_t k_offset = key_width + q_offset;
  const index_t v_offset = 2 * key_width + v_head * head_v_dim;
  const index_t core_width = num_v_heads * head_v_dim;
  const index_t value_index = threadIdx.x;
  const index_t state_col = v_head * head_k_dim * head_v_dim + value_index;

  float saved_state[REGISTER_STATE ? 128 : 1];
  if constexpr (REGISTER_STATE) {
#pragma unroll
    for (int column = 0; column < 128; ++column)
      saved_state[column] = recurrent_state[state_col + column * 128];
  }
  for (index_t token = 0; token < tokens; ++token) {
    const float* conv_row = conv + token * qkv_width;
    float q_sumsq = 0.0f;
    float k_sumsq = 0.0f;
    for (index_t column = threadIdx.x; column < head_k_dim; column += blockDim.x) {
      const float q_value = conv_row[q_offset + column];
      const float k_value = conv_row[k_offset + column];
      query[column] = q_value;
      key[column] = k_value;
      q_sumsq += q_value * q_value;
      k_sumsq += k_value * k_value;
    }
    reductions[threadIdx.x] = q_sumsq;
    norm_reductions[threadIdx.x] = k_sumsq;
    __syncthreads();
    if constexpr (PRESCALE) {
      // Each wave reduces a disjoint array; publish both with one barrier.
      const int t = threadIdx.x;
      if (t < 64) exact_norm128_wave_reduce(t & 31, t < 32 ? reductions : norm_reductions);
      __syncthreads();
    } else if constexpr (WAVE_NORM) {
      exact_norm128_wave_tail(reductions);
      exact_norm128_wave_tail(norm_reductions);
    } else {
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        reductions[threadIdx.x] += reductions[threadIdx.x + stride];
        norm_reductions[threadIdx.x] += norm_reductions[threadIdx.x + stride];
      }
      __syncthreads();
    }
    }
    const float q_scale = rsqrtf(reductions[0] + 1.0e-6f)
        * rsqrtf(static_cast<float>(head_k_dim));
    const float k_scale = rsqrtf(norm_reductions[0] + 1.0e-6f);
    if constexpr (PRESCALE) {
      static_assert(REGISTER_STATE && WAVE_NORM);
      // Round each FP32 product once before reusing it across value columns.
      query[value_index] *= q_scale;
      key[value_index] *= k_scale;
      __syncthreads();
    }
    const float beta = sigmoid_f32(beta_logits[token * num_v_heads + v_head]);
    const float decay = __expf(
        a[v_head] * softplus_f32(alpha[token * num_v_heads + v_head] + dt_bias[v_head]));
    float core_value = 0.0f;
    if (value_index < head_v_dim) {
      float memory = 0.0f;
      if constexpr (REGISTER_STATE) {
#pragma unroll
        for (int column = 0; column < 128; ++column)
          memory += (PRESCALE ? key[column] : key[column] * k_scale) * saved_state[column] * decay;
        const float delta = (conv_row[v_offset + value_index] - memory) * beta;
#pragma unroll
        for (int column = 0; column < 128; ++column) {
          float next = saved_state[column] * decay + (PRESCALE ? key[column] : key[column] * k_scale) * delta;
          // Preserve the parent's FP32 state-store boundary before Q accumulation.
          asm volatile("" : "+v"(next));
          saved_state[column] = next;
          core_value += (PRESCALE ? query[column] : query[column] * q_scale) * next;
        }
      } else {
        for (index_t column = 0; column < head_k_dim; ++column) {
          memory += key[column] * k_scale
              * recurrent_state[state_col + column * head_v_dim] * decay;
        }
        const float delta = (conv_row[v_offset + value_index] - memory) * beta;
        for (index_t column = 0; column < head_k_dim; ++column) {
          const index_t state_index = state_col + column * head_v_dim;
          const float next = recurrent_state[state_index] * decay
              + key[column] * k_scale * delta;
          recurrent_state[state_index] = next;
          core_value += query[column] * q_scale * next;
        }
      }
      if constexpr (!PRESCALE) core[value_index] = core_value;
      norm_reductions[threadIdx.x] = core_value * core_value;
    } else {
      norm_reductions[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    if constexpr (PRESCALE) {
      // The next token can write Q/K norm inputs before the slower waves
      // finish this epilogue. Publish the RMS sum in the unused core slot,
      // which is not touched again until after the next token's barriers.
      if (threadIdx.x < 32) exact_norm128_wave_reduce(threadIdx.x, norm_reductions, core);
      __syncthreads();
    } else if constexpr (WAVE_NORM) {
      exact_norm128_wave_tail(norm_reductions);
    } else {
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        norm_reductions[threadIdx.x] += norm_reductions[threadIdx.x + stride];
      }
      __syncthreads();
    }
    }
    if (value_index < head_v_dim) {
      const index_t index = v_head * head_v_dim + value_index;
      const float inv_rms = rsqrtf(
          (PRESCALE ? core[0] : norm_reductions[0]) / static_cast<float>(head_v_dim) + 1.0e-6f);
      output[token * core_width + index] = (PRESCALE ? core_value : core[value_index]) * inv_rms
          * norm_weight[value_index]
          * qwen4_exp_output_gate_f32(output_gate[token * core_width + index]);
    }
    if constexpr (!PRESCALE) __syncthreads();
  }
  if constexpr (REGISTER_STATE) {
#pragma unroll
    for (int column = 0; column < 128; ++column)
      recurrent_state[state_col + column * 128] = saved_state[column];
  }
}


// ---------------------------------------------------------------------------
// Column-warp GDN prefill (llama gated_delta_net.cu layout; lineage
// ggml-org/llama.cpp@17252c769). One warp owns one output column; the
// head_k_dim state rows are sharded across 32 lanes in registers; all
// reductions are warp shuffles (no __syncthreads in the token loop); the
// state lives in registers across the whole sequence. The output RMS norm
// crosses columns, so this kernel writes the raw core and a companion tail
// kernel applies rms-norm * weight * sigmoid(gate).
// ---------------------------------------------------------------------------
__device__ inline float warp_sum_f32(float value) {
#if defined(HIPENGINE_QWEN4_GDN_DPP) && defined(__gfx1151__)
  // pwilkin/llama.cpp@964c6f2, gated_delta_net.cu: preserve XOR16/8/4/2/1
  // pairing while avoiding the LDS crossbar used by shuffle instructions.
  value += __uint_as_float(__builtin_amdgcn_permlanex16(
      __float_as_uint(value), __float_as_uint(value),
      0x76543210, 0xFEDCBA98, true, false));
  value += __uint_as_float(__builtin_amdgcn_update_dpp(
      0, __float_as_uint(value), 0x168, 0xf, 0xf, true));
  value += __uint_as_float(__builtin_amdgcn_update_dpp(
      0, __float_as_uint(value), 0x164, 0xf, 0xf, true));
  value += __uint_as_float(__builtin_amdgcn_update_dpp(
      0, __float_as_uint(value), 0x162, 0xf, 0xf, true));
  value += __uint_as_float(__builtin_amdgcn_update_dpp(
      0, __float_as_uint(value), 0x161, 0xf, 0xf, true));
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset);
  }
#endif
  return value;
}

template <int WARPS_PER_BLOCK, int ROWS_PER_LANE>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK == 4 ? 4 : 1)
qwen4_exp_gdn_prefill_columnwarps_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    float* __restrict__ recurrent_state,
    float* __restrict__ core_out,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim) {
  const int64_t v_head = blockIdx.x;
  if (v_head >= num_v_heads) return;
  const int64_t k_head = v_head % num_k_heads;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t col = static_cast<int64_t>(blockIdx.y) * WARPS_PER_BLOCK + warp_id;
  if (col >= head_v_dim) return;
  const int64_t key_width = num_k_heads * head_k_dim;
  const int64_t qkv_width = 2 * key_width + num_v_heads * head_v_dim;
  const int64_t q_offset = k_head * head_k_dim;
  const int64_t k_offset = key_width + q_offset;
  const int64_t v_offset = 2 * key_width + v_head * head_v_dim;
  const int64_t core_width = num_v_heads * head_v_dim;
  const int64_t state_col = v_head * head_k_dim * head_v_dim + col;

  float s_shard[ROWS_PER_LANE];
  int j_idx[ROWS_PER_LANE];
#pragma unroll
  for (int r = 0; r < ROWS_PER_LANE; ++r) {
    j_idx[r] = r * 32 + lane;
    s_shard[r] = recurrent_state[state_col + j_idx[r] * head_v_dim];
  }

  for (int64_t token = 0; token < tokens; ++token) {
    const float* conv_row = conv + token * qkv_width;
    float q_r[ROWS_PER_LANE];
    float k_r[ROWS_PER_LANE];
    float q_partial = 0.0f;
    float k_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
      q_r[r] = conv_row[q_offset + j_idx[r]];
      k_r[r] = conv_row[k_offset + j_idx[r]];
      q_partial += q_r[r] * q_r[r];
      k_partial += k_r[r] * k_r[r];
    }
    const float q_scale = rsqrtf(warp_sum_f32(q_partial) + 1.0e-6f)
        * rsqrtf(static_cast<float>(head_k_dim));
    const float k_scale = rsqrtf(warp_sum_f32(k_partial) + 1.0e-6f);
    const float beta = sigmoid_f32(beta_logits[token * num_v_heads + v_head]);
    const float decay = __expf(
        a[v_head] * softplus_f32(alpha[token * num_v_heads + v_head] + dt_bias[v_head]));

    float kv_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
      kv_partial += (k_r[r] * k_scale) * s_shard[r];
    }
    const float memory = warp_sum_f32(kv_partial) * decay;
    const float delta = (conv_row[v_offset + col] - memory) * beta;

    float attn_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
      s_shard[r] = s_shard[r] * decay + (k_r[r] * k_scale) * delta;
      attn_partial += (q_r[r] * q_scale) * s_shard[r];
    }
    const float attn = warp_sum_f32(attn_partial);
    core_out[token * core_width + v_head * head_v_dim + col] = attn;
  }

#pragma unroll
  for (int r = 0; r < ROWS_PER_LANE; ++r) {
    recurrent_state[state_col + j_idx[r] * head_v_dim] = s_shard[r];
  }
}

// PF-5 tile-16 candidate adapted from halo-box PR11 a7ad7b7f
// gated_delta_net_kda_tiled_128_cuda. Unlike the external source, this body
// preserves the in-tree columnwarp arithmetic exactly: one warp computes each
// token's Q/K norms with the same r=0..3 and XOR-shuffle order, then all 16
// column warps reuse those exact scalars and raw Q/K values from LDS. Each
// column's recurrent state remains in registers for the complete sequence.
template <int TOKEN_TILE, int WARPS_PER_BLOCK, int ROWS_PER_LANE, int COLS = 1>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32, 2)
qwen4_exp_gdn_prefill_tiled_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    float* __restrict__ recurrent_state,
    float* __restrict__ core_out,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim) {
  constexpr int HEAD_DIM = 128;
  __shared__ float q_shared[TOKEN_TILE][HEAD_DIM];
  __shared__ float k_shared[TOKEN_TILE][HEAD_DIM];
  __shared__ float q_scale_shared[TOKEN_TILE];
  __shared__ float k_scale_shared[TOKEN_TILE];
  __shared__ float beta_shared[TOKEN_TILE];
  __shared__ float decay_shared[TOKEN_TILE];

  const int64_t v_head = blockIdx.x;
  const int64_t k_head = v_head % num_k_heads;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t col = (static_cast<int64_t>(blockIdx.y) * WARPS_PER_BLOCK
      + warp_id) * COLS;
  const int64_t key_width = num_k_heads * head_k_dim;
  const int64_t qkv_width = 2 * key_width + num_v_heads * head_v_dim;
  const int64_t q_offset = k_head * head_k_dim;
  const int64_t k_offset = key_width + q_offset;
  const int64_t v_offset = 2 * key_width + v_head * head_v_dim;
  const int64_t core_width = num_v_heads * head_v_dim;
  const int64_t state_col = v_head * head_k_dim * head_v_dim + col;

  float s_shard[COLS][ROWS_PER_LANE];
  int j_idx[ROWS_PER_LANE];
#pragma unroll
  for (int r = 0; r < ROWS_PER_LANE; ++r) {
    j_idx[r] = r * 32 + lane;
    for (int c = 0; c < COLS; ++c) {
      s_shard[c][r] = recurrent_state[state_col + c + j_idx[r] * head_v_dim];
    }
  }

  for (int64_t token_base = 0; token_base < tokens;
       token_base += TOKEN_TILE) {
    const int64_t remaining = tokens - token_base;
    const int tile_size = static_cast<int>(
        remaining < TOKEN_TILE ? remaining : TOKEN_TILE);
    const int tile_elements = tile_size * HEAD_DIM;
    for (int index = threadIdx.x; index < tile_elements;
         index += WARPS_PER_BLOCK * 32) {
      const int tile_token = index / HEAD_DIM;
      const int feature = index - tile_token * HEAD_DIM;
      const float* conv_row = conv + (token_base + tile_token) * qkv_width;
      q_shared[tile_token][feature] = conv_row[q_offset + feature];
      k_shared[tile_token][feature] = conv_row[k_offset + feature];
    }
    __syncthreads();

    for (int norm_token = warp_id; norm_token < tile_size; norm_token += WARPS_PER_BLOCK) {
      float q_partial = 0.0f;
      float k_partial = 0.0f;
#pragma unroll
      for (int r = 0; r < ROWS_PER_LANE; ++r) {
        const float q_value = q_shared[norm_token][j_idx[r]];
        const float k_value = k_shared[norm_token][j_idx[r]];
        q_partial += q_value * q_value;
        k_partial += k_value * k_value;
      }
      const float q_scale = rsqrtf(warp_sum_f32(q_partial) + 1.0e-6f)
          * rsqrtf(static_cast<float>(head_k_dim));
      const float k_scale = rsqrtf(warp_sum_f32(k_partial) + 1.0e-6f);
      if (lane == 0) {
        const int64_t token = token_base + norm_token;
        q_scale_shared[norm_token] = q_scale;
        k_scale_shared[norm_token] = k_scale;
        beta_shared[norm_token] = sigmoid_f32(
            beta_logits[token * num_v_heads + v_head]);
        decay_shared[norm_token] = __expf(
            a[v_head] * softplus_f32(
                alpha[token * num_v_heads + v_head] + dt_bias[v_head]));
      }
    }
    __syncthreads();

    for (int tile_token = 0; tile_token < tile_size; ++tile_token) {
      float q_r[ROWS_PER_LANE];
      float k_r[ROWS_PER_LANE];
#pragma unroll
      for (int r = 0; r < ROWS_PER_LANE; ++r) {
        q_r[r] = q_shared[tile_token][j_idx[r]];
        k_r[r] = k_shared[tile_token][j_idx[r]];
      }
      const float q_scale = q_scale_shared[tile_token];
      const float k_scale = k_scale_shared[tile_token];
      const float beta = beta_shared[tile_token];
      const float decay = decay_shared[tile_token];

#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        float kv_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
          kv_partial += (k_r[r] * k_scale) * s_shard[c][r];
        }
        const float memory = warp_sum_f32(kv_partial) * decay;
        const float* conv_row = conv + (token_base + tile_token) * qkv_width;
        const float delta = (conv_row[v_offset + col + c] - memory) * beta;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
          s_shard[c][r] = s_shard[c][r] * decay + (k_r[r] * k_scale) * delta;
          attn_partial += (q_r[r] * q_scale) * s_shard[c][r];
        }
        const float attn = warp_sum_f32(attn_partial);
        core_out[(token_base + tile_token) * core_width
            + v_head * head_v_dim + col + c] = attn;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < ROWS_PER_LANE; ++r) {
    for (int c = 0; c < COLS; ++c) {
      recurrent_state[state_col + c + j_idx[r] * head_v_dim] = s_shard[c][r];
    }
  }
}

// Row-split recurrence for the 128x128 state, ported from gufo v0.12.0+
// (commit 9cad139, MIT License, Copyright (c) 2026 gufo contributors),
// src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp, GdnRowSplitKernel
// with GdnPrepKqKernel and GdnPrepAbKernel folded in. Four lanes own one
// value column of the state (32 keys each, in registers), eight columns share
// a wave, and two blocks cover a head. The block stages four tokens at a time
// through LDS and keeps three such windows of loads in flight, one window
// ahead of the one being committed, so the serial token loop reads no global
// memory.
//
// hipEngine changes: the state stays in this file's [head][key][value]
// layout; the per-token key/query norms, their dot product, the decay and
// beta are computed in the block from the window's registers when the window
// is committed rather than by separate kernels; and the output is this
// file's unnormalized core row.
//
// This changes arithmetic relative to the column-warp owners. The state is
// decayed first and the memory, the output and the update are taken from the
// decayed state with raw keys:
//   s *= decay; u = s.k; p = s.q; delta = (v - u * inv_k) * beta;
//   out = p * q_scale + delta * inv_k * q_scale * (k.q); s += delta * inv_k * k
// which is the same recurrence with the scales applied to the two dot
// products instead of to every key, and a different summation order.
constexpr int kGdnRsWindow = 4;
constexpr int kGdnRsAhead = 3;

template <int MASK>
__device__ __forceinline__ float gdn_rs_xor_add(float x) {
#if defined(__gfx1151__) || defined(__gfx1100__)
  const int y = __builtin_amdgcn_update_dpp(
      0, __builtin_bit_cast(int, x), 0x160 | MASK, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
#else
  return x + __shfl_xor(x, MASK);
#endif
}

// The latest updates of a request that its state in memory does not hold yet. A state
// has 2 MB per layer and request (32 heads). Writing it after every token keeps the
// memory busy while the launches after the recurrence read the experts: 90 us per layer
// with eight requests on gfx1151. So a pass notes what it adds to the state, the next
// ones repeat that on what they read, and only one in several writes the state.
//
// Each request has a ring of `places` records per layer:
//   [k_heads * 128 raw keys][v_heads * 128 updates][v_heads decays]
// and a word per pass: bits 0-7 the place of the oldest record, bits 8-15 the number
// of records, bit 16 whether this pass writes the state with these records in it.
// The rows of the pass follow at the next places. The number of old and new records
// never exceeds `places`, so no record is written while a wave still reads it.
struct GdnUpdates {
  float* ring;  // Of this layer and request.
  int places;
  int oldest;
  int count;
  bool write_state;
  int k_heads;
  int v_heads;

  __device__ __forceinline__ GdnUpdates(
      float* layer_ring, int64_t slot, uint32_t word, int ring_places, int k, int v)
      : places(ring_places), oldest(word & 255u), count(word >> 8 & 255u),
        write_state(word >> 16 & 1u), k_heads(k), v_heads(v) {
    ring = layer_ring + static_cast<size_t>(slot) * places * stride();
  }
  __device__ __forceinline__ int stride() const { return (k_heads + v_heads) * 128 + v_heads; }
  // Record n, counted from the oldest. The new ones start at n = count.
  __device__ __forceinline__ float* record(int n) const {
    const int place = oldest + n;
    return ring + static_cast<size_t>(place < places ? place : place - places) * stride();
  }
  __device__ __forceinline__ float* keys(int n, int k_head) const { return record(n) + k_head * 128; }
  __device__ __forceinline__ float* updates(int n, int head) const {
    return record(n) + (k_heads + head) * 128;
  }
  __device__ __forceinline__ float* decay(int n, int head) const {
    return record(n) + (k_heads + v_heads) * 128 + head;
  }

  // Repeats the noted updates on 32 keys of one value column, a quarter of it.
  // The next two records load while one is applied.
  __device__ __forceinline__ void apply(
      float4 (&s)[8], int head, int column, int segment) const {
    struct Update {
      float4 key[8];
      float update;
      float decay;
    };
    const int k_head = head % k_heads;
    const auto load = [&](int n, Update& r) {
      if (n >= count) return;
      const float4* from = reinterpret_cast<const float4*>(keys(n, k_head)) + segment * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) r.key[i] = from[i];
      r.update = updates(n, head)[column];
      r.decay = *decay(n, head);
    };
    // The order and the rounding of the recurrence: the decay, then one fused addition.
    const auto add = [&](const Update& r) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i].x = __builtin_fmaf(r.update, r.key[i].x, s[i].x * r.decay);
        s[i].y = __builtin_fmaf(r.update, r.key[i].y, s[i].y * r.decay);
        s[i].z = __builtin_fmaf(r.update, r.key[i].z, s[i].z * r.decay);
        s[i].w = __builtin_fmaf(r.update, r.key[i].w, s[i].w * r.decay);
      }
    };
    Update r0, r1, r2;
    load(0, r0);
    load(1, r1);
    load(2, r2);
    for (int n = 0; n < count; n += 3) {
      add(r0);
      load(n + 3, r0);
      if (n + 1 >= count) break;
      add(r1);
      load(n + 4, r1);
      if (n + 2 >= count) break;
      add(r2);
      load(n + 5, r2);
    }
  }
};

__device__ __forceinline__ void gdn_store_quarter_column(
    float* column, int segment, const float4 (&s)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float* to = column + static_cast<size_t>(segment * 32 + i * 4) * 128;
    to[0] = s[i].x;
    to[128] = s[i].y;
    to[256] = s[i].z;
    to[384] = s[i].w;
  }
}

// With kChains, grid.z holds the successive rows of several requests: chains[z] is
// (first row, rows, state slot, word of GdnUpdates), every operand is that request's
// part, and replay_records is the layer's ring of `snapshot_count` places per request.
template <int kLanesPerRow, int kWaves, bool kChains = false>
__global__ void __launch_bounds__(kWaves * 32)
qwen4_exp_gdn_prefill_rowsplit_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    float* __restrict__ recurrent_state,
    float* __restrict__ core_out,
    int n_tokens,
    int k_heads,
    int v_heads,
    float* __restrict__ state_rows, int snapshot_count,
    float* __restrict__ replay_records,
    const int4* __restrict__ chains) {
  constexpr int d = 128;
  constexpr int kKeysPerLane = d / kLanesPerRow;
  constexpr int kVec = kKeysPerLane / 4;  // float4 per lane
  constexpr int kRowsPerWave = 32 / kLanesPerRow;
  constexpr int kRowsPerBlock = kRowsPerWave * kWaves;
  constexpr int kThreads = kWaves * 32;
  constexpr int kW = kGdnRsWindow;
  // v elements each thread stages per window.
  constexpr int kVItems = kW * kRowsPerBlock / kThreads;
  static_assert(kWaves >= kW, "one wave stages one token's q and k");
  static_assert(kVItems * kThreads == kW * kRowsPerBlock);
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int segment = lane % kLanesPerRow;
  const int row_local = (tid >> 5) * kRowsPerWave + lane / kLanesPerRow;
  const int row = blockIdx.y * kRowsPerBlock + row_local;
  const int kh = h % k_heads;
  const int channels = 2 * k_heads * d + v_heads * d;
  const int replay_stride = (k_heads + v_heads) * d + 3 * v_heads;

  if constexpr (kChains) {
    const int4 chain = chains[blockIdx.z];
    const size_t first = chain.x;
    n_tokens = chain.y;
    conv += first * channels;
    alpha += first * v_heads;
    beta_logits += first * v_heads;
    core_out += first * v_heads * d;
    recurrent_state += static_cast<size_t>(chain.z) * v_heads * d * d;
  }
  static_assert(!kChains || kVec == 8, "the noted updates cover a quarter of a column");
  const GdnUpdates noted(
      replay_records, kChains ? chains[blockIdx.z].z : 0,
      kChains ? static_cast<uint32_t>(chains[blockIdx.z].w) : 0u, snapshot_count, k_heads, v_heads);

  // Two window slots: q and k rows, the block's v columns, and five scalars
  // per token (inv_k, q_scale, k.q, decay, beta).
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float s_v[2][kW][kRowsPerBlock];
  __shared__ float s_misc[2][kW][5];

  // State column `row` of head h: key j at [h][j][row].
  float* state_col = recurrent_state + (static_cast<size_t>(h) * d * d) + row;
  float4 s[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const int j = segment * kKeysPerLane + i * 4;
    s[i] = make_float4(state_col[static_cast<size_t>(j) * d],
                       state_col[static_cast<size_t>(j + 1) * d],
                       state_col[static_cast<size_t>(j + 2) * d],
                       state_col[static_cast<size_t>(j + 3) * d]);
  }

  // Window loads. Waves 0..3 each take one token's q and k rows (one float4
  // of each per lane) and its alpha and beta logits; every thread takes one
  // v element (token tid / 64, column tid % 64).
  const bool qk_owner = tid < kW * 32;
  const int qk_tok = tid >> 5;
  const int qk_vec = tid & 31;
  const float* q_src = conv + kh * d + qk_vec * 4;
  const float* k_src = conv + (k_heads + kh) * d + qk_vec * 4;
  const float* v_src =
      conv + 2 * k_heads * d + h * d + blockIdx.y * kRowsPerBlock;

  struct Window {
    float4 q;
    float4 k;
    float v[kVItems];
    float alpha;
    float beta_logit;
  };
  Window r0;
  Window r1;
  Window r2;
  const auto load_window = [&](int w, Window& r) {
    const int last = n_tokens - 1;
#pragma unroll
    for (int i = 0; i < kVItems; ++i) {
      const int index = tid + i * kThreads;
      const int t_v = min(w * kW + index / kRowsPerBlock, last);
      r.v[i] = v_src[static_cast<size_t>(t_v) * channels + index % kRowsPerBlock];
    }
    if (qk_owner) {
      const int t_qk = min(w * kW + qk_tok, last);
      r.q = *reinterpret_cast<const float4*>(
          q_src + static_cast<size_t>(t_qk) * channels);
      r.k = *reinterpret_cast<const float4*>(
          k_src + static_cast<size_t>(t_qk) * channels);
      if (lane < 2) {
        r.alpha = alpha[static_cast<size_t>(t_qk) * v_heads + h];
        r.beta_logit = beta_logits[static_cast<size_t>(t_qk) * v_heads + h];
      }
    }
  };
  // A token's 32 float4 are stored [i][segment] so the four segments of a
  // column's lanes read adjacent 16-byte chunks (row-major they would be 128
  // bytes apart: a four-way bank conflict on every fragment).
  const int qk_slot = ((qk_vec % kVec) * kLanesPerRow) + (qk_vec / kVec);
  const auto commit_window = [&](const Window& r, int lds) {
#pragma unroll
    for (int i = 0; i < kVItems; ++i) {
      const int index = tid + i * kThreads;
      s_v[lds][index / kRowsPerBlock][index % kRowsPerBlock] = r.v[i];
    }
    if (qk_owner) {
      s_qk[lds][0][qk_tok][qk_slot] = r.q;
      s_qk[lds][1][qk_tok][qk_slot] = r.k;
      float qs = r.q.x * r.q.x + r.q.y * r.q.y + r.q.z * r.q.z + r.q.w * r.q.w;
      float ks = r.k.x * r.k.x + r.k.y * r.k.y + r.k.z * r.k.z + r.k.w * r.k.w;
      float kq = r.k.x * r.q.x + r.k.y * r.q.y + r.k.z * r.q.z + r.k.w * r.q.w;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        qs += __shfl_xor(qs, offset);
        ks += __shfl_xor(ks, offset);
        kq += __shfl_xor(kq, offset);
      }
      if (lane == 0) {
        s_misc[lds][qk_tok][0] = rsqrtf(ks + 1.0e-6f);
        s_misc[lds][qk_tok][1] =
            rsqrtf(qs + 1.0e-6f) * rsqrtf(static_cast<float>(d));
        s_misc[lds][qk_tok][2] = kq;
        s_misc[lds][qk_tok][3] =
            __expf(a[h] * softplus_f32(r.alpha + dt_bias[h]));
      } else if (lane == 1) {
        s_misc[lds][qk_tok][4] = sigmoid_f32(r.beta_logit);
      }
    }
  };

  const int n_windows = (n_tokens + kW - 1) / kW;
  load_window(0, r0);
  if (n_windows > 1) load_window(1, r1);
  if (n_windows > 2) load_window(2, r2);
  if constexpr (kChains) {
    noted.apply(s, h, row, segment);
    if (noted.write_state) gdn_store_quarter_column(state_col, segment, s);
  }
  commit_window(r0, 0);
  __syncthreads();
  const int core_width = v_heads * d;
  float* out_base = core_out + h * d;
  // `cur` held window w (committed already) and takes window w + 3; `next`
  // holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows) return;
    const int lds = w & 1;
    if (w + kGdnRsAhead < n_windows) load_window(w + kGdnRsAhead, cur);
    if constexpr (kChains) {
      const int tok = w * kW + qk_tok;
      if (blockIdx.y == 0 && qk_owner && tok < n_tokens) {
        if (h < k_heads)
          *reinterpret_cast<float4*>(noted.keys(noted.count + tok, h) + qk_vec * 4) =
              s_qk[lds][1][qk_tok][qk_slot];
        if (lane == 0) *noted.decay(noted.count + tok, h) = s_misc[lds][qk_tok][3];
      }
    } else if (replay_records != nullptr && blockIdx.y == 0) {
      if (qk_owner) {
        const int tok = w * kW + qk_tok;
        if (tok < n_tokens) {
          float* rec = replay_records +
              static_cast<size_t>(tok) * replay_stride;
          *reinterpret_cast<float4*>(rec + kh * d + qk_vec * 4) =
              s_qk[lds][1][qk_tok][qk_slot];
        }
      }
      if (tid < kW) {
        const int tok = w * kW + tid;
        if (tok < n_tokens) {
          float* rec = replay_records +
              static_cast<size_t>(tok) * replay_stride;
          float* misc = rec + (k_heads + v_heads) * d + h * 3;
          misc[0] = s_misc[lds][tid][0];
          misc[1] = s_misc[lds][tid][3];
          misc[2] = s_misc[lds][tid][4];
        }
      }
    }
    const int t_end = min(kW, n_tokens - w * kW);
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      const float decay = s_misc[lds][tl][3];
      float u = 0.0f;
      float p = 0.0f;
      float4 kc[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[i * kLanesPerRow + segment];
        kc[i] = k4[i * kLanesPerRow + segment];
        s[i].x *= decay;
        s[i].y *= decay;
        s[i].z *= decay;
        s[i].w *= decay;
        u += s[i].x * kc[i].x + s[i].y * kc[i].y + s[i].z * kc[i].z +
             s[i].w * kc[i].w;
        p += s[i].x * qv.x + s[i].y * qv.y + s[i].z * qv.z + s[i].w * qv.w;
      }
      u = gdn_rs_xor_add<1>(u);
      p = gdn_rs_xor_add<1>(p);
      if constexpr (kLanesPerRow == 4) {
        u = gdn_rs_xor_add<2>(u);
        p = gdn_rs_xor_add<2>(p);
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float delta =
          (s_v[lds][tl][row_local] - u * inv_k) * s_misc[lds][tl][4];
      if (segment == 0) {
        out_base[row] =
            p * q_scale + delta * inv_k * q_scale * s_misc[lds][tl][2];
      }
      const float update = delta * inv_k;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        s[i].x += update * kc[i].x;
        s[i].y += update * kc[i].y;
        s[i].z += update * kc[i].z;
        s[i].w += update * kc[i].w;
      }
      if constexpr (kChains) {
        if (segment == 0) noted.updates(noted.count + w * kW + tl, h)[row] = update;
      } else if (replay_records != nullptr && segment == 0) {
        const int tok = w * kW + tl;
        if (tok < n_tokens) {
          float* rec = replay_records +
              static_cast<size_t>(tok) * replay_stride;
          rec[(k_heads + h) * d + row] = s_v[lds][tl][row_local];
        }
      }
      if (!kChains && state_rows != nullptr && w * kW + tl < snapshot_count) {
        // The state after this token, in the recurrent state's layout, so a
        // speculative verifier can commit any row without a replay.
        float* row_state = state_rows +
            static_cast<size_t>(w * kW + tl) * v_heads * d * d +
            static_cast<size_t>(h) * d * d + row;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const int j = segment * kKeysPerLane + i * 4;
          row_state[static_cast<size_t>(j) * d] = s[i].x;
          row_state[static_cast<size_t>(j + 1) * d] = s[i].y;
          row_state[static_cast<size_t>(j + 2) * d] = s[i].z;
          row_state[static_cast<size_t>(j + 3) * d] = s[i].w;
        }
      }
      out_base += core_width;
    }
    // The other slot was last read one window ago (before the previous
    // barrier), so window w + 1 goes in without a second barrier.
    if (w + 1 < n_windows) commit_window(next, lds ^ 1);
    __syncthreads();
  };
  for (int w = 0; w < n_windows; w += kGdnRsAhead) {
    window(w, r0, r1);
    window(w + 1, r1, r2);
    window(w + 2, r2, r0);
  }
  if (replay_records == nullptr) {
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const int j = segment * kKeysPerLane + i * 4;
      state_col[static_cast<size_t>(j) * d] = s[i].x;
      state_col[static_cast<size_t>(j + 1) * d] = s[i].y;
      state_col[static_cast<size_t>(j + 2) * d] = s[i].z;
      state_col[static_cast<size_t>(j + 3) * d] = s[i].w;
    }
  }
}

// ReplaySSM commit: replay the accepted tokens' compact FP32 records into a
// layer's committed recurrent state. Same row-split geometry and update order
// as the verify producer, so the resulting state is byte-identical to the
// state the recurrence wrote after the last accepted token.
// What the convolution of one layer keeps of a request's check. Its inputs are the
// rows the check read, [row][channel]; conv is its live history.
struct Qwen4ExpGdnCommitJob {
  float* conv;
  const float* conv_inputs;
  int64_t accepted;
};

template <int kLanesPerRow, int kWaves>
__global__ void __launch_bounds__(kWaves * 32)
qwen4_exp_gdn_replay_rowsplit_f32_kernel(
    float* __restrict__ recurrent_state,
    const float* __restrict__ replay_records,
    int n_tokens,
    int accepted,
    int k_heads,
    int v_heads) {
  constexpr int d = 128;
  constexpr int kKeysPerLane = d / kLanesPerRow;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kRowsPerWave = 32 / kLanesPerRow;
  constexpr int kRowsPerBlock = kRowsPerWave * kWaves;
  const int h = blockIdx.x;
  const int layer = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int segment = lane % kLanesPerRow;
  const int row_local = (tid >> 5) * kRowsPerWave + lane / kLanesPerRow;
  const int row = blockIdx.y * kRowsPerBlock + row_local;
  const int kh = h % k_heads;
  const int replay_stride = (k_heads + v_heads) * d + 3 * v_heads;
  float* state_col = recurrent_state +
      (static_cast<size_t>(layer) * v_heads + h) * d * d + row;
  float4 s[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const int j = segment * kKeysPerLane + i * 4;
    s[i] = make_float4(state_col[static_cast<size_t>(j) * d],
                       state_col[static_cast<size_t>(j + 1) * d],
                       state_col[static_cast<size_t>(j + 2) * d],
                       state_col[static_cast<size_t>(j + 3) * d]);
  }
  for (int t = 0; t < accepted; ++t) {
    const float* rec = replay_records +
        (static_cast<size_t>(layer) * n_tokens + t) * replay_stride;
    const float4* k4 = reinterpret_cast<const float4*>(rec + kh * d);
    float4 kc[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      kc[i] = k4[segment * kVec + i];
    }
    const float* misc = rec + (k_heads + v_heads) * d + h * 3;
    const float inv_k = misc[0];
    const float decay = misc[1];
    const float beta = misc[2];
    const float v = rec[(k_heads + h) * d + row];
    float u = 0.0f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[i].x *= decay;
      s[i].y *= decay;
      s[i].z *= decay;
      s[i].w *= decay;
      u += s[i].x * kc[i].x + s[i].y * kc[i].y + s[i].z * kc[i].z +
           s[i].w * kc[i].w;
    }
    u = gdn_rs_xor_add<1>(u);
    if constexpr (kLanesPerRow == 4) {
      u = gdn_rs_xor_add<2>(u);
    }
    const float delta = (v - u * inv_k) * beta;
    const float update = delta * inv_k;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[i].x += update * kc[i].x;
      s[i].y += update * kc[i].y;
      s[i].z += update * kc[i].z;
      s[i].w += update * kc[i].w;
    }
  }
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const int j = segment * kKeysPerLane + i * 4;
    state_col[static_cast<size_t>(j) * d] = s[i].x;
    state_col[static_cast<size_t>(j + 1) * d] = s[i].y;
    state_col[static_cast<size_t>(j + 2) * d] = s[i].z;
    state_col[static_cast<size_t>(j + 3) * d] = s[i].w;
  }
}

// Row-split decode step: the single-token form of the row-split recurrence
// above, one 512-thread block per value head. Four lanes own one value column
// (32 keys each, in registers), so the state is read once and written once
// and both dot products run in registers; the column-major decode owner reads
// the state twice from global memory with one thread per column. The block's
// first wave stages q and k and computes the norms, k.q, decay and beta.
// Same arithmetic form as the row-split prefill kernel, so it differs from
// the decode owner by FP32 summation order.
__global__ void __launch_bounds__(512)
qwen4_exp_gdn_decode_rowsplit_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ output_gate,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    const float* __restrict__ norm_weight,
    float* __restrict__ recurrent_state,
    float* __restrict__ output,
    int k_heads,
    int v_heads) {
  constexpr int d = 128;
  __shared__ float4 s_q[32];
  __shared__ float4 s_k[32];
  __shared__ float s_misc[5];
  __shared__ float s_core[d];
  const int h = blockIdx.x;
  const int kh = h % k_heads;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int segment = lane & 3;
  const int col = wave * 8 + (lane >> 2);

  if (wave == 0) {
    const float4 q4 = *reinterpret_cast<const float4*>(conv + kh * d + lane * 4);
    const float4 k4 =
        *reinterpret_cast<const float4*>(conv + (k_heads + kh) * d + lane * 4);
    float qs = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
    float ks = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
    float kq = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      qs += __shfl_xor(qs, offset);
      ks += __shfl_xor(ks, offset);
      kq += __shfl_xor(kq, offset);
    }
    // [i][segment]: the four segments of a column read adjacent chunks.
    const int slot = ((lane % 8) * 4) + (lane / 8);
    s_q[slot] = q4;
    s_k[slot] = k4;
    if (lane == 0) {
      s_misc[0] = rsqrtf(ks + 1.0e-6f);
      s_misc[1] = rsqrtf(qs + 1.0e-6f) * rsqrtf(static_cast<float>(d));
      s_misc[2] = kq;
      s_misc[3] = __expf(a[h] * softplus_f32(alpha[h] + dt_bias[h]));
    } else if (lane == 1) {
      s_misc[4] = sigmoid_f32(beta_logits[h]);
    }
  }

  // State column `col` of head h: key j at [h][j][col].
  float* state_col = recurrent_state + static_cast<size_t>(h) * d * d + col;
  float4 s[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int j = segment * 32 + i * 4;
    s[i] = make_float4(state_col[static_cast<size_t>(j) * d],
                       state_col[static_cast<size_t>(j + 1) * d],
                       state_col[static_cast<size_t>(j + 2) * d],
                       state_col[static_cast<size_t>(j + 3) * d]);
  }
  const float value = conv[2 * k_heads * d + h * d + col];
  __syncthreads();

  const float decay = s_misc[3];
  float u = 0.0f;
  float p = 0.0f;
  float4 kc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float4 qv = s_q[i * 4 + segment];
    kc[i] = s_k[i * 4 + segment];
    s[i].x *= decay;
    s[i].y *= decay;
    s[i].z *= decay;
    s[i].w *= decay;
    u += s[i].x * kc[i].x + s[i].y * kc[i].y + s[i].z * kc[i].z +
         s[i].w * kc[i].w;
    p += s[i].x * qv.x + s[i].y * qv.y + s[i].z * qv.z + s[i].w * qv.w;
  }
  u = gdn_rs_xor_add<1>(u);
  p = gdn_rs_xor_add<1>(p);
  u = gdn_rs_xor_add<2>(u);
  p = gdn_rs_xor_add<2>(p);
  const float inv_k = s_misc[0];
  const float q_scale = s_misc[1];
  const float delta = (value - u * inv_k) * s_misc[4];
  const float core = p * q_scale + delta * inv_k * q_scale * s_misc[2];
  const float update = delta * inv_k;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int j = segment * 32 + i * 4;
    state_col[static_cast<size_t>(j) * d] = s[i].x + update * kc[i].x;
    state_col[static_cast<size_t>(j + 1) * d] = s[i].y + update * kc[i].y;
    state_col[static_cast<size_t>(j + 2) * d] = s[i].z + update * kc[i].z;
    state_col[static_cast<size_t>(j + 3) * d] = s[i].w + update * kc[i].w;
  }
  if (segment == 0) {
    s_core[col] = core;
  }
  __syncthreads();

  // Every wave sums the head's 128 squared outputs in the same order.
  float sumsq = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float c = s_core[r * 32 + lane];
    sumsq += c * c;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sumsq += __shfl_xor(sumsq, offset);
  }
  if (segment == 0) {
    const size_t index = static_cast<size_t>(h) * d + col;
    const float inv_rms = rsqrtf(sumsq / static_cast<float>(d) + 1.0e-6f);
    output[index] =
        core * inv_rms * norm_weight[col] * qwen4_exp_output_gate_f32(output_gate[index]);
  }
}

// Admitted row width and slab width of the indexed decode ABI. Mirrored by
// ``QWEN4_EXP_GDN_INDEXED_MAX_ROWS`` / ``QWEN4_EXP_GDN_INDEXED_MAX_STATE_SLOTS``
// in qwen4_exp_gdn.py; the pairs must agree.
constexpr int64_t kQwen4ExpGdnIndexedMaxRows = 64;
// The uniform batch check below is a shared-memory bitmap, so the slab is
// bounded to keep that bitmap a fixed 512 bytes. A 4096-slot slab at 48 heads
// already addresses ~12.9 GB of recurrent state, far past any decode regime.
constexpr int64_t kQwen4ExpGdnIndexedMaxStateSlots = 4096;
constexpr int kQwen4ExpGdnIndexedSlotBitmapWords =
    static_cast<int>(kQwen4ExpGdnIndexedMaxStateSlots / 32);

// Indexed multi-row decode step: the independent-request form of the row-split
// decode kernel above. Row ``r`` (``blockIdx.y``) reads its own Conv, scalar,
// gate and output rows and reads and writes exactly the recurrent-state slot
// ``state_indices[r]``, so every row advances its own request state and a slot
// no row selects is untouched. Each block executes the single-row kernel's
// instruction sequence on its own row, so one row's output and state are the
// single-row owner's bytes at the same inputs.
//
// The batch is validated as a whole before any read-modify-write. A slot that is
// out of range, or two rows that name the same slot, rejects every block: two
// rows sharing a slot would both read the same initial state and both write it,
// so the survivor would depend on block completion order. That is an ownership
// violation, and committing the unaffected rows anyway would be a silent partial
// update, so the whole batch is a no-op instead. The scan is one bitmap clear per
// thread plus one atomicOr per row; the decision is block-uniform and taken
// before the first ``__syncthreads()`` in the compute path, so the early exit
// cannot split a barrier.
// With kUpdates, words[row] and the layer's ring say what the state of the row's slot
// lacks (GdnUpdates), and the row notes its own update instead of writing the state.
template <bool kUpdates>
__global__ void __launch_bounds__(512)
qwen4_exp_gdn_decode_rowsplit_indexed_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ output_gate,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    const float* __restrict__ norm_weight,
    float* __restrict__ recurrent_state,
    float* __restrict__ output,
    const int64_t* __restrict__ state_indices,
    int64_t state_slots,
    int64_t conv_row_stride,
    int64_t scalar_row_stride,
    int64_t gate_row_stride,
    int64_t output_row_stride,
    int k_heads,
    int v_heads,
    float* __restrict__ ring,
    const int64_t* __restrict__ words,
    int places) {
  constexpr int d = 128;
  __shared__ float4 s_q[32];
  __shared__ float4 s_k[32];
  __shared__ float s_misc[5];
  __shared__ float s_core[d];
  __shared__ unsigned int s_slot_bitmap[kQwen4ExpGdnIndexedSlotBitmapWords];
  __shared__ int s_batch_rejected;

  const int tid = threadIdx.x;
  const int row_count = static_cast<int>(gridDim.y);
  const int h = blockIdx.x;
  const int row = blockIdx.y;
  const int64_t slot = state_indices[row];
  if (slot < 0 || slot >= state_slots) {
    // Per-block guard first: it protects this block's own state read, which
    // happens before the batch-wide decision below.
    return;
  }
  // The clear and scan run inside warp 0 (see below), so nothing to do here
  // before the loads.
  const int kh = h % k_heads;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int segment = lane & 3;
  const int col = wave * 8 + (lane >> 2);
  const float* conv_row = conv + static_cast<size_t>(row) * conv_row_stride;
  const float* gate_row =
      output_gate + static_cast<size_t>(row) * gate_row_stride;
  float* output_row = output + static_cast<size_t>(row) * output_row_stride;
  const int64_t scalar_base = static_cast<int64_t>(row) * scalar_row_stride;
  const GdnUpdates noted(ring, kUpdates ? slot : 0, kUpdates ? static_cast<uint32_t>(words[row]) : 0u,
                         places, k_heads, v_heads);
  float* state_slot = recurrent_state
      + static_cast<size_t>(slot) * static_cast<size_t>(v_heads) * d * d;

  float4 k_row;
  if (wave == 0) {
    // Clear and scan the slot bitmap inside one warp: 128 words over 32 lanes,
    // then one bit per row. The result lands in ``s_batch_rejected`` before the
    // block-wide barrier below, so the batch check costs no extra sync, and its
    // global reads overlap this warp's Q/K load.
    for (int i = lane; i < kQwen4ExpGdnIndexedSlotBitmapWords; i += 32) {
      s_slot_bitmap[i] = 0u;
    }
    if (lane == 0) {
      s_batch_rejected = 0;
    }
    __syncwarp();
    for (int i = lane; i < row_count; i += 32) {
      const int64_t scanned = state_indices[i];
      if (scanned < 0 || scanned >= state_slots) {
        atomicExch(&s_batch_rejected, 1);
      } else {
        const unsigned int bit = 1u << (scanned & 31);
        if (atomicOr(&s_slot_bitmap[scanned >> 5], bit) & bit) {
          atomicExch(&s_batch_rejected, 1);
        }
      }
    }
    const float4 q4 =
        *reinterpret_cast<const float4*>(conv_row + kh * d + lane * 4);
    const float4 k4 = *reinterpret_cast<const float4*>(
        conv_row + (k_heads + kh) * d + lane * 4);
    float qs = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
    float ks = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
    float kq = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      qs += __shfl_xor(qs, offset);
      ks += __shfl_xor(ks, offset);
      kq += __shfl_xor(kq, offset);
    }
    const int slot_index = ((lane % 8) * 4) + (lane / 8);
    s_q[slot_index] = q4;
    s_k[slot_index] = k4;
    if constexpr (kUpdates) k_row = k4;
    if (lane == 0) {
      s_misc[0] = rsqrtf(ks + 1.0e-6f);
      s_misc[1] = rsqrtf(qs + 1.0e-6f) * rsqrtf(static_cast<float>(d));
      s_misc[2] = kq;
      s_misc[3] = __expf(
          a[h] * softplus_f32(alpha[scalar_base + h] + dt_bias[h]));
    } else if (lane == 1) {
      s_misc[4] = sigmoid_f32(beta_logits[scalar_base + h]);
    }
  }

  float* state_col = state_slot + static_cast<size_t>(h) * d * d + col;
  float4 s[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int j = segment * 32 + i * 4;
    s[i] = make_float4(state_col[static_cast<size_t>(j) * d],
                       state_col[static_cast<size_t>(j + 1) * d],
                       state_col[static_cast<size_t>(j + 2) * d],
                       state_col[static_cast<size_t>(j + 3) * d]);
  }
  const float value = conv_row[2 * k_heads * d + h * d + col];
  if constexpr (kUpdates) noted.apply(s, h, col, segment);
  __syncthreads();

  // Batch-wide ownership decision, taken in warp 0 before this barrier and
  // published by it. Rejecting here is still before any write.
  if (s_batch_rejected) {
    return;
  }

  const float decay = s_misc[3];
  if constexpr (kUpdates) {
    if (noted.write_state) gdn_store_quarter_column(state_col, segment, s);
    if (wave == 0) {
      if (h < k_heads) *reinterpret_cast<float4*>(noted.keys(noted.count, h) + lane * 4) = k_row;
      if (lane == 0) *noted.decay(noted.count, h) = decay;
    }
  }
  float u = 0.0f;
  float p = 0.0f;
  float4 kc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float4 qv = s_q[i * 4 + segment];
    kc[i] = s_k[i * 4 + segment];
    s[i].x *= decay;
    s[i].y *= decay;
    s[i].z *= decay;
    s[i].w *= decay;
    u += s[i].x * kc[i].x + s[i].y * kc[i].y + s[i].z * kc[i].z +
         s[i].w * kc[i].w;
    p += s[i].x * qv.x + s[i].y * qv.y + s[i].z * qv.z + s[i].w * qv.w;
  }
  u = gdn_rs_xor_add<1>(u);
  p = gdn_rs_xor_add<1>(p);
  u = gdn_rs_xor_add<2>(u);
  p = gdn_rs_xor_add<2>(p);
  const float inv_k = s_misc[0];
  const float q_scale = s_misc[1];
  const float delta = (value - u * inv_k) * s_misc[4];
  const float core = p * q_scale + delta * inv_k * q_scale * s_misc[2];
  const float update = delta * inv_k;
  if constexpr (kUpdates) {
    if (segment == 0) noted.updates(noted.count, h)[col] = update;
  }
#pragma unroll
  for (int i = 0; i < (kUpdates ? 0 : 8); ++i) {
    const int j = segment * 32 + i * 4;
    state_col[static_cast<size_t>(j) * d] = s[i].x + update * kc[i].x;
    state_col[static_cast<size_t>(j + 1) * d] = s[i].y + update * kc[i].y;
    state_col[static_cast<size_t>(j + 2) * d] = s[i].z + update * kc[i].z;
    state_col[static_cast<size_t>(j + 3) * d] = s[i].w + update * kc[i].w;
  }
  if (segment == 0) {
    s_core[col] = core;
  }
  __syncthreads();

  float sumsq = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float c = s_core[r * 32 + lane];
    sumsq += c * c;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sumsq += __shfl_xor(sumsq, offset);
  }
  if (segment == 0) {
    const size_t index = static_cast<size_t>(h) * d + col;
    const float inv_rms = rsqrtf(sumsq / static_cast<float>(d) + 1.0e-6f);
    output_row[index] =
        core * inv_rms * norm_weight[col] * qwen4_exp_output_gate_f32(gate_row[index]);
  }
}

__global__ void qwen4_exp_gdn_state_transpose_f32_kernel(
    const float* __restrict__ source,
    float* __restrict__ destination,
    int64_t heads,
    int64_t key_dim,
    int64_t value_dim,
    bool strict_to_transposed) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t elements = heads * key_dim * value_dim;
  if (index >= elements) return;
  const int64_t value = index % value_dim;
  const int64_t key = (index / value_dim) % key_dim;
  const int64_t head = index / (key_dim * value_dim);
  if (strict_to_transposed) {
    destination[(head * value_dim + value) * key_dim + key] = source[index];
  } else {
    destination[index] = source[(head * value_dim + value) * key_dim + key];
  }
}

__global__ void qwen4_exp_gdn_decode_transposed_f32_kernel(
    const float* __restrict__ query, const float* __restrict__ key,
    const float* __restrict__ value, const float* __restrict__ beta,
    const float* __restrict__ decay, float* __restrict__ state,
    float* __restrict__ core, int64_t num_k_heads, int64_t num_v_heads,
    int64_t head_k_dim, int64_t head_v_dim) {
  const int64_t v_head = blockIdx.x;
  const int64_t value_index = blockIdx.y;
  const int lane = threadIdx.x;
  if (v_head >= num_v_heads || value_index >= head_v_dim) return;
  const int64_t k_head = v_head % num_k_heads;
  const int64_t state_base = (v_head * head_v_dim + value_index) * head_k_dim;
  float memory = 0.0f;
  for (int64_t column = lane; column < head_k_dim; column += 32) {
    memory += key[k_head * head_k_dim + column]
        * state[state_base + column] * decay[v_head];
  }
  for (int offset = 16; offset > 0; offset >>= 1) memory += __shfl_down(memory, offset, 32);
  float delta = 0.0f;
  if (lane == 0) delta = (value[v_head * head_v_dim + value_index] - memory) * beta[v_head];
  delta = __shfl(delta, 0, 32);
  float result = 0.0f;
  for (int64_t column = lane; column < head_k_dim; column += 32) {
    const float next = state[state_base + column] * decay[v_head]
        + key[k_head * head_k_dim + column] * delta;
    state[state_base + column] = next;
    result += query[k_head * head_k_dim + column] * next;
  }
  for (int offset = 16; offset > 0; offset >>= 1) result += __shfl_down(result, offset, 32);
  if (lane == 0) {
    core[v_head * head_v_dim + value_index] = result
        * rsqrtf(static_cast<float>(head_k_dim));
  }
}

__global__ void qwen4_exp_gdn_state_transpose_inplace_f32_kernel(
    float* state, int64_t matrices, int64_t dimension) {
  const int64_t matrix = blockIdx.y;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t row = index / dimension;
  const int64_t col = index % dimension;
  if (matrix >= matrices || row >= dimension || col <= row) return;
  const int64_t base = matrix * dimension * dimension;
  const float value = state[base + row * dimension + col];
  state[base + row * dimension + col] = state[base + col * dimension + row];
  state[base + col * dimension + row] = value;
}

__global__ void qwen4_exp_gdn_core_norm_gate_f32_kernel(
    float* __restrict__ core,
    const float* __restrict__ output_gate,
    const float* __restrict__ norm_weight,
    int64_t tokens,
    int64_t core_width,
    int64_t num_v_heads,
    int64_t head_v_dim) {
  const int64_t token = blockIdx.x;
  const int64_t v_head = blockIdx.y;
  const int lane = threadIdx.x;
  __shared__ float reductions[32];
  const int64_t base = token * core_width + v_head * head_v_dim;
  float partial = 0.0f;
  for (int64_t col = lane; col < head_v_dim; col += 32) {
    const float value = core[base + col];
    partial += value * value;
  }
  partial = warp_sum_f32(partial);
  if (lane == 0) reductions[0] = partial;
  __syncthreads();
  const float inv_rms = rsqrtf(
      reductions[0] / static_cast<float>(head_v_dim) + 1.0e-6f);
  for (int64_t col = lane; col < head_v_dim; col += 32) {
    core[base + col] = core[base + col] * inv_rms
        * norm_weight[col]
        * qwen4_exp_output_gate_f32(output_gate[base + col]);
  }
}

// The same norm/gate as qwen4_exp_gdn_core_norm_gate_f32_kernel with eight
// (token, head) pairs per workgroup, one per wave. Each wave runs the parent's
// per-lane partial sums, the parent's wave reduction and the parent's
// epilogue, and reads the sum from lane 0 as the parent does through LDS, so
// the result is bit-identical; only the launch geometry changes (one
// workgroup per eight pairs instead of one 32-thread workgroup per pair).
// ``core_f16`` (optional) receives half(core) for every element written, the
// bytes the standalone FP32-to-F16 cast would produce from the result.
__global__ void qwen4_exp_gdn_core_norm_gate_waves_f32_kernel(
    float* __restrict__ core,
    const float* __restrict__ output_gate,
    const float* __restrict__ norm_weight,
    int64_t tokens,
    int64_t core_width,
    int64_t num_v_heads,
    int64_t head_v_dim,
    uint16_t* __restrict__ core_f16) {
  const int lane = threadIdx.x & 31;
  const int64_t pair = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32)
      + (threadIdx.x >> 5);
  if (pair >= tokens * num_v_heads) return;
  const int64_t token = pair / num_v_heads;
  const int64_t v_head = pair % num_v_heads;
  const int64_t base = token * core_width + v_head * head_v_dim;
  float partial = 0.0f;
  for (int64_t col = lane; col < head_v_dim; col += 32) {
    const float value = core[base + col];
    partial += value * value;
  }
  partial = warp_sum_f32(partial);
  const float total = __shfl(partial, 0);
  const float inv_rms = rsqrtf(
      total / static_cast<float>(head_v_dim) + 1.0e-6f);
  for (int64_t col = lane; col < head_v_dim; col += 32) {
    const float value = core[base + col] * inv_rms
        * norm_weight[col]
        * qwen4_exp_output_gate_f32(output_gate[base + col]);
    core[base + col] = value;
    if (core_f16 != nullptr) {
      // Convert the stored FP32 register itself so the image is half(core).
      uint32_t half_bits;
      asm volatile("v_cvt_f16_f32 %0, %1" : "=v"(half_bits) : "v"(value));
      core_f16[base + col] = static_cast<uint16_t>(half_bits);
    }
  }
}

int launch_core_norm_gate_waves(
    void* core, const void* output_gate, const void* norm_weight,
    int64_t tokens, int64_t num_v_heads, int64_t head_v_dim,
    hipStream_t stream, void* core_f16 = nullptr) {
  const int64_t pairs = tokens * num_v_heads;
  hipLaunchKernelGGL(
      qwen4_exp_gdn_core_norm_gate_waves_f32_kernel,
      dim3(static_cast<uint32_t>((pairs + 7) / 8)),
      dim3(256), 0, stream,
      static_cast<float*>(core),
      static_cast<const float*>(output_gate),
      static_cast<const float*>(norm_weight),
      tokens, num_v_heads * head_v_dim, num_v_heads, head_v_dim,
      static_cast<uint16_t*>(core_f16));
  return static_cast<int>(hipGetLastError());
}

}  // namespace

// Standalone norm/gate launches. The per-pair parent stays reachable as the
// strict reference for the eight-wave kernel's bit-parity test.
extern "C" int hipengine_qwen4_exp_gdn_core_norm_gate_f32(
    void* core, const void* output_gate, const void* norm_weight,
    int64_t tokens, int64_t num_v_heads, int64_t head_v_dim,
    hipStream_t stream) {
  if (!core || !output_gate || !norm_weight || tokens <= 0 ||
      num_v_heads <= 0 || head_v_dim <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qwen4_exp_gdn_core_norm_gate_f32_kernel,
      dim3(static_cast<uint32_t>(tokens),
           static_cast<uint32_t>(num_v_heads)),
      dim3(32), 0, stream,
      static_cast<float*>(core),
      static_cast<const float*>(output_gate),
      static_cast<const float*>(norm_weight),
      tokens, num_v_heads * head_v_dim, num_v_heads, head_v_dim);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_core_norm_gate_waves_f32(
    void* core, const void* output_gate, const void* norm_weight,
    int64_t tokens, int64_t num_v_heads, int64_t head_v_dim,
    hipStream_t stream) {
  if (!core || !output_gate || !norm_weight || tokens <= 0 ||
      num_v_heads <= 0 || head_v_dim <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return launch_core_norm_gate_waves(
      core, output_gate, norm_weight, tokens, num_v_heads, head_v_dim, stream);
}

extern "C" int hipengine_qwen4_exp_gdn_decode_f32(
    const void* conv,
    const void* output_gate,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    const void* norm_weight,
    void* recurrent_state,
    void* output,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !output || num_k_heads <= 0 ||
      num_v_heads <= 0 || num_v_heads % num_k_heads || head_k_dim <= 0 ||
      head_v_dim <= 0 || head_v_dim > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(2 * head_k_dim + 2 * threads + head_v_dim)
      * sizeof(float);
  hipLaunchKernelGGL(
      qwen4_exp_gdn_decode_f32_kernel,
      dim3(static_cast<uint32_t>(num_v_heads)), dim3(threads), shared, stream,
      static_cast<const float*>(conv), static_cast<const float*>(output_gate),
      static_cast<const float*>(alpha), static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias), static_cast<const float*>(a),
      static_cast<const float*>(norm_weight), static_cast<float*>(recurrent_state),
      static_cast<float*>(output), num_k_heads, num_v_heads, head_k_dim, head_v_dim);
  return static_cast<int>(hipGetLastError());
}

// Row-split decode step. Arguments as hipengine_qwen4_exp_gdn_decode_f32.
extern "C" int hipengine_qwen4_exp_gdn_decode_rowsplit_f32(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* output,
    int64_t num_k_heads, int64_t num_v_heads, int64_t head_k_dim,
    int64_t head_v_dim, hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !output || num_k_heads <= 0 ||
      num_k_heads > 64 || num_v_heads <= 0 || num_v_heads > 4096 ||
      num_v_heads % num_k_heads || head_k_dim != 128 || head_v_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qwen4_exp_gdn_decode_rowsplit_f32_kernel,
      dim3(static_cast<uint32_t>(num_v_heads)), dim3(512), 0, stream,
      static_cast<const float*>(conv), static_cast<const float*>(output_gate),
      static_cast<const float*>(alpha), static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias), static_cast<const float*>(a),
      static_cast<const float*>(norm_weight), static_cast<float*>(recurrent_state),
      static_cast<float*>(output), static_cast<int>(num_k_heads),
      static_cast<int>(num_v_heads));
  return static_cast<int>(hipGetLastError());
}

// Indexed multi-row decode step. Arguments as
// hipengine_qwen4_exp_gdn_decode_rowsplit_f32, with one packed row per grid.y
// index and one int64 state slot per row.
//
// Every bound the Python wrapper enforces is mirrored here, because this symbol
// is reachable directly and a stride smaller than one packed row would make
// adjacent rows overlap (row r would read row r+1's Conv values) while still
// passing a "positive stride" check.
template <bool kUpdates>
static int launch_gdn_decode_rowsplit_indexed(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* output,
    const void* state_indices, int64_t rows, int64_t state_slots,
    int64_t conv_row_stride, int64_t scalar_row_stride,
    int64_t gate_row_stride, int64_t output_row_stride,
    int64_t num_k_heads, int64_t num_v_heads, int64_t head_k_dim,
    int64_t head_v_dim, void* ring, const void* words, int64_t places,
    hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !output || !state_indices ||
      num_k_heads <= 0 || num_k_heads > 64 || num_v_heads <= 0 ||
      num_v_heads > 4096 || num_v_heads % num_k_heads ||
      head_k_dim != 128 || head_v_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (rows <= 0 || rows > kQwen4ExpGdnIndexedMaxRows || state_slots <= 0 ||
      state_slots < rows ||
      state_slots > kQwen4ExpGdnIndexedMaxStateSlots) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t conv_width =
      2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
  const int64_t core_width = num_v_heads * head_v_dim;
  if (conv_row_stride < conv_width || scalar_row_stride < num_v_heads ||
      gate_row_stride < core_width || output_row_stride < core_width) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // The Conv Q/K loads are float4, so every row base must stay 16-byte aligned:
  // the allocation base has to be aligned and the stride a whole float4.
  if ((conv_row_stride & 3) ||
      (reinterpret_cast<uintptr_t>(conv) & 15u) ||
      (reinterpret_cast<uintptr_t>(state_indices) & 7u)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_decode_rowsplit_indexed_f32_kernel<kUpdates>),
      dim3(static_cast<uint32_t>(num_v_heads), static_cast<uint32_t>(rows)),
      dim3(512), 0, stream,
      static_cast<const float*>(conv), static_cast<const float*>(output_gate),
      static_cast<const float*>(alpha), static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias), static_cast<const float*>(a),
      static_cast<const float*>(norm_weight),
      static_cast<float*>(recurrent_state), static_cast<float*>(output),
      static_cast<const int64_t*>(state_indices), state_slots,
      conv_row_stride, scalar_row_stride, gate_row_stride, output_row_stride,
      static_cast<int>(num_k_heads), static_cast<int>(num_v_heads),
      static_cast<float*>(ring), static_cast<const int64_t*>(words), static_cast<int>(places));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_decode_rowsplit_indexed_f32(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* output,
    const void* state_indices, int64_t rows, int64_t state_slots,
    int64_t conv_row_stride, int64_t scalar_row_stride,
    int64_t gate_row_stride, int64_t output_row_stride,
    int64_t num_k_heads, int64_t num_v_heads, int64_t head_k_dim,
    int64_t head_v_dim, hipStream_t stream) {
  return launch_gdn_decode_rowsplit_indexed<false>(
      conv, output_gate, alpha, beta_logits, dt_bias, a, norm_weight, recurrent_state,
      output, state_indices, rows, state_slots, conv_row_stride, scalar_row_stride,
      gate_row_stride, output_row_stride, num_k_heads, num_v_heads, head_k_dim,
      head_v_dim, nullptr, nullptr, 0, stream);
}

static bool gdn_updates_invalid(
    const void* ring, const void* words, int64_t places, int64_t k_heads, int64_t v_heads) {
  return !ring || !words || places < 2 || places > 255 || (reinterpret_cast<uintptr_t>(ring) & 15u) ||
      ((k_heads + v_heads) * 128 + v_heads) % 4;
}

// The same step, but the row notes its update in the layer's ring (GdnUpdates).
extern "C" int hipengine_qwen4_exp_gdn_decode_updates_f32(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* output,
    const void* state_indices, void* ring, const void* words, int64_t rows,
    int64_t state_slots, int64_t num_k_heads, int64_t num_v_heads, int64_t places,
    hipStream_t stream) {
  if (gdn_updates_invalid(ring, words, places, num_k_heads, num_v_heads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t core = num_v_heads * 128;
  return launch_gdn_decode_rowsplit_indexed<true>(
      conv, output_gate, alpha, beta_logits, dt_bias, a, norm_weight, recurrent_state,
      output, state_indices, rows, state_slots, 2 * num_k_heads * 128 + core, num_v_heads,
      core, core, num_k_heads, num_v_heads, 128, 128, ring, words, places, stream);
}

// Brings states up to date: job j is (state slot, word of GdnUpdates) and applies to every layer.
// states[l] and rings[l] are layer l's.
__global__ void __launch_bounds__(128)
qwen4_exp_gdn_settle_kernel(
    float* const* __restrict__ states, float* const* __restrict__ rings,
    const int64_t* __restrict__ jobs, int places, int k_heads, int v_heads, int layers) {
  const int layer = blockIdx.z % layers;
  const int64_t* job = jobs + blockIdx.z / layers * 2;
  const int h = blockIdx.x, lane = threadIdx.x & 31, segment = lane & 3;
  const int column = blockIdx.y * 32 + (threadIdx.x >> 5) * 8 + (lane >> 2);
  const GdnUpdates noted(rings[layer], job[0], static_cast<uint32_t>(job[1]), places, k_heads, v_heads);
  if (!noted.count) return;
  float* state_col = states[layer] + (static_cast<size_t>(job[0]) * v_heads + h) * 128 * 128 + column;
  float4 s[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float* from = state_col + static_cast<size_t>(segment * 32 + i * 4) * 128;
    s[i] = make_float4(from[0], from[128], from[256], from[384]);
  }
  noted.apply(s, h, column, segment);
  gdn_store_quarter_column(state_col, segment, s);
}

extern "C" int hipengine_qwen4_exp_gdn_settle(
    float* const* states, float* const* rings, const int64_t* jobs, int64_t n_jobs,
    int64_t layers, int64_t num_k_heads, int64_t num_v_heads, int64_t places, hipStream_t stream) {
  if (!states || !jobs || n_jobs <= 0 || layers <= 0 || n_jobs * layers > 65535 || num_k_heads <= 0 ||
      num_k_heads > 64 || num_v_heads <= 0 || num_v_heads > 256 ||
      gdn_updates_invalid(rings, jobs, places, num_k_heads, num_v_heads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qwen4_exp_gdn_settle_kernel,
      dim3(static_cast<uint32_t>(num_v_heads), 4, static_cast<uint32_t>(n_jobs * layers)), dim3(128), 0,
      stream, states, rings, jobs, static_cast<int>(places), static_cast<int>(num_k_heads),
      static_cast<int>(num_v_heads), static_cast<int>(layers));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_state_transpose_f32(
    const void* source, void* destination, int64_t heads, int64_t key_dim,
    int64_t value_dim, int32_t strict_to_transposed, hipStream_t stream) {
  if (!source || !destination || heads <= 0 || key_dim <= 0 || value_dim <= 0 ||
      (strict_to_transposed != 0 && strict_to_transposed != 1)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const int64_t elements = heads * key_dim * value_dim;
  hipLaunchKernelGGL(
      qwen4_exp_gdn_state_transpose_f32_kernel,
      dim3(static_cast<uint32_t>((elements + threads - 1) / threads)),
      dim3(threads), 0, stream, static_cast<const float*>(source),
      static_cast<float*>(destination), heads, key_dim, value_dim,
      strict_to_transposed != 0);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_state_transpose_inplace_f32(
    void* state, int64_t matrices, int64_t dimension, hipStream_t stream) {
  if (!state || matrices <= 0 || dimension <= 0) return static_cast<int>(hipErrorInvalidValue);
  constexpr int threads = 256;
  const int64_t elements = dimension * dimension;
  hipLaunchKernelGGL(qwen4_exp_gdn_state_transpose_inplace_f32_kernel,
      dim3(static_cast<uint32_t>((elements + threads - 1) / threads), static_cast<uint32_t>(matrices)),
      dim3(threads), 0, stream, static_cast<float*>(state), matrices, dimension);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_decode_transposed_f32(
    const void* query, const void* key, const void* value, const void* beta,
    const void* decay, void* state, void* core, int64_t num_k_heads,
    int64_t num_v_heads, int64_t head_k_dim, int64_t head_v_dim,
    hipStream_t stream) {
  if (!query || !key || !value || !beta || !decay || !state || !core ||
      num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads ||
      head_k_dim != 128 || head_v_dim != 128) return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(qwen4_exp_gdn_decode_transposed_f32_kernel,
      dim3(static_cast<uint32_t>(num_v_heads), static_cast<uint32_t>(head_v_dim)),
      dim3(32), 0, stream, static_cast<const float*>(query), static_cast<const float*>(key),
      static_cast<const float*>(value), static_cast<const float*>(beta), static_cast<const float*>(decay),
      static_cast<float*>(state), static_cast<float*>(core), num_k_heads, num_v_heads,
      head_k_dim, head_v_dim);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_prefill_prepare_f32(
    const void* conv,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    void* query,
    void* key,
    void* value,
    void* beta,
    void* decay,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!conv || !alpha || !beta_logits || !dt_bias || !a || !query || !key ||
      !value || !beta || !decay || tokens <= 0 || num_k_heads <= 0 ||
      num_v_heads <= 0 || num_v_heads % num_k_heads || head_k_dim <= 0 ||
      head_v_dim <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 128;
  const int64_t grid_heads = num_k_heads > num_v_heads ? num_k_heads : num_v_heads;
  hipLaunchKernelGGL(
      qwen4_exp_gdn_prefill_prepare_f32_kernel,
      dim3(static_cast<uint32_t>(tokens), static_cast<uint32_t>(grid_heads)),
      dim3(threads), 2 * threads * sizeof(float), stream,
      static_cast<const float*>(conv), static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits), static_cast<const float*>(dt_bias),
      static_cast<const float*>(a), static_cast<float*>(query),
      static_cast<float*>(key), static_cast<float*>(value),
      static_cast<float*>(beta), static_cast<float*>(decay), tokens, num_k_heads,
      num_v_heads, head_k_dim, head_v_dim);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_prefill_sigmoid_gate_f32(
    void* core,
    const void* output_gate,
    const void* norm_weight,
    int64_t tokens,
    int64_t num_v_heads,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!core || !output_gate || !norm_weight || tokens <= 0 ||
      num_v_heads <= 0 || head_v_dim <= 0 || head_v_dim > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 128;
  hipLaunchKernelGGL(
      qwen4_exp_gdn_prefill_sigmoid_gate_f32_kernel,
      dim3(static_cast<uint32_t>(tokens * num_v_heads)), dim3(threads),
      threads * sizeof(float), stream, static_cast<float*>(core),
      static_cast<const float*>(output_gate),
      static_cast<const float*>(norm_weight), tokens, num_v_heads, head_v_dim);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_gdn_prefill_f32(
    const void* conv,
    const void* output_gate,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    const void* norm_weight,
    void* recurrent_state,
    void* output,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !output || tokens <= 0 ||
      num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads ||
      head_k_dim <= 0 || head_v_dim <= 0 || head_v_dim > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 128;
  const size_t shared = static_cast<size_t>(2 * head_k_dim + 2 * threads + head_v_dim)
      * sizeof(float);
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_prefill_f32_kernel<false>),
      dim3(static_cast<uint32_t>(num_v_heads)), dim3(threads), shared, stream,
      static_cast<const float*>(conv), static_cast<const float*>(output_gate),
      static_cast<const float*>(alpha), static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias), static_cast<const float*>(a),
      static_cast<const float*>(norm_weight), static_cast<float*>(recurrent_state),
      static_cast<float*>(output), tokens, num_k_heads, num_v_heads,
      head_k_dim, head_v_dim);
  return static_cast<int>(hipGetLastError());
}


template <bool WAVE_NORM, bool NARROW_INDEX = false, bool PRESCALE = false>
int launch_register_gdn(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* output,
    int64_t tokens, int64_t num_k_heads, int64_t num_v_heads,
    int64_t head_k_dim, int64_t head_v_dim, hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !output || tokens <= 0 ||
      num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads ||
      head_k_dim != 128 || head_v_dim != 128)
    return static_cast<int>(hipErrorInvalidValue);
  if constexpr (NARROW_INDEX) {
    // Division-based admission avoids overflowing even adversarial int64 ABI
    // dimensions. Every element count (not just each dimension) must fit.
    if (num_v_heads > INT32_MAX / (128 * 128))
      return static_cast<int>(hipErrorInvalidValue);
    const int64_t qkv_width = (2 * num_k_heads + num_v_heads) * 128;
    if (tokens > INT32_MAX / qkv_width)
      return static_cast<int>(hipErrorInvalidValue);
  }
  if constexpr (PRESCALE) {
    if (tokens < 2 || tokens > 4096 || num_k_heads != 16 || num_v_heads != 32)
      return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL((qwen4_exp_gdn_prefill_f32_kernel<true, WAVE_NORM, NARROW_INDEX, PRESCALE>),
      dim3(static_cast<uint32_t>(num_v_heads)), dim3(128), 640 * sizeof(float), stream,
      static_cast<const float*>(conv), static_cast<const float*>(output_gate),
      static_cast<const float*>(alpha), static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias), static_cast<const float*>(a),
      static_cast<const float*>(norm_weight), static_cast<float*>(recurrent_state),
      static_cast<float*>(output), tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim);
  return static_cast<int>(hipGetLastError());
}

#define REGISTER_GDN_ENTRY(NAME, WAVE) \
extern "C" int NAME(const void* c, const void* gate, const void* alpha, \
    const void* beta, const void* dt, const void* a, const void* norm, void* state, void* out, \
    int64_t t, int64_t hk, int64_t hv, int64_t dk, int64_t dv, hipStream_t s) { \
  return launch_register_gdn<WAVE>(c,gate,alpha,beta,dt,a,norm,state,out,t,hk,hv,dk,dv,s); \
}
REGISTER_GDN_ENTRY(hipengine_qwen4_exp_gdn_register_prefill_f32, false)
REGISTER_GDN_ENTRY(hipengine_qwen4_exp_gdn_wave_norm_prefill_f32, true)

extern "C" int hipengine_qwen4_exp_gdn_wave_norm_narrow_prefill_f32(
    const void* c, const void* gate, const void* alpha, const void* beta,
    const void* dt, const void* a, const void* norm, void* state, void* out,
    int64_t t, int64_t hk, int64_t hv, int64_t dk, int64_t dv, hipStream_t s) {
  return launch_register_gdn<true, true>(c, gate, alpha, beta, dt, a, norm,
                                         state, out, t, hk, hv, dk, dv, s);
}
extern "C" int hipengine_qwen4_exp_gdn_prescale_prefill_f32(
    const void* c, const void* gate, const void* alpha, const void* beta,
    const void* dt, const void* a, const void* norm, void* state, void* out,
    int64_t t, int64_t hk, int64_t hv, int64_t dk, int64_t dv, hipStream_t s) {
  return launch_register_gdn<true, true, true>(c, gate, alpha, beta, dt, a, norm,
                                              state, out, t, hk, hv, dk, dv, s);
}
#undef REGISTER_GDN_ENTRY


extern "C" int hipengine_qwen4_exp_gdn_prefill_columnwarps_f32(
    const void* conv,
    const void* output_gate,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    const void* norm_weight,
    void* recurrent_state,
    void* core,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !core ||
      tokens <= 0 || num_k_heads <= 0 || num_v_heads <= 0 ||
      num_v_heads % num_k_heads || head_k_dim != 128 || head_v_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t col_blocks = head_v_dim / 4;  // 4 columns (warps) per block
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_prefill_columnwarps_f32_kernel<4, 4>),
      dim3(static_cast<uint32_t>(num_v_heads),
           static_cast<uint32_t>(col_blocks)),
      dim3(128), 0, stream,
      static_cast<const float*>(conv),
      static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias),
      static_cast<const float*>(a),
      static_cast<float*>(recurrent_state),
      static_cast<float*>(core),
      tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim);
  const int err = static_cast<int>(hipGetLastError());
  if (err != 0) return err;
  return launch_core_norm_gate_waves(
      core, output_gate, norm_weight, tokens, num_v_heads, head_v_dim, stream);
}

extern "C" int hipengine_qwen4_exp_gdn_prefill_tiled16_f32(
    const void* conv,
    const void* output_gate,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    const void* norm_weight,
    void* recurrent_state,
    void* core,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !core || tokens < 16 ||
      num_k_heads != 16 || (num_v_heads != 32 && num_v_heads != 48) ||
      head_k_dim != 128 || head_v_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int token_tile = 16;
#ifdef HIPENGINE_QWEN4_GDN_MULTI_COLUMN
  constexpr int warps_per_block = 8;
  constexpr int cols = 8;
#else
  constexpr int warps_per_block = 16;
  constexpr int cols = 1;
#endif
  constexpr int rows_per_lane = 4;
  const int64_t col_blocks = head_v_dim / (warps_per_block * cols);
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_prefill_tiled_f32_kernel<
          token_tile, warps_per_block, rows_per_lane, cols>),
      dim3(static_cast<uint32_t>(num_v_heads),
           static_cast<uint32_t>(col_blocks)),
      dim3(warps_per_block * 32), 0, stream,
      static_cast<const float*>(conv),
      static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias),
      static_cast<const float*>(a),
      static_cast<float*>(recurrent_state),
      static_cast<float*>(core),
      tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim);
  const int err = static_cast<int>(hipGetLastError());
  if (err != 0) return err;
  return launch_core_norm_gate_waves(
      core, output_gate, norm_weight, tokens, num_v_heads, head_v_dim, stream);
}

// Row-split recurrence followed by the wave norm/gate epilogue. Arguments
// as hipengine_qwen4_exp_gdn_prefill_tiled16_f32.
static int gdn_prefill_rowsplit_launch(
    const void* conv,
    const void* output_gate,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    const void* norm_weight,
    void* recurrent_state,
    void* core,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream,
    void* core_f16,
    void* state_rows = nullptr, int64_t snapshot_count = 0,
    void* replay_records = nullptr) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !core || tokens <= 0 ||
      tokens > INT32_MAX / 64 || num_k_heads <= 0 || num_k_heads > 64 ||
      num_v_heads <= 0 || num_v_heads > 256 || head_k_dim != 128 ||
      head_v_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
// Four lanes per column in 128-thread blocks (192 blocks at 48 heads) is the
// measured layout on gfx1151 at 4096 tokens and 48 heads, recurrence plus
// epilogue: 5.58 ms, against 5.82 for two lanes per column in 128-thread
// blocks and 7.93 / 7.95 for either lane count in 256-thread blocks.
#ifndef HIPENGINE_QWEN4_GDN_RS_LANES
#define HIPENGINE_QWEN4_GDN_RS_LANES 4
#endif
#ifndef HIPENGINE_QWEN4_GDN_RS_WAVES
#define HIPENGINE_QWEN4_GDN_RS_WAVES 4
#endif
  constexpr int rs_lanes = HIPENGINE_QWEN4_GDN_RS_LANES;
  constexpr int rs_waves = HIPENGINE_QWEN4_GDN_RS_WAVES;
  constexpr int rs_rows_per_block = (32 / rs_lanes) * rs_waves;
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_prefill_rowsplit_f32_kernel<rs_lanes, rs_waves>),
      dim3(static_cast<uint32_t>(num_v_heads), 128 / rs_rows_per_block),
      dim3(rs_waves * 32), 0, stream,
      static_cast<const float*>(conv),
      static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias),
      static_cast<const float*>(a),
      static_cast<float*>(recurrent_state),
      static_cast<float*>(core),
      static_cast<int>(tokens), static_cast<int>(num_k_heads),
      static_cast<int>(num_v_heads), static_cast<float*>(state_rows),
      static_cast<int>(snapshot_count),
      static_cast<float*>(replay_records), static_cast<const int4*>(nullptr));
  const int err = static_cast<int>(hipGetLastError());
  if (err != 0) return err;
  return launch_core_norm_gate_waves(
      core, output_gate, norm_weight, tokens, num_v_heads, head_v_dim, stream,
      core_f16);
}

extern "C" int hipengine_qwen4_exp_gdn_prefill_rowsplit_f32(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* core,
    int64_t tokens, int64_t num_k_heads, int64_t num_v_heads,
    int64_t head_k_dim, int64_t head_v_dim, hipStream_t stream) {
  return gdn_prefill_rowsplit_launch(
      conv, output_gate, alpha, beta_logits, dt_bias, a, norm_weight,
      recurrent_state, core, tokens, num_k_heads, num_v_heads, head_k_dim,
      head_v_dim, stream, nullptr);
}

// As above, also writing ``core_f16[tokens, heads * 128] = half(core)``.
extern "C" int hipengine_qwen4_exp_gdn_prefill_rowsplit_f32_f16(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* core,
    void* core_f16, int64_t tokens, int64_t num_k_heads, int64_t num_v_heads,
    int64_t head_k_dim, int64_t head_v_dim, hipStream_t stream) {
  if (!core_f16 || core_f16 == core) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return gdn_prefill_rowsplit_launch(
      conv, output_gate, alpha, beta_logits, dt_bias, a, norm_weight,
      recurrent_state, core, tokens, num_k_heads, num_v_heads, head_k_dim,
      head_v_dim, stream, core_f16);
}


// Snapshots are [layer, verified row, vector]; live state omits the row axis.
__global__ void qwen4_exp_gdn_restore_row_kernel(
    uint4* matrix, uint4* conv, const uint4* matrix_rows, const uint4* conv_rows,
    int64_t m, int64_t c, int64_t rows, int64_t row) {
  const int64_t layer = blockIdx.y;
  const int64_t source = layer * rows + row;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < m) {
    matrix[layer * m + i] = matrix_rows[source * m + i];
  } else if (i < m + c) {
    conv[layer * c + (i - m)] = conv_rows[source * c + (i - m)];
  }
}

extern "C" int hipengine_qwen4_exp_gdn_restore_row(
    uint4* matrix, uint4* conv, const uint4* matrix_rows, const uint4* conv_rows,
    int64_t matrix_bytes, int64_t conv_bytes, int64_t rows, int64_t row,
    int64_t layers, hipStream_t stream) {
  if (!matrix || !conv || !matrix_rows || !conv_rows || row < 0 || row >= rows ||
      layers < 1 || layers > 65535 || matrix_bytes <= 0 || conv_bytes <= 0 ||
      matrix_bytes % 16 || conv_bytes % 16) return hipErrorInvalidValue;
  const int64_t m = matrix_bytes / 16, c = conv_bytes / 16;
  const dim3 grid((m + c + 255) / 256, layers);
  qwen4_exp_gdn_restore_row_kernel<<<grid, 256, 0, stream>>>(
      matrix, conv, matrix_rows, conv_rows, m, c, rows, row);
  return hipGetLastError();
}

// Conv-only row restore for ReplaySSM commits: the recurrent matrix is rebuilt
// by the replay kernel, so only the small convolution history is copied.
__global__ void qwen4_exp_gdn_restore_conv_row_kernel(
    uint4* conv, const uint4* conv_rows, int64_t c, int64_t rows, int64_t row) {
  const int64_t layer = blockIdx.y;
  const int64_t source = layer * rows + row;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < c) conv[layer * c + i] = conv_rows[source * c + i];
}

extern "C" int hipengine_qwen4_exp_gdn_restore_conv_row(
    uint4* conv, const uint4* conv_rows, int64_t conv_bytes, int64_t rows,
    int64_t row, int64_t layers, hipStream_t stream) {
  if (!conv || !conv_rows || row < 0 || row >= rows || layers < 1 ||
      layers > 65535 || conv_bytes <= 0 || conv_bytes % 16) {
    return hipErrorInvalidValue;
  }
  const int64_t c = conv_bytes / 16;
  const dim3 grid((c + 255) / 256, layers);
  qwen4_exp_gdn_restore_conv_row_kernel<<<grid, 256, 0, stream>>>(
      conv, conv_rows, c, rows, row);
  return hipGetLastError();
}

// As hipengine_qwen4_exp_gdn_prefill_rowsplit_f32_f16 (``core_f16`` may be
// null), also writing the first snapshot_count states to
// ``state_rows[snapshot_count][v_heads][128][128]``; the final state still goes to
// ``recurrent_state``. For speculative verification of a few rows.
extern "C" int hipengine_qwen4_exp_gdn_prefill_rowsplit_state_rows_f32(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* core,
    void* core_f16, void* state_rows, int64_t tokens, int64_t num_k_heads,
    int64_t num_v_heads, int64_t head_k_dim, int64_t head_v_dim,
    int64_t snapshot_count, hipStream_t stream) {
  if (!state_rows || snapshot_count < 0 || snapshot_count > tokens ||
      (core_f16 != nullptr && core_f16 == core)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return gdn_prefill_rowsplit_launch(
      conv, output_gate, alpha, beta_logits, dt_bias, a, norm_weight,
      recurrent_state, core, tokens, num_k_heads, num_v_heads, head_k_dim,
      head_v_dim, stream, core_f16, state_rows, snapshot_count);
}

// ReplaySSM verify producer: same outputs as the row-split prefill, but the
// committed recurrent state is left read-only and each token's compact FP32
// update record is written instead of full state rows. Records are
// [token][k_heads*128 keys | v_heads*128 values | v_heads*3 (inv_k, decay,
// beta)] floats.
extern "C" int hipengine_qwen4_exp_gdn_prefill_rowsplit_replay_f32(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* core,
    void* core_f16, void* replay_records, int64_t tokens,
    int64_t num_k_heads, int64_t num_v_heads, int64_t head_k_dim,
    int64_t head_v_dim, hipStream_t stream) {
  if (!replay_records || (core_f16 != nullptr && core_f16 == core)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return gdn_prefill_rowsplit_launch(
      conv, output_gate, alpha, beta_logits, dt_bias, a, norm_weight,
      recurrent_state, core, tokens, num_k_heads, num_v_heads, head_k_dim,
      head_v_dim, stream, core_f16, nullptr, 0, replay_records);
}

// ReplaySSM commit across all layers in one launch: replay the accepted
// tokens' records into each layer's committed recurrent state.
extern "C" int hipengine_qwen4_exp_gdn_replay_rowsplit_f32(
    void* recurrent_state, const void* replay_records, int64_t layers,
    int64_t tokens, int64_t accepted, int64_t num_k_heads,
    int64_t num_v_heads, hipStream_t stream) {
  if (!recurrent_state || !replay_records || layers <= 0 || layers > 65535 ||
      tokens <= 0 || tokens > INT32_MAX / 64 || accepted < 0 ||
      accepted > tokens || num_k_heads <= 0 || num_k_heads > 64 ||
      num_v_heads <= 0 || num_v_heads > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
#ifndef HIPENGINE_QWEN4_GDN_RS_LANES
#define HIPENGINE_QWEN4_GDN_RS_LANES 4
#endif
#ifndef HIPENGINE_QWEN4_GDN_RS_WAVES
#define HIPENGINE_QWEN4_GDN_RS_WAVES 4
#endif
  constexpr int rs_lanes = HIPENGINE_QWEN4_GDN_RS_LANES;
  constexpr int rs_waves = HIPENGINE_QWEN4_GDN_RS_WAVES;
  constexpr int rs_rows_per_block = (32 / rs_lanes) * rs_waves;
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_replay_rowsplit_f32_kernel<rs_lanes, rs_waves>),
      dim3(static_cast<uint32_t>(num_v_heads), 128 / rs_rows_per_block,
           static_cast<uint32_t>(layers)),
      dim3(rs_waves * 32), 0, stream,
      static_cast<float*>(recurrent_state),
      static_cast<const float*>(replay_records),
      static_cast<int>(tokens), static_cast<int>(accepted),
      static_cast<int>(num_k_heads), static_cast<int>(num_v_heads));
  return static_cast<int>(hipGetLastError());
}

// The check of several requests in one pass. Row r is successive token r - first of
// its request. The rows are noted as updates of the state (GdnUpdates), so that keeping
// some of them takes no launch. The convolution's inputs are recorded for the commit.

extern "C" int hipengine_qwen4_exp_gdn_rowsplit_chains_f32(
    const void* conv, const void* output_gate, const void* alpha,
    const void* beta_logits, const void* dt_bias, const void* a,
    const void* norm_weight, void* recurrent_state, void* core,
    void* ring, const int4* chains, int64_t n_chains, int64_t rows,
    int64_t num_k_heads, int64_t num_v_heads, int64_t places, hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !core ||
      gdn_updates_invalid(ring, chains, places, num_k_heads, num_v_heads) || n_chains <= 0 || n_chains > rows || rows > 65535 || num_k_heads <= 0 ||
      num_k_heads > 64 || num_v_heads <= 0 || num_v_heads > 256) {
    return hipErrorInvalidValue;
  }
  constexpr int lanes = HIPENGINE_QWEN4_GDN_RS_LANES;
  constexpr int waves = HIPENGINE_QWEN4_GDN_RS_WAVES;
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_prefill_rowsplit_f32_kernel<lanes, waves, true>),
      dim3(num_v_heads, 128 / ((32 / lanes) * waves), n_chains), dim3(waves * 32), 0, stream,
      static_cast<const float*>(conv), static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits), static_cast<const float*>(dt_bias),
      static_cast<const float*>(a),
      static_cast<float*>(recurrent_state),
      static_cast<float*>(core), 0, static_cast<int>(num_k_heads),
      static_cast<int>(num_v_heads), static_cast<float*>(nullptr), static_cast<int>(places),
      static_cast<float*>(ring), chains);
  const int err = static_cast<int>(hipGetLastError());
  if (err != 0) return err;
  return launch_core_norm_gate_waves(core, output_gate, norm_weight, rows, num_v_heads, 128, stream);
}

__global__ void qwen4_exp_gdn_commit_conv_jobs_kernel(
    const Qwen4ExpGdnCommitJob* __restrict__ jobs, int64_t channels, int kernel_size) {
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  const Qwen4ExpGdnCommitJob job = jobs[blockIdx.y];
  float* history = job.conv + channel * kernel_size;
  for (int i = 0; i < kernel_size; ++i) {
    // The history moves by accepted places, so a place is read before it is written.
    const int64_t source = job.accepted - kernel_size + i;
    history[i] = source >= 0 ? job.conv_inputs[source * channels + channel]
                             : history[kernel_size + source];
  }
}

extern "C" int hipengine_qwen4_exp_gdn_commit_conv_jobs_f32(
    const Qwen4ExpGdnCommitJob* jobs, int64_t n_jobs, int64_t channels, int64_t kernel_size,
    hipStream_t stream) {
  if (!jobs || n_jobs <= 0 || n_jobs > 65535 || channels <= 0 || kernel_size <= 0 || kernel_size > 1024) {
    return hipErrorInvalidValue;
  }
  qwen4_exp_gdn_commit_conv_jobs_kernel<<<
      dim3((channels + 255) / 256, n_jobs), 256, 0, stream>>>(
      jobs, channels, static_cast<int>(kernel_size));
  return hipGetLastError();
}

// 32-warp/block GDN prefill (PF-5 M6 port, lever 1; halo-box PR11
// gated_delta_net.cu geometry): same column-warp layout and per-warp
// arithmetic as the <4, 4> columnwarps owner, but 32 columns (warps) per
// block (1024 threads), so one block covers a whole 128-wide head. State
// rows stay sharded across 32 lanes in registers with warp-shuffle
// reductions, so the accumulation order is unchanged from the columnwarps
// owner (T0); only the block composition changes.
extern "C" int hipengine_qwen4_exp_gdn_prefill_w32_f32(
    const void* conv,
    const void* output_gate,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    const void* norm_weight,
    void* recurrent_state,
    void* core,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !core ||
      tokens <= 0 || num_k_heads <= 0 || num_v_heads <= 0 ||
      num_v_heads % num_k_heads || head_k_dim != 128 || head_v_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t col_blocks = head_v_dim / 32;  // 32 columns (warps) per block
  hipLaunchKernelGGL(
      (qwen4_exp_gdn_prefill_columnwarps_f32_kernel<32, 4>),
      dim3(static_cast<uint32_t>(num_v_heads),
           static_cast<uint32_t>(col_blocks)),
      dim3(1024), 0, stream,
      static_cast<const float*>(conv),
      static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias),
      static_cast<const float*>(a),
      static_cast<float*>(recurrent_state),
      static_cast<float*>(core),
      tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim);
  const int err = static_cast<int>(hipGetLastError());
  if (err != 0) return err;
  return launch_core_norm_gate_waves(
      core, output_gate, norm_weight, tokens, num_v_heads, head_v_dim, stream);
}


// ---------------------------------------------------------------------------
// Chunked triangular / Woodbury-Young GDN prefill (GD-4).
//
// The UD-Q4_K_XL production lane's recurrence - the wave-norm register route,
// qwen4_exp_gdn_prefill_f32_kernel<true, true> - holds 128 floats of state
// per thread and compiles at VGPR_Count 256, the hardware maximum, which
// permits only 2 waves per SIMD of a 64-wave-per-CU maximum (~12.5%
// occupancy).  It is latency-bound by register-file capacity, confirmed by
// hardware counter.
//
// This body keeps the 128x32 state tile in LDS instead and processes eight
// tokens per step through chunk-level products, so each thread holds 16 state
// elements rather than 128.  The arithmetic is the direct lower-triangular
// form, evaluated in FP32 operands:
//
//   P[t]  = prod_{u<=t} decay[u]                      (prefix decay in chunk)
//   R[t,s]= prod_{u=s+1..t} decay[u],  R[t,t] = 1     (transition)
//   delta[t] = beta[t] * ( v[t] - P[t]*(k_t . H0)
//                          - sum_{s<t} R[t,s]*(k_t . k_s)*delta[s] )
//   out[t]   = P[t]*(q_t . H0) + sum_{s<=t} R[t,s]*(q_t . k_s)*delta[s]
//   H1       = P[C-1]*H0 + sum_s R[C-1,s] * outer(k_s, delta[s])
//
// Measured outcome (GD-4): correct but slower than every route that matters -
// 1.15-1.22x behind the non-multi tiled16 route, 1.15-1.26x behind the
// wave-norm route at 1K/2K, and 1.75-2.26x behind the multi-column tiled16
// route (85 VGPR) that already escapes the register bound.  See
// benchmarks/results/2026-10-01-qwen4exp-gd4-wy-kernel-built/.
//
// FP32 operands, not fp16: the state-drift screen measures this form's fp32
// drift at 0.65-0.80x the serial chain's OWN fp32 drift, while fp16 operands
// cost 1.3e-7 NMSE and chunking does not remove that.  See
// benchmarks/results/2026-09-30-qwen4exp-gd4-wy-chunk-drift/.
//
// Grid: (num_v_heads, head_v_dim / VTILE).  Block: 256 threads.
// The state tile is owned exclusively by one block, so the write-back is
// race-free.  A chunk shorter than CHUNK pads with beta=0 and decay=1, which
// makes delta zero and P[C-1] equal to the true final prefix decay.
// ---------------------------------------------------------------------------
#define QWEN4EXP_WY_CHUNK 8
#define QWEN4EXP_WY_VTILE 32
#define QWEN4EXP_WY_THREADS 256
#define QWEN4EXP_WY_HEAD 128

__device__ inline float qwen4_exp_wy_warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset);
  }
  return value;
}

__global__ void __launch_bounds__(QWEN4EXP_WY_THREADS, 2)
qwen4_exp_gdn_prefill_wy_f32_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_logits,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    float* __restrict__ recurrent_state,
    float* __restrict__ core_out,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim) {
  constexpr int CHUNK = QWEN4EXP_WY_CHUNK;
  constexpr int VTILE = QWEN4EXP_WY_VTILE;
  constexpr int HEAD = QWEN4EXP_WY_HEAD;

  __shared__ float s_state[HEAD][VTILE];
  __shared__ float s_q[CHUNK][HEAD];
  __shared__ float s_k[CHUNK][HEAD];
  __shared__ float s_qscale[CHUNK];
  __shared__ float s_kscale[CHUNK];
  __shared__ float s_beta[CHUNK];
  __shared__ float s_decay[CHUNK];
  __shared__ float s_p[CHUNK];
  __shared__ float s_r[CHUNK][CHUNK];
  __shared__ float s_keykey[CHUNK][CHUNK];
  __shared__ float s_querykey[CHUNK][CHUNK];
  __shared__ float s_keystate[CHUNK][VTILE];
  __shared__ float s_querystate[CHUNK][VTILE];
  __shared__ float s_delta[CHUNK][VTILE];

  const int64_t v_head = blockIdx.x;
  const int64_t tile = blockIdx.y;
  if (v_head >= num_v_heads || tile * VTILE >= head_v_dim) {
    return;
  }
  const int64_t k_head = v_head % num_k_heads;
  const int64_t key_width = num_k_heads * head_k_dim;
  const int64_t qkv_width = 2 * key_width + num_v_heads * head_v_dim;
  const int64_t q_offset = k_head * head_k_dim;
  const int64_t k_offset = key_width + q_offset;
  const int64_t v_base = v_head * head_v_dim + tile * VTILE;
  const int64_t v_offset = 2 * key_width + v_base;
  const int64_t core_width = num_v_heads * head_v_dim;
  const int64_t state_base = v_head * head_k_dim * head_v_dim;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int index = tid; index < HEAD * VTILE; index += QWEN4EXP_WY_THREADS) {
    const int row = index / VTILE;
    const int col = index - row * VTILE;
    s_state[row][col] = recurrent_state[state_base + row * head_v_dim
                                        + tile * VTILE + col];
  }
  __syncthreads();

  for (int64_t chunk_start = 0; chunk_start < tokens; chunk_start += CHUNK) {
    const int active = static_cast<int>(
        (tokens - chunk_start) < CHUNK ? (tokens - chunk_start) : CHUNK);

    // --- one warp per chunk token: stage raw Q/K, reduce the norms ---
    if (warp < CHUNK) {
      if (warp < active) {
        const float* conv_row = conv + (chunk_start + warp) * qkv_width;
        float q_sumsq = 0.0f;
        float k_sumsq = 0.0f;
        for (int feature = lane; feature < HEAD; feature += 32) {
          const float q_value = conv_row[q_offset + feature];
          const float k_value = conv_row[k_offset + feature];
          s_q[warp][feature] = q_value;
          s_k[warp][feature] = k_value;
          q_sumsq += q_value * q_value;
          k_sumsq += k_value * k_value;
        }
        q_sumsq = qwen4_exp_wy_warp_sum(q_sumsq);
        k_sumsq = qwen4_exp_wy_warp_sum(k_sumsq);
        if (lane == 0) {
          // Same scales the production kernel applies.
          s_qscale[warp] = rsqrtf(q_sumsq + 1.0e-6f)
              * rsqrtf(static_cast<float>(head_k_dim));
          s_kscale[warp] = rsqrtf(k_sumsq + 1.0e-6f);
          const int64_t scalar = (chunk_start + warp) * num_v_heads + v_head;
          s_beta[warp] = sigmoid_f32(beta_logits[scalar]);
          s_decay[warp] = __expf(
              a[v_head] * softplus_f32(alpha[scalar] + dt_bias[v_head]));
        }
      } else {
        for (int feature = lane; feature < HEAD; feature += 32) {
          s_q[warp][feature] = 0.0f;
          s_k[warp][feature] = 0.0f;
        }
        if (lane == 0) {
          s_qscale[warp] = 0.0f;
          s_kscale[warp] = 0.0f;
          s_beta[warp] = 0.0f;   // delta stays zero for padded tokens
          s_decay[warp] = 1.0f;  // so P[CHUNK-1] is the true final prefix
        }
      }
    }
    __syncthreads();

    for (int index = tid; index < CHUNK * HEAD; index += QWEN4EXP_WY_THREADS) {
      const int token = index / HEAD;
      const int feature = index - token * HEAD;
      s_q[token][feature] *= s_qscale[token];
      s_k[token][feature] *= s_kscale[token];
    }
    if (tid == 0) {
      float product = 1.0f;
      for (int token = 0; token < CHUNK; ++token) {
        product *= s_decay[token];
        s_p[token] = product;
      }
    }
    if (tid < CHUNK * CHUNK) {
      const int target = tid / CHUNK;
      const int source = tid - target * CHUNK;
      if (source == target) {
        s_r[target][source] = 1.0f;
      } else if (source < target) {
        float product = 1.0f;
        for (int step = source + 1; step <= target; ++step) {
          product *= s_decay[step];
        }
        s_r[target][source] = product;
      } else {
        s_r[target][source] = 0.0f;
      }
    }
    __syncthreads();

    // --- intra-chunk coefficients and the token/state projections ---
    if (tid < CHUNK * CHUNK) {
      const int target = tid / CHUNK;
      const int source = tid - target * CHUNK;
      float key_key = 0.0f;
      float query_key = 0.0f;
      for (int feature = 0; feature < HEAD; ++feature) {
        key_key += s_k[target][feature] * s_k[source][feature];
        query_key += s_q[target][feature] * s_k[source][feature];
      }
      s_keykey[target][source] = key_key;
      s_querykey[target][source] = query_key;
    }
    {
      const int token = tid / VTILE;
      const int col = tid - token * VTILE;
      float key_state = 0.0f;
      float query_state = 0.0f;
      for (int row = 0; row < HEAD; ++row) {
        const float state = s_state[row][col];
        key_state += s_k[token][row] * state;
        query_state += s_q[token][row] * state;
      }
      s_keystate[token][col] = key_state;
      s_querystate[token][col] = query_state;
    }
    __syncthreads();

    // --- forward substitution for delta (32 value lanes, sequential in t) ---
    if (tid < VTILE) {
      for (int target = 0; target < CHUNK; ++target) {
        float correction = 0.0f;
        for (int source = 0; source < target; ++source) {
          correction += s_r[target][source] * s_keykey[target][source]
              * s_delta[source][tid];
        }
        const float value = (target < active)
            ? conv[(chunk_start + target) * qkv_width + v_offset + tid]
            : 0.0f;
        s_delta[target][tid] = s_beta[target]
            * (value - s_p[target] * s_keystate[target][tid] - correction);
      }
    }
    __syncthreads();

    // --- outputs, then the chunk-final state ---
    {
      const int token = tid / VTILE;
      const int col = tid - token * VTILE;
      float accumulator = s_p[token] * s_querystate[token][col];
      for (int source = 0; source <= token; ++source) {
        accumulator += s_r[token][source] * s_querykey[token][source]
            * s_delta[source][col];
      }
      if (token < active) {
        core_out[(chunk_start + token) * core_width + v_base + col] = accumulator;
      }
    }
    __syncthreads();
    for (int index = tid; index < HEAD * VTILE; index += QWEN4EXP_WY_THREADS) {
      const int row = index / VTILE;
      const int col = index - row * VTILE;
      float accumulator = s_p[CHUNK - 1] * s_state[row][col];
      for (int source = 0; source < CHUNK; ++source) {
        accumulator += s_r[CHUNK - 1][source] * s_k[source][row]
            * s_delta[source][col];
      }
      s_state[row][col] = accumulator;
    }
    __syncthreads();
  }

  for (int index = tid; index < HEAD * VTILE; index += QWEN4EXP_WY_THREADS) {
    const int row = index / VTILE;
    const int col = index - row * VTILE;
    recurrent_state[state_base + row * head_v_dim + tile * VTILE + col] =
        s_state[row][col];
  }
}

extern "C" int hipengine_qwen4_exp_gdn_prefill_wy_f32(
    const void* conv,
    const void* output_gate,
    const void* alpha,
    const void* beta_logits,
    const void* dt_bias,
    const void* a,
    const void* norm_weight,
    void* recurrent_state,
    void* core,
    int64_t tokens,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    hipStream_t stream) {
  if (!conv || !output_gate || !alpha || !beta_logits || !dt_bias || !a ||
      !norm_weight || !recurrent_state || !core ||
      num_k_heads != 16 || (num_v_heads != 32 && num_v_heads != 48) ||
      head_k_dim != 128 || head_v_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(static_cast<uint32_t>(num_v_heads),
                  static_cast<uint32_t>(head_v_dim / QWEN4EXP_WY_VTILE));
  hipLaunchKernelGGL(
      qwen4_exp_gdn_prefill_wy_f32_kernel,
      grid,
      dim3(QWEN4EXP_WY_THREADS), 0, stream,
      static_cast<const float*>(conv),
      static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits),
      static_cast<const float*>(dt_bias),
      static_cast<const float*>(a),
      static_cast<float*>(recurrent_state),
      static_cast<float*>(core),
      tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim);
  // Same two-stage shape as the other prefill owners: the recurrence writes
  // raw core, then the norm/gate pass overwrites it in place.  Without this
  // the route is not a drop-in for the tiled16 interface.
  const int err = static_cast<int>(hipGetLastError());
  if (err != 0) return err;
  return launch_core_norm_gate_waves(
      core, output_gate, norm_weight, tokens, num_v_heads, head_v_dim, stream);
}
