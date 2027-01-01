// hipEngine-native Qwen3.8-Flash-Next QSA strict control primitives.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <float.h>
#include <type_traits>

namespace {

// QSA rotary inverse frequencies for theta=1e7 and 64-dim rotary (the
// Qwen4Exp checkpoint convention): 1e7^(-2*pair/64). Other thetas/dims keep
// the libm fallback.
__constant__ float kQsaInvFreq1e7[32] = {
    1.0f, 0.604296386f, 0.365174115f, 0.220673412f,
    0.133352146f, 0.0805842206f, 0.0486967526f, 0.0294272713f,
    0.0177827943f, 0.0107460786f, 0.00649381615f, 0.0039241896f,
    0.00237137382f, 0.00143301254f, 0.000865964335f, 0.000523299095f,
    0.000316227757f, 0.0001910953f, 0.0001154782f, 6.97830619e-05f,
    4.21696495e-05f, 2.54829683e-05f, 1.5399266e-05f, 9.3057206e-06f,
    5.62341347e-06f, 3.39820826e-06f, 2.05352512e-06f, 1.24093776e-06f,
    7.49894184e-07f, 4.5315835e-07f, 2.73841977e-07f, 1.65481708e-07f,
};

__device__ inline float qsa_inv_freq(float theta, int64_t pair, int64_t rotary_dim) {
  if (theta == 10000000.0f && rotary_dim == 64 && pair < 32) {
    return kQsaInvFreq1e7[pair];
  }
  const float exponent =
      -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim);
  return powf(theta, exponent);
}

__device__ inline int64_t qwen4_exp_mrope_position(
    const int64_t* positions,
    int64_t rows,
    int64_t row,
    int64_t pair,
    bool mrope) {
  if (!mrope) return positions[row];
  int axis = 0;
  if ((pair % 3) == 1 && pair < 33) axis = 1;
  if ((pair % 3) == 2 && pair < 30) axis = 2;
  return positions[static_cast<int64_t>(axis) * rows + row];
}

__global__ void publish_selection(int64_t* out, const int64_t* positions,
                                  int32_t* count, const int32_t* selected, int capacity) {
  for (int j = threadIdx.x; j < capacity; j += 256) out[j] = positions[j];
  if (!threadIdx.x) *count = *selected;
}

__global__ void qsa_scatter_index_key_device_position_f32_kernel(
    const float* __restrict__ source,
    float* __restrict__ destination,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ position,
    int64_t block_size,
    int64_t block_table_len,
    int64_t index_dim) {
  const int64_t column =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= index_dim) return;
  const int64_t logical = position[0];
  if (logical < 0 || logical / block_size >= block_table_len) return;
  const int64_t logical_block = logical / block_size;
  const int64_t block_offset = logical - logical_block * block_size;
  const int64_t physical =
      static_cast<int64_t>(block_table[logical_block]) * block_size
      + block_offset;
  destination[physical * index_dim + column] = source[column];
}

__global__ void qsa_scatter_index_keys_f32_kernel(
    const float* __restrict__ source,
    float* __restrict__ destination,
    const int32_t* __restrict__ block_table,
    int64_t start_position,
    int64_t rows,
    int64_t block_size,
    int64_t index_dim) {
  const int64_t element =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= rows * index_dim) return;
  const int64_t row = element / index_dim;
  const int64_t column = element - row * index_dim;
  const int64_t logical = start_position + row;
  const int64_t logical_block = logical / block_size;
  const int64_t block_offset = logical - logical_block * block_size;
  const int64_t physical =
      static_cast<int64_t>(block_table[logical_block]) * block_size
      + block_offset;
  destination[physical * index_dim + column] = source[element];
}

template <bool MROPE>
__global__ void qsa_split_norm_rope_f32_kernel(
    const float* __restrict__ q_projected,
    const float* __restrict__ key,
    const float* __restrict__ q_weight,
    const float* __restrict__ k_weight,
    const int64_t* __restrict__ position,
    float* __restrict__ query_out,
    float* __restrict__ key_out,
    float* __restrict__ gate_out,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps) {
  extern __shared__ float shared[];
  float* values = shared;
  float* partial = values + head_dim;
  const int64_t head = blockIdx.x;
  const bool is_query = head < num_q_heads;
  const int64_t local_head = is_query ? head : head - num_q_heads;
  const int64_t source_stride = is_query ? 2 * head_dim : head_dim;
  const float* source = is_query
      ? q_projected + local_head * source_stride
      : key + local_head * source_stride;
  const float* weight = is_query ? q_weight : k_weight;
  float sumsq = 0.0f;
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    const float value = source[dimension];
    values[dimension] = value;
    sumsq += value * value;
    if (is_query) {
      gate_out[local_head * head_dim + dimension] = source[head_dim + dimension];
    }
  }
  partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  float* output = is_query
      ? query_out + local_head * head_dim
      : key_out + local_head * head_dim;
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    float result = values[dimension] * inv_rms * weight[dimension];
    if (dimension < rotary_dim) {
      const int64_t half = rotary_dim / 2;
      const int64_t pair = dimension % half;
      const float x = values[pair] * inv_rms * weight[pair];
      const float y = values[pair + half] * inv_rms * weight[pair + half];
      const float angle = static_cast<float>(
          qwen4_exp_mrope_position(position, 1, 0, pair, MROPE))
          * qsa_inv_freq(theta, pair, rotary_dim);
      float s, c;
      sincosf(angle, &s, &c);
      result = dimension < half ? x * c - y * s : x * s + y * c;
    }
    output[dimension] = result;
  }
}

template <bool MROPE>
__global__ void qsa_norm_rope_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const int64_t* __restrict__ position,
    float* __restrict__ output,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps) {
  extern __shared__ float shared[];
  float* values = shared;
  float* partial = values + head_dim;
  const int64_t head = blockIdx.x;
  const int64_t offset = head * head_dim;
  float sumsq = 0.0f;
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    const float value = input[offset + dimension];
    values[dimension] = value;
    sumsq += value * value;
  }
  partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    float result = values[dimension] * inv_rms * weight[dimension];
    if (dimension < rotary_dim) {
      const int64_t half = rotary_dim / 2;
      const int64_t pair = dimension % half;
      const float x = values[pair] * inv_rms * weight[pair];
      const float y = values[pair + half] * inv_rms * weight[pair + half];
      const float angle = static_cast<float>(
          qwen4_exp_mrope_position(position, 1, 0, pair, MROPE))
          * qsa_inv_freq(theta, pair, rotary_dim);
      float sine, cosine;
      sincosf(angle, &sine, &cosine);
      result = dimension < half ? x * cosine - y * sine : x * sine + y * cosine;
    }
    output[offset + dimension] = result;
  }
}

template <bool MROPE>
__global__ void qsa_split_norm_rope_rows_f32_kernel(
    const float* __restrict__ q_projected,
    const float* __restrict__ key,
    const float* __restrict__ q_weight,
    const float* __restrict__ k_weight,
    const int64_t* __restrict__ positions,
    float* __restrict__ query_out,
    float* __restrict__ key_out,
    float* __restrict__ gate_out,
    int64_t rows,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps) {
  extern __shared__ float shared[];
  float* values = shared;
  float* partial = values + head_dim;
  const int64_t row = blockIdx.y;
  const int64_t head = blockIdx.x;
  if (row >= rows) return;
  const bool is_query = head < num_q_heads;
  const int64_t local_head = is_query ? head : head - num_q_heads;
  const int64_t source_stride = is_query ? 2 * head_dim : head_dim;
  const float* source = is_query
      ? q_projected + (row * num_q_heads + local_head) * source_stride
      : key + (row * num_kv_heads + local_head) * source_stride;
  const float* weight = is_query ? q_weight : k_weight;
  float sumsq = 0.0f;
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    const float value = source[dimension];
    values[dimension] = value;
    sumsq += value * value;
    if (is_query && gate_out != nullptr) {
      gate_out[(row * num_q_heads + local_head) * head_dim + dimension]
          = source[head_dim + dimension];
    }
  }
  partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  float* output = is_query
      ? query_out + (row * num_q_heads + local_head) * head_dim
      : key_out + (row * num_kv_heads + local_head) * head_dim;
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    float result = values[dimension] * inv_rms * weight[dimension];
    if (dimension < rotary_dim) {
      const int64_t half = rotary_dim / 2;
      const int64_t pair = dimension % half;
      const float x = values[pair] * inv_rms * weight[pair];
      const float y = values[pair + half] * inv_rms * weight[pair + half];
      const float angle = static_cast<float>(
          qwen4_exp_mrope_position(positions, rows, row, pair, MROPE))
          * qsa_inv_freq(theta, pair, rotary_dim);
      float s, c;
      sincosf(angle, &s, &c);
      result = dimension < half ? x * c - y * s : x * s + y * c;
    }
    output[dimension] = result;
  }
}

template <bool MROPE>
__global__ void qsa_norm_rope_rows_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const int64_t* __restrict__ positions,
    float* __restrict__ output,
    int64_t rows,
    int64_t heads,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps) {
  extern __shared__ float shared[];
  float* values = shared;
  float* partial = values + head_dim;
  const int64_t row = blockIdx.y;
  const int64_t head = blockIdx.x;
  if (row >= rows || head >= heads) return;
  const int64_t offset = (row * heads + head) * head_dim;
  float sumsq = 0.0f;
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    const float value = input[offset + dimension];
    values[dimension] = value;
    sumsq += value * value;
  }
  partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  for (int64_t dimension = threadIdx.x; dimension < head_dim; dimension += blockDim.x) {
    float result = values[dimension] * inv_rms * weight[dimension];
    if (dimension < rotary_dim) {
      const int64_t half = rotary_dim / 2;
      const int64_t pair = dimension % half;
      const float x = values[pair] * inv_rms * weight[pair];
      const float y = values[pair + half] * inv_rms * weight[pair + half];
      const float angle = static_cast<float>(
          qwen4_exp_mrope_position(positions, rows, row, pair, MROPE))
          * qsa_inv_freq(theta, pair, rotary_dim);
      float sine, cosine;
      sincosf(angle, &sine, &cosine);
      result = dimension < half ? x * cosine - y * sine : x * sine + y * cosine;
    }
    output[offset + dimension] = result;
  }
}

__global__ void qsa_gate_context_f32_kernel(
    const float* __restrict__ context,
    const float* __restrict__ gate,
    float* __restrict__ output,
    int64_t elements) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    output[index] = context[index] / (1.0f + __expf(-gate[index]));
  }
}

// qsa_gate_context_f32_kernel reading the gate half of each query head
// straight from the q projection ([row][head][2 * head_dim], gate second)
// instead of a copied gate buffer, and optionally writing the F16 image the
// output projection consumes. Same expression per element, so the FP32
// output is bit-identical and the image equals its F16 rounding.
__global__ void qsa_gate_context_strided_f32_kernel(
    const float* __restrict__ context,
    const float* __restrict__ q_projected,
    float* __restrict__ output,
    _Float16* __restrict__ output_f16,
    int64_t elements,
    int64_t head_dim,
    int64_t f16_width,
    int64_t f16_pad) {
  typedef _Float16 half4 __attribute__((ext_vector_type(4)));
  // Four neighbours per thread. Every length here is a multiple of four, and the counts of rows fit 32 bits.
  const int64_t index = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (index < elements) {
    const int64_t head_row = static_cast<uint32_t>(index >> 2) / static_cast<uint32_t>(head_dim >> 2);
    const int64_t dimension = index - head_row * head_dim;
    const float4 gate = *reinterpret_cast<const float4*>(q_projected + head_row * 2 * head_dim + head_dim + dimension);
    const float4 in = *reinterpret_cast<const float4*>(context + index);
    const float4 value{in.x / (1.0f + __expf(-gate.x)), in.y / (1.0f + __expf(-gate.y)),
                       in.z / (1.0f + __expf(-gate.z)), in.w / (1.0f + __expf(-gate.w))};
    if (output != nullptr) *reinterpret_cast<float4*>(output + index) = value;
    if (output_f16 != nullptr) {
      const int64_t row = f16_pad != 0 ? static_cast<uint32_t>(index >> 2) / static_cast<uint32_t>(f16_width >> 2) : 0;
      *reinterpret_cast<half4*>(output_f16 + index + row * f16_pad) =
          half4{static_cast<_Float16>(value.x), static_cast<_Float16>(value.y), static_cast<_Float16>(value.z),
                static_cast<_Float16>(value.w)};
    }
  }
}

__device__ inline float bf16_bits_to_float(uint16_t value) {
  union { uint32_t u32; float f32; } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

// Exact sigmoid gate epilogue shared by the QSA decode kernels. ``gate`` is
// null on the unfused path, where the caller runs qsa_gate_context_f32 next.
// When present, the expression and rounding point are identical to that
// kernel: context / (1.0f + __expf(-gate[index])).
__device__ __forceinline__ float qsa_gate_context_epilogue(
    float context, const float* __restrict__ gate, int64_t index) {
  if (gate == nullptr) return context;
  return context / (1.0f + __expf(-gate[index]));
}

__global__ void qsa_sparse_attention_paged_bf16_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ block_table,
    float* __restrict__ output,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    const float* __restrict__ gate) {
  extern __shared__ float shared[];
  float* partial = shared;
  float* stats = partial + blockDim.x;
  const int64_t q_head = blockIdx.x;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int64_t dimension = threadIdx.x;
  float accumulator = 0.0f;
  if (dimension == 0) {
    stats[0] = -INFINITY;
    stats[1] = 0.0f;
  }
  __syncthreads();
  for (int64_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const int64_t position = selected_positions[selected_index];
    const int64_t logical_block = position / block_size;
    if (position < 0 || logical_block >= block_table_len) {
      continue;
    }
    const int64_t physical_block = block_table[logical_block];
    const int64_t token = physical_block * block_size + position % block_size;
    const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
    float product = 0.0f;
    if (dimension < head_dim) {
      product = query[q_head * head_dim + dimension]
          * bf16_bits_to_float(key_cache[kv_offset + dimension]);
    }
    partial[dimension] = product;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (dimension < stride) partial[dimension] += partial[dimension + stride];
      __syncthreads();
    }
    if (dimension == 0) {
      const float score = partial[0] * scale;
      const float old_max = stats[0];
      const float new_max = fmaxf(old_max, score);
      const float alpha = isinf(old_max) ? 0.0f : expf(old_max - new_max);
      const float beta = expf(score - new_max);
      stats[0] = new_max;
      stats[1] = alpha * stats[1] + beta;
      stats[2] = alpha;
      stats[3] = beta;
    }
    __syncthreads();
    if (dimension < head_dim) {
      const float value = bf16_bits_to_float(value_cache[kv_offset + dimension]);
      accumulator = accumulator * stats[2] + value * stats[3];
    }
    __syncthreads();
  }
  if (dimension < head_dim) {
    const int64_t index = q_head * head_dim + dimension;
    output[index] = qsa_gate_context_epilogue(
        accumulator / stats[1], gate, index);
  }
}

__global__ void qsa_sparse_attention_paged_bf16_ordered_scores_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale) {
  extern __shared__ float partial[];
  const int64_t q_head = blockIdx.x;
  const int64_t selected_index = blockIdx.y;
  const int64_t dimension = threadIdx.x;
  const int64_t position = selected_positions[selected_index];
  const int64_t logical_block = position / block_size;
  if (position < 0 || logical_block >= block_table_len) {
    if (dimension == 0) scores[q_head * selected_count + selected_index] = NAN;
    return;
  }
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int64_t physical_block = block_table[logical_block];
  const int64_t token = physical_block * block_size + position % block_size;
  const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
  float product = 0.0f;
  if (dimension < head_dim) {
    product = query[q_head * head_dim + dimension]
        * bf16_bits_to_float(key_cache[kv_offset + dimension]);
  }
  partial[dimension] = product;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (dimension < stride) partial[dimension] += partial[dimension + stride];
    __syncthreads();
  }
  if (dimension == 0) {
    scores[q_head * selected_count + selected_index] = partial[0] * scale;
  }
}

__global__ void qsa_sparse_attention_paged_bf16_ordered_coefficients_f32_kernel(
    float* __restrict__ scores,
    float* __restrict__ coefficients,
    int64_t selected_count) {
  const int64_t q_head = blockIdx.x;
  const int64_t base = q_head * selected_count;
  const int64_t coefficient_plane = gridDim.x * selected_count;
  float maximum = -INFINITY;
  float denominator = 0.0f;
  for (int64_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const float score = scores[base + selected_index];
    if (isnan(score)) {
      coefficients[base + selected_index] = 1.0f;
      coefficients[coefficient_plane + base + selected_index] = 0.0f;
      continue;
    }
    const float next_maximum = fmaxf(maximum, score);
    const float old_scale = isinf(maximum) ? 0.0f : expf(maximum - next_maximum);
    const float score_scale = expf(score - next_maximum);
    maximum = next_maximum;
    denominator = old_scale * denominator + score_scale;
    coefficients[base + selected_index] = old_scale;
    coefficients[coefficient_plane + base + selected_index] = score_scale;
  }
  scores[base] = denominator;
}

__global__ void qsa_sparse_attention_paged_bf16_ordered_values_f32_kernel(
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ block_table,
    const float* __restrict__ scores,
    const float* __restrict__ coefficients,
    float* __restrict__ output,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    const float* __restrict__ gate) {
  const int64_t q_head = blockIdx.x;
  const int64_t dimension = threadIdx.x;
  if (dimension >= head_dim) return;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int64_t base = q_head * selected_count;
  const int64_t coefficient_plane = query_heads * selected_count;
  float accumulator = 0.0f;
  for (int64_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const int64_t position = selected_positions[selected_index];
    const int64_t logical_block = position / block_size;
    if (position < 0 || logical_block >= block_table_len) continue;
    const int64_t physical_block = block_table[logical_block];
    const int64_t token = physical_block * block_size + position % block_size;
    const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
    accumulator = accumulator * coefficients[base + selected_index]
        + bf16_bits_to_float(value_cache[kv_offset + dimension])
        * coefficients[coefficient_plane + base + selected_index];
  }
  const int64_t index = q_head * head_dim + dimension;
  output[index] = qsa_gate_context_epilogue(
      accumulator / scores[base], gate, index);
}

template <bool DEVICE_COUNT = false, bool DENSE = false, bool BATCHED = false>
__global__ void qsa_sparse_attention_paged_bf16_ordered_scores_v2_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    const std::conditional_t<DENSE, int64_t, int32_t>* __restrict__ counts) {
  if constexpr (BATCHED) {
    const int row = blockIdx.z;
    counts += row;
    query += row * query_heads * head_dim;
    selected_positions += row * selected_stride;
    block_table += row * block_table_len;
    scores += row * query_heads * selected_stride;
  }
  const int64_t selected_count = DEVICE_COUNT ? counts[0] : selected_stride;
  if (selected_count <= 0 || selected_count > selected_stride) return;
  extern __shared__ int sh_token[];
  const int64_t q_head = blockIdx.x;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  for (int64_t i = threadIdx.x; i < selected_count; i += blockDim.x) {
    const int64_t position = DENSE ? i : selected_positions[i];
    const int64_t logical_block = position / block_size;
    sh_token[i] = (position < 0 || logical_block >= block_table_len)
        ? -1
        : static_cast<int>(block_table[logical_block] * block_size
                           + position % block_size);
  }
  __syncthreads();
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int flat_warp = static_cast<int>(blockIdx.y) * warps + warp;
  const int warp_stride = static_cast<int>(gridDim.y) * warps;
  float q[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) q[c] = query[q_head * head_dim + lane + 32 * c];
  for (int64_t i = flat_warp; i < selected_count; i += warp_stride) {
    const int token = sh_token[i];
    float score;
    if (token < 0) {
      score = NAN;
    } else {
      const int64_t offset = (static_cast<int64_t>(token) * kv_heads + kv_head) * head_dim;
      float p[8];
#pragma unroll
      for (int c = 0; c < 8; ++c)
        p[c] = __fmul_rn(q[c], bf16_bits_to_float(key_cache[offset + lane + 32 * c]));
#pragma unroll
      for (int c = 0; c < 8; ++c) asm volatile("" : "+v"(p[c]));
#pragma unroll
      for (int c = 0; c < 4; ++c) p[c] += p[c + 4];
#pragma unroll
      for (int c = 0; c < 2; ++c) p[c] += p[c + 2];
      p[0] += p[1];
      score = p[0];
#pragma unroll
      for (int stride = 16; stride > 0; stride >>= 1)
        score += __shfl_down(score, stride);
      score = __shfl(score, 0) * scale;
    }
    if (lane == 0) scores[q_head * selected_stride + i] = score;
  }
}

template <bool DEVICE_COUNT = false, bool DENSE = false, bool BATCHED = false>
__global__ void qsa_sparse_attention_paged_bf16_ordered_coefficients_v2_f32_kernel(
    float* __restrict__ scores,
    float* __restrict__ coefficients,
    int64_t selected_stride,
    const std::conditional_t<DENSE, int64_t, int32_t>* __restrict__ counts) {
  if constexpr (BATCHED) {
    const int64_t offset = blockIdx.z * gridDim.x * selected_stride;
    counts += blockIdx.z;
    scores += offset;
    coefficients += 2 * offset;
  }
  const int64_t selected_count = DEVICE_COUNT ? counts[0] : selected_stride;
  if (selected_count <= 0 || selected_count > selected_stride) return;
  extern __shared__ float shared[];
  float* sh_scores = shared;
  float* sh_alpha = shared + selected_count;
  float* sh_beta = shared + 2 * selected_count;
  __shared__ float warp_totals[8];
  const int64_t q_head = blockIdx.x;
  const int64_t base = q_head * selected_stride;
  const int64_t coefficient_plane = static_cast<int64_t>(gridDim.x) * selected_stride;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int64_t i = tid; i < selected_count; i += blockDim.x)
    sh_scores[i] = scores[base + i];
  __syncthreads();
  float carry = -INFINITY;
  constexpr int chunk = 256 * 8;
  for (int64_t start = 0; start < selected_count; start += chunk) {
    const int64_t index = start + static_cast<int64_t>(tid) * 8;
    float local[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const bool live = index + j < selected_count;
      const float s = live ? sh_scores[index + j] : -INFINITY;
      local[j] = (j == 0) ? s : fmaxf(local[j - 1], s);
    }
    float total = local[7];
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const float other = __shfl_up_sync(0xffffffffffffffffull, total, offset);
      if (lane >= offset) total = fmaxf(total, other);
    }
    const float from_prev_lane = __shfl_sync(0xffffffffffffffffull, total,
                                               lane > 0 ? lane - 1 : lane);
    const float warp_exclusive = lane > 0 ? from_prev_lane : -INFINITY;
    if (lane == 31) warp_totals[warp] = total;
    __syncthreads();
    float exclusive = fmaxf(carry, warp_exclusive);
    for (int w = 0; w < warp; ++w) exclusive = fmaxf(exclusive, warp_totals[w]);
    for (int w = 0; w < 8; ++w) carry = fmaxf(carry, warp_totals[w]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t i = index + j;
      if (i >= selected_count) break;
      const float s = sh_scores[i];
      if (isnan(s)) {
        sh_alpha[i] = 1.0f;
        sh_beta[i] = 0.0f;
        continue;
      }
      const float m_prev = (j == 0) ? exclusive : fmaxf(exclusive, local[j - 1]);
      const float m = fmaxf(exclusive, local[j]);
      sh_alpha[i] = isinf(m_prev) ? 0.0f : expf(m_prev - m);
      sh_beta[i] = expf(s - m);
    }
    __syncthreads();
  }
  __syncthreads();
  if (tid == 0) {
    float denominator = 0.0f;
    constexpr int64_t DU = 32;
    int64_t i = 0;
    for (; i + DU <= selected_count; i += DU) {
      float a[DU], b[DU];
#pragma unroll
      for (int u = 0; u < DU; ++u) {
        a[u] = sh_alpha[i + u];
        b[u] = sh_beta[i + u];
      }
#pragma unroll
      for (int u = 0; u < DU; ++u)
        denominator = a[u] * denominator + b[u];
    }
    for (; i < selected_count; ++i)
      denominator = sh_alpha[i] * denominator + sh_beta[i];
    scores[base] = denominator;
  }
  __syncthreads();
  for (int64_t i = tid; i < selected_count; i += blockDim.x) {
    coefficients[base + i] = sh_alpha[i];
    coefficients[coefficient_plane + base + i] = sh_beta[i];
  }
}

template <bool DEVICE_COUNT = false>
__global__ void qsa_sparse_attention_paged_bf16_ordered_values_v2_f32_kernel(
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ block_table,
    const float* __restrict__ scores,
    const float* __restrict__ coefficients,
    float* __restrict__ output,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    const int32_t* __restrict__ counts,
    const float* __restrict__ gate) {
  const int64_t selected_count = DEVICE_COUNT ? counts[0] : selected_stride;
  if (selected_count <= 0 || selected_count > selected_stride) return;
  extern __shared__ char raw[];
  float* sh_alpha = reinterpret_cast<float*>(raw);
  float* sh_beta = sh_alpha + selected_count;
  int* sh_token = reinterpret_cast<int*>(sh_beta + selected_count);
  const int64_t q_head = blockIdx.x;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int64_t base = q_head * selected_stride;
  const int64_t plane = static_cast<int64_t>(query_heads) * selected_stride;
  const int dim = static_cast<int>(threadIdx.x);
  for (int64_t i = threadIdx.x; i < selected_count; i += blockDim.x) {
    sh_alpha[i] = coefficients[base + i];
    sh_beta[i] = coefficients[plane + base + i];
    const int64_t position = selected_positions[i];
    const int64_t logical_block = position / block_size;
    sh_token[i] = (position < 0 || logical_block >= block_table_len)
        ? -1
        : static_cast<int>(block_table[logical_block] * block_size
                           + position % block_size);
  }
  __syncthreads();
  float accumulator = 0.0f;
  constexpr int64_t VU = 32;
  int64_t i = 0;
  for (; i + VU <= selected_count; i += VU) {
    float v[VU];
#pragma unroll
    for (int u = 0; u < VU; ++u) {
      const int token = sh_token[i + u];
      const int safe = token < 0 ? 0 : token;
      const float raw = bf16_bits_to_float(
          value_cache[(static_cast<int64_t>(safe) * kv_heads + kv_head) * head_dim + dim]);
      v[u] = token < 0 ? 0.0f : raw;
    }
#pragma unroll
    for (int u = 0; u < VU; ++u) {
      if constexpr (DEVICE_COUNT) {
        if (sh_token[i + u] >= 0)
          accumulator = fmaf(accumulator, sh_alpha[i + u], v[u] * sh_beta[i + u]);
      } else {
        accumulator = accumulator * sh_alpha[i + u] + v[u] * sh_beta[i + u];
      }
    }
  }
  for (; i < selected_count; ++i) {
    const float alpha = sh_alpha[i];
    const float beta = sh_beta[i];
    const int token = sh_token[i];
    const int safe = token < 0 ? 0 : token;
    const float raw = bf16_bits_to_float(
        value_cache[(static_cast<int64_t>(safe) * kv_heads + kv_head) * head_dim + dim]);
    const float value = token < 0 ? 0.0f : raw;
    if constexpr (DEVICE_COUNT) {
      if (token >= 0) accumulator = fmaf(accumulator, alpha, value * beta);
    } else {
      accumulator = accumulator * alpha + value * beta;
    }
  }
  const float denominator = DEVICE_COUNT ? fmaxf(scores[base], 1.0e-20f) : scores[base];
  const int64_t index = q_head * head_dim + dim;
  output[index] = qsa_gate_context_epilogue(
      accumulator / denominator, gate, index);
}

// One block per half-head. Keep the token addresses in LDS and broadcast
// coefficients from global memory; each column retains the same recurrence.
template <bool DENSE = false, bool BATCHED = false>
__global__ __launch_bounds__(128) void qsa_sparse_attention_paged_bf16_ordered_c1_values_tile128_f32_kernel(
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ block_table,
    const float* __restrict__ scores,
    const float* __restrict__ coefficients,
    float* __restrict__ output,
    const std::conditional_t<DENSE, int64_t, int32_t>* __restrict__ counts,
    int selected_stride,
    int block_table_len,
    const float* __restrict__ gate) {
  if constexpr (BATCHED) {
    const int row = blockIdx.z;
    counts += row;
    selected_positions += row * selected_stride;
    block_table += row * block_table_len;
    scores += row * 16 * selected_stride;
    coefficients += row * 32 * selected_stride;
    output += row * 16 * 256;
    if (gate != nullptr) gate += row * 16 * 256;
  }
  const int64_t live = counts[0];
  if (live <= 0 || live > selected_stride) return;
  const int count = static_cast<int>(live);
  const int head = blockIdx.x;
  const int kv_head = head / 8;
  const int dim = blockIdx.y * 128 + threadIdx.x;
  extern __shared__ int tokens[];
  for (int i = threadIdx.x; i < count; i += 128) {
    const int64_t pos = DENSE ? i : selected_positions[i];
    tokens[i] = pos < 0 || (pos >> 8) >= block_table_len
        ? -1 : block_table[pos >> 8] * 256 + (pos & 255);
  }
  __syncthreads();

  const float* alpha = coefficients + head * selected_stride;
  const float* beta = alpha + 16 * selected_stride;
  float acc = 0.0f;
  int i = 0;
  if constexpr (BATCHED) {
    // Load the next packet before consuming the current one. Broadcast
    // token indices, but keep each lane's ordered FMA chain independent.
    constexpr int width = 16;
    struct Packet {
      float value[width], a[width], b[width];
      int token[width];
    };
    const auto load = [&](Packet& packet, int start) {
#pragma unroll
      for (int j = 0; j < width; ++j) {
        const int token = __builtin_amdgcn_readfirstlane(tokens[start + j]);
        packet.token[j] = token;
        const int safe = token < 0 ? 0 : token;
        packet.value[j] = bf16_bits_to_float(
            value_cache[(static_cast<int64_t>(safe) * 2 + kv_head) * 256 + dim]);
        packet.a[j] = alpha[start + j];
        packet.b[j] = beta[start + j];
      }
    };
    const auto consume = [&](const Packet& packet) {
#pragma unroll
      for (int j = 0; j < width; ++j) {
        if (packet.token[j] >= 0)
          acc = fmaf(acc, packet.a[j], packet.value[j] * packet.b[j]);
      }
    };
    if (count >= width) {
      Packet current;
      load(current, 0);
      for (i = width; i + width <= count; i += width) {
        Packet next;
        load(next, i);
        consume(current);
        current = next;
      }
      consume(current);
    }
  } else {
    constexpr int unroll = 32;
    for (; i + unroll <= count; i += unroll) {
      float values[unroll];
      int token[unroll];
#pragma unroll
      for (int u = 0; u < unroll; ++u) {
        token[u] = tokens[i + u];
        const int safe = token[u] < 0 ? 0 : token[u];
        values[u] = bf16_bits_to_float(
            value_cache[(static_cast<int64_t>(safe) * 2 + kv_head) * 256 + dim]);
      }
#pragma unroll
      for (int u = 0; u < unroll; ++u) {
        if (token[u] >= 0)
          acc = fmaf(acc, alpha[i + u], values[u] * beta[i + u]);
      }
    }
  }
  for (; i < count; ++i) {
    const int token = tokens[i];
    if (token >= 0) {
      const float value = bf16_bits_to_float(
          value_cache[(static_cast<int64_t>(token) * 2 + kv_head) * 256 + dim]);
      acc = fmaf(acc, alpha[i], value * beta[i]);
    }
  }
  const int64_t index = head * 256 + dim;
  output[index] = qsa_gate_context_epilogue(
      acc / fmaxf(scores[head * selected_stride], 1e-20f), gate, index);
}

__global__ void qsa_sparse_attention_paged_bf16_rows_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ block_tables,
    float* __restrict__ output,
    int64_t rows,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    const float* __restrict__ gate) {
  extern __shared__ float shared[];
  float* partial = shared;
  float* stats = partial + blockDim.x;
  const int64_t row = blockIdx.y;
  const int64_t q_head = blockIdx.x;
  if (row >= rows) return;
  const int64_t selected_count = selected_counts[row];
  if (selected_count <= 0 || selected_count > selected_stride) return;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int64_t dimension = threadIdx.x;
  float accumulator = 0.0f;
  if (dimension == 0) {
    stats[0] = -INFINITY;
    stats[1] = 0.0f;
  }
  __syncthreads();
  const float* query_row = query + (row * query_heads + q_head) * head_dim;
  const int64_t* selected_row = selected_positions + row * selected_stride;
  const int32_t* block_table = block_tables + row * block_table_len;
  for (int64_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const int64_t position = selected_row[selected_index];
    const int64_t logical_block = position / block_size;
    if (position < 0 || logical_block >= block_table_len) continue;
    const int64_t physical_block = block_table[logical_block];
    const int64_t token = physical_block * block_size + position % block_size;
    const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
    float product = 0.0f;
    if (dimension < head_dim) {
      product = query_row[dimension]
          * bf16_bits_to_float(key_cache[kv_offset + dimension]);
    }
    partial[dimension] = product;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (dimension < stride) partial[dimension] += partial[dimension + stride];
      __syncthreads();
    }
    if (dimension == 0) {
      const float score = partial[0] * scale;
      const float old_max = stats[0];
      const float next_max = fmaxf(old_max, score);
      const float old_scale = isinf(old_max) ? 0.0f : expf(old_max - next_max);
      const float score_scale = expf(score - next_max);
      stats[0] = next_max;
      stats[1] = stats[1] * old_scale + score_scale;
      partial[0] = old_scale;
      partial[1] = score_scale;
    }
    __syncthreads();
    if (dimension < head_dim) {
      accumulator = accumulator * partial[0]
          + partial[1] * bf16_bits_to_float(value_cache[kv_offset + dimension]);
    }
    __syncthreads();
  }
  if (dimension < head_dim) {
    const float denominator = fmaxf(stats[1], 1.0e-20f);
    const int64_t index = (row * query_heads + q_head) * head_dim + dimension;
    output[index] = qsa_gate_context_epilogue(
        accumulator / denominator, gate, index);
  }
}

// Eight coordinates per lane reproduce the 256-thread parent tree exactly.
template <bool PAGE256, int HEADS = 1, bool SINGLE_EXP = false>
__global__ __launch_bounds__(32) void qsa_sparse_attention_h256_wave_rows_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ block_tables,
    float* __restrict__ output,
    int64_t rows, int64_t selected_stride, int64_t block_size,
    int64_t block_table_len, int64_t query_heads, int64_t kv_heads,
    float scale, const float* __restrict__ gate) {
  const int64_t row = blockIdx.y, head = blockIdx.x * HEADS;
  const int lane = threadIdx.x;
  if (row >= rows) return;
  const int count = selected_counts[row];
  if (count <= 0 || count > selected_stride) return;
  const int64_t kv_head = head / (query_heads / kv_heads);
  const int64_t out_base = (row * query_heads + head) * 256;
  float q[HEADS][8], acc[HEADS][8] = {};
  float maximum[HEADS], denominator[HEADS] = {};
#pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    maximum[h] = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) q[h][i] = query[out_base + h*256 + lane + 32*i];
  }
  for (int s = 0; s < count; ++s) {
    const int64_t pos = selected_positions[row * selected_stride + s];
    const int64_t logical = PAGE256 ? (pos >> 8) : pos / block_size;
    if (pos < 0 || logical >= block_table_len) continue;
    const int64_t physical = block_tables[row * block_table_len + logical];
    const int64_t token = PAGE256
        ? (physical * 256 + (pos & 255)) : physical * block_size + pos % block_size;
    const int64_t offset = (token * kv_heads + kv_head) * 256;
    float keys[8], values[8];
    if constexpr (HEADS > 1) {
#pragma unroll
    for (int i=0;i<8;++i) {
      keys[i]=bf16_bits_to_float(key_cache[offset+lane+32*i]);
      values[i]=bf16_bits_to_float(value_cache[offset+lane+32*i]);
    }
    }
#pragma unroll
    for (int h=0;h<HEADS;++h) {
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = __fmul_rn(q[h][i], HEADS>1 ? keys[i] : bf16_bits_to_float(key_cache[offset+lane+32*i]));
      // The parent rounds through LDS. HIP's __fmul_rn alone still contracts
      // under this build profile; pin the product before the reduction adds.
      asm volatile("" : "+v"(p[i]));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] += p[i + 4];
#pragma unroll
    for (int i = 0; i < 2; ++i) p[i] += p[i + 2];
    p[0] += p[1];
    float score = p[0];
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      score += __shfl_down(score, stride);
    }
    score = __shfl(score, 0) * scale;
    const float next_maximum = fmaxf(maximum[h], score);
    float old_scale, score_scale;
    if (SINGLE_EXP && isfinite(score) && isfinite(maximum[h])) {
      // For finite scores one difference is zero. Keep both scale operands
      // and the original arithmetic for nonfinite inputs.
      if (score >= maximum[h]) {
        old_scale = expf(maximum[h] - next_maximum);
        score_scale = 1.0f;
      } else {
        old_scale = 1.0f;
        score_scale = expf(score - next_maximum);
      }
    } else {
      old_scale = isinf(maximum[h]) ? 0.0f : expf(maximum[h] - next_maximum);
      score_scale = expf(score - next_maximum);
    }
    maximum[h] = next_maximum;
    denominator[h] = denominator[h] * old_scale + score_scale;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (HEADS>1) {
        acc[h][i] = fmaf(acc[h][i],old_scale,score_scale*values[i]);
      } else {
        acc[h][i] = acc[h][i] * old_scale + score_scale *
            bf16_bits_to_float(value_cache[offset+lane+32*i]);
      }
    }
    }
  }
#pragma unroll
  for (int h=0;h<HEADS;++h) {
  denominator[h] = fmaxf(denominator[h], 1.0e-20f);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int64_t index = out_base + h*256 + lane + 32 * i;
    output[index] = qsa_gate_context_epilogue(
        acc[h][i] / denominator[h], gate, index);
  }
  }
}

__global__ __launch_bounds__(32) void qsa_sparse_attention_paged_bf16_wave32_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ block_table,
    float* __restrict__ output,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    float scale,
    const float* __restrict__ gate) {
  constexpr int64_t head_dim = 128;
  const int64_t q_head = blockIdx.x;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int lane = threadIdx.x;
  __shared__ float stats[4];
  float accumulator_0 = 0.0f;
  float accumulator_1 = 0.0f;
  float accumulator_2 = 0.0f;
  float accumulator_3 = 0.0f;
  if (lane == 0) {
    stats[0] = -INFINITY;
    stats[1] = 0.0f;
  }
  __syncwarp();
  for (int64_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const int64_t position = selected_positions[selected_index];
    const int64_t logical_block = position / block_size;
    if (position < 0 || logical_block >= block_table_len) continue;
    const int64_t physical_block = block_table[logical_block];
    const int64_t token = physical_block * block_size + position % block_size;
    const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
    const float product_0 = query[q_head * head_dim + lane]
        * bf16_bits_to_float(key_cache[kv_offset + lane]);
    const float product_1 = query[q_head * head_dim + lane + 64]
        * bf16_bits_to_float(key_cache[kv_offset + lane + 64]);
    const float product_2 = query[q_head * head_dim + lane + 32]
        * bf16_bits_to_float(key_cache[kv_offset + lane + 32]);
    const float product_3 = query[q_head * head_dim + lane + 96]
        * bf16_bits_to_float(key_cache[kv_offset + lane + 96]);
    volatile float pair_0 = product_0 + product_1;
    volatile float pair_1 = product_2 + product_3;
    float dot = pair_0 + pair_1;
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_down(dot, offset, 32);
    }
    if (lane == 0) {
      const float score = dot * scale;
      const float old_max = stats[0];
      const float next_maximum = fmaxf(old_max, score);
      const float old_scale = isinf(old_max) ? 0.0f : expf(old_max - next_maximum);
      const float score_scale = expf(score - next_maximum);
      stats[0] = next_maximum;
      stats[1] = stats[1] * old_scale + score_scale;
      stats[2] = old_scale;
      stats[3] = score_scale;
    }
    __syncwarp();
    accumulator_0 = accumulator_0 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane]) * stats[3];
    accumulator_1 = accumulator_1 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane + 64]) * stats[3];
    accumulator_2 = accumulator_2 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane + 32]) * stats[3];
    accumulator_3 = accumulator_3 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane + 96]) * stats[3];
    __syncwarp();
  }
  const int64_t base = q_head * head_dim + lane;
  output[base] = qsa_gate_context_epilogue(
      accumulator_0 / stats[1], gate, base);
  output[base + 64] = qsa_gate_context_epilogue(
      accumulator_1 / stats[1], gate, base + 64);
  output[base + 32] = qsa_gate_context_epilogue(
      accumulator_2 / stats[1], gate, base + 32);
  output[base + 96] = qsa_gate_context_epilogue(
      accumulator_3 / stats[1], gate, base + 96);
}

__global__ __launch_bounds__(32) void qsa_sparse_attention_paged_bf16_rows_wave32_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ block_tables,
    float* __restrict__ output,
    int64_t rows,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    float scale,
    const float* __restrict__ gate) {
  constexpr int64_t head_dim = 128;
  const int64_t row = blockIdx.y;
  const int64_t q_head = blockIdx.x;
  if (row >= rows) return;
  const int64_t selected_count = selected_counts[row];
  if (selected_count <= 0 || selected_count > selected_stride) return;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int lane = threadIdx.x;
  const float* query_row = query + (row * query_heads + q_head) * head_dim;
  const int64_t* selected_row = selected_positions + row * selected_stride;
  const int32_t* block_table = block_tables + row * block_table_len;
  __shared__ float stats[4];
  float accumulator_0 = 0.0f;
  float accumulator_1 = 0.0f;
  float accumulator_2 = 0.0f;
  float accumulator_3 = 0.0f;
  if (lane == 0) {
    stats[0] = -INFINITY;
    stats[1] = 0.0f;
  }
  __syncwarp();
  for (int64_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const int64_t position = selected_row[selected_index];
    const int64_t logical_block = position / block_size;
    if (position < 0 || logical_block >= block_table_len) continue;
    const int64_t physical_block = block_table[logical_block];
    const int64_t token = physical_block * block_size + position % block_size;
    const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
    const float product_0 = query_row[lane]
        * bf16_bits_to_float(key_cache[kv_offset + lane]);
    const float product_1 = query_row[lane + 64]
        * bf16_bits_to_float(key_cache[kv_offset + lane + 64]);
    const float product_2 = query_row[lane + 32]
        * bf16_bits_to_float(key_cache[kv_offset + lane + 32]);
    const float product_3 = query_row[lane + 96]
        * bf16_bits_to_float(key_cache[kv_offset + lane + 96]);
    volatile float pair_0 = product_0 + product_1;
    volatile float pair_1 = product_2 + product_3;
    float dot = pair_0 + pair_1;
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_down(dot, offset, 32);
    }
    if (lane == 0) {
      const float score = dot * scale;
      const float old_max = stats[0];
      const float next_maximum = fmaxf(old_max, score);
      const float old_scale = isinf(old_max) ? 0.0f : expf(old_max - next_maximum);
      const float score_scale = expf(score - next_maximum);
      stats[0] = next_maximum;
      stats[1] = stats[1] * old_scale + score_scale;
      stats[2] = old_scale;
      stats[3] = score_scale;
    }
    __syncwarp();
    accumulator_0 = accumulator_0 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane]) * stats[3];
    accumulator_1 = accumulator_1 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane + 64]) * stats[3];
    accumulator_2 = accumulator_2 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane + 32]) * stats[3];
    accumulator_3 = accumulator_3 * stats[2]
        + bf16_bits_to_float(value_cache[kv_offset + lane + 96]) * stats[3];
    __syncwarp();
  }
  const int64_t output_offset = (row * query_heads + q_head) * head_dim + lane;
  output[output_offset] = qsa_gate_context_epilogue(
      accumulator_0 / stats[1], gate, output_offset);
  output[output_offset + 64] = qsa_gate_context_epilogue(
      accumulator_1 / stats[1], gate, output_offset + 64);
  output[output_offset + 32] = qsa_gate_context_epilogue(
      accumulator_2 / stats[1], gate, output_offset + 32);
  output[output_offset + 96] = qsa_gate_context_epilogue(
      accumulator_3 / stats[1], gate, output_offset + 96);
}

__global__ void qsa_pool_norm_rope_f32_kernel(
    const float* __restrict__ raw_keys,
    const int32_t* __restrict__ member_indices,
    const int64_t* __restrict__ block_starts,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int64_t ratio,
    int64_t index_dim,
    int64_t rotary_dim,
    float theta,
    float eps,
    const int64_t* position,
    int64_t blocks,
    const int64_t* slots) {
  extern __shared__ float shared[];
  float* pooled = shared;
  float* partial = shared + index_dim;
  int64_t block = blockIdx.x;
  if (position) {
    // One group per row: the block that the row's own position completes, if it does.
    const int64_t row = blockIdx.x;
    const int64_t cursor = position[row] + 1;
    if (cursor <= 0 || cursor % ratio) return;
    block = cursor / ratio - 1;
    if (block >= blocks) return;
    if (slots) block += slots[row] * blocks;
  }
  for (int64_t dimension = threadIdx.x; dimension < index_dim; dimension += blockDim.x) {
    float value = 0.0f;
    for (int64_t member = 0; member < ratio; ++member) {
      const int32_t physical = member_indices[block * ratio + member];
      value += raw_keys[static_cast<int64_t>(physical) * index_dim + dimension];
    }
    pooled[dimension] = value / static_cast<float>(ratio);
  }
  __syncthreads();
  float sumsq = 0.0f;
  for (int64_t dimension = threadIdx.x; dimension < index_dim; dimension += blockDim.x) {
    sumsq += pooled[dimension] * pooled[dimension];
  }
  partial[threadIdx.x] = sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial[0] / static_cast<float>(index_dim) + eps);
  for (int64_t dimension = threadIdx.x; dimension < index_dim; dimension += blockDim.x) {
    float value = pooled[dimension] * inv_rms * weight[dimension];
    if (dimension < rotary_dim) {
      const int64_t half = rotary_dim / 2;
      const int64_t pair = dimension % half;
      const float x = pooled[pair] * inv_rms * weight[pair];
      const float y = pooled[pair + half] * inv_rms * weight[pair + half];
      const float angle = static_cast<float>(block_starts[block])
          * qsa_inv_freq(theta, pair, rotary_dim);
      float sine, cosine;
      sincosf(angle, &sine, &cosine);
      value = dimension < half ? x * cosine - y * sine : x * sine + y * cosine;
    }
    output[block * index_dim + dimension] = value;
  }
}

__global__ void qsa_score_f32_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ pooled_keys,
    float* __restrict__ scores,
    int64_t blocks,
    int64_t heads,
    int64_t index_dim) {
  extern __shared__ float partial[];
  const int64_t pair = blockIdx.x;
  const int64_t query = pair / blocks;
  const int64_t block = pair % blocks;
  float value = 0.0f;
  for (int64_t head = threadIdx.x; head < heads; head += blockDim.x) {
    float dot = 0.0f;
    const int64_t query_offset = (query * heads + head) * index_dim;
    const int64_t key_offset = block * index_dim;
    for (int64_t dimension = 0; dimension < index_dim; ++dimension) {
      dot += queries[query_offset + dimension] * pooled_keys[key_offset + dimension];
    }
    value += fmaxf(dot, 0.0f);
  }
  partial[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scores[pair] = partial[0] * rsqrtf(static_cast<float>(index_dim));
  }
}

// Single-query sibling of qsa_score_f32_kernel for four index heads of 128
// dimensions. One warp covers eight key blocks: lanes 4*b..4*b+3 own heads
// 0..3 of block b. Each thread keeps the parent's serial 128-dimension dot
// loop, and the four ReLU terms combine in the parent tree order, so the
// scores are bit-identical to the parent while eight times fewer waves run.
__global__ __launch_bounds__(32) void qsa_score_h4_d128_single_query_f32_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ pooled_keys,
    float* __restrict__ scores,
    int64_t blocks) {
  const int lane = static_cast<int>(threadIdx.x);
  const int head = lane & 3;
  const int local_block = lane >> 2;
  const int64_t block = static_cast<int64_t>(blockIdx.x) * 8 + local_block;
  const bool valid = block < blocks;
  float value = 0.0f;
  if (valid) {
    const float* __restrict__ q = queries + head * 128;
    const float* __restrict__ k = pooled_keys + block * 128;
    float dot = 0.0f;
    for (int dimension = 0; dimension < 128; ++dimension) {
      dot += q[dimension] * k[dimension];
    }
    value = fmaxf(dot, 0.0f);
  }
  __shared__ float vals[32];
  vals[lane] = value;
  __syncwarp();
  if (valid && head == 0) {
    const int base = lane;
    const float sum = (vals[base] + vals[base + 2])
        + (vals[base + 1] + vals[base + 3]);
    scores[block] = sum * rsqrtf(128.0f);
  }
}

// The single-query kernel for several rows, each against the keys of its own slot. A row scores
// the blocks that are complete at its position, and nothing else. Its workgroups share them out in
// turns of eight, so their number does not have to follow the context, and a launch for the largest
// one costs a short one only the workgroups that find nothing to do.
__global__ __launch_bounds__(32) void qsa_score_h4_d128_slots_f32_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ pooled_keys,
    float* __restrict__ scores,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ slots,
    int64_t blocks,
    int64_t slot_blocks,
    int64_t ratio) {
  __shared__ float vals[32];
  const int64_t row = blockIdx.y;
  const int64_t complete = (positions[row] + 1) / ratio;
  const int64_t live = complete < blocks ? complete : blocks;
  const int lane = static_cast<int>(threadIdx.x);
  const int head = lane & 3;
  const float* __restrict__ q = queries + (row * 4 + head) * 128;
  const int64_t slot = slots[row] * slot_blocks;
  for (int64_t first = static_cast<int64_t>(blockIdx.x) * 8; first < live;
       first += static_cast<int64_t>(gridDim.x) * 8) {
    const int64_t block = first + (lane >> 2);
    const bool valid = block < live;
    float value = 0.0f;
    if (valid) {
      const float* __restrict__ k = pooled_keys + (slot + block) * 128;
      float dot = 0.0f;
      for (int dimension = 0; dimension < 128; ++dimension) {
        dot += q[dimension] * k[dimension];
      }
      value = fmaxf(dot, 0.0f);
    }
    vals[lane] = value;
    __syncwarp();
    if (valid && head == 0) {
      const float sum = (vals[lane] + vals[lane + 2]) + (vals[lane + 1] + vals[lane + 3]);
      scores[row * slot_blocks + block] = sum * rsqrtf(128.0f);
    }
    __syncwarp();
  }
}

// Tiled sibling of qsa_score_f32_kernel for four index heads of 128
// dimensions: one workgroup scores a 16-query x 16-block tile from operands
// staged in LDS, one thread per (query, block) pair. Each head's dot product
// accumulates over dimensions in the parent's order, and the four ReLU terms
// combine in the order of the parent's 32-lane tree with zero lanes above the
// head count, so the scores are bit-identical to the parent's.
__global__ __launch_bounds__(256) void qsa_score_h4_d128_tiled_f32_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ pooled_keys,
    float* __restrict__ scores,
    int64_t query_count,
    int64_t blocks) {
  constexpr int kTile = 16;
  constexpr int kHeads = 4;
  constexpr int kDim = 128;
  constexpr int kQueryWidth = kHeads * kDim;
  __shared__ float query_tile[kTile * kQueryWidth];
  __shared__ float key_tile[kTile * kDim];
  const int64_t query_base = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t block_base = static_cast<int64_t>(blockIdx.x) * kTile;
  const int tid = threadIdx.x;
  for (int index = tid; index < kTile * kQueryWidth; index += 256) {
    const int64_t query = query_base + index / kQueryWidth;
    query_tile[index] = query < query_count
        ? queries[query * kQueryWidth + index % kQueryWidth] : 0.0f;
  }
  for (int index = tid; index < kTile * kDim; index += 256) {
    const int64_t block = block_base + index / kDim;
    key_tile[index] = block < blocks
        ? pooled_keys[block * kDim + index % kDim] : 0.0f;
  }
  __syncthreads();
  const int local_query = tid / kTile;
  const int local_block = tid % kTile;
  const int64_t query = query_base + local_query;
  const int64_t block = block_base + local_block;
  if (query >= query_count || block >= blocks) {
    return;
  }
  const float* q = query_tile + local_query * kQueryWidth;
  const float* k = key_tile + local_block * kDim;
  float dot0 = 0.0f;
  float dot1 = 0.0f;
  float dot2 = 0.0f;
  float dot3 = 0.0f;
  for (int dimension = 0; dimension < kDim; ++dimension) {
    const float key = k[dimension];
    dot0 += q[dimension] * key;
    dot1 += q[kDim + dimension] * key;
    dot2 += q[2 * kDim + dimension] * key;
    dot3 += q[3 * kDim + dimension] * key;
  }
  float lane0 = 0.0f;
  float lane1 = 0.0f;
  float lane2 = 0.0f;
  float lane3 = 0.0f;
  lane0 += fmaxf(dot0, 0.0f);
  lane1 += fmaxf(dot1, 0.0f);
  lane2 += fmaxf(dot2, 0.0f);
  lane3 += fmaxf(dot3, 0.0f);
  // Tree strides 16, 8 and 4 add zero lanes; strides 2 and 1 follow.
  lane0 += 0.0f; lane1 += 0.0f; lane2 += 0.0f; lane3 += 0.0f;
  lane0 += lane2;
  lane1 += lane3;
  lane0 += lane1;
  scores[query * blocks + block] = lane0 * rsqrtf(static_cast<float>(kDim));
}

// Eight-block-per-warp register-resident sibling of qsa_score_f32_kernel for
// four index heads of 128 dimensions and one to four query rows. Each lane owns
// one (block, head) pair, so all 32 lanes are active; a warp covers eight pooled
// key blocks. The query and key tiles are staged once per CTA in padded LDS.
// Each head's dot product keeps the parent's sequential dimension order and the
// head sum keeps the parent's tree order ((h0+h2)+(h1+h3)) through two
// shuffles, so scores are bit-identical to the parent.
template <int NQ>
__global__ __launch_bounds__(128) void qsa_score_h4_d128_reg_rows_f32_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ pooled_keys,
    float* __restrict__ scores,
    int64_t blocks) {
  constexpr int kHeads = 4;
  constexpr int kDim = 128;
  constexpr int kHeadStride = kDim + 1;
  constexpr int kQueryWidth = kHeads * kHeadStride;
  constexpr int kWarps = 4;
  constexpr int kBlocksPerWarp = 8;
  constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
  __shared__ float query_tile[NQ * kQueryWidth];
  __shared__ float key_tile[kBlocksPerCta * kHeadStride];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_block = lane >> 2;
  const int head = lane & 3;
  for (int index = tid; index < NQ * kHeads * kDim; index += 128) {
    const int query = index / (kHeads * kDim);
    const int within = index % (kHeads * kDim);
    const int q_head = within / kDim;
    const int dimension = within % kDim;
    query_tile[query * kQueryWidth + q_head * kHeadStride + dimension] =
        queries[index];
  }
  const int64_t block_base = static_cast<int64_t>(blockIdx.x) * kBlocksPerCta;
  for (int index = tid; index < kBlocksPerCta * kDim; index += 128) {
    const int block_in_cta = index / kDim;
    const int64_t block = block_base + block_in_cta;
    key_tile[block_in_cta * kHeadStride + index % kDim] = block < blocks
        ? pooled_keys[block * kDim + index % kDim] : 0.0f;
  }
  __syncthreads();
  const int64_t block = block_base + warp * kBlocksPerWarp + local_block;
  const float* k = key_tile + (warp * kBlocksPerWarp + local_block) * kHeadStride;
  float acc[NQ];
#pragma unroll
  for (int query = 0; query < NQ; ++query) {
    acc[query] = 0.0f;
  }
  if (block < blocks) {
    for (int dimension = 0; dimension < kDim; ++dimension) {
      const float key = k[dimension];
#pragma unroll
      for (int query = 0; query < NQ; ++query) {
        const float q = query_tile[query * kQueryWidth + head * kHeadStride + dimension];
        acc[query] += q * key;
      }
    }
  }
#pragma unroll
  for (int query = 0; query < NQ; ++query) {
    const float value = fmaxf(acc[query], 0.0f);
    const float pair = value + __shfl_xor_sync(0xffffffffULL, value, 2);
    const float total = pair + __shfl_xor_sync(0xffffffffULL, pair, 1);
    if (head == 0 && block < blocks) {
      scores[query * blocks + block] = total * rsqrtf(static_cast<float>(kDim));
    }
  }
}

// Prefill sibling of qsa_score_h4_d128_tiled_f32_kernel. A workgroup owns 16
// query rows, stages them once and walks the key blocks in tiles of 16, so a
// query row is read from global memory once instead of once per key tile.
// Key rows are staged with a 129-float stride: with the 128-float stride all
// sixteen lanes of a tile read one bank. Row r sits at absolute position
// first_position + r and only scores its (position + 1) / ratio complete
// blocks, the only scores the top-k consumers read; first_position < 0 scores
// every block. Each (query, block) score keeps the tiled kernel's statements,
// so the scores it writes are bit-identical.
__global__ __launch_bounds__(256) void qsa_score_h4_d128_rows_f32_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ pooled_keys,
    float* __restrict__ scores,
    int64_t query_count,
    int64_t blocks,
    int64_t first_position,
    int64_t ratio) {
  constexpr int kTile = 16;
  constexpr int kHeads = 4;
  constexpr int kDim = 128;
  constexpr int kQueryWidth = kHeads * kDim;
  constexpr int kKeyStride = kDim + 1;
  __shared__ float query_tile[kTile * kQueryWidth];
  __shared__ float key_tile[kTile * kKeyStride];
  const int64_t query_base = static_cast<int64_t>(blockIdx.x) * kTile;
  const int tid = threadIdx.x;
  for (int index = tid; index < kTile * kQueryWidth; index += 256) {
    const int64_t query = query_base + index / kQueryWidth;
    query_tile[index] = query < query_count
        ? queries[query * kQueryWidth + index % kQueryWidth] : 0.0f;
  }
  const int local_query = tid / kTile;
  const int local_block = tid % kTile;
  const int64_t query = query_base + local_query;
  int64_t tile_limit = blocks;
  int64_t row_limit = blocks;
  if (first_position >= 0) {
    const int64_t last = min(query_base + kTile, query_count) - 1;
    tile_limit = min(blocks, (first_position + last + 1) / ratio);
    row_limit = min(blocks, (first_position + query + 1) / ratio);
  }
  const float* q = query_tile + local_query * kQueryWidth;
  // A narrow append has only one query tile. Distribute its independent
  // key tiles over the GPU; wide prefill still reuses each staged query.
  for (int64_t block_base = static_cast<int64_t>(blockIdx.y) * kTile;
       block_base < tile_limit; block_base += static_cast<int64_t>(gridDim.y) * kTile) {
    __syncthreads();
    for (int index = tid; index < kTile * kDim; index += 256) {
      const int64_t block = block_base + index / kDim;
      key_tile[(index / kDim) * kKeyStride + index % kDim] = block < blocks
          ? pooled_keys[block * kDim + index % kDim] : 0.0f;
    }
    __syncthreads();
    const int64_t block = block_base + local_block;
    if (query >= query_count || block >= row_limit) {
      continue;
    }
    const float* k = key_tile + local_block * kKeyStride;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float dot2 = 0.0f;
    float dot3 = 0.0f;
    for (int dimension = 0; dimension < kDim; ++dimension) {
      const float key = k[dimension];
      dot0 += q[dimension] * key;
      dot1 += q[kDim + dimension] * key;
      dot2 += q[2 * kDim + dimension] * key;
      dot3 += q[3 * kDim + dimension] * key;
    }
    float lane0 = 0.0f;
    float lane1 = 0.0f;
    float lane2 = 0.0f;
    float lane3 = 0.0f;
    lane0 += fmaxf(dot0, 0.0f);
    lane1 += fmaxf(dot1, 0.0f);
    lane2 += fmaxf(dot2, 0.0f);
    lane3 += fmaxf(dot3, 0.0f);
    lane0 += 0.0f; lane1 += 0.0f; lane2 += 0.0f; lane3 += 0.0f;
    lane0 += lane2;
    lane1 += lane3;
    lane0 += lane1;
    scores[query * blocks + block] = lane0 * rsqrtf(static_cast<float>(kDim));
  }
}

// FP16 WMMA sibling of qsa_score_h4_d128_rows_f32_kernel. Each warp packs
// four query rows (16 query-head rows) against sixteen pooled key blocks;
// eight warps cover 32 queries and share one 16x128 key tile staged once in
// LDS. FP16 operands feed FP32 WMMA accumulation, then each head's ReLU and
// the parent's head-tree sum and rsqrt(128) scale are applied in FP32.
using QsaWmmaV16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using QsaWmmaV8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ QsaWmmaV8f qsa_wmma_f32_16x16x16_f16_w32(
    QsaWmmaV16h a, QsaWmmaV16h b, QsaWmmaV8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ QsaWmmaV16h qsa_wmma_load_frag_f16(const __half* p) {
  union {
    QsaWmmaV16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

__device__ __forceinline__ float qsa_wmma_xor_lane16(float value) {
#if defined(__gfx1151__)
  const int bits = __builtin_amdgcn_permlanex16(
      __builtin_bit_cast(int, value), __builtin_bit_cast(int, value),
      0x76543210, 0xfedcba98, false, false);
  return __builtin_bit_cast(float, bits);
#else
  return __shfl_xor(value, 16);
#endif
}

__global__ __launch_bounds__(256) void qsa_score_h4_d128_rows_wmma_f16_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ pooled_keys,
    float* __restrict__ scores,
    int64_t query_count,
    int64_t blocks,
    int64_t first_position,
    int64_t ratio) {
  constexpr int kHeads = 4;
  constexpr int kDim = 128;
  constexpr int kKeyTile = 16;
  constexpr int kKeyStride = kDim + 8;
  constexpr int kQueriesPerWarp = 4;
  constexpr int kWarps = 8;
  constexpr int kQueriesPerBlock = kWarps * kQueriesPerWarp;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int64_t query_base = static_cast<int64_t>(blockIdx.x) * kQueriesPerBlock;
  const int64_t key_tiles = (blocks + kKeyTile - 1) / kKeyTile;
  int64_t tile_limit = key_tiles;
  if (first_position >= 0) {
    const int64_t last = (query_base + kQueriesPerBlock < query_count
        ? query_base + kQueriesPerBlock : query_count) - 1;
    if (last < query_base) {
      tile_limit = 0;
    } else {
      int64_t visible = (first_position + last + 1) / ratio;
      if (visible < 0) visible = 0;
      if (visible > blocks) visible = blocks;
      const int64_t visible_tiles = (visible + kKeyTile - 1) / kKeyTile;
      if (visible_tiles < tile_limit) tile_limit = visible_tiles;
    }
  }
  __shared__ __align__(16) __half key_tile[kKeyTile][kKeyStride];
  const int q_local = sub >> 2;
  const int head = sub & 3;
  const int64_t query = query_base + warp * kQueriesPerWarp + q_local;
  bool active = query < query_count;
  if (active && first_position >= 0) {
    int64_t limit = (first_position + query + 1) / ratio;
    if (limit < 0) limit = 0;
    if (limit > blocks) limit = blocks;
    active = limit > 0;
  }
  const int64_t safe_query = active ? query : 0;
  const int safe_head = active ? head : 0;
  QsaWmmaV16h q_frag[kDim / 16];
#pragma unroll
  for (int ks = 0; ks < kDim / 16; ++ks) {
    const float4* qp = reinterpret_cast<const float4*>(
        queries + (safe_query * kHeads + safe_head) * kDim + ks * 16);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const float4 f = active
          ? qp[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x);
      q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y);
      q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z);
      q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w);
    }
  }
  for (int64_t tile = static_cast<int64_t>(blockIdx.y); tile < tile_limit;
       tile += static_cast<int64_t>(gridDim.y)) {
    __syncthreads();
    const int64_t block_base = tile * kKeyTile;
    for (int index = tid; index < kKeyTile * kDim; index += 256) {
      const int row = index / kDim;
      const int d = index - row * kDim;
      const int64_t block = block_base + row;
      const float value = block < blocks
          ? pooled_keys[block * kDim + d] : 0.0f;
      key_tile[row][d] = static_cast<_Float16>(value);
    }
    __syncthreads();
    QsaWmmaV8f acc = {};
#pragma unroll
    for (int ks = 0; ks < kDim / 16; ++ks) {
      const QsaWmmaV16h k_frag =
          qsa_wmma_load_frag_f16(&key_tile[sub][ks * 16]);
      acc = qsa_wmma_f32_16x16x16_f16_w32(q_frag[ks], k_frag, acc);
    }
    float totals[kQueriesPerWarp];
#pragma unroll
    for (int q = 0; q < kQueriesPerWarp; ++q) {
      const float local = fmaxf(acc[2 * q], 0.0f) + fmaxf(acc[2 * q + 1], 0.0f);
      totals[q] = local + qsa_wmma_xor_lane16(local);
    }
    if (half_id == 0) {
      const int64_t block = block_base + sub;
      if (block < blocks) {
#pragma unroll
        for (int q = 0; q < kQueriesPerWarp; ++q) {
          const int64_t row_query = query_base + warp * kQueriesPerWarp + q;
          if (row_query < query_count) {
            int64_t limit = blocks;
            if (first_position >= 0) {
              limit = (first_position + row_query + 1) / ratio;
              if (limit < 0) limit = 0;
              if (limit > blocks) limit = blocks;
            }
            if (block < limit) {
              scores[row_query * blocks + block] =
                  totals[q] * rsqrtf(static_cast<float>(kDim));
            }
          }
        }
      }
    }
  }
}

constexpr uint32_t kQsaMaskMaxWords = 2048;

// Exact top-k of qsa_topk_expand_f32_i64_kernel written straight into the
// WMMA prefill attention's selection bitmask (bit b of a row = block b),
// without materializing selected positions. Same four radix passes over the
// score bits, with the descending bin scan done by all 256 threads instead of
// one; same tie rule (equal scores at the threshold take the lowest block
// indices). The partial trailing block is always selected, as the expand
// kernel's tail positions select it.
__global__ __launch_bounds__(256) void qsa_topk_mask_rows_f32_kernel(
    const float* __restrict__ score_rows,
    uint32_t* __restrict__ mask,
    int64_t first_position,
    int64_t score_stride,
    uint32_t mask_words,
    int64_t ratio,
    int64_t budget) {
  __shared__ int histogram[256];
  __shared__ int wave_totals[8];
  __shared__ uint32_t words[kQsaMaskMaxWords];
  __shared__ uint32_t prefix_bits;
  __shared__ uint32_t prefix_mask;
  __shared__ int rank_in_prefix;
  __shared__ int chosen_bin;
  __shared__ int chosen_rank;
  __shared__ int equal_seen;
  const int64_t row = blockIdx.x;
  const int64_t query_position = first_position + row;
  const int64_t blocks = (query_position + 1) / ratio;
  const float* scores = score_rows + row * score_stride;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int wave = tid / 32;
  if (tid == 0) {
    prefix_bits = 0;
    prefix_mask = 0;
    rank_in_prefix = static_cast<int>(budget);
    equal_seen = 0;
  }
  for (uint32_t w = tid; w < mask_words; w += 256) words[w] = 0u;
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    histogram[tid] = 0;
    if (tid == 0) chosen_bin = -1;
    __syncthreads();
    for (int64_t index = tid; index < blocks; index += 256) {
      const uint32_t bits = __float_as_uint(scores[index]);
      if ((bits & prefix_mask) == prefix_bits) {
        atomicAdd(&histogram[(bits >> shift) & 0xffu], 1);
      }
    }
    __syncthreads();
    // Thread t owns bin 255 - t; an inclusive scan in that order gives each
    // bin the count of every bin above it plus its own.
    const int bin = 255 - tid;
    const int count = histogram[bin];
    int inclusive = count;
#pragma unroll
    for (int distance = 1; distance < 32; distance <<= 1) {
      const int other = __shfl_up(inclusive, distance, 32);
      if (lane >= distance) inclusive += other;
    }
    if (lane == 31) wave_totals[wave] = inclusive;
    __syncthreads();
    int above = inclusive - count;
    for (int w = 0; w < wave; ++w) above += wave_totals[w];
    const int rank = rank_in_prefix;
    if (rank > above && rank <= above + count) {
      chosen_bin = bin;
      chosen_rank = rank - above;
    }
    __syncthreads();
    if (tid == 0) {
      // No bin reaches the rank only when fewer scores remain than the rank;
      // the serial scan then picks bin 0 and keeps the rank.
      const int selected = chosen_bin < 0 ? 0 : chosen_bin;
      if (chosen_bin >= 0) rank_in_prefix = chosen_rank;
      prefix_bits |= static_cast<uint32_t>(selected) << shift;
      prefix_mask |= 0xffu << shift;
    }
    __syncthreads();
  }
  const int equal_needed = rank_in_prefix;
  const unsigned long long lower_mask =
      lane == 0 ? 0ull : ((1ull << lane) - 1ull);
  for (int64_t base = 0; base < blocks; base += 256) {
    const int64_t index = base + tid;
    const bool valid = index < blocks;
    const uint32_t bits = valid ? __float_as_uint(scores[index]) : 0u;
    const bool equal = valid && bits == prefix_bits;
    const unsigned long long equal_ballot = __ballot(equal);
    if (lane == 0) wave_totals[wave] = __popcll(equal_ballot);
    __syncthreads();
    int equal_rank = equal_seen + __popcll(equal_ballot & lower_mask);
    int tile_equal = 0;
    for (int w = 0; w < 8; ++w) {
      if (w < wave) equal_rank += wave_totals[w];
      tile_equal += wave_totals[w];
    }
    const bool candidate =
        valid && (bits > prefix_bits || (equal && equal_rank < equal_needed));
    if (candidate && index < static_cast<int64_t>(mask_words) * 32) {
      atomicOr(&words[index / 32], 1u << (index % 32));
    }
    __syncthreads();
    if (tid == 0) equal_seen += tile_equal;
    __syncthreads();
  }
  if (tid == 0 && query_position + 1 > blocks * ratio &&
      blocks < static_cast<int64_t>(mask_words) * 32) {
    words[blocks / 32] |= 1u << (blocks % 32);
  }
  __syncthreads();
  uint32_t* out = mask + static_cast<size_t>(row) * mask_words;
  for (uint32_t w = tid; w < mask_words; w += 256) out[w] = words[w];
}

__global__ __launch_bounds__(1024) void qsa_topk_expand_f32_i64_kernel(
    const float* __restrict__ score_rows,
    const int64_t* __restrict__ query_positions,
    int64_t* __restrict__ selected_rows,
    int32_t* __restrict__ selected_counts,
    int64_t rows,
    int64_t score_stride,
    int64_t output_stride,
    int64_t scalar_blocks,
    int64_t scalar_query_position,
    int64_t ratio,
    int64_t budget) {
  __shared__ int histogram[256];
  __shared__ uint32_t prefix_bits;
  __shared__ uint32_t prefix_mask;
  __shared__ int rank_in_prefix;
  __shared__ int equal_needed;
  __shared__ int equal_seen;
  __shared__ int output_seen;
  __shared__ int wave_counts[32];
  __shared__ int wave_offsets[32];
  __shared__ int equal_wave_counts[32];
  __shared__ int equal_wave_offsets[32];
  __shared__ int tile_count;
  __shared__ int equal_tile_count;

  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int64_t query_position = query_positions
      ? query_positions[row] : scalar_query_position;
  const int64_t blocks = query_positions
      ? (query_position + 1) / ratio : scalar_blocks;
  const float* scores = score_rows + row * score_stride;
  int64_t* selected_positions = selected_rows + row * output_stride;
  int32_t* selected_count = selected_counts + row;
  const int tid = threadIdx.x;
  const int lane = tid % warpSize;
  const int wave = tid / warpSize;
  const int waves = (blockDim.x + warpSize - 1) / warpSize;
  const int64_t output_capacity = budget * ratio + ratio - 1;
  for (int64_t index = tid; index < output_capacity; index += blockDim.x) {
    selected_positions[index] = -1;
  }
  if (tid == 0) {
    prefix_bits = 0;
    prefix_mask = 0;
    rank_in_prefix = static_cast<int>(budget);
  }
  __syncthreads();

  // Scores are finite and non-negative (sum of rectified head dots), so their
  // IEEE-754 bit patterns have the same total order as their values. Four
  // stable radix passes find the exact kth threshold without materializing a
  // host-side sort.
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) histogram[tid] = 0;
    __syncthreads();
    for (int64_t index = tid; index < blocks; index += blockDim.x) {
      const uint32_t bits = __float_as_uint(scores[index]);
      if ((bits & prefix_mask) == prefix_bits) {
        atomicAdd(&histogram[(bits >> shift) & 0xffu], 1);
      }
    }
    __syncthreads();
    // Scan eight descending bins per lane. The inclusive wave scan locates
    // the group containing the rank; only that group's local result matters.
    if (tid < 32) {
      const int rank = rank_in_prefix;
      int bins[8];
      int total = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        bins[j] = histogram[255 - lane * 8 - j];
        total += bins[j];
      }
      int inclusive = total;
#pragma unroll
      for (int distance = 1; distance < 32; distance <<= 1) {
        const int other = __shfl_up(inclusive, distance, 32);
        if (lane >= distance) inclusive += other;
      }
      int higher = inclusive - total;
      int chosen = 0;
      int remaining = rank;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (rank > higher && rank <= higher + bins[j]) {
          chosen = 255 - lane * 8 - j;
          remaining = rank - higher;
        }
        higher += bins[j];
      }
      // If the prefix is too short, retain the rank and choose bin zero.
      const unsigned mask = __ballot(rank > inclusive - total && rank <= inclusive);
      const int source = mask ? __ffs(mask) - 1 : 0;
      chosen = __shfl(chosen, source, 32);
      remaining = __shfl(remaining, source, 32);
      if (lane == 0) {
        prefix_bits |= static_cast<uint32_t>(chosen) << shift;
        prefix_mask |= 0xffu << shift;
        rank_in_prefix = remaining;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    equal_needed = rank_in_prefix;
    equal_seen = 0;
    output_seen = 0;
  }
  __syncthreads();

  // Compact in increasing block-index order. Exact-threshold ties take the
  // lowest indices, matching the strict host lexsort contract. The output is
  // therefore already in the order consumed by strict online softmax.
  for (int64_t base = 0; base < blocks; base += blockDim.x) {
    const int64_t index = base + tid;
    const bool valid = index < blocks;
    const uint32_t bits = valid ? __float_as_uint(scores[index]) : 0;
    const bool equal = valid && bits == prefix_bits;
    const unsigned long long equal_ballot = __ballot(equal);
    const unsigned long long lower_mask =
        lane == 0 ? 0ull : ((1ull << lane) - 1ull);
    const int equal_lane_offset = __popcll(equal_ballot & lower_mask);
    if (lane == 0) equal_wave_counts[wave] = __popcll(equal_ballot);
    __syncthreads();
    if (tid == 0) {
      int offset = 0;
      for (int current = 0; current < waves; ++current) {
        equal_wave_offsets[current] = offset;
        offset += equal_wave_counts[current];
      }
      equal_tile_count = offset;
    }
    __syncthreads();
    const int equal_rank = equal_seen + equal_wave_offsets[wave] + equal_lane_offset;
    const bool candidate = valid &&
        (bits > prefix_bits || (equal && equal_rank < equal_needed));
    const unsigned long long candidate_ballot = __ballot(candidate);
    const int candidate_lane_offset = __popcll(candidate_ballot & lower_mask);
    if (lane == 0) wave_counts[wave] = __popcll(candidate_ballot);
    __syncthreads();
    if (tid == 0) {
      int offset = 0;
      for (int current = 0; current < waves; ++current) {
        wave_offsets[current] = offset;
        offset += wave_counts[current];
      }
      tile_count = offset;
    }
    __syncthreads();
    if (candidate) {
      const int output_block =
          output_seen + wave_offsets[wave] + candidate_lane_offset;
      for (int member = 0; member < ratio; ++member) {
        selected_positions[static_cast<int64_t>(output_block) * ratio + member]
            = index * ratio + member;
      }
    }
    __syncthreads();
    if (tid == 0) {
      output_seen += tile_count;
      equal_seen += equal_tile_count;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int64_t tail_start = blocks * ratio;
    const int64_t tail_count = query_position + 1 - tail_start;
    // A row with fewer blocks than the budget has picked all of them, so it keeps every position.
    const int64_t picked = (blocks < budget ? blocks : budget) * ratio;
    for (int64_t tail = 0; tail < tail_count; ++tail) {
      selected_positions[picked + tail] = tail_start + tail;
    }
    selected_count[0] = static_cast<int32_t>(picked + tail_count);
  }
}

__global__ void qsa_select_blocks_f32_i64_kernel(
    const float* __restrict__ scores,
    const int64_t* __restrict__ block_starts,
    const int64_t* __restrict__ query_positions,
    int64_t* __restrict__ selected_starts,
    int32_t* __restrict__ selected_counts,
    int64_t blocks,
    int64_t ratio,
    int64_t budget) {
  if (threadIdx.x != 0) {
    return;
  }
  const int64_t query = blockIdx.x;
  int64_t count = 0;
  for (int64_t slot = 0; slot < budget; ++slot) {
    selected_starts[query * budget + slot] = -1;
  }
  for (int64_t slot = 0; slot < budget; ++slot) {
    float best_score = -FLT_MAX;
    int64_t best_start = INT64_MAX;
    for (int64_t block = 0; block < blocks; ++block) {
      const int64_t start = block_starts[block];
      if (start + ratio - 1 > query_positions[query]) {
        continue;
      }
      bool used = false;
      for (int64_t prior = 0; prior < count; ++prior) {
        used = used || selected_starts[query * budget + prior] == start;
      }
      if (used) {
        continue;
      }
      const float score = scores[query * blocks + block];
      if (score > best_score || (score == best_score && start < best_start)) {
        best_score = score;
        best_start = start;
      }
    }
    if (best_start == INT64_MAX) {
      break;
    }
    selected_starts[query * budget + count] = best_start;
    ++count;
  }
  for (int64_t outer = 1; outer < count; ++outer) {
    const int64_t current = selected_starts[query * budget + outer];
    int64_t inner = outer - 1;
    while (inner >= 0 && selected_starts[query * budget + inner] > current) {
      selected_starts[query * budget + inner + 1] = selected_starts[query * budget + inner];
      --inner;
    }
    selected_starts[query * budget + inner + 1] = current;
  }
  selected_counts[query] = static_cast<int32_t>(count);
}

}  // namespace

extern "C" int hipengine_qwen4_exp_qsa_split_norm_rope_f32(
    const void* q_projected,
    const void* key,
    const void* q_weight,
    const void* k_weight,
    const void* position,
    void* query_out,
    void* key_out,
    void* gate_out,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps,
    hipStream_t stream) {
  if (!q_projected || !key || !q_weight || !k_weight || !position || !query_out ||
      !key_out || !gate_out || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_split_norm_rope_f32_kernel<false>),
      dim3(static_cast<uint32_t>(num_q_heads + num_kv_heads)), dim3(threads), shared, stream,
      static_cast<const float*>(q_projected), static_cast<const float*>(key),
      static_cast<const float*>(q_weight), static_cast<const float*>(k_weight),
      static_cast<const int64_t*>(position), static_cast<float*>(query_out),
      static_cast<float*>(key_out), static_cast<float*>(gate_out),
      num_q_heads, num_kv_heads, head_dim, rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_norm_rope_f32(
    const void* input,
    const void* weight,
    const void* position,
    void* output,
    int64_t heads,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps,
    hipStream_t stream) {
  if (!input || !weight || !position || !output || heads <= 0 || head_dim <= 0 ||
      rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_norm_rope_f32_kernel<false>),
      dim3(static_cast<uint32_t>(heads)), dim3(threads), shared, stream,
      static_cast<const float*>(input), static_cast<const float*>(weight),
      static_cast<const int64_t*>(position), static_cast<float*>(output),
      head_dim, rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_split_norm_rope_rows_f32(
    const void* q_projected,
    const void* key,
    const void* q_weight,
    const void* k_weight,
    const void* positions,
    void* query_out,
    void* key_out,
    void* gate_out,
    int64_t rows,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps,
    hipStream_t stream) {
  if (!q_projected || !key || !q_weight || !k_weight || !positions || !query_out ||
      !key_out ||  rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_split_norm_rope_rows_f32_kernel<false>),
      dim3(static_cast<uint32_t>(num_q_heads + num_kv_heads), static_cast<uint32_t>(rows)),
      dim3(threads), shared, stream,
      static_cast<const float*>(q_projected), static_cast<const float*>(key),
      static_cast<const float*>(q_weight), static_cast<const float*>(k_weight),
      static_cast<const int64_t*>(positions), static_cast<float*>(query_out),
      static_cast<float*>(key_out), static_cast<float*>(gate_out), rows,
      num_q_heads, num_kv_heads, head_dim, rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_norm_rope_rows_f32(
    const void* input,
    const void* weight,
    const void* positions,
    void* output,
    int64_t rows,
    int64_t heads,
    int64_t head_dim,
    int64_t rotary_dim,
    float theta,
    float eps,
    hipStream_t stream) {
  if (!input || !weight || !positions || !output || rows <= 0 || heads <= 0 ||
      head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_norm_rope_rows_f32_kernel<false>),
      dim3(static_cast<uint32_t>(heads), static_cast<uint32_t>(rows)),
      dim3(threads), shared, stream,
      static_cast<const float*>(input), static_cast<const float*>(weight),
      static_cast<const int64_t*>(positions), static_cast<float*>(output),
      rows, heads, head_dim, rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_split_norm_mrope_f32(
    const void* q_projected, const void* key, const void* q_weight,
    const void* k_weight, const void* positions, void* query_out,
    void* key_out, void* gate_out, int64_t num_q_heads,
    int64_t num_kv_heads, int64_t head_dim, int64_t rotary_dim,
    float theta, float eps, hipStream_t stream) {
  if (!q_projected || !key || !q_weight || !k_weight || !positions ||
      !query_out || !key_out || !gate_out || num_q_heads <= 0 ||
      num_kv_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
      rotary_dim > head_dim || (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_split_norm_rope_f32_kernel<true>),
      dim3(static_cast<uint32_t>(num_q_heads + num_kv_heads)), dim3(threads),
      shared, stream, static_cast<const float*>(q_projected),
      static_cast<const float*>(key), static_cast<const float*>(q_weight),
      static_cast<const float*>(k_weight), static_cast<const int64_t*>(positions),
      static_cast<float*>(query_out), static_cast<float*>(key_out),
      static_cast<float*>(gate_out), num_q_heads, num_kv_heads, head_dim,
      rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_norm_mrope_f32(
    const void* input, const void* weight, const void* positions, void* output,
    int64_t heads, int64_t head_dim, int64_t rotary_dim, float theta,
    float eps, hipStream_t stream) {
  if (!input || !weight || !positions || !output || heads <= 0 ||
      head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_norm_rope_f32_kernel<true>), dim3(static_cast<uint32_t>(heads)),
      dim3(threads), shared, stream, static_cast<const float*>(input),
      static_cast<const float*>(weight), static_cast<const int64_t*>(positions),
      static_cast<float*>(output), head_dim, rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_split_norm_mrope_rows_f32(
    const void* q_projected, const void* key, const void* q_weight,
    const void* k_weight, const void* positions, void* query_out,
    void* key_out, void* gate_out, int64_t rows, int64_t num_q_heads,
    int64_t num_kv_heads, int64_t head_dim, int64_t rotary_dim,
    float theta, float eps, hipStream_t stream) {
  if (!q_projected || !key || !q_weight || !k_weight || !positions ||
      !query_out || !key_out ||  rows <= 0 || num_q_heads <= 0 ||
      num_kv_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
      rotary_dim > head_dim || (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_split_norm_rope_rows_f32_kernel<true>),
      dim3(static_cast<uint32_t>(num_q_heads + num_kv_heads),
           static_cast<uint32_t>(rows)),
      dim3(threads), shared, stream, static_cast<const float*>(q_projected),
      static_cast<const float*>(key), static_cast<const float*>(q_weight),
      static_cast<const float*>(k_weight), static_cast<const int64_t*>(positions),
      static_cast<float*>(query_out), static_cast<float*>(key_out),
      static_cast<float*>(gate_out), rows, num_q_heads, num_kv_heads,
      head_dim, rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_norm_mrope_rows_f32(
    const void* input, const void* weight, const void* positions, void* output,
    int64_t rows, int64_t heads, int64_t head_dim, int64_t rotary_dim,
    float theta, float eps, hipStream_t stream) {
  if (!input || !weight || !positions || !output || rows <= 0 || heads <= 0 ||
      head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim ||
      (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(head_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      (qsa_norm_rope_rows_f32_kernel<true>),
      dim3(static_cast<uint32_t>(heads), static_cast<uint32_t>(rows)),
      dim3(threads), shared, stream, static_cast<const float*>(input),
      static_cast<const float*>(weight), static_cast<const int64_t*>(positions),
      static_cast<float*>(output), rows, heads, head_dim, rotary_dim, theta, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_gate_context_f32(
    const void* context,
    const void* gate,
    void* output,
    int64_t elements,
    hipStream_t stream) {
  if (!context || !gate || !output || elements <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const uint32_t blocks = static_cast<uint32_t>((elements + threads - 1) / threads);
  hipLaunchKernelGGL(
      qsa_gate_context_f32_kernel, dim3(blocks), dim3(threads), 0, stream,
      static_cast<const float*>(context), static_cast<const float*>(gate),
      static_cast<float*>(output), elements);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_f32(
    const void* query,
    const void* key_cache,
    const void* value_cache,
    const void* selected_positions,
    const void* block_table,
    void* output,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream,
    const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions || !block_table ||
      !output || selected_count <= 0 || block_size <= 0 || block_table_len <= 0 ||
      query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads ||
      head_dim <= 0 || head_dim > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads)), dim3(threads),
      (threads + 4) * sizeof(float), stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(block_table), static_cast<float*>(output),
      selected_count, block_size, block_table_len, query_heads, kv_heads, head_dim,
      scale, static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_f32(
    const void* query,
    const void* key_cache,
    const void* value_cache,
    const void* selected_positions,
    const void* block_table,
    void* scores,
    void* coefficients,
    void* output,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream,
    const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions || !block_table ||
      !scores || !coefficients || !output || selected_count <= 0 || block_size <= 0 ||
      block_table_len <= 0 || query_heads <= 0 || kv_heads <= 0 ||
      query_heads % kv_heads || head_dim <= 0 || head_dim > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_ordered_scores_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(selected_count)),
      dim3(threads), threads * sizeof(float), stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(block_table), static_cast<float*>(scores),
      selected_count, block_size, block_table_len, query_heads, kv_heads,
      head_dim, scale);
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_ordered_coefficients_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads)), dim3(1), 0, stream,
      static_cast<float*>(scores), static_cast<float*>(coefficients), selected_count);
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_ordered_values_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads)), dim3(threads), 0, stream,
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(block_table), static_cast<const float*>(scores),
      static_cast<const float*>(coefficients), static_cast<float*>(output),
      selected_count, block_size, block_table_len, query_heads, kv_heads, head_dim,
      static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_v2_f32(
    const void* query,
    const void* key_cache,
    const void* value_cache,
    const void* selected_positions,
    const void* block_table,
    void* scores,
    void* coefficients,
    void* output,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream,
    const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions || !block_table ||
      !scores || !coefficients || !output || selected_count <= 0 || block_size <= 0 ||
      block_table_len <= 0 || query_heads <= 0 || kv_heads <= 0 ||
      query_heads % kv_heads || head_dim != 256 || selected_count > 4096) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  hipLaunchKernelGGL(
      (qsa_sparse_attention_paged_bf16_ordered_scores_v2_f32_kernel<false>),
      dim3(static_cast<uint32_t>(query_heads), 8), dim3(threads),
      static_cast<size_t>(selected_count) * sizeof(int), stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(block_table), static_cast<float*>(scores),
      selected_count, block_size, block_table_len, query_heads, kv_heads,
      head_dim, scale, nullptr);
  hipLaunchKernelGGL(
      (qsa_sparse_attention_paged_bf16_ordered_coefficients_v2_f32_kernel<false>),
      dim3(static_cast<uint32_t>(query_heads)), dim3(threads),
      static_cast<size_t>(3 * selected_count) * sizeof(float), stream,
      static_cast<float*>(scores), static_cast<float*>(coefficients), selected_count, nullptr);
  hipLaunchKernelGGL(
      (qsa_sparse_attention_paged_bf16_ordered_values_v2_f32_kernel<false>),
      dim3(static_cast<uint32_t>(query_heads)), dim3(threads),
      static_cast<size_t>(2 * selected_count) * sizeof(float)
          + static_cast<size_t>(selected_count) * sizeof(int),
      stream,
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(block_table), static_cast<const float*>(scores),
      static_cast<const float*>(coefficients), static_cast<float*>(output),
      selected_count, block_size, block_table_len, query_heads, kv_heads, head_dim,
      nullptr, static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

template <bool DENSE>
static int launch_ordered_c1_qsa(
    const float* query, const uint16_t* key_cache, const uint16_t* value_cache,
    const int64_t* positions, const int32_t* table, float* scores, float* coefficients,
    float* output, const std::conditional_t<DENSE, int64_t, int32_t>* counts,
    int64_t stride, int64_t table_len, int64_t query_heads, int64_t kv_heads,
    float scale, hipStream_t stream, const float* gate) {
  if (!query || !key_cache || !value_cache || (!DENSE && !positions) || !table || !scores ||
      !coefficients || !output || !counts || stride <= 0 || stride > 4096 ||
      table_len <= 0 || query_heads != 16 || kv_heads != 2) {
    return hipErrorInvalidValue;
  }
  constexpr int threads = 256;
  hipLaunchKernelGGL((qsa_sparse_attention_paged_bf16_ordered_scores_v2_f32_kernel<true, DENSE>),
      dim3(query_heads, 8), dim3(threads), stride * sizeof(int), stream,
      query, key_cache, positions, table, scores, stride, 256, table_len,
      query_heads, kv_heads, 256, scale, counts);
  if (const auto error = hipGetLastError(); error != hipSuccess) return error;
  hipLaunchKernelGGL((qsa_sparse_attention_paged_bf16_ordered_coefficients_v2_f32_kernel<true, DENSE>),
      dim3(query_heads), dim3(threads), 3 * stride * sizeof(float), stream,
      scores, coefficients, stride, counts);
  if (const auto error = hipGetLastError(); error != hipSuccess) return error;
  hipLaunchKernelGGL((qsa_sparse_attention_paged_bf16_ordered_c1_values_tile128_f32_kernel<DENSE>),
      dim3(query_heads, 2), dim3(128), stride * sizeof(int), stream,
      value_cache, positions, table, scores, coefficients, output, counts,
      static_cast<int>(stride), table_len, gate);
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32(
    const float* query, const uint16_t* key_cache, const uint16_t* value_cache,
    const int64_t* positions, const int32_t* table, float* scores, float* coefficients,
    float* output, const int32_t* counts, int64_t stride, int64_t table_len,
    int64_t query_heads, int64_t kv_heads, float scale, hipStream_t stream,
    const void* gate) {
  return launch_ordered_c1_qsa<false>(query, key_cache, value_cache, positions, table,
      scores, coefficients, output, counts, stride, table_len, query_heads, kv_heads,
      scale, stream, static_cast<const float*>(gate));
}

extern "C" int hipengine_qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32(
    const float* query, const uint16_t* key_cache, const uint16_t* value_cache,
    const int64_t*, const int32_t* table, float* scores, float* coefficients,
    float* output, const int64_t* live_counts, int64_t stride, int64_t table_len,
    int64_t query_heads, int64_t kv_heads, float scale, hipStream_t stream,
    const void* gate) {
  return launch_ordered_c1_qsa<true>(query, key_cache, value_cache, nullptr, table,
      scores, coefficients, output, live_counts, stride, table_len, query_heads, kv_heads,
      scale, stream, static_cast<const float*>(gate));
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32(
    const void* query,
    const void* key_cache,
    const void* value_cache,
    const void* selected_positions,
    const void* selected_counts,
    const void* block_tables,
    void* output,
    int64_t rows,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream,
    const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions ||
      !selected_counts || !block_tables || !output || rows <= 0 ||
      selected_stride <= 0 || block_size <= 0 || block_table_len <= 0 ||
      query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads ||
      head_dim <= 0 || head_dim > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_rows_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(rows)),
      dim3(threads), (threads + 4) * sizeof(float), stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(selected_counts),
      static_cast<const int32_t*>(block_tables), static_cast<float*>(output),
      rows, selected_stride, block_size, block_table_len, query_heads,
      kv_heads, head_dim, scale, static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_wave_rows_f32(
    const void* query, const void* key_cache, const void* value_cache,
    const void* selected_positions, const void* selected_counts,
    const void* block_tables, void* output,
    int64_t rows, int64_t selected_stride, int64_t block_size,
    int64_t block_table_len, int64_t query_heads, int64_t kv_heads,
    int64_t head_dim, float scale, hipStream_t stream, const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions ||
      !selected_counts || !block_tables || !output || rows <= 0 ||
      selected_stride <= 0 || block_size <= 0 || block_table_len <= 0 ||
      query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads || head_dim != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL((qsa_sparse_attention_h256_wave_rows_f32_kernel<false>),
      dim3(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(rows)),
      dim3(32), 0, stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(selected_counts),
      static_cast<const int32_t*>(block_tables), static_cast<float*>(output),
      rows, selected_stride, block_size, block_table_len, query_heads, kv_heads,
      scale, static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

template <int HEADS, bool SINGLE_EXP = false>
int launch_qsa_page256_heads(
    const void* query, const void* key_cache, const void* value_cache,
    const void* selected_positions, const void* selected_counts,
    const void* block_tables, void* output,
    int64_t rows, int64_t selected_stride, int64_t block_size,
    int64_t block_table_len, int64_t query_heads, int64_t kv_heads,
    int64_t head_dim, float scale, hipStream_t stream, const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions ||
      !selected_counts || !block_tables || !output || rows <= 0 ||
      selected_stride <= 0 || block_size != 256 || block_table_len <= 0 ||
      query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads || head_dim != 256 ||
      (query_heads/kv_heads)%HEADS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if constexpr (SINGLE_EXP) {
    if (rows < 1024 || selected_stride != 2051 || query_heads != 16 || kv_heads != 2)
      return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL((qsa_sparse_attention_h256_wave_rows_f32_kernel<true, HEADS, SINGLE_EXP>),
      dim3(static_cast<uint32_t>(query_heads/HEADS), static_cast<uint32_t>(rows)),
      dim3(32), 0, stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(selected_counts),
      static_cast<const int32_t*>(block_tables), static_cast<float*>(output),
      rows, selected_stride, block_size, block_table_len, query_heads, kv_heads,
      scale, static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

#define QSA_HEADS_ENTRY(NAME, HEADS) \
extern "C" int NAME(const void* q,const void* k,const void* v,const void* pos, \
    const void* counts,const void* tables,void* out,int64_t rows,int64_t stride, \
    int64_t block,int64_t table_len,int64_t qh,int64_t kh,int64_t dim,float scale, \
    hipStream_t s,const void* gate) { \
  return launch_qsa_page256_heads<HEADS>(q,k,v,pos,counts,tables,out,rows,stride,block,table_len,qh,kh,dim,scale,s,gate); \
}
QSA_HEADS_ENTRY(hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_page256_wave_rows_f32,1)
QSA_HEADS_ENTRY(hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32,2)
QSA_HEADS_ENTRY(hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_rows_f32,4)
#undef QSA_HEADS_ENTRY

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_single_exp_rows_f32(
    const void* q, const void* k, const void* v, const void* pos, const void* counts,
    const void* tables, void* out, int64_t rows, int64_t stride, int64_t block,
    int64_t table_len, int64_t qh, int64_t kh, int64_t dim, float scale, hipStream_t s,
    const void* gate) {
  return launch_qsa_page256_heads<4, true>(q, k, v, pos, counts, tables, out,
      rows, stride, block, table_len, qh, kh, dim, scale, s, gate);
}

__global__ void qsa_sparse_attention_paged_bf16_ordered_rows_scores_f32_kernel(
    const float* __restrict__ query,
    const uint16_t* __restrict__ key_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ block_tables,
    float* __restrict__ scores,
    int64_t rows,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale) {
  extern __shared__ float partial[];
  const int64_t row = blockIdx.z;
  const int64_t q_head = blockIdx.x;
  const int64_t selected_index = blockIdx.y;
  const int64_t dimension = threadIdx.x;
  const int64_t score_base = (row * query_heads + q_head) * selected_stride;
  if (row >= rows) return;
  const int64_t selected_count = selected_counts[row];
  if (selected_index < selected_count) {
    const int64_t kv_head = q_head / (query_heads / kv_heads);
    const int64_t position = selected_positions[row * selected_stride + selected_index];
    const int64_t logical_block = position / block_size;
    if (position < 0 || logical_block >= block_table_len) {
      if (dimension == 0) scores[score_base + selected_index] = NAN;
      return;
    }
    const int64_t physical_block = block_tables[row * block_table_len + logical_block];
    const int64_t token = physical_block * block_size + position % block_size;
    const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
    float product = 0.0f;
    if (dimension < head_dim) {
      product = query[(row * query_heads + q_head) * head_dim + dimension]
          * bf16_bits_to_float(key_cache[kv_offset + dimension]);
    }
    partial[dimension] = product;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (dimension < stride) partial[dimension] += partial[dimension + stride];
      __syncthreads();
    }
    if (dimension == 0) {
      scores[score_base + selected_index] = partial[0] * scale;
    }
  } else {
    if (dimension == 0) scores[score_base + selected_index] = NAN;
  }
}

__global__ void qsa_sparse_attention_paged_bf16_ordered_rows_coefficients_f32_kernel(
    float* __restrict__ scores,
    float* __restrict__ coefficients,
    int64_t rows,
    int64_t selected_stride,
    int64_t query_heads) {
  const int64_t q_head = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int64_t base = (row * query_heads + q_head) * selected_stride;
  const int64_t coefficient_plane = rows * query_heads * selected_stride;
  float maximum = -INFINITY;
  float denominator = 0.0f;
  for (int64_t selected_index = 0; selected_index < selected_stride; ++selected_index) {
    const float score = scores[base + selected_index];
    if (isnan(score)) {
      coefficients[base + selected_index] = 1.0f;
      coefficients[coefficient_plane + base + selected_index] = 0.0f;
      continue;
    }
    const float next_maximum = fmaxf(maximum, score);
    const float old_scale = isinf(maximum) ? 0.0f : expf(maximum - next_maximum);
    const float score_scale = expf(score - next_maximum);
    maximum = next_maximum;
    denominator = old_scale * denominator + score_scale;
    coefficients[base + selected_index] = old_scale;
    coefficients[coefficient_plane + base + selected_index] = score_scale;
  }
  scores[base] = denominator;
}

__global__ void qsa_sparse_attention_paged_bf16_ordered_rows_values_f32_kernel(
    const uint16_t* __restrict__ value_cache,
    const int64_t* __restrict__ selected_positions,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ block_tables,
    const float* __restrict__ scores,
    const float* __restrict__ coefficients,
    float* __restrict__ output,
    int64_t rows,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    const float* __restrict__ gate) {
  const int64_t row = blockIdx.y;
  const int64_t q_head = blockIdx.x;
  const int64_t dimension = threadIdx.x;
  if (row >= rows) return;
  const int64_t selected_count = selected_counts[row];
  if (dimension >= head_dim || selected_count <= 0 || selected_count > selected_stride) return;
  const int64_t kv_head = q_head / (query_heads / kv_heads);
  const int64_t base = (row * query_heads + q_head) * selected_stride;
  const int64_t coefficient_plane = rows * query_heads * selected_stride;
  float accumulator = 0.0f;
  for (int64_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const int64_t position = selected_positions[row * selected_stride + selected_index];
    const int64_t logical_block = position / block_size;
    if (position < 0 || logical_block >= block_table_len) continue;
    const int64_t physical_block = block_tables[row * block_table_len + logical_block];
    const int64_t token = physical_block * block_size + position % block_size;
    const int64_t kv_offset = (token * kv_heads + kv_head) * head_dim;
    accumulator = accumulator * coefficients[base + selected_index]
        + bf16_bits_to_float(value_cache[kv_offset + dimension])
        * coefficients[coefficient_plane + base + selected_index];
  }
  const int64_t index = (row * query_heads + q_head) * head_dim + dimension;
  output[index] = qsa_gate_context_epilogue(
      accumulator / fmaxf(scores[base], 1.0e-20f), gate, index);
}


extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_wave32_f32(
    const void* query,
    const void* key_cache,
    const void* value_cache,
    const void* selected_positions,
    const void* block_table,
    void* output,
    int64_t selected_count,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream,
    const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions || !block_table ||
      !output || selected_count <= 0 || block_size <= 0 || block_table_len <= 0 ||
      query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads || head_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_wave32_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads)), dim3(32), 0, stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(block_table), static_cast<float*>(output),
      selected_count, block_size, block_table_len, query_heads, kv_heads, scale,
      static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_rows_wave32_f32(
    const void* query,
    const void* key_cache,
    const void* value_cache,
    const void* selected_positions,
    const void* selected_counts,
    const void* block_tables,
    void* output,
    int64_t rows,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream,
    const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions || !selected_counts ||
      !block_tables || !output || rows <= 0 || selected_stride <= 0 || block_size <= 0 ||
      block_table_len <= 0 || query_heads <= 0 || kv_heads <= 0 ||
      query_heads % kv_heads || head_dim != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_rows_wave32_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(rows)),
      dim3(32), 0, stream, static_cast<const float*>(query),
      static_cast<const uint16_t*>(key_cache),
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(selected_counts),
      static_cast<const int32_t*>(block_tables), static_cast<float*>(output),
      rows, selected_stride, block_size, block_table_len, query_heads, kv_heads,
      scale, static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_scatter_index_keys_f32(
    const void* source,
    void* destination,
    const void* block_table,
    int64_t start_position,
    int64_t rows,
    int64_t block_size,
    int64_t index_dim,
    hipStream_t stream) {
  if (!source || !destination || !block_table || start_position < 0 ||
      rows <= 0 || block_size <= 0 || index_dim <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const int64_t elements = rows * index_dim;
  hipLaunchKernelGGL(
      qsa_scatter_index_keys_f32_kernel,
      dim3(static_cast<uint32_t>((elements + threads - 1) / threads)),
      dim3(threads), 0, stream,
      static_cast<const float*>(source), static_cast<float*>(destination),
      static_cast<const int32_t*>(block_table), start_position, rows,
      block_size, index_dim);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_publish_selection(
    int64_t* out, const int64_t* positions, int32_t* count,
    const int32_t* selected, int capacity, hipStream_t stream) {
  publish_selection<<<1, 256, 0, stream>>>(out, positions, count, selected, capacity);
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_qsa_scatter_index_key_device_position_f32(
    const void* source,
    void* destination,
    const void* block_table,
    const void* position,
    int64_t block_size,
    int64_t block_table_len,
    int64_t index_dim,
    hipStream_t stream) {
  if (!source || !destination || !block_table || !position ||
      block_size <= 0 || block_table_len <= 0 || index_dim <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  hipLaunchKernelGGL(
      qsa_scatter_index_key_device_position_f32_kernel,
      dim3(static_cast<uint32_t>((index_dim + threads - 1) / threads)),
      dim3(threads), 0, stream,
      static_cast<const float*>(source), static_cast<float*>(destination),
      static_cast<const int32_t*>(block_table),
      static_cast<const int64_t*>(position), block_size, block_table_len,
      index_dim);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_pool_norm_rope_f32(
    const void* raw_keys,
    const void* member_indices,
    const void* block_starts,
    const void* weight,
    void* output,
    int64_t blocks,
    int64_t ratio,
    int64_t index_dim,
    int64_t rotary_dim,
    float theta,
    float eps,
    hipStream_t stream,
    const int64_t* position) {
  if (!raw_keys || !member_indices || !block_starts || !weight || !output ||
      blocks <= 0 || ratio <= 0 || index_dim <= 0 || rotary_dim <= 0 ||
      rotary_dim > index_dim || (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(index_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      qsa_pool_norm_rope_f32_kernel,
      dim3(position ? 1u : static_cast<uint32_t>(blocks)), dim3(threads), shared, stream,
      static_cast<const float*>(raw_keys), static_cast<const int32_t*>(member_indices),
      static_cast<const int64_t*>(block_starts), static_cast<const float*>(weight),
      static_cast<float*>(output), ratio, index_dim, rotary_dim, theta, eps, position, blocks,
      static_cast<const int64_t*>(nullptr));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_pool_rows_f32(
    const void* raw_keys, const void* member_indices, const void* block_starts, const void* weight,
    void* output, const int64_t* positions, const int64_t* slots, int64_t rows, int64_t blocks,
    int64_t ratio, int64_t index_dim, int64_t rotary_dim, float theta, float eps, hipStream_t stream) {
  if (!raw_keys || !member_indices || !block_starts || !weight || !output || !positions || !slots ||
      rows <= 0 || blocks <= 0 || ratio <= 0 || index_dim <= 0 || rotary_dim <= 0 ||
      rotary_dim > index_dim || (rotary_dim & 1) || theta <= 0.0f) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  const size_t shared = static_cast<size_t>(index_dim + threads) * sizeof(float);
  hipLaunchKernelGGL(
      qsa_pool_norm_rope_f32_kernel, dim3(static_cast<uint32_t>(rows)), dim3(threads), shared, stream,
      static_cast<const float*>(raw_keys), static_cast<const int32_t*>(member_indices),
      static_cast<const int64_t*>(block_starts), static_cast<const float*>(weight),
      static_cast<float*>(output), ratio, index_dim, rotary_dim, theta, eps, positions, blocks, slots);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_score_slots_h4_d128_f32(
    const void* queries, const void* pooled_keys, void* scores, const int64_t* positions,
    const int64_t* slots, int64_t rows, int64_t blocks, int64_t slot_blocks, int64_t ratio,
    int64_t groups, hipStream_t stream) {
  if (!queries || !pooled_keys || !scores || !positions || !slots || rows <= 0 || blocks <= 0 ||
      blocks > slot_blocks || ratio <= 0 || groups <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t turns = (blocks + 7) / 8;
  hipLaunchKernelGGL(
      qsa_score_h4_d128_slots_f32_kernel,
      dim3(static_cast<uint32_t>(turns < groups ? turns : groups), static_cast<uint32_t>(rows)), dim3(32), 0, stream,
      static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
      static_cast<float*>(scores), positions, slots, blocks, slot_blocks, ratio);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_score_h4_d128_reg_f32(
    const void* queries,
    const void* pooled_keys,
    void* scores,
    int64_t query_count,
    int64_t blocks,
    hipStream_t stream) {
  if (!queries || !pooled_keys || !scores || query_count <= 0 ||
      query_count > 4 || blocks <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const uint32_t grid = static_cast<uint32_t>((blocks + 31) / 32);
  switch (query_count) {
    case 1:
      hipLaunchKernelGGL((qsa_score_h4_d128_reg_rows_f32_kernel<1>), dim3(grid), dim3(128), 0, stream,
          static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
          static_cast<float*>(scores), blocks);
      break;
    case 2:
      hipLaunchKernelGGL((qsa_score_h4_d128_reg_rows_f32_kernel<2>), dim3(grid), dim3(128), 0, stream,
          static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
          static_cast<float*>(scores), blocks);
      break;
    case 3:
      hipLaunchKernelGGL((qsa_score_h4_d128_reg_rows_f32_kernel<3>), dim3(grid), dim3(128), 0, stream,
          static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
          static_cast<float*>(scores), blocks);
      break;
    case 4:
      hipLaunchKernelGGL((qsa_score_h4_d128_reg_rows_f32_kernel<4>), dim3(grid), dim3(128), 0, stream,
          static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
          static_cast<float*>(scores), blocks);
      break;
    default:
      return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_score_f32(
    const void* queries,
    const void* pooled_keys,
    void* scores,
    int64_t query_count,
    int64_t blocks,
    int64_t heads,
    int64_t index_dim,
    hipStream_t stream) {
  if (!queries || !pooled_keys || !scores || query_count <= 0 || blocks <= 0 ||
      heads <= 0 || index_dim <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (heads == 4 && index_dim == 128 && query_count == 1) {
    hipLaunchKernelGGL(
        qsa_score_h4_d128_single_query_f32_kernel,
        dim3(static_cast<uint32_t>((blocks + 7) / 8)), dim3(32), 0, stream,
        static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
        static_cast<float*>(scores), blocks);
    return static_cast<int>(hipGetLastError());
  }
  if (heads == 4 && index_dim == 128 && query_count <= 4) {
    return hipengine_qwen4_exp_qsa_score_h4_d128_reg_f32(
        queries, pooled_keys, scores, query_count, blocks, stream);
  }
  if (heads == 4 && index_dim == 128 && query_count >= 16) {
    hipLaunchKernelGGL(
        qsa_score_h4_d128_tiled_f32_kernel,
        dim3(static_cast<uint32_t>((blocks + 15) / 16),
             static_cast<uint32_t>((query_count + 15) / 16)),
        dim3(256), 0, stream,
        static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
        static_cast<float*>(scores), query_count, blocks);
    return static_cast<int>(hipGetLastError());
  }
  if (heads == 4 && index_dim == 128) {
    // 5 to 15 queries, such as a draft check: up to four at a time.
    for (int64_t first = 0; first < query_count; first += 4) {
      const int64_t rows = query_count - first < 4 ? query_count - first : 4;
      const int status = hipengine_qwen4_exp_qsa_score_f32(
          static_cast<const float*>(queries) + first * heads * index_dim, pooled_keys,
          static_cast<float*>(scores) + first * blocks, rows, blocks, heads, index_dim, stream);
      if (status != 0) return status;
    }
    return 0;
  }
  constexpr int threads = 32;
  hipLaunchKernelGGL(
      qsa_score_f32_kernel,
      dim3(static_cast<uint32_t>(query_count * blocks)), dim3(threads), threads * sizeof(float), stream,
      static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
      static_cast<float*>(scores), blocks, heads, index_dim);
  return static_cast<int>(hipGetLastError());
}

// The pair-per-workgroup parent on every geometry, for parity tests.
extern "C" int hipengine_qwen4_exp_qsa_score_parent_f32(
    const void* queries,
    const void* pooled_keys,
    void* scores,
    int64_t query_count,
    int64_t blocks,
    int64_t heads,
    int64_t index_dim,
    hipStream_t stream) {
  if (!queries || !pooled_keys || !scores || query_count <= 0 || blocks <= 0 ||
      heads <= 0 || index_dim <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 32;
  hipLaunchKernelGGL(
      qsa_score_f32_kernel,
      dim3(static_cast<uint32_t>(query_count * blocks)), dim3(threads), threads * sizeof(float), stream,
      static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
      static_cast<float*>(scores), blocks, heads, index_dim);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_topk_expand_f32_i64(
    const void* scores,
    void* selected_positions,
    void* selected_count,
    int64_t blocks,
    int64_t query_position,
    int64_t ratio,
    int64_t budget,
    hipStream_t stream) {
  if (!scores || !selected_positions || !selected_count || blocks <= 0 ||
      query_position < 0 || ratio <= 0 || budget <= 0 || budget > blocks ||
      query_position + 1 < blocks * ratio ||
      query_position + 1 >= (blocks + 1) * ratio) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 1024;
  hipLaunchKernelGGL(
      qsa_topk_expand_f32_i64_kernel,
      dim3(1), dim3(threads), 0, stream,
      static_cast<const float*>(scores), nullptr,
      static_cast<int64_t*>(selected_positions),
      static_cast<int32_t*>(selected_count), 1, blocks,
      budget * ratio + ratio - 1, blocks, query_position, ratio, budget);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_topk_expand_rows_f32_i64(
    const void* scores,
    const void* query_positions,
    void* selected_positions,
    void* selected_counts,
    int64_t rows,
    int64_t score_stride,
    int64_t output_stride,
    int64_t ratio,
    int64_t budget,
    hipStream_t stream) {
  if (!scores || !query_positions || !selected_positions || !selected_counts ||
      rows <= 0 || score_stride < budget || ratio <= 0 || budget <= 0 ||
      output_stride < budget * ratio + ratio - 1) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 1024;
  hipLaunchKernelGGL(
      qsa_topk_expand_f32_i64_kernel,
      dim3(static_cast<uint32_t>(rows)), dim3(threads), 0, stream,
      static_cast<const float*>(scores),
      static_cast<const int64_t*>(query_positions),
      static_cast<int64_t*>(selected_positions),
      static_cast<int32_t*>(selected_counts), rows, score_stride, output_stride,
      0, 0, ratio, budget);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_select_blocks_f32_i64(
    const void* scores,
    const void* block_starts,
    const void* query_positions,
    void* selected_starts,
    void* selected_counts,
    int64_t query_count,
    int64_t blocks,
    int64_t ratio,
    int64_t budget,
    hipStream_t stream) {
  if (!scores || !block_starts || !query_positions || !selected_starts || !selected_counts ||
      query_count <= 0 || blocks <= 0 || ratio <= 0 || budget <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qsa_select_blocks_f32_i64_kernel,
      dim3(static_cast<uint32_t>(query_count)), dim3(1), 0, stream,
      static_cast<const float*>(scores), static_cast<const int64_t*>(block_starts),
      static_cast<const int64_t*>(query_positions), static_cast<int64_t*>(selected_starts),
      static_cast<int32_t*>(selected_counts), blocks, ratio, budget);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32(
    const void* query,
    const void* key_cache,
    const void* value_cache,
    const void* selected_positions,
    const void* selected_counts,
    const void* block_tables,
    void* scores,
    void* coefficients,
    void* output,
    int64_t rows,
    int64_t selected_stride,
    int64_t block_size,
    int64_t block_table_len,
    int64_t query_heads,
    int64_t kv_heads,
    int64_t head_dim,
    float scale,
    hipStream_t stream,
    const void* gate) {
  if (!query || !key_cache || !value_cache || !selected_positions ||
      !selected_counts || !block_tables || !scores || !coefficients || !output ||
      rows <= 0 || selected_stride <= 0 || block_size <= 0 || block_table_len <= 0 ||
      query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads ||
      head_dim <= 0 || head_dim > 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  if (rows <= 8 && selected_stride <= 4096 && block_size == 256 &&
      query_heads == 16 && kv_heads == 2 && head_dim == 256) {
    const auto* counts = static_cast<const int32_t*>(selected_counts);
    const auto* positions = static_cast<const int64_t*>(selected_positions);
    const auto* tables = static_cast<const int32_t*>(block_tables);
    auto* s = static_cast<float*>(scores);
    auto* c = static_cast<float*>(coefficients);
    hipLaunchKernelGGL((qsa_sparse_attention_paged_bf16_ordered_scores_v2_f32_kernel<true, false, true>),
        dim3(16, 8, rows), dim3(threads), selected_stride * sizeof(int), stream,
        static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
        positions, tables, s, selected_stride, block_size, block_table_len,
        query_heads, kv_heads, head_dim, scale, counts);
    if (const auto error = hipGetLastError(); error != hipSuccess) return error;
    hipLaunchKernelGGL((qsa_sparse_attention_paged_bf16_ordered_coefficients_v2_f32_kernel<true, false, true>),
        dim3(16, 1, rows), dim3(threads), 3 * selected_stride * sizeof(float), stream,
        s, c, selected_stride, counts);
    if (const auto error = hipGetLastError(); error != hipSuccess) return error;
    hipLaunchKernelGGL((qsa_sparse_attention_paged_bf16_ordered_c1_values_tile128_f32_kernel<false, true>),
        dim3(16, 2, rows), dim3(128), selected_stride * sizeof(int), stream,
        static_cast<const uint16_t*>(value_cache), positions, tables, s, c,
        static_cast<float*>(output), counts, selected_stride, block_table_len,
        static_cast<const float*>(gate));
    return hipGetLastError();
  }
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_ordered_rows_scores_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(selected_stride),
           static_cast<uint32_t>(rows)),
      dim3(threads), threads * sizeof(float), stream,
      static_cast<const float*>(query), static_cast<const uint16_t*>(key_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(selected_counts),
      static_cast<const int32_t*>(block_tables), static_cast<float*>(scores),
      rows, selected_stride, block_size, block_table_len, query_heads,
      kv_heads, head_dim, scale);
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_ordered_rows_coefficients_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(rows)), dim3(1), 0,
      stream, static_cast<float*>(scores), static_cast<float*>(coefficients),
      rows, selected_stride, query_heads);
  hipLaunchKernelGGL(
      qsa_sparse_attention_paged_bf16_ordered_rows_values_f32_kernel,
      dim3(static_cast<uint32_t>(query_heads), static_cast<uint32_t>(rows)),
      dim3(threads), 0, stream,
      static_cast<const uint16_t*>(value_cache),
      static_cast<const int64_t*>(selected_positions),
      static_cast<const int32_t*>(selected_counts),
      static_cast<const int32_t*>(block_tables), static_cast<const float*>(scores),
      static_cast<const float*>(coefficients), static_cast<float*>(output),
      rows, selected_stride, block_size, block_table_len, query_heads,
      kv_heads, head_dim, static_cast<const float*>(gate));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_score_rows_f32(
    const void* queries,
    const void* pooled_keys,
    void* scores,
    int64_t query_count,
    int64_t blocks,
    int64_t first_position,
    int64_t ratio,
    hipStream_t stream) {
  if (!queries || !pooled_keys || !scores || query_count <= 0 || blocks <= 0 ||
      ratio <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const uint32_t key_tiles = query_count <= 16
      ? static_cast<uint32_t>(std::min<int64_t>(1 + (blocks - 1) / 16, 65535)) : 1;
  hipLaunchKernelGGL(
      qsa_score_h4_d128_rows_f32_kernel,
      dim3(static_cast<uint32_t>((query_count + 15) / 16), key_tiles), dim3(256), 0, stream,
      static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
      static_cast<float*>(scores), query_count, blocks, first_position, ratio);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_score_rows_wmma_f16_f32(
    const void* queries,
    const void* pooled_keys,
    void* scores,
    int64_t query_count,
    int64_t blocks,
    int64_t first_position,
    int64_t ratio,
    hipStream_t stream) {
  if (!queries || !pooled_keys || !scores || query_count <= 0 || blocks <= 0 ||
      ratio <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t query_tiles = (query_count + 31) / 32;
  const int64_t key_tiles = (blocks + 15) / 16;
  int64_t grid_y = key_tiles;
  const int64_t wanted = (128 + query_tiles - 1) / query_tiles;
  if (wanted < grid_y) grid_y = wanted;
  if (grid_y < 1) grid_y = 1;
  if (grid_y > 65535) grid_y = 65535;
  if (query_tiles > 65535) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qsa_score_h4_d128_rows_wmma_f16_kernel,
      dim3(static_cast<uint32_t>(query_tiles), static_cast<uint32_t>(grid_y)),
      dim3(256), 0, stream,
      static_cast<const float*>(queries), static_cast<const float*>(pooled_keys),
      static_cast<float*>(scores), query_count, blocks, first_position, ratio);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_topk_mask_rows_f32(
    const void* scores,
    void* mask,
    int64_t rows,
    int64_t first_position,
    int64_t score_stride,
    int64_t mask_words,
    int64_t ratio,
    int64_t budget,
    hipStream_t stream) {
  if (!scores || !mask || rows <= 0 || first_position < 0 || ratio <= 0 ||
      budget <= 0 || score_stride < (first_position + rows) / ratio ||
      mask_words <= 0 || mask_words > kQsaMaskMaxWords) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qsa_topk_mask_rows_f32_kernel,
      dim3(static_cast<uint32_t>(rows)), dim3(256), 0, stream,
      static_cast<const float*>(scores), static_cast<uint32_t*>(mask),
      first_position, score_stride, static_cast<uint32_t>(mask_words), ratio,
      budget);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_qsa_gate_context_strided_f32(
    const void* context,
    const void* q_projected,
    void* output,
    void* output_f16,
    int64_t elements,
    int64_t head_dim,
    int64_t f16_width,
    int64_t f16_pad,
    hipStream_t stream) {
  if (!context || !q_projected || (!output && !output_f16) || elements <= 0 || (elements >> 2) > UINT32_MAX ||
      head_dim <= 0 || head_dim % 4 != 0 || elements % head_dim != 0 || f16_pad < 0 || f16_pad % 4 != 0 ||
      (f16_pad != 0 && (f16_width <= 0 || f16_width % 4 != 0)) ||
      ((reinterpret_cast<uintptr_t>(context) | reinterpret_cast<uintptr_t>(q_projected) |
        reinterpret_cast<uintptr_t>(output)) & 15) != 0 || (reinterpret_cast<uintptr_t>(output_f16) & 7) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int threads = 256;
  hipLaunchKernelGGL(
      qsa_gate_context_strided_f32_kernel,
      dim3(static_cast<uint32_t>((elements / 4 + threads - 1) / threads)), dim3(threads),
      0, stream, static_cast<const float*>(context),
      static_cast<const float*>(q_projected), static_cast<float*>(output),
      static_cast<_Float16*>(output_f16), elements, head_dim, f16_width, f16_pad);
  return static_cast<int>(hipGetLastError());
}
