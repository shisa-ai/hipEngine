// Ported from nano-vllm-amd/csrc/amd/qwen35_expert.hip @ 59195ed.
// W8A16 linear kernel bodies are preserved; wrappers are hipEngine C ABI.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>

namespace {

using half_t = _Float16;

typedef uint16_t w8_bf16x16_t __attribute__((ext_vector_type(16)));
typedef float w8_f32x8_t __attribute__((ext_vector_type(8)));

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

template <typename scalar_t>
__device__ inline float scalar_to_float_qwen35(scalar_t value) {
  return static_cast<float>(value);
}

__device__ inline void w8_load_bf16x8(const uint16_t* __restrict__ src, float out[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(src);
  out[0] = bf16_bits_to_float(static_cast<uint16_t>(v.x));
  out[1] = bf16_bits_to_float(static_cast<uint16_t>(v.x >> 16));
  out[2] = bf16_bits_to_float(static_cast<uint16_t>(v.y));
  out[3] = bf16_bits_to_float(static_cast<uint16_t>(v.y >> 16));
  out[4] = bf16_bits_to_float(static_cast<uint16_t>(v.z));
  out[5] = bf16_bits_to_float(static_cast<uint16_t>(v.z >> 16));
  out[6] = bf16_bits_to_float(static_cast<uint16_t>(v.w));
  out[7] = bf16_bits_to_float(static_cast<uint16_t>(v.w >> 16));
}

__device__ inline void w8_load_s8x8(const int8_t* __restrict__ src, float out[8]) {
  const uint2 v = *reinterpret_cast<const uint2*>(src);
  const uint32_t words[2] = {v.x, v.y};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t byte = (words[i >> 2] >> ((i & 3) * 8)) & 0xFFu;
    out[i] = static_cast<float>(static_cast<int>(static_cast<int8_t>(byte)));
  }
}

template <typename scalar_t>
struct w8_lowp_vec8_enabled {
  static constexpr bool value = false;
};

template <>
struct w8_lowp_vec8_enabled<hip_bfloat16> {
  static constexpr bool value = true;
};

__device__ inline float silu_f32(float value) {
  return value / (1.0f + expf(-value));
}

__global__ void shared_gate_sigmoid_fp32_kernel(
    const float* gate_logits,
    float* gate_values,
    int64_t tokens,
    int64_t gate_stride) {
  const int64_t token = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (token >= tokens) {
    return;
  }
  const int64_t offset = token * gate_stride;
  const float logit = gate_logits[offset];
  gate_values[offset] = 1.0f / (1.0f + expf(-logit));
}

// M12.2 fused multi-row variant: one block per vocab row, looping over all
// verifier rows so the weight row (5 KB at hidden_size=5120) streams from HBM
// only once per block and is L1-cached for the remaining verifier rows.  The
// stock ``w8a16_linear_kernel`` below uses grid ``(vocab, tokens)`` which
// re-streams the full weight matrix per verifier row; for B+1 = 4 rows this
// nearly quadruples weight HBM traffic vs the theoretical floor.  Verifier
// LM-head time dominates by 2.68 ms/pass at B=3 on gfx1100/W7900 (per the
// 2026-05-21 rocprof artifact) and L2 (4 MB) cannot retain the 780 MB matrix
// across verify-row streams.
__global__ void w8a16_linear_multi_row_kernel(
    const uint16_t* __restrict__ hidden_states,
    const int8_t* __restrict__ weight,
    const float* __restrict__ weight_scale,
    float* __restrict__ out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t out_features) {
  extern __shared__ float partial[];
  const int64_t vocab_row = static_cast<int64_t>(blockIdx.x);
  if (vocab_row >= out_features) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t weight_row_off = vocab_row * hidden_size;
  const float scale = weight_scale[vocab_row];
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t hidden_row = t * hidden_size;
    float acc = 0.0f;
    for (int64_t k = static_cast<int64_t>(tid) * 8; k + 7 < hidden_size; k += vec_stride) {
      const int64_t h_off = hidden_row + k;
      const int64_t w_off = weight_row_off + k;
      acc += bf16_bits_to_float(hidden_states[h_off + 0]) * static_cast<float>(static_cast<int>(weight[w_off + 0]));
      acc += bf16_bits_to_float(hidden_states[h_off + 1]) * static_cast<float>(static_cast<int>(weight[w_off + 1]));
      acc += bf16_bits_to_float(hidden_states[h_off + 2]) * static_cast<float>(static_cast<int>(weight[w_off + 2]));
      acc += bf16_bits_to_float(hidden_states[h_off + 3]) * static_cast<float>(static_cast<int>(weight[w_off + 3]));
      acc += bf16_bits_to_float(hidden_states[h_off + 4]) * static_cast<float>(static_cast<int>(weight[w_off + 4]));
      acc += bf16_bits_to_float(hidden_states[h_off + 5]) * static_cast<float>(static_cast<int>(weight[w_off + 5]));
      acc += bf16_bits_to_float(hidden_states[h_off + 6]) * static_cast<float>(static_cast<int>(weight[w_off + 6]));
      acc += bf16_bits_to_float(hidden_states[h_off + 7]) * static_cast<float>(static_cast<int>(weight[w_off + 7]));
    }
    for (int64_t k = (hidden_size & ~7) + tid; k < hidden_size; k += blockDim.x) {
      acc += bf16_bits_to_float(hidden_states[hidden_row + k]) *
          static_cast<float>(static_cast<int>(weight[weight_row_off + k]));
    }
    partial[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        partial[tid] += partial[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      out[t * out_features + vocab_row] = partial[0] * scale;
    }
    __syncthreads();
  }
}

__global__ void w8a16_linear_kernel(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    float* out,
    int64_t hidden_size,
    int64_t out_features) {
  extern __shared__ float partial[];
  const int64_t row = blockIdx.x;
  const int64_t token = blockIdx.y;
  if (row >= out_features) {
    return;
  }
  float acc = 0.0f;
  const int64_t hidden_row = token * hidden_size;
  const int64_t weight_row = row * hidden_size;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
    const int64_t h_off = hidden_row + k;
    const int64_t w_off = weight_row + k;
    acc += bf16_bits_to_float(hidden_states[h_off + 0]) * static_cast<float>(static_cast<int>(weight[w_off + 0]));
    acc += bf16_bits_to_float(hidden_states[h_off + 1]) * static_cast<float>(static_cast<int>(weight[w_off + 1]));
    acc += bf16_bits_to_float(hidden_states[h_off + 2]) * static_cast<float>(static_cast<int>(weight[w_off + 2]));
    acc += bf16_bits_to_float(hidden_states[h_off + 3]) * static_cast<float>(static_cast<int>(weight[w_off + 3]));
    acc += bf16_bits_to_float(hidden_states[h_off + 4]) * static_cast<float>(static_cast<int>(weight[w_off + 4]));
    acc += bf16_bits_to_float(hidden_states[h_off + 5]) * static_cast<float>(static_cast<int>(weight[w_off + 5]));
    acc += bf16_bits_to_float(hidden_states[h_off + 6]) * static_cast<float>(static_cast<int>(weight[w_off + 6]));
    acc += bf16_bits_to_float(hidden_states[h_off + 7]) * static_cast<float>(static_cast<int>(weight[w_off + 7]));
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x; k < hidden_size; k += blockDim.x) {
    acc += bf16_bits_to_float(hidden_states[hidden_row + k]) *
        static_cast<float>(static_cast<int>(weight[weight_row + k]));
  }
  partial[threadIdx.x] = acc;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[token * out_features + row] = partial[0] * weight_scale[row];
  }
}


__global__ void w8a16_linear_rowtile4_bf16_out_kernel(
    const uint16_t* __restrict__ hidden_states,
    const int8_t* __restrict__ weight,
    const float* __restrict__ weight_scale,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t hidden_size,
    int64_t out_features) {
  const int64_t row_out = blockIdx.x;
  if (row_out >= out_features) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t weight_row = row_out * hidden_size;
  const float scale = weight_scale[row_out];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  if ((hidden_size & 7) == 0) {
    for (int64_t k = static_cast<int64_t>(tid) * 8; k + 7 < hidden_size; k += vec_stride) {
      float wv[8];
      w8_load_s8x8(weight + weight_row + k, wv);
#pragma unroll
      for (int row = 0; row < 4; ++row) {
        if (row < rows) {
          const uint16_t* h = hidden_states + static_cast<int64_t>(row) * hidden_size + k;
          float hv[8];
          w8_load_bf16x8(h, hv);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[row] += hv[i] * wv[i];
        }
      }
    }
  } else {
    for (int64_t k = static_cast<int64_t>(tid) * 8; k + 7 < hidden_size; k += vec_stride) {
      const int8_t* w_ptr = weight + weight_row + k;
      const float w0 = static_cast<float>(static_cast<int>(w_ptr[0]));
      const float w1 = static_cast<float>(static_cast<int>(w_ptr[1]));
      const float w2 = static_cast<float>(static_cast<int>(w_ptr[2]));
      const float w3 = static_cast<float>(static_cast<int>(w_ptr[3]));
      const float w4 = static_cast<float>(static_cast<int>(w_ptr[4]));
      const float w5 = static_cast<float>(static_cast<int>(w_ptr[5]));
      const float w6 = static_cast<float>(static_cast<int>(w_ptr[6]));
      const float w7 = static_cast<float>(static_cast<int>(w_ptr[7]));
#pragma unroll
      for (int row = 0; row < 4; ++row) {
        if (row < rows) {
          const uint16_t* h = hidden_states + static_cast<int64_t>(row) * hidden_size + k;
          acc[row] += bf16_bits_to_float(h[0]) * w0;
          acc[row] += bf16_bits_to_float(h[1]) * w1;
          acc[row] += bf16_bits_to_float(h[2]) * w2;
          acc[row] += bf16_bits_to_float(h[3]) * w3;
          acc[row] += bf16_bits_to_float(h[4]) * w4;
          acc[row] += bf16_bits_to_float(h[5]) * w5;
          acc[row] += bf16_bits_to_float(h[6]) * w6;
          acc[row] += bf16_bits_to_float(h[7]) * w7;
        }
      }
    }
  }
  for (int64_t k = (hidden_size & ~7) + tid; k < hidden_size; k += blockDim.x) {
    const float w = static_cast<float>(static_cast<int>(weight[weight_row + k]));
#pragma unroll
    for (int row = 0; row < 4; ++row) {
      if (row < rows) {
        acc[row] += bf16_bits_to_float(
            hidden_states[static_cast<int64_t>(row) * hidden_size + k]) * w;
      }
    }
  }
  __shared__ float partial[4][128];
#pragma unroll
  for (int row = 0; row < 4; ++row) {
    partial[row][tid] = acc[row];
  }
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
#pragma unroll
      for (int row = 0; row < 4; ++row) {
        partial[row][tid] += partial[row][tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int row = 0; row < 4; ++row) {
      if (row < rows) {
        out[static_cast<int64_t>(row) * out_features + row_out] =
            float_to_bf16_bits(partial[row][0] * scale);
      }
    }
  }
}

template <int ROWS, bool EXACT_ROWS = false>
__global__ void w8a16_linear_rowtile_n_bf16_out_kernel(
    const uint16_t* __restrict__ hidden_states,
    const int8_t* __restrict__ weight,
    const float* __restrict__ weight_scale,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t hidden_size,
    int64_t out_features) {
  const int64_t row_out = blockIdx.x;
  if (row_out >= out_features) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t weight_row = row_out * hidden_size;
  const float scale = weight_scale[row_out];
  float acc[ROWS];
#pragma unroll
  for (int row = 0; row < ROWS; ++row) acc[row] = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  if ((hidden_size & 7) == 0) {
    for (int64_t k = static_cast<int64_t>(tid) * 8; k + 7 < hidden_size; k += vec_stride) {
      float wv[8];
      w8_load_s8x8(weight + weight_row + k, wv);
#pragma unroll
      for (int row = 0; row < ROWS; ++row) {
        if (EXACT_ROWS || row < rows) {
          const uint16_t* h = hidden_states + static_cast<int64_t>(row) * hidden_size + k;
          float hv[8];
          w8_load_bf16x8(h, hv);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[row] += hv[i] * wv[i];
        }
      }
    }
  } else {
    for (int64_t k = static_cast<int64_t>(tid) * 8; k + 7 < hidden_size; k += vec_stride) {
      const int8_t* w_ptr = weight + weight_row + k;
      const float w0 = static_cast<float>(static_cast<int>(w_ptr[0]));
      const float w1 = static_cast<float>(static_cast<int>(w_ptr[1]));
      const float w2 = static_cast<float>(static_cast<int>(w_ptr[2]));
      const float w3 = static_cast<float>(static_cast<int>(w_ptr[3]));
      const float w4 = static_cast<float>(static_cast<int>(w_ptr[4]));
      const float w5 = static_cast<float>(static_cast<int>(w_ptr[5]));
      const float w6 = static_cast<float>(static_cast<int>(w_ptr[6]));
      const float w7 = static_cast<float>(static_cast<int>(w_ptr[7]));
#pragma unroll
      for (int row = 0; row < ROWS; ++row) {
        if (EXACT_ROWS || row < rows) {
          const uint16_t* h = hidden_states + static_cast<int64_t>(row) * hidden_size + k;
          acc[row] += bf16_bits_to_float(h[0]) * w0;
          acc[row] += bf16_bits_to_float(h[1]) * w1;
          acc[row] += bf16_bits_to_float(h[2]) * w2;
          acc[row] += bf16_bits_to_float(h[3]) * w3;
          acc[row] += bf16_bits_to_float(h[4]) * w4;
          acc[row] += bf16_bits_to_float(h[5]) * w5;
          acc[row] += bf16_bits_to_float(h[6]) * w6;
          acc[row] += bf16_bits_to_float(h[7]) * w7;
        }
      }
    }
  }
  for (int64_t k = (hidden_size & ~7) + tid; k < hidden_size; k += blockDim.x) {
    const float w = static_cast<float>(static_cast<int>(weight[weight_row + k]));
#pragma unroll
    for (int row = 0; row < ROWS; ++row) {
      if (EXACT_ROWS || row < rows) {
        acc[row] += bf16_bits_to_float(
            hidden_states[static_cast<int64_t>(row) * hidden_size + k]) * w;
      }
    }
  }
  __shared__ float partial[ROWS][128];
#pragma unroll
  for (int row = 0; row < ROWS; ++row) {
    partial[row][tid] = acc[row];
  }
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
#pragma unroll
      for (int row = 0; row < ROWS; ++row) {
        partial[row][tid] += partial[row][tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int row = 0; row < ROWS; ++row) {
      if (EXACT_ROWS || row < rows) {
        out[static_cast<int64_t>(row) * out_features + row_out] =
            float_to_bf16_bits(partial[row][0] * scale);
      }
    }
  }
}

template <typename scalar_t>
__global__ void w8a16_linear_lowp_out_kernel(
    const scalar_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    scalar_t* out,
    int64_t hidden_size,
    int64_t out_features) {
  extern __shared__ float partial[];
  const int64_t row = blockIdx.x;
  const int64_t token = blockIdx.y;
  if (row >= out_features) {
    return;
  }
  float acc = 0.0f;
  const int64_t hidden_row = token * hidden_size;
  const int64_t weight_row = row * hidden_size;
  const int64_t vec_stride = blockDim.x * 8;
  if constexpr (w8_lowp_vec8_enabled<scalar_t>::value) {
    if ((hidden_size & 7) == 0) {
      for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
        float hv[8];
        float wv[8];
        w8_load_bf16x8(
            reinterpret_cast<const uint16_t*>(hidden_states + hidden_row + k), hv);
        w8_load_s8x8(weight + weight_row + k, wv);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += hv[i] * wv[i];
      }
    } else {
      for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
        const int64_t h_off = hidden_row + k;
        const int64_t w_off = weight_row + k;
        acc += scalar_to_float_qwen35(hidden_states[h_off + 0]) * static_cast<float>(static_cast<int>(weight[w_off + 0]));
        acc += scalar_to_float_qwen35(hidden_states[h_off + 1]) * static_cast<float>(static_cast<int>(weight[w_off + 1]));
        acc += scalar_to_float_qwen35(hidden_states[h_off + 2]) * static_cast<float>(static_cast<int>(weight[w_off + 2]));
        acc += scalar_to_float_qwen35(hidden_states[h_off + 3]) * static_cast<float>(static_cast<int>(weight[w_off + 3]));
        acc += scalar_to_float_qwen35(hidden_states[h_off + 4]) * static_cast<float>(static_cast<int>(weight[w_off + 4]));
        acc += scalar_to_float_qwen35(hidden_states[h_off + 5]) * static_cast<float>(static_cast<int>(weight[w_off + 5]));
        acc += scalar_to_float_qwen35(hidden_states[h_off + 6]) * static_cast<float>(static_cast<int>(weight[w_off + 6]));
        acc += scalar_to_float_qwen35(hidden_states[h_off + 7]) * static_cast<float>(static_cast<int>(weight[w_off + 7]));
      }
    }
  } else {
    for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
      const int64_t h_off = hidden_row + k;
      const int64_t w_off = weight_row + k;
      acc += scalar_to_float_qwen35(hidden_states[h_off + 0]) * static_cast<float>(static_cast<int>(weight[w_off + 0]));
      acc += scalar_to_float_qwen35(hidden_states[h_off + 1]) * static_cast<float>(static_cast<int>(weight[w_off + 1]));
      acc += scalar_to_float_qwen35(hidden_states[h_off + 2]) * static_cast<float>(static_cast<int>(weight[w_off + 2]));
      acc += scalar_to_float_qwen35(hidden_states[h_off + 3]) * static_cast<float>(static_cast<int>(weight[w_off + 3]));
      acc += scalar_to_float_qwen35(hidden_states[h_off + 4]) * static_cast<float>(static_cast<int>(weight[w_off + 4]));
      acc += scalar_to_float_qwen35(hidden_states[h_off + 5]) * static_cast<float>(static_cast<int>(weight[w_off + 5]));
      acc += scalar_to_float_qwen35(hidden_states[h_off + 6]) * static_cast<float>(static_cast<int>(weight[w_off + 6]));
      acc += scalar_to_float_qwen35(hidden_states[h_off + 7]) * static_cast<float>(static_cast<int>(weight[w_off + 7]));
    }
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x; k < hidden_size; k += blockDim.x) {
    acc += scalar_to_float_qwen35(hidden_states[hidden_row + k]) *
        static_cast<float>(static_cast<int>(weight[weight_row + k]));
  }
  partial[threadIdx.x] = acc;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[token * out_features + row] = static_cast<scalar_t>(partial[0] * weight_scale[row]);
  }
}


__global__ void w8a16_shared_gate_up_silu_fp16_kernel(
    const half_t* hidden_states,
    const int8_t* gate_up_weight,
    const float* gate_up_scale,
    half_t* out,
    int64_t hidden_size,
    int64_t intermediate_size) {
  extern __shared__ float partial[];
  float* gate_partials[4] = {partial, partial + blockDim.x, partial + 2 * blockDim.x, partial + 3 * blockDim.x};
  float* up_partials[4] = {
      partial + 4 * blockDim.x,
      partial + 5 * blockDim.x,
      partial + 6 * blockDim.x,
      partial + 7 * blockDim.x,
  };
  const int64_t j_base = static_cast<int64_t>(blockIdx.x) * 4;
  const int64_t token = blockIdx.y;
  if (j_base >= intermediate_size) {
    return;
  }

  bool active[4];
  int64_t gate_rows[4];
  int64_t up_rows[4];
  float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float up_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int64_t j = j_base + slot;
    active[slot] = j < intermediate_size;
    gate_rows[slot] = j * hidden_size;
    up_rows[slot] = (j + intermediate_size) * hidden_size;
  }

  const int64_t hidden_row = token * hidden_size;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
    const int64_t h_off = hidden_row + k;
    const float x0 = static_cast<float>(hidden_states[h_off + 0]);
    const float x1 = static_cast<float>(hidden_states[h_off + 1]);
    const float x2 = static_cast<float>(hidden_states[h_off + 2]);
    const float x3 = static_cast<float>(hidden_states[h_off + 3]);
    const float x4 = static_cast<float>(hidden_states[h_off + 4]);
    const float x5 = static_cast<float>(hidden_states[h_off + 5]);
    const float x6 = static_cast<float>(hidden_states[h_off + 6]);
    const float x7 = static_cast<float>(hidden_states[h_off + 7]);
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      if (active[slot]) {
        const int64_t g_off = gate_rows[slot] + k;
        const int64_t u_off = up_rows[slot] + k;
        gate_acc[slot] += x0 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 0]));
        gate_acc[slot] += x1 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 1]));
        gate_acc[slot] += x2 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 2]));
        gate_acc[slot] += x3 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 3]));
        gate_acc[slot] += x4 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 4]));
        gate_acc[slot] += x5 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 5]));
        gate_acc[slot] += x6 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 6]));
        gate_acc[slot] += x7 * static_cast<float>(static_cast<int>(gate_up_weight[g_off + 7]));
        up_acc[slot] += x0 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 0]));
        up_acc[slot] += x1 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 1]));
        up_acc[slot] += x2 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 2]));
        up_acc[slot] += x3 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 3]));
        up_acc[slot] += x4 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 4]));
        up_acc[slot] += x5 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 5]));
        up_acc[slot] += x6 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 6]));
        up_acc[slot] += x7 * static_cast<float>(static_cast<int>(gate_up_weight[u_off + 7]));
      }
    }
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x; k < hidden_size; k += blockDim.x) {
    const float x = static_cast<float>(hidden_states[hidden_row + k]);
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      if (active[slot]) {
        gate_acc[slot] += x * static_cast<float>(static_cast<int>(gate_up_weight[gate_rows[slot] + k]));
        up_acc[slot] += x * static_cast<float>(static_cast<int>(gate_up_weight[up_rows[slot] + k]));
      }
    }
  }
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    gate_partials[slot][threadIdx.x] = gate_acc[slot];
    up_partials[slot][threadIdx.x] = up_acc[slot];
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        gate_partials[slot][threadIdx.x] += gate_partials[slot][threadIdx.x + stride];
        up_partials[slot][threadIdx.x] += up_partials[slot][threadIdx.x + stride];
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const int64_t out_offset = token * intermediate_size;
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      if (active[slot]) {
        const int64_t j = j_base + slot;
        const half_t gate_lowp = static_cast<half_t>(gate_partials[slot][0] * gate_up_scale[j]);
        const half_t up_lowp = static_cast<half_t>(up_partials[slot][0] * gate_up_scale[intermediate_size + j]);
        const float gate = static_cast<float>(gate_lowp);
        const float up = static_cast<float>(up_lowp);
        out[out_offset + j] = static_cast<half_t>(silu_f32(gate) * up);
      }
    }
  }
}


template <int TOKEN_TILE>
__global__ void w8a16_shared_gate_up_silu_fp16_token_tiled_kernel(
    const half_t* hidden_states,
    const int8_t* gate_up_weight,
    const float* gate_up_scale,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size) {
  extern __shared__ float partial[];
  const int64_t j_base = static_cast<int64_t>(blockIdx.x) * 4;
  const int64_t token_base = static_cast<int64_t>(blockIdx.y) * TOKEN_TILE;
  if (j_base >= intermediate_size || token_base >= tokens) {
    return;
  }

  bool active_slot[4];
  int64_t gate_rows[4];
  int64_t up_rows[4];
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int64_t j = j_base + slot;
    active_slot[slot] = j < intermediate_size;
    gate_rows[slot] = j * hidden_size;
    up_rows[slot] = (j + intermediate_size) * hidden_size;
  }

  bool active_token[TOKEN_TILE];
#pragma unroll
  for (int t = 0; t < TOKEN_TILE; ++t) {
    active_token[t] = token_base + t < tokens;
  }

  float gate_acc[TOKEN_TILE][4];
  float up_acc[TOKEN_TILE][4];
#pragma unroll
  for (int t = 0; t < TOKEN_TILE; ++t) {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      gate_acc[t][slot] = 0.0f;
      up_acc[t][slot] = 0.0f;
    }
  }

  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      if (active_slot[slot]) {
        const int64_t g_off = gate_rows[slot] + k;
        const int64_t u_off = up_rows[slot] + k;
        const float wg0 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 0]));
        const float wg1 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 1]));
        const float wg2 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 2]));
        const float wg3 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 3]));
        const float wg4 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 4]));
        const float wg5 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 5]));
        const float wg6 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 6]));
        const float wg7 = static_cast<float>(static_cast<int>(gate_up_weight[g_off + 7]));
        const float wu0 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 0]));
        const float wu1 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 1]));
        const float wu2 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 2]));
        const float wu3 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 3]));
        const float wu4 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 4]));
        const float wu5 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 5]));
        const float wu6 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 6]));
        const float wu7 = static_cast<float>(static_cast<int>(gate_up_weight[u_off + 7]));
#pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
          if (active_token[t]) {
            const int64_t h_off = (token_base + t) * hidden_size + k;
            const float x0 = static_cast<float>(hidden_states[h_off + 0]);
            const float x1 = static_cast<float>(hidden_states[h_off + 1]);
            const float x2 = static_cast<float>(hidden_states[h_off + 2]);
            const float x3 = static_cast<float>(hidden_states[h_off + 3]);
            const float x4 = static_cast<float>(hidden_states[h_off + 4]);
            const float x5 = static_cast<float>(hidden_states[h_off + 5]);
            const float x6 = static_cast<float>(hidden_states[h_off + 6]);
            const float x7 = static_cast<float>(hidden_states[h_off + 7]);
            gate_acc[t][slot] += x0 * wg0;
            gate_acc[t][slot] += x1 * wg1;
            gate_acc[t][slot] += x2 * wg2;
            gate_acc[t][slot] += x3 * wg3;
            gate_acc[t][slot] += x4 * wg4;
            gate_acc[t][slot] += x5 * wg5;
            gate_acc[t][slot] += x6 * wg6;
            gate_acc[t][slot] += x7 * wg7;
            up_acc[t][slot] += x0 * wu0;
            up_acc[t][slot] += x1 * wu1;
            up_acc[t][slot] += x2 * wu2;
            up_acc[t][slot] += x3 * wu3;
            up_acc[t][slot] += x4 * wu4;
            up_acc[t][slot] += x5 * wu5;
            up_acc[t][slot] += x6 * wu6;
            up_acc[t][slot] += x7 * wu7;
          }
        }
      }
    }
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x; k < hidden_size; k += blockDim.x) {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      if (active_slot[slot]) {
        const float wg = static_cast<float>(static_cast<int>(gate_up_weight[gate_rows[slot] + k]));
        const float wu = static_cast<float>(static_cast<int>(gate_up_weight[up_rows[slot] + k]));
#pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
          if (active_token[t]) {
            const float x = static_cast<float>(hidden_states[(token_base + t) * hidden_size + k]);
            gate_acc[t][slot] += x * wg;
            up_acc[t][slot] += x * wu;
          }
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < TOKEN_TILE; ++t) {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      partial[(t * 8 + slot) * blockDim.x + threadIdx.x] = gate_acc[t][slot];
      partial[(t * 8 + 4 + slot) * blockDim.x + threadIdx.x] = up_acc[t][slot];
    }
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int t = 0; t < TOKEN_TILE; ++t) {
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
          partial[(t * 8 + slot) * blockDim.x + threadIdx.x] +=
              partial[(t * 8 + slot) * blockDim.x + threadIdx.x + stride];
          partial[(t * 8 + 4 + slot) * blockDim.x + threadIdx.x] +=
              partial[(t * 8 + 4 + slot) * blockDim.x + threadIdx.x + stride];
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
#pragma unroll
    for (int t = 0; t < TOKEN_TILE; ++t) {
      if (active_token[t]) {
        const int64_t out_offset = (token_base + t) * intermediate_size;
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
          if (active_slot[slot]) {
            const int64_t j = j_base + slot;
            const float gate_accum = partial[(t * 8 + slot) * blockDim.x] * gate_up_scale[j];
            const float up_accum = partial[(t * 8 + 4 + slot) * blockDim.x] * gate_up_scale[intermediate_size + j];
            const half_t gate_lowp = static_cast<half_t>(gate_accum);
            const half_t up_lowp = static_cast<half_t>(up_accum);
            const float gate = static_cast<float>(gate_lowp);
            const float up = static_cast<float>(up_lowp);
            out[out_offset + j] = static_cast<half_t>(silu_f32(gate) * up);
          }
        }
      }
    }
  }
}


__global__ void w8a16_shared_down_combine_residual_fp16_kernel(
    const half_t* shared_intermediate,
    const int8_t* down_weight,
    const float* down_scale,
    const half_t* selected,
    const float* shared_gate,
    const half_t* residual,
    half_t* out,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t gate_stride) {
  extern __shared__ float partial[];
  float* partials[8] = {
      partial,
      partial + blockDim.x,
      partial + 2 * blockDim.x,
      partial + 3 * blockDim.x,
      partial + 4 * blockDim.x,
      partial + 5 * blockDim.x,
      partial + 6 * blockDim.x,
      partial + 7 * blockDim.x,
  };
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 8;
  const int64_t token = blockIdx.y;
  if (row_base >= hidden_size) {
    return;
  }

  bool active[8];
  int64_t down_rows[8];
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const int64_t row = row_base + slot;
    active[slot] = row < hidden_size;
    down_rows[slot] = row * intermediate_size;
  }

  const int64_t mid_offset = token * intermediate_size;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t j = threadIdx.x * 8; j + 7 < intermediate_size; j += vec_stride) {
    const int64_t m_off = mid_offset + j;
    const float m0 = static_cast<float>(shared_intermediate[m_off + 0]);
    const float m1 = static_cast<float>(shared_intermediate[m_off + 1]);
    const float m2 = static_cast<float>(shared_intermediate[m_off + 2]);
    const float m3 = static_cast<float>(shared_intermediate[m_off + 3]);
    const float m4 = static_cast<float>(shared_intermediate[m_off + 4]);
    const float m5 = static_cast<float>(shared_intermediate[m_off + 5]);
    const float m6 = static_cast<float>(shared_intermediate[m_off + 6]);
    const float m7 = static_cast<float>(shared_intermediate[m_off + 7]);
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      if (active[slot]) {
        const int64_t w_off = down_rows[slot] + j;
        acc[slot] += m0 * static_cast<float>(static_cast<int>(down_weight[w_off + 0]));
        acc[slot] += m1 * static_cast<float>(static_cast<int>(down_weight[w_off + 1]));
        acc[slot] += m2 * static_cast<float>(static_cast<int>(down_weight[w_off + 2]));
        acc[slot] += m3 * static_cast<float>(static_cast<int>(down_weight[w_off + 3]));
        acc[slot] += m4 * static_cast<float>(static_cast<int>(down_weight[w_off + 4]));
        acc[slot] += m5 * static_cast<float>(static_cast<int>(down_weight[w_off + 5]));
        acc[slot] += m6 * static_cast<float>(static_cast<int>(down_weight[w_off + 6]));
        acc[slot] += m7 * static_cast<float>(static_cast<int>(down_weight[w_off + 7]));
      }
    }
  }
  for (int64_t j = (intermediate_size & ~7) + threadIdx.x; j < intermediate_size; j += blockDim.x) {
    const float mid = static_cast<float>(shared_intermediate[mid_offset + j]);
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      if (active[slot]) {
        acc[slot] += mid * static_cast<float>(static_cast<int>(down_weight[down_rows[slot] + j]));
      }
    }
  }
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    partials[slot][threadIdx.x] = acc[slot];
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int slot = 0; slot < 8; ++slot) {
        partials[slot][threadIdx.x] += partials[slot][threadIdx.x + stride];
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float gate = shared_gate[token * gate_stride];
    const int64_t out_offset = token * hidden_size;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      if (active[slot]) {
        const int64_t row = row_base + slot;
        const int64_t idx = out_offset + row;
        const half_t shared_lowp = static_cast<half_t>(partials[slot][0] * down_scale[row]);
        const float value = static_cast<float>(residual[idx]) + static_cast<float>(selected[idx]) + gate * static_cast<float>(shared_lowp);
        out[idx] = static_cast<half_t>(value);
      }
    }
  }
}


template <int TOKEN_TILE>
__global__ void w8a16_shared_down_combine_residual_fp16_token_tiled_kernel(
    const half_t* shared_intermediate,
    const int8_t* down_weight,
    const float* down_scale,
    const half_t* selected,
    const float* shared_gate,
    const half_t* residual,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t gate_stride) {
  extern __shared__ float partial[];
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 8;
  const int64_t token_base = static_cast<int64_t>(blockIdx.y) * TOKEN_TILE;
  if (row_base >= hidden_size || token_base >= tokens) {
    return;
  }

  bool active_row[8];
  int64_t down_rows[8];
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const int64_t row = row_base + slot;
    active_row[slot] = row < hidden_size;
    down_rows[slot] = row * intermediate_size;
  }

  bool active_token[TOKEN_TILE];
#pragma unroll
  for (int t = 0; t < TOKEN_TILE; ++t) {
    active_token[t] = token_base + t < tokens;
  }

  float acc[TOKEN_TILE][8];
#pragma unroll
  for (int t = 0; t < TOKEN_TILE; ++t) {
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      acc[t][slot] = 0.0f;
    }
  }

  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t j = threadIdx.x * 8; j + 7 < intermediate_size; j += vec_stride) {
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      if (active_row[slot]) {
        const int64_t w_off = down_rows[slot] + j;
        const float w0 = static_cast<float>(static_cast<int>(down_weight[w_off + 0]));
        const float w1 = static_cast<float>(static_cast<int>(down_weight[w_off + 1]));
        const float w2 = static_cast<float>(static_cast<int>(down_weight[w_off + 2]));
        const float w3 = static_cast<float>(static_cast<int>(down_weight[w_off + 3]));
        const float w4 = static_cast<float>(static_cast<int>(down_weight[w_off + 4]));
        const float w5 = static_cast<float>(static_cast<int>(down_weight[w_off + 5]));
        const float w6 = static_cast<float>(static_cast<int>(down_weight[w_off + 6]));
        const float w7 = static_cast<float>(static_cast<int>(down_weight[w_off + 7]));
#pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
          if (active_token[t]) {
            const int64_t m_off = (token_base + t) * intermediate_size + j;
            const float m0 = static_cast<float>(shared_intermediate[m_off + 0]);
            const float m1 = static_cast<float>(shared_intermediate[m_off + 1]);
            const float m2 = static_cast<float>(shared_intermediate[m_off + 2]);
            const float m3 = static_cast<float>(shared_intermediate[m_off + 3]);
            const float m4 = static_cast<float>(shared_intermediate[m_off + 4]);
            const float m5 = static_cast<float>(shared_intermediate[m_off + 5]);
            const float m6 = static_cast<float>(shared_intermediate[m_off + 6]);
            const float m7 = static_cast<float>(shared_intermediate[m_off + 7]);
            acc[t][slot] += m0 * w0;
            acc[t][slot] += m1 * w1;
            acc[t][slot] += m2 * w2;
            acc[t][slot] += m3 * w3;
            acc[t][slot] += m4 * w4;
            acc[t][slot] += m5 * w5;
            acc[t][slot] += m6 * w6;
            acc[t][slot] += m7 * w7;
          }
        }
      }
    }
  }
  for (int64_t j = (intermediate_size & ~7) + threadIdx.x; j < intermediate_size; j += blockDim.x) {
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      if (active_row[slot]) {
        const float w = static_cast<float>(static_cast<int>(down_weight[down_rows[slot] + j]));
#pragma unroll
        for (int t = 0; t < TOKEN_TILE; ++t) {
          if (active_token[t]) {
            const float mid = static_cast<float>(shared_intermediate[(token_base + t) * intermediate_size + j]);
            acc[t][slot] += mid * w;
          }
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < TOKEN_TILE; ++t) {
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      partial[(t * 8 + slot) * blockDim.x + threadIdx.x] = acc[t][slot];
    }
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int t = 0; t < TOKEN_TILE; ++t) {
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
          partial[(t * 8 + slot) * blockDim.x + threadIdx.x] +=
              partial[(t * 8 + slot) * blockDim.x + threadIdx.x + stride];
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
#pragma unroll
    for (int t = 0; t < TOKEN_TILE; ++t) {
      if (active_token[t]) {
        const int64_t token = token_base + t;
        const float gate = shared_gate[token * gate_stride];
        const int64_t out_offset = token * hidden_size;
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
          if (active_row[slot]) {
            const int64_t row = row_base + slot;
            const int64_t idx = out_offset + row;
            const half_t shared_lowp = static_cast<half_t>(partial[(t * 8 + slot) * blockDim.x] * down_scale[row]);
            const float value = static_cast<float>(residual[idx]) + static_cast<float>(selected[idx]) + gate * static_cast<float>(shared_lowp);
            out[idx] = static_cast<half_t>(value);
          }
        }
      }
    }
  }
}


__global__ void w8a16_linear_f32_kernel(
    const float* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    float* out,
    int64_t hidden_size,
    int64_t out_features) {
  extern __shared__ float partial[];
  const int64_t row = blockIdx.x;
  const int64_t token = blockIdx.y;
  if (row >= out_features) {
    return;
  }
  float acc = 0.0f;
  const int64_t hidden_row = token * hidden_size;
  const int64_t weight_row = row * hidden_size;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
    const int64_t h_off = hidden_row + k;
    const int64_t w_off = weight_row + k;
    acc += hidden_states[h_off + 0] * static_cast<float>(static_cast<int>(weight[w_off + 0]));
    acc += hidden_states[h_off + 1] * static_cast<float>(static_cast<int>(weight[w_off + 1]));
    acc += hidden_states[h_off + 2] * static_cast<float>(static_cast<int>(weight[w_off + 2]));
    acc += hidden_states[h_off + 3] * static_cast<float>(static_cast<int>(weight[w_off + 3]));
    acc += hidden_states[h_off + 4] * static_cast<float>(static_cast<int>(weight[w_off + 4]));
    acc += hidden_states[h_off + 5] * static_cast<float>(static_cast<int>(weight[w_off + 5]));
    acc += hidden_states[h_off + 6] * static_cast<float>(static_cast<int>(weight[w_off + 6]));
    acc += hidden_states[h_off + 7] * static_cast<float>(static_cast<int>(weight[w_off + 7]));
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x; k < hidden_size; k += blockDim.x) {
    acc += hidden_states[hidden_row + k] * static_cast<float>(static_cast<int>(weight[weight_row + k]));
  }
  partial[threadIdx.x] = acc;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[token * out_features + row] = partial[0] * weight_scale[row];
  }
}


bool valid_threads(int64_t threads) {
  return threads == 64 || threads == 128 || threads == 256 || threads == 512;
}


__device__ inline uint32_t w8_bf16_pair_bits(uint32_t word, int byte0, int byte1, float scale) {
  const int q0 = static_cast<int>(static_cast<int8_t>((word >> (8 * byte0)) & 0xFFu));
  const int q1 = static_cast<int>(static_cast<int8_t>((word >> (8 * byte1)) & 0xFFu));
  const uint32_t b0 = float_to_bf16_bits(static_cast<float>(q0) * scale);
  const uint32_t b1 = float_to_bf16_bits(static_cast<float>(q1) * scale);
  return b0 | (b1 << 16);
}

// W8A16 prefill WMMA: 128 token rows x 64 output columns per block, four
// waves, eight BF16 WMMA accumulators per wave. Weights are staged as int8
// and dequantized to BF16 shared tiles; this halves weight HBM traffic while
// keeping the exact per-output-channel symmetric W8 contract.
__launch_bounds__(128, 2)
__global__ void w8a16_prefill_wmma128_bf16_out_kernel(
    const uint16_t* __restrict__ hidden_states,
    const int8_t* __restrict__ weight,
    const float* __restrict__ weight_scale,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int kTileRows = 128;
  constexpr int kTileCols = 64;
  constexpr int kTileK = 32;
  constexpr int kStride = kTileK + 8;
  __shared__ __align__(16) uint16_t sX[kTileRows][kStride];
  __shared__ __align__(16) uint16_t sW[kTileCols][kStride];
  const int tid = threadIdx.x;
  const int lane = tid & 15;
  const int half_id = (tid >> 4) & 1;
  const int m0 = static_cast<int>(blockIdx.y) * kTileRows;
  const int n0 = static_cast<int>(blockIdx.x) * kTileCols;
  const int wm = (tid >> 6) * 64;
  const int wn = ((tid >> 5) & 1) * 32;
  const int xrow = m0 + tid;
  const int wcol = n0 + (tid >> 1);
  const int whalf = (tid & 1) * 16;
  const bool xvalid = xrow < rows;
  const bool wvalid = wcol < out_features;
  const float wscale = wvalid ? weight_scale[wcol] : 0.0f;

  w8_f32x8_t acc[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = w8_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
  }

  const uint4 zero4 = uint4{0u, 0u, 0u, 0u};
  for (int base = 0; base < in_features; base += kTileK) {
    __syncthreads();
    if (xvalid) {
      const uint16_t* src = hidden_states + static_cast<int64_t>(xrow) * in_features + base;
      *reinterpret_cast<uint4*>(&sX[tid][0]) = *reinterpret_cast<const uint4*>(src);
      *reinterpret_cast<uint4*>(&sX[tid][8]) = *reinterpret_cast<const uint4*>(src + 8);
      *reinterpret_cast<uint4*>(&sX[tid][16]) = *reinterpret_cast<const uint4*>(src + 16);
      *reinterpret_cast<uint4*>(&sX[tid][24]) = *reinterpret_cast<const uint4*>(src + 24);
    } else {
      *reinterpret_cast<uint4*>(&sX[tid][0]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][8]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][16]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][24]) = zero4;
    }
    if (wvalid) {
      const int8_t* src = weight + static_cast<int64_t>(wcol) * in_features + base + whalf;
      const uint4 qv = *reinterpret_cast<const uint4*>(src);
      uint4 p0;
      p0.x = w8_bf16_pair_bits(qv.x, 0, 1, wscale);
      p0.y = w8_bf16_pair_bits(qv.x, 2, 3, wscale);
      p0.z = w8_bf16_pair_bits(qv.y, 0, 1, wscale);
      p0.w = w8_bf16_pair_bits(qv.y, 2, 3, wscale);
      uint4 p1;
      p1.x = w8_bf16_pair_bits(qv.z, 0, 1, wscale);
      p1.y = w8_bf16_pair_bits(qv.z, 2, 3, wscale);
      p1.z = w8_bf16_pair_bits(qv.w, 0, 1, wscale);
      p1.w = w8_bf16_pair_bits(qv.w, 2, 3, wscale);
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf]) = p0;
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf + 8]) = p1;
    } else {
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf]) = zero4;
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf + 8]) = zero4;
    }
    __syncthreads();
#pragma unroll
    for (int offset = 0; offset < kTileK; offset += 16) {
      w8_bf16x16_t a[2];
      w8_bf16x16_t b[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        __builtin_memcpy(
            &a[j], &sW[wn + j * 16 + lane][offset], sizeof(w8_bf16x16_t));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_memcpy(
            &b[i], &sX[wm + i * 16 + lane][offset], sizeof(w8_bf16x16_t));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a[j], b[i], acc[i][j]);
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = m0 + wm + i * 16 + lane;
    if (row >= rows) continue;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const int col = n0 + wn + j * 16 + v * 2 + half_id;
        if (col < out_features) {
          out[static_cast<int64_t>(row) * out_features + col] =
              float_to_bf16_bits(acc[i][j][v]);
        }
      }
    }
  }
}

// W8A16 prefill WMMA 256x64 tile: 256 threads (8 waves), 32-wide K tile.
// The 256-row tile halves weight traffic versus the 128-row tile; the
// epilogue reuses the activation staging buffer for coalesced 16-byte stores.
__launch_bounds__(256, 2)
__global__ void w8a16_prefill_wmma256x64_bf16_out_kernel(
    const uint16_t* __restrict__ hidden_states,
    const int8_t* __restrict__ weight,
    const float* __restrict__ weight_scale,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int kTileRows = 256;
  constexpr int kTileCols = 64;
  constexpr int kTileK = 32;
  constexpr int kStride = kTileK + 8;
  __shared__ __align__(16) uint16_t sX[kTileRows][kStride];
  __shared__ __align__(16) uint16_t sW[kTileCols][kStride];
  const int tid = threadIdx.x;
  const int lane = tid & 15;
  const int half_id = (tid >> 4) & 1;
  const int m0 = static_cast<int>(blockIdx.y) * kTileRows;
  const int n0 = static_cast<int>(blockIdx.x) * kTileCols;
  const int wave = tid >> 5;
  const int wm = (wave >> 1) * 64;
  const int wn = (wave & 1) * 32;
  const int xrow = m0 + tid;
  const int wcol = n0 + (tid >> 2);
  const int woff = (tid & 3) * 8;
  const bool xvalid = xrow < rows;
  const bool wvalid = wcol < out_features;
  const float wscale = wvalid ? weight_scale[wcol] : 0.0f;

  w8_f32x8_t acc[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = w8_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
  }

  const uint4 zero4 = uint4{0u, 0u, 0u, 0u};
  for (int base = 0; base < in_features; base += kTileK) {
    __syncthreads();
    if (xvalid) {
      const uint16_t* src =
          hidden_states + static_cast<int64_t>(xrow) * in_features + base;
      *reinterpret_cast<uint4*>(&sX[tid][0]) = *reinterpret_cast<const uint4*>(src);
      *reinterpret_cast<uint4*>(&sX[tid][8]) =
          *reinterpret_cast<const uint4*>(src + 8);
      *reinterpret_cast<uint4*>(&sX[tid][16]) =
          *reinterpret_cast<const uint4*>(src + 16);
      *reinterpret_cast<uint4*>(&sX[tid][24]) =
          *reinterpret_cast<const uint4*>(src + 24);
    } else {
      *reinterpret_cast<uint4*>(&sX[tid][0]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][8]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][16]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][24]) = zero4;
    }
    uint4 p;
    if (wvalid) {
      const int8_t* src =
          weight + static_cast<int64_t>(wcol) * in_features + base + woff;
      const uint2 qv = *reinterpret_cast<const uint2*>(src);
      p.x = w8_bf16_pair_bits(qv.x, 0, 1, wscale);
      p.y = w8_bf16_pair_bits(qv.x, 2, 3, wscale);
      p.z = w8_bf16_pair_bits(qv.y, 0, 1, wscale);
      p.w = w8_bf16_pair_bits(qv.y, 2, 3, wscale);
    } else {
      p = zero4;
    }
    *reinterpret_cast<uint4*>(&sW[tid >> 2][woff]) = p;
    __syncthreads();
#pragma unroll
    for (int offset = 0; offset < kTileK; offset += 16) {
      w8_bf16x16_t a[2];
      w8_bf16x16_t b[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        __builtin_memcpy(
            &a[j], &sW[wn + j * 16 + lane][offset], sizeof(w8_bf16x16_t));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_memcpy(
            &b[i], &sX[wm + i * 16 + lane][offset], sizeof(w8_bf16x16_t));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a[j], b[i], acc[i][j]);
        }
      }
    }
  }

  __syncthreads();
  uint16_t* smem = reinterpret_cast<uint16_t*>(&sX[0][0]);
#pragma unroll
  for (int half_rows = 0; half_rows < 2; ++half_rows) {
    const int row_base = half_rows * 128;
    if (wm >= row_base && wm < row_base + 128) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int local_row = wm - row_base + i * 16 + lane;
        const int out_row = m0 + row_base + local_row;
        if (out_row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int local_col = wn + j * 16 + 2 * v + half_id;
            const int out_col = n0 + local_col;
            if (out_col < out_features) {
              smem[local_row * kTileCols + local_col] =
                  float_to_bf16_bits(acc[i][j][v]);
            }
          }
        }
      }
    }
    __syncthreads();
    constexpr int vectors_per_row = kTileCols / 8;
    constexpr int total_vectors = 128 * vectors_per_row;
#pragma unroll
    for (int it = 0; it < total_vectors / 256; ++it) {
      const int vec = tid + it * 256;
      const int local_row = vec / vectors_per_row;
      const int col_vec = vec % vectors_per_row;
      const int out_row = m0 + row_base + local_row;
      const int out_col = n0 + col_vec * 8;
      if (out_row >= rows) continue;
      if (out_col + 8 <= out_features) {
        const uint4 value = *reinterpret_cast<const uint4*>(
            &smem[local_row * kTileCols + col_vec * 8]);
        *reinterpret_cast<uint4*>(
            &out[static_cast<int64_t>(out_row) * out_features + out_col]) = value;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (out_col + i < out_features) {
            out[static_cast<int64_t>(out_row) * out_features + out_col + i] =
                smem[local_row * kTileCols + col_vec * 8 + i];
          }
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" int hipengine_w8a16_linear_bf16_f32_out(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    float* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      w8a16_linear_kernel,
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(threads) * sizeof(float),
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

// M12.2: weight-sharing variant that amortizes the LM-head weight reads
// across multiple verifier rows (one block per vocab row instead of one
// block per (vocab, verifier_row) pair).  Returns the same FP32 logits as
// ``hipengine_w8a16_linear_bf16_f32_out`` so the downstream argmax kernel
// is unchanged; the runner gates this path via
// ``HIPENGINE_W8A16_LM_HEAD_MULTI_ROW``.  For ``tokens=1`` the stock
// per-(vocab, row) kernel is preferred (single-row pattern is already
// optimal for the AR decode path).
extern "C" int hipengine_w8a16_linear_bf16_f32_multi_row(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    float* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      w8a16_linear_multi_row_kernel,
      dim3(static_cast<unsigned int>(out_features)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(threads) * sizeof(float),
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      tokens,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_rowtile4_out_bf16(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    uint16_t* out,
    int64_t rows,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || rows > 4 || hidden_size <= 0 || out_features <= 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (rows == 2) {
    hipLaunchKernelGGL(
        (w8a16_linear_rowtile_n_bf16_out_kernel<2, true>),
        dim3(static_cast<unsigned int>(out_features)),
        dim3(128),
        0,
        stream,
        hidden_states,
        weight,
        weight_scale,
        out,
        rows,
        hidden_size,
        out_features);
  } else if (rows == 3) {
    hipLaunchKernelGGL(
        (w8a16_linear_rowtile_n_bf16_out_kernel<3, true>),
        dim3(static_cast<unsigned int>(out_features)),
        dim3(128),
        0,
        stream,
        hidden_states,
        weight,
        weight_scale,
        out,
        rows,
        hidden_size,
        out_features);
  } else if (rows == 4) {
    hipLaunchKernelGGL(
        (w8a16_linear_rowtile_n_bf16_out_kernel<4, true>),
        dim3(static_cast<unsigned int>(out_features)),
        dim3(128),
        0,
        stream,
        hidden_states,
        weight,
        weight_scale,
        out,
        rows,
        hidden_size,
        out_features);
  } else {
    hipLaunchKernelGGL(
        w8a16_linear_rowtile4_bf16_out_kernel,
        dim3(static_cast<unsigned int>(out_features)),
        dim3(128),
        0,
        stream,
        hidden_states,
        weight,
        weight_scale,
        out,
        rows,
        hidden_size,
        out_features);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_rowtile8_out_bf16(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    uint16_t* out,
    int64_t rows,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || rows > 8 || hidden_size <= 0 || out_features <= 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_linear_rowtile_n_bf16_out_kernel<8>),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(128),
      0,
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      rows,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_rowtile16_out_bf16(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    uint16_t* out,
    int64_t rows,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || rows > 16 || hidden_size <= 0 || out_features <= 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_linear_rowtile_n_bf16_out_kernel<16>),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(128),
      0,
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      rows,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_prefill_wmma128_out_bf16(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    uint16_t* out,
    int64_t rows,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || hidden_size <= 0 || out_features <= 0 ||
      (hidden_size % 32) != 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      w8a16_prefill_wmma128_bf16_out_kernel,
      dim3(
          static_cast<unsigned int>((out_features + 63) / 64),
          static_cast<unsigned int>((rows + 127) / 128)),
      dim3(128),
      0,
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      rows,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_prefill_wmma256x64_out_bf16(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    uint16_t* out,
    int64_t rows,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || hidden_size <= 0 || out_features <= 0 ||
      (hidden_size % 32) != 0 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      w8a16_prefill_wmma256x64_bf16_out_kernel,
      dim3(
          static_cast<unsigned int>((out_features + 63) / 64),
          static_cast<unsigned int>((rows + 255) / 256)),
      dim3(256),
      0,
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      rows,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_linear_bf16_lowp_out(
    const uint16_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    uint16_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_linear_lowp_out_kernel<hip_bfloat16>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(threads) * sizeof(float),
      stream,
      reinterpret_cast<const hip_bfloat16*>(hidden_states),
      weight,
      weight_scale,
      reinterpret_cast<hip_bfloat16*>(out),
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_linear_fp16_lowp_out(
    const half_t* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_linear_lowp_out_kernel<half_t>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(threads) * sizeof(float),
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_shared_gate_up_silu_fp16(
    const half_t* hidden_states,
    const int8_t* gate_up_weight,
    const float* gate_up_scale,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || intermediate_size <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      w8a16_shared_gate_up_silu_fp16_kernel,
      dim3(static_cast<unsigned int>((intermediate_size + 3) / 4), static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(8 * threads) * sizeof(float),
      stream,
      hidden_states,
      gate_up_weight,
      gate_up_scale,
      out,
      hidden_size,
      intermediate_size);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_shared_gate_up_silu_fp16_token_tile2(
    const half_t* hidden_states,
    const int8_t* gate_up_weight,
    const float* gate_up_scale,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || intermediate_size <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_shared_gate_up_silu_fp16_token_tiled_kernel<2>),
      dim3(
          static_cast<unsigned int>((intermediate_size + 3) / 4),
          static_cast<unsigned int>((tokens + 1) / 2)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(16 * threads) * sizeof(float),
      stream,
      hidden_states,
      gate_up_weight,
      gate_up_scale,
      out,
      tokens,
      hidden_size,
      intermediate_size);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_shared_gate_up_silu_fp16_token_tile4(
    const half_t* hidden_states,
    const int8_t* gate_up_weight,
    const float* gate_up_scale,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || intermediate_size <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_shared_gate_up_silu_fp16_token_tiled_kernel<4>),
      dim3(
          static_cast<unsigned int>((intermediate_size + 3) / 4),
          static_cast<unsigned int>((tokens + 3) / 4)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(32 * threads) * sizeof(float),
      stream,
      hidden_states,
      gate_up_weight,
      gate_up_scale,
      out,
      tokens,
      hidden_size,
      intermediate_size);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_shared_gate_sigmoid_fp32(
    const float* gate_logits,
    float* gate_values,
    int64_t tokens,
    int64_t gate_stride,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || gate_stride <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      shared_gate_sigmoid_fp32_kernel,
      dim3(static_cast<unsigned int>((tokens + threads - 1) / threads)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      gate_logits,
      gate_values,
      tokens,
      gate_stride);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_shared_down_combine_residual_fp16(
    const half_t* shared_intermediate,
    const int8_t* down_weight,
    const float* down_scale,
    const half_t* selected,
    const float* shared_gate,
    const half_t* residual,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t gate_stride,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || intermediate_size <= 0 || gate_stride <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      w8a16_shared_down_combine_residual_fp16_kernel,
      dim3(static_cast<unsigned int>((hidden_size + 7) / 8), static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(8 * threads) * sizeof(float),
      stream,
      shared_intermediate,
      down_weight,
      down_scale,
      selected,
      shared_gate,
      residual,
      out,
      hidden_size,
      intermediate_size,
      gate_stride);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_shared_down_combine_residual_fp16_token_tile2(
    const half_t* shared_intermediate,
    const int8_t* down_weight,
    const float* down_scale,
    const half_t* selected,
    const float* shared_gate,
    const half_t* residual,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t gate_stride,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || intermediate_size <= 0 || gate_stride <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_shared_down_combine_residual_fp16_token_tiled_kernel<2>),
      dim3(
          static_cast<unsigned int>((hidden_size + 7) / 8),
          static_cast<unsigned int>((tokens + 1) / 2)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(16 * threads) * sizeof(float),
      stream,
      shared_intermediate,
      down_weight,
      down_scale,
      selected,
      shared_gate,
      residual,
      out,
      tokens,
      hidden_size,
      intermediate_size,
      gate_stride);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_shared_down_combine_residual_fp16_token_tile4(
    const half_t* shared_intermediate,
    const int8_t* down_weight,
    const float* down_scale,
    const half_t* selected,
    const float* shared_gate,
    const half_t* residual,
    half_t* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t intermediate_size,
    int64_t gate_stride,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || intermediate_size <= 0 || gate_stride <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (w8a16_shared_down_combine_residual_fp16_token_tiled_kernel<4>),
      dim3(
          static_cast<unsigned int>((hidden_size + 7) / 8),
          static_cast<unsigned int>((tokens + 3) / 4)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(32 * threads) * sizeof(float),
      stream,
      shared_intermediate,
      down_weight,
      down_scale,
      selected,
      shared_gate,
      residual,
      out,
      tokens,
      hidden_size,
      intermediate_size,
      gate_stride);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_w8a16_linear_f32_f32_out(
    const float* hidden_states,
    const int8_t* weight,
    const float* weight_scale,
    float* out,
    int64_t tokens,
    int64_t hidden_size,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      w8a16_linear_f32_kernel,
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(threads) * sizeof(float),
      stream,
      hidden_states,
      weight,
      weight_scale,
      out,
      hidden_size,
      out_features);
  return static_cast<int>(hipGetLastError());
}
