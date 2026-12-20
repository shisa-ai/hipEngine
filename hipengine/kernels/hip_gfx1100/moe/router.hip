// Ported from nano-vllm-amd/csrc/amd/qwen35_expert.hip @ 59195ed.
// Kernel bodies are preserved from the Qwen3.5 native router family; wrappers are hipEngine C ABI.

#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <stdint.h>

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

__device__ inline float sigmoid_f32(float value) {
  return 1.0f / (1.0f + expf(-value));
}

template <typename scalar_t>
__device__ inline float scalar_to_float_qwen35(scalar_t value) {
  return static_cast<float>(value);
}

template <>
__device__ inline float scalar_to_float_qwen35<uint16_t>(uint16_t value) {
  return bf16_bits_to_float(value);
}

template <typename scalar_t, typename weight_t>
__global__ void qwen35_router_logits_kernel(
    const scalar_t* hidden,
    const weight_t* weight,
    float* logits,
    int64_t hidden_size,
    int64_t num_experts) {
  extern __shared__ float partial[];
  const int64_t expert = blockIdx.x;
  const int64_t token = blockIdx.y;
  if (expert >= num_experts) {
    return;
  }
  float acc = 0.0f;
  const int64_t hidden_row = token * hidden_size;
  const int64_t weight_row = expert * hidden_size;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
    const int64_t h_off = hidden_row + k;
    const int64_t w_off = weight_row + k;
    acc += scalar_to_float_qwen35(hidden[h_off + 0]) * scalar_to_float_qwen35(weight[w_off + 0]);
    acc += scalar_to_float_qwen35(hidden[h_off + 1]) * scalar_to_float_qwen35(weight[w_off + 1]);
    acc += scalar_to_float_qwen35(hidden[h_off + 2]) * scalar_to_float_qwen35(weight[w_off + 2]);
    acc += scalar_to_float_qwen35(hidden[h_off + 3]) * scalar_to_float_qwen35(weight[w_off + 3]);
    acc += scalar_to_float_qwen35(hidden[h_off + 4]) * scalar_to_float_qwen35(weight[w_off + 4]);
    acc += scalar_to_float_qwen35(hidden[h_off + 5]) * scalar_to_float_qwen35(weight[w_off + 5]);
    acc += scalar_to_float_qwen35(hidden[h_off + 6]) * scalar_to_float_qwen35(weight[w_off + 6]);
    acc += scalar_to_float_qwen35(hidden[h_off + 7]) * scalar_to_float_qwen35(weight[w_off + 7]);
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x; k < hidden_size; k += blockDim.x) {
    acc += scalar_to_float_qwen35(hidden[hidden_row + k]) * scalar_to_float_qwen35(weight[weight_row + k]);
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
    logits[token * num_experts + expert] = partial[0];
  }
}

__global__ __launch_bounds__(256, 1)
void qwen35_router_logits_bf16_f32w_wave0_tree_kernel(
    const uint16_t* __restrict__ hidden,
    const float* __restrict__ weight,
    float* __restrict__ logits,
    int64_t hidden_size,
    int64_t num_experts) {
  extern __shared__ float partial[];
  const int64_t expert = static_cast<int64_t>(blockIdx.x);
  const int64_t token = static_cast<int64_t>(blockIdx.y);
  if (expert >= num_experts) {
    return;
  }
  float acc = 0.0f;
  const int64_t hidden_row = token * hidden_size;
  const int64_t weight_row = expert * hidden_size;
  constexpr int64_t kThreads = 256;
  constexpr int64_t kItems = 8;
  constexpr int64_t kStride = kThreads * kItems;
  for (int64_t k = static_cast<int64_t>(threadIdx.x) * kItems;
       k + 7 < hidden_size;
       k += kStride) {
    const int64_t h_off = hidden_row + k;
    const int64_t w_off = weight_row + k;
    acc += bf16_bits_to_float(hidden[h_off + 0]) * weight[w_off + 0];
    acc += bf16_bits_to_float(hidden[h_off + 1]) * weight[w_off + 1];
    acc += bf16_bits_to_float(hidden[h_off + 2]) * weight[w_off + 2];
    acc += bf16_bits_to_float(hidden[h_off + 3]) * weight[w_off + 3];
    acc += bf16_bits_to_float(hidden[h_off + 4]) * weight[w_off + 4];
    acc += bf16_bits_to_float(hidden[h_off + 5]) * weight[w_off + 5];
    acc += bf16_bits_to_float(hidden[h_off + 6]) * weight[w_off + 6];
    acc += bf16_bits_to_float(hidden[h_off + 7]) * weight[w_off + 7];
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x;
       k < hidden_size;
       k += kThreads) {
    acc += bf16_bits_to_float(hidden[hidden_row + k]) * weight[weight_row + k];
  }
  partial[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = static_cast<int>(threadIdx.x);
    float value0 = partial[lane];
    value0 += partial[lane + 128];
    float value64 = partial[lane + 64];
    value64 += partial[lane + 192];
    value0 += value64;
    float value32 = partial[lane + 32];
    value32 += partial[lane + 160];
    float value96 = partial[lane + 96];
    value96 += partial[lane + 224];
    value32 += value96;
    value0 += value32;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      value0 += __shfl_down(value0, offset);
    }
    if (lane == 0) {
      logits[token * num_experts + expert] = value0;
    }
  }
}

// gfx11 any-order continuation screen. The producer publishes norm_out by
// setting completion_counter[1]. Every router block enters through that
// release/acquire gate; completion_counter[2] lets the last admitted block
// reset the reusable gate without racing a not-yet-admitted block.
__global__ __launch_bounds__(256, 1)
void qwen35_router_logits_bf16_f32w_wave0_tree_anyorder_kernel(
    const uint16_t* __restrict__ hidden,
    const float* __restrict__ weight,
    float* __restrict__ logits,
    int32_t* __restrict__ completion_counter,
    int64_t hidden_size,
    int64_t num_experts) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(completion_counter + 1, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT) == 0) {
      __builtin_amdgcn_s_sleep(1);
    }
    (void)__hip_atomic_load(completion_counter + 1, __ATOMIC_ACQUIRE,
                            __HIP_MEMORY_SCOPE_AGENT);
    const int prior = atomicAdd(completion_counter + 2, 1);
    if (prior + 1 == num_experts) {
      __hip_atomic_store(completion_counter + 2, 0, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(completion_counter + 1, 0, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  __syncthreads();

  extern __shared__ float partial[];
  const int64_t expert = static_cast<int64_t>(blockIdx.x);
  if (expert >= num_experts) {
    return;
  }
  float acc = 0.0f;
  const int64_t weight_row = expert * hidden_size;
  constexpr int64_t kThreads = 256;
  constexpr int64_t kItems = 8;
  constexpr int64_t kStride = kThreads * kItems;
  for (int64_t k = static_cast<int64_t>(threadIdx.x) * kItems;
       k + 7 < hidden_size;
       k += kStride) {
    acc += bf16_bits_to_float(hidden[k + 0]) * weight[weight_row + k + 0];
    acc += bf16_bits_to_float(hidden[k + 1]) * weight[weight_row + k + 1];
    acc += bf16_bits_to_float(hidden[k + 2]) * weight[weight_row + k + 2];
    acc += bf16_bits_to_float(hidden[k + 3]) * weight[weight_row + k + 3];
    acc += bf16_bits_to_float(hidden[k + 4]) * weight[weight_row + k + 4];
    acc += bf16_bits_to_float(hidden[k + 5]) * weight[weight_row + k + 5];
    acc += bf16_bits_to_float(hidden[k + 6]) * weight[weight_row + k + 6];
    acc += bf16_bits_to_float(hidden[k + 7]) * weight[weight_row + k + 7];
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x;
       k < hidden_size;
       k += kThreads) {
    acc += bf16_bits_to_float(hidden[k]) * weight[weight_row + k];
  }
  partial[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = static_cast<int>(threadIdx.x);
    float value0 = partial[lane];
    value0 += partial[lane + 128];
    float value64 = partial[lane + 64];
    value64 += partial[lane + 192];
    value0 += value64;
    float value32 = partial[lane + 32];
    value32 += partial[lane + 160];
    float value96 = partial[lane + 96];
    value96 += partial[lane + 224];
    value32 += value96;
    value0 += value32;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      value0 += __shfl_down(value0, offset);
    }
    if (lane == 0) {
      logits[expert] = value0;
    }
  }
}

template <int TOKENS_PER_BLOCK>
__global__ void qwen35_router_logits_f32_token_tile_dense_exact_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ weight,
    float* __restrict__ logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts) {
  extern __shared__ float partial[];
  const int64_t expert = blockIdx.x;
  const int64_t token_base = static_cast<int64_t>(blockIdx.y) * TOKENS_PER_BLOCK;
  if (expert >= num_experts) return;
  float acc[TOKENS_PER_BLOCK] = {};
  const int64_t weight_row = expert * hidden_size;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (hidden_size / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(threadIdx.x) * 8;
       k_base < main_end;
       k_base += vec_stride) {
    const float* w_ptr = weight + weight_row + k_base;
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const int64_t token = token_base + t;
      if (token < tokens) {
        const float* x_ptr = hidden + token * hidden_size + k_base;
        acc[t] = fmaf(x_ptr[0], w_ptr[0], acc[t]);
        acc[t] = fmaf(x_ptr[1], w_ptr[1], acc[t]);
        acc[t] = fmaf(x_ptr[2], w_ptr[2], acc[t]);
        acc[t] = fmaf(x_ptr[3], w_ptr[3], acc[t]);
        acc[t] = fmaf(x_ptr[4], w_ptr[4], acc[t]);
        acc[t] = fmaf(x_ptr[5], w_ptr[5], acc[t]);
        acc[t] = fmaf(x_ptr[6], w_ptr[6], acc[t]);
        acc[t] = fmaf(x_ptr[7], w_ptr[7], acc[t]);
      }
    }
  }
  for (int64_t k = main_end + threadIdx.x; k < hidden_size; k += blockDim.x) {
    const float w = weight[weight_row + k];
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const int64_t token = token_base + t;
      if (token < tokens) {
        acc[t] = fmaf(hidden[token * hidden_size + k], w, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
    partial[t * blockDim.x + threadIdx.x] = acc[t];
  }
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
        partial[t * blockDim.x + threadIdx.x] +=
            partial[t * blockDim.x + threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const int64_t token = token_base + t;
      if (token < tokens) {
        logits[token * num_experts + expert] = partial[t * blockDim.x];
      }
    }
  }
}

// Same FMA assignment and 256-way reduction tree as tile4_dense_exact.
// After one LDS publication barrier, wave0 folds the inter-wave pairs in
// registers and completes the ordered 16/8/4/2/1 tree with VALU peer moves.
// Unlike the rejected shuffle-tail sibling, this has no reduction barriers
// and uses DPP rather than LDS-backed shuffle peer exchanges.
__device__ inline float router_permlanex16_f32(float value) {
  union { float f; uint32_t u; } bits;
  bits.f = value;
  bits.u = __builtin_amdgcn_permlanex16(
      bits.u, bits.u, 0x76543210U, 0xFEDCBA98U, false, false);
  return bits.f;
}

template <int CTRL>
__device__ inline float router_dpp_move_f32(float value) {
  union { float f; int u; } bits;
  bits.f = value;
  bits.u = __builtin_amdgcn_mov_dpp(bits.u, CTRL, 0xF, 0xF, true);
  return bits.f;
}

__device__ inline float router_dpp_add_row_shl1_f32(float value) {
  float result;
  asm volatile(
      "v_add_f32_dpp %0, %1, %1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
      : "=v"(result) : "v"(value));
  return result;
}

template <int TOKENS_PER_BLOCK, bool FIXED = false>
__global__ void qwen35_router_logits_f32_token_tile4_dpp_exact_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ weight,
    float* __restrict__ logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts) {
  extern __shared__ float partial[];
  const int64_t expert = blockIdx.x;
  const int64_t token_base = static_cast<int64_t>(blockIdx.y) * TOKENS_PER_BLOCK;
  if (expert >= num_experts) return;
  float acc[TOKENS_PER_BLOCK] = {};
  if constexpr (FIXED) {
    constexpr int k = 2048;
    const int offset = threadIdx.x * 8;
    const auto* w = reinterpret_cast<const float4*>(weight + static_cast<int>(expert) * k + offset);
    const float4 w0 = w[0], w1 = w[1];
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const int token = static_cast<int>(token_base) + t;
      if (token < tokens) {
        const auto* x = reinterpret_cast<const float4*>(hidden + token * k + offset);
        const float4 x0 = x[0], x1 = x[1];
        acc[t] = fmaf(x0.x, w0.x, acc[t]);
        acc[t] = fmaf(x0.y, w0.y, acc[t]);
        acc[t] = fmaf(x0.z, w0.z, acc[t]);
        acc[t] = fmaf(x0.w, w0.w, acc[t]);
        acc[t] = fmaf(x1.x, w1.x, acc[t]);
        acc[t] = fmaf(x1.y, w1.y, acc[t]);
        acc[t] = fmaf(x1.z, w1.z, acc[t]);
        acc[t] = fmaf(x1.w, w1.w, acc[t]);
      }
    }
  } else {
    const int64_t weight_row = expert * hidden_size;
    const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
    const int64_t main_end = (hidden_size / vec_stride) * vec_stride;
    for (int64_t k_base = static_cast<int64_t>(threadIdx.x) * 8;
         k_base < main_end; k_base += vec_stride) {
      const float* w_ptr = weight + weight_row + k_base;
#pragma unroll
      for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
        const int64_t token = token_base + t;
        if (token < tokens) {
          const float* x_ptr = hidden + token * hidden_size + k_base;
          acc[t] = fmaf(x_ptr[0], w_ptr[0], acc[t]);
          acc[t] = fmaf(x_ptr[1], w_ptr[1], acc[t]);
          acc[t] = fmaf(x_ptr[2], w_ptr[2], acc[t]);
          acc[t] = fmaf(x_ptr[3], w_ptr[3], acc[t]);
          acc[t] = fmaf(x_ptr[4], w_ptr[4], acc[t]);
          acc[t] = fmaf(x_ptr[5], w_ptr[5], acc[t]);
          acc[t] = fmaf(x_ptr[6], w_ptr[6], acc[t]);
          acc[t] = fmaf(x_ptr[7], w_ptr[7], acc[t]);
        }
      }
    }
    for (int64_t k = main_end + threadIdx.x; k < hidden_size; k += blockDim.x) {
      const float w = weight[weight_row + k];
#pragma unroll
      for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
        const int64_t token = token_base + t;
        if (token < tokens) acc[t] = fmaf(hidden[token * hidden_size + k], w, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TOKENS_PER_BLOCK; ++t)
    partial[t * blockDim.x + threadIdx.x] = acc[t];
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const float* p = partial + t * blockDim.x + lane;
      float a = p[0] + p[128];
      float b = p[64] + p[192];
      a += b;
      float c = p[32] + p[160];
      float d = p[96] + p[224];
      c += d;
      a += c;
      a += router_permlanex16_f32(a);
      a += router_dpp_move_f32<0x108>(a);
      a += router_dpp_move_f32<0x104>(a);
      a += router_dpp_move_f32<0x102>(a);
      a = router_dpp_add_row_shl1_f32(a);
      if (lane == 0 && token_base + t < tokens)
        logits[(token_base + t) * num_experts + expert] = a;
    }
  }
}

// Warp-per-token reduction: each warp owns one token, so the reduction is a
// 5-step shuffle instead of the parent's 256-thread LDS tree (8 barriers per
// block). The expert row is staged once per block in LDS so the WPB warps read
// it once rather than WPB times.
//
// Measured on gfx1151 at tokens=1024, hidden=2560, experts=512: 1.2412 ms
// against the parent's 3.0083 ms, 2.424x. The parent stays the exact parent.
//
// NOT bit-identical to the parent: the reduction order changes from a
// 256-thread tree to a 32-lane shuffle, so this is a distinct production
// arithmetic and needs the execution-profile gate, not a parity argument.
// Measured max abs difference against the parent is 4.92e-07 on synthetic
// normal operands.
//
// The LDS stage requires hidden_size * sizeof(float) to fit the workgroup LDS
// budget; the launcher rejects larger shapes. float4 loads are used because a
// scalar inner loop measures 2.7x slower (4.0034 ms), which is larger than the
// reduction change itself.
#define QWEN35_ROUTER_WARP_WPB 16

template <int WPB>
__global__ void __launch_bounds__(WPB * 32)
qwen35_router_logits_f32_warp_reduce_dense_exact_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ weight,
    float* __restrict__ logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts) {
  extern __shared__ float router_warp_smem[];
  const int64_t expert = blockIdx.x;
  if (expert >= num_experts) return;
  float4* s4 = reinterpret_cast<float4*>(router_warp_smem);
  const float4* w4 = reinterpret_cast<const float4*>(weight + expert * hidden_size);
  const int64_t quads = hidden_size >> 2;
  for (int64_t k = threadIdx.x; k < quads; k += WPB * 32) s4[k] = w4[k];
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t token = static_cast<int64_t>(blockIdx.y) * WPB + warp;
  if (token >= tokens) return;
  const float4* x4 = reinterpret_cast<const float4*>(hidden + token * hidden_size);
  float acc = 0.0f;
  for (int64_t k = lane; k < quads; k += 32) {
    const float4 a = x4[k];
    const float4 b = s4[k];
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
  }
  // Scalar tail for hidden_size % 4 != 0.
  for (int64_t k = (quads << 2) + lane; k < hidden_size; k += 32) {
    acc = fmaf(hidden[token * hidden_size + k], router_warp_smem[k], acc);
  }
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) acc += __shfl_down(acc, stride);
  if (lane == 0) logits[token * num_experts + expert] = acc;
}

template <typename scalar_t, typename weight_t, int TOKENS_PER_BLOCK>
__global__ void qwen35_router_logits_token_tile_kernel(
    const scalar_t* hidden,
    const weight_t* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts) {
  extern __shared__ float partial[];
  const int64_t expert = blockIdx.x;
  const int64_t token_base = static_cast<int64_t>(blockIdx.y) * TOKENS_PER_BLOCK;
  if (expert >= num_experts) {
    return;
  }

  float acc[TOKENS_PER_BLOCK];
#pragma unroll
  for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
    acc[t] = 0.0f;
  }

  const int64_t weight_row = expert * hidden_size;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = threadIdx.x * 8; k + 7 < hidden_size; k += vec_stride) {
    const int64_t w_off = weight_row + k;
    const float w0 = scalar_to_float_qwen35(weight[w_off + 0]);
    const float w1 = scalar_to_float_qwen35(weight[w_off + 1]);
    const float w2 = scalar_to_float_qwen35(weight[w_off + 2]);
    const float w3 = scalar_to_float_qwen35(weight[w_off + 3]);
    const float w4 = scalar_to_float_qwen35(weight[w_off + 4]);
    const float w5 = scalar_to_float_qwen35(weight[w_off + 5]);
    const float w6 = scalar_to_float_qwen35(weight[w_off + 6]);
    const float w7 = scalar_to_float_qwen35(weight[w_off + 7]);
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const int64_t token = token_base + t;
      if (token < tokens) {
        const int64_t h_off = token * hidden_size + k;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 0]) * w0;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 1]) * w1;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 2]) * w2;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 3]) * w3;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 4]) * w4;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 5]) * w5;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 6]) * w6;
        acc[t] += scalar_to_float_qwen35(hidden[h_off + 7]) * w7;
      }
    }
  }
  for (int64_t k = (hidden_size & ~7) + threadIdx.x; k < hidden_size; k += blockDim.x) {
    const float w = scalar_to_float_qwen35(weight[weight_row + k]);
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const int64_t token = token_base + t;
      if (token < tokens) {
        acc[t] += scalar_to_float_qwen35(hidden[token * hidden_size + k]) * w;
      }
    }
  }

#pragma unroll
  for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
    partial[t * blockDim.x + threadIdx.x] = acc[t];
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
        partial[t * blockDim.x + threadIdx.x] += partial[t * blockDim.x + threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int t = 0; t < TOKENS_PER_BLOCK; ++t) {
      const int64_t token = token_base + t;
      if (token < tokens) {
        logits[token * num_experts + expert] = partial[t * blockDim.x];
      }
    }
  }
}

template <typename scalar_t, typename weight_t, int TOKENS_PER_BLOCK>
hipError_t launch_qwen35_router_logits_token_tile(
    const scalar_t* hidden,
    const weight_t* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  hipLaunchKernelGGL(
      (qwen35_router_logits_token_tile_kernel<
          scalar_t,
          weight_t,
          TOKENS_PER_BLOCK>),
      dim3(
          static_cast<unsigned int>(num_rows),
          static_cast<unsigned int>(
              (tokens + TOKENS_PER_BLOCK - 1) / TOKENS_PER_BLOCK)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(threads) * TOKENS_PER_BLOCK * sizeof(float),
      stream,
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows);
  return hipGetLastError();
}

template <typename scalar_t, typename weight_t>
hipError_t launch_qwen35_router_logits(
    const scalar_t* hidden,
    const weight_t* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens >= 4) {
    return launch_qwen35_router_logits_token_tile<
        scalar_t,
        weight_t,
        4>(
        hidden,
        weight,
        logits,
        tokens,
        hidden_size,
        num_rows,
        threads,
        stream);
  } else {
    hipLaunchKernelGGL(
        (qwen35_router_logits_kernel<scalar_t, weight_t>),
        dim3(static_cast<unsigned int>(num_rows), static_cast<unsigned int>(tokens)),
        dim3(static_cast<unsigned int>(threads)),
        static_cast<size_t>(threads) * sizeof(float),
        stream,
        hidden,
        weight,
        logits,
        hidden_size,
        num_rows);
  }
  return hipGetLastError();
}

// Block-parallel top-k + softmax.
//
// Original design: thread 0 did top_k * num_experts iterations serially
// while 511 threads sat idle. With grid=1 (c=1 decode), that starved the
// entire GPU. rocprof at 4K/D4 showed this kernel at 9.6% of total GPU
// time with grid=1 AND a 144-byte scratch spill from per-thread arrays.
//
// Fix (2026-05-05):
//   * All threads cooperate on every top-k iteration via a warp-shuffle
//     argmax reduction.
//   * Per-thread arrays replaced with a small static __shared__ block of
//     top_k <= 16 floats, eliminating the scratch spill.
//   * Softmax over the small top_k values remains in thread 0; its cost
//     is trivial vs the top-k search.
//
// Shared memory (dynamic): num_experts * sizeof(float) -- unchanged at
// launch time so wrappers keep working with the same allocation.
// Shared memory (static): ~144 bytes for warp-reduction scratch plus
// a top_vals[16] buffer.
__device__ void qwen35_router_select_from_logits(
    const float* __restrict__ token_logits,
    int64_t* __restrict__ selected,
    float* __restrict__ routing,
    float* __restrict__ shared_logits,
    int64_t token,
    int64_t logits_stride,
    int64_t num_experts,
    int64_t top_k) {
  // Warp-reduction scratch: blockDim.x / warpSize <= 16 for allowed router workgroups.
  __shared__ float warp_max_vals[16];
  __shared__ int32_t warp_max_idxs[16];
  // Top-k buffer for softmax. top_k is asserted <= 16 at the wrapper.
  __shared__ float top_vals[16];

  const int lane_id = static_cast<int>(threadIdx.x) & (warpSize - 1);
  const int warp_id = static_cast<int>(threadIdx.x) / warpSize;
  const int num_warps = static_cast<int>(blockDim.x) / warpSize;

  // Parallel load of this token's logits into shared memory.
  for (int64_t expert = threadIdx.x; expert < num_experts; expert += blockDim.x) {
    shared_logits[expert] = token_logits[expert];
  }
  __syncthreads();

  // Iterative top-k: each iteration runs a block-parallel argmax, records
  // the winner, and marks that expert's score as -inf so the next
  // iteration finds the next-best.
  for (int64_t pos = 0; pos < top_k; ++pos) {
    // 1) Thread-local argmax across strided experts.
    float my_val = -3.4028234663852886e38f;
    int32_t my_idx = -1;
    for (int64_t expert = threadIdx.x; expert < num_experts; expert += blockDim.x) {
      const float v = shared_logits[expert];
      if (v > my_val) {
        my_val = v;
        my_idx = static_cast<int32_t>(expert);
      }
    }
    // 2) Warp-level argmax via shuffle. On gfx1100 CU mode, warpSize==64.
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
      const float other_val = __shfl_down(my_val, offset);
      const int32_t other_idx = __shfl_down(my_idx, offset);
      if (other_val > my_val) {
        my_val = other_val;
        my_idx = other_idx;
      }
    }
    if (lane_id == 0) {
      warp_max_vals[warp_id] = my_val;
      warp_max_idxs[warp_id] = my_idx;
    }
    __syncthreads();
    // 3) First warp reduces the per-warp maxes.
    if (warp_id == 0) {
      float v = (lane_id < num_warps) ? warp_max_vals[lane_id] : -3.4028234663852886e38f;
      int32_t i = (lane_id < num_warps) ? warp_max_idxs[lane_id] : -1;
      for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        const float other_v = __shfl_down(v, offset);
        const int32_t other_i = __shfl_down(i, offset);
        if (other_v > v) {
          v = other_v;
          i = other_i;
        }
      }
      if (lane_id == 0) {
        top_vals[pos] = v;
        selected[token * top_k + pos] = static_cast<int64_t>(i);
        shared_logits[i] = -3.4028234663852886e38f;
      }
    }
    __syncthreads();
  }

  // Softmax over top_k values. top_k <= 16 so this is trivial; leave it
  // in thread 0 to avoid extra syncs for a cost that no longer matters.
  if (threadIdx.x == 0) {
    const float max_value = top_vals[0];
    float denom = 0.0f;
    for (int64_t pos = 0; pos < top_k; ++pos) {
      denom += expf(top_vals[pos] - max_value);
    }
    denom = fmaxf(denom, 1.0e-20f);
    for (int64_t pos = 0; pos < top_k; ++pos) {
      routing[token * top_k + pos] = expf(top_vals[pos] - max_value) / denom;
    }
  }
}

__global__ void qwen35_router_select_kernel(
    const float* __restrict__ logits,
    int64_t* __restrict__ selected,
    float* __restrict__ routing,
    int64_t logits_stride,
    int64_t num_experts,
    int64_t top_k) {
  extern __shared__ float shared_logits[];
  const int64_t token = blockIdx.x;
  qwen35_router_select_from_logits(
      logits + token * logits_stride,
      selected,
      routing,
      shared_logits,
      token,
      logits_stride,
      num_experts,
      top_k);
}

__global__ void qwen35_router_select_sigmoid_shared_kernel(
    float* __restrict__ logits,
    int64_t* __restrict__ selected,
    float* __restrict__ routing,
    int64_t logits_stride,
    int64_t num_experts,
    int64_t top_k) {
  extern __shared__ float shared_logits[];
  const int64_t token = blockIdx.x;
  qwen35_router_select_from_logits(
      logits + token * logits_stride,
      selected,
      routing,
      shared_logits,
      token,
      logits_stride,
      num_experts,
      top_k);
  if (threadIdx.x == 0) {
    float* shared_gate = logits + token * logits_stride + num_experts;
    *shared_gate = sigmoid_f32(*shared_gate);
  }
}

template <typename scalar_t>
__device__ inline void qwen35_router_reduce_row(
    const scalar_t* __restrict__ hidden,
    const uint16_t* __restrict__ weight_row,
    float* __restrict__ shared_scratch,
    int64_t hidden_size) {
  const int tid = threadIdx.x;
  float acc = 0.0f;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = tid * 8; k + 7 < hidden_size; k += vec_stride) {
    acc += scalar_to_float_qwen35(hidden[k + 0]) * bf16_bits_to_float(weight_row[k + 0]);
    acc += scalar_to_float_qwen35(hidden[k + 1]) * bf16_bits_to_float(weight_row[k + 1]);
    acc += scalar_to_float_qwen35(hidden[k + 2]) * bf16_bits_to_float(weight_row[k + 2]);
    acc += scalar_to_float_qwen35(hidden[k + 3]) * bf16_bits_to_float(weight_row[k + 3]);
    acc += scalar_to_float_qwen35(hidden[k + 4]) * bf16_bits_to_float(weight_row[k + 4]);
    acc += scalar_to_float_qwen35(hidden[k + 5]) * bf16_bits_to_float(weight_row[k + 5]);
    acc += scalar_to_float_qwen35(hidden[k + 6]) * bf16_bits_to_float(weight_row[k + 6]);
    acc += scalar_to_float_qwen35(hidden[k + 7]) * bf16_bits_to_float(weight_row[k + 7]);
  }
  for (int64_t k = (hidden_size & ~7) + tid; k < hidden_size; k += blockDim.x) {
    acc += scalar_to_float_qwen35(hidden[k]) * bf16_bits_to_float(weight_row[k]);
  }
  shared_scratch[tid] = acc;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_scratch[tid] += shared_scratch[tid + stride];
    }
    __syncthreads();
  }
}

template <typename scalar_t>
__device__ inline void qwen35_router_reduce_row_f32w(
    const scalar_t* __restrict__ hidden,
    const float* __restrict__ weight_row,
    float* __restrict__ shared_scratch,
    int64_t hidden_size) {
  const int tid = threadIdx.x;
  float acc = 0.0f;
  const int64_t vec_stride = blockDim.x * 8;
  for (int64_t k = tid * 8; k + 7 < hidden_size; k += vec_stride) {
    const uint4 h4 = *reinterpret_cast<const uint4*>(hidden + k);
    const float4 w0 = *reinterpret_cast<const float4*>(weight_row + k);
    const float4 w1 = *reinterpret_cast<const float4*>(weight_row + k + 4);
    const uint32_t hw[4] = {h4.x, h4.y, h4.z, h4.w};
    const float h0 = scalar_to_float_qwen35(static_cast<uint16_t>(hw[0]));
    const float h1 = scalar_to_float_qwen35(static_cast<uint16_t>(hw[0] >> 16));
    const float h2 = scalar_to_float_qwen35(static_cast<uint16_t>(hw[1]));
    const float h3 = scalar_to_float_qwen35(static_cast<uint16_t>(hw[1] >> 16));
    const float h4v = scalar_to_float_qwen35(static_cast<uint16_t>(hw[2]));
    const float h5 = scalar_to_float_qwen35(static_cast<uint16_t>(hw[2] >> 16));
    const float h6 = scalar_to_float_qwen35(static_cast<uint16_t>(hw[3]));
    const float h7 = scalar_to_float_qwen35(static_cast<uint16_t>(hw[3] >> 16));
    acc += h0 * w0.x;
    acc += h1 * w0.y;
    acc += h2 * w0.z;
    acc += h3 * w0.w;
    acc += h4v * w1.x;
    acc += h5 * w1.y;
    acc += h6 * w1.z;
    acc += h7 * w1.w;
  }
  for (int64_t k = (hidden_size & ~7) + tid; k < hidden_size; k += blockDim.x) {
    acc += scalar_to_float_qwen35(hidden[k]) * weight_row[k];
  }
  shared_scratch[tid] = acc;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_scratch[tid] += shared_scratch[tid + stride];
    }
    __syncthreads();
  }
}

template <typename scalar_t>
__global__ void qwen35_router_topk_shared_coop_out_kernel(
    const scalar_t* __restrict__ hidden,
    const uint16_t* __restrict__ combined_weight,
    float* __restrict__ logits,
    int64_t* __restrict__ selected,
    float* __restrict__ routing,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t num_experts,
    int64_t top_k) {
  extern __shared__ float shared_scratch[];
  __shared__ int is_last_block;

  const int64_t row = blockIdx.x;
  const int64_t token = 0;
  const int tid = threadIdx.x;
  const uint16_t* weight_row = combined_weight + row * hidden_size;
  qwen35_router_reduce_row(hidden, weight_row, shared_scratch, hidden_size);

  if (tid == 0) {
    logits[row] = shared_scratch[0];
    int32_t* counter = reinterpret_cast<int32_t*>(selected);
    const int prior = __hip_atomic_fetch_add(
        counter, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    const int last = prior + 1 == static_cast<int>(num_rows) ? 1 : 0;
    if (last) {
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    is_last_block = last;
  }
  __syncthreads();

  if (is_last_block == 0) {
    return;
  }

  qwen35_router_select_from_logits(
      logits,
      selected,
      routing,
      shared_scratch,
      token,
      num_rows,
      num_experts,
      top_k);
}

template <typename scalar_t>
__global__ void qwen35_router_topk_split_shared_coop_out_kernel(
    const scalar_t* __restrict__ hidden,
    const uint16_t* __restrict__ expert_weight,
    const uint16_t* __restrict__ shared_weight,
    float* __restrict__ logits,
    int64_t* __restrict__ selected,
    float* __restrict__ routing,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t top_k) {
  extern __shared__ float shared_scratch[];
  __shared__ int is_last_block;

  const int64_t row = blockIdx.x;
  const int64_t num_rows = num_experts + 1;
  const int64_t token = 0;
  const int tid = threadIdx.x;
  const uint16_t* weight_row = (row < num_experts) ? (expert_weight + row * hidden_size) : shared_weight;
  qwen35_router_reduce_row(hidden, weight_row, shared_scratch, hidden_size);

  if (tid == 0) {
    logits[row] = shared_scratch[0];
    int32_t* counter = reinterpret_cast<int32_t*>(selected);
    const int prior = __hip_atomic_fetch_add(
        counter, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    const int last = prior + 1 == static_cast<int>(num_rows) ? 1 : 0;
    if (last) {
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    is_last_block = last;
  }
  __syncthreads();

  if (is_last_block == 0) {
    return;
  }

  qwen35_router_select_from_logits(
      logits,
      selected,
      routing,
      shared_scratch,
      token,
      num_rows,
      num_experts,
      top_k);
}

template <typename scalar_t, bool PersistentCounter>
__global__ void qwen35_router_topk_split_shared_coop_out_f32w_kernel(
    const scalar_t* __restrict__ hidden,
    const float* __restrict__ expert_weight,
    const float* __restrict__ shared_weight,
    float* __restrict__ logits,
    int64_t* __restrict__ selected,
    float* __restrict__ routing,
    int32_t* __restrict__ completion_counter,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t top_k) {
  extern __shared__ float shared_scratch[];
  __shared__ int is_last_block;

  const int64_t row = blockIdx.x;
  const int64_t num_rows = num_experts + 1;
  const int64_t token = 0;
  const int tid = threadIdx.x;
  const float* weight_row = (row < num_experts) ? (expert_weight + row * hidden_size) : shared_weight;
  qwen35_router_reduce_row_f32w(hidden, weight_row, shared_scratch, hidden_size);

  if (tid == 0) {
    logits[row] = shared_scratch[0];
    const int prior = __hip_atomic_fetch_add(
        completion_counter, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    const int last = prior + 1 == static_cast<int>(num_rows) ? 1 : 0;
    if (last) {
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    is_last_block = last;
  }
  __syncthreads();

  if (is_last_block == 0) {
    return;
  }

  qwen35_router_select_from_logits(
      logits,
      selected,
      routing,
      shared_scratch,
      token,
      num_rows,
      num_experts,
      top_k);
  if (PersistentCounter && tid == 0) {
    atomicExch(completion_counter, 0);
  }
}

bool valid_threads(int64_t threads) {
  return threads == 64 || threads == 128 || threads == 256 || threads == 512;
}

}  // namespace

extern "C" int hipengine_qwen35_router_logits_bf16(
    const uint16_t* hidden,
    const uint16_t* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(launch_qwen35_router_logits(
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream));
}

extern "C" int hipengine_qwen35_router_logits_fp16(
    const half_t* hidden,
    const uint16_t* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(launch_qwen35_router_logits(
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream));
}

extern "C" int hipengine_qwen35_router_logits_bf16_f32w(
    const uint16_t* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(launch_qwen35_router_logits(
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream));
}

extern "C" int hipengine_qwen35_router_logits_bf16_f32w_token_tile_8(

    const uint16_t* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(
      launch_qwen35_router_logits_token_tile<uint16_t, float, 8>(
          hidden,
          weight,
          logits,
          tokens,
          hidden_size,
          num_rows,
          threads,
          stream));
}

extern "C" int hipengine_qwen35_router_logits_bf16_f32w_token_tile_16(
    const uint16_t* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(
      launch_qwen35_router_logits_token_tile<uint16_t, float, 16>(
          hidden,
          weight,
          logits,
          tokens,
          hidden_size,
          num_rows,
          threads,
          stream));
}

extern "C" int hipengine_qwen35_router_logits_bf16_f32w_wave0_tree(
    const uint16_t* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (hidden == nullptr || weight == nullptr || logits == nullptr || tokens != 1 ||
      hidden_size <= 0 || num_rows <= 0 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qwen35_router_logits_bf16_f32w_wave0_tree_kernel,
      dim3(static_cast<unsigned int>(num_rows), 1, 1),
      dim3(256, 1, 1),
      static_cast<size_t>(256) * sizeof(float),
      stream,
      hidden,
      weight,
      logits,
      hidden_size,
      num_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_logits_bf16_f32w_wave0_tree_anyorder(
    const uint16_t* hidden,
    const float* weight,
    float* logits,
    int32_t* completion_counter,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (hidden == nullptr || weight == nullptr || logits == nullptr ||
      completion_counter == nullptr || tokens != 1 || hidden_size <= 0 ||
      num_rows <= 0 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipExtLaunchKernelGGL(
      qwen35_router_logits_bf16_f32w_wave0_tree_anyorder_kernel,
      dim3(static_cast<unsigned int>(num_rows), 1, 1),
      dim3(256, 1, 1),
      static_cast<size_t>(256) * sizeof(float),
      stream,
      nullptr,
      nullptr,
      hipExtAnyOrderLaunch,
      hidden,
      weight,
      logits,
      completion_counter,
      hidden_size,
      num_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_logits_fp16_f32w(
    const half_t* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(launch_qwen35_router_logits(
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream));
}

extern "C" int hipengine_qwen35_router_logits_f32_f32w_token_tile4_dense_exact(
    const float* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (hidden == nullptr || weight == nullptr || logits == nullptr || tokens <= 0 ||
      hidden_size <= 0 || num_rows <= 0 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int tokens_per_block = 4;
  hipLaunchKernelGGL(
      (qwen35_router_logits_f32_token_tile_dense_exact_kernel<tokens_per_block>),
      dim3(
          static_cast<unsigned int>(num_rows),
          static_cast<unsigned int>((tokens + tokens_per_block - 1) / tokens_per_block)),
      dim3(256),
      256 * tokens_per_block * sizeof(float),
      stream,
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_logits_f32_f32w_token_tile4_dpp_exact(
    const float* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (hidden == nullptr || weight == nullptr || logits == nullptr || tokens <= 0 ||
      hidden_size <= 0 || num_rows <= 0 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (qwen35_router_logits_f32_token_tile4_dpp_exact_kernel<4>),
      dim3(static_cast<unsigned int>(num_rows),
           static_cast<unsigned int>((tokens + 3) / 4)),
      dim3(256), 256 * 4 * sizeof(float), stream,
      hidden, weight, logits, tokens, hidden_size, num_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_router_logits_f32_k2048_e256_vector_dpp_exact(
    const float* hidden, const float* weight, float* logits, int64_t tokens,
    int64_t hidden_size, int64_t num_rows, int64_t threads, hipStream_t stream) {
  if (!hidden || !weight || !logits || tokens < 33 || tokens > 4096 ||
      hidden_size != 2048 || num_rows != 256 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if ((reinterpret_cast<uintptr_t>(hidden) | reinterpret_cast<uintptr_t>(weight)) & 15) {
    return hipengine_qwen35_router_logits_f32_f32w_token_tile4_dense_exact(
        hidden, weight, logits, tokens, hidden_size, num_rows, threads, stream);
  }
  hipLaunchKernelGGL((qwen35_router_logits_f32_token_tile4_dpp_exact_kernel<4, true>),
      dim3(256, static_cast<unsigned int>((tokens + 3) / 4)), dim3(256),
      256 * 4 * sizeof(float), stream, hidden, weight, logits, tokens, 2048, 256);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_logits_f32_f32w_warp_reduce_dense_exact(
    const float* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  constexpr int warp_wpb = QWEN35_ROUTER_WARP_WPB;
  if (hidden == nullptr || weight == nullptr || logits == nullptr || tokens <= 0 ||
      hidden_size <= 0 || num_rows <= 0 || threads != warp_wpb * 32) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const size_t smem_bytes = static_cast<size_t>(hidden_size) * sizeof(float);
  if (smem_bytes > 64u * 1024u) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (qwen35_router_logits_f32_warp_reduce_dense_exact_kernel<warp_wpb>),
      dim3(
          static_cast<unsigned int>(num_rows),
          static_cast<unsigned int>((tokens + warp_wpb - 1) / warp_wpb)),
      dim3(warp_wpb * 32),
      smem_bytes,
      stream,
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_logits_f32_f32w(
    const float* hidden,
    const float* weight,
    float* logits,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  return static_cast<int>(launch_qwen35_router_logits(
      hidden,
      weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream));
}

extern "C" int hipengine_qwen35_router_select(
    const float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t logits_stride,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || logits_stride <= 0 || num_experts <= 0 || top_k <= 0 || top_k > 16 ||
      top_k > num_experts || num_experts > logits_stride || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qwen35_router_select_kernel,
      dim3(static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(num_experts) * sizeof(float),
      stream,
      logits,
      selected,
      routing,
      logits_stride,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_shared_coop_out_bf16(
    const uint16_t* hidden,
    const uint16_t* combined_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens != 1 || hidden_size <= 0 || num_rows <= 0 || num_experts <= 0 ||
      num_experts >= num_rows || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipError_t memset_err = hipMemsetAsync(selected, 0, sizeof(int32_t), stream);
  if (memset_err != hipSuccess) {
    return static_cast<int>(memset_err);
  }
  const int64_t shared_floats = (threads > num_experts) ? threads : num_experts;
  hipLaunchKernelGGL(
      (qwen35_router_topk_shared_coop_out_kernel<uint16_t>),
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(shared_floats) * sizeof(float),
      stream,
      hidden,
      combined_weight,
      logits,
      selected,
      routing,
      hidden_size,
      num_rows,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_shared_coop_out_fp16(
    const half_t* hidden,
    const uint16_t* combined_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens != 1 || hidden_size <= 0 || num_rows <= 0 || num_experts <= 0 ||
      num_experts >= num_rows || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipError_t memset_err = hipMemsetAsync(selected, 0, sizeof(int32_t), stream);
  if (memset_err != hipSuccess) {
    return static_cast<int>(memset_err);
  }
  const int64_t shared_floats = (threads > num_experts) ? threads : num_experts;
  hipLaunchKernelGGL(
      (qwen35_router_topk_shared_coop_out_kernel<half_t>),
      dim3(static_cast<unsigned int>(num_rows)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(shared_floats) * sizeof(float),
      stream,
      hidden,
      combined_weight,
      logits,
      selected,
      routing,
      hidden_size,
      num_rows,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_split_shared_coop_out_bf16(
    const uint16_t* hidden,
    const uint16_t* expert_weight,
    const uint16_t* shared_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens != 1 || hidden_size <= 0 || num_experts <= 0 || top_k <= 0 || top_k > 16 ||
      top_k > num_experts || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipError_t memset_err = hipMemsetAsync(selected, 0, sizeof(int32_t), stream);
  if (memset_err != hipSuccess) {
    return static_cast<int>(memset_err);
  }
  const int64_t shared_floats = (threads > num_experts) ? threads : num_experts;
  hipLaunchKernelGGL(
      (qwen35_router_topk_split_shared_coop_out_kernel<uint16_t>),
      dim3(static_cast<unsigned int>(num_experts + 1)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(shared_floats) * sizeof(float),
      stream,
      hidden,
      expert_weight,
      shared_weight,
      logits,
      selected,
      routing,
      hidden_size,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_split_shared_coop_out_bf16_f32w(
    const uint16_t* hidden,
    const float* expert_weight,
    const float* shared_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens != 1 || hidden_size <= 0 || hidden_size > 2048 || num_experts <= 0 ||
      top_k <= 0 || top_k > 16 || top_k > num_experts || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipError_t memset_err = hipMemsetAsync(selected, 0, sizeof(int32_t), stream);
  if (memset_err != hipSuccess) {
    return static_cast<int>(memset_err);
  }
  const int64_t shared_floats = (threads > num_experts) ? threads : num_experts;
  hipLaunchKernelGGL(
      (qwen35_router_topk_split_shared_coop_out_f32w_kernel<uint16_t, false>),
      dim3(static_cast<unsigned int>(num_experts + 1)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(shared_floats) * sizeof(float),
      stream,
      hidden,
      expert_weight,
      shared_weight,
      logits,
      selected,
      routing,
      reinterpret_cast<int32_t*>(selected),
      hidden_size,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_split_shared_coop_out_bf16_f32w_persistent(
    const uint16_t* hidden,
    const float* expert_weight,
    const float* shared_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int32_t* completion_counter,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens != 1 || hidden_size <= 0 || hidden_size > 2048 || num_experts <= 0 ||
      top_k <= 0 || top_k > 16 || top_k > num_experts || threads != 256 ||
      completion_counter == nullptr) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t shared_floats = (threads > num_experts) ? threads : num_experts;
  hipLaunchKernelGGL(
      (qwen35_router_topk_split_shared_coop_out_f32w_kernel<uint16_t, true>),
      dim3(static_cast<unsigned int>(num_experts + 1)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(shared_floats) * sizeof(float),
      stream,
      hidden,
      expert_weight,
      shared_weight,
      logits,
      selected,
      routing,
      completion_counter,
      hidden_size,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_split_shared_coop_out_fp16(
    const half_t* hidden,
    const uint16_t* expert_weight,
    const uint16_t* shared_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens != 1 || hidden_size <= 0 || num_experts <= 0 || top_k <= 0 || top_k > 16 ||
      top_k > num_experts || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipError_t memset_err = hipMemsetAsync(selected, 0, sizeof(int32_t), stream);
  if (memset_err != hipSuccess) {
    return static_cast<int>(memset_err);
  }
  const int64_t shared_floats = (threads > num_experts) ? threads : num_experts;
  hipLaunchKernelGGL(
      (qwen35_router_topk_split_shared_coop_out_kernel<half_t>),
      dim3(static_cast<unsigned int>(num_experts + 1)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(shared_floats) * sizeof(float),
      stream,
      hidden,
      expert_weight,
      shared_weight,
      logits,
      selected,
      routing,
      hidden_size,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_shared_sigmoid_out_bf16(
    const uint16_t* hidden,
    const uint16_t* combined_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 1 || hidden_size <= 0 || num_rows <= 0 || num_experts <= 0 ||
      num_experts >= num_rows || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const hipError_t logits_err = launch_qwen35_router_logits(
      hidden,
      combined_weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream);
  if (logits_err != hipSuccess) {
    return static_cast<int>(logits_err);
  }
  hipLaunchKernelGGL(
      qwen35_router_select_sigmoid_shared_kernel,
      dim3(static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(num_experts) * sizeof(float),
      stream,
      logits,
      selected,
      routing,
      num_rows,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_shared_sigmoid_out_fp16(
    const half_t* hidden,
    const uint16_t* combined_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 1 || hidden_size <= 0 || num_rows <= 0 || num_experts <= 0 ||
      num_experts >= num_rows || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const hipError_t logits_err = launch_qwen35_router_logits(
      hidden,
      combined_weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream);
  if (logits_err != hipSuccess) {
    return static_cast<int>(logits_err);
  }
  hipLaunchKernelGGL(
      qwen35_router_select_sigmoid_shared_kernel,
      dim3(static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(num_experts) * sizeof(float),
      stream,
      logits,
      selected,
      routing,
      num_rows,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_shared_out_bf16(
    const uint16_t* hidden,
    const uint16_t* combined_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 || num_experts <= 0 ||
      num_experts >= num_rows || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const hipError_t logits_err = launch_qwen35_router_logits(
      hidden,
      combined_weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream);
  if (logits_err != hipSuccess) {
    return static_cast<int>(logits_err);
  }
  hipLaunchKernelGGL(
      qwen35_router_select_kernel,
      dim3(static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(num_experts) * sizeof(float),
      stream,
      logits,
      selected,
      routing,
      num_rows,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen35_router_topk_shared_out_fp16(
    const half_t* hidden,
    const uint16_t* combined_weight,
    float* logits,
    int64_t* selected,
    float* routing,
    int64_t tokens,
    int64_t hidden_size,
    int64_t num_rows,
    int64_t num_experts,
    int64_t top_k,
    int64_t threads,
    hipStream_t stream) {
  if (tokens <= 0 || hidden_size <= 0 || num_rows <= 0 || num_experts <= 0 ||
      num_experts >= num_rows || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const hipError_t logits_err = launch_qwen35_router_logits(
      hidden,
      combined_weight,
      logits,
      tokens,
      hidden_size,
      num_rows,
      threads,
      stream);
  if (logits_err != hipSuccess) {
    return static_cast<int>(logits_err);
  }
  hipLaunchKernelGGL(
      qwen35_router_select_kernel,
      dim3(static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(num_experts) * sizeof(float),
      stream,
      logits,
      selected,
      routing,
      num_rows,
      num_experts,
      top_k);
  return static_cast<int>(hipGetLastError());
}

// Fused router select + activation cast (2026-10-08 dispatch-gap fusion).
//
// The decode MoE path launches two independent kernels back to back per
// layer: the block-parallel top-k/softmax router select and an elementwise
// f32->bf16 cast of the same token's hidden activation. Inside the per-layer
// MoE graph replay each launch pays the graph node-to-node dispatch gap, so
// this kernel folds the cast into the select block: after the router selection
// completes (the same qwen35_router_select_from_logits device function,
// bit-identical), the same block casts the token's hidden_size values with the
// same round-to-nearest-even bf16 conversion the cast kernel uses
// (float_to_bf16_bits). Selection indices, routing weights and cast bits are
// all bit-identical to the unfused pair; only the launch boundary is removed.
__device__ inline uint16_t router_fused_float_to_bf16_bits(float value) {
  union {
    float f32;
    uint32_t u32;
  } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

__global__ void qwen35_router_select_cast_bf16_kernel(
    const float* __restrict__ logits,
    int64_t* __restrict__ selected,
    float* __restrict__ routing,
    const float* __restrict__ hidden_f32,
    uint16_t* __restrict__ hidden_bf16,
    int64_t logits_stride,
    int64_t num_experts,
    int64_t top_k,
    int64_t hidden_size) {
  extern __shared__ float shared_logits[];
  const int64_t token = blockIdx.x;
  qwen35_router_select_from_logits(
      logits + token * logits_stride,
      selected,
      routing,
      shared_logits,
      token,
      logits_stride,
      num_experts,
      top_k);
  // The select device function ends with a thread-0 softmax; join the block
  // before the cast so no thread is still inside the top-k shared-memory
  // protocol while the cast reuses the same threads.
  __syncthreads();
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hidden_size;
       i += static_cast<int64_t>(blockDim.x)) {
    hidden_bf16[token * hidden_size + i] =
        router_fused_float_to_bf16_bits(hidden_f32[token * hidden_size + i]);
  }
}

extern "C" int hipengine_qwen35_router_select_cast_bf16(
    const float* logits,
    int64_t* selected,
    float* routing,
    const float* hidden_f32,
    uint16_t* hidden_bf16,
    int64_t tokens,
    int64_t logits_stride,
    int64_t num_experts,
    int64_t top_k,
    int64_t hidden_size,
    int threads,
    hipStream_t stream) {
  if (tokens <= 0 || logits_stride <= 0 || num_experts <= 0 || top_k <= 0 ||
      top_k > 16 || top_k > num_experts || hidden_size <= 0 ||
      !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      qwen35_router_select_cast_bf16_kernel,
      dim3(static_cast<unsigned int>(tokens)),
      dim3(static_cast<unsigned int>(threads)),
      static_cast<size_t>(num_experts) * sizeof(float),
      stream,
      logits,
      selected,
      routing,
      hidden_f32,
      hidden_bf16,
      logits_stride,
      num_experts,
      top_k,
      hidden_size);
  return static_cast<int>(hipGetLastError());
}
