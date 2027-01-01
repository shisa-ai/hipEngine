// Qwen3-VL-compatible vision primitives for Qwen4Exp basic image support.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using h16 = _Float16 __attribute__((ext_vector_type(16)));
// Bilinear position rows in block-major patch order, plus the patch bias, on top of the patch embedding.
__global__ void vision_position_bias_kernel(const float* __restrict__ pos, const float* __restrict__ bias,
                                            float* __restrict__ io, int grid_h, int grid_w, int hidden) {
  const int64_t total = (int64_t)grid_h * grid_w * hidden;
  const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const int c = (int)(index % hidden), r = (int)(index / hidden);
  const int bw = grid_w / 2;
  const int block = r / 4, sub = r % 4;
  const int by = block / bw, bx = block % bw;
  const int gy = by * 2 + (sub >> 1), gx = bx * 2 + (sub & 1);
  const int side = 48;
  const float sy = (float)gy * (side - 1) / (float)(grid_h > 1 ? grid_h - 1 : 1);
  const float sx = (float)gx * (side - 1) / (float)(grid_w > 1 ? grid_w - 1 : 1);
  const int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
  const int y1 = y0 + 1 < side ? y0 + 1 : side - 1;
  const int x1 = x0 + 1 < side ? x0 + 1 : side - 1;
  const float wy = sy - (float)y0, wx = sx - (float)x0;
  const float v00 = pos[((int64_t)y0 * side + x0) * hidden + c];
  const float v01 = pos[((int64_t)y0 * side + x1) * hidden + c];
  const float v10 = pos[((int64_t)y1 * side + x0) * hidden + c];
  const float v11 = pos[((int64_t)y1 * side + x1) * hidden + c];
  const float top = v00 * (1.f - wx) + v01 * wx;
  const float bot = v10 * (1.f - wx) + v11 * wx;
  io[index] = (io[index] + bias[c]) + (top * (1.f - wy) + bot * wy);
}



// BF16 row-major to the FP16 operand layout of hy4_vision::pack_rows, in one pass.
__global__ void vision_pack_bf16_kernel(const uint16_t* __restrict__ src, h16* __restrict__ packed, int rows, int tiles) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)rows * tiles) return;
  const int row = (int)(i / tiles), t = (int)(i % tiles);
  const uint16_t* s = src + ((int64_t)row * tiles + t) * 16;
  uint4 a = *reinterpret_cast<const uint4*>(s);
  uint4 b = *reinterpret_cast<const uint4*>(s + 8);
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  h16 v;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[2 * j] = (_Float16)__builtin_bit_cast(float, w[j] << 16);
    v[2 * j + 1] = (_Float16)__builtin_bit_cast(float, w[j] & 0xffff0000u);
  }
  packed[(int64_t)t * rows + row] = v;
}

__global__ void vision_layernorm_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t rows,
    int64_t features,
    float eps) {
  __shared__ float sums[256];
  __shared__ float squares[256];
  __shared__ float mean;
  __shared__ float inv_std;
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  float sum = 0.0f;
  float square = 0.0f;
  for (int64_t col = threadIdx.x; col < features; col += blockDim.x) {
    const float value = input[row * features + col];
    sum += value;
    square += value * value;
  }
  sums[threadIdx.x] = sum;
  squares[threadIdx.x] = square;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
      squares[threadIdx.x] += squares[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    mean = sums[0] / static_cast<float>(features);
    const float variance = squares[0] / static_cast<float>(features) - mean * mean;
    inv_std = rsqrtf(fmaxf(variance, 0.0f) + eps);
  }
  __syncthreads();
  for (int64_t col = threadIdx.x; col < features; col += blockDim.x) {
    const float value = (input[row * features + col] - mean) * inv_std;
    output[row * features + col] = value * weight[col] + bias[col];
  }
}

__global__ void vision_add_bias_residual_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ output,
    int64_t elements,
    int64_t features) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  float value = input[index] + bias[index % features];
  if (residual) value += residual[index];
  output[index] = value;
}

__global__ void vision_bias_gelu_tanh_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t elements,
    int64_t features) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const float x = input[index] + bias[index % features];
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  output[index] = 0.5f * x * (1.0f + tanhf(inner));
}

__device__ inline void rotate_pair(
    float x0,
    float x1,
    int pair,
    int pos_h,
    int pos_w,
    float* y0,
    float* y1) {
  const int local = pair < 18 ? pair : pair - 18;
  const int position = pair < 18 ? pos_h : pos_w;
  const float theta_scale = powf(10000.0f, -2.0f / 36.0f);
  const float theta = static_cast<float>(position) * powf(theta_scale, static_cast<float>(local));
  const float c = cosf(theta);
  const float s = sinf(theta);
  *y0 = x0 * c - x1 * s;
  *y1 = x0 * s + x1 * c;
}

// Correctness-first full non-causal attention. One thread owns one (query,head)
// row so FP32 score/softmax/value order is explicit and independent.
__global__ void vision_attention_f32_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ qkv_bias,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    float* __restrict__ output,
    int64_t tokens,
    int64_t heads,
    int64_t head_dim,
    float scale) {
  if (threadIdx.x != 0) return;
  const int64_t query = blockIdx.x / heads;
  const int64_t head = blockIdx.x % heads;
  if (query >= tokens || head_dim != 72) return;
  const int64_t hidden = heads * head_dim;
  const int64_t q_base = query * 3 * hidden + head * head_dim;
  float maximum = -INFINITY;
  for (int64_t key = 0; key < tokens; ++key) {
    const int64_t k_base = key * 3 * hidden + hidden + head * head_dim;
    float dot = 0.0f;
    for (int pair = 0; pair < 36; ++pair) {
      float q0, q1, k0, k1;
      rotate_pair(
          qkv[q_base + pair] + qkv_bias[head * head_dim + pair],
          qkv[q_base + pair + 36] + qkv_bias[head * head_dim + pair + 36],
          pair, pos_h[query], pos_w[query], &q0, &q1);
      rotate_pair(
          qkv[k_base + pair] + qkv_bias[hidden + head * head_dim + pair],
          qkv[k_base + pair + 36] + qkv_bias[hidden + head * head_dim + pair + 36],
          pair, pos_h[key], pos_w[key], &k0, &k1);
      dot += q0 * k0 + q1 * k1;
    }
    maximum = fmaxf(maximum, dot * scale);
  }
  float denominator = 0.0f;
  float accum[72] = {};
  for (int64_t key = 0; key < tokens; ++key) {
    const int64_t k_base = key * 3 * hidden + hidden + head * head_dim;
    const int64_t v_base = key * 3 * hidden + 2 * hidden + head * head_dim;
    float dot = 0.0f;
    for (int pair = 0; pair < 36; ++pair) {
      float q0, q1, k0, k1;
      rotate_pair(
          qkv[q_base + pair] + qkv_bias[head * head_dim + pair],
          qkv[q_base + pair + 36] + qkv_bias[head * head_dim + pair + 36],
          pair, pos_h[query], pos_w[query], &q0, &q1);
      rotate_pair(
          qkv[k_base + pair] + qkv_bias[hidden + head * head_dim + pair],
          qkv[k_base + pair + 36] + qkv_bias[hidden + head * head_dim + pair + 36],
          pair, pos_h[key], pos_w[key], &k0, &k1);
      dot += q0 * k0 + q1 * k1;
    }
    const float probability = expf(dot * scale - maximum);
    denominator += probability;
    for (int dim = 0; dim < 72; ++dim) {
      accum[dim] += probability *
          (qkv[v_base + dim] + qkv_bias[2 * hidden + head * head_dim + dim]);
    }
  }
  for (int dim = 0; dim < 72; ++dim) {
    output[query * hidden + head * head_dim + dim] = accum[dim] / denominator;
  }
}

// The bias and the rotation of the attention's projections, once per token, to three arrays [token][head][72]. Pair i of a
// head is values i and i + 36; the first 18 turn with the row of the patch, the others with its column.
__global__ void vision_rotate_f32_kernel(
    const float* __restrict__ qkv, const float* __restrict__ qkv_bias, const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w, float* __restrict__ query, float* __restrict__ key, float* __restrict__ value,
    int64_t tokens, int64_t heads) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t hidden = heads * 72;
  if (index >= tokens * hidden) return;
  const int64_t token = index / hidden, channel = index % hidden;
  const float* row = qkv + token * 3 * hidden + channel;
  const float* bias = qkv_bias + channel;
  value[index] = row[2 * hidden] + bias[2 * hidden];
  const int pair = static_cast<int>(channel % 72);
  if (pair >= 36) return;
  rotate_pair(row[0] + bias[0], row[36] + bias[36], pair, pos_h[token], pos_w[token], &query[index], &query[index + 36]);
  rotate_pair(row[hidden] + bias[hidden], row[hidden + 36] + bias[hidden + 36], pair, pos_h[token], pos_w[token],
              &key[index], &key[index + 36]);
}


__device__ __forceinline__ float vision_warp_sum(float v) {
  for (int off = 16; off; off >>= 1) v += __shfl_down(v, off, 32);
  return __shfl(v, 0, 32);
}

__global__ void vision_layernorm_warp_kernel(
    const float* __restrict__ input, const float* __restrict__ weight, const float* __restrict__ bias,
    float* __restrict__ output, int64_t rows, int64_t features, float eps) {
  const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  if (warp >= rows) return;
  const float* xr = input + (int64_t)warp * features;
  float* yr = output + (int64_t)warp * features;
  const bool vec = (features & 3) == 0 &&
      ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output) |
        reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(bias)) & 15) == 0;
  if (vec) {
    const int n4 = (int)(features >> 2);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float sum = 0.f, square = 0.f;
    for (int i = lane; i < n4; i += 32) {
      float4 v = x4[i];
      sum += v.x + v.y + v.z + v.w;
      square += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum = vision_warp_sum(sum);
    square = vision_warp_sum(square);
    const float mean = sum / (float)features;
    const float variance = square / (float)features - mean * mean;
    const float inv = rsqrtf(fmaxf(variance, 0.0f) + eps);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    float4* y4 = reinterpret_cast<float4*>(yr);
    for (int i = lane; i < n4; i += 32) {
      float4 v = x4[i], ww = w4[i], bb = b4[i];
      float4 o = {(v.x - mean) * inv * ww.x + bb.x, (v.y - mean) * inv * ww.y + bb.y,
                  (v.z - mean) * inv * ww.z + bb.z, (v.w - mean) * inv * ww.w + bb.w};
      y4[i] = o;
    }
  } else {
    float sum = 0.f, square = 0.f;
    for (int64_t c = lane; c < features; c += 32) {
      float v = xr[c];
      sum += v;
      square += v * v;
    }
    sum = vision_warp_sum(sum);
    square = vision_warp_sum(square);
    const float mean = sum / (float)features;
    const float variance = square / (float)features - mean * mean;
    const float inv = rsqrtf(fmaxf(variance, 0.0f) + eps);
    for (int64_t c = lane; c < features; c += 32) {
      yr[c] = (xr[c] - mean) * inv * weight[c] + bias[c];
    }
  }
}

__global__ void vision_add_bias_residual_vec_kernel(
    const float* __restrict__ input, const float* __restrict__ bias, const float* __restrict__ residual,
    float* __restrict__ output, int64_t elements4, int64_t features) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements4) return;
  const float4* x4 = reinterpret_cast<const float4*>(input);
  const float4* b4 = reinterpret_cast<const float4*>(bias);
  const float4* r4 = residual ? reinterpret_cast<const float4*>(residual) : nullptr;
  float4* y4 = reinterpret_cast<float4*>(output);
  const int64_t bi = (i * 4) % features >> 2;
  float4 v = x4[i], bb = b4[bi];
  v.x += bb.x; v.y += bb.y; v.z += bb.z; v.w += bb.w;
  if (r4) {
    float4 rr = r4[i];
    v.x += rr.x; v.y += rr.y; v.z += rr.z; v.w += rr.w;
  }
  y4[i] = v;
}

__global__ void vision_bias_gelu_vec_kernel(
    const float* __restrict__ input, const float* __restrict__ bias, float* __restrict__ output,
    int64_t elements4, int64_t features) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements4) return;
  const float4* x4 = reinterpret_cast<const float4*>(input);
  const float4* b4 = reinterpret_cast<const float4*>(bias);
  float4* y4 = reinterpret_cast<float4*>(output);
  const int64_t bi = (i * 4) % features >> 2;
  float4 v = x4[i], bb = b4[bi];
  v.x += bb.x; v.y += bb.y; v.z += bb.z; v.w += bb.w;
  float4 o;
  float* vv = &v.x; float* oo = &o.x;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = vv[j];
    oo[j] = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  }
  y4[i] = o;
}

__global__ void vision_rotate_f32_pair_kernel(
    const float* __restrict__ qkv, const float* __restrict__ qkv_bias, const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w, float* __restrict__ query, float* __restrict__ key, float* __restrict__ value,
    int64_t tokens, int64_t heads) {
  const int64_t hidden = heads * 72;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tokens * 36) return;
  const int64_t token = idx / 36;
  const int pair = (int)(idx % 36);
  const int local = pair < 18 ? pair : pair - 18;
  const int pos = pair < 18 ? pos_h[token] : pos_w[token];
  const float theta_scale = powf(10000.0f, -2.0f / 36.0f);
  const float angle = (float)pos * powf(theta_scale, (float)local);
  float sn, cs;
  sincosf(angle, &sn, &cs);
  const float* row = qkv + token * 3 * hidden;
  const float* b = qkv_bias;
  const int64_t out_base = token * hidden;
  for (int h = 0; h < heads; ++h) {
    const int c = h * 72 + pair, c1 = c + 36;
    const float q0 = row[c] + b[c], q1 = row[c1] + b[c1];
    query[out_base + c] = q0 * cs - q1 * sn;
    query[out_base + c1] = q1 * cs + q0 * sn;
    const float k0 = row[hidden + c] + b[hidden + c], k1 = row[hidden + c1] + b[hidden + c1];
    key[out_base + c] = k0 * cs - k1 * sn;
    key[out_base + c1] = k1 * cs + k0 * sn;
    value[out_base + c] = row[2 * hidden + c] + b[2 * hidden + c];
    value[out_base + c1] = row[2 * hidden + c1] + b[2 * hidden + c1];
  }
}

}  // namespace

extern "C" int hipengine_qwen4_exp_vision_pack_bf16(
    const void* src, void* packed, int64_t rows, int64_t cols, hipStream_t stream) {
  if (!src || !packed || rows <= 0 || cols <= 0 || cols % 16) return static_cast<int>(hipErrorInvalidValue);
  const int64_t elements = rows * (cols / 16);
  vision_pack_bf16_kernel<<<dim3(static_cast<uint32_t>((elements + 255) / 256)), dim3(256), 0, stream>>>(
      static_cast<const uint16_t*>(src), static_cast<h16*>(packed), static_cast<int>(rows), static_cast<int>(cols / 16));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_vision_position_bias_f32(
    const void* pos, const void* bias, void* io, int64_t grid_h, int64_t grid_w, int64_t hidden,
    hipStream_t stream) {
  if (!pos || !bias || !io || grid_h <= 0 || grid_w <= 0 || hidden <= 0) return static_cast<int>(hipErrorInvalidValue);
  const int64_t elements = grid_h * grid_w * hidden;
  vision_position_bias_kernel<<<dim3(static_cast<uint32_t>((elements + 255) / 256)), dim3(256), 0, stream>>>(
      static_cast<const float*>(pos), static_cast<const float*>(bias), static_cast<float*>(io),
      static_cast<int>(grid_h), static_cast<int>(grid_w), static_cast<int>(hidden));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_vision_rotate_f32(
    const void* qkv, const void* qkv_bias, const void* pos_h, const void* pos_w, void* query, void* key, void* value,
    int64_t tokens, int64_t heads, hipStream_t stream) {
  if (!qkv || !qkv_bias || !pos_h || !pos_w || !query || !key || !value || tokens <= 0 || heads <= 0)
    return static_cast<int>(hipErrorInvalidValue);
  vision_rotate_f32_pair_kernel<<<dim3(static_cast<uint32_t>((tokens * 36 + 255) / 256)), dim3(256), 0, stream>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(qkv_bias), static_cast<const int32_t*>(pos_h),
      static_cast<const int32_t*>(pos_w), static_cast<float*>(query), static_cast<float*>(key),
      static_cast<float*>(value), tokens, heads);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_vision_layernorm_f32(
    const void* input, const void* weight, const void* bias, void* output,
    int64_t rows, int64_t features, float eps, hipStream_t stream) {
  if (!input || !weight || !bias || !output || rows <= 0 || features <= 0 || eps <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  vision_layernorm_warp_kernel<<<dim3(static_cast<uint32_t>((rows + 7) / 8)), dim3(256), 0, stream>>>(
      static_cast<const float*>(input), static_cast<const float*>(weight),
      static_cast<const float*>(bias), static_cast<float*>(output), rows, features, eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_vision_add_bias_residual_f32(
    const void* input, const void* bias, const void* residual, void* output,
    int64_t rows, int64_t features, hipStream_t stream) {
  if (!input || !bias || !output || rows <= 0 || features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t elements = rows * features;
  const bool vec = (features & 3) == 0 &&
      ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(bias) |
        reinterpret_cast<uintptr_t>(output) | (residual ? reinterpret_cast<uintptr_t>(residual) : 0)) & 15) == 0;
  if (vec) {
    const int64_t elements4 = elements >> 2;
    vision_add_bias_residual_vec_kernel<<<dim3(static_cast<uint32_t>((elements4 + 255) / 256)), dim3(256), 0, stream>>>(
        static_cast<const float*>(input), static_cast<const float*>(bias),
        static_cast<const float*>(residual), static_cast<float*>(output), elements4, features);
  } else {
    vision_add_bias_residual_f32_kernel<<<dim3(static_cast<uint32_t>((elements + 255) / 256)), dim3(256), 0, stream>>>(
        static_cast<const float*>(input), static_cast<const float*>(bias),
        static_cast<const float*>(residual), static_cast<float*>(output), elements, features);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_vision_bias_gelu_tanh_f32(
    const void* input, const void* bias, void* output,
    int64_t rows, int64_t features, hipStream_t stream) {
  if (!input || !bias || !output || rows <= 0 || features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t elements = rows * features;
  const bool vec = (features & 3) == 0 &&
      ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(bias) |
        reinterpret_cast<uintptr_t>(output)) & 15) == 0;
  if (vec) {
    const int64_t elements4 = elements >> 2;
    vision_bias_gelu_vec_kernel<<<dim3(static_cast<uint32_t>((elements4 + 255) / 256)), dim3(256), 0, stream>>>(
        static_cast<const float*>(input), static_cast<const float*>(bias),
        static_cast<float*>(output), elements4, features);
  } else {
    vision_bias_gelu_tanh_f32_kernel<<<dim3(static_cast<uint32_t>((elements + 255) / 256)), dim3(256), 0, stream>>>(
        static_cast<const float*>(input), static_cast<const float*>(bias),
        static_cast<float*>(output), elements, features);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_vision_attention_f32(
    const void* qkv, const void* qkv_bias, const void* pos_h, const void* pos_w,
    void* output, int64_t tokens, int64_t heads, int64_t head_dim,
    float scale, hipStream_t stream) {
  if (!qkv || !qkv_bias || !pos_h || !pos_w || !output || tokens <= 0 ||
      heads <= 0 || head_dim != 72 || scale <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  vision_attention_f32_kernel<<<dim3(static_cast<uint32_t>(tokens * heads)), dim3(1), 0, stream>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(qkv_bias),
      static_cast<const int32_t*>(pos_h), static_cast<const int32_t*>(pos_w),
      static_cast<float*>(output), tokens, heads, head_dim, scale);
  return static_cast<int>(hipGetLastError());
}
