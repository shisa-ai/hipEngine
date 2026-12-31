// Vision transformer primitives with FP16 matrix operands and FP32 accumulation.
// Every reduction axis is packed in vectors of 16, one contiguous WMMA operand.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f8 wmma(h16 a, h16 b, f8 acc) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
}

// The value held by the same matrix lane in the wave's other half.
__device__ __forceinline__ uint32_t swap_halves(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, false);
}
__device__ __forceinline__ float swap_halves(float v) {
  return __builtin_bit_cast(float, swap_halves(__builtin_bit_cast(uint32_t, v)));
}

// packed[t][row][j] = x[row][t * 16 + j]
__global__ void pack_rows(const float* __restrict__ x, h16* __restrict__ packed, int rows, int tiles) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)rows * tiles) return;
  const int row = i / tiles, t = i % tiles;
  const float* src = x + ((int64_t)row * tiles + t) * 16;
  h16 v;
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = src[j];
  packed[(int64_t)t * rows + row] = v;
}

// y[row][col] = act(sum_k x[row][k] * w[col][k] + bias[col]) over 128 by 128 output tiles.
template<bool Gelu>
__global__ void linear_wmma(const h16* __restrict__ x, const h16* __restrict__ w, const float* __restrict__ bias,
                            float* __restrict__ y, int rows, int cols, int tiles) {
  __shared__ h16 panel[256];
  const int tid = threadIdx.x, lane = tid & 15, wave = tid / 32;
  const int row = blockIdx.y * 128, col = blockIdx.x * 128, m = (wave / 2) * 32, n = (wave % 2) * 64;
  f8 acc[2][4] = {};
  for (int t = 0; t < tiles; ++t) {
    if (tid < 128) panel[tid] = row + tid < rows ? x[(int64_t)t * rows + row + tid] : h16{};
    else panel[tid] = col + tid - 128 < cols ? w[(int64_t)t * cols + col + tid - 128] : h16{};
    __syncthreads();
    const h16 a0 = panel[m + lane], a1 = panel[m + 16 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const h16 b = panel[128 + n + j * 16 + lane];
      acc[0][j] = wmma(a0, b, acc[0][j]);
      acc[1][j] = wmma(a1, b, acc[1][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = col + n + j * 16 + lane;
    if (c >= cols) continue;
    const float b = bias[c];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int r = row + m + i * 16 + 2 * l + ((tid >> 4) & 1);
        if (r >= rows) continue;
        float v = acc[i][j][l] + b;
        if (Gelu) v *= .5f * erfcf(v * -.70710678118654752f);
        y[(int64_t)r * cols + c] = v;
      }
    }
  }
}

// y[row][col] = sum_k x[row][k] * w[col][k] * scale, on top of what y holds if kAdd.
template<bool kAdd>
__global__ void product_wmma(const h16* __restrict__ x, const h16* __restrict__ w, float* __restrict__ y, int rows,
                             int cols, int tiles, float scale) {
  __shared__ h16 panel[256];
  const int tid = threadIdx.x, lane = tid & 15, wave = tid / 32;
  const int row = blockIdx.y * 128, col = blockIdx.x * 128, m = (wave / 2) * 32, n = (wave % 2) * 64;
  f8 acc[2][4] = {};
  for (int t = 0; t < tiles; ++t) {
    if (tid < 128) panel[tid] = row + tid < rows ? x[(int64_t)t * rows + row + tid] : h16{};
    else panel[tid] = col + tid - 128 < cols ? w[(int64_t)t * cols + col + tid - 128] : h16{};
    __syncthreads();
    const h16 a0 = panel[m + lane], a1 = panel[m + 16 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const h16 b = panel[128 + n + j * 16 + lane];
      acc[0][j] = wmma(a0, b, acc[0][j]);
      acc[1][j] = wmma(a1, b, acc[1][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = col + n + j * 16 + lane;
    if (c >= cols) continue;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int r = row + m + i * 16 + 2 * l + ((tid >> 4) & 1);
        if (r >= rows) continue;
        float* at = y + (int64_t)r * cols + c;
        *at = kAdd ? *at + acc[i][j][l] * scale : acc[i][j][l] * scale;
      }
    }
  }
}

// packed[col / 16][row][col % 16] = silu(x . gate[col]) * (x . up[col]) * scale: a gated feed-forward's hidden
// rows, as the operand of the product that follows. The scale keeps them in the range of FP16.
template<bool Gelu>
__global__ void gated_wmma(const h16* __restrict__ x, const h16* __restrict__ gate, const h16* __restrict__ up,
                           _Float16* __restrict__ packed, int rows, int cols, int tiles, float scale) {
  __shared__ h16 panel[384];
  const int tid = threadIdx.x, lane = tid & 15, wave = tid / 32;
  const int row = blockIdx.y * 128, col = blockIdx.x * 128, m = (wave / 2) * 32, n = (wave % 2) * 64;
  f8 acc[2][2][4] = {};
  for (int t = 0; t < tiles; ++t) {
    const int c = col + tid % 128;
    if (tid < 128) {
      panel[tid] = row + tid < rows ? x[(int64_t)t * rows + row + tid] : h16{};
      panel[256 + tid] = c < cols ? up[(int64_t)t * cols + c] : h16{};
    } else {
      panel[tid] = c < cols ? gate[(int64_t)t * cols + c] : h16{};
    }
    __syncthreads();
    const h16 a0 = panel[m + lane], a1 = panel[m + 16 + lane];
#pragma unroll
    for (int side = 0; side < 2; ++side) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const h16 b = panel[128 + side * 128 + n + j * 16 + lane];
        acc[side][0][j] = wmma(a0, b, acc[side][0][j]);
        acc[side][1][j] = wmma(a1, b, acc[side][1][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = col + n + j * 16 + lane;
    if (c >= cols) continue;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int r = row + m + i * 16 + 2 * l + ((tid >> 4) & 1);
        if (r >= rows) continue;
        const float g = acc[0][i][j][l];
        const float act = Gelu ? .5f * g * (1.f + tanhf(.7978845608028654f * (g + .044715f * g * g * g)))
                               : g / (1.f + expf(-g));
        packed[((int64_t)(c / 16) * rows + r) * 16 + lane] = (_Float16)(act * acc[1][i][j][l] * scale);
      }
    }
  }
}

// Head-major operands of one attention: rows of [dim] padded to whole tiles, or
// columns of values packed along the tokens.
template<bool Value>
__global__ void pack_heads(const float* __restrict__ x, h16* __restrict__ packed, int tokens, int heads, int dim,
                           int tiles) {
  const int hidden = heads * dim, depth = (tokens + 15) / 16, wide = tiles * 16;
  h16 v = {};
  if (Value) {  // packed[head][t][channel][j] = x[t * 16 + j][head][channel]
    const int column = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (column >= heads * wide || t >= depth) return;
    const int c = column % wide, h = column / wide;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (c < dim && t * 16 + j < tokens) v[j] = x[(int64_t)(t * 16 + j) * hidden + h * dim + c];
    packed[((int64_t)h * depth + t) * wide + c] = v;
  } else {  // packed[head][t][token][j] = x[token][head][t * 16 + j]
    // A group moves 32 tokens of 8 operands, so that it reads and writes runs of 512 bytes or more, and the
    // groups of a grid row read whole tokens. In the order of the output every thread read another token,
    // 8 KB apart for 2,048 channels: 92 ms for 12,100 tokens on a Radeon 8060S instead of 1.2.
    const int token = blockIdx.y * 32 + threadIdx.x / 8, operand = blockIdx.x * 8 + threadIdx.x % 8;
    if (token >= tokens || operand >= heads * tiles) return;
    const int t = operand % tiles;
    const float* src = x + (int64_t)token * hidden + operand / tiles * dim + t * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (t * 16 + j < dim) v[j] = src[j];
    packed[(int64_t)operand * tokens + token] = v;
  }
}

// One head and 128 queries per group, 16 queries per wave; a second tile per
// wave would spill registers. A first sweep over every kStride-th key block
// estimates each query's largest score. The full sweep applies the softmax
// relative to it, which FP16 weights represent while the true peak is less than
// kHeadroom above; otherwise the group repeats the sweep from the peaks it found.
constexpr int kKeys = 32, kStride = 8;  // Keys per step.
constexpr float kHeadroom = 8.f;
template<int kDepth>  // Head width in tiles.
__global__ void attention_wmma(const float* __restrict__ q, const h16* __restrict__ k, const h16* __restrict__ v,
                               float* __restrict__ out, int tokens, int heads, int dim, float scale) {
  __shared__ h16 key[kDepth * kKeys];
  __shared__ h16 value[kDepth * kKeys];
  __shared__ int retry[2];
  __shared__ float sums[128];
  const int tid = threadIdx.x, lane = tid & 15, half = (tid >> 4) & 1, wave = tid / 32;
  const int h = blockIdx.y, first = blockIdx.x * 128 + wave * 16, depth = (tokens + 15) / 16;
  const h16* hk = k + (int64_t)h * kDepth * tokens;
  const h16* hv = v + (int64_t)h * depth * kDepth * 16;
  const int token = first + lane;
  const float* qrow = token < tokens ? q + (int64_t)token * (heads * dim) + h * dim : q;
  h16 query[kDepth];
#pragma unroll
  for (int t = 0; t < kDepth; ++t) {
    h16 v = {};
    if (token < tokens) {
#pragma unroll
      for (int j = 0; j < 16; ++j)
        if (t * 16 + j < dim) v[j] = qrow[t * 16 + j];
    }
    query[t] = v;
  }
  float origin = 0.f, total = 0.f, peak = -INFINITY;
  f8 acc[kDepth] = {};
  retry[0] = 0;
  for (int sweep = 0;; ++sweep) {
    const int step = sweep ? kKeys : kKeys * kStride;
    peak = -INFINITY;
    total = 0.f;
#pragma unroll
    for (int t = 0; t < kDepth; ++t) acc[t] = f8{};
    for (int start = 0; start < tokens; start += step) {
      if (tid < kDepth * kKeys) {
        const int r = start + tid % kKeys;
        key[tid] = r < tokens ? hk[tid / kKeys * tokens + r] : h16{};
        const int block = start / 16 + tid / (kDepth * 16);
        if (sweep) value[tid] = block < depth ? hv[block * kDepth * 16 + tid % (kDepth * 16)] : h16{};
      }
      __syncthreads();
#pragma unroll
      for (int b = 0; b < kKeys / 16; ++b) {
        const int base = start + b * 16 + half;
        f8 s = {};  // Rows are keys, columns are queries.
#pragma unroll
        for (int t = 0; t < kDepth; ++t) s = wmma(key[t * kKeys + b * 16 + lane], query[t], s);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          s[l] = base + 2 * l < tokens ? s[l] * scale : -INFINITY;
          peak = fmaxf(peak, s[l]);
        }
        if (!sweep) continue;
        h16 p;  // This query's weights over the 16 keys; each half computed every other one.
#pragma unroll
        for (int l = 0; l < 8; l += 2) {
          _Float16 mine[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            mine[e] = expf(s[l + e] - origin);
            total += mine[e];
          }
          const uint32_t own = __builtin_bit_cast(uint32_t, mine), other = swap_halves(own);
          const uint32_t even = half ? other : own, odd = half ? own : other;
          p[2 * l] = __builtin_bit_cast(_Float16, (uint16_t)even);
          p[2 * l + 1] = __builtin_bit_cast(_Float16, (uint16_t)odd);
          p[2 * l + 2] = __builtin_bit_cast(_Float16, (uint16_t)(even >> 16));
          p[2 * l + 3] = __builtin_bit_cast(_Float16, (uint16_t)(odd >> 16));
        }
#pragma unroll
        for (int t = 0; t < kDepth; ++t) acc[t] = wmma(p, value[(b * kDepth + t) * 16 + lane], acc[t]);
      }
      __syncthreads();
    }
    peak = fmaxf(peak, swap_halves(peak));
    if (sweep && first + lane < tokens && peak > origin + kHeadroom) retry[sweep & 1] = 1;
    __syncthreads();
    const bool again = !sweep || retry[sweep & 1];
    if (tid == 0) retry[(sweep + 1) & 1] = 0;
    __syncthreads();
    if (!again) break;
    origin = peak;
  }
  // Results are query-major rows; a query's total lives in its matrix lane.
  total += swap_halves(total);
  if (!half) sums[wave * 16 + lane] = total;
  __syncthreads();
#pragma unroll
  for (int l = 0; l < 8; ++l) {
    const int slot = 2 * l + half;
    if (first + slot >= tokens) continue;
    const float inverse = 1.f / sums[wave * 16 + slot];
#pragma unroll
    for (int t = 0; t < kDepth; ++t) {
      const int c = t * 16 + lane;
      if (c < dim) out[((int64_t)(first + slot) * heads + h) * dim + c] = acc[t][l] * inverse;
    }
  }
}

// LayerNorm, or RMSNorm when there is no bias.
__global__ void norm_rows(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                          float* __restrict__ y, int cols, float eps) {
  __shared__ float part[256];
  const int tid = threadIdx.x;
  x += (int64_t)blockIdx.x * cols;
  y += (int64_t)blockIdx.x * cols;
  float mean = 0.f, inverse = 1.f;
  for (int pass = bias ? 0 : 1; pass < 2; ++pass) {
    float sum = 0.f;
    for (int c = tid; c < cols; c += 256) sum += pass ? (x[c] - mean) * (x[c] - mean) : x[c];
    part[tid] = sum;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
      if (tid < s) part[tid] += part[tid + s];
      __syncthreads();
    }
    if (pass) inverse = rsqrtf(part[0] / cols + eps);
    else mean = part[0] / cols;
    __syncthreads();
  }
  for (int c = tid; c < cols; c += 256) y[c] = (x[c] - mean) * inverse * w[c] + (bias ? bias[c] : 0.f);
}

__global__ void add_rows(float* __restrict__ x, const float* __restrict__ y, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

// Merge-by-merge patches of a raster grid become one row in convolution order.
__global__ void merge_rows(const float* __restrict__ x, float* __restrict__ y, int height, int width, int hidden,
                           int merge) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)height * width * hidden) return;
  const int cell = i % (merge * merge), c = i / (merge * merge) % hidden;
  const int row = i / ((int64_t)merge * merge * hidden), blocks = width / merge;
  const int py = row / blocks * merge + cell / merge, px = row % blocks * merge + cell % merge;
  y[i] = x[((int64_t)py * width + px) * hidden + c];
}

uint32_t groups(int64_t n) { return (n + 255) / 256; }
}  // namespace

extern "C" int hipengine_hy4_vision_pack(const float* x, h16* packed, int rows, int cols, hipStream_t stream) {
  if (!x || !packed || rows <= 0 || cols <= 0 || cols % 16) return hipErrorInvalidValue;
  pack_rows<<<groups((int64_t)rows * (cols / 16)), 256, 0, stream>>>(x, packed, rows, cols / 16);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_vision_linear(const float* x, const h16* w, const float* bias, float* y, h16* scratch,
                                           int rows, int in, int out, int gelu, hipStream_t stream) {
  if (!w || !bias || !y || out <= 0) return hipErrorInvalidValue;
  const int status = hipengine_hy4_vision_pack(x, scratch, rows, in, stream);
  if (status != hipSuccess) return status;
  const dim3 grid((out + 127) / 128, (rows + 127) / 128);
  if (gelu) linear_wmma<true><<<grid, 256, 0, stream>>>(scratch, w, bias, y, rows, out, in / 16);
  else linear_wmma<false><<<grid, 256, 0, stream>>>(scratch, w, bias, y, rows, out, in / 16);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_vision_product(const h16* x, const h16* w, float* y, int rows, int in, int out,
                                            float scale, int add, hipStream_t stream) {
  if (!x || !w || !y || rows <= 0 || in <= 0 || in % 16 || out <= 0) return hipErrorInvalidValue;
  const dim3 grid((out + 127) / 128, (rows + 127) / 128);
  if (add) product_wmma<true><<<grid, 256, 0, stream>>>(x, w, y, rows, out, in / 16, scale);
  else product_wmma<false><<<grid, 256, 0, stream>>>(x, w, y, rows, out, in / 16, scale);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_vision_gated(const h16* x, const h16* gate, const h16* up, h16* packed, int rows, int in,
                                          int out, float scale, int gelu, hipStream_t stream) {
  if (!x || !gate || !up || !packed || rows <= 0 || in <= 0 || in % 16 || out <= 0 || out % 16)
    return hipErrorInvalidValue;
  const dim3 grid((out + 127) / 128, (rows + 127) / 128);
  if (gelu)
    gated_wmma<true><<<grid, 256, 0, stream>>>(x, gate, up, reinterpret_cast<_Float16*>(packed), rows, out, in / 16, scale);
  else
    gated_wmma<false><<<grid, 256, 0, stream>>>(x, gate, up, reinterpret_cast<_Float16*>(packed), rows, out, in / 16, scale);
  return hipGetLastError();
}

template<int kDepth>
static int attention(const float* q, const float* k, const float* v, float* out, h16* scratch, int tokens, int heads,
                     int dim, hipStream_t stream) {
  const int64_t rows = (int64_t)heads * kDepth * tokens;
  h16 *pk = scratch, *pv = pk + rows;
  const dim3 operands((heads * kDepth + 7) / 8, (tokens + 31) / 32), values((heads * kDepth + 15) / 16, (tokens + 15) / 16);
  pack_heads<false><<<operands, 256, 0, stream>>>(k, pk, tokens, heads, dim, kDepth);
  pack_heads<true><<<values, 256, 0, stream>>>(v, pv, tokens, heads, dim, kDepth);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  attention_wmma<kDepth><<<dim3((tokens + 127) / 128, heads), 256, 0, stream>>>(q, pk, pv, out, tokens, heads, dim,
                                                                               1.f / sqrtf((float)dim));
  return hipGetLastError();
}

extern "C" int hipengine_hy4_vision_attention(const float* q, const float* k, const float* v, float* out,
                                              h16* scratch, int tokens, int heads, int dim, hipStream_t stream) {
  if (!q || !k || !v || !out || !scratch || tokens <= 0 || heads <= 0 || dim <= 0) return hipErrorInvalidValue;
  switch ((dim + 15) / 16) {
    case 5: return attention<5>(q, k, v, out, scratch, tokens, heads, dim, stream);
    case 8: return attention<8>(q, k, v, out, scratch, tokens, heads, dim, stream);
    default: return hipErrorInvalidValue;
  }
}

extern "C" int hipengine_hy4_vision_norm(const float* x, const float* w, const float* bias, float* y, int rows,
                                         int cols, float eps, hipStream_t stream) {
  if (!x || !w || !y || rows <= 0 || cols <= 0) return hipErrorInvalidValue;
  norm_rows<<<rows, 256, 0, stream>>>(x, w, bias, y, cols, eps);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_vision_add(float* x, const float* y, int rows, int cols, hipStream_t stream) {
  if (!x || !y || rows <= 0 || cols <= 0) return hipErrorInvalidValue;
  add_rows<<<groups((int64_t)rows * cols), 256, 0, stream>>>(x, y, (int64_t)rows * cols);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_vision_merge(const float* x, float* y, int height, int width, int hidden, int merge,
                                          hipStream_t stream) {
  if (!x || !y || height <= 0 || width <= 0 || hidden <= 0 || merge <= 0 || height % merge || width % merge)
    return hipErrorInvalidValue;
  merge_rows<<<groups((int64_t)height * width * hidden), 256, 0, stream>>>(x, y, height, width, hidden, merge);
  return hipGetLastError();
}
