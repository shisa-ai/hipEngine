// INT8 K/V cache for Qwen4 attention. One record holds the 256 codes of one
// token and K/V head, then the FP32 scale that turns a code back into a value.
// The scale is beside its codes, so a page copy, reset or prefix snapshot moves
// both, and a cache is still one key buffer and one value buffer.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
constexpr int kDim = 256, kPage = 256, kRecord = kDim + 4;
using Word2 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));

// Eight consecutive codes of a record as floats, without the scale.
__device__ __forceinline__ void codes8(const uint8_t* record, int lane, float (&out)[8]) {
  const Word2 w = *reinterpret_cast<const Word2*>(record + 8 * lane);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t word = j < 4 ? w.x : w.y;
    out[j] = static_cast<float>(static_cast<int32_t>(word << (24 - 8 * (j & 3))) >> 24);
  }
}

__device__ __forceinline__ float scale_of(const uint8_t* record) {
  return *reinterpret_cast<const float*>(record + kDim);
}

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
  for (int k = 16; k; k >>= 1) x += __shfl_xor(x, k, 32);
  return x;
}

// Block x: K/V head; y: row; z: key or value.
__global__ __launch_bounds__(32) void kv_write_kernel(
    const float* __restrict__ key, const float* __restrict__ value,
    uint8_t* __restrict__ key_cache, uint8_t* __restrict__ value_cache,
    const int32_t* __restrict__ table, const int64_t* __restrict__ positions, int64_t table_len, int heads) {
  const int64_t row = blockIdx.y, position = positions[row];
  if (position < 0 || position / kPage >= table_len) return;
  const int64_t token = int64_t(table[row * table_len + position / kPage]) * kPage + position % kPage;
  const int lane = threadIdx.x;
  const float* source = (blockIdx.z ? value : key) + (row * heads + blockIdx.x) * kDim + lane * 8;
  uint8_t* record = (blockIdx.z ? value_cache : key_cache) + (token * heads + blockIdx.x) * kRecord;
  float peak = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(source[j]));
#pragma unroll
  for (int k = 16; k; k >>= 1) peak = fmaxf(peak, __shfl_xor(peak, k, 32));
  const float scale = peak / 127.0f, inverse = peak > 0 ? 127.0f / peak : 0;
  uint32_t words[2] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int code = max(-127, min(127, static_cast<int>(rintf(source[j] * inverse))));
    words[j / 4] |= (static_cast<uint32_t>(code) & 255u) << (8 * (j & 3));
  }
  uint32_t* out = reinterpret_cast<uint32_t*>(record + 8 * lane);
  out[0] = words[0];
  out[1] = words[1];
  if (lane == 0) *reinterpret_cast<float*>(record + kDim) = scale;
}

// Contiguous F16 rows [position][head][256] for the WMMA attention.
__global__ void kv_gather_f16_kernel(
    const uint8_t* __restrict__ key_cache, const uint8_t* __restrict__ value_cache,
    const int32_t* __restrict__ table, int64_t first, int64_t end, int heads,
    __half* __restrict__ keys, __half* __restrict__ values) {
  const int64_t chunk = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t index = first * heads + chunk / 32;
  if (index >= end * heads) return;
  const int lane = chunk % 32;
  const int64_t position = index / heads, head = index % heads;
  const int64_t token = int64_t(table[position / kPage]) * kPage + position % kPage;
  const uint8_t* k = key_cache + (token * heads + head) * kRecord;
  const uint8_t* v = value_cache + (token * heads + head) * kRecord;
  float a[8], b[8];
  codes8(k, lane, a);
  codes8(v, lane, b);
  const float ka = scale_of(k), vb = scale_of(v);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    keys[index * kDim + 8 * lane + j] = __float2half(a[j] * ka);
    values[index * kDim + 8 * lane + j] = __float2half(b[j] * vb);
  }
}

// Eight waves each take every eighth position of one row and head with their
// own online softmax. Split adds parallel partitions of 128 positions, which
// attention_merge joins; without it one block writes the finished row.
template <bool Dense, bool Split>
__global__ __launch_bounds__(256) void attention_kernel(
    const float* __restrict__ query, const uint8_t* __restrict__ keys,
    const uint8_t* __restrict__ values, const int64_t* __restrict__ positions,
    const void* __restrict__ counts, const int32_t* __restrict__ tables,
    float* __restrict__ stats, float* __restrict__ out, int64_t stride, int64_t table_len,
    int query_heads, int kv_heads, float scale) {
  const int head = blockIdx.x, row = blockIdx.z, part = blockIdx.y;
  const int t = threadIdx.x, lane = t % 32, wave = t / 32;
  const int64_t h = int64_t(row) * query_heads + head;
  const int64_t live = Dense ? static_cast<const int64_t*>(counts)[row]
                             : static_cast<const int32_t*>(counts)[row];
  if (live < 1 || live > stride) return;
  const int n = live, begin = Split ? part * 128 : 0;
  const int end = !Split || part + 1 == gridDim.y ? n : min(n, begin + 128);
  if constexpr (Split) {
    stats += (h * gridDim.y + part) * 2;
    out += (h * gridDim.y + part) * kDim;
  } else {
    out += h * kDim;
  }
  if (begin >= end) {
    if (t == 0) {
      stats[0] = -INFINITY;
      stats[1] = 0;
    }
    return;
  }
  __shared__ float cache[8][kDim];
  __shared__ float maxima[8], sums[8];
  const int kv_head = head / (query_heads / kv_heads);
  float q[8], acc[8] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) q[j] = query[h * kDim + lane * 8 + j];
  float maximum = -INFINITY, sum = 0;
  for (int i = begin + wave; i < end; i += 8) {
    const int64_t pos = Dense ? i : positions[row * stride + i];
    if (pos < 0 || pos / kPage >= table_len) continue;
    const int page = tables[row * table_len + pos / kPage];
    if (page < 0) continue;
    const int64_t record = ((int64_t(page) * kPage + pos % kPage) * kv_heads + kv_head) * kRecord;
    float k[8], v[8], dot = 0;
    codes8(keys + record, lane, k);
    codes8(values + record, lane, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) dot = fmaf(q[j], k[j], dot);
    const float score = wave_sum(dot) * scale_of(keys + record) * scale, next = fmaxf(maximum, score);
    const float alpha = expf(maximum - next), beta = expf(score - next);
    const float weight = beta * scale_of(values + record);
    maximum = next;
    sum = sum * alpha + beta;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + weight * v[j];
  }
  if (lane == 0) {
    maxima[wave] = maximum;
    sums[wave] = sum;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) cache[wave][8 * lane + j] = acc[j];
  __syncthreads();
  float high = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; ++j) high = fmaxf(high, maxima[j]);
  float value = 0, total = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float weight = sums[j] > 0 ? expf(maxima[j] - high) : 0;
    value += cache[j][t] * weight;
    total += sums[j] * weight;
  }
  if constexpr (!Split) {
    out[t] = value / fmaxf(total, 1.e-20f);
    return;
  }
  out[t] = value;
  if (t == 0) {
    stats[0] = high;
    stats[1] = total;
  }
}

__global__ __launch_bounds__(256) void attention_merge_kernel(
    const float* __restrict__ stats, const float* __restrict__ partials, float* __restrict__ output,
    const void* __restrict__ counts, int64_t stride, int query_heads, int parts, bool dense) {
  const int64_t h = blockIdx.x, row = h / query_heads;
  const int t = threadIdx.x;
  const int64_t live = dense ? static_cast<const int64_t*>(counts)[row]
                             : static_cast<const int32_t*>(counts)[row];
  if (live < 1 || live > stride) return;
  stats += h * parts * 2;
  partials += h * parts * kDim;
  float high = -INFINITY;
  for (int j = 0; j < parts; ++j) high = fmaxf(high, stats[2 * j]);
  float out = 0, total = 0;
  for (int j = 0; j < parts; ++j) {
    const float sum = stats[2 * j + 1];
    if (sum > 0) {
      const float weight = expf(stats[2 * j] - high);
      out += weight * partials[j * kDim + t];
      total += weight * sum;
    }
  }
  output[h * kDim + t] = out / fmaxf(total, 1.e-20f);
}
}  // namespace

extern "C" int hipengine_qwen4_exp_kv_int8_write(
    const float* key, const float* value, void* key_cache, void* value_cache, const int32_t* table,
    const int64_t* positions, int64_t rows, int64_t table_len, int64_t kv_heads, hipStream_t stream) {
  if (!key || !value || !key_cache || !value_cache || !table || !positions || rows < 1 ||
      rows > 65535 || table_len < 1 || kv_heads < 1 || kv_heads > 65535) return hipErrorInvalidValue;
  hipLaunchKernelGGL(kv_write_kernel, dim3(kv_heads, rows, 2), dim3(32), 0, stream, key, value,
      static_cast<uint8_t*>(key_cache), static_cast<uint8_t*>(value_cache), table, positions,
      table_len, static_cast<int>(kv_heads));
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_kv_int8_gather_f16(
    const void* key_cache, const void* value_cache, const int32_t* table, int64_t first, int64_t end,
    int64_t kv_heads, void* keys, void* values, hipStream_t stream) {
  if (!key_cache || !value_cache || !table || !keys || !values || first < 0 || end <= first ||
      kv_heads < 1) return hipErrorInvalidValue;
  const int64_t blocks = ((end - first) * kv_heads * 32 + 255) / 256;
  hipLaunchKernelGGL(kv_gather_f16_kernel, dim3(blocks), dim3(256), 0, stream,
      static_cast<const uint8_t*>(key_cache), static_cast<const uint8_t*>(value_cache), table, first, end,
      static_cast<int>(kv_heads), static_cast<__half*>(keys), static_cast<__half*>(values));
  return hipGetLastError();
}

// Null positions select contiguous attention over the int64 counts. Null
// workspaces select the one-block form.
extern "C" int hipengine_qwen4_exp_kv_int8_attention(
    const float* query, const void* keys, const void* values, const int64_t* positions, const void* counts,
    const int32_t* tables, float* stats, float* partials, float* output, int64_t rows, int64_t stride,
    int64_t table_len, int64_t query_heads, int64_t kv_heads, float scale, hipStream_t stream) {
  if (!query || !keys || !values || !counts || !tables || !output || !stats != !partials || rows < 1 ||
      stride < 1 || stride > INT32_MAX || table_len < 1 || kv_heads < 1 || query_heads < kv_heads ||
      query_heads % kv_heads) return hipErrorInvalidValue;
  const int parts = stats ? (stride < 256 ? 1 : static_cast<int>(stride / 128)) : 1;
  auto launch = [&](auto kernel, float* out) {
    hipLaunchKernelGGL(kernel, dim3(query_heads, parts, rows), dim3(256), 0, stream, query,
        static_cast<const uint8_t*>(keys), static_cast<const uint8_t*>(values), positions, counts, tables,
        stats, out, stride, table_len, static_cast<int>(query_heads), static_cast<int>(kv_heads), scale);
  };
  if (!stats) {
    if (positions) launch(attention_kernel<false, false>, output);
    else launch(attention_kernel<true, false>, output);
    return hipGetLastError();
  }
  if (positions) launch(attention_kernel<false, true>, partials);
  else launch(attention_kernel<true, true>, partials);
  if (auto err = hipGetLastError(); err != hipSuccess) return err;
  hipLaunchKernelGGL(attention_merge_kernel, dim3(query_heads * rows), dim3(256), 0, stream, stats, partials,
      output, counts, stride, static_cast<int>(query_heads), parts, !positions);
  return hipGetLastError();
}
