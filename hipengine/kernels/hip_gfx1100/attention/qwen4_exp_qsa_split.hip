// Narrow Qwen4 sparse attention. Split the selected positions, not the page
// table: positions can be discontinuous and every row owns a different map.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
using Pack = uint16_t __attribute__((ext_vector_type(8)));

__device__ inline float unpack_bf16(uint16_t x) {
  return __uint_as_float(unsigned(x) << 16);
}

// One wave owns eight columns per lane. Each of the eight waves evaluates a
// disjoint subsequence with its own online softmax, then the block combines
// them in fixed order. No floating-point atomics or host count readback.
template<bool Dense, bool Ordered>
__global__ __launch_bounds__(256) void qsa_split_partial_f32(
    const float* __restrict__ query, const Pack* __restrict__ keys,
    const Pack* __restrict__ values, const int64_t* __restrict__ positions,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ tables,
    float* __restrict__ stats, float* __restrict__ partials,
    int stride, int table_len, float scale) {
  const int head = blockIdx.x, row = blockIdx.z, part = blockIdx.y;
  const int t = threadIdx.x, lane = t % 32, wave = t / 32;
  const int heads = gridDim.x, h = row * heads + head;
  const int64_t live = Dense ? reinterpret_cast<const int64_t*>(counts)[row] : counts[row];
  if (live < 1 || live > stride) return;
  const int n = live;
  const int begin = part * 128;
  const int end = part + 1 == gridDim.y ? n : min(n, begin + 128);
  stats += (h * gridDim.y + part) * 2;
  partials += (h * gridDim.y + part) * 256;
  if (begin >= end) {
    if (t == 0) {
      stats[0] = -INFINITY;
      stats[1] = 0;
    }
    return;
  }
  __shared__ float cache[8][256];
  __shared__ float maxima[8], sums[8];
  float q[8], acc[8] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) q[j] = query[h * 256 + lane * 8 + j];
  float maximum = -INFINITY, sum = 0;
  for (int i = begin + wave; i < end; i += 8) {
    const int64_t pos = Dense ? i : positions[row * stride + i];
    if (pos < 0 || (pos >> 8) >= table_len) continue;
    const int page = tables[row * table_len + (pos >> 8)];
    if (page < 0) continue;
    const int64_t token = int64_t(page) * 256 + (pos & 255);
    const int64_t idx = (token * 2 + head / (heads / 2)) * 32 + lane;
    const Pack key = keys[idx], value = values[idx];
    float dot = 0;
    if constexpr (Ordered) {
      // Preserve the ordered score tree (column distances 128 down to 1)
      // for sparse AR. Softmax and value reduction remain partitioned.
      float p[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) p[j] = __fmul_rn(q[j], unpack_bf16(key[j]));
#pragma unroll
      for (int j = 0; j < 8; ++j) asm volatile("" : "+v"(p[j]));
#pragma unroll
      for (int k = 16; k; k >>= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] += __shfl_xor(p[j], k, 32);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) p[j] += p[j + 4];
      dot = (p[0] + p[2]) + (p[1] + p[3]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) dot = fmaf(q[j], unpack_bf16(key[j]), dot);
#pragma unroll
      for (int j = 16; j; j /= 2) dot += __shfl_xor(dot, j, 32);
    }
    const float score = dot * scale, next = fmaxf(maximum, score);
    const float alpha = expf(maximum - next), beta = expf(score - next);
    maximum = next;
    sum = sum * alpha + beta;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + beta * unpack_bf16(value[j]);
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
  float out = 0, total = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float weight = sums[j] > 0 ? expf(maxima[j] - high) : 0;
    out += cache[j][t] * weight;
    total += sums[j] * weight;
  }
  partials[t] = out;
  if (t == 0) {
    stats[0] = high;
    stats[1] = total;
  }
}

__global__ void qsa_split_merge_f32(const float* stats, const float* partials,
                                    float* output, const int32_t* counts, int stride, int parts, int heads, bool dense) {
  const int h = blockIdx.x, t = threadIdx.x;
  const int64_t n = dense ? reinterpret_cast<const int64_t*>(counts)[h / heads] : counts[h / heads];
  if (n < 1 || n > stride) return;
  stats += h * parts * 2;
  partials += h * parts * 256;
  float high = -INFINITY;
  for (int j = 0; j < parts; ++j) high = fmaxf(high, stats[2 * j]);
  float out = 0, total = 0;
  for (int j = 0; j < parts; ++j) {
    const float sum = stats[2 * j + 1];
    if (sum > 0) {
      const float weight = expf(stats[2 * j] - high);
      out += weight * partials[j * 256 + t];
      total += weight * sum;
    }
  }
  output[h * 256 + t] = out / fmaxf(total, 1.e-20f);
}
}  // namespace

extern "C" int hipengine_qwen4_exp_qsa_split_sparse_f32(
    const float* query, const uint16_t* keys, const uint16_t* values,
    const int64_t* positions, const int32_t* counts, const int32_t* tables,
    float* stats, float* partials, float* output, int64_t rows, int64_t stride,
    int64_t page_size, int64_t table_len, int64_t heads, int64_t kv_heads,
    int64_t dim, float scale, hipStream_t stream, int ordered) {
  if (!query || !keys || !values || !counts || !tables || !stats ||
      !partials || !output || rows < 1 || rows > 64 || stride < 128 || stride > 4096 ||
      page_size != 256 || table_len < 1 || table_len > INT32_MAX / rows ||
      (heads != 16 && heads != 24) || kv_heads != 2 || dim != 256) return hipErrorInvalidValue;
  // Round down: the last partition takes the tail, keeping the 256 floats
  // per partition inside the two existing coefficient planes.
  const int parts = stride / 128;
  auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3(heads, parts, rows), dim3(256), 0, stream,
        query, reinterpret_cast<const Pack*>(keys), reinterpret_cast<const Pack*>(values),
        positions, counts, tables, stats, partials, stride, table_len, scale);
  };
  if (!positions) launch(qsa_split_partial_f32<true, false>);
  else if (ordered) launch(qsa_split_partial_f32<false, true>);
  else launch(qsa_split_partial_f32<false, false>);
  if (auto err = hipGetLastError(); err != hipSuccess) return err;
  qsa_split_merge_f32<<<heads * rows, 256, 0, stream>>>(stats, partials, output, counts, stride, parts, heads, !positions);
  return hipGetLastError();
}
