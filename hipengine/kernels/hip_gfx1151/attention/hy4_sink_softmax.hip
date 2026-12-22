// Hy4 attention sink softmax: one block per (head, token) row.
// Applies the scale, a causal/window mask from integer absolute positions, an
// attention sink term, and normalizes in place. scores is [rows, S] row-major
// where rows = heads * tokens and the head index is row / tokens.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define HY4_SOFTMAX_BLOCK 128

namespace {
__inline__ __device__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffffffffffULL, value, offset));
  }
  return value;
}

__inline__ __device__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, offset);
  }
  return value;
}
}  // namespace

extern "C" __global__ void hy4_sink_softmax_f32(float* __restrict__ scores,
                                                const int* __restrict__ abspos,
                                                const float* __restrict__ sinks,
                                                int64_t tokens, int64_t seq, int64_t pos0,
                                                int64_t window, float scale) {
  const int64_t row = blockIdx.x;
  const int64_t head = row / tokens;
  const int64_t local = row - head * tokens;
  const int64_t target = pos0 + local;
  float* row_scores = scores + row * seq;
  const float sink = sinks[head];

  __shared__ float partial[HY4_SOFTMAX_BLOCK / 32];
  float local_max = -INFINITY;
  for (int64_t s = threadIdx.x; s < seq; s += HY4_SOFTMAX_BLOCK) {
    const int64_t a = abspos[s];
    const bool ok = a <= target && (window <= 0 || target - a < window);
    const float value = ok ? row_scores[s] * scale : -INFINITY;
    if (ok) {
      row_scores[s] = value;
    }
    local_max = fmaxf(local_max, value);
  }
  local_max = warp_max(local_max);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) partial[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float value = (lane < HY4_SOFTMAX_BLOCK / 32) ? partial[lane] : -INFINITY;
    value = warp_max(value);
    if (lane == 0) partial[0] = fmaxf(value, sink);
  }
  __syncthreads();
  const float maximum = partial[0];
  // Every thread must read the row max before its slot is reused below.
  __syncthreads();

  float local_sum = 0.0f;
  for (int64_t s = threadIdx.x; s < seq; s += HY4_SOFTMAX_BLOCK) {
    const int64_t a = abspos[s];
    const bool ok = a <= target && (window <= 0 || target - a < window);
    float value = ok ? expf(row_scores[s] - maximum) : 0.0f;
    if (ok) {
      row_scores[s] = value;
      local_sum += value;
    }
  }
  local_sum = warp_sum(local_sum);
  if (lane == 0) partial[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    float value = (lane < HY4_SOFTMAX_BLOCK / 32) ? partial[lane] : 0.0f;
    value = warp_sum(value);
    if (lane == 0) partial[0] = value;
  }
  __syncthreads();
  const float denom = partial[0] + expf(sink - maximum);
  const float inv = 1.0f / denom;
  for (int64_t s = threadIdx.x; s < seq; s += HY4_SOFTMAX_BLOCK) {
    const int64_t a = abspos[s];
    const bool ok = a <= target && (window <= 0 || target - a < window);
    row_scores[s] = ok ? row_scores[s] * inv : 0.0f;
  }
}

extern "C" int hipengine_hy4_sink_softmax_f32(float* scores, const int* abspos,
    const float* sinks, int64_t tokens, int64_t heads, int64_t seq, int64_t pos0,
    int64_t window, float scale, hipStream_t stream) {
  if (!scores || !abspos || !sinks || tokens <= 0 || heads <= 0 || seq <= 0 || pos0 < 0 || window < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t rows = heads * tokens;
  hipLaunchKernelGGL(hy4_sink_softmax_f32, dim3(static_cast<unsigned>(rows)),
                     dim3(HY4_SOFTMAX_BLOCK), 0, stream,
                     scores, abspos, sinks, tokens, seq, pos0, window, scale);
  return static_cast<int>(hipGetLastError());
}
