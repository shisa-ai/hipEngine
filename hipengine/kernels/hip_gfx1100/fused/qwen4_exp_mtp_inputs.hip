// What the MTP layer's first product reads for each token: for each of the four streams the normed embedding, then that
// stream of the normed hidden state. Two norms and the layout in one launch, in place of two launches and eight copies.
// The hidden state of row r is row `places[r]` of `state`, or row r without places.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256, kStreams = 4;

__device__ __forceinline__ float value(uint32_t bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ uint32_t bf16(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// Of a row's two blocks the first norms its embedding of `hidden` values, the second its hidden state of four times as
// many as one.
template <int kChunks>
__launch_bounds__(kThreads) __global__ void mtp_inputs_kernel(
    const uint16_t* __restrict__ embedding, const uint16_t* __restrict__ state, const float* __restrict__ embedding_gamma,
    const float* __restrict__ state_gamma, const int64_t* __restrict__ places, uint16_t* __restrict__ out, int hidden,
    float eps) {
  __shared__ float s_sums[kThreads / 32];
  const int tid = threadIdx.x, lane = tid % 32;
  const int row = blockIdx.x / 2;
  const bool whole = blockIdx.x % 2;
  const int count = whole ? kStreams * hidden : hidden;
  const uint16_t* from = (whole ? state : embedding) + (whole && places ? places[row] : row) * count;
  out += static_cast<int64_t>(row) * kStreams * 2 * hidden;
  const float* gamma = whole ? state_gamma : embedding_gamma;
  float4 v[kChunks];
  float square = 0.0f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int i = (c * kThreads + tid) * 4;
    v[c] = float4{0.0f, 0.0f, 0.0f, 0.0f};
    if (i < count) {
      const uint2 u = *reinterpret_cast<const uint2*>(from + i);
      v[c] = float4{value(u.x & 0xFFFFu), value(u.x >> 16), value(u.y & 0xFFFFu), value(u.y >> 16)};
      square += v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
    }
  }
#pragma unroll
  for (int step = 16; step; step >>= 1) square += __shfl_down(square, step);
  if (lane == 0) s_sums[tid / 32] = square;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) total += s_sums[w];
  const float scale = rsqrtf(total / static_cast<float>(count) + eps);
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int i = (c * kThreads + tid) * 4;
    if (i >= count) continue;
    const float4 g = *reinterpret_cast<const float4*>(gamma + i);
    const uint2 words{bf16(v[c].x * scale * g.x) | (bf16(v[c].y * scale * g.y) << 16),
                      bf16(v[c].z * scale * g.z) | (bf16(v[c].w * scale * g.w) << 16)};
    if (whole) {
      const int stream = i / hidden;
      *reinterpret_cast<uint2*>(out + stream * 2 * hidden + hidden + (i - stream * hidden)) = words;
    } else {
#pragma unroll
      for (int stream = 0; stream < kStreams; ++stream)
        *reinterpret_cast<uint2*>(out + stream * 2 * hidden + i) = words;
    }
  }
}

}  // namespace

extern "C" int hipengine_qwen4_exp_mtp_inputs(const void* embedding, const void* state, const void* embedding_gamma,
                                              const void* state_gamma, const void* places, void* out, int rows,
                                              int hidden, float eps, hipStream_t stream) {
  if (!embedding || !state || !embedding_gamma || !state_gamma || !out || rows <= 0 || hidden <= 0 ||
      hidden % 256 != 0 || hidden > 2560)
    return hipErrorInvalidValue;
  const auto launch = [&](auto kernel) {
    kernel<<<2 * rows, kThreads, 0, stream>>>(
        static_cast<const uint16_t*>(embedding), static_cast<const uint16_t*>(state),
        static_cast<const float*>(embedding_gamma), static_cast<const float*>(state_gamma),
        static_cast<const int64_t*>(places), static_cast<uint16_t*>(out), hidden, eps);
  };
  if (hidden <= 2048) launch(mtp_inputs_kernel<8>); else launch(mtp_inputs_kernel<10>);
  return hipGetLastError();
}
