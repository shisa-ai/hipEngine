// The experts of each prompt token: the largest of its 256 router logits, and the softmax over them.
//
// One wave per token. Each lane keeps eight logits in registers, so a choice is two reductions within the wave, where
// the general kernel gives a token a whole workgroup and every choice two barriers. The bits are the same but for the
// order of experts with equal logits: here the lower number comes first.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256, kLane = 8;  // Logits per lane.

template <typename F>
__device__ __forceinline__ float over_wave(float v, F join) {
  v = join(v, __shfl_xor_sync(0xffffffffULL, v, 16));
  v = join(v, __shfl_xor_sync(0xffffffffULL, v, 8));
  v = join(v, __shfl_xor_sync(0xffffffffULL, v, 4));
  v = join(v, __shfl_xor_sync(0xffffffffULL, v, 2));
  return join(v, __shfl_xor_sync(0xffffffffULL, v, 1));
}

template <int kTop>
__launch_bounds__(kThreads) __global__ void prompt_select_kernel(
    const float* __restrict__ logits, int64_t* __restrict__ selected, float* __restrict__ routing, int tokens) {
  const int token = blockIdx.x * (kThreads / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (token >= tokens) return;
  float v[kLane];
  const float4* from = reinterpret_cast<const float4*>(logits + static_cast<int64_t>(token) * 256 + lane * kLane);
  *reinterpret_cast<float4*>(v) = from[0];
  *reinterpret_cast<float4*>(v + 4) = from[1];
  constexpr float kTaken = -3.4028234663852886e38f;
  float values[kTop];
  int chosen = 0;
#pragma unroll
  for (int rank = 0; rank < kTop; ++rank) {
    float best = v[0];
    int at = 0;
#pragma unroll
    for (int j = 1; j < kLane; ++j) {
      at = v[j] > best ? j : at;
      best = v[j] > best ? v[j] : best;
    }
    const float most = over_wave(best, [](float a, float b) { return a > b ? a : b; });
    const float mine = best == most ? static_cast<float>(lane * kLane + at) : 256.0f;
    const int expert = static_cast<int>(over_wave(mine, [](float a, float b) { return a < b ? a : b; }));
#pragma unroll
    for (int j = 0; j < kLane; ++j) v[j] = expert == lane * kLane + j ? kTaken : v[j];
    values[rank] = most;
    chosen = lane == rank ? expert : chosen;
  }
  if (lane >= kTop) return;
  float total = 0.0f, mine = 0.0f;
#pragma unroll
  for (int rank = 0; rank < kTop; ++rank) {
    const float e = expf(values[rank] - values[0]);
    total += e;
    mine = lane == rank ? e : mine;
  }
  selected[static_cast<int64_t>(token) * kTop + lane] = chosen;
  routing[static_cast<int64_t>(token) * kTop + lane] = mine / fmaxf(total, 1.0e-20f);
}

}  // namespace

extern "C" int hipengine_prompt_select(const void* logits, void* selected, void* routing, int tokens, int top_k,
                                       hipStream_t stream) {
  if (!logits || (reinterpret_cast<uintptr_t>(logits) & 15) || !selected || !routing || tokens <= 0 || top_k != 8)
    return hipErrorInvalidValue;
  prompt_select_kernel<8><<<(tokens + 7) / 8, kThreads, 0, stream>>>(
      static_cast<const float*>(logits), static_cast<int64_t*>(selected), static_cast<float*>(routing), tokens);
  return hipGetLastError();
}
