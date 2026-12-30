// What a draw needs of rows of scores: the best score, the tokens near it, and the weight of all tokens.
//
// The weight of a token is exp((score - best) / temperature), so a list of the likeliest tokens and the sum over
// the vocabulary say how likely each listed token is, and how much is left for the others. The host sorts the list,
// applies the rules of the request and draws. It needs the whole row only if the list does not settle the draw.
//
// The sums have the same bits in every run. The order of a list has not.

#include <hip/hip_runtime.h>

#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kParts = 8;  // Groups per row.

struct Token {
  int32_t id;
  float score;
};

struct Row {
  float best;
  uint32_t listed;      // How many tokens are near the best one. Those beyond the room of the list are missing.
  float weight[kParts];  // The sum of the weights in parts.
};

// Folds one value of every thread of the group into shared[0], in the same order every time.
template <typename Fold>
__device__ __forceinline__ void fold(float (&shared)[kThreads], float value, Fold f) {
  const int t = threadIdx.x;
  shared[t] = value;
  __syncthreads();
  for (int width = kThreads / 2; width; width >>= 1) {
    if (t < width) shared[t] = f(shared[t], shared[t + width]);
    __syncthreads();
  }
}

// The best score in a part of a row.
__global__ __launch_bounds__(kThreads) void best_kernel(const float* scores, float* bests, Row* rows,
                                                        int64_t vocabulary) {
  __shared__ float shared[kThreads];
  const int64_t row = blockIdx.x / kParts, part = blockIdx.x % kParts;
  const float* s = scores + row * vocabulary;
  float best = -INFINITY;
  for (int64_t i = part * kThreads + threadIdx.x; i < vocabulary; i += kParts * kThreads) best = fmaxf(best, s[i]);
  fold(shared, best, [](float a, float b) { return fmaxf(a, b); });
  if (threadIdx.x == 0) {
    bests[blockIdx.x] = shared[0];
    if (part == 0) rows[row].listed = 0;
  }
}

__global__ __launch_bounds__(kThreads) void list_kernel(const float* scores, const float* bests,
                                                        const float* inverse_temperatures, Row* rows, Token* list,
                                                        int64_t vocabulary, uint32_t room, float margin) {
  __shared__ float shared[kThreads];
  const int64_t row = blockIdx.x / kParts, part = blockIdx.x % kParts;
  const float* s = scores + row * vocabulary;
  Token* mine = list + row * room;
  float best = -INFINITY, weight = 0.0f;
  for (int i = 0; i < kParts; ++i) best = fmaxf(best, bests[row * kParts + i]);
  const float scale = inverse_temperatures[row];
  for (int64_t i = part * kThreads + threadIdx.x; i < vocabulary; i += kParts * kThreads) {
    const float distance = (s[i] - best) * scale;
    weight += expf(distance);
    if (distance >= -margin) {
      const uint32_t at = atomicAdd(&rows[row].listed, 1u);
      if (at < room) mine[at] = {static_cast<int32_t>(i), s[i]};
    }
  }
  fold(shared, weight, [](float a, float b) { return a + b; });
  if (threadIdx.x == 0) {
    rows[row].weight[part] = shared[0];
    if (part == 0) rows[row].best = best;
  }
}

}  // namespace

extern "C" int hipengine_score_shortlist(const float* scores, float* bests, const float* inverse_temperatures,
                                         void* rows, void* list, int64_t count, int64_t vocabulary, int64_t room,
                                         float margin, hipStream_t stream) {
  if (!scores || !bests || !inverse_temperatures || !rows || !list || count < 1 || vocabulary < 1 ||
      vocabulary >= int64_t{1} << 31 || room < 1 || room >= int64_t{1} << 31 || !(margin > 0.0f))
    return static_cast<int>(hipErrorInvalidValue);
  const dim3 groups(static_cast<unsigned>(count * kParts));
  hipLaunchKernelGGL(best_kernel, groups, dim3(kThreads), 0, stream, scores, bests, static_cast<Row*>(rows),
                     vocabulary);
  hipLaunchKernelGGL(list_kernel, groups, dim3(kThreads), 0, stream, scores, bests, inverse_temperatures,
                     static_cast<Row*>(rows), static_cast<Token*>(list), vocabulary, static_cast<uint32_t>(room),
                     margin);
  return static_cast<int>(hipGetLastError());
}
