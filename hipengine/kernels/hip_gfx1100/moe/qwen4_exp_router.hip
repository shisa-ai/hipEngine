// The router of one to eight rows in one launch: the products with every expert's row, the choice of
// the likeliest experts, their weights, and the rows in BF16 for the experts.
//
// Each group multiplies eight experts' rows. The one that finishes last has all products before it, so it
// chooses for every row, in a wave each, and leaves the counter at zero for the next launch or replay.
// No group waits for another one, which might not have started while other work holds the GPU. That one
// launch can do this is a finding of gufo (MIT License, Copyright (c) 2026 gufo contributors,
// RouterFusedKernel in kernels_moe.hip.cpp at 7906f0e). The kernel is ours.
#include <hip/hip_runtime.h>

#include <stdint.h>

namespace {

using half_t = _Float16;
constexpr int kThreads = 256, kWaves = 8;
constexpr float kLowest = -3.4028234663852886e38f;

struct Counters {
  unsigned done;  // Groups that have finished their products.
  unsigned unused[3];
};

struct Router {
  const void* x;
  const void* weight;    // [experts][hidden]
  const float* rows;     // The rows in FP32, for the BF16 ones.
  float* logits;
  int64_t* selected;
  float* routing;
  uint16_t* bf16;
  Counters* counters;
  int top_k;
};

struct F32 { using type = float; };
struct F16 { using type = half_t; };
struct BF16 { using type = uint16_t; };
template <class T>
__device__ __forceinline__ float to_float(typename T::type v);
template <> __device__ __forceinline__ float to_float<F32>(float v) { return v; }
template <> __device__ __forceinline__ float to_float<F16>(half_t v) { return static_cast<float>(v); }
template <> __device__ __forceinline__ float to_float<BF16>(uint16_t v) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(v) << 16);
}

template <int kOffset>
__device__ __forceinline__ float Crossed(float v) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, v);
  if constexpr (kOffset == 16)
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210u, 0xFEDCBA98u, false, false));
  else
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        static_cast<int>(bits), 0x160 | kOffset, 0xF, 0xF, true));
}

__device__ __forceinline__ float WaveSum(float v) {
  v += Crossed<16>(v);
  v += Crossed<8>(v);
  v += Crossed<4>(v);
  v += Crossed<2>(v);
  return v + Crossed<1>(v);
}

// Steps of 256 weights that are under way at once: as many as the registers hold, in equal parts of all.
template <class In, class W, int T>
constexpr int Ahead(int steps) {
  const int each = 2 * sizeof(typename W::type) + T * 2 * static_cast<int>(sizeof(typename In::type));
  for (int parts = 1; parts < steps; ++parts)
    if (steps % parts == 0 && steps / parts <= 8 && steps / parts * each <= 176) return steps / parts;
  return 1;
}

// The products of all rows with one expert's row.
template <class In, class W, int T, int H, int E>
__device__ __forceinline__ void Products(const Router& r, int expert, int lane) {
  using in4 = typename In::type __attribute__((ext_vector_type(4)));
  using w4 = typename W::type __attribute__((ext_vector_type(4)));
  constexpr int kSteps = H / 256, kAhead = Ahead<In, W, T>(kSteps);
  const auto* weight = static_cast<const typename W::type*>(r.weight) + static_cast<int64_t>(expert) * H + lane * 8;
  const auto* rows = static_cast<const typename In::type*>(r.x) + lane * 8;
  float sum[T] = {};
#pragma unroll 1
  for (int step = 0; step < kSteps; step += kAhead) {
    w4 w[kAhead][2];
    in4 x[kAhead][T][2];
#pragma unroll
    for (int s = 0; s < kAhead; ++s) {
      const auto* from = reinterpret_cast<const w4*>(weight + (step + s) * 256);
      w[s][0] = from[0];
      w[s][1] = from[1];
    }
#pragma unroll
    for (int s = 0; s < kAhead; ++s) {
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const auto* from = reinterpret_cast<const in4*>(rows + t * H + (step + s) * 256);
        x[s][t][0] = from[0];
        x[s][t][1] = from[1];
      }
    }
#pragma unroll
    for (int s = 0; s < kAhead; ++s) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = to_float<W>(w[s][i / 4][i % 4]);
#pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = fmaf(to_float<In>(x[s][t][i / 4][i % 4]), v, sum[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float total = WaveSum(sum[t]);
    if (lane == 0) r.logits[t * E + expert] = total;
  }
}

// The largest or smallest value of the wave, for every lane.
template <bool kLargest>
__device__ __forceinline__ float OfWave(float v) {
  const auto join = [](float a, float b) { return (kLargest ? a > b : a < b) ? a : b; };
  v = join(v, Crossed<16>(v));
  v = join(v, Crossed<8>(v));
  v = join(v, Crossed<4>(v));
  v = join(v, Crossed<2>(v));
  return join(v, Crossed<1>(v));
}

// The likeliest experts of one row, by a wave: of equal ones the lower number first.
template <int E>
__device__ __forceinline__ void Choose(const Router& r, int token, int lane) {
  constexpr int kLane = E / 32, kMost = 16;
  const float* from = r.logits + token * E + lane * kLane;
  float v[kLane], top[kMost];
#pragma unroll
  for (int j = 0; j < kLane; ++j) {
    const float logit = from[j];
    v[j] = logit > kLowest ? logit : kLowest;  // Also what is no number, so that all have a rank.
  }
  unsigned taken = 0;
  int chosen = 0;
  for (int rank = 0; rank < r.top_k; ++rank) {
    float best = -INFINITY;
    int at = 0;
#pragma unroll
    for (int j = 0; j < kLane; ++j) {
      const bool better = !(taken >> j & 1u) && v[j] > best;
      at = better ? j : at;
      best = better ? v[j] : best;
    }
    const float most = OfWave<true>(best);
    const int expert = static_cast<int>(OfWave<false>(best == most ? static_cast<float>(lane * kLane + at) : E));
    if (expert / kLane == lane) taken |= 1u << expert % kLane;
    top[rank] = most;
    chosen = lane == rank ? expert : chosen;
  }
  if (lane >= r.top_k) return;
  float total = 0.0f;
  for (int i = 0; i < r.top_k; ++i) total += expf(top[i] - top[0]);
  r.selected[token * r.top_k + lane] = chosen;
  r.routing[token * r.top_k + lane] = expf(top[lane] - top[0]) / fmaxf(total, 1.0e-20f);
}

template <class In, class W, int T, int H, int E>
__launch_bounds__(kThreads) __global__ void router_kernel(Router r) {
  constexpr int kProducts = E / kWaves;
  static_assert(H % 256 == 0 && E % kThreads == 0 && T <= kWaves && T <= kProducts);
  const int tid = threadIdx.x, group = blockIdx.x;
  unsigned* done = &r.counters->done;
  Products<In, W, T, H, E>(r, group * kWaves + tid / 32, tid % 32);
  if (group < T) {  // And one of the rows in BF16.
    const float* row = r.rows + group * H;
#pragma unroll
    for (int c = 0; c < H / kThreads; ++c) {
      const uint32_t bits = __builtin_bit_cast(uint32_t, row[tid + c * kThreads]);
      r.bf16[group * H + tid + c * kThreads] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }
  }
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = __hip_atomic_fetch_add(done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == kProducts - 1;
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid / 32 < T) Choose<E>(r, tid / 32, tid % 32);
  if (tid == 0) __hip_atomic_store(done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <class In, class W, int H, int E>
int launch(const Router& r, int rows, hipStream_t stream) {
#define ROWS(T)                                                                                   \
  case T:                                                                                         \
    router_kernel<In, W, T, H, E><<<E / kWaves, kThreads, 0, stream>>>(r);                    \
    break;
  switch (rows) {
    ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
    default: return hipErrorInvalidValue;
  }
#undef ROWS
  return hipGetLastError();
}

template <int H, int E>
int launch_forms(const Router& r, int rows, int half, int bf16, hipStream_t stream) {
  if (half) return bf16 ? launch<F16, BF16, H, E>(r, rows, stream) : launch<F16, F32, H, E>(r, rows, stream);
  return bf16 ? launch<F32, BF16, H, E>(r, rows, stream) : launch<F32, F32, H, E>(r, rows, stream);
}

}  // namespace

// ``half`` has the FP32 ``rows`` in half precision, or is null.
extern "C" int hipengine_qwen4_exp_router(
    const float* rows, const void* half, const void* weight, float* logits, int64_t* selected, float* routing,
    uint16_t* bf16, void* counters, int count, int hidden, int experts, int top_k, int weight_bf16,
    hipStream_t stream) {
  if (!rows || !weight || !logits || !selected || !routing || !bf16 || !counters || top_k < 1 || top_k > 16)
    return hipErrorInvalidValue;
  const Router r{half ? half : rows, weight, rows, logits, selected, routing, bf16,
                 static_cast<Counters*>(counters), top_k};
  if (hidden == 2048 && experts == 256) return launch_forms<2048, 256>(r, count, half != nullptr, weight_bf16, stream);
  if (hidden == 2560 && experts == 512) return launch_forms<2560, 512>(r, count, half != nullptr, weight_bf16, stream);
  return hipErrorInvalidValue;
}
