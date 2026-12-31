// The router of one to eight rows in one launch: the products with every expert's row, the choice of
// the likeliest experts, their weights, and the rows in BF16 for the experts.
//
// The groups take the experts' rows from a counter, eight at a time, and then the rows to choose for,
// which wait until every product is there. So they only wait for what running groups have taken, and
// the last one leaves the counters at zero for the next launch or replay. That one launch can do this is a finding of gufo (MIT License, Copyright (c) 2026 gufo
// contributors, RouterFusedKernel in kernels_moe.hip.cpp at 7906f0e). The kernel is ours. It
// ranks all experts at once instead of searching for the largest top_k times.
#include <hip/hip_runtime.h>

#include <stdint.h>

namespace {

using half_t = _Float16;
constexpr int kThreads = 256, kWaves = 8;
constexpr float kLowest = -3.4028234663852886e38f;

struct Counters {
  unsigned products, choices;  // Items taken.
  unsigned done, exited;       // Products finished, and groups.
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

// The group's next item of a phase.
__device__ __forceinline__ unsigned Take(unsigned* counter, unsigned* item) {
  __syncthreads();
  if (threadIdx.x == 0) *item = atomicAdd(counter, 1u);
  __syncthreads();
  return *item;
}

// The likeliest experts of one row, once all products are there, and the row in BF16.
template <int T, int H, int E>
__device__ __forceinline__ void Choose(const Router& r, int token, int tid, float* all, float* top) {
#pragma unroll
  for (int c = 0; c < H / kThreads; ++c) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, r.rows[token * H + tid + c * kThreads]);
    r.bf16[token * H + tid + c * kThreads] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
  }
  if (tid == 0) {
    while (__hip_atomic_load(&r.counters->done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < E / kWaves)
      __builtin_amdgcn_s_sleep(1);
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
  for (int c = 0; c < E / kThreads; ++c) {
    const float v = r.logits[token * E + tid + c * kThreads];
    all[tid + c * kThreads] = v > kLowest ? v : kLowest;  // Also what is no number, so that all have a rank.
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < E / kThreads; ++c) {
    const int mine = tid + c * kThreads;
    const float v = all[mine];
    int rank = 0;
#pragma unroll(E > 256 ? 4 : 8)  // With 512 experts the masks of 8 would not fit the scalar registers.
    for (int i = 0; i < E; i += 4) {
      const float4 other = *reinterpret_cast<const float4*>(all + i);
      rank += (other.x > v || (other.x == v && i < mine)) + (other.y > v || (other.y == v && i + 1 < mine)) +
              (other.z > v || (other.z == v && i + 2 < mine)) + (other.w > v || (other.w == v && i + 3 < mine));
    }
    if (rank < r.top_k) {
      top[rank] = v;
      r.selected[token * r.top_k + rank] = mine;
    }
  }
  __syncthreads();
  if (tid < r.top_k) {
    float total = 0.0f;
    for (int i = 0; i < r.top_k; ++i) total += expf(top[i] - top[0]);
    r.routing[token * r.top_k + tid] = expf(top[tid] - top[0]) / fmaxf(total, 1.0e-20f);
  }
}

template <class In, class W, int T, int H, int E>
__launch_bounds__(kThreads) __global__ void router_kernel(Router r) {
  constexpr int kProducts = E / kWaves;
  static_assert(H % 256 == 0 && E % kThreads == 0);
  const int tid = threadIdx.x;
  __shared__ unsigned item;
  __shared__ float all[E];
  __shared__ float top[16];
  Counters* at = r.counters;
  for (unsigned product; (product = Take(&at->products, &item)) < kProducts;) {
    Products<In, W, T, H, E>(r, product * kWaves + tid / 32, tid % 32);
    __threadfence();
    __syncthreads();
    if (tid == 0) __hip_atomic_fetch_add(&at->done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
  for (unsigned token; (token = Take(&at->choices, &item)) < T;) Choose<T, H, E>(r, token, tid, all, top);
  __syncthreads();
  if (tid == 0 && __hip_atomic_fetch_add(&at->exited, 1u, __ATOMIC_ACQ_REL,
                                         __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    __hip_atomic_store(&at->products, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&at->choices, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&at->done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&at->exited, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

template <class In, class W, int H, int E>
int launch(const Router& r, int rows, hipStream_t stream) {
#define ROWS(T)                                                                                   \
  case T:                                                                                         \
    router_kernel<In, W, T, H, E><<<E / kWaves + T, kThreads, 0, stream>>>(r);                    \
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
