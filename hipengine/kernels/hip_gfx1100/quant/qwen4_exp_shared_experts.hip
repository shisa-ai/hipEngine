// Experts of 2 to 56 rows over raw GGUF Q4_K / Q5_K / Q6_K weights, for steps of several
// requests and checks of drafts.
//
// A wave decodes one weight row and multiplies it with every row that chose the expert, so an
// expert that several rows share is read from memory once. The time is that of reading the weights,
// if memory has enough to do: a lane takes a whole word of a block, so one load of the wave brings
// all codes of 256 weights, and the loads of several blocks and of the rows go out together before
// the first product. On a Radeon 8060S that reads 200 to 220 GB/s, where byte loads, 32 weights
// each, stayed at 150 to 195. A row has the same bits alone and in any company.
//
// That shared experts are worth reading once at this width is a finding of gufo
// (MIT License, Copyright (c) 2026 gufo contributors, mul_mat_vec_moe_grouped at 7906f0e).

#include <hip/hip_runtime.h>

#include <stdint.h>

#include "gguf_k_wave.h"

namespace {

using namespace gguf_wave;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kHidden = 2048;
constexpr int kWidth = 512;   // Of an expert.
constexpr int kMostLanes = 448;
constexpr int kWaves = 5120;  // They share the outputs of all experts in use evenly.
constexpr int kColumns = 4;   // Outputs of the projection back per wave.
constexpr int kMostRows = 4;  // Per reading of an expert. With 8 the kernel's registers leave room for fewer waves.
constexpr int kAhead = 4;     // Blocks of gate and up that are under way at once.

template <int kOffset>
__device__ __forceinline__ float Crossed(float value) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, value);
  if constexpr (kOffset == 16)
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210u, 0xFEDCBA98u, false, false));
  else
    return Moved<0x160 | kOffset>(value);
}

__device__ __forceinline__ float WaveSum(float v) {
  v += Crossed<16>(v);
  v += Crossed<8>(v);
  v += Crossed<4>(v);
  v += Crossed<2>(v);
  return v + Crossed<1>(v);
}

// A lane's eight weights of a block: four from At(lane) on, and four kNext further.
template <int Q>
struct Weights {
  static constexpr int kNext = Q == 6 ? 64 : 32;
  uint32_t head[4], codes, high;

  __device__ __forceinline__ static int At(int lane) {
    return Q == 6 ? lane / 16 * 128 + lane / 8 % 2 * 32 + lane % 8 * 4 : lane / 8 * 64 + lane % 8 * 4;
  }

  __device__ __forceinline__ void Load(const uint8_t* block, int lane) {
    if constexpr (Q == 6) {
      __builtin_memcpy(&codes, block + lane * 4, 4);
      __builtin_memcpy(&high, block + 128 + lane / 16 * 32 + lane % 8 * 4, 4);
      const int scale = 192 + lane / 16 * 8 + lane / 8 % 2 * 2 + lane / 4 % 2;
      head[0] = block[scale];
      head[1] = block[scale + 4];
      uint16_t d;
      __builtin_memcpy(&d, block + 208, 2);
      head[2] = d;
    } else {
      Shared(block, head);
      __builtin_memcpy(&codes, block + (Q == 5 ? 48 : 16) + lane * 4, 4);
      if constexpr (Q == 5) __builtin_memcpy(&high, block + 16 + lane % 8 * 4, 4);
    }
  }

  __device__ __forceinline__ void Decode(int lane, float (&w)[8]) const {
    uint32_t low = codes & 0x0F0F0F0Fu, upper = codes >> 4 & 0x0F0F0F0Fu;
    if constexpr (Q == 6) {
      const int part = lane / 8 % 2 * 2;
      low |= (high >> part & 0x03030303u) << 4;
      upper |= (high >> (part + 4) & 0x03030303u) << 4;
      const float d = FromF16(head[2]);
      const float a = d * static_cast<float>(static_cast<int8_t>(head[0]));
      const float b = d * static_cast<float>(static_cast<int8_t>(head[1]));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w[i] = a * (static_cast<float>(low >> 8 * i & 255u) - 32.0f);
        w[4 + i] = b * (static_cast<float>(upper >> 8 * i & 255u) - 32.0f);
      }
    } else {
      // Sub-blocks 2 c and 2 c + 1. See Decode in gguf_k_wave.h for the places of their scales.
      const int c = lane / 8, at = c % 2 * 16;
      if constexpr (Q == 5) {
        low |= (high >> 2 * c & 0x01010101u) << 4;
        upper |= (high >> (2 * c + 1) & 0x01010101u) << 4;
      }
      uint32_t scale[2], offset[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int k = at + 8 * j;
        scale[j] = c < 2 ? head[1] >> k & 63u : (head[3] >> k & 15u) | (head[1] >> (k + 2) & 48u);
        offset[j] = c < 2 ? head[2] >> k & 63u : (head[3] >> (k + 4) & 15u) | (head[2] >> (k + 2) & 48u);
      }
      const float d = FromF16(head[0]), dm = FromF16(head[0] >> 16);
      const float a = d * static_cast<float>(scale[0]), a0 = dm * static_cast<float>(offset[0]);
      const float b = d * static_cast<float>(scale[1]), b0 = dm * static_cast<float>(offset[1]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w[i] = fmaf(a, static_cast<float>(low >> 8 * i & 255u), -a0);
        w[4 + i] = fmaf(b, static_cast<float>(upper >> 8 * i & 255u), -b0);
      }
    }
  }
};

// The BF16 values that belong to a lane's eight weights.
struct Values {
  uint32_t pairs[4];
  __device__ __forceinline__ void Load(const uint16_t* from, int next) {
    __builtin_memcpy(pairs, from, 8);
    __builtin_memcpy(pairs + 2, from + next, 8);
  }
  __device__ __forceinline__ float operator[](int i) const {
    const uint32_t pair = pairs[i / 2];
    return __builtin_bit_cast(float, i % 2 ? pair & 0xFFFF0000u : pair << 16);
  }
};

// silu(gate x) * (up x) of one output column for T rows of an expert.
template <int Q, int T>
__device__ __forceinline__ void GateUp(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ lanes,
    const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
    uint16_t* __restrict__ out, int lane) {
  constexpr int kBlocks = kHidden / kBlock;
  static_assert(kBlocks % kAhead == 0);
  const uint16_t* rows[T];
#pragma unroll
  for (int t = 0; t < T; ++t) rows[t] = x + static_cast<int>(lanes[t]) / kTopK * kHidden + Weights<Q>::At(lane);
  float a[T] = {}, b[T] = {};
#pragma unroll 1
  for (int from = 0; from < kBlocks; from += kAhead) {
    Weights<Q> g[kAhead], u[kAhead];
    Values v[kAhead][T];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
      g[j].Load(gate + (from + j) * kBlockBytes<Q>, lane);
      u[j].Load(up + (from + j) * kBlockBytes<Q>, lane);
    }
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
#pragma unroll
      for (int t = 0; t < T; ++t) v[j][t].Load(rows[t] + (from + j) * kBlock, Weights<Q>::kNext);
    }
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
      float wg[8], wu[8];
      g[j].Decode(lane, wg);
      u[j].Decode(lane, wu);
#pragma unroll
      for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float value = v[j][t][i];
          a[t] = fmaf(value, wg[i], a[t]);
          b[t] = fmaf(value, wu[i], b[t]);
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float p = WaveSum(a[t]), q = WaveSum(b[t]);
    if (lane == 0) out[t * kWidth] = ToBf16(p / (1.0f + expf(-p)) * q);
  }
}

template <int Q>
__launch_bounds__(32)
__global__ void shared_gate_up_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ bounds,
    const int64_t* __restrict__ lanes, const int32_t* __restrict__ experts,
    const int32_t* __restrict__ count, const uint8_t* __restrict__ gate,
    const uint8_t* __restrict__ up, uint16_t* __restrict__ out) {
  const int lane = threadIdx.x, items = *count * kWidth;
  for (int item = blockIdx.x; item < items; item += gridDim.x) {
    const int e = experts[item / kWidth], column = item % kWidth;
    const int64_t at = static_cast<int64_t>(e * kWidth + column) * (kHidden / kBlock) * kBlockBytes<Q>;
    const int end = static_cast<int>(bounds[e + 1]);
    for (int r = static_cast<int>(bounds[e]); r < end; r += kMostRows) {
      uint16_t* to = out + r * kWidth + column;
#define GATE_UP(T) GateUp<Q, T>(x, lanes + r, gate + at, up + at, to, lane)
      switch (end - r) {
        case 1: GATE_UP(1); break;
        case 2: GATE_UP(2); break;
        case 3: GATE_UP(3); break;
        default: GATE_UP(kMostRows); break;
      }
#undef GATE_UP
    }
  }
}

// kColumns outputs of the projection back, for T rows of an expert.
template <int Q, int T>
__device__ __forceinline__ void Down(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    uint16_t* __restrict__ out, int lane) {
  constexpr int kBlocks = kWidth / kBlock;
  Weights<Q> w[kColumns][kBlocks];
  Values v[T][kBlocks];
#pragma unroll
  for (int c = 0; c < kColumns; ++c) {
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) w[c][b].Load(weight + (c * kBlocks + b) * kBlockBytes<Q>, lane);
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
#pragma unroll
    for (int b = 0; b < kBlocks; ++b)
      v[t][b].Load(x + t * kWidth + b * kBlock + Weights<Q>::At(lane), Weights<Q>::kNext);
  }
#pragma unroll
  for (int c = 0; c < kColumns; ++c) {
    float acc[T] = {};
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      float q[8];
      w[c][b].Decode(lane, q);
#pragma unroll
      for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t] = fmaf(v[t][b][i], q[i], acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float total = WaveSum(acc[t]);
      if (lane == 0) out[t * kHidden + c] = ToBf16(total);
    }
  }
}

template <int Q>
__launch_bounds__(32)
__global__ void shared_down_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ bounds,
    const int32_t* __restrict__ experts, const int32_t* __restrict__ count,
    const uint8_t* __restrict__ weights, uint16_t* __restrict__ out) {
  constexpr int kParts = kHidden / kColumns;
  const int lane = threadIdx.x, items = *count * kParts;
  for (int item = blockIdx.x; item < items; item += gridDim.x) {
    const int e = experts[item / kParts], column = item % kParts * kColumns;
    const uint8_t* w = weights + static_cast<int64_t>(e * kHidden + column) * (kWidth / kBlock) * kBlockBytes<Q>;
    const int end = static_cast<int>(bounds[e + 1]);
    for (int r = static_cast<int>(bounds[e]); r < end; r += kMostRows) {
      const uint16_t* from = x + r * kWidth;
      uint16_t* to = out + r * kHidden + column;
      switch (end - r) {
        case 1: Down<Q, 1>(from, w, to, lane); break;
        case 2: Down<Q, 2>(from, w, to, lane); break;
        case 3: Down<Q, 3>(from, w, to, lane); break;
        default: Down<Q, kMostRows>(from, w, to, lane); break;
      }
    }
  }
}

// The routed lanes sorted by expert, the bounds of each expert's lanes, and the experts in use.
__launch_bounds__(256)
__global__ void shared_experts_map_kernel(
    const int64_t* __restrict__ selected, const float* __restrict__ weights,
    int64_t* __restrict__ bounds, int64_t* __restrict__ lanes, int64_t* __restrict__ ids,
    float* __restrict__ sorted_weights, int32_t* __restrict__ experts,
    int32_t* __restrict__ count, int n) {
  const int t = threadIdx.x;
  __shared__ int chosen[kMostLanes];
  __shared__ int used[kExperts / 32];
  for (int l = t; l < n; l += kExperts) chosen[l] = static_cast<int>(selected[l]);
  __syncthreads();
  int start = 0;
  bool here = false;
  for (int i = 0; i < n; ++i) {
    start += chosen[i] < t;
    here |= chosen[i] == t;
  }
  bounds[t] = start;
  if (t == 0) bounds[kExperts] = n;
  for (int l = t; l < n; l += kExperts) {
    const int key = chosen[l];
    int rank = 0;
    for (int i = 0; i < n; ++i) rank += chosen[i] < key || (chosen[i] == key && i < l);
    lanes[rank] = l;
    ids[rank] = key;
    sorted_weights[rank] = weights[l];
  }
  const unsigned mask = __ballot(here);
  if (t % 32 == 0) used[t / 32] = __popc(mask);
  __syncthreads();
  int before = 0, all = 0;
#pragma unroll
  for (int w = 0; w < kExperts / 32; ++w) {
    before += w < t / 32 ? used[w] : 0;
    all += used[w];
  }
  if (here) experts[before + __popc(mask & ((1u << (t % 32)) - 1))] = t;
  if (t == 0) *count = all;
}

}  // namespace

extern "C" int hipengine_qwen4_exp_shared_experts_map(
    const int64_t* selected, const float* weights, int64_t* bounds, int64_t* lanes,
    int64_t* ids, float* sorted_weights, int32_t* experts, int32_t* count, int64_t n,
    hipStream_t stream) {
  if (n < 1 || n > kMostLanes) return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(shared_experts_map_kernel, dim3(1), dim3(kExperts), 0, stream, selected,
                     weights, bounds, lanes, ids, sorted_weights, experts, count,
                     static_cast<int>(n));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_shared_gate_up(
    const uint16_t* x, const int64_t* bounds, const int64_t* lanes, const int32_t* experts,
    const int32_t* count, const uint8_t* gate, const uint8_t* up, uint16_t* out, int64_t bits,
    hipStream_t stream) {
  if (bits != 4 && bits != 5) return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(bits == 4 ? shared_gate_up_kernel<4> : shared_gate_up_kernel<5>, dim3(kWaves), dim3(32), 0,
                     stream, x, bounds, lanes, experts, count, gate, up, out);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_shared_down(
    const uint16_t* x, const int64_t* bounds, const int32_t* experts, const int32_t* count,
    const uint8_t* weights, uint16_t* out, int64_t bits, hipStream_t stream) {
  if (bits != 5 && bits != 6) return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(bits == 5 ? shared_down_kernel<5> : shared_down_kernel<6>, dim3(kWaves), dim3(32), 0,
                     stream, x, bounds, experts, count, weights, out);
  return static_cast<int>(hipGetLastError());
}
