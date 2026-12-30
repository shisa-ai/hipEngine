// Experts of 2 to 16 rows over raw GGUF Q4_K / Q5_K / Q6_K weights, for steps of several
// requests and checks of drafts.
//
// A wave decodes one weight row and multiplies it with every row that chose the expert, so an
// expert that several rows share is read from memory once. The one-row kernels already read at
// full speed; these keep their arithmetic: the same decoded weights, four partial sums per
// output in the same order, and the same reduction. A row therefore gets the same bits alone and
// in any company. See q4_k_selected_dual_silu_logical128_k2048_t32_kernel and
// down_k512_block_t32_decode_kernel.
//
// That shared experts are worth reading once at this width is a finding of gufo
// (MIT License, Copyright (c) 2026 gufo contributors, mul_mat_vec_moe_grouped at 7906f0e).

#include <hip/hip_runtime.h>

#include <stdint.h>

namespace {

using half_t = _Float16;
constexpr int kBlock = 256;   // Weights per GGUF block.
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kHidden = 2048;
constexpr int kWidth = 512;   // Of an expert.
constexpr int kMostLanes = 128;
template <int Q>
constexpr int kBlockBytes = Q == 4 ? 144 : Q == 5 ? 176 : 210;

__device__ __forceinline__ float FromBf16(uint16_t value) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t ToBf16(float value) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, value);
  return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float FromF16(uint32_t bits) {
  return static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(bits)));
}

// Four words that the whole wave needs, from an address that is the same in every lane.
__device__ __forceinline__ void Shared(const uint8_t* p, uint32_t (&word)[4]) {
  const auto address = reinterpret_cast<uint64_t>(p);
  const uint32_t high = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32));
  const uint32_t low = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address));
  const uint64_t same = static_cast<uint64_t>(high) << 32 | low;
  const auto* from = reinterpret_cast<const __attribute__((address_space(4))) uint32_t*>(same);
#pragma unroll
  for (int i = 0; i < 4; ++i) word[i] = from[i];
}

// One lane's eight weights of a block: number s belongs to position 32 s + lane.
template <int Q>
__device__ __forceinline__ void Decode(const uint8_t* block, int lane, float (&w)[8]) {
  uint32_t head[4];
  if constexpr (Q == 6) {
    // The blocks have 210 bytes, so this read is only aligned to two.
    __builtin_memcpy(head, block + 192, 16);
    uint16_t bits;
    __builtin_memcpy(&bits, block + 208, 2);
    const float d = FromF16(bits);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const unsigned lo = block[(s / 4) * 64 + (s & 1) * 32 + lane];
      const unsigned hi = block[128 + (s / 4) * 32 + lane];
      const int q = static_cast<int>(((lo >> ((s & 2) * 2)) & 15u) |
                                     (((hi >> (2 * (s & 3))) & 3u) << 4)) - 32;
      const int scale = static_cast<int8_t>(head[s / 2] >> ((s & 1) * 16 + (lane >> 4) * 8));
      w[s] = d * static_cast<float>(scale * q);
    }
  } else {
    // Words 1 to 3: six bits each of the scales, then of the offsets. Those of the second half
    // have their upper two bits above the ones of the first, and the lower four in the last word.
    Shared(block, head);
    const float d = FromF16(head[0]), dm = FromF16(head[0] >> 16);
    const unsigned high = Q == 5 ? block[16 + lane] : 0u;
    constexpr int codes = Q == 5 ? 48 : 16;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const unsigned byte = block[codes + (s / 2) * 32 + lane];
      const unsigned nibble = (byte >> ((s & 1) * 4)) & 15u;
      const float q = static_cast<float>(nibble | (((high >> s) & 1u) << 4));
      const int at = (s & 3) * 8;
      const uint32_t scale = s < 4 ? head[1] >> at & 63u
                                   : (head[3] >> at & 15u) | (head[1] >> (at + 2) & 48u);
      const uint32_t offset = s < 4 ? head[2] >> at & 63u
                                    : (head[3] >> (at + 4) & 15u) | (head[2] >> (at + 2) & 48u);
      w[s] = d * static_cast<float>(scale) * q - dm * static_cast<float>(offset);
    }
  }
}

template <unsigned Dpp>
__device__ __forceinline__ float Moved(float value) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, value), Dpp, 0xF, 0xF, true));
}

// Sums over the wave, then over the four partial sums, for lane zero.
template <int N>
__device__ __forceinline__ void Reduce(float (&acc)[N][4], float (&total)[N]) {
#pragma unroll
  for (int i = 0; i < N * 4; ++i) {
    float& a = acc[i / 4][i % 4];
    const uint32_t bits = __builtin_bit_cast(uint32_t, a);
    a += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210u, 0xFEDCBA98u, false, false));
  }
#pragma unroll
  for (int i = 0; i < N * 4; ++i) acc[i / 4][i % 4] += Moved<0x108>(acc[i / 4][i % 4]);
#pragma unroll
  for (int i = 0; i < N * 4; ++i) acc[i / 4][i % 4] += Moved<0x104>(acc[i / 4][i % 4]);
#pragma unroll
  for (int i = 0; i < N * 4; ++i) acc[i / 4][i % 4] += Moved<0x102>(acc[i / 4][i % 4]);
#pragma unroll
  for (int i = 0; i < N * 4; ++i) {
    float result;
    asm volatile("v_add_f32_dpp %0, %1, %1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(result) : "v"(acc[i / 4][i % 4]));
    acc[i / 4][i % 4] = result;
  }
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) sum += acc[n][p];
    total[n] = sum;
  }
}

// silu(gate x) * (up x) of one output column for T rows of an expert.
template <int Q, int T>
__device__ __forceinline__ void GateUp(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ lanes,
    const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
    uint16_t* __restrict__ out, int lane) {
  const uint16_t* rows[T];
#pragma unroll
  for (int t = 0; t < T; ++t) rows[t] = x + static_cast<int>(lanes[t]) / kTopK * kHidden;
  float acc[2 * T][4] = {};
#pragma unroll 2
  for (int b = 0; b < kHidden / kBlock; ++b) {
    float g[8], u[8];
    Decode<Q>(gate + b * kBlockBytes<Q>, lane, g);
    Decode<Q>(up + b * kBlockBytes<Q>, lane, u);
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const float v = FromBf16(rows[t][b * kBlock + s * 32 + lane]);
        acc[2 * t][s & 3] += v * g[s];
        acc[2 * t + 1][s & 3] += v * u[s];
      }
    }
  }
  float total[2 * T];
  Reduce<2 * T>(acc, total);
  if (lane != 0) return;
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float a = FromBf16(ToBf16(total[2 * t])), b = FromBf16(ToBf16(total[2 * t + 1]));
    const float sig = 1.0f / (1.0f + expf(-a));
    out[t * kWidth] = ToBf16(a * sig * b);
  }
}

template <int Q>
__launch_bounds__(32, 4)
__global__ void shared_gate_up_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ bounds,
    const int64_t* __restrict__ lanes, const int32_t* __restrict__ experts,
    const int32_t* __restrict__ count, const uint8_t* __restrict__ gate,
    const uint8_t* __restrict__ up, uint16_t* __restrict__ out) {
  const int column = blockIdx.x, lane = threadIdx.x, n = *count;
  for (int entry = blockIdx.y; entry < n; entry += gridDim.y) {
    const int e = experts[entry];
    const int64_t at = static_cast<int64_t>(e * kWidth + column) * (kHidden / kBlock) * kBlockBytes<Q>;
    const int end = static_cast<int>(bounds[e + 1]);
    for (int r = static_cast<int>(bounds[e]); r < end; r += 4) {
      uint16_t* to = out + r * kWidth + column;
      switch (end - r) {
        case 1: GateUp<Q, 1>(x, lanes + r, gate + at, up + at, to, lane); break;
        case 2: GateUp<Q, 2>(x, lanes + r, gate + at, up + at, to, lane); break;
        case 3: GateUp<Q, 3>(x, lanes + r, gate + at, up + at, to, lane); break;
        default: GateUp<Q, 4>(x, lanes + r, gate + at, up + at, to, lane); break;
      }
    }
  }
}

// C output columns of the projection back, for T rows of an expert.
template <int Q, int C, int T>
__device__ __forceinline__ void Down(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ weight,
    uint16_t* __restrict__ out, int lane) {
  float acc[T * C][4] = {};
#pragma unroll
  for (int b = 0; b < kWidth / kBlock; ++b) {
    float w[C][8];
#pragma unroll
    for (int c = 0; c < C; ++c) Decode<Q>(weight + (c * 2 + b) * kBlockBytes<Q>, lane, w[c]);
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const float v = FromBf16(x[t * kWidth + b * kBlock + s * 32 + lane]);
#pragma unroll
        for (int c = 0; c < C; ++c) acc[t * C + c][s & 3] += v * w[c][s];
      }
    }
  }
  float total[T * C];
  Reduce<T * C>(acc, total);
  if (lane != 0) return;
#pragma unroll
  for (int i = 0; i < T * C; ++i) out[i / C * kHidden + i % C] = ToBf16(total[i]);
}

template <int Q, int C>
__launch_bounds__(32, 4)
__global__ void shared_down_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ bounds,
    const int32_t* __restrict__ experts, const int32_t* __restrict__ count,
    const uint8_t* __restrict__ weights, uint16_t* __restrict__ out) {
  const int column = blockIdx.x * C, lane = threadIdx.x, n = *count;
  for (int entry = blockIdx.y; entry < n; entry += gridDim.y) {
    const int e = experts[entry];
    const uint8_t* w = weights + static_cast<int64_t>(e * kHidden + column) * 2 * kBlockBytes<Q>;
    const int end = static_cast<int>(bounds[e + 1]);
    for (int r = static_cast<int>(bounds[e]); r < end; r += 4) {
      const uint16_t* from = x + r * kWidth;
      uint16_t* to = out + r * kHidden + column;
      switch (end - r) {
        case 1: Down<Q, C, 1>(from, w, to, lane); break;
        case 2: Down<Q, C, 2>(from, w, to, lane); break;
        case 3: Down<Q, C, 3>(from, w, to, lane); break;
        default: Down<Q, C, 4>(from, w, to, lane); break;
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
  if (t < n) chosen[t] = static_cast<int>(selected[t]);
  __syncthreads();
  const int key = t < n ? chosen[t] : kExperts;
  int rank = 0, start = 0;
  bool here = false;
  for (int i = 0; i < n; ++i) {
    const int e = chosen[i];
    start += e < t;
    here |= e == t;
    rank += e < key || (e == key && i < t);
  }
  bounds[t] = start;
  if (t == 0) bounds[kExperts] = n;
  if (t < n) {
    lanes[rank] = t;
    ids[rank] = key;
    sorted_weights[rank] = weights[t];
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
    int64_t groups, hipStream_t stream) {
  if (groups < 1 || (bits != 4 && bits != 5)) return static_cast<int>(hipErrorInvalidValue);
  const dim3 grid(kWidth, static_cast<unsigned>(groups));
  if (bits == 4)
    hipLaunchKernelGGL(shared_gate_up_kernel<4>, grid, dim3(32), 0, stream, x, bounds, lanes,
                       experts, count, gate, up, out);
  else
    hipLaunchKernelGGL(shared_gate_up_kernel<5>, grid, dim3(32), 0, stream, x, bounds, lanes,
                       experts, count, gate, up, out);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_qwen4_exp_shared_down(
    const uint16_t* x, const int64_t* bounds, const int32_t* experts, const int32_t* count,
    const uint8_t* weights, uint16_t* out, int64_t bits, int64_t columns, int64_t groups,
    hipStream_t stream) {
  if (groups < 1 || (columns != 1 && columns != 2 && columns != 4))
    return static_cast<int>(hipErrorInvalidValue);
  const dim3 grid(static_cast<unsigned>(kHidden / columns), static_cast<unsigned>(groups));
#define SHARED_DOWN(Q, C)                                                                \
  if (bits == Q && columns == C) {                                                       \
    hipLaunchKernelGGL((shared_down_kernel<Q, C>), grid, dim3(32), 0, stream, x, bounds, \
                       experts, count, weights, out);                                    \
    return static_cast<int>(hipGetLastError());                                          \
  }
  SHARED_DOWN(5, 1) SHARED_DOWN(5, 2) SHARED_DOWN(5, 4)
  SHARED_DOWN(6, 1) SHARED_DOWN(6, 2) SHARED_DOWN(6, 4)
#undef SHARED_DOWN
  return static_cast<int>(hipErrorInvalidValue);
}
