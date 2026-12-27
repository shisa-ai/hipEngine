// Routed expert products for raw IQ4_XS, IQ3_S and IQ3_XXS weights on FP16 WMMA.
//
// One 256-thread block serves one entry of the routed tile map (up to 64
// grouped rows of one expert) and 128 weight columns: 128 of one matrix, or 64
// of gate and 64 of up. Each 64-value stage of the weights is unpacked to FP16
// once for all rows. The tile map and row lanes are those of
// qwen4_exp_routed_f16.hip; the stage and fragment layout follow
// dense_f16_gemm.hip.
#include "gguf_iq_window.h"

namespace {

typedef _Float16 half_t;
typedef half_t half8_t __attribute__((ext_vector_type(8)));
typedef half_t half16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));

constexpr int kRows = 64, kCols = 128, kStage = 64, kStride = kStage + 8;

template <int Q, bool PAIR>
__launch_bounds__(256, 1)
__global__ void routed_gemm_kernel(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ up,
    const uint16_t* __restrict__ x, const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ tile_count, const int64_t* __restrict__ bounds,
    const int64_t* __restrict__ lanes, uint16_t* __restrict__ out, int N, int K, int top_k) {
  if (static_cast<int>(blockIdx.y) >= tile_count[0]) return;
  const int entry = tiles[blockIdx.y];
  const int expert = entry & 0xffff;
  const int64_t first = bounds[expert] + static_cast<int64_t>(entry >> 16) * kRows;
  const int rows = static_cast<int>(min(static_cast<int64_t>(kRows), bounds[expert + 1] - first));

  constexpr int kBlockCols = PAIR ? kCols / 2 : kCols;
  __shared__ __align__(16) half_t sA[kCols * kStride];
  __shared__ __align__(16) half_t sB[kRows * kStride];
  __shared__ float codebook[Q == kIQ4XS ? 16 : 1];
  fill_codebook<Q>(codebook);

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave & 1, wn = wave >> 1;
  const int col0 = blockIdx.x * kBlockCols;
  const int64_t row_bytes = static_cast<int64_t>(K / 256) * kBlockBytes<Q>;
  const int64_t expert_bytes = static_cast<int64_t>(expert) * N * row_bytes;
  weight += expert_bytes;
  if constexpr (PAIR) up += expert_bytes;

  // Thread t stages weight windows t, t+256, .. and activation windows t, t+256.
  const int window = tid & 7;
  const uint8_t* a_src[4];
  const uint16_t* b_src[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = (tid >> 3) + 32 * i;
    const uint8_t* matrix = PAIR && c >= kBlockCols ? up : weight;
    a_src[i] = matrix + static_cast<int64_t>(col0 + c % kBlockCols) * row_bytes;
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = (tid >> 3) + 32 * i;
    b_src[i] = nullptr;
    if (r < rows) {
      const int64_t source = lanes ? lanes[first + r] / top_k : first + r;
      b_src[i] = x + source * K + window * 8;
    }
  }
  half8_t areg[4], breg[2];
  auto load = [&](int stage) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float code[8];
      const WindowScale s = window_codes<Q>(
          a_src[i] + (stage >> 2) * kBlockBytes<Q>, (stage & 3) * 8 + window, codebook, code);
#pragma unroll
      for (int j = 0; j < 8; ++j) areg[i][j] = static_cast<half_t>(s.scale * code[j]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      breg[i] = half8_t{0, 0, 0, 0, 0, 0, 0, 0};
      if (!b_src[i]) continue;
      uint4 bits;
      __builtin_memcpy(&bits, b_src[i] + stage * kStage, sizeof(bits));
      const uint32_t w[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
      for (int j = 0; j < 8; ++j)
        breg[i][j] = static_cast<half_t>(bf16_bits((w[j >> 1] >> (16 * (j & 1))) & 0xffffu));
    }
  };
  auto publish = [&]() {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<half8_t*>(sA + ((tid >> 3) + 32 * i) * kStride + window * 8) = areg[i];
#pragma unroll
    for (int i = 0; i < 2; ++i)
      *reinterpret_cast<half8_t*>(sB + ((tid >> 3) + 32 * i) * kStride + window * 8) = breg[i];
  };

  // Each wave owns four 16-column fragments of 16 rows. A pair wave holds two
  // fragments of gate and the same two of up.
  float8_t acc[4];
  int fragment[4];
#pragma unroll
  for (int f = 0; f < 4; ++f) {
    acc[f] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    fragment[f] = PAIR ? 2 * wm + (f & 1) + 4 * (f >> 1) : 4 * wm + f;
  }
  const bool live = wn * 16 < rows;
  const int stages = K / kStage;
  load(0);
  publish();
  __syncthreads();
  for (int stage = 0; stage < stages; ++stage) {
    if (stage + 1 < stages) load(stage + 1);
    if (live) {
      const int r = lane & 15;
#pragma unroll
      for (int k = 0; k < kStage; k += 16) {
        const half8_t* pb = reinterpret_cast<const half8_t*>(sB + (wn * 16 + r) * kStride + k);
        const half16_t b = __builtin_bit_cast(half16_t, (half8_t[2]){pb[0], pb[1]});
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const half8_t* pa =
              reinterpret_cast<const half8_t*>(sA + (fragment[f] * 16 + r) * kStride + k);
          const half16_t a = __builtin_bit_cast(half16_t, (half8_t[2]){pa[0], pa[1]});
          acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[f]);
        }
      }
    }
    __syncthreads();
    if (stage + 1 < stages) publish();
    __syncthreads();
  }
  if (!live) return;

  // Lane L of a fragment holds row L & 15, columns 2e + (L >> 4). Pass it
  // through LDS so lane L stores eight consecutive columns of row L >> 1.
  uint16_t* bounce = reinterpret_cast<uint16_t*>(sA) + wave * 256;
#pragma unroll
  for (int f = 0; f < (PAIR ? 2 : 4); ++f) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      uint16_t value = bf16_round(acc[f][e]);
      if constexpr (PAIR) {
        const float g = bf16_bits(value);
        const float u = bf16_bits(bf16_round(acc[f + 2][e]));
        value = bf16_round(g * (1.0f / (1.0f + expf(-g))) * u);
      }
      bounce[(lane & 15) * 16 + 2 * e + (lane >> 4)] = value;
    }
    __syncwarp();
    const int r = wn * 16 + (lane >> 1);
    if (r < rows) {
      const int c = col0 + fragment[f] * 16 + (lane & 1) * 8;
      *reinterpret_cast<uint4*>(out + (first + r) * N + c) =
          *reinterpret_cast<const uint4*>(bounce + (lane >> 1) * 16 + (lane & 1) * 8);
    }
    __syncwarp();
  }
}

template <int Q>
int launch(const uint8_t* weight, const uint8_t* up, const uint16_t* x, const int32_t* tiles,
           const int32_t* tile_count, const int64_t* bounds, const int64_t* lanes,
           uint16_t* out, int N, int K, int capacity, int top_k, hipStream_t stream) {
  if (up) {
    hipLaunchKernelGGL((routed_gemm_kernel<Q, true>), dim3(N / (kCols / 2), capacity), dim3(256),
                       0, stream, weight, up, x, tiles, tile_count, bounds, lanes, out, N, K,
                       top_k);
  } else {
    hipLaunchKernelGGL((routed_gemm_kernel<Q, false>), dim3(N / kCols, capacity), dim3(256), 0,
                       stream, weight, up, x, tiles, tile_count, bounds, lanes, out, N, K, top_k);
  }
  return static_cast<int>(hipGetLastError());
}

}  // namespace

// ``up`` selects the gate/up product with SiLU; null computes ``weight`` alone.
extern "C" int hipengine_gguf_iq_routed_gemm(
    int quant, const uint8_t* weight, const uint8_t* up, const uint16_t* x,
    const int32_t* tiles, const int32_t* tile_count, const int64_t* bounds,
    const int64_t* lanes, uint16_t* out, int N, int K, int capacity, int top_k, void* stream) {
  if (!weight || !x || !tiles || !tile_count || !bounds || !out || N <= 0 || K <= 0 ||
      K % 256 || N % (up ? 64 : 128) || capacity <= 0 || top_k <= 0)
    return static_cast<int>(hipErrorInvalidValue);
  const auto s = static_cast<hipStream_t>(stream);
  switch (quant) {
    case kIQ4XS: return launch<kIQ4XS>(weight, up, x, tiles, tile_count, bounds, lanes, out, N, K, capacity, top_k, s);
    case kIQ3S: return launch<kIQ3S>(weight, up, x, tiles, tile_count, bounds, lanes, out, N, K, capacity, top_k, s);
    case kIQ3XXS: return launch<kIQ3XXS>(weight, up, x, tiles, tile_count, bounds, lanes, out, N, K, capacity, top_k, s);
    default: return static_cast<int>(hipErrorInvalidValue);
  }
}
