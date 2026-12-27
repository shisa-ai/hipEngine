// Selected-expert decode for raw IQ4_XS, IQ3_S, IQ3_XXS and Q4_K weights.
//
// One wave owns COLS output columns of one selected expert. Each lane owns
// eight consecutive K values of every 256-value block, so a lane reads its
// activations, payload bytes and scale as a few whole words instead of one
// byte per element. The gate/up kernel shares the activation window between
// both matrices and applies SiLU after rounding each projection to BF16, as
// the separate silu_mul kernel does.
//
// The lane-window geometry follows gguf_iq4_xs_local32_gemv_kernel in
// gguf_iq_dense.hip.
#include "gguf_iq_window.h"

namespace {

// Dot product of one lane's eight activations with its window of one block.
template <int Q>
__device__ __forceinline__ float window_dot(
    const uint8_t* b, int lane, const float (&x)[8], const float* codebook) {
  float code[8];
  const WindowScale s = window_codes<Q>(b, lane, codebook, code);
  float acc = 0.0f, total = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc += x[j] * code[j];
    if constexpr (Q == kQ4K) total += x[j];
  }
  return acc * s.scale - total * s.offset;
}

__device__ __forceinline__ void load_window(const uint16_t* x, float (&v)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t pair = load_u32(x + 2 * i);
    v[2 * i] = bf16_bits(pair & 0xffffu);
    v[2 * i + 1] = bf16_bits(pair >> 16);
  }
}

template <int N>
__device__ __forceinline__ void wave_sum(float (&v)[N]) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] += __shfl_down(v[i], delta);
}

template <int Q, int COLS>
__launch_bounds__(32, 8)
__global__ void expert_gate_up_silu_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
    uint16_t* __restrict__ out, int per_row, int experts, int K, int N) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * COLS;
  const int64_t expert = selected[row];
  if (expert < 0 || expert >= experts) return;
  const int lane = threadIdx.x;
  const int blocks = K / 256;
  const int row_bytes = blocks * kBlockBytes<Q>;
  const int64_t offset = (expert * N + col) * row_bytes;
  gate += offset;
  up += offset;
  x += static_cast<int64_t>(row / per_row) * K + lane * 8;
  __shared__ float codebook[Q == kIQ4XS ? 16 : 1];
  fill_codebook<Q>(codebook);
  float acc[2 * COLS] = {};
  for (int block = 0; block < blocks; ++block) {
    float v[8];
    load_window(x + block * 256, v);
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const int at = c * row_bytes + block * kBlockBytes<Q>;
      acc[2 * c] += window_dot<Q>(gate + at, lane, v, codebook);
      acc[2 * c + 1] += window_dot<Q>(up + at, lane, v, codebook);
    }
  }
  wave_sum(acc);
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const float g = bf16_bits(bf16_round(acc[2 * c]));
      const float u = bf16_bits(bf16_round(acc[2 * c + 1]));
      out[static_cast<int64_t>(row) * N + col + c] =
          bf16_round(g * (1.0f / (1.0f + expf(-g))) * u);
    }
  }
}

template <int Q, int COLS>
__launch_bounds__(32, 8)
__global__ void expert_gemv_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ selected,
    const uint8_t* __restrict__ weight, uint16_t* __restrict__ out,
    int per_row, int experts, int K, int N) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * COLS;
  const int64_t expert = selected[row];
  if (expert < 0 || expert >= experts) return;
  const int lane = threadIdx.x;
  const int blocks = K / 256;
  const int row_bytes = blocks * kBlockBytes<Q>;
  weight += (expert * N + col) * row_bytes;
  x += static_cast<int64_t>(row / per_row) * K + lane * 8;
  __shared__ float codebook[Q == kIQ4XS ? 16 : 1];
  fill_codebook<Q>(codebook);
  float acc[COLS] = {};
  for (int block = 0; block < blocks; ++block) {
    float v[8];
    load_window(x + block * 256, v);
#pragma unroll
    for (int c = 0; c < COLS; ++c)
      acc[c] += window_dot<Q>(
          weight + c * row_bytes + block * kBlockBytes<Q>, lane, v, codebook);
  }
  wave_sum(acc);
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < COLS; ++c)
      out[static_cast<int64_t>(row) * N + col + c] = bf16_round(acc[c]);
  }
}

// Dense rows: FP32 activations and unrounded FP32 results. A window is unpacked
// once for all ROWS.
template <int Q, int COLS, int ROWS>
__launch_bounds__(32, 8)
__global__ void dense_gemv_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ weight,
    float* __restrict__ out, int K, int N) {
  const int lane = threadIdx.x;
  const int blocks = K / 256;
  const int row_bytes = blocks * kBlockBytes<Q>;
  const int col = blockIdx.x * COLS;
  weight += static_cast<int64_t>(col) * row_bytes;
  x += lane * 8;
  float acc[ROWS * COLS] = {};
  for (int block = 0; block < blocks; ++block) {
    float v[ROWS][8], total[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float* p = x + static_cast<int64_t>(r) * K + block * 256;
      const float4 v0 = *reinterpret_cast<const float4*>(p);
      const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
      v[r][0] = v0.x; v[r][1] = v0.y; v[r][2] = v0.z; v[r][3] = v0.w;
      v[r][4] = v1.x; v[r][5] = v1.y; v[r][6] = v1.z; v[r][7] = v1.w;
      total[r] = 0.0f;
      if constexpr (Q == kQ5K) {
#pragma unroll
        for (int j = 0; j < 8; ++j) total[r] += v[r][j];
      }
    }
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float code[8];
      const WindowScale s = window_codes<Q>(
          weight + c * row_bytes + block * kBlockBytes<Q>, lane, nullptr, code);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot += v[r][j] * code[j];
        acc[r * COLS + c] += dot * s.scale - total[r] * s.offset;
      }
    }
  }
  wave_sum(acc);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int c = 0; c < COLS; ++c)
        out[static_cast<int64_t>(r) * N + col + c] = acc[r * COLS + c];
  }
}

template <int Q, int ROWS>
int launch_dense(const float*& x, const uint8_t* weight, float*& out, int K, int N,
                 hipStream_t stream) {
  // Wider tiles than these run out of registers.
  constexpr int COLS = ROWS > 6 ? 2 : ROWS > 2 ? 4 : ROWS == 1 ? 2 : 8;
  hipLaunchKernelGGL((dense_gemv_kernel<Q, COLS, ROWS>), dim3(N / COLS), dim3(32), 0, stream,
                     x, weight, out, K, N);
  x += static_cast<int64_t>(ROWS) * K;
  out += static_cast<int64_t>(ROWS) * N;
  return static_cast<int>(hipGetLastError());
}

// Rows run in groups of eight and one shorter group.
template <int Q>
int launch_dense_rows(const float* x, const uint8_t* weight, float* out, int rows, int K, int N,
                      hipStream_t stream) {
  int error = 0;
  for (; rows >= 8 && !error; rows -= 8) error = launch_dense<Q, 8>(x, weight, out, K, N, stream);
  if (error) return error;
  if (rows == 7) return launch_dense<Q, 7>(x, weight, out, K, N, stream);
  if (rows == 6) return launch_dense<Q, 6>(x, weight, out, K, N, stream);
  if (rows == 5) return launch_dense<Q, 5>(x, weight, out, K, N, stream);
  if (rows == 4) return launch_dense<Q, 4>(x, weight, out, K, N, stream);
  if (rows == 3) return launch_dense<Q, 3>(x, weight, out, K, N, stream);
  if (rows == 2) return launch_dense<Q, 2>(x, weight, out, K, N, stream);
  if (rows == 1) return launch_dense<Q, 1>(x, weight, out, K, N, stream);
  return 0;
}

template <int Q>
int launch_gate_up(
    const uint16_t* x, const int64_t* selected, const uint8_t* gate, const uint8_t* up,
    uint16_t* out, int per_row, int rows, int experts, int K, int N, hipStream_t stream) {
  // One token's experts are too few to fill the GPU with wide tiles.
  if (rows <= 8) {
    hipLaunchKernelGGL((expert_gate_up_silu_kernel<Q, 2>), dim3(N / 2, rows), dim3(32), 0,
                       stream, x, selected, gate, up, out, per_row, experts, K, N);
  } else {
    hipLaunchKernelGGL((expert_gate_up_silu_kernel<Q, 4>), dim3(N / 4, rows), dim3(32), 0,
                       stream, x, selected, gate, up, out, per_row, experts, K, N);
  }
  return static_cast<int>(hipGetLastError());
}

template <int Q>
int launch_gemv(
    const uint16_t* x, const int64_t* selected, const uint8_t* weight, uint16_t* out,
    int per_row, int rows, int experts, int K, int N, hipStream_t stream) {
  if (rows <= 8) {
    hipLaunchKernelGGL((expert_gemv_kernel<Q, 2>), dim3(N / 2, rows), dim3(32), 0,
                       stream, x, selected, weight, out, per_row, experts, K, N);
  } else {
    hipLaunchKernelGGL((expert_gemv_kernel<Q, 8>), dim3(N / 8, rows), dim3(32), 0,
                       stream, x, selected, weight, out, per_row, experts, K, N);
  }
  return static_cast<int>(hipGetLastError());
}

bool valid(int per_row, int rows, int experts, int K, int N) {
  return per_row > 0 && rows > 0 && rows % per_row == 0 && experts > 0 && K > 0 &&
         K % 256 == 0 && N > 0 && N % 8 == 0;
}

}  // namespace

extern "C" int hipengine_gguf_iq_expert_gate_up_silu(
    int quant, const uint16_t* x, const int64_t* selected, const uint8_t* gate,
    const uint8_t* up, uint16_t* out, int per_row, int rows, int experts, int K, int N,
    void* stream) {
  if (!x || !selected || !gate || !up || !out || !valid(per_row, rows, experts, K, N))
    return static_cast<int>(hipErrorInvalidValue);
  const auto s = static_cast<hipStream_t>(stream);
  switch (quant) {
    case kIQ4XS: return launch_gate_up<kIQ4XS>(x, selected, gate, up, out, per_row, rows, experts, K, N, s);
    case kIQ3S: return launch_gate_up<kIQ3S>(x, selected, gate, up, out, per_row, rows, experts, K, N, s);
    case kIQ3XXS: return launch_gate_up<kIQ3XXS>(x, selected, gate, up, out, per_row, rows, experts, K, N, s);
    case kQ4K: return launch_gate_up<kQ4K>(x, selected, gate, up, out, per_row, rows, experts, K, N, s);
    default: return static_cast<int>(hipErrorInvalidValue);
  }
}

extern "C" int hipengine_gguf_iq_expert_gemv(
    int quant, const uint16_t* x, const int64_t* selected, const uint8_t* weight,
    uint16_t* out, int per_row, int rows, int experts, int K, int N, void* stream) {
  if (!x || !selected || !weight || !out || !valid(per_row, rows, experts, K, N))
    return static_cast<int>(hipErrorInvalidValue);
  const auto s = static_cast<hipStream_t>(stream);
  switch (quant) {
    case kIQ4XS: return launch_gemv<kIQ4XS>(x, selected, weight, out, per_row, rows, experts, K, N, s);
    case kIQ3S: return launch_gemv<kIQ3S>(x, selected, weight, out, per_row, rows, experts, K, N, s);
    case kIQ3XXS: return launch_gemv<kIQ3XXS>(x, selected, weight, out, per_row, rows, experts, K, N, s);
    case kQ4K: return launch_gemv<kQ4K>(x, selected, weight, out, per_row, rows, experts, K, N, s);
    default: return static_cast<int>(hipErrorInvalidValue);
  }
}

extern "C" int hipengine_gguf_window_dense_gemv(
    int quant, const float* x, const uint8_t* weight, float* out, int rows, int K, int N,
    void* stream) {
  if (!x || !weight || !out || reinterpret_cast<uintptr_t>(x) % 16 || !valid(1, rows, 1, K, N))
    return static_cast<int>(hipErrorInvalidValue);
  const auto s = static_cast<hipStream_t>(stream);
  if (quant == kQ5K) return launch_dense_rows<kQ5K>(x, weight, out, rows, K, N, s);
  if (quant == kQ6K) return launch_dense_rows<kQ6K>(x, weight, out, rows, K, N, s);
  return static_cast<int>(hipErrorInvalidValue);
}
