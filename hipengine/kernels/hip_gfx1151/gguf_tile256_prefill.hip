// Dense GGUF prefill GEMM with 256 x 256 output tiles on the wave32 F16 WMMA
// unit (gfx1151).
//
// The tile structure is ported from gufo commit
// 9cde650fa7e514b45ebcd756f9d02f3fdd2b06c4, HalfPrefillGemmKernel in
// src/families/qwen/kernels/prefill_fp16.hip:
//
//   MIT License
//
//   Copyright (c) 2026 gufo contributors
//
//   Permission is hereby granted, free of charge, to any person obtaining a
//   copy of this software and associated documentation files (the "Software"),
//   to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense,
//   and/or sell copies of the Software, and to permit persons to whom the
//   Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
//   THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
//   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//   DEALINGS IN THE SOFTWARE.
//
// One 1024-thread group owns 256 output columns and 256 activation rows. Both
// operands of four K16 steps are staged in LDS once, the next weights are
// fetched while the current ones are multiplied, and thirty-two waves share
// the staged operands. Staging keeps every weight and activation read once per
// 256 x 256 tile, where the smaller tile owners read the activations again for
// each 32-64 output columns.
//
// hipEngine changes: weights come from the resident T16 Q4_K/Q5_K tiles or
// raw IQ4_XS/IQ4_NL rows; T16 K-quant weights are one fused multiply-subtract,
// the value the other T16 owners produce; outputs are BF16. Weights round to
// FP16 and products accumulate in FP32 in K16 order, so the results equal the
// FP16-input T16 and cooperative IQ owners.

#include <hip/hip_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace {

using half_t = _Float16;
typedef half_t __attribute__((vector_size(16 * sizeof(half_t)))) half16_t;
typedef float __attribute__((vector_size(8 * sizeof(float)))) float8_t;

constexpr int kWaveSize = 32;
constexpr int kKSteps = 4;  // K16 steps staged per barrier
constexpr int kK = 16;

enum Source : int { kIq4Xs = 0, kIq4Nl = 1, kQ4T16 = 2, kQ5T16 = 3 };

template <int S>
constexpr int kBlockBytes =
    S == kIq4Xs ? 136 : S == kIq4Nl ? 18 : S == kQ4T16 ? 2368 : 2880;
template <int S>
constexpr int kBlockElements = S == kIq4Nl ? 32 : 256;
template <int S>
constexpr bool kIsT16 = S == kQ4T16 || S == kQ5T16;

// T16 block offsets (hipengine/quant/gguf_t16.py).
constexpr int kT16Dmin = 32;
constexpr int kT16Scale = 64;
constexpr int kT16Min = 192;
constexpr int kT16Quant = 320;
constexpr int kT16QuantHigh = 2368;

__device__ __forceinline__ half16_t wmma_cast(const uint4* q) {
  union { uint4 u[2]; half16_t f; } bits;
  bits.u[0] = q[0];
  bits.u[1] = q[1];
  return bits.f;
}

__device__ __forceinline__ float half_bits_to_float(unsigned bits) {
  union { uint16_t u; half_t f; } value;
  value.u = static_cast<uint16_t>(bits);
  return static_cast<float>(value.f);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits(float value) {
  union { float f32; uint32_t u32; } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

// Permute the 16-byte halves and the LDS row so that the lanes of one fragment
// load do not collide on a bank.
__device__ __forceinline__ half16_t load_swizzled(const half_t* p) {
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  uint4 q[2];
  q[0] = reinterpret_cast<const uint4*>(p)[shift];
  q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1];
  return wmma_cast(q);
}

__device__ __forceinline__ void store_swizzled(
    half_t* p, half16_t value, unsigned row) {
  union { half16_t f; uint4 u[2]; } bits;
  bits.f = value;
  const unsigned shift = (row ^ (row >> 2)) & 1;
  reinterpret_cast<uint4*>(p)[shift] = bits.u[0];
  reinterpret_cast<uint4*>(p)[shift ^ 1] = bits.u[1];
}

// Sixteen packed weights of one output column plus their scale fields.
struct PackedWeights {
  unsigned low[4];
  unsigned high[4];
  unsigned d, dmin, scale, min;
};

template <int S>
__device__ __forceinline__ PackedWeights fetch_weights(
    const uint8_t* row, unsigned col16, unsigned kk) {
  PackedWeights w;
  if constexpr (kIsT16<S>) {
    const uint8_t* block = row + static_cast<size_t>(kk / 16) * kBlockBytes<S>;
    const unsigned segment = kk & 15, subblock = segment >> 1;
    w.d = reinterpret_cast<const uint16_t*>(block)[col16];
    w.dmin = reinterpret_cast<const uint16_t*>(block + kT16Dmin)[col16];
    w.scale = block[kT16Scale + subblock * 16 + col16];
    w.min = block[kT16Min + subblock * 16 + col16];
    const uint8_t* quant = block + kT16Quant + segment * 128 + (col16 >> 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned word = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        word |= static_cast<unsigned>(quant[(i * 4 + j) * 8]) << (8 * j);
      w.low[i] = word;
    }
    if constexpr (S == kQ5T16) {
      const uint8_t* high = block + kT16QuantHigh + segment * 32 + (col16 >> 3);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          word |= static_cast<unsigned>(high[(i * 4 + j) * 2]) << (8 * j);
        w.high[i] = word;
      }
    }
  } else if constexpr (S == kIq4Xs) {
    const uint8_t* block = row + static_cast<size_t>(kk / 16) * 136;
    const unsigned segment = kk & 15, group = segment >> 1;
    uint2 head;
    __builtin_memcpy(&head, block, sizeof(head));
    const unsigned low = (head.y >> (8 * (group >> 1) + 4 * (group & 1))) & 15;
    const unsigned high = ((head.x >> 16) >> (2 * group)) & 3;
    w.d = head.x & 0xffffU;
    w.scale = low | (high << 4);
    __builtin_memcpy(w.low, block + 8 + group * 16, 16);
    w.min = segment & 1;
  } else {
    const uint8_t* block = row + static_cast<size_t>(kk / 2) * 18;
    uint16_t d;
    __builtin_memcpy(&d, block, sizeof(d));
    w.d = d;
    __builtin_memcpy(w.low, block + 2, 16);
    w.min = kk & 1;
  }
  return w;
}

// Each weight is one fused multiply that rounds once to FP16. ``Pin`` keeps
// that rounding inside this decoder: a mixed pair that merges two decoders
// would otherwise split it into an FP32 and an FP16 rounding.
template <int S, bool Pin>
__device__ __forceinline__ half16_t decode_weights(
    const PackedWeights& w, unsigned col16) {
  half16_t out;
  if constexpr (kIsT16<S>) {
    const float scale = half_bits_to_float(w.d) * static_cast<float>(w.scale);
    const float offset = half_bits_to_float(w.dmin) * static_cast<float>(w.min);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned q = (w.low[i] >> ((col16 & 1) * 4)) & 0x0f0f0f0fU;
      if constexpr (S == kQ5T16)
        q |= ((w.high[i] >> (col16 & 7)) & 0x01010101U) << 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        out[4 * i + j] = static_cast<half_t>(__builtin_fmaf(
            scale, static_cast<float>((q >> (8 * j)) & 255U), -offset));
    }
  } else {
    float scale = half_bits_to_float(w.d);
    if constexpr (S == kIq4Xs)
      scale *= static_cast<float>(static_cast<int>(w.scale) - 32);
    // The sixteen IQ4 codebook values are exact FP16 integers. Select their
    // bytes with permutes instead of sixteen table loads.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned n = (w.low[i] >> (4 * w.min)) & 0x0f0f0f0fU;
      const unsigned index = n & 0x07070707U;
      const unsigned select = ((n & 0x08080808U) >> 3) * 255;
      const unsigned lo0 = __builtin_amdgcn_perm(0x00806020U, 0x103080f0U, index);
      const unsigned lo1 = __builtin_amdgcn_perm(0x109050a0U, 0xc0408000U, index);
      const unsigned hi0 = __builtin_amdgcn_perm(0xc9cdd0d2U, 0xd4d5d6d7U, index);
      const unsigned hi1 = __builtin_amdgcn_perm(0x57555452U, 0x504e4a3cU, index);
      const unsigned lo = (lo0 & ~select) | (lo1 & select);
      const unsigned hi = (hi0 & ~select) | (hi1 & select);
      const unsigned c0 = __builtin_amdgcn_perm(hi, lo, 0x05010400U);
      const unsigned c1 = __builtin_amdgcn_perm(hi, lo, 0x07030602U);
      out[4 * i] = static_cast<half_t>(scale * half_bits_to_float(c0 & 0xffffU));
      out[4 * i + 1] = static_cast<half_t>(scale * half_bits_to_float(c0 >> 16));
      out[4 * i + 2] = static_cast<half_t>(scale * half_bits_to_float(c1 & 0xffffU));
      out[4 * i + 3] = static_cast<half_t>(scale * half_bits_to_float(c1 >> 16));
    }
  }
  if constexpr (Pin) {
    union { half16_t f; unsigned u[8]; } bits;
    bits.f = out;
#pragma unroll
    for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(bits.u[i]));
    return bits.f;
  } else {
    return out;
  }
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t value) {
  union { uint32_t u32; float f32; } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

// BM staged columns by BN activation rows per group, WM by WN waves. With
// ``Paired`` the staged columns alternate sixteen gate columns of ``weights``
// and the same sixteen up columns of ``up_weights``; one wave owns both
// accumulators and stores their SiLU product.
template <int S, int BM, int BN, int WM, int WN, bool Complete,
          bool Paired = false, int SUp = S>
__launch_bounds__(WM * WN * kWaveSize, 1)
__global__ void gguf_tile256_prefill_kernel(
    const half_t* __restrict__ x,
    const uint8_t* __restrict__ weights,
    uint16_t* __restrict__ out,
    int rows,
    int in_features,
    int out_features,
    const uint8_t* __restrict__ up_weights) {
  constexpr int kThreads = WM * WN * kWaveSize;
  constexpr int kColTiles = BM / 16, kRowTiles = BN / 16;
  constexpr int kWaveCols = kColTiles / WM, kWaveRows = kRowTiles / WN;
  constexpr int kFetchA = (BM * kKSteps + kThreads - 1) / kThreads;
  constexpr int kFetchB = (BN * kKSteps + kThreads - 1) / kThreads;
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);

  __shared__ half_t s_a[kKSteps][kColTiles][16][kK];
  __shared__ half_t s_b[kKSteps][kRowTiles][16][kK];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWaveSize, lane = tid % kWaveSize;
  const int lane16 = lane & 15, half_id = lane >> 4;
  const int wave_col = wave / WN, wave_row = wave % WN;

  // Neighbouring groups share one activation tile before moving to the next.
  constexpr unsigned kGroup = S == kIq4Xs ? 32 : 8;
  const unsigned first = blockIdx.y / kGroup * kGroup;
  const unsigned within = (blockIdx.y % kGroup) * gridDim.x + blockIdx.x;
  const unsigned tall = min(kGroup, gridDim.y - first);
  constexpr int kLogicalCols = Paired ? BM / 2 : BM;
  const int col_base = static_cast<int>(first + within % tall) * kLogicalCols;
  const int row_base = static_cast<int>(within / tall) * BN;
  const int ksteps = in_features / kK;
  const size_t row_bytes =
      static_cast<size_t>(in_features / kBlockElements<S>) * kBlockBytes<S>;
  const size_t up_row_bytes =
      static_cast<size_t>(in_features / kBlockElements<SUp>) * kBlockBytes<SUp>;

  float8_t acc[kWaveCols][kWaveRows] = {};

  // Rows past the matrix read its last row and are masked at the store.
  const uint8_t* weight_row[kFetchA];
#pragma unroll
  for (int p = 0; p < kFetchA; ++p) {
    const int staged = (p * kThreads + tid) / kKSteps;
    const bool up = Paired && staged % 32 >= 16;
    const int wanted =
        col_base + (Paired ? staged / 32 * 16 + staged % 16 : staged);
    const int col = Complete || wanted < out_features ? wanted : out_features - 1;
    weight_row[p] =
        up ? up_weights + static_cast<size_t>(kIsT16<SUp> ? col / 16 : col) * up_row_bytes
           : weights + static_cast<size_t>(kIsT16<S> ? col / 16 : col) * row_bytes;
  }
  const half_t* x_row[kFetchB];
#pragma unroll
  for (int p = 0; p < kFetchB; ++p) {
    const int wanted = row_base + (p * kThreads + tid) / kKSteps;
    x_row[p] = x + static_cast<size_t>(Complete || wanted < rows ? wanted : rows - 1) *
                       in_features;
  }

  PackedWeights packed[kFetchA];
  uint4 activation[kFetchB][2];
  const auto fetch = [&](int base) {
#pragma unroll
    for (int p = 0; p < kFetchA; ++p) {
      const int idx = p * kThreads + tid;
      if (idx < BM * kKSteps) {
        const unsigned kk = static_cast<unsigned>(base + idx % kKSteps);
        const unsigned col16 = (idx / kKSteps) & 15;
        if (S != SUp && (idx / kKSteps) % 32 >= 16)
          packed[p] = fetch_weights<SUp>(weight_row[p], col16, kk);
        else
          packed[p] = fetch_weights<S>(weight_row[p], col16, kk);
      }
    }
#pragma unroll
    for (int p = 0; p < kFetchB; ++p) {
      const int idx = p * kThreads + tid;
      if (idx < BN * kKSteps) {
        const half_t* src =
            x_row[p] + static_cast<size_t>(base + idx % kKSteps) * kK;
        activation[p][0] = *reinterpret_cast<const uint4*>(src);
        activation[p][1] = *reinterpret_cast<const uint4*>(src + 8);
      }
    }
  };
  const auto commit = [&]() {
#pragma unroll
    for (int p = 0; p < kFetchA; ++p) {
      const int idx = p * kThreads + tid, col = idx / kKSteps, ks = idx % kKSteps;
      if (idx < BM * kKSteps) {
        const int placed = col ^ ks;
        half_t* destination = &s_a[ks][placed / 16][placed % 16][0];
        if (S != SUp && col % 32 >= 16)
          store_swizzled(destination, decode_weights<SUp, S != SUp>(packed[p], col & 15), col);
        else
          store_swizzled(destination, decode_weights<S, S != SUp>(packed[p], col & 15), col);
      }
    }
#pragma unroll
    for (int p = 0; p < kFetchB; ++p) {
      const int idx = p * kThreads + tid, row = idx / kKSteps, ks = idx % kKSteps;
      if (idx < BN * kKSteps) {
        const int placed = row ^ ks;
        store_swizzled(&s_b[ks][placed / 16][placed % 16][0],
                       wmma_cast(activation[p]), row);
      }
    }
  };

  fetch(0);
  for (int base = 0; base < ksteps; base += kKSteps) {
    commit();
    __syncthreads();
    if (base + kKSteps < ksteps) fetch(base + kKSteps);
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
      half16_t a[kWaveCols];
#pragma unroll
      for (int i = 0; i < kWaveCols; ++i)
        a[i] = load_swizzled(&s_a[ks][wave_col * kWaveCols + i][lane16 ^ ks][0]);
#pragma unroll
      for (int j = 0; j < kWaveRows; ++j) {
        const half16_t b =
            load_swizzled(&s_b[ks][wave_row * kWaveRows + j][lane16 ^ ks][0]);
#pragma unroll
        for (int i = 0; i < kWaveCols; ++i)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, a[i], acc[i][j]);
      }
    }
    if constexpr (S == kIq4Xs) __builtin_amdgcn_iglp_opt(0);
    __syncthreads();
  }

  // A pair rounds both products to BF16 before the SiLU, like the two single
  // projections and the separate activation kernel.
  constexpr int kStep = Paired ? 2 : 1;
#pragma unroll
  for (int i = 0; i < kWaveCols; i += kStep) {
#pragma unroll
    for (int j = 0; j < kWaveRows; ++j) {
      const int col = col_base + (wave_col * kWaveCols + i) / kStep * 16 + lane16;
      const int row0 = row_base + (wave_row * kWaveRows + j) * 16;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int row = row0 + 2 * l + half_id;
        if (Complete || (col < out_features && row < rows)) {
          const size_t index = static_cast<size_t>(row) * out_features + col;
          if constexpr (Paired) {
            const float gate =
                bf16_bits_to_float(float_to_bf16_bits(acc[i][j][l]));
            const float up =
                bf16_bits_to_float(float_to_bf16_bits(acc[i + 1][j][l]));
            const float sigmoid = 1.0f / (1.0f + expf(-gate));
            out[index] = float_to_bf16_bits(gate * sigmoid * up);
          } else {
            out[index] = float_to_bf16_bits(acc[i][j][l]);
          }
        }
      }
    }
  }
}

template <int S>
int launch_tile256(const half_t* x, const uint8_t* weights, uint16_t* out,
                   int rows, int in_features, int out_features,
                   hipStream_t stream) {
  const dim3 grid((rows + 255) / 256, (out_features + 255) / 256);
  if (kIsT16<S> && rows % 256 == 0 && out_features % 256 == 0) {
    hipLaunchKernelGGL((gguf_tile256_prefill_kernel<S, 256, 256, 8, 4, true>),
                       grid, dim3(1024), 0, stream, x, weights, out, rows,
                       in_features, out_features, nullptr);
  } else {
    hipLaunchKernelGGL((gguf_tile256_prefill_kernel<S, 256, 256, 8, 4, false>),
                       grid, dim3(1024), 0, stream, x, weights, out, rows,
                       in_features, out_features, nullptr);
  }
  return static_cast<int>(hipGetLastError());
}

template <int S, int SUp>
int launch_tile256_pair(const half_t* x, const uint8_t* gate, const uint8_t* up,
                        uint16_t* out, int rows, int in_features,
                        int out_features, hipStream_t stream) {
  const dim3 grid((rows + 255) / 256, (out_features + 127) / 128);
  if (kIsT16<S> && kIsT16<SUp> && rows % 256 == 0 && out_features % 128 == 0) {
    hipLaunchKernelGGL(
        (gguf_tile256_prefill_kernel<S, 256, 256, 8, 4, true, true, SUp>), grid,
        dim3(1024), 0, stream, x, gate, out, rows, in_features, out_features, up);
  } else {
    hipLaunchKernelGGL(
        (gguf_tile256_prefill_kernel<S, 256, 256, 8, 4, false, true, SUp>), grid,
        dim3(1024), 0, stream, x, gate, out, rows, in_features, out_features, up);
  }
  return static_cast<int>(hipGetLastError());
}

template <int S>
int dispatch_tile256_pair(const half_t* x, const uint8_t* gate, const uint8_t* up,
                          uint16_t* out, int rows, int in_features,
                          int out_features, int up_source, hipStream_t stream) {
  switch (up_source) {
    case kIq4Xs: return launch_tile256_pair<S, kIq4Xs>(x, gate, up, out, rows, in_features, out_features, stream);
    case kIq4Nl: return launch_tile256_pair<S, kIq4Nl>(x, gate, up, out, rows, in_features, out_features, stream);
    case kQ4T16: return launch_tile256_pair<S, kQ4T16>(x, gate, up, out, rows, in_features, out_features, stream);
    case kQ5T16: return launch_tile256_pair<S, kQ5T16>(x, gate, up, out, rows, in_features, out_features, stream);
    default: return static_cast<int>(hipErrorInvalidValue);
  }
}

}  // namespace

// Gate and up share ``x`` and ``out_features``; ``out`` receives
// BF16(silu(BF16(gate)) * BF16(up)).
extern "C" int hipengine_gguf_tile256_prefill_pair_silu_fp16_in_bf16_out(
    const void* x, const void* gate, const void* up, void* out, int64_t rows,
    int64_t in_features, int64_t out_features, int gate_source, int up_source,
    hipStream_t stream) {
  if (!x || !gate || !up || !out || rows <= 0 || in_features <= 0 ||
      in_features % 256 || out_features <= 0 || out_features % 16)
    return static_cast<int>(hipErrorInvalidValue);
  const auto* activations = static_cast<const half_t*>(x);
  const auto* gate_bytes = static_cast<const uint8_t*>(gate);
  const auto* up_bytes = static_cast<const uint8_t*>(up);
  auto* result = static_cast<uint16_t*>(out);
  const int r = static_cast<int>(rows), k = static_cast<int>(in_features),
            n = static_cast<int>(out_features);
  switch (gate_source) {
    case kIq4Xs: return dispatch_tile256_pair<kIq4Xs>(activations, gate_bytes, up_bytes, result, r, k, n, up_source, stream);
    case kIq4Nl: return dispatch_tile256_pair<kIq4Nl>(activations, gate_bytes, up_bytes, result, r, k, n, up_source, stream);
    case kQ4T16: return dispatch_tile256_pair<kQ4T16>(activations, gate_bytes, up_bytes, result, r, k, n, up_source, stream);
    case kQ5T16: return dispatch_tile256_pair<kQ5T16>(activations, gate_bytes, up_bytes, result, r, k, n, up_source, stream);
    default: return static_cast<int>(hipErrorInvalidValue);
  }
}

// ``x`` holds IEEE half activations. ``in_features`` is a multiple of 256 and
// T16 sources need ``out_features`` to be a multiple of 16.
extern "C" int hipengine_gguf_tile256_prefill_fp16_in_bf16_out(
    const void* x, const void* weights, void* out, int64_t rows,
    int64_t in_features, int64_t out_features, int source, hipStream_t stream) {
  if (!x || !weights || !out || rows <= 0 || in_features <= 0 ||
      in_features % 256 || out_features <= 0)
    return static_cast<int>(hipErrorInvalidValue);
  const auto* activations = static_cast<const half_t*>(x);
  const auto* bytes = static_cast<const uint8_t*>(weights);
  auto* result = static_cast<uint16_t*>(out);
  const int r = static_cast<int>(rows), k = static_cast<int>(in_features),
            n = static_cast<int>(out_features);
  switch (source) {
    case kIq4Xs: return launch_tile256<kIq4Xs>(activations, bytes, result, r, k, n, stream);
    case kIq4Nl: return launch_tile256<kIq4Nl>(activations, bytes, result, r, k, n, stream);
    case kQ4T16:
      if (n % 16) return static_cast<int>(hipErrorInvalidValue);
      return launch_tile256<kQ4T16>(activations, bytes, result, r, k, n, stream);
    case kQ5T16:
      if (n % 16) return static_cast<int>(hipErrorInvalidValue);
      return launch_tile256<kQ5T16>(activations, bytes, result, r, k, n, stream);
    default: return static_cast<int>(hipErrorInvalidValue);
  }
}
