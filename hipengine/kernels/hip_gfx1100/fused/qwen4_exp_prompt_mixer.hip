// The residual mixer of prompts, for 40 tokens and more: the write of a block's output with the norm of what results,
// the projection down to the low rank, and the projection up with the gated mean of the four streams.
//
// Ported from gufo 7906f0e (MIT License, Copyright (c) 2026 gufo contributors), src/families/qwen/qwen4exp_engine/rocm:
// HcCombineVec4Kernel and HcCombineMoeF16Kernel of kernels.hip.cpp, W8A8BlockedWmmaGEMMKernel, W8A8TailKernel and the mixer form of
// DenseF16GEMMKernel of kernels_gemm.hip.cpp, and the tile order of kernels_tile_order.hip.hpp.
//
// hipEngine changes: one launch interface with this engine's residual (BF16), block outputs (FP32 or BF16) and inject
// logits (one sum per stream); Q8_0 weights only; BF16 expert rows; no steering. A write that waits is computed again
// from its block and its logits, where gufo keeps the weights of the streams.
//
// The mixer in the middle of a layer needs the norm of a residual that nobody else reads. It can hold that write: then
// the mixer after the experts takes both, and the residual goes through memory once per layer. That one also sums the
// experts' rows itself, so their sum never goes through memory either.
//
// What passes between the three: the norm as FP16 rows, `norm_pad` halves further apart than they are wide, for the
// mean, and as signed bytes with a scale for every 32 of them, for the projection down. Rows a multiple of 4 KiB
// apart share their cache channels, and a mean reads 64 columns of 128 tokens at once.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kStreams = 4;
constexpr int kTileTokens = 128;
constexpr int kBlockBytes = 34;  // A half scale, then 32 signed codes.
constexpr int kActTokens = 16;   // Tokens of a tile of codes: 16 x 32 codes, then 16 float scales.
constexpr int kActBytes = 576;
constexpr int kActScales = 512;

using v16h = __attribute__((__vector_size__(32))) _Float16;
using v8f = __attribute__((__vector_size__(32))) float;
using v4i = __attribute__((__vector_size__(16))) int;
using v8i = __attribute__((__vector_size__(32))) int;
using half2_t = _Float16 __attribute__((ext_vector_type(2)));
using Words4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ v8i wmma(v4i a, v4i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

// SiLU(x / 4), the activation of the low rank.
__device__ __forceinline__ float low_silu(float x) {
  const float quarter = x * 0.25f;
  return quarter * sigmoid(quarter);
}

__device__ __forceinline__ uint32_t two_halves(float a, float b) {
  return __builtin_bit_cast(uint32_t, half2_t{static_cast<_Float16>(a), static_cast<_Float16>(b)});
}

// The value of lane (i ^ N) for lane i, N = 1, 2 or 4.
template <int N>
__device__ __forceinline__ float xor_lane(float v) {
  constexpr int kMask = 0x160 | N;  // ROW_XMASK
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), kMask, 0xF, 0xF, false));
}

__device__ __forceinline__ float wave_sum(float v) {
  v += xor_lane<1>(v);
  v += xor_lane<2>(v);
  v += xor_lane<4>(v);
  v += __shfl_xor_sync(0xffffffffULL, v, 8);
  v += __shfl_xor_sync(0xffffffffULL, v, 16);
  return v;
}

__device__ __forceinline__ float bf16_value(uint32_t bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ uint32_t bf16_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float4 bf16_values(uint2 u) {
  return float4{bf16_value(u.x & 0xFFFFu), bf16_value(u.x >> 16), bf16_value(u.y & 0xFFFFu), bf16_value(u.y >> 16)};
}
__device__ __forceinline__ float4 load4(const uint16_t* p) { return bf16_values(*reinterpret_cast<const uint2*>(p)); }
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
// Stores four values in BF16 and returns them as stored. A norm of those has the same bits whether it is taken in this
// launch or in one that reads them back, as when a prompt makes room for other requests between two layers.
__device__ __forceinline__ float4 store4(uint16_t* p, float4 v) {
  const uint2 words{bf16_bits(v.x) | (bf16_bits(v.y) << 16), bf16_bits(v.z) | (bf16_bits(v.w) << 16)};
  *reinterpret_cast<uint2*>(p) = words;
  return bf16_values(words);
}

__device__ __forceinline__ uint32_t code(float v, float inverse) {
  return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(roundf(v * inverse))));
}

// Four values of the norm, at place `e` of a row: as halves to `out`, and as codes to token `within` of `tiles`. Every
// lane of a wave takes part, so lanes that are not `live` carry zeros. Eight lanes hold a block of 32. They share its
// largest value, and each stores its four codes as a word.
__device__ __forceinline__ void put_norm(float4 n, int e, bool live, _Float16* out, int8_t* tiles, int within) {
  if (live) *reinterpret_cast<uint2*>(out + e) = uint2{two_halves(n.x, n.y), two_halves(n.z, n.w)};
  float largest = fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
  largest = fmaxf(largest, xor_lane<4>(largest));
  largest = fmaxf(largest, xor_lane<2>(largest));
  largest = fmaxf(largest, xor_lane<1>(largest));
  if (live) {
    const float d = largest / 127.0f, inverse = d != 0.0f ? 1.0f / d : 0.0f;
    const int place = e % 32;
    int8_t* tile = tiles + static_cast<int64_t>(e / 32) * kActBytes;
    *reinterpret_cast<uint32_t*>(tile + (place >> 4) * 256 + within * 16 + (place & 15)) =
        code(n.x, inverse) | (code(n.y, inverse) << 8) | (code(n.z, inverse) << 16) | (code(n.w, inverse) << 24);
    if (place == 0) reinterpret_cast<float*>(tile + kActScales)[within] = d;
  }
}

__device__ __forceinline__ void add4(float4& to, float weight, float4 v) {
  to = float4{fmaf(weight, v.x, to.x), fmaf(weight, v.y, to.y), fmaf(weight, v.z, to.z), fmaf(weight, v.w, to.w)};
}

// What a stream takes of a block.
__device__ __forceinline__ float stream_weight(const float* logits, int t, int s) {
  return 2.0f / (1.0f + expf(-(logits[static_cast<int64_t>(t) * kStreams + s] / static_cast<float>(kStreams))));
}

struct None {};
template <typename A, typename B> constexpr bool kSame = false;
template <typename A> constexpr bool kSame<A, A> = true;

// One token per 256 threads, two tokens per workgroup, which read the same norm and inject weights. With a block the
// residual `source` takes it, each stream with its own weight, and goes to `residual`, unless that is null: then the
// write is held. The norm of each stream then goes to `norm` and `codes`, and its products with the inject weights,
// summed, to `inject_out`.
template <typename Block, int kChunks, bool kInject>
__launch_bounds__(2 * kThreads) __global__ void combine_kernel(
    const uint16_t* __restrict__ source, const Block* __restrict__ block, const float* __restrict__ logits,
    uint16_t* __restrict__ residual, const float* __restrict__ gamma, const float* __restrict__ inject,
    _Float16* __restrict__ norm, int8_t* __restrict__ codes, float* __restrict__ inject_out, int rows, int hidden,
    int norm_pad, float eps) {
  constexpr bool kWrites = !kSame<Block, None>;
  __shared__ float s_sums[2][kStreams][kThreads / 32];
  const int part = threadIdx.x / kThreads, tx = threadIdx.x % kThreads;
  const int lane = tx & 31, wave = tx >> 5;
  auto& sums = s_sums[part];
  const int at = blockIdx.x * 2 + part;
  const bool live = at < rows;
  const int t = live ? at : rows - 1;  // A part past the last token reads that one and stores nothing.
  const int width = kStreams * hidden, limit = live ? width : 0;

  float weight[kStreams] = {};
  if constexpr (kWrites) {
#pragma unroll
    for (int s = 0; s < kStreams; ++s) weight[s] = stream_weight(logits, t, s);
  }
  const uint16_t* from = source + static_cast<int64_t>(t) * width;
  uint16_t* to = residual + static_cast<int64_t>(t) * width;
  float4 v[kChunks];
  float squares[kStreams] = {};
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int e = (c * kThreads + tx) * 4;
    v[c] = float4{0.0f, 0.0f, 0.0f, 0.0f};
    if (e < limit) {
      const int s = e / hidden;
      v[c] = load4(from + e);
      if constexpr (kWrites) {
        const float4 b = load4(block + static_cast<int64_t>(t) * hidden + (e - s * hidden));
        const float w = weight[s];
        v[c] = float4{v[c].x + b.x * w, v[c].y + b.y * w, v[c].z + b.z * w, v[c].w + b.w * w};
        if (residual != nullptr) v[c] = store4(to + e, v[c]);
      }
      const float square = v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
      for (int k = 0; k < kStreams; ++k) squares[k] += k == s ? square : 0.0f;
    }
  }
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    squares[s] = wave_sum(squares[s]);
    if (lane == 0) sums[s][wave] = squares[s];
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    float total = 0.0f;
#pragma unroll
    for (int q = 0; q < kThreads / 32; ++q) total += sums[s][q];
    scale[s] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }

  _Float16* out = norm + static_cast<int64_t>(t) * (width + norm_pad);
  int8_t* tiles = codes + static_cast<int64_t>(t / kActTokens) * (width / 32) * kActBytes;
  const int within = t % kActTokens;
  float dots[kStreams] = {};
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int e = (c * kThreads + tx) * 4;
    // Every lane takes part in the maxima below, so lanes past the row carry zeros.
    float4 n{0.0f, 0.0f, 0.0f, 0.0f};
    if (e < limit) {
      const float4 g = *reinterpret_cast<const float4*>(gamma + e);
      const float s = scale[e / hidden];
      n = float4{v[c].x * s * g.x, v[c].y * s * g.y, v[c].z * s * g.z, v[c].w * s * g.w};
      if constexpr (kInject) {
#pragma unroll
        for (int o = 0; o < kStreams; ++o) {
          const float4 w = *reinterpret_cast<const float4*>(inject + static_cast<int64_t>(o) * width + e);
          dots[o] = fmaf(w.w, n.w, fmaf(w.z, n.z, fmaf(w.y, n.y, fmaf(w.x, n.x, dots[o]))));
        }
      }
    }
    put_norm(n, e, e < limit, out, tiles, within);
  }
  if constexpr (kInject) {
#pragma unroll
    for (int o = 0; o < kStreams; ++o) dots[o] = wave_sum(dots[o]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int o = 0; o < kStreams; ++o) sums[o][wave] = dots[o];
    }
    __syncthreads();
    if (live && tx < kStreams) {
      float total = 0.0f;
#pragma unroll
      for (int q = 0; q < kThreads / 32; ++q) total += sums[tx][q];
      inject_out[static_cast<int64_t>(t) * kStreams + tx] = total;
    }
  }
}

// The block of an expert layer: `used` rows of BF16 per token, `stride` values apart, each times its weight, and the
// shared expert times its gate.
struct Experts {
  const uint16_t* rows;
  const float* weights;
  const float* shared;
  const float* gate;
  int used, stride;
};
constexpr int kUsed = 8;

// The write that ends a layer. The residual `source` takes first the held block of the layer's other half, `prior`, if
// there is one, then the experts' sum or `block`, and goes to `residual`. The rest is that of combine_kernel, here with
// the same places of all four streams in one lane. Without `norm` the residual is all there is.
template <bool kExperts, int kChunks, bool kPrior, bool kNorm, bool kInject>
__launch_bounds__(2 * kThreads) __global__ void settle_kernel(
    const uint16_t* __restrict__ source, const float* __restrict__ prior, const float* __restrict__ prior_logits,
    const uint16_t* __restrict__ block, Experts experts, const float* __restrict__ logits,
    uint16_t* __restrict__ residual, const float* __restrict__ gamma, const float* __restrict__ inject,
    _Float16* __restrict__ norm, int8_t* __restrict__ codes, float* __restrict__ inject_out, int rows, int hidden,
    int norm_pad, float eps) {
  __shared__ float s_sums[2][kStreams][kThreads / 32];
  const int part = threadIdx.x / kThreads, tx = threadIdx.x % kThreads;
  const int lane = tx & 31, wave = tx >> 5;
  auto& sums = s_sums[part];
  const int at = blockIdx.x * 2 + part;
  const bool live = at < rows;
  const int t = live ? at : rows - 1;
  const int width = kStreams * hidden, limit = live ? hidden : 0;
  float weight[kStreams], prior_weight[kStreams] = {}, share[kUsed] = {}, gate = 0.0f;
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    weight[s] = stream_weight(logits, t, s);
    if constexpr (kPrior) prior_weight[s] = stream_weight(prior_logits, t, s);
  }
  if constexpr (kExperts) {
#pragma unroll
    for (int k = 0; k < kUsed; ++k) share[k] = experts.weights[static_cast<int64_t>(t) * kUsed + k];
    gate = 1.0f / (1.0f + expf(-experts.gate[t]));
  }
  const uint16_t* from = source + static_cast<int64_t>(t) * width;
  uint16_t* to = residual + static_cast<int64_t>(t) * width;
  const uint16_t* expert = experts.rows + static_cast<int64_t>(t) * kUsed * experts.stride;
  float4 v[kStreams][kChunks];
  float squares[kStreams] = {};
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int i = (c * kThreads + tx) * 4;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) v[s][c] = float4{0.0f, 0.0f, 0.0f, 0.0f};
    if (i < limit) {
      // No load depends on another, so they all leave before the first sum.
      uint2 words[kStreams], row_words[kExperts ? kUsed : 1];
#pragma unroll
      for (int s = 0; s < kStreams; ++s) words[s] = *reinterpret_cast<const uint2*>(from + s * hidden + i);
      float4 held{}, b{0.0f, 0.0f, 0.0f, 0.0f}, shared{};
      if constexpr (kPrior) held = load4(prior + static_cast<int64_t>(t) * hidden + i);
      if constexpr (kExperts) {
#pragma unroll
        for (int k = 0; k < kUsed; ++k)
          row_words[k] = *reinterpret_cast<const uint2*>(expert + static_cast<int64_t>(k) * experts.stride + i);
        shared = load4(experts.shared + static_cast<int64_t>(t) * hidden + i);
#pragma unroll
        for (int k = 0; k < kUsed; ++k) add4(b, share[k], bf16_values(row_words[k]));
        add4(b, gate, shared);
      } else {
        row_words[0] = *reinterpret_cast<const uint2*>(block + static_cast<int64_t>(t) * hidden + i);
        b = bf16_values(row_words[0]);
      }
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        float4 r = bf16_values(words[s]);
        if constexpr (kPrior) add4(r, prior_weight[s], held);
        add4(r, weight[s], b);
        r = store4(to + s * hidden + i, r);
        v[s][c] = r;
        squares[s] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
      }
    }
  }
  if constexpr (!kNorm) return;
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    squares[s] = wave_sum(squares[s]);
    if (lane == 0) sums[s][wave] = squares[s];
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    float total = 0.0f;
#pragma unroll
    for (int q = 0; q < kThreads / 32; ++q) total += sums[s][q];
    scale[s] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  _Float16* out = norm + static_cast<int64_t>(t) * (width + norm_pad);
  int8_t* tiles = codes + static_cast<int64_t>(t / kActTokens) * (width / 32) * kActBytes;
  float dots[kStreams] = {};
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int i = (c * kThreads + tx) * 4;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      const int e = s * hidden + i;
      float4 n{0.0f, 0.0f, 0.0f, 0.0f};
      if (i < limit) {
        const float4 g = load4(gamma + e);
        n = float4{v[s][c].x * scale[s] * g.x, v[s][c].y * scale[s] * g.y, v[s][c].z * scale[s] * g.z,
                   v[s][c].w * scale[s] * g.w};
        if constexpr (kInject) {
#pragma unroll
          for (int o = 0; o < kStreams; ++o) {
            const float4 w = load4(inject + static_cast<int64_t>(o) * width + e);
            dots[o] = fmaf(w.w, n.w, fmaf(w.z, n.z, fmaf(w.y, n.y, fmaf(w.x, n.x, dots[o]))));
          }
        }
      }
      put_norm(n, e, i < limit, out, tiles, t % kActTokens);
    }
  }
  if constexpr (kInject) {
#pragma unroll
    for (int o = 0; o < kStreams; ++o) dots[o] = wave_sum(dots[o]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int o = 0; o < kStreams; ++o) sums[o][wave] = dots[o];
    }
    __syncthreads();
    if (live && tx < kStreams) {
      float total = 0.0f;
#pragma unroll
      for (int q = 0; q < kThreads / 32; ++q) total += sums[tx][q];
      inject_out[static_cast<int64_t>(t) * kStreams + tx] = total;
    }
  }
}

struct Tile {
  int token, row;
};

// Token tiles go in groups of 256 tokens, and each group takes all row tiles before the next one starts, so that its
// activations stay in the caches while the weights pass.
__device__ __forceinline__ Tile grouped_tile() {
  constexpr unsigned kGroup = 256 / kTileTokens;
  const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x, per_group = kGroup * gridDim.y;
  const unsigned first = linear / per_group * kGroup, width = min(kGroup, gridDim.x - first);
  const unsigned rest = linear % per_group;
  return {static_cast<int>(first + rest % width), static_cast<int>(rest / width)};
}

// The product of a K32 block as a float: the sum is accumulated onto the bits of 1.5 * 2^23, which one subtraction takes
// off exactly, as it stays below 2^22.
constexpr int kBias = 0x4B400000;
__device__ __forceinline__ float unbiased(int sum) {
#pragma clang fp reassociate(off) contract(off)
  return __builtin_bit_cast(float, sum) - 12582912.0f;
}

// low[rows, rank] = SiLU(codes @ weight.T / 4), BM outputs of 128 tokens, in stages of BK blocks of 32. 64 outputs in
// stages of four share the work of a long piece out well. A short one makes too few workgroups of that size, so there
// it is 32 in stages of eight, and the tiles of a token tile follow each other.
template <int BM, int BK>
__launch_bounds__(kThreads) __global__ void down_kernel(
    const uint8_t* __restrict__ w, const int8_t* __restrict__ codes, _Float16* __restrict__ low, int rows, int rank,
    int width) {
  constexpr int BN = kTileTokens, WN = BM == 64 ? 4 : 8;  // Groups of tokens. The waves of each share the outputs.
  static_assert(BM * BK == kThreads && BM * WN == 256);
  constexpr int kRowTiles = BM / 16, kTokTiles = BN / 16, kWaveRows = 2, kWaveToks = kTokTiles / WN;
  constexpr int kA = BK * kRowTiles * 32 * 16, kDw = BK * kRowTiles * 16 * 4;
  constexpr int kB = BK * kTokTiles * 32 * 16, kDx = BK * kTokTiles * 16 * 4;
  constexpr int kStride = 36;  // Of the transposed rows: four floats of padding against bank conflicts.
  __shared__ __attribute__((aligned(16))) uint8_t lds[kA + kDw + kB + kDx];
  static_assert(8 * 16 * kStride * sizeof(float) <= sizeof(lds));
  auto* s_a = reinterpret_cast<v4i(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float(*)[kRowTiles][16]>(lds + kA);
  auto* s_b = reinterpret_cast<v4i(*)[kTokTiles][32]>(lds + kA + kDw);
  auto* s_dx = reinterpret_cast<float(*)[kTokTiles][16]>(lds + kA + kDw + kB);
  const int blocks = width / 32;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sub = lane & 15, half = lane >> 4;
  const int wave_row = wave / WN, wave_tok = wave % WN;
  const Tile tile = BM == 64 ? grouped_tile() : Tile{static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x)};
  const int r0 = tile.row * BM, t0 = tile.token * BN;
  const int row = r0 + tid / BK;
  const uint8_t* a_row = w + static_cast<int64_t>(row) * blocks * kBlockBytes;
  // A wave reads the 16 tokens of one tile of codes. Tiles past the last token were never written, and count as zero.
  const int8_t* b_tile = codes + static_cast<int64_t>(t0 / kActTokens + wave) * blocks * kActBytes;
  const bool b_live = t0 + wave * kActTokens < rows;
  // Neighbouring lanes write the same row of every block's plane, all in one bank. This spreads them.
  const auto spread = [](int kb) { return ((kb & 1) << 1) | ((kb & 2) << 2) | ((kb & 4) >> 2); };

  v4i a_lo, a_hi, b_codes[BK];
  float a_scale, b_scale[BK];
  const auto fetch = [&](int kb0) {
    const uint8_t* block = a_row + static_cast<int64_t>(kb0 + tid % BK) * kBlockBytes;
    __builtin_memcpy(&a_lo, block + 2, 16);
    __builtin_memcpy(&a_hi, block + 18, 16);
    a_scale = static_cast<float>(*reinterpret_cast<const _Float16*>(block));
#pragma unroll
    for (int i = 0; i < BK; ++i) {
      b_codes[i] = v4i{0, 0, 0, 0};
      b_scale[i] = 0.0f;
      if (b_live) {
        const int8_t* from = b_tile + static_cast<int64_t>(kb0 + i) * kActBytes;
        b_codes[i] = reinterpret_cast<const v4i*>(from)[lane];
        b_scale[i] = reinterpret_cast<const float*>(from + kActScales)[sub];
      }
    }
  };
  const auto commit = [&]() {
    const int r = tid / BK, kb = tid % BK, place = r % 16;
    s_a[kb][r / 16][place ^ spread(kb)] = a_lo;
    s_a[kb][r / 16][16 + (place ^ spread(kb))] = a_hi;
    s_dw[kb][r / 16][place % 2 == 0 ? place / 2 : 8 + place / 2] = a_scale;
#pragma unroll
    for (int i = 0; i < BK; ++i) {
      s_b[i][wave][lane] = b_codes[i];
      if (lane < 16) s_dx[i][wave][lane] = b_scale[i];
    }
  };

  float acc[kWaveRows][kWaveToks][8];
#pragma unroll
  for (int i = 0; i < kWaveRows; ++i)
#pragma unroll
    for (int j = 0; j < kWaveToks; ++j)
#pragma unroll
      for (int l = 0; l < 8; ++l) acc[i][j][l] = 0.0f;
  fetch(0);
  for (int kb0 = 0; kb0 < blocks; kb0 += BK) {
    commit();
    __syncthreads();
    if (kb0 + BK < blocks) fetch(kb0 + BK);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v4i a0[kWaveRows], a1[kWaveRows];
      float dw[kWaveRows][8];
#pragma unroll
      for (int i = 0; i < kWaveRows; ++i) {
        const int rt = wave_row * kWaveRows + i;
        a0[i] = s_a[kb][rt][sub ^ spread(kb)];
        a1[i] = s_a[kb][rt][16 + (sub ^ spread(kb))];
        const float4 first = *reinterpret_cast<const float4*>(&s_dw[kb][rt][half * 8]);
        const float4 last = *reinterpret_cast<const float4*>(&s_dw[kb][rt][half * 8 + 4]);
        const float all[8] = {first.x, first.y, first.z, first.w, last.x, last.y, last.z, last.w};
#pragma unroll
        for (int l = 0; l < 8; ++l) dw[i][l] = all[l];
      }
#pragma unroll
      for (int j = 0; j < kWaveToks; ++j) {
        const int tt = wave_tok * kWaveToks + j;
        const v4i b0 = s_b[kb][tt][sub], b1 = s_b[kb][tt][16 + sub];
        const float dx = s_dx[kb][tt][sub];
#pragma unroll
        for (int i = 0; i < kWaveRows; ++i) {
          v8i sum = {kBias, kBias, kBias, kBias, kBias, kBias, kBias, kBias};
          sum = wmma(a0[i], b0, sum);
          sum = wmma(a1[i], b1, sum);
          // Written out, so that the tail kernel rounds alike.
#pragma unroll
          for (int l = 0; l < 8; ++l)
            acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, unbiased(sum[l])), dw[i][l], acc[i][j][l]);
        }
      }
      // LLVM 23 hoists the next block's operands above this one's matrix work, which spills registers.
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }
  // acc[i][j][l] is output 2 l + half of its tile and token sub. Transposed through LDS, so that a wave stores 32
  // neighbouring outputs of a token.
  float* staged = reinterpret_cast<float*>(lds) + wave * 16 * kStride;
#pragma unroll
  for (int j = 0; j < kWaveToks; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      staged[sub * kStride + 2 * l + half] = acc[0][j][l];
      staged[sub * kStride + 16 + 2 * l + half] = acc[1][j][l];
    }
    __builtin_amdgcn_wave_barrier();
    const int token = t0 + (wave_tok * kWaveToks + j) * 16 + (lane >> 1), first = (lane & 1) * 16;
    if (token < rows) {
      const float4* from = reinterpret_cast<const float4*>(staged + (lane >> 1) * kStride + first);
      uint2* to = reinterpret_cast<uint2*>(low + static_cast<int64_t>(token) * rank + r0 + wave_row * 32 + first);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 x = from[q];
        to[q] = uint2{two_halves(low_silu(x.x), low_silu(x.y)), two_halves(low_silu(x.z), low_silu(x.w))};
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// The same for a few tokens after the last whole tile, one wave per output: lanes form the exact integer product of a
// block, and their sums run in the order of the blocks. Otherwise these tokens cost a second round of workgroups.
template <int kSteps>
__launch_bounds__(kThreads) __global__ void down_tail_kernel(
    const uint8_t* __restrict__ w, const int8_t* __restrict__ codes, _Float16* __restrict__ low, int first, int rank,
    int width) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), token = first + blockIdx.y, lane = threadIdx.x & 31;
  if (row >= rank) return;
  const int blocks = width / 32, within = token % kActTokens;
  const uint8_t* a_row = w + static_cast<int64_t>(row) * blocks * kBlockBytes;
  const int8_t* tiles = codes + static_cast<int64_t>(token / kActTokens) * blocks * kActBytes;
  float product[kSteps], scale[kSteps];
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const int kb = s * 32 + lane;
    product[s] = scale[s] = 0.0f;
    if (kb < blocks) {
      const uint8_t* block = a_row + static_cast<int64_t>(kb) * kBlockBytes;
      const int8_t* tile = tiles + static_cast<int64_t>(kb) * kActBytes;
      int a[8];
      __builtin_memcpy(a, block + 2, 32);
      const int4 lo = *reinterpret_cast<const int4*>(tile + within * 16);
      const int4 hi = *reinterpret_cast<const int4*>(tile + 256 + within * 16);
      const int b[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      int sum = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) sum = __builtin_amdgcn_sudot4(true, a[q], true, b[q], sum, false);
      product[s] = __fmul_rn(reinterpret_cast<const float*>(tile + kActScales)[within], static_cast<float>(sum));
      scale[s] = static_cast<float>(*reinterpret_cast<const _Float16*>(block));
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < kSteps; ++s)
#pragma unroll
    for (int l = 0; l < 32; ++l) {
      if (s * 32 + l >= blocks) break;
      const float p = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, product[s]), l));
      const float d = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, scale[s]), l));
      acc = __fmaf_rn(p, d, acc);
    }
  if (lane == 0) low[static_cast<int64_t>(token) * rank + row] = static_cast<_Float16>(low_silu(acc));
}

// Four signed codes to halves: 1024 + (q + 128) as FP16 bits, less 1152, times the block's scale.
__device__ __forceinline__ void codes_to_halves(uint32_t codes, half2_t scale, uint32_t& lo, uint32_t& hi) {
  constexpr uint32_t kMagic = 0x64646464u;
  const half2_t offset = {-1152.0f, -1152.0f};
  codes ^= 0x80808080u;
  const uint32_t p0 = __builtin_amdgcn_perm(codes, kMagic, 0x01050004u);
  const uint32_t p1 = __builtin_amdgcn_perm(codes, kMagic, 0x03070206u);
  lo = __builtin_bit_cast(uint32_t, static_cast<half2_t>((__builtin_bit_cast(half2_t, p0) + offset) * scale));
  hi = __builtin_bit_cast(uint32_t, static_cast<half2_t>((__builtin_bit_cast(half2_t, p1) + offset) * scale));
}

// mixed[rows, hidden] = the mean over the streams of norm * sigmoid(low @ weight.T), 64 columns of 128 tokens, in stages
// of one block of 32. The weight rows of the four streams are interleaved within a tile, so each group of four outputs
// makes one element. All tiles of a token tile follow each other. `mixed` or `mixed_half` may be null.
__launch_bounds__(kThreads) __global__ void up_mean_kernel(
    const uint8_t* __restrict__ w, const _Float16* __restrict__ low, const _Float16* __restrict__ norm,
    float* __restrict__ mixed, _Float16* __restrict__ mixed_half, int rows, int rank, int hidden, int norm_pad,
    int half_stride) {
  constexpr int BM = 256, BN = kTileTokens, WM = 4, WN = 2;
  constexpr int kWaveRows = BM / 16 / WM, kWaveToks = BN / 16 / WN;
  constexpr int kColumns = BM / kStreams, kGateStride = kColumns + 1, kPlane = 16 * kGateStride;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[(BM + BN) * 4];
  static_assert(kStreams * kPlane * sizeof(float) <= sizeof(s_lds));
  auto* s_a = reinterpret_cast<uint4(*)[4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[4]>(s_lds + BM * 4);
  // The chunks of nearby rows are permuted so that a fragment read covers all bank groups.
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sub = lane & 15, half = lane >> 4;
  const int wave_row = wave / WN, wave_tok = wave % WN;
  const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
  const int t0 = static_cast<int>(linear / gridDim.y) * BN, column0 = static_cast<int>(linear % gridDim.y) * kColumns;
  const int blocks = rank / 32;
  const uint8_t* a_row = w + static_cast<int64_t>((tid % kStreams) * hidden + column0 + tid / kStreams) * blocks * kBlockBytes;
  const _Float16* b_row = tid < BN && t0 + tid < rows ? low + static_cast<int64_t>(t0 + tid) * rank : nullptr;
  Words4 a_codes[2], b_data[4];
  uint32_t a_scale = 0;
  const auto fetch = [&](int kb) {
    const uint8_t* block = a_row + static_cast<int64_t>(kb) * kBlockBytes;
    a_scale = *reinterpret_cast<const uint16_t*>(block);
    __builtin_memcpy(&a_codes[0], block + 2, 16);
    __builtin_memcpy(&a_codes[1], block + 18, 16);
#pragma unroll
    for (int c = 0; c < 4; ++c)
      b_data[c] = b_row != nullptr ? reinterpret_cast<const Words4*>(b_row + kb * 32)[c] : Words4{0u, 0u, 0u, 0u};
  };
  const auto commit = [&]() {
    const _Float16 scale1 = __builtin_bit_cast(_Float16, static_cast<uint16_t>(a_scale));
    const half2_t scale = {scale1, scale1};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint32_t v[4];
      codes_to_halves(a_codes[c / 2][2 * (c % 2)], scale, v[0], v[1]);
      codes_to_halves(a_codes[c / 2][2 * (c % 2) + 1], scale, v[2], v[3]);
      s_a[tid][swizzle(tid, c)] = make_uint4(v[0], v[1], v[2], v[3]);
    }
    if (tid < BN) {
#pragma unroll
      for (int c = 0; c < 4; ++c) s_b[tid][swizzle(tid, c)] = __builtin_bit_cast(uint4, b_data[c]);
    }
  };
  v8f acc[kWaveRows][kWaveToks];
#pragma unroll
  for (int i = 0; i < kWaveRows; ++i)
#pragma unroll
    for (int j = 0; j < kWaveToks; ++j) acc[i][j] = v8f{};
  fetch(0);
  for (int kb = 0; kb < blocks; ++kb) {
    commit();
    __syncthreads();
    if (kb + 1 < blocks) fetch(kb + 1);
    // Keeps the next stage's loads ahead of the matrix work.
    __builtin_amdgcn_sched_barrier(0);
    v16h a_lo[kWaveRows], a_hi[kWaveRows];
#pragma unroll
    for (int i = 0; i < kWaveRows; ++i) {
      const int row = (wave_row * kWaveRows + i) * 16 + sub;
      uint4 c[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) c[q] = s_a[row][swizzle(row, q)];
      __builtin_memcpy(&a_lo[i], &c[0], 32);
      __builtin_memcpy(&a_hi[i], &c[2], 32);
    }
#pragma unroll
    for (int j = 0; j < kWaveToks; ++j) {
      const int t = (wave_tok * kWaveToks + j) * 16 + sub;
      uint4 c[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) c[q] = s_b[t][swizzle(t, q)];
      v16h b_lo, b_hi;
      __builtin_memcpy(&b_lo, &c[0], 32);
      __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
      for (int i = 0; i < kWaveRows; ++i) {
        acc[i][j] = wmma(a_lo[i], b_lo, acc[i][j]);
        acc[i][j] = wmma(a_hi[i], b_hi, acc[i][j]);
      }
    }
    __syncthreads();
  }

  // 16 tokens at a time, each by 16 threads. Their norm rows load a step ahead.
  float* gates = reinterpret_cast<float*>(s_lds);
  const int in_tile = tid / (kColumns / 4), column = (tid % (kColumns / 4)) * 4;
  const auto token_of = [&](int step) { return t0 + (step % WN * kWaveToks + step / WN) * 16 + in_tile; };
  uint2 ahead[kStreams] = {};
  const auto load = [&](int step) {
    const int token = token_of(step);
    if (token >= rows) return;
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
      ahead[s] = *reinterpret_cast<const uint2*>(
          norm + static_cast<int64_t>(token) * (kStreams * hidden + norm_pad) + s * hidden + column0 + column);
  };
  load(0);
#pragma unroll
  for (int step = 0; step < kWaveToks * WN; ++step) {
    uint2 raw[kStreams];
    __builtin_memcpy(raw, ahead, sizeof(raw));
    if (step + 1 < kWaveToks * WN) load(step + 1);
    if (wave_tok == step % WN) {
#pragma unroll
      for (int i = 0; i < kWaveRows; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int row = (wave_row * kWaveRows + i) * 16 + 2 * l + half;
          gates[row % kStreams * kPlane + sub * kGateStride + row / kStreams] = acc[i][step / WN][l];
        }
    }
    __syncthreads();
    const int token = token_of(step);
    if (token < rows) {
      float value[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        const float* g = gates + s * kPlane + in_tile * kGateStride + column;
        const half2_t n[2] = {__builtin_bit_cast(half2_t, raw[s].x), __builtin_bit_cast(half2_t, raw[s].y)};
#pragma unroll
        for (int q = 0; q < 4; ++q) value[q] = fmaf(static_cast<float>(n[q / 2][q % 2]), sigmoid(g[q]), value[q]);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) value[q] *= 0.25f;
      if (mixed != nullptr)
        *reinterpret_cast<float4*>(mixed + static_cast<int64_t>(token) * hidden + column0 + column) =
            float4{value[0], value[1], value[2], value[3]};
      if (mixed_half != nullptr)
        *reinterpret_cast<uint2*>(mixed_half + static_cast<int64_t>(token) * half_stride + column0 + column) =
            uint2{two_halves(value[0], value[1]), two_halves(value[2], value[3])};
    }
    __syncthreads();
  }
}

template <typename Block>
int launch_combine(const void* source, const void* block, const void* logits, void* residual, const void* gamma,
                   const void* inject, void* norm, void* codes, void* inject_out, int rows, int hidden, int norm_pad,
                   float eps, hipStream_t stream) {
  const dim3 grid((rows + 1) / 2), threads(2 * kThreads);
#define HIPENGINE_COMBINE(CHUNKS, INJECT)                                                                          \
  combine_kernel<Block, CHUNKS, INJECT><<<grid, threads, 0, stream>>>(                                             \
      static_cast<const uint16_t*>(source), static_cast<const Block*>(block), static_cast<const float*>(logits),   \
      static_cast<uint16_t*>(residual), static_cast<const float*>(gamma), static_cast<const float*>(inject),       \
      static_cast<_Float16*>(norm), static_cast<int8_t*>(codes), static_cast<float*>(inject_out), rows, hidden,    \
      norm_pad, eps)
  if (hidden <= 2048) {
    if (inject) HIPENGINE_COMBINE(8, true); else HIPENGINE_COMBINE(8, false);
  } else {
    if (inject) HIPENGINE_COMBINE(10, true); else HIPENGINE_COMBINE(10, false);
  }
#undef HIPENGINE_COMBINE
  return hipGetLastError();
}

template <bool kValue>
struct Flag {
  static constexpr bool value = kValue;
};

template <bool kExperts, int kChunks>
int launch_settle(const void* source, const void* prior, const void* prior_logits, const void* block, Experts experts,
                  const void* logits, void* residual, const void* gamma, const void* inject, void* norm, void* codes,
                  void* inject_out, int rows, int hidden, int norm_pad, float eps, hipStream_t stream) {
  const dim3 grid((rows + 1) / 2), threads(2 * kThreads);
  const auto launch = [&](auto has_prior, auto has_norm, auto has_inject) {
    settle_kernel<kExperts, kChunks, has_prior.value, has_norm.value, has_inject.value><<<grid, threads, 0, stream>>>(
        static_cast<const uint16_t*>(source), static_cast<const float*>(prior), static_cast<const float*>(prior_logits),
        static_cast<const uint16_t*>(block), experts, static_cast<const float*>(logits), static_cast<uint16_t*>(residual),
        static_cast<const float*>(gamma), static_cast<const float*>(inject), static_cast<_Float16*>(norm),
        static_cast<int8_t*>(codes), static_cast<float*>(inject_out), rows, hidden, norm_pad, eps);
  };
  const Flag<true> yes;
  const Flag<false> no;
  if (prior) {
    if (!norm) launch(yes, no, no); else if (inject) launch(yes, yes, yes); else launch(yes, yes, no);
  } else {
    if (!norm) launch(no, no, no); else if (inject) launch(no, yes, yes); else launch(no, yes, no);
  }
  return hipGetLastError();
}

bool aligned(const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

}  // namespace

// `block_kind`: 0 for none, then `source` is only read, 1 for FP32 and 2 for BF16.
extern "C" int hipengine_qwen4_exp_prompt_combine(
    const void* source, const void* block, const void* logits, void* residual, const void* gamma, const void* inject,
    void* norm, void* codes, void* inject_out, int rows, int hidden, int norm_pad, int block_kind, float eps,
    hipStream_t stream) {
  if (!aligned(source) || !aligned(gamma) || !aligned(norm) || !aligned(codes) || rows <= 0 || hidden < 512 ||
      hidden > 2560 || hidden % 256 != 0 || norm_pad < 0 || norm_pad % 8 != 0 || (inject && !inject_out) ||
      (block_kind != 0 && (!aligned(block) || !logits || (residual && !aligned(residual)))) || block_kind < 0 ||
      block_kind > 2)
    return hipErrorInvalidValue;
  const auto launch = block_kind == 0 ? launch_combine<None> : block_kind == 1 ? launch_combine<float>
                                                                               : launch_combine<uint16_t>;
  return launch(source, block, logits, residual, gamma, inject, norm, codes, inject_out, rows, hidden, norm_pad, eps,
                stream);
}

// The block is `block` in BF16, or the experts' sum if that is null. `prior`, `norm` and `inject` may be null.
extern "C" int hipengine_qwen4_exp_prompt_settle(
    const void* source, const void* prior, const void* prior_logits, const void* block, const void* expert_rows,
    const void* expert_weights, const void* shared, const void* gate, const void* logits, void* residual,
    const void* gamma, const void* inject, void* norm, void* codes, void* inject_out, int rows, int hidden, int used,
    int expert_stride, int norm_pad, float eps, hipStream_t stream) {
  if (!aligned(source) || !aligned(residual) || !logits || rows <= 0 || hidden < 512 || hidden > 2560 ||
      hidden % 256 != 0 || (prior && (!aligned(prior) || !prior_logits)) ||
      (norm && (!aligned(norm) || !aligned(codes) || !aligned(gamma) || norm_pad < 0 || norm_pad % 8 != 0 ||
                (inject && !inject_out))) ||
      (block ? !aligned(block)
             : !aligned(expert_rows) || !expert_weights || !aligned(shared) || !gate || used != kUsed ||
                   expert_stride < hidden || expert_stride % 8 != 0))
    return hipErrorInvalidValue;
  const Experts experts{static_cast<const uint16_t*>(expert_rows), static_cast<const float*>(expert_weights),
                        static_cast<const float*>(shared), static_cast<const float*>(gate), used, expert_stride};
  const auto launch = block ? (hidden <= 2048 ? launch_settle<false, 2> : launch_settle<false, 3>)
                            : (hidden <= 2048 ? launch_settle<true, 2> : launch_settle<true, 3>);
  return launch(source, prior, prior_logits, block, experts, logits, residual, gamma, inject, norm, codes, inject_out,
                rows, hidden, norm_pad, eps, stream);
}

extern "C" int hipengine_qwen4_exp_prompt_mixer_down(const void* codes, const void* w, void* low, int rows, int width,
                                                     int rank, hipStream_t stream) {
  constexpr int kLongestTail = 16, kShortPiece = 1024;
  if (!aligned(codes) || !w || !aligned(low) || rows <= 0 || rank <= 0 || rank % 64 != 0 || width <= 0 ||
      width % 128 != 0 || width > 10240)
    return hipErrorInvalidValue;
  const int tail = rows % kTileTokens, whole = rows > kTileTokens && tail && tail <= kLongestTail ? rows - tail : rows;
  const unsigned tokens = (whole + kTileTokens - 1) / kTileTokens;
  const auto* weight = static_cast<const uint8_t*>(w);
  const auto* from = static_cast<const int8_t*>(codes);
  auto* to = static_cast<_Float16*>(low);
  if (rows <= kShortPiece)
    down_kernel<32, 8><<<dim3(rank / 32, tokens), kThreads, 0, stream>>>(weight, from, to, whole, rank, width);
  else
    down_kernel<64, 4><<<dim3(tokens, rank / 64), kThreads, 0, stream>>>(weight, from, to, whole, rank, width);
  const int status = hipGetLastError();
  if (status != hipSuccess || whole == rows) return status;
  const dim3 grid(rank / 8, rows - whole);
  if (width <= 8192)
    down_tail_kernel<8><<<grid, kThreads, 0, stream>>>(weight, from, to, whole, rank, width);
  else
    down_tail_kernel<10><<<grid, kThreads, 0, stream>>>(weight, from, to, whole, rank, width);
  return hipGetLastError();
}

extern "C" int hipengine_qwen4_exp_prompt_mixer_up_mean(
    const void* low, const void* w, const void* norm, void* mixed, void* mixed_half, int rows, int rank, int hidden,
    int norm_pad, int half_stride, hipStream_t stream) {
  if (!aligned(low) || !w || !aligned(norm) || (!mixed && !mixed_half) || rows <= 0 || rank <= 0 || rank % 32 != 0 ||
      hidden <= 0 || hidden % 64 != 0 || norm_pad < 0 || (mixed_half && half_stride < hidden))
    return hipErrorInvalidValue;
  up_mean_kernel<<<dim3((rows + kTileTokens - 1) / kTileTokens, hidden / 64), kThreads, 0, stream>>>(
      static_cast<const uint8_t*>(w), static_cast<const _Float16*>(low), static_cast<const _Float16*>(norm),
      static_cast<float*>(mixed), static_cast<_Float16*>(mixed_half), rows, rank, hidden, norm_pad, half_stride);
  return hipGetLastError();
}
