// The likeliest token of up to 16 rows without reading the whole output head.
//
// A head row w is split into its part along a direction m that many rows share, and the rest r.
// The rest is turned by a fixed random rotation, and one sign per value is kept: 256 bytes for
// 2048 weights, 320 for 2560. With b the signs, |b| = sqrt(K), rho = <b, r'> / (|b| |r'|), and an input x turned
// the same way,
//
//   <w, x> = <w, m> <m, x> + |r| / (rho sqrt(K)) <b, x'> + error,
//
// and because of the rotation the error is a normal variable with the deviation
// |r| |x'| sqrt((1 - rho^2) / rho^2 / (K - 1)) (RaBitQ, https://arxiv.org/abs/2405.12497). So every
// row gets an upper bound, some multiple of the deviation above its estimate. The rows with the
// best estimates are computed exactly. The rows whose bounds reach the best of those are looked at
// again with a second sign per value, that of what the first one leaves over, which halves the
// deviation. Those that are still left are computed exactly. The result is the full head's unless
// the best row lies above one of its own bounds, about once in 1e10 inputs at 6.5 deviations. The
// exact products have the bits of the one-row head.
//
// The same bounds give the 16 likeliest tokens. The limit is then the 16th best of the nominees'
// exact products, which the 16th best of all tokens cannot be below.
//
// To draw a token, the limit lies some distance below the best nominee. Every token above it is listed with
// its exact logit, and the tokens below only count by the sum of their weights exp((logit - best) / T). The sketch
// tells how large that sum can be: a token with the estimate e and the deviation d weighs about exp(e / T + d^2 / 2T^2)
// if lower logits are at least as frequent as higher ones, and surely no more than its bound.
//
// The build chooses the head: Q6_K or Q8_0 rows in blocks of 256 weights, with FP32 or BF16 inputs, or BF16 rows of up
// to 4096 with either. Shorter rows than K are turned with zeros after them. Q6_K rows may also lie in tiles of 16.
//
// A screen of the head by bounds, then one of sign bits, is an idea of gufo (MIT License,
// Copyright (c) 2026 gufo contributors, qwen4exp_mmq/head_sketch.hpp at 7906f0e).

#include <hip/hip_runtime.h>

#include <stdint.h>

#include <type_traits>

#include "gguf_k_wave.h"

namespace {

using namespace gguf_wave;
#ifndef HEAD_BITS
#define HEAD_BITS 6
#define HEAD_FEATURES 2048
#define HEAD_SIGNS 2048
#define HEAD_INPUT 32
#endif
#ifndef HEAD_TILES
#define HEAD_TILES 0  // 1 for tiles of 16 rows, 2 for those with planar codes.
#endif
constexpr int kTiles = HEAD_TILES;
constexpr int kBits = HEAD_BITS, kFeatures = HEAD_FEATURES;
constexpr int K = HEAD_SIGNS;  // Signs per row.
constexpr bool kParts = K != 2048 && K != 4096;  // No Hadamard matrix is that large, but K / 512 smaller ones are.
constexpr int kWords = K / 32;
constexpr int kTurn = kParts ? K / 8 : 256;  // Threads of a group that turns a row. Each wave has whole blocks of it.
constexpr int kTurnWaves = kTurn / 32;
constexpr int kEach = K / kTurn;  // Values per thread of such a group.
static_assert(K % 512 == 0 && K >= 2048 && K <= 5120 && kFeatures > 0 && kFeatures <= K);
static_assert(kBits == 16 ? kFeatures <= 4096
                          : (kBits == 6 || kBits == 8) && kEach == 8 && kFeatures % kBlock == 0);
static_assert(kTiles == 0 || kBits == 6);
using Input = std::conditional_t<HEAD_INPUT == 16, uint16_t, float>;
constexpr int kBlocks = kFeatures / kBlock;  // Of a row in blocks.
constexpr int kPlanes = 6;       // Bits per value of the turned input.
constexpr int kMostRows = 16;
constexpr int kNominees = 64;    // Per input row.
constexpr int kExactWaves = 2560;
constexpr int kKept = 1 << 14;   // Tokens per input row that may be left after the second sign.
constexpr int kShortlist = 16;
constexpr int kNear = 2048;      // Listed tokens per input row that lie beside the results.

// What the scan needs of one input row.
struct Query {
  float common;    // <m, x>
  float scale;     // <b, x'> = scale * (2 sum of its levels where b is 1) + offset * (2 ones - K) + shift
  float offset;
  float shift;
  float reach;     // Deviations times |x'|, and what the levels round away.
  // For a draw: one over the temperature, how far below the best nominee the limit lies, and |x'|. Otherwise 0.
  float inverse;
  float margin;
  float length;
  uint32_t plane[kWords][kPlanes];
};

// What is known of one head row: <w, m>, the factor of <b, x'>, the deviation for |x'| = 1, the ones in b.
using Row = float4;
// The same with both signs, b + second * c: the factor, the second, the deviation, the ones in c.
using Closer = float4;

struct Results {
  unsigned long long best[kMostRows];  // The logit in an order of unsigned numbers, then the inverted token.
  uint32_t candidates;                 // How many were found. More than there is room for: use the full head.
  uint32_t room;
  uint32_t left[kMostRows];            // Of these, after the second sign. More than kKept: use the full head.
  float floor[kMostRows];              // The limit: the best or the 16th best exact logit among the nominees.
  // For a draw: the best of the nominees, and what the tokens below the limit weigh beside it, times 2^40: the
  // sum of the likely weights, of their squares, and of the weights at the bounds.
  float base[kMostRows];
  unsigned long long rest[kMostRows][3];
};

// A listed token and its exact logit.
struct Near {
  int32_t token;
  float logit;
};

// Weights of tokens below the limit, in steps of 2^-40 and as whole numbers, so that their order does not matter.
struct Rest {
  unsigned long long likely = 0, squares = 0, most = 0;
  __device__ __forceinline__ void Add(float estimate, float deviation, float bound, float base, float inverse) {
    constexpr float kOne = 1099511627776.0f;
    const float spread = deviation * inverse;
    const float weight = __expf(fminf((estimate - base) * inverse + 0.5f * spread * spread, 0.0f));
    likely += static_cast<unsigned long long>(weight * kOne);
    squares += static_cast<unsigned long long>(weight * weight * kOne);
    most += static_cast<unsigned long long>(__expf(fminf((bound - base) * inverse, 0.0f)) * kOne);
  }
  // Leaves nothing behind for the next row.
  __device__ __forceinline__ void Store(unsigned long long* rest) {
    if (likely) atomicAdd(rest, likely);
    if (squares) atomicAdd(rest + 1, squares);
    if (most) atomicAdd(rest + 2, most);
    likely = squares = most = 0;
  }
};

__device__ __forceinline__ uint32_t Flip(uint32_t round, uint32_t word) {
  uint32_t v = (round * static_cast<uint32_t>(kWords) + word + 1u) * 0x9E3779B9u;
  v = (v ^ (v >> 16)) * 0x85EBCA6Bu;
  v = (v ^ (v >> 13)) * 0xC2B2AE35u;
  return v ^ (v >> 16);
}

__device__ __forceinline__ float Value(float x) { return x; }
__device__ __forceinline__ float Value(uint16_t x) { return FromBf16(x); }

// The butterflies of one stride, numbers ``first``, ``first`` + 256 and so on for each thread, over the values at
// ``place``. The radix is a constant because a radix known only at run time makes the compiler index registers, past
// the end of v for the pairs it skips.
template <int Radix, typename Place>
__device__ __forceinline__ void Butterflies(float* y, int first, int stride, Place place) {
#pragma unroll 1
  for (int part = 0; part < kEach / Radix; ++part) {
    const int n = first + part * 256;
    const int from = n / stride * stride * Radix + n % stride;
    float v[Radix];
#pragma unroll
    for (int i = 0; i < Radix; ++i) v[i] = y[place(from + i * stride)];
#pragma unroll
    for (int half = 1; half < Radix; half *= 2) {
#pragma unroll
      for (int i = 0; i < Radix; ++i) {
        if (i & half) continue;
        const float a = v[i], b = v[i | half];
        v[i] = a + b;
        v[i | half] = a - b;
      }
    }
#pragma unroll
    for (int i = 0; i < Radix; ++i) y[place(from + i * stride)] = v[i];
  }
  __syncthreads();
}

// y <- H D1 H D0 y / K for K values in LDS. H is the Hadamard matrix.
//
// There is none for 2560, say. Those turn as five times 512 values, three rounds with new signs: first 512 that follow
// each other, then every fifth, then the first ones again. Each round keeps all lengths, and after two of them every
// value depends on every other. Other multiples of 512 do the same.
__device__ __forceinline__ void Rotate(float* y) {
  const int t = threadIdx.x;
#pragma unroll 1
  for (int round = 0; round < (kParts ? 3 : 2); ++round) {
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const int at = t + i * kTurn;
      if (Flip(round, at / 32) >> (at % 32) & 1u) y[at] = -y[at];
    }
    __syncthreads();
    const auto turn = [&](int first, auto place) {
      Butterflies<8>(y, first, 1, place);
      Butterflies<8>(y, first, 8, place);
      Butterflies<8>(y, first, 64, place);
      if constexpr (!kParts) Butterflies<K / 512>(y, first, 512, place);
    };
    if constexpr (kParts) {
      const int part = t / 64;
      turn(t % 64, [=](int at) { return round == 1 ? at * (K / 512) + part : part * 512 + at; });
    } else {
      turn(t, [](int at) { return at; });
    }
  }
#pragma unroll
  for (int i = 0; i < kEach; ++i) y[t + i * kTurn] *= kParts ? 8.6316745750310946e-5f : 1.0f / K;  // 512 ** -1.5
  __syncthreads();
}

template <typename T>
__device__ __forceinline__ T BlockSum(T value, T* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor(value, offset);
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
  __syncthreads();
  T sum = 0;
#pragma unroll
  for (int w = 0; w < kTurnWaves; ++w) sum += shared[w];
  __syncthreads();
  return sum;
}

// A lane's weights of a block of a row.
template <int Q>
__device__ __forceinline__ void RowBlock(const uint8_t* weights, int64_t row, int block, int lane, float (&w)[8]) {
  if constexpr (kTiles != 0) {
    DecodeTileRow<kTiles == 2>(weights + (row / kTile * kBlocks + block) * (kTile * kBlockBytes<6>), row % kTile, lane, w);
  } else {
    Decode<Q>(weights + (row * kBlocks + block) * kBlockBytes<Q>, lane, w);
  }
}

// One thread's weights of a row: number s belongs to position 32 (block kEach + s) + lane.
template <int Q>
__device__ __forceinline__ void OneRow(const uint8_t* weights, int row, int block, int lane, float (&w)[kEach]) {
  if constexpr (Q != 16) {
    if (block < kBlocks) {
      RowBlock<Q>(weights, row, block, lane, w);
    } else {
      for (float& value : w) value = 0.0f;
    }
  } else {
    const uint16_t* from = reinterpret_cast<const uint16_t*>(weights) + static_cast<int64_t>(row) * kFeatures;
#pragma unroll
    for (int s = 0; s < kEach; ++s) {
      const int at = (block * kEach + s) * 32 + lane;
      w[s] = at < kFeatures ? FromBf16(from[at]) : 0.0f;
    }
  }
}

__global__ __launch_bounds__(kTurn) void sketch_kernel(
    const uint8_t* __restrict__ weights, const float* __restrict__ mean, uint32_t* __restrict__ signs,
    Row* __restrict__ about, uint32_t* __restrict__ seconds, Closer* __restrict__ closer, int vocabulary) {
  __shared__ float y[K];
  __shared__ float sums[kTurnWaves];
  const int t = threadIdx.x, lane = t % 32, block = t / 32, row = blockIdx.x;
  if (row >= vocabulary) return;
  float w[kEach], along = 0.0f;
  OneRow<kBits>(weights, row, block, lane, w);
#pragma unroll
  for (int s = 0; s < kEach; ++s) along += w[s] * mean[(block * kEach + s) * 32 + lane];
  along = BlockSum(along, sums);
  float square = 0.0f;
#pragma unroll
  for (int s = 0; s < kEach; ++s) {
    const int at = (block * kEach + s) * 32 + lane;
    const float rest = w[s] - along * mean[at];
    y[at] = rest;
    square += rest * rest;
  }
  square = BlockSum(square, sums);
  Rotate(y);
  float absolute = 0.0f, ones = 0.0f;
#pragma unroll
  for (int s = 0; s < kEach; ++s) {
    const int word = block * kEach + s;
    const float v = y[word * 32 + lane];
    absolute += fabsf(v);
    ones += v > 0.0f ? 1.0f : 0.0f;
    const uint32_t bits = __ballot(v > 0.0f);
    if (lane == 0) signs[(static_cast<size_t>(row / 32) * kWords + word) * 32 + row % 32] = bits;
  }
  absolute = BlockSum(absolute, sums);
  ones = BlockSum(ones, sums);
  // What the first sign leaves over, |v| - mean |v|, has a sign of its own.
  const float level = absolute / K;
  float spread = 0.0f, second_ones = 0.0f;
#pragma unroll
  for (int s = 0; s < kEach; ++s) {
    const int word = block * kEach + s;
    const float v = y[word * 32 + lane];
    const float rest = v > 0.0f ? v - level : v + level;
    spread += fabsf(rest);
    second_ones += rest > 0.0f ? 1.0f : 0.0f;
    const uint32_t bits = __ballot(rest > 0.0f);
    if (lane == 0) seconds[static_cast<size_t>(row) * kWords + word] = bits;
  }
  spread = BlockSum(spread, sums);
  second_ones = BlockSum(second_ones, sums);
  const float second = absolute > 0.0f ? spread / absolute : 0.0f;
  // <q, r'> and |q|^2 of the code q = b + second * c.
  float along_code = 0.0f, code_square = 0.0f;
#pragma unroll
  for (int s = 0; s < kEach; ++s) {
    const float v = y[(block * kEach + s) * 32 + lane];
    const float b = v > 0.0f ? 1.0f : -1.0f;
    const float q = b + (v - b * level > 0.0f ? second : -second);
    along_code += q * v;
    code_square += q * q;
  }
  along_code = BlockSum(along_code, sums);
  code_square = BlockSum(code_square, sums);
  if (t != 0) return;
  // |r| / (rho sqrt(K)) = |r|^2 / sum |r'|, and rho = sum |r'| / (sqrt(K) |r|).
  const float share = absolute * absolute / (K * square);
  about[row] = square > 0.0f
      ? make_float4(along, square / absolute, sqrtf(square * (1.0f - share) / share / (K - 1)), ones)
      : make_float4(along, 0.0f, 0.0f, ones);
  const float closer_share = along_code * along_code / (code_square * square);
  closer[row] = square > 0.0f
      ? make_float4(square / along_code, second,
                    sqrtf(square * fmaxf(1.0f - closer_share, 0.0f) / closer_share / (K - 1)), second_ones)
      : make_float4(0.0f, 0.0f, 0.0f, second_ones);
}

__global__ __launch_bounds__(kTurn) void query_kernel(
    const Input* __restrict__ x, const float* __restrict__ mean, Query* __restrict__ queries,
    Results* __restrict__ results, const float2* __restrict__ draws, uint32_t room, float deviations) {
  __shared__ float y[K];
  __shared__ float sums[kTurnWaves];
  __shared__ int totals[kTurnWaves];
  const int t = threadIdx.x, lane = t % 32, row = blockIdx.x;
  if (t == 0) {
    results->best[row] = 0;
    results->left[row] = 0;
    for (int i = 0; i < 3; ++i) results->rest[row][i] = 0;
    if (row == 0) {
      results->candidates = 0;
      results->room = room;
    }
  }
  x += row * kFeatures;
  const auto input = [&](int at) { return at < kFeatures ? Value(x[at]) : 0.0f; };
  float along = 0.0f;
#pragma unroll
  for (int i = 0; i < kEach; ++i) along += input(t + i * kTurn) * mean[t + i * kTurn];
  along = BlockSum(along, sums);
#pragma unroll
  for (int i = 0; i < kEach; ++i) y[t + i * kTurn] = input(t + i * kTurn) - along * mean[t + i * kTurn];
  __syncthreads();
  Rotate(y);
  float square = 0.0f, most = 0.0f;
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const float v = y[t + i * kTurn];
    square += v * v;
    most = fmaxf(most, fabsf(v));
  }
  square = BlockSum(square, sums);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) most = fmaxf(most, __shfl_xor(most, offset));
  if (lane == 0) sums[t / 32] = most;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kTurnWaves; ++w) most = fmaxf(most, sums[w]);
  constexpr int levels = (1 << kPlanes) - 1;
  const float step = most > 0.0f ? 2.0f * most / levels : 1.0f;
  int total = 0;
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int word = t / 32 + i * kTurnWaves;
    const int level = min(max(static_cast<int>(rintf((y[word * 32 + lane] + most) / step)), 0), levels);
    total += level;
#pragma unroll
    for (int p = 0; p < kPlanes; ++p) {
      const uint32_t bits = __ballot(level >> p & 1);
      if (lane == 0) queries[row].plane[word][p] = bits;
    }
  }
  total = BlockSum(total, totals);
  if (t != 0) return;
  // x' is about step * level - most. The levels round away step^2 / 12 per value, which the signs
  // turn into a second normal error. Its factor |r| / (rho sqrt(K)) is at most 2 / sqrt(1 - rho^2)
  // of the first one's per unit of length, with rho about 0.8.
  const float rounded = step * step / 12.0f * K;
  queries[row].common = along;
  queries[row].scale = step;
  queries[row].offset = -most;
  queries[row].shift = -step * static_cast<float>(total);
  const float length = sqrtf(square + 4.0f * rounded);
  queries[row].reach = deviations * length * 1.0005f + 1.0e-3f;
  const float2 draw = draws ? draws[row] : make_float2(0.0f, 0.0f);
  queries[row].inverse = draw.x;
  queries[row].margin = draw.y;
  queries[row].length = length;
}

template <typename T>
__device__ __forceinline__ const __attribute__((address_space(4))) T* Constant(const T* p) {
  return reinterpret_cast<const __attribute__((address_space(4))) T*>(reinterpret_cast<uint64_t>(p));
}

// Adds up how often 32 values have both a one in b and each bit of their level.
template <typename Q>
__device__ __forceinline__ void CountWord(uint32_t b, const Q& query, int word, uint32_t (&count)[kPlanes]) {
#pragma unroll
  for (int p = 0; p < kPlanes; ++p) count[p] += __popc(b & query.plane[word][p]);
}

__device__ __forceinline__ uint32_t LevelSum(const uint32_t (&count)[kPlanes]) {
  uint32_t sum = 0;
#pragma unroll
  for (int p = 0; p < kPlanes; ++p) sum += count[p] << p;
  return sum;
}

// Upper bounds of 32 head rows for N input rows, and the best estimate among the 32.
template <int N>
__global__ __launch_bounds__(32) void scan_kernel(
    const uint32_t* __restrict__ signs, const Row* __restrict__ about, const Query* __restrict__ queries,
    float* __restrict__ upper, float2* __restrict__ nominees, int vocabulary, int groups) {
  constexpr int kAhead = 8;
  const int lane = threadIdx.x, group = blockIdx.x;
  const auto* query = Constant(queries);
  const uint32_t* words = signs + static_cast<size_t>(group) * K + lane;
  uint32_t count[N][kPlanes] = {};
  uint32_t now[kAhead], next[kAhead];
  // Waves that start together would ask for the same place of their 8 KB, which is one memory
  // channel for all of them. So each starts at another place. The order of the words is free.
  const int turn = group * 37;
  const auto place = [&](int j) { return (j + turn) % kWords; };
#pragma unroll
  for (int i = 0; i < kAhead; ++i) now[i] = words[place(i) * 32];
#pragma unroll 1
  for (int j = 0; j < kWords; j += kAhead) {
    if (j + kAhead < kWords) {
#pragma unroll
      for (int i = 0; i < kAhead; ++i) next[i] = words[place(j + kAhead + i) * 32];
    }
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
#pragma unroll
      for (int n = 0; n < N; ++n) CountWord(now[i], query[n], place(j + i), count[n]);
    }
#pragma unroll
    for (int i = 0; i < kAhead; ++i) now[i] = next[i];
  }
  const int row = group * 32 + lane;
  const bool valid = row < vocabulary;
  const Row r = valid ? about[row] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int n = 0; n < N; ++n) {
    const float product = query[n].scale * static_cast<float>(2u * LevelSum(count[n])) +
        query[n].offset * (2.0f * r.w - K) + query[n].shift;
    const float estimate = valid ? r.x * query[n].common + r.y * product : -INFINITY;
    if (valid) upper[static_cast<size_t>(n) * groups * 32 + row] = estimate + r.z * query[n].reach + 1.0e-3f;
    float most = estimate;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) most = fmaxf(most, __shfl_xor(most, offset));
    const uint32_t holders = __ballot(estimate == most);
    if (lane == 0)
      nominees[static_cast<size_t>(n) * groups + group] =
          make_float2(most, __builtin_bit_cast(float, group * 32 + __ffs(holders) - 1));
  }
}

// The product of a head row and an input, in lane 0, with the bits of the one-row full head.
template <int Q>
__device__ __forceinline__ float Exact(const uint8_t* weights, const Input* x, int row, int lane) {
  if constexpr (Q != 16) {
    float acc[1][4] = {}, total[1];
#pragma unroll 2
    for (int b = 0; b < kBlocks; ++b) {
      float weight[8];
      RowBlock<Q>(weights, row, b, lane, weight);
#pragma unroll
      for (int s = 0; s < 8; ++s) acc[0][s & 3] += Value(x[b * kBlock + s * 32 + lane]) * weight[s];
    }
    Reduce<1>(acc, total);
    return total[0];
  } else {
    // dense_gemv_bf16_f32_out has 256 threads, and lane + 32 s is one of them. Each takes 8 values in a
    // row of every whole 2048, then one of every 256. Threads are added in halves.
    const uint16_t* w = reinterpret_cast<const uint16_t*>(weights) + static_cast<int64_t>(row) * kFeatures;
    constexpr int kWhole = kFeatures / 2048 * 2048;
    float acc[8] = {};
#pragma unroll
    for (int from = 0; from < kWhole; from += 2048) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        uint16_t a[8];
        Input b[8];
        __builtin_memcpy(a, w + from + (lane + 32 * s) * 8, sizeof(a));
        __builtin_memcpy(b, x + from + (lane + 32 * s) * 8, sizeof(b));
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[s] = fmaf(Value(b[i]), FromBf16(a[i]), acc[s]);
      }
    }
#pragma unroll 4
    for (int from = kWhole; from < kFeatures; from += 256) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int at = from + 32 * s + lane;
        if (at < kFeatures) acc[s] = fmaf(Value(x[at]), FromBf16(w[at]), acc[s]);
      }
    }
#pragma unroll
    for (int half = 4; half > 0; half >>= 1) {
#pragma unroll
      for (int s = 0; s < half; ++s) acc[s] += acc[s + half];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc[0] += __shfl_xor(acc[0], offset);
    return acc[0];
  }
}

// The largest logit first, then the lowest token, as the argmax of the full head.
__device__ __forceinline__ unsigned long long Rank(float logit, int row) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, logit + 0.0f);
  const uint32_t order = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
  return static_cast<unsigned long long>(order) << 32 | ~static_cast<uint32_t>(row);
}

__global__ __launch_bounds__(32) void nominee_kernel(
    const uint8_t* __restrict__ weights, const Input* __restrict__ x, const float2* __restrict__ nominees,
    float* __restrict__ exact, Results* __restrict__ results, int groups) {
  const int lane = threadIdx.x, part = blockIdx.x, n = blockIdx.y;
  const int begin = static_cast<int64_t>(part) * groups / kNominees;
  const int end = static_cast<int64_t>(part + 1) * groups / kNominees;
  float2 best = make_float2(-INFINITY, 0.0f);
  for (int g = begin + lane; g < end; g += 32) {
    const float2 other = nominees[static_cast<size_t>(n) * groups + g];
    if (other.x > best.x) best = other;
  }
  float most = best.x;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) most = fmaxf(most, __shfl_xor(most, offset));
  const uint32_t holders = __ballot(best.x == most);
  const int row = __shfl(__builtin_bit_cast(int, best.y), __ffs(holders) - 1);
  if (most == -INFINITY) {
    if (lane == 0) exact[n * kNominees + part] = -INFINITY;
    return;
  }
  const float logit = Exact<kBits>(weights, x + n * kFeatures, row, lane);
  if (lane == 0) {
    exact[n * kNominees + part] = logit;
    atomicMax(&results->best[n], Rank(logit, row));
  }
}

// Lists the rows whose bounds reach the limit: the exact logit at place ``rank`` of the nominees, less the margin.
__global__ __launch_bounds__(32) void select_kernel(
    const float* __restrict__ upper, const float* __restrict__ exact, const Query* __restrict__ queries,
    uint32_t* __restrict__ list, Results* __restrict__ results, int rows, int vocabulary, int groups, int rank) {
  const int lane = threadIdx.x;
  const uint32_t room = results->room;
#pragma unroll 1
  for (int n = 0; n < rows; ++n) {
    const float a = exact[n * kNominees + lane], b = exact[n * kNominees + 32 + lane];
    // Lanes hold the largest value that at least ``rank`` of the 64 reach.
    int above_a = 0, above_b = 0;
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const float c = __shfl(a, i), d = __shfl(b, i);
      above_a += (c >= a) + (d >= a);
      above_b += (c >= b) + (d >= b);
    }
    float most = fmaxf(above_a >= rank ? a : -INFINITY, above_b >= rank ? b : -INFINITY);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) most = fmaxf(most, __shfl_xor(most, offset));
    const float floor = most - queries[n].margin;
    if (lane == 0 && blockIdx.x == 0) {
      results->base[n] = most;
      results->floor[n] = floor;
    }
    const float* bounds = upper + static_cast<size_t>(n) * groups * 32;
#pragma unroll 1
    for (int group = blockIdx.x; group < groups; group += gridDim.x) {
      const int row = group * 32 + lane;
      const bool can = row < vocabulary && bounds[row] >= floor;
      const uint32_t mask = __ballot(can);
      if (!mask) continue;
      uint32_t at = 0;
      if (lane == 0) at = atomicAdd(&results->candidates, static_cast<uint32_t>(__popc(mask)));
      at = __shfl(at, 0) + __popc(mask & ((1u << lane) - 1u));
      if (can && at < room) list[at] = static_cast<uint32_t>(n) << 28 | static_cast<uint32_t>(row);
    }
  }
}

// What the tokens weigh whose first bounds lie below the limit.
__global__ __launch_bounds__(32) void weigh_kernel(
    const float* __restrict__ upper, const Row* __restrict__ about, const Query* __restrict__ queries,
    Results* __restrict__ results, int vocabulary, int groups) {
  const int lane = threadIdx.x, n = blockIdx.y;
  const float floor = results->floor[n], base = results->base[n];
  const float reach = queries[n].reach, length = queries[n].length, inverse = queries[n].inverse;
  const float* bounds = upper + static_cast<size_t>(n) * groups * 32;
  Rest rest;
#pragma unroll 1
  for (int row = blockIdx.x * 32 + lane; row < vocabulary; row += gridDim.x * 32) {
    const float bound = bounds[row], deviation = about[row].z;
    if (bound < floor) rest.Add(bound - 1.0e-3f - deviation * reach, deviation * length, bound, base, inverse);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    rest.likely += __shfl_xor(rest.likely, offset);
    rest.squares += __shfl_xor(rest.squares, offset);
    rest.most += __shfl_xor(rest.most, offset);
  }
  if (lane == 0) rest.Store(results->rest[n]);
}

// Keeps the listed rows whose closer bounds still reach the limit, in a list for each input row. For a draw it
// weighs the others.
template <bool Draw>
__global__ __launch_bounds__(32) void refine_kernel(
    const uint32_t* __restrict__ seconds, const Row* __restrict__ about, const Closer* __restrict__ closer,
    const Query* __restrict__ queries, const float* __restrict__ upper, uint32_t* __restrict__ list,
    uint32_t* __restrict__ kept, Results* __restrict__ results, int groups) {
  const int lane = threadIdx.x;
  const uint32_t count = min(results->candidates, results->room);
  Rest rest;
  int weighed = 0;  // The input row that ``rest`` belongs to. The list has one after the other, more or less.
#pragma unroll 1
  for (uint32_t i = blockIdx.x; i < count; i += gridDim.x) {
    const int n = list[i] >> 28, row = list[i] & 0x0FFFFFFFu;
    const Query* query = queries + n;
    const uint32_t* words = seconds + static_cast<size_t>(row) * kWords;
    uint32_t counts[kPlanes] = {};
#pragma unroll
    for (int at = lane; at < kWords; at += 32) CountWord(words[at], *query, at, counts);
    uint32_t sum = LevelSum(counts);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset);
    if (lane != 0) continue;
    const Row r = about[row];
    const Closer c = closer[row];
    const float common = r.x * query->common;
    // The product with the first signs, back from the bound that the scan has left.
    const float first = r.y > 0.0f
        ? (upper[static_cast<size_t>(n) * groups * 32 + row] - 1.0e-3f - r.z * query->reach - common) / r.y : 0.0f;
    const float second = query->scale * static_cast<float>(2u * sum) + query->offset * (2.0f * c.w - K) + query->shift;
    const float estimate = common + c.x * (first + c.y * second);
    const float bound = estimate + c.z * query->reach + 1.0e-3f;
    if (bound >= results->floor[n]) {
      const uint32_t at = atomicAdd(&results->left[n], 1u);
      if (at < kKept) kept[n * kKept + at] = row;
    } else if constexpr (Draw) {
      if (n != weighed) {
        rest.Store(results->rest[weighed]);
        weighed = n;
      }
      rest.Add(estimate, c.z * query->length, bound, results->base[n], query->inverse);
    }
  }
  if (Draw && lane == 0) rest.Store(results->rest[weighed]);
}

// The products of all rows that are left. With ``logits``, they are stored beside the lists, and with ``near`` the
// first of each list lie beside the results as well.
__global__ __launch_bounds__(32) void exact_kernel(
    const uint8_t* __restrict__ weights, const Input* __restrict__ x, const uint32_t* __restrict__ kept,
    float* __restrict__ logits, Near* __restrict__ near, Results* __restrict__ results, int rows) {
  uint32_t i = blockIdx.x;
#pragma unroll 1
  for (int n = 0; n < rows; ++n) {
    const uint32_t count = min(results->left[n], static_cast<uint32_t>(kKept));
#pragma unroll 1
    for (; i < count; i += gridDim.x) {
      const int row = kept[n * kKept + i];
      const float logit = Exact<kBits>(weights, x + n * kFeatures, row, threadIdx.x);
      if (threadIdx.x != 0) continue;
      if (logits != nullptr) logits[n * kKept + i] = logit;
      if (near != nullptr && i < kNear) near[n * kNear + i] = {row, logit};
      if (logits == nullptr || near != nullptr) atomicMax(&results->best[n], Rank(logit, row));
    }
    i -= count;  // The waves go through the lists as if they were one.
  }
}

// Where the lists of a row had no room for all that could win, the products of all rows. What is best already came from
// the same products, so it stays. Otherwise the waves end at once.
__global__ __launch_bounds__(32) void whole_kernel(
    const uint8_t* __restrict__ weights, const Input* __restrict__ x, Results* __restrict__ results, int rows,
    int vocabulary) {
  const int lane = threadIdx.x;
  const bool all = results->candidates > results->room;
#pragma unroll 1
  for (int n = 0; n < rows; ++n) {
    if (!all && results->left[n] <= static_cast<uint32_t>(kKept)) continue;
    const Input* input = x + n * kFeatures;
    if constexpr (kTiles != 0) {
#pragma unroll 1
      for (int tile = blockIdx.x; tile < vocabulary / kTile; tile += gridDim.x) {
        const uint8_t* from = weights + static_cast<int64_t>(tile) * kBlocks * (kTile * kBlockBytes<6>);
        float acc[kTile][4] = {}, total[kTile];
#pragma unroll 1
        for (int b = 0; b < kBlocks; ++b, from += kTile * kBlockBytes<6>) {
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            const int k = s * 32 + lane;
            const float value = Value(input[b * kBlock + k]);
#pragma unroll
            for (int row = 0; row < kTile; ++row) {
              uint16_t bits;
              __builtin_memcpy(&bits, from + row * 2, 2);
              const int scale = static_cast<int8_t>(from[32 + k / 16 * 16 + row]);
              acc[row][s & 3] += value * (FromF16(bits) * static_cast<float>(scale * TileCode<kTiles == 2>(from, k, row)));
            }
          }
        }
        Reduce<kTile>(acc, total);
        if (lane != 0) continue;
        unsigned long long best = 0;
#pragma unroll
        for (int row = 0; row < kTile; ++row) {
          const unsigned long long rank = Rank(total[row], tile * kTile + row);
          best = rank > best && total[row] == total[row] ? rank : best;
        }
        atomicMax(&results->best[n], best);
      }
    } else {
#pragma unroll 1
      for (int row = blockIdx.x; row < vocabulary; row += gridDim.x) {
        const float logit = Exact<kBits>(weights, input, row, lane);
        if (lane == 0 && logit == logit) atomicMax(&results->best[n], Rank(logit, row));
      }
    }
  }
}

// The likeliest token of each row, and its logit. Token 0 for a row without any number.
template <typename Token>
__global__ __launch_bounds__(32) void token_kernel(
    const Results* __restrict__ results, Token* __restrict__ tokens, float* __restrict__ values, int rows) {
  const int n = threadIdx.x;
  if (n >= rows) return;
  const unsigned long long best = results->best[n];
  const uint32_t order = best >> 32;
  tokens[n] = best ? static_cast<Token>(~static_cast<uint32_t>(best)) : 0;
  if (values != nullptr) values[n] = __builtin_bit_cast(float, order & 0x80000000u ? order & 0x7FFFFFFFu : ~order);
}

// The best 16 of each list in order, the lower token first among equals.
__global__ __launch_bounds__(256) void shortlist_kernel(
    const uint32_t* __restrict__ kept, const float* __restrict__ logits, const Results* __restrict__ results,
    int32_t* __restrict__ ids, float* __restrict__ values) {
  __shared__ unsigned long long best[8][kShortlist];
  const int t = threadIdx.x, lane = t % 32, n = blockIdx.x;
  const uint32_t count = min(results->left[n], static_cast<uint32_t>(kKept));
  unsigned long long mine[kShortlist] = {};
  const auto insert = [&](unsigned long long rank) {
#pragma unroll
    for (int j = 0; j < kShortlist; ++j) {
      const unsigned long long held = mine[j];
      const bool larger = rank > held;
      mine[j] = larger ? rank : held;
      rank = larger ? held : rank;
    }
  };
#pragma unroll 1
  for (uint32_t i = t; i < count; i += 256) insert(Rank(logits[n * kKept + i], kept[n * kKept + i]));
  // The largest first element among the lanes is next, and its lane moves on. Then the same among the waves.
  const auto winner = [&](unsigned long long rank) {
    unsigned long long most = rank;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const unsigned long long other = __shfl_xor(most, offset);
      most = other > most ? other : most;
    }
    return most;
  };
#pragma unroll 1
  for (int j = 0; j < kShortlist; ++j) {
    const unsigned long long most = winner(mine[0]);
    if (lane == 0) best[t / 32][j] = most;
    if (mine[0] == most) {
#pragma unroll
      for (int k = 0; k + 1 < kShortlist; ++k) mine[k] = mine[k + 1];
      mine[kShortlist - 1] = 0;
    }
  }
  __syncthreads();
  if (t >= 32) return;
  int at = 0;
#pragma unroll 1
  for (int j = 0; j < kShortlist; ++j) {
    const unsigned long long head = lane < 8 && at < kShortlist ? best[lane][at] : 0;
    const unsigned long long most = winner(head);
    if (lane == 0) {
      const uint32_t order = most >> 32;
      ids[n * kShortlist + j] = most ? static_cast<int32_t>(~static_cast<uint32_t>(most)) : 0;
      values[n * kShortlist + j] =
          most ? __builtin_bit_cast(float, order & 0x80000000u ? order & 0x7FFFFFFFu : ~order) : -3.4028235e38f;
    }
    if (most && head == most) ++at;
  }
}

template <int First = 1>
bool Scan(int rows, const uint32_t* signs, const Row* about, const Query* queries, float* upper,
          float2* nominees, int vocabulary, int groups, hipStream_t stream) {
  if (rows == First) {
    hipLaunchKernelGGL(scan_kernel<First>, dim3(groups), dim3(32), 0, stream, signs, about, queries,
                       upper, nominees, vocabulary, groups);
    return true;
  }
  if constexpr (First < kMostRows)
    return Scan<First + 1>(rows, signs, about, queries, upper, nominees, vocabulary, groups, stream);
  return false;
}

}  // namespace

// The sketch: signs, about, second signs, closer. Then the scratch of a user with so many rows: queries,
// upper bounds, nominees, their exact logits, results, kept rows, as many logits, and the results of a draw.
extern "C" int hipengine_gguf_screened_head_bytes(int64_t vocabulary, int64_t rows, int64_t* bytes) {
  const int64_t groups = (vocabulary + 31) / 32;
  bytes[0] = groups * K * 4;
  bytes[1] = vocabulary * static_cast<int64_t>(sizeof(Row));
  bytes[2] = vocabulary * kWords * 4;
  bytes[3] = vocabulary * static_cast<int64_t>(sizeof(Closer));
  bytes[4] = rows * static_cast<int64_t>(sizeof(Query));
  bytes[5] = rows * groups * 32 * 4;
  bytes[6] = rows * groups * 8;
  bytes[7] = rows * kNominees * 4;
  bytes[8] = sizeof(Results);
  bytes[9] = bytes[10] = rows * static_cast<int64_t>(kKept) * 4;
  bytes[11] = sizeof(Results) + rows * kNear * static_cast<int64_t>(sizeof(Near));
  return kKept;
}

extern "C" int hipengine_gguf_screened_head_sketch(
    const void* weights, const float* mean, uint32_t* signs, void* about, uint32_t* seconds, void* closer,
    int64_t bits, int64_t vocabulary, hipStream_t stream) {
  if (bits != kBits || vocabulary <= 0 || vocabulary >= 1 << 28) return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(sketch_kernel, dim3(static_cast<unsigned>(vocabulary)), dim3(kTurn), 0, stream,
                     static_cast<const uint8_t*>(weights), mean, signs, static_cast<Row*>(about), seconds,
                     static_cast<Closer*>(closer), static_cast<int>(vocabulary));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_screened_head(
    const void* input, const void* weights, const float* mean, const uint32_t* signs, const void* about,
    const uint32_t* seconds, const void* closer, void* queries, float* upper, void* nominees, float* exact,
    uint32_t* list, uint32_t* kept, void* results, float* logits, int32_t* ids, float* values, const void* draws,
    int64_t bits, int64_t vocabulary, int64_t rows, int64_t room, int64_t hundredths, hipStream_t stream) {
  if (bits != kBits || vocabulary <= 0 || vocabulary >= 1 << 28 || rows < 1 || rows > kMostRows || room < 1 ||
      room > 0x7FFFFFFF || hundredths < 100 || !ids != !values || (ids && draws) || !(ids || draws) != !logits)
    return static_cast<int>(hipErrorInvalidValue);
  const int rank = ids ? min(static_cast<int>(vocabulary), kShortlist) : 1;
  const auto* x = static_cast<const Input*>(input);
  const auto* w = static_cast<const uint8_t*>(weights);
  auto* q = static_cast<Query*>(queries);
  auto* out = static_cast<Results*>(results);
  auto* named = static_cast<float2*>(nominees);
  // The results of a draw have room for the lists behind them.
  auto* near = draws ? reinterpret_cast<Near*>(out + 1) : nullptr;
  const int v = static_cast<int>(vocabulary), groups = (v + 31) / 32, n = static_cast<int>(rows);
  hipLaunchKernelGGL(query_kernel, dim3(n), dim3(kTurn), 0, stream, x, mean, q, out,
                     static_cast<const float2*>(draws), static_cast<uint32_t>(room), static_cast<float>(hundredths) * 0.01f);
  if (!Scan(n, signs, static_cast<const Row*>(about), q, upper, named, v, groups, stream))
    return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(nominee_kernel, dim3(kNominees, n), dim3(32), 0, stream, w, x, named, exact, out, groups);
  hipLaunchKernelGGL(select_kernel, dim3(groups < 1280 ? groups : 1280), dim3(32), 0, stream, upper, exact, q,
                     list, out, n, v, groups, rank);
  if (draws)
    hipLaunchKernelGGL(weigh_kernel, dim3(groups < 1280 ? groups : 1280, n), dim3(32), 0, stream, upper,
                       static_cast<const Row*>(about), q, out, v, groups);
  hipLaunchKernelGGL((draws ? refine_kernel<true> : refine_kernel<false>), dim3(kExactWaves), dim3(32), 0, stream, seconds,
                     static_cast<const Row*>(about), static_cast<const Closer*>(closer), q, upper, list, kept, out,
                     groups);
  hipLaunchKernelGGL(exact_kernel, dim3(kExactWaves), dim3(32), 0, stream, w, x, kept, logits, near, out,
                     n);
  if (ids)
    hipLaunchKernelGGL(shortlist_kernel, dim3(n), dim3(256), 0, stream, kept, logits, out, ids, values);
  return static_cast<int>(hipGetLastError());
}

// What the last pass has found, for the device: a token of 4 or 8 bytes for each row, and its logit if wanted.
extern "C" int hipengine_gguf_screened_head_tokens(
    const void* input, const void* weights, void* results, void* tokens, float* values, int64_t bits, int64_t vocabulary,
    int64_t rows, int64_t token_bytes, hipStream_t stream) {
  if (bits != kBits || vocabulary <= 0 || vocabulary >= 1 << 28 || rows < 1 || rows > kMostRows || !tokens ||
      (token_bytes != 4 && token_bytes != 8))
    return static_cast<int>(hipErrorInvalidValue);
  auto* out = static_cast<Results*>(results);
  const int n = static_cast<int>(rows);
  hipLaunchKernelGGL(whole_kernel, dim3(kExactWaves), dim3(32), 0, stream, static_cast<const uint8_t*>(weights),
                     static_cast<const Input*>(input), out, n, static_cast<int>(vocabulary));
  if (token_bytes == 4) {
    hipLaunchKernelGGL(token_kernel<int32_t>, dim3(1), dim3(32), 0, stream, out, static_cast<int32_t*>(tokens), values, n);
  } else {
    hipLaunchKernelGGL(token_kernel<int64_t>, dim3(1), dim3(32), 0, stream, out, static_cast<int64_t*>(tokens), values, n);
  }
  return static_cast<int>(hipGetLastError());
}
