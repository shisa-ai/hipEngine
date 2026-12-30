// The likeliest token of up to 16 rows without reading the whole output head.
//
// A head row w is split into its part along a direction m that many rows share, and the rest r.
// The rest is turned by a fixed random rotation, and one sign per value is kept: 256 bytes for
// 2048 weights. With b the signs, |b| = sqrt(K), rho = <b, r'> / (|b| |r'|), and an input x turned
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
// A screen of the head by bounds, then one of sign bits, is an idea of gufo (MIT License,
// Copyright (c) 2026 gufo contributors, qwen4exp_mmq/head_sketch.hpp at 7906f0e).

#include <hip/hip_runtime.h>

#include <stdint.h>

#include "gguf_k_wave.h"

namespace {

using namespace gguf_wave;
constexpr int K = 2048;
constexpr int kWords = K / 32;
constexpr int kPlanes = 6;       // Bits per value of the turned input.
constexpr int kMostRows = 16;
constexpr int kNominees = 64;    // Per input row.
constexpr int kExactWaves = 2560;
constexpr float kDeviations = 6.5f;

// What the scan needs of one input row.
struct Query {
  float common;    // <m, x>
  float scale;     // <b, x'> = scale * (2 sum of its levels where b is 1) + offset * (2 ones - K) + shift
  float offset;
  float shift;
  float reach;     // Deviations times |x'|, and what the levels round away.
  float unused[3];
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
  uint32_t left;                       // Of these, after the second sign.
  uint32_t unused;
  float floor[kMostRows];              // The best exact logit among the nominees.
};

__device__ __forceinline__ uint32_t Flip(uint32_t round, uint32_t word) {
  uint32_t v = (round * 64u + word + 1u) * 0x9E3779B9u;
  v = (v ^ (v >> 16)) * 0x85EBCA6Bu;
  v = (v ^ (v >> 13)) * 0xC2B2AE35u;
  return v ^ (v >> 16);
}

// y <- H D1 H D0 y / K for 2048 values in LDS, by 256 threads. H is the Hadamard matrix.
__device__ __forceinline__ void Rotate(float* y) {
  const int t = threadIdx.x;
  for (int round = 0; round < 2; ++round) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int at = t + i * 256;
      if (Flip(round, at / 32) >> (at % 32) & 1u) y[at] = -y[at];
    }
    __syncthreads();
    for (int stride = 1, radix = 8; stride < K; stride *= 8) {
      if (stride == 512) radix = 4;
      const int each = 8 / radix;
#pragma unroll 1
      for (int part = 0; part < each; ++part) {
        const int n = t + part * 256;
        const int from = n / stride * stride * radix + n % stride;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (i < radix) v[i] = y[from + i * stride];
#pragma unroll
        for (int half = 1; half < 8; half *= 2) {
          if (half >= radix) break;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i >= radix || (i & half)) continue;
            const float a = v[i], b = v[i | half];
            v[i] = a + b;
            v[i | half] = a - b;
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (i < radix) y[from + i * stride] = v[i];
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) y[t + i * 256] *= 1.0f / K;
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
  for (int w = 0; w < 8; ++w) sum += shared[w];
  __syncthreads();
  return sum;
}

template <int Q>
__global__ __launch_bounds__(256) void sketch_kernel(
    const uint8_t* __restrict__ weights, const float* __restrict__ mean, uint32_t* __restrict__ signs,
    Row* __restrict__ about, uint32_t* __restrict__ seconds, Closer* __restrict__ closer, int vocabulary) {
  __shared__ float y[K];
  __shared__ float sums[8];
  const int t = threadIdx.x, lane = t % 32, block = t / 32, row = blockIdx.x;
  if (row >= vocabulary) return;
  float w[8], along = 0.0f;
  Decode<Q>(weights + (static_cast<int64_t>(row) * (K / kBlock) + block) * kBlockBytes<Q>, lane, w);
#pragma unroll
  for (int s = 0; s < 8; ++s) along += w[s] * mean[block * kBlock + s * 32 + lane];
  along = BlockSum(along, sums);
  float square = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int at = block * kBlock + s * 32 + lane;
    const float rest = w[s] - along * mean[at];
    y[at] = rest;
    square += rest * rest;
  }
  square = BlockSum(square, sums);
  Rotate(y);
  float absolute = 0.0f, ones = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int word = block * 8 + s;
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
  for (int s = 0; s < 8; ++s) {
    const int word = block * 8 + s;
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
  for (int s = 0; s < 8; ++s) {
    const float v = y[(block * 8 + s) * 32 + lane];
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

__global__ __launch_bounds__(256) void query_kernel(
    const float* __restrict__ x, const float* __restrict__ mean, Query* __restrict__ queries,
    Results* __restrict__ results, uint32_t room) {
  __shared__ float y[K];
  __shared__ float sums[8];
  __shared__ int totals[8];
  const int t = threadIdx.x, lane = t % 32, row = blockIdx.x;
  if (t == 0) {
    results->best[row] = 0;
    if (row == 0) {
      results->candidates = results->left = 0;
      results->room = room;
    }
  }
  x += row * K;
  float along = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) along += x[t + i * 256] * mean[t + i * 256];
  along = BlockSum(along, sums);
#pragma unroll
  for (int i = 0; i < 8; ++i) y[t + i * 256] = x[t + i * 256] - along * mean[t + i * 256];
  __syncthreads();
  Rotate(y);
  float square = 0.0f, most = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = y[t + i * 256];
    square += v * v;
    most = fmaxf(most, fabsf(v));
  }
  square = BlockSum(square, sums);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) most = fmaxf(most, __shfl_xor(most, offset));
  if (lane == 0) sums[t / 32] = most;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 8; ++w) most = fmaxf(most, sums[w]);
  constexpr int levels = (1 << kPlanes) - 1;
  const float step = most > 0.0f ? 2.0f * most / levels : 1.0f;
  int total = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int word = t / 32 + i * 8;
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
  queries[row].reach = kDeviations * sqrtf(square + 4.0f * rounded) * 1.0005f + 1.0e-3f;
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
    float* __restrict__ upper, float2* __restrict__ nominees, int first, int vocabulary, int groups) {
  constexpr int kAhead = 8;
  const int lane = threadIdx.x, group = blockIdx.x;
  const auto* query = Constant(queries + first);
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
    if (valid) upper[static_cast<size_t>(first + n) * groups * 32 + row] = estimate + r.z * query[n].reach + 1.0e-3f;
    float most = estimate;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) most = fmaxf(most, __shfl_xor(most, offset));
    const uint32_t holders = __ballot(estimate == most);
    if (lane == 0)
      nominees[static_cast<size_t>(first + n) * groups + group] =
          make_float2(most, __builtin_bit_cast(float, group * 32 + __ffs(holders) - 1));
  }
}

// The product of a head row and an input, in lane 0.
template <int Q>
__device__ __forceinline__ float Exact(const uint8_t* weights, const float* x, int row, int lane) {
  const uint8_t* w = weights + static_cast<int64_t>(row) * (K / kBlock) * kBlockBytes<Q>;
  float acc[1][4] = {}, total[1];
#pragma unroll 2
  for (int b = 0; b < K / kBlock; ++b) {
    float weight[8];
    Decode<Q>(w + b * kBlockBytes<Q>, lane, weight);
#pragma unroll
    for (int s = 0; s < 8; ++s) acc[0][s & 3] += x[b * kBlock + s * 32 + lane] * weight[s];
  }
  Reduce<1>(acc, total);
  return total[0];
}

// The largest logit first, then the lowest token, as the argmax of the full head.
__device__ __forceinline__ unsigned long long Rank(float logit, int row) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, logit + 0.0f);
  const uint32_t order = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
  return static_cast<unsigned long long>(order) << 32 | ~static_cast<uint32_t>(row);
}

template <int Q>
__global__ __launch_bounds__(32) void nominee_kernel(
    const uint8_t* __restrict__ weights, const float* __restrict__ x, const float2* __restrict__ nominees,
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
  const float logit = Exact<Q>(weights, x + n * K, row, lane);
  if (lane == 0) {
    exact[n * kNominees + part] = logit;
    atomicMax(&results->best[n], Rank(logit, row));
  }
}

// Lists the rows whose bounds reach the best exact logit.
__global__ __launch_bounds__(32) void select_kernel(
    const float* __restrict__ upper, const float* __restrict__ exact, uint32_t* __restrict__ list,
    Results* __restrict__ results, int rows, int vocabulary, int groups) {
  const int lane = threadIdx.x;
  const uint32_t room = results->room;
  float floor[kMostRows];
#pragma unroll 1
  for (int n = 0; n < rows; ++n) {
    float most = fmaxf(exact[n * kNominees + lane], exact[n * kNominees + 32 + lane]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) most = fmaxf(most, __shfl_xor(most, offset));
    floor[n] = most;
    if (lane == 0 && blockIdx.x == 0) results->floor[n] = most;
  }
#pragma unroll 1
  for (int group = blockIdx.x; group < groups; group += gridDim.x) {
    const int row = group * 32 + lane;
#pragma unroll 1
    for (int n = 0; n < rows; ++n) {
      const bool can = row < vocabulary && upper[static_cast<size_t>(n) * groups * 32 + row] >= floor[n];
      const uint32_t mask = __ballot(can);
      if (!mask) continue;
      uint32_t at = 0;
      if (lane == 0) at = atomicAdd(&results->candidates, static_cast<uint32_t>(__popc(mask)));
      at = __shfl(at, 0) + __popc(mask & ((1u << lane) - 1u));
      if (can && at < room) list[at] = static_cast<uint32_t>(n) << 28 | static_cast<uint32_t>(row);
    }
  }
}

// Keeps the listed rows whose closer bounds still reach the best exact logit, from the start of the list on.
__global__ __launch_bounds__(32) void refine_kernel(
    const uint32_t* __restrict__ seconds, const Row* __restrict__ about, const Closer* __restrict__ closer,
    const Query* __restrict__ queries, const float* __restrict__ upper, uint32_t* __restrict__ list,
    uint32_t* __restrict__ kept, Results* __restrict__ results, int groups) {
  const int lane = threadIdx.x;
  const uint32_t count = results->candidates;
  if (count > results->room) return;
#pragma unroll 1
  for (uint32_t i = blockIdx.x; i < count; i += gridDim.x) {
    const int n = list[i] >> 28, row = list[i] & 0x0FFFFFFFu;
    const Query* query = queries + n;
    const uint32_t* words = seconds + static_cast<size_t>(row) * kWords;
    uint32_t counts[kPlanes] = {};
    CountWord(words[lane], *query, lane, counts);
    CountWord(words[32 + lane], *query, 32 + lane, counts);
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
    const float bound = common + c.x * (first + c.y * second) + c.z * query->reach + 1.0e-3f;
    if (bound >= results->floor[n]) kept[atomicAdd(&results->left, 1u)] = list[i];
  }
}

template <int Q>
__global__ __launch_bounds__(32) void exact_kernel(
    const uint8_t* __restrict__ weights, const float* __restrict__ x, const uint32_t* __restrict__ list,
    Results* __restrict__ results) {
  const uint32_t count = results->left;
#pragma unroll 1
  for (uint32_t i = blockIdx.x; i < count; i += gridDim.x) {
    const uint32_t entry = list[i];
    const int n = entry >> 28, row = entry & 0x0FFFFFFFu;
    const float logit = Exact<Q>(weights, x + n * K, row, threadIdx.x);
    if (threadIdx.x == 0) atomicMax(&results->best[n], Rank(logit, row));
  }
}

template <int First = 1>
bool Scan(int rows, const uint32_t* signs, const Row* about, const Query* queries, float* upper,
          float2* nominees, int first, int vocabulary, int groups, hipStream_t stream) {
  if (rows == First) {
    hipLaunchKernelGGL(scan_kernel<First>, dim3(groups), dim3(32), 0, stream, signs, about, queries,
                       upper, nominees, first, vocabulary, groups);
    return true;
  }
  if constexpr (First < 8)
    return Scan<First + 1>(rows, signs, about, queries, upper, nominees, first, vocabulary, groups, stream);
  return false;
}

}  // namespace

extern "C" int hipengine_gguf_screened_head_bytes(int64_t vocabulary, int64_t rows, int64_t* bytes) {
  const int64_t groups = (vocabulary + 31) / 32;
  bytes[0] = groups * K * 4;                                   // signs
  bytes[1] = vocabulary * static_cast<int64_t>(sizeof(Row));   // about
  bytes[2] = rows * static_cast<int64_t>(sizeof(Query));       // queries
  bytes[3] = rows * groups * 32 * 4;                           // upper bounds
  bytes[4] = rows * groups * 8;                                // nominees
  bytes[5] = rows * kNominees * 4;                             // their exact logits
  bytes[6] = sizeof(Results);
  bytes[7] = vocabulary * kWords * 4;                          // second signs
  bytes[8] = vocabulary * static_cast<int64_t>(sizeof(Closer));
  return 0;
}

extern "C" int hipengine_gguf_screened_head_sketch(
    const void* weights, const float* mean, uint32_t* signs, void* about, uint32_t* seconds, void* closer,
    int64_t bits, int64_t vocabulary, hipStream_t stream) {
  if (bits != 6 || vocabulary <= 0 || vocabulary >= 1 << 28) return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(sketch_kernel<6>, dim3(static_cast<unsigned>(vocabulary)), dim3(256), 0, stream,
                     static_cast<const uint8_t*>(weights), mean, signs, static_cast<Row*>(about), seconds,
                     static_cast<Closer*>(closer), static_cast<int>(vocabulary));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_gguf_screened_head(
    const float* x, const void* weights, const float* mean, const uint32_t* signs, const void* about,
    const uint32_t* seconds, const void* closer, void* queries, float* upper, void* nominees, float* exact,
    uint32_t* list, uint32_t* kept, void* results,
    int64_t bits, int64_t vocabulary, int64_t rows, int64_t room, hipStream_t stream) {
  if (bits != 6 || vocabulary <= 0 || vocabulary >= 1 << 28 || rows < 1 || rows > kMostRows || room < 1 ||
      room > 0x7FFFFFFF)
    return static_cast<int>(hipErrorInvalidValue);
  const auto* w = static_cast<const uint8_t*>(weights);
  auto* q = static_cast<Query*>(queries);
  auto* out = static_cast<Results*>(results);
  auto* named = static_cast<float2*>(nominees);
  const int v = static_cast<int>(vocabulary), groups = (v + 31) / 32, n = static_cast<int>(rows);
  hipLaunchKernelGGL(query_kernel, dim3(n), dim3(256), 0, stream, x, mean, q, out, static_cast<uint32_t>(room));
  for (int first = 0; first < n; first += 8)
    if (!Scan(n - first < 8 ? n - first : 8, signs, static_cast<const Row*>(about), q, upper, named, first, v,
              groups, stream))
      return static_cast<int>(hipErrorInvalidValue);
  hipLaunchKernelGGL(nominee_kernel<6>, dim3(kNominees, n), dim3(32), 0, stream, w, x, named, exact, out, groups);
  hipLaunchKernelGGL(select_kernel, dim3(groups < 1280 ? groups : 1280), dim3(32), 0, stream, upper, exact, list,
                     out, n, v, groups);
  hipLaunchKernelGGL(refine_kernel, dim3(kExactWaves), dim3(32), 0, stream, seconds,
                     static_cast<const Row*>(about), static_cast<const Closer*>(closer), q, upper, list, kept, out,
                     groups);
  hipLaunchKernelGGL(exact_kernel<6>, dim3(kExactWaves), dim3(32), 0, stream, w, x, kept, out);
  return static_cast<int>(hipGetLastError());
}
