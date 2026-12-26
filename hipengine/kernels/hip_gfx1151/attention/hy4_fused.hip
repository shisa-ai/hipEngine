// Hy4 prefill attention over a shared history: scores, sink softmax and values
// in one pass on gfx1151. No score matrix leaves the chip.
//
// A tile is 64 queries of one head. Its keys come in blocks of 128: each of the
// eight waves scores 16 keys, the block's largest score joins a running maximum
// that rescales what was summed before, and each wave then sums 64 value columns.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));

constexpr int kDim = 576, kRank = 512, kSteps = kDim / 16, kQueries = 64, kBlock = 128, kWaves = 8;

__device__ __forceinline__ f8 dot(h16 a, h16 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// Key tiles of 16 positions from `base` on: rows for the scores, columns for the values.
// Rows that no query sees are zero: a session's memory starts undefined, and 0 * NaN is NaN.
__global__ void pack_keys(const float* __restrict__ keys, h16* __restrict__ rows, h16* __restrict__ cols, int base,
                          int unseen, int count, int ring) {
  const int tile = blockIdx.x, i = threadIdx.x;
  const auto at = [&](int n) { return (int64_t)(ring ? (base + n) % ring : base + n) * kDim; };
  if (i < kSteps * 16) {
    const int n = tile * 16 + (i & 15);
    h16 v = {};
    if (n >= unseen && n < count) {
      const float* row = keys + at(n) + (i >> 4) * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) v[j] = row[j];
    }
    rows[(int64_t)tile * kSteps * 16 + i] = v;
  }
  if (i < kRank) {
    h16 v = {};
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (tile * 16 + j >= unseen && tile * 16 + j < count) v[j] = keys[at(tile * 16 + j) + i];
    cols[(int64_t)tile * kRank + i] = v;
  }
}

// [head][64 queries][step][query]: a wave loads whole cache lines of one tile.
__global__ void pack_queries(const float* __restrict__ query, h16* __restrict__ out, int tokens, int heads) {
  const int t = blockIdx.x, h = blockIdx.y, tile = t / kQueries;
  if (threadIdx.x >= kSteps) return;
  const float* row = query + ((int64_t)t * heads + h) * kDim + threadIdx.x * 16;
  h16 v;
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = row[j];
  const int tiles = (tokens + kQueries - 1) / kQueries;
  out[(((int64_t)h * tiles + tile) * kSteps + threadIdx.x) * kQueries + t % kQueries] = v;
}

__global__ __launch_bounds__(256) void fused(const h16* __restrict__ query, const h16* __restrict__ rows,
                                             const h16* __restrict__ cols, const float* __restrict__ sinks,
                                             float* __restrict__ out, int tokens, int heads, int pos0, int base,
                                             int window, float scale) {
  __shared__ _Float16 probs[kQueries][kBlock + 8];
  __shared__ float peaks[kWaves][kQueries], sums[kWaves][kQueries], shrink[kQueries];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
  const int tile = blockIdx.x, head = blockIdx.y, q0 = tile * kQueries;
  const int tiles = (tokens + kQueries - 1) / kQueries;
  const h16* q = query + ((int64_t)head * tiles + tile) * kSteps * kQueries;
  const int first = pos0 + q0, last = pos0 + min(q0 + kQueries, tokens) - 1;
  const int low = (window > 0 ? max(base, first - window + 1) : base) - base, high = last - base;
  // Every thread keeps the state of the query it owns, tid % 64.
  const int mine = tid & (kQueries - 1);
  float top = sinks[head], total = 1.f;
  f8 acc[4][4] = {};
  for (int start = low / 16; start <= high / 16; start += kWaves) {
    const int kt = start + wave;
    const bool live = kt <= high / 16;
    f8 s[4] = {};
    if (live) {
      const h16* k = rows + (int64_t)kt * kSteps * 16 + col;
      // The next step's operands load while this one multiplies.
      h16 b = k[0], a[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = q[i * 16 + col];
      for (int step = 1; step <= kSteps; ++step) {
        h16 next_b = b, next_a[4] = {a[0], a[1], a[2], a[3]};
        if (step < kSteps) {
          next_b = k[step * 16];
#pragma unroll
          for (int i = 0; i < 4; ++i) next_a[i] = q[step * kQueries + i * 16 + col];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = dot(a[i], b, s[i]);
        b = next_b;
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = next_a[i];
      }
    }
    const int key = base + kt * 16 + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int pos = first + i * 16 + 2 * j + half;
        const bool seen = live && key <= pos && (window <= 0 || key > pos - window);
        s[i][j] = seen ? s[i][j] * scale : -INFINITY;
        float peak = s[i][j];
#pragma unroll
        for (int d = 8; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 16));
        if (!col) peaks[wave][i * 16 + 2 * j + half] = peak;
      }
    }
    __syncthreads();
    float next = top;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) next = fmaxf(next, peaks[w][mine]);
    // A fourfold copy of the per-query state: its first owner publishes it.
    const float factor = next == top ? 1.f : expf(top - next);
    total *= factor;
    top = next;
    if (tid < kQueries) {
      shrink[tid] = factor;
      sums[0][tid] = next;
    }
    __syncthreads();
    float fall[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int row = i * 16 + 2 * j + half;
        const float p = expf(s[i][j] - sums[0][row]);
        fall[i][j] = shrink[row];
        probs[row][wave * 16 + col] = (_Float16)p;
        s[i][j] = p;
      }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float sum = s[i][j];
#pragma unroll
        for (int d = 8; d; d >>= 1) sum += __shfl_xor(sum, d, 16);
        if (!col) sums[wave][i * 16 + 2 * j + half] = sum;
      }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][c][j] *= fall[i][j];
    h16 p[4];
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      const int at = start + w;
      if (at > high / 16) break;
#pragma unroll
      for (int i = 0; i < 4; ++i) p[i] = *reinterpret_cast<const h16*>(&probs[i * 16 + col][w * 16]);
      const h16* v = cols + (int64_t)at * kRank + wave * 64 + col;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const h16 b = v[c * 16];
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][c] = dot(p[i], b, acc[i][c]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kWaves; ++w) total += sums[w][mine];
    __syncthreads();
  }
  // `total` started as the sink's own weight, exp(sink - sink).
  if (tid < kQueries) shrink[tid] = 1.f / total;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int row = i * 16 + 2 * j + half;
      if (q0 + row >= tokens) continue;
      float* target = out + ((int64_t)(q0 + row) * heads + head) * kRank + wave * 64 + col;
      const float inv = shrink[row];
#pragma unroll
      for (int c = 0; c < 4; ++c) target[c * 16] = acc[i][c][j] * inv;
    }
}
}  // namespace

// query [tokens][heads][576], keys [rows][576], out [tokens][heads][512].
// scratch holds FP16 copies: 576 per query of whole 64-row tiles and 1088 per key of whole 16-row tiles.
extern "C" int hipengine_hy4_fused_attention(const float* query, const float* keys, const float* sinks, float* out,
                                             h16* scratch, int tokens, int heads, int pos0, int window, int ring,
                                             float scale, hipStream_t stream) {
  if (!query || !keys || !sinks || !out || !scratch || tokens < 1 || tokens > 65535 || heads < 1 || pos0 < 0 ||
      (ring && pos0 + tokens > ring && (window < 1 || ring < window + tokens - 1)))
    return hipErrorInvalidValue;
  // Tiles start at a multiple of 16 so that equal positions share a tile in every chunk.
  const int oldest = window > 0 ? max(0, pos0 - window + 1) : 0;
  const int base = oldest / 16 * 16, count = pos0 + tokens - base;
  const int query_tiles = (tokens + kQueries - 1) / kQueries, key_tiles = (count + 15) / 16;
  h16* rows = scratch + (int64_t)heads * query_tiles * kQueries * kSteps;
  h16* cols = rows + (int64_t)key_tiles * kSteps * 16;
  pack_queries<<<dim3(tokens, heads), 64, 0, stream>>>(query, scratch, tokens, heads);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  pack_keys<<<key_tiles, 576, 0, stream>>>(keys, rows, cols, base, oldest - base, count, ring);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  fused<<<dim3(query_tiles, heads), 256, 0, stream>>>(scratch, rows, cols, sinks, out, tokens, heads, pos0, base,
                                                      window, scale);
  return hipGetLastError();
}
