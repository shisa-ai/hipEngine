// Hy4 prefill attention over a shared history: scores, sink softmax and values
// in one pass on gfx1151. No score matrix leaves the chip.
//
// A tile is 64 queries of one head. Its keys come in blocks of 256: each of the
// eight waves scores two times 16 keys, the block's largest score joins a running maximum
// that rescales what was summed before, and each wave then sums 64 value columns.
#include <hip/hip_runtime.h>
#include <limits.h>
#include <stdint.h>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));
using h8 = _Float16 __attribute__((ext_vector_type(8)));

constexpr int kDim = 576, kRank = 512, kSteps = kDim / 16, kQueries = 64, kBlock = 128, kWaves = 8;

template <int N> struct Int { static constexpr int value = N; };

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

// The rotary part of packed queries, from packed inputs of `qk` values per head: [head][16 values][row].
__global__ void rope_queries(const h16* __restrict__ q, h16* __restrict__ out, const float* __restrict__ cos,
                             const float* __restrict__ sin, int pitch, int rows, int qk, int rope, int pos0) {
  const int row = blockIdx.x * 16 + threadIdx.x / 4, step = threadIdx.x & 3, head = blockIdx.y;
  if (row >= rows) return;
  const h16 v = q[((int64_t)head * (qk / 16) + (qk - rope) / 16 + step) * pitch + row];
  const float* c = cos + (int64_t)(pos0 + row) * (rope / 2) + step * 8;
  const float* s = sin + (int64_t)(pos0 + row) * (rope / 2) + step * 8;
  h16 r;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    r[2 * p] = v[2 * p] * c[p] - v[2 * p + 1] * s[p];
    r[2 * p + 1] = v[2 * p + 1] * c[p] + v[2 * p] * s[p];
  }
  out[((int64_t)head * kSteps + kRank / 16 + step) * pitch + row] = r;
}

// FP32 rows [tokens][heads][576] as packed queries, [head][16 values][row].
__global__ void pack_queries(const float* __restrict__ query, h16* __restrict__ out, int tokens, int heads) {
  const int t = blockIdx.x, h = blockIdx.y;
  if (threadIdx.x >= kSteps) return;
  const float* row = query + ((int64_t)t * heads + h) * kDim + threadIdx.x * 16;
  h16 v;
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = row[j];
  const int pitch = (tokens + kQueries - 1) / kQueries * kQueries;
  out[((int64_t)h * kSteps + threadIdx.x) * pitch + t] = v;
}

// Orders local memory only; __syncthreads would also drop the first-level cache.
__device__ __forceinline__ void sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Reduces N values over the 16 lanes that differ in `col`. Lane `col` ends up with N / 16 results, from N / 16 * col on.
template <int D = 8, int N, typename Op>
__device__ __forceinline__ void spread(float (&v)[N], int col, Op op) {
  constexpr int kHalf = N / 16 * D;
  const bool high = col & D;
#pragma unroll
  for (int x = 0; x < kHalf; ++x) {
    const float send = high ? v[x] : v[x + kHalf];
    v[x] = op(high ? v[x + kHalf] : v[x], __shfl_xor(send, D, 32));
  }
  if constexpr (D > 1) spread<D / 2>(v, col, op);
}

// 64 queries of one head. A round takes 16 tiles of 16 keys, one for each wave, and each wave keeps the values of 32
// ranks. That fits in 192 registers: with eight waves of 64 ranks, the values had to spill while the scores ran.
constexpr int kTeam = 16, kAhead = 4;

template <bool Packed>
__global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8))) void fused(
    const h16* __restrict__ query, const h16* __restrict__ rows, const h16* __restrict__ cols,
    const float* __restrict__ sinks, void* __restrict__ out, int tokens, int pitch_tiles, int heads, int pos0, int base,
    int window, float scale) {
  __shared__ _Float16 probs[kQueries][kTeam * 16 + 8];
  __shared__ float peaks[kTeam][2][kQueries / 2], sums[kTeam][2][kQueries / 2], shrink[2][kQueries / 2], level[2][kQueries / 2];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
  const int tile = blockIdx.x, head = blockIdx.y, q0 = tile * kQueries;
  const int pitch = pitch_tiles * kQueries;  // As a plain argument it costs twice the spilled registers and 10% time.
  const int first = pos0 + q0, last = pos0 + min(q0 + kQueries, tokens) - 1;
  const int low = (window > 0 ? max(base, first - window + 1) : base) - base, high = last - base;
  // Every thread keeps the state of the query it owns, tid % 64.
  const int mine = tid & (kQueries - 1), ahead = (tid >> 6) & 3, part = tid >> 8;
  // All waves score against the same queries, so these go through local memory, where the probabilities of the round
  // before are no longer needed. Each thread moves half a vector, `kAhead` steps ahead of its use.
  auto shared = reinterpret_cast<h8 (*)[kAhead][kQueries][2]>(&probs[0][0]);
  const h16* q = query + ((int64_t)head * kSteps + ahead) * pitch + q0 + mine;
  const auto fetch = [&](int step) { return reinterpret_cast<const h8*>(q + (int64_t)step * pitch)[part]; };
  float top = sinks[head], total = 1.f;
  f8 acc[4][2] = {};
  for (int start = low / 16; start <= high / 16; start += kTeam) {
    const int kt = start + wave;
    const bool busy = kt <= high / 16;
    shared[0][ahead][mine][part] = fetch(0);
    f8 s[4] = {};
    const h16* k = rows + (int64_t)kt * kSteps * 16 + col;
    h16 b;
    if (busy) b = k[0];
    sync();
    for (int step = 0; step < kSteps; step += kAhead) {
      const int slot = step / kAhead & 1;
      h8 coming;
      if (step + kAhead < kSteps) coming = fetch(step + kAhead);
      if (busy) {
#pragma nounroll
        for (int u = 0; u < kAhead; ++u) {
          h16 next = b;
          if (step + u + 1 < kSteps) next = k[(step + u + 1) * 16];
#pragma unroll
          for (int i = 0; i < 4; ++i) s[i] = dot(*reinterpret_cast<const h16*>(&shared[slot][u][i * 16 + col]), b, s[i]);
          b = next;
        }
      }
      if (step + kAhead < kSteps) shared[slot ^ 1][ahead][mine][part] = coming;
      sync();
    }
    // Lane `half` of a pair of 16 holds every second query. `spread` reduces 32 of them over the 16 keys and leaves
    // two results in each lane.
    float next = top;
    if (busy) {
      // Queries that see this key: from `after` on, and before `until`.
      const int after = base + kt * 16 + col - first - half, until = window > 0 ? after + window : INT_MAX;
      float peak[32];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const bool seen = after <= i * 16 + 2 * j && until > i * 16 + 2 * j;
          peak[i * 8 + j] = s[i][j] = seen ? s[i][j] * scale : -INFINITY;
        }
      spread(peak, col, [](float a, float b) { return fmaxf(a, b); });
      *reinterpret_cast<float2*>(&peaks[wave][half][2 * col]) = {peak[0], peak[1]};
    } else {
      *reinterpret_cast<float2*>(&peaks[wave][half][2 * col]) = {-INFINITY, -INFINITY};
    }
    sync();
#pragma unroll
    for (int w = 0; w < kTeam; ++w) next = fmaxf(next, peaks[w][mine & 1][mine >> 1]);
    // An eightfold copy of the per-query state: its first owner publishes it.
    const float factor = next == top ? 1.f : expf(top - next);
    total *= factor;
    top = next;
    if (tid < kQueries) {
      shrink[mine & 1][mine >> 1] = factor;
      level[mine & 1][mine >> 1] = next;
    }
    sync();
    f8 fall[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) fall[i] = *reinterpret_cast<const f8*>(&shrink[half][i * 8]);
    float sum[32] = {};
    if (busy) {
      _Float16* line = &probs[half][wave * 16 + col];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const f8 high_mark = *reinterpret_cast<const f8*>(&level[half][i * 8]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float p = expf(s[i][j] - high_mark[j]);
          line[(i * 16 + 2 * j) * (kTeam * 16 + 8)] = (_Float16)p;
          sum[i * 8 + j] = p;
        }
      }
      spread(sum, col, [](float a, float b) { return a + b; });
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int c = 0; c < 2; ++c) acc[i][c] *= fall[i];
    *reinterpret_cast<float2*>(&sums[wave][half][2 * col]) = {sum[0], sum[1]};
    sync();
    const h16* v = cols + (int64_t)start * kRank + wave * 32 + col;
    h16 value[2] = {v[0], v[16]};
    for (int w = 0; w < kTeam; ++w) {
      const int at = start + w;
      if (at > high / 16) break;
      const h16 now[2] = {value[0], value[1]};
      if (w + 1 < kTeam && at < high / 16) {
        value[0] = v[(w + 1) * kRank];
        value[1] = v[(w + 1) * kRank + 16];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const h16 p = *reinterpret_cast<const h16*>(&probs[i * 16 + col][w * 16]);
#pragma unroll
        for (int c = 0; c < 2; ++c) acc[i][c] = dot(p, now[c], acc[i][c]);
      }
    }
    sync();
#pragma unroll
    for (int w = 0; w < kTeam; ++w) total += sums[w][mine & 1][mine >> 1];
    sync();
  }
  // `total` started as the sink's own weight, exp(sink - sink).
  if (tid < kQueries) shrink[mine & 1][mine >> 1] = 1.f / total;
  sync();
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int row = i * 16 + 2 * j + half;
      if (q0 + row >= tokens) continue;
      const float inv = shrink[half][i * 8 + j];
      if constexpr (Packed) {
        _Float16* target = static_cast<_Float16*>(out) + ((int64_t)(head * (kRank / 16) + wave * 2) * pitch + q0 + row) * 16 + col;
#pragma unroll
        for (int c = 0; c < 2; ++c) target[(int64_t)c * pitch * 16] = (_Float16)(acc[i][c][j] * inv);
      } else {
        float* target = static_cast<float*>(out) + ((int64_t)(q0 + row) * heads + head) * kRank + wave * 32 + col;
#pragma unroll
        for (int c = 0; c < 2; ++c) target[c * 16] = acc[i][c][j] * inv;
      }
    }
}

// `fused` for a window that fits in one round: nine waves with four tiles of 16 keys each, for 32 queries of one head.
// A query that a wave takes from local memory serves four products instead of one; those loads and the barriers of
// three rounds took as long as the products. Local memory is what limits the workgroups at a time: at 40 KiB there are
// three on a processor, and with 44 KiB, room for only two, this takes 30% longer.
constexpr int kNear = 32, kFew = 4, kCrew = 9, kReach = kCrew * kFew * 16;

__global__ __launch_bounds__(kCrew * 32) void fused_window(
    const h16* __restrict__ query, const h16* __restrict__ rows, const h16* __restrict__ cols,
    const float* __restrict__ sinks, _Float16* __restrict__ out, int tokens, int pitch, int pos0, int base, int window,
    float scale) {
  __shared__ _Float16 probs[kNear][kReach + 8];
  __shared__ float peaks[kCrew][2][16], sums[kCrew][2][16], level[2][16], inverse[2][16];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
  const int head = blockIdx.y, q0 = blockIdx.x * kNear, first = pos0 + q0, last = pos0 + min(q0 + kNear, tokens) - 1;
  const int start = (max(base, first - window + 1) - base) / 16, end = (last - base) / 16, kt = start + wave * kFew;
  const bool busy = kt <= end;
  const int ahead = wave & 3, part = wave >> 2;
  auto shared = reinterpret_cast<h8 (*)[kAhead][kNear][2]>(&probs[0][0]);
  const h16* q = query + ((int64_t)head * kSteps + ahead) * pitch + q0 + lane;
  const auto fetch = [&](int step) { return reinterpret_cast<const h8*>(q + (int64_t)step * pitch)[part]; };
  const bool carries = part < 2;
  if (carries) shared[0][ahead][lane][part] = fetch(0);
  const h16* k = rows + (int64_t)kt * kSteps * 16 + col;
  int far[kFew];
#pragma unroll
  for (int n = 0; n < kFew; ++n) far[n] = min(n, end - kt) * kSteps * 16;
  h16 b[kFew];
  if (busy)
#pragma unroll
    for (int n = 0; n < kFew; ++n) b[n] = k[far[n]];
  f8 s[2][kFew] = {};
  sync();
  for (int step = 0; step < kSteps; step += kAhead) {
    const int slot = step / kAhead & 1;
    h8 coming;
    if (carries && step + kAhead < kSteps) coming = fetch(step + kAhead);
    if (busy) {
#pragma unroll
      for (int u = 0; u < kAhead; ++u) {
        h16 a[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) a[i] = *reinterpret_cast<const h16*>(&shared[slot][u][i * 16 + col]);
#pragma unroll
        for (int n = 0; n < kFew; ++n) {
#pragma unroll
          for (int i = 0; i < 2; ++i) s[i][n] = dot(a[i], b[n], s[i][n]);
          if (step + u + 1 < kSteps) b[n] = k[(step + u + 1) * 16 + far[n]];  // Into the registers just used.
        }
      }
    }
    if (carries && step + kAhead < kSteps) shared[slot ^ 1][ahead][lane][part] = coming;
    sync();
  }
  float peak[16];
#pragma unroll
  for (int x = 0; x < 16; ++x) peak[x] = -INFINITY;
  if (busy) {
#pragma unroll
    for (int n = 0; n < kFew; ++n) {
      const int after = kt + n <= end ? base + (kt + n) * 16 + col - first - half : INT_MAX / 2, until = after + window;
#pragma unroll
      for (int x = 0; x < 16; ++x) {
        const float v = after <= 2 * x && until > 2 * x ? s[x >> 3][n][x & 7] * scale : -INFINITY;
        s[x >> 3][n][x & 7] = v;
        peak[x] = fmaxf(peak[x], v);
      }
    }
    spread(peak, col, [](float a, float b) { return fmaxf(a, b); });
  }
  peaks[wave][half][col] = peak[0];
  sync();
  // The query that this thread owns is its lane.
  const float sink = sinks[head];
  float top = sink;
#pragma unroll
  for (int w = 0; w < kCrew; ++w) top = fmaxf(top, peaks[w][lane & 1][lane >> 1]);
  if (!wave) level[lane & 1][lane >> 1] = top;
  sync();
  float sum[16] = {};
  if (busy) {
    _Float16* line = &probs[half][wave * kFew * 16 + col];
    const f8 mark[2] = {*reinterpret_cast<const f8*>(&level[half][0]), *reinterpret_cast<const f8*>(&level[half][8])};
#pragma unroll
    for (int n = 0; n < kFew; ++n)
#pragma unroll
      for (int x = 0; x < 16; ++x) {
        const float p = expf(s[x >> 3][n][x & 7] - mark[x >> 3][x & 7]);
        line[2 * x * (kReach + 8) + n * 16] = (_Float16)p;
        sum[x] += p;
      }
    spread(sum, col, [](float a, float b) { return a + b; });
  }
  sums[wave][half][col] = sum[0];
  sync();
  if (!wave) {
    float total = expf(sink - top);
#pragma unroll
    for (int w = 0; w < kCrew; ++w) total += sums[w][lane & 1][lane >> 1];
    inverse[lane & 1][lane >> 1] = 1.f / total;
  }
  f8 acc[2][4] = {};
  const h16* v = cols + (int64_t)start * kRank + wave * 64 + col;
  if (wave < kRank / 64) {
    h16 value[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) value[c] = v[c * 16];
    for (int w = 0; w <= end - start; ++w) {
      h16 p[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) p[i] = *reinterpret_cast<const h16*>(&probs[i * 16 + col][w * 16]);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int i = 0; i < 2; ++i) acc[i][c] = dot(p[i], value[c], acc[i][c]);
        if (w < end - start) value[c] = v[(w + 1) * kRank + c * 16];
      }
    }
  }
  sync();
  if (wave >= kRank / 64) return;
#pragma unroll
  for (int x = 0; x < 16; ++x) {
    const int row = 2 * x + half;
    if (q0 + row >= tokens) continue;
    const float inv = inverse[half][x];
    _Float16* target = out + ((int64_t)(head * (kRank / 16) + wave * 4) * pitch + q0 + row) * 16 + col;
#pragma unroll
    for (int c = 0; c < 4; ++c) target[(int64_t)c * pitch * 16] = (_Float16)(acc[x >> 3][c][x & 7] * inv);
  }
}

// ------------------------------------------------ a history of its own per query

constexpr int kHeads = 32, kGroup = 4, kSelected = 2048;
using h4 = _Float16 __attribute__((ext_vector_type(4)));

// Groups of four positions: [group][position][576] for the scores, [group][512][position] for the values.
__global__ void pack_groups(const float* __restrict__ keys, _Float16* __restrict__ rows, _Float16* __restrict__ cols,
                            const int* __restrict__ active, int stride, int first, int count) {
  // With `active`, only the groups that a token reads: those it selected, and its own.
  const int own = (count - (int)gridDim.y + (int)blockIdx.y) / kGroup;
  const int group = !active ? first + blockIdx.x
                    : blockIdx.x < kSelected / kGroup - 1 ? active[(int64_t)blockIdx.y * stride + blockIdx.x] : own;
  const int n = group * kGroup + (threadIdx.x & 3), step = threadIdx.x >> 2;
  for (int i = step * 4; i < kDim; i += blockDim.x) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const _Float16 v = n < count ? (_Float16)keys[(int64_t)n * kDim + i + j] : (_Float16)0;
      rows[(int64_t)n * kDim + i + j] = v;
      if (i + j < kRank) cols[((int64_t)group * kRank + i + j) * kGroup + (n & 3)] = v;
    }
  }
}

// One token, 32 heads. Its keys are 511 selected groups and the group it is in, up to itself.
__global__ __launch_bounds__(256) void fused_selected(const h16* __restrict__ query, const _Float16* __restrict__ rows,
                                                      const h4* __restrict__ cols, const int* __restrict__ active,
                                                      const float* __restrict__ sinks, _Float16* __restrict__ out,
                                                      int pitch, int pos0, int stride, float scale) {
  __shared__ _Float16 probs[kHeads][2 * kBlock + 8];
  __shared__ float peaks[kWaves][2][kHeads / 2], sums[kWaves][2][kHeads / 2], shrink[2][kHeads / 2], level[2][kHeads / 2];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
  const int t = blockIdx.x, pos = pos0 + t, valid = kSelected - 3 + (pos & 3);
  const int* groups = active + (int64_t)t * stride;
  const auto group_of = [&](int g) { return g < kSelected / kGroup - 1 ? groups[g] : pos / kGroup; };
  // The queries stream through the memory of the probabilities, as in `fused`. All of them at once would take 36 KiB,
  // and only two workgroups would fit on a processor.
  auto shared = reinterpret_cast<h8 (*)[kAhead][kHeads][2]>(&probs[0][0]);
  const int ahead = (tid >> 5) & 3, part = tid >> 7;
  const h16* q = query + ((int64_t)lane * kSteps + ahead) * pitch + t;
  const auto fetch = [&](int step) { return reinterpret_cast<const h8*>(q + (int64_t)step * pitch)[part]; };
  float top = sinks[lane], total = 1.f;
  f8 acc[2][4] = {};
  for (int start = 0; start < kSelected / 16; start += 2 * kWaves) {
    shared[0][ahead][lane][part] = fetch(0);
    const int key = (start + wave) * 16 + col;
    const h16* k[2];
    h16 b[2];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int row = group_of((key + n * kBlock) / kGroup) * kGroup + (key & 3);
      k[n] = reinterpret_cast<const h16*>(rows + (int64_t)row * kDim);
      b[n] = k[n][0];
    }
    f8 s[2][2] = {};
    sync();
    for (int step = 0; step < kSteps; step += kAhead) {
      const int slot = step / kAhead & 1;
      h8 coming;
      if (step + kAhead < kSteps) coming = fetch(step + kAhead);
#pragma unroll
      for (int u = 0; u < kAhead; ++u) {
        h16 next[2] = {b[0], b[1]};
        if (step + u + 1 < kSteps)
#pragma unroll
          for (int n = 0; n < 2; ++n) next[n] = k[n][step + u + 1];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const h16 a = *reinterpret_cast<const h16*>(&shared[slot][u][i * 16 + col]);
#pragma unroll
          for (int n = 0; n < 2; ++n) s[n][i] = dot(a, b[n], s[n][i]);
        }
        b[0] = next[0];
        b[1] = next[1];
      }
      if (step + kAhead < kSteps) shared[slot ^ 1][ahead][lane][part] = coming;
      sync();
    }
    float peak[16];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s[0][i][j] = key < valid ? s[0][i][j] * scale : -INFINITY;
        s[1][i][j] = key + kBlock < valid ? s[1][i][j] * scale : -INFINITY;
        peak[i * 8 + j] = fmaxf(s[0][i][j], s[1][i][j]);
      }
    spread(peak, col, [](float a, float b) { return fmaxf(a, b); });
    peaks[wave][half][col] = peak[0];
    sync();
    float next = top;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) next = fmaxf(next, peaks[w][lane & 1][lane >> 1]);
    const float factor = next == top ? 1.f : expf(top - next);
    total *= factor;
    top = next;
    if (!wave) {
      shrink[lane & 1][lane >> 1] = factor;
      level[lane & 1][lane >> 1] = next;
    }
    sync();
    float sum[16];
    _Float16* line = &probs[half][wave * 16 + col];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const f8 mark = *reinterpret_cast<const f8*>(&level[half][i * 8]), fall = *reinterpret_cast<const f8*>(&shrink[half][i * 8]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float p0 = expf(s[0][i][j] - mark[j]), p1 = expf(s[1][i][j] - mark[j]);
        line[(i * 16 + 2 * j) * (2 * kBlock + 8)] = (_Float16)p0;
        line[(i * 16 + 2 * j) * (2 * kBlock + 8) + kBlock] = (_Float16)p1;
        sum[i * 8 + j] = p0 + p1;
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[i][c] *= fall;
    }
    spread(sum, col, [](float a, float b) { return a + b; });
    sums[wave][half][col] = sum[0];
    sync();
#pragma unroll
    for (int w = 0; w < 2 * kWaves; ++w) {
      h16 p[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) p[i] = *reinterpret_cast<const h16*>(&probs[i * 16 + col][w * 16]);
      const h4* v[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) v[g] = cols + (int64_t)group_of((start + w) * 4 + g) * kRank + wave * 64 + col;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        h16 b;
        b.s0123 = v[0][c * 16];
        b.s4567 = v[1][c * 16];
        b.s89ab = v[2][c * 16];
        b.scdef = v[3][c * 16];
#pragma unroll
        for (int i = 0; i < 2; ++i) acc[i][c] = dot(p[i], b, acc[i][c]);
      }
    }
    sync();
#pragma unroll
    for (int w = 0; w < kWaves; ++w) total += sums[w][lane & 1][lane >> 1];
    sync();
  }
  if (!wave) shrink[lane & 1][lane >> 1] = 1.f / total;
  sync();
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int head = i * 16 + 2 * j + half;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        out[((int64_t)(head * (kRank / 16) + wave * 4 + c) * pitch + t) * 16 + col] = (_Float16)(acc[i][c][j] * shrink[half][i * 8 + j]);
    }
}

// ---------------------------------------------------- which groups a query sees

constexpr int kIndexHeads = 16, kIndexSteps = 8, kIndexDim = kIndexSteps * 16, kTokens = 2, kTiles = 4, kSpan = 1024, kKept = kSelected / kGroup - 1;

// Rows of 128 FP32 values as FP16.
__global__ void pack_index(const float* __restrict__ in, h16* __restrict__ out, int rows) {
  const int row = blockIdx.x * 32 + threadIdx.x / kIndexSteps, step = threadIdx.x % kIndexSteps;
  if (row >= rows) return;
  h16 v;
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = in[(int64_t)row * kIndexDim + step * 16 + j];
  out[(int64_t)row * kIndexSteps + step] = v;
}

// scores[token][group] = sum over heads of weight * max(query . pool, 0). The queries of two tokens stay in local memory
// and each of 8 waves takes them through four tiles of 16 groups at a time, eight products for six loads. More tokens
// or tiles are slower. A history of any length is divided into spans, which need nothing from each other.
__global__ __launch_bounds__(256) void index_scores(const h16* __restrict__ query, const h16* __restrict__ pools,
                                                    const float* __restrict__ weights, float* __restrict__ scores,
                                                    int tokens, int groups) {
  __shared__ h16 lq[kIndexSteps][kTokens * 16];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, col = lane & 15, half = lane >> 4, t0 = blockIdx.x * kTokens;
  static_assert(kTokens * 16 * kIndexSteps == 256);  // Each thread moves one vector of the queries.
  const int row = tid / kIndexSteps, part = tid % kIndexSteps;
  lq[part][row] = query[((int64_t)min(t0 + row / 16, tokens - 1) * 16 + row % 16) * kIndexSteps + part];
  float weight[kTokens][8];
#pragma unroll
  for (int i = 0; i < kTokens; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) weight[i][j] = weights[min(t0 + i, tokens - 1) * 16 + 2 * j + half];
  sync();
  const int start = blockIdx.y * kSpan, stop = min(start + kSpan, groups);
  const auto load = [&](int g, int step) { return pools[(int64_t)min(g + col, groups - 1) * kIndexSteps + step]; };
  int g0 = start + wave * kTiles * 16;
  if (g0 >= stop) return;
  h16 b[kTiles];
#pragma unroll
  for (int n = 0; n < kTiles; ++n) b[n] = load(g0 + n * 16, 0);
  for (; g0 < stop; g0 += kWaves * kTiles * 16) {
    f8 s[kTokens][kTiles] = {};
#pragma unroll
    for (int step = 0; step < kIndexSteps; ++step) {
      h16 a[kTokens];
#pragma unroll
      for (int i = 0; i < kTokens; ++i) a[i] = lq[step][i * 16 + col];
#pragma unroll
      for (int n = 0; n < kTiles; ++n) {
#pragma unroll
        for (int i = 0; i < kTokens; ++i) s[i][n] = dot(a[i], b[n], s[i][n]);
        // Into the registers just used: the next step, or the first one of the tiles after these.
        b[n] = step + 1 < kIndexSteps ? load(g0 + n * 16, step + 1) : load(g0 + (kWaves * kTiles + n) * 16, 0);
      }
    }
#pragma unroll
    for (int i = 0; i < kTokens; ++i)
#pragma unroll
      for (int n = 0; n < kTiles; ++n) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += fmaxf(s[i][n][j], 0.f) * weight[i][j];
        sum += __shfl_xor(sum, 16, 32);
        const int g = g0 + n * 16 + col;
        if (!half && g < groups && t0 + i < tokens) scores[(int64_t)(t0 + i) * groups + g] = sum;
      }
  }
}

// The 511 best of the groups complete before each query, by position. Of equal scores the earlier group wins.
// A row of scores at a depth of 128K tokens is 128 KiB, so it is read as few times as possible: once if its keys fit in
// local memory. Otherwise a sample of it gives a key that somewhat more than 511 groups should reach, and one more pass
// collects those, four times 256 groups between barriers. If they turn out too few or too many, as with equal scores,
// the whole row is searched instead.
constexpr int kRoom = 4096, kRounds = 4;

__global__ __launch_bounds__(256) void index_select(const float* __restrict__ scores, int* __restrict__ active, int pos0,
                                                    int groups) {
  __shared__ uint32_t keys[kRoom], bins[256], better[8], equal[8], prefix, rest, hits[kRounds][8];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, t = blockIdx.x, complete = (pos0 + t) / kGroup;
  const float* row = scores + (int64_t)t * groups;
  int* target = active + (int64_t)t * groups;
  const auto key_of = [&](int g) {
    const uint32_t u = __float_as_uint(row[g] + 0.f);
    return u >> 31 ? ~u : u | 0x80000000u;
  };
  const auto held = [&](int i) { return keys[i]; };
  // Four counting passes, a byte each, find the key of the last of the `need` best. That many of its equals stay.
  const auto cut = [&](int count, uint32_t& need, auto key_at) {
    uint32_t found = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
      bins[tid] = 0;
      sync();
      for (int g = tid; g < count; g += 256) {
        const uint32_t key = key_at(g);
        if (shift == 24 || key >> (shift + 8) == found) atomicAdd(bins + (key >> shift & 255), 1u);
      }
      sync();
      uint32_t above = 0;
      for (int i = 255; i > tid; --i) above += bins[i];
      if (above < need && above + bins[tid] >= need) {
        prefix = found << 8 | tid;
        rest = need - above;
      }
      sync();
      found = prefix;
      need = rest;
      sync();
    }
    return found;
  };
  // Hands on the keys above `found` and the first `need` of its equals, in order, and returns how many there are.
  const auto keep = [&](int count, uint32_t found, uint32_t need, auto key_at, auto take) {
    uint32_t written = 0;
    for (int base = 0; base < count; base += 256) {
      const int g = base + tid;
      const uint32_t key = g < count ? key_at(g) : 0;
      const uint32_t b = __ballot(g < count && key > found), e = __ballot(g < count && key == found);
      if (!lane) better[wave] = b, equal[wave] = e;
      sync();
      uint32_t at = written, ties = 0, all_better = 0, all_equal = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t mask = w < wave ? ~0u : w == wave ? (1u << lane) - 1 : 0u;
        at += __popcll(better[w] & mask);
        ties += __popcll(equal[w] & mask);
        all_better += __popcll(better[w]);
        all_equal += __popcll(equal[w]);
      }
      if ((better[wave] >> lane & 1) | ((equal[wave] >> lane & 1) && ties < need)) take(at + min(ties, need), g, key);
      const uint32_t taken = min(all_equal, need);
      written += all_better + taken;
      need -= taken;
      sync();
    }
    return written;
  };
  const auto all = [&](int at, int g, uint32_t) { target[at] = g; };
  const int stride = (complete + kRoom - 1) / kRoom;
  for (int i = tid; i * stride < complete; i += 256) keys[i] = key_of(i * stride);
  sync();
  uint32_t need = kKept;
  if (stride == 1) {
    const uint32_t found = cut(complete, need, held);
    keep(complete, found, need, held, all);
    return;
  }
  const float share = (float)kKept / stride;
  need = (uint32_t)(share + 4.f * sqrtf(share)) + 4;
  const uint32_t low = cut((complete + stride - 1) / stride, need, held);
  constexpr int kHalf = kRoom / 2;  // Keys, then their groups.
  uint32_t some = 0;
  for (int from = tid; from - tid < complete; from += kRounds * 256) {
    uint32_t key[kRounds], at[kRounds];
    bool hit[kRounds];
#pragma unroll
    for (int r = 0; r < kRounds; ++r) key[r] = from + r * 256 < complete ? key_of(from + r * 256) : 0;
#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
      hit[r] = from + r * 256 < complete && key[r] >= low;
      const uint32_t mask = __ballot(hit[r]);
      if (!lane) hits[r][wave] = mask;
    }
    sync();
#pragma unroll
    for (int r = 0; r < kRounds; ++r)
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w == wave) at[r] = some + __popcll(hits[r][w] & ((1u << lane) - 1));
        some += __popcll(hits[r][w]);
      }
#pragma unroll
    for (int r = 0; r < kRounds; ++r)
      if (hit[r] && at[r] < kHalf) keys[at[r]] = key[r], keys[at[r] + kHalf] = from + r * 256;
    sync();
  }
  need = kKept;
  if (some >= kKept && some <= kHalf) {
    const uint32_t found = cut(some, need, held);
    keep(some, found, need, held, [&](int at, int i, uint32_t) { target[at] = keys[i + kHalf]; });
  } else {
    const uint32_t found = cut(complete, need, key_of);
    keep(complete, found, need, key_of, all);
  }
}
}  // namespace

// query [tokens][16][128], weights [tokens][16] and pools [groups][128] in FP32. active and scores [tokens][groups],
// with the groups complete before the last token. scratch takes 256 bytes for each query head and group. After a long
// history, scores holds only what the last tokens needed.
extern "C" int hipengine_hy4_index_history(const float* query, const float* weights, const float* pools, float* scores,
                                           int* active, h16* scratch, int pos0, int tokens, hipStream_t stream) {
  if (!query || !weights || !pools || !scores || !active || !scratch || tokens < 1 || pos0 < kSelected)
    return hipErrorInvalidValue;
  const int groups = (pos0 + tokens - 1) / kGroup, heads = tokens * kIndexHeads;
  h16* packed = scratch + (int64_t)heads * kIndexSteps;
  pack_index<<<(heads + 31) / 32, 256, 0, stream>>>(query, scratch, heads);
  pack_index<<<(groups + 31) / 32, 256, 0, stream>>>(pools, packed, groups);
  // Long rows of scores stay in the last-level cache until they are read, if few tokens at a time share one buffer.
  const int part = groups > 4 * kRoom ? 128 : tokens;
  for (int at = 0; at < tokens; at += part) {
    const int n = min(part, tokens - at);
    index_scores<<<dim3((n + kTokens - 1) / kTokens, (groups + kSpan - 1) / kSpan), 256, 0, stream>>>(
        scratch + (int64_t)at * kIndexHeads * kIndexSteps, packed, weights + (int64_t)at * kIndexHeads, scores, n, groups);
    index_select<<<n, 256, 0, stream>>>(scores, active + (int64_t)at * groups, pos0 + at, groups);
  }
  return hipGetLastError();
}

// Packed query and out for 32 heads. active [tokens][stride] holds the 511 groups of four positions that each token
// selected. scratch has room for `room` positions, 2176 bytes each, in whole groups. Its first `packed` positions are
// there already from an earlier call with the same keys and room. If `packed` is negative, only the groups that these
// tokens read are packed, and scratch is of no use to a later call.
extern "C" int hipengine_hy4_fused_selected(const h16* query, const float* keys, const int* active, const float* sinks,
                                            _Float16* out, _Float16* scratch, int tokens, int pitch, int pos0,
                                            int stride, int packed, int room, float scale, hipStream_t stream) {
  if (!query || !keys || !active || !sinks || !out || !scratch || tokens < 1 || pitch < tokens || pos0 < kSelected ||
      stride < kSelected / kGroup - 1 || packed > pos0 || room < pos0 + tokens)
    return hipErrorInvalidValue;
  const int count = pos0 + tokens, first = max(packed, 0) / kGroup, groups = (count + kGroup - 1) / kGroup;
  _Float16* cols = scratch + ((int64_t)room + kGroup - 1) / kGroup * kGroup * kDim;
  const dim3 grid = packed < 0 ? dim3(kSelected / kGroup, tokens) : dim3(groups - first);
  pack_groups<<<grid, 256, 0, stream>>>(keys, scratch, cols, packed < 0 ? active : nullptr, stride, first, count);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  fused_selected<<<tokens, 256, 0, stream>>>(query, scratch, reinterpret_cast<const h4*>(cols), active, sinks, out,
                                             pitch, pos0, stride, scale);
  return hipGetLastError();
}

// query [tokens][heads][576], keys [rows][576], out [tokens][heads][512].
// With a `pitch`, query and out are packed FP16 instead: [head][16 values][row], rows of one block that far apart.
// It is a multiple of 64. A part of a larger batch keeps the pitch of the batch and starts at one of its rows.
// scratch holds FP16 copies: 576 per query of whole 64-row tiles and 1088 per key of whole 16-row tiles.
extern "C" int hipengine_hy4_fused_attention(const void* query, const float* keys, const float* sinks, void* out,
                                             h16* scratch, int tokens, int heads, int pos0, int window, int ring,
                                             float scale, int pitch, hipStream_t stream) {
  if (!query || !keys || !sinks || !out || !scratch || tokens < 1 || tokens > 65535 || heads < 1 || pos0 < 0 ||
      (ring && pos0 + tokens > ring && (window < 1 || ring < window + tokens - 1)) || pitch % kQueries ||
      (pitch && pitch < tokens))
    return hipErrorInvalidValue;
  const bool packed = pitch;
  // Tiles start at a multiple of 16 so that equal positions share a tile in every chunk.
  const int oldest = window > 0 ? max(0, pos0 - window + 1) : 0;
  const int base = oldest / 16 * 16, count = pos0 + tokens - base;
  const int query_tiles = (tokens + kQueries - 1) / kQueries, key_tiles = (count + 15) / 16;
  h16* rows = scratch + (packed ? 0 : (int64_t)heads * query_tiles * kQueries * kSteps);
  h16* cols = rows + (int64_t)key_tiles * kSteps * 16;
  hipError_t status = hipSuccess;
  if (!packed) {
    pack_queries<<<dim3(tokens, heads), 64, 0, stream>>>(static_cast<const float*>(query), scratch, tokens, heads);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  pack_keys<<<key_tiles, 576, 0, stream>>>(keys, rows, cols, base, oldest - base, count, ring);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  const h16* q = packed ? static_cast<const h16*>(query) : scratch;
  const dim3 grid(query_tiles, heads);
  if (!packed) pitch = query_tiles * kQueries;
  if (packed && window > 0 && window + kNear + 14 <= kReach)  // Whatever the positions are.
    fused_window<<<dim3((tokens + kNear - 1) / kNear, heads), kCrew * 32, 0, stream>>>(
        q, rows, cols, sinks, static_cast<_Float16*>(out), tokens, pitch, pos0, base, window, scale);
  else if (packed)
    fused<true><<<grid, 512, 0, stream>>>(q, rows, cols, sinks, out, tokens, pitch / kQueries, heads, pos0, base, window, scale);
  else
    fused<false><<<grid, 512, 0, stream>>>(q, rows, cols, sinks, out, tokens, pitch / kQueries, heads, pos0, base, window, scale);
  return hipGetLastError();
}

// Rotates the last `rope` = 64 of `qk` values per head into the tail of packed queries.
extern "C" int hipengine_hy4_rope_queries(const h16* q, h16* query, const float* cos, const float* sin, int rows,
                                          int pitch, int heads, int qk, int rope, int pos0, hipStream_t stream) {
  if (!q || !query || !cos || !sin || rows < 1 || pitch < rows || heads < 1 || rope != kDim - kRank || qk < rope ||
      qk % 16 || pos0 < 0)
    return hipErrorInvalidValue;
  rope_queries<<<dim3((rows + 15) / 16, heads), 64, 0, stream>>>(q, query, cos, sin, pitch, rows, qk, rope, pos0);
  return hipGetLastError();
}
