// Hy4 prefill: Q K^T and P V. Pack the reduction axis in groups of 16
// so each WMMA operand is one contiguous vector.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));

// With heads > 1, token-major rows land head-major, so an output tile reads
// whole cache lines of one head's rows.
__global__ void pack_rows(const float* __restrict__ p, h16* __restrict__ packed,
                          int rows, int seq, int tiles, int heads) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * tiles) return;
  const int row = i / tiles, t = i % tiles;
  const int start = t * 16;
  h16 v = {};
#pragma unroll
  for (int j = 0; j < 16; ++j)
    if (start + j < seq) v[j] = p[(int64_t)row * seq + start + j];
  const int tokens = rows / heads;
  packed[(row % heads * tiles + t) * tokens + row / heads] = v;
}

// Which keys the softmax keeps: positions up to the query's, inside the window,
// with cache rows holding the newest ring_rows positions once a ring has wrapped.
struct View {
  int pos0, last, window, ring;
  // Whether any of 16 cache rows from `key` is visible to a query in [first, stop).
  __device__ bool sees(int key, int first, int stop) const {
    int low = key, high = key + 15;
    if (ring) {
      low = last - (last - low + ring) % ring;
      high = last - (last - high + ring) % ring;
      if (high - low != 15) return true;  // The newest and oldest rows meet here.
    }
    return low < pos0 + stop && (window <= 0 || high > pos0 + first - window);
  }
  // Whether any query of the chunk sees this cache row.
  __device__ bool holds(int key) const {
    const int pos = ring ? last - (last - key + ring) % ring : key;
    return pos <= last && (window <= 0 || pos > pos0 - window);
  }
};

// Keys outside every window become zero. With a zero weight they would still change
// how the unit rounds the small products next to them, and a restored ring lacks them.
__global__ void pack_latents(const float* __restrict__ keys, h16* __restrict__ packed,
                             int dim, int rank, int seq, View view) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= rank) return;
  const int start = blockIdx.y * 16;
  h16 v = {};
#pragma unroll
  for (int j = 0; j < 16; ++j)
    if (start + j < seq && view.holds(start + j)) v[j] = keys[(start + j) * dim + col];
  packed[blockIdx.y * rank + col] = v;
}

// Eight waves share a 128 by 128 output tile. Scores read head-major Q
// and write head-major scores. Values write token-major rows.
// All heads read the same keys, so a chunk shorter than a tile is Flat: its
// rows are every (token, head) pair in packed order instead of one head's tokens.
template<bool Score, bool Flat>
__global__ void attention_wmma(const h16* __restrict__ p, const h16* __restrict__ k,
                               float* __restrict__ out, int tokens, int heads, int width, int tiles,
                               View view) {
  __shared__ h16 panel[256];
  const int tid = threadIdx.x, lane = tid & 15, wave = tid / 32;
  const int rows = tokens * heads, stop = Flat ? rows : tokens;
  const int h = blockIdx.z, row = blockIdx.y * 128, col = blockIdx.x * 128;
  const int m = (wave / 2) * 32, n = (wave % 2) * 64;
  // The softmax overwrites hidden scores and leaves hidden probabilities at zero.
  const int first = Flat ? 0 : row, end = Flat ? tokens : min(row + 128, tokens);
  if (Score) {
    bool any = false;
    for (int j = 0; j < 128 && !any; j += 16) any = col + j < width && view.sees(col + j, first, end);
    if (!any) return;
  }
  f8 acc[2][4] = {};
  for (int t = 0; t < tiles; ++t) {
    if (!Score && !view.sees(t * 16, first, end)) continue;
    if (tid < 128) {
      const int r = row + tid;
      const int index = Flat ? t * rows + r : Score ? (h * tiles + t) * tokens + r : (t * heads + h) * tokens + r;
      panel[tid] = r < stop ? p[index] : h16{};
    } else {
      const int c = col + tid - 128;
      panel[tid] = !Score || c < width ? k[t * width + c] : h16{};
    }
    __syncthreads();
    const h16 a0 = panel[m + lane], a1 = panel[m + 16 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const h16 b = panel[128 + n + j * 16 + lane];
      acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][j]);
      acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int r = row + m + i * 16 + 2 * l + ((tid >> 4) & 1);
      if (r < stop) {
        const int index = Flat ? (Score ? r % heads * tokens + r / heads : r % tokens * heads + r / tokens)
                               : Score ? h * tokens + r : r * heads + h;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = col + n + j * 16 + lane;
          if (!Score || c < width) out[index * width + c] = acc[i][j][l];
        }
      }
    }
  }
}
// Each query selects different groups. A wave shares 16 cache columns
// between both sets of 16 heads, without materializing a per-query KV copy.
__device__ int selected_row(const int* groups, int pos, int s) {
  return 4 * (s < 2044 ? groups[s / 4] : pos / 4) + (s & 3);
}

template<bool Value>
__global__ void sparse_wmma(const float* x, const float* keys, float* out, const int* active,
                            int tokens, int pos0, int stride) {
  const int t = blockIdx.y, pos = pos0 + t;
  const int* groups = active + (int64_t)t * stride;
  const int lane = threadIdx.x & 15, col = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + lane;
  const int valid = 2045 + (pos & 3);
  constexpr int reduction = Value ? 2048 : 576;
  const int src = Value ? 0 : selected_row(groups, pos, min(col, valid - 1));
  f8 acc[2] = {};
  for (int k = 0; k < reduction; k += 16) {
    h16 b = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (!Value) b[j] = keys[src * 576 + k + j];
      else if (k + j < valid) b[j] = keys[selected_row(groups, pos, k + j) * 576 + col];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int head = i * 16 + lane;
      const int row = Value ? head * tokens + t : t * 32 + head;
      h16 a;
#pragma unroll
      for (int j = 0; j < 16; ++j) a[j] = x[row * reduction + k + j];
      acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int head = i * 16 + 2 * j + ((threadIdx.x >> 4) & 1);
      if (Value) out[(t * 32 + head) * 512 + col] = acc[i][j];
      else out[(head * tokens + t) * 2048 + col] = col < valid ? acc[i][j] : -INFINITY;
    }
  }
}
}  // namespace

extern "C" int hipengine_hy4_sparse_wmma(const float* x, const float* keys, float* out, const int* active,
                                         int tokens, int pos, int stride, int value, hipStream_t stream) {
  if (tokens < 1 || tokens > 16384 || pos < 2048 || pos > INT_MAX / 576 - tokens || stride < 511)
    return hipErrorInvalidValue;
  if (value)
    sparse_wmma<true><<<dim3(8, tokens), 128, 0, stream>>>(x, keys, out, active, tokens, pos, stride);
  else
    sparse_wmma<false><<<dim3(32, tokens), 128, 0, stream>>>(x, keys, out, active, tokens, pos, stride);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_value_wmma(const float* keys, const float* p, float* out, h16* scratch,
                                         int tokens, int heads, int dim, int rank, int seq, int pos0, int window,
                                         int ring_rows, hipStream_t stream) {
  const View view = {pos0, pos0 + tokens - 1, window, pos0 + tokens > ring_rows ? ring_rows : 0};
  const int rows = tokens * heads, tiles = (seq + 15) / 16;
  h16* latent = scratch + rows * tiles;
  pack_rows<<<(rows * tiles + 255) / 256, 256, 0, stream>>>(p, scratch, rows, seq, tiles, 1);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  pack_latents<<<dim3((rank + 127) / 128, tiles), 128, 0, stream>>>(keys, latent, dim, rank, seq, view);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  if (tokens < 128)
    attention_wmma<false, true><<<dim3(rank / 128, (rows + 127) / 128), 256, 0, stream>>>(
        scratch, latent, out, tokens, heads, rank, tiles, view);
  else
    attention_wmma<false, false><<<dim3(rank / 128, (tokens + 127) / 128, heads), 256, 0, stream>>>(
        scratch, latent, out, tokens, heads, rank, tiles, view);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_score_wmma(const float* query, const float* keys, float* out, h16* scratch,
                                         int tokens, int heads, int dim, int seq, int pos0, int window,
                                         int ring_rows, hipStream_t stream) {
  const View view = {pos0, pos0 + tokens - 1, window, pos0 + tokens > ring_rows ? ring_rows : 0};
  const int rows = tokens * heads, tiles = dim / 16;
  h16* packed_keys = scratch + rows * tiles;
  pack_rows<<<(rows * tiles + 255) / 256, 256, 0, stream>>>(query, scratch, rows, dim, tiles,
                                                                tokens < 128 ? 1 : heads);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  pack_rows<<<(seq * tiles + 255) / 256, 256, 0, stream>>>(keys, packed_keys, seq, dim, tiles, 1);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  if (tokens < 128)
    attention_wmma<true, true><<<dim3((seq + 127) / 128, (rows + 127) / 128), 256, 0, stream>>>(
        scratch, packed_keys, out, tokens, heads, seq, tiles, view);
  else
    attention_wmma<true, false><<<dim3((seq + 127) / 128, (tokens + 127) / 128, heads), 256, 0, stream>>>(
        scratch, packed_keys, out, tokens, heads, seq, tiles, view);
  return hipGetLastError();
}
