// Hy4 prefill: Q K^T and P V. Pack the reduction axis in groups of 16
// so each WMMA operand is one contiguous vector.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));

__global__ void pack_rows(const float* __restrict__ p, h16* __restrict__ packed,
                                   int rows, int seq, int tiles) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * tiles) return;
  const int row = i / tiles, t = i % tiles;
  const int start = t * 16;
  h16 v = {};
#pragma unroll
  for (int j = 0; j < 16; ++j)
    if (start + j < seq) v[j] = p[(int64_t)row * seq + start + j];
  packed[t * rows + row] = v;
}

__global__ void pack_latents(const float* __restrict__ keys, h16* __restrict__ packed,
                             int dim, int rank, int seq) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= rank) return;
  const int start = blockIdx.y * 16;
  h16 v = {};
#pragma unroll
  for (int j = 0; j < 16; ++j)
    if (start + j < seq) v[j] = keys[(start + j) * dim + col];
  packed[blockIdx.y * rank + col] = v;
}

// Eight waves share a 128 by 128 output tile. Scores read token-major Q
// and write head-major scores. Values reverse that layout after softmax.
// All heads read the same keys, so a chunk shorter than a tile is Flat: its
// rows are every (token, head) pair in packed order instead of one head's tokens.
template<bool Score, bool Flat>
__global__ void attention_wmma(const h16* __restrict__ p, const h16* __restrict__ k,
                               float* __restrict__ out, int tokens, int heads, int width, int tiles,
                               int start, int stop, int prefix) {
  __shared__ h16 panel[256];
  const int tid = threadIdx.x, lane = tid & 15, wave = tid / 32;
  const int rows = tokens * heads;
  const int h = blockIdx.z, row = start + blockIdx.y * 128, col = blockIdx.x * 128;
  const int m = (wave / 2) * 32, n = (wave % 2) * 64;
  f8 acc[2][4] = {};
  for (int t = 0; t < tiles; ++t) {
    if (tid < 128) {
      const int r = row + tid;
      const int index = Flat ? t * rows + r : Score ? (t * tokens + r) * heads + h : (t * heads + h) * tokens + r;
      panel[tid] = r < stop ? p[index] : h16{};
    } else {
      const int c = col + tid - 128;
      panel[tid] = !Score || c < prefix ? k[t * width + c] : h16{};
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
          if (!Score || c < prefix) out[index * width + c] = acc[i][j][l];
        }
      }
    }
  }
}
}  // namespace

extern "C" int hipengine_hy4_value_wmma(const float* keys, const float* p, float* out, h16* scratch,
                                         int tokens, int heads, int dim, int rank, int seq, hipStream_t stream) {
  const int rows = tokens * heads, tiles = (seq + 15) / 16;
  h16* latent = scratch + rows * tiles;
  pack_rows<<<(rows * tiles + 255) / 256, 256, 0, stream>>>(p, scratch, rows, seq, tiles);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  pack_latents<<<dim3((rank + 127) / 128, tiles), 128, 0, stream>>>(keys, latent, dim, rank, seq);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  if (tokens < 128)
    attention_wmma<false, true><<<dim3(rank / 128, (rows + 127) / 128), 256, 0, stream>>>(
        scratch, latent, out, tokens, heads, rank, tiles, 0, rows, rank);
  else
    attention_wmma<false, false><<<dim3(rank / 128, (tokens + 127) / 128, heads), 256, 0, stream>>>(
        scratch, latent, out, tokens, heads, rank, tiles, 0, tokens, rank);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_score_wmma(const float* query, const float* keys, float* out, h16* scratch,
                                         int tokens, int heads, int dim, int seq, int start, int count,
                                         int prefix, hipStream_t stream) {
  const int rows = tokens * heads, tiles = dim / 16;
  h16* packed_keys = scratch + rows * tiles;
  // The first causal rectangle packs both operands for the entire chunk.
  if (start == 0) {
    pack_rows<<<(rows * tiles + 255) / 256, 256, 0, stream>>>(query, scratch, rows, dim, tiles);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    pack_rows<<<(seq * tiles + 255) / 256, 256, 0, stream>>>(keys, packed_keys, seq, dim, tiles);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  if (tokens < 128 && count == tokens)
    attention_wmma<true, true><<<dim3((prefix + 127) / 128, (rows + 127) / 128), 256, 0, stream>>>(
        scratch, packed_keys, out, tokens, heads, seq, tiles, 0, rows, prefix);
  else
    attention_wmma<true, false><<<dim3((prefix + 127) / 128, (count + 127) / 128, heads), 256, 0, stream>>>(
        scratch, packed_keys, out, tokens, heads, seq, tiles, start, start + count, prefix);
  return hipGetLastError();
}
