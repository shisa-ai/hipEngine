// Hy4 prefill: P[head, token, position] times the latent prefix of K[position, dim].
// Pack positions in groups of 16 so each WMMA operand is one contiguous vector.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));

__global__ void pack_probabilities(const float* __restrict__ p, h16* __restrict__ packed,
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

// Each block computes 128 tokens by 128 latent columns. The eight waves
// share the packed vectors across four row groups and two column groups.
__global__ void value_wmma(const h16* __restrict__ p, const h16* __restrict__ k,
                           float* __restrict__ out, int tokens, int heads, int rank, int tiles) {
  __shared__ h16 panel[256];
  const int tid = threadIdx.x, lane = tid & 15, wave = tid / 32;
  const int h = blockIdx.z, row = blockIdx.y * 128, col = blockIdx.x * 128;
  const int m = (wave / 2) * 32, n = (wave % 2) * 64;
  f8 acc[2][4] = {};
  for (int t = 0; t < tiles; ++t) {
    if (tid < 128) {
      panel[tid] = row + tid < tokens ? p[(t * heads + h) * tokens + row + tid] : h16{};
    } else {
      panel[tid] = k[t * rank + col + tid - 128];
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
      if (r < tokens) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          out[(r * heads + h) * rank + col + n + j * 16 + lane] = acc[i][j][l];
      }
    }
  }
}
}  // namespace

extern "C" int hipengine_hy4_value_wmma(const float* keys, const float* p, float* out, h16* scratch,
                                         int tokens, int heads, int dim, int rank, int seq, hipStream_t stream) {
  const int rows = tokens * heads, tiles = (seq + 15) / 16;
  h16* latent = scratch + rows * tiles;
  pack_probabilities<<<(rows * tiles + 255) / 256, 256, 0, stream>>>(p, scratch, rows, seq, tiles);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  pack_latents<<<dim3((rank + 127) / 128, tiles), 128, 0, stream>>>(keys, latent, dim, rank, seq);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  value_wmma<<<dim3(rank / 128, (tokens + 127) / 128, heads), 256, 0, stream>>>(
      scratch, latent, out, tokens, heads, rank, tiles);
  return hipGetLastError();
}
