#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>

// Grouped expert projection on Q4_K weights with exact int8 weights and
// three-plane int8 activations (gfx11-family WMMA, wave32).
//
// Activations are split into P int8 planes per 32-element block:
//   x ~= sum_p da_p * q_p,  residual about 127^-P of the block maximum,
// so that with the Q4_K weight of sub-block j, w = (d*scale_j)*q - (dmin*min_j),
//   sum_k w*x = sum_j [ (d*scale_j) * sum_p da_p * acc_p  -  (dmin*min_j) * S_j ]
// where acc_p is the int32 WMMA accumulator of the nibbles against plane p and
// S_j is the float sum of x over sub-block j. The int32 inner sums come from
// __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32; weights are never requantized.
//
// Wave32 WMMA layout (measured, see
// benchmarks/results/2026-11-26-gfx1151-hy4-performance-profile-baseline.json):
//   C[lane][s] = sum_k A[a(lane,s)][k] * B[lane][k],  k in 0..15,
//   a(lane,s) = 2*s for lanes 0-15 and 17 + 2*s for lanes 16-31.
// A holds the weights: lanes 2s and 17+2s carry one output column each. B holds
// the activations: the lane is an activation row. One wavefront serves two
// 16-row expert tiles (lanes 0-15 and 16-31) over 16 output columns; one
// instruction covers 32 rows x 8 columns x 16 K.
//
// The K loop takes two sub-blocks per step. Steps start at an even sub-block,
// so both share one 32-byte nibble group: the even sub-block is its low nibble
// plane and the odd sub-block its high plane.

typedef int __attribute__((vector_size(4 * sizeof(int)))) i32x4;
typedef int __attribute__((vector_size(8 * sizeof(int)))) i32x8;
typedef float __attribute__((ext_vector_type(4))) f32x4;

__device__ __inline__ i32x4 load_i8x16(const void* p) {
  const int* v = static_cast<const int*>(p);
  return i32x4{v[0], v[1], v[2], v[3]};
}

__device__ __inline__ i32x8 wmma_i8(i32x4 a, i32x4 b, i32x8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

__device__ __inline__ float f16lo(i32x4 v) {
  const uint16_t bits = static_cast<uint16_t>(v[0] & 0xFFFF);
  _Float16 h;
  memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

__device__ __inline__ float f16hi(i32x4 v) {
  const uint16_t bits = static_cast<uint16_t>(static_cast<unsigned>(v[0]) >> 16);
  _Float16 h;
  memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

__device__ __inline__ int byte_at(i32x4 v, int i) {
  return (v[i >> 2] >> (8 * (i & 3))) & 0xFF;
}

// hdr = [d (2 B)][dmin (2 B)][scales and mins (12 B)] of a Q4_K super-block.
__device__ __inline__ void scale_min_k4(int j, i32x4 hdr, int& d, int& m) {
  if (j < 4) {
    d = byte_at(hdr, 4 + j) & 63;
    m = byte_at(hdr, 8 + j) & 63;
  } else {
    d = (byte_at(hdr, 8 + j) & 0xF) | ((byte_at(hdr, j) >> 6) << 4);
    m = (byte_at(hdr, 8 + j) >> 4) | ((byte_at(hdr, 4 + j) >> 6) << 4);
  }
}

// ---------------------------------------------------------------------------
// Staging: one thread per (row, 32-element block). Gathers the source row
// through row_map (compact row -> source row); a zero rowmask yields zero
// planes and scales. Layout: planes [plane][block][row][32],
// da [row][block][plane], xsum [row][block].
// ---------------------------------------------------------------------------
template <bool SharedScale>
__global__ void hy4_expert_stage_i8_kernel(const float* __restrict__ x, const int* __restrict__ row_map,
                                            const int* __restrict__ rowmask, const int* __restrict__ col_map,
                                            int8_t* __restrict__ planes, float* __restrict__ da,
                                            float* __restrict__ xsum, int k, int pitch, int nb, int planes_n) {
  const int row = blockIdx.x;
  const int b = blockIdx.y * blockDim.x + threadIdx.x;
  if (b >= nb) return;
  const int64_t rows = gridDim.x;
  const int64_t plane_stride = rows * nb * 32;
  float work[32];
  if (rowmask[row]) {
    // source row `row_map[row]` at pitch `pitch` elements, column offset `col_map[row]`
    const int64_t src_row = row_map ? row_map[row] : row;
    const float* src = x + src_row * (int64_t)pitch + (col_map ? col_map[row] : 0) + (int64_t)b * 32;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const f32x4 v = *reinterpret_cast<const f32x4*>(src + 4 * i);
      work[4 * i + 0] = v[0];
      work[4 * i + 1] = v[1];
      work[4 * i + 2] = v[2];
      work[4 * i + 3] = v[3];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 32; ++i) work[i] = 0.f;
  }
  if constexpr (SharedScale) {
    // A balanced base-256 encoding: all three digits are signed int8.
    constexpr int cap = 127 * 65536;
    float peak = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) peak = fmaxf(peak, fabsf(work[i]));
    const float d = peak / cap, inv = d > 0.f ? 1.f / d : 0.f;
    da[row * (int64_t)nb + b] = d;
    int8_t digits[3][32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int v = max(-cap, min(cap, __float2int_rn(isfinite(inv) ? work[i] * inv : work[i] / d)));
      const int lo = ((v + 128) & 255) - 128, rest = (v - lo) / 256;
      const int mid = ((rest + 128) & 255) - 128;
      digits[0][i] = lo;
      digits[1][i] = mid;
      digits[2][i] = (rest - mid) / 256;
    }
#pragma unroll
    for (int p = 0; p < 3; ++p) memcpy(planes + p * plane_stride + ((int64_t)b * rows + row) * 32, digits[p], 32);
    return;
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) s += work[i];
  xsum[row * (int64_t)nb + b] = s;
#pragma unroll 1
  for (int p = 0; p < planes_n; ++p) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(work[i]));
    const float d = amax > 0.f ? amax / 127.f : 0.f;
    da[(row * (int64_t)nb + b) * planes_n + p] = d;
    int8_t q[32];
    if (d > 0.f) {
      const float inv = 1.f / d;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        int v = __float2int_rn(work[i] * inv);
        v = max(-127, min(127, v));
        q[i] = static_cast<int8_t>(v);
        work[i] = fmaf(-static_cast<float>(v), d, work[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) q[i] = 0;
    }
    int8_t* dst = planes + p * plane_stride + ((int64_t)b * rows + row) * 32;
    memcpy(dst, q, 32);
  }
}

// ---------------------------------------------------------------------------
// Grouped GEMM. Tiles are 16 compact rows of one expert (or head), served in
// pairs: lanes 0-15 are the rows of tile 2*y and lanes 16-31 of tile 2*y+1.
// Weights are Q4_K (Q8 = false) or raw Q8_0 (Q8 = true: d * q per 32-element
// block, no minimum term). With out_row, the output row of compact row r is
// out_row[r] (negative rows are skipped); without it, compact rows map to
// themselves.
// ---------------------------------------------------------------------------
template <int P, bool Q8, bool Panel, bool PerHead, bool Sliced = false, bool SharedScale = false,
          bool RowsFirst = false>
__global__ __launch_bounds__(32) void hy4_expert_gemm_i8_kernel(
    const int8_t* __restrict__ planes, const float* __restrict__ da, const float* __restrict__ xsum,
    const uint8_t* __restrict__ qweight, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_row0, const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ out_row, float* __restrict__ out, int rows, int n, int k, int begin = 0, int end = 0) {
  const int lane = threadIdx.x;
  const int column = RowsFirst ? blockIdx.y : blockIdx.x, pair = RowsFirst ? blockIdx.x : blockIdx.y;
  const int r = lane & 15;
  const int nb = k >> 5;
  const int tile = pair * 2 + (lane >> 4);
  const int expert = tile_expert[tile];
  const int srow = tile_row0[tile] + r;
  const bool row_ok = r < tile_cnt[tile];
  const int64_t plane_stride = (int64_t)nb * rows * 32;
  const int64_t row_bytes = Q8 ? static_cast<int64_t>(nb) * 34 : static_cast<int64_t>(nb >> 3) * 144;
  const int64_t expert_bytes = row_bytes * n;
  const int cbase = column * 16;

  // A side: lanes 2s (lower half) and 17+2s (upper half) hold weight column
  // cbase + s of their half's expert.
  const bool a_low = (lane & 1) == 0 && lane < 16;
  const bool a_high = (lane & 1) == 1 && lane >= 17;
  const int a_s = a_low ? (lane >> 1) : (a_high ? ((lane - 17) >> 1) : 0);
  const int a_expert = tile_expert[pair * 2 + (a_low ? 0 : 1)];

  float sum[2][8];
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      sum[c][s] = 0.f;
      if constexpr (Sliced) {
        // Ordered launches carry the FP32 accumulator through the output buffer.
        if (begin && row_ok) sum[c][s] = out[(int64_t)srow * n + cbase + c * 8 + s];
      }
    }

  const int8_t* brow[P];
#pragma unroll
  for (int p = 0; p < P; ++p) brow[p] = planes + p * plane_stride + (int64_t)srow * 32;
  static_assert(!SharedScale || (P == 3 && Q8 && Panel && !PerHead));
  const float* darow = da + srow * (int64_t)nb * (SharedScale ? 1 : P);
  const float* xsrow = Q8 ? nullptr : xsum + srow * (int64_t)nb;  // Q8_0 has no minimum term
  const uint8_t* wbase[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int col = cbase + c * 8 + a_s;
    if constexpr (Panel) {
      // Each head owns whole panels; the two half-waves can address different heads.
      wbase[c] = qweight + (PerHead ? a_expert * expert_bytes : 0) + (int64_t)column * nb * 544;
    } else {
      wbase[c] = qweight + a_expert * expert_bytes + static_cast<int64_t>(col < n ? col : 0) * row_bytes;
    }
  }
  const i32x4 mask = i32x4{0x0F0F0F0Fu, 0x0F0F0F0Fu, 0x0F0F0F0Fu, 0x0F0F0F0Fu};

  for (int b0 = Sliced ? begin : 0; b0 < (Sliced ? end : nb); b0 += 2) {
    i32x4 bfrag[2][P][2];
    float dpar[2][P], xs[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const int8_t* src = brow[p] + (int64_t)(b0 + j) * rows * 32;
        bfrag[j][p][0] = load_i8x16(src);
        bfrag[j][p][1] = load_i8x16(src + 16);
        const float dp = SharedScale ? darow[b0 + j] : darow[(b0 + j) * P + p];
        dpar[j][p] = row_ok ? dp : 0.f;
      }
      if constexpr (!Q8) xs[j] = xsrow[b0 + j];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float scol0, ccol0, scol1, ccol1;
      i32x4 wj[2][2];
      if constexpr (Panel) {
        const int col = c * 8 + a_s;
        const uint8_t* wb = wbase[c] + (int64_t)b0 * 512;
        const auto* scales = reinterpret_cast<const _Float16*>(wbase[c] + (int64_t)nb * 512) + b0 * 16;
        scol0 = (float)scales[col];
        scol1 = (float)scales[16 + col];
        ccol0 = ccol1 = 0.f;
        wj[0][0] = load_i8x16(wb + col * 16);
        wj[0][1] = load_i8x16(wb + 256 + col * 16);
        wj[1][0] = load_i8x16(wb + 512 + col * 16);
        wj[1][1] = load_i8x16(wb + 512 + 256 + col * 16);
      } else if constexpr (Q8) {
        // Q8_0: [d fp16][32 int8] per block; the two sub-blocks are 34 bytes apart
        const uint8_t* wb0 = wbase[c] + static_cast<int64_t>(b0) * 34;
        const uint8_t* wb1 = wb0 + 34;
        const i32x4 h0 = load_i8x16(wb0), h1 = load_i8x16(wb1);
        scol0 = f16lo(h0);
        scol1 = f16lo(h1);
        ccol0 = 0.f;
        ccol1 = 0.f;
        wj[0][0] = load_i8x16(wb0 + 2);
        wj[0][1] = load_i8x16(wb0 + 18);
        wj[1][0] = load_i8x16(wb1 + 2);
        wj[1][1] = load_i8x16(wb1 + 18);
      } else {
        // Both sub-blocks of the step lie in one Q4_K super-block: one header,
        // and one shared 32-byte nibble group (even sub-block: low nibble plane,
        // odd: high plane; values 0-15 in the first 16 bytes, 16-31 in the next).
        const int64_t sb = static_cast<int64_t>(b0 >> 3) * 144;
        const i32x4 hdr = load_i8x16(wbase[c] + sb);
        const float d = f16lo(hdr);
        const float dmin = f16hi(hdr);
        int sc0, mn0, sc1, mn1;
        scale_min_k4(b0 & 7, hdr, sc0, mn0);
        scale_min_k4((b0 + 1) & 7, hdr, sc1, mn1);
        scol0 = d * static_cast<float>(sc0);
        ccol0 = dmin * static_cast<float>(mn0);
        scol1 = d * static_cast<float>(sc1);
        ccol1 = dmin * static_cast<float>(mn1);
        const uint8_t* nbp = wbase[c] + sb + 16 + ((b0 >> 1) & 3) * 32;
        const i32x4 r0 = load_i8x16(nbp), r1 = load_i8x16(nbp + 16);
        wj[0][0] = r0 & mask;
        wj[0][1] = r1 & mask;
        wj[1][0] = (r0 >> 4) & mask;
        wj[1][1] = (r1 >> 4) & mask;
      }
      // the 8 output columns' scales, broadcast from the A-side lanes
      float sv[2][8], cv[2][8];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int src_lane = 2 * s + (lane < 16 ? 0 : 17);
        sv[0][s] = __shfl(scol0, src_lane);
        cv[0][s] = __shfl(ccol0, src_lane);
        sv[1][s] = __shfl(scol1, src_lane);
        cv[1][s] = __shfl(ccol1, src_lane);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        i32x8 acc[P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
          acc[p] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
          acc[p] = wmma_i8(wj[j][0], bfrag[j][p][0], acc[p]);
          acc[p] = wmma_i8(wj[j][1], bfrag[j][p][1], acc[p]);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          if constexpr (SharedScale) {
            // The low two dot products fit in int32: 32 * 128^2 * 257.
            const int low = acc[1][s] * 256 + acc[0][s];
            const float dot = fmaf(static_cast<float>(acc[2][s]), 65536.f, static_cast<float>(low));
            sum[c][s] = fmaf(sv[j][s], dpar[j][0] * dot, sum[c][s]);
          } else {
            float t = dpar[j][0] * static_cast<float>(acc[0][s]);
#pragma unroll
            for (int p = 1; p < P; ++p) t = fmaf(dpar[j][p], static_cast<float>(acc[p][s]), t);
            sum[c][s] = fmaf(sv[j][s], t, fmaf(-cv[j][s], xs[j], sum[c][s]));
          }
        }
      }
    }
  }
  if (!row_ok) return;
  const int orow = out_row ? out_row[srow] : srow;
  if (orow < 0) return;
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int col = cbase + c * 8 + s;
      if (col < n) out[static_cast<int64_t>(orow) * n + col] = sum[c][s];
    }
}

namespace {
template <int P, bool Q8, bool Panel, bool PerHead>
int launch_gemm(const int8_t* planes, const float* da, const float* xsum, const uint8_t* qweight,
                const int32_t* tile_expert, const int32_t* tile_row0, const int32_t* tile_cnt,
                const int32_t* out_row, float* out, int rows, int n, int k, int tiles, hipStream_t stream) {
  const dim3 block(32);
  if constexpr (Panel && !PerHead) {
    // A matrix larger than the 32 MB last-level cache would be read from DRAM
    // again for every 32 rows. All rows of a panel run together instead, 256 at
    // a time so that their activations stay cached too.
    if (static_cast<int64_t>(n) * k > (int64_t{32} << 20)) {
      for (int first = 0; first < tiles; first += 16) {
        const int count = tiles - first < 16 ? tiles - first : 16;
        hipLaunchKernelGGL((hy4_expert_gemm_i8_kernel<P, Q8, Panel, PerHead, false, false, true>),
                           dim3(count / 2, n / 16), block, 0, stream, planes, da, xsum, qweight, tile_expert + first,
                           tile_row0 + first, tile_cnt + first, out_row, out, rows, n, k, 0, 0);
        const auto status = hipGetLastError();
        if (status != hipSuccess) return static_cast<int>(status);
      }
      return 0;
    }
  }
  const dim3 grid(static_cast<unsigned>((n + 15) / 16), static_cast<unsigned>(tiles / 2));
  hipLaunchKernelGGL((hy4_expert_gemm_i8_kernel<P, Q8, Panel, PerHead>), grid, block, 0, stream, planes, da, xsum, qweight, tile_expert,
                     tile_row0, tile_cnt, out_row, out, rows, n, k);
  return static_cast<int>(hipGetLastError());
}

template <bool Q8, bool Panel = false, bool PerHead = false>
int gemm_entry(const int8_t* planes, const float* da, const float* xsum, const uint8_t* qweight,
               const int32_t* tile_expert, const int32_t* tile_row0, const int32_t* tile_cnt, const int32_t* out_row,
               float* out, int rows, int n, int k, int tiles, int planes_n, hipStream_t stream) {
  if (!planes || !da || !qweight || !tile_expert || !tile_row0 || !tile_cnt || !out || rows <= 0 || n <= 0 ||
      k <= 0 || (k & 63) || tiles <= 0 || (tiles & 1) || (planes_n != 2 && planes_n != 3 && !(Q8 && Panel && planes_n == 1)) ||
      (!Q8 && !xsum) || (Panel && (n & 15))) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if constexpr (Q8 && Panel) {
    if (planes_n == 1) {
      return launch_gemm<1, Q8, Panel, PerHead>(planes, da, nullptr, qweight, tile_expert, tile_row0,
                                                tile_cnt, out_row, out, rows, n, k, tiles, stream);
    }
  }
  if (planes_n == 3) {
    return launch_gemm<3, Q8, Panel, PerHead>(planes, da, xsum, qweight, tile_expert, tile_row0, tile_cnt, out_row, out, rows, n, k, tiles, stream);
  }
  return launch_gemm<2, Q8, Panel, PerHead>(planes, da, xsum, qweight, tile_expert, tile_row0, tile_cnt, out_row, out, rows, n, k, tiles, stream);
}
}  // namespace

extern "C" int hipengine_hy4_expert_stage_i8(const float* x, const int* row_map, const int* rowmask,
                                             const int* col_map, int8_t* planes, float* da, float* xsum, int rows,
                                             int k, int pitch, int planes_n, hipStream_t stream) {
  if (!x || !rowmask || !planes || !da || !xsum || rows <= 0 || k <= 0 || (k & 31) || pitch < k || planes_n < 1 ||
      planes_n > 3) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int nb = k >> 5;
  const dim3 block(64);
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>((nb + 63) / 64));
  hipLaunchKernelGGL((hy4_expert_stage_i8_kernel<false>), grid, block, 0, stream, x, row_map, rowmask, col_map, planes, da, xsum, k,
                     pitch, nb, planes_n);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_hy4_dense_stage_shared_scale(const float* x, const int* row_map, const int* rowmask,
    const int* col_map, int8_t* planes, float* da, float*, int rows, int k, int pitch, int planes_n, hipStream_t stream) {
  if (!x || row_map || !rowmask || col_map || !planes || !da || rows <= 0 || k <= 0 || (k & 31) ||
      pitch != k || planes_n != 3) return hipErrorInvalidValue;
  const int nb = k / 32;
  hipLaunchKernelGGL((hy4_expert_stage_i8_kernel<true>), dim3(rows, (nb + 63) / 64), dim3(64), 0, stream,
                     x, nullptr, rowmask, nullptr, planes, da, nullptr, k, k, nb, 3);
  return hipGetLastError();
}

extern "C" int hipengine_hy4_expert_gemm_q4k_i8(const int8_t* planes, const float* da, const float* xsum,
                                                const uint8_t* qweight, const int32_t* tile_expert,
                                                const int32_t* tile_row0, const int32_t* tile_cnt,
                                                const int32_t* out_row, float* out, int rows, int n, int k, int tiles,
                                                int planes_n, hipStream_t stream) {
  return gemm_entry<false>(planes, da, xsum, qweight, tile_expert, tile_row0, tile_cnt, out_row, out, rows, n, k, tiles,
                           planes_n, stream);
}

// Q8_0 weights have no minimum term, so there is no block-sum operand.
extern "C" int hipengine_hy4_expert_gemm_q8_i8(const int8_t* planes, const float* da, const uint8_t* qweight,
                                               const int32_t* tile_expert, const int32_t* tile_row0,
                                               const int32_t* tile_cnt, const int32_t* out_row, float* out, int rows,
                                               int n, int k, int tiles, int planes_n, hipStream_t stream) {
  return gemm_entry<true>(planes, da, nullptr, qweight, tile_expert, tile_row0, tile_cnt, out_row, out, rows, n, k, tiles,
                          planes_n, stream);
}

extern "C" int hipengine_hy4_dense_panel_q8_i8(const int8_t* planes, const float* da, const uint8_t* weights,
    const int32_t* te, const int32_t* tr, const int32_t* tc, const int32_t* map, float* out,
    int rows, int n, int k, int tiles, int planes_n, hipStream_t stream) {
  return gemm_entry<true, true>(planes, da, nullptr, weights, te, tr, tc, map, out, rows, n, k, tiles, planes_n, stream);
}

template <bool Sliced, bool SharedScale>
static int dense_panel_identity(const int8_t* planes, const float* da, const uint8_t* weights,
    const int32_t* te, const int32_t* tr, const int32_t* tc, const int32_t* map, float* out,
    int rows, int n, int k, int tiles, int planes_n, hipStream_t stream) {
  if (!planes || !da || !weights || !te || !tr || !tc || !out || map || rows <= 0 || n <= 0 || (n & 15) ||
      k <= 0 || (k & 63) || tiles <= 0 || (tiles & 1) || planes_n != 3) return static_cast<int>(hipErrorInvalidValue);
  if constexpr (SharedScale) {
    if ((rows & 31) || tiles != rows / 16) return hipErrorInvalidValue;
  }
  const dim3 grid(static_cast<unsigned>(n / 16), static_cast<unsigned>(tiles / 2));
  if constexpr (!Sliced) {
    hipLaunchKernelGGL((hy4_expert_gemm_i8_kernel<3, true, true, false, false, SharedScale>), grid, dim3(32), 0, stream,
                       planes, da, nullptr, weights, te, tr, tc, nullptr, out, rows, n, k);
    return hipGetLastError();
  }
  constexpr int slice_blocks = 2048 / 32;
  const int nb = k / 32;
  for (int begin = 0; begin < nb; begin += slice_blocks) {
    const int end = begin + slice_blocks < nb ? begin + slice_blocks : nb;
    hipLaunchKernelGGL((hy4_expert_gemm_i8_kernel<3, true, true, false, true, SharedScale>), grid, dim3(32), 0, stream,
                       planes, da, nullptr, weights, te, tr, tc, nullptr, out, rows, n, k, begin, end);
    const auto status = hipGetLastError();
    if (status != hipSuccess) return static_cast<int>(status);
  }
  return 0;
}

extern "C" int hipengine_hy4_dense_panel_q8_i8_sliced(const int8_t* planes, const float* da, const uint8_t* weights,
    const int32_t* te, const int32_t* tr, const int32_t* tc, const int32_t* map, float* out,
    int rows, int n, int k, int tiles, int planes_n, hipStream_t stream) {
  return dense_panel_identity<true, false>(planes, da, weights, te, tr, tc, map, out, rows, n, k, tiles, planes_n, stream);
}

extern "C" int hipengine_hy4_dense_panel_q8_shared_scale(const int8_t* planes, const float* da, const uint8_t* weights,
    const int32_t* te, const int32_t* tr, const int32_t* tc, const int32_t* map, float* out,
    int rows, int n, int k, int tiles, int planes_n, hipStream_t stream) {
  return dense_panel_identity<false, true>(planes, da, weights, te, tr, tc, map, out, rows, n, k, tiles, planes_n, stream);
}

extern "C" int hipengine_hy4_dense_panel_q8_shared_scale_sliced(const int8_t* planes, const float* da, const uint8_t* weights,
    const int32_t* te, const int32_t* tr, const int32_t* tc, const int32_t* map, float* out,
    int rows, int n, int k, int tiles, int planes_n, hipStream_t stream) {
  return dense_panel_identity<true, true>(planes, da, weights, te, tr, tc, map, out, rows, n, k, tiles, planes_n, stream);
}

extern "C" int hipengine_hy4_head_panel_q8_i8(const int8_t* planes, const float* da, const uint8_t* weights,
    const int32_t* te, const int32_t* tr, const int32_t* tc, const int32_t* map, float* out,
    int rows, int n, int k, int tiles, int planes_n, hipStream_t stream) {
  return gemm_entry<true, true, true>(planes, da, nullptr, weights, te, tr, tc, map, out, rows, n, k, tiles, planes_n, stream);
}

// Q8 panels consume independent half waves; Q4_K uses whole 32-input groups.
// Codes precede scales so both half-wave reads are 16-byte aligned.
template <int Group>
__global__ void hy4_decode_stage(const float* x, int8_t* codes, float* scales, int nb) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / Group >= nb) return;
  const float v = x[i];
  float peak = fabsf(v);
#pragma unroll
  for (int d = Group / 2; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d));
  const float scale = peak / 127.f;
  const float inv = scale > 0.f ? 1.f / scale : 0.f;
  codes[i] = max(-127, min(127, __float2int_rn(isfinite(inv) ? v * inv : v / scale)));
  if (i % Group == 0) scales[i / Group] = scale;
}

// Each half wave consumes a complete 144-byte superblock in two 64-byte
// nibble loads plus its header. Each lane handles two groups of eight codes.
__device__ __forceinline__ float hy4_q4_dot(const int2* codes, const float* scales, const i32x4* w, int row) {
  const int lane = threadIdx.x & 31, pair = (lane & 15) / 4, part = lane & 3;
  float sum = 0.f;
#pragma unroll
  for (int b = lane / 16; b < 6; b += 2) {
    const i32x4 hdr = w[b * 9];
    const int2 packed = reinterpret_cast<const int2*>(w + b * 9 + 1)[lane & 15];
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int j = pair * 2 + side;
      const int index = row * 48 + b * 8 + j;
      const int2 x = codes[index * 4 + part];
      const int u = (packed.x >> (4 * side)) & 0x0f0f0f0f;
      const int v = (packed.y >> (4 * side)) & 0x0f0f0f0f;
      int dot = __builtin_amdgcn_sudot4(true, u, true, x.x, 0, false);
      dot = __builtin_amdgcn_sudot4(true, v, true, x.y, dot, false);
      int sx = __builtin_amdgcn_sudot4(true, 0x01010101, true, x.x, 0, false);
      sx = __builtin_amdgcn_sudot4(true, 0x01010101, true, x.y, sx, false);
      int d, m;
      scale_min_k4(j, hdr, d, m);
      sum += scales[index] * (f16lo(hdr) * (d * dot) - f16hi(hdr) * (m * sx));
    }
  }
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) sum += __shfl_down(sum, offset);
  return sum;
}

template <bool Fused>
__global__ void hy4_decode_q4(const int2* codes, const float* scales, const int64_t* ids,
                              const i32x4* weights, float* out, int rows, int experts, int n,
                              const i32x4* up, float limit) {
  const int route = blockIdx.y, col = blockIdx.x * 4 + threadIdx.x / 32;
  const int64_t expert = ids[route];
  if (col >= n || expert < 0 || expert >= experts) return;
  const int row = rows == 1 ? 0 : route;
  const int64_t offset = (expert * n + col) * 54;
  float g = hy4_q4_dot(codes, scales, weights + offset, row);
  if constexpr (Fused) {
    float u = hy4_q4_dot(codes, scales, up + offset, row);
    if (limit != 0.f) {
      g = fminf(g, limit);
      u = fminf(fmaxf(u, -limit), limit);
    }
    const float z = expf(-fabsf(g));
    const float sigmoid = g >= 0.f ? 1.f / (1.f + z) : z / (1.f + z);
    g = (g * sigmoid) * u;
  }
  if (!(threadIdx.x & 31)) out[(int64_t)route * n + col] = g;
}

extern "C" int hipengine_hy4_decode_q4(const float* x, const int64_t* ids, const i32x4* w, float* out,
                                      int8_t* scratch, int rows, int routes, int experts, int n,
                                      const i32x4* up, float limit, hipStream_t stream) {
  if (!x || !ids || !w || !out || !scratch || routes <= 0 || routes > 65535 || (rows != 1 && rows != routes)
      || experts <= 0 || n <= 0) return hipErrorInvalidValue;
  float* scales = reinterpret_cast<float*>(scratch + rows * 1536);
  hy4_decode_stage<32><<<rows * 12, 128, 0, stream>>>(x, scratch, scales, rows * 48);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const dim3 grid((n - 1) / 4 + 1, routes);
  const int2* codes = reinterpret_cast<const int2*>(scratch);
  if (up) hy4_decode_q4<true><<<grid, 128, 0, stream>>>(codes, scales, ids, w, out, rows, experts, n, up, limit);
  else hy4_decode_q4<false><<<grid, 128, 0, stream>>>(codes, scales, ids, w, out, rows, experts, n, nullptr, 0.f);
  return hipGetLastError();
}

__global__ void hy4_decode_panel(const i32x4* codes, const float* scales, const uint8_t* panels,
                                 float* out, int nb, int split, const uint8_t* second, float* other) {
  int index = blockIdx.x;
  if (index >= split) {
    index -= split;
    panels = second;
    out = other;
  }
  // One block per panel. Each half-wave reads 16 bytes from each of 16 columns.
  __shared__ float partial[8][16];
  const int wave = threadIdx.x / 32, col = threadIdx.x & 15, side = (threadIdx.x >> 4) & 1;
  const uint8_t* panel = panels + (int64_t)index * nb * 544;
  float sum = 0.f;
#pragma unroll 4
  for (int b = wave; b < nb; b += 8) {
    const uint8_t* p = panel + b * 512;
    const i32x4 w = reinterpret_cast<const i32x4*>(p)[threadIdx.x & 31];
    const i32x4 x = codes[2 * b + side];
    const float scale = scales[2 * b + side] * (float)reinterpret_cast<const _Float16*>(panel + nb * 512)[b * 16 + col];
    int dot = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) dot = __builtin_amdgcn_sudot4(true, w[j], true, x[j], dot, false);
    sum += scale * dot;
  }
  sum += __shfl_xor(sum, 16);
  if (!side) partial[wave][col] = sum;
  __syncthreads();
  if (threadIdx.x < 16) {
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i][col];
    out[index * 16 + col] = total;
  }
}

extern "C" int hipengine_hy4_decode_panel_q8(const float* x, const uint8_t* panels, int8_t* scratch,
                                             float* out, int n, int k, const uint8_t* second, float* other,
                                             int m, hipStream_t stream) {
  if (!x || !panels || !scratch || !out || n <= 0 || n % 16 || k <= 0 || k % 64 || k / 32 > 65535 ||
      m < 0 || m % 16 || (m && (!second || !other)))
    return hipErrorInvalidValue;
  float* scales = reinterpret_cast<float*>(scratch + k);
  hy4_decode_stage<16><<<(k + 127) / 128, 128, 0, stream>>>(x, scratch, scales, k / 16);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  hy4_decode_panel<<<n / 16 + m / 16, 256, 0, stream>>>(reinterpret_cast<const i32x4*>(scratch), scales,
                                                       panels, out, k / 32, n / 16, second, other);
  return hipGetLastError();
}

// hy4_decode_panel for R activation rows: each weight is read once for all of them.
// With per_head > 0, that many consecutive panels belong to one head and every
// row carries one activation vector per head.
template <int R>
__global__ void hy4_decode_panel_rows(const i32x4* codes, const float* scales, const uint8_t* panels, float* out,
                                      int nb, int split, const uint8_t* second, float* other, int n, int m,
                                      int per_head) {
  int index = blockIdx.x, width = n;
  if (index >= split) {
    index -= split;
    panels = second;
    out = other;
    width = m;
  }
  const int stride = per_head ? split / per_head * 2 * nb : 2 * nb, first = per_head ? index / per_head * 2 * nb : 0;
  __shared__ float partial[R][8][16];
  const int wave = threadIdx.x / 32, col = threadIdx.x & 15, side = (threadIdx.x >> 4) & 1;
  const uint8_t* panel = panels + (int64_t)index * nb * 544;
  float sum[R] = {};
  for (int b = wave; b < nb; b += 8) {
    const i32x4 w = reinterpret_cast<const i32x4*>(panel + b * 512)[threadIdx.x & 31];
    const float d = (float)reinterpret_cast<const _Float16*>(panel + nb * 512)[b * 16 + col];
    i32x4 x[R];
    float s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int at = r * stride + first + 2 * b + side;
      x[r] = codes[at];
      s[r] = scales[at];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dot = __builtin_amdgcn_sudot4(true, w[j], true, x[r][j], dot, false);
      sum[r] += s[r] * d * dot;
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    sum[r] += __shfl_xor(sum[r], 16);
    if (!side) partial[r][wave][col] = sum[r];
  }
  __syncthreads();
  const int r = threadIdx.x / 16;
  if (r < R) {  // R <= 8 fits the block's 16 groups of 16.
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[r][i][col];
    out[(int64_t)r * width + index * 16 + col] = total;
  }
}

extern "C" int hipengine_hy4_decode_panel_q8_rows(const float* x, const uint8_t* panels, int8_t* scratch, float* out,
                                                  int rows, int n, int k, const uint8_t* second, float* other, int m,
                                                  hipStream_t stream) {
  if (!x || !panels || !scratch || !out || rows < 2 || rows > 8 || n <= 0 || n % 16 || k <= 0 || k % 64 ||
      k / 32 > 65535 || m < 0 || m % 16 || (m && (!second || !other)))
    return hipErrorInvalidValue;
  float* scales = reinterpret_cast<float*>(scratch + (int64_t)rows * k);
  hy4_decode_stage<16><<<(rows * k + 127) / 128, 128, 0, stream>>>(x, scratch, scales, rows * (k / 16));
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const i32x4* codes = reinterpret_cast<const i32x4*>(scratch);
  switch (rows) {
#define ROWS(R) \
  case R: \
    hy4_decode_panel_rows<R><<<n / 16 + m / 16, 256, 0, stream>>>(codes, scales, panels, out, k / 32, n / 16, second, \
                                                                  other, n, m, 0); \
    break;
    ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
#undef ROWS
  }
  return hipGetLastError();
}

// out[r, h] = w[h] @ x[r, h] for a head-major panel matrix [heads, n, k].
extern "C" int hipengine_hy4_decode_heads_q8_rows(const float* x, const uint8_t* panels, int8_t* scratch, float* out,
                                                  int rows, int heads, int n, int k, hipStream_t stream) {
  if (!x || !panels || !scratch || !out || rows < 1 || rows > 8 || heads <= 0 || heads > 1024 || n <= 0 || n % 16 ||
      n > 65535 || k <= 0 || k % 64 || k > 65535)
    return hipErrorInvalidValue;
  const int64_t values = (int64_t)rows * heads * k;
  float* scales = reinterpret_cast<float*>(scratch + values);
  hy4_decode_stage<16><<<(values + 127) / 128, 128, 0, stream>>>(x, scratch, scales, values / 16);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const i32x4* codes = reinterpret_cast<const i32x4*>(scratch);
  const int count = heads * (n / 16);
  switch (rows) {
#define ROWS(R) \
  case R: \
    hy4_decode_panel_rows<R><<<count, 256, 0, stream>>>(codes, scales, panels, out, k / 32, count, nullptr, nullptr, \
                                                        heads * n, 0, n / 16); \
    break;
    ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
#undef ROWS
  }
  return hipGetLastError();
}

__global__ void hy4_pack_dense_panel(const uint8_t* src, uint8_t* dst, int nb) {
  const int col = threadIdx.x & 15, half = threadIdx.x >> 4;
  const int panel = blockIdx.x, b = blockIdx.y;
  // Keep the code blocks contiguous and append the 16 scales per block in K order.
  uint8_t* base = dst + (int64_t)panel * nb * 544;
  uint8_t* out = base + b * 512;
  const uint8_t* in = src + ((int64_t)(panel * 16 + col) * nb + b) * 34;
  uint4 codes;
  memcpy(&codes, in + 2 + half * 16, 16);
  reinterpret_cast<uint4*>(out)[half * 16 + col] = codes;
  if (!half) memcpy(base + nb * 512 + b * 32 + 2 * col, in, 2);
}

extern "C" int hipengine_hy4_pack_dense_panel(const uint8_t* src, uint8_t* dst, int n, int k, hipStream_t stream) {
  if (!src || !dst || n <= 0 || (n & 15) || k <= 0 || (k & 63) || k / 32 > 65535) return hipErrorInvalidValue;
  hipLaunchKernelGGL(hy4_pack_dense_panel, dim3(n / 16, k / 32), dim3(32), 0, stream, src, dst, k / 32);
  return hipGetLastError();
}
