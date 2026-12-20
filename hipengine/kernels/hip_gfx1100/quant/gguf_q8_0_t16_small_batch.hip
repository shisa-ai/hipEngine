// Dense Q8_0 T16 small-batch (2-8 token) projections through RDNA3.5 iu8 WMMA.
// The resident T16 tile stores one 32-K block as 16 column scales followed by
// 32 k-rows x 16 int8 columns, so the weights are used directly as signed
// int8 MMA operands.  Activations are split into two residual int8 planes per
// 32-K block; each plane multiplies through the integer wave MMA and is
// rescaled in FP32 by the per-column weight scale and per-row activation
// scale.  Each CTA covers 32 output columns with eight warps splitting K
// (strided blocks) and reducing their partials in shared memory, so a 2-8 row
// verify block reads every weight block once while filling the device.  The
// multi-matrix forms put two or three T16 matrices on one output grid so a
// fused QKV/gate pair or triple shares one launch without extra scratch.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

using half_t = _Float16;

constexpr int Q8_0_QK = 32;
constexpr int T16_COLS = 16;
constexpr int Q8_0_T16_D_OFFSET = 0;
constexpr int Q8_0_T16_Q_OFFSET = Q8_0_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q8_0_T16_BLOCK_BYTES = Q8_0_T16_Q_OFFSET + Q8_0_QK * T16_COLS;
constexpr int ROWS_TILE = 8;
constexpr int ACT_PLANES = 3;
constexpr int ACT_ROW_STRIDE = Q8_0_QK + 8;  // bank-conflict padding
constexpr int W_LDS_STRIDE = T16_COLS + 4;   // 20-byte row stride

typedef int iu8_int32x4 __attribute__((vector_size(4 * sizeof(int))));
typedef int iu8_int32x8 __attribute__((vector_size(8 * sizeof(int))));

__device__ inline float bf16_bits_to_float(uint16_t value) {
  union {
    uint32_t u32;
    float f32;
  } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

__device__ inline uint16_t float_to_bf16_bits(float value) {
  union {
    float f32;
    uint32_t u32;
  } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

__device__ inline float fp16_bits_to_float(uint16_t bits) {
  union {
    uint16_t u16;
    half_t f16;
  } in;
  in.u16 = bits;
  return static_cast<float>(in.f16);
}

template <typename scalar_t>
__device__ inline float scalar_to_float(scalar_t v) {
  return static_cast<float>(v);
}

template <>
__device__ inline float scalar_to_float<uint16_t>(uint16_t v) {
  return bf16_bits_to_float(v);
}

template <typename out_t>
__device__ inline void store_output(out_t* out, int64_t idx, float value) {
  out[idx] = static_cast<out_t>(value);
}

template <>
__device__ inline void store_output<uint16_t>(uint16_t* out, int64_t idx, float value) {
  out[idx] = float_to_bf16_bits(value);
}

__device__ inline const uint8_t* q8_t16_tile_ptr(
    const uint8_t* __restrict__ tiles, int64_t out_tile, int64_t block_idx,
    int64_t blocks_per_row) {
  return tiles + (out_tile * blocks_per_row + block_idx) * Q8_0_T16_BLOCK_BYTES;
}

__device__ inline iu8_int32x4 pack_i8x16(const int8_t* bytes) {
  int32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(bytes + 4 * i);
    words[i] = static_cast<int32_t>(p[0]) |
               (static_cast<int32_t>(p[1]) << 8) |
               (static_cast<int32_t>(p[2]) << 16) |
               (static_cast<int32_t>(p[3]) << 24);
  }
  return iu8_int32x4{words[0], words[1], words[2], words[3]};
}

__device__ inline void load_q8_t16_weight_block(
    const uint8_t* __restrict__ tiles, int64_t slab_base,
    int64_t out_features, int64_t blocks_per_row, int64_t blk, int lane,
    uint4 qrow[2]) {
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int64_t slab = slab_base + s;
    qrow[s] = make_uint4(0, 0, 0, 0);
    if (slab < (out_features / T16_COLS)) {
      const uint8_t* tile = q8_t16_tile_ptr(tiles, slab, blk, blocks_per_row);
      qrow[s] = *reinterpret_cast<const uint4*>(
          tile + Q8_0_T16_Q_OFFSET + lane * T16_COLS);
    }
  }
}

__device__ inline uint16_t load_q8_t16_scale(
    const uint8_t* __restrict__ tiles, int64_t slab, int lane_in_slab,
    int64_t blocks_per_row, int64_t blk, bool col_valid) {
  if (!col_valid) return 0;
  const uint8_t* tile = q8_t16_tile_ptr(tiles, slab, blk, blocks_per_row);
  return static_cast<uint16_t>(tile[lane_in_slab * 2]) |
         (static_cast<uint16_t>(tile[lane_in_slab * 2 + 1]) << 8);
}

template <typename scalar_t>
__device__ inline void load_act_block(
    const scalar_t* __restrict__ x, int rows, int in_features, int64_t blk,
    int lane, float work[8]) {
  const int act_row = lane >> 2;
  const int seg = lane & 3;
  if (act_row < rows) {
    const scalar_t* row_ptr = x + static_cast<int64_t>(act_row) * in_features +
                              blk * Q8_0_QK + seg * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      work[j] = scalar_to_float<scalar_t>(row_ptr[j]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) work[j] = 0.0f;
  }
}

template <typename scalar_t, typename out_t, int WARPS, int MATRICES,
          bool CONCAT_OUT>
__launch_bounds__(WARPS * 32, 1)
__global__ void q8_0_t16_small_batch_iu8_wmma_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    const uint8_t* __restrict__ tiles_c,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    out_t* __restrict__ out_c,
    int rows,
    int in_features,
    int out_features_a,
    int out_features_b,
    int out_features_c) {
  __shared__ int8_t lds_q[WARPS][ACT_PLANES][ROWS_TILE][ACT_ROW_STRIDE];
  __shared__ float lds_da[WARPS][ACT_PLANES][ROWS_TILE];
  __shared__ uint8_t lds_w[WARPS][2][Q8_0_QK][W_LDS_STRIDE];
  __shared__ float lds_red[WARPS][32][ROWS_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int64_t bx = static_cast<int64_t>(blockIdx.x);
  const int64_t blocks_a = (out_features_a + 31) / 32;
  const int64_t blocks_b = (out_features_b + 31) / 32;
  const uint8_t* tiles = tiles_a;
  out_t* out = out_a;
  int64_t out_features = out_features_a;
  int64_t out_row_stride = CONCAT_OUT ? (out_features_a + out_features_b)
                                      : out_features_a;
  int64_t out_col_base = 0;
  if constexpr (MATRICES >= 2) {
    if (bx >= blocks_a) {
      bx -= blocks_a;
      if constexpr (MATRICES >= 3) {
        if (bx >= blocks_b) {
          bx -= blocks_b;
          tiles = tiles_c;
          out = out_c;
          out_features = out_features_c;
          out_row_stride = out_features_c;
        } else {
          tiles = tiles_b;
          out = out_b;
          out_features = out_features_b;
          out_row_stride = out_features_b;
        }
      } else {
        tiles = tiles_b;
        if constexpr (CONCAT_OUT) {
          out = out_a;
          out_features = out_features_b;
          out_col_base = out_features_a;
        } else {
          out = out_b;
          out_features = out_features_b;
          out_row_stride = out_features_b;
        }
      }
    }
  }

  const int64_t base_col = bx * 32;
  const int64_t global_col = base_col + lane;
  const bool col_valid = global_col < out_features;
  const int64_t blocks_per_row = in_features / Q8_0_QK;
  const int64_t slab_base = base_col / T16_COLS;
  const int slab_idx = lane / T16_COLS;
  const int lane_in_slab = lane % T16_COLS;

  // Hardware operand lane -> activation row (0..7).
  int a_row = -1;
  if ((lane & 1) == 0 && lane < 16) {
    a_row = lane >> 1;
  } else if ((lane & 1) == 1 && lane >= 17) {
    a_row = (lane - 17) >> 1;
  }

  float sum[ROWS_TILE];
#pragma unroll
  for (int r = 0; r < ROWS_TILE; ++r) sum[r] = 0.0f;

  uint4 qcur[2];
  uint16_t scale_cur = 0;
  float work_cur[8];
  const int64_t first_blk = warp;
  if (first_blk < blocks_per_row) {
    load_q8_t16_weight_block(tiles, slab_base, out_features, blocks_per_row,
                             first_blk, lane, qcur);
    scale_cur = load_q8_t16_scale(tiles, slab_base + slab_idx, lane_in_slab,
                                  blocks_per_row, first_blk, col_valid);
    load_act_block<scalar_t>(x, rows, in_features, first_blk, lane, work_cur);
  }

  for (int64_t blk = first_blk; blk < blocks_per_row; blk += WARPS) {
    const int act_row = lane >> 2;
    const int seg = lane & 3;
#pragma unroll
    for (int plane = 0; plane < ACT_PLANES; ++plane) {
      float m = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(work_cur[j]));
      m = fmaxf(m, __shfl_xor(m, 1));
      m = fmaxf(m, __shfl_xor(m, 2));
      const float da = m > 0.0f ? m / 127.0f : 0.0f;
      if (seg == 0) lds_da[warp][plane][act_row] = da;
      int8_t* dst = &lds_q[warp][plane][act_row][seg * 8];
      if (da > 0.0f) {
        const float inv = 1.0f / da;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int q = __float2int_rn(work_cur[j] * inv);
          q = max(-127, min(127, q));
          dst[j] = static_cast<int8_t>(q);
          work_cur[j] = fmaf(-static_cast<float>(q), da, work_cur[j]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = 0;
      }
    }
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(&lds_w[warp][s][lane][0]);
      dst[0] = qcur[s].x;
      dst[1] = qcur[s].y;
      dst[2] = qcur[s].z;
      dst[3] = qcur[s].w;
    }
    const float dw = col_valid ? fp16_bits_to_float(scale_cur) : 0.0f;
    __syncwarp();

    iu8_int32x4 b_frag[2];
    if (col_valid) {
      int8_t wq[Q8_0_QK];
#pragma unroll
      for (int l = 0; l < Q8_0_QK; ++l) {
        wq[l] = static_cast<int8_t>(lds_w[warp][slab_idx][l][lane_in_slab]);
      }
      b_frag[0] = pack_i8x16(wq);
      b_frag[1] = pack_i8x16(wq + 16);
    } else {
      int8_t zeros[16] = {0};
      b_frag[0] = pack_i8x16(zeros);
      b_frag[1] = pack_i8x16(zeros);
    }
    iu8_int32x4 a_frag[ACT_PLANES][2];
#pragma unroll
    for (int plane = 0; plane < ACT_PLANES; ++plane) {
#pragma unroll
      for (int khalf = 0; khalf < 2; ++khalf) {
        int8_t abytes[16];
        if (a_row >= 0) {
          const int8_t* src = &lds_q[warp][plane][a_row][khalf * 16];
#pragma unroll
          for (int j = 0; j < 16; ++j) abytes[j] = src[j];
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) abytes[j] = 0;
        }
        a_frag[plane][khalf] = pack_i8x16(abytes);
      }
    }

    uint4 qnext[2];
    uint16_t scale_next = 0;
    float work_next[8];
    const int64_t next_blk = blk + WARPS;
    if (next_blk < blocks_per_row) {
      load_q8_t16_weight_block(tiles, slab_base, out_features, blocks_per_row,
                               next_blk, lane, qnext);
      scale_next = load_q8_t16_scale(tiles, slab_base + slab_idx, lane_in_slab,
                                     blocks_per_row, next_blk, col_valid);
      load_act_block<scalar_t>(x, rows, in_features, next_blk, lane, work_next);
    }

#pragma unroll
    for (int plane = 0; plane < ACT_PLANES; ++plane) {
      iu8_int32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int khalf = 0; khalf < 2; ++khalf) {
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, a_frag[plane][khalf], true, b_frag[khalf], acc, true);
      }
      const int* cr = reinterpret_cast<const int*>(&acc);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sum[i] = fmaf(dw * lds_da[warp][plane][i], static_cast<float>(cr[i]), sum[i]);
      }
    }
    __syncwarp();
    if (next_blk < blocks_per_row) {
#pragma unroll
      for (int s = 0; s < 2; ++s) qcur[s] = qnext[s];
      scale_cur = scale_next;
#pragma unroll
      for (int j = 0; j < 8; ++j) work_cur[j] = work_next[j];
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS_TILE; ++r) {
    lds_red[warp][lane][r] = sum[r];
  }
  __syncthreads();
  if (warp != 0 || !col_valid) return;
#pragma unroll
  for (int r = 0; r < ROWS_TILE; ++r) {
    if (r < rows) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) total += lds_red[w][lane][r];
      store_output<out_t>(out, static_cast<int64_t>(r) * out_row_stride +
                          out_col_base + global_col, total);
    }
  }
}

template <typename scalar_t, typename out_t, int WARPS, int MATRICES,
          bool CONCAT_OUT = false>
int launch_small_batch_multi(
    const scalar_t* x, const uint8_t* tiles_a, const uint8_t* tiles_b,
    const uint8_t* tiles_c, out_t* out_a, out_t* out_b, out_t* out_c,
    int64_t rows, int64_t in_features, int64_t out_features_a,
    int64_t out_features_b, int64_t out_features_c, hipStream_t stream) {
  if (!x || !tiles_a || !out_a || rows <= 0 || rows > ROWS_TILE ||
      in_features <= 0 || in_features > 0x7fffffff ||
      (in_features % Q8_0_QK) != 0 || out_features_a <= 0 ||
      out_features_a > 0x7fffffff || (out_features_a % T16_COLS) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if constexpr (MATRICES >= 2) {
    if (!tiles_b || (!CONCAT_OUT && !out_b) || out_features_b <= 0 ||
        out_features_b > 0x7fffffff || (out_features_b % T16_COLS) != 0) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  }
  if constexpr (MATRICES >= 3) {
    if (!tiles_c || !out_c || out_features_c <= 0 ||
        out_features_c > 0x7fffffff || (out_features_c % T16_COLS) != 0) {
      return static_cast<int>(hipErrorInvalidValue);
    }
  }
  const int64_t grid_x = (out_features_a + 31) / 32 +
      (MATRICES >= 2 ? (out_features_b + 31) / 32 : 0) +
      (MATRICES >= 3 ? (out_features_c + 31) / 32 : 0);
  if (grid_x <= 0 || grid_x > 0x7fffffff) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (q8_0_t16_small_batch_iu8_wmma_kernel<scalar_t, out_t, WARPS, MATRICES,
                                            CONCAT_OUT>),
      dim3(static_cast<unsigned int>(grid_x)), dim3(WARPS * 32), 0, stream,
      x, tiles_a, tiles_b, tiles_c, out_a, out_b, out_c,
      static_cast<int>(rows), static_cast<int>(in_features),
      static_cast<int>(out_features_a), static_cast<int>(out_features_b),
      static_cast<int>(out_features_c));
  return static_cast<int>(hipGetLastError());
}

}  // namespace

extern "C" int hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out(
    const uint16_t* x, const uint8_t* tiles, uint16_t* out, int64_t rows,
    int64_t in_features, int64_t out_features, hipStream_t stream) {
  return launch_small_batch_multi<uint16_t, uint16_t, 8, 1>(
      x, tiles, nullptr, nullptr, out, nullptr, nullptr, rows, in_features,
      out_features, 0, 0, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out(
    const uint16_t* x, const uint8_t* tiles_a, const uint8_t* tiles_b,
    uint16_t* out_a, uint16_t* out_b, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, hipStream_t stream) {
  return launch_small_batch_multi<uint16_t, uint16_t, 8, 2>(
      x, tiles_a, tiles_b, nullptr, out_a, out_b, nullptr, rows, in_features,
      out_features_a, out_features_b, 0, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out(
    const uint16_t* x, const uint8_t* tiles_a, const uint8_t* tiles_b,
    const uint8_t* tiles_c, uint16_t* out_a, uint16_t* out_b, uint16_t* out_c,
    int64_t rows, int64_t in_features, int64_t out_features_a,
    int64_t out_features_b, int64_t out_features_c, hipStream_t stream) {
  return launch_small_batch_multi<uint16_t, uint16_t, 8, 3>(
      x, tiles_a, tiles_b, tiles_c, out_a, out_b, out_c, rows, in_features,
      out_features_a, out_features_b, out_features_c, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out(
    const uint16_t* x, const uint8_t* tiles_a, const uint8_t* tiles_b,
    uint16_t* out, int64_t rows, int64_t in_features, int64_t out_features_a,
    int64_t out_features_b, hipStream_t stream) {
  return launch_small_batch_multi<uint16_t, uint16_t, 8, 2, true>(
      x, tiles_a, tiles_b, nullptr, out, nullptr, nullptr, rows, in_features,
      out_features_a, out_features_b, 0, stream);
}
