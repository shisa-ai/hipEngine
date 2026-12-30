// NemoChonk low-bit packed dense GEMV (Q4/Q5/Q6/Q8 G32) for gfx1151.
//
// Layout and code unpacking follow Crucible's NemoChonk G32 format
// (Apache-2.0, engine/model/nemochonk/kernels/g32.h at v0.51.3/b8d0cec),
// adapted to hipEngine's BF16 activation/output contract.  The 32-row x
// 128-column LowOffset panel layout and per-32 BF16 scale are identical to
// the packer in hipengine/quant/nemochonk_lowp.py.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t value) {
  union {
    uint32_t u32;
    float f32;
  } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
  union {
    float f32;
    uint32_t u32;
  } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

__device__ __forceinline__ unsigned low_offset(
    unsigned row, unsigned j, unsigned k) {
  return (row & ~31u) * k + (j >> 7) * 4096u + (row & 31u) * 128u + (j & 127u);
}

template <int Bits>
__device__ __forceinline__ float low_value(
    uint32_t word, uint32_t hi, int t) {
  const unsigned offset = static_cast<unsigned>(t & 7) * Bits;
  if (offset + Bits <= 32u) {
    return static_cast<float>(
        static_cast<int>(word << (32 - Bits - offset)) >> (32 - Bits));
  }
  const unsigned tail = hi >> ((t / 8) * (Bits - 4) * 8);
  const unsigned v = offset >= 32u
      ? tail >> (offset - 32u)
      : (word >> offset) | (tail << (32u - offset));
  return static_cast<float>(
      static_cast<int>(v << (32 - Bits)) >> (32 - Bits));
}

__device__ __forceinline__ void load_bf16x16(
    const uint16_t* __restrict__ src, float out[16]) {
  const uint4 lo = *reinterpret_cast<const uint4*>(src);
  const uint4 hi = *reinterpret_cast<const uint4*>(src + 8);
  out[0] = bf16_to_f32(static_cast<uint16_t>(lo.x));
  out[1] = bf16_to_f32(static_cast<uint16_t>(lo.x >> 16));
  out[2] = bf16_to_f32(static_cast<uint16_t>(lo.y));
  out[3] = bf16_to_f32(static_cast<uint16_t>(lo.y >> 16));
  out[4] = bf16_to_f32(static_cast<uint16_t>(lo.z));
  out[5] = bf16_to_f32(static_cast<uint16_t>(lo.z >> 16));
  out[6] = bf16_to_f32(static_cast<uint16_t>(lo.w));
  out[7] = bf16_to_f32(static_cast<uint16_t>(lo.w >> 16));
  out[8] = bf16_to_f32(static_cast<uint16_t>(hi.x));
  out[9] = bf16_to_f32(static_cast<uint16_t>(hi.x >> 16));
  out[10] = bf16_to_f32(static_cast<uint16_t>(hi.y));
  out[11] = bf16_to_f32(static_cast<uint16_t>(hi.y >> 16));
  out[12] = bf16_to_f32(static_cast<uint16_t>(hi.z));
  out[13] = bf16_to_f32(static_cast<uint16_t>(hi.z >> 16));
  out[14] = bf16_to_f32(static_cast<uint16_t>(hi.w));
  out[15] = bf16_to_f32(static_cast<uint16_t>(hi.w >> 16));
}

// Output rows per wave. Two saturate gfx1100 memory; gfx1151 prefers one for
// a single input row.
template <int Rows>
constexpr int kLowpCols =
#if defined(__gfx1100__)
    2;
#else
    Rows == 1 ? 1 : 2;
#endif

template <int Bits, int Rows>
__global__ void __launch_bounds__(128) nemochonk_lowp_gemv_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ values,
    const uint16_t* __restrict__ scales,
    void* __restrict__ out,
    int rows,
    int n,
    int k,
    int out_f32) {
  constexpr int kWaves = 4;
  constexpr int cols = kLowpCols<Rows>;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int out_row0 = (static_cast<int>(blockIdx.x) * kWaves + warp) * cols;
  if (out_row0 >= n) return;
  const uint8_t* __restrict__ extra =
      values + static_cast<size_t>(n) * static_cast<size_t>(k) / 2;
  float sums[cols][Rows];
#pragma unroll
  for (int c = 0; c < cols; ++c) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) sums[c][r] = 0.0f;
  }

  for (int j = lane * 16; j < k; j += 512) {
    float weight[cols][16];
    float scale[cols];
#pragma unroll
    for (int c = 0; c < cols; ++c) {
      int out_row = out_row0 + c;
      if (out_row >= n) out_row = n - 1;
      const unsigned pos =
          low_offset(static_cast<unsigned>(out_row), static_cast<unsigned>(j),
                     static_cast<unsigned>(k));
      const unsigned idx = pos / 16u;
      const uint2 lo = *reinterpret_cast<const uint2*>(values + idx * 8u);
      uint32_t hi = 0;
      uint2 hi8 = make_uint2(0u, 0u);
      if constexpr (Bits == 5) {
        hi = reinterpret_cast<const uint16_t*>(extra)[idx];
      } else if constexpr (Bits == 6) {
        hi = reinterpret_cast<const uint32_t*>(extra)[idx];
      } else if constexpr (Bits == 8) {
        hi8 = reinterpret_cast<const uint2*>(extra)[idx];
      }
      const uint32_t words[2] = {lo.x, lo.y};
      scale[c] = bf16_to_f32(
          scales[(static_cast<size_t>(out_row) * k + j) / 32]);
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        if constexpr (Bits == 8) {
          const uint32_t h = t < 8 ? hi8.x : hi8.y;
          weight[c][t] = low_value<8>(words[t / 8], h, t & 7);
        } else {
          weight[c][t] = low_value<Bits>(words[t / 8], hi, t);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      const uint16_t* __restrict__ xrow =
          x + static_cast<size_t>(r) * k + j;
      float xv[16];
      load_bf16x16(xrow, xv);
#pragma unroll
      for (int c = 0; c < cols; ++c) {
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float p3 = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; t += 4) {
          p0 = fmaf(weight[c][t], xv[t], p0);
          p1 = fmaf(weight[c][t + 1], xv[t + 1], p1);
          p2 = fmaf(weight[c][t + 2], xv[t + 2], p2);
          p3 = fmaf(weight[c][t + 3], xv[t + 3], p3);
        }
        sums[c][r] = fmaf((p0 + p1) + (p2 + p3), scale[c], sums[c][r]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < cols; ++c) {
    const int out_row = out_row0 + c;
    if (out_row >= n) continue;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      float v = sums[c][r];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffffffffffULL, v, d);
      }
      if (lane == 0) {
        const size_t offset = static_cast<size_t>(r) * n + out_row;
        if (out_f32) {
          reinterpret_cast<float*>(out)[offset] = v;
        } else {
          reinterpret_cast<uint16_t*>(out)[offset] = f32_to_bf16(v);
        }
      }
    }
  }
}

template <int Bits, int R>
hipError_t launch_lowp_rows(
    const uint16_t* x, const uint8_t* values, const uint16_t* scales,
    void* out, int n, int k, int out_f32, hipStream_t stream) {
  constexpr int cols = kLowpCols<R>;
  const int blocks = (n + 4 * cols - 1) / (4 * cols);
  nemochonk_lowp_gemv_kernel<Bits, R>
      <<<blocks, 128, 0, stream>>>(x, values, scales, out, R, n, k, out_f32);
  return hipGetLastError();
}

template <int Bits>
hipError_t launch_lowp(
    const uint16_t* x, const uint8_t* values, const uint16_t* scales,
    void* out, int rows, int n, int k, int out_f32, hipStream_t stream) {
  switch (rows) {
    case 1: return launch_lowp_rows<Bits, 1>(x, values, scales, out, n, k, out_f32, stream);
    case 2: return launch_lowp_rows<Bits, 2>(x, values, scales, out, n, k, out_f32, stream);
    case 3: return launch_lowp_rows<Bits, 3>(x, values, scales, out, n, k, out_f32, stream);
    case 4: return launch_lowp_rows<Bits, 4>(x, values, scales, out, n, k, out_f32, stream);
    case 5: return launch_lowp_rows<Bits, 5>(x, values, scales, out, n, k, out_f32, stream);
    case 6: return launch_lowp_rows<Bits, 6>(x, values, scales, out, n, k, out_f32, stream);
    case 7: return launch_lowp_rows<Bits, 7>(x, values, scales, out, n, k, out_f32, stream);
    case 8: return launch_lowp_rows<Bits, 8>(x, values, scales, out, n, k, out_f32, stream);
    default: return hipErrorInvalidValue;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Q4 G32 packed-weight WMMA prefill (256 rows x 128 cols, 32-K strips)
// ---------------------------------------------------------------------------
// Adapted from Crucible's GdpProduct/TileProduct (Apache-2.0,
// engine/model/nemochonk/kernels/g32.h at v0.51.3/b8d0cec), using hipEngine's
// G32 LowOffset layout and BF16 activation/output contract.

typedef uint16_t lowp_bf16x16_t __attribute__((ext_vector_type(16)));
typedef float lowp_f32x8_t __attribute__((ext_vector_type(8)));

struct LowpPrefillStage {
  uint4 a[2][4][128];
  uint4 b[4][128];
};

__device__ __forceinline__ uint4 lowp_q4_unpack(unsigned word, float scale) {
  uint4 out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned pair[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int value = int(word << (28 - 4 * (2 * i + h))) >> 28;
      const unsigned bits = __float_as_uint(float(value) * scale);
      pair[h] = bits + 0x7fffu + ((bits >> 16) & 1u);
    }
    out[i] = __builtin_amdgcn_perm(pair[1], pair[0], 0x07060302u);
  }
  return out;
}

template <int Bits>
__device__ __forceinline__ void lowp_unpack16(
    const uint8_t* __restrict__ low_src,
    const uint8_t* __restrict__ extra_src,
    unsigned elem_index,
    float scale,
    uint4 (&out)[2]) {
  const uint2 words = *reinterpret_cast<const uint2*>(low_src + (elem_index >> 1));
  uint32_t hi = 0;
  if constexpr (Bits == 5) {
    hi = *reinterpret_cast<const uint16_t*>(extra_src + (elem_index >> 3));
  } else if constexpr (Bits == 6) {
    hi = *reinterpret_cast<const uint32_t*>(extra_src + ((elem_index >> 3) * 2));
  }
  uint32_t rounded[16];
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const unsigned word = t < 8 ? words.x : words.y;
    const unsigned offset = static_cast<unsigned>(t & 7) * Bits;
    int code;
    if (offset + Bits <= 32u) {
      code = static_cast<int>(word << (32u - Bits - offset)) >> (32 - Bits);
    } else {
      const unsigned tail = hi >> ((t / 8) * (Bits - 4) * 8);
      const unsigned raw = offset >= 32u
          ? (tail >> (offset - 32u))
          : ((word >> offset) | (tail << (32u - offset)));
      code = static_cast<int>(raw << (32 - Bits)) >> (32 - Bits);
    }
    const uint32_t bits = __float_as_uint(float(code) * scale);
    rounded[t] = bits + 0x7fffu + ((bits >> 16) & 1u);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[0][i] = __builtin_amdgcn_perm(rounded[2 * i + 1], rounded[2 * i], 0x07060302u);
    out[1][i] = __builtin_amdgcn_perm(rounded[8 + 2 * i + 1], rounded[8 + 2 * i], 0x07060302u);
  }
}

__device__ __forceinline__ lowp_bf16x16_t lowp_join(
    const uint4 (&plane)[4][128], int row, int p) {
  const uint4 pair[2] = {plane[p][row], plane[p + 1][row]};
  lowp_bf16x16_t out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

__device__ __forceinline__ lowp_bf16x16_t lowp_join_a(
    const uint4 (&plane)[2][4][128], int half, int row, int p) {
  const uint4 pair[2] = {plane[half][p][row], plane[half][p + 1][row]};
  lowp_bf16x16_t out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

template <int Bits>
__global__ void __launch_bounds__(256) nemochonk_lowp_prefill_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ values,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__ out,
    int rows,
    int n,
    int k) {
  __shared__ LowpPrefillStage stages[2];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int r0 = (t >> 6) * 64;
  const int c0 = ((t >> 5) & 1) * 64 + (lane & 15);
  const int row_base = static_cast<int>(blockIdx.y) * 256;
  const int col_base = static_cast<int>(blockIdx.x) * 128;
  const int load_row = row_base + t;
  const bool row_ok = load_row < rows;
  const int wcol = col_base + (t >> 1);
  const int whalf = t & 1;
  const bool col_ok = wcol < n;
  const int scale_stride = k >> 5;
  const int half_row = t >> 7;
  const int row_in_half = t & 127;
  const int wcol_local = t >> 1;

  lowp_f32x8_t acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }

  auto load_a = [&](int j, uint4 (&ra)[4]) {
    if (row_ok) {
      const uint16_t* src =
          x + static_cast<int64_t>(load_row) * k + j;
      ra[0] = *reinterpret_cast<const uint4*>(src);
      ra[1] = *reinterpret_cast<const uint4*>(src + 8);
      ra[2] = *reinterpret_cast<const uint4*>(src + 16);
      ra[3] = *reinterpret_cast<const uint4*>(src + 24);
    } else {
      ra[0] = ra[1] = ra[2] = ra[3] = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  const uint8_t* __restrict__ extra = values + static_cast<int64_t>(n) * k / 2;
  auto load_b = [&](int j, uint4 (&rb)[2]) {
    if (col_ok) {
      const unsigned loff =
          (static_cast<unsigned>(wcol) & ~31u) * static_cast<unsigned>(k) +
          (static_cast<unsigned>(j) >> 7) * 4096u +
          (static_cast<unsigned>(wcol) & 31u) * 128u +
          (static_cast<unsigned>(j) & 127u);
      const unsigned elem_index = loff + static_cast<unsigned>(whalf) * 16u;
      const float scale = bf16_to_f32(
          scales[static_cast<int64_t>(wcol) * scale_stride + (j >> 5)]);
      if constexpr (Bits == 4) {
        const uint2 words = *reinterpret_cast<const uint2*>(
            values + (elem_index >> 1));
        rb[0] = lowp_q4_unpack(words.x, scale);
        rb[1] = lowp_q4_unpack(words.y, scale);
      } else {
        lowp_unpack16<Bits>(values, extra, elem_index, scale, rb);
      }
    } else {
      rb[0] = rb[1] = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  uint4 ra[4];
  uint4 rb[2];
  load_a(0, ra);
  load_b(0, rb);
#pragma unroll 1
  for (int j = 0; j < k; j += 32) {
    LowpPrefillStage& stage = stages[(j >> 5) & 1];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      stage.a[half_row][p][row_in_half] = ra[p];
    }
    stage.b[whalf * 2][wcol_local] = rb[0];
    stage.b[whalf * 2 + 1][wcol_local] = rb[1];
    if (j + 32 < k) {
      load_a(j + 32, ra);
      load_b(j + 32, rb);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      lowp_bf16x16_t b_frag[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        b_frag[h] = lowp_join(stage.b, c0 + 16 * h, p);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = r0 + 16 * i + (lane & 15);
        const int half = row >> 7;
        const int rr = row & 127;
        const lowp_bf16x16_t a_frag = lowp_join_a(stage.a, half, rr, p);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a_frag, b_frag[h], acc[i][h]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int row = row_base + r0 + 2 * i + (lane >> 4);
    if (row >= rows) continue;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int col = col_base + c0 + 16 * h;
      if (col < n) {
        out[static_cast<int64_t>(row) * n + col] =
            f32_to_bf16(acc[i / 8][h][i % 8]);
      }
    }
  }
}

struct LowpPrefill64Stage {
  uint4 a[4][128];
  uint4 b[4][64];
};

__device__ __forceinline__ lowp_bf16x16_t lowp_join64_b(
    const uint4 (&plane)[4][64], int col, int p) {
  const uint4 pair[2] = {plane[p][col], plane[p + 1][col]};
  lowp_bf16x16_t out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

__device__ __forceinline__ lowp_bf16x16_t lowp_join64_a(
    const uint4 (&plane)[4][128], int row, int p) {
  const uint4 pair[2] = {plane[p][row], plane[p + 1][row]};
  lowp_bf16x16_t out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

template <int Bits>
__device__ __forceinline__ uint4 lowp_unpack8(
    const uint8_t* __restrict__ values,
    const uint8_t* __restrict__ extra,
    unsigned elem_index,
    float scale) {
  const uint32_t word =
      *reinterpret_cast<const uint32_t*>(values + (elem_index >> 1));
  if constexpr (Bits == 4) {
    return lowp_q4_unpack(word, scale);
  } else {
    uint32_t hi;
    if constexpr (Bits == 5) {
      hi = extra[elem_index >> 3];
    } else {
      hi = *reinterpret_cast<const uint16_t*>(extra + ((elem_index >> 3) * 2));
    }
    uint16_t vals[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const unsigned offset = static_cast<unsigned>(t) * Bits;
      int code;
      if (offset + Bits <= 32u) {
        code = static_cast<int>(word << (32u - Bits - offset)) >> (32 - Bits);
      } else {
        const unsigned raw = offset >= 32u
            ? (hi >> (offset - 32u))
            : ((word >> offset) | (hi << (32u - offset)));
        code = static_cast<int>(raw << (32 - Bits)) >> (32 - Bits);
      }
      vals[t] = f32_to_bf16(float(code) * scale);
    }
    return make_uint4(
        vals[0] | (static_cast<uint32_t>(vals[1]) << 16),
        vals[2] | (static_cast<uint32_t>(vals[3]) << 16),
        vals[4] | (static_cast<uint32_t>(vals[5]) << 16),
        vals[6] | (static_cast<uint32_t>(vals[7]) << 16));
  }
}

template <int Bits>
__global__ void __launch_bounds__(256) nemochonk_lowp_prefill64_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ values,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__ out,
    int rows,
    int n,
    int k) {
  __shared__ LowpPrefill64Stage stages[2];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int row_group = warp >> 1;
  const int col_group = warp & 1;
  const int r0 = row_group * 32;
  const int c0 = col_group * 32 + (lane & 15);
  const int row_base = static_cast<int>(blockIdx.y) * 128;
  const int col_base = static_cast<int>(blockIdx.x) * 64;
  const int a_row_local = t >> 1;
  const int a_halfp = t & 1;
  const int load_row = row_base + a_row_local;
  const bool row_ok = load_row < rows;
  const int b_col_local = t >> 2;
  const int b_p = t & 3;
  const int wcol = col_base + b_col_local;
  const bool col_ok = wcol < n;
  const int scale_stride = k >> 5;
  const uint8_t* __restrict__ extra = values + static_cast<int64_t>(n) * k / 2;

  lowp_f32x8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }

  auto load_a = [&](int j, uint4 (&ra)[2]) {
    if (row_ok) {
      const uint16_t* src =
          x + static_cast<int64_t>(load_row) * k + j + a_halfp * 16;
      ra[0] = *reinterpret_cast<const uint4*>(src);
      ra[1] = *reinterpret_cast<const uint4*>(src + 8);
    } else {
      ra[0] = ra[1] = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto load_b = [&](int j, uint4 (&rb)) {
    if (col_ok) {
      const unsigned loff =
          (static_cast<unsigned>(wcol) & ~31u) * static_cast<unsigned>(k) +
          (static_cast<unsigned>(j) >> 7) * 4096u +
          (static_cast<unsigned>(wcol) & 31u) * 128u +
          (static_cast<unsigned>(j) & 127u) +
          static_cast<unsigned>(b_p) * 8u;
      const float scale = bf16_to_f32(
          scales[static_cast<int64_t>(wcol) * scale_stride + (j >> 5)]);
      rb = lowp_unpack8<Bits>(values, extra, loff, scale);
    } else {
      rb = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  uint4 ra[2];
  uint4 rb;
  load_a(0, ra);
  load_b(0, rb);
#pragma unroll 1
  for (int j = 0; j < k; j += 32) {
    LowpPrefill64Stage& stage = stages[(j >> 5) & 1];
    stage.a[a_halfp * 2][a_row_local] = ra[0];
    stage.a[a_halfp * 2 + 1][a_row_local] = ra[1];
    stage.b[b_p][b_col_local] = rb;
    if (j + 32 < k) {
      load_a(j + 32, ra);
      load_b(j + 32, rb);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      lowp_bf16x16_t b_frag[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        b_frag[h] = lowp_join64_b(stage.b, c0 + 16 * h, p);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const lowp_bf16x16_t a_frag =
            lowp_join64_a(stage.a, r0 + 16 * i + (lane & 15), p);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a_frag, b_frag[h], acc[i][h]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int row = row_base + r0 + 16 * i + 2 * v + (lane >> 4);
      if (row >= rows) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = col_base + c0 + 16 * h;
        if (col < n) {
          out[static_cast<int64_t>(row) * n + col] =
              f32_to_bf16(acc[i][h][v]);
        }
      }
    }
  }
}

__device__ __forceinline__ lowp_bf16x16_t lowp_join512_a(
    const uint4 (&plane)[2][4][128], int row, int p) {
  const uint4 pair[2] = {
      plane[row >> 7][p][row & 127],
      plane[row >> 7][p + 1][row & 127]};
  lowp_bf16x16_t out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

template <int Bits>
__global__ void __launch_bounds__(512) nemochonk_lowp_prefill512_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ values,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__ out,
    int rows,
    int n,
    int k) {
  __shared__ LowpPrefillStage stages[2];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int row_group = warp >> 1;
  const int col_group = warp & 1;
  const int r0 = row_group * 32;
  const int c0 = col_group * 64 + (lane & 15);
  const int row_base = static_cast<int>(blockIdx.y) * 256;
  const int col_base = static_cast<int>(blockIdx.x) * 128;
  const int a_row_local = t >> 1;
  const int a_halfp = t & 1;
  const int load_row = row_base + a_row_local;
  const bool row_ok = load_row < rows;
  const int b_col_local = t >> 2;
  const int b_p = t & 3;
  const int wcol = col_base + b_col_local;
  const bool col_ok = wcol < n;
  const int scale_stride = k >> 5;
  const uint8_t* __restrict__ extra = values + static_cast<int64_t>(n) * k / 2;

  lowp_f32x8_t acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }

  auto load_a = [&](int j, uint4 (&ra)[2]) {
    if (row_ok) {
      const uint16_t* src =
          x + static_cast<int64_t>(load_row) * k + j + a_halfp * 16;
      ra[0] = *reinterpret_cast<const uint4*>(src);
      ra[1] = *reinterpret_cast<const uint4*>(src + 8);
    } else {
      ra[0] = ra[1] = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto load_b = [&](int j, uint4 (&rb)) {
    if (col_ok) {
      const unsigned loff =
          (static_cast<unsigned>(wcol) & ~31u) * static_cast<unsigned>(k) +
          (static_cast<unsigned>(j) >> 7) * 4096u +
          (static_cast<unsigned>(wcol) & 31u) * 128u +
          (static_cast<unsigned>(j) & 127u) +
          static_cast<unsigned>(b_p) * 8u;
      const float scale = bf16_to_f32(
          scales[static_cast<int64_t>(wcol) * scale_stride + (j >> 5)]);
      rb = lowp_unpack8<Bits>(values, extra, loff, scale);
    } else {
      rb = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  uint4 ra[2];
  uint4 rb;
  load_a(0, ra);
  load_b(0, rb);
#pragma unroll 1
  for (int j = 0; j < k; j += 32) {
    LowpPrefillStage& stage = stages[(j >> 5) & 1];
    const int ah = a_row_local >> 7;
    const int ar = a_row_local & 127;
    stage.a[ah][a_halfp * 2][ar] = ra[0];
    stage.a[ah][a_halfp * 2 + 1][ar] = ra[1];
    stage.b[b_p][b_col_local] = rb;
    if (j + 32 < k) {
      load_a(j + 32, ra);
      load_b(j + 32, rb);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      lowp_bf16x16_t b_frag[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        b_frag[h] = lowp_join(stage.b, c0 + 16 * h, p);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const lowp_bf16x16_t a_frag =
            lowp_join512_a(stage.a, r0 + 16 * i + (lane & 15), p);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a_frag, b_frag[h], acc[i][h]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int row = row_base + r0 + 16 * i + 2 * v + (lane >> 4);
      if (row >= rows) continue;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int col = col_base + c0 + 16 * h;
        if (col < n) {
          out[static_cast<int64_t>(row) * n + col] =
              f32_to_bf16(acc[i][h][v]);
        }
      }
    }
  }
}

extern "C" int hipengine_nemochonk_lowp_prefill512(
    const uint16_t* x,
    const uint8_t* values,
    const uint16_t* scales,
    uint16_t* out,
    int rows,
    int n,
    int k,
    int bits,
    hipStream_t stream) {
  if (!x || !values || !scales || !out || rows <= 0 || n <= 0 || k <= 0 ||
      (n % 128) != 0 || (k % 128) != 0 || bits < 4 || bits > 6) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(static_cast<unsigned>(n / 128),
                  static_cast<unsigned>((rows + 255) / 256), 1);
  if (bits == 4) {
    nemochonk_lowp_prefill512_kernel<4><<<grid, 512, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  } else if (bits == 5) {
    nemochonk_lowp_prefill512_kernel<5><<<grid, 512, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  } else {
    nemochonk_lowp_prefill512_kernel<6><<<grid, 512, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  }
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_lowp_prefill64(
    const uint16_t* x,
    const uint8_t* values,
    const uint16_t* scales,
    uint16_t* out,
    int rows,
    int n,
    int k,
    int bits,
    hipStream_t stream) {
  if (!x || !values || !scales || !out || rows <= 0 || n <= 0 || k <= 0 ||
      (n % 64) != 0 || (k % 128) != 0 || bits < 4 || bits > 6) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(static_cast<unsigned>(n / 64),
                  static_cast<unsigned>((rows + 127) / 128), 1);
  if (bits == 4) {
    nemochonk_lowp_prefill64_kernel<4><<<grid, 256, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  } else if (bits == 5) {
    nemochonk_lowp_prefill64_kernel<5><<<grid, 256, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  } else {
    nemochonk_lowp_prefill64_kernel<6><<<grid, 256, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  }
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_lowp_prefill(
    const uint16_t* x,
    const uint8_t* values,
    const uint16_t* scales,
    uint16_t* out,
    int rows,
    int n,
    int k,
    int bits,
    hipStream_t stream) {
  if (!x || !values || !scales || !out || rows <= 0 || n <= 0 || k <= 0 ||
      (n % 128) != 0 || (k % 128) != 0 || bits < 4 || bits > 6) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(static_cast<unsigned>(n / 128),
                  static_cast<unsigned>((rows + 255) / 256), 1);
  if (bits == 4) {
    nemochonk_lowp_prefill_kernel<4><<<grid, 256, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  } else if (bits == 5) {
    nemochonk_lowp_prefill_kernel<5><<<grid, 256, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  } else {
    nemochonk_lowp_prefill_kernel<6><<<grid, 256, 0, stream>>>(
        x, values, scales, out, rows, n, k);
  }
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_lowp_prefill_q4(
    const uint16_t* x,
    const uint8_t* values,
    const uint16_t* scales,
    uint16_t* out,
    int rows,
    int n,
    int k,
    hipStream_t stream) {
  return hipengine_nemochonk_lowp_prefill(
      x, values, scales, out, rows, n, k, 4, stream);
}

extern "C" int hipengine_nemochonk_lowp_gemv(
    const uint16_t* x,
    const uint8_t* values,
    const uint16_t* scales,
    void* out,
    int rows,
    int n,
    int k,
    int bits,
    int out_f32,
    hipStream_t stream) {
  if (!x || !values || !scales || !out || rows < 1 || rows > 8 ||
      n <= 0 || k <= 0 || (k % 128) != 0) {
    return hipErrorInvalidValue;
  }
  if (bits == 4) {
    return launch_lowp<4>(x, values, scales, out, rows, n, k, out_f32, stream);
  }
  if (bits == 5) {
    return launch_lowp<5>(x, values, scales, out, rows, n, k, out_f32, stream);
  }
  if (bits == 6) {
    return launch_lowp<6>(x, values, scales, out, rows, n, k, out_f32, stream);
  }
  if (bits == 8) {
    return launch_lowp<8>(x, values, scales, out, rows, n, k, out_f32, stream);
  }
  return hipErrorInvalidValue;
}

// GPU port of Crucible's PackLowGroups (g64.h, v0.51.3/b8d0cec), reading
// hipEngine BF16 source chunks.  The destination pointers are chunk-local:
// low_dst holds LowOffset-ordered 4-bit low words, extra_dst holds the
// Q5/Q6 high-bit plane in the same group order, and scales_dst is row-major.
template <int Bits>
__global__ void __launch_bounds__(256) nemochonk_pack_low_groups_kernel(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ low_dst,
    uint8_t* __restrict__ extra_dst,
    uint16_t* __restrict__ scales_dst,
    int n,
    int k) {
  constexpr int limit = 1 << (Bits - 1);
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned>(n) * static_cast<unsigned>(k)) return;
  const float x = bf16_to_f32(src[i]);
  float peak = x;
#pragma unroll
  for (int d = 16; d; d /= 2) {
    const float v = __shfl_xor(peak, d, 32);
    if (fabsf(v) > fabsf(peak) || (fabsf(v) == fabsf(peak) && v < peak)) {
      peak = v;
    }
  }
  float best = 0.0f;
  float err = INFINITY;
  for (int iter = 0; iter < 9; ++iter) {
    const float trial =
        peak != 0.0f ? -peak / (limit - 1 + 0.25f * iter) : 1.0f;
    const float q = fminf(limit - 1, fmaxf(-limit, rintf(x / trial)));
    float xy = x * q;
    float xx = q * q;
#pragma unroll
    for (int d = 16; d; d /= 2) {
      xy += __shfl_xor(xy, d, 32);
      xx += __shfl_xor(xx, d, 32);
    }
    const float s = xx != 0.0f ? bf16_to_f32(f32_to_bf16(xy / xx)) : 0.0f;
    const float diff = x - q * s;
    float mse = diff * diff;
#pragma unroll
    for (int d = 16; d; d /= 2) {
      mse += __shfl_xor(mse, d, 32);
    }
    if (mse < err) {
      best = s;
      err = mse;
    }
  }
  const int q = best != 0.0f
      ? static_cast<int>(fminf(
            limit - 1, fmaxf(-limit, rintf(x / best))))
      : 0;
  if ((i & 31u) == 0u) {
    scales_dst[i / 32u] = f32_to_bf16(best);
  }
  uint64_t word =
      static_cast<uint64_t>(q & ((1 << Bits) - 1)) << ((i & 7u) * Bits);
#pragma unroll
  for (int d = 4; d; d /= 2) {
    word |= __shfl_xor(word, d, 8);
  }
  if (i & 7u) return;
  const unsigned row = i / static_cast<unsigned>(k);
  const unsigned j = i % static_cast<unsigned>(k);
  const unsigned index = low_offset(row, j, static_cast<unsigned>(k)) / 8u;
  reinterpret_cast<uint32_t*>(low_dst)[index] = static_cast<uint32_t>(word);
  if constexpr (Bits == 5) {
    extra_dst[index] = static_cast<uint8_t>(word >> 32);
  } else if constexpr (Bits == 6) {
    reinterpret_cast<uint16_t*>(extra_dst)[index] =
        static_cast<uint16_t>(word >> 32);
  } else if constexpr (Bits == 8) {
    reinterpret_cast<uint32_t*>(extra_dst)[index] =
        static_cast<uint32_t>(word >> 32);
  }
}

template <int Bits>
hipError_t launch_pack_low(
    const uint16_t* src, uint8_t* low_dst, uint8_t* extra_dst,
    uint16_t* scales_dst, int n, int k, hipStream_t stream) {
  const int grid = n * k / 256;
  nemochonk_pack_low_groups_kernel<Bits>
      <<<grid, 256, 0, stream>>>(src, low_dst, extra_dst, scales_dst, n, k);
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_pack_g32(
    const uint16_t* src,
    uint8_t* low_dst,
    uint8_t* extra_dst,
    uint16_t* scales_dst,
    int n,
    int k,
    int bits,
    hipStream_t stream) {
  if (!src || !low_dst || !scales_dst || n <= 0 || k <= 0 ||
      (n % 32) != 0 || (k % 128) != 0) {
    return hipErrorInvalidValue;
  }
  if (bits != 4 && !extra_dst) return hipErrorInvalidValue;
  if (bits == 4) {
    return launch_pack_low<4>(src, low_dst, extra_dst, scales_dst, n, k, stream);
  }
  if (bits == 5) {
    return launch_pack_low<5>(src, low_dst, extra_dst, scales_dst, n, k, stream);
  }
  if (bits == 6) {
    return launch_pack_low<6>(src, low_dst, extra_dst, scales_dst, n, k, stream);
  }
  if (bits == 8) {
    return launch_pack_low<8>(src, low_dst, extra_dst, scales_dst, n, k, stream);
  }
  return hipErrorInvalidValue;
}

// ---------------------------------------------------------------------------
// Banded draft head (P0-2a)
// ---------------------------------------------------------------------------
// Score the first `prefix` vocabulary rows in full Q4, then rank each
// remaining 32-ID band by the prior target row and score only the band
// winner.  This mirrors Crucible's DraftScreenBands (g64.h, v0.51.3) with
// hipEngine's G32 packed layout and BF16 activation contract.

__device__ __forceinline__ float lowp_dot_row(
    const uint16_t* __restrict__ xrow,
    const uint8_t* __restrict__ values,
    const uint16_t* __restrict__ scales,
    unsigned out_row,
    int k,
    int lane) {
  float sum = 0.0f;
  for (int j = lane * 16; j < k; j += 512) {
    const unsigned pos =
        low_offset(out_row, static_cast<unsigned>(j), static_cast<unsigned>(k));
    const unsigned idx = pos / 16u;
    const uint2 lo = *reinterpret_cast<const uint2*>(values + idx * 8u);
    const uint32_t words[2] = {lo.x, lo.y};
    float weight[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      weight[t] = low_value<4>(words[t / 8], 0u, t);
    }
    const float scale = bf16_to_f32(
        scales[(static_cast<size_t>(out_row) * k + j) / 32]);
    float xv[16];
    load_bf16x16(xrow + j, xv);
    float p0 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    float p3 = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; t += 4) {
      p0 = fmaf(weight[t], xv[t], p0);
      p1 = fmaf(weight[t + 1], xv[t + 1], p1);
      p2 = fmaf(weight[t + 2], xv[t + 2], p2);
      p3 = fmaf(weight[t + 3], xv[t + 3], p3);
    }
    sum = fmaf((p0 + p1) + (p2 + p3), scale, sum);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum += __shfl_xor_sync(0xffffffffffffffffULL, sum, d);
  }
  return sum;
}

__global__ void __launch_bounds__(128) nemochonk_draft_band_ids_kernel(
    const float* __restrict__ prior,
    int32_t* __restrict__ ids,
    int prefix,
    int vocab,
    int bands) {
  constexpr int kWaves = 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int band = static_cast<int>(blockIdx.x) * kWaves + warp;
  if (band >= bands) return;
  const int index = prefix + band * 32 + lane;
  const float v = index < vocab ? prior[index] : -INFINITY;
  float peak = v;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffffffffffULL, peak, d));
  }
  const unsigned mask = __ballot_sync(0xffffffffffffffffULL, v == peak);
  const int selected = mask ? (__ffs(static_cast<int>(mask)) - 1) : 0;
  if (lane == 0) {
    ids[band] = prefix + band * 32 + selected;
  }
}

__global__ void __launch_bounds__(128) nemochonk_lowp_selected_rows_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ values,
    const uint16_t* __restrict__ scales,
    const int32_t* __restrict__ row_ids,
    float* __restrict__ out,
    int rows,
    int count,
    int k) {
  constexpr int kWaves = 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int slot = static_cast<int>(blockIdx.x) * kWaves + warp;
  if (slot >= count) return;
  const int32_t out_row = row_ids[static_cast<size_t>(row) * count + slot];
  const uint16_t* __restrict__ xrow =
      x + static_cast<size_t>(row) * k;
  const float v = lowp_dot_row(
      xrow, values, scales, static_cast<unsigned>(out_row), k, lane);
  if (lane == 0) {
    out[static_cast<size_t>(row) * count + slot] = v;
  }
}

// ``out_probs`` takes the softmax probability of the winner among the scored rows.
// Every thread keeps the sum of exp(score - its best), rescaled when the best changes.
__global__ void __launch_bounds__(256) nemochonk_draft_select_kernel(
    const float* __restrict__ prefix_logits,
    int prefix_count,
    const float* __restrict__ tail_scores,
    const int32_t* __restrict__ tail_ids,
    int tail_count,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const float* p = prefix_logits + static_cast<size_t>(row) * prefix_count;
  const float* t = tail_scores + static_cast<size_t>(row) * tail_count;
  const int32_t* ti = tail_ids + static_cast<size_t>(row) * tail_count;
  float best = -INFINITY;
  int32_t best_id = 0;
  float mass = 0.0f;
  const auto add = [&](float value, float weight) {
    if (value == -INFINITY) return;
    mass = value > best ? mass * expf(best - value) + weight
                        : mass + weight * expf(value - best);
  };
  for (int i = tid; i < prefix_count; i += blockDim.x) {
    const float value = p[i];
    add(value, 1.0f);
    if (value > best || (value == best && i < best_id)) {
      best = value;
      best_id = i;
    }
  }
  for (int i = tid; i < tail_count; i += blockDim.x) {
    const float value = t[i];
    const int32_t id = ti[i];
    add(value, 1.0f);
    if (value > best || (value == best && id < best_id)) {
      best = value;
      best_id = id;
    }
  }
  __shared__ float sval[32];
  __shared__ float smass[32];
  __shared__ int32_t sid[32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffffffffffULL, best, d);
    const int32_t oi = __shfl_xor_sync(0xffffffffffffffffULL, best_id, d);
    add(ov, __shfl_xor_sync(0xffffffffffffffffULL, mass, d));
    if (ov > best || (ov == best && oi < best_id)) {
      best = ov;
      best_id = oi;
    }
  }
  if (lane == 0) {
    sval[warp] = best;
    smass[warp] = mass;
    sid[warp] = best_id;
  }
  __syncthreads();
  if (warp != 0) return;
  best = lane < (blockDim.x >> 5) ? sval[lane] : -INFINITY;
  best_id = lane < (blockDim.x >> 5) ? sid[lane] : 0;
  mass = lane < (blockDim.x >> 5) ? smass[lane] : 0.0f;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffffffffffULL, best, d);
    const int32_t oi = __shfl_xor_sync(0xffffffffffffffffULL, best_id, d);
    add(ov, __shfl_xor_sync(0xffffffffffffffffULL, mass, d));
    if (ov > best || (ov == best && oi < best_id)) {
      best = ov;
      best_id = oi;
    }
  }
  if (lane == 0) {
    out_ids[row] = best_id;
    if (out_probs) out_probs[row] = 1.0f / mass;
  }
}

extern "C" int hipengine_nemochonk_lowp_draft_argmax(
    const uint16_t* x,
    const uint8_t* values,
    const uint16_t* scales,
    const float* prior,
    int rows,
    int hidden,
    int vocab,
    int prefix,
    int tail_count,
    float* prefix_logits,
    int32_t* tail_ids,
    float* tail_scores,
    int32_t* out_ids,
    float* out_probs,
    hipStream_t stream) {
  if (!x || !values || !scales || !prior || rows < 1 || rows > 8 ||
      hidden <= 0 || (hidden % 128) != 0 || vocab <= 0 ||
      prefix <= 0 || (prefix % 32) != 0 || prefix >= vocab ||
      tail_count <= 0 || (vocab - prefix) != tail_count * 32 ||
      !prefix_logits || !tail_ids || !tail_scores || !out_ids) {
    return hipErrorInvalidValue;
  }
  // Full Q4 scores for the prefix rows.
  auto launch_prefix = [&](int r) {
    const int blocks = (prefix + 3) / 4;
    nemochonk_lowp_gemv_kernel<4, 1>
        <<<blocks, 128, 0, stream>>>(x, values, scales, prefix_logits,
                                     1, prefix, hidden, 1);
    return hipGetLastError();
  };
  // The generic kernel computes one row per wave and writes contiguous
  // rows; call it once per input row with the row's hidden slice.
  for (int r = 0; r < rows; ++r) {
    const int blocks = (prefix + 3) / 4;
    nemochonk_lowp_gemv_kernel<4, 1>
        <<<blocks, 128, 0, stream>>>(
            x + static_cast<size_t>(r) * hidden, values, scales,
            prefix_logits + static_cast<size_t>(r) * prefix, 1, prefix,
            hidden, 1);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    const int band_blocks = (tail_count + 3) / 4;
    nemochonk_draft_band_ids_kernel<<<band_blocks, 128, 0, stream>>>(
        prior + static_cast<size_t>(r) * vocab,
        tail_ids + static_cast<size_t>(r) * tail_count, prefix, vocab,
        tail_count);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  const int selected_blocks = (tail_count + 3) / 4;
  nemochonk_lowp_selected_rows_kernel<<<dim3(selected_blocks, rows), 128, 0,
                                        stream>>>(
      x, values, scales, tail_ids, tail_scores, rows, tail_count, hidden);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return status;
  nemochonk_draft_select_kernel<<<rows, 256, 0, stream>>>(
      prefix_logits, prefix, tail_scores, tail_ids, tail_count, out_ids,
      out_probs, rows);
  return hipGetLastError();
}
