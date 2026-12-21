// Expand G32 low-bit weights (Q4/Q5/Q6) into a panel-ordered BF16 tile
// buffer and run a BF16 WMMA tile product on it.  Ported from Crucible's
// ExpandTile/TileProduct (Apache-2.0, engine/model/nemochonk/kernels/g32.h
// at v0.51.3/b8d0cec), adapted to hipEngine's G32 layout and BF16 output.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t value) {
  union { uint32_t u32; float f32; } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
  union { float f32; uint32_t u32; } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

__device__ __forceinline__ unsigned low_offset(
    unsigned row, unsigned j, unsigned k) {
  return (row & ~31u) * k + (j >> 7) * 4096u + (row & 31u) * 128u + (j & 127u);
}

__device__ __forceinline__ uint4 q4_unpack(unsigned word, float scale) {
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
__device__ __forceinline__ void unpack16(
    const uint8_t* __restrict__ values,
    const uint8_t* __restrict__ extra,
    unsigned elem_index,
    float scale,
    uint4 (&out)[2]) {
  if constexpr (Bits == 4) {
    const uint2 words = *reinterpret_cast<const uint2*>(values + (elem_index >> 1));
    out[0] = q4_unpack(words.x, scale);
    out[1] = q4_unpack(words.y, scale);
  } else {
    const uint2 words = *reinterpret_cast<const uint2*>(values + (elem_index >> 1));
    uint32_t hi = 0;
    if constexpr (Bits == 5) {
      hi = *reinterpret_cast<const uint16_t*>(extra + (elem_index >> 3));
    } else {
      hi = *reinterpret_cast<const uint32_t*>(extra + ((elem_index >> 3) * 2));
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
}

template <int Bits>
__global__ void __launch_bounds__(256) lowp_expand_kernel(
    const uint8_t* __restrict__ values,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__ dst,
    int n,
    int k) {
  const unsigned total = static_cast<unsigned>(n) * static_cast<unsigned>(k) / 16u;
  const unsigned t = blockIdx.x * 256u + threadIdx.x;
  if (t >= total) return;
  const unsigned row = t % 128u;
  const unsigned col = t / 128u;
  const unsigned k16 = static_cast<unsigned>(k) >> 4;
  const unsigned tile = col / k16;
  const unsigned j = col % k16;
  const unsigned wrow = tile * 128u + row;
  const unsigned kk = j * 16u;
  const unsigned loff = low_offset(wrow, kk, static_cast<unsigned>(k));
  const float scale = bf16_to_f32(
      scales[static_cast<int64_t>(wrow) * (k >> 5) + (kk >> 5)]);
  const uint8_t* extra = values + static_cast<int64_t>(n) * k / 2;
  uint4 out[2];
  unpack16<Bits>(values, extra, loff, scale, out);
  uint4* d = reinterpret_cast<uint4*>(dst);
  const size_t base = static_cast<size_t>(col) * 256u + row;
  d[base] = out[0];
  d[base + 128u] = out[1];
}

typedef uint16_t bf16x16_t __attribute__((ext_vector_type(16)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ bf16x16_t join_b(const uint4 (&plane)[4][128], int col, int p) {
  const uint4 pair[2] = {plane[p][col], plane[p + 1][col]};
  bf16x16_t out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

template <int Rows>
__global__ void __launch_bounds__(Rows) bf16_tile_product_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int rows,
    int n,
    int k) {
  static_assert(Rows == 128 || Rows == 256);
  constexpr int group = 512 / Rows;
  __shared__ uint4 a[Rows / 128][4][128];
  __shared__ uint4 b[4][128];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int col_tiles = n / 128;
  const int row_tiles = (rows + Rows - 1) / Rows;
  int cx, ry;
  if (row_tiles % group == 0) {
    const int pair = static_cast<int>(blockIdx.x) / group;
    cx = pair % col_tiles;
    ry = (pair / col_tiles) * group + static_cast<int>(blockIdx.x) % group;
  } else {
    cx = static_cast<int>(blockIdx.x) % col_tiles;
    ry = static_cast<int>(blockIdx.x) / col_tiles;
  }
  const int row_base = ry * Rows;
  const int r0 = (t / 64) * 64;
  const int c0 = ((t / 32) & 1) * 64 + (lane & 15);
  const uint4* wv = reinterpret_cast<const uint4*>(w) +
      static_cast<size_t>(cx) * static_cast<size_t>(k / 32) * 512u;
  uint4 ra[4];
  uint4 rb[group];
  auto read = [&](int j) {
    const int row = row_base + t;
    if (row < rows) {
      const uint16_t* src = x + static_cast<int64_t>(row) * k + j * 32;
      ra[0] = *reinterpret_cast<const uint4*>(src);
      ra[1] = *reinterpret_cast<const uint4*>(src + 8);
      ra[2] = *reinterpret_cast<const uint4*>(src + 16);
      ra[3] = *reinterpret_cast<const uint4*>(src + 24);
    } else {
      ra[0] = ra[1] = ra[2] = ra[3] = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < group; ++i) {
      rb[i] = wv[j * 512 + i * Rows + t];
    }
  };
  f32x8_t acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }
  read(0);
#pragma unroll 1
  for (int j = 0; j < k / 32; ++j) {
    __syncthreads();
    if constexpr (Rows == 256) {
      const int half = t >> 7;
      const int r = t & 127;
#pragma unroll
      for (int p = 0; p < 4; ++p) a[half][p][r] = ra[p];
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) a[0][p][t] = ra[p];
    }
#pragma unroll
    for (int i = 0; i < group; ++i) {
      const int idx = i * Rows + t;
      b[idx >> 7][idx & 127] = rb[i];
    }
    if (j + 1 < k / 32) read(j + 1);
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      bf16x16_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bb[h] = join_b(b, c0 + 16 * h, p);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        bf16x16_t aa;
        if constexpr (Rows == 256) {
          const int rr = (r0 & 127) + 16 * i + (lane & 15);
          const uint4 pair[2] = {a[r0 >> 7][p][rr],
                                 a[r0 >> 7][p + 1][rr]};
          __builtin_memcpy(&aa, pair, sizeof(aa));
        } else {
          const int rr = r0 + 16 * i + (lane & 15);
          const uint4 pair[2] = {a[0][p][rr], a[0][p + 1][rr]};
          __builtin_memcpy(&aa, pair, sizeof(aa));
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              aa, bb[h], acc[i][h]);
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
      const int col = cx * 128 + c0 + 16 * h;
      if (col < n) {
        out[static_cast<int64_t>(row) * n + col] =
            f32_to_bf16(acc[i / 8][h][i % 8]);
      }
    }
  }
}

__global__ void __launch_bounds__(256) bf16_pack_input_kernel(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ dst,
    int rows,
    int k) {
  __shared__ uint4 tile[4][128];
  const int strip = static_cast<int>(blockIdx.x);
  const int row_tile = static_cast<int>(blockIdx.y);
  const int t = threadIdx.x;
  const int strips = k / 32;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = t + i * 256;
    const int row = idx >> 2;
    const int p = idx & 3;
    const int src_row = row_tile * 128 + row;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (src_row < rows) {
      v = *reinterpret_cast<const uint4*>(
          x + static_cast<int64_t>(src_row) * k +
          static_cast<int64_t>(strip) * 32 + p * 8);
    }
    tile[p][row] = v;
  }
  __syncthreads();
  uint4* d = reinterpret_cast<uint4*>(dst) +
      (static_cast<size_t>(row_tile) * strips + strip) * 512u;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = t + i * 256;
    d[idx] = tile[idx >> 7][idx & 127];
  }
}

template <int Rows>
__global__ void __launch_bounds__(Rows) bf16_tile_product_packed_kernel(
    const uint16_t* __restrict__ xp,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int rows,
    int n,
    int k) {
  static_assert(Rows == 128 || Rows == 256);
  constexpr int group = 512 / Rows;
  __shared__ uint4 a[2][Rows / 128][4][128];
  __shared__ uint4 b[2][4][128];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int col_tiles = n / 128;
  const int row_tiles = (rows + Rows - 1) / Rows;
  int cx, ry;
  if (row_tiles % group == 0) {
    const int pair = static_cast<int>(blockIdx.x) / group;
    cx = pair % col_tiles;
    ry = (pair / col_tiles) * group + static_cast<int>(blockIdx.x) % group;
  } else {
    cx = static_cast<int>(blockIdx.x) % col_tiles;
    ry = static_cast<int>(blockIdx.x) / col_tiles;
  }
  const int row_base = ry * Rows;
  const int r0 = (t / 64) * 64;
  const int c0 = ((t / 32) & 1) * 64 + (lane & 15);
  const uint4* xv = reinterpret_cast<const uint4*>(xp);
  const size_t x_tile_stride = static_cast<size_t>(k / 32) * 512u;
  const uint4* x0 = xv + static_cast<size_t>(ry * (Rows / 128)) * x_tile_stride;
  const uint4* x1 = xv + static_cast<size_t>(ry * (Rows / 128) + 1) * x_tile_stride;
  const uint4* wv = reinterpret_cast<const uint4*>(w) +
      static_cast<size_t>(cx) * static_cast<size_t>(k / 32) * 512u;
  uint4 ra0, ra1, ra2, ra3;
  uint4 rb0, rb1, rb2, rb3;
  auto read = [&](int j) {
    const int base = j * 512 + t;
    if constexpr (Rows == 256) {
      ra0 = x0[base];
      ra1 = x0[base + 256];
      ra2 = x1[base];
      ra3 = x1[base + 256];
      rb0 = wv[base];
      rb1 = wv[base + 256];
    } else {
      ra0 = x0[base];
      ra1 = x0[base + 128];
      ra2 = x0[base + 256];
      ra3 = x0[base + 384];
      rb0 = wv[base];
      rb1 = wv[base + 128];
      rb2 = wv[base + 256];
      rb3 = wv[base + 384];
    }
  };
  auto store = [&](int buf) {
    if constexpr (Rows == 256) {
      const int p = t >> 7;
      const int r = t & 127;
      a[buf][0][p][r] = ra0;
      a[buf][0][p + 2][r] = ra1;
      a[buf][1][p][r] = ra2;
      a[buf][1][p + 2][r] = ra3;
      b[buf][p][r] = rb0;
      b[buf][p + 2][r] = rb1;
    } else {
      a[buf][0][0][t] = ra0;
      a[buf][0][1][t] = ra1;
      a[buf][0][2][t] = ra2;
      a[buf][0][3][t] = ra3;
      b[buf][0][t] = rb0;
      b[buf][1][t] = rb1;
      b[buf][2][t] = rb2;
      b[buf][3][t] = rb3;
    }
  };
  f32x8_t acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }
  const int strips = k / 32;
  read(0);
  store(0);
  if (strips > 1) read(1);
  __syncthreads();
#pragma unroll 1
  for (int j = 0; j < strips; ++j) {
    const int lds = j & 1;
    if (j + 1 < strips) store(lds ^ 1);
    if (j + 2 < strips) read(j + 2);
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      bf16x16_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bb[h] = join_b(b[lds], c0 + 16 * h, p);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        bf16x16_t aa;
        if constexpr (Rows == 256) {
          const int rr = (r0 & 127) + 16 * i + (lane & 15);
          const uint4 pair[2] = {a[lds][r0 >> 7][p][rr],
                                 a[lds][r0 >> 7][p + 1][rr]};
          __builtin_memcpy(&aa, pair, sizeof(aa));
        } else {
          const int rr = r0 + 16 * i + (lane & 15);
          const uint4 pair[2] = {a[lds][0][p][rr], a[lds][0][p + 1][rr]};
          __builtin_memcpy(&aa, pair, sizeof(aa));
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              aa, bb[h], acc[i][h]);
        }
      }
    }
    if (j + 1 < strips) __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int row = row_base + r0 + 2 * i + (lane >> 4);
    if (row >= rows) continue;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int col = cx * 128 + c0 + 16 * h;
      if (col < n) {
        out[static_cast<int64_t>(row) * n + col] =
            f32_to_bf16(acc[i / 8][h][i % 8]);
      }
    }
  }
}

__global__ void __launch_bounds__(256) bf16_tile_product_packed_act_kernel(
    const uint16_t* __restrict__ xp,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out_packed,
    const uint16_t* __restrict__ activation,
    int rows,
    int n,
    int k) {
  constexpr int Rows = 256;
  constexpr int group = 2;
  __shared__ uint4 a[2][2][4][128];
  __shared__ uint4 b[2][4][128];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int col_tiles = n / 128;
  const int row_tiles = (rows + Rows - 1) / Rows;
  int cx, ry;
  if (row_tiles % group == 0) {
    const int pair = static_cast<int>(blockIdx.x) / group;
    cx = pair % col_tiles;
    ry = (pair / col_tiles) * group + static_cast<int>(blockIdx.x) % group;
  } else {
    cx = static_cast<int>(blockIdx.x) % col_tiles;
    ry = static_cast<int>(blockIdx.x) / col_tiles;
  }
  const int row_base = ry * Rows;
  const int r0 = (t / 64) * 64;
  const int c0 = ((t / 32) & 1) * 64 + (lane & 15);
  const uint4* xv = reinterpret_cast<const uint4*>(xp);
  const size_t x_tile_stride = static_cast<size_t>(k / 32) * 512u;
  const uint4* x0 = xv + static_cast<size_t>(ry * 2) * x_tile_stride;
  const uint4* x1 = xv + static_cast<size_t>(ry * 2 + 1) * x_tile_stride;
  const uint4* wv = reinterpret_cast<const uint4*>(w) +
      static_cast<size_t>(cx) * static_cast<size_t>(k / 32) * 512u;
  uint4 ra0, ra1, ra2, ra3;
  uint4 rb0, rb1;
  auto read = [&](int j) {
    const int base = j * 512 + t;
    ra0 = x0[base];
    ra1 = x0[base + 256];
    ra2 = x1[base];
    ra3 = x1[base + 256];
    rb0 = wv[base];
    rb1 = wv[base + 256];
  };
  auto store = [&](int buf) {
    const int p = t >> 7;
    const int r = t & 127;
    a[buf][0][p][r] = ra0;
    a[buf][0][p + 2][r] = ra1;
    a[buf][1][p][r] = ra2;
    a[buf][1][p + 2][r] = ra3;
    b[buf][p][r] = rb0;
    b[buf][p + 2][r] = rb1;
  };
  f32x8_t acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][h][v] = 0.0f;
    }
  }
  const int strips = k / 32;
  read(0);
  store(0);
  if (strips > 1) read(1);
  __syncthreads();
#pragma unroll 1
  for (int j = 0; j < strips; ++j) {
    const int lds = j & 1;
    if (j + 1 < strips) store(lds ^ 1);
    if (j + 2 < strips) read(j + 2);
#pragma unroll
    for (int pp = 0; pp < 4; pp += 2) {
      bf16x16_t bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bb[h] = join_b(b[lds], c0 + 16 * h, pp);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rr = (r0 & 127) + 16 * i + (lane & 15);
        const uint4 pair[2] = {a[lds][r0 >> 7][pp][rr],
                               a[lds][r0 >> 7][pp + 1][rr]};
        bf16x16_t aa;
        __builtin_memcpy(&aa, pair, sizeof(aa));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              aa, bb[h], acc[i][h]);
        }
      }
    }
    if (j + 1 < strips) __syncthreads();
  }
  const int strips_out = n / 32;
  uint16_t* dst = out_packed;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int row = row_base + r0 + 2 * i + (lane >> 4);
    if (row >= rows) continue;
    const int rowtile = row >> 7;
    const int rr = row & 127;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int col = cx * 128 + c0 + 16 * h;
      const int strip = col >> 5;
      const int within = col & 31;
      const int pp = within >> 3;
      const int elem = within & 7;
      const size_t u4idx =
          (static_cast<size_t>(rowtile) * strips_out + strip) * 512u +
          static_cast<size_t>(pp) * 128u + rr;
      dst[u4idx * 8u + elem] =
          activation[f32_to_bf16(acc[i / 8][h][i % 8])];
    }
  }
}

}  // namespace

extern "C" int hipengine_nemochonk_lowp_expand(
    const uint8_t* values,
    const uint16_t* scales,
    uint16_t* dst,
    int n,
    int k,
    int bits,
    hipStream_t stream) {
  if (!values || !scales || !dst || n <= 0 || k <= 0 ||
      (n % 128) != 0 || (k % 128) != 0 || bits < 4 || bits > 6) {
    return hipErrorInvalidValue;
  }
  const unsigned total = static_cast<unsigned>(n) * static_cast<unsigned>(k) / 16u;
  const unsigned blocks = (total + 255u) / 256u;
  if (bits == 4) {
    lowp_expand_kernel<4><<<blocks, 256, 0, stream>>>(values, scales, dst, n, k);
  } else if (bits == 5) {
    lowp_expand_kernel<5><<<blocks, 256, 0, stream>>>(values, scales, dst, n, k);
  } else {
    lowp_expand_kernel<6><<<blocks, 256, 0, stream>>>(values, scales, dst, n, k);
  }
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_bf16_tile_product(
    const uint16_t* x,
    const uint16_t* w,
    uint16_t* out,
    int rows,
    int n,
    int k,
    int rows_tile,
    hipStream_t stream) {
  if (!x || !w || !out || rows <= 0 || n <= 0 || k <= 0 ||
      (n % 128) != 0 || (k % 32) != 0 || (rows_tile != 128 && rows_tile != 256)) {
    return hipErrorInvalidValue;
  }
  const int col_tiles = n / 128;
  const int row_tiles = (rows + rows_tile - 1) / rows_tile;
  const unsigned blocks = static_cast<unsigned>(col_tiles * row_tiles);
  if (rows_tile == 128) {
    bf16_tile_product_kernel<128><<<blocks, 128, 0, stream>>>(x, w, out, rows, n, k);
  } else {
    bf16_tile_product_kernel<256><<<blocks, 256, 0, stream>>>(x, w, out, rows, n, k);
  }
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_bf16_pack_input(
    const uint16_t* x,
    uint16_t* dst,
    int rows,
    int k,
    hipStream_t stream) {
  if (!x || !dst || rows <= 0 || k <= 0 || (k % 32) != 0) {
    return hipErrorInvalidValue;
  }
  const unsigned strips = static_cast<unsigned>(k) / 32u;
  const unsigned row_tiles = ((static_cast<unsigned>(rows) + 255u) / 256u) * 2u;
  bf16_pack_input_kernel<<<dim3(strips, row_tiles), 256, 0, stream>>>(x, dst, rows, k);
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_bf16_tile_product_packed(
    const uint16_t* xp,
    const uint16_t* w,
    uint16_t* out,
    int rows,
    int n,
    int k,
    int rows_tile,
    hipStream_t stream) {
  if (!xp || !w || !out || rows <= 0 || n <= 0 || k <= 0 ||
      (n % 128) != 0 || (k % 32) != 0 || (rows_tile != 128 && rows_tile != 256)) {
    return hipErrorInvalidValue;
  }
  const int col_tiles = n / 128;
  const int row_tiles = (rows + rows_tile - 1) / rows_tile;
  const unsigned blocks = static_cast<unsigned>(col_tiles * row_tiles);
  if (rows_tile == 128) {
    bf16_tile_product_packed_kernel<128><<<blocks, 128, 0, stream>>>(xp, w, out, rows, n, k);
  } else {
    bf16_tile_product_packed_kernel<256><<<blocks, 256, 0, stream>>>(xp, w, out, rows, n, k);
  }
  return hipGetLastError();
}

extern "C" int hipengine_nemochonk_bf16_tile_product_packed_act(
    const uint16_t* xp,
    const uint16_t* w,
    uint16_t* out_packed,
    const uint16_t* activation,
    int rows,
    int n,
    int k,
    hipStream_t stream) {
  if (!xp || !w || !out_packed || !activation || rows <= 0 ||
      n <= 0 || k <= 0 || (n % 128) != 0 || (k % 32) != 0) {
    return hipErrorInvalidValue;
  }
  const int col_tiles = n / 128;
  const int row_tiles = (rows + 255) / 256;
  const unsigned blocks = static_cast<unsigned>(col_tiles * row_tiles);
  bf16_tile_product_packed_act_kernel<<<blocks, 256, 0, stream>>>(
      xp, w, out_packed, activation, rows, n, k);
  return hipGetLastError();
}
