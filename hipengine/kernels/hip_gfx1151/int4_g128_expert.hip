// Routed experts on symmetric INT4 group-128 weights for gfx1151.
//
// One expert is [n][k / 2] code bytes followed by [n][k / 128] BF16 scales. A
// code byte holds the even value in its low nibble and the odd value in its high
// nibble, both offset binary (q + 8). Decode moves a nibble to the top of its
// byte and flips the sign bit, giving 16 * q as a signed byte. Prefill applies
// the offset and scale in one FP16 fma. Neither needs a sum correction.
//
// Activations are reordered to match: each 32-value block is staged as its even
// values, then its odd values, and one 16-byte weight load feeds both halves.
#include <hip/hip_runtime.h>
#include <stdint.h>

using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8 = float __attribute__((ext_vector_type(8)));

namespace {
constexpr int kSuper = 256;  // values sharing one activation scale in prefill

__device__ __forceinline__ float bf16_at(const uint16_t *p, int i) { return __uint_as_float((uint32_t)p[i] << 16); }
__device__ __forceinline__ uint32_t low_codes(uint32_t v) { return ((v << 4) & 0xF0F0F0F0u) ^ 0x80808080u; }
__device__ __forceinline__ uint32_t high_codes(uint32_t v) { return (v & 0xF0F0F0F0u) ^ 0x80808080u; }
__device__ __forceinline__ int64_t expert_size(int n, int k) { return (int64_t)n * (k / 2 + k / 128 * 2); }

__device__ __forceinline__ float swiglu(float g, float u, float limit) {
  if (limit != 0.f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  // Same stable sigmoid and multiply order as hy4_swiglu_f32.
  const float z = expf(-fabsf(g));
  const float sigmoid = g >= 0.f ? 1.f / (1.f + z) : z / (1.f + z);
  return (g * sigmoid) * u;
}

// ---------------------------------------------------------------- prefill

// Staged activations are [step][row][32], or [row][step][32] if experts pick their rows from them: then one row fills
// whole cache lines. Those rows are a line further apart than they are long, or rows read together would meet in a
// quarter of the memory channels.
__device__ __forceinline__ int picked_pitch(int ns) { return (8 * ns + 2) * 32; }

// One wave per (row, 256 values). A power-of-two scale puts |v| < 512.
__global__ void stage_g128(const float *__restrict__ x, const int *__restrict__ mask, _Float16 *__restrict__ parts,
                           float *__restrict__ scale, int rows, int ns, bool by_row) {
  const int lane = threadIdx.x & 31, slot = (lane >> 1) | ((lane & 1) << 4);
  const int64_t ix = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (ix >= (int64_t)rows * ns) return;
  const int row = ix / ns, sb = ix % ns;
  float v[8] = {}, peak = 0.f;
  if (!mask || mask[row]) {
    const float *in = x + ((int64_t)row * ns + sb) * kSuper + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = in[j * 32];
      peak = fmaxf(peak, fabsf(v[j]));
    }
  }
#pragma unroll
  for (int m = 16; m; m >>= 1) peak = fmaxf(peak, __shfl_xor(peak, m, 32));
  const int exponent = max(-118, (int)(__float_as_uint(peak) >> 23) - 127 - 8);
  const float inv = __uint_as_float((uint32_t)(127 - exponent) << 23);
  if (!lane) scale[(int64_t)sb * rows + row] = __uint_as_float((uint32_t)(127 + exponent - 4) << 23);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    parts[(by_row ? (int64_t)row * picked_pitch(ns) + (sb * 8 + j) * 32 : (((int64_t)sb * 8 + j) * rows + row) * 32) + slot] =
        (_Float16)(v[j] * inv);
}


// 1024 + each byte as FP16: a byte is the low part of the mantissa, and 0x64 the upper half.
__device__ __forceinline__ h16 widen(uint4 w) {
  union { uint32_t u[8]; h16 h; } r;
  const uint32_t in[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r.u[2 * i] = __builtin_amdgcn_perm(0x64646464u, in[i], 0x04010400u);
    r.u[2 * i + 1] = __builtin_amdgcn_perm(0x64646464u, in[i], 0x04030402u);
  }
  return r.h;
}

__device__ __forceinline__ f8 dot(h16 a, h16 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// Picks compact rows from rows staged by_row: [row][step][32] into [step][row][32].
__global__ void gather_g128(const _Float16 *__restrict__ parts, const float *__restrict__ scale, const int *__restrict__ source,
                            _Float16 *__restrict__ out, float *__restrict__ out_scale, int sources, int rows, int ns) {
  using h8 = _Float16 __attribute__((ext_vector_type(8)));
  const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, sb = blockIdx.y;
  if (row >= rows) return;
  const int from = source[row], step = lane >> 2, quarter = lane & 3;
  reinterpret_cast<h8 *>(out)[(((int64_t)sb * 8 + step) * rows + row) * 4 + quarter] =
      reinterpret_cast<const h8 *>(parts + (int64_t)from * picked_pitch(ns) + sb * 256)[lane];
  if (!lane) out_scale[(int64_t)sb * rows + row] = scale[(int64_t)sb * sources + from];
}

// Where a lane finds its row of each group of eight. Both forms leave the compiler one 32-bit offset that differs
// between lanes, which a load adds for free. A full address for each row takes half as long again.
struct Tile {
  int rows, first;
  __device__ __forceinline__ int row(int g) const { return first + 8 * g; }
  __device__ __forceinline__ int64_t at(int sb, int j, int g) const { return (((int64_t)sb * 8 + j) * rows + first + 8 * g) * 32; }
};
template <int Groups>
struct Picked {
  int rows, source[Groups];
  uint32_t offset[Groups];
  __device__ __forceinline__ int row(int g) const { return source[g]; }
  __device__ __forceinline__ int64_t at(int sb, int j, int g) const { return (int64_t)(sb * 256 + j * 32) + offset[g]; }
};

// B matrices project one input through B weight tensors over the same 32 columns
// and up to four groups of eight rows.
template <int B, int Groups, typename Rows>
__device__ __forceinline__ void accumulate(const _Float16 *__restrict__ parts, const float *__restrict__ scale,
                                           const uint8_t *const (&codes)[B], const uint16_t *const (&ws)[B],
                                           f8 (&acc)[B][Groups], const Rows &from, int ns) {
  for (int sb = 0; sb < ns; ++sb) {
    float ad[Groups][8];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      const float a = scale[(int64_t)sb * from.rows + from.row(g)];
#pragma unroll
      for (int s = 0; s < 8; ++s) ad[g][s] = __shfl(a, 2 * s, 32);
    }
    // One scale for the block: the smaller group's ratio goes into its FP16 weights.
    float d[B];
    _Float16 ratio[B][2];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float d0 = bf16_at(ws[b], sb * 2), d1 = bf16_at(ws[b], sb * 2 + 1);
      d[b] = fmaxf(fmaxf(fabsf(d0), fabsf(d1)), 0x1p-126f);
      const float inv = 1.f / d[b];
      ratio[b][0] = (_Float16)(d0 * inv);
      ratio[b][1] = (_Float16)(d1 * inv);
    }
    f8 sum[B][Groups] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      h16 even[B], odd[B];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        uint4 w;
        __builtin_memcpy(&w, codes[b] + (sb * 8 + j) * 16, 16);
        const _Float16 r = ratio[b][j / 4] * (_Float16)16;
        constexpr uint32_t low = 0x0F0F0F0Fu;
        even[b] = (widen(make_uint4(w.x & low, w.y & low, w.z & low, w.w & low)) - (_Float16)1032) * r;
        odd[b] = (widen(make_uint4(w.x >> 4 & low, w.y >> 4 & low, w.z >> 4 & low, w.w >> 4 & low)) - (_Float16)1032) * r;
      }
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        const h16 *a = reinterpret_cast<const h16 *>(parts + from.at(sb, j, g));
#pragma unroll
        for (int b = 0; b < B; ++b) sum[b][g] = dot(a[1], odd[b], dot(a[0], even[b], sum[b][g]));
      }
    }
#pragma unroll
    for (int b = 0; b < B; ++b)
#pragma unroll
      for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int s = 0; s < 8; ++s) acc[b][g][s] = fmaf(ad[g][s] * d[b], sum[b][g][s], acc[b][g][s]);
  }
}

struct Unit { int col, tile, groups; };

// units[u] = {first tile, tiles, first unit of the expert, units of the expert}. All units of
// an expert take the same columns one after another, while the weights are still cached.
__device__ __forceinline__ Unit unit_of(const int4 *units, const int *tc, int columns) {
  const int b = blockIdx.x;
  const int4 any = units[b / columns];
  const int local = b - any.z * columns;
  const int4 u = units[any.z + local % any.w];
  const int last = tc[u.x + u.y - 1];
  return {local / any.w * 32 + (int)threadIdx.x, u.x, u.y == 2 ? (last <= 8 ? 3 : 4) : last <= 8 ? 1 : 2};
}

template <int Groups, typename Out>
__device__ __forceinline__ void project(const _Float16 *parts, const float *scale, const uint8_t *raw, const int *te,
                                        const int *tc, const int *route, Out *out, int rows, int n, int k,
                                        Unit unit) {
  const int lane = threadIdx.x, col = unit.col, tile = unit.tile, r0 = tile * 16;
  const uint8_t *expert = raw + te[tile] * expert_size(n, k);
  const int c = col < n ? col : 0;
  const uint8_t *const codes[1] = {expert + (int64_t)c * (k / 2)};
  const uint16_t *const ws[1] = {reinterpret_cast<const uint16_t *>(expert + (int64_t)n * (k / 2)) + c * (k / 128)};
  f8 acc[1][Groups] = {};
  accumulate<1, Groups>(parts, scale, codes, ws, acc, Tile{rows, r0 + ((lane & 15) >> 1)}, k / kSuper);
  if (col >= n) return;
  const int count = Groups > 2 ? 16 + tc[tile + 1] : tc[tile];
#pragma unroll
  for (int g = 0; g < Groups; ++g)
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int rel = 8 * g + s;
      if (rel < count) {
        const int y = route ? route[r0 + rel] : r0 + rel;
        if (y >= 0) out[(int64_t)y * n + col] = (Out)acc[0][g][s];
      }
    }
}

template <typename Out>
__global__ __launch_bounds__(32) void expert_g128(const _Float16 *__restrict__ parts, const float *__restrict__ scale,
                                                  const uint8_t *__restrict__ raw, const int *__restrict__ te,
                                                  const int4 *__restrict__ units, const int *__restrict__ tc,
                                                  const int *__restrict__ route, Out *__restrict__ out, int rows,
                                                  int n, int k) {
  const int columns = 1 + (n - 1) / 32;
  const Unit unit = unit_of(units, tc, columns);
  switch (unit.groups) {
    case 1: return project<1>(parts, scale, raw, te, tc, route, out, rows, n, k, unit);
    case 2: return project<2>(parts, scale, raw, te, tc, route, out, rows, n, k, unit);
    case 3: return project<3>(parts, scale, raw, te, tc, route, out, rows, n, k, unit);
    case 4: return project<4>(parts, scale, raw, te, tc, route, out, rows, n, k, unit);
  }
}

template <int Groups, bool Pick>
__device__ __forceinline__ void gate_up_tile(const _Float16 *parts, const float *scale, const uint8_t *gate,
                                             const uint8_t *up, const int *te, const int *tc, const int *source,
                                             int sources, float *out, int rows, int n, int k, float limit, float *packed_scale, float pack, Unit unit) {
  const int lane = threadIdx.x, col = unit.col, tile = unit.tile, r0 = tile * 16;
  const int64_t base = te[tile] * expert_size(n, k), c = col < n ? col : 0;
  const int64_t code = base + c * (k / 2), sc = base + (int64_t)n * (k / 2) + c * (k / 128) * 2;
  const uint8_t *const codes[2] = {gate + code, up + code};
  const uint16_t *const ws[2] = {reinterpret_cast<const uint16_t *>(gate + sc),
                                 reinterpret_cast<const uint16_t *>(up + sc)};
  f8 acc[2][Groups] = {};
  const Tile own{rows, r0 + ((lane & 15) >> 1)};
  if constexpr (Pick) {
    Picked<Groups> from{sources};
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      from.source[g] = source[own.row(g)];
      from.offset[g] = (uint32_t)from.source[g] * picked_pitch(k / kSuper);
    }
    accumulate<2, Groups>(parts, scale, codes, ws, acc, from, k / kSuper);
  } else {
    accumulate<2, Groups>(parts, scale, codes, ws, acc, own, k / kSuper);
  }
  if (col >= n) return;
  const int count = Groups > 2 ? 16 + tc[tile + 1] : tc[tile];
#pragma unroll
  for (int g = 0; g < Groups; ++g)
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (8 * g + s < count) {
        const int row = r0 + 8 * g + s;
        const float y = swiglu(acc[0][g][s], acc[1][g][s], limit);
        if (packed_scale) {  // What stage_g128 would make of y, with one scale for all.
          reinterpret_cast<_Float16 *>(out)[((int64_t)(col / 32) * rows + row) * 32 + ((lane >> 1) | ((lane & 1) << 4))] =
              (_Float16)(y * pack);
          if (col % kSuper == 0) packed_scale[(int64_t)(col / kSuper) * rows + row] = 1.f / (16.f * pack);
        } else {
          out[(int64_t)row * n + col] = y;
        }
      }
}

template <bool Pick>
__global__ __launch_bounds__(32) void expert_gate_up_g128(
    const _Float16 *__restrict__ parts, const float *__restrict__ scale, const uint8_t *__restrict__ gate,
    const uint8_t *__restrict__ up, const int *__restrict__ te, const int4 *__restrict__ units, const int *__restrict__ tc,
    const int *__restrict__ source, int sources, float *__restrict__ out, int rows, int n, int k, float limit,
    float *__restrict__ packed_scale, float pack) {
  const int columns = 1 + (n - 1) / 32;
  const Unit unit = unit_of(units, tc, columns);
  switch (unit.groups) {
    case 1: return gate_up_tile<1, Pick>(parts, scale, gate, up, te, tc, source, sources, out, rows, n, k, limit, packed_scale, pack, unit);
    case 2: return gate_up_tile<2, Pick>(parts, scale, gate, up, te, tc, source, sources, out, rows, n, k, limit, packed_scale, pack, unit);
    case 3: return gate_up_tile<3, Pick>(parts, scale, gate, up, te, tc, source, sources, out, rows, n, k, limit, packed_scale, pack, unit);
    case 4: return gate_up_tile<4, Pick>(parts, scale, gate, up, te, tc, source, sources, out, rows, n, k, limit, packed_scale, pack, unit);
  }
}

// out[token] = sum of weight * values over the token's routes.
__global__ void route_tiles(const int64_t *__restrict__ ids, int *__restrict__ tile_expert, int routes) {
  if ((int)threadIdx.x < routes) tile_expert[threadIdx.x] = (int)ids[threadIdx.x];
}

__global__ void weighted_sum(const _Float16 *__restrict__ values, const float *__restrict__ weights,
                             float *__restrict__ out, int routes, int n) {
  using h4 = _Float16 __attribute__((ext_vector_type(4)));
  const int64_t token = blockIdx.x;
  for (int c = threadIdx.x * 4; c < n; c += blockDim.x * 4) {
    float4 sum = {};
    for (int r = 0; r < routes; ++r) {
      const h4 v = *reinterpret_cast<const h4 *>(values + (token * routes + r) * n + c);
      const float w = weights[token * routes + r];
      sum.x = fmaf(v.x, w, sum.x);
      sum.y = fmaf(v.y, w, sum.y);
      sum.z = fmaf(v.z, w, sum.z);
      sum.w = fmaf(v.w, w, sum.w);
    }
    *reinterpret_cast<float4 *>(out + token * n + c) = sum;
  }
}

// ----------------------------------------------------------------- decode

// int8 codes with one FP32 scale per 32 values. Each eight values are stored as
// four even then four odd ones, matching the two nibble planes of a weight word.
__global__ void stage_dot4(const float *__restrict__ x, int8_t *__restrict__ codes, float *__restrict__ scales,
                           int64_t blocks) {
  const int lane = threadIdx.x & 31;
  const int64_t b = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (b >= blocks) return;
  const float v = x[b * 32 + lane];
  float peak = fabsf(v);
#pragma unroll
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
  const float scale = peak / 127.f, inv = scale > 0.f ? 1.f / scale : 0.f;
  codes[b * 32 + ((lane & ~7) | ((lane & 7) >> 1) | ((lane & 1) << 2))] =
      max(-127, min(127, __float2int_rn(isfinite(inv) ? v * inv : (scale > 0.f ? v / scale : 0.f))));
  if (!lane) scales[b] = scale;
}

// A wave owns one output column. Each lane reads eight code bytes per 512 inputs.
__device__ __forceinline__ float column_dot4(const int4 *codes, const float *scales, const uint2 *w, const uint16_t *ws,
                                             int k) {
  const int lane = threadIdx.x & 31;
  float sum = 0.f;
  for (int b = 0; b < k / 512; ++b) {
    const int i = b * 32 + lane;
    const uint2 p = w[i];
    const int4 x = codes[i];
    int d = __builtin_amdgcn_sudot4(true, low_codes(p.x), true, x.x, 0, false);
    d = __builtin_amdgcn_sudot4(true, high_codes(p.x), true, x.y, d, false);
    d = __builtin_amdgcn_sudot4(true, low_codes(p.y), true, x.z, d, false);
    d = __builtin_amdgcn_sudot4(true, high_codes(p.y), true, x.w, d, false);
    sum = fmaf(scales[i >> 1] * bf16_at(ws, i >> 3), (float)d, sum);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_down(sum, o, 32);
  return sum * 0.0625f;
}

// The same column for M activation rows, so that its weights are read once.
template <int M>
__device__ __forceinline__ void column_shared(const int4 *codes, const float *scales, const int *rows, const uint2 *w,
                                              const uint16_t *ws, int k, float *out) {
  const int lane = threadIdx.x & 31;
  float sum[M] = {};
  for (int b = 0; b < k / 512; ++b) {
    const int i = b * 32 + lane;
    const uint2 p = w[i];
    const uint32_t q[4] = {low_codes(p.x), high_codes(p.x), low_codes(p.y), high_codes(p.y)};
    const float s = bf16_at(ws, i >> 3);
    int4 x[M];
    float xs[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      x[m] = codes[(int64_t)rows[m] * (k / 16) + i];
      xs[m] = scales[(int64_t)rows[m] * (k / 32) + (i >> 1)];
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int d = __builtin_amdgcn_sudot4(true, q[0], true, x[m].x, 0, false);
      d = __builtin_amdgcn_sudot4(true, q[1], true, x[m].y, d, false);
      d = __builtin_amdgcn_sudot4(true, q[2], true, x[m].z, d, false);
      d = __builtin_amdgcn_sudot4(true, q[3], true, x[m].w, d, false);
      sum[m] = fmaf(xs[m] * s, (float)d, sum[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int o = 16; o; o >>= 1) sum[m] += __shfl_down(sum[m], o, 32);
    out[m] = sum[m] * 0.0625f;
  }
}

// The same traversal with unquantized activations.
__device__ __forceinline__ float column_f32(const float *x, const uint2 *w, const uint16_t *ws, int k) {
  const int lane = threadIdx.x & 31;
  float sum = 0.f;
  for (int b = 0; b < k / 512; ++b) {
    const int i = b * 32 + lane;
    const uint2 p = w[i];
    const float4 *in = reinterpret_cast<const float4 *>(x + i * 16);
    float part = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float4 v = in[h];
      const uint32_t q = (h < 2 ? p.x : p.y) >> (16 * (h & 1));
      part = fmaf((float)((int)(q & 15) - 8), v.x, part);
      part = fmaf((float)((int)((q >> 4) & 15) - 8), v.y, part);
      part = fmaf((float)((int)((q >> 8) & 15) - 8), v.z, part);
      part = fmaf((float)((int)((q >> 12) & 15) - 8), v.w, part);
    }
    sum = fmaf(bf16_at(ws, i >> 3), part, sum);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_down(sum, o, 32);
  return sum;
}

template <bool Dot4, bool Fused>
__global__ void selected_g128(const void *__restrict__ x, const float *__restrict__ scales,
                              const int64_t *__restrict__ ids, const uint8_t *__restrict__ w,
                              const uint8_t *__restrict__ up, float *__restrict__ out, int lanes, int experts, int n,
                              int k, float limit) {
  const int route = blockIdx.y, col = blockIdx.x * 4 + threadIdx.x / 32;
  const int64_t expert = ids[route];
  if (col >= n || expert < 0 || expert >= experts) return;
  const int64_t row = route / lanes, base = expert * expert_size(n, k);
  const int64_t code = base + (int64_t)col * (k / 2), sc = base + (int64_t)n * (k / 2) + (int64_t)col * (k / 128) * 2;
  const auto column = [&](const uint8_t *p) {
    const uint2 *cw = reinterpret_cast<const uint2 *>(p + code);
    const uint16_t *ws = reinterpret_cast<const uint16_t *>(p + sc);
    if constexpr (Dot4)
      return column_dot4(static_cast<const int4 *>(x) + row * (k / 16), scales + row * (k / 32), cw, ws, k);
    else
      return column_f32(static_cast<const float *>(x) + row * k, cw, ws, k);
  };
  float y = column(w);
  if constexpr (Fused) y = swiglu(y, column(up), limit);
  if (!(threadIdx.x & 31)) out[(int64_t)route * n + col] = y;
}

constexpr int kShare = 8;

// members[r] = {count, route...} for the first route of each expert, else a zero count.
__global__ void share_routes(const int64_t *__restrict__ ids, int *__restrict__ members, int routes) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= routes) return;
  const int64_t id = ids[r];
  int found[kShare], count = 0;
  bool first = true;
  for (int j = 0; j < routes; ++j) {
    if (ids[j] != id) continue;
    if (j < r) first = false;
    if (count < kShare) found[count++] = j;
  }
  members[r * (kShare + 1)] = first ? count : 0;
  for (int j = 0; j < kShare; ++j) members[r * (kShare + 1) + 1 + j] = j < count ? found[j] : -1;
}

template <bool Fused, int M>
__device__ __forceinline__ void shared_columns(const int4 *codes, const float *scales, const int *routes,
                                               const uint8_t *w, const uint8_t *up, float *out, int64_t code,
                                               int64_t sc, int lanes, int n, int k, int col, float limit) {
  int rows[M];
  float g[M], u[M];
#pragma unroll
  for (int m = 0; m < M; ++m) rows[m] = routes[m] / lanes;
  column_shared<M>(codes, scales, rows, reinterpret_cast<const uint2 *>(w + code),
                   reinterpret_cast<const uint16_t *>(w + sc), k, g);
  if constexpr (Fused)
    column_shared<M>(codes, scales, rows, reinterpret_cast<const uint2 *>(up + code),
                     reinterpret_cast<const uint16_t *>(up + sc), k, u);
  if (threadIdx.x & 31) return;
#pragma unroll
  for (int m = 0; m < M; ++m) out[(int64_t)routes[m] * n + col] = Fused ? swiglu(g[m], u[m], limit) : g[m];
}

template <bool Fused>
__global__ void selected_shared_g128(const int4 *__restrict__ codes, const float *__restrict__ scales,
                                     const int64_t *__restrict__ ids, const int *__restrict__ members,
                                     const uint8_t *__restrict__ w, const uint8_t *__restrict__ up,
                                     float *__restrict__ out, int lanes, int experts, int n, int k, float limit) {
  const int route = blockIdx.y, col = blockIdx.x * 4 + threadIdx.x / 32;
  const int *list = members + route * (kShare + 1);
  const int64_t expert = ids[route];
  if (col >= n || !list[0] || expert < 0 || expert >= experts) return;
  const int64_t base = expert * expert_size(n, k);
  const int64_t code = base + (int64_t)col * (k / 2), sc = base + (int64_t)n * (k / 2) + (int64_t)col * (k / 128) * 2;
  switch (list[0]) {
#define SHARED(M) \
  case M: return shared_columns<Fused, M>(codes, scales, list + 1, w, up, out, code, sc, lanes, n, k, col, limit);
    SHARED(1) SHARED(2) SHARED(3) SHARED(4) SHARED(5) SHARED(6) SHARED(7) SHARED(8)
#undef SHARED
  }
}
}  // namespace

// Routes of one call that name the same expert share its weight reads. Scratch
// holds k * 9 / 8 bytes per row; members holds 36 bytes per route.
extern "C" int hipengine_int4_g128_selected_shared(const float *x, const int64_t *ids, const uint8_t *w,
                                                   const uint8_t *up, float *out, int8_t *scratch, int *members,
                                                   int tokens, int rows, int routes, int experts, int n, int k,
                                                   float limit, hipStream_t stream) {
  // Experts are distinct within a token, so no list exceeds the token count.
  if (!x || !ids || !w || !out || !scratch || !members || tokens <= 0 || tokens > kShare || rows <= 0 ||
      routes <= 0 || routes > 65535 || routes % rows || routes % tokens || experts <= 0 || n <= 0 || k <= 0 || k % 512)
    return hipErrorInvalidValue;
  float *scales = reinterpret_cast<float *>(scratch + (int64_t)rows * k);
  const int64_t blocks = (int64_t)rows * (k / 32);
  hipLaunchKernelGGL(stage_dot4, dim3((unsigned)((blocks + 3) / 4)), dim3(128), 0, stream, x, scratch, scales, blocks);
  hipError_t status = hipGetLastError();
  if (status != hipSuccess) return (int)status;
  if (up) {  // The down projection of the same routes reuses the lists.
    hipLaunchKernelGGL(share_routes, dim3((routes + 63) / 64), dim3(64), 0, stream, ids, members, routes);
    status = hipGetLastError();
    if (status != hipSuccess) return (int)status;
  }
  const dim3 grid((n - 1) / 4 + 1, routes);
  const int4 *codes = reinterpret_cast<const int4 *>(scratch);
  if (up)
    hipLaunchKernelGGL((selected_shared_g128<true>), grid, dim3(128), 0, stream, codes, scales, ids, members, w, up, out,
                       routes / rows, experts, n, k, limit);
  else
    hipLaunchKernelGGL((selected_shared_g128<false>), grid, dim3(128), 0, stream, codes, scales, ids, members, w, up,
                       out, routes / rows, experts, n, k, limit);
  return (int)hipGetLastError();
}

extern "C" int hipengine_int4_g128_stage(const float *x, const int *mask, _Float16 *parts, float *scale, int rows, int k,
                                         int by_row, hipStream_t stream) {
  if (!x || !parts || !scale || rows <= 0 || k <= 0 || k % kSuper) return hipErrorInvalidValue;
  const int64_t blocks = ((int64_t)rows * (k / kSuper) + 3) / 4;
  if (blocks > 0x7fffffff) return hipErrorInvalidValue;
  hipLaunchKernelGGL(stage_g128, dim3((unsigned)blocks), dim3(128), 0, stream, x, mask, parts, scale, rows,
                     k / kSuper, by_row != 0);
  return (int)hipGetLastError();
}

extern "C" int hipengine_int4_g128_gather(const _Float16 *parts, const float *scale, const int *source, _Float16 *out,
                                          float *out_scale, int sources, int rows, int k, hipStream_t stream) {
  if (!parts || !scale || !source || !out || !out_scale || sources <= 0 || rows <= 0 || k <= 0 || k % kSuper)
    return hipErrorInvalidValue;
  hipLaunchKernelGGL(gather_g128, dim3((rows + 7) / 8, k / kSuper), dim3(256), 0, stream, parts, scale, source, out,
                     out_scale, sources, rows, k / kSuper);
  return (int)hipGetLastError();
}

// The experts of a plan with one tile for each of at most 1,024 routes.
extern "C" int hipengine_int4_g128_route_tiles(const int64_t *ids, int *tile_expert, int routes, hipStream_t stream) {
  if (!ids || !tile_expert || routes <= 0 || routes > 1024) return hipErrorInvalidValue;
  hipLaunchKernelGGL(route_tiles, dim3(1), dim3((routes + 31) / 32 * 32), 0, stream, ids, tile_expert, routes);
  return (int)hipGetLastError();
}

extern "C" int hipengine_int4_g128_weighted_sum(const _Float16 *values, const float *weights, float *out, int tokens,
                                                int routes, int n, hipStream_t stream) {
  if (!values || !weights || !out || tokens <= 0 || routes <= 0 || n <= 0 || n % 4) return hipErrorInvalidValue;
  hipLaunchKernelGGL(weighted_sum, dim3(tokens), dim3(128), 0, stream, values, weights, out, routes, n);
  return (int)hipGetLastError();
}

extern "C" int hipengine_int4_g128_gemm(const _Float16 *parts, const float *scale, const uint8_t *raw, const int *te,
                                        const int4 *units, const int *tc, const int *route, void *out, int rows, int n,
                                        int k, int count, int half, hipStream_t stream) {
  if (!parts || !scale || !raw || !te || !units || !tc || !out || n <= 0 || k <= 0 || k % kSuper || count <= 0 || rows <= 0 ||
      rows % 16)
    return hipErrorInvalidValue;
  if (half)
    hipLaunchKernelGGL(expert_g128<_Float16>, dim3((1 + (n - 1) / 32) * count), dim3(32), 0, stream, parts, scale, raw, te, units,
                     tc, route,
                       static_cast<_Float16 *>(out), rows, n, k);
  else
    hipLaunchKernelGGL(expert_g128<float>, dim3((1 + (n - 1) / 32) * count), dim3(32), 0, stream, parts, scale, raw, te, units,
                     tc, route,
                       static_cast<float *>(out), rows, n, k);
  return (int)hipGetLastError();
}

extern "C" int hipengine_int4_g128_gate_up(const _Float16 *parts, const float *scale, const uint8_t *gate,
                                           const uint8_t *up, const int *te, const int4 *units, const int *tc,
                                           const int *source, float *out, int sources, int rows, int n, int k, int count,
                                           float limit, float *packed_scale, hipStream_t stream) {
  if (!parts || !scale || !gate || !up || !te || !units || !tc || !out || (source && sources <= 0) || n <= 0 || k <= 0 || k % kSuper || count <= 0 || rows <= 0 ||
      rows % 16)
    return hipErrorInvalidValue;
  // Clamped outputs stay below limit * limit. That is packed to less than 512.
  if (packed_scale && (!(limit > 0.f && limit < 1e4f) || n % kSuper)) return hipErrorInvalidValue;
  const float pack = packed_scale ? exp2f(8.f - ceilf(2.f * log2f(limit))) : 1.f;
  const dim3 grid((1 + (n - 1) / 32) * count);
  if (source)
    hipLaunchKernelGGL(expert_gate_up_g128<true>, grid, dim3(32), 0, stream, parts, scale, gate, up, te, units, tc, source,
                       sources, out, rows, n, k, limit, packed_scale, pack);
  else
    hipLaunchKernelGGL(expert_gate_up_g128<false>, grid, dim3(32), 0, stream, parts, scale, gate, up, te, units, tc, source,
                       sources, out, rows, n, k, limit, packed_scale, pack);
  return (int)hipGetLastError();
}

// Without scratch the activations stay FP32. With it (k * 9 / 8 bytes per row)
// they are staged once as int8 for every route of their row.
extern "C" int hipengine_int4_g128_selected(const float *x, const int64_t *ids, const uint8_t *w, const uint8_t *up,
                                            float *out, int8_t *scratch, int rows, int routes, int experts, int n,
                                            int k, float limit, hipStream_t stream) {
  if (!x || !ids || !w || !out || rows <= 0 || routes <= 0 || routes > 65535 || routes % rows || experts <= 0 ||
      n <= 0 || k <= 0 || k % 512)
    return hipErrorInvalidValue;
  const dim3 grid((n - 1) / 4 + 1, routes);
  const int lanes = routes / rows;
  if (scratch) {
    float *scales = reinterpret_cast<float *>(scratch + (int64_t)rows * k);
    const int64_t blocks = (int64_t)rows * (k / 32);
    hipLaunchKernelGGL(stage_dot4, dim3((unsigned)((blocks + 3) / 4)), dim3(128), 0, stream, x, scratch, scales, blocks);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) return (int)status;
    if (up)
      hipLaunchKernelGGL((selected_g128<true, true>), grid, dim3(128), 0, stream, scratch, scales, ids, w, up, out,
                         lanes, experts, n, k, limit);
    else
      hipLaunchKernelGGL((selected_g128<true, false>), grid, dim3(128), 0, stream, scratch, scales, ids, w, up, out,
                         lanes, experts, n, k, limit);
  } else if (up) {
    hipLaunchKernelGGL((selected_g128<false, true>), grid, dim3(128), 0, stream, x, nullptr, ids, w, up, out, lanes,
                       experts, n, k, limit);
  } else {
    hipLaunchKernelGGL((selected_g128<false, false>), grid, dim3(128), 0, stream, x, nullptr, ids, w, up, out, lanes,
                       experts, n, k, limit);
  }
  return (int)hipGetLastError();
}
