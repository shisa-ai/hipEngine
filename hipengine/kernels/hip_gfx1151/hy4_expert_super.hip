// Grouped Q4_K expert projection for gfx1151. Raw GGUF weights; no resident repacking.
// For each 256 values: d*dot(q*sc, x) - dmin*dot(min, subblock_sums(x)).
// q*sc is an integer <= 945, exactly representable as FP16. Unlike the
// shipping kernel, both matrix accumulators span the entire superblock.
#include <hip/hip_runtime.h>
#include <stdint.h>

using h16 = _Float16 __attribute__((ext_vector_type(16)));
using u8v = uint8_t __attribute__((ext_vector_type(16)));
using u4 = uint32_t __attribute__((ext_vector_type(4)));
using f8 = float __attribute__((ext_vector_type(8)));

namespace {
// Stage and both projections are built together so their strides agree.
#ifdef HY4_SINGLE_PART
constexpr bool residual = false;
#else
constexpr bool residual = true;
#endif
constexpr int part_stride = residual ? 64 : 32;

// One wave per (compact row, superblock). Normalize by a power of two:
// |v| < 512, |sum32(v)| <= 16384. Both the high and scaled residual parts
// of an activation or a sum fit in a half. The sum is formed before casting.
__global__ void stage_super(const float *__restrict__ x, const int *__restrict__ map, const int *__restrict__ mask,
                            _Float16 *__restrict__ parts, float *__restrict__ scale, _Float16 *__restrict__ sums,
                            int rows, int ns) {
  const int lane = threadIdx.x & 31;
  const int64_t ix = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (ix >= (int64_t)rows * ns)
    return;
  const int row = ix / ns, sb = ix % ns;
  float v[8], am = 0.f;
  if (mask[row]) {
    const int src = map ? map[row] : row;
    const float *in = x + ((int64_t)src * ns + sb) * 256 + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = in[j * 32];
      am = fmaxf(am, fabsf(v[j]));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = 0.f;
  }
#pragma unroll
  for (int m = 16; m; m >>= 1)
    am = fmaxf(am, __shfl_xor(am, m, 32));
  const int exponent = max(-120, (int)(__float_as_uint(am) >> 23) - 127 - 8);
  const float inv = __uint_as_float((uint32_t)(127 - exponent) << 23);
  const int64_t sr = (int64_t)sb * rows + row;
  if (!lane)
    scale[sr] = __uint_as_float((uint32_t)(127 + exponent) << 23);
  h16 sum_parts = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float val = v[j] * inv;
    const _Float16 hi = (_Float16)val, lo = (_Float16)((val - (float)hi) * 4096.f);
    _Float16 *dst = parts + (((int64_t)sb * 8 + j) * rows + row) * part_stride + lane;
    dst[0] = hi;
    if constexpr (residual) dst[32] = lo;
    float su = val;
#pragma unroll
    for (int m = 16; m; m >>= 1)
      su += __shfl_down(su, m, 32);
    const _Float16 sh = (_Float16)su;
    sum_parts[j] = sh;
    sum_parts[8 + j] = (_Float16)((su - (float)sh) * 4096.f);
  }
  if (!lane)
    reinterpret_cast<h16 *>(sums)[sr] = sum_parts;
}

__device__ __forceinline__ int byte_at(u4 hdr, int i) { return (hdr[i >> 2] >> (8 * (i & 3))) & 255; }
__device__ __forceinline__ int sc_at(u4 h, int j) {
  return j < 4 ? byte_at(h, 4 + j) & 63 : (byte_at(h, 8 + j) & 15) | ((byte_at(h, j) >> 6) << 4);
}
__device__ __forceinline__ int mn_at(u4 h, int j) {
  return j < 4 ? byte_at(h, 8 + j) & 63 : (byte_at(h, 8 + j) >> 4) | ((byte_at(h, 4 + j) >> 6) << 4);
}
__device__ __forceinline__ f8 dot(h16 a, h16 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ u8v load16(const uint8_t *p) {
  u8v v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

// A wave projects up to four groups of eight compact rows through the same
// 32 weight columns. Paired tiles must be contiguous and share an expert.
template <int Groups>
__device__ __forceinline__ void project(const _Float16 *__restrict__ parts, const float *__restrict__ scale,
                                        const _Float16 *__restrict__ sums, const uint8_t *__restrict__ raw,
                                        const int *__restrict__ te, const int *__restrict__ tr,
                                        const int *__restrict__ tc, const int *__restrict__ route,
                                        float *__restrict__ out, int rows, int n, int ns) {
  const int lane = threadIdx.x, col = blockIdx.x * 32 + lane, tile = blockIdx.y, r0 = tr[tile];
  const int ra = r0 + ((lane & 15) >> 1);
  const uint8_t *wrow = raw + ((int64_t)te[tile] * n + (col < n ? col : 0)) * ns * 144;
  f8 acc[Groups] = {};
  for (int sb = 0; sb < ns; ++sb) {
    const uint8_t *w = wrow + (int64_t)sb * 144;
    u4 h;
    __builtin_memcpy(&h, w, 16);
    _Float16 d, dm;
    __builtin_memcpy(&d, w, 2);
    __builtin_memcpy(&dm, w + 2, 2);
    f8 hi[Groups] = {}, lo[Groups] = {};
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const u8v w0 = load16(w + 16 + pair * 32), w1 = load16(w + 32 + pair * 32);
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int j = 2 * pair + p;
        const _Float16 sc = (_Float16)sc_at(h, j);
        const h16 wa = __builtin_convertvector((w0 >> (p * 4)) & (uint8_t)15, h16) * sc;
        const h16 wb = __builtin_convertvector((w1 >> (p * 4)) & (uint8_t)15, h16) * sc;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
          const h16 *a = reinterpret_cast<const h16 *>(parts + (((int64_t)sb * 8 + j) * rows + ra + 8 * g) * part_stride);
          hi[g] = dot(a[1], wb, dot(a[0], wa, hi[g]));
          if constexpr (residual) lo[g] = dot(a[3], wb, dot(a[2], wa, lo[g]));
        }
      }
    }
    h16 m;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float mn = (float)mn_at(h, j);
      m[j] = (_Float16)mn;
      m[8 + j] = (_Float16)(mn * 0x1p-12f);
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      const int64_t sr = (int64_t)sb * rows + ra + 8 * g;
      const f8 z = {};
      const f8 correction = dot(reinterpret_cast<const h16 *>(sums)[sr], m, z);
      const float ar = scale[sr];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const float ad = __shfl(ar, 2 * s, 32);
        const float core = residual ? fmaf(0x1p-12f, lo[g][s], hi[g][s]) : hi[g][s];
        acc[g][s] = fmaf(ad, fmaf((float)d, core, -(float)dm * correction[s]), acc[g][s]);
      }
    }
  }
  if (col >= n)
    return;
  const int count = Groups > 2 ? 16 + tc[tile + 1] : tc[tile];
#pragma unroll
  for (int g = 0; g < Groups; ++g)
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int rel = 8 * g + s;
      if (rel < count) {
        const int r = r0 + rel, y = route ? route[r] : r;
        if (y >= 0)
          out[(int64_t)y * n + col] = acc[g][s];
      }
    }
}

template <bool PairTiles>
__global__ __launch_bounds__(32) void expert_super(const _Float16 *__restrict__ parts, const float *__restrict__ scale,
                                                   const _Float16 *__restrict__ sums, const uint8_t *__restrict__ raw,
                                                   const int *__restrict__ te, const int *__restrict__ tr,
                                                   const int *__restrict__ tc, const int *__restrict__ route,
                                                   float *__restrict__ out, int rows, int n, int ns) {
  const int tile = blockIdx.y, count = tc[tile];
  if (count == 0)
    return;
  if constexpr (PairTiles) {
    const int first = tile & ~1;
    if (first + 1 < gridDim.y && te[first] == te[first + 1] && tc[first] == 16 &&
        tc[first + 1] > 0 && tr[first + 1] == tr[first] + 16) {
      // The even tile writes both. An unpaired tile still owns only its own rows.
      if (tile == first) {
        if (tc[first + 1] <= 8)
          project<3>(parts, scale, sums, raw, te, tr, tc, route, out, rows, n, ns);
        else
          project<4>(parts, scale, sums, raw, te, tr, tc, route, out, rows, n, ns);
      }
      return;
    }
  }
  if (count <= 8)
    project<1>(parts, scale, sums, raw, te, tr, tc, route, out, rows, n, ns);
  else
    project<2>(parts, scale, sums, raw, te, tr, tc, route, out, rows, n, ns);
}
// Both projections consume the same staged activation fragments. Keep independent
// dot products and minimum corrections; combine gate and up only after the last block.
template <int Groups>
__device__ __forceinline__ void gate_up_tile(const _Float16 *parts, const float *scale, const _Float16 *sums,
                                            const uint8_t *gate, const uint8_t *up, const int *te, const int *tr,
                                            const int *tc, float *out, int rows, int n, int ns, float limit) {
  const int lane = threadIdx.x, col = blockIdx.x * 32 + lane, tile = blockIdx.y, r0 = tr[tile];
  const int ra = r0 + ((lane & 15) >> 1);
  const int64_t base = ((int64_t)te[tile] * n + (col < n ? col : 0)) * ns * 144;
  f8 acc[2][Groups] = {};
  for (int sb = 0; sb < ns; ++sb) {
    const int64_t offset = base + (int64_t)sb * 144;
    const uint8_t *w[2] = {gate + offset, up + offset};
    u4 hdr[2];
    _Float16 d[2], dm[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      __builtin_memcpy(&hdr[b], w[b], 16);
      __builtin_memcpy(&d[b], w[b], 2);
      __builtin_memcpy(&dm[b], w[b] + 2, 2);
    }
    f8 hi[2][Groups] = {}, lo[2][Groups] = {};
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      u8v w0[2], w1[2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        w0[b] = load16(w[b] + 16 + pair * 32);
        w1[b] = load16(w[b] + 32 + pair * 32);
      }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int j = 2 * pair + p;
        h16 wa[2], wb[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const _Float16 sc = (_Float16)sc_at(hdr[b], j);
          wa[b] = __builtin_convertvector((w0[b] >> (p * 4)) & (uint8_t)15, h16) * sc;
          wb[b] = __builtin_convertvector((w1[b] >> (p * 4)) & (uint8_t)15, h16) * sc;
        }
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
          const h16 *a = reinterpret_cast<const h16 *>(parts + (((int64_t)sb * 8 + j) * rows + ra + 8 * g) * part_stride);
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            hi[b][g] = dot(a[1], wb[b], dot(a[0], wa[b], hi[b][g]));
            if constexpr (residual) lo[b][g] = dot(a[3], wb[b], dot(a[2], wa[b], lo[b][g]));
          }
        }
      }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      h16 m;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float mn = (float)mn_at(hdr[b], j);
        m[j] = (_Float16)mn;
        m[8 + j] = (_Float16)(mn * 0x1p-12f);
      }
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        const int64_t sr = (int64_t)sb * rows + ra + 8 * g;
        const f8 zero = {};
        const f8 correction = dot(reinterpret_cast<const h16 *>(sums)[sr], m, zero);
        const float ar = scale[sr];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const float ad = __shfl(ar, 2 * s, 32);
          const float core = residual ? fmaf(0x1p-12f, lo[b][g][s], hi[b][g][s]) : hi[b][g][s];
          acc[b][g][s] = fmaf(ad, fmaf((float)d[b], core, -(float)dm[b] * correction[s]), acc[b][g][s]);
        }
      }
    }
  }
  if (col >= n)
    return;
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int rel = 8 * g + s;
      if (rel < tc[tile]) {
        float x = acc[0][g][s], u = acc[1][g][s];
        if (limit != 0.f) {
          x = fminf(x, limit);
          u = fminf(fmaxf(u, -limit), limit);
        }
        // Same stable sigmoid and multiply order as hy4_swiglu_f32.
        const float z = expf(-fabsf(x));
        const float sigmoid = x >= 0.f ? 1.f / (1.f + z) : z / (1.f + z);
        out[((int64_t)r0 + rel) * n + col] = (x * sigmoid) * u;
      }
    }
  }
}

__global__ __launch_bounds__(32) void expert_gate_up_super(const _Float16 *parts, const float *scale,
    const _Float16 *sums, const uint8_t *gate, const uint8_t *up, const int *te, const int *tr, const int *tc,
    float *out, int rows, int n, int ns, float limit) {
  const int count = tc[blockIdx.y];
  if (count > 8)
    gate_up_tile<2>(parts, scale, sums, gate, up, te, tr, tc, out, rows, n, ns, limit);
  else if (count > 0)
    gate_up_tile<1>(parts, scale, sums, gate, up, te, tr, tc, out, rows, n, ns, limit);
}
} // namespace

extern "C" int hipengine_hy4_expert_gate_up_super(const _Float16 *parts, const float *scale, const _Float16 *sums,
    const uint8_t *gate, const uint8_t *up, const int *te, const int *tr, const int *tc, float *out,
    int rows, int n, int k, int tiles, float limit, hipStream_t stream) {
  if (!parts || !scale || !sums || !gate || !up || !te || !tr || !tc || !out || n <= 0 || k <= 0 || k % 256 ||
      tiles <= 0 || rows != (int64_t)tiles * 16)
    return hipErrorInvalidValue;
  hipLaunchKernelGGL(expert_gate_up_super, dim3(1 + (n - 1) / 32, tiles), dim3(32), 0, stream,
                     parts, scale, sums, gate, up, te, tr, tc, out, rows, n, k / 256, limit);
  return (int)hipGetLastError();
}

extern "C" int hipengine_hy4_expert_stage_super(const float *x, const int *map, const int *mask, _Float16 *parts,
                                                float *scale, _Float16 *sums, int rows, int k, hipStream_t stream) {
  if (!x || !mask || !parts || !scale || !sums || rows <= 0 || k <= 0 || k % 256)
    return hipErrorInvalidValue;
  const int ns = k / 256;
  const int64_t blocks = ((int64_t)rows * ns + 3) / 4;
  if (blocks > 0x7fffffff)
    return hipErrorInvalidValue;
  hipLaunchKernelGGL(stage_super, dim3((unsigned)blocks), dim3(128), 0, stream, x, map, mask, parts, scale, sums, rows,
                     ns);
  return (int)hipGetLastError();
}
extern "C" int hipengine_hy4_expert_gemm_super_dispatch(const _Float16 *parts, const float *scale, const _Float16 *sums,
    const uint8_t *raw, const int *te, const int *tr, const int *tc, const int *route, float *out,
    int rows, int n, int k, int tiles, int pair_tiles, hipStream_t stream) {
  if (!parts || !scale || !sums || !raw || !te || !tr || !tc || !out || rows <= 0 || n <= 0 || k <= 0 || k % 256 ||
      tiles <= 0 || rows != (int64_t)tiles * 16)
    return hipErrorInvalidValue;
  const dim3 grid(1 + (n - 1) / 32, tiles);
  if (pair_tiles)
    hipLaunchKernelGGL(expert_super<true>, grid, dim3(32), 0, stream, parts, scale, sums, raw, te, tr, tc, route, out,
                       rows, n, k / 256);
  else
    hipLaunchKernelGGL(expert_super<false>, grid, dim3(32), 0, stream, parts, scale, sums, raw, te, tr, tc, route, out,
                       rows, n, k / 256);
  return (int)hipGetLastError();
}

extern "C" int hipengine_hy4_expert_gemm_super(const _Float16 *parts, const float *scale, const _Float16 *sums,
    const uint8_t *raw, const int *te, const int *tr, const int *tc, const int *route, float *out,
    int rows, int n, int k, int tiles, hipStream_t stream) {
  return hipengine_hy4_expert_gemm_super_dispatch(parts, scale, sums, raw, te, tr, tc, route, out, rows, n, k, tiles,
                                                   0, stream);
}
