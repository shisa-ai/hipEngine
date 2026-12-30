// Products with balanced-ternary GGUF weights (gfx1151).
//
// Weight layouts: hipengine/quant/gguf_ternary.py. The trit unpacking follows
// TernaryNet/llama.cpp@ce0c72e (MIT), ggml/src/ggml-cuda/vecdotq.cuh.
//
// Activations are staged once per input row: the signed Hadamard rotation, then
// int8 with one FP32 scale per 128 values and an int32 sum per 32. A wave owns
// one output row and its lanes take 32 weights at a time.
//
// Prompts use the int8 matrix unit on the same staged activations. A workgroup
// keeps the next 32 activations and unpacked weights of its tile in shared memory.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kSub = 128, kThreads = 128;
template <int N> struct Int { static constexpr int value = N; };

struct __attribute__((packed)) Word { uint32_t v; };
struct __attribute__((packed)) Half { uint16_t v; };
__device__ __forceinline__ uint32_t word(const uint8_t* p) { return reinterpret_cast<const Word*>(p)->v; }
__device__ __forceinline__ uint32_t half(const uint8_t* p) { return reinterpret_cast<const Half*>(p)->v; }

// Bytes 1 and 3 of a, then of b.
__device__ __forceinline__ uint32_t odd_bytes(uint32_t a, uint32_t b) {
  return ((a >> 8) & 0xFFu) | ((a >> 16) & 0xFF00u) | ((b << 8) & 0xFF0000u) | (b & 0xFF000000u);
}

// Packed trits of 32 weights.
struct Trits { uint32_t w, v, h; };
__device__ __forceinline__ Trits fetch(const uint8_t* qs, const uint8_t* qh, int c) {
  return {word(qs + 4 * c), half(qs + 16 + 2 * c), qh[c >> 1]};
}

// Runs at full rate, unlike a 32-bit multiply.
__device__ __forceinline__ uint32_t mul24(uint32_t a, uint32_t b) { return (a & 0xFFFFFFu) * (b & 0xFFFFFFu); }
// v - 3 * (v << 8): from [P0, P1, P2, P3] to digits P(j) - 3 P(j-1).
__device__ __forceinline__ uint32_t digits4(uint32_t v) { return v - ((v + (v << 1)) << 8); }

// Adds m times the trits (0..2) of chunk c to the byte lanes of d[8].
__device__ __forceinline__ void add_trits(Trits t, int c, uint32_t m, uint32_t* d) {
  const uint32_t w = t.w, v = t.v, sh = t.h;
  const uint32_t e = w & 0x00FF00FFu, o = (w >> 8) & 0x00FF00FFu;
  uint32_t prev = 0, power = 3;
  for (int i = 0; i < 5; ++i, power *= 3) {
    const uint32_t p = ((mul24(e, power) >> 8) & 0x00FF00FFu) | (mul24(o, power) & 0xFF00FF00u);
    d[i] += m * (p - 3u * prev);
    prev = p;
  }
  const uint32_t x0 = v & 0xFFu, x1 = v >> 8;
  d[5] += m * digits4(odd_bytes(mul24(x0, 3u | (9u << 16)), mul24(x0, 27u | (81u << 16))));
  d[6] += m * digits4(odd_bytes(mul24(x1, 3u | (9u << 16)), mul24(x1, 27u | (81u << 16))));
  const uint32_t xx = x0 | (x1 << 16);
  const uint32_t hi = (c & 1) ? (27u | (81u << 16)) : (3u | (9u << 16));
  const uint32_t lo = (c & 1) ? (9u | (27u << 16)) : (1u | (3u << 16));
  d[7] += m * (odd_bytes(mul24(xx, 243u), mul24(sh, hi)) - 3u * odd_bytes(mul24(xx, 81u), mul24(sh, lo)));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  const uint32_t u = __float_as_uint(f);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float grid(uint32_t k) { return k ? exp2f((int(k) - 328) * (1.f / 32)) : 0.f; }

// The packed trits of 128 weights, read with few loads and split into chunks later.
struct GroupTrits {
  uint32_t q[6], h;
  __device__ __forceinline__ void load(const uint8_t* qs, const uint8_t* qh) {
    __builtin_memcpy(q, qs, sizeof(q));
    h = half(qh);
  }
  template <int c>
  __device__ __forceinline__ Trits chunk() const {
    return {q[c], (q[4 + c / 2] >> (16 * (c & 1))) & 0xFFFFu, (h >> (8 * (c / 2))) & 0xFFu};
  }
};

// kGroup: 128-weight groups per block. unpack() leaves code + kOffset in the lanes.
struct T3_2 {
  static constexpr int kBytes = 108, kGroup = 4, kOffset = 1, kParts = 1;
  static __device__ __forceinline__ float scale(const uint8_t* b, int s) { return grid(b[s]); }
  static __device__ __forceinline__ const uint8_t* trits(const uint8_t* b, int s, int) { return b + 12 + 24 * s; }
  static __device__ __forceinline__ const uint8_t* heads(const uint8_t* b, int s, int) { return b + 4 + 2 * s; }
  static __device__ __forceinline__ void unpack(const Trits* t, int c, uint32_t* d) { add_trits(t[0], c, 1, d); }
};
struct U9_2 {
  static constexpr int kBytes = 106, kGroup = 2, kOffset = 4, kParts = 2;
  static __device__ __forceinline__ float scale(const uint8_t* b, int s) { return grid(b[s]); }
  static __device__ __forceinline__ const uint8_t* trits(const uint8_t* b, int s, int part) {
    return b + 2 + 52 * s + (part ? 26 : 2);
  }
  static __device__ __forceinline__ const uint8_t* heads(const uint8_t* b, int s, int part) {
    return b + 2 + 52 * s + (part ? 50 : 0);
  }
  static __device__ __forceinline__ void unpack(const Trits* t, int c, uint32_t* d) {
    add_trits(t[0], c, 3, d);
    add_trits(t[1], c, 1, d);
  }
};
struct U27_1 {
  static constexpr int kBytes = 80, kGroup = 1, kOffset = 13, kParts = 3;
  static __device__ __forceinline__ float scale(const uint8_t* b, int) {
    return float(*reinterpret_cast<const _Float16*>(b));
  }
  static __device__ __forceinline__ const uint8_t* trits(const uint8_t* b, int, int part) {
    return b + (part == 0 ? 4 : part == 1 ? 28 : 56);
  }
  static __device__ __forceinline__ const uint8_t* heads(const uint8_t* b, int, int part) {
    return b + (part == 0 ? 2 : part == 1 ? 52 : 54);
  }
  static __device__ __forceinline__ void unpack(const Trits* t, int c, uint32_t* d) {
    add_trits(t[0], c, 9, d);
    add_trits(t[1], c, 3, d);
    add_trits(t[2], c, 1, d);
  }
};
template <typename F>
__device__ __forceinline__ void digits(const uint8_t* b, int s, int c, uint32_t* d) {
  Trits t[F::kParts];
#pragma unroll
  for (int part = 0; part < F::kParts; ++part) t[part] = fetch(F::trits(b, s, part), F::heads(b, s, part), c);
  F::unpack(t, c, d);
}

// Staged activations of one row: k int8 values, k/128 FP32 scales, k/32 int32 sums.
__host__ __device__ __forceinline__ size_t staged_bytes(int k) { return size_t(k) + k / kSub * 4 + k / 32 * 4; }

// Loads one block of a row into s and applies H (signs * x) without its scale, which is returned.
template <int kBlock>
__device__ __forceinline__ float rotate(float* s, const void* x, int bf16, const int8_t* signs, size_t at, int block) {
  const int t = threadIdx.x;
  const int8_t* sg = signs ? signs + size_t(block) * kBlock : nullptr;
  for (int i = t; i < kBlock; i += kSub) {
    const float v = bf16 ? bf16_to_f32(static_cast<const uint16_t*>(x)[at + i]) : static_cast<const float*>(x)[at + i];
    s[i] = sg ? v * sg[i] : v;
  }
  __syncthreads();
  if (!signs) return 1.f;
  for (int h = 1; h < kBlock; h <<= 1) {
    for (int i = t; i < kBlock / 2; i += kSub) {
      const int a = ((i & ~(h - 1)) << 1) | (i & (h - 1));
      const float u = s[a], v = s[a + h];
      s[a] = u + v;
      s[a + h] = u - v;
    }
    __syncthreads();
  }
  return kBlock == 512 ? 0.044194173824159216f : 0.03125f;
}

template <int kBlock>
__global__ void stage_kernel(const void* __restrict__ x, int bf16, const int8_t* __restrict__ signs,
                             uint8_t* __restrict__ out, int k) {
  // One rotation block per group; every thread holds kBlock / 128 values per pass.
  __shared__ float s[kBlock];
  const int block = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const float norm = rotate<kBlock>(s, x, bf16, signs, size_t(row) * k + size_t(block) * kBlock, block);
  // 128 threads: 32 lanes quantize one 128-value group per wave and pass.
  uint8_t* base = out + staged_bytes(k) * row;
  float* scales = reinterpret_cast<float*>(base + k);
  int32_t* sums = reinterpret_cast<int32_t*>(base + k + k / kSub * 4);
  __shared__ float peak[4][32];
  __shared__ int sum[4][4][8];
  const int wave = t / 32, lane = t & 31;
  for (int g = wave; g < kBlock / kSub; g += 4) {
    float* v = s + g * kSub;
    float m = 0;
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(v[lane * 4 + i]));
    peak[wave][lane] = m;
    __syncthreads();
    m = 0;
    for (int i = 0; i < 32; ++i) m = fmaxf(m, peak[wave][i]);
    const float inv = m > 0 ? 127.f / m : 0.f;
    uint32_t packed = 0;
    int total = 0;
    for (int i = 0; i < 4; ++i) {
      const int q = int(rintf(v[lane * 4 + i] * inv));
      packed |= uint32_t(uint8_t(int8_t(q))) << (8 * i);
      total += q;
    }
    const int group = block * (kBlock / kSub) + g;
    reinterpret_cast<uint32_t*>(base)[group * 32 + lane] = packed;
    sum[wave][lane / 8][lane & 7] = total;
    __syncthreads();
    if ((lane & 7) == 0) {
      total = 0;
      for (int i = 0; i < 8; ++i) total += sum[wave][lane / 8][i];
      sums[group * 4 + lane / 8] = total;
    }
    if (lane == 0) scales[group] = m * norm / 127.f;
    __syncthreads();
  }
}

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

// Rotated BF16 rows in the panel order of nemochonk_expand.hip: [128 rows][32 values][4][row] of eight values.
template <int kBlock>
__global__ void rotate_panel_kernel(const uint16_t* __restrict__ x, const int8_t* __restrict__ signs,
                                    u32x4* __restrict__ out, int k) {
  __shared__ float s[kBlock];
  const int block = blockIdx.x, row = blockIdx.y;
  const float norm = rotate<kBlock>(s, x, 1, signs, size_t(row) * k + size_t(block) * kBlock, block);
  for (int i = threadIdx.x; i < kBlock / 8; i += kSub) {
    u32x4 v;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = f32_to_bf16(s[i * 8 + 2 * j] * norm) | (uint32_t(f32_to_bf16(s[i * 8 + 2 * j + 1] * norm)) << 16);
    const int eighth = block * (kBlock / 8) + i;
    out[(size_t(row / 128) * (k / 32) + eighth / 4) * 512 + (eighth & 3) * 128 + row % 128] = v;
  }
}

// A packed matrix as BF16 in the same order, with output rows in place of activation rows.
template <typename F>
__global__ void expand_panel_kernel(const uint8_t* __restrict__ w, u32x4* __restrict__ out, int n, int k) {
  const int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, strip = at / 128;
  if (at >= int64_t(n) * (k / 32)) return;
  const int row = strip / (k / 32) * 128 + at % 128, chunk = strip % (k / 32), group = chunk / 4;
  const uint8_t* b = w + (size_t(row) * (k / (kSub * F::kGroup)) + group / F::kGroup) * F::kBytes;
  uint32_t d[8] = {};
  digits<F>(b, group % F::kGroup, chunk & 3, d);
  const float scale = F::scale(b, group % F::kGroup);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    u32x4 v;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = d[2 * p + j / 2] >> (16 * (j & 1));
      v[j] = f32_to_bf16(float(int(q & 0xFFu) - F::kOffset) * scale) |
             (uint32_t(f32_to_bf16(float(int((q >> 8) & 0xFFu) - F::kOffset) * scale)) << 16);
    }
    out[strip * 512 + p * 128 + at % 128] = v;
  }
}

// Job j multiplies input row j / jobs_per_x by matrix map[ids[j]]; no map means ids[j], no ids matrix 0, and a
// negative matrix skips the job. The result is times row_scale and then job_weight.
// Output flags.
enum Output { kBf16 = 1, kClampedRelu2 = 2 };

__device__ __forceinline__ void store(void* out, size_t at, float y, int mode, float clamp) {
  if (mode & kClampedRelu2) {
    y = clamp * tanhf(y / clamp);
    y = y > 0 ? y * y : 0.f;
  }
  if (mode & kBf16) static_cast<uint16_t*>(out)[at] = f32_to_bf16(y);
  else static_cast<float*>(out)[at] = y;
}

template <typename F>
__global__ void product_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ w,
                               const float* __restrict__ row_scale, const int32_t* __restrict__ ids,
                               const int32_t* __restrict__ map, const float* __restrict__ job_weight,
                               void* __restrict__ out, int n, int k, int jobs_per_x, int mode, float clamp) {
  const int job = blockIdx.y, id = !ids ? 0 : map ? map[ids[job]] : ids[job];
  if (id < 0) return;
  const uint8_t* act = x + staged_bytes(k) * (job / jobs_per_x);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(act);
  const float* xs = reinterpret_cast<const float*>(act + k);
  const int32_t* sums = reinterpret_cast<const int32_t*>(act + k + k / kSub * 4);
  const size_t row_bytes = size_t(k / (kSub * F::kGroup)) * F::kBytes;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  float acc = 0;
  if (row < n) {
    const uint8_t* line = w + (size_t(id) * n + row) * row_bytes;
    for (int chunk = threadIdx.x & 31; chunk < k / 32; chunk += 32) {
      const int group = chunk / 4, s = group % F::kGroup;
      const uint8_t* b = line + group / F::kGroup * F::kBytes;
      uint32_t d[8] = {};
      digits<F>(b, s, chunk & 3, d);
      int dot = -F::kOffset * sums[chunk];
      for (int i = 0; i < 8; ++i) dot = __builtin_amdgcn_sudot4(false, d[i], true, q[chunk * 8 + i], dot, false);
      acc += F::scale(b, s) * xs[group] * float(dot);
    }
  }
  __shared__ float part[kThreads];
  part[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x & 31 || row >= n) return;
  acc = 0;
  for (int i = 0; i < 32; ++i) acc += part[threadIdx.x + i];
  if (row_scale) acc *= row_scale[size_t(id) * n + row];
  if (job_weight) acc *= job_weight[job];
  store(out, size_t(job) * n + row, acc, mode, clamp);
}

// One matrix by X activation rows, for a few requests decoding together. A lane unpacks its weights once for all
// of them, and a wave takes R output rows per activation load, which outgrow the first-level cache. Products past
// `rows` are not stored.
template <typename F, int X, int R>
__global__ void dense_rows_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ w, void* __restrict__ out,
                                  int rows, int n, int k, int mode, float clamp) {
  const size_t row_bytes = size_t(k / (kSub * F::kGroup)) * F::kBytes, stride = staged_bytes(k);
  const int row0 = (blockIdx.x * (kThreads / 32) + threadIdx.x / 32) * R, lane = threadIdx.x & 31;
  float acc[R][X] = {};
  if (row0 < n) {
    for (int chunk = lane; chunk < k / 32; chunk += 32) {
      const int group = chunk / 4, s = group % F::kGroup;
      u32x4 v[X][2];
      int offset[X];
      float xs[X];
#pragma unroll
      for (int j = 0; j < X; ++j) {
        const uint8_t* act = x + stride * j;
        v[j][0] = reinterpret_cast<const u32x4*>(act + chunk * 32)[0];
        v[j][1] = reinterpret_cast<const u32x4*>(act + chunk * 32)[1];
        xs[j] = reinterpret_cast<const float*>(act + k)[group];
        offset[j] = -F::kOffset * reinterpret_cast<const int32_t*>(act + k + k / kSub * 4)[chunk];
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint8_t* b = w + size_t(min(row0 + r, n - 1)) * row_bytes + group / F::kGroup * F::kBytes;
        uint32_t d[8] = {};
        digits<F>(b, s, chunk & 3, d);
        const float scale = F::scale(b, s);
#pragma unroll
        for (int j = 0; j < X; ++j) {
          int dot = offset[j];
#pragma unroll
          for (int i = 0; i < 8; ++i) dot = __builtin_amdgcn_sudot4(false, d[i], true, v[j][i / 4][i % 4], dot, false);
          acc[r][j] += scale * xs[j] * float(dot);
        }
      }
    }
  }
  __shared__ float part[R * X][kThreads];
#pragma unroll
  for (int i = 0; i < R * X; ++i) part[i][threadIdx.x] = acc[i / X][i % X];
  __syncthreads();
  for (int i = lane; i < R * X; i += 32) {
    const int row = row0 + i / X;
    if (row >= n) return;
    if (i % X >= rows) continue;
    float y = 0;
    for (int from = 0; from < 32; ++from) y += part[i][threadIdx.x - lane + from];
    store(out, size_t(i % X) * n + row, y, mode, clamp);
  }
}

// Finds jobs that use one matrix. pairs[2 * j ..] names job j and the other one, or -1, that share its reads.
// fours lists the runs of three (then -1) or four, so jobs / 3 of them at most, padded with -1. The rest of
// both tables is -1.
__global__ void share_jobs_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ pairs,
                                  int32_t* __restrict__ fours, int jobs) {
  __shared__ int runs;
  if (threadIdx.x == 0) runs = 0;
  for (int i = threadIdx.x; i < jobs / 3 * 4; i += kThreads) fours[i] = -1;
  __syncthreads();
  for (int job = threadIdx.x; job < jobs; job += kThreads) {
    int before = 0, count = 1, run[4] = {job, -1, -1, -1};
    for (int i = 0; i < job; ++i) before += ids[i] == ids[job];
    if (before % 4 == 0) {
      for (int i = job + 1; i < jobs && count < 4; ++i) {
        if (ids[i] == ids[job]) run[count++] = i;
      }
    }
    const bool alone_or_two = before % 4 == 0 && count < 3;
    pairs[2 * job] = alone_or_two ? job : -1;
    pairs[2 * job + 1] = alone_or_two ? run[1] : -1;
    if (count < 3) continue;
    const int at = atomicAdd(&runs, 1);
    for (int i = 0; i < 4; ++i) fours[4 * at + i] = run[i];
  }
}

// The same for formats with few bytes per weight, where unpacking limits the rate. A lane takes a whole
// 128-weight group and a wave shares R rows, so that R * k / 128 groups leave no lane idle.
// X jobs of one matrix share each weight read; only the first `used` of them are stored.
template <typename F, int R, int X>
__device__ __forceinline__ void grouped_product(const uint8_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                const float* __restrict__ row_scale, const int32_t* __restrict__ ids,
                                                const int32_t* __restrict__ map, const float* __restrict__ job_weight,
                                                void* __restrict__ out, int n, int k, int jobs_per_x, int mode,
                                                float clamp, const int (&job)[X], int used, float (*part)[kThreads]) {
  const int id = !ids ? 0 : map ? map[ids[job[0]]] : ids[job[0]];
  if (id < 0) return;
  const uint32_t* q[X];
  const float* xs[X];
  const int32_t* sums[X];
#pragma unroll
  for (int j = 0; j < X; ++j) {
    const uint8_t* act = x + staged_bytes(k) * (job[j] / jobs_per_x);
    q[j] = reinterpret_cast<const uint32_t*>(act);
    xs[j] = reinterpret_cast<const float*>(act + k);
    sums[j] = reinterpret_cast<const int32_t*>(act + k + k / kSub * 4);
  }
  const size_t row_bytes = size_t(k / (kSub * F::kGroup)) * F::kBytes;
  const int width = k / kSub, lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * (kThreads / 32) + threadIdx.x / 32) * R;
  float acc[X][R] = {};
  for (int slot = lane; slot < R * width; slot += 32) {
    const int r = slot / width, group = slot - r * width, s = group % F::kGroup;
    if (row0 + r >= n) break;
    const uint8_t* b = w + (size_t(id) * n + row0 + r) * row_bytes + group / F::kGroup * F::kBytes;
    GroupTrits g[F::kParts];
#pragma unroll
    for (int part = 0; part < F::kParts; ++part) g[part].load(F::trits(b, s, part), F::heads(b, s, part));
    int dot[X] = {};
    auto add_chunk = [&](auto index) {
      constexpr int c = decltype(index)::value;
      Trits t[F::kParts];
#pragma unroll
      for (int part = 0; part < F::kParts; ++part) t[part] = g[part].template chunk<c>();
      uint32_t d[8] = {};
      F::unpack(t, c, d);
#pragma unroll
      for (int j = 0; j < X; ++j) {
        dot[j] -= F::kOffset * sums[j][group * 4 + c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dot[j] = __builtin_amdgcn_sudot4(false, d[i], true, q[j][group * 32 + c * 8 + i], dot[j], false);
        }
      }
    };
    add_chunk(Int<0>());
    add_chunk(Int<1>());
    add_chunk(Int<2>());
    add_chunk(Int<3>());
    const float scale = F::scale(b, s);
#pragma unroll
    for (int j = 0; j < X; ++j) {
      const float y = scale * xs[j][group] * float(dot[j]);
#pragma unroll
      for (int i = 0; i < R; ++i) acc[j][i] += i == r ? y : 0.f;  // constant indices keep acc in registers
    }
  }
#pragma unroll
  for (int i = 0; i < X * R; ++i) part[i][threadIdx.x] = acc[i / R][i % R];
  __syncthreads();
  const int row = row0 + lane % R, to = lane / R;
  if (to >= used || row >= n) return;
  float y = 0;
  for (int i = 0; i < 32; ++i) y += part[lane][threadIdx.x - lane + i];
  if (row_scale) y *= row_scale[size_t(id) * n + row];
  if (job_weight) y *= job_weight[job[to]];
  store(out, size_t(job[to]) * n + row, y, mode, clamp);
}

// kMost 1: every job for itself. 2: `runs` has pairs. 4: it has runs of three and four. A kernel that can share
// more needs more registers, which slows down jobs that are alone.
template <typename F, int R, int kMost>
__global__ void grouped_product_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ w,
                                       const float* __restrict__ row_scale, const int32_t* __restrict__ ids,
                                       const int32_t* __restrict__ map, const float* __restrict__ job_weight,
                                       void* __restrict__ out, int n, int k, int jobs_per_x, int mode, float clamp,
                                       const int32_t* __restrict__ runs) {
  __shared__ float part[kMost * R][kThreads];
  const auto product = [&](auto&& job, int used) {
    grouped_product<F, R>(x, w, row_scale, ids, map, job_weight, out, n, k, jobs_per_x, mode, clamp, job, used, part);
  };
  if constexpr (kMost == 1) {
    const int job[1] = {int(blockIdx.y)};
    product(job, 1);
  } else {
    const int32_t* run = runs + blockIdx.y * kMost;
    if (run[0] < 0) return;
    if constexpr (kMost == 2) {
      const int one[1] = {run[0]}, two[2] = {run[0], run[1]};
      if (run[1] < 0) product(one, 1);
      else product(two, 2);
    } else {
      const int four[4] = {run[0], run[1], run[2], run[3] < 0 ? run[0] : run[3]};
      product(four, run[3] < 0 ? 3 : 4);
    }
  }
}

// Rows of a panel tile: a run of `count` rows of one matrix. Without tables the rows are 0..rows-1 of matrix 0.
struct Tiles {
  const int32_t *expert, *start, *count, *total;  // total: number of tiles
  const int32_t *map, *x_row, *out_row;           // expert to matrix, tile row to activation row and output row
  const float* row_weight;                        // per tile row
  int rows;
};

using i32x8 = int __attribute__((ext_vector_type(8)));
using i32x4 = int __attribute__((ext_vector_type(4)));

// One tile: 32 * kDown activation rows by 64 * kAcross output rows. Each wave multiplies 32 by 64 of them.
constexpr int panel_shared(int down, int across) { return (32 * down + 64 * across) * 9 / 2; }

template <typename F, int kDown, int kAcross>
__device__ __forceinline__ void panel(i32x4* shared, const uint8_t* x, const uint8_t* w, const float* row_scale,
                                      const Tiles& t, int matrix, int first, int end, int column, void* out, int n,
                                      int k, int mode, float clamp) {
  constexpr int kRows = 32 * kDown, kCols = 64 * kAcross, kSize = 32 * kDown * kAcross;
  constexpr int kEach = kCols > kSize ? kCols / kSize : 1;  // weight rows unpacked per thread
  auto* sx = reinterpret_cast<i32x4(*)[2][kRows]>(shared);
  auto* sw = reinterpret_cast<i32x4(*)[2][kCols]>(shared + 4 * kRows);
  auto* x_scale = reinterpret_cast<float(*)[kRows]>(shared + 4 * (kRows + kCols));
  auto* w_scale = reinterpret_cast<float(*)[kCols]>(x_scale + 2);
  const int id = threadIdx.x, lane = id & 31, wave = id / 32, col0 = column * kCols;
  const size_t row_bytes = size_t(k / (kSub * F::kGroup)) * F::kBytes;
  const int x_at = min(first + id, end - 1);
  const uint8_t* xp = x + staged_bytes(k) * (t.x_row ? t.x_row[x_at] : x_at);
  const uint8_t* line[kEach];
#pragma unroll
  for (int e = 0; e < kEach; ++e) line[e] = w + (size_t(matrix) * n + min(col0 + id + e * kSize, n - 1)) * row_bytes;

  // Weights are read a group ahead of use, activations a chunk ahead.
  GroupTrits now[kEach][F::kParts], next[kEach][F::kParts];
  float now_scale[kEach], next_scale[kEach], xs = 0;
  i32x4 xv[2];
  const auto read_weights = [&](int group) {
    if (id >= kCols) return;
    const int s = group % F::kGroup, at = group / F::kGroup * F::kBytes;
#pragma unroll
    for (int e = 0; e < kEach; ++e) {
#pragma unroll
      for (int part = 0; part < F::kParts; ++part)
        next[e][part].load(F::trits(line[e] + at, s, part), F::heads(line[e] + at, s, part));
      next_scale[e] = F::scale(line[e] + at, s);
    }
  };
  const auto advance = [&] {
#pragma unroll
    for (int e = 0; e < kEach; ++e) {
#pragma unroll
      for (int part = 0; part < F::kParts; ++part) now[e][part] = next[e][part];
      now_scale[e] = next_scale[e];
    }
  };
  const auto read_x = [&](int group, int c) {
    if (id >= kRows) return;
    const i32x4* from = reinterpret_cast<const i32x4*>(xp + group * kSub + c * 32);
    xv[0] = from[0];
    xv[1] = from[1];
    if (c == 0) xs = reinterpret_cast<const float*>(xp + k)[group];
  };
  // Puts chunk c of `now` and the last activations read into the shared buffer.
  const auto stage = [&](int group, auto chunk) {
    constexpr int c = decltype(chunk)::value, buf = c & 1;
    if (id < kRows) {
      sx[buf][0][id] = xv[0];
      sx[buf][1][id] = xv[1];
      if (c == 0) x_scale[group & 1][id] = xs;
    }
    if (id < kCols) {
#pragma unroll
      for (int e = 0; e < kEach; ++e) {
        Trits raw[F::kParts];
#pragma unroll
        for (int part = 0; part < F::kParts; ++part) raw[part] = now[e][part].template chunk<c>();
        uint32_t d[8] = {};
        F::unpack(raw, c, d);
        i32x4 v[2];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i / 4][i % 4] = int((d[i] + (128u - F::kOffset) * 0x01010101u) ^ 0x80808080u);
        sw[buf][0][id + e * kSize] = v[0];
        sw[buf][1][id + e * kSize] = v[1];
        if (c == 0) w_scale[group & 1][id + e * kSize] = now_scale[e];
      }
    }
  };

  const int r0 = wave / kAcross * 32, c0 = wave % kAcross * 64 + (lane & 15), groups = k / kSub;
  const int blocks = first + r0 + 16 < end ? 2 : first + r0 < end ? 1 : 0;
  float acc[2][4][8] = {};
  i32x8 sum[2][4] = {};
  const auto multiply = [&](int buf) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      i32x4 b[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) b[h] = sw[buf][half][c0 + 16 * h];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (i >= blocks) break;
        const i32x4 a = sx[buf][half][r0 + 16 * i + (lane & 15)];
#pragma unroll
        for (int h = 0; h < 4; ++h)
          sum[i][h] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b[h], sum[i][h], false);
      }
    }
  };
  read_weights(0);
  read_x(0, 0);
  advance();
  stage(0, Int<0>{});
  read_x(0, 1);
  __syncthreads();
#pragma unroll 1
  for (int group = 0; group < groups; ++group) {
    const bool more = group + 1 < groups;
    stage(group, Int<1>{});
    if (more) read_weights(group + 1);
    read_x(group, 2);
    multiply(0);
    __syncthreads();
    stage(group, Int<2>{});
    read_x(group, 3);
    multiply(1);
    __syncthreads();
    stage(group, Int<3>{});
    if (more) read_x(group + 1, 0);
    multiply(0);
    __syncthreads();
    if (more) {
      advance();
      stage(group + 1, Int<0>{});
      read_x(group + 1, 1);
    }
    multiply(1);
    float bs[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) bs[h] = w_scale[group & 1][c0 + 16 * h];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (i >= blocks) break;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const float as = x_scale[group & 1][r0 + 16 * i + 2 * v + (lane >> 4)];
#pragma unroll
        for (int h = 0; h < 4; ++h) acc[i][h][v] += as * bs[h] * float(sum[i][h][v]);
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) sum[i][h] = 0;
    }
    __syncthreads();
  }
  // Constant indices keep the accumulators in registers.
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int row = first + r0 + 2 * i + (lane >> 4);
    if (row >= end) continue;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int col = col0 + c0 + 16 * h;
      if (col >= n) break;
      float y = acc[i / 8][h][i % 8];
      if (row_scale) y *= row_scale[size_t(matrix) * n + col];
      if (t.row_weight) y *= t.row_weight[row];
      store(out, size_t(t.out_row ? t.out_row[row] : row) * n + col, y, mode, clamp);
    }
  }
}

template <typename F>
__global__ __launch_bounds__(256) void dense_panel_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                          Tiles t, void* __restrict__ out, int n, int k, int mode,
                                                          float clamp) {
  __shared__ i32x4 shared[panel_shared(4, 2)];
  const int first = blockIdx.y * 128;
  panel<F, 4, 2>(shared, x, w, nullptr, t, 0, first, min(first + 128, t.rows), blockIdx.x, out, n, k, mode, clamp);
}

template <typename F>
__global__ __launch_bounds__(256) void routed_panel_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                           const float* __restrict__ row_scale, Tiles t,
                                                           void* __restrict__ out, int n, int k, int mode,
                                                           float clamp) {
  const int tile = blockIdx.y, column = blockIdx.x;
  if (tile >= *t.total) return;
  const int matrix = t.map ? t.map[t.expert[tile]] : t.expert[tile], first = t.start[tile], count = t.count[tile];
  if (matrix < 0 || count < 1) return;
  // Fewer rows leave waves for more output columns.
  const int end = first + count;
  __shared__ i32x4 shared[panel_shared(1, 8)];  // the largest of the three
  if (count > 64) panel<F, 4, 2>(shared, x, w, row_scale, t, matrix, first, end, column, out, n, k, mode, clamp);
  else if (count > 32) {
    if (column * 256 >= n) return;
    panel<F, 2, 4>(shared, x, w, row_scale, t, matrix, first, end, column, out, n, k, mode, clamp);
  } else if (column * 512 < n) {
    panel<F, 1, 8>(shared, x, w, row_scale, t, matrix, first, end, column, out, n, k, mode, clamp);
  }
}

template <typename F>
void launch(const void* x, const void* w, const void* row_scale, const void* ids, const void* map,
            const void* job_weight, void* out, int n, int k, int jobs, int jobs_per_x, int mode, float clamp,
            const void* groups, int jobs_per_row, hipStream_t stream) {
  const auto run = [&](auto kernel, int rows_per_wave, int jobs, auto... more) {
    const int rows = kThreads / 32 * rows_per_wave;
    kernel<<<dim3((n + rows - 1) / rows, jobs), kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(w), static_cast<const float*>(row_scale),
        static_cast<const int32_t*>(ids), static_cast<const int32_t*>(map), static_cast<const float*>(job_weight), out,
        n, k, jobs_per_x, mode, clamp, more...);
  };
  if constexpr (F::kParts == 3) {
    run(product_kernel<F>, 1, jobs);
  } else {
    const auto* pairs = static_cast<const int32_t*>(groups);
    const auto sizes = [&](auto rows) {
      constexpr int R = decltype(rows)::value;
      if (!groups) return run(grouped_product_kernel<F, R, 1>, R, jobs, pairs);
      run(grouped_product_kernel<F, R, 2>, R, jobs, pairs);
      // One input row never uses a matrix twice.
      if (jobs >= 3 * jobs_per_row) run(grouped_product_kernel<F, R, 4>, R, jobs / 3, pairs + 2 * jobs);
    };
    if (k / kSub % 8) sizes(Int<8>());
    else sizes(Int<4>());
  }
}

template <typename Launch>
int with_format(int type, int k, Launch launch) {
  const auto run = [&](auto format) {
    if (k % (kSub * decltype(format)::kGroup)) return int(hipErrorInvalidValue);
    launch(format);
    return int(hipGetLastError());
  };
  switch (type) {
    case 66: return run(U27_1{});
    case 67: return run(T3_2{});
    case 73: return run(U9_2{});
    default: return hipErrorInvalidValue;
  }
}

}  // namespace

extern "C" int hipengine_ternary_stage(const void* x, const void* signs, void* out, int rows, int k, int block,
                                       int bf16, hipStream_t stream) {
  if (!x || !out || rows < 1 || k < 1 || (block != 512 && block != 1024) || k % block) return hipErrorInvalidValue;
  const dim3 grid_size(k / block, rows);
  auto* sp = static_cast<const int8_t*>(signs);
  auto* op = static_cast<uint8_t*>(out);
  if (block == 512) stage_kernel<512><<<grid_size, 128, 0, stream>>>(x, bf16, sp, op, k);
  else stage_kernel<1024><<<grid_size, 128, 0, stream>>>(x, bf16, sp, op, k);
  return hipGetLastError();
}

// Finds the jobs with equal ids, for `groups` of the product: 4 int32 per job.
extern "C" int hipengine_ternary_share_jobs(const void* ids, void* groups, int jobs, hipStream_t stream) {
  if (!ids || !groups || jobs < 1) return hipErrorInvalidValue;
  auto* pairs = static_cast<int32_t*>(groups);
  share_jobs_kernel<<<1, kThreads, 0, stream>>>(static_cast<const int32_t*>(ids), pairs, pairs + 2 * jobs, jobs);
  return hipGetLastError();
}

extern "C" int hipengine_ternary_product(int type, const void* x, const void* w, const void* row_scale,
                                         const void* ids, const void* map, const void* job_weight, void* out, int n,
                                         int k, int jobs, int jobs_per_x, int mode, float clamp, const void* groups,
                                         int jobs_per_row, hipStream_t stream) {
  if (!x || !w || !out || n < 1 || k < 1 || jobs < 1 || jobs_per_x < 1 || mode < 0 || mode > 3 ||
      ((mode & kClampedRelu2) && !(clamp > 0)) || (map && !ids) || (groups && (!ids || type == 66 || jobs_per_row < 1))) {
    return hipErrorInvalidValue;
  }
  return with_format(type, k, [&](auto format) {
    launch<decltype(format)>(x, w, row_scale, ids, map, job_weight, out, n, k, jobs, jobs_per_x, mode, clamp, groups,
                             jobs_per_row, stream);
  });
}

// Rows 0..rows-1 of x by one matrix, 2 to 8 rows. Seven rows run as eight, so x must have room for eight.
extern "C" int hipengine_ternary_dense_rows(int type, const void* x, const void* w, void* out, int rows, int n, int k,
                                            int mode, float clamp, hipStream_t stream) {
  if (!x || !w || !out || rows < 2 || rows > 8 || n < 1 || k < 1 || mode < 0 || mode > 3 ||
      ((mode & kClampedRelu2) && !(clamp > 0))) {
    return hipErrorInvalidValue;
  }
  return with_format(type, k, [&](auto format) {
    const auto run = [&](auto count) {
      constexpr int X = decltype(count)::value;
      if ((rows == 7 ? 8 : rows) != X) return;
      constexpr int R = X == 8 ? 4 : 1, kRows = kThreads / 32 * R;
      dense_rows_kernel<decltype(format), X, R><<<(n + kRows - 1) / kRows, kThreads, 0, stream>>>(
          static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(w), out, rows, n, k, mode, clamp);
    };
    run(Int<2>()), run(Int<3>()), run(Int<4>()), run(Int<5>()), run(Int<6>()), run(Int<8>());
  });
}

// Dense prompt product: rows 0..rows-1 of x by one matrix.
extern "C" int hipengine_ternary_dense_panel(int type, const void* x, const void* w, void* out, int rows, int n, int k,
                                             int mode, float clamp, hipStream_t stream) {
  if (!x || !w || !out || rows < 1 || n < 1 || k < 1 || mode < 0 || mode > 3 ||
      ((mode & kClampedRelu2) && !(clamp > 0))) {
    return hipErrorInvalidValue;
  }
  return with_format(type, k, [&](auto format) {
    Tiles t{};
    t.rows = rows;
    dense_panel_kernel<decltype(format)><<<dim3((n + 127) / 128, (rows + 127) / 128), 256, 0, stream>>>(
        static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(w), t, out, n, k, mode, clamp);
  });
}

// Routed prompt product over tiles of at most 128 rows, as sorted by expert.
extern "C" int hipengine_ternary_routed_panel(int type, const void* x, const void* w, const void* row_scale,
                                              const int32_t* map, const int32_t* expert, const int32_t* start,
                                              const int32_t* count, const int32_t* total, const int32_t* x_row,
                                              const int32_t* out_row, const float* row_weight, void* out, int max_tiles,
                                              int n, int k, int mode, float clamp, hipStream_t stream) {
  if (!x || !w || !expert || !start || !count || !total || !out || max_tiles < 1 || n < 1 || k < 1 || mode < 0 ||
      mode > 3 || ((mode & kClampedRelu2) && !(clamp > 0))) {
    return hipErrorInvalidValue;
  }
  return with_format(type, k, [&](auto format) {
    const Tiles t{expert, start, count, total, map, x_row, out_row, row_weight, 0};
    routed_panel_kernel<decltype(format)><<<dim3((n + 127) / 128, max_tiles), 256, 0, stream>>>(
        static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(w), static_cast<const float*>(row_scale), t, out,
        n, k, mode, clamp);
  });
}

extern "C" int hipengine_ternary_rotate_panel(const void* x, const void* signs, void* out, int rows, int k, int block,
                                              hipStream_t stream) {
  if (!x || !out || rows < 1 || k < 1 || (block != 512 && block != 1024) || k % block) return hipErrorInvalidValue;
  const dim3 grid_size(k / block, rows);
  auto* xp = static_cast<const uint16_t*>(x);
  auto* sp = static_cast<const int8_t*>(signs);
  auto* op = static_cast<u32x4*>(out);
  if (block == 512) rotate_panel_kernel<512><<<grid_size, 128, 0, stream>>>(xp, sp, op, k);
  else rotate_panel_kernel<1024><<<grid_size, 128, 0, stream>>>(xp, sp, op, k);
  return hipGetLastError();
}

extern "C" int hipengine_ternary_expand_panel(int type, const void* w, void* out, int n, int k, hipStream_t stream) {
  if (!w || !out || n < 1 || k < 1 || n % 128) return hipErrorInvalidValue;
  return with_format(type, k, [&](auto format) {
    expand_panel_kernel<decltype(format)><<<dim3((size_t(n) * (k / 32) + 255) / 256), 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), static_cast<u32x4*>(out), n, k);
  });
}
