// Decode-time products with balanced-ternary GGUF weights (gfx1151).
//
// Weight layouts: hipengine/quant/gguf_ternary.py. The trit unpacking follows
// TernaryNet/llama.cpp@ce0c72e (MIT), ggml/src/ggml-cuda/vecdotq.cuh.
//
// Activations are staged once per input row: the signed Hadamard rotation, then
// int8 with one FP32 scale per 128 values and an int32 sum per 32. A wave owns
// one output row and its lanes take 32 weights at a time.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kSub = 128, kThreads = 128;

struct __attribute__((packed)) Word { uint32_t v; };
struct __attribute__((packed)) Half { uint16_t v; };
__device__ __forceinline__ uint32_t word(const uint8_t* p) { return reinterpret_cast<const Word*>(p)->v; }
__device__ __forceinline__ uint32_t half(const uint8_t* p) { return reinterpret_cast<const Half*>(p)->v; }

// Bytes 1 and 3 of a, then of b.
__device__ __forceinline__ uint32_t odd_bytes(uint32_t a, uint32_t b) {
  return ((a >> 8) & 0xFFu) | ((a >> 16) & 0xFF00u) | ((b << 8) & 0xFF0000u) | (b & 0xFF000000u);
}

// Adds m times the trits (0..2) of 32 weights to the byte lanes of d[8].
__device__ __forceinline__ void add_trits(const uint8_t* qs, const uint8_t* qh, int c, uint32_t m, uint32_t* d) {
  const uint32_t w = word(qs + 4 * c), v = half(qs + 16 + 2 * c), sh = qh[c >> 1];
  const uint32_t e = w & 0x00FF00FFu, o = (w >> 8) & 0x00FF00FFu;
  uint32_t prev = 0, power = 3;
  for (int i = 0; i < 5; ++i, power *= 3) {
    const uint32_t p = (((e * power) >> 8) & 0x00FF00FFu) | ((o * power) & 0xFF00FF00u);
    d[i] += m * (p - 3u * prev);
    prev = p;
  }
  const uint32_t x0 = v & 0xFFu, x1 = v >> 8;
  d[5] += m * (odd_bytes(x0 * (3u | (9u << 16)), x0 * (27u | (81u << 16))) * 0xFFFFFD01u);
  d[6] += m * (odd_bytes(x1 * (3u | (9u << 16)), x1 * (27u | (81u << 16))) * 0xFFFFFD01u);
  const uint32_t xx = x0 | (x1 << 16);
  const uint32_t hi = (c & 1) ? (27u | (81u << 16)) : (3u | (9u << 16));
  const uint32_t lo = (c & 1) ? (9u | (27u << 16)) : (1u | (3u << 16));
  d[7] += m * (odd_bytes(xx * 243u, sh * hi) - 3u * odd_bytes(xx * 81u, sh * lo));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  const uint32_t u = __float_as_uint(f);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float grid(uint32_t k) { return k ? exp2f((int(k) - 328) * (1.f / 32)) : 0.f; }

// kGroup: 128-weight groups per block. digits() leaves code + kOffset in the lanes.
struct T3_2 {
  static constexpr int kBytes = 108, kGroup = 4, kOffset = 1;
  static __device__ __forceinline__ float scale(const uint8_t* b, int s) { return grid(b[s]); }
  static __device__ __forceinline__ void digits(const uint8_t* b, int s, int c, uint32_t* d) {
    add_trits(b + 12 + 24 * s, b + 4 + 2 * s, c, 1, d);
  }
};
struct U9_2 {
  static constexpr int kBytes = 106, kGroup = 2, kOffset = 4;
  static __device__ __forceinline__ float scale(const uint8_t* b, int s) { return grid(b[s]); }
  static __device__ __forceinline__ void digits(const uint8_t* b, int s, int c, uint32_t* d) {
    const uint8_t* p = b + 2 + 52 * s;
    add_trits(p + 2, p, c, 3, d);
    add_trits(p + 26, p + 50, c, 1, d);
  }
};
struct U27_1 {
  static constexpr int kBytes = 80, kGroup = 1, kOffset = 13;
  static __device__ __forceinline__ float scale(const uint8_t* b, int) {
    return float(*reinterpret_cast<const _Float16*>(b));
  }
  static __device__ __forceinline__ void digits(const uint8_t* b, int, int c, uint32_t* d) {
    add_trits(b + 4, b + 2, c, 9, d);
    add_trits(b + 28, b + 52, c, 3, d);
    add_trits(b + 56, b + 54, c, 1, d);
  }
};

// Staged activations of one row: k int8 values, k/128 FP32 scales, k/32 int32 sums.
__host__ __device__ __forceinline__ size_t staged_bytes(int k) { return size_t(k) + k / kSub * 4 + k / 32 * 4; }

template <int kBlock>
__global__ void stage_kernel(const void* __restrict__ x, int bf16, const int8_t* __restrict__ signs, uint8_t* __restrict__ out,
                             int k) {
  // One rotation block per group; every thread holds kBlock / 128 values per pass.
  __shared__ float s[kBlock];
  const int block = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const size_t at = size_t(row) * k + size_t(block) * kBlock;
  const auto in = [&](int i) {
    return bf16 ? bf16_to_f32(static_cast<const uint16_t*>(x)[at + i]) : static_cast<const float*>(x)[at + i];
  };
  const int8_t* sg = signs ? signs + size_t(block) * kBlock : nullptr;
  const float norm = signs ? (kBlock == 512 ? 0.044194173824159216f : 0.03125f) : 1.f;
  for (int i = t; i < kBlock; i += kSub) s[i] = sg ? in(i) * sg[i] : in(i);
  __syncthreads();
  if (signs) {
    for (int h = 1; h < kBlock; h <<= 1) {
      for (int i = t; i < kBlock / 2; i += kSub) {
        const int a = ((i & ~(h - 1)) << 1) | (i & (h - 1));
        const float u = s[a], v = s[a + h];
        s[a] = u + v;
        s[a + h] = u - v;
      }
      __syncthreads();
    }
  }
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

// Job j multiplies input row j / jobs_per_x by matrix map[ids[j]]; no map means ids[j], no ids matrix 0, and a
// negative matrix skips the job. The result is times row_scale and then job_weight.
enum Output { kF32 = 0, kBf16 = 1, kClampedRelu2 = 2 };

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
      F::digits(b, s, chunk & 3, d);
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
  if (mode == kClampedRelu2) {
    acc = clamp * tanhf(acc / clamp);
    acc = acc > 0 ? acc * acc : 0.f;
  }
  const size_t at = size_t(job) * n + row;
  if (mode == kBf16) static_cast<uint16_t*>(out)[at] = f32_to_bf16(acc);
  else static_cast<float*>(out)[at] = acc;
}

template <typename F>
void launch(const void* x, const void* w, const void* row_scale, const void* ids, const void* map,
            const void* job_weight, void* out, int n, int k, int jobs, int jobs_per_x, int mode, float clamp,
            hipStream_t stream) {
  const dim3 grid_size((n + kThreads / 32 - 1) / (kThreads / 32), jobs);
  product_kernel<F><<<grid_size, kThreads, 0, stream>>>(
      static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(w), static_cast<const float*>(row_scale),
      static_cast<const int32_t*>(ids), static_cast<const int32_t*>(map), static_cast<const float*>(job_weight), out,
      n, k, jobs_per_x, mode, clamp);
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

extern "C" int hipengine_ternary_product(int type, const void* x, const void* w, const void* row_scale,
                                         const void* ids, const void* map, const void* job_weight, void* out, int n,
                                         int k, int jobs, int jobs_per_x, int mode, float clamp, hipStream_t stream) {
  if (!x || !w || !out || n < 1 || k < 1 || jobs < 1 || jobs_per_x < 1 || mode < kF32 || mode > kClampedRelu2 ||
      (mode == kClampedRelu2 && !(clamp > 0)) || (map && !ids)) {
    return hipErrorInvalidValue;
  }
  const auto run = [&](auto format) {
    using F = decltype(format);
    if (k % (kSub * F::kGroup)) return int(hipErrorInvalidValue);
    launch<F>(x, w, row_scale, ids, map, job_weight, out, n, k, jobs, jobs_per_x, mode, clamp, stream);
    return int(hipGetLastError());
  };
  switch (type) {
    case 66: return run(U27_1{});
    case 67: return run(T3_2{});
    case 73: return run(U9_2{});
    default: return hipErrorInvalidValue;
  }
}
