// Unpack a whole Q4_K, Q5_K, Q6_K or Q8_0 matrix into row-major FP16.
//
// The caller multiplies the result with the FP16 WMMA product and then reuses
// the storage for the next matrix, so a prefill projection reads its packed
// weight once however many rows it has. One wave owns one 256-value span and
// each lane writes eight consecutive values. Block layouts follow llama.cpp
// ggml-quants.c (MIT).
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr int kQ4K = 0, kQ5K = 1, kQ6K = 2, kQ80 = 3;

template <int Q>
constexpr int kSpanBytes = Q == kQ4K ? 144 : Q == kQ5K ? 176 : Q == kQ6K ? 210 : 272;

__device__ __forceinline__ uint32_t load_u32(const void* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

__device__ __forceinline__ float half_at(const uint8_t* p) {
  _Float16 h;
  __builtin_memcpy(&h, p, sizeof(h));
  return static_cast<float>(h);
}

__device__ __forceinline__ int byte_of(const uint32_t (&w)[2], int j) {
  return static_cast<int>((w[j >> 2] >> (8 * (j & 3))) & 0xffu);
}

template <int Q>
__launch_bounds__(256)
__global__ void unpack_kernel(
    const uint8_t* __restrict__ weight, _Float16* __restrict__ out, int64_t spans) {
  const int64_t span = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (span >= spans) return;
  const int lane = threadIdx.x & 31;
  const int first = lane * 8;
  const uint8_t* b = weight + span * kSpanBytes<Q>;
  _Float16 v[8];
  if constexpr (Q == kQ80) {
    b += (first >> 5) * 34;
    const float d = half_at(b);
    const uint8_t* bytes = b + 2 + (first & 31);
    const uint32_t q[2] = {load_u32(bytes), load_u32(bytes + 4)};
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>(byte_of(q, j))));
  } else if constexpr (Q == kQ6K) {
    const int half = first >> 7;
    const uint8_t* low = b + half * 64 + (first & 63);
    const uint8_t* high = b + 128 + half * 32 + (first & 31);
    const uint32_t l[2] = {load_u32(low), load_u32(low + 4)};
    const uint32_t h[2] = {load_u32(high), load_u32(high + 4)};
    const int low_shift = 4 * ((first >> 6) & 1), high_shift = 2 * ((first >> 5) & 3);
    const float d = half_at(b + 208) *
        static_cast<float>(static_cast<int8_t>(b[192 + (first >> 4)]));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q = ((byte_of(l, j) >> low_shift) & 15) |
          (((byte_of(h, j) >> high_shift) & 3) << 4);
      v[j] = static_cast<_Float16>(d * static_cast<float>(q - 32));
    }
  } else {
    const int sub = first >> 5;
    const int s = b[4 + (sub & 3)], m = b[8 + (sub & 3)], both = b[12 + (sub & 3)];
    const int scale = sub < 4 ? (s & 63) : ((both & 15) | ((s >> 2) & 48));
    const int minimum = sub < 4 ? (m & 63) : ((both >> 4) | ((m >> 2) & 48));
    const float d = half_at(b) * static_cast<float>(scale);
    const float dm = half_at(b + 2) * static_cast<float>(minimum);
    const uint8_t* low = b + (Q == kQ5K ? 48 : 16) + (sub >> 1) * 32 + (first & 31);
    const uint32_t l[2] = {load_u32(low), load_u32(low + 4)};
    uint32_t h[2] = {0, 0};
    if constexpr (Q == kQ5K) {
      const uint8_t* high = b + 16 + (first & 31);
      h[0] = load_u32(high);
      h[1] = load_u32(high + 4);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int q = (byte_of(l, j) >> (4 * (sub & 1))) & 15;
      if constexpr (Q == kQ5K) q |= ((byte_of(h, j) >> sub) & 1) << 4;
      v[j] = static_cast<_Float16>(d * static_cast<float>(q) - dm);
    }
  }
  uint4 packed;
  __builtin_memcpy(&packed, v, sizeof(packed));
  *reinterpret_cast<uint4*>(out + span * 256 + first) = packed;
}

template <int Q>
int launch(const uint8_t* weight, void* out, int64_t spans, hipStream_t stream) {
  hipLaunchKernelGGL((unpack_kernel<Q>), dim3(static_cast<unsigned int>((spans + 7) / 8)),
                     dim3(256), 0, stream, weight, static_cast<_Float16*>(out), spans);
  return static_cast<int>(hipGetLastError());
}

}  // namespace

extern "C" int hipengine_gguf_dense_unpack_f16(
    int quant, const uint8_t* weight, void* out, int64_t values, void* stream) {
  if (!weight || !out || reinterpret_cast<uintptr_t>(out) % 16 || values <= 0 || values % 256)
    return static_cast<int>(hipErrorInvalidValue);
  const auto s = static_cast<hipStream_t>(stream);
  switch (quant) {
    case kQ4K: return launch<kQ4K>(weight, out, values / 256, s);
    case kQ5K: return launch<kQ5K>(weight, out, values / 256, s);
    case kQ6K: return launch<kQ6K>(weight, out, values / 256, s);
    case kQ80: return launch<kQ80>(weight, out, values / 256, s);
    default: return static_cast<int>(hipErrorInvalidValue);
  }
}
