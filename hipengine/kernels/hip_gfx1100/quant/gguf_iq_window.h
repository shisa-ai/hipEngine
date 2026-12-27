// Eight-value windows of raw IQ4_XS, IQ3_S, IQ3_XXS, Q4_K, Q5_K and Q6_K blocks.
//
// Window ``w`` (0..31) holds values 8w..8w+7 of a 256-value block. Weight j is
// ``scale * code[j] - offset``. Reading a window takes a few whole words, and
// every kernel that includes this file unpacks a weight the same way. Block
// layouts follow llama.cpp ggml-quants.c (MIT).
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

#include "gguf_iq_dense_tables.h"
#include "gguf_iq3_s_grid.h"

namespace {

constexpr int kIQ4XS = 0, kIQ3S = 1, kIQ3XXS = 2, kQ4K = 3, kQ5K = 4, kQ6K = 5;

template <int Q>
constexpr int kBlockBytes = Q == kIQ4XS ? 136 : Q == kIQ3S ? 110 : Q == kIQ3XXS ? 98 :
    Q == kQ5K ? 176 : Q == kQ6K ? 210 : 144;

__device__ __forceinline__ uint32_t load_u32(const void* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

__device__ __forceinline__ uint32_t load_u16(const void* p) {
  uint16_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

__device__ __forceinline__ float half_bits(uint32_t bits) {
  union { uint16_t u; _Float16 h; } v;
  v.u = static_cast<uint16_t>(bits);
  return static_cast<float>(v.h);
}

__device__ __forceinline__ float bf16_bits(uint32_t bits) {
  return __builtin_bit_cast(float, bits << 16);
}

__device__ __forceinline__ uint16_t bf16_round(float x) {
  const uint32_t u = __builtin_bit_cast(uint32_t, x);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ int byte_of(uint32_t word, int j) {
  return static_cast<int>((word >> (8 * j)) & 0xffu);
}

// IQ4_XS codebook, indexed by nibble.
__device__ __constant__ float kIQ4Values[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
    1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

struct WindowScale {
  float scale;
  float offset;  // zero except for Q4_K and Q5_K
};

template <int Q>
__device__ __forceinline__ WindowScale window_codes(
    const uint8_t* b, int window, const float* codebook, float (&code)[8]) {
  const int group = window >> 2;  // 32-value group inside the block
  const int part = window & 3;    // eight-value window inside the group
  if constexpr (Q == kIQ4XS) {
    const uint32_t head = load_u32(b);
    const uint32_t low = load_u32(b + 4);
    const int scale = static_cast<int>(
        ((low >> (4 * group)) & 15u) | (((head >> (16 + 2 * group)) & 3u) << 4)) - 32;
    const uint8_t* bytes = b + 8 + group * 16 + (part & 1) * 8;
    const uint32_t p[2] = {load_u32(bytes), load_u32(bytes + 4)};
    const int shift = (part >> 1) * 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) code[j] = codebook[(byte_of(p[j >> 2], j & 3) >> shift) & 15];
    return {half_bits(head) * static_cast<float>(scale), 0.0f};
  } else if constexpr (Q == kQ6K) {
    const uint8_t* low = b + (group >> 2) * 64 + (window & 7) * 8;
    const uint8_t* high = b + 128 + (group >> 2) * 32 + part * 8;
    const uint32_t l[2] = {load_u32(low), load_u32(low + 4)};
    const uint32_t h[2] = {load_u32(high), load_u32(high + 4)};
    const int low_shift = 4 * ((group >> 1) & 1), high_shift = 2 * (group & 3);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      code[j] = static_cast<float>(
          (((byte_of(l[j >> 2], j & 3) >> low_shift) & 15) |
           (((byte_of(h[j >> 2], j & 3) >> high_shift) & 3) << 4)) - 32);
    return {half_bits(load_u16(b + 208)) *
                static_cast<float>(static_cast<int8_t>(b[192 + (window >> 1)])), 0.0f};
  } else if constexpr (Q == kQ4K || Q == kQ5K) {
    const uint32_t head = load_u32(b);
    const uint32_t s0 = load_u32(b + 4), s1 = load_u32(b + 8), s2 = load_u32(b + 12);
    const int at = 8 * (group & 3);
    uint32_t scale, minimum;
    if (group < 4) {
      scale = (s0 >> at) & 63u;
      minimum = (s1 >> at) & 63u;
    } else {
      scale = ((s2 >> at) & 15u) | (((s0 >> (at + 6)) & 3u) << 4);
      minimum = ((s2 >> (at + 4)) & 15u) | (((s1 >> (at + 6)) & 3u) << 4);
    }
    const uint8_t* bytes = b + (Q == kQ5K ? 48 : 16) + (group >> 1) * 32 + part * 8;
    const uint32_t p[2] = {load_u32(bytes), load_u32(bytes + 4)};
    const int shift = (group & 1) * 4;
    uint32_t h[2] = {0, 0};
    if constexpr (Q == kQ5K) {
      h[0] = load_u32(b + 16 + part * 8);
      h[1] = load_u32(b + 20 + part * 8);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int q = (byte_of(p[j >> 2], j & 3) >> shift) & 15;
      if constexpr (Q == kQ5K) q |= ((byte_of(h[j >> 2], j & 3) >> group) & 1) << 4;
      code[j] = static_cast<float>(q);
    }
    return {half_bits(head) * static_cast<float>(scale),
            half_bits(head >> 16) * static_cast<float>(minimum)};
  } else {
    uint32_t grid[2], signs;
    float scale;
    const uint32_t index = load_u16(b + 2 + group * 8 + part * 2);
    if constexpr (Q == kIQ3S) {
      const uint32_t high = static_cast<uint32_t>(b[66 + group]) >> (2 * part);
      grid[0] = load_u32(iq3_grid + 4 * ((index & 255u) | ((high & 1u) << 8)));
      grid[1] = load_u32(iq3_grid + 4 * ((index >> 8) | ((high & 2u) << 7)));
      signs = b[74 + window];
      scale = static_cast<float>(
          1 + 2 * ((b[106 + (group >> 1)] >> (4 * (group & 1))) & 15));
    } else {
      grid[0] = load_u32(iq3_xxs_grid + 4 * (index & 255u));
      grid[1] = load_u32(iq3_xxs_grid + 4 * (index >> 8));
      const uint32_t aux = load_u32(b + 66 + 4 * group);
      signs = (aux >> (7 * part)) & 127u;
      signs |= (__popc(signs) & 1u) << 7;
      scale = (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t flip = (signs << (31 - j)) & 0x80000000u;
      code[j] = __builtin_bit_cast(float, __builtin_bit_cast(
          uint32_t, static_cast<float>(byte_of(grid[j >> 2], j & 3))) ^ flip);
    }
    return {half_bits(load_u16(b)) * scale, 0.0f};
  }
}

// Call from every thread before the first window; other formats need no table.
template <int Q>
__device__ __forceinline__ void fill_codebook(float* shared) {
  if constexpr (Q == kIQ4XS) {
    if (threadIdx.x < 16) shared[threadIdx.x] = kIQ4Values[threadIdx.x];
    __syncthreads();
  }
}

}  // namespace
