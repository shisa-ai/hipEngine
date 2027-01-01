// GGUF Q4_K, Q5_K, Q6_K and Q8_0 rows for kernels in which one wave of 32 lanes holds one row.
//
// Lane l takes the weights at positions 32 s + l of every block. It keeps four partial sums,
// number s & 3 for sub-block s, as the one-row kernels with 128 lanes do, and Reduce adds them
// in their order. So a product has the bits of those kernels.
#pragma once

#include <hip/hip_runtime.h>

#include <stdint.h>

namespace gguf_wave {

using half_t = _Float16;
constexpr int kBlock = 256;  // Weights per block. Of Q8_0, eight of its own blocks.
template <int Q>
constexpr int kBlockBytes = Q == 4 ? 144 : Q == 5 ? 176 : Q == 6 ? 210 : 8 * 34;

__device__ __forceinline__ float FromBf16(uint16_t value) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t ToBf16(float value) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, value);
  return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float FromF16(uint32_t bits) {
  return static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(bits)));
}

// Four words that the whole wave needs, from an address that is the same in every lane.
__device__ __forceinline__ void Shared(const uint8_t* p, uint32_t (&word)[4]) {
  const auto address = reinterpret_cast<uint64_t>(p);
  const uint32_t high = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32));
  const uint32_t low = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address));
  const uint64_t same = static_cast<uint64_t>(high) << 32 | low;
  const auto* from = reinterpret_cast<const __attribute__((address_space(4))) uint32_t*>(same);
#pragma unroll
  for (int i = 0; i < 4; ++i) word[i] = from[i];
}

// One lane's eight weights of a block: number s belongs to position 32 s + lane.
template <int Q>
__device__ __forceinline__ void Decode(const uint8_t* block, int lane, float (&w)[8]) {
  uint32_t head[4];
  if constexpr (Q == 6) {
    // The blocks have 210 bytes, so this read is only aligned to two.
    __builtin_memcpy(head, block + 192, 16);
    uint16_t bits;
    __builtin_memcpy(&bits, block + 208, 2);
    const float d = FromF16(bits);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const unsigned lo = block[(s / 4) * 64 + (s & 1) * 32 + lane];
      const unsigned hi = block[128 + (s / 4) * 32 + lane];
      const int q = static_cast<int>(((lo >> ((s & 2) * 2)) & 15u) |
                                     (((hi >> (2 * (s & 3))) & 3u) << 4)) - 32;
      const int scale = static_cast<int8_t>(head[s / 2] >> ((s & 1) * 16 + (lane >> 4) * 8));
      w[s] = d * static_cast<float>(scale * q);
    }
  } else if constexpr (Q == 8) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      uint16_t bits;
      __builtin_memcpy(&bits, block + s * 34, 2);
      w[s] = FromF16(bits) * static_cast<float>(static_cast<int8_t>(block[s * 34 + 2 + lane]));
    }
  } else {
    // Words 1 to 3: six bits each of the scales, then of the offsets. Those of the second half
    // have their upper two bits above the ones of the first, and the lower four in the last word.
    Shared(block, head);
    const float d = FromF16(head[0]), dm = FromF16(head[0] >> 16);
    const unsigned high = Q == 5 ? block[16 + lane] : 0u;
    constexpr int codes = Q == 5 ? 48 : 16;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const unsigned byte = block[codes + (s / 2) * 32 + lane];
      const unsigned nibble = (byte >> ((s & 1) * 4)) & 15u;
      const float q = static_cast<float>(nibble | (((high >> s) & 1u) << 4));
      const int at = (s & 3) * 8;
      const uint32_t scale = s < 4 ? head[1] >> at & 63u
                                   : (head[3] >> at & 15u) | (head[1] >> (at + 2) & 48u);
      const uint32_t offset = s < 4 ? head[2] >> at & 63u
                                    : (head[3] >> (at + 4) & 15u) | (head[2] >> (at + 2) & 48u);
      w[s] = d * static_cast<float>(scale) * q - dm * static_cast<float>(offset);
    }
  }
}

// The same for one column of a tile, in which 16 Q6_K rows lie interleaved: their scales, 16 rows of 16 signed factors, and
// then the codes. Those are 8 bytes of low nibbles for each position and 4 of high bits for each after them, or,
// "planar", records of 12 bytes for four positions of four rows.
constexpr int kTile = 16;

template <bool Planar>
__device__ __forceinline__ int TileCode(const uint8_t* tile, int k, int row) {
  const uint8_t* codes = tile + 32 + 256;
  unsigned low, high;
  if constexpr (Planar) {
    const uint8_t* record = codes + ((k / 32 * 4 + row / 4) * 8 + k % 32 / 4) * 12 + k % 4;
    low = record[(row & 2) * 2];
    high = record[8];
  } else {
    low = codes[k * 8 + row / 2];
    high = codes[256 * 8 + k * 4 + row / 4];
  }
  return static_cast<int>((low >> ((row & 1) * 4) & 15u) | (high >> ((row & 3) * 2) & 3u) << 4) - 32;
}

template <bool Planar>
__device__ __forceinline__ void DecodeTileRow(const uint8_t* tile, int row, int lane, float (&w)[8]) {
  uint16_t bits;
  __builtin_memcpy(&bits, tile + row * 2, 2);
  const float d = FromF16(bits);
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int k = s * 32 + lane;
    const int scale = static_cast<int8_t>(tile[32 + k / 16 * 16 + row]);
    w[s] = d * static_cast<float>(scale * TileCode<Planar>(tile, k, row));
  }
}

template <unsigned Dpp>
__device__ __forceinline__ float Moved(float value) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, value), Dpp, 0xF, 0xF, true));
}

// Sums over the wave, then over the four partial sums, for lane zero.
template <int N>
__device__ __forceinline__ void Reduce(float (&acc)[N][4], float (&total)[N]) {
#pragma unroll
  for (int i = 0; i < N * 4; ++i) {
    float& a = acc[i / 4][i % 4];
    const uint32_t bits = __builtin_bit_cast(uint32_t, a);
    a += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210u, 0xFEDCBA98u, false, false));
  }
#pragma unroll
  for (int i = 0; i < N * 4; ++i) acc[i / 4][i % 4] += Moved<0x108>(acc[i / 4][i % 4]);
#pragma unroll
  for (int i = 0; i < N * 4; ++i) acc[i / 4][i % 4] += Moved<0x104>(acc[i / 4][i % 4]);
#pragma unroll
  for (int i = 0; i < N * 4; ++i) acc[i / 4][i % 4] += Moved<0x102>(acc[i / 4][i % 4]);
#pragma unroll
  for (int i = 0; i < N * 4; ++i) {
    float result;
    asm volatile("v_add_f32_dpp %0, %1, %1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                 : "=v"(result) : "v"(acc[i / 4][i % 4]));
    acc[i / 4][i % 4] = result;
  }
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) sum += acc[n][p];
    total[n] = sum;
  }
}

}  // namespace gguf_wave
