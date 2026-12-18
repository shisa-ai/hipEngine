#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

// One record per 32 source features, before routing duplicates the row.
struct alignas(16) KTokenActivation {
  int8_t q[3][32];
  float scale[3];
  int sum[3];
  int at_risk;
};
static_assert(sizeof(KTokenActivation) == 128);

#ifndef GGUF_K_PACK_BOUNDS
#define GGUF_K_PACK_BOUNDS
#endif
__global__ GGUF_K_PACK_BOUNDS void gguf_k_pack_token_iu8(
    const uint16_t* __restrict__ x, KTokenActivation* __restrict__ packed, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint16_t* row = x + i * 32;
  KTokenActivation record{};
  float work[32];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = __uint_as_float(static_cast<uint32_t>(row[j]) << 16);
    work[j] = v;
    amax = fmaxf(amax, fabsf(v));
    if (!isfinite(v)) record.at_risk = 1;
  }
  if (amax > 0.0f && amax < 0x1p-80f) record.at_risk = 1;
#pragma unroll
  for (int plane = 0; plane < 3; ++plane) {
    float plane_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) plane_max = fmaxf(plane_max, fabsf(work[j]));
    const float da = plane_max > 0.0f ? plane_max / 127.0f : 0.0f;
    record.scale[plane] = da;
    int qsum = 0;
    if (da > 0.0f) {
      const float inv = 1.0f / da;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int q = max(-127, min(127, __float2int_rn(work[j] * inv)));
        record.q[plane][j] = static_cast<int8_t>(q);
        qsum += q;
        work[j] = fmaf(-static_cast<float>(q), da, work[j]);
      }
    }
    record.sum[plane] = qsum;
  }
  packed[i] = record;
}

template <int TileRows, int RowStride>
__device__ __forceinline__ void stage_k_token_activation(
    const KTokenActivation* packed, const int64_t* sorted_lanes, bool row_valid,
    int64_t compact_row, int64_t in_features, int64_t blk, int sub, int actrow,
    int* at_risk, int8_t* q, float* scale, int* sum) {
  // Top-8 routing stores token * 8 + expert slot in the sorted lane map.
  const auto* record = row_valid
      ? packed + (sorted_lanes[compact_row] >> 3) * (in_features / 32) + blk * 8 + sub
      : nullptr;
  if (record && record->at_risk) atomicOr(at_risk + actrow, 1);
#pragma unroll
  for (int plane = 0; plane < 3; ++plane) {
    const int scale_index = (plane * TileRows + actrow) * 8 + sub;
    scale[scale_index] = record ? record->scale[plane] : 0.0f;
    sum[scale_index] = record ? record->sum[plane] : 0;
    int8_t* dst = q + (plane * TileRows + actrow) * RowStride + sub * 32;
    if (record) __builtin_memcpy(dst, record->q[plane], 32);
    else __builtin_memset(dst, 0, 32);
  }
}

}  // namespace
