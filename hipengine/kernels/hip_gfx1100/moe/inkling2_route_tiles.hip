// Device builder for Inkling 2 expert-route tiles.
//
// Reproduces, on the GPU, exactly what
// hipengine.loading.inkling2_device_experts.build_expert_route_tiles does on
// the host: group route indices by expert (stable within expert), walk
// experts in ascending order, emit fixed-width tiles of route indices padded
// with -1. Each record is
//   [expert, route_0, ..., route_{width-1}]   (width + 1 int32 values)
// so a record's route entries are indices into the flattened ids array.
//
// Single-block kernel; O(routes^2) in the worst case for rank computation,
// which is fine for the decode case (routes <= 32) and acceptable for the
// prefill tails this exists for (a few thousand routes). It also gathers an
// optional per-expert scale table into per-route scales while the ids are hot.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <float.h>

// Stable rank: one lane per expert, lower index wins equal corrected scores.
__global__ void inkling2_decode_routes(const float* logits, const float* bias, float* probs, float* scores,
    int64_t* selected, float* norm, float* mix, int* ids, const float* gt, float* gs,
    const float* dt, float* ds, float scale) {
  __shared__ float values[128], chosen[8];
  const int i = threadIdx.x;
  const float x = logits[i];
  const float z = expf(x >= 0 ? -x : x);
  const float p = (x >= 0 ? 1.0f : z) / (1.0f + z);
  const float score = p + bias[i];
  probs[i] = p;
  scores[i] = values[i] = score;
  __syncthreads();
  int rank = 0;
  #pragma unroll 4
  for (int j = 0; j < 128; ++j)
    rank += values[j] > score || (values[j] == score && j < i);
  if (rank < 8) {
    selected[rank] = ids[rank] = i;
    chosen[rank] = p;
    if (gt) gs[rank] = gt[i];
    if (dt) ds[rank] = dt[i];
  }
  __syncthreads();
  if (i < 8) {
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum += chosen[j];
    const float a = chosen[i] / fmaxf(sum, FLT_MIN);
    norm[i] = a;
    mix[i] = a * scale;
  }
}

extern "C" int hipengine_inkling2_decode_routes(const float* logits, const float* bias, float* probs,
    float* scores, int64_t* selected, float* norm, float* mix, int* ids, const float* gt, float* gs,
    const float* dt, float* ds, float scale, hipStream_t stream) {
  inkling2_decode_routes<<<1, 128, 0, stream>>>(logits, bias, probs, scores, selected, norm, mix, ids,
                                              gt, gs, dt, ds, scale);
  return hipGetLastError();
}

namespace {

constexpr int kMaxExperts = 1024;

__global__ void inkling2_route_tiles_kernel(
    const long long* __restrict__ ids,
    int routes,
    int num_experts,
    int width,
    const float* __restrict__ scale_table,
    float* __restrict__ gathered_scales,
    int* __restrict__ records,
    int* __restrict__ tile_count,
    int record_capacity) {
  __shared__ int counts[kMaxExperts];
  __shared__ int offsets[kMaxExperts];
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
    counts[e] = 0;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < routes; i += blockDim.x) {
    const long long e = ids[i];
    if (e >= 0 && e < num_experts) {
      atomicAdd(&counts[static_cast<int>(e)], 1);
    }
  }
  __syncthreads();
  // Exclusive scan of per-expert tile counts. Single pass over experts;
  // every thread recomputes it so no global round-trip is needed.
  int total_tiles = 0;
  if (threadIdx.x == 0) {
    int acc = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int tiles = (counts[e] + width - 1) / width;
      offsets[e] = acc;
      acc += tiles;
    }
    tile_count[0] = acc;
  }
  __syncthreads();
  for (int e = 0; e < num_experts; ++e) {
    total_tiles += (counts[e] + width - 1) / width;
  }
  const int stride = width + 1;
  // Zero-fill the whole caller-provided capacity so tiles past the real tile
  // count read as -1 (skipped by the grouped projection kernels) and the
  // caller never needs the tile count on the host.
  for (int i = threadIdx.x; i < record_capacity * stride; i += blockDim.x) {
    records[i] = -1;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < routes; i += blockDim.x) {
    const long long e64 = ids[i];
    const int e = static_cast<int>(e64);
    if (e64 < 0 || e64 >= num_experts) {
      continue;
    }
    int rank = 0;
    for (int j = 0; j < i; ++j) {
      rank += (ids[j] == e64) ? 1 : 0;
    }
    const int tile = offsets[e] + rank / width;
    const int slot = rank - (rank / width) * width;
    records[tile * stride + 1 + slot] = i;
    if (slot == 0) {
      records[tile * stride] = e;
    }
    if (gathered_scales != nullptr) {
      gathered_scales[i] = scale_table[e];
    }
  }
}

}  // namespace

extern "C" int hipengine_inkling2_route_tiles_from_ids(
    const void* ids,
    int routes,
    int num_experts,
    int width,
    const void* scale_table,
    void* gathered_scales,
    void* records,
    void* tile_count,
    int record_capacity,
    hipStream_t stream) {
  if (routes < 0 || num_experts <= 0 || num_experts > kMaxExperts ||
      (width != 2 && width != 4) || ids == nullptr || records == nullptr ||
      tile_count == nullptr || (scale_table == nullptr) != (gathered_scales == nullptr)) {
    return 1;
  }
  if (record_capacity < routes) {
    return 3;
  }
  if (routes > 0) {
    inkling2_route_tiles_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const long long*>(ids), routes, num_experts, width,
        reinterpret_cast<const float*>(scale_table),
        reinterpret_cast<float*>(gathered_scales),
        reinterpret_cast<int*>(records),
        reinterpret_cast<int*>(tile_count),
        record_capacity);
  } else {
    hipMemsetAsync(tile_count, 0, sizeof(int), stream);
  }
  return hipGetLastError() == hipSuccess ? 0 : 2;
}

__global__ void inkling2_route_ids_i32_kernel(
    const long long* __restrict__ ids,
    int routes,
    const float* __restrict__ scale_table,  // nullable
    float* __restrict__ gathered,            // nullable
    int* __restrict__ ids_out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes) {
    return;
  }
  const long long e = ids[i];
  ids_out[i] = static_cast<int>(e);
  if (gathered != nullptr) {
    gathered[i] = scale_table[e];
  }
}

extern "C" int hipengine_inkling2_route_ids_i32(
    const void* ids,
    int routes,
    const void* scale_table,
    void* gathered,
    void* ids_out,
    hipStream_t stream) {
  if (routes < 0 || ids == nullptr || ids_out == nullptr ||
      (scale_table == nullptr) != (gathered == nullptr)) {
    return 1;
  }
  if (routes > 0) {
    int threads = 64;
    int blocks = (routes + threads - 1) / threads;
    inkling2_route_ids_i32_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const long long*>(ids), routes,
        reinterpret_cast<const float*>(scale_table),
        reinterpret_cast<float*>(gathered),
        reinterpret_cast<int*>(ids_out));
  }
  return hipGetLastError() == hipSuccess ? 0 : 2;
}
