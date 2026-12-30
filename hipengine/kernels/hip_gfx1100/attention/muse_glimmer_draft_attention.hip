// Muse Glimmer DFlash draft window attention: non-causal WMMA block-flash.
//
// The drafter attends its block rows (anchor + masks) over a sliding window of
// the injected context PLUS the whole block bidirectionally (DFlash non-causal
// token mode). The mask is `key > position - window` with NO causal upper bound
// (block rows see later block rows). At 4:1 GQA, a wave shares one KV tile
// across four tokens × four heads. Independent waves walk disjoint key tiles
// and a second kernel merges their online softmax states. Other geometries
// and calls without scratch use a wave per token and KV head. The draft only
// proposes, so this is a production flash route (online softmax reassociation),
// not bit-exact to the scalar Gemma4 block kernel; the exact target verify keeps
// DFlash IDs == true AR.
//
// KV layout: [max_ctx, n_kv_heads, 128] bf16 contiguous; the caller offsets the
// K/V pointers to the window start and passes keys=span, so key index 0 is the
// first kept key. position = key_end - tokens + token reproduces the caller's
// row_offset + token frame.

#include <algorithm>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int K_TILE = 16;
constexpr int MT_THREADS = 32;
constexpr int KV_STRIDE = HEAD_DIM + 2;
// One wave stores 16 heads' max, sum and unnormalized output, in WMMA
// register order. Each plane is contiguous across all 32 lanes.
constexpr int PARTIAL_FLOATS = 16 * (HEAD_DIM + 2);

typedef _Float16 half_t;
typedef half_t __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

__device__ inline float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}
__device__ inline uint16_t f32_to_bf16(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>(u >> 16);
}
__device__ inline float8_t zero8() {
  return float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}
__device__ inline float lane_xor16(float v) { return __shfl_xor(v, 16); }

template<bool Packed>
__global__ __launch_bounds__(MT_THREADS)
void muse_glimmer_draft_flash_wmma_kernel(
    const uint16_t* __restrict__ q,        // [tokens, n_q_heads, 128] bf16
    const uint16_t* __restrict__ k_cache,  // [span, n_kv_heads, 128] bf16
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ out,            // [tokens, n_q_heads, 128] bf16
    int64_t n_q_heads, int64_t n_kv_heads, int64_t key_end,
    int64_t tokens, int64_t window, int64_t gqa, float scale,
    float* __restrict__ partials) {
  const int kv_head = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half_id = lane >> 4;
  const int64_t first_token = static_cast<int64_t>(blockIdx.x) * (Packed ? 4 : 1);
  const int64_t token = first_token + (Packed ? lane16 / 4 : 0);
  const bool active = token < tokens && (Packed || lane16 < gqa);
  const int64_t position = key_end - tokens + token;
  const int64_t qh = kv_head * gqa + (Packed ? lane16 % 4 : lane16);

  // Non-causal union range: every row walks up to key_end (the whole block is
  // visible to every row); the window only trims the leading context keys.
  const int64_t first_pos = key_end - tokens + first_token;
  int64_t union_begin = 0;
  if (window > 0) union_begin = max<int64_t>(0, first_pos - window + 1);
  union_begin = (union_begin / K_TILE) * K_TILE;
  const int64_t union_end = key_end;

  half16_t q_frag[HEAD_DIM / 16];
#pragma unroll
  for (int dt = 0; dt < HEAD_DIM / 16; ++dt) {
    uint16_t raw[16] = {};
    if (active) {
      const uint16_t* qrow = q + (token * n_q_heads + qh) * HEAD_DIM + dt * 16;
      __builtin_memcpy(raw, qrow, sizeof(raw));
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) q_frag[dt][k] = static_cast<half_t>(bf16_to_f32(raw[k]));
  }

  float running_max = -INFINITY;
  float running_sum = 0.f;
  float8_t out_acc[HEAD_DIM / 16];
#pragma unroll
  for (int dt = 0; dt < HEAD_DIM / 16; ++dt) out_acc[dt] = zero8();

  __shared__ __align__(1024) half_t k_tile[K_TILE * KV_STRIDE];
  __shared__ __align__(1024) half_t v_tile[K_TILE * KV_STRIDE];

  const int64_t kv_stride = n_kv_heads * HEAD_DIM;
  for (int64_t k_base = union_begin + blockIdx.z * K_TILE; k_base < union_end;
       k_base += gridDim.z * K_TILE) {
    const int keys_this = static_cast<int>(min<int64_t>(K_TILE, union_end - k_base));
    for (int slot = threadIdx.x; slot < K_TILE * HEAD_DIM / 8; slot += MT_THREADS) {
      const int key_local = slot / (HEAD_DIM / 8);
      const int dim = (slot % (HEAD_DIM / 8)) * 8;
      uint4 kraw = make_uint4(0, 0, 0, 0);
      uint4 vraw = make_uint4(0, 0, 0, 0);
      if (key_local < keys_this) {
        const int64_t off = (k_base + key_local) * kv_stride + kv_head * HEAD_DIM + dim;
        kraw = *reinterpret_cast<const uint4*>(k_cache + off);
        vraw = *reinterpret_cast<const uint4*>(v_cache + off);
      }
      const uint16_t* kb = reinterpret_cast<const uint16_t*>(&kraw);
      const uint16_t* vb = reinterpret_cast<const uint16_t*>(&vraw);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        k_tile[key_local * KV_STRIDE + dim + e] = static_cast<half_t>(bf16_to_f32(kb[e]));
        v_tile[key_local * KV_STRIDE + dim + e] = static_cast<half_t>(bf16_to_f32(vb[e]));
      }
    }
    __syncthreads();

    float8_t scores = zero8();
#pragma unroll
    for (int dt = 0; dt < HEAD_DIM / 16; ++dt) {
      half16_t k_frag;
#pragma unroll
      for (int k = 0; k < 16; ++k) k_frag[k] = k_tile[lane16 * KV_STRIDE + dt * 16 + k];
      scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k_frag, q_frag[dt], scores);
    }

    // Non-causal window mask: no `key <= position` upper bound (block rows see
    // later block rows); only the sliding-window lower bound trims keys.
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int key_local = 2 * j + half_id;
      const int64_t key = k_base + key_local;
      bool visible = active && key_local < keys_this;
      if (window > 0) visible = visible && (key > position - window);
      const float sc = visible ? scores[j] * scale : -INFINITY;
      scores[j] = sc;
      local_max = fmaxf(local_max, sc);
    }
    const float batch_max = fmaxf(local_max, lane_xor16(local_max));
    const bool has_data = isfinite(batch_max);
    const float next_max = has_data ? fmaxf(running_max, batch_max) : running_max;
    const float prev_scale =
        !has_data ? 1.f : (isfinite(running_max) ? expf(running_max - next_max) : 0.f);
#pragma unroll
    for (int dt = 0; dt < HEAD_DIM / 16; ++dt) {
#pragma unroll
      for (int j = 0; j < 8; ++j) out_acc[dt][j] *= prev_scale;
    }
    float local_sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float pr = (has_data && isfinite(scores[j])) ? expf(scores[j] - next_max) : 0.f;
      scores[j] = pr;
      local_sum += pr;
    }
    const float batch_sum = local_sum + lane_xor16(local_sum);
    running_sum = prev_scale * running_sum + batch_sum;
    running_max = has_data ? next_max : running_max;

    half16_t p_frag;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float own = scores[j];
      const float partner = lane_xor16(own);
      p_frag[2 * j] = static_cast<half_t>(half_id ? partner : own);
      p_frag[2 * j + 1] = static_cast<half_t>(half_id ? own : partner);
    }
#pragma unroll
    for (int dt = 0; dt < HEAD_DIM / 16; ++dt) {
      half16_t v_frag;
#pragma unroll
      for (int k = 0; k < 16; ++k) v_frag[k] = v_tile[k * KV_STRIDE + dt * 16 + lane16];
      out_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v_frag, p_frag, out_acc[dt]);
    }
    __syncthreads();
  }

  if (Packed && gridDim.z > 1) {
    const int64_t tile = blockIdx.x * n_kv_heads + kv_head;
    float* dst = partials + (tile * gridDim.z + blockIdx.z) * PARTIAL_FLOATS + lane;
    // Even an entirely masked split must overwrite the previous layer's state.
    dst[0] = half_id ? running_sum : running_max;
#pragma unroll
    for (int dt = 0; dt < HEAD_DIM / 16; ++dt) {
#pragma unroll
      for (int j = 0; j < 8; ++j) dst[(1 + dt * 8 + j) * 32] = out_acc[dt][j];
    }
    return;
  }
  if (!active) return;
  const float inv_l = running_sum > 0.f ? 1.f / running_sum : 0.f;
#pragma unroll
  for (int dt = 0; dt < HEAD_DIM / 16; ++dt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int dim = dt * 16 + 2 * j + half_id;
      out[(token * n_q_heads + qh) * HEAD_DIM + dim] =
          f32_to_bf16(out_acc[dt][j] * inv_l);
    }
  }
}

// One wave combines 16 dimensions of each of the same 16 query heads.
__global__ void muse_glimmer_draft_flash_merge_kernel(
    const float* __restrict__ partials, uint16_t* __restrict__ out,
    int64_t tokens, int64_t n_kv_heads, int splits) {
  const int lane = threadIdx.x, col = lane % 16;
  const int64_t token = int64_t(blockIdx.x) * 4 + col / 4;
  if (token >= tokens) return;
  const int64_t tile = blockIdx.x * n_kv_heads + blockIdx.y;
  const float* base = partials + tile * splits * PARTIAL_FLOATS;
  float peak = -INFINITY;
  for (int s = 0; s < splits; ++s) peak = fmaxf(peak, base[s * PARTIAL_FLOATS + col]);
  float8_t acc = zero8();
  float sum = 0.f;
  for (int s = 0; s < splits; ++s) {
    const float* p = base + s * PARTIAL_FLOATS;
    const float weight = expf(p[col] - peak);  // -inf for empty split, zero weight
    sum += p[col + 16] * weight;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] += p[(1 + blockIdx.z * 8 + j) * 32 + lane] * weight;
  }
  const int64_t row = (token * n_kv_heads + blockIdx.y) * 4 + col % 4;
  const float inv = 1.f / sum;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    out[row * HEAD_DIM + blockIdx.z * 16 + 2 * j + lane / 16] = f32_to_bf16(acc[j] * inv);
}

}  // namespace

extern "C" int hipengine_muse_glimmer_draft_flash_wmma(
    const void* q, const void* k, const void* v, void* out,
    int64_t n_q_heads, int64_t n_kv_heads, int64_t key_end,
    int64_t tokens, int64_t window, float scale, float* partials, int64_t partial_bytes,
    hipStream_t stream) {
  if (!q || !k || !v || !out || n_q_heads <= 0 || n_kv_heads <= 0 ||
      n_q_heads % n_kv_heads != 0 || key_end < tokens || tokens <= 0 || partial_bytes < 0) {
    return hipErrorInvalidValue;
  }
  const int64_t gqa = n_q_heads / n_kv_heads;
  if (gqa > 16) return hipErrorInvalidValue;
  const bool packed = gqa == 4 && partials;
  const int64_t tiles = packed ? (tokens + 3) / 4 : tokens;
  const int64_t capacity = partial_bytes / sizeof(float) / PARTIAL_FLOATS / tiles / n_kv_heads;
  const int64_t live = window > 0 ? std::min(key_end, window + tokens - 1) : key_end;
  const int splits = packed ? std::min<int64_t>({32, std::max<int64_t>(1, capacity), (live + 15) / 16}) : 1;
  const dim3 grid(tiles, n_kv_heads, splits);
  const auto kernel = packed ? muse_glimmer_draft_flash_wmma_kernel<true>
                             : muse_glimmer_draft_flash_wmma_kernel<false>;
  hipLaunchKernelGGL(kernel, grid, dim3(MT_THREADS), 0, stream,
                     static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(k),
                     static_cast<const uint16_t*>(v), static_cast<uint16_t*>(out),
                     n_q_heads, n_kv_heads, key_end, tokens, window, gqa, scale, partials);
  if (splits > 1) {
    const auto error = hipGetLastError();
    if (error != hipSuccess) return error;
    hipLaunchKernelGGL(muse_glimmer_draft_flash_merge_kernel, dim3(tiles, n_kv_heads, HEAD_DIM / 16),
                       dim3(32), 0, stream, partials, static_cast<uint16_t*>(out), tokens, n_kv_heads, splits);
  }
  return hipGetLastError();
}