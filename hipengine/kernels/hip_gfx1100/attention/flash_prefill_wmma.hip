// WMMA causal flash prefill attention for Qwen3.5 MoE (16 Q / 2 KV heads, D256).
//
// Structure follows the Muse Glimmer GQA-packed WMMA flash prefill kernel and
// the Loom RDNA4 flash2 two-wave head-dim split: each workgroup owns 8 query
// tokens and one KV head. Four wave pairs cover the 8 Q heads in the GQA
// group, two query tokens packed into the 16 WMMA rows; the two waves of each
// pair split the 256 head dims into 128-dim halves, exchange QK partial scores
// through LDS, and each accumulates and writes its own output half.
//
// QK^T and PV use 16x16x16 F16 WMMA with FP32 accumulators. Q/K/V are BF16
// converted exactly to F16 for the operands, as in the other gfx11 WMMA
// attention owners; scores, online-softmax state and output accumulators stay
// FP32, and only probabilities and the final output round to F16/BF16.
// K/V are read from the contiguous head-major [kv_head, capacity, 256] BF16
// scratch the AOTriton route already builds, so no paged-table reads sit in
// the inner loop. Causal frame: query row i sits at position start + i and
// attends keys <= its position.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int HEAD_DIM = 256;
constexpr int Q_HEADS = 16;
constexpr int KV_HEADS = 2;
constexpr int GQA = 8;            // Q heads per KV head
constexpr int K_TILE = 16;        // keys per WMMA tile
constexpr int TOKEN_BLOCK = 8;    // query tokens per workgroup (4 pairs)
constexpr int WAVES = 8;          // 4 token pairs x 2 dim halves
constexpr int THREADS = WAVES * 32;
constexpr int HALF_DIM = HEAD_DIM / 2;  // 128
constexpr int K_STRIDE = HEAD_DIM + 8;  // 264 halves: 16-byte aligned rows
constexpr int V_STRIDE = K_STRIDE;

typedef _Float16 half_t;
typedef half_t __attribute__((ext_vector_type(8))) half8_t;
typedef half_t __attribute__((ext_vector_type(16))) half16_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

__device__ inline half16_t load_half16(const half_t* ptr) {
  union {
    uint4 u[2];
    half16_t h;
  } out;
  out.u[0] = *reinterpret_cast<const uint4*>(ptr);
  out.u[1] = *reinterpret_cast<const uint4*>(ptr + 8);
  return out.h;
}

__device__ inline float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ inline half_t bf16_to_half(uint16_t v) {
  return static_cast<half_t>(bf16_to_f32(v));
}

__device__ inline uint16_t f32_to_bf16(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>(u >> 16);
}

__device__ inline float8_t zero8() {
  return float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

__device__ inline float lane_xor16(float v) {
  return __shfl_xor(v, 16);
}

template <bool TokenMajor>
__global__ __launch_bounds__(THREADS, 1)
void flash_wmma_kernel(
    const uint16_t* __restrict__ q,       // [rows, 16, 256] bf16
    const uint16_t* __restrict__ k_cache, // [2, capacity, 256] bf16 head-major
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ out,           // [rows, 16, 256] bf16
    int rows,
    int start,
    int capacity,
    float scale) {
  // Longest causal prefixes first: map the highest query block onto
  // blockIdx.x=0 so short early blocks backfill the tail wave. Per-block
  // work is unchanged.
  const int kv_head = blockIdx.y;
  const int token_block =
      (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * TOKEN_BLOCK;
  if (token_block >= rows) return;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int half_id = lane >> 4;
  const int pair = wave >> 1;
  const int dim_half = wave & 1;
  const int dim_base = dim_half * HALF_DIM;

  const int token_sub = lane16 >> 3;          // 0 or 1 within the pair
  const int head_local = lane16 & 7;          // 0..7 within kv group
  const int q_head = kv_head * GQA + head_local;
  const int token_local = token_block + pair * 2 + token_sub;
  const bool token_valid = token_local < rows;
  const int query_position = start + token_local;

  // Q fragments: this wave owns 128 dims for its row = (token_sub, head).
  half16_t q_frag[HALF_DIM / 16];
#pragma unroll
  for (int dt = 0; dt < HALF_DIM / 16; ++dt) {
    const int dim0 = dim_base + dt * 16;
    if (token_valid) {
      const uint16_t* qrow =
          q + (static_cast<int64_t>(token_local) * Q_HEADS + q_head) * HEAD_DIM + dim0;
#pragma unroll
      for (int k = 0; k < 16; ++k) q_frag[dt][k] = bf16_to_half(qrow[k]);
    } else {
#pragma unroll
      for (int k = 0; k < 16; ++k) q_frag[dt][k] = static_cast<half_t>(0.f);
    }
  }

  __shared__ __align__(1024) half_t k_tile[K_TILE * K_STRIDE];
  __shared__ __align__(1024) half_t v_tile[K_TILE * V_STRIDE];
  // Partial score exchange: [pair][dim_half][row=lane16][key_col]
  __shared__ float s_exchange[4][2][16 * 16];

  float running_max = -INFINITY;
  float running_sum = 0.f;
  float8_t out_acc[HALF_DIM / 16];
#pragma unroll
  for (int dt = 0; dt < HALF_DIM / 16; ++dt) out_acc[dt] = zero8();

  const int block_tokens = min(TOKEN_BLOCK, rows - token_block);
  const int key_limit = min(start + rows, start + token_block + block_tokens);
  const int64_t kv_head_base = static_cast<int64_t>(kv_head) * capacity;

  for (int k_base = 0; k_base < key_limit; k_base += K_TILE) {
    const int keys_this = min(K_TILE, key_limit - k_base);
    // Stage K and V cooperatively (8 bf16 per load).
    for (int idx = threadIdx.x; idx < K_TILE * (HEAD_DIM / 8); idx += THREADS) {
      const int key_local = idx / (HEAD_DIM / 8);
      const int dim = (idx - key_local * (HEAD_DIM / 8)) * 8;
      uint4 kraw = make_uint4(0, 0, 0, 0);
      uint4 vraw = make_uint4(0, 0, 0, 0);
      if (key_local < keys_this) {
        const int64_t token = k_base + key_local;
        const int64_t row = TokenMajor ? token * KV_HEADS + kv_head : kv_head_base + token;
        const int64_t off = row * HEAD_DIM + dim;
        kraw = *reinterpret_cast<const uint4*>(k_cache + off);
        vraw = *reinterpret_cast<const uint4*>(v_cache + off);
      }
      const uint16_t* kb = reinterpret_cast<const uint16_t*>(&kraw);
      const uint16_t* vb = reinterpret_cast<const uint16_t*>(&vraw);
      half8_t kh;
      half8_t vh;
      half_t* kdst = k_tile + key_local * K_STRIDE + dim;
      half_t* vdst = v_tile + key_local * V_STRIDE + dim;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        kh[e] = bf16_to_half(kb[e]);
        vh[e] = bf16_to_half(vb[e]);
      }
      *reinterpret_cast<half8_t*>(kdst) = kh;
      *reinterpret_cast<half8_t*>(vdst) = vh;
    }
    __syncthreads();

    // QK^T partial: C[row=lane16, key=2j+half_id]
    float8_t scores = zero8();
#pragma unroll
    for (int dt = 0; dt < HALF_DIM / 16; ++dt) {
      const half_t* krow = k_tile + lane16 * K_STRIDE + dim_base + dt * 16;
      const half16_t k_frag = load_half16(krow);
      scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          k_frag, q_frag[dt], scores);
    }
    // Publish this dim half's partials.
    float* exchange_own = s_exchange[pair][dim_half];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      exchange_own[lane16 * 16 + 2 * j + half_id] = scores[j];
    }
    __syncthreads();

    // Sum with partner dim-half partials.
    const float* exchange_other = s_exchange[pair][dim_half ^ 1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      scores[j] += exchange_other[lane16 * 16 + 2 * j + half_id];
    }

    // Mask + scale + online softmax.
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int key_local = 2 * j + half_id;
      const int key = k_base + key_local;
      const bool visible = token_valid && key_local < keys_this && key <= query_position;
      const float s = visible ? scores[j] * scale : -INFINITY;
      scores[j] = s;
      local_max = fmaxf(local_max, s);
    }
    const float batch_max = fmaxf(local_max, lane_xor16(local_max));
    const bool has_data = isfinite(batch_max);
    const float next_max = has_data ? fmaxf(running_max, batch_max) : running_max;
    const float prev_scale =
        !has_data ? 1.f : (isfinite(running_max) ? expf(running_max - next_max) : 0.f);
#pragma unroll
    for (int dt = 0; dt < HALF_DIM / 16; ++dt) {
#pragma unroll
      for (int j = 0; j < 8; ++j) out_acc[dt][j] *= prev_scale;
    }
    float local_sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = (has_data && isfinite(scores[j])) ? expf(scores[j] - next_max) : 0.f;
      scores[j] = p;
      local_sum += p;
    }
    const float batch_sum = local_sum + lane_xor16(local_sum);
    running_sum = prev_scale * running_sum + batch_sum;
    running_max = has_data ? next_max : running_max;

    half16_t p_frag;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float own = scores[j];
      const float partner = lane_xor16(own);
      const half_t own_h = static_cast<half_t>(own);
      const half_t partner_h = static_cast<half_t>(partner);
      p_frag[2 * j] = half_id ? partner_h : own_h;
      p_frag[2 * j + 1] = half_id ? own_h : partner_h;
    }

    // PV over this wave's 128 output dims.
#pragma unroll
    for (int dt = 0; dt < HALF_DIM / 16; ++dt) {
      half16_t v_frag;
      const int dim = dim_base + dt * 16 + lane16;
#pragma unroll
      for (int k = 0; k < 16; ++k) v_frag[k] = v_tile[k * V_STRIDE + dim];
      out_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          v_frag, p_frag, out_acc[dt]);
    }
    __syncthreads();
  }

  if (token_valid) {
    const float inv_l = running_sum > 0.f ? 1.f / running_sum : 0.f;
    uint16_t* out_row =
        out + (static_cast<int64_t>(token_local) * Q_HEADS + q_head) * HEAD_DIM + dim_base;
#pragma unroll
    for (int dt = 0; dt < HALF_DIM / 16; ++dt) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int dim = dt * 16 + 2 * j + half_id;
        out_row[dim] = f32_to_bf16(out_acc[dt][j] * inv_l);
      }
    }
  }
}

}  // namespace

template <bool TokenMajor>
static int launch_flash(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    void* out,
    int rows,
    int start,
    int capacity,
    float scale,
    void* stream) {
  if (!q || !k_cache || !v_cache || !out || rows <= 0 || start < 0 ||
      capacity < start + rows) {
    return hipErrorInvalidValue;
  }
  const dim3 grid((rows + TOKEN_BLOCK - 1) / TOKEN_BLOCK, KV_HEADS, 1);
  hipLaunchKernelGGL(
      (flash_wmma_kernel<TokenMajor>),
      grid,
      dim3(THREADS, 1, 1),
      0,
      reinterpret_cast<hipStream_t>(stream),
      reinterpret_cast<const uint16_t*>(q),
      reinterpret_cast<const uint16_t*>(k_cache),
      reinterpret_cast<const uint16_t*>(v_cache),
      reinterpret_cast<uint16_t*>(out),
      rows,
      start,
      capacity,
      scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_flash_prefill_wmma_bf16_head_major(
    const void* q, const void* k, const void* v, void* out, int rows,
    int start, int capacity, float scale, void* stream) {
  return launch_flash<false>(q, k, v, out, rows, start, capacity, scale, stream);
}

extern "C" int hipengine_flash_prefill_wmma_bf16_token_major(
    const void* q, const void* k, const void* v, void* out, int rows,
    int start, int capacity, float scale, void* stream) {
  return launch_flash<true>(q, k, v, out, rows, start, capacity, scale, stream);
}
