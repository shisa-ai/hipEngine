// Hy4 device-resident glue for gfx1151.
//
// FP32 elementwise and reduction ops that keep activations on the device
// between projections. Where the NumPy reference order is visible it is
// reproduced: norm divisors stay divisions, products round before they are
// summed (the build passes -ffp-contract=off), and the per-stream sums run in
// stream order. Block reductions necessarily reorder FP32 sums.
#include <hip/hip_runtime.h>
#include <climits>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define HY4_WAVE 32
#define HY4_BLOCK 256
#define HY4_MIX_MAX_STREAMS 8
#define HY4_ROUTER_MAX_EXPERTS 1024
#define HY4_GATE_BLOCK 1024
#define HY4_GATE_MAX_PER_THREAD 8
#define HY4_ROWS_MAX 32
#define HY4_GEMV_TILE 256
#define HY4_ATTN_BLOCK 256
#define HY4_ATTN_MAX_SEQ 2048
#define HY4_ATTN_MAX_RANK 512

namespace {

__inline__ __device__ float warp_sum(float value) {
  for (int offset = HY4_WAVE / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, offset);
  }
  return value;
}

// Sum across the block. `partial` holds blockDim.x / HY4_WAVE floats and is
// reused between reductions; `result` must be distinct for back-to-back
// reductions so a slow reader never races the next writer.
__inline__ __device__ float block_sum(float value, float* partial, float* result) {
  const int lane = threadIdx.x & (HY4_WAVE - 1);
  const int warps = blockDim.x >> 5;
  value = warp_sum(value);
  if (lane == 0) partial[threadIdx.x >> 5] = value;
  __syncthreads();
  if (threadIdx.x < HY4_WAVE) {
    value = (threadIdx.x < warps) ? partial[threadIdx.x] : 0.f;
    value = warp_sum(value);
    if (threadIdx.x == 0) *result = value;
  }
  __syncthreads();
  return *result;
}

__inline__ __device__ float hy4_sigmoid(float x) {
  const float z = expf(-fabsf(x));
  return x >= 0.f ? 1.f / (1.f + z) : z / (1.f + z);
}

// Monotone unsigned order for finite FP32 values.
__inline__ __device__ unsigned int ordered(float value) {
  const unsigned int bits = __float_as_uint(value);
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

__inline__ __device__ unsigned long long warp_max(unsigned long long value) {
  for (int offset = HY4_WAVE / 2; offset > 0; offset >>= 1) {
    const unsigned long long other = __shfl_xor_sync(0xffffffffffffffffULL, value, offset);
    value = other > value ? other : value;
  }
  return value;
}

__inline__ __device__ float block_max(float value, float* partial, float* result) {
  const int lane = threadIdx.x & (HY4_WAVE - 1);
  const int warps = blockDim.x >> 5;
  for (int offset = HY4_WAVE / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffffffffffULL, value, offset);
    value = fmaxf(value, other);
  }
  if (lane == 0) partial[threadIdx.x >> 5] = value;
  __syncthreads();
  if (threadIdx.x < HY4_WAVE) {
    value = (threadIdx.x < warps) ? partial[threadIdx.x] : -INFINITY;
    for (int offset = HY4_WAVE / 2; offset > 0; offset >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffffffffffULL, value, offset);
      value = fmaxf(value, other);
    }
    if (threadIdx.x == 0) *result = value;
  }
  __syncthreads();
  return *result;
}

}  // namespace

// y[r, :] = x[r, :] * (weight[r % weight_rows] / sqrt(mean(x[r, :]^2) + eps));
// weight == null uses unit scale.
extern "C" __global__ void hy4_rms_rows_f32(const float* __restrict__ x, int64_t x_stride,
                                            const float* __restrict__ weight, int weight_rows,
                                            float* __restrict__ out, int64_t out_stride, int width, float eps) {
  __shared__ float partial[HY4_BLOCK / HY4_WAVE], result;
  const float* row = x + blockIdx.x * x_stride;
  const float* scale = weight ? weight + (blockIdx.x % weight_rows) * width : nullptr;
  float ss = 0.f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const float v = row[i];
    ss += v * v;
  }
  ss = block_sum(ss, partial, &result);
  const float root = sqrtf(ss / width + eps);
  float* target = out + blockIdx.x * out_stride;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    target[i] = scale ? row[i] * (scale[i] / root) : row[i] * (1.f / root);
  }
}

// x[t,h] += rms(out[t], eps, norm) * post[t,h]; one block per token.
extern "C" __global__ void hy4_rms_residual_f32(float* __restrict__ x, const float* __restrict__ out,
                                                const float* __restrict__ post,
                                                const float* __restrict__ norm, int hidden, int hc,
                                                float eps) {
  __shared__ float partial[HY4_BLOCK / HY4_WAVE], result;
  const float* row = out + blockIdx.x * (int64_t)hidden;
  float ss = 0.f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = row[i];
    ss += v * v;
  }
  ss = block_sum(ss, partial, &result);
  const float root = sqrtf(ss / hidden + eps);
  float weights[HY4_MIX_MAX_STREAMS];
  for (int h = 0; h < HY4_MIX_MAX_STREAMS; ++h) {
    weights[h] = h < hc ? post[blockIdx.x * hc + h] : 0.f;
  }
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float residual = row[i] * (norm[i] / root);
    for (int h = 0; h < hc; ++h) {
      float* stream = x + blockIdx.x * (hc * (int64_t)hidden) + h * hidden + i;
      *stream = *stream + residual * weights[h];
    }
  }
}

// query[t,h] = [nope[t,h], rope(q[t,h, tail], pos0 + t)]; one block per (token, head).
// q rows are qk wide with a `rope` tail; nope and query rows are nope_width + rope wide.
// cos/sin are [positions, rope / 2] tables built with the reference's FP64 angles.
extern "C" __global__ void hy4_build_query_f32(const float* __restrict__ nope, const float* __restrict__ q,
                                               const float* __restrict__ cos, const float* __restrict__ sin,
                                               float* __restrict__ query, int heads, int qk, int rope, int nope_width,
                                               int pos0, const float* kv, float* key) {
  const int64_t row = blockIdx.x;
  // A singleton decode can append one independent block for the cache row.
  const bool write_key = kv && row == heads;
  const int t = write_key ? 0 : row / heads;
  const int pairs = rope / 2;
  const float* tail = write_key ? kv + nope_width : q + row * qk + (qk - rope);
  float* target = write_key ? key : query + row * (nope_width + rope);
  if (threadIdx.x < nope_width) {
    target[threadIdx.x] = write_key ? kv[threadIdx.x] : nope[row * nope_width + threadIdx.x];
  }
  const int p = threadIdx.x - nope_width;
  if (p >= 0 && p < pairs) {
    const float a = tail[2 * p];
    const float b = tail[2 * p + 1];
    const float c = cos[(int64_t)(pos0 + t) * pairs + p];
    const float s = sin[(int64_t)(pos0 + t) * pairs + p];
    target[nope_width + 2 * p] = a * c - b * s;
    target[nope_width + 2 * p + 1] = b * c + a * s;
  }
}

// Write the chunk's key rows: latent prefix, then rope(kr) appended.
// ring_rows == 0 stores row `pos`; otherwise row `pos % ring_rows`.
extern "C" __global__ void hy4_write_keys_f32(const float* __restrict__ latent, int64_t latent_stride,
                                              const float* __restrict__ kr, int64_t kr_stride,
                                              float* __restrict__ keys, int64_t head_dim, int ring_rows,
                                              int kv_rank, int rope, int pos0, const float* __restrict__ cos,
                                              const float* __restrict__ sin) {
  const int t = blockIdx.x;
  const int pos = pos0 + t;
  const int pairs = rope / 2;
  const float* c = cos + (int64_t)pos * pairs;
  const float* s = sin + (int64_t)pos * pairs;
  float* row = keys + (int64_t)(ring_rows > 0 ? pos % ring_rows : pos) * head_dim;
  const float* source = latent + t * latent_stride;
  const float* tail = kr + t * kr_stride;
  for (int i = threadIdx.x; i < kv_rank; i += blockDim.x) row[i] = source[i];
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const float a = tail[2 * p];
    const float b = tail[2 * p + 1];
    row[kv_rank + 2 * p] = a * c[p] - b * s[p];
    row[kv_rank + 2 * p + 1] = b * c[p] + a * s[p];
  }
}

// out = min(g, limit) * sigmoid(min(g, limit)) * clip(u, -limit, limit); limit == 0 skips the clamp.
extern "C" __global__ void hy4_swiglu_f32(const float* __restrict__ gate, const float* __restrict__ up,
                                          float* __restrict__ out, int64_t count, float limit) {
  const int64_t base = (int64_t)blockIdx.x * blockDim.x * 8 + threadIdx.x;
  float g[8], u[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int64_t i = base + (int64_t)e * blockDim.x;
    if (i < count) {
      g[e] = gate[i];
      u[e] = up[i];
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (limit != 0.f) {
      g[e] = fminf(g[e], limit);
      u[e] = fminf(fmaxf(u[e], -limit), limit);
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int64_t i = base + (int64_t)e * blockDim.x;
    if (i < count) out[i] = (g[e] * hy4_sigmoid(g[e])) * u[e];
  }
}

// The caller reverses the second list of 16 to form a bitonic wave.
// Merge in descending order so the largest half lands in lanes 0..15.
__device__ __forceinline__ unsigned long long hy4_merge_routes(unsigned long long key, int lane) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const auto other = __shfl_xor(key, d);
    if ((key < other) != bool(lane & d)) key = other;
  }
  return key;
}

__global__ void hy4_router_512_16(const float* logits, const float* bias, int64_t* ids,
                                  float* weights, float scale) {
  __shared__ float probs[512], picked[16];
  __shared__ unsigned long long lists[2][256];
  const int e = threadIdx.x, lane = e & 31;
  const int64_t row = blockIdx.x;
  const float prob = hy4_sigmoid(logits[row * 512 + e]);
  probs[e] = prob;
  const float score = prob + (bias ? bias[e] : 0.f);
  unsigned long long key = ((unsigned long long)ordered(score) << 32) | (0xffffffffu - (unsigned)e);
  // Sort 32 experts per wave. The low word makes equal scores prefer lower IDs.
#pragma unroll
  for (int size = 2; size <= 32; size *= 2) {
#pragma unroll
    for (int d = size / 2; d; d >>= 1) {
      const auto other = __shfl_xor(key, d);
      const bool want_low = bool(lane & size) != bool(lane & d);
      if ((key < other) != want_low) key = other;
    }
  }
#pragma unroll
  for (int level = 0; level < 4; ++level) {
    if (e < (512 >> level) && lane < 16) lists[level & 1][e / 32 * 16 + lane] = key;
    __syncthreads();
    if (e < (256 >> level)) {
      key = lists[level & 1][lane < 16 ? e : (e ^ 15)];
      key = hy4_merge_routes(key, lane);
    }
  }
  if (e < 16) {
    const unsigned id = 0xffffffffu - (unsigned)key;
    ids[row * 16 + e] = id;
    picked[e] = probs[id];
  }
  __syncthreads();
  if (e < 16) {
    // Same eight-accumulator reduction and scale rounding as the general path.
    float r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = picked[i] + picked[i + 8];
    const float total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    const float factor = (float)(scale / fmax((double)total, 6.103515625e-5));
    weights[row * 16 + e] = picked[e] * factor;
  }
}

// Stable top-k of sigmoid(logits) + bias per row; weights are the selected
// probabilities normalized by their NumPy pairwise sum. One block per row.
extern "C" __global__ void hy4_router_topk_f32(const float* __restrict__ logits,
                                               const float* __restrict__ bias, int64_t* __restrict__ ids,
                                               float* __restrict__ weights, int experts, int k,
                                               float scale) {
  __shared__ unsigned char taken[HY4_ROUTER_MAX_EXPERTS];
  __shared__ float probs[HY4_ROUTER_MAX_EXPERTS], picked[HY4_ROUTER_MAX_EXPERTS];
  __shared__ unsigned long long best[HY4_BLOCK / HY4_WAVE];
  const int lane = threadIdx.x & (HY4_WAVE - 1);
  const int warps = blockDim.x >> 5;
  const int row = blockIdx.x;
  const float* source = logits + (int64_t)row * experts;
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    probs[e] = hy4_sigmoid(source[e]);
    taken[e] = 0;
  }
  __syncthreads();
  for (int choice = 0; choice < k; ++choice) {
    unsigned long long local = 0ull;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
      if (!taken[e]) {
        const float score = probs[e] + (bias ? bias[e] : 0.f);
        const unsigned long long key = ((unsigned long long)ordered(score) << 32)
                                     | (unsigned long long)(0xffffffffu - (unsigned)e);
        local = key > local ? key : local;
      }
    }
    local = warp_max(local);
    if (lane == 0) best[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned long long winner = 0ull;
      for (int w = 0; w < warps; ++w) winner = best[w] > winner ? best[w] : winner;
      const unsigned e = 0xffffffffu - (unsigned)winner;
      ids[(int64_t)row * k + choice] = (int64_t)e;
      picked[choice] = probs[e];
      taken[e] = 1;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    // np.sum pairwise order: eight accumulators, then ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)).
    float total = 0.f;
    if (k < 8) {
      for (int i = 0; i < k; ++i) total += picked[i];
    } else {
      float r[8];
      for (int i = 0; i < 8; ++i) r[i] = picked[i];
      int i = 8;
      for (; i < k - (k % 8); i += 8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] += picked[i + j];
      }
      total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
      for (; i < k; ++i) total += picked[i];
    }
    const float factor = (float)(scale / fmax((double)total, 6.103515625e-5));
    for (int choice = 0; choice < k; ++choice) {
      weights[(int64_t)row * k + choice] = picked[choice] * factor;
    }
  }
}

// Engram update for `rows` looked-up rows, one row per token:
//   key[h]   = kv[n, h] + kv_bias[h]                       (h < hc)
//   value    = kv[n, hc] + kv_bias[hc]
//   dot      = sum(rms(x[t,h]) * rms(key[h]) * gate[h]) / sqrt(hidden)
//   gate_h   = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
//   x[t,h]  += rms(value, gamma) * (gate_h + hc_scale[h])
// Grid (hc, rows): block (h, n) updates stream h of token token_of_row[n].
extern "C" __global__ void hy4_engram_delta_f32(float* __restrict__ x, const float* __restrict__ kv,
                                                const float* __restrict__ kv_bias,
                                                const int* __restrict__ token_of_row,
                                                const float* __restrict__ gate_weight,
                                                const float* __restrict__ gamma,
                                                const float* __restrict__ hc_scale, int hidden, int hc,
                                                float eps, float sqrt_hidden) {
  __shared__ float partial[HY4_BLOCK / HY4_WAVE], r1, r2, r3, r4;
  const int h = blockIdx.x;
  const int n = blockIdx.y;
  const int t = token_of_row[n];
  float* stream = x + (t * (int64_t)hc + h) * hidden;
  const float* key = kv + (n * (int64_t)(hc + 1) + h) * hidden;
  const float* value = kv + (n * (int64_t)(hc + 1) + hc) * hidden;
  const float* key_bias = kv_bias + h * hidden;
  const float* value_bias = kv_bias + hc * hidden;
  const float* gate_row = gate_weight + h * hidden;
  const float* scale_row = hc_scale + h * hidden;
  float sx = 0.f, sk = 0.f, sv = 0.f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float a = stream[i], b = key[i] + key_bias[i], c = value[i] + value_bias[i];
    sx += a * a;
    sk += b * b;
    sv += c * c;
  }
  sx = block_sum(sx, partial, &r1);
  sk = block_sum(sk, partial, &r2);
  sv = block_sum(sv, partial, &r3);
  const float inv_x = 1.f / sqrtf(sx / hidden + eps);
  const float inv_k = 1.f / sqrtf(sk / hidden + eps);
  float dot = 0.f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float a = stream[i] * inv_x;
    const float b = (key[i] + key_bias[i]) * inv_k;
    dot += (a * b) * gate_row[i];
  }
  dot = block_sum(dot, partial, &r4) / sqrt_hidden;
  const float magnitude = sqrtf(fmaxf(fabsf(dot), 1e-6f));
  const float gate = hy4_sigmoid(copysignf(magnitude, dot));
  const float root = sqrtf(sv / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float normalized = (value[i] + value_bias[i]) * (gamma[i] / root);
    stream[i] = stream[i] + normalized * (gate + scale_row[i]);
  }
}

// values[t] = w_value . k[t]; gates[t] = w_gate . k[t]; one block per token.
extern "C" __global__ void hy4_indexer_project_f32(const float* __restrict__ k, const float* __restrict__ w_value,
                                                   const float* __restrict__ w_gate,
                                                   float* __restrict__ values, float* __restrict__ gates,
                                                   int width) {
  __shared__ float source[HY4_ROUTER_MAX_EXPERTS];
  const int t = blockIdx.x;
  for (int i = threadIdx.x; i < width; i += blockDim.x) source[i] = k[(int64_t)t * width + i];
  __syncthreads();
  if (threadIdx.x < width) {
    const int n = threadIdx.x;
    float v = 0.f, g = 0.f;
    for (int i = 0; i < width; ++i) {
      v += w_value[(int64_t)n * width + i] * source[i];
      g += w_gate[(int64_t)n * width + i] * source[i];
    }
    values[(int64_t)t * width + n] = v;
    gates[(int64_t)t * width + n] = g;
  }
}

// Record this chunk's compressor rows in the persistent pool slots. Only the
// chunk's last position for each slot writes, so the result is order-free.
extern "C" __global__ void hy4_indexer_slots_f32(const float* __restrict__ values, const float* __restrict__ gates,
                                                 float* __restrict__ slots, int tokens, int width, int pool,
                                                 int pos0) {
  const int t = blockIdx.x;
  const int slot = (pos0 + t) % pool;
  if (t + pool < tokens) return;  // a later position in this chunk owns the slot
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    slots[slot * width + i] = values[(int64_t)t * width + i];
    slots[(pool + slot) * width + i] = gates[(int64_t)t * width + i];
  }
}

// Pool every group completed inside this chunk; one block per position. A
// group's rows come from the chunk when the position is inside it and from the
// persistent slots otherwise, because later positions overwrite the slots.
extern "C" __global__ void hy4_pool_keys_f32(const float* __restrict__ values, const float* __restrict__ gates,
                                             const float* __restrict__ slots, float* __restrict__ pools,
                                             const float* __restrict__ ape, const float* __restrict__ norm,
                                             const float* __restrict__ cos, const float* __restrict__ sin,
                                             int width, int pool, int rope, int pos0, float eps) {
  __shared__ float partial[HY4_BLOCK / HY4_WAVE], result, summed[HY4_ROUTER_MAX_EXPERTS];
  const int pos = pos0 + blockIdx.x;
  if (pos % pool != pool - 1) return;
  const int group = pos / pool;
  const int first = pos - pool + 1;
  const int i = threadIdx.x;
  if (i < width) {
    float logits[16], maximum = -INFINITY;
    for (int r = 0; r < pool; ++r) {
      const int p = first + r;
      const float gate = p >= pos0 ? gates[(int64_t)(p - pos0) * width + i] : slots[(pool + r) * width + i];
      logits[r] = gate + ape[r * width + i];
      maximum = fmaxf(maximum, logits[r]);
    }
    float total = 0.f;
    for (int r = 0; r < pool; ++r) {
      logits[r] = expf(logits[r] - maximum);
      total += logits[r];
    }
    float mean = 0.f;
    for (int r = 0; r < pool; ++r) {
      const int p = first + r;
      const float value = p >= pos0 ? values[(int64_t)(p - pos0) * width + i] : slots[r * width + i];
      mean += value * logits[r];
    }
    summed[i] = mean / total;
  }
  __syncthreads();
  float ss = 0.f;
  if (i < width) ss = summed[i] * summed[i];
  ss = block_sum(ss, partial, &result);
  if (i < width) {
    const float root = sqrtf(ss / width + eps);
    const float pooled = summed[i] * (norm[i] / root);
    const int pairs = rope / 2;
    const int tail = width - rope;
    if (i >= tail) {
      const int p = (i - tail) / 2;
      const float a = summed[i & ~1] * (norm[i & ~1] / root);
      const float b = summed[(i & ~1) + 1] * (norm[(i & ~1) + 1] / root);
      const float c = cos[(int64_t)(group * pool) * pairs + p];
      const float s = sin[(int64_t)(group * pool) * pairs + p];
      pools[(int64_t)group * width + i] = (i & 1) ? (b * c + a * s) : (a * c - b * s);
    } else {
      pools[(int64_t)group * width + i] = pooled;
    }
  }
}

// Sparse history: score only groups complete before this query. Later rows
// of the same prefill chunk may already have written their pooled keys.
__global__ void hy4_history_scores(const float4* query, const float* weights, const float4* pools,
                                   float* scores, int pos, int groups) {
  const int t = blockIdx.y, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + threadIdx.x / 32;
  if (g >= (pos + t) / 4) return;
  const float4 k = pools[g * 32 + lane];
  float score = 0.f;
#pragma unroll
  for (int h = 0; h < 16; ++h) {
    const float4 q = query[(t * 16 + h) * 32 + lane];
    const float dot = warp_sum(q.x*k.x + q.y*k.y + q.z*k.z + q.w*k.w);
    score += fmaxf(dot, 0.f) * weights[t * 16 + h];
  }
  if (!lane) scores[(int64_t)t * groups + g] = score;
}

// Descending score, ascending original position for ties. Padding sorts last.
// Histories beyond one sort run in rounds: each part of 4,096 groups keeps its
// best 511, then every 8 parts merge into one until a single part is left. A
// round writes behind the candidates it reads, in the row's own output.
constexpr int kHy4Kept = 511, kHy4Part = 4096, kHy4Fan = 8;
template<int N, bool Merge = false>
__global__ void hy4_history_sort(const float* scores, int* active, int pos, int groups, int from, int parts, int to) {
  __shared__ float value[N];
  __shared__ int index[N];
  const int t = blockIdx.x, complete = (pos + t) / 4, part = blockIdx.y;
  int* row = active + (int64_t)t * groups;
  const int first = from + part * kHy4Fan * kHy4Kept;
  const int candidates = Merge ? min(parts - part * kHy4Fan, kHy4Fan) * kHy4Kept : 0;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    const int g = !Merge ? part * kHy4Part + i : i < candidates ? row[first + i] : 0x7fffffff;
    value[i] = g < complete ? scores[(int64_t)t * groups + g] : -INFINITY;
    index[i] = g;
  }
  __syncthreads();
  for (int size = 2; size <= N; size *= 2) {
    for (int stride = size / 2; stride; stride /= 2) {
      for (int p = threadIdx.x; p < N / 2; p += blockDim.x) {
        const int i = p + (p & -stride), j = i + stride;
        const float a = value[i], b = value[j];
        const int x = index[i], y = index[j];
        if ((a < b || (a == b && x > y)) != bool(i & size)) {
          value[i] = b; value[j] = a; index[i] = y; index[j] = x;
        }
      }
      __syncthreads();
    }
  }
  int* target = row + to + part * kHy4Kept;
  for (int i = threadIdx.x; i < kHy4Kept; i += blockDim.x) target[i] = index[i];
}

extern "C" int hipengine_hy4_history(const float4* query, const float* weights, const float4* pools,
                                     float* scores, int* active, int pos, int count, hipStream_t stream) {
  if (pos < 0 || count < 1 || count > 16384 || pos > INT_MAX - count || pos + count <= 2048)
    return hipErrorInvalidValue;
  const int groups = (pos + count - 1) / 4;
  hy4_history_scores<<<dim3((groups + 7) / 8, count), 256, 0, stream>>>(query, weights, pools, scores, pos, groups);
  auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  if (groups <= 512) hy4_history_sort<512><<<count, 256, 0, stream>>>(scores, active, pos, groups, 0, 1, 0);
  else if (groups <= 1024) hy4_history_sort<1024><<<count, 256, 0, stream>>>(scores, active, pos, groups, 0, 1, 0);
  else if (groups <= 2048) hy4_history_sort<2048><<<count, 256, 0, stream>>>(scores, active, pos, groups, 0, 1, 0);
  else {
    int parts = (groups + kHy4Part - 1) / kHy4Part, from = 0;
    hy4_history_sort<kHy4Part><<<dim3(count, parts), 256, 0, stream>>>(scores, active, pos, groups, 0, parts, 0);
    while (parts > 1) {
      status = hipGetLastError();
      if (status != hipSuccess) return status;
      const int merged = (parts + kHy4Fan - 1) / kHy4Fan, to = merged > 1 ? from + parts * kHy4Kept : 0;
      hy4_history_sort<kHy4Part, true><<<dim3(count, merged), 256, 0, stream>>>(scores, active, pos, groups, from, parts, to);
      from = to;
      parts = merged;
    }
  }
  return hipGetLastError();
}

// The bitmap covers 32,768 groups. Longer histories repeat the pass per segment.
constexpr int kHy4MaskGroups = 32768;
__global__ void hy4_mask_history(float* scores, const int* active, int pos, int count, int stride) {
  __shared__ unsigned keep[kHy4MaskGroups / 32];
  const int t = blockIdx.x % count, seq = pos + count, complete = (pos + t) / 4;
  const int tid = threadIdx.x;
  float* row = scores + (int64_t)blockIdx.x * seq;
  if (complete >= 512) {
    for (int first = 0; first < complete; first += kHy4MaskGroups) {
      const int groups = min(complete - first, kHy4MaskGroups);
      for (int w = tid; w < (groups + 31) / 32; w += blockDim.x) keep[w] = 0;
      __syncthreads();
      for (int i = tid; i < kHy4Kept; i += blockDim.x) {
        const int g = active[(int64_t)t * stride + i] - first;
        if (g >= 0 && g < groups) atomicOr(keep + g / 32, 1u << (g % 32));
      }
      __syncthreads();
      for (int s = tid; s < groups * 4; s += blockDim.x)
        if (!(keep[s / 128] >> (s / 4 % 32) & 1)) row[(int64_t)first * 4 + s] = -INFINITY;
      __syncthreads();
    }
  }
  for (int s = pos + t + 1 + tid; s < seq; s += blockDim.x) row[s] = -INFINITY;
}

extern "C" int hipengine_hy4_mask_history(float* scores, const int* active, int pos, int count, int heads,
                                          int stride, hipStream_t stream) {
  if (pos < 0 || count < 1 || count > 16384 || pos > INT_MAX - count || heads <= 0 || heads > 65535 || stride < 0)
    return hipErrorInvalidValue;
  hy4_mask_history<<<heads * count, 256, 0, stream>>>(scores, active, pos, count, stride);
  return hipGetLastError();
}

__global__ void hy4_gather_history(const float4* keys, const int* active, float4* compact, int pos) {
  const int s = blockIdx.x;
  const int g = s < 2044 ? active[s / 4] : pos / 4;
  const int src = g * 4 + (s & 3);
  for (int d = threadIdx.x; d < 144; d += blockDim.x) compact[s * 144 + d] = keys[src * 144 + d];
}

extern "C" int hipengine_hy4_gather_history(const float4* keys, const int* active, float4* compact, int pos,
                                            hipStream_t stream) {
  if (pos < 2048) return hipErrorInvalidValue;
  hy4_gather_history<<<2045 + (pos & 3), 128, 0, stream>>>(keys, active, compact, pos);
  return hipGetLastError();
}

// Masked sink softmax in place over scores [heads, tokens, seq], one block per
// (head, token) row. The absolute position of cache row s is s, or
// pos_last - ((pos_last - s) mod ring_rows) once the ring has wrapped.
extern "C" __global__ void hy4_sink_softmax_rows_f32(float* __restrict__ scores, const float* __restrict__ sinks,
                                                     int heads, int tokens, int seq, int pos0, int window,
                                                     int ring_rows, float scale) {
  __shared__ float partial[HY4_BLOCK / HY4_WAVE], mresult, sresult;
  const int row = blockIdx.x;
  const int head = row / tokens;
  const int local = row - head * tokens;
  const int target = pos0 + local;
  const int pos_last = pos0 + tokens - 1;
  const bool wrapped = ring_rows > 0 && pos_last >= ring_rows;
  float* row_scores = scores + (int64_t)row * seq;
  const float sink = sinks[head];

  float local_max = -INFINITY;
  for (int s = threadIdx.x; s < seq; s += HY4_BLOCK) {
    const int a = wrapped ? pos_last - ((pos_last - s) % ring_rows) : s;
    const bool ok = a <= target && (window <= 0 || target - a < window);
    const float value = ok ? row_scores[s] * scale : -INFINITY;
    row_scores[s] = value;
    local_max = fmaxf(local_max, value);
  }
  local_max = block_max(local_max, partial, &mresult);
  const float maximum = fmaxf(local_max, sink);

  float local_sum = 0.f;
  for (int s = threadIdx.x; s < seq; s += HY4_BLOCK) {
    const int a = wrapped ? pos_last - ((pos_last - s) % ring_rows) : s;
    const bool ok = a <= target && (window <= 0 || target - a < window);
    const float value = ok ? expf(row_scores[s] - maximum) : 0.f;
    row_scores[s] = value;
    local_sum += value;
  }
  local_sum = block_sum(local_sum, partial, &sresult);
  const float inv = 1.f / (local_sum + expf(sink - maximum));
  for (int s = threadIdx.x; s < seq; s += HY4_BLOCK) {
    if (row_scores[s] != 0.f) row_scores[s] = row_scores[s] * inv;
  }
}

// x[t, h, :] = dequant_q8_0(table[token[t]]), one block per token.
extern "C" __global__ void hy4_embed_q8_0_f32(const unsigned char* __restrict__ table, const int* __restrict__ tokens,
                                              float* __restrict__ x, int hc, int hidden) {
  const int t = blockIdx.x;
  const int blocks = hidden / 32;
  const unsigned char* row = table + (int64_t)tokens[t] * blocks * 34;
  for (int b = threadIdx.x / 32; b < blocks; b += blockDim.x / 32) {
    const unsigned char* block = row + b * 34;
    const unsigned short bits = (unsigned short)block[0] | ((unsigned short)block[1] << 8);
    const __half raw = *reinterpret_cast<const __half*>(&bits);
    const float d = __half2float(raw);
    const int lane = threadIdx.x & 31;
    const float value = (float)(signed char)block[2 + lane] * d;
    for (int h = 0; h < hc; ++h) x[(t * (int64_t)hc + h) * hidden + b * 32 + lane] = value;
  }
}

// x[t, h, :] = table[token[t]] for a BF16 table.
extern "C" __global__ void hy4_embed_bf16_f32(const unsigned short* __restrict__ table, const int* __restrict__ tokens,
                                              float* __restrict__ x, int hc, int hidden) {
  const int t = blockIdx.x;
  const unsigned short* row = table + (int64_t)tokens[t] * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float value = __uint_as_float((unsigned)row[i] << 16);
    for (int h = 0; h < hc; ++h) x[(t * (int64_t)hc + h) * hidden + i] = value;
  }
}

extern "C" __global__ void hy4_add_f32(const float* __restrict__ a, const float* __restrict__ b,
                                       float* __restrict__ out, int64_t count) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = a[i] + b[i];
}

struct Hy4Eight { float4 lo, hi; };
__device__ __forceinline__ Hy4Eight hy4_eight(const uint4* w, int64_t at) {  // BF16
  const uint4 v = w[at];
  const auto even = [](unsigned u) { return __uint_as_float(u << 16); };
  const auto odd = [](unsigned u) { return __uint_as_float(u & 0xFFFF0000u); };
  return {{even(v.x), odd(v.x), even(v.y), odd(v.y)}, {even(v.z), odd(v.z), even(v.w), odd(v.w)}};
}
__device__ __forceinline__ Hy4Eight hy4_eight(const float4* w, int64_t at) { return {w[2 * at], w[2 * at + 1]}; }

// out[r, c] = sum_i w[c, i] * x[r, i] for a BF16 or FP32 matrix and R rows that share
// every weight read. One wave serves C outputs, 256 inputs at a time;
// narrow matrices use fewer outputs per wave to fill the device.
template <int R, int C, typename W>
__global__ void hy4_shared_rows(const float4* __restrict__ x, const W* __restrict__ w, float* __restrict__ out,
                                int n, int k) {
  const int lane = threadIdx.x & 31, col = (blockIdx.x * 4 + threadIdx.x / 32) * C;
  if (col >= n) return;
  float sum[C][R] = {};
  for (int b = 0; b < k / 256; ++b) {
    const int at = b * 32 + lane;
    float4 lo[R], hi[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      lo[r] = x[r * (k / 4) + 2 * at];
      hi[r] = x[r * (k / 4) + 2 * at + 1];
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const Hy4Eight v = hy4_eight(w, (int64_t)(col + c) * (k / 8) + at);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float s = sum[c][r];
        s = fmaf(v.lo.x, lo[r].x, s);
        s = fmaf(v.lo.y, lo[r].y, s);
        s = fmaf(v.lo.z, lo[r].z, s);
        s = fmaf(v.lo.w, lo[r].w, s);
        s = fmaf(v.hi.x, hi[r].x, s);
        s = fmaf(v.hi.y, hi[r].y, s);
        s = fmaf(v.hi.z, hi[r].z, s);
        sum[c][r] = fmaf(v.hi.w, hi[r].w, s);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < C; ++c) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float total = warp_sum(sum[c][r]);
      if (!lane) out[(int64_t)r * n + col + c] = total;
    }
  }
}

// x += w * y elementwise.
extern "C" __global__ void hy4_muladd_f32(float* __restrict__ x, const float* __restrict__ w,
                                          const float* __restrict__ y, int64_t count) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] = x[i] + w[i] * y[i];
}

// Best (logits + scale * delta) of each vocabulary tile, then of all tiles. The
// lowest index wins a tie, as in np.argmax.
constexpr int kArgTile = 2048;
__device__ __forceinline__ void hy4_better(float& v, int& i, float w, int j) {
  if (w > v || (w == v && j < i)) { v = w; i = j; }
}
__global__ void hy4_argmax_tiles(const float* __restrict__ logits, const float* __restrict__ delta, float scale,
                                 float2* __restrict__ best, int vocab) {
  float v = -INFINITY;
  int at = 0x7fffffff;
  for (int i = blockIdx.x * kArgTile + threadIdx.x; i < min(vocab, (int)(blockIdx.x + 1) * kArgTile); i += blockDim.x)
    hy4_better(v, at, logits[i] + scale * delta[i], i);
  for (int m = 16; m; m >>= 1) hy4_better(v, at, __shfl_xor(v, m, 32), __shfl_xor(at, m, 32));
  if (!(threadIdx.x & 31)) best[blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32] = {v, __uint_as_float(at)};
}
__global__ void hy4_argmax_merge(const float2* __restrict__ best, int* __restrict__ token, int count) {
  float v = -INFINITY;
  int at = 0x7fffffff;
  for (int i = threadIdx.x; i < count; i += blockDim.x) hy4_better(v, at, best[i].x, (int)__float_as_uint(best[i].y));
  for (int m = 16; m; m >>= 1) hy4_better(v, at, __shfl_xor(v, m, 32), __shfl_xor(at, m, 32));
  if (!threadIdx.x) *token = at;
}

// Copy `rows` rows of `width` floats between row strides (compacts a strided slice).
extern "C" __global__ void hy4_copy_rows_f32(const float* __restrict__ src, int64_t src_stride,
                                             float* __restrict__ dst, int64_t dst_stride, int width,
                                             int64_t rows) {
  const int64_t row = blockIdx.x;
  const float* from = src + row * src_stride;
  float* to = dst + row * dst_stride;
  for (int i = threadIdx.x; i < width; i += blockDim.x) to[i] = from[i];
}

// out = x * sigmoid(gate), the attention output gate.
extern "C" __global__ void hy4_gate_mul_f32(const float* __restrict__ x, const float* __restrict__ gate,
                                            float* __restrict__ out, int64_t count) {
  const int64_t base = (int64_t)blockIdx.x * blockDim.x * 8 + threadIdx.x;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int64_t i = base + (int64_t)e * blockDim.x;
    if (i < count) out[i] = x[i] * hy4_sigmoid(gate[i]);
  }
}

#define HY4_LAUNCH_1D(fn, blocks, threads, ...) \
  do { \
    hipLaunchKernelGGL(fn, dim3((unsigned)(blocks)), dim3(threads), 0, stream, __VA_ARGS__); \
    return static_cast<int>(hipGetLastError()); \
  } while (0)

extern "C" int hipengine_hy4_rms_rows_f32(const float* x, int64_t xs, const float* w, int weight_rows, float* out,
                                          int64_t os, int rows, int width, float eps, hipStream_t stream) {
  if (rows <= 0 || width <= 0 || weight_rows <= 0 || (w == nullptr && weight_rows != 1)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  HY4_LAUNCH_1D(hy4_rms_rows_f32, rows, HY4_BLOCK, x, xs, w, weight_rows, out, os, width, eps);
}

extern "C" int hipengine_hy4_rms_residual_f32(float* x, const float* out, const float* post, const float* norm,
                                              int tokens, int hidden, int hc, float eps, hipStream_t stream) {
  if (tokens <= 0 || hidden <= 0 || hc <= 0 || hc > HY4_MIX_MAX_STREAMS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  HY4_LAUNCH_1D(hy4_rms_residual_f32, tokens, HY4_BLOCK, x, out, post, norm, hidden, hc, eps);
}

extern "C" int hipengine_hy4_build_query_f32(const float* nope, const float* q, const float* cos,
                                             const float* sin, float* query, int tokens, int heads, int qk,
                                             int rope, int nope_width, int pos0, hipStream_t stream) {
  if (tokens <= 0 || heads <= 0 || qk <= 0 || rope <= 0 || rope > qk || rope % 2 || nope_width <= 0 || pos0 < 0
      || nope_width + rope / 2 > 1024) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Lanes [0, nope_width) copy the projected part; the next rope / 2 lanes rotate one pair each.
  const int threads = ((nope_width + rope / 2) + HY4_WAVE - 1) / HY4_WAVE * HY4_WAVE;
  HY4_LAUNCH_1D(hy4_build_query_f32, tokens * heads, threads, nope, q, cos, sin, query, heads, qk, rope,
                nope_width, pos0, nullptr, nullptr);
}

extern "C" int hipengine_hy4_decode_query_key_f32(const float* nope, const float* q, const float* kv,
                                                  const float* cos, const float* sin, float* query, float* keys,
                                                  int heads, int qk, int rope, int rank, int pos, int ring,
                                                  hipStream_t stream) {
  if (!kv || !keys || heads <= 0 || rope <= 0 || rope > qk || rope % 2 || rank <= 0 || pos < 0 || ring < 0
      || rank + rope / 2 > 1024) return static_cast<int>(hipErrorInvalidValue);
  float* key = keys + (int64_t)(ring ? pos % ring : pos) * (rank + rope);
  const int threads = (rank + rope / 2 + HY4_WAVE - 1) / HY4_WAVE * HY4_WAVE;
  HY4_LAUNCH_1D(hy4_build_query_f32, heads + 1, threads, nope, q, cos, sin, query, heads, qk, rope,
                rank, pos, kv, key);
}

extern "C" int hipengine_hy4_write_keys_f32(const float* latent, int64_t ls, const float* kr, int64_t ks,
                                            float* keys, int64_t head_dim, int ring_rows, int kv_rank, int rope,
                                            int pos0, const float* cos, const float* sin, int tokens,
                                            hipStream_t stream) {
  if (tokens <= 0 || head_dim <= 0 || kv_rank <= 0 || rope <= 0 || rope % 2 || pos0 < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  HY4_LAUNCH_1D(hy4_write_keys_f32, tokens, HY4_BLOCK, latent, ls, kr, ks, keys, head_dim, ring_rows, kv_rank,
                rope, pos0, cos, sin);
}

extern "C" int hipengine_hy4_swiglu_f32(const float* gate, const float* up, float* out, int64_t count, float limit,
                                        hipStream_t stream) {
  if (count < 0) return static_cast<int>(hipErrorInvalidValue);
  const int64_t blocks = (count + (int64_t)HY4_BLOCK * 8 - 1) / (HY4_BLOCK * 8);
  HY4_LAUNCH_1D(hy4_swiglu_f32, blocks, HY4_BLOCK, gate, up, out, count, limit);
}

extern "C" int hipengine_hy4_router_topk_f32(const float* logits, const float* bias, int64_t* ids, float* weights,
                                             int rows, int experts, int k, float scale, hipStream_t stream) {
  if (rows <= 0 || experts <= 0 || experts > HY4_ROUTER_MAX_EXPERTS || k <= 0 || k > HY4_ROUTER_MAX_EXPERTS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (experts == 512 && k == 16) {
    HY4_LAUNCH_1D(hy4_router_512_16, rows, 512, logits, bias, ids, weights, scale);
  }
  HY4_LAUNCH_1D(hy4_router_topk_f32, rows, HY4_BLOCK, logits, bias, ids, weights, experts, k, scale);
}

extern "C" int hipengine_hy4_engram_delta_f32(float* x, const float* kv, const float* kv_bias,
                                              const int* token_of_row, const float* gate, const float* gamma,
                                              const float* hc_scale, int rows, int hidden, int hc, float eps,
                                              float sqrt_hidden, hipStream_t stream) {
  if (rows <= 0 || hidden <= 0 || hc <= 0 || hc > HY4_MIX_MAX_STREAMS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(hy4_engram_delta_f32, dim3((unsigned)hc, (unsigned)rows), dim3(HY4_BLOCK), 0, stream, x, kv,
                     kv_bias, token_of_row, gate, gamma, hc_scale, hidden, hc, eps, sqrt_hidden);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_hy4_indexer_project_f32(const float* k, const float* w_value, const float* w_gate,
                                                 float* values, float* gates, int tokens, int width,
                                                 hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || width > HY4_ROUTER_MAX_EXPERTS) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  HY4_LAUNCH_1D(hy4_indexer_project_f32, tokens, HY4_BLOCK, k, w_value, w_gate, values, gates, width);
}

extern "C" int hipengine_hy4_indexer_slots_f32(const float* values, const float* gates, float* slots, int tokens,
                                               int width, int pool, int pos0, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || pool <= 0 || pos0 < 0) return static_cast<int>(hipErrorInvalidValue);
  HY4_LAUNCH_1D(hy4_indexer_slots_f32, tokens, HY4_BLOCK, values, gates, slots, tokens, width, pool, pos0);
}

extern "C" int hipengine_hy4_pool_keys_f32(const float* values, const float* gates, const float* slots,
                                           float* pools, const float* ape, const float* norm, const float* cos,
                                           const float* sin, int tokens, int width, int pool, int rope, int pos0,
                                           float eps, hipStream_t stream) {
  if (tokens <= 0 || width <= 0 || pool <= 0 || rope < 0 || rope % 2 || pos0 < 0 || pool > 16) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  HY4_LAUNCH_1D(hy4_pool_keys_f32, tokens, HY4_BLOCK, values, gates, slots, pools, ape, norm, cos, sin, width, pool,
                rope, pos0, eps);
}

extern "C" int hipengine_hy4_sink_softmax_rows_f32(float* scores, const float* sinks, int heads, int tokens,
                                                   int seq, int pos0, int window, int ring_rows, float scale,
                                                   hipStream_t stream) {
  if (heads <= 0 || tokens <= 0 || seq <= 0 || pos0 < 0 || window < 0 || ring_rows < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(hy4_sink_softmax_rows_f32, dim3((unsigned)(heads * tokens)), dim3(HY4_BLOCK), 0, stream, scores,
                     sinks, heads, tokens, seq, pos0, window, ring_rows, scale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_hy4_embed_q8_0_f32(const unsigned char* table, const int* tokens, float* x, int count,
                                            int hc, int hidden, hipStream_t stream) {
  if (count <= 0 || hc <= 0 || hidden <= 0 || hidden % 32) return static_cast<int>(hipErrorInvalidValue);
  HY4_LAUNCH_1D(hy4_embed_q8_0_f32, count, HY4_BLOCK, table, tokens, x, hc, hidden);
}

extern "C" int hipengine_hy4_bf16_rows_f32(const float* x, const uint16_t* w, float* out, int rows, int n, int k,
                                           hipStream_t stream) {
  if (!x || !w || !out || rows < 1 || rows > 8 || n <= 0 || n % 8 || k <= 0 || k % 256)
    return static_cast<int>(hipErrorInvalidValue);
  const float4* in = reinterpret_cast<const float4*>(x);
  const uint4* weights = reinterpret_cast<const uint4*>(w);
  switch (rows) {
#define HY4_ROWS(R) \
  case R: hy4_shared_rows<R, 8><<<(n + 31) / 32, 128, 0, stream>>>(in, weights, out, n, k); break;
    HY4_ROWS(1) HY4_ROWS(2) HY4_ROWS(3) HY4_ROWS(4) HY4_ROWS(5) HY4_ROWS(6) HY4_ROWS(7) HY4_ROWS(8)
#undef HY4_ROWS
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_hy4_muladd_f32(float* x, const float* w, const float* y, int64_t count, hipStream_t stream) {
  if (count <= 0) return static_cast<int>(hipErrorInvalidValue);
  HY4_LAUNCH_1D(hy4_muladd_f32, (count + HY4_BLOCK - 1) / HY4_BLOCK, HY4_BLOCK, x, w, y, count);
}

// scratch holds two floats per 64 vocabulary entries.
extern "C" int hipengine_hy4_argmax_sum_f32(const float* logits, const float* delta, float scale, float* scratch,
                                            int* token, int vocab, hipStream_t stream) {
  if (!logits || !delta || !scratch || !token || vocab <= 0) return static_cast<int>(hipErrorInvalidValue);
  const int tiles = (vocab + kArgTile - 1) / kArgTile;
  float2* best = reinterpret_cast<float2*>(scratch);
  hy4_argmax_tiles<<<tiles, 256, 0, stream>>>(logits, delta, scale, best, vocab);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return static_cast<int>(status);
  hy4_argmax_merge<<<1, 32, 0, stream>>>(best, token, tiles * 8);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_hy4_embed_bf16_f32(const unsigned short* table, const int* tokens, float* x, int count,
                                            int hc, int hidden, hipStream_t stream) {
  if (count <= 0 || hc <= 0 || hidden <= 0) return static_cast<int>(hipErrorInvalidValue);
  HY4_LAUNCH_1D(hy4_embed_bf16_f32, count, HY4_BLOCK, table, tokens, x, hc, hidden);
}

extern "C" int hipengine_hy4_add_f32(const float* a, const float* b, float* out, int64_t count,
                                     hipStream_t stream) {
  if (count < 0) return static_cast<int>(hipErrorInvalidValue);
  HY4_LAUNCH_1D(hy4_add_f32, (count + HY4_BLOCK - 1) / HY4_BLOCK, HY4_BLOCK, a, b, out, count);
}

// Fused residual update and hyper-connection gate; one block per token.
//   out != null: x[t,h] += rms(out[t], eps, norm_prev) * post_prev[t,h]
//   mode 0 (block gate): mixes = fn . rms(x[t]) -> [2hc]
//                        gates[j][h] = sigmoid(mixes[j][h] * scale[j] + base[j][h])
//                        pre[h] = gates[0][h] + hc_eps, post[t,h] = gates[1][h] * magnitude + hc_eps
//   mode 1 (output gate): pre[h] = sigmoid(mixes[h] * scale[0] + base[h]) + hc_eps
//   y[t] = rms(sum_h x[t,h] * pre[h], eps, stream_norm)
// Warps split evenly across the mix outputs and across the flattened token; each
// wavefront keeps twelve float4 weight loads in flight per round.
template <bool VEC>
__global__ void hy4_hc_gate_kernel(float* __restrict__ x, const float* __restrict__ out,
                                   const float* post_prev, const float* __restrict__ norm_prev,
                                   const float* __restrict__ fn, const float* __restrict__ scale,
                                   const float* __restrict__ base, const float* __restrict__ stream_norm,
                                   float* __restrict__ y, float* post, int hidden, int hc, int mode,
                                   float eps, float hc_eps, float magnitude) {
  // The previous and next post weights may share storage. All reads precede the block reduction.
  __shared__ float partial[HY4_GATE_BLOCK / HY4_WAVE], dots[HY4_GATE_BLOCK / HY4_WAVE];
  __shared__ float r1, r2, r3, pre[HY4_MIX_MAX_STREAMS];
  const int tid = threadIdx.x;
  const int lane = tid & (HY4_WAVE - 1);
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const int token = blockIdx.x;
  const int width = hc * hidden;
  float* flat = x + (int64_t)token * width;

  float ss = 0.f;
  if (out) {
    // Pass one: the norm of the block output. Pass two: update every stream and
    // accumulate its squares in the same sweep (each thread owns its elements).
    const float* row = out + (int64_t)token * hidden;
    for (int i = tid; i < hidden; i += blockDim.x) {
      const float v = row[i];
      ss += v * v;
    }
    ss = block_sum(ss, partial, &r1);
    const float root = sqrtf(ss / hidden + eps);
    float previous[HY4_MIX_MAX_STREAMS];
    for (int h = 0; h < HY4_MIX_MAX_STREAMS; ++h) previous[h] = h < hc ? post_prev[token * hc + h] : 0.f;
    ss = 0.f;
    for (int h = 0; h < hc; ++h) {
      float* stream = flat + h * hidden;
      for (int i = tid; i < hidden; i += blockDim.x) {
        const float updated = stream[i] + row[i] * (norm_prev[i] / root) * previous[h];
        stream[i] = updated;
        ss += updated * updated;
      }
    }
  } else {
    for (int i = tid; i < width; i += blockDim.x) {
      const float v = flat[i];
      ss += v * v;
    }
  }
  ss = block_sum(ss, partial, &r2);
  const float inv = 1.f / sqrtf(ss / width + eps);

  const int mix_out = mode == 0 ? 2 * hc : hc;
  const int parts = warps / mix_out;
  const int span = width / parts;
  const int owner = warp % mix_out;
  const int part = warp / mix_out;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  if (VEC) {
    const float4* row = reinterpret_cast<const float4*>(fn + (int64_t)owner * width + (int64_t)part * span);
    const float4* values = reinterpret_cast<const float4*>(flat + (int64_t)part * span);
    const int count = span / 4;
    int j = lane;
    for (; j + 352 < count; j += 384) {
      float4 w[12], v[12];
#pragma unroll
      for (int u = 0; u < 12; ++u) {
        w[u] = row[j + 32 * u];
        v[u] = values[j + 32 * u];
      }
#pragma unroll
      for (int u = 0; u < 12; ++u) {
        a0 += w[u].x * (v[u].x * inv); a1 += w[u].y * (v[u].y * inv);
        a2 += w[u].z * (v[u].z * inv); a3 += w[u].w * (v[u].w * inv);
      }
    }
    for (; j + 96 < count; j += 128) {
      float4 w[4], v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        w[u] = row[j + 32 * u];
        v[u] = values[j + 32 * u];
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        a0 += w[u].x * (v[u].x * inv); a1 += w[u].y * (v[u].y * inv);
        a2 += w[u].z * (v[u].z * inv); a3 += w[u].w * (v[u].w * inv);
      }
    }
    for (; j < count; j += HY4_WAVE) {
      const float4 w = row[j];
      const float4 v = values[j];
      a0 += w.x * (v.x * inv); a1 += w.y * (v.y * inv); a2 += w.z * (v.z * inv); a3 += w.w * (v.w * inv);
    }
  } else {
    const float* row = fn + (int64_t)owner * width + (int64_t)part * span;
    const float* values = flat + (int64_t)part * span;
    for (int j = lane; j < span; j += HY4_WAVE) a0 += row[j] * (values[j] * inv);
  }
  const float dot = warp_sum((a0 + a1) + (a2 + a3));
  if (lane == 0) dots[warp] = dot;
  __syncthreads();
  if (tid < hc) {
    const int h = tid;
    if (mode == 0) {
      float first = 0.f, second = 0.f;
      for (int p = 0; p < parts; ++p) {
        first += dots[h + p * mix_out];
        second += dots[hc + h + p * mix_out];
      }
      const float g0 = hy4_sigmoid(first * scale[0] + base[h]);
      const float g1 = hy4_sigmoid(second * scale[1] + base[hc + h]);
      pre[h] = g0 + hc_eps;
      post[token * hc + h] = g1 * magnitude + hc_eps;
    } else {
      float total = 0.f;
      for (int p = 0; p < parts; ++p) total += dots[h + p * mix_out];
      pre[h] = hy4_sigmoid(total * scale[0] + base[h]) + hc_eps;
    }
  }
  __syncthreads();
  float weights[HY4_MIX_MAX_STREAMS];
  for (int h = 0; h < HY4_MIX_MAX_STREAMS; ++h) weights[h] = h < hc ? pre[h] : 0.f;

  const int per_thread = (hidden + blockDim.x - 1) / blockDim.x;
  float summed[HY4_GATE_MAX_PER_THREAD];
  float s2 = 0.f;
#pragma unroll
  for (int u = 0; u < HY4_GATE_MAX_PER_THREAD; ++u) {
    summed[u] = 0.f;
    if (u < per_thread) {
      const int i = tid + u * blockDim.x;
      if (i < hidden) {
        float value = 0.f;
        for (int h = 0; h < hc; ++h) {
          value += flat[h * hidden + i] * weights[h];
        }
        summed[u] = value;
        s2 += value * value;
      }
    }
  }
  s2 = block_sum(s2, partial, &r3);
  const float root = sqrtf(s2 / hidden + eps);
  float* target = y + (int64_t)token * hidden;
#pragma unroll
  for (int u = 0; u < HY4_GATE_MAX_PER_THREAD; ++u) {
    if (u < per_thread) {
      const int i = tid + u * blockDim.x;
      if (i < hidden) target[i] = summed[u] * (stream_norm[i] / root);
    }
  }
}

using hy4_half4 = _Float16 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4 hy4_wide(float4 v) { return v; }
__device__ __forceinline__ float4 hy4_wide(hy4_half4 v) { return {(float)v.x, (float)v.y, (float)v.z, (float)v.w}; }
__device__ __forceinline__ void hy4_store(float4* p, float4 v) { *p = v; }
__device__ __forceinline__ void hy4_store(hy4_half4* p, float4 v) {
  *p = {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
}

// Mode 0 with a residual, for four streams of 3072 values. The streams stay in registers from the update to the sum,
// so that each value is read once; the kernel above reads all streams again for each of the eight mixes.
// A token keeps its 48 KiB of `x` whether its streams are FP32 or, in the first half of them, FP16. FP16 halves most of
// what this kernel moves, and memory is all it waits for. Residuals are added in FP32 and then rounded, once per block.
template <typename In, typename Out>
__global__ __launch_bounds__(256) void hy4_hc_block_gate(
    float4* __restrict__ x, const float4* __restrict__ out, const float4* __restrict__ more, const float* post_prev,
    const float4* __restrict__ norm_prev,
    const float4* __restrict__ fn, const float* __restrict__ scale, const float* __restrict__ base,
    const float4* __restrict__ stream_norm, float4* __restrict__ y, float* post, hy4_half4* __restrict__ packed,
    float* __restrict__ packed_scale, int pitch, float eps, float hc_eps, float magnitude) {
  constexpr int kStreams = 4, kVectors = 3072 / 4, kEach = kVectors / 256, kWarps = 8;
  __shared__ float partial[kWarps];
  __shared__ float4 dots[kWarps][2];
  const int64_t token = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const auto total = [&](float v) {
    v = warp_sum(v);
    if (!lane) partial[warp] = v;
    __syncthreads();
    v = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) v += partial[w];
    __syncthreads();
    return v;
  };
  const auto add = [](float4 a, float b, float4 c) {  // a * b + c
    return float4{fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w)};
  };
  const auto normed = [](float4 v, float4 n, float inv) {
    return float4{v.x * (n.x * inv), v.y * (n.y * inv), v.z * (n.z * inv), v.w * (n.w * inv)};
  };
  const auto square = [](float4 v) { return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; };
  x += token * kStreams * kVectors;
  out += token * kVectors + tid;
  float4 row[kEach], v[kStreams][kEach];
  float previous[kStreams], sum = 0.f;  // post_prev may be post.
#pragma unroll
  for (int h = 0; h < kStreams; ++h) {
    previous[h] = post_prev[token * kStreams + h];
#pragma unroll
    for (int c = 0; c < kEach; ++c) v[h][c] = hy4_wide(reinterpret_cast<const In*>(x)[h * kVectors + tid + c * 256]);
  }
#pragma unroll
  for (int c = 0; c < kEach; ++c) {
    row[c] = out[c * 256];
    if (more) row[c] = add(more[token * kVectors + tid + c * 256], 1.f, row[c]);
    sum += square(row[c]);
  }
  float inv = 1.f / sqrtf(total(sum) / 3072.f + eps);
  sum = 0.f;
#pragma unroll
  for (int c = 0; c < kEach; ++c) {
    const float4 residual = normed(row[c], norm_prev[tid + c * 256], inv);
#pragma unroll
    for (int h = 0; h < kStreams; ++h) {
      Out updated;
      hy4_store(&updated, add(residual, previous[h], v[h][c]));
      reinterpret_cast<Out*>(x)[h * kVectors + tid + c * 256] = updated;
      v[h][c] = hy4_wide(updated);
      sum += square(v[h][c]);
    }
  }
  inv = 1.f / sqrtf(total(sum) / 12288.f + eps);
  float mix[8] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int h = 0; h < kStreams; ++h)
#pragma unroll
      for (int c = 0; c < kEach; ++c) {
        const float4 w = fn[(j * kStreams + h) * kVectors + tid + c * 256], s = v[h][c];
        mix[j] = fmaf(w.x, s.x, fmaf(w.y, s.y, fmaf(w.z, s.z, fmaf(w.w, s.w, mix[j]))));
      }
    mix[j] = warp_sum(mix[j]);
  }
  if (!lane) {
    dots[warp][0] = {mix[0], mix[1], mix[2], mix[3]};
    dots[warp][1] = {mix[4], mix[5], mix[6], mix[7]};
  }
  __syncthreads();
  float4 pre = {}, next = {};
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    pre = add(dots[w][0], 1.f, pre);
    next = add(dots[w][1], 1.f, next);
  }
  const float g[4] = {pre.x, pre.y, pre.z, pre.w}, p[4] = {next.x, next.y, next.z, next.w};
  if (!tid)
#pragma unroll
    for (int h = 0; h < kStreams; ++h)
      post[token * kStreams + h] = hy4_sigmoid(p[h] * inv * scale[1] + base[4 + h]) * magnitude + hc_eps;
  float4 mixed[kEach] = {};
#pragma unroll
  for (int h = 0; h < kStreams; ++h) {
    const float weight = hy4_sigmoid(g[h] * inv * scale[0] + base[h]) + hc_eps;
#pragma unroll
    for (int c = 0; c < kEach; ++c) mixed[c] = add(v[h][c], weight, mixed[c]);
  }
  sum = 0.f;
#pragma unroll
  for (int c = 0; c < kEach; ++c) sum += square(mixed[c]);
  __syncthreads();  // The dots are read.
  inv = 1.f / sqrtf(total(sum) / 3072.f + eps);
#pragma unroll
  for (int c = 0; c < kEach; ++c) {
    mixed[c] = normed(mixed[c], stream_norm[tid + c * 256], inv);
    if (y) y[token * kVectors + tid + c * 256] = mixed[c];
  }
  if (!packed) return;
  // As `stage` in hy4_dense_fp16.hip: [16 values][row], under a power-of-two scale with the largest value below 512.
  float peak = 0.f;
#pragma unroll
  for (int c = 0; c < kEach; ++c)
    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(mixed[c].x), fabsf(mixed[c].y)), fmaxf(fabsf(mixed[c].z), fabsf(mixed[c].w))));
#pragma unroll
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
  if (!lane) partial[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kWarps; ++w) peak = fmaxf(peak, partial[w]);
  const int exponent = max(-118, static_cast<int>(__float_as_uint(peak) >> 23) - 127 - 8);
  const float down = __uint_as_float(static_cast<uint32_t>(127 - exponent) << 23);
  if (!tid) packed_scale[token] = __uint_as_float(static_cast<uint32_t>(127 + exponent) << 23);
#pragma unroll
  for (int c = 0; c < kEach; ++c) {
    const int at = tid + c * 256;
    packed[(static_cast<int64_t>(at / 4) * pitch + token) * 4 + (at & 3)] = {
        (_Float16)(mixed[c].x * down), (_Float16)(mixed[c].y * down), (_Float16)(mixed[c].z * down),
        (_Float16)(mixed[c].w * down)};
  }
}

// out[t, e] = sum_j w[e, j] * x[t, j] for a small FP32 weight and up to 32 rows.
// One block covers eight output columns, one wavefront each, so the whole weight
// streams once. When the activations fit in LDS they are staged a single time and
// the weight row is read in long float4 runs (the decode case); larger row counts
// walk 256-wide K tiles instead.
template <bool STAGED>
__global__ void hy4_f32_gemv_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    float* __restrict__ out, int rows, int k, int n) {
  __shared__ float tile[HY4_ROWS_MAX * HY4_GEMV_TILE];
  const int tid = threadIdx.x;
  const int lane = tid & (HY4_WAVE - 1);
  const int warp = tid >> 5;
  const int column = blockIdx.x * (blockDim.x >> 5) + warp;
  // Tail waves still own part of the cooperative load and must reach every barrier.
  float acc[HY4_ROWS_MAX];
#pragma unroll
  for (int t = 0; t < HY4_ROWS_MAX; ++t) acc[t] = 0.f;
  const float* row = w + (int64_t)min(column, n - 1) * k;
  if (STAGED) {
    const int total = rows * k;
    for (int i = tid; i < total; i += blockDim.x) tile[i] = x[i];
    __syncthreads();
    const float4* weights = reinterpret_cast<const float4*>(row);
    const int count = k / 4;
#pragma unroll
    for (int t = 0; t < HY4_ROWS_MAX; ++t) {
      if (t < rows) {
        const float4* values = reinterpret_cast<const float4*>(tile + t * k);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int j = lane;
        for (; j + 352 < count; j += 384) {
          float4 wv[12], xv[12];
#pragma unroll
          for (int u = 0; u < 12; ++u) {
            wv[u] = weights[j + 32 * u];
            xv[u] = values[j + 32 * u];
          }
#pragma unroll
          for (int u = 0; u < 12; ++u) {
            a0 += wv[u].x * xv[u].x; a1 += wv[u].y * xv[u].y; a2 += wv[u].z * xv[u].z; a3 += wv[u].w * xv[u].w;
          }
        }
        for (; j < count; j += HY4_WAVE) {
          const float4 wv = weights[j];
          const float4 xv = values[j];
          a0 += wv.x * xv.x; a1 += wv.y * xv.y; a2 += wv.z * xv.z; a3 += wv.w * xv.w;
        }
        acc[t] = (a0 + a1) + (a2 + a3);
      }
    }
  } else {
    for (int c0 = 0; c0 < k; c0 += HY4_GEMV_TILE) {
      const int width = min(HY4_GEMV_TILE, k - c0);
      for (int i = tid; i < rows * width; i += blockDim.x) {
        tile[i] = x[(int64_t)(i / width) * k + c0 + (i % width)];
      }
      __syncthreads();
      for (int i = lane; i < width; i += HY4_WAVE) {
        const float weight = row[c0 + i];
#pragma unroll
        for (int t = 0; t < HY4_ROWS_MAX; ++t) {
          if (t < rows) acc[t] += weight * tile[t * HY4_GEMV_TILE + i];
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int t = 0; t < HY4_ROWS_MAX; ++t) {
    if (t < rows) {
      const float value = warp_sum(acc[t]);
      if (lane == 0 && column < n) out[(int64_t)t * n + column] = value;
    }
  }
}

// Single-token MLA attention for one head per block. Each wavefront takes four
// keys per step and keeps every key's float4 loads in flight, so the memory
// system sees many independent requests instead of one key per round trip.
// Cache row s holds absolute position s, or pos - ((pos - s) mod ring_rows) once
// the ring has wrapped. v = (p @ keys[:, :kv_rank]) / (sum p + exp(sink - m)).
// QN / VN are the float4 loads per lane for one key's score and value parts.
template <int QN, int VN, bool FULL = false>
__global__ void hy4_decode_attention_kernel(const float* __restrict__ q, const float* __restrict__ keys,
                                            const float* __restrict__ sinks, float* __restrict__ v, int seq,
                                            int pos, int window, int ring_rows, int kv_rank, int head_dim,
                                            float scale) {
  __shared__ float scores[HY4_ATTN_MAX_SEQ];
  __shared__ float warp_m[HY4_ATTN_BLOCK / HY4_WAVE], warp_s[HY4_ATTN_BLOCK / HY4_WAVE];
  __shared__ float reduce[(HY4_ATTN_BLOCK / HY4_WAVE) * HY4_ATTN_MAX_RANK];
  const int tid = threadIdx.x;
  const int lane = tid & (HY4_WAVE - 1);
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const int head = blockIdx.x;
  if constexpr (FULL) head_dim = 576;
  const int n4 = head_dim / 4;
  const float* query = q + (int64_t)head * head_dim;
  const float4* query4 = reinterpret_cast<const float4*>(query);
  const float sink = sinks[head];
  const bool wrapped = ring_rows > 0 && pos >= ring_rows;

  float4 q4[QN];
#pragma unroll
  for (int t = 0; t < QN; ++t) q4[t] = (lane + HY4_WAVE * t < n4) ? query4[lane + HY4_WAVE * t] : make_float4(0.f, 0.f, 0.f, 0.f);

  float local_max = -INFINITY;
  for (int s0 = warp * 4; s0 < seq; s0 += warps * 4) {
    float4 key[4][QN];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int s = s0 + u;
      const int a = wrapped ? pos - ((pos - s) % ring_rows) : s;
      if (s < seq && (FULL || (a <= pos && (window <= 0 || pos - a < window)))) {
        const float4* source = reinterpret_cast<const float4*>(keys + (int64_t)s * head_dim);
#pragma unroll
        for (int t = 0; t < QN; ++t) key[u][t] = (lane + HY4_WAVE * t < n4) ? source[lane + HY4_WAVE * t] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int s = s0 + u;
      const int a = wrapped ? pos - ((pos - s) % ring_rows) : s;
      const bool ok = s < seq && (FULL || (a <= pos && (window <= 0 || pos - a < window)));
      float dot = 0.f;
      if (ok) {
#pragma unroll
        for (int t = 0; t < QN; ++t) {
          dot += key[u][t].x * q4[t].x + key[u][t].y * q4[t].y + key[u][t].z * q4[t].z + key[u][t].w * q4[t].w;
        }
      }
      const float value = ok ? warp_sum(dot) * scale : -INFINITY;
      if (lane == 0) scores[s] = value;
      local_max = fmaxf(local_max, value);
    }
  }
  if (lane == 0) warp_m[warp] = local_max;
  __syncthreads();
  float maximum = sink;
  for (int w = 0; w < warps; ++w) maximum = fmaxf(maximum, warp_m[w]);

  // Evaluate each exponential once. Keep the original strided FP32 sum order.
  for (int s = tid; s < seq; s += blockDim.x) {
    scores[s] = scores[s] > -INFINITY ? expf(scores[s] - maximum) : 0.f;
  }
  __syncthreads();
  if (tid < warps) {
    float local_sum = 0.f;
#pragma unroll 8
    for (int s = tid; s < seq; s += warps) local_sum += scores[s];
    warp_s[tid] = local_sum;
  }
  __syncthreads();
  float total = 0.f;
  for (int w = 0; w < warps; ++w) total += warp_s[w];
  const float denominator = total + expf(sink - maximum);

  float4 partial[VN];
#pragma unroll
  for (int t = 0; t < VN; ++t) partial[t] = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s0 = warp * 4; s0 < seq; s0 += warps * 4) {
    float4 key[4][VN];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int s = s0 + u;
      if (s < seq && scores[s] != 0.f) {
        const float4* source = reinterpret_cast<const float4*>(keys + (int64_t)s * head_dim);
#pragma unroll
        for (int t = 0; t < VN; ++t) key[u][t] = source[lane + HY4_WAVE * t];
      } else {
#pragma unroll
        for (int t = 0; t < VN; ++t) key[u][t] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float p = scores[s0 + u < seq ? s0 + u : 0];
#pragma unroll
      for (int t = 0; t < VN; ++t) {
        partial[t].x += p * key[u][t].x; partial[t].y += p * key[u][t].y;
        partial[t].z += p * key[u][t].z; partial[t].w += p * key[u][t].w;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < VN; ++t) {
    reduce[warp * HY4_ATTN_MAX_RANK + 4 * lane + 128 * t] = partial[t].x;
    reduce[warp * HY4_ATTN_MAX_RANK + 4 * lane + 128 * t + 1] = partial[t].y;
    reduce[warp * HY4_ATTN_MAX_RANK + 4 * lane + 128 * t + 2] = partial[t].z;
    reduce[warp * HY4_ATTN_MAX_RANK + 4 * lane + 128 * t + 3] = partial[t].w;
  }
  __syncthreads();
  float* target = v + (int64_t)head * kv_rank;
  for (int d = tid; d < kv_rank; d += blockDim.x) {
    float value = 0.f;
    for (int w = 0; w < warps; ++w) value += reduce[w * HY4_ATTN_MAX_RANK + d];
    target[d] = value / denominator;
  }
}

#define HY4_ATTN_DISPATCH_Q(Q) \
  do { \
    switch (VN) { \
      case 1: HY4_LAUNCH_1D((hy4_decode_attention_kernel<Q, 1>), heads, HY4_ATTN_BLOCK, q, keys, sinks, v, seq, pos, window, ring_rows, kv_rank, head_dim, scale); \
      case 2: HY4_LAUNCH_1D((hy4_decode_attention_kernel<Q, 2>), heads, HY4_ATTN_BLOCK, q, keys, sinks, v, seq, pos, window, ring_rows, kv_rank, head_dim, scale); \
      case 3: HY4_LAUNCH_1D((hy4_decode_attention_kernel<Q, 3>), heads, HY4_ATTN_BLOCK, q, keys, sinks, v, seq, pos, window, ring_rows, kv_rank, head_dim, scale); \
      default: HY4_LAUNCH_1D((hy4_decode_attention_kernel<Q, 4>), heads, HY4_ATTN_BLOCK, q, keys, sinks, v, seq, pos, window, ring_rows, kv_rank, head_dim, scale); \
    } \
  } while (0)

extern "C" int hipengine_hy4_hc_gate_f32(float* x, const float* out, const float* post_prev,
                                         const float* norm_prev, const float* fn, const float* scale,
                                         const float* base, const float* stream_norm, float* y, float* post,
                                         const float* more, void* packed, float* packed_scale, int tokens, int hidden,
                                         int hc, int mode, int pitch, int halves, float eps, float hc_eps, float magnitude,
                                         hipStream_t stream) {
  const int mix_out = mode == 0 ? 2 * hc : (mode == 1 ? hc : 0);
  const int width = hc * hidden;
  if (tokens <= 0 || hidden <= 0 || hc <= 0 || hc > HY4_MIX_MAX_STREAMS || !mix_out
      || (HY4_GATE_BLOCK / HY4_WAVE) % mix_out || hidden > HY4_GATE_MAX_PER_THREAD * HY4_GATE_BLOCK
      || (out && (!post_prev || !norm_prev)) || (mode == 0 && !post)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int span = width / ((HY4_GATE_BLOCK / HY4_WAVE) / mix_out);
  const bool block = out && mode == 0 && hidden == 3072 && hc == 4;
  if (block ? (packed && (!packed_scale || pitch < tokens)) || !(y || packed) : more || packed || halves || !y)
    return static_cast<int>(hipErrorInvalidValue);
  if (block) {
    const auto gate = halves == 0   ? hy4_hc_block_gate<float4, float4>
                      : halves == 1 ? hy4_hc_block_gate<hy4_half4, float4>
                      : halves == 2 ? hy4_hc_block_gate<float4, hy4_half4>
                                    : hy4_hc_block_gate<hy4_half4, hy4_half4>;
    HY4_LAUNCH_1D(gate, tokens, 256, reinterpret_cast<float4*>(x), reinterpret_cast<const float4*>(out),
                  reinterpret_cast<const float4*>(more), post_prev, reinterpret_cast<const float4*>(norm_prev), reinterpret_cast<const float4*>(fn), scale, base,
                  reinterpret_cast<const float4*>(stream_norm), reinterpret_cast<float4*>(y), post,
                  static_cast<hy4_half4*>(packed), packed_scale, pitch, eps, hc_eps, magnitude);
  }
  if (span % 128 == 0) {
    HY4_LAUNCH_1D(hy4_hc_gate_kernel<true>, tokens, HY4_GATE_BLOCK, x, out, post_prev, norm_prev, fn, scale,
                  base, stream_norm, y, post, hidden, hc, mode, eps, hc_eps, magnitude);
  }
  HY4_LAUNCH_1D(hy4_hc_gate_kernel<false>, tokens, HY4_GATE_BLOCK, x, out, post_prev, norm_prev, fn, scale,
                base, stream_norm, y, post, hidden, hc, mode, eps, hc_eps, magnitude);
}

extern "C" int hipengine_hy4_f32_gemv_f32(const float* x, const float* w, float* out, int rows, int k, int n,
                                          hipStream_t stream) {
  if (rows <= 0 || rows > HY4_ROWS_MAX || k <= 0 || n <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (rows > 1 && rows <= 8 && k % 256 == 0 && n % 8 == 0) {
    const float4* in = reinterpret_cast<const float4*>(x);
    const float4* weights = reinterpret_cast<const float4*>(w);
    switch (rows) {
#define HY4_ROWS(R) \
  case R: hy4_shared_rows<R, 2><<<(n + 7) / 8, 128, 0, stream>>>(in, weights, out, n, k); break;
      HY4_ROWS(2) HY4_ROWS(3) HY4_ROWS(4) HY4_ROWS(5) HY4_ROWS(6) HY4_ROWS(7) HY4_ROWS(8)
#undef HY4_ROWS
    }
    return static_cast<int>(hipGetLastError());
  }
  if (k % 4 == 0 && rows * k <= HY4_ROWS_MAX * HY4_GEMV_TILE) {
    HY4_LAUNCH_1D(hy4_f32_gemv_kernel<true>, (n + 7) / 8, HY4_BLOCK, x, w, out, rows, k, n);
  }
  HY4_LAUNCH_1D(hy4_f32_gemv_kernel<false>, (n + 7) / 8, HY4_BLOCK, x, w, out, rows, k, n);
}

extern "C" int hipengine_hy4_decode_attention_f32(const float* q, const float* keys, const float* sinks,
                                                  float* v, int heads, int seq, int pos, int window,
                                                  int ring_rows, int kv_rank, int head_dim, float scale,
                                                  hipStream_t stream) {
  if (heads <= 0 || seq <= 0 || seq > HY4_ATTN_MAX_SEQ || pos < 0 || window < 0 || ring_rows < 0
      || kv_rank <= 0 || kv_rank % 128 || kv_rank > HY4_ATTN_MAX_RANK || head_dim <= 0 || head_dim > 1024
      || head_dim % 4 || head_dim < kv_rank || (window && pos >= ring_rows && ring_rows != seq)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  // Wrapping only permutes a window-sized ring; no physical row is masked.
  const bool all_visible = (!window && !ring_rows) || (window && ring_rows == window);
  if (head_dim == 576 && kv_rank == 512 && seq - 1 <= pos && all_visible) {
    HY4_LAUNCH_1D((hy4_decode_attention_kernel<5, 4, true>), heads, HY4_ATTN_BLOCK,
                  q, keys, sinks, v, seq, pos, window, ring_rows, kv_rank, head_dim, scale);
  }
  const int QN = (head_dim / 4 + HY4_WAVE - 1) / HY4_WAVE;
  const int VN = (kv_rank / 4 + HY4_WAVE - 1) / HY4_WAVE;
  switch (QN) {
    case 1: HY4_ATTN_DISPATCH_Q(1);
    case 2: HY4_ATTN_DISPATCH_Q(2);
    case 3: HY4_ATTN_DISPATCH_Q(3);
    case 4: HY4_ATTN_DISPATCH_Q(4);
    case 5: HY4_ATTN_DISPATCH_Q(5);
    case 6: HY4_ATTN_DISPATCH_Q(6);
    case 7: HY4_ATTN_DISPATCH_Q(7);
    default: HY4_ATTN_DISPATCH_Q(8);
  }
}

extern "C" int hipengine_hy4_copy_rows_f32(const float* src, int64_t ss, float* dst, int64_t ds, int width,
                                           int64_t rows, hipStream_t stream) {
  if (rows <= 0 || width <= 0) return static_cast<int>(hipErrorInvalidValue);
  HY4_LAUNCH_1D(hy4_copy_rows_f32, rows, HY4_BLOCK, src, ss, dst, ds, width, rows);
}

extern "C" int hipengine_hy4_gate_mul_f32(const float* x, const float* gate, float* out, int64_t count,
                                          hipStream_t stream) {
  if (count < 0) return static_cast<int>(hipErrorInvalidValue);
  const int64_t blocks = (count + (int64_t)HY4_BLOCK * 8 - 1) / (HY4_BLOCK * 8);
  HY4_LAUNCH_1D(hy4_gate_mul_f32, blocks, HY4_BLOCK, x, gate, out, count);
}
