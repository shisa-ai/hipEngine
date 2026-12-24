#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>

// Exact panel index scoring for the NemoChonk FP8 indexer (gfx1151 Wave32).
// Keys and queries are E4M3FN bytes with power-of-two scales. Each byte is
// expanded to integer units of 2^-9 and split into three balanced base-64
// digits; six int8 WMMAs recover the full product with all cancellation bits.
// A panel holds four 128-value heads; more heads add their scores in further passes.
// Ported from crucible-strix-halo engine/model/nemochonk/kernels/dsa.h.

using I32x4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using Bytes = signed char __attribute__((ext_vector_type(16)));

struct alignas(16) IndexPanel {
  I32x4 data[8][6][16];
};

__device__ __forceinline__ float warp_max32(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor(x, d, 32));
  return x;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const float ax = fabsf(value);
  if (!(ax < 448.0f)) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.015625f) {
    const int q = __float2int_rn(ax * 512.0f);
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  const uint32_t mag = bits & 0x7FFFFFFFu;
  const int exp = static_cast<int>((mag >> 23) & 0xFFu) - 127;
  const uint32_t mant = (mag & 0x007FFFFFu) | 0x00800000u;
  uint32_t rounded = (mant + 0x0007FFFFu + ((mant >> 20) & 1u)) >> 20;
  int e = exp;
  if (rounded >= 16u) {
    rounded >>= 1;
    ++e;
  }
  if (e > 8) return static_cast<uint8_t>(sign | 0x7Eu);
  uint8_t code = static_cast<uint8_t>(((e + 7) << 3) | static_cast<int>(rounded - 8u));
  if (code > 0x7Eu) code = 0x7Eu;
  return static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ float ue8m0_scale(float amax, float floor) {
  const float value = fmaxf(amax, floor);
  const float raw = value / 448.0f;
  const uint32_t bits = __float_as_uint(raw);
  return __uint_as_float((bits + 0x007FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint32_t half_pair(uint32_t x) {
  return ((x & 0x007f007fu) << 7) | ((x & 0x00800080u) << 8);
}

__device__ __forceinline__ int index_units(_Float16 half) {
  return int(float(half) * 0x1p17f);
}

__device__ __forceinline__ I32x4 index_group(uint32_t bytes) {
  const _Float16 even0 = __builtin_bit_cast(_Float16, static_cast<uint16_t>(half_pair(bytes) & 0xffffu));
  const _Float16 odd0 = __builtin_bit_cast(_Float16, static_cast<uint16_t>(half_pair(bytes >> 8) & 0xffffu));
  const uint32_t e2 = half_pair(bytes) >> 16;
  const uint32_t o2 = half_pair(bytes >> 8) >> 16;
  const _Float16 even1 = __builtin_bit_cast(_Float16, static_cast<uint16_t>(e2));
  const _Float16 odd1 = __builtin_bit_cast(_Float16, static_cast<uint16_t>(o2));
  return {index_units(even0), index_units(odd0), index_units(even1), index_units(odd1)};
}

__device__ __forceinline__ float index_dot(int64_t sum) {
  const int high = int(sum >> 20), low = int(sum & 0xfffff);
  return float(high) * 4.0f + float(low) * 0x1p-18f;
}

__device__ __forceinline__ int64_t paged_row(const int32_t* block_table, int pos,
                                             int block_shift, int max_blocks) {
  if (pos < 0) return -1;
  const int logical = pos >> block_shift;
  if (logical < 0 || logical >= max_blocks) return -1;
  const int physical = block_table[logical];
  if (physical < 0) return -1;
  return (static_cast<int64_t>(physical) << block_shift) +
         (pos & ((1 << block_shift) - 1));
}

__device__ __forceinline__ int live_count(const int64_t* live_counts) {
  return live_counts == nullptr ? 0 : static_cast<int>(live_counts[0]);
}

__device__ __forceinline__ void pack_terms(uint4 raw, Bytes& a, Bytes& b, Bytes& c) {
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const uint32_t word = (&raw.x)[d];
    const I32x4 v = index_group(word);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int mid = (v[l] + 32) >> 6;
      const int high = (mid + 32) >> 6;
      a[4 * d + l] = static_cast<signed char>(high);
      b[4 * d + l] = static_cast<signed char>(mid - high * 64);
      c[4 * d + l] = static_cast<signed char>(v[l] - mid * 64);
    }
  }
}

__global__ void pack_query_panels_kernel(const uint16_t* __restrict__ q,
                                         const uint16_t* __restrict__ weights,
                                         IndexPanel* __restrict__ panels,
                                         float* __restrict__ q_weights,
                                         int rows, int heads, int head_start,
                                         float weights_scale, float amax_floor) {
  const int tile = blockIdx.x;
  const int tid = threadIdx.x;  // 128
  const int local_q = tid >> 5;
  const int lane = tid & 31;
  const int r = tile * 4 + local_q;
  __shared__ uint8_t q_codes[4][4][128];
  if (r < rows) {
    const int64_t head_row = static_cast<int64_t>(r) * heads + head_start;
    const uint16_t* qrow = q + head_row * 128;
    for (int h = 0; h < 4; ++h) {
      float vals[4];
      float local = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        vals[i] = bf16_to_f32(qrow[h * 128 + d]);
        local = fmaxf(local, fabsf(vals[i]));
      }
      const float amax = warp_max32(local);
      const float scale = ue8m0_scale(amax, amax_floor);
      const float quant_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        q_codes[local_q][h][lane * 4 + i] = f32_to_e4m3(vals[i] * quant_scale);
      }
      if (lane == 0) {
        q_weights[r * 4 + h] =
            bf16_to_f32(weights[head_row + h]) * scale * weights_scale;
      }
    }
  }
  __syncthreads();
  const int i = tid / 8, j = tid % 8;
  const int lr = (i / 8) * 2 + (i & 1);
  const int h = (i / 2) % 4;
  const int qr = tile * 4 + lr;
  uint4 raw = {0, 0, 0, 0};
  if (qr < rows) {
    const uint8_t* src = &q_codes[lr][h][16 * j];
    memcpy(&raw, src, 16);
  }
  Bytes a, b, c;
  pack_terms(raw, a, b, c);
  const Bytes terms[6] = {a, b, c, a + b, a + c, b + c};
  IndexPanel& panel = panels[tile];
#pragma unroll
  for (int d = 0; d < 6; ++d) {
    panel.data[j][d][i] = __builtin_bit_cast(I32x4, terms[d]);
  }
}

__global__ void pack_key_panels_kernel(const uint8_t* __restrict__ k_cache,
                                       const float* __restrict__ k_scales,
                                       const int32_t* __restrict__ block_table,
                                       const int64_t* __restrict__ live_counts,
                                       IndexPanel* __restrict__ panels,
                                       float* __restrict__ panel_scales,
                                       int key_start, int key_end,
                                       int block_shift, int max_blocks) {
  const int tile = blockIdx.x;
  const int tid = threadIdx.x;  // 128
  const int i = tid / 8, j = tid % 8;
  const int p = key_start + tile * 16 + i;
  const int live = live_count(live_counts);
  int64_t row = -1;
  if (p < key_end && p < live) {
    row = paged_row(block_table, p, block_shift, max_blocks);
  }
  uint4 raw = {0, 0, 0, 0};
  if (row >= 0) {
    memcpy(&raw, k_cache + row * 128 + 16 * j, 16);
  }
  if (j == 0) panel_scales[tile * 16 + i] = row >= 0 ? k_scales[row] : 0.0f;
  Bytes a, b, c;
  pack_terms(raw, a, b, c);
  const Bytes terms[6] = {a, b, c, a + b, a + c, b + c};
  IndexPanel& panel = panels[tile];
#pragma unroll
  for (int d = 0; d < 6; ++d) {
    panel.data[j][d][i] = __builtin_bit_cast(I32x4, terms[d]);
  }
}

__global__ __launch_bounds__(256) void panel_scores_kernel(
    const float* __restrict__ q_weights,
    const IndexPanel* __restrict__ keys,
    const IndexPanel* __restrict__ queries,
    const float* __restrict__ key_scales,
    float* __restrict__ scores,
    int rows, int start_pos, int capacity,
    int key_start, int key_end, int accumulate) {
  const int tile = blockIdx.y * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 16;
  if (tile * 16 >= key_end - key_start) return;
  const int p = key_start + tile * 16 + lane;
  const int first = blockIdx.x * 2;
  if (first * 4 >= rows) return;
  I8 dot[2][6] = {};
#pragma unroll 2
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int qt = min(first + t, (rows - 1) / 4);
      const auto& q = queries[qt];
#pragma unroll
      for (int d = 0; d < 6; ++d) {
        dot[t][d] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, q.data[j][d][lane], true, keys[tile].data[j][d][lane],
            dot[t][d], false);
      }
    }
  }
  if (p >= key_end) return;
  const float kscale = key_scales[tile * 16 + lane];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int r = (first + t) * 4 + pair * 2 + (threadIdx.x / 16) % 2;
      if (r >= rows) continue;
      float score = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int i = pair * 4 + h;
        const int aa = dot[t][0][i], bb = dot[t][1][i], cc = dot[t][2][i];
        const int ab = dot[t][3][i] - aa - bb;
        const int ac = dot[t][4][i] - aa - cc;
        const int bc = dot[t][5][i] - bb - cc;
        const int64_t full =
            (int64_t(aa) * 4096 + (ab * 64 + ac + bb)) * 4096 + (bc * 64 + cc);
        score += fmaxf(0.0f, index_dot(full)) * q_weights[r * 4 + h];
      }
      score *= kscale;
      const int visible = start_pos + r + 1;
      float& to = scores[static_cast<size_t>(r) * capacity + p];
      to = p < visible ? (accumulate ? to + score : score) : -__builtin_inff();
    }
  }
}

extern "C" int hipengine_nemochonk_index_pack_query_panels(
    const uint16_t* q, const uint16_t* weights, void* panels, float* q_weights,
    int rows, int heads, int head_start, float weights_scale, float amax_floor,
    hipStream_t stream) {
  if (rows <= 0) return 0;
  if (head_start < 0 || head_start + 4 > heads) return static_cast<int>(hipErrorInvalidValue);
  const int tiles = (rows + 3) / 4;
  pack_query_panels_kernel<<<tiles, 128, 0, stream>>>(
      q, weights, reinterpret_cast<IndexPanel*>(panels), q_weights, rows,
      heads, head_start, weights_scale, amax_floor);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_index_pack_key_panels(
    const uint8_t* k_cache, const float* k_scales,
    const int32_t* block_table, const int64_t* live_counts,
    void* panels, float* panel_scales,
    int key_start, int key_end, int block_shift, int max_blocks,
    hipStream_t stream) {
  if (key_end <= key_start) return 0;
  const int tiles = (key_end - key_start + 15) / 16;
  pack_key_panels_kernel<<<tiles, 128, 0, stream>>>(
      k_cache, k_scales, block_table, live_counts,
      reinterpret_cast<IndexPanel*>(panels), panel_scales,
      key_start, key_end, block_shift, max_blocks);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_nemochonk_index_panel_scores(
    const float* q_weights, const void* key_panels, const void* query_panels,
    const float* key_scales, float* scores,
    int rows, int start_pos, int capacity, int key_start, int key_end,
    int accumulate, hipStream_t stream) {
  if (rows <= 0 || key_end <= key_start) return 0;
  const int query_tiles = (rows + 7) / 8;
  const int key_tiles = (key_end - key_start + 15) / 16;
  const dim3 grid(query_tiles, (key_tiles + 7) / 8);
  panel_scores_kernel<<<grid, 256, 0, stream>>>(
      q_weights,
      reinterpret_cast<const IndexPanel*>(key_panels),
      reinterpret_cast<const IndexPanel*>(query_panels),
      key_scales, scores, rows, start_pos, capacity, key_start, key_end,
      accumulate);
  return static_cast<int>(hipGetLastError());
}

__device__ __forceinline__ unsigned score_order_key(float score) {
  const uint32_t bits = __float_as_uint(score);
  const uint32_t mag = bits & 0x7fffffffu;
  if (mag >= 0x7f800000u) return 0u;
  if (!mag) return 0x80000000u;
  return (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
}

// 256-lane exclusive prefix sum. The second barrier lets the caller reuse LDS.
__device__ __forceinline__ unsigned exclusive_scan(unsigned x, unsigned* tails, unsigned& total) {
  const unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  unsigned prefix = x;
#pragma unroll
  for (unsigned d = 1; d < 32; d <<= 1) {
    const unsigned v = __shfl_up(prefix, d, 32);
    if (lane >= d) prefix += v;
  }
  if (lane == 31) tails[wave] = prefix;
  __syncthreads();
  total = 0;
#pragma unroll
  for (unsigned w = 0; w < 8; ++w) {
    if (w < wave) prefix += tails[w];
    total += tails[w];
  }
  __syncthreads();
  return prefix - x;
}

// Four high-to-low radix passes find the cutoff; winners scatter in cache order.
__global__ __launch_bounds__(256) void select_ids_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ ids,
    int rows, int start_pos, int capacity, int topk) {
  __shared__ unsigned bins[256], tails[8], cutoff, ties;
  const int tid = threadIdx.x, r = blockIdx.x;
  const int n = start_pos + r + 1;
  int32_t* out = ids + static_cast<int64_t>(r) * topk;
  if (n <= topk) {
    for (int i = tid; i < topk; i += 256) out[i] = i < n ? i : -1;
    return;
  }
  for (int i = tid; i < topk; i += 256) out[i] = -1;
  __syncthreads();
  const float* row = scores + static_cast<int64_t>(r) * capacity;
  const int limit = n < capacity ? n : capacity;
  unsigned pivot = 0, mask = 0, need = limit > topk ? unsigned(topk) : 0u;
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    for (int i = tid; i < limit; i += 256) {
      const unsigned key = score_order_key(row[i]);
      if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = exclusive_scan(count, tails, total);
    if (total < need) {
      pivot = need = 0;
      break;
    }
    if (prior < need && prior + count >= need) {
      cutoff = pivot | (unsigned(255 - tid) << shift);
      ties = need - prior;
    }
    __syncthreads();
    pivot = cutoff;
    need = ties;
    mask |= 255u << shift;
  }
  unsigned greater = 0, equal = 0;
  for (int base = 0; base < limit; base += 256) {
    const int p = base + tid;
    const unsigned key = p < limit ? score_order_key(row[p]) : 0u;
    const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
    unsigned total;
    const unsigned prior = exclusive_scan(flags, tails, total);
    const unsigned eq = equal + (prior >> 16);
    if (key > pivot || (key && key == pivot && eq < need)) {
      out[greater + (prior & 65535u) + (eq < need ? eq : need)] = p;
    }
    greater += total & 65535u;
    equal += total >> 16;
    if (greater + (equal < need ? equal : need) == unsigned(topk)) break;
  }
}

extern "C" int hipengine_nemochonk_index_topk(
    const float* scores, int32_t* ids, int rows, int start_pos,
    int capacity, int topk, hipStream_t stream) {
  if (rows <= 0 || topk <= 0) return 0;
  select_ids_kernel<<<rows, 256, 0, stream>>>(
      scores, ids, rows, start_pos, capacity, topk);
  return static_cast<int>(hipGetLastError());
}
