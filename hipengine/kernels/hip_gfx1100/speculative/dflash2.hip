// DFlash2 drafter kernels (grouped dynamic conv, top-16, candidate selector).
//
// Strict exact/parent-parity RED contract vs kernels/cpu_reference/dflash2.py
// (grouped_dynamic_convolve, candidate_selector_select, dflash2_topk).  The
// kernels read BF16 weights/hidden and accumulate FP32; the RED tests run the
// CPU oracle on the BF16-rounded inputs and assert a small FP32 tolerance.
//
// Kernel bodies take raw device pointers only (no torch::Tensor).

#include <hip/hip_runtime.h>
#include <cmath>
#include <stdint.h>
#include "../quant/gguf_q4_k_uniform.h"

namespace {

// Issue four independent block-strided loads before running the body in the
// original index order.  The ordered body preserves argmax/top-k tie-breaking
// and per-thread FP accumulation; only the loads are batched.
template <typename Value, typename Body>
__device__ inline void scan_strided4(
    const Value* __restrict__ row,
    int64_t begin,
    int64_t end,
    int64_t stride,
    Body&& body) {
  int64_t i = begin;
  for (; i + 3 * stride < end; i += 4 * stride) {
    const Value x0 = row[i];
    const Value x1 = row[i + stride];
    const Value x2 = row[i + 2 * stride];
    const Value x3 = row[i + 3 * stride];
    body(i, x0);
    body(i + stride, x1);
    body(i + 2 * stride, x2);
    body(i + 3 * stride, x3);
  }
  for (; i < end; i += stride) {
    body(i, row[i]);
  }
}

__device__ inline float bf16_bits_to_float(uint16_t value) {
  union {
    uint32_t u32;
    float f32;
  } out;
  out.u32 = static_cast<uint32_t>(value) << 16;
  return out.f32;
}

__device__ inline uint16_t float_to_bf16_bits(float value) {
  union {
    float f32;
    uint32_t u32;
  } in;
  in.f32 = value;
  const uint32_t lsb = (in.u32 >> 16) & 1U;
  in.u32 += 0x7FFFU + lsb;
  return static_cast<uint16_t>(in.u32 >> 16);
}

// ---------------------------------------------------------------------------
// Grouped dynamic causal conv (two taps, zero-padded at the sequence start).
//   out[t,c] = (base[0,c] + dyn[t,0,g]) * h[t,c]
//            + (t>0 ? (base[1,c] + dyn[t,1,g]) * h[t-1,c] : 0)
// where g = c / group_size.  ``dyn`` is a strided view of the dynamic
// coefficient block: row t begins at ``dyn[t*dyn_stride + dyn_offset]`` with
// ``2*groups`` usable elements (tap-major: tap o, group g at offset o*groups+g).
// ``base`` is (2, hidden) BF16 (a view into the (2, 2, hidden) base_kernel at
// the input or output side).
// ---------------------------------------------------------------------------
__global__ void dflash2_grouped_conv_kernel(
    const uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ dyn,
    const uint16_t* __restrict__ base,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t hidden_size,
    int32_t group_size,
    int32_t groups,
    int64_t dyn_offset,
    int64_t dyn_stride) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * hidden_size;
  if (idx >= total) {
    return;
  }
  const int64_t t = idx / hidden_size;
  const int64_t c = idx % hidden_size;
  const int32_t g = static_cast<int32_t>(c / group_size);
  const float b0 = bf16_bits_to_float(base[0 * hidden_size + c]);
  const float b1 = bf16_bits_to_float(base[1 * hidden_size + c]);
  const int64_t drow = t * dyn_stride + dyn_offset;
  const float d0 = bf16_bits_to_float(dyn[drow + 0LL * groups + g]);
  const float d1 = bf16_bits_to_float(dyn[drow + 1LL * groups + g]);
  const float h0 = bf16_bits_to_float(hidden[t * hidden_size + c]);
  float acc = (b0 + d0) * h0;
  if (t > 0) {
    const float h1 = bf16_bits_to_float(hidden[(t - 1) * hidden_size + c]);
    acc += (b1 + d1) * h1;
  }
  out[idx] = float_to_bf16_bits(acc);
}

// ---------------------------------------------------------------------------
// Grouped dynamic causal conv with an F32 base kernel (DFlash2 GGUF stores
// ``conv_base`` as F32 while hidden/dynamic stay BF16).  ``base`` is the
// selected side slice ``(kernel_size, hidden_size)``; ``dyn`` is the strided
// BF16 coefficient view for that side (tap-major within a group block).
// ---------------------------------------------------------------------------
__global__ void dflash2_grouped_conv_f32base_kernel(
    const uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ dyn,
    const float* __restrict__ base,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t hidden_size,
    int32_t group_size,
    int32_t groups,
    int32_t kernel_size,
    int64_t dyn_offset,
    int64_t dyn_stride) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * hidden_size;
  if (idx >= total) {
    return;
  }
  const int64_t t = idx / hidden_size;
  const int64_t c = idx % hidden_size;
  const int32_t g = static_cast<int32_t>(c / group_size);
  const int64_t drow = t * dyn_stride + dyn_offset;
  float acc = 0.0f;
  for (int32_t tap = 0; tap < kernel_size; ++tap) {
    if (t < tap) {
      continue;
    }
    const float b = base[static_cast<int64_t>(tap) * hidden_size + c];
    const float d = bf16_bits_to_float(
        dyn[drow + static_cast<int64_t>(tap) * groups + g]);
    const float h = bf16_bits_to_float(hidden[(t - tap) * hidden_size + c]);
    acc += (b + d) * h;
  }
  out[idx] = float_to_bf16_bits(acc);
}

// Two causal taps, 16 channels per coefficient. The caller selects one
// side of the base and dynamic arrays. Both sides share the dynamic stride.
__device__ __forceinline__ uint16_t draft_conv_two(
    const uint16_t* x, const uint16_t* dyn, const float* base,
    int row, int col, int hidden) {
  const int groups = hidden / 16;
  const int off = row * 4 * groups + col / 16;
  const int i = row * hidden + col;
  // Keep the unfused +0 accumulator: a first product of -0 must add to +0.
  float value = 0.0f;
  value += (base[col] + bf16_bits_to_float(dyn[off])) * bf16_bits_to_float(x[i]);
  if (row) {
    value += (base[hidden + col] + bf16_bits_to_float(dyn[off + groups])) * bf16_bits_to_float(x[i - hidden]);
  }
  return float_to_bf16_bits(value);
}

__global__ void draft_conv_int8(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn,
    const float* __restrict__ base, signed char* __restrict__ out, int hidden, int groups) {
  const int group = blockIdx.x * 4 + threadIdx.x / 32;
  if (group >= groups) return;
  const int row = group / (hidden / 256);
  const int col = group * 256 - row * hidden + threadIdx.x % 32;
  float values[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    values[j] = bf16_bits_to_float(draft_conv_two(x, dyn, base, row, col + 32 * j, hidden));
  }
  uniform_write_group(values, out, group, groups);
}

__global__ __launch_bounds__(1024) void draft_conv_add_norm(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn,
    const float* __restrict__ base, const uint16_t* __restrict__ residual,
    const float* __restrict__ scale, uint16_t* __restrict__ out, uint16_t* __restrict__ norm,
    int hidden, float eps) {
  __shared__ uint16_t values[8192];
  __shared__ float partial[256];
  const int tid = threadIdx.x, row = blockIdx.x;
  float v[8], w[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = tid + 1024 * j;
    if (col < hidden) {
      const int i = row * hidden + col;
      const auto branch = draft_conv_two(x, dyn, base, row, col, hidden);
      const auto bits = float_to_bf16_bits(bf16_bits_to_float(residual[i]) + bf16_bits_to_float(branch));
      out[i] = values[col] = bits;
      v[j] = bf16_bits_to_float(bits);
      w[j] = scale[col];
    }
  }
  __syncthreads();
  // Only the first 256 threads accumulate, in gemma4_rmsnorm_kernel's
  // strided column order. A 1024-way sum would change the next draft.
  if (tid < 256) {
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int col = tid + j * 256;
      if (col < hidden) {
        const float r = bf16_bits_to_float(values[col]);
        ss += r * r;
      }
    }
    partial[tid] = ss;
  }
#pragma unroll
  for (int d = 128; d >= 32; d >>= 1) {
    __syncthreads();
    if (tid < d) partial[tid] += partial[tid + d];
  }
  __syncthreads();
  if (tid < 32) {
    float ss = partial[tid];
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_down(ss, d, 32);
    if (!tid) partial[0] = rsqrtf(ss / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float inv = partial[0];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = tid + 1024 * j;
    if (col < hidden) norm[row * hidden + col] = float_to_bf16_bits(v[j] * inv * w[j]);
  }
}

// ---------------------------------------------------------------------------
// Top-16 over (rows, vocab) FP32 logits, descending, one block per row.
// ---------------------------------------------------------------------------
#define DFLASH2_TOPK 16

__device__ inline void dflash2_insert_topk_pair(
    float value, int32_t index, float* values, int32_t* indices, int32_t top_k) {
  for (int pos = 0; pos < top_k; ++pos) {
    if (value > values[pos]) {
      for (int shift = top_k - 1; shift > pos; --shift) {
        values[shift] = values[shift - 1];
        indices[shift] = indices[shift - 1];
      }
      values[pos] = value;
      indices[pos] = index;
      break;
    }
  }
}

// Each lane supplies a descending list. Ties go to the lowest lane, as in
// the serial thread-order merge. Only the winning lane advances its cursor.
__device__ inline int top16_winner(float value) {
  float best = value;
#pragma unroll
  for (int bit = 16; bit; bit >>= 1)
    best = fmaxf(best, __shfl_xor(best, bit, 32));
  const auto winners = static_cast<uint64_t>(__ballot(value == best));
  const int offset = warpSize == 64 ? (threadIdx.x & 32) : 0;
  return __ffs(static_cast<unsigned>(winners >> offset)) - 1;
}

__global__ __launch_bounds__(256) void dflash2_top16_wave_rows_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids,
    float* __restrict__ out_values, int64_t vocab_size) {
  constexpr float empty = -3.4028234663852886e+38F;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int64_t row = blockIdx.x;
  float values[16];
  int ids[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    values[j] = empty;
    ids[j] = INT32_MAX;
  }
  auto consume_top16 = [&](int64_t i, float v) {
    if (!(v > values[15])) return;
#pragma unroll
    for (int j = 15; j > 0; --j) {
      if (v > values[j]) {
        const bool shift = v > values[j - 1];
        values[j] = shift ? values[j - 1] : v;
        ids[j] = shift ? ids[j - 1] : static_cast<int>(i);
      }
    }
    if (v > values[0]) {
      values[0] = v;
      ids[0] = static_cast<int>(i);
    }
  };
  scan_strided4(logits + row * vocab_size, tid, vocab_size, 256, consume_top16);
  __shared__ float wave_values[16][8];
  __shared__ int wave_ids[16][8];
  for (int rank = 0; rank < 16; ++rank) {
    if (lane == top16_winner(values[0])) {
      wave_values[rank][wave] = values[0];
      wave_ids[rank][wave] = ids[0];
#pragma unroll
      for (int j = 0; j < 15; ++j) {
        values[j] = values[j + 1];
        ids[j] = ids[j + 1];
      }
    }
  }
  __syncthreads();
  if (wave != 0) return;
  int cursor = 0;
  for (int rank = 0; rank < 16; ++rank) {
    const float v = lane < 8 ? wave_values[cursor][lane] : -INFINITY;
    if (lane == top16_winner(v)) {
      out_values[row * 16 + rank] = v;
      out_ids[row * 16 + rank] = wave_ids[cursor++][lane];
    }
  }
}

// The FP32 scan breaks ties by (index % 256, index / 256). Keep that
// order across chunks. The upper half sorts BF16 values, the lower half
// reverses thread and local position so a maximum selects the first tie.
constexpr int candidate_chunk = 256 * 32;

__device__ inline unsigned candidate_key(unsigned bits, unsigned local) {
  if ((bits & 0x7fffu) > 0x7f80u || bits == 0xff80u) return 0;  // NaN or -inf
  if (bits == 0x8000u) bits = 0;  // Both zeros tie. Read the original bits on output.
  const unsigned order = bits ^ (bits & 0x8000u ? 0xffffu : 0x8000u);
  const unsigned tie = ((local & 255u) << 8) | (local >> 8);
  return (order << 16) | (0xffffu - tie);
}

__device__ inline unsigned candidate_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) value = max(value, __shfl_xor(value, d, 32));
  return value;
}

__global__ __launch_bounds__(256) void draft_candidates_parts(
    const uint16_t* logits, unsigned* parts, int vocab, int chunks) {
  const int row = blockIdx.y, chunk = blockIdx.x;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  __shared__ unsigned winners[16][8];
  unsigned items[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int local = 256 * i + tid;
    const int at = chunk * candidate_chunk + local;
    items[i] = at < vocab ? candidate_key(logits[row * vocab + at], local) : 0;
  }
#pragma unroll 1
  for (int j = 0; j < 16; ++j) {
    unsigned local = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) local = max(local, items[i]);
    const unsigned best = candidate_max(local);
    if (lane == j) winners[j][wave] = best;
#pragma unroll
    for (int i = 0; i < 32; ++i) if (items[i] == best) items[i] = 0;
  }
  __syncthreads();
  if (wave) return;
  // Merge eight sorted lists, advancing only the lane that supplied the winner.
  unsigned list[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) list[j] = lane < 8 ? winners[j][lane] : 0;
  unsigned mine = 0;
#pragma unroll 1
  for (int j = 0; j < 16; ++j) {
    const unsigned best = candidate_max(list[0]);
    if (lane == j) mine = best;
    if (list[0] == best) {
#pragma unroll
      for (int i = 0; i < 15; ++i) list[i] = list[i + 1];
    }
  }
  if (lane < 16) parts[(row * chunks + chunk) * 16 + lane] = mine;
}

__global__ void draft_candidates_merge(const uint16_t* logits, const unsigned* parts,
                                       int32_t* ids, float* values, int vocab, int chunks) {
  const int lane = threadIdx.x, row = blockIdx.x;
  unsigned list[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) list[j] = lane < chunks ? parts[(row * chunks + lane) * 16 + j] : 0;
  unsigned mine = 0;
  int index = 0;
#pragma unroll 1
  for (int j = 0; j < 16; ++j) {
    // For equal scores and thread IDs, an earlier chunk always comes first.
    const unsigned key = list[0] ? (list[0] & 0xffffff00u) | (255 - lane) : 0;
    const unsigned best = candidate_max(key);
    const int chunk = 255 - (best & 255);
    const unsigned entry = __shfl(list[0], chunk % 32, 32);
    if (lane == j) {
      mine = entry;
      index = chunk * candidate_chunk + (~entry & 255) * 256 + ((~entry >> 8) & 255);
    }
    if (lane == chunk) {
#pragma unroll
      for (int i = 0; i < 15; ++i) list[i] = list[i + 1];
    }
  }
  if (lane < 16) {
    ids[row * 16 + lane] = mine ? index : INT32_MAX;
    values[row * 16 + lane] = mine ? bf16_bits_to_float(logits[row * vocab + index]) : -3.4028234663852886e+38F;
  }
}

__global__ void dflash2_top16_rows_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_values,
    int64_t rows,
    int64_t vocab_size,
    int32_t top_k) {
  extern __shared__ unsigned char shared_raw[];
  float* shared_values = reinterpret_cast<float*>(shared_raw);
  int32_t* shared_indices = reinterpret_cast<int32_t*>(shared_values + static_cast<int64_t>(blockDim.x) * top_k);
  const int tid = threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  float local_values[DFLASH2_TOPK];
  int32_t local_indices[DFLASH2_TOPK];
  for (int pos = 0; pos < top_k; ++pos) {
    local_values[pos] = -3.4028234663852886e+38F;
    local_indices[pos] = INT32_MAX;
  }
  const int64_t base = row * vocab_size;
  auto consume_topk = [&](int64_t i, float value) {
    dflash2_insert_topk_pair(value, static_cast<int32_t>(i), local_values, local_indices, top_k);
  };
  scan_strided4(logits + base, tid, vocab_size, blockDim.x, consume_topk);
  for (int pos = 0; pos < top_k; ++pos) {
    const int64_t off = static_cast<int64_t>(tid) * top_k + pos;
    shared_values[off] = local_values[pos];
    shared_indices[off] = local_indices[pos];
  }
  __syncthreads();
  if (tid == 0) {
    float final_values[DFLASH2_TOPK];
    int32_t final_indices[DFLASH2_TOPK];
    for (int pos = 0; pos < top_k; ++pos) {
      final_values[pos] = -3.4028234663852886e+38F;
      final_indices[pos] = INT32_MAX;
    }
    for (int thread = 0; thread < blockDim.x; ++thread) {
      for (int pos = 0; pos < top_k; ++pos) {
        const int64_t off = static_cast<int64_t>(thread) * top_k + pos;
        dflash2_insert_topk_pair(shared_values[off], shared_indices[off], final_values, final_indices, top_k);
      }
    }
    for (int pos = 0; pos < top_k; ++pos) {
      out_ids[row * top_k + pos] = final_indices[pos];
      out_values[row * top_k + pos] = final_values[pos];
    }
  }
}

// ---------------------------------------------------------------------------
// Candidate selector: h = hidden @ hidden_projection.T, then a greedy walk
// over K candidates per position using the low-rank bilinear scores
//   sc[k] = unary[t,k] + sum_r codebook_a[pred, r] * h[t, r] * codebook_b[cand, r]
// The walk is sequential over positions (position t's predecessor is the
// chosen candidate of position t-1), but candidates within a row are independent.
// ---------------------------------------------------------------------------
__global__ void dflash2_selector_proj_kernel(
    const uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ hidden_projection,
    float* __restrict__ h_out,
    int64_t rows,
    int64_t hidden_size,
    int32_t rank) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  // One wave per rank component. Only draft projection scores change
  // reduction order; the walk and lattice share this same projection.
  const int idx = blockIdx.y;
  const int lane = threadIdx.x;
  const uint16_t* h = hidden + row * hidden_size;
  const uint16_t* w = hidden_projection + idx * hidden_size;
  float acc = 0.f;
  scan_strided4(h, lane, hidden_size, 32, [&](int64_t k, uint16_t v) {
    acc += bf16_bits_to_float(v) * bf16_bits_to_float(w[k]);
  });
  for (int d = 16; d; d >>= 1) acc += __shfl_down(acc, d, 32);
  if (lane == 0) h_out[row * rank + idx] = acc;
}

// The greedy walk and the full lattice must score a given edge identically.
__device__ inline float transition_score(
    const float* h, float unary, const uint16_t* a, const uint16_t* b, int rank) {
  for (int r = 0; r < rank; ++r) {
    unary += bf16_bits_to_float(a[r]) * h[r] * bf16_bits_to_float(b[r]);
  }
  return unary;
}

__global__ void dflash2_transition_scores_kernel(
    const float* h, const int32_t* ids, const float* vals, const int32_t* anchor,
    const uint16_t* a, const uint16_t* b, float* scores, int rank, int k) {
  const int edge = threadIdx.x;
  if (edge >= k * k) return;
  const int64_t row = blockIdx.x;
  const int64_t next = row * k + edge % k;
  const int64_t prev = row ? ids[(row - 1) * k + edge / k] : anchor[0];
  // Both scans mark empty slots with INT32_MAX. Let the host reject the
  // non-finite lattice instead of using a sentinel as a codebook index.
  if (prev == INT32_MAX || ids[next] == INT32_MAX) {
    scores[row * k * k + edge] = -INFINITY;
    return;
  }
  scores[row * k * k + edge] = transition_score(
      h + row * rank, vals[next], a + prev * rank,
      b + static_cast<int64_t>(ids[next]) * rank, rank);
}

__global__ void dflash2_selector_walk_kernel(
    const float* __restrict__ h,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ anchor_ids,
    const uint16_t* __restrict__ codebook_a,
    const uint16_t* __restrict__ codebook_b,
    int32_t* __restrict__ path,
    float* __restrict__ scores,
    int64_t rows,
    int32_t rank,
    int32_t top_k,
    int64_t vocab) {
  // One wave; keep the original accumulation order within each score.
  const int k = threadIdx.x;
  int32_t predecessor = anchor_ids[0];
  for (int64_t t = 0; t < rows; ++t) {
    const float* hrow = h + t * rank;
    const int32_t* ids = cand_ids + t * top_k;
    const float* vals = cand_vals + t * top_k;
    float acc = -3.4028234663852886e+38F;
    int32_t id = -1;
    if (k < top_k) {
      id = ids[k];
      const uint16_t* arow = codebook_a + static_cast<int64_t>(predecessor) * rank;
      const uint16_t* brow = codebook_b + static_cast<int64_t>(id) * rank;
      acc = transition_score(hrow, vals[k], arow, brow, rank);
      scores[t * top_k + k] = acc;
    }
    // All lanes participate, including when the candidate table is ragged.
    const int winner = top16_winner(acc);
    predecessor = __shfl(id, winner, 32);
    if (k == 0) path[t] = predecessor;
  }
}

// ---------------------------------------------------------------------------
// Sliding-window (optionally causal) attention over rotated key rows.
//   q: (batch, query_len, q_heads, head_dim) f32
//   k: (batch, kv_len, kv_heads, head_dim) f32
//   v: (batch, kv_len, kv_heads, head_dim) bf16
// The mask keeps key rows within ``sliding_window`` of each query row's
// absolute position (bidirectional when ``is_causal`` is false, else causal).
// ---------------------------------------------------------------------------
__global__ void dflash2_sliding_attention_f32_bf16_kernel(
    const float* __restrict__ query,
    const float* __restrict__ key,
    const uint16_t* __restrict__ value,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ key_positions,
    uint16_t* __restrict__ out,
    int64_t batch_size,
    int64_t query_len,
    int64_t kv_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int32_t sliding_window,
    int32_t is_causal,
    float scale) {
  const int64_t q_head = static_cast<int64_t>(blockIdx.x);
  const int64_t q_row = static_cast<int64_t>(blockIdx.y);
  const int64_t batch = static_cast<int64_t>(blockIdx.z);
  if (batch >= batch_size || q_row >= query_len || q_head >= num_q_heads) {
    return;
  }
  extern __shared__ float shared[];
  float* partial = shared;
  float* scores = shared + blockDim.x;
  const int64_t group_size = num_q_heads / num_kv_heads;
  const int64_t kv_head = q_head / group_size;
  const int64_t q_base = ((batch * query_len + q_row) * num_q_heads + q_head) * head_dim;
  const int32_t qpos = query_positions[batch * query_len + q_row];

  if (head_dim == 128 && blockDim.x == 128) {
    // Four independent scores per block, with the same 64,32,...,1 tree
    // as the shared-memory reduction below. Keep each query in registers.
    const int lane = threadIdx.x % 32;
    float q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = query[q_base + lane + 32 * i];
    for (int64_t row = threadIdx.x / 32; row < kv_len; row += 4) {
      const int32_t kpos = key_positions[batch * kv_len + row];
      const int32_t dist = qpos > kpos ? qpos - kpos : kpos - qpos;
      const bool masked = (sliding_window > 0 && dist >= sliding_window) ||
                          (is_causal && kpos > qpos);
      const int64_t base = ((batch * kv_len + row) * num_kv_heads + kv_head) * 128;
      float p[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) p[i] = __fmul_rn(q[i], key[base + lane + 32 * i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) asm volatile("" : "+v"(p[i]));
      float dot = (p[0] + p[2]) + (p[1] + p[3]);
#pragma unroll
      for (int step = 16; step; step >>= 1) dot += __shfl_down(dot, step, 32);
      if (lane == 0) scores[row] = masked ? -3.4028234663852886e+38F : dot * scale;
    }
    __syncthreads();
  } else for (int64_t kv_row = 0; kv_row < kv_len; ++kv_row) {
    float dot = 0.0f;
    const int32_t kpos = key_positions[batch * kv_len + kv_row];
    const int32_t dist = qpos > kpos ? qpos - kpos : kpos - qpos;
    const bool masked =
        (sliding_window > 0 && dist >= sliding_window) ||
        (is_causal && kpos > qpos);
    const int64_t k_base = ((batch * kv_len + kv_row) * num_kv_heads + kv_head) * head_dim;
    for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
      dot += query[q_base + dim] * key[k_base + dim];
    }
    partial[threadIdx.x] = dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        partial[threadIdx.x] += partial[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      scores[kv_row] = masked ? -3.4028234663852886e+38F : partial[0] * scale;
    }
    __syncthreads();
  }

  // Every lane reduces its own keys; lane 0 then joins the lanes' results.
  float best = -3.4028234663852886e+38F;
  for (int64_t i = threadIdx.x; i < kv_len; i += blockDim.x) best = fmaxf(best, scores[i]);
  partial[threadIdx.x] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < static_cast<int>(blockDim.x); ++i) best = fmaxf(best, partial[i]);
    partial[0] = best;
  }
  __syncthreads();
  best = partial[0];
  __syncthreads();
  float denom = 0.0f;
  for (int64_t i = threadIdx.x; i < kv_len; i += blockDim.x) {
    const float weight = expf(scores[i] - best);
    scores[i] = weight;
    denom += weight;
  }
  partial[threadIdx.x] = denom;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < static_cast<int>(blockDim.x); ++i) denom += partial[i];
    partial[0] = denom > 0.0f ? 1.0f / denom : 0.0f;
  }
  __syncthreads();
  const float inverse = partial[0];

  const int64_t out_base = ((batch * query_len + q_row) * num_q_heads + q_head) * head_dim;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
#pragma unroll 16
    for (int64_t kv_row = 0; kv_row < kv_len; ++kv_row) {
      const int64_t v_base = ((batch * kv_len + kv_row) * num_kv_heads + kv_head) * head_dim;
      acc += scores[kv_row] * bf16_bits_to_float(value[v_base + dim]);
    }
    out[out_base + dim] = float_to_bf16_bits(acc * inverse);
  }
}

extern "C" int hipengine_dflash2_sliding_attention_f32_bf16(
    const float* query,
    const float* key,
    const uint16_t* value,
    const int32_t* query_positions,
    const int32_t* key_positions,
    uint16_t* out,
    int64_t batch_size,
    int64_t query_len,
    int64_t kv_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int32_t sliding_window,
    int32_t is_causal,
    float scale,
    int64_t threads,
    hipStream_t stream) {
  if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
    return -1;
  }
  const size_t shared = static_cast<size_t>(threads) * sizeof(float) +
                        static_cast<size_t>(kv_len) * sizeof(float);
  hipLaunchKernelGGL(dflash2_sliding_attention_f32_bf16_kernel,
                     dim3(static_cast<unsigned int>(num_q_heads),
                          static_cast<unsigned int>(query_len),
                          static_cast<unsigned int>(batch_size)),
                     dim3(static_cast<unsigned int>(threads)),
                     shared, stream,
                     query, key, value, query_positions, key_positions, out,
                     batch_size, query_len, kv_len, num_q_heads, num_kv_heads,
                     head_dim, sliding_window, is_causal, scale);
  return 0;
}

// The same attention for one block of eight rows, in two launches. A workgroup reads a tile
// of keys once for every query of a K/V head: GROUP query heads times eight rows. It leaves
// each query's best score, weight sum and weighted values. The merge joins the tiles.
// Scores come from the BF16 matrix instruction, so queries and keys are rounded to BF16.
constexpr int WINDOW_ROWS = 8;
// Keys of a tile: fewer where more queries share them, so that the weights fit in 32 KiB.
template <int GROUP> constexpr int WINDOW_TILE = GROUP == 8 ? 64 : 128;
constexpr int WINDOW_DIM = 128;
constexpr int WINDOW_AHEAD = 8;

typedef uint16_t __attribute__((ext_vector_type(16))) window_bf16x16;
typedef float __attribute__((ext_vector_type(8))) window_float8;

__device__ inline window_bf16x16 window_load(const float* from) {
  window_bf16x16 to;
#pragma unroll
  for (int i = 0; i < 16; ++i) to[i] = float_to_bf16_bits(from[i]);
  return to;
}

template <int GROUP>
__global__ void dflash2_window_attention_tiles_kernel(
    const float* __restrict__ query, const float* __restrict__ key, const uint16_t* __restrict__ value,
    const int32_t* __restrict__ query_positions, const int32_t* __restrict__ key_positions,
    float* __restrict__ parts, int64_t kv_len, int64_t num_kv_heads,
    int32_t sliding_window, int32_t is_causal, float scale) {
  constexpr int QUERIES = GROUP * WINDOW_ROWS;
  constexpr int PER_WAVE = QUERIES / 4;
  constexpr int TILE = WINDOW_TILE<GROUP>;
  __shared__ float weights[QUERIES][TILE];
  __shared__ float joined[QUERIES][2];
  const int kv_head = blockIdx.x, tile = blockIdx.y, tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int64_t first = static_cast<int64_t>(tile) * TILE;
  const int keys = static_cast<int>(kv_len - first < TILE ? kv_len - first : TILE);

  // Scores: a wave takes 16 queries and its share of the keys, 16 at a time.
  constexpr int WAVES = QUERIES / 16;          // Waves that cover every query once.
  constexpr int SHARE = TILE / (4 / WAVES);    // Keys of one wave.
  const int first_query = wave % WAVES * 16, first_key = wave / WAVES * SHARE, half = lane >> 4, line = lane & 15;
  const int my_query = first_query + line;
  const float* query_row = query + (static_cast<int64_t>(my_query / GROUP) * num_kv_heads * GROUP
                                    + kv_head * GROUP + my_query % GROUP) * WINDOW_DIM;
  window_bf16x16 q[WINDOW_DIM / 16];
#pragma unroll
  for (int part = 0; part < WINDOW_DIM / 16; ++part) q[part] = window_load(query_row + part * 16);
  int32_t qpos[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) qpos[j] = query_positions[(first_query + 2 * j + half) / GROUP];
  for (int at = first_key; at < first_key + SHARE && at < keys; at += 16) {
    const bool present = at + line < keys;
    const int64_t row = first + (present ? at + line : keys - 1);
    const int32_t kpos = key_positions[row];
    const float* key_row = key + (row * num_kv_heads + kv_head) * WINDOW_DIM;
    window_float8 dot = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int part = 0; part < WINDOW_DIM / 16; ++part) {
      dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q[part], window_load(key_row + part * 16), dot);
    }
    if (!present) continue;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int32_t distance = qpos[j] > kpos ? qpos[j] - kpos : kpos - qpos[j];
      const bool masked = (sliding_window > 0 && distance >= sliding_window) || (is_causal && kpos > qpos[j]);
      weights[first_query + 2 * j + half][at + line] = masked ? -3.4028234663852886e+38F : dot[j] * scale;
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < PER_WAVE; ++n) {
    float* row = weights[wave * PER_WAVE + n];
    float top = -3.4028234663852886e+38F;
    for (int at = lane; at < keys; at += 32) top = fmaxf(top, row[at]);
#pragma unroll
    for (int step = 16; step; step >>= 1) top = fmaxf(top, __shfl_xor(top, step, 32));
    float sum = 0.0f;
    for (int at = lane; at < keys; at += 32) {
      const float weight = expf(row[at] - top);
      row[at] = weight;
      sum += weight;
    }
#pragma unroll
    for (int step = 16; step; step >>= 1) sum += __shfl_xor(sum, step, 32);
    if (lane == 0) {
      joined[wave * PER_WAVE + n][0] = top;
      joined[wave * PER_WAVE + n][1] = sum;
    }
  }
  __syncthreads();
  float total[QUERIES];
#pragma unroll
  for (int n = 0; n < QUERIES; ++n) total[n] = 0.0f;
  for (int at = 0; at < keys; at += WINDOW_AHEAD) {
    float v[WINDOW_AHEAD];
#pragma unroll
    for (int j = 0; j < WINDOW_AHEAD; ++j) {
      const int64_t row = first + (at + j < keys ? at + j : keys - 1);
      v[j] = bf16_bits_to_float(value[(row * num_kv_heads + kv_head) * WINDOW_DIM + tid]);
    }
#pragma unroll
    for (int j = 0; j < WINDOW_AHEAD; ++j) {
      if (at + j >= keys) break;
#pragma unroll
      for (int n = 0; n < QUERIES; ++n) total[n] += weights[n][at + j] * v[j];
    }
  }
  // [kv head][query][tile] of best, sum and the values.
  const int64_t tiles = (kv_len + WINDOW_TILE<GROUP> - 1) / WINDOW_TILE<GROUP>;
#pragma unroll
  for (int n = 0; n < QUERIES; ++n) {
    float* to = parts + ((static_cast<int64_t>(kv_head) * QUERIES + n) * tiles + tile) * (WINDOW_DIM + 2);
    to[2 + tid] = total[n];
    if (tid < 2) to[tid] = joined[n][tid];
  }
}

template <int GROUP>
__global__ void dflash2_window_attention_merge_kernel(
    const float* __restrict__ parts, uint16_t* __restrict__ out, int64_t tiles, int64_t num_kv_heads) {
  constexpr int QUERIES = GROUP * WINDOW_ROWS;
  const int kv_head = blockIdx.x, query_index = blockIdx.y, tid = threadIdx.x;
  const float* from = parts + (static_cast<int64_t>(kv_head) * QUERIES + query_index) * tiles * (WINDOW_DIM + 2);
  float best = -3.4028234663852886e+38F;
  for (int64_t tile = 0; tile < tiles; ++tile) best = fmaxf(best, from[tile * (WINDOW_DIM + 2)]);
  float total = 0.0f, sum = 0.0f;
  for (int64_t tile = 0; tile < tiles; ++tile) {
    const float* part = from + tile * (WINDOW_DIM + 2);
    const float share = expf(part[0] - best);
    sum += share * part[1];
    total += share * part[2 + tid];
  }
  const int64_t row = query_index / GROUP, head = kv_head * GROUP + query_index % GROUP;
  out[(row * num_kv_heads * GROUP + head) * WINDOW_DIM + tid] = float_to_bf16_bits(sum > 0.0f ? total / sum : 0.0f);
}

template <int GROUP>
int launch_window_attention(
    const float* query, const float* key, const uint16_t* value, const int32_t* query_positions,
    const int32_t* key_positions, uint16_t* out, float* parts, int64_t kv_len, int64_t num_kv_heads,
    int32_t sliding_window, int32_t is_causal, float scale, hipStream_t stream) {
  const int64_t tiles = (kv_len + WINDOW_TILE<GROUP> - 1) / WINDOW_TILE<GROUP>;
  hipLaunchKernelGGL(dflash2_window_attention_tiles_kernel<GROUP>, dim3(num_kv_heads, tiles), dim3(WINDOW_DIM), 0,
                     stream, query, key, value, query_positions, key_positions, parts, kv_len, num_kv_heads,
                     sliding_window, is_causal, scale);
  hipLaunchKernelGGL(dflash2_window_attention_merge_kernel<GROUP>, dim3(num_kv_heads, GROUP * WINDOW_ROWS),
                     dim3(WINDOW_DIM), 0, stream, parts, out, tiles, num_kv_heads);
  return hipGetLastError();
}

}  // namespace

// ---------------------------------------------------------------------------
// Host-callable wrappers
// ---------------------------------------------------------------------------

extern "C" int hipengine_dflash2_window_attention(
    const float* query, const float* key, const uint16_t* value, const int32_t* query_positions,
    const int32_t* key_positions, uint16_t* out, float* parts, int64_t kv_len, int64_t num_q_heads,
    int64_t num_kv_heads, int32_t sliding_window, int32_t is_causal, float scale, hipStream_t stream) {
  if (num_q_heads == num_kv_heads * 8) {
    return launch_window_attention<8>(query, key, value, query_positions, key_positions, out, parts, kv_len,
                                      num_kv_heads, sliding_window, is_causal, scale, stream);
  }
  if (num_q_heads == num_kv_heads * 4) {
    return launch_window_attention<4>(query, key, value, query_positions, key_positions, out, parts, kv_len,
                                      num_kv_heads, sliding_window, is_causal, scale, stream);
  }
  if (num_q_heads == num_kv_heads * 2) {
    return launch_window_attention<2>(query, key, value, query_positions, key_positions, out, parts, kv_len,
                                      num_kv_heads, sliding_window, is_causal, scale, stream);
  }
  return static_cast<int>(hipErrorInvalidValue);
}

extern "C" int hipengine_dflash2_grouped_conv(
    const uint16_t* hidden,
    const uint16_t* dyn,
    const uint16_t* base,
    uint16_t* out,
    int64_t rows,
    int64_t hidden_size,
    int32_t group_size,
    int32_t groups,
    int64_t dyn_offset,
    int64_t dyn_stride,
    int64_t threads,
    hipStream_t stream) {
  const int64_t total = rows * hidden_size;
  const int64_t block = (threads > 0) ? threads : 256;
  const int64_t grid = (total + block - 1) / block;
  hipLaunchKernelGGL(dflash2_grouped_conv_kernel,
                     dim3(static_cast<unsigned int>(grid)),
                     dim3(static_cast<unsigned int>(block)),
                     0, stream,
                     hidden, dyn, base, out, rows, hidden_size, group_size, groups,
                     dyn_offset, dyn_stride);
  return 0;
}

extern "C" int hipengine_dflash2_grouped_conv_f32base(
    const uint16_t* hidden,
    const uint16_t* dyn,
    const float* base,
    uint16_t* out,
    int64_t rows,
    int64_t hidden_size,
    int32_t group_size,
    int32_t groups,
    int32_t kernel_size,
    int64_t dyn_offset,
    int64_t dyn_stride,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || hidden_size <= 0 || group_size <= 0 || groups <= 0 ||
      kernel_size <= 0 || dyn_offset < 0 || dyn_stride <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t total = rows * hidden_size;
  const int64_t block = (threads > 0) ? threads : 256;
  const int64_t grid = (total + block - 1) / block;
  hipLaunchKernelGGL(dflash2_grouped_conv_f32base_kernel,
                     dim3(static_cast<unsigned int>(grid)),
                     dim3(static_cast<unsigned int>(block)),
                     0, stream,
                     hidden, dyn, base, out, rows, hidden_size, group_size, groups,
                     kernel_size, dyn_offset, dyn_stride);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dflash2_conv_int8(
    const uint16_t* x, const uint16_t* dyn, const float* base, signed char* out,
    int rows, int hidden, hipStream_t stream) {
  if (!x || !dyn || !base || !out || rows <= 0 || hidden <= 0 || hidden % 256 ||
      rows > INT32_MAX / hidden) return hipErrorInvalidValue;
  const int groups = rows * (hidden / 256);
  draft_conv_int8<<<(groups + 3) / 4, 128, 0, stream>>>(x, dyn, base, out, hidden, groups);
  return hipGetLastError();
}

extern "C" int hipengine_dflash2_conv_add_norm(
    const uint16_t* x, const uint16_t* dyn, const float* base, const uint16_t* residual,
    const float* scale, uint16_t* out, uint16_t* norm, int rows, int hidden, float eps, hipStream_t stream) {
  if (!x || !dyn || !base || !residual || !scale || !out || !norm || rows <= 0 ||
      hidden <= 0 || hidden % 256 || hidden > 8192 || rows > INT32_MAX / hidden ||
      out == norm || out == x || norm == x || out == residual || norm == residual) return hipErrorInvalidValue;
  draft_conv_add_norm<<<rows, 1024, 0, stream>>>(
      x, dyn + 2 * (hidden / 16), base, residual, scale, out, norm, hidden, eps);
  return hipGetLastError();
}

extern "C" int hipengine_dflash2_bf16_candidates(
    const uint16_t* logits, const uint16_t* hidden, const uint16_t* projection,
    int32_t* ids, float* values, float* projected, unsigned* scratch,
    int rows, int vocab, int64_t width, int rank, hipStream_t stream) {
  if (!logits || !hidden || !projection || !ids || !values || !projected || !scratch ||
      rows <= 0 || rows > 65535 || vocab < 4096 || vocab > 32 * candidate_chunk ||
      rows > INT32_MAX / vocab || width <= 0 || rank <= 0 || rank > 256) return hipErrorInvalidValue;
  const int chunks = (vocab + candidate_chunk - 1) / candidate_chunk;
  draft_candidates_parts<<<dim3(chunks, rows), 256, 0, stream>>>(logits, scratch, vocab, chunks);
  if (auto err = hipGetLastError()) return err;
  draft_candidates_merge<<<rows, 32, 0, stream>>>(logits, scratch, ids, values, vocab, chunks);
  if (auto err = hipGetLastError()) return err;
  dflash2_selector_proj_kernel<<<dim3(rows, rank), 32, 0, stream>>>(
      hidden, projection, projected, rows, width, rank);
  return hipGetLastError();
}

extern "C" int hipengine_dflash2_top16_rows(
    const float* logits,
    int32_t* out_ids,
    float* out_values,
    int64_t rows,
    int64_t vocab_size,
    int32_t top_k,
    int64_t threads,
    hipStream_t stream) {
  const int64_t block = (threads > 0) ? threads : 256;
  if (block == 256 && top_k == 16 && vocab_size >= 4096) {
    hipLaunchKernelGGL(dflash2_top16_wave_rows_kernel, dim3(rows), dim3(256), 0, stream,
                       logits, out_ids, out_values, vocab_size);
    return hipGetLastError();
  }
  const size_t shared = static_cast<size_t>(block) * static_cast<size_t>(top_k) *
                        (sizeof(float) + sizeof(int32_t));
  hipLaunchKernelGGL(dflash2_top16_rows_kernel,
                     dim3(static_cast<unsigned int>(rows)),
                     dim3(static_cast<unsigned int>(block)),
                     shared, stream,
                     logits, out_ids, out_values, rows, vocab_size, top_k);
  return 0;
}

// Host-only. Read the packed selector download and expand only reachable
// parents. Each expansion adds one contiguous row to the frontier. Output
// is [tokens, rooted parent indices, depths], with no row for the anchor.
// Returning zero discards the whole result and runs the reference heap.
extern "C" int hipengine_dflash2_host_tree_15x16(
    const int32_t* ids, const float* scores, int32_t* out) {
  constexpr int k = 16, count = 15;
  // Match reference validation even for edges that are never reached.
  for (int i = 0; i < count * k; ++i) {
    if (ids[i] < 0) return 0;
    for (int j = i - i % k; j < i; ++j) if (ids[i] == ids[j]) return 0;
  }
  for (int i = 0; i < count * k * k; ++i) if (!std::isfinite(scores[i])) return 0;

  double frontier[count * k];
  double mass = 1.;
  int depth = 0, column = 0;
  for (int node = 0; node < count; ++node) {
    // Condition on the parent's selector column, not its flattened index.
    const float* row = scores + (depth * k + column) * k;
    double* next = frontier + node * k;
    float high = row[0];
    for (int j = 1; j < k; ++j) if (row[j] > high) high = row[j];
    double sum = 0.;
    for (int j = 0; j < k; ++j) {
      next[j] = std::exp(double(row[j]) - high);
      sum += next[j];
    }
    for (int j = 0; j < k; ++j) next[j] = mass * (next[j] / sum);

    int winner = 0;
    double second = -1.;
    mass = -1.;
    for (int j = 0; j < (node + 1) * k; ++j) {
      if (frontier[j] > mass) {
        second = mass;
        mass = frontier[j];
        winner = j;
      } else if (frontier[j] > second) {
        second = frontier[j];
      }
    }
    // Leave ties and near ties to NumPy: vector exp and pairwise sums can
    // differ in the last bits. The margin is deliberately wider than FP64
    // rounding over 15 steps. The winner is at least (1/k)^(node+1).
    if (mass - second <= mass * 0x1p-32) return 0;
    frontier[winner] = -1.;
    const int parent = winner / k;
    column = winner % k;
    depth = parent ? out[2 * count + parent - 1] : 0;
    out[node] = ids[depth * k + column];
    out[count + node] = parent;
    out[2 * count + node] = ++depth;
  }
  return 1;
}

extern "C" int hipengine_dflash2_transition_scores(
    const float* h, const int32_t* ids, const float* vals, const int32_t* anchor,
    const uint16_t* a, const uint16_t* b, float* scores, int rows, int rank, int k,
    hipStream_t stream) {
  if (!h || !ids || !vals || !anchor || !a || !b || !scores ||
      rows <= 0 || rank <= 0 || rank > 256 || k <= 0 || k > 16) return hipErrorInvalidValue;
  hipLaunchKernelGGL(dflash2_transition_scores_kernel, dim3(rows), dim3(k * k),
                     0, stream, h, ids, vals, anchor, a, b, scores, rank, k);
  return hipGetLastError();
}

extern "C" int hipengine_dflash2_selector(
    const uint16_t* hidden,
    const uint16_t* hidden_projection,
    const int32_t* cand_ids,
    const float* cand_vals,
    const int32_t* anchor_ids,
    const uint16_t* codebook_a,
    const uint16_t* codebook_b,
    float* h_scratch,
    int32_t* path,
    float* scores,
    int64_t rows,
    int64_t hidden_size,
    int32_t rank,
    int32_t top_k,
    int64_t vocab,
    int64_t threads,
    hipStream_t stream) {
  hipLaunchKernelGGL(dflash2_selector_proj_kernel,
                     dim3(static_cast<unsigned int>(rows), static_cast<unsigned int>(rank)),
                     dim3(32),
                     0, stream,
                     hidden, hidden_projection, h_scratch, rows, hidden_size, rank);
  if (!path) return 0;  // Tree verification scores every predecessor separately.
  hipLaunchKernelGGL(dflash2_selector_walk_kernel,
                     dim3(1), dim3(32), 0, stream,
                     h_scratch, cand_ids, cand_vals, anchor_ids, codebook_a, codebook_b,
                     path, scores, rows, rank, top_k, vocab);
  return 0;
}
