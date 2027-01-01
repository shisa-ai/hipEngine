// The Qwen4Exp GDN recurrence of a prompt, its norms, gates and output stage in one launch, a group per value head.
//
// Ported from gufo 7906f0e (MIT License, Copyright (c) 2026 gufo contributors),
// src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp, GdnPrefillKernel with GdnDecayAndDot, GdnUpdate and
// GdnEpilogueRow; two-row LDS reuse there adapted from mikealanni/gufo f450218743bc (MIT).
//
// hipEngine changes: the state stays in this family's [head][key][value] layout, alpha and beta come from two
// buffers, the output goes out as FP32, FP16 or both, and there are no checkpoints and no 8-bit outputs.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kDim = 128;
constexpr int kWaves = 8;
constexpr int kWindow = 4;  // Tokens staged per LDS slot.
constexpr int kAhead = 2;   // Windows of loads in flight.
constexpr int kRows = 2;    // State rows (value columns) per lane.

// Half of a lane's 32 keys: one row of state, or q or k.
using Keys = __attribute__((__vector_size__(64))) float;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

// Keeps fast-math from folding a value's arithmetic into what follows.
__device__ __forceinline__ float materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

// Lane i receives lane (i ^ offset)'s value: a register move instead of a trip through the LDS crossbar.
__device__ __forceinline__ float xor_lane(float v, int offset) {
  const int x = __builtin_bit_cast(int, v);
  int y;
  switch (offset) {
    case 1: y = __builtin_amdgcn_update_dpp(0, x, 0x161, 0xF, 0xF, false); break;
    case 2: y = __builtin_amdgcn_update_dpp(0, x, 0x162, 0xF, 0xF, false); break;
    case 4: y = __builtin_amdgcn_update_dpp(0, x, 0x164, 0xF, 0xF, false); break;
    case 8: y = __builtin_amdgcn_update_dpp(0, x, 0x168, 0xF, 0xF, false); break;
    default: y = __builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false);
  }
  return __builtin_bit_cast(float, y);
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = materialize(v + xor_lane(v, offset));
  return v;
}

// The compiler pairs only a third of the recurrence's FMAs: a dual issue needs its operands in different register
// banks (number mod 4), which register allocation ignores. These blocks fix the registers instead. They are volatile
// so that the loads of the next token's registers stay behind their last use. Key j of the lane's 32 is v[.Ls0+j] and
// v[.Ls1+j] in the two rows of s, v[.Lk+j] in k and v[.Lq+j] in q; u and p, then the updates, take v60-v63.
#define GDN_REGISTERS \
  ".set .Ls0, 100\n"  \
  ".set .Ls1, 133\n"  \
  ".set .Lk, 66\n"    \
  ".set .Lq, 167\n"

// Per key and row: s *= decay, then u += s * k and p += s * q, one fused chain per sum in key order from a plain
// product. The decays run one key ahead of the sums.
#define GDN_DOT(FIRST)                                    \
  GDN_REGISTERS                                           \
  ".set .Lj, " FIRST                                      \
  "\n"                                                    \
  "v_dual_mul_f32 v[.Ls0+.Lj], %[d], v[.Ls0+.Lj] :: "     \
  "v_dual_mul_f32 v[.Ls1+.Lj], %[d], v[.Ls1+.Lj]\n"       \
  ".rept 16\n"                                            \
  ".if (.Lj & 15) != 15\n"                                \
  "v_dual_mul_f32 v[.Ls0+1+.Lj], %[d], v[.Ls0+1+.Lj] :: " \
  "v_dual_mul_f32 v[.Ls1+1+.Lj], %[d], v[.Ls1+1+.Lj]\n"   \
  ".endif\n"                                              \
  ".if .Lj == 0\n"                                        \
  "v_dual_mul_f32 v60, v[.Ls0+.Lj], v[.Lk+.Lj] :: "       \
  "v_dual_mul_f32 v61, v[.Ls1+.Lj], v[.Lq+.Lj]\n"         \
  "v_dual_mul_f32 v62, v[.Ls1+.Lj], v[.Lk+.Lj] :: "       \
  "v_dual_mul_f32 v63, v[.Ls0+.Lj], v[.Lq+.Lj]\n"         \
  ".else\n"                                               \
  "v_dual_fmac_f32 v60, v[.Ls0+.Lj], v[.Lk+.Lj] :: "      \
  "v_dual_fmac_f32 v61, v[.Ls1+.Lj], v[.Lq+.Lj]\n"        \
  "v_dual_fmac_f32 v62, v[.Ls1+.Lj], v[.Lk+.Lj] :: "      \
  "v_dual_fmac_f32 v63, v[.Ls0+.Lj], v[.Lq+.Lj]\n"        \
  ".endif\n"                                              \
  ".set .Lj, .Lj+1\n"                                     \
  ".endr\n"

// s[r] += update[r] * k. The second row runs two keys apart from the first so that their registers differ in bank and
// parity.
#define GDN_UPDATE(FIRST)                                  \
  GDN_REGISTERS                                            \
  ".set .Lj, " FIRST                                       \
  "\n"                                                     \
  ".rept 16\n"                                             \
  "v_dual_fmac_f32 v[.Ls0+.Lj], v60, v[.Lk+.Lj] :: "       \
  "v_dual_fmac_f32 v[.Ls1+(.Lj^2)], v61, v[.Lk+(.Lj^2)]\n" \
  ".set .Lj, .Lj+1\n"                                      \
  ".endr\n"

// Keys 0-15 (kHalf 0) start u and p, keys 16-31 continue them.
template <int kHalf>
__device__ __forceinline__ void decay_and_dot(
    Keys (&s)[2][2], const Keys& k, const Keys& q, float decay, float (&u)[2], float (&p)[2]) {
  if constexpr (kHalf == 0)
    asm volatile(GDN_DOT("0")
                 : "+{v[100:115]}"(s[0][0]), "+{v[133:148]}"(s[1][0]), "=&{v60}"(u[0]), "=&{v61}"(p[1]),
                   "=&{v62}"(u[1]), "=&{v63}"(p[0])
                 : "{v[66:81]}"(k), "{v[167:182]}"(q), [d] "s"(decay));
  else
    asm volatile(GDN_DOT("16")
                 : "+{v[116:131]}"(s[0][1]), "+{v[149:164]}"(s[1][1]), "+{v60}"(u[0]), "+{v61}"(p[1]),
                   "+{v62}"(u[1]), "+{v63}"(p[0])
                 : "{v[82:97]}"(k), "{v[183:198]}"(q), [d] "s"(decay));
}

template <int kHalf>
__device__ __forceinline__ void apply_update(Keys (&s)[2][2], const Keys& k, const float (&update)[2]) {
  if constexpr (kHalf == 0)
    asm volatile(GDN_UPDATE("0")
                 : "+{v[100:115]}"(s[0][0]), "+{v[133:148]}"(s[1][0])
                 : "{v[66:81]}"(k), "{v60}"(update[0]), "{v61}"(update[1]));
  else
    asm volatile(GDN_UPDATE("16")
                 : "+{v[116:131]}"(s[0][1]), "+{v[149:164]}"(s[1][1])
                 : "{v[82:97]}"(k), "{v60}"(update[0]), "{v61}"(update[1]));
}
#undef GDN_DOT
#undef GDN_UPDATE
#undef GDN_REGISTERS

// Four lanes own the 32-key slices of a value column, eight columns share a wave and each lane carries kRows of them;
// eight waves cover the head's 128. A token's q and k slices are read from LDS once per lane and applied to both.
//
// Windows of four tokens pass through LDS slots; loads run two windows ahead. Waves 0-3 load one token's q and k each
// and reduce their norms and q.k when they commit them; waves 4-7 one token's v and output gate. The finished rows of
// a window wait in LDS for the output stage, which waves 0-3 run after even windows and waves 4-7 after odd ones.
__global__ void __launch_bounds__(kWaves * 32) gdn_heads_prefill_kernel(
    const float* conv, const float* gate, const float* alpha, const float* beta_logits, const float* dt_bias,
    const float* a, const float* norm_weight, float* state, float* out, _Float16* out_half, int n_tokens, int k_heads,
    int v_heads, int half_stride) {
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = kDim / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kPerLane = kDim / 32;
  constexpr int kGateRows = 32;
  static_assert(kRowsPerWave * kWaves == kDim, "the waves cover the head");
  static_assert(2 * kWindow == kWaves, "one wave per token for q and k, and one for v and the gate");
  const int h = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int segment = lane % kLanesPerRow;
  const int kh = h % k_heads;
  const int channels = (2 * k_heads + v_heads) * kDim;
  const int core_width = v_heads * kDim;
  const int last = n_tokens - 1;
  const int n_windows = (n_tokens + kWindow - 1) / kWindow;
  const auto row_of = [&](int r) { return wave * kRowsPerWave + r * (32 / kLanesPerRow) + lane / kLanesPerRow; };

  // q, k and v and three scales per token in two window slots; the raw output rows and the gate in four.
  __shared__ float4 s_qk[2][2][kWindow][kDim / 4];
  __shared__ float4 s_v[2][kWindow][kDim / 4];
  __shared__ float s_norm[2][kWindow][3];
  // The decays and betas of two blocks of 32 tokens. One wave computes a block at once: a softplus is a long
  // dependent chain, and every wave would wait for it at each window's barrier.
  __shared__ float2 s_gate[2 * kGateRows];
  __shared__ __attribute__((aligned(16))) float s_o[4][kWindow][kDim];
  __shared__ float4 s_z[4][kWindow][kDim / 4];

  Keys s[kRows][2];
  float* head_state = state + static_cast<size_t>(h) * kDim * kDim + segment * kKeysPerLane * kDim;
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) s[r][j / 16][j % 16] = head_state[j * kDim + row_of(r)];

  const bool qk_wave = wave < kWindow;
  const int load_token = wave % kWindow;
  const float* src0 = conv + (qk_wave ? kh : 2 * k_heads + h) * kDim + lane * 4;
  const float* src1 = qk_wave ? src0 + k_heads * kDim : gate + h * kDim + lane * 4;
  const size_t stride1 = qk_wave ? channels : core_width;
  const float a_h = a[h];
  const float dt_h = dt_bias[h];
  // A token's 32 float4 are stored [i][segment] so that the four segments of a row's lanes read adjacent chunks.
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  struct Window {
    float4 x0;
    float4 x1;
  };
  Window r0;
  Window r1;
  // Past the last token the rows are clamped to it and never used.
  const auto load_window = [&](int w, Window& r) {
    const auto t = static_cast<size_t>(min(w * kWindow + load_token, last));
    r.x0 = *reinterpret_cast<const float4*>(src0 + t * channels);
    r.x1 = *reinterpret_cast<const float4*>(src1 + t * stride1);
  };
  const auto commit_window = [&](const Window& r, int w) {
    const int lds = w & 1;
    if (qk_wave) {
      const float4 q4 = r.x0;
      const float4 k4 = r.x1;
      s_qk[lds][0][load_token][qk_slot] = q4;
      s_qk[lds][1][load_token][qk_slot] = k4;
      const auto dot4 = [](float4 x, float4 y) {
        return materialize(
            __builtin_fmaf(x.w, y.w, __builtin_fmaf(x.z, y.z, __builtin_fmaf(x.y, y.y, x.x * y.x))));
      };
      const float qs = wave_sum(dot4(q4, q4));
      const float ks = wave_sum(dot4(k4, k4));
      const float kq = wave_sum(dot4(k4, q4));
      if (lane == 0) {
        s_norm[lds][load_token][0] = rsqrtf(ks + 1.0e-6f);
        s_norm[lds][load_token][1] = rsqrtf(qs + 1.0e-6f) * rsqrtf(static_cast<float>(kDim));
        s_norm[lds][load_token][2] = kq;
      }
    } else {
      s_v[lds][load_token][lane] = r.x0;
      s_z[w & 3][load_token][lane] = r.x1;
    }
  };
  // Alpha and beta of the lane's token in the next 32, loaded that far ahead.
  const bool gate_wave = wave == kWaves - 1;
  float2 gate_row = make_float2(0.0f, 0.0f);
  const auto load_gates = [&](int block) {
    const size_t at = static_cast<size_t>(min(block * kGateRows + lane, last)) * v_heads + h;
    gate_row = make_float2(alpha[at], beta_logits[at]);
  };
  const auto commit_gates = [&](int block) {
    // Opaque here, or every wave computes the gates.
    float2 row = gate_row;
    asm volatile("" : "+v"(row.x), "+v"(row.y));
    s_gate[(block & 1) * kGateRows + lane] =
        make_float2(__expf(a_h * softplus(row.x + dt_h)), sigmoid(row.y));
  };

  const int output_group = wave / kWindow;
  float nw[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) nw[r] = norm_weight[r * 32 + lane];
  const auto output = [&](int w) {
    const int slot = w & 3;
    const int t = w * kWindow + load_token;
    if (t >= n_tokens) return;
    const auto* z = reinterpret_cast<const float*>(s_z[slot][load_token]);
    float v[kPerLane];
    float zv[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      v[r] = s_o[slot][load_token][r * 32 + lane];
      zv[r] = z[r * 32 + lane];
    }
    float ss = v[0] * v[0];
#pragma unroll
    for (int r = 1; r < kPerLane; ++r) ss = __builtin_fmaf(v[r], v[r], ss);
    const float total = wave_sum(materialize(ss));
    const float scale = rsqrtf(__builtin_fmaf(total, 1.0f / static_cast<float>(kDim), 1.0e-6f));
    const size_t base = static_cast<size_t>(t) * core_width + h * kDim + lane;
    const size_t half_base = static_cast<size_t>(t) * half_stride + h * kDim + lane;
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      const float value = materialize(materialize(materialize(v[r] * scale) * nw[r]) * sigmoid(zv[r]));
      if (out != nullptr) out[base + r * 32] = value;
      if (out_half != nullptr) out_half[half_base + r * 32] = static_cast<_Float16>(value);
    }
  };
  // Only LDS needs ordering at the window barriers; __syncthreads would also drain the loads still in flight.
  const auto lds_barrier = [] {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
  };

  load_window(0, r0);
  load_window(1, r1);
  commit_window(r0, 0);
  if (gate_wave) {
    load_gates(0);
    commit_gates(0);
    load_gates(1);
  }
  lds_barrier();
  // A token's operands load while the token before it still computes, each block of registers as soon as its last use
  // has passed.
  Keys kv[2];
  Keys qv[2];
  float norm[3];
  float2 gates;
  float v[kRows];
  const auto fetch_keys = [&](int t, int which, int half, Keys& keys) {
    const float4* from = &s_qk[(t / kWindow) & 1][which][t % kWindow][(half * 4 * kLanesPerRow) + segment];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 x = from[i * kLanesPerRow];
      keys[4 * i] = x.x;
      keys[4 * i + 1] = x.y;
      keys[4 * i + 2] = x.z;
      keys[4 * i + 3] = x.w;
    }
  };
  const auto fetch_token = [&](int t) {
    const int lds = (t / kWindow) & 1;
#pragma unroll
    for (int i = 0; i < 3; ++i) norm[i] = s_norm[lds][t % kWindow][i];
    gates = s_gate[t % (2 * kGateRows)];
#pragma unroll
    for (int r = 0; r < kRows; ++r) v[r] = reinterpret_cast<const float*>(s_v[lds][t % kWindow])[row_of(r)];
  };
  const auto step = [&](int t) {
    if (t >= n_tokens) return;
    float u[kRows];
    float p[kRows];
    // The same in the whole wave, so a scalar operand.
    const float decay =
        __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, gates.x)));
    decay_and_dot<0>(s, kv[0], qv[0], decay, u, p);
    fetch_keys(t + 1, 0, 0, qv[0]);
    decay_and_dot<1>(s, kv[1], qv[1], decay, u, p);
    fetch_keys(t + 1, 0, 1, qv[1]);
    const float inv_k = norm[0];
    const float q_scale = norm[1];
    const float kq = norm[2];
    const float beta = gates.y;
    float update[kRows];
    float o[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      u[r] = u[r] + xor_lane(u[r], 1);
      p[r] = p[r] + xor_lane(p[r], 1);
      u[r] = u[r] + xor_lane(u[r], 2);
      p[r] = p[r] + xor_lane(p[r], 2);
      // The barrier keeps fast-math from folding beta * inv_k across the two products.
      const float delta = materialize(__builtin_fmaf(-u[r], inv_k, v[r]) * beta);
      update[r] = delta * inv_k;
      o[r] = __builtin_fmaf(kq, update[r], p[r]) * q_scale;
    }
    fetch_token(t + 1);
    apply_update<0>(s, kv[0], update);
    fetch_keys(t + 1, 1, 0, kv[0]);
    apply_update<1>(s, kv[1], update);
    fetch_keys(t + 1, 1, 1, kv[1]);
    // The row's four lanes hold the same value and store it together.
#pragma unroll
    for (int r = 0; r < kRows; ++r) s_o[(t / kWindow) & 3][t % kWindow][row_of(r)] = o[r];
  };
  // `cur` held window w (committed already) and takes window w + 2; `next` holds window w + 1, committed before this
  // window's last token, which fetches its first one. The slot it takes was last read by the previous window's last
  // fetch, before that window's barrier. A window's rows are complete at the next window's barrier; the output stage
  // then reads them and their gate, two of the four slots ahead of the writers.
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows) return;
    load_window(w + kAhead, cur);
#pragma unroll 1
    for (int tl = 0; tl < kWindow; ++tl) {
      if (tl == kWindow - 1) {
        if (w + 1 < n_windows) commit_window(next, w + 1);
        if (gate_wave && (w + 1) % (kGateRows / kWindow) == 0 && w + 1 < n_windows) {
          const int block = (w + 1) / (kGateRows / kWindow);
          commit_gates(block);
          load_gates(block + 1);
        }
        lds_barrier();
        if (w > 0 && output_group == ((w - 1) & 1)) output(w - 1);
      }
      step(w * kWindow + tl);
    }
  };
  fetch_token(0);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    fetch_keys(0, 0, half, qv[half]);
    fetch_keys(0, 1, half, kv[half]);
  }
  for (int w = 0; w < n_windows; w += kAhead) {
    window(w, r0, r1);
    window(w + 1, r1, r0);
  }
  lds_barrier();
  if (output_group == ((n_windows - 1) & 1)) output(n_windows - 1);
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) head_state[j * kDim + row_of(r)] = s[r][j / 16][j % 16];
}

}  // namespace

extern "C" int hipengine_qwen4_exp_gdn_heads_prefill(
    const void* conv, const void* gate, const void* alpha, const void* beta_logits, const void* dt_bias,
    const void* a, const void* norm_weight, void* state, void* out, void* out_half, int tokens, int k_heads,
    int v_heads, int half_stride, hipStream_t stream) {
  if (!conv || !gate || !alpha || !beta_logits || !dt_bias || !a || !norm_weight || !state || (!out && !out_half) ||
      tokens < 1 || k_heads < 1 || v_heads < 1 || (out_half && half_stride < v_heads * kDim) || (reinterpret_cast<uintptr_t>(conv) & 15) ||
      (reinterpret_cast<uintptr_t>(gate) & 15))
    return hipErrorInvalidValue;
  gdn_heads_prefill_kernel<<<v_heads, kWaves * 32, 0, stream>>>(
      static_cast<const float*>(conv), static_cast<const float*>(gate), static_cast<const float*>(alpha),
      static_cast<const float*>(beta_logits), static_cast<const float*>(dt_bias), static_cast<const float*>(a),
      static_cast<const float*>(norm_weight), static_cast<float*>(state), static_cast<float*>(out),
      static_cast<_Float16*>(out_half), tokens, k_heads, v_heads, half_stride);
  return hipGetLastError();
}
