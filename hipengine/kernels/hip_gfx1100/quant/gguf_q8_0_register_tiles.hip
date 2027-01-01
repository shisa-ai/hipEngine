// Products of 40 rows and more with raw GGUF Q8_0 matrices, from FP16 rows to FP32 or BF16, for prompts.
//
// Ported from gufo 7906f0e (MIT License, Copyright (c) 2026 gufo contributors), src/families/qwen/qwen4exp_engine/rocm:
// RegWGemmKernel of kernels_regw_gemm.hip.cpp with kernels_regw.hip.hpp and kernels_tile_order.hip.hpp,
// SsmConvBoundaryKernel of kernels_ssm_boundary.hip.hpp, and DenseF16GEMMKernel of kernels_gemm.hip.cpp.
//
// hipEngine changes: Q8_0 weights only; the convolution's history is this engine's [channel][4] state, of which the
// last three are read, so the raw rows of the last four tokens are kept; no checkpoints and no attention output;
// BF16 output, and rows that come scaled by a power of two because they would not fit FP16.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kTileTokens = 128;
constexpr int kBlockBytes = 34;  // A half scale, then 32 signed codes.

using v16h = __attribute__((__vector_size__(32))) _Float16;
using v8f = __attribute__((__vector_size__(32))) float;
using half2_t = _Float16 __attribute__((ext_vector_type(2)));
using Words2 = uint32_t __attribute__((ext_vector_type(2)));
using Words4 = uint32_t __attribute__((ext_vector_type(4)));
using Words8 = uint32_t __attribute__((__vector_size__(32)));

__device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// For waves that exchange data through LDS only: __syncthreads would also wait for every load still in flight.
__device__ __forceinline__ __attribute__((convergent)) void sync_lds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// Lane i receives lane (i ^ 16)'s value. Every lane is active; saying that inactive ones are fetched tells the
// compiler that the old value is never read.
__device__ __forceinline__ uint32_t swap_halves(uint32_t v) {
  return static_cast<uint32_t>(
      __builtin_amdgcn_permlanex16(0, static_cast<int>(v), 0x76543210, 0xfedcba98, true, false));
}

__device__ __forceinline__ v16h swap_halves(v16h v) {
  Words8 u = __builtin_bit_cast(Words8, v);
#pragma unroll
  for (int i = 0; i < 8; ++i) u[i] = swap_halves(u[i]);
  return __builtin_bit_cast(v16h, u);
}

// Four signed codes to halves: 1024 + (q + 128) as F16 bits, less 1152, times the block's scale.
__device__ __forceinline__ void codes_to_halves(uint32_t codes, half2_t scale, uint32_t& lo, uint32_t& hi) {
  constexpr uint32_t kMagic = 0x64646464u;
  const half2_t offset = {-1152.0f, -1152.0f};
  codes ^= 0x80808080u;
  const uint32_t p0 = __builtin_amdgcn_perm(codes, kMagic, 0x01050004u);
  const uint32_t p1 = __builtin_amdgcn_perm(codes, kMagic, 0x03070206u);
  lo = __builtin_bit_cast(uint32_t, static_cast<half2_t>((__builtin_bit_cast(half2_t, p0) + offset) * scale));
  hi = __builtin_bit_cast(uint32_t, static_cast<half2_t>((__builtin_bit_cast(half2_t, p1) + offset) * scale));
}

__device__ __forceinline__ half2_t scale_of(uint32_t bits) {
  const _Float16 d = __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits));
  return half2_t{d, d};
}

// A base that is the same in the whole wave, in scalar registers, for loads and stores at a lane's 32-bit byte
// offset: the address the instruction adds itself. The offset is a variable of the caller, made opaque in place.
class UniformBase {
 public:
  __device__ __forceinline__ explicit UniformBase(const void* p) : p_((Global*)p) {
    Words2 v = __builtin_bit_cast(Words2, p_);
    v.x = __builtin_amdgcn_readfirstlane(v.x);
    v.y = __builtin_amdgcn_readfirstlane(v.y);
    p_ = __builtin_bit_cast(Global*, v);
  }
  template <typename T>
  __device__ __forceinline__ void store(unsigned& offset, T v) const {
    asm("" : "+v"(offset));
    *(__attribute__((address_space(1))) T*)(p_ + offset) = v;
  }
  template <typename T>
  __device__ __forceinline__ T load(unsigned& offset, int imm = 0) const {
    using Packed __attribute__((aligned(1))) = T;
    asm("" : "+v"(offset));
    return *(const __attribute__((address_space(1))) Packed*)(p_ + offset + imm);
  }

 private:
  using Global = const __attribute__((address_space(1))) uint8_t;
  Global* p_;
};

// Order of the tiles (grid.x token tiles, grid.y row tiles): token tiles go in groups, and each group sweeps every row
// tile before the next one starts, so its activations stay in the caches while the weights stream past.
struct Tile {
  unsigned token_tile;   // Of the whole product.
  unsigned group_tile;   // Within its group.
  unsigned row_tile;
  unsigned group_width;  // Token tiles in this group.
};

__host__ unsigned group_tokens(int rows, int m, int k) {
  if (static_cast<size_t>(m) * (k / 32) * kBlockBytes <= (size_t{8} << 20)) return 256u;
  return rows >= 4096 ? 1024u : 4096u;
}

__device__ __forceinline__ Tile tile_of(unsigned tokens) {
  const unsigned group_tiles = max(1u, tokens / kTileTokens);
  const unsigned per_group = group_tiles * gridDim.y;
  const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned group = linear / per_group;
  const unsigned first = group * group_tiles;
  const unsigned width = min(group_tiles, gridDim.x - first);
  const unsigned rest = linear - group * per_group;
  return {first + rest % width, rest % width, rest / width, width};
}

__device__ __forceinline__ uint16_t to_bf16(float x) {
  const uint32_t u = __builtin_bit_cast(uint32_t, x);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ void convert(float from, float& to) { to = from; }
__device__ __forceinline__ void convert(float from, uint16_t& to) { to = to_bf16(from); }

struct Product {
  const uint8_t* w;
  const _Float16* x;  // [rows][x_stride], of which k count.
  void* y;            // [rows][m], FP32 or BF16.
  int rows;
  int m;              // A multiple of 256.
  int k;              // A multiple of 64.
  int x_stride;       // Halves from one row of x to the next.
  unsigned row_group;  // Row tiles of a token tile that run back to back.
  unsigned group_tokens;
  // With a convolution: its taps [m][4] and output [rows][m]. y then gets only the rows that are read again.
  const float* taps;
  float* convolved;
  const float* scales;  // What each row of x was divided by, or null.
};

// The four-tap convolution of one channel with its SiLU, in one fixed order.
__device__ __forceinline__ float convolve(float4 w, float x0, float x1, float x2, float x3) {
  float acc = __builtin_fmaf(w.x, x0, w.y * x1);
  acc = __builtin_fmaf(w.z, x2, acc);
  acc = __builtin_fmaf(w.w, x3, acc);
  return acc * (1.0f / (1.0f + __expf(-acc)));
}

// The compiler promotes small plain arrays of fragments to one wide vector; a struct each keeps them in registers.
struct Fragment {
  v16h v;
};

struct Block {  // 32 values of a weight row as stored.
  Words4 q[2];
  uint32_t d;
};

// f(i) for the rows i of [first, last) in a fragment's sixteen: one test for all where all are.
template <typename F>
__device__ __forceinline__ void fragment_tokens(int fragment, int first, int last, F f) {
  if (16 * fragment >= first && 16 * fragment + 16 <= last) {
#pragma unroll
    for (int i = 0; i < 16; ++i) f(i);
    return;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (16 * fragment + i >= first && 16 * fragment + i < last) f(i);
}

template <int NA>
__device__ __forceinline__ void convolve_tile(const Product& g, v8f (&acc)[NA][2], int t0, int count,
                                              unsigned channel, int half) {
  // Swap the half-waves of each fragment pair, so that every lane holds the 16 token rows of its own channel in order.
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    float r[16];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float own = acc[f][0][e], sent = acc[f][1][e];
      const float other = __builtin_bit_cast(float, swap_halves(__builtin_bit_cast(uint32_t, sent)));
      r[2 * e] = half != 0 ? other : own;
      r[2 * e + 1] = half != 0 ? own : other;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      asm("" : "+v"(r[i]));  // One fragment's temporaries at a time.
      acc[f][i / 8][i % 8] = r[i];
    }
  }
  const auto row_of = [&](float* base, int t) {
    return UniformBase(base + static_cast<size_t>(t0 + t) * g.m);
  };
  unsigned offset = channel * sizeof(float);
  // The raw rows that another tile's first rows or the next piece read.
  const int tail = min(count, g.rows - 4 - t0);
#pragma unroll
  for (int t = 0; t < 16 * NA; ++t) {
    if (t < count && (t < 3 || t >= kTileTokens - 3 || t >= tail)) {
      const float raw = acc[t / 16][t % 16 / 8][t % 8];
      row_of(static_cast<float*>(g.y), t).store(offset, raw);
    }
  }
  const float4 w = *reinterpret_cast<const float4*>(g.taps + channel * 4);
  float h[3] = {};
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    asm volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
    float x[19];
#pragma unroll
    for (int i = 0; i < 19; ++i) x[i] = i < 3 ? h[i % 3] : acc[f][(i - 3) / 8 % 2][(i - 3) % 8];
#pragma unroll
    for (int i = 0; i < 3; ++i) h[i] = x[16 + i];
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = convolve(w, x[i], x[i + 1], x[i + 2], x[i + 3]);
      asm("" : "+v"(v[i]));
    }
    fragment_tokens(f, 3, count, [&](int i) { row_of(g.convolved, 16 * f + i).store(offset, v[i]); });
  }
}

// Tiles of 128 tokens by 256 rows with the weights in registers. An F16 WMMA computes the even token rows in lanes
// 0-15 and the odd ones in lanes 16-31, each half from its own copy of the weight fragment, and reads an activation
// row from one lane only. So the half-waves decode different weight rows, a lane its own one, and each fragment serves
// two products: as decoded (acc[f][0]: the lane's own row) and with the half-waves exchanged (acc[f][1]: lane ^ 16's).
// Weight blocks load straight from memory one block ahead; activations are staged in LDS per 64 values, double
// buffered. Every output is one F32 chain of K16 products in K order over weights rounded once to F16.
template <int NA, bool kConvolve, class Out>
__device__ __forceinline__ void register_tile(const Product& g, int t0, int r0, int count, uint4* lds) {
  constexpr int kStage = 64;
  constexpr int kChunks = kStage / 8;  // 16-byte chunks per token.
  constexpr int kUnits = kTileTokens * kChunks / kThreads;
  const int tid = threadIdx.x, lane = tid % 32;
  const int sub = lane & 15, half = lane >> 4;
  const int blocks = g.k / 32;
  const int stages = blocks / 2;
  const unsigned channel = r0 + tid;

  unsigned x_offset[kUnits];
  int x_slot[kUnits];
#pragma unroll
  for (int p = 0; p < kUnits; ++p) {
    const int unit = tid + p * kThreads;
    const int token = unit / kChunks, chunk = unit % kChunks;
    x_offset[p] = static_cast<unsigned>(((t0 + min(token, count - 1)) * static_cast<size_t>(g.x_stride) + chunk * 8) * 2);
    // Neighbouring tokens' chunks are permuted across the LDS banks.
    x_slot[p] = token * kChunks + (chunk ^ (token & 7));
  }
  Words4 xv[kUnits];
  const auto load_x = [&](int stage) {
    const UniformBase base(g.x + static_cast<size_t>(min(stage, stages - 1)) * kStage);
#pragma unroll
    for (int p = 0; p < kUnits; ++p) xv[p] = base.load<Words4>(x_offset[p]);
  };
  const auto stage_x = [&](int buffer) {
#pragma unroll
    for (int p = 0; p < kUnits; ++p)
      *reinterpret_cast<Words4*>(&lds[buffer * kTileTokens * kChunks + x_slot[p]]) = xv[p];
  };

  v8f acc[NA][2];
#pragma unroll
  for (int f = 0; f < NA; ++f)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[f][j] = v8f{};

  unsigned w_offset = channel * static_cast<unsigned>(blocks) * kBlockBytes;
  const auto load_w = [&](int kb, Block& b) {
    // Clamped to the row: a prefetch past the end is not used.
    const UniformBase p(g.w + static_cast<size_t>(min(kb, blocks - 1)) * kBlockBytes);
    b.d = p.load<uint16_t>(w_offset);
    b.q[0] = p.load<Words4>(w_offset, 2);
    b.q[1] = p.load<Words4>(w_offset, 18);
  };
  const auto multiply = [&](int buffer, int kb, const Block& block) {
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      // Opaque: this step's decode and loads stay behind the previous step's products.
#pragma unroll
      for (int f = 0; f < NA; ++f) asm volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
      Fragment own, other;
      Words8 r;
      Words4 q = block.q[part];
      asm volatile("" : "+v"(q));
      const half2_t scale = scale_of(block.d);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t lo, hi;
        codes_to_halves(q[i], scale, lo, hi);
        r[2 * i] = lo;
        r[2 * i + 1] = hi;
      }
      own.v = __builtin_bit_cast(v16h, r);
      other.v = swap_halves(own.v);
      const int chunk = kb * 4 + part * 2;
      const int first = sub * kChunks + (chunk ^ (sub & 7));
      const int second = sub * kChunks + ((chunk + 1) ^ (sub & 7));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        const uint4* tokens = lds + (buffer * kTileTokens + 16 * f) * kChunks;
        Words4 v[2];
        v[0] = *reinterpret_cast<const Words4*>(tokens + first);
        v[1] = *reinterpret_cast<const Words4*>(tokens + second);
        Fragment a;
        __builtin_memcpy(&a.v, v, 32);
        acc[f][0] = wmma(a.v, own.v, acc[f][0]);
        acc[f][1] = wmma(a.v, other.v, acc[f][1]);
      }
    }
  };

  Block block0, block1;
  load_w(0, block0);
  load_w(1, block1);
  load_x(0);
  stage_x(0);
  sync_lds();
  for (int stage = 0; stage < stages; ++stage) {
    load_x(stage + 1);
    multiply(stage & 1, 0, block0);
    load_w(2 * stage + 2, block0);
    multiply(stage & 1, 1, block1);
    load_w(2 * stage + 3, block1);
    stage_x((stage + 1) & 1);
    sync_lds();
  }

  if constexpr (kConvolve) {
    convolve_tile<NA>(g, acc, t0, count, channel, half);
  } else {
    float scale[NA * 8];
#pragma unroll
    for (int i = 0; i < NA * 8; ++i)
      scale[i] = g.scales != nullptr ? g.scales[t0 + min(2 * i + half, count - 1)] : 1.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      unsigned offset = static_cast<unsigned>((half * g.m + (channel ^ (16u * j))) * sizeof(Out));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        asm volatile("" : "+v"(acc[f][j]));
        const bool whole = 16 * f + 16 <= count;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const UniformBase out(static_cast<Out*>(g.y) + static_cast<size_t>(t0 + 16 * f + 2 * e) * g.m);
          Out value;
          convert(g.scales != nullptr ? acc[f][j][e] * scale[8 * f + e] : acc[f][j][e], value);
          if (whole || 16 * f + 2 * e + half < count) out.store(offset, value);
        }
      }
    }
  }
}

// At least six waves per SIMD: three groups of eight per WGP on gfx1151's 1,536 registers (at most 240 a wave).
// Without the limit the compiler takes all 256, and one group fewer fits.
template <bool kConvolve, class Out>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(6))) void
gguf_q8_0_register_tiles_kernel(Product g) {
  __shared__ __attribute__((aligned(16))) uint4 s_lds[2 * kTileTokens * 8];
  const Tile tile = tile_of(g.group_tokens);
  const unsigned rows = g.row_group;
  const unsigned within = (tile.row_tile % rows) * tile.group_width + tile.group_tile;
  const int r0 = static_cast<int>(tile.row_tile / rows * rows + within % rows) * kThreads;
  const int t0 = static_cast<int>(tile.token_tile - tile.group_tile + within / rows) * kTileTokens;
  const int count = min(kTileTokens, g.rows - t0);
  if (count > 64)
    register_tile<8, kConvolve, Out>(g, t0, r0, count, s_lds);
  else if (count > 32)
    register_tile<4, kConvolve, Out>(g, t0, r0, count, s_lds);
  else
    register_tile<2, kConvolve, Out>(g, t0, r0, count, s_lds);
}

// The first three convolved rows of every tile: they need another tile's inputs or the history.
__global__ void convolution_edges_kernel(const float* raw, const float* taps, const float* history, float* out,
                                         int rows, int channels) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t0 = blockIdx.y * kTileTokens;
  if (c >= channels) return;
  const float4 w = *reinterpret_cast<const float4*>(taps + c * 4);
  float v[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int from = t0 - 3 + j;
    v[j] = from < 0 ? history[c * 4 + 4 + from]
                    : (from < rows ? raw[static_cast<size_t>(from) * channels + c] : 0.0f);
  }
#pragma unroll
  for (int z = 0; z < 3; ++z)
    if (t0 + z < rows)
      out[static_cast<size_t>(t0 + z) * channels + c] = convolve(w, v[z], v[z + 1], v[z + 2], v[z + 3]);
}

// The last four raw rows, for the next piece.
__global__ void convolution_history_kernel(const float* raw, float* history, int rows, int channels) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const float* from = raw + static_cast<size_t>(rows - 4) * channels + c;
  *reinterpret_cast<float4*>(history + c * 4) =
      make_float4(from[0], from[channels], from[2 * channels], from[3 * channels]);
}

// Tiles of 128 tokens by 256 rows with weights and activations staged in LDS, for wider K than the register tiles:
// there a group's rows span so much memory that three groups per WGP outrun the address translation.
template <class Out>
__global__ __launch_bounds__(kThreads) void gguf_q8_0_staged_tiles_kernel(
    const uint8_t* __restrict__ w, const _Float16* __restrict__ x, Out* __restrict__ y, int rows, int m, int k,
    int x_stride, unsigned tokens, const float* __restrict__ scales) {
  constexpr int BM = 256, BN = kTileTokens;
  constexpr int BK = 1;          // Blocks of 32 per stage.
  constexpr int WM = 4, WN = 2;  // Row groups times token groups of the waves.
  static_assert(WM * WN == 8 && BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kWaveRowTiles = BM / 16 / WM;
  constexpr int kWaveTokTiles = BN / 16 / WN;
  constexpr int kAUnits = BM * BK, kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256, kBPer = (kBUnits + 255) / 256;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[BK * (BM + BN) * 4];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + BK * BM * 4);
  // The chunks of nearby rows are permuted so that a fragment read covers all bank groups.
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };
  const int blocks = k / 32;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int sub = lane & 15, half = lane >> 4;
  const int wave_row = wave / WN, wave_tok = wave % WN;
  const Tile tile = tile_of(tokens);
  const int r0 = tile.row_tile * BM;
  const int t0 = tile.token_tile * BN;

  const uint8_t* a_ptr[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p)
    a_ptr[p] = w + static_cast<size_t>(r0 + (p * 256 + tid) / BK) * blocks * kBlockBytes;
  const _Float16* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int index = p * 256 + tid;
    const int t = t0 + index / BK;
    b_ptr[p] = index < kBUnits && t < rows ? x + static_cast<size_t>(t) * x_stride : nullptr;
  }
  Words4 a_codes[kAPer][2];
  uint32_t a_d[kAPer];
  Words4 b_data[kBPer][4];
  const auto fetch = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const uint8_t* block = a_ptr[p] + static_cast<size_t>(kb0 + (p * 256 + tid) % BK) * kBlockBytes;
      a_d[p] = *reinterpret_cast<const uint16_t*>(block);
      __builtin_memcpy(&a_codes[p][0], block + 2, 16);
      __builtin_memcpy(&a_codes[p][1], block + 18, 16);
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (p * 256 + tid) % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        b_data[p][c] = b_ptr[p] != nullptr
            ? reinterpret_cast<const Words4*>(b_ptr[p] + kb * 32)[c] : Words4{0u, 0u, 0u, 0u};
    }
  };
  const auto commit = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int index = p * 256 + tid;
      const int row = index / BK;
      const half2_t scale = scale_of(a_d[p]);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t v[4];
        codes_to_halves(a_codes[p][c / 2][2 * (c % 2)], scale, v[0], v[1]);
        codes_to_halves(a_codes[p][c / 2][2 * (c % 2) + 1], scale, v[2], v[3]);
        s_a[index % BK][row][swizzle(row, c)] = make_uint4(v[0], v[1], v[2], v[3]);
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int index = p * 256 + tid;
      if (index >= kBUnits) break;
      const int t = index / BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) s_b[index % BK][t][swizzle(t, c)] = __builtin_bit_cast(uint4, b_data[p][c]);
    }
  };
  v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) acc[i][j] = v8f{};
  fetch(0);
  for (int kb0 = 0; kb0 < blocks; kb0 += BK) {
    commit();
    __syncthreads();
    if (kb0 + BK < blocks) fetch(kb0 + BK);
    // Keeps the next stage's loads ahead of the matrix work: scheduled freely, the compiler sinks them below it.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles], a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (wave_row * kWaveRowTiles + i) * 16 + sub;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) c[q] = s_a[kb][row][swizzle(row, q)];
        __builtin_memcpy(&a_lo[i], &c[0], 32);
        __builtin_memcpy(&a_hi[i], &c[2], 32);
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (wave_tok * kWaveTokTiles + j) * 16 + sub;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) c[q] = s_b[kb][t][swizzle(t, q)];
        v16h b_lo, b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = wmma(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = wmma(a_hi[i], b_hi, acc[i][j]);
        }
      }
    }
    __syncthreads();
  }
  // acc[i][j][e] of lane l is weight row 2 e + l / 16 of its tile and token row l % 16. Transposed through LDS two row
  // tiles at a time, so that a wave stores 32 neighbouring outputs of one token: a whole line of 128 bytes.
  static_assert(kWaveRowTiles % 2 == 0);
  constexpr int kStride = 36;  // Four floats of padding against bank conflicts.
  static_assert(8 * 16 * kStride * sizeof(float) <= sizeof(s_lds));
  float* staged = reinterpret_cast<float*>(s_lds) + wave * 16 * kStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        staged[sub * kStride + 2 * e + half] = acc[i][j][e];
        staged[sub * kStride + 16 + 2 * e + half] = acc[i + 1][j][e];
      }
      sync_lds();
      const int t = t0 + (wave_tok * kWaveTokTiles + j) * 16;
      const int row = r0 + (wave_row * kWaveRowTiles + i) * 16 + lane;
      float scale[16];
#pragma unroll
      for (int z = 0; z < 16; ++z) scale[z] = scales != nullptr ? scales[min(t + z, rows - 1)] : 1.0f;
#pragma unroll
      for (int z = 0; z < 16; ++z) {
        const float value = staged[z * kStride + lane];
        if (t + z < rows)
          convert(scales != nullptr ? value * scale[z] : value, y[static_cast<size_t>(t + z) * m + row]);
      }
      sync_lds();
    }
  }
}

// Rows of BF16 to FP16, `stride` halves apart. A row whose largest value would not fit is divided by a power of two,
// which its `scales` entry keeps: 1 for nearly all.
__global__ __launch_bounds__(128) void bf16_rows_to_f16_kernel(
    const uint16_t* __restrict__ x, _Float16* __restrict__ out, float* __restrict__ scales, int k, int stride) {
  __shared__ float s_largest[4];
  const int tid = threadIdx.x, lane = tid % 32;
  const uint16_t* from = x + static_cast<size_t>(blockIdx.x) * k;
  _Float16* to = out + static_cast<size_t>(blockIdx.x) * stride;
  uint32_t largest = 0;  // The order of positive floats is that of their bits.
  for (int i = tid * 8; i < k; i += 128 * 8) {
    const Words4 v = *reinterpret_cast<const Words4*>(from + i);
#pragma unroll
    for (int j = 0; j < 4; ++j) largest = max(largest, max(v[j] & 0x7FFF0000u, (v[j] << 16) & 0x7FFF0000u));
  }
  float most = __builtin_bit_cast(float, largest);
#pragma unroll
  for (int step = 16; step; step >>= 1) most = fmaxf(most, __shfl_down(most, step));
  if (lane == 0) s_largest[tid / 32] = most;
  __syncthreads();
  most = fmaxf(fmaxf(s_largest[0], s_largest[1]), fmaxf(s_largest[2], s_largest[3]));
  const float scale = most <= 65504.0f || !(most < INFINITY) ? 1.0f : exp2f(ceilf(log2f(most / 65504.0f)));
  if (tid == 0) scales[blockIdx.x] = scale;
  const float inverse = 1.0f / scale;
  for (int i = tid * 8; i < k; i += 128 * 8) {
    const Words4 v = *reinterpret_cast<const Words4*>(from + i);
    Words4 r;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      r[j] = __builtin_bit_cast(uint32_t, half2_t{
          static_cast<_Float16>(__builtin_bit_cast(float, v[j] << 16) * inverse),
          static_cast<_Float16>(__builtin_bit_cast(float, v[j] & 0xFFFF0000u) * inverse)});
    *reinterpret_cast<Words4*>(to + i) = r;
  }
}

bool valid(const void* x, const void* w, const void* y, int rows, int m, int k, int x_stride) {
  return x && w && y && rows > 0 && m > 0 && m % 256 == 0 && k > 0 && k % 64 == 0 && x_stride >= k && x_stride % 8 == 0 &&
         (reinterpret_cast<uintptr_t>(x) & 15) == 0;
}

}  // namespace

extern "C" int hipengine_bf16_rows_to_f16(const void* x, void* out, void* scales, int rows, int k, int stride,
                                          hipStream_t stream) {
  if (!x || !out || !scales || rows <= 0 || k <= 0 || k % 8 || stride < k || stride % 8 ||
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15))
    return hipErrorInvalidValue;
  bf16_rows_to_f16_kernel<<<rows, 128, 0, stream>>>(
      static_cast<const uint16_t*>(x), static_cast<_Float16*>(out), static_cast<float*>(scales), k, stride);
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_register_tiles(const void* x, const void* w, void* y, int rows, int k, int m,
                                                  int x_stride, int bf16, const void* scales, hipStream_t stream) {
  // An offset of 32 bits reaches every row's first block.
  if (!valid(x, w, y, rows, m, k, x_stride) || static_cast<size_t>(m) * (k / 32) * kBlockBytes >> 32 ||
      static_cast<size_t>(rows) * x_stride * 2 >> 32)
    return hipErrorInvalidValue;
  const Product g{static_cast<const uint8_t*>(w), static_cast<const _Float16*>(x), y, rows, m, k, x_stride,
                  m % 512 == 0 ? 2u : 1u, group_tokens(rows, m, k), nullptr, nullptr, static_cast<const float*>(scales)};
  const dim3 grid((rows + kTileTokens - 1) / kTileTokens, m / 256);
  if (bf16)
    gguf_q8_0_register_tiles_kernel<false, uint16_t><<<grid, kThreads, 0, stream>>>(g);
  else
    gguf_q8_0_register_tiles_kernel<false, float><<<grid, kThreads, 0, stream>>>(g);
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_register_tiles_convolve(
    const void* x, const void* w, const void* taps, void* history, void* raw, void* convolved, int rows, int k,
    int m, int x_stride, hipStream_t stream) {
  if (!valid(x, w, raw, rows, m, k, x_stride) || rows < 4 || !taps || !history || !convolved ||
      ((reinterpret_cast<uintptr_t>(taps) | reinterpret_cast<uintptr_t>(history)) & 15) || static_cast<size_t>(m) * (k / 32) * kBlockBytes >> 32 ||
      static_cast<size_t>(rows) * x_stride * 2 >> 32)
    return hipErrorInvalidValue;
  const Product g{static_cast<const uint8_t*>(w), static_cast<const _Float16*>(x), raw, rows, m,
                  k, x_stride, m % 512 == 0 ? 2u : 1u, group_tokens(rows, m, k), static_cast<const float*>(taps),
                  static_cast<float*>(convolved), nullptr};
  const int tiles = (rows + kTileTokens - 1) / kTileTokens;
  gguf_q8_0_register_tiles_kernel<true, float><<<dim3(tiles, m / 256), kThreads, 0, stream>>>(g);
  convolution_edges_kernel<<<dim3((m + 255) / 256, tiles), 256, 0, stream>>>(
      static_cast<const float*>(raw), static_cast<const float*>(taps), static_cast<const float*>(history),
      static_cast<float*>(convolved), rows, m);
  convolution_history_kernel<<<(m + 255) / 256, 256, 0, stream>>>(
      static_cast<const float*>(raw), static_cast<float*>(history), rows, m);
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_staged_tiles(const void* x, const void* w, void* y, int rows, int k, int m,
                                                int x_stride, int bf16, const void* scales, hipStream_t stream) {
  if (!valid(x, w, y, rows, m, k, x_stride)) return hipErrorInvalidValue;
  const auto launch = [&](auto* out) {
    gguf_q8_0_staged_tiles_kernel<<<dim3((rows + kTileTokens - 1) / kTileTokens, m / 256), kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(w), static_cast<const _Float16*>(x), out, rows, m, k, x_stride,
        group_tokens(rows, m, k), static_cast<const float*>(scales));
  };
  if (bf16) launch(static_cast<uint16_t*>(y)); else launch(static_cast<float*>(y));
  return hipGetLastError();
}
