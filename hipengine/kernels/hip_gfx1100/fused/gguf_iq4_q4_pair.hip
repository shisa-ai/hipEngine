// E6b-1: exact rows==1 (IQ4_XS gate, Q4_K up) pair + SiLU owner
// (2026-09-25, campaign UD-GFX1151-OPTIMIZE2 E6b). The ordered
// (23, 12) mixed-quant family - 7 gate/up layers in the UD artifact.
//
// Exactness contract: bit-identical to the production unfused chain
// IQ4_XS local32 single + dense Q4T16 single + silu_mul_separate_out.
//   - Side A is the local32 dual's decode verbatim: split-K across the
//     block's waves, lane-grouped contiguous k, wave32 shuffle tree,
//     fixed-order cross-wave sum - the same contract as the session
//     local32 single at the same wave count (shared rule in
//     _local32_waves), so its association matches the single's.
//   - Side B is the dense Q4T16 single's FULL single-wave chain run in
//     every wave, with only wave 0's partial published: the single
//     always accumulates all superblocks in one wave, so taking wave 0's
//     chain keeps side B bit-identical for any WAVES value instead of
//     re-associating K across waves.
//   - Both accumulators bf16-round exactly where silu_mul_separate_out
//     would read the two bf16 buffers, then that kernel's SiLU
//     arithmetic verbatim: ga * (1/(1+expf(-ga))) * ub in f32.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

using half_t = _Float16;

constexpr int QK_K = 256;
constexpr int T16_COLS = 16;
constexpr int Q4_SUBBLOCK = 32;
constexpr int Q4_SUBBLOCKS = 8;
constexpr int Q4_T16_D_OFFSET = 0;
constexpr int Q4_T16_DMIN_OFFSET = Q4_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q4_T16_SCALE_OFFSET = Q4_T16_DMIN_OFFSET + T16_COLS * 2;
constexpr int Q4_T16_MIN_OFFSET = Q4_T16_SCALE_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q4_T16_Q_OFFSET = Q4_T16_MIN_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q4_T16_BLOCK_BYTES =
    Q4_T16_Q_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 2);

// Q5_T16 tile layout (E6b-3): same header/scales/mins shape as Q4_T16
// with the 4-bit coeff split into a low nibble plane and a 1-bit high
// plane - copied from gguf_t16_selected_gemv.hip so both owners agree.
constexpr int Q5_T16_D_OFFSET = 0;
constexpr int Q5_T16_DMIN_OFFSET = Q5_T16_D_OFFSET + T16_COLS * 2;
constexpr int Q5_T16_SCALE_OFFSET = Q5_T16_DMIN_OFFSET + T16_COLS * 2;
constexpr int Q5_T16_MIN_OFFSET = Q5_T16_SCALE_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q5_T16_QL_OFFSET = Q5_T16_MIN_OFFSET + Q4_SUBBLOCKS * T16_COLS;
constexpr int Q5_T16_QH_OFFSET = Q5_T16_QL_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 2);
constexpr int Q5_T16_BLOCK_BYTES = Q5_T16_QH_OFFSET + Q4_SUBBLOCKS * Q4_SUBBLOCK * (T16_COLS / 8);

// The tile8 single's exact wave reduction (verbatim shfl sequence).
#define IQ_PAIR_T16_WAVE_REDUCE(acc) \
  do {                               \
    acc += __shfl_down(acc, 16);     \
    acc += __shfl_down(acc, 8);      \
    acc += __shfl_down(acc, 4);      \
    acc += __shfl_down(acc, 2);      \
    acc += __shfl_down(acc, 1);      \
  } while (0)

// Both owners serve eight output columns per block: the local32 dual's
// GGUF_IQ_LOCAL32_COLS and the dense Q4T16 single's kTileCols.
constexpr int COLS = 8;

__device__ __constant__ int8_t iq4_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ float half_load(const uint8_t* p) {
  union {
    uint16_t u;
    half_t h;
  } v;
  v.u = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
  return float(v.h);
}

__device__ inline float fp16_bits_to_float(uint16_t bits) {
  union {
    uint16_t u16;
    half_t f16;
  } in;
  in.u16 = bits;
  return static_cast<float>(in.f16);
}

__device__ inline float q5_fp16_bytes_to_float(const uint8_t* p) {
  return fp16_bits_to_float(
      static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

// t16_q5_quant verbatim from gguf_t16_selected_gemv.hip: the 5-bit
// coefficient is the low nibble plane plus the high bit plane.
__device__ inline uint8_t iq4_q5_quant(const uint8_t* tile, int sb,
                                       int lane32, int col) {
  const uint8_t low_packed = tile[Q5_T16_QL_OFFSET +
                                  (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) +
                                  (col >> 1)];
  const uint8_t low = (col & 1) ? (low_packed >> 4) : (low_packed & 0x0Fu);
  const uint8_t high_packed = tile[Q5_T16_QH_OFFSET +
                                   (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 8) +
                                   (col >> 3)];
  const uint8_t high = (high_packed >> (col & 7)) & 0x01u;
  return low | (high << 4);
}

__device__ float bf16_load(uint16_t x) {
  union {
    uint32_t u;
    float f;
  } v;
  v.u = uint32_t(x) << 16;
  return v.f;
}

__device__ uint16_t bf16_store(float x) {
  union {
    uint32_t u;
    float f;
  } v;
  v.f = x;
  return uint16_t((v.u + 0x7fff + ((v.u >> 16) & 1)) >> 16);
}

// Four template axes: GATE_IS_Q4 picks which side's rounded accumulator
// is the gate - "gate comes from side B", whatever chain side B runs
// (pointer roles never swap; E6b-2's mirror instantiates it true),
// B_KIND selects side B's chain (0 = dense Q4T16 single chain, 1 =
// E6b-3's wave-distributed tile8 emulation, 4 = the IQ4_NL local32
// split-K mirrored into side B), and A_KIND selects side A:
// 0 = the IQ4_XS local32 split-K (default), 1 = the dense Q4T16 tile
// chain (E6b-4; for (Q4_K gate, Q5_K up) pairs neither side is IQ4,
// and the Q4 gate chain is per-wave-redundant like the side-B chains -
// the epilogue takes wave 0's published value, not a cross-wave sum),
// 2 = the E6 closeout's IQ4_NL local32 split-K (18-byte block stride,
// plain f16 scale, same lane/tree/sum contract as the NL single).
template <
    int WAVES,
    bool GATE_IS_Q4 = false,
    int B_KIND = 0,
    int A_KIND = 0>
__global__ __launch_bounds__(32 * WAVES, 16 / WAVES > 0 ? 16 / WAVES : 1)
void iq4_q4_pair_silu_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ wa,
    const uint8_t* __restrict__ wb,
    uint16_t* __restrict__ out,
    int64_t K,
    int64_t N) {
  x += int64_t(blockIdx.y) * K;
  out += int64_t(blockIdx.y) * N;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int64_t n0 = int64_t(blockIdx.x) * COLS;
  const int64_t blocks_per_row = K / QK_K;

  // Side A geometry (IQ4_XS local32, verbatim from the local32 dual).
  const int64_t col_bytes = blocks_per_row * 136;
  const int g = lane >> 2;
  const int nib = (lane >> 1) & 1;
  const int byteoff = 8 + g * 16 + (lane & 1) * 8;

  // Side B geometry (dense Q4T16 single): this block owns the same eight
  // columns; lane owns k [lane*8, lane*8+8) of every superblock.
  const int64_t out_group = int64_t(blockIdx.x);
  const int64_t out_tile = out_group >> 1;
  const int col_base = static_cast<int>(out_group & 1) * 8;
  const int k_lane_base = lane * 8;
  const int sb = k_lane_base >> 5;

  __shared__ float s_cb[512];
  for (int i = tid; i < 512; i += 32 * WAVES)
    s_cb[i] = float(iq4_values[i >= 256 ? ((i & 255) >> 4) : (i & 15)]);
  __syncthreads();

  float acc_a[COLS];
  float acc_b[COLS];
#pragma unroll
  for (int t = 0; t < COLS; ++t) {
    acc_a[t] = 0.0f;
    acc_b[t] = 0.0f;
  }

  // Side A: split-K across waves - the local32 dual's loop verbatim.
  // A_KIND==1 (E6b-4) replaces it with the dense Q4T16 single's full
  // chain over wa's tiles: every wave recomputes the whole row (all
  // waves publish identical wave-0-redundant values, shfl-reduced per
  // wave like side B), and the epilogue takes xwave_a[0].
  __shared__ float xwave_a[WAVES > 1 ? WAVES : 1][COLS];
  __shared__ float xwave_b[WAVES > 1 ? WAVES : 1][COLS];
  if constexpr (A_KIND == 1) {
  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* tile =
        wa + (out_tile * blocks_per_row + blk) * Q4_T16_BLOCK_BYTES;
    float scale[COLS];
    float min_value[COLS];
#pragma unroll
    for (int local_pair = 0; local_pair < COLS / 2; ++local_pair) {
      const int local_col0 = local_pair * 2;
      const int local_col1 = local_col0 + 1;
      const int col0 = col_base + local_col0;
      const uint32_t d =
          *reinterpret_cast<const uint32_t*>(tile + Q4_T16_D_OFFSET + col0 * 2);
      const uint32_t dmin = *reinterpret_cast<const uint32_t*>(
          tile + Q4_T16_DMIN_OFFSET + col0 * 2);
      const uint16_t coeff_scale = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_SCALE_OFFSET + sb * T16_COLS + col0);
      const uint16_t coeff_min = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_MIN_OFFSET + sb * T16_COLS + col0);
      scale[local_col0] = fp16_bits_to_float(static_cast<uint16_t>(d)) *
                          static_cast<float>(coeff_scale & 0xFFu);
      scale[local_col1] = fp16_bits_to_float(static_cast<uint16_t>(d >> 16)) *
                          static_cast<float>(coeff_scale >> 8);
      min_value[local_col0] = fp16_bits_to_float(static_cast<uint16_t>(dmin)) *
                              static_cast<float>(coeff_min & 0xFFu);
      min_value[local_col1] =
          fp16_bits_to_float(static_cast<uint16_t>(dmin >> 16)) *
          static_cast<float>(coeff_min >> 8);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k_in_block = k_lane_base + j;
      const int lane32 = k_in_block & 31;
      const float xv = bf16_load(x[blk * QK_K + k_in_block]);
#pragma unroll
      for (int local_pair = 0; local_pair < COLS / 2; ++local_pair) {
        const int local_col0 = local_pair * 2;
        const int local_col1 = local_col0 + 1;
        const int q_word = Q4_T16_Q_OFFSET +
            (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) + (col_base >> 1);
        const uint32_t packed_word =
            *reinterpret_cast<const uint32_t*>(tile + q_word);
        const uint8_t packed =
            static_cast<uint8_t>((packed_word >> (8 * local_pair)) & 0xFFu);
        acc_a[local_col0] = fmaf(
            xv,
            static_cast<float>(packed & 0x0Fu) * scale[local_col0] -
                min_value[local_col0],
            acc_a[local_col0]);
        acc_a[local_col1] = fmaf(
            xv,
            static_cast<float>(packed >> 4) * scale[local_col1] -
                min_value[local_col1],
            acc_a[local_col1]);
      }
    }
  }
  } else if constexpr (A_KIND == 2) {
  // Side A = the IQ4_NL local32 single's split-K decode verbatim (the
  // same contract as the XS branch: blk strided by wave, lane-grouped
  // contiguous k, wave32 tree, fixed-order cross-wave sum in the
  // epilogue) under NL's 18-byte block layout: one f16 scale per
  // 32-element block, four 2-aligned u16 payload reads, and the shared
  // byte-indexed codebook LUT already staged in s_cb. Multiplication
  // and accumulation order match the NL single element-for-element.
  const int64_t col_bytes_nl = (K / 32) * 18;
  const int byteoff_nl = 2 + (lane & 1) * 8;
  for (int64_t blk = wave; blk < blocks_per_row; blk += WAVES) {
    const uint16_t* xp = x + blk * 256 + lane * 8;
    float xv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xv[j] = bf16_load(xp[j]);
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      if (n0 + t >= N) break;
      const uint8_t* ba = wa + (n0 + t) * col_bytes_nl + (blk * 8 + g) * 18;
      const float sd_a = half_load(ba);
      const uint16_t qn[4] = {
          *reinterpret_cast<const uint16_t*>(ba + byteoff_nl),
          *reinterpret_cast<const uint16_t*>(ba + byteoff_nl + 2),
          *reinterpret_cast<const uint16_t*>(ba + byteoff_nl + 4),
          *reinterpret_cast<const uint16_t*>(ba + byteoff_nl + 6)};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma clang fp contract(off)
        // The standalone IQ4_NL local32 owner rounds the product before adding.
        const int code_a = int((qn[j >> 1] >> (8 * (j & 1))) & 0xffu);
        acc_a[t] += xv[j] * (sd_a * s_cb[code_a + (nib << 8)]);
      }
    }
  }
  } else {
  for (int64_t blk = wave; blk < blocks_per_row; blk += WAVES) {
    const uint16_t* xp = x + blk * 256 + lane * 8;
    float xv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xv[j] = bf16_load(xp[j]);
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      if (n0 + t >= N) break;
      const uint8_t* ba = wa + (n0 + t) * col_bytes + blk * 136;
      const uint32_t hdr_a = *reinterpret_cast<const uint32_t*>(ba);
      const uint32_t scl_a = *reinterpret_cast<const uint32_t*>(ba + 4);
      const int scale_a =
          (((scl_a >> (8 * (g >> 1) + 4 * (g & 1))) & 15) |
           (((hdr_a >> (16 + 2 * g)) & 3) << 4)) -
          32;
      const float sd_a = half_load(ba) * float(scale_a);
      const uint32_t pa[2] = {
          *reinterpret_cast<const uint32_t*>(ba + byteoff),
          *reinterpret_cast<const uint32_t*>(ba + byteoff + 4)};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int code_a = int((pa[j >> 2] >> (8 * (j & 3))) & 0xffu);
        acc_a[t] += xv[j] * (sd_a * s_cb[code_a + (nib << 8)]);
      }
    }
  }
  }  // end if constexpr (A_KIND): 1 chain, 2 NL, else XS local32

  // Side B: B_KIND=0 keeps the dense Q4T16 single's full
  // single-wave chain recomputed in every wave (only wave 0's partial is
  // published below). B_KIND=1 (E6b-3) instead emulates the dense
  // Q5T16 tile8 single's exact 128-thread chain inside wave 0: that
  // single runs 4 wave-groups over strided k (thread (g,l) owns
  // k = g*32+lane and +128 per superblock), wave-reduces each group with
  // the same shfl tree, then sums the four lane-0 results serially in
  // group order. Lane 0 of wave 0 reproduces all of that (group
  // accumulators in the single's fmaf order), so side B stays
  // bit-identical to the tile8 owner for any WAVES value.
  if constexpr (B_KIND == 1) {
    // Wave w emulates single-waves g = wave, wave+WAVES, ... (identity
    // lane mapping within each group: single thread (g, lane) owns
    // k = g*32+lane and +128 per superblock). Each group keeps the
    // single's fmaf order, its own shfl-tree reduce, and lane-0 publish;
    // the four results are summed serially in group order afterwards.
    __shared__ float s_q5r[4][COLS];
    for (int g = wave; g < 4; g += WAVES) {
      float acc[COLS];
#pragma unroll
      for (int t = 0; t < COLS; ++t) acc[t] = 0.0f;
      for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
        const uint8_t* tile =
            wb + (out_tile * blocks_per_row + blk) * Q5_T16_BLOCK_BYTES;
#pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
          const int k_in_block = g * 32 + lane + half_k * 128;
          const int sb5 = k_in_block >> 5;
          const int lane32 = k_in_block & 31;
          const float xv = bf16_load(x[blk * QK_K + k_in_block]);
#pragma unroll
          for (int local_col = 0; local_col < COLS; ++local_col) {
            const int col = col_base + local_col;
            const float d = q5_fp16_bytes_to_float(
                tile + Q5_T16_D_OFFSET + col * 2);
            const float dmin = q5_fp16_bytes_to_float(
                tile + Q5_T16_DMIN_OFFSET + col * 2);
            const float scale = d * static_cast<float>(
                tile[Q5_T16_SCALE_OFFSET + sb5 * T16_COLS + col]);
            const float minv = dmin * static_cast<float>(
                tile[Q5_T16_MIN_OFFSET + sb5 * T16_COLS + col]);
            const float q = static_cast<float>(
                iq4_q5_quant(tile, sb5, lane32, col));
            acc[local_col] += xv * (scale * q - minv);
          }
        }
      }
#pragma unroll
      for (int local_col = 0; local_col < COLS; ++local_col)
        IQ_PAIR_T16_WAVE_REDUCE(acc[local_col]);
      if (lane == 0)
#pragma unroll
        for (int t = 0; t < COLS; ++t) s_q5r[g][t] = acc[t];
    }
    __syncthreads();
    // The single sums the four lane-0 group results serially in g order;
    // thread 0 reproduces that exact association from shared memory.
    if (tid == 0) {
      float total[COLS];
#pragma unroll
      for (int t = 0; t < COLS; ++t) {
        float v = s_q5r[0][t] + s_q5r[1][t];
        v += s_q5r[2][t];
        v += s_q5r[3][t];
        total[t] = v;
        xwave_b[0][t] = v;
      }
    }
  } else if constexpr (B_KIND == 4) {
    // E6 same-quant closeout (IQ4_NL/IQ4_NL): side B = the IQ4_NL
    // local32 decode single's split-K verbatim, mirrored into side B
    // (wa -> wb, acc_a -> acc_b): blk strided by wave, lane-grouped
    // contiguous k, NL's 18-byte block layout (one f16 scale per
    // 32-element block, four 2-aligned u16 payload reads) with the
    // shared byte-indexed codebook LUT already staged in s_cb.
    // Multiplication and accumulation order match the NL single
    // element-for-element - staging only, no new arithmetic. The
    // wave32 tree runs in the common reduce below (B_KIND==4 joins
    // it), lane 0 publishes per wave, and the epilogue takes the
    // fixed-order cross-wave sum exactly like B_KIND==3 - the
    // single's own reduction.
    const int64_t col_bytes_nl_b = (K / 32) * 18;
    const int byteoff_nl_b = 2 + (lane & 1) * 8;
    for (int64_t blk = wave; blk < blocks_per_row; blk += WAVES) {
      const uint16_t* xp = x + blk * 256 + lane * 8;
      float xv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) xv[j] = bf16_load(xp[j]);
#pragma unroll
      for (int t = 0; t < COLS; ++t) {
        if (n0 + t >= N) break;
        const uint8_t* bb =
            wb + (n0 + t) * col_bytes_nl_b + (blk * 8 + g) * 18;
        const float sd_b = half_load(bb);
        const uint16_t qn[4] = {
            *reinterpret_cast<const uint16_t*>(bb + byteoff_nl_b),
            *reinterpret_cast<const uint16_t*>(bb + byteoff_nl_b + 2),
            *reinterpret_cast<const uint16_t*>(bb + byteoff_nl_b + 4),
            *reinterpret_cast<const uint16_t*>(bb + byteoff_nl_b + 6)};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int code_b = int((qn[j >> 1] >> (8 * (j & 1))) & 0xffu);
          acc_b[t] += xv[j] * (sd_b * s_cb[code_b + (nib << 8)]);
        }
      }
    }
  } else {
  for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint8_t* tile =
        wb + (out_tile * blocks_per_row + blk) * Q4_T16_BLOCK_BYTES;
    float scale[COLS];
    float min_value[COLS];
#pragma unroll
    for (int local_pair = 0; local_pair < COLS / 2; ++local_pair) {
      const int local_col0 = local_pair * 2;
      const int local_col1 = local_col0 + 1;
      const int col0 = col_base + local_col0;
      const uint32_t d =
          *reinterpret_cast<const uint32_t*>(tile + Q4_T16_D_OFFSET + col0 * 2);
      const uint32_t dmin = *reinterpret_cast<const uint32_t*>(
          tile + Q4_T16_DMIN_OFFSET + col0 * 2);
      const uint16_t coeff_scale = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_SCALE_OFFSET + sb * T16_COLS + col0);
      const uint16_t coeff_min = *reinterpret_cast<const uint16_t*>(
          tile + Q4_T16_MIN_OFFSET + sb * T16_COLS + col0);
      scale[local_col0] = fp16_bits_to_float(static_cast<uint16_t>(d)) *
                          static_cast<float>(coeff_scale & 0xFFu);
      scale[local_col1] = fp16_bits_to_float(static_cast<uint16_t>(d >> 16)) *
                          static_cast<float>(coeff_scale >> 8);
      min_value[local_col0] = fp16_bits_to_float(static_cast<uint16_t>(dmin)) *
                              static_cast<float>(coeff_min & 0xFFu);
      min_value[local_col1] =
          fp16_bits_to_float(static_cast<uint16_t>(dmin >> 16)) *
          static_cast<float>(coeff_min >> 8);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k_in_block = k_lane_base + j;
      const int lane32 = k_in_block & 31;
      const float xv = bf16_load(x[blk * QK_K + k_in_block]);
#pragma unroll
      for (int local_pair = 0; local_pair < COLS / 2; ++local_pair) {
        const int local_col0 = local_pair * 2;
        const int local_col1 = local_col0 + 1;
        const int q_word = Q4_T16_Q_OFFSET +
            (sb * Q4_SUBBLOCK + lane32) * (T16_COLS / 2) + (col_base >> 1);
        const uint32_t packed_word =
            *reinterpret_cast<const uint32_t*>(tile + q_word);
        const uint8_t packed =
            static_cast<uint8_t>((packed_word >> (8 * local_pair)) & 0xFFu);
        acc_b[local_col0] = fmaf(
            xv,
            static_cast<float>(packed & 0x0Fu) * scale[local_col0] -
                min_value[local_col0],
            acc_b[local_col0]);
        acc_b[local_col1] = fmaf(
            xv,
            static_cast<float>(packed >> 4) * scale[local_col1] -
                min_value[local_col1],
            acc_b[local_col1]);
      }
    }
  }
  }  // end if constexpr (B_KIND) side-B chain

#pragma unroll
  for (int t = 0; t < COLS; ++t)
    for (int delta = 16; delta; delta >>= 1) {
      acc_a[t] += __shfl_down(acc_a[t], delta);
      if constexpr (B_KIND == 0 || B_KIND == 4)
        acc_b[t] += __shfl_down(acc_b[t], delta);
    }

  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      xwave_a[wave][t] = acc_a[t];
      // The Q5 path (B_KIND=1) already published its wave-0 lane-0
      // total directly into xwave_b[0]; the Q4 chain and the IQ4_NL
      // split-K mirror publish per wave.
      if constexpr (B_KIND == 0 || B_KIND == 4)
        xwave_b[wave][t] = acc_b[t];
    }
  }
  __syncthreads();
  if (tid < COLS) {
    const int t = tid;
    if (n0 + t < N) {
      float ta;
      if constexpr (A_KIND == 0 || A_KIND == 2) {
        // Split-K sides: the cross-wave sum of this wave's lane-0
        // partials (the local32 contract, shared with the singles).
        ta = 0.0f;
#pragma unroll
        for (int wv = 0; wv < WAVES; ++wv) ta += xwave_a[wv][t];
      } else {
        // The chain side (A_KIND=1) publishes a per-wave-redundant
        // total at slot 0: that value is the single's own result (same
        // convention as side B).
        ta = xwave_a[0][t];
      }
      // Side B: the tile8 emulation (B_KIND=1) publishes wave 0 only
      // (that value is the single's own); the IQ4_NL split-K mirror
      // (B_KIND=4) publishes per-wave partials and needs the
      // fixed-order cross-wave sum - the single's reduction.
      float tb;
      if constexpr (B_KIND == 4) {
        tb = 0.0f;
#pragma unroll
        for (int wv = 0; wv < WAVES; ++wv) tb += xwave_b[wv][t];
      } else {
        tb = xwave_b[0][t];
      }
      // bf16-round both accumulators exactly like the unfused path,
      // then the silu_mul kernel's arithmetic verbatim. The gate/up
      // roles follow the family: GATE_IS_Q4=false (E6b-1, IQ4 gate)
      // takes the gate from side A's local32 chain; GATE_IS_Q4=true
      // (E6b-2 mirror, Q4 gate) takes it from side B's Q4 chain. The
      // pointer roles never swap - each side keeps its own decode
      // geometry - only which rounded accumulator is the gate changes.
      float ga, ub;
      if constexpr (GATE_IS_Q4) {
        ga = bf16_load(bf16_store(tb));
        ub = bf16_load(bf16_store(ta));
      } else {
        ga = bf16_load(bf16_store(ta));
        ub = bf16_load(bf16_store(tb));
      }
      const float sig = 1.0f / (1.0f + expf(-ga));
      out[n0 + t] = bf16_store(ga * sig * ub);
    }
  }
}

// The two logical waves and the per-row reduction order match the parent.
// Four output columns limit accumulator pressure when sharing decoded weights.
template<int R, bool Q4_GATE>
__global__ __launch_bounds__(64, 8) void iq4_q4_pair_shared_rows_silu_kernel(
    const uint16_t* x, const uint8_t* wa, const uint8_t* wb,
    uint16_t* y, int64_t k, int64_t n) {
    constexpr int C = 4;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int g = lane >> 2, nib = (lane >> 1) & 1;
    int byteoff = 8 + g * 16 + (lane & 1) * 8;
    int64_t col = int64_t(blockIdx.x) * C, nb = k / 256;
    x += int64_t(blockIdx.y) * R * k;
    y += int64_t(blockIdx.y) * R * n;
    __shared__ float cb[512];
    __shared__ float pa[2][R][C], pb[R][C];
    for (int i = tid; i < 512; i += 64)
        cb[i] = float(iq4_values[i >= 256 ? ((i & 255) >> 4) : (i & 15)]);
    __syncthreads();
    float a[R][C] = {}, b[R][C] = {};
    for (int64_t blk = wave; blk < nb; blk += 2) {
        float xv[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[r][j] = bf16_load(x[r*k + blk*256 + lane*8 + j]);
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const uint8_t* w = wa + ((col+t)*nb + blk)*136;
            uint32_t hdr = *reinterpret_cast<const uint32_t*>(w);
            uint32_t scl = *reinterpret_cast<const uint32_t*>(w+4);
            int sc = (((scl >> (8*(g >> 1)+4*(g & 1))) & 15) | (((hdr >> (16+2*g)) & 3) << 4)) - 32;
            float scale = half_load(w)*float(sc);
            uint32_t q[2] = {*reinterpret_cast<const uint32_t*>(w + byteoff),
                              *reinterpret_cast<const uint32_t*>(w + byteoff + 4)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int code = int((q[j >> 2] >> (8*(j & 3))) & 255);
                float wv = scale * cb[code + (nib << 8)];
#pragma unroll
                for (int r = 0; r < R; ++r) a[r][t] += xv[r][j] * wv;
            }
        }
    }
    if (wave == 0) {
        int col_base = int(col & 15), sb = lane >> 2;
        for (int64_t blk = 0; blk < nb; ++blk) {
            const uint8_t* tile = wb + ((col >> 4)*nb + blk)*Q4_T16_BLOCK_BYTES;
            float scale[C], minv[C];
#pragma unroll
            for (int t = 0; t < C; ++t) {
                int c = col_base + t;
                scale[t] = fp16_bits_to_float(*reinterpret_cast<const uint16_t*>(tile + Q4_T16_D_OFFSET + c*2)) * float(tile[Q4_T16_SCALE_OFFSET + sb*16+c]);
                minv[t] = fp16_bits_to_float(*reinterpret_cast<const uint16_t*>(tile + Q4_T16_DMIN_OFFSET + c*2)) * float(tile[Q4_T16_MIN_OFFSET + sb*16+c]);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int kin = lane*8 + j;
                uint16_t q = *reinterpret_cast<const uint16_t*>(tile + Q4_T16_Q_OFFSET + kin*8 + col_base/2);
#pragma unroll
                for (int t = 0; t < C; ++t) {
                    float wv = float((q >> (4*t)) & 15)*scale[t] - minv[t];
#pragma unroll
                    for (int r = 0; r < R; ++r) b[r][t] = fmaf(bf16_load(x[r*k + blk*256 + kin]), wv, b[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < C; ++t) {
            IQ_PAIR_T16_WAVE_REDUCE(a[r][t]);
            if (wave == 0) { IQ_PAIR_T16_WAVE_REDUCE(b[r][t]); }
            if (lane == 0) {
                pa[wave][r][t] = a[r][t];
                if (wave == 0) pb[r][t] = b[r][t];
            }
        }
    __syncthreads();
    if (tid < R*C) {
        int r = tid/C, t = tid%C;
        float av = 0.0f;
#pragma unroll
        for (int w = 0; w < 2; ++w) av += pa[w][r][t];
        float bv = pb[r][t];
        float ga = bf16_load(bf16_store(Q4_GATE ? bv : av));
        float ub = bf16_load(bf16_store(Q4_GATE ? av : bv));
        float sig = 1.0f / (1.0f + expf(-ga));
        y[r*n + col+t] = bf16_store(ga * sig * ub);
    }
}

}  // namespace

extern "C" int hipengine_gguf_iq4_q4_pair_silu(const void* x, const void* wa,
    const void* wb, void* out, int64_t rows, int64_t K, int64_t N, int waves,
    void* stream) {
    if (!x || !wa || !wb || !out || rows <= 0 || rows > 65535 || K <= 0 || K % 256 || N <= 0 || N % 8)
        return int(hipErrorInvalidValue);
    const dim3 grid(unsigned((N + COLS - 1) / COLS), unsigned(rows));
    const hipStream_t s = (hipStream_t)stream;
    int err;
    switch (waves) {
        case 1:
            err = (iq4_q4_pair_silu_kernel<1, false><<<grid, 32, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 2:
            err = (iq4_q4_pair_silu_kernel<2, false><<<grid, 64, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 4:
            err = (iq4_q4_pair_silu_kernel<4, false><<<grid, 128, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        default:
            return int(hipErrorInvalidValue);
    }
}

// E6b-2 mirror family: (Q4_K gate, IQ4_XS up). Pointer roles keep their
// decode geometry exactly as above - wa is still the IQ4_XS local32
// weight, wb still the Q4_K T16 tiles - only the epilogue takes the gate
// from side B's Q4 chain (GATE_IS_Q4=true). Callers pass (iq4, q4) here;
// the Python wrapper swaps the route's (gate=q4, up=iq4) order to match.
extern "C" int hipengine_gguf_q4_iq4_pair_silu(const void* x, const void* wa,
    const void* wb, void* out, int64_t rows, int64_t K, int64_t N, int waves,
    void* stream) {
    if (!x || !wa || !wb || !out || rows <= 0 || rows > 65535 || K <= 0 || K % 256 || N <= 0 || N % 8)
        return int(hipErrorInvalidValue);
    const dim3 grid(unsigned((N + COLS - 1) / COLS), unsigned(rows));
    const hipStream_t s = (hipStream_t)stream;
    int err;
    switch (waves) {
        case 1:
            err = (iq4_q4_pair_silu_kernel<1, true><<<grid, 32, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 2:
            err = (iq4_q4_pair_silu_kernel<2, true><<<grid, 64, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 4:
            err = (iq4_q4_pair_silu_kernel<4, true><<<grid, 128, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        default:
            return int(hipErrorInvalidValue);
    }
}
// E6b-3 family: (IQ4_XS gate, Q5_K up). wa is the IQ4_XS local32 raw
// weight (side A geometry unchanged), wb the Q5_K T16 tiles for the
// tile8-exact side-B chain; the gate stays side A (GATE_IS_Q4=false).
// N must be a multiple of 16: Q5 tiles are resident 16-column tiles.
extern "C" int hipengine_gguf_iq4_q5_pair_silu(const void* x, const void* wa,
    const void* wb, void* out, int64_t rows, int64_t K, int64_t N, int waves,
    void* stream) {
  if (!x || !wa || !wb || !out || rows <= 0 || rows > 65535 || K <= 0 ||
      K % 256 || N <= 0 || N % 16)
    return int(hipErrorInvalidValue);
  const dim3 grid(unsigned((N + COLS - 1) / COLS), unsigned(rows));
  const hipStream_t s = (hipStream_t)stream;
  int err;
  switch (waves) {
    case 1:
      err = (iq4_q4_pair_silu_kernel<1, false, true><<<grid, 32, 0, s>>>(
                 (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                 (uint16_t*)out, K, N),
             int(hipGetLastError()));
      return err;
    case 2:
      err = (iq4_q4_pair_silu_kernel<2, false, true><<<grid, 64, 0, s>>>(
                 (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                 (uint16_t*)out, K, N),
             int(hipGetLastError()));
      return err;
    case 4:
      err = (iq4_q4_pair_silu_kernel<4, false, true><<<grid, 128, 0, s>>>(
                 (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                 (uint16_t*)out, K, N),
             int(hipGetLastError()));
      return err;
    default:
      return int(hipErrorInvalidValue);
  }
}
// E6b-4 family: (Q4_K gate, Q5_K up). Neither side is IQ4: wa is the
// Q4_K T16 tiles (side A's chain, A_IS_CHAIN=true), wb the Q5_K T16
// tiles (side B's wave-distributed tile8 emulation). Gate-first
// argument order already matches (Q4 gate first), so no reorder.
extern "C" int hipengine_gguf_q4_q5_pair_silu(const void* x, const void* wa,
    const void* wb, void* out, int64_t rows, int64_t K, int64_t N, int waves,
    void* stream) {
    if (!x || !wa || !wb || !out || rows != 1 || K <= 0 || K % 256 || N <= 0 || N % 8)
        return int(hipErrorInvalidValue);
    const dim3 grid(unsigned((N + COLS - 1) / COLS));
    const hipStream_t s = (hipStream_t)stream;
    int err;
    switch (waves) {
        case 1:
            err = (iq4_q4_pair_silu_kernel<1, false, true, true><<<grid, 32, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 2:
            err = (iq4_q4_pair_silu_kernel<2, false, true, true><<<grid, 64, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 4:
            err = (iq4_q4_pair_silu_kernel<4, false, true, true><<<grid, 128, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        default:
            return int(hipErrorInvalidValue);
    }
}
// E6b-6 family: (Q5_K gate, Q4_K up) - exact role-swap of the E6b-4
// pair, no new arithmetic. Route order is gate-first (Q5, Q4), but the
// C geometry keeps the Q4 chain in side A's slot: wa is the Q4_K T16
// tiles (A_IS_CHAIN, the dense single's chain = the UP), wb the Q5_K
// T16 tiles (B_KIND=1, the tile8 single's exact emulation = the GATE);
// the Python wrapper reorders the route's arguments to match, and
// GATE_IS_Q4=true takes the gate from side B (the tile8 chain). All
// three axes are independent - flags proven exact in E6b-2/E6b-3/E6b-4.
extern "C" int hipengine_gguf_q5_q4_pair_silu(const void* x, const void* wa,
    const void* wb, void* out, int64_t rows, int64_t K, int64_t N, int waves,
    void* stream) {
    if (!x || !wa || !wb || !out || rows != 1 || K <= 0 || K % 256 || N <= 0 || N % 8)
        return int(hipErrorInvalidValue);
    const dim3 grid(unsigned((N + COLS - 1) / COLS));
    const hipStream_t s = (hipStream_t)stream;
    int err;
    switch (waves) {
        case 1:
            err = (iq4_q4_pair_silu_kernel<1, true, true, true><<<grid, 32, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 2:
            err = (iq4_q4_pair_silu_kernel<2, true, true, true><<<grid, 64, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 4:
            err = (iq4_q4_pair_silu_kernel<4, true, true, true><<<grid, 128, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        default:
            return int(hipErrorInvalidValue);
    }
}
// E6 closeout family: (IQ4_NL gate, Q5_K up) - the session IQ4_NL
// local32 gate plus the E4a tile8 Q5 up (layer 50, 1 layer). Gate-first
// argument order already matches the C geometry (IQ4 side A first), so
// no reorder: wa is the IQ4_NL raw weight (A_KIND=2, the NL single's
// split-K verbatim), wb the Q5_K T16 tiles (B_KIND=1, the tile8
// single's exact 4-group emulation). GATE_IS_Q4=false takes the gate
// from side A (the NL chain).
extern "C" int hipengine_gguf_iq4nl_q5_pair_silu(const void* x, const void* wa,
    const void* wb, void* out, int64_t rows, int64_t K, int64_t N, int waves,
    void* stream) {
    if (!x || !wa || !wb || !out || rows != 1 || K <= 0 || K % 256 || N <= 0 || N % 16)
        return int(hipErrorInvalidValue);
    const dim3 grid(unsigned((N + COLS - 1) / COLS));
    const hipStream_t s = (hipStream_t)stream;
    int err;
    switch (waves) {
        case 1:
            err = (iq4_q4_pair_silu_kernel<1, false, 1, 2><<<grid, 32, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 2:
            err = (iq4_q4_pair_silu_kernel<2, false, 1, 2><<<grid, 64, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 4:
            err = (iq4_q4_pair_silu_kernel<4, false, 1, 2><<<grid, 128, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        default:
            return int(hipErrorInvalidValue);
    }
}
// E6 same-quant closeout: (IQ4_NL gate, IQ4_NL up) pair + SiLU owner.
// Side A = A_KIND=2 (the NL local32 single's split-K verbatim), side B
// = B_KIND=4 (the same body mirrored into side B), GATE from side A.
// Each grid row retains the scalar projection and SiLU arithmetic.
extern "C" int hipengine_gguf_iq4nl_nl_pair_silu(const void* x, const void* wa,
    const void* wb, void* out, int64_t rows, int64_t K, int64_t N, int waves,
    void* stream) {
    if (!x || !wa || !wb || !out || rows <= 0 || rows > 65535 || K <= 0 ||
        K % 256 || N <= 0 || N % 16)
        return int(hipErrorInvalidValue);
    const dim3 grid(unsigned((N + COLS - 1) / COLS), unsigned(rows));
    const hipStream_t s = (hipStream_t)stream;
    int err;
    switch (waves) {
        case 1:
            err = (iq4_q4_pair_silu_kernel<1, false, 4, 2><<<grid, 32, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 2:
            err = (iq4_q4_pair_silu_kernel<2, false, 4, 2><<<grid, 64, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        case 4:
            err = (iq4_q4_pair_silu_kernel<4, false, 4, 2><<<grid, 128, 0, s>>>(
                (const uint16_t*)x, (const uint8_t*)wa, (const uint8_t*)wb,
                (uint16_t*)out, K, N), int(hipGetLastError()));
            return err;
        default:
            return int(hipErrorInvalidValue);
    }
}

// Keep the existing independent-row entry points as the general fallback.
extern "C" int hipengine_gguf_iq4_q4_pair_shared_rows_silu(
    const uint16_t* x, const uint8_t* a, const uint8_t* b, uint16_t* y,
    int64_t k, int64_t n, int64_t rows, int reverse, void* stream) {
    if (!x || !a || !b || !y || k != 5120 || n != 17408 ||
        rows < 2 || rows > 4) return int(hipErrorInvalidValue);
    const dim3 grid(n / 4);
    const hipStream_t s = (hipStream_t)stream;
    if (rows == 2) {
        if (reverse) iq4_q4_pair_shared_rows_silu_kernel<2, true><<<grid, 64, 0, s>>>(x, a, b, y, k, n);
        else iq4_q4_pair_shared_rows_silu_kernel<2, false><<<grid, 64, 0, s>>>(x, a, b, y, k, n);
    } else if (rows == 3) {
        if (reverse) iq4_q4_pair_shared_rows_silu_kernel<3, true><<<grid, 64, 0, s>>>(x, a, b, y, k, n);
        else iq4_q4_pair_shared_rows_silu_kernel<3, false><<<grid, 64, 0, s>>>(x, a, b, y, k, n);
    } else {
        if (reverse) iq4_q4_pair_shared_rows_silu_kernel<4, true><<<grid, 64, 0, s>>>(x, a, b, y, k, n);
        else iq4_q4_pair_shared_rows_silu_kernel<4, false><<<grid, 64, 0, s>>>(x, a, b, y, k, n);
    }
    return int(hipGetLastError());
}
