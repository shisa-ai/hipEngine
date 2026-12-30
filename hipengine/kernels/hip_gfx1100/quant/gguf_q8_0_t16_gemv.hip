// Dense decode-shaped GEMV for the GGUF Q8_0 T16 replacement layout.
//
// P9.H3 slice: consumes the byte-neutral Q8T16 layout from
// ``hipengine.quant.gguf_t16`` instead of raw row-major GGUF Q8_0 blocks.
// One tile stores 16 adjacent output columns for one 32-wide K block:
//
//   d[16] fp16 bytes followed by q8[32 K lanes, 16 columns] int8 bytes
//
// Grid: one block computes one (row, out_tile16). Accumulation is FP32 and the
// output scalar type matches the existing Q8_0 pack8 decode wrappers.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

using half_t = _Float16;
typedef half_t __attribute__((ext_vector_type(16))) half16_t;

constexpr int Q8_0_BLOCK = 32;
constexpr int T16_COLS = 16;
constexpr int T16_D_BYTES = T16_COLS * 2;
constexpr int T16_BLOCK_BYTES = T16_D_BYTES + Q8_0_BLOCK * T16_COLS;

bool valid_threads(int64_t threads) {
  return threads == 64 || threads == 128;
}

// q8_0_t16_dual_split_gemv_kernel is a 32-lane-wave split owner whose block
// size only sets how many waves share the k chain, so it accepts wider blocks
// than the rest of the family. Its small-output callers (for example
// ssm_alpha/ssm_beta at 48 columns) get a grid of a handful of blocks, and a
// wider block is the only way to shorten the per-wave k chain there; 256
// threads measured 1.51x faster than 128 on that shape and never slower on
// the shapes this owner serves.
bool valid_split_threads(int64_t threads) {
  return threads == 64 || threads == 128 || threads == 256 || threads == 512
         || threads == 1024;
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

__device__ inline float fp16_bytes_to_float(const uint8_t* ptr) {
  const uint16_t bits = static_cast<uint16_t>(ptr[0]) |
                        (static_cast<uint16_t>(ptr[1]) << 8);
  union {
    uint16_t u16;
    half_t f16;
  } in;
  in.u16 = bits;
  return static_cast<float>(in.f16);
}

template <typename scalar_t>
__device__ inline float scalar_to_float(scalar_t v) {
  return static_cast<float>(v);
}

template <>
__device__ inline float scalar_to_float<uint16_t>(uint16_t v) {
  return bf16_bits_to_float(v);
}

template <typename scalar_t>
__device__ inline scalar_t float_to_scalar(float v) {
  return static_cast<scalar_t>(v);
}

template <>
__device__ inline uint16_t float_to_scalar<uint16_t>(float v) {
  return float_to_bf16_bits(v);
}

#define GGUF_T16_WAVE_REDUCE(acc) \
  do {                            \
    acc += __shfl_down(acc, 16);  \
    acc += __shfl_down(acc, 8);   \
    acc += __shfl_down(acc, 4);   \
    acc += __shfl_down(acc, 2);   \
    acc += __shfl_down(acc, 1);   \
  } while (0)

template <typename scalar_t, typename out_t>
__global__ __launch_bounds__(128, 4) void q8_0_t16_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int out_tile = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
  float acc[T16_COLS];
#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    acc[col] = 0.0f;
  }

  for (int64_t k = tid; k < in_features; k += blockDim.x) {
    const int64_t block_idx = k / Q8_0_BLOCK;
    const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
    const uint8_t* __restrict__ tile =
        tiles + (static_cast<int64_t>(out_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
    const half16_t d_h = *reinterpret_cast<const half16_t*>(tile);
    const uint4 qv = *reinterpret_cast<const uint4*>(tile + T16_D_BYTES + lane * T16_COLS);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      const float d = static_cast<float>(d_h[col]);
      const int8_t q_col = static_cast<int8_t>(
          (qw[col >> 2] >> ((col & 3) * 8)) & 0xFFu);
      acc[col] += xv * (d * static_cast<float>(q_col));
    }
  }

#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    GGUF_T16_WAVE_REDUCE(acc[col]);
  }

  __shared__ float xchg[4 * T16_COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      xchg[sub_id * T16_COLS + col] = acc[col];
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
    out_t* __restrict__ out_row = out + static_cast<int64_t>(row) * out_features + out_tile * T16_COLS;
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      float total = 0.0f;
      for (int g = 0; g < sub_groups; ++g) {
        total += xchg[g * T16_COLS + col];
      }
      out_row[col] = float_to_scalar<out_t>(total);
    }
  }
}

template <typename scalar_t, typename out_t, int ROW_TILE>
__global__ __launch_bounds__(128, 2) void q8_0_t16_rowtile_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int out_tile = static_cast<int>(blockIdx.x);
  const int row0 = static_cast<int>(blockIdx.y) * ROW_TILE;
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  float acc[ROW_TILE][T16_COLS];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      acc[r][col] = 0.0f;
    }
  }

  for (int64_t k = tid; k < in_features; k += blockDim.x) {
    const int64_t block_idx = k / Q8_0_BLOCK;
    const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
    const uint8_t* __restrict__ tile =
        tiles + (static_cast<int64_t>(out_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
    const int8_t* __restrict__ q = reinterpret_cast<const int8_t*>(tile + T16_D_BYTES + lane * T16_COLS);
    float d[T16_COLS];
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      d[col] = fp16_bytes_to_float(tile + col * 2);
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
        const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
        for (int col = 0; col < T16_COLS; ++col) {
          acc[r][col] += xv * (d[col] * static_cast<float>(q[col]));
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      GGUF_T16_WAVE_REDUCE(acc[r][col]);
    }
  }

  __shared__ float xchg[4 * ROW_TILE * T16_COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
      for (int col = 0; col < T16_COLS; ++col) {
        xchg[(sub_id * ROW_TILE + r) * T16_COLS + col] = acc[r][col];
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        out_t* __restrict__ out_row = out + static_cast<int64_t>(row) * out_features + out_tile * T16_COLS;
#pragma unroll
        for (int col = 0; col < T16_COLS; ++col) {
          float total = 0.0f;
          for (int g = 0; g < sub_groups; ++g) {
            total += xchg[(g * ROW_TILE + r) * T16_COLS + col];
          }
          out_row[col] = float_to_scalar<out_t>(total);
        }
      }
    }
  }
}

template <typename scalar_t, typename out_t>
__global__ __launch_bounds__(128, 4) void q8_0_t16_dual_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int total_tiles_a = static_cast<int>(out_features_a / T16_COLS);
  const int out_tile_global = static_cast<int>(blockIdx.x);
  const bool use_b = out_tile_global >= total_tiles_a;
  const int local_tile = use_b ? (out_tile_global - total_tiles_a) : out_tile_global;
  const int row = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  const uint8_t* __restrict__ tiles = use_b ? tiles_b : tiles_a;
  const int64_t out_stride = out_features_a + out_features_b;
  const int64_t out_base = use_b ? out_features_a : 0;
  const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
  float acc[T16_COLS];
#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    acc[col] = 0.0f;
  }

  for (int64_t k = tid; k < in_features; k += blockDim.x) {
    const int64_t block_idx = k / Q8_0_BLOCK;
    const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
    const uint8_t* __restrict__ tile =
        tiles + (static_cast<int64_t>(local_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
    const int8_t* __restrict__ q = reinterpret_cast<const int8_t*>(tile + T16_D_BYTES + lane * T16_COLS);
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
    float d[T16_COLS];
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      d[col] = fp16_bytes_to_float(tile + col * 2);
    }
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      acc[col] += xv * (d[col] * static_cast<float>(q[col]));
    }
  }

#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    GGUF_T16_WAVE_REDUCE(acc[col]);
  }

  __shared__ float xchg[4 * T16_COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      xchg[sub_id * T16_COLS + col] = acc[col];
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
    out_t* __restrict__ out_row = out + static_cast<int64_t>(row) * out_stride + out_base + local_tile * T16_COLS;
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      float total = 0.0f;
      for (int g = 0; g < sub_groups; ++g) {
        total += xchg[g * T16_COLS + col];
      }
      out_row[col] = float_to_scalar<out_t>(total);
    }
  }
}

template <typename scalar_t, typename out_t, bool WAVE_BLOCK_INDEX>
__global__ __launch_bounds__(1024, 1) void q8_0_t16_dual_split_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int total_tiles_a = static_cast<int>(out_features_a / T16_COLS);
  const int out_tile_global = static_cast<int>(blockIdx.x);
  const bool use_b = out_tile_global >= total_tiles_a;
  const int local_tile = use_b ? (out_tile_global - total_tiles_a) : out_tile_global;
  const int row = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  const uint8_t* __restrict__ tiles = use_b ? tiles_b : tiles_a;
  out_t* __restrict__ out = use_b ? out_b : out_a;
  const int64_t out_features = use_b ? out_features_b : out_features_a;
  const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
  float acc[T16_COLS];
#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    acc[col] = 0.0f;
  }

  if constexpr (WAVE_BLOCK_INDEX) {
    const int lane = tid & (Q8_0_BLOCK - 1);
    const int wave = tid / Q8_0_BLOCK;
    const int waves = blockDim.x / Q8_0_BLOCK;
    for (int64_t block_idx = wave; block_idx < blocks_per_row; block_idx += waves) {
      const int64_t k = block_idx * Q8_0_BLOCK + lane;
      const uint8_t* __restrict__ tile =
          tiles + (static_cast<int64_t>(local_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
      const half16_t d_h = *reinterpret_cast<const half16_t*>(tile);
      const uint4 qv = *reinterpret_cast<const uint4*>(tile + T16_D_BYTES + lane * T16_COLS);
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
      for (int col = 0; col < T16_COLS; ++col) {
        const float d = static_cast<float>(d_h[col]);
        const int8_t q_col = static_cast<int8_t>(
            (qw[col >> 2] >> ((col & 3) * 8)) & 0xFFu);
        acc[col] += xv * (d * static_cast<float>(q_col));
      }
    }
  } else {
    for (int64_t k = tid; k < in_features; k += blockDim.x) {
      const int64_t block_idx = k / Q8_0_BLOCK;
      const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
      const uint8_t* __restrict__ tile =
          tiles + (static_cast<int64_t>(local_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
      const half16_t d_h = *reinterpret_cast<const half16_t*>(tile);
      const uint4 qv = *reinterpret_cast<const uint4*>(tile + T16_D_BYTES + lane * T16_COLS);
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
      for (int col = 0; col < T16_COLS; ++col) {
        const float d = static_cast<float>(d_h[col]);
        const int8_t q_col = static_cast<int8_t>(
            (qw[col >> 2] >> ((col & 3) * 8)) & 0xFFu);
        acc[col] += xv * (d * static_cast<float>(q_col));
      }
    }
  }

#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    GGUF_T16_WAVE_REDUCE(acc[col]);
  }

  // Sized for the widest block this owner accepts (1024 threads = 32
  // waves); the reduction below walks blockDim.x >> 5 groups, so a
  // fixed four-wave buffer would silently drop the extra waves.
  __shared__ float xchg[32 * T16_COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      xchg[sub_id * T16_COLS + col] = acc[col];
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
    out_t* __restrict__ out_row = out + static_cast<int64_t>(row) * out_features + local_tile * T16_COLS;
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      float total = 0.0f;
      for (int g = 0; g < sub_groups; ++g) {
        total += xchg[g * T16_COLS + col];
      }
      out_row[col] = float_to_scalar<out_t>(total);
    }
  }
}

template <typename scalar_t, typename out_t, int ROW_TILE>
__global__ __launch_bounds__(128, 2) void q8_0_t16_dual_split_rowtile_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int total_tiles_a = static_cast<int>(out_features_a / T16_COLS);
  const int out_tile_global = static_cast<int>(blockIdx.x);
  const bool use_b = out_tile_global >= total_tiles_a;
  const int local_tile = use_b ? (out_tile_global - total_tiles_a) : out_tile_global;
  const int row0 = static_cast<int>(blockIdx.y) * ROW_TILE;
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  const uint8_t* __restrict__ tiles = use_b ? tiles_b : tiles_a;
  out_t* __restrict__ out = use_b ? out_b : out_a;
  const int64_t out_features = use_b ? out_features_b : out_features_a;
  float acc[ROW_TILE][T16_COLS];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      acc[r][col] = 0.0f;
    }
  }

  for (int64_t k = tid; k < in_features; k += blockDim.x) {
    const int64_t block_idx = k / Q8_0_BLOCK;
    const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
    const uint8_t* __restrict__ tile =
        tiles + (static_cast<int64_t>(local_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
    const int8_t* __restrict__ q = reinterpret_cast<const int8_t*>(tile + T16_D_BYTES + lane * T16_COLS);
    float d[T16_COLS];
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      d[col] = fp16_bytes_to_float(tile + col * 2);
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
        const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
        for (int col = 0; col < T16_COLS; ++col) {
          acc[r][col] += xv * (d[col] * static_cast<float>(q[col]));
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      GGUF_T16_WAVE_REDUCE(acc[r][col]);
    }
  }

  __shared__ float xchg[4 * ROW_TILE * T16_COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
      for (int col = 0; col < T16_COLS; ++col) {
        xchg[(sub_id * ROW_TILE + r) * T16_COLS + col] = acc[r][col];
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        out_t* __restrict__ out_row = out + static_cast<int64_t>(row) * out_features + local_tile * T16_COLS;
#pragma unroll
        for (int col = 0; col < T16_COLS; ++col) {
          float total = 0.0f;
          for (int g = 0; g < sub_groups; ++g) {
            total += xchg[(g * ROW_TILE + r) * T16_COLS + col];
          }
          out_row[col] = float_to_scalar<out_t>(total);
        }
      }
    }
  }
}

template <typename scalar_t, typename out_t, int ROW_TILE>
__global__ __launch_bounds__(128, 2) void q8_0_t16_dual_split_rowtile_col8_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  constexpr int COLS = 8;
  const int total_col_tiles_a = static_cast<int>(out_features_a / COLS);
  const int out_col_tile_global = static_cast<int>(blockIdx.x);
  const bool use_b = out_col_tile_global >= total_col_tiles_a;
  const int local_col_tile = use_b ? out_col_tile_global - total_col_tiles_a : out_col_tile_global;
  const int local_t16_tile = local_col_tile >> 1;
  const int col_base = (local_col_tile & 1) * COLS;
  const int row0 = static_cast<int>(blockIdx.y) * ROW_TILE;
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  const uint8_t* __restrict__ tiles = use_b ? tiles_b : tiles_a;
  out_t* __restrict__ out = use_b ? out_b : out_a;
  const int64_t out_features = use_b ? out_features_b : out_features_a;
  float acc[ROW_TILE][COLS];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < COLS; ++col) acc[r][col] = 0.0f;
  }

  for (int64_t k = tid; k < in_features; k += blockDim.x) {
    const int64_t block_idx = k / Q8_0_BLOCK;
    const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
    const uint8_t* __restrict__ tile =
        tiles + (static_cast<int64_t>(local_t16_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
    const int8_t* __restrict__ q =
        reinterpret_cast<const int8_t*>(tile + T16_D_BYTES + lane * T16_COLS + col_base);
    float d[COLS];
#pragma unroll
    for (int col = 0; col < COLS; ++col) {
      d[col] = fp16_bytes_to_float(tile + (col_base + col) * 2);
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
        const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
        for (int col = 0; col < COLS; ++col) {
          acc[r][col] += xv * (d[col] * static_cast<float>(q[col]));
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < COLS; ++col) GGUF_T16_WAVE_REDUCE(acc[r][col]);
  }

  __shared__ float xchg[4 * ROW_TILE * COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
      for (int col = 0; col < COLS; ++col) {
        xchg[(sub_id * ROW_TILE + r) * COLS + col] = acc[r][col];
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        out_t* __restrict__ out_row =
            out + static_cast<int64_t>(row) * out_features + local_col_tile * COLS;
#pragma unroll
        for (int col = 0; col < COLS; ++col) {
          float total = 0.0f;
          for (int g = 0; g < sub_groups; ++g) {
            total += xchg[(g * ROW_TILE + r) * COLS + col];
          }
          out_row[col] = float_to_scalar<out_t>(total);
        }
      }
    }
  }
}

template <typename scalar_t, typename out_t>
__global__ __launch_bounds__(128, 4) void q8_0_t16_triple_split_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    const uint8_t* __restrict__ tiles_c,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    out_t* __restrict__ out_c,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t out_features_c) {
  const int total_tiles_a = static_cast<int>(out_features_a / T16_COLS);
  const int total_tiles_b = static_cast<int>(out_features_b / T16_COLS);
  const int out_tile_global = static_cast<int>(blockIdx.x);
  const bool use_b = out_tile_global >= total_tiles_a && out_tile_global < (total_tiles_a + total_tiles_b);
  const bool use_c = out_tile_global >= (total_tiles_a + total_tiles_b);
  const int local_tile = use_c ? (out_tile_global - total_tiles_a - total_tiles_b)
                               : (use_b ? (out_tile_global - total_tiles_a) : out_tile_global);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  const uint8_t* __restrict__ tiles = use_c ? tiles_c : (use_b ? tiles_b : tiles_a);
  out_t* __restrict__ out = use_c ? out_c : (use_b ? out_b : out_a);
  const int64_t out_features = use_c ? out_features_c : (use_b ? out_features_b : out_features_a);
  const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
  float acc[T16_COLS];
#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    acc[col] = 0.0f;
  }

  for (int64_t k = tid; k < in_features; k += blockDim.x) {
    const int64_t block_idx = k / Q8_0_BLOCK;
    const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
    const uint8_t* __restrict__ tile =
        tiles + (static_cast<int64_t>(local_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
    const int8_t* __restrict__ q = reinterpret_cast<const int8_t*>(tile + T16_D_BYTES + lane * T16_COLS);
    const float xv = scalar_to_float<scalar_t>(x_row[k]);
    float d[T16_COLS];
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      d[col] = fp16_bytes_to_float(tile + col * 2);
    }
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      acc[col] += xv * (d[col] * static_cast<float>(q[col]));
    }
  }

#pragma unroll
  for (int col = 0; col < T16_COLS; ++col) {
    GGUF_T16_WAVE_REDUCE(acc[col]);
  }

  __shared__ float xchg[4 * T16_COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      xchg[sub_id * T16_COLS + col] = acc[col];
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
    out_t* __restrict__ out_row = out + static_cast<int64_t>(row) * out_features + local_tile * T16_COLS;
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      float total = 0.0f;
      for (int g = 0; g < sub_groups; ++g) {
        total += xchg[g * T16_COLS + col];
      }
      out_row[col] = float_to_scalar<out_t>(total);
    }
  }
}

template <typename scalar_t, typename out_t, int ROW_TILE>
__global__ __launch_bounds__(128, 2) void q8_0_t16_triple_split_rowtile_gemv_kernel(
    const scalar_t* __restrict__ x,
    const uint8_t* __restrict__ tiles_a,
    const uint8_t* __restrict__ tiles_b,
    const uint8_t* __restrict__ tiles_c,
    out_t* __restrict__ out_a,
    out_t* __restrict__ out_b,
    out_t* __restrict__ out_c,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t out_features_c) {
  const int total_tiles_a = static_cast<int>(out_features_a / T16_COLS);
  const int total_tiles_b = static_cast<int>(out_features_b / T16_COLS);
  const int out_tile_global = static_cast<int>(blockIdx.x);
  const bool use_b = out_tile_global >= total_tiles_a && out_tile_global < (total_tiles_a + total_tiles_b);
  const bool use_c = out_tile_global >= (total_tiles_a + total_tiles_b);
  const int local_tile = use_c ? (out_tile_global - total_tiles_a - total_tiles_b)
                               : (use_b ? (out_tile_global - total_tiles_a) : out_tile_global);
  const int row0 = static_cast<int>(blockIdx.y) * ROW_TILE;
  const int tid = threadIdx.x;
  const int64_t blocks_per_row = in_features / Q8_0_BLOCK;
  const uint8_t* __restrict__ tiles = use_c ? tiles_c : (use_b ? tiles_b : tiles_a);
  out_t* __restrict__ out = use_c ? out_c : (use_b ? out_b : out_a);
  const int64_t out_features = use_c ? out_features_c : (use_b ? out_features_b : out_features_a);
  float acc[ROW_TILE][T16_COLS];
#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      acc[r][col] = 0.0f;
    }
  }

  for (int64_t k = tid; k < in_features; k += blockDim.x) {
    const int64_t block_idx = k / Q8_0_BLOCK;
    const int lane = static_cast<int>(k & (Q8_0_BLOCK - 1));
    const uint8_t* __restrict__ tile =
        tiles + (static_cast<int64_t>(local_tile) * blocks_per_row + block_idx) * T16_BLOCK_BYTES;
    const int8_t* __restrict__ q = reinterpret_cast<const int8_t*>(tile + T16_D_BYTES + lane * T16_COLS);
    float d[T16_COLS];
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      d[col] = fp16_bytes_to_float(tile + col * 2);
    }
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        const scalar_t* __restrict__ x_row = x + static_cast<int64_t>(row) * in_features;
        const float xv = scalar_to_float<scalar_t>(x_row[k]);
#pragma unroll
        for (int col = 0; col < T16_COLS; ++col) {
          acc[r][col] += xv * (d[col] * static_cast<float>(q[col]));
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
    for (int col = 0; col < T16_COLS; ++col) {
      GGUF_T16_WAVE_REDUCE(acc[r][col]);
    }
  }

  __shared__ float xchg[4 * ROW_TILE * T16_COLS];
  const int sub_id = tid >> 5;
  const int sub_lane = tid & 31;
  if (sub_lane == 0) {
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
#pragma unroll
      for (int col = 0; col < T16_COLS; ++col) {
        xchg[(sub_id * ROW_TILE + r) * T16_COLS + col] = acc[r][col];
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int sub_groups = blockDim.x >> 5;
#pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
      const int row = row0 + r;
      if (row < rows) {
        out_t* __restrict__ out_row = out + static_cast<int64_t>(row) * out_features + local_tile * T16_COLS;
#pragma unroll
        for (int col = 0; col < T16_COLS; ++col) {
          float total = 0.0f;
          for (int g = 0; g < sub_groups; ++g) {
            total += xchg[(g * ROW_TILE + r) * T16_COLS + col];
          }
          out_row[col] = float_to_scalar<out_t>(total);
        }
      }
    }
  }
}

template <typename scalar_t, typename out_t>
int launch_single(const void* x,
                  const void* tiles,
                  void* out,
                  int64_t rows,
                  int64_t in_features,
                  int64_t out_features,
                  int64_t threads,
                  hipStream_t stream) {
  if (!x || !tiles || !out || rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % Q8_0_BLOCK) != 0 || (out_features % T16_COLS) != 0 ||
      !valid_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features / T16_COLS), static_cast<unsigned int>(rows));
  hipLaunchKernelGGL((q8_0_t16_gemv_kernel<scalar_t, out_t>), grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles),
                     reinterpret_cast<out_t*>(out), rows, in_features, out_features);
  return hipGetLastError();
}

template <typename scalar_t, typename out_t, int ROW_TILE>
int launch_single_rowtile(const void* x,
                          const void* tiles,
                          void* out,
                          int64_t rows,
                          int64_t in_features,
                          int64_t out_features,
                          int64_t threads,
                          hipStream_t stream) {
  if (!x || !tiles || !out || rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % Q8_0_BLOCK) != 0 || (out_features % T16_COLS) != 0 ||
      !valid_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>(out_features / T16_COLS),
                  static_cast<unsigned int>((rows + ROW_TILE - 1) / ROW_TILE));
  hipLaunchKernelGGL((q8_0_t16_rowtile_gemv_kernel<scalar_t, out_t, ROW_TILE>), grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles),
                     reinterpret_cast<out_t*>(out), rows, in_features, out_features);
  return hipGetLastError();
}

template <typename scalar_t, typename out_t>
int launch_dual(const void* x,
                const void* tiles_a,
                const void* tiles_b,
                void* out,
                int64_t rows,
                int64_t in_features,
                int64_t out_features_a,
                int64_t out_features_b,
                int64_t threads,
                hipStream_t stream) {
  if (!x || !tiles_a || !tiles_b || !out || rows <= 0 || in_features <= 0 ||
      out_features_a <= 0 || out_features_b <= 0 || (in_features % Q8_0_BLOCK) != 0 ||
      (out_features_a % T16_COLS) != 0 || (out_features_b % T16_COLS) != 0 ||
      !valid_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b) / T16_COLS), static_cast<unsigned int>(rows));
  hipLaunchKernelGGL((q8_0_t16_dual_gemv_kernel<scalar_t, out_t>), grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles_a),
                     reinterpret_cast<const uint8_t*>(tiles_b), reinterpret_cast<out_t*>(out),
                     rows, in_features, out_features_a, out_features_b);
  return hipGetLastError();
}

template <typename scalar_t, typename out_t, bool WAVE_BLOCK_INDEX>
int launch_dual_split(const void* x,
                      const void* tiles_a,
                      const void* tiles_b,
                      void* out_a,
                      void* out_b,
                      int64_t rows,
                      int64_t in_features,
                      int64_t out_features_a,
                      int64_t out_features_b,
                      int64_t threads,
                      hipStream_t stream) {
  if (!x || !tiles_a || !tiles_b || !out_a || !out_b || rows <= 0 || in_features <= 0 ||
      out_features_a <= 0 || out_features_b <= 0 || (in_features % Q8_0_BLOCK) != 0 ||
      (out_features_a % T16_COLS) != 0 || (out_features_b % T16_COLS) != 0 ||
      !valid_split_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b) / T16_COLS), static_cast<unsigned int>(rows));
  hipLaunchKernelGGL((q8_0_t16_dual_split_gemv_kernel<scalar_t, out_t, WAVE_BLOCK_INDEX>),
                     grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles_a),
                     reinterpret_cast<const uint8_t*>(tiles_b), reinterpret_cast<out_t*>(out_a),
                     reinterpret_cast<out_t*>(out_b), rows, in_features, out_features_a,
                     out_features_b);
  return hipGetLastError();
}

template <typename scalar_t, typename out_t, int ROW_TILE>
int launch_dual_split_rowtile(const void* x,
                              const void* tiles_a,
                              const void* tiles_b,
                              void* out_a,
                              void* out_b,
                              int64_t rows,
                              int64_t in_features,
                              int64_t out_features_a,
                              int64_t out_features_b,
                              int64_t threads,
                              hipStream_t stream) {
  if (!x || !tiles_a || !tiles_b || !out_a || !out_b || rows <= 0 || in_features <= 0 ||
      out_features_a <= 0 || out_features_b <= 0 || (in_features % Q8_0_BLOCK) != 0 ||
      (out_features_a % T16_COLS) != 0 || (out_features_b % T16_COLS) != 0 ||
      !valid_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b) / T16_COLS),
                  static_cast<unsigned int>((rows + ROW_TILE - 1) / ROW_TILE));
  hipLaunchKernelGGL((q8_0_t16_dual_split_rowtile_gemv_kernel<scalar_t, out_t, ROW_TILE>), grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles_a),
                     reinterpret_cast<const uint8_t*>(tiles_b), reinterpret_cast<out_t*>(out_a),
                     reinterpret_cast<out_t*>(out_b), rows, in_features, out_features_a,
                     out_features_b);
  return hipGetLastError();
}

template <typename scalar_t, typename out_t, int ROW_TILE>
int launch_dual_split_rowtile_col8(const void* x,
                                   const void* tiles_a,
                                   const void* tiles_b,
                                   void* out_a,
                                   void* out_b,
                                   int64_t rows,
                                   int64_t in_features,
                                   int64_t out_features_a,
                                   int64_t out_features_b,
                                   int64_t threads,
                                   hipStream_t stream) {
  if (!x || !tiles_a || !tiles_b || !out_a || !out_b || rows <= 0 || in_features <= 0 ||
      out_features_a <= 0 || out_features_b <= 0 || (in_features % Q8_0_BLOCK) != 0 ||
      (out_features_a % T16_COLS) != 0 || (out_features_b % T16_COLS) != 0 ||
      !valid_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b) / 8),
                  static_cast<unsigned int>((rows + ROW_TILE - 1) / ROW_TILE));
  hipLaunchKernelGGL((q8_0_t16_dual_split_rowtile_col8_gemv_kernel<scalar_t, out_t, ROW_TILE>),
                     grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles_a),
                     reinterpret_cast<const uint8_t*>(tiles_b), reinterpret_cast<out_t*>(out_a),
                     reinterpret_cast<out_t*>(out_b), rows, in_features, out_features_a,
                     out_features_b);
  return hipGetLastError();
}

template <typename scalar_t, typename out_t>
int launch_triple_split(const void* x,
                        const void* tiles_a,
                        const void* tiles_b,
                        const void* tiles_c,
                        void* out_a,
                        void* out_b,
                        void* out_c,
                        int64_t rows,
                        int64_t in_features,
                        int64_t out_features_a,
                        int64_t out_features_b,
                        int64_t out_features_c,
                        int64_t threads,
                        hipStream_t stream) {
  if (!x || !tiles_a || !tiles_b || !tiles_c || !out_a || !out_b || !out_c || rows <= 0 || in_features <= 0 ||
      out_features_a <= 0 || out_features_b <= 0 || out_features_c <= 0 || (in_features % Q8_0_BLOCK) != 0 ||
      (out_features_a % T16_COLS) != 0 || (out_features_b % T16_COLS) != 0 ||
      (out_features_c % T16_COLS) != 0 || !valid_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b + out_features_c) / T16_COLS), static_cast<unsigned int>(rows));
  hipLaunchKernelGGL((q8_0_t16_triple_split_gemv_kernel<scalar_t, out_t>), grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles_a),
                     reinterpret_cast<const uint8_t*>(tiles_b), reinterpret_cast<const uint8_t*>(tiles_c),
                     reinterpret_cast<out_t*>(out_a), reinterpret_cast<out_t*>(out_b),
                     reinterpret_cast<out_t*>(out_c), rows, in_features, out_features_a,
                     out_features_b, out_features_c);
  return hipGetLastError();
}

template <typename scalar_t, typename out_t, int ROW_TILE>
int launch_triple_split_rowtile(const void* x,
                                const void* tiles_a,
                                const void* tiles_b,
                                const void* tiles_c,
                                void* out_a,
                                void* out_b,
                                void* out_c,
                                int64_t rows,
                                int64_t in_features,
                                int64_t out_features_a,
                                int64_t out_features_b,
                                int64_t out_features_c,
                                int64_t threads,
                                hipStream_t stream) {
  if (!x || !tiles_a || !tiles_b || !tiles_c || !out_a || !out_b || !out_c || rows <= 0 || in_features <= 0 ||
      out_features_a <= 0 || out_features_b <= 0 || out_features_c <= 0 || (in_features % Q8_0_BLOCK) != 0 ||
      (out_features_a % T16_COLS) != 0 || (out_features_b % T16_COLS) != 0 ||
      (out_features_c % T16_COLS) != 0 || !valid_threads(threads)) {
    return hipErrorInvalidValue;
  }
  const dim3 block(static_cast<unsigned int>(threads));
  const dim3 grid(static_cast<unsigned int>((out_features_a + out_features_b + out_features_c) / T16_COLS),
                  static_cast<unsigned int>((rows + ROW_TILE - 1) / ROW_TILE));
  hipLaunchKernelGGL((q8_0_t16_triple_split_rowtile_gemv_kernel<scalar_t, out_t, ROW_TILE>), grid, block, 0, stream,
                     reinterpret_cast<const scalar_t*>(x), reinterpret_cast<const uint8_t*>(tiles_a),
                     reinterpret_cast<const uint8_t*>(tiles_b), reinterpret_cast<const uint8_t*>(tiles_c),
                     reinterpret_cast<out_t*>(out_a), reinterpret_cast<out_t*>(out_b),
                     reinterpret_cast<out_t*>(out_c), rows, in_features, out_features_a,
                     out_features_b, out_features_c);
  return hipGetLastError();
}

// Each block reads one T16 weight tile for all eight verification rows.
// Four waves traverse K in the same order as the 128-thread decode kernel.
template <bool TRIPLE>
__global__ __launch_bounds__(128, 2) void q8_0_t16_split_rowtile8_gemv_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, const uint8_t* __restrict__ c,
    uint16_t* __restrict__ ya, uint16_t* __restrict__ yb, uint16_t* __restrict__ yc,
    int in_features, int na, int nb, int nc) {
  const int global_col = blockIdx.x * T16_COLS;
  const bool third = TRIPLE && global_col >= na + nb;
  const bool second = !third && global_col >= na;
  const int col0 = global_col - (third ? na + nb : second ? na : 0);
  const int n = third ? nc : second ? nb : na;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint8_t* tiles = third ? c : second ? b : a;
  uint16_t* y = third ? yc : second ? yb : ya;
  const int blocks = in_features / Q8_0_BLOCK;
  tiles += (col0 / T16_COLS) * blocks * T16_BLOCK_BYTES;
  float acc[8][T16_COLS] = {};
  using bytes16_t = int8_t __attribute__((ext_vector_type(16)));
  for (int i = wave; i < blocks; i += 4) {
    const uint8_t* tile = tiles + i * T16_BLOCK_BYTES;
    const auto d = *reinterpret_cast<const half16_t*>(tile);
    const auto q = *reinterpret_cast<const bytes16_t*>(tile + T16_D_BYTES + lane * T16_COLS);
    float xv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      xv[r] = bf16_bits_to_float(x[r * in_features + i * Q8_0_BLOCK + lane]);
    }
#pragma unroll
    for (int j = 0; j < T16_COLS; ++j) {
      const float w = float(d[j]) * float(q[j]);
#pragma unroll
      for (int r = 0; r < 8; ++r) acc[r][j] += xv[r] * w;
    }
  }
  __shared__ float partial[4][8 * T16_COLS];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
#pragma unroll
    for (int j = 0; j < T16_COLS; ++j) {
      GGUF_T16_WAVE_REDUCE(acc[r][j]);
      if (lane == 0) partial[wave][r * T16_COLS + j] = acc[r][j];
    }
  }
  __syncthreads();
  // One thread per output, with the original wave summation order.
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) total += partial[i][tid];
  y[(tid / T16_COLS) * n + col0 + tid % T16_COLS] = float_to_bf16_bits(total);
}

}  // namespace

extern "C" int hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile8_bf16_bf16_out(
    const void* x, const void* a, const void* b, void* ya, void* yb,
    int64_t rows, int64_t k, int64_t na, int64_t nb, int64_t threads, hipStream_t stream) {
  if (!x || !a || !b || !ya || !yb || rows != 8 || k != 2048 || na != 8192 || nb != 4096 ||
      threads != 128) return hipErrorInvalidValue;
  hipLaunchKernelGGL((q8_0_t16_split_rowtile8_gemv_kernel<false>),
                     dim3((na + nb) / T16_COLS), dim3(128), 0, stream,
                     static_cast<const uint16_t*>(x), static_cast<const uint8_t*>(a),
                     static_cast<const uint8_t*>(b), nullptr, static_cast<uint16_t*>(ya),
                     static_cast<uint16_t*>(yb), nullptr, k, na, nb, 0);
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_t16_triple_gemv_decode_rowtile8_bf16_bf16_out(
    const void* x, const void* a, const void* b, const void* c, void* ya, void* yb, void* yc,
    int64_t rows, int64_t k, int64_t na, int64_t nb, int64_t nc, int64_t threads, hipStream_t stream) {
  if (!x || !a || !b || !c || !ya || !yb || !yc || rows != 8 || k != 2048 || na != 8192 ||
      nb != 512 || nc != 512 || threads != 128) return hipErrorInvalidValue;
  hipLaunchKernelGGL((q8_0_t16_split_rowtile8_gemv_kernel<true>),
                     dim3((na + nb + nc) / T16_COLS), dim3(128), 0, stream,
                     static_cast<const uint16_t*>(x), static_cast<const uint8_t*>(a),
                     static_cast<const uint8_t*>(b), static_cast<const uint8_t*>(c),
                     static_cast<uint16_t*>(ya), static_cast<uint16_t*>(yb),
                     static_cast<uint16_t*>(yc), k, na, nb, nc);
  return hipGetLastError();
}

extern "C" int hipengine_gguf_q8_0_t16_gemv_decode_bf16_bf16_out(
    const void* x, const void* tiles, void* out, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_single<uint16_t, uint16_t>(x, tiles, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_gemv_decode_rowtile4_bf16_bf16_out(
    const void* x, const void* tiles, void* out, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_single_rowtile<uint16_t, uint16_t, 4>(x, tiles, out, rows, in_features,
                                                     out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_gemv_decode_rowtile4_f32_bf16_out(
    const void* x, const void* tiles, void* out, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_single_rowtile<float, uint16_t, 4>(x, tiles, out, rows, in_features,
                                                   out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_gemv_decode_fp16_fp16_out(
    const void* x, const void* tiles, void* out, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_single<half_t, half_t>(x, tiles, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_gemv_decode_f32_bf16_out(
    const void* x, const void* tiles, void* out, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t threads, hipStream_t stream) {
  return launch_single<float, uint16_t>(x, tiles, out, rows, in_features, out_features, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out(
    const void* x, const void* tiles_a, const void* tiles_b, void* out, int64_t rows,
    int64_t in_features, int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_dual<uint16_t, uint16_t>(x, tiles_a, tiles_b, out, rows, in_features,
                                        out_features_a, out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_dual_gate_up_gemv_decode_fp16_fp16_out(
    const void* x, const void* tiles_a, const void* tiles_b, void* out, int64_t rows,
    int64_t in_features, int64_t out_features_a, int64_t out_features_b, int64_t threads,
    hipStream_t stream) {
  return launch_dual<half_t, half_t>(x, tiles_a, tiles_b, out, rows, in_features,
                                    out_features_a, out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out(
    const void* x, const void* tiles_a, const void* tiles_b, void* out_a, void* out_b,
    int64_t rows, int64_t in_features, int64_t out_features_a, int64_t out_features_b,
    int64_t threads, hipStream_t stream) {
  return launch_dual_split<uint16_t, uint16_t, true>(x, tiles_a, tiles_b, out_a, out_b,
                                                    rows, in_features, out_features_a,
                                                    out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_dual_gemv_decode_fp16_fp16_out(
    const void* x, const void* tiles_a, const void* tiles_b, void* out_a, void* out_b,
    int64_t rows, int64_t in_features, int64_t out_features_a, int64_t out_features_b,
    int64_t threads, hipStream_t stream) {
  return launch_dual_split<half_t, half_t, false>(x, tiles_a, tiles_b, out_a, out_b, rows,
                                                 in_features, out_features_a, out_features_b,
                                                 threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile2_bf16_bf16_out(
    const void* x, const void* tiles_a, const void* tiles_b, void* out_a, void* out_b,
    int64_t rows, int64_t in_features, int64_t out_features_a, int64_t out_features_b,
    int64_t threads, hipStream_t stream) {
  return launch_dual_split_rowtile<uint16_t, uint16_t, 2>(x, tiles_a, tiles_b, out_a, out_b,
                                                         rows, in_features, out_features_a,
                                                         out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile4_bf16_bf16_out(
    const void* x, const void* tiles_a, const void* tiles_b, void* out_a, void* out_b,
    int64_t rows, int64_t in_features, int64_t out_features_a, int64_t out_features_b,
    int64_t threads, hipStream_t stream) {
  return launch_dual_split_rowtile<uint16_t, uint16_t, 4>(x, tiles_a, tiles_b, out_a, out_b,
                                                         rows, in_features, out_features_a,
                                                         out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_dual_gemv_decode_rowtile4_col8_bf16_bf16_out(
    const void* x, const void* tiles_a, const void* tiles_b, void* out_a, void* out_b,
    int64_t rows, int64_t in_features, int64_t out_features_a, int64_t out_features_b,
    int64_t threads, hipStream_t stream) {
  return launch_dual_split_rowtile_col8<uint16_t, uint16_t, 4>(
      x, tiles_a, tiles_b, out_a, out_b, rows, in_features, out_features_a,
      out_features_b, threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out(
    const void* x, const void* tiles_a, const void* tiles_b, const void* tiles_c,
    void* out_a, void* out_b, void* out_c, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t out_features_c,
    int64_t threads, hipStream_t stream) {
  return launch_triple_split<uint16_t, uint16_t>(x, tiles_a, tiles_b, tiles_c,
                                                out_a, out_b, out_c, rows,
                                                in_features, out_features_a,
                                                out_features_b, out_features_c,
                                                threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_triple_gemv_decode_rowtile4_bf16_bf16_out(
    const void* x, const void* tiles_a, const void* tiles_b, const void* tiles_c,
    void* out_a, void* out_b, void* out_c, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t out_features_c,
    int64_t threads, hipStream_t stream) {
  return launch_triple_split_rowtile<uint16_t, uint16_t, 4>(x, tiles_a, tiles_b, tiles_c,
                                                           out_a, out_b, out_c, rows,
                                                           in_features, out_features_a,
                                                           out_features_b, out_features_c,
                                                           threads, stream);
}

extern "C" int hipengine_gguf_q8_0_t16_triple_gemv_decode_fp16_fp16_out(
    const void* x, const void* tiles_a, const void* tiles_b, const void* tiles_c,
    void* out_a, void* out_b, void* out_c, int64_t rows, int64_t in_features,
    int64_t out_features_a, int64_t out_features_b, int64_t out_features_c,
    int64_t threads, hipStream_t stream) {
  return launch_triple_split<half_t, half_t>(x, tiles_a, tiles_b, tiles_c,
                                            out_a, out_b, out_c, rows,
                                            in_features, out_features_a,
                                            out_features_b, out_features_c,
                                            threads, stream);
}
