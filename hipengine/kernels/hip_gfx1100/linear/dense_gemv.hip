// Ported from nano-vllm-amd/nanovllm/native/qwen35/paroquant_kernels.py @ 59195ed.
// dense_gemv_out kernel body is preserved; wrappers are hipEngine C ABI.

#include <hip/hip_runtime.h>
#include <stdint.h>

using half_t = _Float16;
using bf16_t = uint16_t;
typedef half_t __attribute__((ext_vector_type(16))) halfx16_t;
typedef bf16_t __attribute__((ext_vector_type(16))) bf16x16_t;
typedef bf16_t __attribute__((ext_vector_type(8))) bf16x8_t;
typedef float __attribute__((ext_vector_type(8))) float8_t;

namespace {

constexpr int kDenseWmmaWave = 32;
constexpr int kDenseWmmaTileM = 16;
constexpr int kDenseWmmaTileN = 16;
constexpr int kDenseWmmaTileK = 16;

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

template <typename scalar_t>
__device__ inline float scalar_to_float(scalar_t value) {
  return static_cast<float>(value);
}

template <>
__device__ inline float scalar_to_float<uint16_t>(uint16_t value) {
  return bf16_bits_to_float(value);
}

template <typename scalar_t>
__device__ inline scalar_t float_to_scalar(float value) {
  return static_cast<scalar_t>(value);
}

template <>
__device__ inline uint16_t float_to_scalar<uint16_t>(float value) {
  return float_to_bf16_bits(value);
}

__device__ inline float8_t dense_wmma_zero_acc() {
  float8_t acc;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] = 0.0f;
  }
  return acc;
}

__device__ inline halfx16_t dense_wmma_zero_halfx16() {
  halfx16_t r;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    r[i] = static_cast<half_t>(0.0f);
  }
  return r;
}

__device__ inline bf16x16_t dense_wmma_zero_bf16x16() {
  bf16x16_t r;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    r[i] = static_cast<bf16_t>(0);
  }
  return r;
}

__device__ inline void dense_wmma_load_half_operands(
    const half_t* __restrict__ x,
    const half_t* __restrict__ weight,
    int64_t x_row,
    int64_t weight_row,
    int64_t k_offset,
    int64_t in_features,
    bool x_in_range,
    bool w_in_range,
    halfx16_t& a_reg,
    halfx16_t& b_reg) {
  a_reg = w_in_range ? *reinterpret_cast<const halfx16_t*>(weight + weight_row * in_features + k_offset)
                     : dense_wmma_zero_halfx16();
  b_reg = x_in_range ? *reinterpret_cast<const halfx16_t*>(x + x_row * in_features + k_offset)
                     : dense_wmma_zero_halfx16();
}

__device__ inline void dense_wmma_load_bf16_operands(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ weight,
    int64_t x_row,
    int64_t weight_row,
    int64_t k_offset,
    int64_t in_features,
    bool x_in_range,
    bool w_in_range,
    bf16x16_t& a_reg,
    bf16x16_t& b_reg) {
  a_reg = w_in_range ? *reinterpret_cast<const bf16x16_t*>(weight + weight_row * in_features + k_offset)
                     : dense_wmma_zero_bf16x16();
  b_reg = x_in_range ? *reinterpret_cast<const bf16x16_t*>(x + x_row * in_features + k_offset)
                     : dense_wmma_zero_bf16x16();
}

template <typename scalar_t>
struct dense_gemv_vec8_enabled {
  static constexpr bool value = false;
};

template <>
struct dense_gemv_vec8_enabled<uint16_t> {
  static constexpr bool value = true;
};

template <typename scalar_t, typename out_t, bool kFuseResidual>
__global__ void dense_gemv_out_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ residual,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t x_base = row * in_features;
  const int64_t w_base = out_col * in_features;

  float acc = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  if constexpr (dense_gemv_vec8_enabled<scalar_t>::value) {
    if ((in_features & 7) == 0) {
      for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
        bf16x8_t xv;
        bf16x8_t wv;
        __builtin_memcpy(&xv, x + x_base + k_base, sizeof(xv));
        __builtin_memcpy(&wv, weight + w_base + k_base, sizeof(wv));
        float xf[8];
        float wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          xf[i] = bf16_bits_to_float(xv[i]);
          wf[i] = bf16_bits_to_float(wv[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc = fmaf(xf[i], wf[i], acc);
        }
      }
    } else {
      for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
        const scalar_t* x_ptr = x + x_base + k_base;
        const scalar_t* w_ptr = weight + w_base + k_base;
        acc = fmaf(scalar_to_float(x_ptr[0]), scalar_to_float(w_ptr[0]), acc);
        acc = fmaf(scalar_to_float(x_ptr[1]), scalar_to_float(w_ptr[1]), acc);
        acc = fmaf(scalar_to_float(x_ptr[2]), scalar_to_float(w_ptr[2]), acc);
        acc = fmaf(scalar_to_float(x_ptr[3]), scalar_to_float(w_ptr[3]), acc);
        acc = fmaf(scalar_to_float(x_ptr[4]), scalar_to_float(w_ptr[4]), acc);
        acc = fmaf(scalar_to_float(x_ptr[5]), scalar_to_float(w_ptr[5]), acc);
        acc = fmaf(scalar_to_float(x_ptr[6]), scalar_to_float(w_ptr[6]), acc);
        acc = fmaf(scalar_to_float(x_ptr[7]), scalar_to_float(w_ptr[7]), acc);
      }
    }
  } else {
    for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
      const scalar_t* x_ptr = x + x_base + k_base;
      const scalar_t* w_ptr = weight + w_base + k_base;
      acc = fmaf(scalar_to_float(x_ptr[0]), scalar_to_float(w_ptr[0]), acc);
      acc = fmaf(scalar_to_float(x_ptr[1]), scalar_to_float(w_ptr[1]), acc);
      acc = fmaf(scalar_to_float(x_ptr[2]), scalar_to_float(w_ptr[2]), acc);
      acc = fmaf(scalar_to_float(x_ptr[3]), scalar_to_float(w_ptr[3]), acc);
      acc = fmaf(scalar_to_float(x_ptr[4]), scalar_to_float(w_ptr[4]), acc);
      acc = fmaf(scalar_to_float(x_ptr[5]), scalar_to_float(w_ptr[5]), acc);
      acc = fmaf(scalar_to_float(x_ptr[6]), scalar_to_float(w_ptr[6]), acc);
      acc = fmaf(scalar_to_float(x_ptr[7]), scalar_to_float(w_ptr[7]), acc);
    }
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    acc = fmaf(scalar_to_float(x[x_base + in_col]), scalar_to_float(weight[w_base + in_col]), acc);
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const int64_t out_index = row * out_features + out_col;
    if constexpr (kFuseResidual) {
      const scalar_t projected = float_to_scalar<scalar_t>(sdata[0]);
      out[out_index] = float_to_scalar<out_t>(
          scalar_to_float(projected) + scalar_to_float(residual[out_index]));
    } else {
      out[out_index] = float_to_scalar<out_t>(sdata[0]);
    }
  }
}

// E4M3FN (OCP) decode in registers: gfx11 has no packed FP8 conversion, so
// normal codes are reconstructed from their exponent/mantissa fields and the
// rare subnormal/NaN codes take the exact branches below. The weight-only path
// keeps the row scale out of the inner loop and applies it once per output row.
__device__ inline float dense_e4m3fn_bits_to_float(uint32_t code) {
  const uint32_t exponent = (code >> 3) & 0x0FU;
  const uint32_t mantissa = code & 0x07U;
  if (exponent == 0) {
    const float magnitude = static_cast<float>(mantissa) * 0x1p-9f;
    return (code & 0x80U) == 0 ? magnitude : -magnitude;
  }
  if (exponent == 0x0FU && mantissa == 0x07U) {
    return __builtin_nanf("");
  }
  const uint16_t half_bits = static_cast<uint16_t>(
      ((code & 0x7FU) << 7) + 0x2000U + ((code & 0x80U) << 8));
  union {
    uint16_t u16;
    half_t f16;
  } value;
  value.u16 = half_bits;
  return static_cast<float>(value.f16);
}

template <typename out_t>
__global__ void dense_gemv_fp8_out_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ weight,
    const float* __restrict__ scales,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t x_base = row * in_features;
  const int64_t w_base = out_col * in_features;
  float acc = 0.0f;
  if ((in_features & 7) == 0) {
    const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
    const int64_t main_end = (in_features / vec_stride) * vec_stride;
    for (int64_t k_base = static_cast<int64_t>(tid) * 8;
         k_base < main_end;
         k_base += vec_stride) {
      bf16x8_t xv;
      uint64_t wv;
      __builtin_memcpy(&xv, x + x_base + k_base, sizeof(xv));
      __builtin_memcpy(&wv, weight + w_base + k_base, sizeof(wv));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float xf = bf16_bits_to_float(xv[i]);
        const uint32_t code = static_cast<uint32_t>((wv >> (i * 8)) & 0xFFULL);
        acc = fmaf(xf, dense_e4m3fn_bits_to_float(code), acc);
      }
    }
    for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
      const float xf = bf16_bits_to_float(x[x_base + in_col]);
      acc = fmaf(xf, dense_e4m3fn_bits_to_float(weight[w_base + in_col]), acc);
    }
  } else {
    for (int64_t in_col = tid; in_col < in_features; in_col += blockDim.x) {
      const float xf = bf16_bits_to_float(x[x_base + in_col]);
      acc = fmaf(xf, dense_e4m3fn_bits_to_float(weight[w_base + in_col]), acc);
    }
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const float value = sdata[0] * scales[out_col];
    out[row * out_features + out_col] = float_to_scalar<out_t>(value);
  }
}

// Lossless fixed-length 12-bit BF16 decode. Each 8-weight chunk is 12 bytes:
// four raw low bytes, four more raw low bytes, then eight 4-bit sign+offset
// codes (low nibble first). A 4-bit code selects an offset into the per-matrix
// 8-value exponent-high window; out-of-window weights are patched from the
// exact exception trailer before the FMA so accumulation order matches plain
// BF16 GEMV.
__device__ inline void dense_coded_decode8(
    uint32_t low0,
    uint32_t low1,
    uint32_t codes,
    uint32_t base4,
    uint16_t bits[8]) {
  const uint32_t even_offset = codes & 0x07070707U;
  const uint32_t even_sign = (codes & 0x08080808U) << 4;
  const uint32_t odd_offset = (codes >> 4) & 0x07070707U;
  const uint32_t odd_sign = codes & 0x80808080U;
  const uint32_t even_high = (even_sign | even_offset) + base4;
  const uint32_t odd_high = (odd_sign | odd_offset) + base4;
  const uint32_t high_first = __byte_perm(even_high, odd_high, 0x5140);
  const uint32_t high_second = __byte_perm(even_high, odd_high, 0x7362);
  const uint32_t r0 = __byte_perm(low0, high_first, 0x5140);
  const uint32_t r1 = __byte_perm(low0, high_first, 0x7362);
  const uint32_t r2 = __byte_perm(low1, high_second, 0x5140);
  const uint32_t r3 = __byte_perm(low1, high_second, 0x7362);
  bits[0] = static_cast<uint16_t>(r0 & 0xFFFFU);
  bits[1] = static_cast<uint16_t>(r0 >> 16);
  bits[2] = static_cast<uint16_t>(r1 & 0xFFFFU);
  bits[3] = static_cast<uint16_t>(r1 >> 16);
  bits[4] = static_cast<uint16_t>(r2 & 0xFFFFU);
  bits[5] = static_cast<uint16_t>(r2 >> 16);
  bits[6] = static_cast<uint16_t>(r3 & 0xFFFFU);
  bits[7] = static_cast<uint16_t>(r3 >> 16);
}

__device__ inline uint16_t dense_coded_decode_one(
    const uint8_t* __restrict__ row_packed,
    int64_t col,
    uint32_t base) {
  const int64_t chunk = col >> 3;
  const int j = static_cast<int>(col & 7);
  const uint8_t* p = row_packed + chunk * 12;
  const uint32_t low = static_cast<uint32_t>(p[j]);
  const uint32_t code_byte = static_cast<uint32_t>(p[8 + (j >> 1)]);
  const uint32_t code = (code_byte >> ((j & 1) * 4)) & 0x0FU;
  const uint32_t high = ((code & 0x8U) << 4) | (base + (code & 0x7U));
  return static_cast<uint16_t>((high << 8) | low);
}

template <typename out_t, bool kHasExceptions>
__global__ void dense_gemv_coded_out_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ packed,
    int64_t base,
    const int32_t* __restrict__ exception_offsets,
    const int32_t* __restrict__ exception_positions,
    const uint16_t* __restrict__ exception_bits,
    const uint8_t* __restrict__ chunk_bitmap,
    int64_t bitmap_bytes,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t x_base = row * in_features;
  const int64_t packed_row_bytes = (in_features / 8) * 12;
  const uint8_t* __restrict__ row_packed = packed + out_col * packed_row_bytes;
  const uint32_t base_u = static_cast<uint32_t>(base);
  const uint32_t base4 = base_u * 0x01010101U;
  const int32_t exc_begin = kHasExceptions ? exception_offsets[out_col] : 0;
  const int32_t exc_end = kHasExceptions ? exception_offsets[out_col + 1] : 0;
  const uint8_t* __restrict__ row_bitmap =
      kHasExceptions ? chunk_bitmap + out_col * bitmap_bytes : nullptr;
  float acc = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8;
       k_base < main_end;
       k_base += vec_stride) {
    const uint8_t* p = row_packed + (k_base / 8) * 12;
    uint32_t low0;
    uint32_t low1;
    uint32_t codes;
    __builtin_memcpy(&low0, p, sizeof(uint32_t));
    __builtin_memcpy(&low1, p + 4, sizeof(uint32_t));
    __builtin_memcpy(&codes, p + 8, sizeof(uint32_t));
    uint16_t wbits[8];
    dense_coded_decode8(low0, low1, codes, base4, wbits);
    if constexpr (kHasExceptions) {
      const int64_t chunk = k_base >> 3;
      if ((row_bitmap[chunk >> 3] >> (chunk & 7)) & 1U) {
        for (int32_t e = exc_begin; e < exc_end; ++e) {
          const int32_t pos = exception_positions[e];
          if (pos < k_base) {
            continue;
          }
          if (pos >= k_base + 8) {
            break;
          }
          wbits[pos - k_base] = exception_bits[e];
        }
      }
    }
    bf16x8_t xv;
    __builtin_memcpy(&xv, x + x_base + k_base, sizeof(xv));
    float xf[8];
    float wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xf[i] = bf16_bits_to_float(xv[i]);
      wf[i] = bf16_bits_to_float(wbits[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc = fmaf(xf[i], wf[i], acc);
    }
  }
  for (int64_t in_col = main_end + tid;
       in_col < in_features;
       in_col += blockDim.x) {
    uint16_t wbits = dense_coded_decode_one(row_packed, in_col, base_u);
    if constexpr (kHasExceptions) {
      const int64_t chunk = in_col >> 3;
      if ((row_bitmap[chunk >> 3] >> (chunk & 7)) & 1U) {
        for (int32_t e = exc_begin; e < exc_end; ++e) {
          const int32_t pos = exception_positions[e];
          if (pos == in_col) {
            wbits = exception_bits[e];
            break;
          }
          if (pos > in_col) {
            break;
          }
        }
      }
    }
    acc = fmaf(
        bf16_bits_to_float(x[x_base + in_col]),
        bf16_bits_to_float(wbits),
        acc);
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[row * out_features + out_col] = float_to_scalar<out_t>(sdata[0]);
  }
}

// Four waves retain the same 256 virtual partitions with only two partials per
// physical thread. The register add is the original s=128 step; LDS preserves
// s=64 and s=32 before the exact first-wave shuffle tree.
template <typename scalar_t>
__launch_bounds__(128, 4)
__global__ void dense_gemv_virtual256_local128_out_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ out,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  constexpr int kVirtualThreads = 256;
  constexpr int kValuesPerThread = 8;
  constexpr int kVirtualStride = kVirtualThreads * kValuesPerThread;
  const int64_t main_end = (in_features / kVirtualStride) * kVirtualStride;
#pragma unroll
  for (int virtual_half = 0; virtual_half < 2; ++virtual_half) {
    const int64_t virtual_tid = tid + 128 * virtual_half;
    float& acc = virtual_half == 0 ? acc0 : acc1;
    for (int64_t k_base = virtual_tid * kValuesPerThread;
         k_base < main_end;
         k_base += kVirtualStride) {
      const scalar_t* x_ptr = x + k_base;
      const scalar_t* w_ptr = weight + w_base + k_base;
      acc = fmaf(scalar_to_float(x_ptr[0]), scalar_to_float(w_ptr[0]), acc);
      acc = fmaf(scalar_to_float(x_ptr[1]), scalar_to_float(w_ptr[1]), acc);
      acc = fmaf(scalar_to_float(x_ptr[2]), scalar_to_float(w_ptr[2]), acc);
      acc = fmaf(scalar_to_float(x_ptr[3]), scalar_to_float(w_ptr[3]), acc);
      acc = fmaf(scalar_to_float(x_ptr[4]), scalar_to_float(w_ptr[4]), acc);
      acc = fmaf(scalar_to_float(x_ptr[5]), scalar_to_float(w_ptr[5]), acc);
      acc = fmaf(scalar_to_float(x_ptr[6]), scalar_to_float(w_ptr[6]), acc);
      acc = fmaf(scalar_to_float(x_ptr[7]), scalar_to_float(w_ptr[7]), acc);
    }
    for (int64_t in_col = main_end + virtual_tid;
         in_col < in_features;
         in_col += kVirtualThreads) {
      acc = fmaf(
          scalar_to_float(x[in_col]),
          scalar_to_float(weight[w_base + in_col]),
          acc);
    }
  }

  __shared__ float sdata[128];
  sdata[tid] = acc0 + acc1;
  __syncthreads();
  if (tid < 64) {
    sdata[tid] += sdata[tid + 64];
  }
  __syncthreads();
  if (tid < 32) {
    sdata[tid] += sdata[tid + 32];
  }
  __syncthreads();
  if (tid < 32) {
    float sum = sdata[tid];
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down(sum, offset);
    }
    if (tid == 0) {
      out[out_col] = float_to_scalar<scalar_t>(sum);
    }
  }
}

// Small-row sibling of virtual256_out. Four physical waves retain every one
// of the local256 rowtile's arithmetic partitions for each row. The register
// pair add is exactly s=128; LDS preserves s=64/32 before the unchanged first-
// wave 16..1 tree. Weight values remain shared across verifier rows.
template <typename scalar_t, int ROW_TILE>
__launch_bounds__(128, 4)
__global__ void dense_gemv_virtual256_local128_rowtile_out_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;
  float acc_lo[ROW_TILE];
  float acc_hi[ROW_TILE];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
    acc_lo[row] = 0.0f;
    acc_hi[row] = 0.0f;
  }

  constexpr int kVirtualThreads = 256;
  constexpr int kValuesPerThread = 8;
  constexpr int kVirtualStride = kVirtualThreads * kValuesPerThread;
  const int64_t main_end = (in_features / kVirtualStride) * kVirtualStride;
#pragma unroll
  for (int virtual_half = 0; virtual_half < 2; ++virtual_half) {
    const int64_t virtual_tid = tid + 128 * virtual_half;
    float* __restrict__ partial = virtual_half == 0 ? acc_lo : acc_hi;
    for (int64_t k_base = virtual_tid * kValuesPerThread;
         k_base < main_end;
         k_base += kVirtualStride) {
      const scalar_t* __restrict__ w_ptr = weight + w_base + k_base;
      const float w0 = scalar_to_float(w_ptr[0]);
      const float w1 = scalar_to_float(w_ptr[1]);
      const float w2 = scalar_to_float(w_ptr[2]);
      const float w3 = scalar_to_float(w_ptr[3]);
      const float w4 = scalar_to_float(w_ptr[4]);
      const float w5 = scalar_to_float(w_ptr[5]);
      const float w6 = scalar_to_float(w_ptr[6]);
      const float w7 = scalar_to_float(w_ptr[7]);
#pragma unroll
      for (int row = 0; row < ROW_TILE; ++row) {
        if (row < rows) {
          const scalar_t* __restrict__ x_ptr =
              x + static_cast<int64_t>(row) * in_features + k_base;
          partial[row] = fmaf(scalar_to_float(x_ptr[0]), w0, partial[row]);
          partial[row] = fmaf(scalar_to_float(x_ptr[1]), w1, partial[row]);
          partial[row] = fmaf(scalar_to_float(x_ptr[2]), w2, partial[row]);
          partial[row] = fmaf(scalar_to_float(x_ptr[3]), w3, partial[row]);
          partial[row] = fmaf(scalar_to_float(x_ptr[4]), w4, partial[row]);
          partial[row] = fmaf(scalar_to_float(x_ptr[5]), w5, partial[row]);
          partial[row] = fmaf(scalar_to_float(x_ptr[6]), w6, partial[row]);
          partial[row] = fmaf(scalar_to_float(x_ptr[7]), w7, partial[row]);
        }
      }
    }
    for (int64_t in_col = main_end + virtual_tid;
         in_col < in_features;
         in_col += kVirtualThreads) {
      const float w = scalar_to_float(weight[w_base + in_col]);
#pragma unroll
      for (int row = 0; row < ROW_TILE; ++row) {
        if (row < rows) {
          partial[row] = fmaf(
              scalar_to_float(x[static_cast<int64_t>(row) * in_features + in_col]),
              w,
              partial[row]);
        }
      }
    }
  }

  __shared__ float sdata[ROW_TILE][128];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
    sdata[row][tid] = acc_lo[row] + acc_hi[row];
  }
  __syncthreads();
  if (tid < 64) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      sdata[row][tid] += sdata[row][tid + 64];
    }
  }
  __syncthreads();
  if (tid < 32) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      sdata[row][tid] += sdata[row][tid + 32];
    }
  }
  __syncthreads();
  if (tid < 32) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      float sum = sdata[row][tid];
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down(sum, offset);
      }
      if (tid == 0 && row < rows) {
        out[static_cast<int64_t>(row) * out_features + out_col] =
            float_to_scalar<scalar_t>(sum);
      }
    }
  }
}


// Full four-row tile without per-row bounds checks, with aligned 16-byte
// weight and activation loads. Keeps each row's k_base traversal and
// reduction tree identical to dense_gemv_rowtile_out_kernel.
__global__ void dense_gemv_rowtile4_full_out_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;
  const uint16_t* __restrict__ x0 = x;
  const uint16_t* __restrict__ x1 = x + in_features;
  const uint16_t* __restrict__ x2 = x + 2 * in_features;
  const uint16_t* __restrict__ x3 = x + 3 * in_features;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    bf16x8_t wv;
    __builtin_memcpy(&wv, weight + w_base + k_base, sizeof(wv));
    float w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = bf16_bits_to_float(wv[i]);
    bf16x8_t xv0, xv1, xv2, xv3;
    __builtin_memcpy(&xv0, x0 + k_base, sizeof(xv0));
    __builtin_memcpy(&xv1, x1 + k_base, sizeof(xv1));
    __builtin_memcpy(&xv2, x2 + k_base, sizeof(xv2));
    __builtin_memcpy(&xv3, x3 + k_base, sizeof(xv3));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0 = fmaf(bf16_bits_to_float(xv0[i]), w[i], acc0);
      acc1 = fmaf(bf16_bits_to_float(xv1[i]), w[i], acc1);
      acc2 = fmaf(bf16_bits_to_float(xv2[i]), w[i], acc2);
      acc3 = fmaf(bf16_bits_to_float(xv3[i]), w[i], acc3);
    }
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
    acc0 = fmaf(bf16_bits_to_float(x0[in_col]), w, acc0);
    acc1 = fmaf(bf16_bits_to_float(x1[in_col]), w, acc1);
    acc2 = fmaf(bf16_bits_to_float(x2[in_col]), w, acc2);
    acc3 = fmaf(bf16_bits_to_float(x3[in_col]), w, acc3);
  }
  __shared__ float sdata[4][256];
  sdata[0][tid] = acc0;
  sdata[1][tid] = acc1;
  sdata[2][tid] = acc2;
  sdata[3][tid] = acc3;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[0][tid] += sdata[0][tid + s];
      sdata[1][tid] += sdata[1][tid + s];
      sdata[2][tid] += sdata[2][tid + s];
      sdata[3][tid] += sdata[3][tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[out_col] = float_to_bf16_bits(sdata[0][0]);
    out[out_features + out_col] = float_to_bf16_bits(sdata[1][0]);
    out[2 * out_features + out_col] = float_to_bf16_bits(sdata[2][0]);
    out[3 * out_features + out_col] = float_to_bf16_bits(sdata[3][0]);
  }
}

// General BF16 rowtile for 8/16-row tiles: one aligned weight read feeds all
// rows while keeping each row's k traversal and reduction tree identical to
// the four-row full tile.
template <int ROW_TILE, bool FULL = false>
__global__ void dense_gemv_rowtile_bf16_out_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;
  float acc[ROW_TILE];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
    acc[row] = 0.0f;
  }

  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    bf16x8_t wv;
    __builtin_memcpy(&wv, weight + w_base + k_base, sizeof(wv));
    float w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = bf16_bits_to_float(wv[i]);
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      if (FULL || row < rows) {
        bf16x8_t xv;
        __builtin_memcpy(&xv, x + static_cast<int64_t>(row) * in_features + k_base, sizeof(xv));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[row] = fmaf(bf16_bits_to_float(xv[i]), w[i], acc[row]);
        }
      }
    }
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      if (FULL || row < rows) {
        acc[row] = fmaf(
            bf16_bits_to_float(x[static_cast<int64_t>(row) * in_features + in_col]),
            w,
            acc[row]);
      }
    }
  }
  __shared__ float sdata[ROW_TILE][256];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
    sdata[row][tid] = acc[row];
  }
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int row = 0; row < ROW_TILE; ++row) {
        sdata[row][tid] += sdata[row][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      if (FULL || row < rows) {
        out[static_cast<int64_t>(row) * out_features + out_col] =
            float_to_bf16_bits(sdata[row][0]);
      }
    }
  }
}

template <typename scalar_t, int ROW_TILE>
__global__ void dense_gemv_rowtile_out_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;

  float acc[ROW_TILE];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
    acc[row] = 0.0f;
  }

  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    const scalar_t* w_ptr = weight + w_base + k_base;
    const float w0 = scalar_to_float(w_ptr[0]);
    const float w1 = scalar_to_float(w_ptr[1]);
    const float w2 = scalar_to_float(w_ptr[2]);
    const float w3 = scalar_to_float(w_ptr[3]);
    const float w4 = scalar_to_float(w_ptr[4]);
    const float w5 = scalar_to_float(w_ptr[5]);
    const float w6 = scalar_to_float(w_ptr[6]);
    const float w7 = scalar_to_float(w_ptr[7]);
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      if (row < rows) {
        const scalar_t* x_ptr = x + static_cast<int64_t>(row) * in_features + k_base;
        acc[row] = fmaf(scalar_to_float(x_ptr[0]), w0, acc[row]);
        acc[row] = fmaf(scalar_to_float(x_ptr[1]), w1, acc[row]);
        acc[row] = fmaf(scalar_to_float(x_ptr[2]), w2, acc[row]);
        acc[row] = fmaf(scalar_to_float(x_ptr[3]), w3, acc[row]);
        acc[row] = fmaf(scalar_to_float(x_ptr[4]), w4, acc[row]);
        acc[row] = fmaf(scalar_to_float(x_ptr[5]), w5, acc[row]);
        acc[row] = fmaf(scalar_to_float(x_ptr[6]), w6, acc[row]);
        acc[row] = fmaf(scalar_to_float(x_ptr[7]), w7, acc[row]);
      }
    }
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const float w = scalar_to_float(weight[w_base + in_col]);
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      if (row < rows) {
        acc[row] = fmaf(
            scalar_to_float(x[static_cast<int64_t>(row) * in_features + in_col]),
            w,
            acc[row]);
      }
    }
  }

  __shared__ float sdata[ROW_TILE][256];
#pragma unroll
  for (int row = 0; row < ROW_TILE; ++row) {
    sdata[row][tid] = acc[row];
  }
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int row = 0; row < ROW_TILE; ++row) {
        sdata[row][tid] += sdata[row][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int row = 0; row < ROW_TILE; ++row) {
      if (row < rows) {
        out[static_cast<int64_t>(row) * out_features + out_col] =
            float_to_scalar<scalar_t>(sdata[row][0]);
      }
    }
  }
}


__global__ void dense_gemv_bf16_f32w_bf16_out_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t x_base = row * in_features;
  const int64_t w_base = out_col * in_features;

  float acc = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    const uint16_t* x_ptr = x + x_base + k_base;
    const float* w_ptr = weight + w_base + k_base;
    acc = fmaf(bf16_bits_to_float(x_ptr[0]), w_ptr[0], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[1]), w_ptr[1], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[2]), w_ptr[2], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[3]), w_ptr[3], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[4]), w_ptr[4], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[5]), w_ptr[5], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[6]), w_ptr[6], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[7]), w_ptr[7], acc);
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    acc = fmaf(bf16_bits_to_float(x[x_base + in_col]), weight[w_base + in_col], acc);
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[row * out_features + out_col] = float_to_bf16_bits(sdata[0]);
  }
}

__global__ void dense_gemv_f32_bf16w_f32_out_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ weight,
    float* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t x_base = row * in_features;
  const int64_t w_base = out_col * in_features;

  float acc = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    const float* x_ptr = x + x_base + k_base;
    const uint16_t* w_ptr = weight + w_base + k_base;
    acc = fmaf(x_ptr[0], bf16_bits_to_float(w_ptr[0]), acc);
    acc = fmaf(x_ptr[1], bf16_bits_to_float(w_ptr[1]), acc);
    acc = fmaf(x_ptr[2], bf16_bits_to_float(w_ptr[2]), acc);
    acc = fmaf(x_ptr[3], bf16_bits_to_float(w_ptr[3]), acc);
    acc = fmaf(x_ptr[4], bf16_bits_to_float(w_ptr[4]), acc);
    acc = fmaf(x_ptr[5], bf16_bits_to_float(w_ptr[5]), acc);
    acc = fmaf(x_ptr[6], bf16_bits_to_float(w_ptr[6]), acc);
    acc = fmaf(x_ptr[7], bf16_bits_to_float(w_ptr[7]), acc);
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    acc = fmaf(x[x_base + in_col], bf16_bits_to_float(weight[w_base + in_col]), acc);
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[row * out_features + out_col] = sdata[0];
  }
}

// Reuse each BF16 weight across eight prompt rows. The four logical
// partitions per lane preserve the parent's 256-thread K2048 reduction.
__launch_bounds__(64, 4)
__global__ void dense_gemv_bf16w_k2048_rowtile8_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ weight,
    float* __restrict__ out, int n, int rows) {
  constexpr int K = 2048;
  const int tid = threadIdx.x;
  const int col = blockIdx.x;
  const int row = blockIdx.y * 8;
  float acc[8][4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = (i * 64 + tid) * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = bf16_bits_to_float(weight[col * K + k + j]);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (row + r < rows) acc[r][i] = fmaf(x[(row + r) * K + k + j], w, acc[r][i]);
      }
    }
  }
  __shared__ float partial[8][64];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    partial[r][tid] = (acc[r][0] + acc[r][2]) + (acc[r][1] + acc[r][3]);
  }
  __syncthreads();
  if (tid >= 32) return;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float sum = partial[r][tid] + partial[r][tid + 32];
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_down(sum, s, 32);
    if (tid == 0 && row + r < rows) out[(row + r) * n + col] = sum;
  }
}

// Share each FP32 activation load between two output columns, preserving
// the rowtile8 parent's eight FMAs per logical lane and reduction order.
// Aligned GGUF weights supply eight BF16 values in one 16-byte load.
using bf16_weight_bits8 = uint16_t __attribute__((ext_vector_type(8)));
template <bool AlignedWeight>
__launch_bounds__(64, 4)
__global__ void dense_gemv_bf16w_k2048_rowtile8_col2_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ w,
    float* __restrict__ y, int n, int m) {
  constexpr int K = 2048, R = 8, C = 2;
  const int tid = threadIdx.x;
  const int col = blockIdx.x * C, row = blockIdx.y * R;
  float a[R][C][4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = (i * 64 + tid) * 8;
    bf16_weight_bits8 packed[C];
    if constexpr (AlignedWeight) {
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const auto* base = __builtin_assume_aligned(w + (col + c) * K + k, 16);
        __builtin_memcpy(&packed[c], base, sizeof(packed[c]));
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float weights[C];
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const auto bits = AlignedWeight ? packed[c][j] : w[(col + c) * K + k + j];
        weights[c] = bf16_bits_to_float(bits);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (row + r < m) {
          const float input = x[(row + r) * K + k + j];
#pragma unroll
          for (int c = 0; c < C; ++c) a[r][c][i] = fmaf(input, weights[c], a[r][c][i]);
        }
      }
    }
  }
  __shared__ float partial[R][C][64];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < C; ++c)
      partial[r][c][tid] = (a[r][c][0] + a[r][c][2]) + (a[r][c][1] + a[r][c][3]);
  }
  __syncthreads();
  if (tid >= 32) return;
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < C; ++c) {
      float v = partial[r][c][tid] + partial[r][c][tid + 32];
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) v += __shfl_down(v, s, 32);
      if (tid == 0 && row + r < m) y[(row + r) * n + col + c] = v;
    }
  }
}

// Same-input dense-F32 pair for Qwen3.6 linear-attention alpha/beta. Each
// output block preserves the scalar kernel's 256-way FMA and reduction tree;
// combining the two independent grids changes only launch ownership.
__global__ void dense_pair_gemv_bf16_f32w_bf16_out_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight_a,
    const float* __restrict__ weight_b,
    uint16_t* __restrict__ out_a,
    uint16_t* __restrict__ out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t pair_col = blockIdx.x;
  const bool use_b = pair_col >= out_features;
  const int64_t out_col = use_b ? pair_col - out_features : pair_col;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const float* __restrict__ weight = use_b ? weight_b : weight_a;
  uint16_t* __restrict__ out = use_b ? out_b : out_a;
  const int64_t x_base = row * in_features;
  const int64_t w_base = out_col * in_features;

  float acc = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8;
       k_base < main_end;
       k_base += vec_stride) {
    const uint16_t* __restrict__ x_ptr = x + x_base + k_base;
    const float* __restrict__ w_ptr = weight + w_base + k_base;
    acc = fmaf(bf16_bits_to_float(x_ptr[0]), w_ptr[0], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[1]), w_ptr[1], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[2]), w_ptr[2], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[3]), w_ptr[3], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[4]), w_ptr[4], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[5]), w_ptr[5], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[6]), w_ptr[6], acc);
    acc = fmaf(bf16_bits_to_float(x_ptr[7]), w_ptr[7], acc);
  }
  for (int64_t in_col = main_end + tid;
       in_col < in_features;
       in_col += blockDim.x) {
    acc = fmaf(
        bf16_bits_to_float(x[x_base + in_col]),
        weight[w_base + in_col],
        acc);
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[row * out_features + out_col] = float_to_bf16_bits(sdata[0]);
  }
}

// Four verifier rows underfill gfx1100 when all rows share one output block.
// Two rows per block retain 192 production blocks across both 48-column
// matrices while halving each F32 weight stream. Every row keeps the scalar
// kernel's K traversal and local256 reduction order.
__global__ void dense_pair_gemv_bf16_f32w_bf16_out_rowtile2_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight_a,
    const float* __restrict__ weight_b,
    uint16_t* __restrict__ out_a,
    uint16_t* __restrict__ out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t pair_col = blockIdx.x;
  const bool use_b = pair_col >= out_features;
  const int64_t out_col = use_b ? pair_col - out_features : pair_col;
  const int64_t row_base = static_cast<int64_t>(blockIdx.y) * 2;
  const int tid = threadIdx.x;
  const float* __restrict__ weight = use_b ? weight_b : weight_a;
  uint16_t* __restrict__ out = use_b ? out_b : out_a;
  const int64_t w_base = out_col * in_features;

  float acc[2] = {0.0f, 0.0f};
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8;
       k_base < main_end;
       k_base += vec_stride) {
    const float* __restrict__ w_ptr = weight + w_base + k_base;
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        const uint16_t* __restrict__ x_ptr = x + row * in_features + k_base;
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[0]), w_ptr[0], acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[1]), w_ptr[1], acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[2]), w_ptr[2], acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[3]), w_ptr[3], acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[4]), w_ptr[4], acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[5]), w_ptr[5], acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[6]), w_ptr[6], acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[7]), w_ptr[7], acc[local_row]);
      }
    }
  }
  for (int64_t in_col = main_end + tid;
       in_col < in_features;
       in_col += blockDim.x) {
    const float w = weight[w_base + in_col];
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        acc[local_row] = fmaf(
            bf16_bits_to_float(x[row * in_features + in_col]),
            w,
            acc[local_row]);
      }
    }
  }

  __shared__ float sdata[2][256];
#pragma unroll
  for (int local_row = 0; local_row < 2; ++local_row) {
    sdata[local_row][tid] = acc[local_row];
  }
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int local_row = 0; local_row < 2; ++local_row) {
        sdata[local_row][tid] += sdata[local_row][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        out[row * out_features + out_col] =
            float_to_bf16_bits(sdata[local_row][0]);
      }
    }
  }
}


template <typename scalar_t, int TILE_M, int TILE_N, int TILE_K>
__global__ void dense_prefill_gemm_out_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int local_col = threadIdx.x;
  const int local_row = threadIdx.y;
  const int64_t row = static_cast<int64_t>(blockIdx.y) * TILE_M + local_row;
  const int64_t out_col = static_cast<int64_t>(blockIdx.x) * TILE_N + local_col;
  const int linear_tid = local_row * blockDim.x + local_col;

  __shared__ scalar_t sx[TILE_M][TILE_K];
  __shared__ scalar_t sw[TILE_N][TILE_K];

  float acc = 0.0f;
  for (int64_t k0 = 0; k0 < in_features; k0 += TILE_K) {
    for (int idx = linear_tid; idx < TILE_M * TILE_K; idx += TILE_M * TILE_N) {
      const int r = idx / TILE_K;
      const int k = idx - r * TILE_K;
      const int64_t global_row = static_cast<int64_t>(blockIdx.y) * TILE_M + r;
      const int64_t global_k = k0 + k;
      sx[r][k] = (global_row < rows && global_k < in_features) ? x[global_row * in_features + global_k] : scalar_t{0};
    }
    for (int idx = linear_tid; idx < TILE_N * TILE_K; idx += TILE_M * TILE_N) {
      const int c = idx / TILE_K;
      const int k = idx - c * TILE_K;
      const int64_t global_col = static_cast<int64_t>(blockIdx.x) * TILE_N + c;
      const int64_t global_k = k0 + k;
      sw[c][k] = (global_col < out_features && global_k < in_features) ? weight[global_col * in_features + global_k] : scalar_t{0};
    }
    __syncthreads();

    if (row < rows && out_col < out_features) {
      const int64_t remaining_k = in_features - k0;
      const int tile_k = remaining_k < TILE_K ? static_cast<int>(remaining_k) : TILE_K;
#pragma unroll
      for (int k = 0; k < tile_k; ++k) {
        acc = fmaf(scalar_to_float(sx[local_row][k]), scalar_to_float(sw[local_col][k]), acc);
      }
    }
    __syncthreads();
  }
  if (row < rows && out_col < out_features) {
    out[row * out_features + out_col] = float_to_scalar<scalar_t>(acc);
  }
}


template <typename scalar_t>
__global__ void dense_dual_gemv_out_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight_a,
    const scalar_t* __restrict__ weight_b,
    scalar_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int64_t global_col = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const bool use_b = global_col >= out_features_a;
  const int64_t local_col = use_b ? (global_col - out_features_a) : global_col;
  const int64_t out_features = out_features_a + out_features_b;
  const scalar_t* __restrict__ weight = use_b ? weight_b : weight_a;
  const int64_t x_base = row * in_features;
  const int64_t w_base = local_col * in_features;

  float acc = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    const scalar_t* x_ptr = x + x_base + k_base;
    const scalar_t* w_ptr = weight + w_base + k_base;
    acc = fmaf(scalar_to_float(x_ptr[0]), scalar_to_float(w_ptr[0]), acc);
    acc = fmaf(scalar_to_float(x_ptr[1]), scalar_to_float(w_ptr[1]), acc);
    acc = fmaf(scalar_to_float(x_ptr[2]), scalar_to_float(w_ptr[2]), acc);
    acc = fmaf(scalar_to_float(x_ptr[3]), scalar_to_float(w_ptr[3]), acc);
    acc = fmaf(scalar_to_float(x_ptr[4]), scalar_to_float(w_ptr[4]), acc);
    acc = fmaf(scalar_to_float(x_ptr[5]), scalar_to_float(w_ptr[5]), acc);
    acc = fmaf(scalar_to_float(x_ptr[6]), scalar_to_float(w_ptr[6]), acc);
    acc = fmaf(scalar_to_float(x_ptr[7]), scalar_to_float(w_ptr[7]), acc);
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    acc = fmaf(scalar_to_float(x[x_base + in_col]), scalar_to_float(weight[w_base + in_col]), acc);
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[row * out_features + global_col] = float_to_scalar<scalar_t>(sdata[0]);
  }
}

// Two rows per block for the BF16-output dual GEMV (`gate`/`up`). One weight read
// per K vector serves both rows, and each row keeps the scalar kernel's K
// traversal and local256 reduction order, so a row is bit-identical to
// `dense_dual_gemv_out_bf16`'s.
__global__ void dense_dual_gemv_out_bf16_rowtile2_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight_a,
    const uint16_t* __restrict__ weight_b,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int64_t global_col = blockIdx.x;
  const int64_t row_base = static_cast<int64_t>(blockIdx.y) * 2;
  const int tid = threadIdx.x;
  const bool use_b = global_col >= out_features_a;
  const int64_t local_col = use_b ? (global_col - out_features_a) : global_col;
  const int64_t out_features = out_features_a + out_features_b;
  const uint16_t* __restrict__ weight = use_b ? weight_b : weight_a;
  const int64_t w_base = local_col * in_features;

  float acc[2] = {0.0f, 0.0f};
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8;
       k_base < main_end;
       k_base += vec_stride) {
    const uint16_t* __restrict__ w_ptr = weight + w_base + k_base;
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        const uint16_t* __restrict__ x_ptr = x + row * in_features + k_base;
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[0]), bf16_bits_to_float(w_ptr[0]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[1]), bf16_bits_to_float(w_ptr[1]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[2]), bf16_bits_to_float(w_ptr[2]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[3]), bf16_bits_to_float(w_ptr[3]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[4]), bf16_bits_to_float(w_ptr[4]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[5]), bf16_bits_to_float(w_ptr[5]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[6]), bf16_bits_to_float(w_ptr[6]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[7]), bf16_bits_to_float(w_ptr[7]), acc[local_row]);
      }
    }
  }
  for (int64_t in_col = main_end + tid;
       in_col < in_features;
       in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        acc[local_row] = fmaf(
            bf16_bits_to_float(x[row * in_features + in_col]),
            w,
            acc[local_row]);
      }
    }
  }

  __shared__ float sdata[2][256];
#pragma unroll
  for (int local_row = 0; local_row < 2; ++local_row) {
    sdata[local_row][tid] = acc[local_row];
  }
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int local_row = 0; local_row < 2; ++local_row) {
        sdata[local_row][tid] += sdata[local_row][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        out[row * out_features + global_col] = float_to_bf16_bits(sdata[local_row][0]);
      }
    }
  }
}

template <typename scalar_t>
__global__ void dense_dual_gemv_separate_out_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight_a,
    const scalar_t* __restrict__ weight_b,
    scalar_t* __restrict__ out_a,
    scalar_t* __restrict__ out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int64_t global_col = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const bool use_b = global_col >= out_features_a;
  const int64_t local_col = use_b ? (global_col - out_features_a) : global_col;
  const int64_t out_features = use_b ? out_features_b : out_features_a;
  const scalar_t* __restrict__ weight = use_b ? weight_b : weight_a;
  scalar_t* __restrict__ out = use_b ? out_b : out_a;
  const int64_t x_base = row * in_features;
  const int64_t w_base = local_col * in_features;

  float acc = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    const scalar_t* x_ptr = x + x_base + k_base;
    const scalar_t* w_ptr = weight + w_base + k_base;
    acc = fmaf(scalar_to_float(x_ptr[0]), scalar_to_float(w_ptr[0]), acc);
    acc = fmaf(scalar_to_float(x_ptr[1]), scalar_to_float(w_ptr[1]), acc);
    acc = fmaf(scalar_to_float(x_ptr[2]), scalar_to_float(w_ptr[2]), acc);
    acc = fmaf(scalar_to_float(x_ptr[3]), scalar_to_float(w_ptr[3]), acc);
    acc = fmaf(scalar_to_float(x_ptr[4]), scalar_to_float(w_ptr[4]), acc);
    acc = fmaf(scalar_to_float(x_ptr[5]), scalar_to_float(w_ptr[5]), acc);
    acc = fmaf(scalar_to_float(x_ptr[6]), scalar_to_float(w_ptr[6]), acc);
    acc = fmaf(scalar_to_float(x_ptr[7]), scalar_to_float(w_ptr[7]), acc);
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    acc = fmaf(scalar_to_float(x[x_base + in_col]), scalar_to_float(weight[w_base + in_col]), acc);
  }

  __shared__ float sdata[256];
  sdata[tid] = acc;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[row * out_features + local_col] = float_to_scalar<scalar_t>(sdata[0]);
  }
}

__launch_bounds__(kDenseWmmaWave, 4)
__global__ void dense_gemv_out_fp16_wmma_kernel(
    const half_t* __restrict__ x,
    const half_t* __restrict__ weight,
    half_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int lane = static_cast<int>(threadIdx.x);
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int64_t row_tile_base = static_cast<int64_t>(blockIdx.y) * kDenseWmmaTileM;
  const int64_t col_tile_base = static_cast<int64_t>(blockIdx.x) * kDenseWmmaTileN;
  const int64_t x_row = row_tile_base + lane_lo;
  const int64_t weight_row = col_tile_base + lane_lo;
  const bool x_in_range = x_row < rows;
  const bool w_in_range = weight_row < out_features;

  float8_t acc = dense_wmma_zero_acc();
  const int64_t k_tiles = in_features / kDenseWmmaTileK;
  for (int64_t kt = 0; kt < k_tiles; ++kt) {
    const int64_t k_offset = kt * kDenseWmmaTileK;
    halfx16_t a_reg, b_reg;
    dense_wmma_load_half_operands(x, weight, x_row, weight_row, k_offset, in_features, x_in_range, w_in_range, a_reg, b_reg);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
  }

  const int64_t store_row = row_tile_base + lane_lo;
  if (store_row >= rows) {
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int64_t store_col = col_tile_base + (2 * j + lane_hi);
    if (store_col < out_features) {
      out[store_row * out_features + store_col] = static_cast<half_t>(acc[j]);
    }
  }
}

__launch_bounds__(kDenseWmmaWave, 4)
__global__ void dense_gemv_out_bf16_wmma_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int lane = static_cast<int>(threadIdx.x);
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int64_t row_tile_base = static_cast<int64_t>(blockIdx.y) * kDenseWmmaTileM;
  const int64_t col_tile_base = static_cast<int64_t>(blockIdx.x) * kDenseWmmaTileN;
  const int64_t x_row = row_tile_base + lane_lo;
  const int64_t weight_row = col_tile_base + lane_lo;
  const bool x_in_range = x_row < rows;
  const bool w_in_range = weight_row < out_features;

  float8_t acc = dense_wmma_zero_acc();
  const int64_t k_tiles = in_features / kDenseWmmaTileK;
  for (int64_t kt = 0; kt < k_tiles; ++kt) {
    const int64_t k_offset = kt * kDenseWmmaTileK;
    bf16x16_t a_reg, b_reg;
    dense_wmma_load_bf16_operands(x, weight, x_row, weight_row, k_offset, in_features, x_in_range, w_in_range, a_reg, b_reg);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_reg, b_reg, acc);
  }

  const int64_t store_row = row_tile_base + lane_lo;
  if (store_row >= rows) {
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int64_t store_col = col_tile_base + (2 * j + lane_hi);
    if (store_col < out_features) {
      out[store_row * out_features + store_col] = float_to_bf16_bits(acc[j]);
    }
  }
}

__launch_bounds__(kDenseWmmaWave, 4)
__global__ void dense_dual_gemv_out_fp16_wmma_kernel(
    const half_t* __restrict__ x,
    const half_t* __restrict__ weight_a,
    const half_t* __restrict__ weight_b,
    half_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int lane = static_cast<int>(threadIdx.x);
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int64_t row_tile_base = static_cast<int64_t>(blockIdx.y) * kDenseWmmaTileM;
  const int64_t col_tile_base = static_cast<int64_t>(blockIdx.x) * kDenseWmmaTileN;
  const int64_t total_out = out_features_a + out_features_b;
  const int64_t x_row = row_tile_base + lane_lo;
  const int64_t global_weight_row = col_tile_base + lane_lo;
  const bool x_in_range = x_row < rows;
  const bool w_in_range = global_weight_row < total_out;
  const bool use_b = global_weight_row >= out_features_a;
  const half_t* __restrict__ weight = use_b ? weight_b : weight_a;
  const int64_t local_weight_row = use_b ? (global_weight_row - out_features_a) : global_weight_row;

  float8_t acc = dense_wmma_zero_acc();
  const int64_t k_tiles = in_features / kDenseWmmaTileK;
  for (int64_t kt = 0; kt < k_tiles; ++kt) {
    const int64_t k_offset = kt * kDenseWmmaTileK;
    halfx16_t a_reg, b_reg;
    dense_wmma_load_half_operands(x, weight, x_row, local_weight_row, k_offset, in_features, x_in_range, w_in_range, a_reg, b_reg);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_reg, b_reg, acc);
  }

  const int64_t store_row = row_tile_base + lane_lo;
  if (store_row >= rows) {
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int64_t store_col = col_tile_base + (2 * j + lane_hi);
    if (store_col < total_out) {
      out[store_row * total_out + store_col] = static_cast<half_t>(acc[j]);
    }
  }
}

__launch_bounds__(kDenseWmmaWave, 4)
__global__ void dense_dual_gemv_out_bf16_wmma_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ weight_a,
    const bf16_t* __restrict__ weight_b,
    bf16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b) {
  const int lane = static_cast<int>(threadIdx.x);
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int64_t row_tile_base = static_cast<int64_t>(blockIdx.y) * kDenseWmmaTileM;
  const int64_t col_tile_base = static_cast<int64_t>(blockIdx.x) * kDenseWmmaTileN;
  const int64_t total_out = out_features_a + out_features_b;
  const int64_t x_row = row_tile_base + lane_lo;
  const int64_t global_weight_row = col_tile_base + lane_lo;
  const bool x_in_range = x_row < rows;
  const bool w_in_range = global_weight_row < total_out;
  const bool use_b = global_weight_row >= out_features_a;
  const bf16_t* __restrict__ weight = use_b ? weight_b : weight_a;
  const int64_t local_weight_row = use_b ? (global_weight_row - out_features_a) : global_weight_row;

  float8_t acc = dense_wmma_zero_acc();
  const int64_t k_tiles = in_features / kDenseWmmaTileK;
  for (int64_t kt = 0; kt < k_tiles; ++kt) {
    const int64_t k_offset = kt * kDenseWmmaTileK;
    bf16x16_t a_reg, b_reg;
    dense_wmma_load_bf16_operands(x, weight, x_row, local_weight_row, k_offset, in_features, x_in_range, w_in_range, a_reg, b_reg);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_reg, b_reg, acc);
  }

  const int64_t store_row = row_tile_base + lane_lo;
  if (store_row >= rows) {
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int64_t store_col = col_tile_base + (2 * j + lane_hi);
    if (store_col < total_out) {
      out[store_row * total_out + store_col] = float_to_bf16_bits(acc[j]);
    }
  }
}

bool valid_threads(int64_t threads) {
  return threads == 64 || threads == 128 || threads == 256;
}

bool valid_wmma_shape(int64_t rows, int64_t in_features, int64_t out_features) {
  return rows > 0 && in_features > 0 && out_features > 0 && (in_features % kDenseWmmaTileK) == 0;
}

// -------------------------------------------------------------------------
// D08-X2-K5: LDS-staged wave32 WMMA bulk GEMM for dense BF16 weights.
// 256-thread workgroups compute a 128x64 output tile from BK=32 shared f16
// tiles (4x2 warps, 32x32 warp tiles, two 16x16x16 WMMA fragments per warp,
// F32 accumulators). The naive scalar-tile kernel above remains the
// registered fallback for small rows and unaligned shapes.
// -------------------------------------------------------------------------
template <int BM, int BN, int BK, bool AddResidual>
__launch_bounds__(256, 2)
__global__ void dense_prefill_wmma_out_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ residual,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int S_STRIDE = BK + 8;
  constexpr int WARPS_M = 4;
  constexpr int WARPS_N = 2;
  constexpr int WARP_TILE_M = BM / WARPS_M;
  constexpr int WARP_TILE_N = BN / WARPS_N;
  constexpr int WM = WARP_TILE_M / 16;
  constexpr int WN = WARP_TILE_N / 16;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN * BK;
  __shared__ half_t sA[BM][S_STRIDE];  // weights: output columns x k
  __shared__ half_t sB[BN][S_STRIDE];  // activations: rows x k

  const int tid = threadIdx.x;
  const int col0 = static_cast<int>(blockIdx.x) * BM;
  const int row0 = static_cast<int>(blockIdx.y) * BN;
  if (col0 >= out_features || row0 >= rows) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp & 3;
  const int warp_n = warp >> 2;

  float8_t acc[WM][WN];
  #pragma unroll
  for (int fm = 0; fm < WM; ++fm) {
    #pragma unroll
    for (int fn = 0; fn < WN; ++fn) {
      acc[fm][fn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  for (int k0 = 0; k0 < in_features; k0 += BK) {
    __syncthreads();
    for (int idx = tid; idx < A_ELEMS; idx += 256) {
      const int c = idx / BK;
      const int k = idx - c * BK;
      const int64_t col = col0 + c;
      sA[c][k] =
          col < out_features
              ? static_cast<half_t>(bf16_bits_to_float(
                    weight[col * in_features + k0 + k]))
              : static_cast<half_t>(0.0f);
    }
    for (int idx = tid; idx < B_ELEMS; idx += 256) {
      const int r = idx / BK;
      const int k = idx - r * BK;
      const int64_t row = row0 + r;
      sB[r][k] =
          row < rows
              ? static_cast<half_t>(bf16_bits_to_float(
                    x[row * in_features + k0 + k]))
              : static_cast<half_t>(0.0f);
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      halfx16_t b_frag[WN];
      #pragma unroll
      for (int fn = 0; fn < WN; ++fn) {
        const int r = warp_n * WARP_TILE_N + fn * 16 + (lane & 15);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          b_frag[fn][i] = sB[r][kk * 16 + i];
        }
      }
      #pragma unroll
      for (int fm = 0; fm < WM; ++fm) {
        const int c = warp_m * WARP_TILE_M + fm * 16 + (lane & 15);
        halfx16_t a_frag;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          a_frag[i] = sA[c][kk * 16 + i];
        }
        #pragma unroll
        for (int fn = 0; fn < WN; ++fn) {
          acc[fm][fn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              a_frag, b_frag[fn], acc[fm][fn]);
        }
      }
    }
  }

  #pragma unroll
  for (int fn = 0; fn < WN; ++fn) {
    const int64_t out_row = row0 + warp_n * WARP_TILE_N + fn * 16 + (lane & 15);
    if (out_row >= rows) continue;
    #pragma unroll
    for (int fm = 0; fm < WM; ++fm) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t col =
            col0 + warp_m * WARP_TILE_M + fm * 16 + 2 * j + (lane >> 4);
        if (col < out_features) {
          const int64_t out_idx = out_row * out_features + col;
          const uint16_t projection_bits =
              float_to_bf16_bits(static_cast<float>(acc[fm][fn][j]));
          if constexpr (AddResidual) {
            const float sum = bf16_bits_to_float(projection_bits) +
                bf16_bits_to_float(residual[out_idx]);
            out[out_idx] = float_to_bf16_bits(sum);
          } else {
            out[out_idx] = projection_bits;
          }
        }
      }
    }
  }
}

// BF16 twin of the LDS-staged prefill GEMM. Keeps BF16 weights and
// activations in their native format (no FP16 conversion) and accumulates in
// FP32 via the BF16 WMMA instruction.
template <int BM, int BN, int BK>
__launch_bounds__(256, 2)
__global__ void dense_prefill_bf16_wmma_out_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int S_STRIDE = BK + 8;
  constexpr int WARPS_M = 4;
  constexpr int WARPS_N = 2;
  constexpr int WARP_TILE_M = BM / WARPS_M;
  constexpr int WARP_TILE_N = BN / WARPS_N;
  constexpr int WM = WARP_TILE_M / 16;
  constexpr int WN = WARP_TILE_N / 16;
  constexpr int A_ELEMS = BM * BK;
  constexpr int B_ELEMS = BN * BK;
  __shared__ bf16_t sA[BM][S_STRIDE];  // weights: output columns x k
  __shared__ bf16_t sB[BN][S_STRIDE];  // activations: rows x k

  const int tid = threadIdx.x;
  const int col0 = static_cast<int>(blockIdx.x) * BM;
  const int row0 = static_cast<int>(blockIdx.y) * BN;
  if (col0 >= out_features || row0 >= rows) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp & 3;
  const int warp_n = warp >> 2;

  float8_t acc[WM][WN];
  #pragma unroll
  for (int fm = 0; fm < WM; ++fm) {
    #pragma unroll
    for (int fn = 0; fn < WN; ++fn) {
      acc[fm][fn] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  for (int k0 = 0; k0 < in_features; k0 += BK) {
    __syncthreads();
    for (int idx = tid; idx < A_ELEMS; idx += 256) {
      const int c = idx / BK;
      const int k = idx - c * BK;
      const int64_t col = col0 + c;
      sA[c][k] = col < out_features ? weight[col * in_features + k0 + k] : 0;
    }
    for (int idx = tid; idx < B_ELEMS; idx += 256) {
      const int r = idx / BK;
      const int k = idx - r * BK;
      const int64_t row = row0 + r;
      sB[r][k] = row < rows ? x[row * in_features + k0 + k] : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      bf16x16_t b_frag[WN];
      #pragma unroll
      for (int fn = 0; fn < WN; ++fn) {
        const int r = warp_n * WARP_TILE_N + fn * 16 + (lane & 15);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          b_frag[fn][i] = sB[r][kk * 16 + i];
        }
      }
      #pragma unroll
      for (int fm = 0; fm < WM; ++fm) {
        const int c = warp_m * WARP_TILE_M + fm * 16 + (lane & 15);
        bf16x16_t a_frag;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          a_frag[i] = sA[c][kk * 16 + i];
        }
        #pragma unroll
        for (int fn = 0; fn < WN; ++fn) {
          acc[fm][fn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a_frag, b_frag[fn], acc[fm][fn]);
        }
      }
    }
  }

  #pragma unroll
  for (int fn = 0; fn < WN; ++fn) {
    const int64_t out_row = row0 + warp_n * WARP_TILE_N + fn * 16 + (lane & 15);
    if (out_row >= rows) continue;
    #pragma unroll
    for (int fm = 0; fm < WM; ++fm) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t col =
            col0 + warp_m * WARP_TILE_M + fm * 16 + 2 * j + (lane >> 4);
        if (col < out_features) {
          out[out_row * out_features + col] =
              float_to_bf16_bits(static_cast<float>(acc[fm][fn][j]));
        }
      }
    }
  }
}


// 128-row x 64-column BF16 prefill tile adapted from the Ornith/Loom
// q5_k_wmma128 layout: 128 threads (4 waves), each wave owns 64 token rows x
// 32 output columns as 8 independent WMMA accumulators. Fragment loads are
// vectorized 32-byte copies from the BK=32 shared tiles.
__launch_bounds__(128, 2)
__global__ void dense_prefill_bf16_wmma128_out_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int kTileRows = 128;
  constexpr int kTileCols = 64;
  constexpr int kTileK = 32;
  constexpr int kStride = kTileK + 8;
  __shared__ __align__(16) uint16_t sX[kTileRows][kStride];
  __shared__ __align__(16) uint16_t sW[kTileCols][kStride];
  const int tid = threadIdx.x;
  const int lane = tid & 15;
  const int half_id = (tid >> 4) & 1;
  const int m0 = static_cast<int>(blockIdx.y) * kTileRows;
  const int n0 = static_cast<int>(blockIdx.x) * kTileCols;
  const int wm = (tid >> 6) * 64;
  const int wn = ((tid >> 5) & 1) * 32;
  const int xrow = m0 + tid;
  const int wcol = n0 + (tid >> 1);
  const int whalf = (tid & 1) * 16;

  float8_t acc[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = dense_wmma_zero_acc();
    }
  }

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (int base = 0; base < in_features; base += kTileK) {
    __syncthreads();
    if (xrow < rows) {
      const uint16_t* src = x + static_cast<int64_t>(xrow) * in_features + base;
      *reinterpret_cast<uint4*>(&sX[tid][0]) =
          *reinterpret_cast<const uint4*>(src);
      *reinterpret_cast<uint4*>(&sX[tid][8]) =
          *reinterpret_cast<const uint4*>(src + 8);
      *reinterpret_cast<uint4*>(&sX[tid][16]) =
          *reinterpret_cast<const uint4*>(src + 16);
      *reinterpret_cast<uint4*>(&sX[tid][24]) =
          *reinterpret_cast<const uint4*>(src + 24);
    } else {
      *reinterpret_cast<uint4*>(&sX[tid][0]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][8]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][16]) = zero4;
      *reinterpret_cast<uint4*>(&sX[tid][24]) = zero4;
    }
    if (wcol < out_features) {
      const uint16_t* src =
          weight + static_cast<int64_t>(wcol) * in_features + base + whalf;
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf]) =
          *reinterpret_cast<const uint4*>(src);
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf + 8]) =
          *reinterpret_cast<const uint4*>(src + 8);
    } else {
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf]) = zero4;
      *reinterpret_cast<uint4*>(&sW[tid >> 1][whalf + 8]) = zero4;
    }
    __syncthreads();
#pragma unroll
    for (int offset = 0; offset < kTileK; offset += 16) {
      bf16x16_t a[2];
      bf16x16_t b[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        __builtin_memcpy(
            &a[j], &sW[wn + j * 16 + lane][offset], sizeof(bf16x16_t));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_memcpy(
            &b[i], &sX[wm + i * 16 + lane][offset], sizeof(bf16x16_t));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a[j], b[i], acc[i][j]);
        }
      }
    }
  }

  __syncthreads();
  uint16_t* smem = reinterpret_cast<uint16_t*>(&sX[0][0]);
#pragma unroll
  for (int half_rows = 0; half_rows < 2; ++half_rows) {
    const int row_base = half_rows * 64;
    if (wm == row_base) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int local_row = wm - row_base + i * 16 + lane;
        const int out_row = m0 + row_base + local_row;
        if (out_row >= rows) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int local_col = wn + j * 16 + 2 * v + half_id;
            const int out_col = n0 + local_col;
            if (out_col < out_features) {
              smem[local_row * kTileCols + local_col] =
                  float_to_bf16_bits(acc[i][j][v]);
            }
          }
        }
      }
    }
    __syncthreads();
    constexpr int vectors_per_row = kTileCols / 8;
    constexpr int total_vectors = 64 * vectors_per_row;
#pragma unroll
    for (int it = 0; it < total_vectors / 128; ++it) {
      const int vec = tid + it * 128;
      const int local_row = vec / vectors_per_row;
      const int col_vec = vec % vectors_per_row;
      const int out_row = m0 + row_base + local_row;
      const int out_col = n0 + col_vec * 8;
      if (out_row >= rows) continue;
      if (out_col + 8 <= out_features) {
        const uint4 value = *reinterpret_cast<const uint4*>(
            &smem[local_row * kTileCols + col_vec * 8]);
        *reinterpret_cast<uint4*>(
            &out[static_cast<int64_t>(out_row) * out_features + out_col]) = value;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (out_col + i < out_features) {
            out[static_cast<int64_t>(out_row) * out_features + out_col + i] =
                smem[local_row * kTileCols + col_vec * 8 + i];
          }
        }
      }
    }
    __syncthreads();
  }
}


// 256-row x 64-column BF16 prefill tile: 256 threads (8 waves), each wave
// owns 64 token rows x 32 output columns as 4 x 2 WMMA accumulators. LDS
// staging uses vectorized uint4 loads for both activations and weights; the
// epilogue reuses the activation staging buffer for coalesced 16-byte output
// stores.
template <int kTileCols, int kTileK>
__launch_bounds__(256, 1)
__global__ void dense_prefill_bf16_wmma256_out_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  static_assert(kTileCols == 64, "256-row tile uses 64 output columns");
  static_assert(kTileK == 32, "256-row tile uses a 32-wide K tile");
  constexpr int kTileRows = 256;
  constexpr int kStride = kTileK + 8;
  constexpr int kVecPerRow = kTileK / 8;
  constexpr int kWarpsCols = kTileCols / 2;
  constexpr int WM = 4;
  constexpr int WN = kWarpsCols / 16;
  __shared__ __align__(16) uint16_t sX[kTileRows][kStride];
  __shared__ __align__(16) uint16_t sW[kTileCols][kStride];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 15;
  const int half_id = (tid >> 4) & 1;
  const int m0 = static_cast<int>(blockIdx.y) * kTileRows;
  const int n0 = static_cast<int>(blockIdx.x) * kTileCols;
  const int wm = (wave >> 1) * 64;
  const int wn = (wave & 1) * kWarpsCols;

  float8_t acc[WM][WN];
#pragma unroll
  for (int fm = 0; fm < WM; ++fm) {
#pragma unroll
    for (int fn = 0; fn < WN; ++fn) {
      acc[fm][fn] = dense_wmma_zero_acc();
    }
  }

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (int base = 0; base < in_features; base += kTileK) {
    __syncthreads();
    constexpr int x_vectors = kTileRows * kVecPerRow;
    for (int vidx = tid; vidx < x_vectors; vidx += 256) {
      const int r = vidx / kVecPerRow;
      const int kk = (vidx - r * kVecPerRow) * 8;
      const int row = m0 + r;
      uint4 value = zero4;
      if (row < rows) {
        value = *reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(row) * in_features + base + kk);
      }
      *reinterpret_cast<uint4*>(&sX[r][kk]) = value;
    }
    constexpr int w_vectors = kTileCols * kVecPerRow;
    for (int vidx = tid; vidx < w_vectors; vidx += 256) {
      const int c = vidx / kVecPerRow;
      const int kk = (vidx - c * kVecPerRow) * 8;
      const int col = n0 + c;
      uint4 value = zero4;
      if (col < out_features) {
        value = *reinterpret_cast<const uint4*>(
            weight + static_cast<int64_t>(col) * in_features + base + kk);
      }
      *reinterpret_cast<uint4*>(&sW[c][kk]) = value;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kTileK / 16; ++kk) {
      bf16x16_t a[WN];
      bf16x16_t b[WM];
#pragma unroll
      for (int fn = 0; fn < WN; ++fn) {
        __builtin_memcpy(
            &a[fn], &sW[wn + fn * 16 + lane][kk * 16], sizeof(bf16x16_t));
      }
#pragma unroll
      for (int fm = 0; fm < WM; ++fm) {
        __builtin_memcpy(
            &b[fm], &sX[wm + fm * 16 + lane][kk * 16], sizeof(bf16x16_t));
      }
#pragma unroll
      for (int fm = 0; fm < WM; ++fm) {
#pragma unroll
        for (int fn = 0; fn < WN; ++fn) {
          acc[fm][fn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              a[fn], b[fm], acc[fm][fn]);
        }
      }
    }
  }

  __syncthreads();
  uint16_t* smem = reinterpret_cast<uint16_t*>(&sX[0][0]);
#pragma unroll
  for (int half_rows = 0; half_rows < 2; ++half_rows) {
    const int row_base = half_rows * 128;
    if (wm >= row_base && wm < row_base + 128) {
#pragma unroll
      for (int fm = 0; fm < WM; ++fm) {
        const int local_row = wm - row_base + fm * 16 + lane;
        const int out_row = m0 + row_base + local_row;
        if (out_row >= rows) continue;
#pragma unroll
        for (int fn = 0; fn < WN; ++fn) {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int local_col = wn + fn * 16 + 2 * v + half_id;
            const int out_col = n0 + local_col;
            if (out_col < out_features) {
              smem[local_row * kTileCols + local_col] =
                  float_to_bf16_bits(acc[fm][fn][v]);
            }
          }
        }
      }
    }
    __syncthreads();
    constexpr int vectors_per_row = kTileCols / 8;
    constexpr int total_vectors = 128 * vectors_per_row;
#pragma unroll
    for (int it = 0; it < total_vectors / 256; ++it) {
      const int vec = tid + it * 256;
      const int local_row = vec / vectors_per_row;
      const int col_vec = vec % vectors_per_row;
      const int out_row = m0 + row_base + local_row;
      const int out_col = n0 + col_vec * 8;
      if (out_row >= rows) continue;
      if (out_col + 8 <= out_features) {
        const uint4 value = *reinterpret_cast<const uint4*>(
            &smem[local_row * kTileCols + col_vec * 8]);
        *reinterpret_cast<uint4*>(
            &out[static_cast<int64_t>(out_row) * out_features + out_col]) = value;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (out_col + i < out_features) {
            out[static_cast<int64_t>(out_row) * out_features + out_col + i] =
                smem[local_row * kTileCols + col_vec * 8 + i];
          }
        }
      }
    }
    __syncthreads();
  }
}


// Small-output / router-gate BF16 WMMA prefill tile: 32 token rows x 64
// output columns, 128 threads (4 waves), two accumulators per wave. The
// smaller row tile increases block parallelism for narrow projections such as
// router logits while keeping vectorized 16-byte staging and FP32 output.
template <typename out_t>
__launch_bounds__(128, 4)
__global__ void dense_prefill_bf16_wmma32x64_out_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    out_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  constexpr int kTileRows = 32;
  constexpr int kTileCols = 64;
  constexpr int kTileK = 32;
  constexpr int kStride = kTileK + 8;
  __shared__ uint16_t sX[kTileRows][kStride];
  __shared__ uint16_t sW[kTileCols][kStride];
  const int tid = threadIdx.x;
  const int lane = tid & 15;
  const int m0 = static_cast<int>(blockIdx.y) * kTileRows;
  const int n0 = static_cast<int>(blockIdx.x) * kTileCols;
  const int wm = (tid >> 6) * 16;
  const int wn = ((tid >> 5) & 1) * 32;
  const int xrow_local = tid >> 2;
  const int xq = (tid & 3) * 8;
  const int xrow = m0 + xrow_local;
  const int wcol_local = tid >> 1;
  const int whalf = (tid & 1) * 16;
  const int wcol = n0 + wcol_local;
  const bool xvalid = xrow < rows;
  const bool wvalid = wcol < out_features;

  float8_t acc[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) acc[j] = dense_wmma_zero_acc();

  const uint4 zero4 = uint4{0u, 0u, 0u, 0u};
  for (int base = 0; base < in_features; base += kTileK) {
    __syncthreads();
    if (xvalid) {
      const uint16_t* src = x + static_cast<int64_t>(xrow) * in_features + base + xq;
      *reinterpret_cast<uint4*>(&sX[xrow_local][xq]) =
          *reinterpret_cast<const uint4*>(src);
    } else {
      *reinterpret_cast<uint4*>(&sX[xrow_local][xq]) = zero4;
    }
    if (wvalid) {
      const uint16_t* src = weight + static_cast<int64_t>(wcol) * in_features + base + whalf;
      *reinterpret_cast<uint4*>(&sW[wcol_local][whalf]) =
          *reinterpret_cast<const uint4*>(src);
      *reinterpret_cast<uint4*>(&sW[wcol_local][whalf + 8]) =
          *reinterpret_cast<const uint4*>(src + 8);
    } else {
      *reinterpret_cast<uint4*>(&sW[wcol_local][whalf]) = zero4;
      *reinterpret_cast<uint4*>(&sW[wcol_local][whalf + 8]) = zero4;
    }
    __syncthreads();
#pragma unroll
    for (int offset = 0; offset < kTileK; offset += 16) {
      bf16x16_t b;
      __builtin_memcpy(&b, &sX[wm + lane][offset], sizeof(bf16x16_t));
      bf16x16_t a[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        __builtin_memcpy(
            &a[j], &sW[wn + j * 16 + lane][offset], sizeof(bf16x16_t));
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[j], b, acc[j]);
      }
    }
  }

  const int row = m0 + wm + lane;
  if (row >= rows) return;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int col = n0 + wn + j * 16 + v * 2 + ((tid >> 4) & 1);
      if (col < out_features) {
        out[static_cast<int64_t>(row) * out_features + col] =
            float_to_scalar<out_t>(acc[j][v]);
      }
    }
  }
}

}  // namespace

extern "C" int hipengine_dense_gemv_fp8_out_bf16(
    const uint16_t* x,
    const uint8_t* weight,
    const float* scales,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || weight == nullptr || scales == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_fp8_out_kernel<uint16_t>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      scales,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_fp8_out_f32(
    const uint16_t* x,
    const uint8_t* weight,
    const float* scales,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || weight == nullptr || scales == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_fp8_out_kernel<float>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      scales,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_coded_out_bf16(
    const uint16_t* x,
    const uint8_t* packed,
    int64_t base,
    const int32_t* exception_offsets,
    const int32_t* exception_positions,
    const uint16_t* exception_bits,
    const uint8_t* chunk_bitmap,
    int64_t bitmap_bytes,
    int64_t exception_count,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || packed == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features & 7) != 0 || !valid_threads(threads) ||
      base < 0 || base + 7 > 127 || exception_count < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (exception_count > 0 &&
      (exception_offsets == nullptr || exception_positions == nullptr ||
       exception_bits == nullptr || chunk_bitmap == nullptr || bitmap_bytes <= 0)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (exception_count == 0) {
    hipLaunchKernelGGL(
        (dense_gemv_coded_out_kernel<uint16_t, false>),
        dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
        dim3(static_cast<unsigned int>(threads)),
        0,
        stream,
        x,
        packed,
        base,
        exception_offsets,
        exception_positions,
        exception_bits,
        chunk_bitmap,
        bitmap_bytes,
        out,
        rows,
        in_features,
        out_features);
  } else {
    hipLaunchKernelGGL(
        (dense_gemv_coded_out_kernel<uint16_t, true>),
        dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
        dim3(static_cast<unsigned int>(threads)),
        0,
        stream,
        x,
        packed,
        base,
        exception_offsets,
        exception_positions,
        exception_bits,
        chunk_bitmap,
        bitmap_bytes,
        out,
        rows,
        in_features,
        out_features);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_coded_out_f32(
    const uint16_t* x,
    const uint8_t* packed,
    int64_t base,
    const int32_t* exception_offsets,
    const int32_t* exception_positions,
    const uint16_t* exception_bits,
    const uint8_t* chunk_bitmap,
    int64_t bitmap_bytes,
    int64_t exception_count,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || packed == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features & 7) != 0 || !valid_threads(threads) ||
      base < 0 || base + 7 > 127 || exception_count < 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (exception_count > 0 &&
      (exception_offsets == nullptr || exception_positions == nullptr ||
       exception_bits == nullptr || chunk_bitmap == nullptr || bitmap_bytes <= 0)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (exception_count == 0) {
    hipLaunchKernelGGL(
        (dense_gemv_coded_out_kernel<float, false>),
        dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
        dim3(static_cast<unsigned int>(threads)),
        0,
        stream,
        x,
        packed,
        base,
        exception_offsets,
        exception_positions,
        exception_bits,
        chunk_bitmap,
        bitmap_bytes,
        out,
        rows,
        in_features,
        out_features);
  } else {
    hipLaunchKernelGGL(
        (dense_gemv_coded_out_kernel<float, true>),
        dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
        dim3(static_cast<unsigned int>(threads)),
        0,
        stream,
        x,
        packed,
        base,
        exception_offsets,
        exception_positions,
        exception_bits,
        chunk_bitmap,
        bitmap_bytes,
        out,
        rows,
        in_features,
        out_features);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_out_kernel<uint16_t, uint16_t, false>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      nullptr,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

// Two rows per block for the unrounded-F32-output GEMVs (q/k/v/o and the LM head).
// Each row keeps the scalar kernel's K traversal and local256 reduction order, so a
// row's result is bit-identical to `dense_gemv_bf16_f32_out`'s; the weight stream is
// issued once for both rows, which is what the head's 756 MB read per call needs.
__global__ void dense_gemv_bf16_f32_out_rowtile2_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    float* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int64_t row_base = static_cast<int64_t>(blockIdx.y) * 2;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;

  float acc[2] = {0.0f, 0.0f};
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8;
       k_base < main_end;
       k_base += vec_stride) {
    const uint16_t* __restrict__ w_ptr = weight + w_base + k_base;
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        const uint16_t* __restrict__ x_ptr = x + row * in_features + k_base;
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[0]), bf16_bits_to_float(w_ptr[0]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[1]), bf16_bits_to_float(w_ptr[1]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[2]), bf16_bits_to_float(w_ptr[2]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[3]), bf16_bits_to_float(w_ptr[3]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[4]), bf16_bits_to_float(w_ptr[4]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[5]), bf16_bits_to_float(w_ptr[5]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[6]), bf16_bits_to_float(w_ptr[6]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[7]), bf16_bits_to_float(w_ptr[7]), acc[local_row]);
      }
    }
  }
  for (int64_t in_col = main_end + tid;
       in_col < in_features;
       in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        acc[local_row] = fmaf(
            bf16_bits_to_float(x[row * in_features + in_col]),
            w,
            acc[local_row]);
      }
    }
  }

  __shared__ float sdata[2][256];
#pragma unroll
  for (int local_row = 0; local_row < 2; ++local_row) {
    sdata[local_row][tid] = acc[local_row];
  }
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int local_row = 0; local_row < 2; ++local_row) {
        sdata[local_row][tid] += sdata[local_row][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        out[row * out_features + out_col] = sdata[local_row][0];
      }
    }
  }
}

extern "C" int hipengine_dense_gemv_bf16_f32_out_rowtile2(
    const uint16_t* x,
    const uint16_t* weight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_bf16_f32_out_rowtile2_kernel),
      dim3(static_cast<unsigned int>(out_features),
           static_cast<unsigned int>((rows + 1) / 2)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

// Four rows per block for unrounded-F32-output GEMVs. Each row keeps the
// single-row kernel's K traversal and reduction order, so a row's result is
// bit-identical to `dense_gemv_bf16_f32_out`.
__global__ void dense_gemv_bf16_f32_out_rowtile4_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    float* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    const uint16_t* __restrict__ w_ptr = weight + w_base + k_base;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rows) {
        const uint16_t* __restrict__ x_ptr = x + static_cast<int64_t>(r) * in_features + k_base;
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[0]), bf16_bits_to_float(w_ptr[0]), acc[r]);
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[1]), bf16_bits_to_float(w_ptr[1]), acc[r]);
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[2]), bf16_bits_to_float(w_ptr[2]), acc[r]);
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[3]), bf16_bits_to_float(w_ptr[3]), acc[r]);
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[4]), bf16_bits_to_float(w_ptr[4]), acc[r]);
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[5]), bf16_bits_to_float(w_ptr[5]), acc[r]);
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[6]), bf16_bits_to_float(w_ptr[6]), acc[r]);
        acc[r] = fmaf(bf16_bits_to_float(x_ptr[7]), bf16_bits_to_float(w_ptr[7]), acc[r]);
      }
    }
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rows) {
        acc[r] = fmaf(
            bf16_bits_to_float(x[static_cast<int64_t>(r) * in_features + in_col]),
            w,
            acc[r]);
      }
    }
  }

  __shared__ float sdata[4][256];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    sdata[r][tid] = acc[r];
  }
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        sdata[r][tid] += sdata[r][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rows) {
        out[static_cast<int64_t>(r) * out_features + out_col] = sdata[r][0];
      }
    }
  }
}

__global__ void dense_gemv_bf16_f32_out_rowtile4_full_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    float* __restrict__ out,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;
  const uint16_t* __restrict__ x0 = x;
  const uint16_t* __restrict__ x1 = x + in_features;
  const uint16_t* __restrict__ x2 = x + 2 * in_features;
  const uint16_t* __restrict__ x3 = x + 3 * in_features;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    bf16x8_t wv;
    __builtin_memcpy(&wv, weight + w_base + k_base, sizeof(wv));
    float w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = bf16_bits_to_float(wv[i]);
    bf16x8_t xv0, xv1, xv2, xv3;
    __builtin_memcpy(&xv0, x0 + k_base, sizeof(xv0));
    __builtin_memcpy(&xv1, x1 + k_base, sizeof(xv1));
    __builtin_memcpy(&xv2, x2 + k_base, sizeof(xv2));
    __builtin_memcpy(&xv3, x3 + k_base, sizeof(xv3));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0 = fmaf(bf16_bits_to_float(xv0[i]), w[i], acc0);
      acc1 = fmaf(bf16_bits_to_float(xv1[i]), w[i], acc1);
      acc2 = fmaf(bf16_bits_to_float(xv2[i]), w[i], acc2);
      acc3 = fmaf(bf16_bits_to_float(xv3[i]), w[i], acc3);
    }
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
    acc0 = fmaf(bf16_bits_to_float(x0[in_col]), w, acc0);
    acc1 = fmaf(bf16_bits_to_float(x1[in_col]), w, acc1);
    acc2 = fmaf(bf16_bits_to_float(x2[in_col]), w, acc2);
    acc3 = fmaf(bf16_bits_to_float(x3[in_col]), w, acc3);
  }
  __shared__ float sdata[4][256];
  sdata[0][tid] = acc0;
  sdata[1][tid] = acc1;
  sdata[2][tid] = acc2;
  sdata[3][tid] = acc3;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[0][tid] += sdata[0][tid + s];
      sdata[1][tid] += sdata[1][tid + s];
      sdata[2][tid] += sdata[2][tid + s];
      sdata[3][tid] += sdata[3][tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[out_col] = sdata[0][0];
    out[out_features + out_col] = sdata[1][0];
    out[2 * out_features + out_col] = sdata[2][0];
    out[3 * out_features + out_col] = sdata[3][0];
  }
}

__global__ void dense_gemv_bf16_f32_out_rowtile8_full_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    float* __restrict__ out,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;
  const uint16_t* __restrict__ x0 = x;
  const uint16_t* __restrict__ x1 = x + in_features;
  const uint16_t* __restrict__ x2 = x + 2 * in_features;
  const uint16_t* __restrict__ x3 = x + 3 * in_features;
  const uint16_t* __restrict__ x4 = x + 4 * in_features;
  const uint16_t* __restrict__ x5 = x + 5 * in_features;
  const uint16_t* __restrict__ x6 = x + 6 * in_features;
  const uint16_t* __restrict__ x7 = x + 7 * in_features;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8; k_base < main_end; k_base += vec_stride) {
    bf16x8_t wv;
    __builtin_memcpy(&wv, weight + w_base + k_base, sizeof(wv));
    float w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = bf16_bits_to_float(wv[i]);
    bf16x8_t xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7;
    __builtin_memcpy(&xv0, x0 + k_base, sizeof(xv0));
    __builtin_memcpy(&xv1, x1 + k_base, sizeof(xv1));
    __builtin_memcpy(&xv2, x2 + k_base, sizeof(xv2));
    __builtin_memcpy(&xv3, x3 + k_base, sizeof(xv3));
    __builtin_memcpy(&xv4, x4 + k_base, sizeof(xv4));
    __builtin_memcpy(&xv5, x5 + k_base, sizeof(xv5));
    __builtin_memcpy(&xv6, x6 + k_base, sizeof(xv6));
    __builtin_memcpy(&xv7, x7 + k_base, sizeof(xv7));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[0] = fmaf(bf16_bits_to_float(xv0[i]), w[i], acc[0]);
      acc[1] = fmaf(bf16_bits_to_float(xv1[i]), w[i], acc[1]);
      acc[2] = fmaf(bf16_bits_to_float(xv2[i]), w[i], acc[2]);
      acc[3] = fmaf(bf16_bits_to_float(xv3[i]), w[i], acc[3]);
      acc[4] = fmaf(bf16_bits_to_float(xv4[i]), w[i], acc[4]);
      acc[5] = fmaf(bf16_bits_to_float(xv5[i]), w[i], acc[5]);
      acc[6] = fmaf(bf16_bits_to_float(xv6[i]), w[i], acc[6]);
      acc[7] = fmaf(bf16_bits_to_float(xv7[i]), w[i], acc[7]);
    }
  }
  for (int64_t in_col = main_end + tid; in_col < in_features; in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
    acc[0] = fmaf(bf16_bits_to_float(x0[in_col]), w, acc[0]);
    acc[1] = fmaf(bf16_bits_to_float(x1[in_col]), w, acc[1]);
    acc[2] = fmaf(bf16_bits_to_float(x2[in_col]), w, acc[2]);
    acc[3] = fmaf(bf16_bits_to_float(x3[in_col]), w, acc[3]);
    acc[4] = fmaf(bf16_bits_to_float(x4[in_col]), w, acc[4]);
    acc[5] = fmaf(bf16_bits_to_float(x5[in_col]), w, acc[5]);
    acc[6] = fmaf(bf16_bits_to_float(x6[in_col]), w, acc[6]);
    acc[7] = fmaf(bf16_bits_to_float(x7[in_col]), w, acc[7]);
  }
  __shared__ float sdata[8][256];
#pragma unroll
  for (int row = 0; row < 8; ++row) sdata[row][tid] = acc[row];
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int row = 0; row < 8; ++row) sdata[row][tid] += sdata[row][tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int row = 0; row < 8; ++row) {
      out[static_cast<int64_t>(row) * out_features + out_col] = sdata[row][0];
    }
  }
}

extern "C" int hipengine_dense_gemv_bf16_f32_out_rowtile4_full(
    const uint16_t* x,
    const uint16_t* weight,
    float* out,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (in_features <= 0 || out_features <= 0 || (in_features % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_gemv_bf16_f32_out_rowtile4_full_kernel,
      dim3(static_cast<unsigned int>(out_features)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      out,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_bf16_f32_out_rowtile8_full(
    const uint16_t* x,
    const uint16_t* weight,
    float* out,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (in_features <= 0 || out_features <= 0 || (in_features % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_gemv_bf16_f32_out_rowtile8_full_kernel,
      dim3(static_cast<unsigned int>(out_features)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      out,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_bf16_f32_out_rowtile4(
    const uint16_t* x,
    const uint16_t* weight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || rows > 4 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_bf16_f32_out_rowtile4_kernel),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

// Two rows per block for the BF16-output GEMVs (`o`'s bf16 staging, and the MLP's
// `down`). Same contract as the F32-output variant above: the weight stream is
// issued once for both rows, and each row keeps the scalar kernel's K traversal
// and local256 reduction order, so a row's result is bit-identical to
// `dense_gemv_out_bf16`'s.
__global__ void dense_gemv_out_bf16_rowtile2_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features) {
  const int64_t out_col = blockIdx.x;
  const int64_t row_base = static_cast<int64_t>(blockIdx.y) * 2;
  const int tid = threadIdx.x;
  const int64_t w_base = out_col * in_features;

  float acc[2] = {0.0f, 0.0f};
  const int64_t vec_stride = static_cast<int64_t>(blockDim.x) * 8;
  const int64_t main_end = (in_features / vec_stride) * vec_stride;
  for (int64_t k_base = static_cast<int64_t>(tid) * 8;
       k_base < main_end;
       k_base += vec_stride) {
    const uint16_t* __restrict__ w_ptr = weight + w_base + k_base;
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        const uint16_t* __restrict__ x_ptr = x + row * in_features + k_base;
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[0]), bf16_bits_to_float(w_ptr[0]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[1]), bf16_bits_to_float(w_ptr[1]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[2]), bf16_bits_to_float(w_ptr[2]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[3]), bf16_bits_to_float(w_ptr[3]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[4]), bf16_bits_to_float(w_ptr[4]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[5]), bf16_bits_to_float(w_ptr[5]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[6]), bf16_bits_to_float(w_ptr[6]), acc[local_row]);
        acc[local_row] = fmaf(bf16_bits_to_float(x_ptr[7]), bf16_bits_to_float(w_ptr[7]), acc[local_row]);
      }
    }
  }
  for (int64_t in_col = main_end + tid;
       in_col < in_features;
       in_col += blockDim.x) {
    const float w = bf16_bits_to_float(weight[w_base + in_col]);
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        acc[local_row] = fmaf(
            bf16_bits_to_float(x[row * in_features + in_col]),
            w,
            acc[local_row]);
      }
    }
  }

  __shared__ float sdata[2][256];
#pragma unroll
  for (int local_row = 0; local_row < 2; ++local_row) {
    sdata[local_row][tid] = acc[local_row];
  }
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int local_row = 0; local_row < 2; ++local_row) {
        sdata[local_row][tid] += sdata[local_row][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int local_row = 0; local_row < 2; ++local_row) {
      const int64_t row = row_base + local_row;
      if (row < rows) {
        out[row * out_features + out_col] = float_to_bf16_bits(sdata[local_row][0]);
      }
    }
  }
}

extern "C" int hipengine_dense_gemv_out_bf16_rowtile2(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_out_bf16_rowtile2_kernel),
      dim3(static_cast<unsigned int>(out_features),
           static_cast<unsigned int>((rows + 1) / 2)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_bf16_f32_out(
    const uint16_t* x,
    const uint16_t* weight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_out_kernel<uint16_t, float, false>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      nullptr,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_out_bf16_residual_bf16_out(
    const uint16_t* x,
    const uint16_t* weight,
    const uint16_t* residual,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || weight == nullptr || residual == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_out_kernel<uint16_t, uint16_t, true>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      residual,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_virtual256_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows != 1 || in_features <= 0 || out_features <= 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_virtual256_local128_out_kernel<uint16_t>),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(128),
      0,
      stream,
      x,
      weight,
      out,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_virtual256_rowtile_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows < 2 || rows > 4 || in_features <= 0 || out_features <= 0 || threads != 128) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_virtual256_local128_rowtile_out_kernel<uint16_t, 4>),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(128),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_rowtile4_full_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (in_features <= 0 || out_features <= 0 || (in_features % 8) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_gemv_rowtile4_full_out_bf16_kernel,
      dim3(static_cast<unsigned int>(out_features)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      out,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_rowtile_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows < 2 || rows > 4 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_rowtile_out_kernel<uint16_t, 4>),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_rowtile8_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows < 2 || rows > 8 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (rows == 8) {
    hipLaunchKernelGGL(
        (dense_gemv_rowtile_bf16_out_kernel<8, true>),
        dim3(static_cast<unsigned int>(out_features)),
        dim3(static_cast<unsigned int>(threads)),
        0,
        stream,
        x,
        weight,
        out,
        rows,
        in_features,
        out_features);
    return static_cast<int>(hipGetLastError());
  }
  hipLaunchKernelGGL(
      (dense_gemv_rowtile_bf16_out_kernel<8>),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_rowtile16_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows < 2 || rows > 16 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (rows == 16) {
    hipLaunchKernelGGL(
        (dense_gemv_rowtile_bf16_out_kernel<16, true>),
        dim3(static_cast<unsigned int>(out_features)),
        dim3(static_cast<unsigned int>(threads)),
        0,
        stream,
        x,
        weight,
        out,
        rows,
        in_features,
        out_features);
    return static_cast<int>(hipGetLastError());
  }
  hipLaunchKernelGGL(
      (dense_gemv_rowtile_bf16_out_kernel<16>),
      dim3(static_cast<unsigned int>(out_features)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}


extern "C" int hipengine_dense_gemv_f32_bf16w_f32_out(
    const float* x,
    const uint16_t* weight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (x == nullptr || weight == nullptr || out == nullptr || rows <= 0 ||
      in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_gemv_f32_bf16w_f32_out_kernel,
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_bf16w_k2048_rowtile8(
    const float* x, const uint16_t* weight, float* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    int64_t threads, hipStream_t stream) {
  if (!x || !weight || !out || rows < 512 || rows > 4096 || in_features != 2048 ||
      (out_features != 128 && out_features != 512 && out_features != 2048 && out_features != 8192) ||
      threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(dense_gemv_bf16w_k2048_rowtile8_kernel,
      dim3(out_features, (rows + 7) / 8), dim3(64), 0, stream,
      x, weight, out, static_cast<int>(out_features), static_cast<int>(rows));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_bf16w_k2048_rowtile8_col2(
    const float* x, const uint16_t* weight, float* out,
    int64_t rows, int64_t in_features, int64_t out_features,
    int64_t threads, hipStream_t stream) {
  if (!x || !weight || !out || rows < 512 || rows > 4096 || in_features != 2048 ||
      (out_features != 128 && out_features != 512 && out_features != 2048 && out_features != 8192) ||
      threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const dim3 grid(out_features / 2, (rows + 7) / 8);
  if ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0) {
    hipLaunchKernelGGL((dense_gemv_bf16w_k2048_rowtile8_col2_kernel<true>),
        grid, dim3(64), 0, stream, x, weight, out, static_cast<int>(out_features), static_cast<int>(rows));
  } else {
    hipLaunchKernelGGL((dense_gemv_bf16w_k2048_rowtile8_col2_kernel<false>),
        grid, dim3(64), 0, stream, x, weight, out, static_cast<int>(out_features), static_cast<int>(rows));
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_bf16_f32w_bf16_out(
    const uint16_t* x,
    const float* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_gemv_bf16_f32w_bf16_out_kernel,
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_pair_gemv_bf16_f32w_bf16_out(
    const uint16_t* x,
    const float* weight_a,
    const float* weight_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows < 1 || rows > 3 || in_features <= 0 || out_features <= 0 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_pair_gemv_bf16_f32w_bf16_out_kernel,
      dim3(
          static_cast<unsigned int>(out_features * 2),
          static_cast<unsigned int>(rows)),
      dim3(256),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out_a,
      out_b,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_pair_gemv_bf16_f32w_bf16_out_rowtile2(
    const uint16_t* x,
    const float* weight_a,
    const float* weight_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows != 4 || in_features <= 0 || out_features <= 0 || threads != 256) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_pair_gemv_bf16_f32w_bf16_out_rowtile2_kernel,
      dim3(static_cast<unsigned int>(out_features * 2), 2),
      dim3(256),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out_a,
      out_b,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_wmma_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 32;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % BK) != 0 || (out_features % BM) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_prefill_wmma_out_kernel<BM, BN, BK, false>),
      dim3(
          static_cast<unsigned int>(out_features / BM),
          static_cast<unsigned int>((rows + BN - 1) / BN)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      nullptr,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

// Low-row variant: same BM=128 accumulation order, but BM=64 halves the tile so
// the grid carries twice as many workgroups. The semantic encoder's deep stages
// run at rows=1 with K up to 8192, where the kernel is weight-traffic bound and
// 64 workgroups on 40 CUs cannot hide the K-loop's shared-memory latency; the
// per-element accumulation order (k0 ascending, then kk ascending) is unchanged,
// so results stay bit-identical to the BM=128 path.
extern "C" int hipengine_dense_prefill_wmma_out_bf16_m64(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % BK) != 0 || (out_features % BM) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_prefill_wmma_out_kernel<BM, BN, BK, false>),
      dim3(
          static_cast<unsigned int>(out_features / BM),
          static_cast<unsigned int>((rows + BN - 1) / BN)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      nullptr,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_wmma_out_bf16_residual_bf16_out(
    const uint16_t* x,
    const uint16_t* weight,
    const uint16_t* residual,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 32;
  if (x == nullptr || weight == nullptr || residual == nullptr || out == nullptr ||
      rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % BK) != 0 || (out_features % BM) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_prefill_wmma_out_kernel<BM, BN, BK, true>),
      dim3(
          static_cast<unsigned int>(out_features / BM),
          static_cast<unsigned int>((rows + BN - 1) / BN)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      residual,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_bf16_wmma_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int kTileK = 32;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || (in_features % kTileK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      dense_prefill_bf16_wmma128_out_kernel,
      dim3(
          static_cast<unsigned int>((out_features + 63) / 64),
          static_cast<unsigned int>((rows + 127) / 128)),
      dim3(128),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_bf16_wmma256x64_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int kTileK = 32;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % kTileK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_prefill_bf16_wmma256_out_kernel<64, 32>),
      dim3(
          static_cast<unsigned int>((out_features + 63) / 64),
          static_cast<unsigned int>((rows + 255) / 256)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_bf16_wmma_f32_out(
    const uint16_t* x,
    const uint16_t* weight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int kTileK = 32;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % kTileK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_prefill_bf16_wmma32x64_out_kernel<float>),
      dim3(
          static_cast<unsigned int>((out_features + 63) / 64),
          static_cast<unsigned int>((rows + 31) / 32)),
      dim3(128),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_bf16_wmma_bf16_out(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int kTileK = 32;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % kTileK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_prefill_bf16_wmma32x64_out_kernel<uint16_t>),
      dim3(
          static_cast<unsigned int>((out_features + 63) / 64),
          static_cast<unsigned int>((rows + 31) / 32)),
      dim3(128),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_bf16_wmma_out_bf16_m64(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || (in_features % BK) != 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_prefill_bf16_wmma_out_kernel<BM, BN, BK>),
      dim3(
          static_cast<unsigned int>((out_features + BM - 1) / BM),
          static_cast<unsigned int>((rows + BN - 1) / BN)),
      dim3(256),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_prefill_gemm_out_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  (void)threads;
  if (rows <= 0 || in_features <= 0 || out_features <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  constexpr int TILE_M = 32;
  constexpr int TILE_N = 8;
  constexpr int TILE_K = 16;
  hipLaunchKernelGGL(
      (dense_prefill_gemm_out_kernel<uint16_t, TILE_M, TILE_N, TILE_K>),
      dim3(
          static_cast<unsigned int>((out_features + TILE_N - 1) / TILE_N),
          static_cast<unsigned int>((rows + TILE_M - 1) / TILE_M)),
      dim3(TILE_N, TILE_M),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_out_fp16(
    const half_t* x,
    const half_t* weight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_out_kernel<half_t, half_t, false>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      nullptr,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_out_f32(
    const float* x,
    const float* weight,
    float* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_gemv_out_kernel<float, float, false>),
      dim3(static_cast<unsigned int>(out_features), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight,
      nullptr,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

namespace {
// Fold the original 256 logical threads to 128 physical threads. Each
// half keeps its eight FP32 FMAs; the two halves meet at the original s=128.
template<int Tile>
__launch_bounds__(128, 4)
__global__ void gdn_coeff_pair(const float* __restrict__ x,
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ ya, float* __restrict__ yb, int rows) {
  constexpr int K = 2048, N = 32;
  const int tid = threadIdx.x;
  const int col = blockIdx.x;
  const int first = blockIdx.y * Tile;
  float aa[2][Tile] = {}, bb[2][Tile] = {};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int k = (tid + half * 128) * 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float4 wa, wb;
      __builtin_memcpy(&wa, __builtin_assume_aligned(a + col*K + k + j*4, 16), 16);
      __builtin_memcpy(&wb, __builtin_assume_aligned(b + col*K + k + j*4, 16), 16);
#pragma unroll
      for (int r = 0; r < Tile; ++r) {
        if (first + r >= rows) continue;
        float4 xv;
        __builtin_memcpy(&xv, __builtin_assume_aligned(x + (first+r)*K + k + j*4, 16), 16);
        float av = aa[half][r], bv = bb[half][r];
        av = fmaf(xv.x, wa.x, av); bv = fmaf(xv.x, wb.x, bv);
        av = fmaf(xv.y, wa.y, av); bv = fmaf(xv.y, wb.y, bv);
        av = fmaf(xv.z, wa.z, av); bv = fmaf(xv.z, wb.z, bv);
        av = fmaf(xv.w, wa.w, av); bv = fmaf(xv.w, wb.w, bv);
        aa[half][r] = av; bb[half][r] = bv;
      }
    }
  }
  __shared__ float tmp[2][Tile][128];
#pragma unroll
  for (int r = 0; r < Tile; ++r) {
    tmp[0][r][tid] = aa[0][r] + aa[1][r];
    tmp[1][r][tid] = bb[0][r] + bb[1][r];
  }
  __syncthreads();
  if (tid < 64) {
#pragma unroll
    for (int r = 0; r < Tile; ++r) {
      tmp[0][r][tid] += tmp[0][r][tid+64];
      tmp[1][r][tid] += tmp[1][r][tid+64];
    }
  }
  __syncthreads();
  if (tid < 32) {
#pragma unroll
    for (int r = 0; r < Tile; ++r) {
      float sa = tmp[0][r][tid] + tmp[0][r][tid+32];
      float sb = tmp[1][r][tid] + tmp[1][r][tid+32];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        sa += __shfl_down(sa, d, 32);
        sb += __shfl_down(sb, d, 32);
      }
      if (tid == 0 && first + r < rows) {
        ya[(first+r)*N + col] = sa;
        yb[(first+r)*N + col] = sb;
      }
    }
  }
}
}

extern "C" int hipengine_qwen4_gdn_coeff_pair_f32(const float* x, const float* a,
    const float* b, float* ya, float* yb, int rows, hipStream_t stream) {
  if (!x || !a || !b || !ya || !yb || (rows != 1 && (rows < 512 || rows > 4096)) ||
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(a) |
        reinterpret_cast<uintptr_t>(b)) & 15)) return hipErrorInvalidValue;
#define RUN(T) hipLaunchKernelGGL((gdn_coeff_pair<T>),dim3(32,(rows+(T)-1)/(T)),dim3(128),0,stream,x,a,b,ya,yb,rows)
  if (rows == 1) { RUN(1); }
  else { RUN(8); }
#undef RUN
  return hipGetLastError();
}

extern "C" int hipengine_dense_dual_gemv_out_bf16(
    const uint16_t* x,
    const uint16_t* weight_a,
    const uint16_t* weight_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features_a <= 0 || out_features_b <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_dual_gemv_out_kernel<uint16_t>),
      dim3(static_cast<unsigned int>(out_features_a + out_features_b), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_dual_gemv_out_bf16_rowtile2(
    const uint16_t* x,
    const uint16_t* weight_a,
    const uint16_t* weight_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features_a <= 0 || out_features_b <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_dual_gemv_out_bf16_rowtile2_kernel),
      dim3(static_cast<unsigned int>(out_features_a + out_features_b),
           static_cast<unsigned int>((rows + 1) / 2)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_dual_gemv_out_fp16(
    const half_t* x,
    const half_t* weight_a,
    const half_t* weight_b,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features_a <= 0 || out_features_b <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_dual_gemv_out_kernel<half_t>),
      dim3(static_cast<unsigned int>(out_features_a + out_features_b), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_dual_gemv_separate_out_bf16(
    const uint16_t* x,
    const uint16_t* weight_a,
    const uint16_t* weight_b,
    uint16_t* out_a,
    uint16_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features_a <= 0 || out_features_b <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_dual_gemv_separate_out_kernel<uint16_t>),
      dim3(static_cast<unsigned int>(out_features_a + out_features_b), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out_a,
      out_b,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_dual_gemv_separate_out_fp16(
    const half_t* x,
    const half_t* weight_a,
    const half_t* weight_b,
    half_t* out_a,
    half_t* out_b,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    int64_t threads,
    hipStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features_a <= 0 || out_features_b <= 0 || !valid_threads(threads)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  hipLaunchKernelGGL(
      (dense_dual_gemv_separate_out_kernel<half_t>),
      dim3(static_cast<unsigned int>(out_features_a + out_features_b), static_cast<unsigned int>(rows)),
      dim3(static_cast<unsigned int>(threads)),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out_a,
      out_b,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_out_bf16_wmma(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!valid_wmma_shape(rows, in_features, out_features)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t row_tiles = (rows + kDenseWmmaTileM - 1) / kDenseWmmaTileM;
  const int64_t col_tiles = (out_features + kDenseWmmaTileN - 1) / kDenseWmmaTileN;
  hipLaunchKernelGGL(
      dense_gemv_out_bf16_wmma_kernel,
      dim3(static_cast<unsigned int>(col_tiles), static_cast<unsigned int>(row_tiles)),
      dim3(static_cast<unsigned int>(kDenseWmmaWave)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_gemv_out_fp16_wmma(
    const half_t* x,
    const half_t* weight,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features,
    hipStream_t stream) {
  if (!valid_wmma_shape(rows, in_features, out_features)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t row_tiles = (rows + kDenseWmmaTileM - 1) / kDenseWmmaTileM;
  const int64_t col_tiles = (out_features + kDenseWmmaTileN - 1) / kDenseWmmaTileN;
  hipLaunchKernelGGL(
      dense_gemv_out_fp16_wmma_kernel,
      dim3(static_cast<unsigned int>(col_tiles), static_cast<unsigned int>(row_tiles)),
      dim3(static_cast<unsigned int>(kDenseWmmaWave)),
      0,
      stream,
      x,
      weight,
      out,
      rows,
      in_features,
      out_features);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_dual_gemv_out_bf16_wmma(
    const uint16_t* x,
    const uint16_t* weight_a,
    const uint16_t* weight_b,
    uint16_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    hipStream_t stream) {
  if (!valid_wmma_shape(rows, in_features, out_features_a) || out_features_b <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t total_out = out_features_a + out_features_b;
  const int64_t row_tiles = (rows + kDenseWmmaTileM - 1) / kDenseWmmaTileM;
  const int64_t col_tiles = (total_out + kDenseWmmaTileN - 1) / kDenseWmmaTileN;
  hipLaunchKernelGGL(
      dense_dual_gemv_out_bf16_wmma_kernel,
      dim3(static_cast<unsigned int>(col_tiles), static_cast<unsigned int>(row_tiles)),
      dim3(static_cast<unsigned int>(kDenseWmmaWave)),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hipengine_dense_dual_gemv_out_fp16_wmma(
    const half_t* x,
    const half_t* weight_a,
    const half_t* weight_b,
    half_t* out,
    int64_t rows,
    int64_t in_features,
    int64_t out_features_a,
    int64_t out_features_b,
    hipStream_t stream) {
  if (!valid_wmma_shape(rows, in_features, out_features_a) || out_features_b <= 0) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t total_out = out_features_a + out_features_b;
  const int64_t row_tiles = (rows + kDenseWmmaTileM - 1) / kDenseWmmaTileM;
  const int64_t col_tiles = (total_out + kDenseWmmaTileN - 1) / kDenseWmmaTileN;
  hipLaunchKernelGGL(
      dense_dual_gemv_out_fp16_wmma_kernel,
      dim3(static_cast<unsigned int>(col_tiles), static_cast<unsigned int>(row_tiles)),
      dim3(static_cast<unsigned int>(kDenseWmmaWave)),
      0,
      stream,
      x,
      weight_a,
      weight_b,
      out,
      rows,
      in_features,
      out_features_a,
      out_features_b);
  return static_cast<int>(hipGetLastError());
}
