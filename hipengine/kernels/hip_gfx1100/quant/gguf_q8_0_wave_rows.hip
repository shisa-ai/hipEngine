// Products of up to eight rows with a GGUF Q8_0 matrix, one output feature per wave.
//
// With so few rows the time is that of reading the weights. A wave reads its weight row in one
// straight run, and each load of a lane brings eight weights, so 32 lanes ask for 256 bytes at
// once. Kernels that load single bytes, or in which a wave has eight weight rows, keep fewer
// requests in flight: 155 to 205 GB/s on a Radeon 8060S against 200 to 218 here.
//
// Every row has the same bits however many there are.
#include <hip/hip_runtime.h>

#include <stdint.h>

namespace {

constexpr int kBlock = 32, kBlockBytes = 34;

struct F32 { using type = float; };
struct F16 { using type = _Float16; };
struct BF16 { using type = uint16_t; };

template <class T>
__device__ __forceinline__ float to_float(typename T::type v);
template <> __device__ __forceinline__ float to_float<F32>(float v) { return v; }
template <> __device__ __forceinline__ float to_float<F16>(_Float16 v) { return static_cast<float>(v); }
template <> __device__ __forceinline__ float to_float<BF16>(uint16_t v) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ void put(float* y, float v) { *y = v; }
__device__ __forceinline__ void put(uint16_t* y, float v) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, v);
  *y = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

// The products of R rows with one output feature, whose Q8_0 blocks begin at ``row``.
template <class In, class Out, int R>
__device__ __forceinline__ void feature_products(
    const typename In::type* __restrict__ x, const uint8_t* __restrict__ row,
    typename Out::type* __restrict__ y, int width, int stride) {
  using four = typename In::type __attribute__((ext_vector_type(4)));
  const int lane = threadIdx.x;
  float sum[R] = {};
  for (int k = 0; k < width; k += 8 * 32) {
    const uint8_t* block = row + (k / kBlock + lane / 4) * kBlockBytes;
    uint64_t codes;
    uint16_t half;
    __builtin_memcpy(&codes, block + 2 + lane % 4 * 8, 8);
    __builtin_memcpy(&half, block, 2);
    const float scale = static_cast<float>(__builtin_bit_cast(_Float16, half));
    float q[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) q[e] = static_cast<float>(static_cast<int8_t>(codes >> (8 * e)));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const four* from = reinterpret_cast<const four*>(x + static_cast<int64_t>(r) * width + k + lane * 8);
      const four a = from[0], b = from[1];
      float part = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) part = fmaf(to_float<In>(a[e]), q[e], part);
#pragma unroll
      for (int e = 0; e < 4; ++e) part = fmaf(to_float<In>(b[e]), q[4 + e], part);
      sum[r] = fmaf(scale, part, sum[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float total = sum[r];
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) total += __shfl_down(total, offset, 32);
    if (lane == 0) put(y + static_cast<int64_t>(r) * stride, total);
  }
}

template <class In, class Out, int R>
__global__ __launch_bounds__(32) void q8_0_wave_rows(
    const typename In::type* __restrict__ x, const uint8_t* __restrict__ w,
    typename Out::type* __restrict__ y, int width, int features) {
  const int feature = blockIdx.x;
  feature_products<In, Out, R>(
      x, w + static_cast<int64_t>(feature) * (width / kBlock * kBlockBytes), y + feature, width, features);
}

// One matrix of many, ``selected`` for each output row: the experts of a few tokens. The next ``share``
// output rows read the same row of x.
template <class In, class Out>
__global__ __launch_bounds__(32) void q8_0_wave_selected(
    const typename In::type* __restrict__ x, const int64_t* __restrict__ selected, const uint8_t* __restrict__ w,
    typename Out::type* __restrict__ y, int width, int features, int share) {
  const int out_row = blockIdx.x / features, feature = blockIdx.x % features;
  feature_products<In, Out, 1>(
      x + static_cast<int64_t>(out_row / share) * width,
      w + (selected[out_row] * features + feature) * (width / kBlock * kBlockBytes),
      y + static_cast<int64_t>(out_row) * features + feature, width, features);
}

// Several matrices that read the same rows, some of them dense FP32. Those come first: a row of
// theirs takes four times as long, and as the last ones they would run alone at the end.
constexpr int kMostParts = 4;
struct Part {
  const void* weight;
  void* out;
  int features;
  int dense;
};
struct Parts {
  Part part[kMostParts];
};

template <class In, class Out, int R>
__global__ __launch_bounds__(32) void q8_0_wave_set(
    const typename In::type* __restrict__ x, Parts parts, int width) {
  using four = typename In::type __attribute__((ext_vector_type(4)));
  int feature = blockIdx.x, p = 0;
  while (feature >= parts.part[p].features) feature -= parts.part[p++].features;
  const Part part = parts.part[p];
  if (!part.dense) {
    feature_products<In, Out, R>(
        x, static_cast<const uint8_t*>(part.weight) + static_cast<int64_t>(feature) * (width / kBlock * kBlockBytes),
        static_cast<typename Out::type*>(part.out) + feature, width, part.features);
    return;
  }
  const float* row = static_cast<const float*>(part.weight) + static_cast<int64_t>(feature) * width;
  float sum[R] = {};
  for (int k = threadIdx.x * 8; k < width; k += 256) {
    const float4* from = reinterpret_cast<const float4*>(row + k);
    const float4 w[2] = {from[0], from[1]};
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const four* with = reinterpret_cast<const four*>(x + static_cast<int64_t>(r) * width + k);
      const four at[2] = {with[0], with[1]};
#pragma unroll
      for (int e = 0; e < 8; ++e) sum[r] = fmaf(to_float<In>(at[e / 4][e % 4]), (&w[e / 4].x)[e % 4], sum[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float total = sum[r];
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) total += __shfl_down(total, offset, 32);
    if (threadIdx.x == 0)
      put(static_cast<typename Out::type*>(part.out) + static_cast<int64_t>(r) * part.features + feature, total);
  }
}

template <class In, class Out>
int launch(const void* x, const void* w, void* y, int rows, int width, int features, hipStream_t stream) {
  if (!x || !w || !y || rows < 1 || rows > 8 || width <= 0 || width % 256 || features <= 0)
    return hipErrorInvalidValue;
#define ROWS(R)                                                                              \
  case R:                                                                                    \
    q8_0_wave_rows<In, Out, R><<<features, 32, 0, stream>>>(                                 \
        static_cast<const typename In::type*>(x), static_cast<const uint8_t*>(w),            \
        static_cast<typename Out::type*>(y), width, features);                               \
    break;
  switch (rows) { ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8) }
#undef ROWS
  return hipGetLastError();
}

template <class In, class Out>
int launch_set(const void* x, const Parts& parts, int rows, int width, hipStream_t stream) {
  int features = 0;
  for (const Part& part : parts.part) {
    if (part.features < 0 || (part.features && (!part.weight || !part.out))) return hipErrorInvalidValue;
    features += part.features;
  }
  if (!x || rows < 1 || rows > 8 || width <= 0 || width % 256 || !features) return hipErrorInvalidValue;
#define ROWS(R)                                                                              \
  case R:                                                                                    \
    q8_0_wave_set<In, Out, R><<<features, 32, 0, stream>>>(                                       \
        static_cast<const typename In::type*>(x), parts, width);                             \
    break;
  switch (rows) { ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8) }
#undef ROWS
  return hipGetLastError();
}

}  // namespace

#define ENTRY(NAME, IN, OUT)                                                                        \
  extern "C" int hipengine_gguf_q8_0_wave_rows_##NAME(const void* x, const void* w, void* y,        \
                                                      int rows, int width, int features,            \
                                                      hipStream_t stream) {                         \
    return launch<IN, OUT>(x, w, y, rows, width, features, stream);                                 \
  }
ENTRY(f32_f32, F32, F32)
ENTRY(f16_f32, F16, F32)
ENTRY(bf16_f32, BF16, F32)
ENTRY(f32_bf16, F32, BF16)
ENTRY(bf16_bf16, BF16, BF16)

extern "C" int hipengine_gguf_q8_0_wave_selected(
    const void* x, const void* selected, const void* w, void* y, int x_rows, int selected_rows, int width, int features,
    hipStream_t stream) {
  if (!x || !selected || !w || !y || x_rows < 1 || selected_rows < 1 || selected_rows % x_rows || width <= 0 ||
      width % 256 || features <= 0)
    return hipErrorInvalidValue;
  q8_0_wave_selected<BF16, BF16><<<selected_rows * features, 32, 0, stream>>>(
      static_cast<const uint16_t*>(x), static_cast<const int64_t*>(selected), static_cast<const uint8_t*>(w),
      static_cast<uint16_t*>(y), width, features, selected_rows / x_rows);
  return hipGetLastError();
}

// ``weights``, ``outs``, ``features`` and ``dense`` have an entry for each of up to four matrices.
extern "C" int hipengine_gguf_q8_0_wave_set(
    const void* x, const void* const* weights, void* const* outs, const int* features, const int* dense, int count,
    int rows, int width, int form, hipStream_t stream) {  // 0 and 1 are FP32 and FP16 rows to FP32, 2 is BF16 to BF16.
  if (count < 1 || count > kMostParts) return hipErrorInvalidValue;
  Parts parts{};
  for (int i = 0; i < count; ++i) parts.part[i] = {weights[i], outs[i], features[i], dense[i]};
  switch (form) {
    case 0: return launch_set<F32, F32>(x, parts, rows, width, stream);
    case 1: return launch_set<F16, F32>(x, parts, rows, width, stream);
    case 2: return launch_set<BF16, BF16>(x, parts, rows, width, stream);
    default: return hipErrorInvalidValue;
  }
}
