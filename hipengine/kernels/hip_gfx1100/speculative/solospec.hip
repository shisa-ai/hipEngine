// SoloSpec draft rows: y += scale * B @ (A @ x) on some rows of a packed block.
//
// The target projection has already prepared x as grouped INT8 codes with one
// FP32 scale per 256 values (see gguf_q4_k_uniform.h). Reading them here avoids
// materializing BF16 activations only for the adapter. A and B are FP16. Both
// products run on FP16 matrix units with FP32 accumulation, so the rank values
// between them round to FP16.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int MAX_ROWS = 16;
constexpr int GROUP = 256;
constexpr int WAVES = 8;

typedef _Float16 half_t;
typedef half_t half16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
  const uint32_t bits = __float_as_uint(value);
  return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

}  // namespace

struct SoloSegment {
  const half_t* b;  // [outputs, rank]
  uint16_t* y;      // [rows, outputs] BF16, updated in place
  int outputs;
  int rank_offset;
};

// h[row, k] = sum_g scale[row, g] * sum_i code[row, g, i] * A[k, g, i].
// Each workgroup owns sixteen ranks and all draft rows. Its waves share the
// 256-value groups. Codes and A are exact in FP16; the products add in FP32.
__global__ __launch_bounds__(32 * WAVES) void solospec_down_kernel(
    const signed char* __restrict__ work, const half_t* __restrict__ a,
    float* __restrict__ h, int block_rows, int first, int rows, int hidden, int rank) {
  __shared__ float partial[WAVES][8 * 32];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int lane16 = lane & 15, half_id = lane >> 4;
  const int k = blockIdx.x * 16 + lane16;
  const int groups = hidden / GROUP;
  const auto scales = reinterpret_cast<const float*>(work + block_rows * hidden) + block_rows * groups;
  const signed char* x = work + static_cast<int64_t>(first + lane16) * hidden;
  const half_t* ak = a + static_cast<int64_t>(k) * hidden;
  float8_t total = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int g = wave; g < groups; g += WAVES) {
    float8_t part = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int j = 0; j < GROUP / 16; ++j) {
      const int col = g * GROUP + j * 16;
      half16_t x_frag{}, a_frag{};
      if (lane16 < rows) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + col);
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 16; ++i)
          x_frag[i] = static_cast<half_t>(static_cast<short>(static_cast<signed char>(words[i / 4] >> (8 * (i % 4)))));
      }
      if (k < rank) a_frag = *reinterpret_cast<const half16_t*>(ak + col);
      part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x_frag, a_frag, part);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int row = 2 * j + half_id;
      if (row < rows) total[j] += part[j] * scales[(first + row) * groups + g];
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) partial[wave][j * 32 + lane] = total[j];
  __syncthreads();
  if (k >= rank) return;
  // 256 sums over the waves, one per thread.
  const int slot = threadIdx.x;
  const int row = 2 * (slot >> 5) + half_id;
  if (row >= rows) return;
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < WAVES; ++w) sum += partial[w][slot];
  h[row * rank + k] = sum;
}

// y[row, o] += scale * sum_k h[row, k] * B[o, k], sixteen outputs per wave.
template<int Count>
struct SoloSegments { SoloSegment item[Count]; };

template<int Count>
__global__ __launch_bounds__(32 * WAVES) void solospec_up_kernel(
    const float* __restrict__ h, SoloSegments<Count> segments, int first, int rows,
    int rank, int stride, float scale) {
  const int lane = threadIdx.x & 31, lane16 = lane & 15, half_id = lane >> 4;
  // Segments start on their own sixteen-output tile.
  int tile = blockIdx.x * WAVES + (threadIdx.x >> 5), s = 0;
  while (s < Count && tile >= (segments.item[s].outputs + 15) / 16)
    tile -= (segments.item[s++].outputs + 15) / 16;
  if (s == Count) return;
  const SoloSegment seg = segments.item[s];
  const int out = tile * 16 + lane16;
  const half_t* b = seg.b + static_cast<int64_t>(out) * rank;
  const float* hr = h + lane16 * stride + seg.rank_offset;
  float8_t sum = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < rank; k += 16) {
    half16_t h_frag{}, b_frag{};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (k + i < rank) {
        if (lane16 < rows) h_frag[i] = static_cast<half_t>(hr[k + i]);
        if (out < seg.outputs) b_frag[i] = b[k + i];
      }
    }
    sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h_frag, b_frag, sum);
  }
  if (out >= seg.outputs) return;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int row = 2 * j + half_id;
    if (row >= rows) break;
    uint16_t* y = seg.y + static_cast<int64_t>(first + row) * seg.outputs + out;
    *y = f32_to_bf16(bf16_to_f32(*y) + scale * sum[j]);
  }
}

// The mask token is only an input. Remove it from the draft rows' choices.
__global__ void solospec_drop_logit_kernel(uint16_t* logits, int64_t vocab, int first, int rows, int token) {
  if (threadIdx.x < static_cast<unsigned>(rows))
    logits[(first + threadIdx.x) * vocab + token] = 0xFF80u;
}

extern "C" int hipengine_solospec_down(
    const signed char* work, const void* a, float* h, int block_rows, int first, int rows,
    int hidden, int rank, hipStream_t stream) {
  if (!work || !a || !h || first < 0 || rows <= 0 || rows > MAX_ROWS || first + rows > block_rows ||
      hidden <= 0 || hidden % GROUP || rank <= 0)
    return hipErrorInvalidValue;
  solospec_down_kernel<<<(rank + 15) / 16, 32 * WAVES, 0, stream>>>(
      work, static_cast<const _Float16*>(a), h, block_rows, first, rows, hidden, rank);
  return hipGetLastError();
}

template<int Count>
static int solospec_up(const float* h, const void* const* b, uint16_t* const* y, const int* outputs,
                       int first, int rows, int rank, float scale, hipStream_t stream) {
  SoloSegments<Count> segments{};
  int tiles = 0;
  for (int i = 0; i < Count; ++i) {
    if (!b[i] || !y[i] || outputs[i] <= 0) return hipErrorInvalidValue;
    segments.item[i] = {static_cast<const _Float16*>(b[i]), y[i], outputs[i], i * rank};
    tiles += (outputs[i] + 15) / 16;
  }
  solospec_up_kernel<Count><<<(tiles + WAVES - 1) / WAVES, 32 * WAVES, 0, stream>>>(
      h, segments, first, rows, rank, Count * rank, scale);
  return hipGetLastError();
}

extern "C" int hipengine_solospec_up(
    const float* h, const void* const* b, uint16_t* const* y, const int* outputs, int count,
    int first, int rows, int rank, float scale, hipStream_t stream) {
  if (!h || !b || !y || !outputs || first < 0 || rows <= 0 || rows > MAX_ROWS || rank <= 0)
    return hipErrorInvalidValue;
  if (count == 1) return solospec_up<1>(h, b, y, outputs, first, rows, rank, scale, stream);
  if (count == 3) return solospec_up<3>(h, b, y, outputs, first, rows, rank, scale, stream);
  return hipErrorInvalidValue;
}

extern "C" int hipengine_solospec_drop_logit(
    uint16_t* logits, int64_t vocab, int first, int rows, int token, hipStream_t stream) {
  if (!logits || vocab <= 0 || first < 0 || rows <= 0 || rows > 32 || token < 0 || token >= vocab)
    return hipErrorInvalidValue;
  solospec_drop_logit_kernel<<<1, 32, 0, stream>>>(logits, vocab, first, rows, token);
  return hipGetLastError();
}
