#include <hip/hip_runtime.h>

namespace {
__device__ unsigned short round_bf16(float x) {
  unsigned bits = __float_as_uint(x);
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

// Each wave packs one Q or K head, its matching V and gate, and computes
// the inverse norm from the rounded values consumed by both Loom stages.
__global__ void pack_gdn_card(const float* conv, const float* gate,
                              unsigned short* x, unsigned short* z, float* inverse) {
  int head = blockIdx.x * 8 + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int row = head / 32;
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int channel = head * 128 + j * 32 + lane;
    int qk = row * 4096 + channel;
    unsigned short bits = round_bf16(conv[qk]);
    x[qk] = bits;
    x[qk + 4096] = round_bf16(conv[qk + 4096]);
    z[channel] = round_bf16(gate[channel]);
    float value = __uint_as_float(static_cast<unsigned>(bits) << 16);
    sum += value * value;
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d);
  if (!lane) inverse[head] = rsqrtf(sum + 1e-6f);
}
}  // namespace

extern "C" int hipengine_pack_gdn_card(const float* conv, const float* gate,
    unsigned short* x, unsigned short* z, float* inverse, int rows, hipStream_t stream) {
  pack_gdn_card<<<4 * rows, 256, 0, stream>>>(conv, gate, x, z, inverse);
  return hipGetLastError();
}
