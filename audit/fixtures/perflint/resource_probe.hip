// Analysis-only resource mutation. Never linked into the product runtime.
#include <hip/hip_runtime.h>
#ifndef PERFLINT_PRIVATE_ARRAY
#define PERFLINT_PRIVATE_ARRAY 0
#endif

extern "C" __global__ void perflint_resource_probe(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
#if PERFLINT_PRIVATE_ARRAY
  volatile float scratch[64];
  for (int j = 0; j < 64; ++j) scratch[j] = x[i] + j;
  out[i] = scratch[i % 64];
#else
  out[i] = x[i] + (i % 64);
#endif
}
