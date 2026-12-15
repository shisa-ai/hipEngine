// One thread per token/feature. Match NumPy's strided axis reduction:
// multiply in FP32, then accumulate in route order without contraction.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
__global__ void hy4_routed_sum_f32(const float* __restrict__ values,
                                  const float* __restrict__ weights,
                                  float* __restrict__ output, int64_t routes,
                                  int64_t width, int64_t elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const int64_t token = i / width;
  const int64_t first = token * routes;
  const int64_t col = i % width;
  float sum = 0.0f;
  for (int64_t route = 0; route < routes; ++route) {
    const float product = values[(first + route) * width + col] * weights[first + route];
    sum += product;
  }
  output[i] = sum;
}
}

extern "C" int hipengine_hy4_routed_sum_f32(const float* values, const float* weights,
    float* output, int64_t rows, int64_t routes, int64_t width, hipStream_t stream) {
  if (!values || !weights || !output || rows <= 0 || routes <= 0 || width <= 1 ||
      rows > INT32_MAX / width || rows * width > INT64_MAX / routes) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t elements = rows * width;
  hipLaunchKernelGGL(hy4_routed_sum_f32, dim3((elements + 255) / 256), dim3(256), 0, stream,
                    values, weights, output, routes, width, elements);
  return static_cast<int>(hipGetLastError());
}
