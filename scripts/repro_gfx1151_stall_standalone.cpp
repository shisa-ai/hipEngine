// Model-free attempt at the gfx1151 stuck-wave stall. No hipEngine code, weights or Python.
//
//   hipcc -O3 --offload-arch=gfx1151 scripts/repro_gfx1151_stall_standalone.cpp -o stall_repro
//   ./stall_repro [seconds=60] [burst=600] [seed=1]
//
// Prints CLEAN (exit 0), or STALL (exit 1) when a burst has not finished after 12 s; a burst
// normally takes milliseconds. On STALL it stays alive for capture_gfx1151_stall.py until killed.
//
// Shape copied from the captured stalls: one stream, bursts of short kernels in random order,
// 64 distinct kernels of several KB each (more code than the shader I-cache, so launches keep
// missing and prefetching), kernel arguments through scalar loads, and four-wave workgroups
// that meet at a barrier. See docs/reference/DEBUG-GFX1151-SERVING-STALL.md.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <unistd.h>
#include <utility>

constexpr int kKernels = 64, kUnroll = 192, kGroup = 128;
constexpr size_t kWords = 64u << 20;  // 256 MiB of input, larger than every cache

template <int ID>
__global__ void work(const float* __restrict__ in, float* __restrict__ out, uint64_t mask, uint64_t seed) {
  __shared__ float shared[kGroup];
  const int me = threadIdx.x;
  float acc = 0;
#pragma unroll
  for (int i = 0; i < kUnroll; ++i)  // distinct constants per ID stop the compiler merging kernels
    acc = acc * (1.0f + 1e-6f * (ID * 257 + i)) +
          ((i & 15) ? float(ID ^ i) : in[(seed + blockIdx.x * 7919ull + me + i * 4099ull) & mask]);
  shared[me] = acc;
  __syncthreads();
  float sum = 0;
  for (int i = 0; i < kGroup; i += 8) sum += shared[(me + i) & (kGroup - 1)];
  out[blockIdx.x * kGroup + me] = sum;
}

using Launch = void (*)(const float*, float*, uint64_t, int, hipStream_t);
template <int ID>
void launch(const float* in, float* out, uint64_t seed, int groups, hipStream_t stream) {
  work<ID><<<groups, kGroup, 0, stream>>>(in, out, kWords - 1, seed);
}
template <int... I>
constexpr auto table(std::integer_sequence<int, I...>) { return std::array<Launch, sizeof...(I)>{launch<I>...}; }

#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); exit(2); } } while (0)

int main(int argc, char** argv) {
  using clock = std::chrono::steady_clock;
  const double seconds = argc > 1 ? atof(argv[1]) : 60;
  const int burst = argc > 2 ? atoi(argv[2]) : 600;
  std::mt19937_64 rng(argc > 3 ? atoi(argv[3]) : 1);
  const auto kernels = table(std::make_integer_sequence<int, kKernels>{});
  const int sizes[] = {4, 8, 40, 160, 640, 1088};  // workgroups, spanning the captured grids
  float *in, *out;
  CHECK(hipMalloc(&in, kWords * sizeof(float)));
  CHECK(hipMalloc(&out, 1088 * kGroup * sizeof(float)));
  CHECK(hipMemsetD32(in, 0x3f800000, kWords));
  hipStream_t stream;
  CHECK(hipStreamCreate(&stream));
  auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
  const auto start = clock::now();
  uint64_t dispatches = 0, bursts = 0;
  double slowest = 0;
  while (since(start) < seconds) {
    for (int i = 0; i < burst; ++i)
      kernels[rng() % kKernels](in, out, rng(), sizes[rng() % 6], stream);
    const auto submitted = clock::now();
    hipError_t state;
    while ((state = hipStreamQuery(stream)) == hipErrorNotReady) {
      if (since(submitted) > 12) {
        printf("STALL pid %d after %.0f s, %lu bursts, %lu dispatches\n", getpid(), since(start) - 12, bursts, dispatches);
        fflush(stdout);
        pause();
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    CHECK(state);
    slowest = std::max(slowest, since(submitted));
    dispatches += burst;
    ++bursts;
    if (rng() % 4 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(rng() % 30));  // idle gaps between requests
  }
  printf("CLEAN %.0f s, %lu bursts, %lu dispatches, slowest burst %.1f ms\n", since(start), bursts, dispatches, slowest * 1e3);
  return 0;
}
