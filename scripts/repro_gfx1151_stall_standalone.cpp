// Self-contained gfx1151 compute-queue stall: one file, random data, no other project code.
//
//   hipcc -O3 -std=c++17 -mcumode --offload-arch=gfx1151 scripts/repro_gfx1151_stall_standalone.cpp -o stall_repro
//   ./stall_repro [seconds=30] [rescue=1] [gap_us=100000] [layers=4] [seed=1]
//
// Submits bursts of `layers` x (matmul, small norm, matmul) on one stream, with a random host
// pause of 0..gap_us after each. A burst normally takes milliseconds; one that has not finished
// after 1 s is a stall.
//   rescue=1  free it by making KFD unmap and remap the queue (an all-ones CU mask, no
//             privilege needed), count it and carry on
//   rescue=0  print STALL and stay alive for inspection, until killed
// Build with -DSHIFT=n to move the matmul's code n x 4 bytes. Its loop's position modulo 32 bytes
// changes how often it stalls, so a small code change can hide the problem.
// Exit code: 0 no stall, 1 at least one stall, 2 error.
// See docs/reference/DEBUG-GFX1151-SERVING-STALL.md.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <linux/kfd_ioctl.h>
#include <random>
#include <string>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef SHIFT
#define SHIFT 0
#endif
constexpr int kInputs = 5120, kRows = 96, kRowTiles = 3, kNorms = 4;
constexpr int kBlockBytes = 2368;  // one weight block: 256 inputs x 16 outputs

using half = _Float16;
using half16 = half __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

__device__ inline float from_bf16(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ inline uint16_t to_bf16(float v) {
  const uint32_t bits = __float_as_uint(v);
  return uint16_t((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}
__device__ inline float half_at(const uint8_t* p) {
  union { uint16_t bits; half value; } u;
  u.bits = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
  return float(u.value);
}
__device__ inline half16 load_row(const half* __restrict__ x, int64_t row, int64_t inputs, int64_t first, bool valid) {
  if (!valid) {
    half16 zero;
#pragma unroll
    for (int i = 0; i < 16; ++i) zero[i] = half(0);
    return zero;
  }
  return *reinterpret_cast<const half16*>(x + row * inputs + first);
}
__device__ inline uint8_t weight4(const uint8_t* __restrict__ block, int input, int lane) {
  const uint8_t two = block[320 + input * 8 + (lane >> 1)];
  return (lane & 1) ? (two >> 4) : (two & 0x0Fu);
}

// 4-bit matrix multiply with WMMA. Each workgroup is one wave, with no barrier and no LDS, and
// computes 48 rows x 16 outputs. A weight block holds 16 scales and 16 minimums (fp16), 8x16
// sub-scales, 8x16 sub-minimums and the 4-bit values.
__launch_bounds__(32, 2)
__global__ void matmul(const half* __restrict__ x, const uint8_t* __restrict__ weights, uint16_t* __restrict__ out,
                       int64_t rows, int64_t inputs, int64_t outputs) {
  asm volatile(".rept %c0\n s_nop 0\n .endr" : : "i"(SHIFT));
  const int64_t column = blockIdx.x, row_base = int64_t(blockIdx.y) * kRowTiles * 16;
  const int lane = threadIdx.x & 15, half_id = threadIdx.x >> 4;
  const int64_t blocks = inputs / 256, columns = outputs / 16;
  float8 acc[kRowTiles];
#pragma unroll
  for (int t = 0; t < kRowTiles; ++t) acc[t] = float8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* block = weights + ((column < columns ? column : columns - 1) * blocks + b) * int64_t(kBlockBytes);
    const float d = half_at(block + lane * 2), dmin = half_at(block + 32 + lane * 2);
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const float scale = d * float(block[64 + sub * 16 + lane]), low = dmin * float(block[192 + sub * 16 + lane]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        half16 a[kRowTiles], w;
#pragma unroll
        for (int t = 0; t < kRowTiles; ++t) {
          const int64_t row = row_base + t * 16 + lane;
          a[t] = load_row(x, row < rows ? row : 0, inputs, b * 256 + (sub * 32 + k * 16), row < rows);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = half(scale * float(weight4(block, sub * 32 + k * 16 + i, lane)) - low);
#pragma unroll
        for (int t = 0; t < kRowTiles; ++t) acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[t], w, acc[t]);
      }
    }
  }
#pragma unroll
  for (int once = 0; once < 1; ++once) {
    const int64_t to = column * 16 + lane;
    if (to >= outputs) continue;
#pragma unroll
    for (int t = 0; t < kRowTiles; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t row = row_base + t * 16 + half_id + j * 2;
        if (row < rows) out[row * outputs + to] = to_bf16(acc[t][j]);
      }
  }
}

// Small RMSNorm: four workgroups of 256 with an LDS reduction.
__global__ void norm(const uint16_t* __restrict__ x, uint16_t* __restrict__ out) {
  __shared__ float part[256];
  const int me = threadIdx.x;
  const uint16_t* row = x + blockIdx.x * kInputs;
  float sum = 0;
  for (int i = me; i < kInputs; i += 256) sum += from_bf16(row[i]) * from_bf16(row[i]);
  part[me] = sum;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (me < stride) part[me] += part[me + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(part[0] / kInputs + 1e-6f);
  for (int i = me; i < kInputs; i += 256) out[blockIdx.x * kInputs + i] = to_bf16(from_bf16(row[i]) * scale);
}

#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); _exit(2); } } while (0)

// Setting a queue's CU mask makes KFD unmap it, saving its waves, and map it again.
int remap_queues() {
  const std::string root = "/sys/class/kfd/kfd/proc/" + std::to_string(getpid()) + "/queues";
  const int kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  DIR* dir = opendir(root.c_str());
  int remapped = 0;
  while (dirent* entry = dir ? readdir(dir) : nullptr) {
    int type = -1;
    if (entry->d_name[0] == '.' || !(std::ifstream(root + "/" + entry->d_name + "/type") >> type) || type != 0) continue;  // 0 = compute
    uint32_t mask[2] = {~0u, ~0u};
    kfd_ioctl_set_cu_mask_args args{};
    args.queue_id = atoi(entry->d_name);
    args.num_cu_mask = 64;
    args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask);
    remapped += ioctl(kfd, AMDKFD_IOC_SET_CU_MASK, &args) == 0;
  }
  if (dir) closedir(dir);
  close(kfd);
  return remapped;
}

int main(int argc, char** argv) {
  using clock = std::chrono::steady_clock;
  auto option = [&](int i, double fallback) { return argc > i ? atof(argv[i]) : fallback; };
  const double seconds = option(1, 30);
  const int rescue = option(2, 1), gap = option(3, 100000), layers = option(4, 4);
  std::mt19937_64 rng(option(5, 1));
  constexpr size_t kWeights = 64u << 20, kBuffer = 16u << 20;
  std::vector<uint32_t> noise(kWeights / 4);
  for (auto& v : noise) v = uint32_t(rng()) & 0x3fff3fff;  // keeps every fp16 scale finite
  uint8_t* weights;
  char* buffers;
  CHECK(hipMalloc(&weights, kWeights));
  CHECK(hipMalloc(&buffers, 4 * kBuffer));
  CHECK(hipMemcpy(weights, noise.data(), kWeights, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(buffers, noise.data(), 4 * kBuffer, hipMemcpyHostToDevice));
  hipStream_t stream;
  CHECK(hipStreamCreate(&stream));
  auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
  auto multiply = [&](char* from, char* to, size_t offset, int outputs) {
    matmul<<<dim3(outputs / 16, kRows / (16 * kRowTiles)), 32, 0, stream>>>(
        reinterpret_cast<half*>(from), weights + offset, reinterpret_cast<uint16_t*>(to), kRows, kInputs, outputs);
  };
  const auto start = clock::now();
  unsigned long bursts = 0, stalls = 0;
  while (since(start) < seconds) {
    for (int layer = 0; layer < layers; ++layer) {
      auto buffer = [&](int i) { return buffers + (layer + i) % 4 * kBuffer; };
      multiply(buffer(0), buffer(1), 0, 10240);
      norm<<<kNorms, 256, 0, stream>>>(reinterpret_cast<uint16_t*>(buffer(1)), reinterpret_cast<uint16_t*>(buffer(2)));
      multiply(buffer(2), buffer(3), kWeights / 2, 6144);
    }
    auto waiting = clock::now();
    int remaps = 0;
    hipError_t state;
    while ((state = hipStreamQuery(stream)) == hipErrorNotReady) {
      if (since(waiting) > 1) {
        if (!remaps) {
          ++stalls;
          printf("STALL pid %d at %.1f s, after %lu bursts\n", getpid(), since(start) - 1, bursts);
          fflush(stdout);
        }
        while (!rescue) pause();
        ++remaps;
        remap_queues();
        waiting = clock::now();
      }
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    CHECK(state);
    if (remaps) printf("  freed %.1f ms after queue remap %d\n", since(waiting) * 1e3, remaps);
    ++bursts;
    if (gap) std::this_thread::sleep_for(std::chrono::microseconds(rng() % gap));
  }
  printf("%lu stalls in %lu bursts, %lu launches, %.0f s\n", stalls, bursts, bursts * 3 * layers, since(start));
  return stalls != 0;
}
