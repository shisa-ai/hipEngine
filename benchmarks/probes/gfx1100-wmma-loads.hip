// Standalone gfx1100 reproducer. Compile the device part with each compiler,
// then load all code objects into ONE driver process (no model or framework).
//   src=gfx1100-wmma-loads.hip
//   hipcc -O3 --offload-arch=gfx1100 --genco "$src" -o original.co
//   hipcc -O3 --offload-arch=gfx1100 --genco -DSTAGE=2 "$src" -o staged.co
//   hipcc -O3 --offload-arch=gfx1100 -DDRIVER "$src" -o bench
//   ./bench original.co staged.co
// For assembly replace --genco with --offload-device-only -S. STAGE=1
// separates the loops without inserting a scheduling barrier.
#ifndef DRIVER
#include <hip/hip_runtime.h>
#ifndef STAGE
#define STAGE 0
#endif
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));

// Reduced from hipEngine's fractional Q4 project<8>. Keep M dynamic even
// for decode: masking unused rows is part of the generated load pattern.
extern "C" __global__ void project(const signed char* a, const int* sums, const float* scales,
                                   const unsigned* weights, float* y, int m, int k, int n) {
    int lane = threadIdx.x % 32, col = lane % 16, wave = threadIdx.x / 32;
    int tile = blockIdx.x, first = blockIdx.y * 16, row = first + col, groups = k / 256;
    float result[8] = {};
    for (int g = wave; g < groups; g += 8) {
        auto w = weights + (tile * groups + g) * 528 + col;
        unsigned header = w[0];
        float scale = __builtin_bit_cast(_Float16, static_cast<unsigned short>(header));
        float offset = __builtin_bit_cast(_Float16, static_cast<unsigned short>(header >> 16));
#if STAGE
        I4 inputs[16] = {};
        unsigned packed[32];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (row < m) inputs[j] = reinterpret_cast<const I4*>(a + row * k + g * 256)[j];
            packed[2*j] = w[16 * (1 + j * 2)];
            packed[2*j+1] = w[16 * (2 + j * 2)];
        }
#if STAGE == 2
        __builtin_amdgcn_sched_barrier(0);
#endif
#endif
        I8 dot = {};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
#if STAGE
            I4 x = inputs[j];
            unsigned u = packed[2*j], v = packed[2*j+1];
#else
            I4 x = {};
            if (row < m) x = reinterpret_cast<const I4*>(a + row * k + g * 256)[j];
            unsigned u = w[16 * (1 + j * 2)], v = w[16 * (2 + j * 2)];
#endif
            constexpr unsigned mask = 0x0f0f0f0f;
            I4 b = {int(u & mask), int((u >> 4) & mask), int(v & mask), int((v >> 4) & mask)};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, b, dot, false);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = first + 2*j + lane / 16;
            if (r < m) result[j] += scale * (float(dot[j]) + offset * sums[r * groups + g]);
        }
    }
    __shared__ float partial[8][8][32];
    #pragma unroll
    for (int j = 0; j < 8; ++j) partial[wave][j][lane] = result[j];
    __syncthreads();
    int r = first + 2*wave + lane / 16;
    if (r < m) {
        float total = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += partial[i][wave][lane];
        y[r * n + tile * 16 + col] = total * scales[r];
    }
}
#else
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(hipError_t e, int line) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "line %d: %s\n", line, hipGetErrorString(e));
        std::exit(1);
    }
}
#define HIP(call) check((call), __LINE__)

template<class T> T* upload(const std::vector<T>& host) {
    T* ptr;
    size_t bytes = host.size() * sizeof(T);
    HIP(hipMalloc(&ptr, bytes));
    HIP(hipMemcpy(ptr, host.data(), bytes, hipMemcpyHostToDevice));
    return ptr;
}

struct Kernel {
    const char* path;
    hipModule_t module;
    hipFunction_t fn;
    std::vector<float> us;
};

static void run(std::vector<Kernel>& kernels, int k, int n) {
    int m = 1, groups = k / 256;
    std::vector<signed char> a(k);
    std::vector<int> sums(groups);
    std::vector<unsigned> weights(n/16 * groups * 528);
    std::vector<float> scales{0.5f}, out(n);
    std::vector<double> reference(n);
    std::mt19937 gen(1234);
    for (int i = 0; i < k; ++i) {
        a[i] = int(gen() % 31) - 15;
        sums[i/256] += a[i];
    }
    // All sums are exactly representable. Pack synthetic nibbles while
    // independently computing the scalar result from the unpacked values.
    for (int c = 0; c < n; ++c) {
        for (int g = 0; g < groups; ++g) {
            auto w = weights.data() + (c/16 * groups + g) * 528 + c%16;
            bool half = gen() & 1;
            w[0] = 0xc8000000u | (half ? 0x3800u : 0x3c00u); // offset -8, scale 0.5 or 1
            int dot = 0;
            for (int j = 0; j < 256; ++j) {
                int q = gen() & 15;
                w[16 * (1 + j/8)] |= unsigned(q) << (8*(j%4) + 4*((j/4)%2));
                dot += a[g*256 + j] * (q - 8);
            }
            reference[c] += dot * (half ? 0.5 : 1.0) * scales[0];
        }
    }
    float *y = upload(out), *s = upload(scales);
    auto x = upload(a);
    auto sum = upload(sums);
    auto w = upload(weights);
    void* args[] = {&x, &sum, &s, &w, &y, &m, &k, &n};
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    constexpr int rounds = 10, batch = 20;
    for (auto& kernel : kernels) kernel.us.clear();
    for (int round = -1; round < rounds; ++round) {
        for (size_t i = 0; i < kernels.size(); ++i) {
            auto& kernel = kernels[round % 2 ? kernels.size()-1-i : i];
            HIP(hipMemset(y, 0xff, n*sizeof(float)));
            HIP(hipEventRecord(start));
            for (int j = 0; j < (round < 0 ? 50 : batch); ++j)
                HIP(hipModuleLaunchKernel(kernel.fn, n/16, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            HIP(hipEventRecord(stop));
            HIP(hipEventSynchronize(stop));
            float ms;
            HIP(hipEventElapsedTime(&ms, start, stop));
            if (round >= 0) kernel.us.push_back(ms * 1000 / batch);
            HIP(hipMemcpy(out.data(), y, n*sizeof(float), hipMemcpyDeviceToHost));
            for (int c = 0; c < n; ++c) {
                if (out[c] != reference[c]) {
                    std::fprintf(stderr, "%s col %d: %g expected %g\n", kernel.path, c, out[c], reference[c]);
                    std::exit(1);
                }
            }
        }
    }
    for (auto& kernel : kernels) {
        auto& t = kernel.us;
        std::sort(t.begin(), t.end());
        std::printf("%d %d %d %s %.3f %.3f %.3f PASS\n", m, k, n, kernel.path,
                    t.front(), (t[rounds/2-1]+t[rounds/2])/2, t.back());
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    HIP(hipFree(x)); HIP(hipFree(sum)); HIP(hipFree(s)); HIP(hipFree(w)); HIP(hipFree(y));
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: bench file.co ...\n"); return 2; }
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, 0));
    int version;
    HIP(hipRuntimeGetVersion(&version));
    std::printf("%s %s HIP %d\n", prop.name, prop.gcnArchName, version);
    if (std::strncmp(prop.gcnArchName, "gfx1100", 7) || prop.warpSize != 32) return 2;
    std::vector<Kernel> kernels;
    for (int i = 1; i < argc; ++i) {
        Kernel kernel{argv[i], nullptr, nullptr, {}};
        HIP(hipModuleLoad(&kernel.module, kernel.path));
        HIP(hipModuleGetFunction(&kernel.fn, kernel.module, "project"));
        kernels.push_back(kernel);
    }
    std::puts("M K N file min_us median_us max_us check");
    run(kernels, 6656, 19968);
    run(kernels, 19968, 6656);
    run(kernels, 6656, 6656);
    for (auto& kernel : kernels) HIP(hipModuleUnload(kernel.module));
}
#endif
