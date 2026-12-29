#pragma once

// One wave owns a 256-element group. Producers supply the same BF16-rounded
// values as the unfused path, striped in consecutive 32-element chunks.
__device__ __forceinline__ void uniform_write_group(
    const float (&values)[8], signed char* a, int group, int groups) {
    const int lane = threadIdx.x % 32;
    float peak = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(values[j]));
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    const float scale = fmaxf(peak / 127.f, 0x1p-24f);
    int sum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q = max(-127, min(127, __float2int_rn(values[j] / scale)));
        a[group * 256 + j * 32 + lane] = q;
        sum += q;
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
    if (!lane) {
        auto sums = reinterpret_cast<int*>(a + groups * 256);
        sums[group] = sum;
        reinterpret_cast<float*>(sums + groups)[group] = scale;
    }
}
