#pragma once

// Matrix-ready Q4_K strip: 16 factor words and 512 code words per group,
// then four words per group of high nibbles, padded to a cache line.
constexpr int uniform_group_words = 528;

__device__ __forceinline__ int uniform_strip_words(int groups) {
    return uniform_group_words * groups + ((groups * 4 + 15) & ~15);
}

__device__ __forceinline__ void uniform_products(
    const unsigned* strip, const unsigned* group, int groups, int g, int col,
    float& scale, float& minimum) {
    const unsigned low = group[col];
    const auto high = reinterpret_cast<const unsigned char*>(strip + groups * uniform_group_words);
    const unsigned e = high[16 * g + col];
    const unsigned a = (low & 65535) | ((e & 15) << 16);
    const unsigned b = (low >> 16) | ((e >> 4) << 16);
    // Restore the exact FP32 products certified by _pack_products, not
    // rounded FP16 factors. The all-ones code represents positive zero.
    scale = __uint_as_float(a == 0xfffff ? 0 : 0x38000000u + (a << 7));
    minimum = __uint_as_float(b == 0xfffff ? 0 : 0x38800000u + (b << 7));
}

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
