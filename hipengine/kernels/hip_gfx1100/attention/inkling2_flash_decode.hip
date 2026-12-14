#include <hip/hip_runtime.h>

namespace {
__device__ float dot4(float4 a, float4 b) { return (a.x * b.x + a.z * b.z) + (a.y * b.y + a.w * b.w); }

// One block per (query head, 64 logical slots). Each half-wave computes a
// 128-channel dot and its 16-channel relative bias. Only partials leave LDS.
template<bool HeadsFirst>
__global__ void lag_partial(const float* q, const float* k, const float* v, const float* rel, const float* table,
                            const int* slots, const int* live, const int* pos, const unsigned char* mask,
                            const int* row, float* tmp, int group, int nk, int extent, int splits) {
    const int h = HeadsFirst ? blockIdx.x : blockIdx.y;
    const int split = HeadsFirst ? blockIdx.y : blockIdx.x;
    int t = threadIdx.x, lane = t % 16, kh = h / group, base = split * 64;
    __shared__ float score[64], weight[64], reduce[2];
    __shared__ int offset[64];
    const float4* query = (const float4*)(q + h * 128);
    float4 qa = query[lane], qb = query[16 + lane];
    float r = rel[h * 16 + lane];
#pragma unroll
    for (int j = 0; j < 64; j += 8) {
        int i = j + t / 16, slot = base + i;
        float s = -INFINITY;
        int off = -1;
        if (slot < *live && !mask[slot] && pos[slot] <= *row) {
            int lag = *row - pos[slot];
            off = (slots[slot] * nk + kh) * 128;
            const float4* key = (const float4*)(k + off);
            float x = dot4(qa, key[lane]) + dot4(qb, key[lane + 16]);
            float bias = lag < extent ? r * table[lag * 16 + lane] : 0;
#pragma unroll
            for (int d = 8; d; d /= 2) {
                x += __shfl_down(x, d, 16);
                bias += __shfl_down(bias, d, 16);
            }
            s = x * rsqrtf(128.f) + bias;
        }
        if (!lane) {
            score[i] = s;
            offset[i] = off;
        }
    }
    __syncthreads();
    if (t < 32) {
        float high = fmaxf(score[t], score[t + 32]);
#pragma unroll
        for (int d = 16; d; d /= 2)
            high = fmaxf(high, __shfl_xor(high, d, 32));
        float a = offset[t] < 0 ? 0 : expf(score[t] - high),
              b = offset[t + 32] < 0 ? 0 : expf(score[t + 32] - high);
        weight[t] = a;
        weight[t + 32] = b;
        float sum = a + b;
#pragma unroll
        for (int d = 16; d; d /= 2)
            sum += __shfl_down(sum, d, 32);
        if (!t) {
            reduce[0] = high;
            reduce[1] = sum;
        }
    }
    __syncthreads();
    float val = 0;
#pragma unroll 8
    for (int i = 0; i < 64; ++i) {
        int off = offset[i];
        if (off >= 0)
            val = fmaf(weight[i], v[off + t], val);
    }
    float* dst = tmp + (h * splits + split) * 130;
    dst[t] = val;
    if (t < 2)
        dst[128 + t] = reduce[t];
}

// Count the zero-valued sink once, including when every key is masked.
__global__ void lag_merge(const float* tmp, const float* sink, const float* gate, float* out, int splits) {
    int h = blockIdx.x, t = threadIdx.x;
    tmp += h * splits * 130;
    float hi = sink[h];
    __shared__ float maxs[4], scales[128];
    for (int i = t; i < splits; i += 128)
        hi = fmaxf(hi, tmp[i * 130 + 128]);
    for (int d = 16; d; d /= 2)
        hi = fmaxf(hi, __shfl_xor(hi, d, 32));
    if (!(t % 32))
        maxs[t / 32] = hi;
    __syncthreads();
    hi = fmaxf(fmaxf(maxs[0], maxs[1]), fmaxf(maxs[2], maxs[3]));
    float val = 0, sum = expf(sink[h] - hi);
    __shared__ float denom;
    for (int b = 0; b < splits; b += 128) {
        int n = min(128, splits - b);
        if (t < n)
            scales[t] = expf(tmp[(b + t) * 130 + 128] - hi);
        __syncthreads();
#pragma unroll 8
        for (int i = 0; i < n; i++) {
            val = fmaf(scales[i], tmp[(b + i) * 130 + t], val);
            if (!t)
                sum = fmaf(scales[i], tmp[(b + i) * 130 + 129], sum);
        }
        __syncthreads();
    }
    if (!t)
        denom = sum;
    __syncthreads();
    int i = h * 128 + t;
    float g = gate[i], z = expf(-fabsf(g));
    out[i] = (val / denom) * ((g >= 0 ? 1.f : z) / (1.f + z));
}
} // namespace

extern "C" int hipengine_inkling2_flash_decode(const float* q, const float* k, const float* v, const float* r, const float* s,
                     const float* g, const float* table, const int* slots, const int* live, const int* pos,
                     const unsigned char* mask, const int* row, float* out, float* tmp, int h, int nk, int cap,
                     int extent, int width, hipStream_t stream) {
    if (!q || !k || !v || !r || !s || !g || !table || !slots || !live || !pos || !mask || !row || !out ||
        !tmp || width != 16 || h <= 0 || nk <= 0 || h % nk || cap <= 0 || extent <= 0 ||
        (uintptr_t(q) | uintptr_t(k)) % 16 || int64_t(cap) * nk > INT32_MAX / 128)
        return hipErrorInvalidValue;
    int splits = 1 + (cap - 1) / 64;
    // On long banks, adjacent blocks reuse the same 64 keys across grouped heads.
    // Keep the short-window schedule and respect the grid's Y dimension limit.
    if (cap > 1024 && splits <= 65535)
        lag_partial<true><<<dim3(h, splits), 128, 0, stream>>>(q, k, v, r, table, slots, live, pos, mask,
                                                               row, tmp, h / nk, nk, extent, splits);
    else
        lag_partial<false><<<dim3(splits, h), 128, 0, stream>>>(q, k, v, r, table, slots, live, pos, mask,
                                                                row, tmp, h / nk, nk, extent, splits);
    if (auto err = hipGetLastError())
        return err;
    lag_merge<<<h, 128, 0, stream>>>(tmp, s, g, out, splits);
    return hipGetLastError();
}
