#include <hip/hip_runtime.h>

namespace {
__device__ float dot4(float4 a, float4 b) { return (a.x * b.x + a.z * b.z) + (a.y * b.y + a.w * b.w); }

// Each block reads a 64-slot tile once for HEADS adjacent queries of one KV head.
// The grouped path divides the value reduction among four waves.
template<bool HeadsFirst, int HEADS = 1>
__global__ void lag_partial(const float* q, const float* k, const float* v, const float* rel, const float* table,
                            const int* slots, const int* live, const int* pos, const unsigned char* mask,
                            const int* row, float* tmp, int group, int nk, int extent, int splits, int cap) {
    const int h = (HeadsFirst ? blockIdx.x : blockIdx.y) * HEADS;
    const int split = HeadsFirst ? blockIdx.y : blockIdx.x;
    int t = threadIdx.x, lane = t % 16, kh = h / group, base = split * 64;
    __shared__ float score[HEADS][64], weight[HEADS][64], reduce[HEADS][2];
    __shared__ int offset[64];
    float4 qa[HEADS], qb[HEADS];
    float r[HEADS];
#pragma unroll
    for (int a = 0; a < HEADS; ++a) {
        const float4* query = (const float4*)(q + (h + a) * 128);
        qa[a] = query[lane];
        qb[a] = query[16 + lane];
        r[a] = rel[(h + a) * 16 + lane];
    }
#pragma unroll
    for (int j = 0; j < 64; j += 8) {
        int i = j + t / 16, slot = base + i;
        float s[HEADS];
#pragma unroll
        for (int a = 0; a < HEADS; ++a) s[a] = -INFINITY;
        int off = -1;
        // Reopening a slot after an evicted write can expose a stale ring generation.
        if (slot < *live && !mask[slot] && pos[slot] <= *row && pos[slot] > *row - cap) {
            int lag = *row - pos[slot];
            off = (slots[slot] * nk + kh) * 128;
            const float4* key = (const float4*)(k + off);
            const float4 ka = key[lane], kb = key[lane + 16];
            const float coeff = lag < extent ? table[lag * 16 + lane] : 0.f;
#pragma unroll
            for (int a = 0; a < HEADS; ++a) {
                float x = dot4(qa[a], ka) + dot4(qb[a], kb);
                float bias = lag < extent ? r[a] * coeff : 0.f;
#pragma unroll
                for (int d = 8; d; d /= 2) {
                    x += __shfl_down(x, d, 16);
                    bias += __shfl_down(bias, d, 16);
                }
                s[a] = x * rsqrtf(128.f) + bias;
            }
        }
        if (!lane) {
#pragma unroll
            for (int a = 0; a < HEADS; ++a) score[a][i] = s[a];
            offset[i] = off;
        }
    }
    __syncthreads();
    // One wave per query head normalizes its weights.
    if (t < HEADS * 32) {
        const int head = t / 32, l = t % 32;
        float high = fmaxf(score[head][l], score[head][l + 32]);
#pragma unroll
        for (int d = 16; d; d /= 2)
            high = fmaxf(high, __shfl_xor(high, d, 32));
        float a = offset[l] < 0 ? 0 : expf(score[head][l] - high),
              b = offset[l + 32] < 0 ? 0 : expf(score[head][l + 32] - high);
        weight[head][l] = a;
        weight[head][l + 32] = b;
        float sum = a + b;
#pragma unroll
        for (int d = 16; d; d /= 2)
            sum += __shfl_down(sum, d, 32);
        if (!l) {
            reduce[head][0] = high;
            reduce[head][1] = sum;
        }
    }
    __syncthreads();
    if constexpr (HEADS == 3) {
        // Each wave owns 16 keys and four channels per lane.
        using Pack = float __attribute__((ext_vector_type(4)));
        __shared__ float parts[HEADS][4][128];
        const int wave = t / 32, column = (t % 32) * 4;
        Pack acc[HEADS] = {};
#pragma unroll 4
        for (int i = wave; i < 64; i += 4) {
            const int off = offset[i];
            if (off < 0) continue;
            const Pack values = *reinterpret_cast<const Pack*>(v + off + column);
#pragma unroll
            for (int a = 0; a < HEADS; ++a) {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[a][c] = fmaf(weight[a][i], values[c], acc[a][c]);
            }
        }
#pragma unroll
        for (int a = 0; a < HEADS; ++a) {
#pragma unroll
            for (int c = 0; c < 4; ++c) parts[a][wave][column + c] = acc[a][c];
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < HEADS; ++a) {
            float* dst = tmp + ((h + a) * splits + split) * 130;
            dst[t] = (parts[a][0][t] + parts[a][1][t]) + (parts[a][2][t] + parts[a][3][t]);
            if (t < 2) dst[128 + t] = reduce[a][t];
        }
        return;
    }
    float val[HEADS] = {};
#pragma unroll 8
    for (int i = 0; i < 64; ++i) {
        int off = offset[i];
        if (off >= 0) {
            const float value = v[off + t];
#pragma unroll
            for (int a = 0; a < HEADS; ++a) val[a] = fmaf(weight[a][i], value, val[a]);
        }
    }
#pragma unroll
    for (int a = 0; a < HEADS; ++a) {
        float* dst = tmp + ((h + a) * splits + split) * 130;
        dst[t] = val[a];
        if (t < 2) dst[128 + t] = reduce[a][t];
    }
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
    // Share long-bank loads within a block for 3:1 groups, across blocks otherwise.
    // Keep the short-window schedule and respect the grid's Y dimension limit.
    if (cap > 1024 && splits <= 65535 && h / nk == 3 && uintptr_t(v) % 16 == 0)
        lag_partial<true, 3><<<dim3(nk, splits), 128, 0, stream>>>(q, k, v, r, table, slots, live, pos, mask,
                                                                  row, tmp, 3, nk, extent, splits, cap);
    else if (cap > 1024 && splits <= 65535)
        lag_partial<true><<<dim3(h, splits), 128, 0, stream>>>(q, k, v, r, table, slots, live, pos, mask,
                                                               row, tmp, h / nk, nk, extent, splits, cap);
    else
        lag_partial<false><<<dim3(splits, h), 128, 0, stream>>>(q, k, v, r, table, slots, live, pos, mask,
                                                                row, tmp, h / nk, nk, extent, splits, cap);
    if (auto err = hipGetLastError())
        return err;
    lag_merge<<<h, 128, 0, stream>>>(tmp, s, g, out, splits);
    return hipGetLastError();
}
