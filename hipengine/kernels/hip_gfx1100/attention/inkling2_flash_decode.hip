#include <hip/hip_runtime.h>

namespace {
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Pack = float __attribute__((ext_vector_type(4)));

__global__ void pack_prefix(const Pack* src, Half4* dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __builtin_convertvector(src[i], Half4);
}

__device__ float4 load_key(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ float4 load_key(const _Float16* p) {
    Half4 x = *reinterpret_cast<const Half4*>(p);
    return make_float4(x[0], x[1], x[2], x[3]);
}
__device__ Pack load_value(const float* p) { return *reinterpret_cast<const Pack*>(p); }
__device__ Pack load_value(const _Float16* p) {
    return __builtin_convertvector(*reinterpret_cast<const Half4*>(p), Pack);
}

__device__ float dot4(float4 a, float4 b) { return (a.x * b.x + a.z * b.z) + (a.y * b.y + a.w * b.w); }

// Each block reads a 64-slot tile once for HEADS adjacent queries of one KV head.
// The grouped path divides the value reduction among four waves.
template<bool HeadsFirst, int HEADS = 1, typename KV = float, int TILE = 64>
__global__ void lag_partial(const float* q, const KV* k, const KV* v, const float* rel, const float* table,
                            const int* slots, const int* live, const int* pos, const unsigned char* mask,
                            const int* row, float* tmp, int group, int nk, int extent, int splits, int cap,
                            int first = 0) {
    const int h = (HeadsFirst ? blockIdx.x : blockIdx.y) * HEADS;
    const int split = first + (HeadsFirst ? blockIdx.y : blockIdx.x);
    int t = threadIdx.x, lane = t % 16, kh = h / group, base = split * TILE;
    const int live_count = *live;
    const int row_position = *row;
    __shared__ float score[HEADS][TILE], weight[HEADS][TILE], reduce[HEADS][2];
    __shared__ int offset[TILE];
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
    for (int j = 0; j < TILE; j += 8) {
        int i = j + t / 16, slot = base + i;
        float s[HEADS];
#pragma unroll
        for (int a = 0; a < HEADS; ++a) s[a] = -INFINITY;
        int off = -1;
        // Reopening a slot after an evicted write can expose a stale ring generation.
        if (slot < live_count && !mask[slot] && pos[slot] <= row_position && pos[slot] > row_position - cap) {
            int lag = row_position - pos[slot];
            off = (slots[slot] * nk + kh) * 128;
            const KV* key = k + off + 4 * lane;
            const float4 ka = load_key(key), kb = load_key(key + 64);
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
        float high = score[head][l];
        float sum;
        if constexpr (TILE == 64) {
            high = fmaxf(high, score[head][l + 32]);
#pragma unroll
            for (int d = 16; d; d /= 2)
                high = fmaxf(high, __shfl_xor(high, d, 32));
            float a = offset[l] < 0 ? 0 : expf(score[head][l] - high),
                  b = offset[l + 32] < 0 ? 0 : expf(score[head][l + 32] - high);
            weight[head][l] = a;
            weight[head][l + 32] = b;
            sum = a + b;
        } else {
#pragma unroll
            for (int d = 16; d; d /= 2)
                high = fmaxf(high, __shfl_xor(high, d, 32));
            sum = offset[l] < 0 ? 0 : expf(score[head][l] - high);
            weight[head][l] = sum;
        }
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
        __shared__ float parts[HEADS][4][128];
        const int wave = t / 32, column = (t % 32) * 4;
        Pack acc[HEADS] = {};
#pragma unroll
        for (int i = wave; i < TILE; i += 4) {
            const int off = offset[i];
            if (off < 0) continue;
            const Pack values = load_value(v + off + column);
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
    for (int i = 0; i < TILE; ++i) {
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

// Use a disjoint temporary: parallel in-place conversion races unread source rows.
extern "C" int hipengine_inkling2_pack_prefix(float* k, float* v, Half4* scratch, int count, hipStream_t stream) {
    if (!k || !v || !scratch || count <= 0) return hipErrorInvalidValue;
    for (auto ptr : {k, v}) {
        pack_prefix<<<1 + (count - 1) / 256, 256, 0, stream>>>(reinterpret_cast<Pack*>(ptr), scratch, count);
        if (auto err = hipGetLastError()) return err;
        if (auto err = hipMemcpyAsync(ptr, scratch, size_t(count) * sizeof(Half4), hipMemcpyDeviceToDevice, stream))
            return err;
    }
    return hipSuccess;
}

extern "C" int hipengine_inkling2_flash_decode(const float* q, const float* k, const float* v, const float* r, const float* s,
                     const float* g, const float* table, const int* slots, const int* live, const int* pos,
                     const unsigned char* mask, const int* row, float* out, float* tmp, int h, int nk, int cap,
                     int extent, int width, int packed_rows, hipStream_t stream) {
    if (!q || !k || !v || !r || !s || !g || !table || !slots || !live || !pos || !mask || !row || !out ||
        !tmp || width != 16 || h <= 0 || nk <= 0 || h % nk || cap <= 0 || extent <= 0 ||
        (uintptr_t(q) | uintptr_t(k)) % 16 || int64_t(cap) * nk > INT32_MAX / 128)
        return hipErrorInvalidValue;
    const bool groupable = h / nk == 3 && uintptr_t(v) % 16 == 0;
    int tile = 64;
    int splits = 1 + (cap - 1) / 64;
    bool grouped = groupable && splits <= 65535;
    if (!packed_rows && groupable) {
        const int s32 = 1 + (cap - 1) / 32;
        if (s32 <= 65535) {
            tile = 32;
            splits = s32;
            grouped = true;
        }
    }
    if (packed_rows && (!grouped || packed_rows < 0 || packed_rows >= cap || packed_rows % 64))
        return hipErrorInvalidValue;
    if (grouped) {
        const int prefix = packed_rows / 64;
        if (tile == 32) {
            lag_partial<true, 3, float, 32><<<dim3(nk, splits), 128, 0, stream>>>(
                q, k, v, r, table, slots, live, pos, mask, row, tmp, 3, nk, extent, splits, cap);
        } else {
            if (prefix) {
                lag_partial<true, 3, _Float16, 64><<<dim3(nk, prefix), 128, 0, stream>>>(
                    q, reinterpret_cast<const _Float16*>(k), reinterpret_cast<const _Float16*>(v),
                    r, table, slots, live, pos, mask, row, tmp, 3, nk, extent, splits, cap);
                if (auto err = hipGetLastError()) return err;
            }
            lag_partial<true, 3, float, 64><<<dim3(nk, splits - prefix), 128, 0, stream>>>(
                q, k, v, r, table, slots, live, pos, mask, row, tmp, 3, nk, extent, splits, cap, prefix);
        }
    } else if (cap > 1024 && splits <= 65535)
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
