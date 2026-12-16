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
    if (base >= live_count) return;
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
    for (int j = 0; j < TILE; j += blockDim.x / 16) {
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
        // Each wave owns TILE/waves keys and four channels per lane.
        __shared__ float parts[HEADS][8][128];
        const int wave = t / 32, column = (t % 32) * 4;
        const int waves = blockDim.x / 32;
        Pack acc[HEADS] = {};
#pragma unroll
        for (int i = wave; i < TILE; i += waves) {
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
        if (t < 128) {
            for (int a = 0; a < HEADS; ++a) {
                float* dst = tmp + ((h + a) * splits + split) * 130;
                float total = 0.0f;
                for (int w = 0; w < waves; ++w) total += parts[a][w][t];
                dst[t] = total;
                if (t < 2) dst[128 + t] = reduce[a][t];
            }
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

// Two KV heads per block: each warp reads the adjacent 512-byte head rows of one slot together,
// so the pair covers one contiguous 1 KiB span per slot. Each head keeps the grouped kernel's
// three query heads, eight value waves, and reduction order.
template<typename KV>
__global__ __launch_bounds__(512) void lag_partial_pair(
        const float* q, const KV* k, const KV* v, const float* rel, const float* table,
        const int* slots, const int* live, const int* pos, const unsigned char* mask,
        const int* row, float* tmp, int nk, int extent, int splits, int cap, int first = 0) {
    const int split = first + blockIdx.y;
    const int pair_base = blockIdx.x * 2;
    int t = threadIdx.x, lane = t % 16, base = split * 64;
    const int kh_local = (t >> 4) & 1;
    const int kh = pair_base + kh_local;
    const int live_count = *live;
    if (base >= live_count) return;
    const int row_position = *row;
    __shared__ float score[6][64], weight[6][64], reduce[6][2];
    __shared__ int offset[2][64];
    float4 qa[3], qb[3];
    float r[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        const int h = kh * 3 + a;
        const float4* query = (const float4*)(q + h * 128);
        qa[a] = query[lane];
        qb[a] = query[16 + lane];
        r[a] = rel[h * 16 + lane];
    }
#pragma unroll
    for (int j = 0; j < 64; j += 16) {
        int i = j + (t >> 5), slot = base + i;
        float s[3];
#pragma unroll
        for (int a = 0; a < 3; ++a) s[a] = -INFINITY;
        int off = -1;
        if (slot < live_count && !mask[slot] && pos[slot] <= row_position && pos[slot] > row_position - cap) {
            int lag = row_position - pos[slot];
            off = (slots[slot] * nk + kh) * 128;
            const KV* key = k + off + 4 * lane;
            const float4 ka = load_key(key), kb = load_key(key + 64);
            const float coeff = lag < extent ? table[lag * 16 + lane] : 0.f;
#pragma unroll
            for (int a = 0; a < 3; ++a) {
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
            for (int a = 0; a < 3; ++a) score[kh_local * 3 + a][i] = s[a];
            offset[kh_local][i] = off;
        }
    }
    __syncthreads();
    if (t < 6 * 32) {
        const int head = t / 32, l = t % 32;
        float high = fmaxf(score[head][l], score[head][l + 32]);
#pragma unroll
        for (int d = 16; d; d /= 2)
            high = fmaxf(high, __shfl_xor(high, d, 32));
        float a = offset[0][l] < 0 ? 0 : expf(score[head][l] - high),
              b = offset[0][l + 32] < 0 ? 0 : expf(score[head][l + 32] - high);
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
    __shared__ float parts[6][8][128];
    const int wave = t / 32, column = (t % 32) * 4;
    const int value_head = wave >> 3, wave_in = wave & 7;
    Pack acc[3] = {};
#pragma unroll
    for (int i = wave_in; i < 64; i += 8) {
        const int off = offset[value_head][i];
        if (off < 0) continue;
        const Pack values = load_value(v + off + column);
#pragma unroll
        for (int a = 0; a < 3; ++a) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[a][c] = fmaf(weight[value_head * 3 + a][i], values[c], acc[a][c]);
        }
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int c = 0; c < 4; ++c) parts[value_head * 3 + a][wave_in][column + c] = acc[a][c];
    }
    __syncthreads();
    if (t < 128) {
        const int h_base = pair_base * 3;
        for (int head = 0; head < 6; ++head) {
            float* dst = tmp + ((h_base + head) * splits + split) * 130;
            float total = 0.0f;
            for (int w = 0; w < 8; ++w) total += parts[head][w][t];
            dst[t] = total;
            if (t < 2) dst[128 + t] = reduce[head][t];
        }
    }
}

// Count the zero-valued sink once, including when every key is masked.
__global__ void lag_merge(const float* tmp, const float* sink, const float* gate, float* out, int splits,
                          const int* live) {
    int h = blockIdx.x, t = threadIdx.x;
    tmp += h * splits * 130;
    const int live_count = *live;
    const int active = live_count <= 0 ? 0 : min(splits, (live_count + 63) / 64);
    float hi = sink[h];
    __shared__ float maxs[4], scales[128];
    for (int i = t; i < active; i += 128)
        hi = fmaxf(hi, tmp[i * 130 + 128]);
    for (int d = 16; d; d /= 2)
        hi = fmaxf(hi, __shfl_xor(hi, d, 32));
    if (!(t % 32))
        maxs[t / 32] = hi;
    __syncthreads();
    hi = fmaxf(fmaxf(maxs[0], maxs[1]), fmaxf(maxs[2], maxs[3]));
    float val = 0, sum = expf(sink[h] - hi);
    __shared__ float denom;
    for (int b = 0; b < active; b += 128) {
        int n = min(128, active - b);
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
    const int splits = 1 + (cap - 1) / 64;
    const bool grouped = splits <= 65535 && h / nk == 3 && uintptr_t(v) % 16 == 0;
    if (packed_rows && (!grouped || packed_rows < 0 || packed_rows >= cap || packed_rows % 64))
        return hipErrorInvalidValue;
    if (grouped) {
        const int prefix = packed_rows / 64;
        if (!(nk % 2)) {
            if (prefix) {
                lag_partial_pair<_Float16><<<dim3(nk / 2, prefix), 512, 0, stream>>>(
                    q, reinterpret_cast<const _Float16*>(k), reinterpret_cast<const _Float16*>(v),
                    r, table, slots, live, pos, mask, row, tmp, nk, extent, splits, cap);
                if (auto err = hipGetLastError()) return err;
            }
            lag_partial_pair<float><<<dim3(nk / 2, splits - prefix), 512, 0, stream>>>(
                q, k, v, r, table, slots, live, pos, mask, row, tmp, nk, extent, splits, cap, prefix);
        } else {
            if (prefix) {
                lag_partial<true, 3, _Float16, 64><<<dim3(nk, prefix), 256, 0, stream>>>(
                    q, reinterpret_cast<const _Float16*>(k), reinterpret_cast<const _Float16*>(v),
                    r, table, slots, live, pos, mask, row, tmp, 3, nk, extent, splits, cap);
                if (auto err = hipGetLastError()) return err;
            }
            lag_partial<true, 3, float, 64><<<dim3(nk, splits - prefix), 256, 0, stream>>>(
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
    lag_merge<<<h, 128, 0, stream>>>(tmp, s, g, out, splits, live);
    return hipGetLastError();
}
