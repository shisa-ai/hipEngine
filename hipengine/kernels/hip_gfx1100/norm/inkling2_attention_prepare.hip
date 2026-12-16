#include <hip/hip_runtime.h>
#include <stdint.h>

// One wave per (row, head). The 128-way tree matches the tiled attention kernel:
// combine +64, then +32, then the wave.
__device__ __forceinline__ float wave_square_sum(const float* x, const float* scale, int lane, int dim, float* v) {
    float part[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = lane + 32 * g;
        v[g] = col < dim ? (scale ? __fmul_rn(x[col], scale[col]) : x[col]) : 0.0f;
        part[g] = __fmul_rn(v[g], v[g]);
    }
    float sum = (part[0] + part[2]) + (part[1] + part[3]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down(sum, offset, 32);
    // Every lane scales its own elements, so all of them need the total.
    return __shfl(sum, 0);
}

__device__ __forceinline__ void wave_store(float* out, const float* v, int lane, int dim) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = lane + 32 * g;
        if (col < dim) out[col] = v[g];
    }
}

// out = clip(x * scale, threshold), times the log position scale when requested.
__global__ void inkling2_prepare_clip(const float* x, float* out, const float* scale, int dim, int heads,
                                      float threshold, float alpha, double floor, int first, int logscale) {
    const int lane = threadIdx.x % 32;
    const int waves = blockDim.x / 32;
    const int row = blockIdx.x;
    float factor_s = 1.0f;
    if (logscale) {
        const double position = first + row;
        factor_s = (float)(1.0 + (double)alpha * log(fmax(1.0, position / floor)));
    }
    for (int head = threadIdx.x / 32; head < heads; head += waves) {
        const size_t base = (size_t(row) * heads + head) * dim;
        float v[4];
        const float norm = sqrtf(wave_square_sum(x + base, scale ? scale + head * dim : nullptr, lane, dim, v));
        const float factor = __fmul_rn(fminf(1.0f, threshold / (norm + 1e-6f)), factor_s);
        #pragma unroll
        for (int g = 0; g < 4; ++g) v[g] = __fmul_rn(v[g], factor);
        wave_store(out + base, v, lane, dim);
    }
}

// out = x / sqrt(mean(x * x) + eps), per head.
__global__ void inkling2_prepare_rms(const float* x, float* out, int dim, int heads, float eps) {
    const int lane = threadIdx.x % 32;
    const int waves = blockDim.x / 32;
    const int row = blockIdx.x;
    for (int head = threadIdx.x / 32; head < heads; head += waves) {
        const size_t base = (size_t(row) * heads + head) * dim;
        float v[4];
        const float sum = wave_square_sum(x + base, nullptr, lane, dim, v);
        const float divisor = sqrtf(sum / float(dim) + eps);
        #pragma unroll
        for (int g = 0; g < 4; ++g) v[g] = __fdiv_rn(v[g], divisor);
        wave_store(out + base, v, lane, dim);
    }
}

extern "C" int hipengine_inkling2_attention_prepare_clip(
    const float* x, float* out, const float* scale, int rows, int dim, int heads, float threshold, float alpha,
    double floor, int first, int logscale, hipStream_t stream) {
    if (!x || !out || rows <= 0 || dim <= 0 || dim > 128 || heads <= 0) return hipErrorInvalidValue;
    hipLaunchKernelGGL(inkling2_prepare_clip, dim3(rows), dim3(128), 0, stream,
                       x, out, scale, dim, heads, threshold, alpha, floor, first, logscale ? 1 : 0);
    return hipGetLastError();
}

extern "C" int hipengine_inkling2_attention_prepare_rms(const float* x, float* out, int rows, int dim, int heads,
                                                        float eps, hipStream_t stream) {
    if (!x || !out || rows <= 0 || dim <= 0 || dim > 128 || heads <= 0) return hipErrorInvalidValue;
    hipLaunchKernelGGL(inkling2_prepare_rms, dim3(rows), dim3(128), 0, stream, x, out, dim, heads, eps);
    return hipGetLastError();
}

struct DecodeKV {
    float *kh, *vh;
    const float *kt, *vt, *kd, *vd;
    int taps;
    float scale;
    const int32_t *offsets, *count;
    int32_t* positions;
    const uint8_t* evicted;
    const int32_t* position;
    int capacity;
};

// Each lane owns its channels, including the history shift. Match short_conv's newest-first sum.
__device__ __forceinline__ float convolve_head(const DecodeKV& kv, bool key, const float* x,
                                               int head, int dim, int lane, float* values) {
    float* history = key ? kv.kh : kv.vh;
    const float* fixed = key ? kv.kt : kv.vt;
    const float* delta = key ? kv.kd : kv.vd;
    float squares[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = lane + 32 * g;
        float value = 0;
        if (col < dim) {
            const int ch = head * dim + col;
            float* h = history + ch * kv.taps;
            const float input = x[ch];
            float carry = input, sum = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i >= kv.taps) break;
                const float previous = h[i];
                h[i] = carry;
                float tap = fixed[ch * kv.taps + i];
                if (delta) tap += delta[head * kv.taps + i];
                sum += carry * tap;
                carry = previous;
            }
            value = (input + sum) * kv.scale;
        }
        values[g] = value;
        squares[g] = __fmul_rn(value, value);
    }
    float total = (squares[0] + squares[2]) + (squares[1] + squares[3]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) total += __shfl_down(total, offset, 32);
    return __shfl(total, 0);
}

// The four preparation steps of an attention row as one launch, block 4 * row + part:
//   0 query clip (its scale, the log position scale), 1 key clip, 2 value RMS norm,
//   3 relative clip (its scale and width, the log position scale). Every part is the arithmetic of
// the kernel above for that tensor, with the log position scale only when `logscale` is set.
template<bool decode>
__global__ void inkling2_prepare_group(
        const float* q, float* q_out, const float* q_scale, int q_heads, float q_threshold, float alpha,
        double floor, int first, const float* k, float* k_out, int k_heads, float k_threshold,
        const float* v, float* v_out, int v_heads, float eps, const float* r, float* r_out,
        const float* r_scale, int r_heads, float r_threshold, int r_dim, int dim, int logscale, DecodeKV kv) {
    const int lane = threadIdx.x % 32;
    const int waves = blockDim.x / 32;
    const int row = decode ? 0 : blockIdx.x / 4;
    const int part = blockIdx.x % 4;
    const float* x;
    float* out;
    const float* scale = nullptr;
    int heads, width = dim;
    float threshold = 0.0f, factor_s = 1.0f;
    bool clip = true, scaled = false;
    switch (part) {
        case 0:
            x = q; out = q_out; scale = q_scale; heads = q_heads; threshold = q_threshold; scaled = logscale != 0;
            break;
        case 1:
            x = k; out = k_out; heads = k_heads; threshold = k_threshold;
            break;
        case 2:
            x = v; out = v_out; heads = v_heads; clip = false;
            break;
        default:
            x = r; out = r_out; scale = r_scale; heads = r_heads; threshold = r_threshold; width = r_dim;
            scaled = logscale != 0;
            break;
    }
    if (scaled) {
        // Graph replay advances the zero-based KV header, not the captured first row.
        const double position = decode ? double(*kv.position) + 1.0 : double(first + row);
        factor_s = (float)(1.0 + (double)alpha * log(fmax(1.0, position / floor)));
    }
    const int start = (decode ? blockIdx.x / 4 * waves : 0) + threadIdx.x / 32;
    for (int head = start; head < heads; head += decode ? heads : waves) {
        const size_t base = (size_t(row) * heads + head) * width;
        float w[4], total;
        if (decode && (part == 1 || part == 2)) {
            total = convolve_head(kv, part == 1, x, head, dim, lane, w);
            // An evicted slot suppresses the cache write, not the convolution history update.
            const int slot = *kv.position % kv.capacity;
            if (slot >= *kv.count || kv.evicted[slot]) return;
            out += size_t(kv.offsets[slot]) * heads * dim;
            if (part == 1 && head == 0 && lane == 0) kv.positions[slot] = *kv.position;
        } else {
            total = wave_square_sum(x + base, scale ? scale + head * width : nullptr, lane, width, w);
        }
        if (clip) {
            const float factor = __fmul_rn(fminf(1.0f, threshold / (sqrtf(total) + 1e-6f)), factor_s);
            #pragma unroll
            for (int g = 0; g < 4; ++g) w[g] = __fmul_rn(w[g], factor);
        } else {
            const float divisor = sqrtf(total / float(width) + eps);
            #pragma unroll
            for (int g = 0; g < 4; ++g) w[g] = __fdiv_rn(w[g], divisor);
        }
        wave_store(out + base, w, lane, width);
    }
}

// Decode geometry specialization: dim 128, 24 query heads, 8 KV heads, relative width 16, 4 taps.
// Same arithmetic and ordering as inkling2_prepare_group<true> with the geometry bounds known.
__device__ __forceinline__ float wave_square_sum_128(const float* x, const float* scale, int lane, float* v) {
    float part[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = lane + 32 * g;
        v[g] = scale ? __fmul_rn(x[col], scale[col]) : x[col];
        part[g] = __fmul_rn(v[g], v[g]);
    }
    float sum = (part[0] + part[2]) + (part[1] + part[3]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down(sum, offset, 32);
    return __shfl(sum, 0);
}

__device__ __forceinline__ float convolve_head_4(const DecodeKV& kv, bool key, const float* x,
                                                 int head, int lane, float* values) {
    float* history = key ? kv.kh : kv.vh;
    const float* fixed = key ? kv.kt : kv.vt;
    const float* delta = key ? kv.kd : kv.vd;
    float squares[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = lane + 32 * g;
        const int ch = head * 128 + col;
        float* h = history + ch * 4;
        const float input = x[ch];
        float carry = input, sum = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float previous = h[i];
            h[i] = carry;
            float tap = fixed[ch * 4 + i];
            if (delta) tap += delta[head * 4 + i];
            sum += carry * tap;
            carry = previous;
        }
        const float value = (input + sum) * kv.scale;
        values[g] = value;
        squares[g] = __fmul_rn(value, value);
    }
    float total = (squares[0] + squares[2]) + (squares[1] + squares[3]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) total += __shfl_down(total, offset, 32);
    return __shfl(total, 0);
}

__global__ void inkling2_prepare_decode_kv_128(
        const float* q, float* q_out, const float* q_scale, float q_threshold, float alpha,
        double floor, int first, const float* k, float* k_out, float k_threshold,
        const float* v, float* v_out, float eps, const float* r, float* r_out,
        const float* r_scale, float r_threshold, int logscale, DecodeKV kv) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = 0;
    const int part = blockIdx.x % 4;
    const int group = blockIdx.x / 4;
    const int head = group * 4 + warp;
    const float* x;
    float* out;
    const float* scale = nullptr;
    int width = 128;
    float threshold = 0.0f, factor_s = 1.0f;
    bool clip = true, scaled = false;
    switch (part) {
        case 0:
            x = q; out = q_out; scale = q_scale; threshold = q_threshold; scaled = logscale != 0;
            break;
        case 1:
            x = k; out = k_out; threshold = k_threshold;
            break;
        case 2:
            x = v; out = v_out; clip = false;
            break;
        default:
            x = r; out = r_out; scale = r_scale; threshold = r_threshold; width = 16;
            scaled = logscale != 0;
            break;
    }
    if ((part == 1 || part == 2) && head >= 8) return;
    if (scaled) {
        float f = 0.0f;
        if (lane == 0) {
            const double position = double(*kv.position) + 1.0;
            f = (float)(1.0 + (double)alpha * log(fmax(1.0, position / floor)));
        }
        factor_s = __shfl(f, 0);
    }
    const size_t base = (size_t(row) * (part == 3 ? 24 : (part == 0 ? 24 : 8)) + head) * width;
    float w[4], total;
    if (part == 1 || part == 2) {
        total = convolve_head_4(kv, part == 1, x, head, lane, w);
        const int slot = *kv.position % kv.capacity;
        if (slot >= *kv.count || kv.evicted[slot]) return;
        out += size_t(kv.offsets[slot]) * 8 * 128;
        if (part == 1 && head == 0 && lane == 0) kv.positions[slot] = *kv.position;
    } else if (part == 3) {
        // Relative width 16: only g = 0 has a live element; the generic tree adds zeros elsewhere.
        if (lane < 16) {
            w[0] = scale ? __fmul_rn(x[base + lane], scale[base + lane]) : x[base + lane];
        } else {
            w[0] = 0.0f;
        }
        const float p0 = __fmul_rn(w[0], w[0]);
        const float zero = 0.0f;
        total = (p0 + zero) + (zero + zero);
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) total += __shfl_down(total, offset, 32);
        total = __shfl(total, 0);
        w[1] = w[2] = w[3] = 0.0f;
    } else {
        total = wave_square_sum_128(x + base, scale ? scale + head * 128 : nullptr, lane, w);
    }
    if (clip) {
        const float factor = __fmul_rn(fminf(1.0f, threshold / (sqrtf(total) + 1e-6f)), factor_s);
        #pragma unroll
        for (int g = 0; g < 4; ++g) w[g] = __fmul_rn(w[g], factor);
    } else {
        const float divisor = sqrtf(total / float(width) + eps);
        #pragma unroll
        for (int g = 0; g < 4; ++g) w[g] = __fdiv_rn(w[g], divisor);
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = lane + 32 * g;
        if (col < width) out[base + col] = w[g];
    }
}

extern "C" int hipengine_inkling2_attention_prepare_group(
        const float* q, float* q_out, const float* q_scale, int q_heads, float q_threshold, float alpha,
        double floor, int first, const float* k, float* k_out, int k_heads, float k_threshold,
        const float* v, float* v_out, int v_heads, float eps, const float* r, float* r_out,
        const float* r_scale, int r_heads, float r_threshold, int r_dim, int dim, int rows, int logscale,
        hipStream_t stream) {
    if (!q || !q_out || !k || !k_out || !v || !v_out || !r || !r_out || rows <= 0 || dim <= 0 || dim > 128
            || r_dim <= 0 || r_dim > 128 || q_heads <= 0 || k_heads <= 0 || v_heads <= 0 || r_heads <= 0)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL((inkling2_prepare_group<false>), dim3(4 * rows), dim3(128), 0, stream, q, q_out, q_scale, q_heads,
                       q_threshold, alpha, floor, first, k, k_out, k_heads, k_threshold, v, v_out, v_heads, eps,
                       r, r_out, r_scale, r_heads, r_threshold, r_dim, dim, logscale, DecodeKV{});
    return hipGetLastError();
}

extern "C" int hipengine_inkling2_attention_prepare_decode_kv(
        const float* q, float* q_out, const float* q_scale, int nq, float threshold, float alpha,
        double floor, int first, const float* k, float* keys, const float* v, float* values, int nk, float eps,
        const float* r, float* r_out, const float* r_scale, float r_threshold, int r_dim, int dim, int logscale,
        float* kh, float* vh, const float* kt, const float* vt, const float* kd, const float* vd, int taps,
        float scale, const int32_t* offsets, const int32_t* count, int32_t* positions, const uint8_t* evicted,
        const int32_t* position, int capacity, hipStream_t stream) {
    if (!q || !q_out || !k || !keys || !v || !values || !r || !r_out || dim <= 0 || dim > 128 ||
        r_dim <= 0 || r_dim > 128 || nk <= 0 || nq < nk || nq % nk || !kh || !vh || !kt || !vt ||
        bool(kd) != bool(vd) || taps <= 0 || taps > 16 || capacity <= 0 || !offsets || !count ||
        !positions || !evicted || !position) return hipErrorInvalidValue;
    DecodeKV kv{kh, vh, kt, vt, kd, vd, taps, scale, offsets, count, positions, evicted, position, capacity};
    if (nq == 24 && nk == 8 && dim == 128 && r_dim == 16 && taps == 4) {
        hipLaunchKernelGGL(inkling2_prepare_decode_kv_128, dim3(4 * ((nq + 3) / 4)), dim3(128), 0, stream,
                           q, q_out, q_scale, threshold, alpha, floor, first, k, keys, threshold, v, values,
                           eps, r, r_out, r_scale, r_threshold, logscale, kv);
    } else {
        hipLaunchKernelGGL((inkling2_prepare_group<true>), dim3(4 * ((nq + 3) / 4)), dim3(128), 0, stream,
                           q, q_out, q_scale, nq, threshold, alpha, floor, first, k, keys, nk, threshold, v, values,
                           nk, eps, r, r_out, r_scale, nq, r_threshold, r_dim, dim, logscale, kv);
    }
    return hipGetLastError();
}
