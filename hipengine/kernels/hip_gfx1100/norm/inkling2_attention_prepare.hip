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
            float sum = 0;
            if (kv.taps == 4) {
                const float4 previous = *reinterpret_cast<const float4*>(h);
                const float4 taps4 = *reinterpret_cast<const float4*>(fixed + ch * 4);
                float t0 = taps4.x, t1 = taps4.y, t2 = taps4.z, t3 = taps4.w;
                if (delta) {
                    const float4 d4 = *reinterpret_cast<const float4*>(delta + head * 4);
                    t0 += d4.x;
                    t1 += d4.y;
                    t2 += d4.z;
                    t3 += d4.w;
                }
                *reinterpret_cast<float4*>(h) = make_float4(input, previous.x, previous.y, previous.z);
                float carry = input;
                sum += carry * t0;
                carry = previous.x;
                sum += carry * t1;
                carry = previous.y;
                sum += carry * t2;
                carry = previous.z;
                sum += carry * t3;
            } else {
                float carry = input;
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
        const float* r_scale, int r_heads, float r_threshold, int r_dim, int dim, int logscale, DecodeKV kv,
        const float* sink_x, const float* sink_w, float* sink_out, int sink_m, int sink_k) {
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
    if constexpr (decode) {
        if (sink_w != nullptr && (part == 1 || part == 2)) {
            const int groups = (q_heads + waves - 1) / waves;
            const int k_groups = (k_heads + waves - 1) / waves;
            const int v_groups = (v_heads + waves - 1) / waves;
            const int idle_k = groups - k_groups;
            const int idle_v = groups - v_groups;
            const int idle_count = idle_k + idle_v;
            const int group = blockIdx.x / 4;
            const bool idle = part == 1 ? group * waves >= k_heads : group * waves >= v_heads;
            if (idle && idle_count > 0) {
                const int tid = threadIdx.x;
                const int idle_index = part == 1 ? group - k_groups : idle_k + group - v_groups;
                if (sink_m == 24 && idle_count == 8) {
                    const int j0 = idle_index, j1 = idle_index + 8, j2 = idle_index + 16;
                    const float* w0 = sink_w + static_cast<size_t>(j0) * sink_k;
                    const float* w1 = sink_w + static_cast<size_t>(j1) * sink_k;
                    const float* w2 = sink_w + static_cast<size_t>(j2) * sink_k;
                    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
                    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
                    #pragma unroll 4
                    for (int i = tid; i < sink_k; i += 256) {
                        const float xv = sink_x[i];
                        a00 += xv * w0[i];
                        a01 += xv * w1[i];
                        a02 += xv * w2[i];
                    }
                    #pragma unroll 4
                    for (int i = tid + 128; i < sink_k; i += 256) {
                        const float xv = sink_x[i];
                        a10 += xv * w0[i];
                        a11 += xv * w1[i];
                        a12 += xv * w2[i];
                    }
                    #pragma unroll
                    for (int d = 16; d; d >>= 1) {
                        a00 += __shfl_down(a00, d, 32);
                        a01 += __shfl_down(a01, d, 32);
                        a02 += __shfl_down(a02, d, 32);
                        a10 += __shfl_down(a10, d, 32);
                        a11 += __shfl_down(a11, d, 32);
                        a12 += __shfl_down(a12, d, 32);
                    }
                    __shared__ float sink_partial[3][8];
                    if ((tid & 31) == 0) {
                        const int warp = tid >> 5;
                        sink_partial[0][warp] = a00;
                        sink_partial[0][4 + warp] = a10;
                        sink_partial[1][warp] = a01;
                        sink_partial[1][4 + warp] = a11;
                        sink_partial[2][warp] = a02;
                        sink_partial[2][4 + warp] = a12;
                    }
                    __syncthreads();
                    if (tid < 32) {
                        float s0 = tid < 8 ? sink_partial[0][tid] : 0.0f;
                        float s1 = tid < 8 ? sink_partial[1][tid] : 0.0f;
                        float s2 = tid < 8 ? sink_partial[2][tid] : 0.0f;
                        #pragma unroll
                        for (int d = 4; d; d >>= 1) {
                            s0 += __shfl_down(s0, d, 32);
                            s1 += __shfl_down(s1, d, 32);
                            s2 += __shfl_down(s2, d, 32);
                        }
                        if (tid == 0) {
                            sink_out[j0] = s0;
                            sink_out[j1] = s1;
                            sink_out[j2] = s2;
                        }
                    }
                } else {
                    __shared__ float sink_partial[8];
                    for (int j = idle_index; j < sink_m; j += idle_count) {
                        float a0 = 0.0f, a1 = 0.0f;
                        const float* wrow = sink_w + static_cast<size_t>(j) * sink_k;
                        #pragma unroll 4
                        for (int i = tid; i < sink_k; i += 256) a0 += sink_x[i] * wrow[i];
                        #pragma unroll 4
                        for (int i = tid + 128; i < sink_k; i += 256) a1 += sink_x[i] * wrow[i];
                        #pragma unroll
                        for (int d = 16; d; d >>= 1) {
                            a0 += __shfl_down(a0, d, 32);
                            a1 += __shfl_down(a1, d, 32);
                        }
                        if ((tid & 31) == 0) {
                            sink_partial[tid >> 5] = a0;
                            sink_partial[4 + (tid >> 5)] = a1;
                        }
                        __syncthreads();
                        if (tid < 32) {
                            float sum = tid < 8 ? sink_partial[tid] : 0.0f;
                            #pragma unroll
                            for (int d = 4; d; d >>= 1) sum += __shfl_down(sum, d, 32);
                            if (tid == 0) sink_out[j] = sum;
                        }
                        __syncthreads();
                    }
                }
                return;
            }
        }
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
                       r, r_out, r_scale, r_heads, r_threshold, r_dim, dim, logscale, DecodeKV{},
                       nullptr, nullptr, nullptr, 0, 0);
    return hipGetLastError();
}

extern "C" int hipengine_inkling2_attention_prepare_decode_kv(
        const float* q, float* q_out, const float* q_scale, int nq, float threshold, float alpha,
        double floor, int first, const float* k, float* keys, const float* v, float* values, int nk, float eps,
        const float* r, float* r_out, const float* r_scale, float r_threshold, int r_dim, int dim, int logscale,
        float* kh, float* vh, const float* kt, const float* vt, const float* kd, const float* vd, int taps,
        float scale, const int32_t* offsets, const int32_t* count, int32_t* positions, const uint8_t* evicted,
        const int32_t* position, int capacity, const float* sink_x, const float* sink_w, float* sink_out,
        int sink_m, int sink_k, hipStream_t stream) {
    if (!q || !q_out || !k || !keys || !v || !values || !r || !r_out || dim <= 0 || dim > 128 ||
        r_dim <= 0 || r_dim > 128 || nk <= 0 || nq < nk || nq % nk || !kh || !vh || !kt || !vt ||
        bool(kd) != bool(vd) || taps <= 0 || taps > 16 || capacity <= 0 || !offsets || !count ||
        !positions || !evicted || !position) return hipErrorInvalidValue;
    if ((sink_x || sink_w || sink_out || sink_m || sink_k) &&
        (!sink_x || !sink_w || !sink_out || sink_m <= 0 || sink_k <= 0)) return hipErrorInvalidValue;
    DecodeKV kv{kh, vh, kt, vt, kd, vd, taps, scale, offsets, count, positions, evicted, position, capacity};
    hipLaunchKernelGGL((inkling2_prepare_group<true>), dim3(4 * ((nq + 3) / 4)), dim3(128), 0, stream,
                       q, q_out, q_scale, nq, threshold, alpha, floor, first, k, keys, nk, threshold, v, values,
                       nk, eps, r, r_out, r_scale, nq, r_threshold, r_dim, dim, logscale, kv,
                       sink_x, sink_w, sink_out, sink_m, sink_k);
    return hipGetLastError();
}
