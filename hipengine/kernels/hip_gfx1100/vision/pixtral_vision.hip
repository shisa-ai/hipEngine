// Pixtral vision primitives for NemoChonk. All operands are raw FP32 device
// pointers; linear and attention contractions use rocBLAS.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void pixtral_vision_norm_kernel(const float* x, const float* w,
                                           float* y, int rows, int width, float eps) {
    __shared__ float partial[256];
    __shared__ float inv;
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * width;
    float* yr = y + (size_t)row * width;
    float sum = 0;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float v = xr[c];
        sum += v * v;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    if (!threadIdx.x) inv = rsqrtf(partial[0] / (float)width + eps);
    __syncthreads();
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        yr[c] = xr[c] * inv * w[c];
}

// op 0: x + b; op 1: silu(x); op 2: x * b; op 3: GELU tanh approx;
// op 4: x * lo; op 5: exact-erf GELU.
__global__ void pixtral_vision_elementwise_kernel(const float* x, const float* b,
                                                  float* y, int n, int op,
                                                  float lo, float hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (op == 0) v += b[i];
    if (op == 1) v = v / (1.0f + expf(-v));
    if (op == 2) v *= b[i];
    if (op == 3) v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    if (op == 4) v *= lo;
    if (op == 5) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    y[i] = v;
}

// Pixtral 2D complex RoPE, token-major [tokens, heads, dim], in-place safe.
// Pairs [0, dim/2) use row (pos_h) with exponent 4*i/dim; pairs
// [dim/2, dim) use col (pos_w) with exponent (4*(i-dim/4)+2)/dim.
__global__ void pixtral_vision_rope2d_kernel(const float* x, const int32_t* pos_h,
                                             const int32_t* pos_w, float* y,
                                             int tokens, int heads, int dim,
                                             float theta) {
    int pair_count = dim / 2;
    int n = tokens * heads * pair_count;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pair = i % pair_count;
    int h = (i / pair_count) % heads;
    int t = i / (pair_count * heads);
    int quarter = dim / 4;
    int axis = pair / quarter;
    int local = pair % quarter;
    float pos = axis == 0 ? (float)pos_h[t] : (float)pos_w[t];
    float exponent = axis == 0
        ? (4.0f * (float)local) / (float)dim
        : (4.0f * (float)local + 2.0f) / (float)dim;
    float angle = pos * powf(theta, -exponent);
    float cs = cosf(angle), sn = sinf(angle);
    size_t base = ((size_t)t * heads + h) * dim + (size_t)pair * 2;
    float a = x[base], b = x[base + 1];
    y[base] = a * cs - b * sn;
    y[base + 1] = a * sn + b * cs;
}

// Token-major [tokens, heads, dim] <-> head-major [heads, tokens, dim].
// dir 0: token->head; dir 1: head->token.
__global__ void pixtral_vision_transpose_kernel(const float* x, float* y,
                                                int tokens, int heads, int dim,
                                                int dir) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = tokens * heads * dim;
    if (i >= n) return;
    int c = i % dim;
    if (dir == 0) {
        int t = (i / dim) % tokens, h = (i / (dim * tokens)) % heads;
        y[i] = x[((size_t)t * heads + h) * dim + c];
    } else {
        int h = (i / dim) % heads, t = (i / (dim * heads)) % tokens;
        y[i] = x[((size_t)h * tokens + t) * dim + c];
    }
}

// In-place softmax over the last dimension of [rows, cols].
__global__ void pixtral_vision_softmax_kernel(float* x, int cols) {
    __shared__ float reduce[256];
    __shared__ float maximum, inverse;
    int row = blockIdx.x;
    float* xr = x + (size_t)row * cols;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, xr[c]);
    reduce[threadIdx.x] = m;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + s]);
        __syncthreads();
    }
    if (!threadIdx.x) maximum = reduce[0];
    __syncthreads();
    float sum = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += expf(xr[c] - maximum);
    reduce[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) reduce[threadIdx.x] += reduce[threadIdx.x + s];
        __syncthreads();
    }
    if (!threadIdx.x) inverse = 1.0f / reduce[0];
    __syncthreads();
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        xr[c] = expf(xr[c] - maximum) * inverse;
}

// Channel-major merge x merge spatial shuffle:
// y[o, c*merge*merge + s] = x[src(o,s), c], s = (ry, rx) row-major.
__global__ void pixtral_vision_merge_kernel(const float* x, float* y,
                                            int gh, int gw, int hidden, int merge) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int ow = gw / merge, oh = gh / merge;
    int area = merge * merge;
    int n = oh * ow * hidden * area;
    if (i >= n) return;
    int s = i % area, c = (i / area) % hidden, o = i / (area * hidden);
    int oy = o / ow, ox = o % ow, ry = s / merge, rx = s % merge;
    int src = (oy * merge + ry) * gw + (ox * merge + rx);
    y[i] = x[(size_t)src * hidden + c];
}

__device__ __forceinline__ float pixtral_warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down(v, off, 32);
    return __shfl(v, 0, 32);
}

__global__ void pixtral_vision_norm_warp_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                float* __restrict__ y, int rows, int width, float eps) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const float* xr = x + (size_t)warp * width;
    float* yr = y + (size_t)warp * width;
    const bool vec = (width & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
          reinterpret_cast<uintptr_t>(w)) & 15) == 0;
    if (vec) {
        const int n4 = width >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float sum = 0.f;
        for (int i = lane; i < n4; i += 32) {
            float4 v = x4[i];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sum = pixtral_warp_sum(sum);
        const float inv = rsqrtf(sum / (float)width + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (int i = lane; i < n4; i += 32) {
            float4 v = x4[i], ww = w4[i];
            float4 o = {v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w};
            y4[i] = o;
        }
    } else {
        float sum = 0.f;
        for (int c = lane; c < width; c += 32) {
            float v = xr[c];
            sum += v * v;
        }
        sum = pixtral_warp_sum(sum);
        const float inv = rsqrtf(sum / (float)width + eps);
        for (int c = lane; c < width; c += 32) yr[c] = xr[c] * inv * w[c];
    }
}

// One thread rotates a pair across all heads: the angle is shared by every head.
__global__ void pixtral_vision_rope2d_pair_kernel(const float* __restrict__ x, const int32_t* __restrict__ pos_h,
                                                  const int32_t* __restrict__ pos_w, float* __restrict__ y,
                                                  int tokens, int heads, int dim, float theta) {
    const int pair_count = dim / 2, quarter = dim / 4;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)tokens * pair_count) return;
    const int t = (int)(idx / pair_count), pair = (int)(idx % pair_count);
    const int axis = pair / quarter, local = pair % quarter;
    const float pos = axis == 0 ? (float)pos_h[t] : (float)pos_w[t];
    const float exponent = axis == 0 ? (4.0f * (float)local) / (float)dim
                                     : (4.0f * (float)local + 2.0f) / (float)dim;
    const float angle = pos * powf(theta, -exponent);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const size_t base = ((size_t)t * heads) * dim + (size_t)pair * 2;
    for (int h = 0; h < heads; ++h) {
        const size_t at = base + (size_t)h * dim;
        const float a = x[at], b = x[at + 1];
        y[at] = a * cs - b * sn;
        y[at + 1] = a * sn + b * cs;
    }
}

extern "C" int hipengine_pixtral_vision_norm(const float* x, const float* w,
    float* y, int rows, int width, float eps, hipStream_t stream) {
    if (!x || !w || !y || rows <= 0 || width <= 0 || eps <= 0) return hipErrorInvalidValue;
    pixtral_vision_norm_warp_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(x, w, y, rows, width, eps);
    return hipGetLastError();
}

extern "C" int hipengine_pixtral_vision_elementwise(const float* x, const float* b,
    float* y, int n, int op, float lo, float hi, hipStream_t stream) {
    if (!x || !y || n <= 0 || op < 0 || op > 5 || ((op == 0 || op == 2) && !b))
        return hipErrorInvalidValue;
    pixtral_vision_elementwise_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, b, y, n, op, lo, hi);
    return hipGetLastError();
}

extern "C" int hipengine_pixtral_vision_rope2d(const float* x, const int32_t* pos_h,
    const int32_t* pos_w, float* y, int tokens, int heads, int dim, float theta,
    hipStream_t stream) {
    if (!x || !pos_h || !pos_w || !y || tokens <= 0 || heads <= 0 || dim <= 0 ||
        dim % 4 || theta <= 0) return hipErrorInvalidValue;
    int n = tokens * (dim / 2);
    pixtral_vision_rope2d_pair_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, pos_h, pos_w, y, tokens, heads, dim, theta);
    return hipGetLastError();
}

extern "C" int hipengine_pixtral_vision_transpose(const float* x, float* y,
    int tokens, int heads, int dim, int dir, hipStream_t stream) {
    if (!x || !y || tokens <= 0 || heads <= 0 || dim <= 0 || dir < 0 || dir > 1)
        return hipErrorInvalidValue;
    int n = tokens * heads * dim;
    pixtral_vision_transpose_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, y, tokens, heads, dim, dir);
    return hipGetLastError();
}

extern "C" int hipengine_pixtral_vision_softmax(float* x, int rows, int cols,
    hipStream_t stream) {
    if (!x || rows <= 0 || cols <= 0) return hipErrorInvalidValue;
    pixtral_vision_softmax_kernel<<<rows, 256, 0, stream>>>(x, cols);
    return hipGetLastError();
}

extern "C" int hipengine_pixtral_vision_merge(const float* x, float* y,
    int gh, int gw, int hidden, int merge, hipStream_t stream) {
    if (!x || !y || gh <= 0 || gw <= 0 || hidden <= 0 || merge <= 0 ||
        gh % merge || gw % merge) return hipErrorInvalidValue;
    int n = (gh / merge) * (gw / merge) * hidden * merge * merge;
    pixtral_vision_merge_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, y, gh, gw, hidden, merge);
    return hipGetLastError();
}
