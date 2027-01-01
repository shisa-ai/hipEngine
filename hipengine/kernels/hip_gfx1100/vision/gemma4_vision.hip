// Gemma 4 vision primitives. Equations follow Gemma4VisionModel; all operands
// are raw FP32 device pointers. Linear and attention contractions use rocBLAS.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float gelu_tanh(float v) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

__global__ void gemma4_vision_norm_kernel(const float* x, const float* w, float* y,
                                        int rows, int width, float eps) {
    __shared__ float partial[256];
    __shared__ float inv;
    const int row = blockIdx.x;
    float sum = 0;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float v = x[row * width + c];
        sum += v * v;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    if (!threadIdx.x) inv = rsqrtf(partial[0] / width + eps);
    __syncthreads();
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        y[row * width + c] = x[row * width + c] * inv * (w ? w[c] : 1.0f);
}

// Separate add, GELU, multiply, clamp and scalar-scale primitives.
__global__ void gemma4_vision_elementwise_kernel(const float* x, const float* b,
                                               float* y, int n, int op, float lo, float hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (op == 0) v += b[i];
    if (op == 1) v = gelu_tanh(v);
    if (op == 2) v *= b[i];
    if (op == 3) v = fminf(hi, fmaxf(lo, v));
    if (op == 4) v *= lo;
    if (op == 5) v = gelu_tanh(v) * b[i];
    y[i] = v;
}

// Token-major heads -> head-major heads, with optional independent X/Y NEOX RoPE (mode 1). Mode 3 rotates and keeps
// the order, mode 2 goes back.
__global__ void gemma4_vision_heads_kernel(const float* x, const int32_t* pos,
                                         float* y, int tokens, int heads, int dim,
                                         float theta, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * heads * dim) return;
    int c = i % dim, h = (i / dim) % heads, t = i / (dim * heads);
    if (mode == 2) {
        y[i] = x[(h * tokens + t) * dim + c];
        return;
    }
    float v = x[i];
    if (mode & 1) {
        int spatial = dim / 2, quarter = dim / 4;
        int axis = c / spatial, local = c % spatial, pair = local % quarter;
        int other = axis * spatial + (local < quarter ? local + quarter : local - quarter);
        float angle = pos[2*t + axis] * powf(theta, -2.0f * pair / spatial);
        v = v * cosf(angle) + (local < quarter ? -1.0f : 1.0f) *
            x[(t * heads + h) * dim + other] * sinf(angle);
    }
    y[mode == 3 ? i : (h * tokens + t) * dim + c] = v;
}

__global__ void gemma4_vision_softmax_kernel(float* x, int cols) {
    __shared__ float reduce[256];
    __shared__ float maximum, inverse;
    int row = blockIdx.x;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, x[row*cols+c]);
    reduce[threadIdx.x] = m;
    __syncthreads();
    for (int s=128; s; s>>=1) {
        if (threadIdx.x < s) reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x+s]);
        __syncthreads();
    }
    if (!threadIdx.x) maximum = reduce[0];
    __syncthreads();
    float sum = 0;
    for (int c=threadIdx.x; c<cols; c+=blockDim.x) sum += expf(x[row*cols+c]-maximum);
    reduce[threadIdx.x] = sum;
    __syncthreads();
    for (int s=128; s; s>>=1) {
        if (threadIdx.x < s) reduce[threadIdx.x] += reduce[threadIdx.x+s];
        __syncthreads();
    }
    if (!threadIdx.x) inverse = 1.0f / reduce[0];
    __syncthreads();
    for (int c=threadIdx.x; c<cols; c+=blockDim.x) x[row*cols+c] = expf(x[row*cols+c]-maximum)*inverse;
}

__global__ void gemma4_vision_pool_kernel(const float* x, const float* bias,
                                        const float* scale, float* y,
                                        int gh, int gw, int hidden, int merge) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    int rows = (gh/merge)*(gw/merge);
    if (i >= rows*hidden) return;
    int c=i%hidden, row=i/hidden, py=row/(gw/merge), px=row%(gw/merge);
    float sum=0;
    for (int dy=0; dy<merge; ++dy)
        for (int dx=0; dx<merge; ++dx)
            sum += x[((py*merge+dy)*gw+px*merge+dx)*hidden+c];
    float v = sum / (merge*merge) * sqrtf((float)hidden);
    if (bias) v -= bias[c];
    if (scale) v *= scale[c];
    y[i] = v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down(v, off, 32);
    return __shfl(v, 0, 32);
}

// One warp per row, float4 when width and pointers allow it: rows of a small head width
// otherwise launch one 256-thread block each and pay eight barriers per row.
__global__ void gemma4_vision_norm_warp_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                               float* __restrict__ y, int rows, int width, float eps) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const float* xr = x + (int64_t)warp * width;
    float* yr = y + (int64_t)warp * width;
    const bool vec = (width & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
          (w ? reinterpret_cast<uintptr_t>(w) : 0)) & 15) == 0;
    if (vec) {
        const int n4 = width >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float sum = 0.f;
        for (int i = lane; i < n4; i += 32) {
            float4 v = x4[i];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sum = warp_sum(sum);
        const float inv = rsqrtf(sum / width + eps);
        float4* y4 = reinterpret_cast<float4*>(yr);
        if (w) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (int i = lane; i < n4; i += 32) {
                float4 v = x4[i], ww = w4[i];
                float4 o = {v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w};
                y4[i] = o;
            }
        } else {
            for (int i = lane; i < n4; i += 32) {
                float4 v = x4[i];
                float4 o = {v.x * inv, v.y * inv, v.z * inv, v.w * inv};
                y4[i] = o;
            }
        }
    } else {
        float sum = 0.f;
        for (int c = lane; c < width; c += 32) {
            float v = xr[c];
            sum += v * v;
        }
        sum = warp_sum(sum);
        const float inv = rsqrtf(sum / width + eps);
        for (int c = lane; c < width; c += 32)
            yr[c] = xr[c] * inv * (w ? w[c] : 1.0f);
    }
}

__global__ void gemma4_vision_elementwise_vec_kernel(const float* __restrict__ x, const float* __restrict__ b,
                                                     float* __restrict__ y, int n4, int op, float lo, float hi) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    float4 v = x4[i];
    if (op == 0) {
        float4 bb = reinterpret_cast<const float4*>(b)[i];
        v.x += bb.x; v.y += bb.y; v.z += bb.z; v.w += bb.w;
    } else if (op == 1) {
        v.x = gelu_tanh(v.x); v.y = gelu_tanh(v.y); v.z = gelu_tanh(v.z); v.w = gelu_tanh(v.w);
    } else if (op == 2) {
        float4 bb = reinterpret_cast<const float4*>(b)[i];
        v.x *= bb.x; v.y *= bb.y; v.z *= bb.z; v.w *= bb.w;
    } else if (op == 3) {
        v.x = fminf(hi, fmaxf(lo, v.x)); v.y = fminf(hi, fmaxf(lo, v.y));
        v.z = fminf(hi, fmaxf(lo, v.z)); v.w = fminf(hi, fmaxf(lo, v.w));
    } else if (op == 4) {
        v.x *= lo; v.y *= lo; v.z *= lo; v.w *= lo;
    } else if (op == 5) {
        float4 bb = reinterpret_cast<const float4*>(b)[i];
        v.x = gelu_tanh(v.x) * bb.x; v.y = gelu_tanh(v.y) * bb.y;
        v.z = gelu_tanh(v.z) * bb.z; v.w = gelu_tanh(v.w) * bb.w;
    }
    y4[i] = v;
}

// A rotation pair shares its angle across every head, so compute the angle once.
__global__ void gemma4_vision_heads_rotate_kernel(const float* __restrict__ x, const int32_t* __restrict__ pos,
                                                  float* __restrict__ y, int tokens, int heads, int dim, float theta) {
    const int spatial = dim / 2, quarter = dim / 4, pairs = dim / 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)tokens * pairs) return;
    const int t = (int)(idx / pairs), pair = (int)(idx % pairs);
    const int axis = pair / quarter, p = pair % quarter;
    const int c0 = axis * spatial + p, c1 = c0 + quarter;
    const float angle = pos[2 * t + axis] * powf(theta, -2.0f * p / spatial);
    float s, c;
    sincosf(angle, &s, &c);
    const int64_t base = (int64_t)t * heads * dim;
    for (int h = 0; h < heads; ++h) {
        const int64_t at = base + (int64_t)h * dim;
        const float a = x[at + c0], b = x[at + c1];
        y[at + c0] = a * c - b * s;
        y[at + c1] = b * c + a * s;
    }
}

extern "C" int hipengine_gemma4_vision_norm(const float* x,const float* w,float* y,
                                          int rows,int width,float eps,hipStream_t stream) {
    if (!x || !y || rows<=0 || width<=0 || eps<=0) return hipErrorInvalidValue;
    const int blocks = (rows + 7) / 8;
    gemma4_vision_norm_warp_kernel<<<blocks,256,0,stream>>>(x,w,y,rows,width,eps);
    return hipGetLastError();
}
extern "C" int hipengine_gemma4_vision_elementwise(const float* x,const float* b,float* y,
    int n,int op,float lo,float hi,hipStream_t stream) {
    if (!x || !y || n<=0 || op<0 || op>5 || ((op==0 || op==2 || op==5) && !b)) return hipErrorInvalidValue;
    const bool vec = (n & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
          (b ? reinterpret_cast<uintptr_t>(b) : 0)) & 15) == 0;
    if (vec) {
        const int n4 = n >> 2;
        gemma4_vision_elementwise_vec_kernel<<<(n4+255)/256,256,0,stream>>>(x,b,y,n4,op,lo,hi);
    } else {
        gemma4_vision_elementwise_kernel<<<(n+255)/256,256,0,stream>>>(x,b,y,n,op,lo,hi);
    }
    return hipGetLastError();
}
extern "C" int hipengine_gemma4_vision_heads(const float* x,const int32_t* p,float* y,
    int tokens,int heads,int dim,float theta,int mode,hipStream_t stream) {
    if (!x || !y || tokens<=0 || heads<=0 || dim<=0 || mode<0 || mode>3 ||
        ((mode & 1) && (!p || dim%4 || theta<=0))) return hipErrorInvalidValue;
    if (mode == 3) {
        const int pairs = dim / 2;
        const int64_t n = (int64_t)tokens * pairs;
        gemma4_vision_heads_rotate_kernel<<<(unsigned)((n+255)/256),256,0,stream>>>(x,p,y,tokens,heads,dim,theta);
        return hipGetLastError();
    }
    int n=tokens*heads*dim;
    gemma4_vision_heads_kernel<<<(n+255)/256,256,0,stream>>>(x,p,y,tokens,heads,dim,theta,mode);
    return hipGetLastError();
}
extern "C" int hipengine_gemma4_vision_softmax(float* x,int rows,int cols,hipStream_t stream) {
    if (!x || rows<=0 || cols<=0) return hipErrorInvalidValue;
    gemma4_vision_softmax_kernel<<<rows,256,0,stream>>>(x,cols);
    return hipGetLastError();
}
extern "C" int hipengine_gemma4_vision_pool(const float* x,const float* b,const float* s,float* y,
    int gh,int gw,int hidden,int merge,hipStream_t stream) {
    if (!x || !y || gh<=0 || gw<=0 || hidden<=0 || merge<=0 || gh%merge || gw%merge)
        return hipErrorInvalidValue;
    int n=(gh/merge)*(gw/merge)*hidden;
    gemma4_vision_pool_kernel<<<(n+255)/256,256,0,stream>>>(x,b,s,y,gh,gw,hidden,merge);
    return hipGetLastError();
}
