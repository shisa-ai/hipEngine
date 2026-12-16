#include <hip/hip_runtime.h>
#include <stdint.h>

// Single-row, width-2304 residual specializations for the decode stage. They live in their own
// translation unit so the prefill residual kernels keep their own module and code layout.
constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;

__device__ __forceinline__ float block_sum(float value, float* shared) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) value += __shfl_down(value, offset, 32);
    const int lane = threadIdx.x % 32;
    const int wave = threadIdx.x / 32;
    if (lane == 0) shared[wave] = value;
    __syncthreads();
    const int waves = blockDim.x / 32;
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < waves; ++w) total += shared[w];
        shared[0] = total;
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float inverse_root(float sum, int width, float eps) {
    return rsqrtf(sum / float(width) + eps);
}

// Width 2304: same per-thread order and reduction tree, loops unrolled.
__global__ void inkling2_row_norm_mul_w2304(const float* __restrict__ x, const float* __restrict__ weight,
                                            float* __restrict__ out, float eps) {
    constexpr int W = 2304;
    constexpr int N = W / kThreads;
    __shared__ float shared[8];
    const int row = blockIdx.x;
    const float* source = x + size_t(row) * W;
    float sum = 0.0f;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        sum = __fmaf_rn(source[j], source[j], sum);
    }
    const float inverse = inverse_root(block_sum(sum, shared), W, eps);
    float* target = out + size_t(row) * W;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        target[j] = __fmul_rn(__fmul_rn(source[j], inverse), weight[j]);
    }
}


// Hidden width 2304: same per-thread element order and reduction tree as residual_update_rows,
// with the nine iterations and the width bounds known at compile time.
template <int ROWS>
__global__ void inkling2_residual_update_rows_w2304(const float* __restrict__ a, const float* __restrict__ b,
                                                    float* __restrict__ h, const float* __restrict__ stack,
                                                    float* __restrict__ row_out, const float* __restrict__ query,
                                                    float* __restrict__ out, int rows, int blocks, int queries,
                                                    float eps, float divisor) {
    constexpr int W = 2304;
    constexpr int N = W / kThreads;
    __shared__ float tree[kWaves][ROWS + 1];
    __shared__ float total[ROWS + 1];
    __shared__ float root_shared;
    const int index = blockIdx.x;
    const int row = index / queries;
    const int which = index % queries;
    const size_t base = size_t(row) * W;
    const float* source = a + base;
    float kept[N];
    float squares = 0.0f;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        kept[m] = b ? source[j] + b[base + j] : source[j];
        squares = __fmaf_rn(kept[m], kept[m], squares);
    }
    #pragma unroll
    for (int shift = 16; shift; shift /= 2) squares += __shfl_down(squares, shift, 32);
    if (threadIdx.x % 32 == 0) tree[threadIdx.x / 32][ROWS] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) sum += tree[w][ROWS];
        root_shared = sum;
    }
    __syncthreads();
    const float inverse = inverse_root(root_shared, W, eps);
    if (h || row_out) {
        #pragma unroll
        for (int m = 0; m < N; ++m) {
            const int j = threadIdx.x + m * kThreads;
            if (h) h[base + j] = kept[m];
            if (row_out && which == 0) row_out[base + j] = __fmul_rn(kept[m], inverse);
        }
    }
    const float* q = query + size_t(which) * W;
    const float* values = stack + size_t(row) * W;
    const size_t stride = size_t(rows) * W;
    float parts[ROWS > 1 ? ROWS - 1 : 1];
    #pragma unroll
    for (int r = 0; r < ROWS - 1; ++r) parts[r] = 0.0f;
    float last = 0.0f;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        const float value = q[j];
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) parts[r] = __fmaf_rn(value, values[size_t(r) * stride + j], parts[r]);
        last += value * __fmul_rn(kept[m], inverse);
    }
    #pragma unroll
    for (int shift = 16; shift; shift /= 2) {
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) parts[r] += __shfl_down(parts[r], shift, 32);
        last += __shfl_down(last, shift, 32);
    }
    if (threadIdx.x % 32 == 0) {
        const int wave = threadIdx.x / 32;
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) tree[wave][r] = parts[r];
        tree[wave][ROWS - 1] = last;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) sum += tree[w][r];
            total[r] = sum * divisor;
        }
        float maximum = total[0];
        #pragma unroll
        for (int r = 1; r < ROWS; ++r) maximum = fmaxf(maximum, total[r]);
        float norm = 0.0f;
        #pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const float e = expf(total[r] - maximum);
            total[r] = e;
            norm += e;
        }
        const float norm_inverse = __fdiv_rn(1.0f, norm);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) total[r] = __fmul_rn(total[r], norm_inverse);
    }
    __syncthreads();
    float* target = out + (size_t(which) * rows + row) * W;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) acc += __fmul_rn(total[r], values[size_t(r) * stride + j]);
        acc += __fmul_rn(total[ROWS - 1], __fmul_rn(kept[m], inverse));
        target[j] = acc;
    }
}

// Width 2304 fused residual update and per-query row normalization: the read rows are normalized
// by the same tree as inkling2_row_norm_mul / row_norm_mul_group before they reach memory, so the
// separate normalization launch and the read round-trip disappear. Queries 1..3 carry one weight
// row each; the normalized result for query `which` lands at out + (which * rows + row) * width.
template <int ROWS>
__global__ void inkling2_residual_update_norm_w2304(
        const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ h,
        const float* __restrict__ stack, float* __restrict__ row_out, const float* __restrict__ query,
        float* __restrict__ out, const float* __restrict__ w0, const float* __restrict__ w1,
        const float* __restrict__ w2, int rows, int blocks, int queries, float eps, float divisor) {
    constexpr int W = 2304;
    constexpr int N = W / kThreads;
    __shared__ float tree[kWaves][ROWS + 1];
    __shared__ float total[ROWS + 1];
    __shared__ float root_shared;
    __shared__ float norm_shared[kWaves];
    const int index = blockIdx.x;
    const int row = index / queries;
    const int which = index % queries;
    const size_t base = size_t(row) * W;
    const float* source = a + base;
    float kept[N];
    float squares = 0.0f;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        kept[m] = b ? source[j] + b[base + j] : source[j];
        squares = __fmaf_rn(kept[m], kept[m], squares);
    }
    #pragma unroll
    for (int shift = 16; shift; shift /= 2) squares += __shfl_down(squares, shift, 32);
    if (threadIdx.x % 32 == 0) tree[threadIdx.x / 32][ROWS] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) sum += tree[w][ROWS];
        root_shared = sum;
    }
    __syncthreads();
    const float inverse = inverse_root(root_shared, W, eps);
    if (h || row_out) {
        #pragma unroll
        for (int m = 0; m < N; ++m) {
            const int j = threadIdx.x + m * kThreads;
            if (h) h[base + j] = kept[m];
            if (row_out && which == 0) row_out[base + j] = __fmul_rn(kept[m], inverse);
        }
    }
    const float* q = query + size_t(which) * W;
    const float* values = stack + size_t(row) * W;
    const size_t stride = size_t(rows) * W;
    float parts[ROWS > 1 ? ROWS - 1 : 1];
    #pragma unroll
    for (int r = 0; r < ROWS - 1; ++r) parts[r] = 0.0f;
    float last = 0.0f;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        const float value = q[j];
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) parts[r] = __fmaf_rn(value, values[size_t(r) * stride + j], parts[r]);
        last += value * __fmul_rn(kept[m], inverse);
    }
    #pragma unroll
    for (int shift = 16; shift; shift /= 2) {
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) parts[r] += __shfl_down(parts[r], shift, 32);
        last += __shfl_down(last, shift, 32);
    }
    if (threadIdx.x % 32 == 0) {
        const int wave = threadIdx.x / 32;
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) tree[wave][r] = parts[r];
        tree[wave][ROWS - 1] = last;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) sum += tree[w][r];
            total[r] = sum * divisor;
        }
        float maximum = total[0];
        #pragma unroll
        for (int r = 1; r < ROWS; ++r) maximum = fmaxf(maximum, total[r]);
        float norm = 0.0f;
        #pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const float e = expf(total[r] - maximum);
            total[r] = e;
            norm += e;
        }
        const float norm_inverse = __fdiv_rn(1.0f, norm);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) total[r] = __fmul_rn(total[r], norm_inverse);
    }
    __syncthreads();
    float target[N];
    float norm_sum = 0.0f;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS - 1; ++r) acc += __fmul_rn(total[r], values[size_t(r) * stride + j]);
        acc += __fmul_rn(total[ROWS - 1], __fmul_rn(kept[m], inverse));
        target[m] = acc;
        norm_sum = __fmaf_rn(acc, acc, norm_sum);
    }
    #pragma unroll
    for (int shift = 16; shift; shift /= 2) norm_sum += __shfl_down(norm_sum, shift, 32);
    if (threadIdx.x % 32 == 0) norm_shared[threadIdx.x / 32] = norm_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) sum += norm_shared[w];
        norm_shared[0] = sum;
    }
    __syncthreads();
    const float norm_inverse = inverse_root(norm_shared[0], W, eps);
    const float* weight = which == 0 ? w0 : which == 1 ? w1 : w2;
    float* target_out = out + (size_t(which) * rows + row) * W;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        target_out[j] = __fmul_rn(__fmul_rn(target[m], norm_inverse), weight[j]);
    }
}


__global__ void inkling2_row_norm_mul_group_w2304(const float* __restrict__ s0, const float* __restrict__ s1,
                                                  const float* __restrict__ s2, const float* __restrict__ w0,
                                                  const float* __restrict__ w1, const float* __restrict__ w2,
                                                  float* __restrict__ out, int rows, float eps, int count) {
    constexpr int W = 2304;
    constexpr int N = W / kThreads;
    __shared__ float shared[8];
    const int index = blockIdx.x;
    const int which = index / rows;
    const int row = index - which * rows;
    const float* source = (which == 0 ? s0 : which == 1 ? s1 : s2) + size_t(row) * W;
    const float* weight = which == 0 ? w0 : which == 1 ? w1 : w2;
    float sum = 0.0f;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        sum = __fmaf_rn(source[j], source[j], sum);
    }
    const float inverse = inverse_root(block_sum(sum, shared), W, eps);
    float* target = out + size_t(index) * W;
    #pragma unroll
    for (int m = 0; m < N; ++m) {
        const int j = threadIdx.x + m * kThreads;
        target[j] = __fmul_rn(__fmul_rn(source[j], inverse), weight[j]);
    }
}


extern "C" int hipengine_inkling2_row_norm_mul_w2304(
        const float* x, const float* weight, float* out, float eps, hipStream_t stream) {
    if (!x || !weight || !out) return hipErrorInvalidValue;
    hipLaunchKernelGGL(inkling2_row_norm_mul_w2304, dim3(1), dim3(kThreads), 0, stream, x, weight, out, eps);
    return hipGetLastError();
}

extern "C" int hipengine_inkling2_row_norm_mul_group_w2304(
        const float* s0, const float* s1, const float* s2, const float* w0, const float* w1, const float* w2,
        float* out, int rows, int count, float eps, hipStream_t stream) {
    if (!s0 || !w0 || !out || rows != 1 || (count != 1 && count != 3)
            || (count == 3 && (!s1 || !s2 || !w1 || !w2))) return hipErrorInvalidValue;
    hipLaunchKernelGGL(inkling2_row_norm_mul_group_w2304, dim3(rows * count), dim3(kThreads), 0, stream, s0, s1,
                       s2, w0, w1, w2, out, rows, eps, count);
    return hipGetLastError();
}

extern "C" int hipengine_inkling2_residual_update_w2304(
        const float* a, const float* b, float* h, const float* stack, float* row_out, const float* query,
        float* out, int rows, int blocks, int queries, float eps, hipStream_t stream) {
    if (!a || !stack || !row_out || !query || !out || rows != 1 || blocks < 0 || blocks >= 8
            || queries <= 0 || queries > 8) return hipErrorInvalidValue;
    const dim3 grid(rows * queries);
    const float divisor = 1.0f / sqrtf(2304.0f);
    switch (blocks + 1) {
        case 1: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<1>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        case 2: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<2>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        case 3: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<3>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        case 4: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<4>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        case 5: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<5>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        case 6: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<6>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        case 7: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<7>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        case 8: hipLaunchKernelGGL((inkling2_residual_update_rows_w2304<8>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, rows, blocks, queries, eps, divisor); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" int hipengine_inkling2_residual_update_norm(
        const float* a, const float* b, float* h, const float* stack, float* row_out, const float* query,
        float* out, const float* w0, const float* w1, const float* w2, int rows, int blocks, int queries, int width,
        float eps, hipStream_t stream) {
    if (!a || !stack || !row_out || !query || !out || !w0 || rows <= 0 || blocks < 0 || blocks >= 8
            || queries <= 0 || queries > 3 || width != 2304 || (queries > 1 && !w1)
            || (queries > 2 && !w2) || size_t(rows) * size_t(queries) > 65535)
        return hipErrorInvalidValue;
    if (h == a && queries != 1) return hipErrorInvalidValue;
    const dim3 grid(rows * queries);
    const float divisor = 1.0f / sqrtf(float(width));
    switch (blocks + 1) {
        case 1: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<1>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        case 2: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<2>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        case 3: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<3>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        case 4: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<4>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        case 5: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<5>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        case 6: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<6>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        case 7: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<7>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        case 8: hipLaunchKernelGGL((inkling2_residual_update_norm_w2304<8>), grid, dim3(kThreads), 0, stream, a, b, h, stack, row_out, query, out, w0, w1, w2, rows, blocks, queries, eps, divisor); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
