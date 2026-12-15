#include <hip/hip_runtime.h>

namespace {
__device__ float sum32(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_xor(x, d, 32);
    return x;
}

// Eight waves split the committed ring and the entire noncausal proposal block.
// Each wave keeps its own online softmax; empty waves contribute zero mass.
__global__ void ring_attention(const float* query, const float* key, const float* value,
                               const float* keys, const float* values, float* out,
                               int rows, int start, int end, int length, int nq, int nk) {
    const int h = blockIdx.x, head = h % nq / (nq / nk);
    const int t = threadIdx.x, lane = t % 32, wave = t / 32;
    float q[4], acc[4] = {};
    for (int j = 0; j < 4; ++j) q[j] = query[h * 128 + lane + 32 * j];
    float maximum = -INFINITY, sum = 0;
    for (int i = start + wave; i < end + rows; i += 8) {
        const size_t slot = i < end ? i % length : i - end;
        const size_t offset = (slot * nk + head) * 128 + lane;
        float dot = 0;
        for (int j = 0; j < 4; ++j) dot += q[j] * (i < end ? keys : key)[offset + 32 * j];
        const float score = sum32(dot) * rsqrtf(128.f);
        const float next = fmaxf(maximum, score), alpha = expf(maximum - next), beta = expf(score - next);
        for (int j = 0; j < 4; ++j)
            acc[j] = acc[j] * alpha + beta * (i < end ? values : value)[offset + 32 * j];
        maximum = next;
        sum = sum * alpha + beta;
    }
    __shared__ float maxima[8], sums[8], partial[8][128];
    if (!lane) {
        maxima[wave] = maximum;
        sums[wave] = sum;
    }
    for (int j = 0; j < 4; ++j) partial[wave][lane + 32 * j] = acc[j];
    __syncthreads();
    if (t < 128) {
        float peak = -INFINITY, total = 0, result = 0;
        for (int i = 0; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
        for (int i = 0; i < 8; ++i) {
            const float scale = expf(maxima[i] - peak);
            total += sums[i] * scale;
            result += partial[i][t] * scale;
        }
        out[h * 128 + t] = result / total;
    }
}

__global__ void rotate_heads(float* x, const float* gain, const float* tables, int rows, int heads, float eps) {
    const int lane = threadIdx.x, h = blockIdx.x;
    float z[4], sum = 0;
    for (int j = 0; j < 4; ++j) {
        z[j] = x[h * 128 + lane + 32 * j];
        sum += z[j] * z[j];
    }
    const float denom = sqrtf(sum32(sum) / 128.f + eps);
    for (int j = 0; j < 4; ++j) z[j] = z[j] / denom * gain[lane + 32 * j];
    for (int j = 0; j < 2; ++j) {
        const int i = (h / heads) * 128 + lane + j * 32;
        const float c = tables[i], s = tables[i + rows * 128];
        x[h * 128 + lane + j * 32] = z[j] * c - z[j + 2] * s;
        x[h * 128 + lane + j * 32 + 64] = z[j] * s + z[j + 2] * c;
    }
}

__global__ void recurrent_update(float* state, const float* joint, const float* bias, int rank) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rank) return;
    const float gate = 1.f / (1.f + expf(-(joint[i] + bias[i])));
    const float candidate = tanhf(joint[rank + i] + bias[rank + i]);
    state[i] = candidate + gate * (state[i] - candidate);
}

__global__ void latent_bias(float* x, const float* bias, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] + bias[i]);
}

__global__ void gated_silu(float* gate, const float* up, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) gate[i] = gate[i] / (1.f + expf(-gate[i])) * up[i];
}
}  // namespace

extern "C" int hipengine_draft_ring(const float* q, const float* k, const float* v, const float* kp,
                                   const float* vp, float* out, int rows, int start, int end, int length,
                                   int nq, int nk, hipStream_t stream) {
    hipLaunchKernelGGL(ring_attention, dim3(rows * nq), dim3(256), 0, stream,
                       q, k, v, kp, vp, out, rows, start, end, length, nq, nk);
    return hipGetLastError();
}

extern "C" int hipengine_draft_rotate(float* x, const float* gain, const float* tables, int rows,
                                     int heads, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rotate_heads, dim3(rows * heads), dim3(32), 0, stream, x, gain, tables, rows, heads, eps);
    return hipGetLastError();
}

extern "C" int hipengine_draft_update(float* state, const float* joint, const float* bias, int rank,
                                      hipStream_t stream) {
    hipLaunchKernelGGL(recurrent_update, dim3((rank + 255) / 256), dim3(256), 0, stream, state, joint, bias, rank);
    return hipGetLastError();
}

extern "C" int hipengine_draft_latent(float* x, const float* bias, int count, hipStream_t stream) {
    hipLaunchKernelGGL(latent_bias, dim3((count + 255) / 256), dim3(256), 0, stream, x, bias, count);
    return hipGetLastError();
}

extern "C" int hipengine_draft_silu(float* gate, const float* up, int count, hipStream_t stream) {
    hipLaunchKernelGGL(gated_silu, dim3((count + 255) / 256), dim3(256), 0, stream, gate, up, count);
    return hipGetLastError();
}
