#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int wave = 32;
constexpr int waves_per_block = 4;
constexpr int values_per_block = 64;
constexpr int bytes_per_block = 36;
constexpr int route_tile = 4;

__device__ __forceinline__ float decode_scale(uint8_t code) {
    // GGUF NVFP4 uses unsigned E4M3; its integer FP4 table is doubled.
    const int exponent = (code >> 3) & 15;
    const int significand = (code & 7) + (exponent ? 8 : 0);
    const float power = __uint_as_float(static_cast<uint32_t>(116 + (exponent ? exponent : 1)) << 23);
    return code == 0x7f ? 0.0f : significand * power;
}

template<bool register_fp4 = false>
__device__ __forceinline__ int decode_fp4(unsigned code) {
    constexpr int magnitude[] = {0, 1, 2, 3, 4, 6, 8, 12};
    // Four-bit magnitudes in ascending code order; no per-lane table load.
    const int value = register_fp4 ? (0xc8643210u >> (4 * (code & 7))) & 15 : magnitude[code & 7];
    return code & 8 ? -value : value;
}

template<bool selected, bool register_fp4 = false>
__global__ __launch_bounds__(wave * waves_per_block) void gguf_nvfp4_gemv_f32_kernel(
        const float * x, const uint8_t * weights, float * out, int in_features, int out_features,
        size_t output_values, float outer_scale, const int32_t * ids, const float * scales, int experts) {
    const size_t index = static_cast<size_t>(blockIdx.x) * waves_per_block + threadIdx.x / wave;
    if (index >= output_values) {
        return;
    }
    const int lane = threadIdx.x % wave;
    const int batch = index / out_features;
    const int row = index % out_features;
    const int blocks = in_features / values_per_block;
    size_t weight_row = row;
    if constexpr (selected) {
        const int expert = ids[batch];
        if (expert < 0 || expert >= experts) {
            if (lane == 0) {
                out[index] = 0;
            }
            return;
        }
        weight_row += static_cast<size_t>(expert) * out_features;
        outer_scale = scales ? scales[batch] : 1.0f;
    }
    const uint8_t * packed = weights + weight_row * blocks * bytes_per_block;
    const float * input = x + static_cast<size_t>(batch) * in_features;
    const int group = lane / 8;
    const int first = group * 16 + lane % 8;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float scale = decode_scale(packed[group]);
        const unsigned codes = packed[4 + lane];
        sum = fmaf(scale * decode_fp4<register_fp4>(codes & 15), input[first], sum);
        sum = fmaf(scale * decode_fp4<register_fp4>(codes >> 4), input[first + 8], sum);
        packed += bytes_per_block;
        input += values_per_block;
    }
    for (int shift = wave / 2; shift; shift /= 2) {
        sum += __shfl_down(sum, shift, wave);
    }
    if (lane == 0) {
        out[index] = sum * outer_scale;
    }
}

template<bool register_fp4>
__global__ __launch_bounds__(wave * waves_per_block) void gguf_nvfp4_selected_shared_f32_kernel(
        const float * x, const uint8_t * weights, float * out, int routes, int experts, int in_features,
        int out_features, int routes_per_input, const int32_t * ids, const float * scales) {
    // Same per-wave arithmetic as gguf_nvfp4_gemv_f32_kernel<true, register_fp4>; route r reads
    // input row r / routes_per_input, so routes that share a row need no replicated copy.
    const size_t index = static_cast<size_t>(blockIdx.x) * waves_per_block + threadIdx.x / wave;
    if (index >= static_cast<size_t>(routes) * out_features) {
        return;
    }
    const int lane = threadIdx.x % wave;
    const int batch = index / out_features;
    const int row = index % out_features;
    const int blocks = in_features / values_per_block;
    const int expert = ids[batch];
    if (expert < 0 || expert >= experts) {
        if (lane == 0) {
            out[index] = 0;
        }
        return;
    }
    const uint8_t * packed = weights + (static_cast<size_t>(expert) * out_features + row) * blocks * bytes_per_block;
    const float * input = x + static_cast<size_t>(batch / routes_per_input) * in_features;
    const int group = lane / 8;
    const int first = group * 16 + lane % 8;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float scale = decode_scale(packed[group]);
        const unsigned codes = packed[4 + lane];
        sum = fmaf(scale * decode_fp4<register_fp4>(codes & 15), input[first], sum);
        sum = fmaf(scale * decode_fp4<register_fp4>(codes >> 4), input[first + 8], sum);
        packed += bytes_per_block;
        input += values_per_block;
    }
    for (int shift = wave / 2; shift; shift /= 2) {
        sum += __shfl_down(sum, shift, wave);
    }
    if (lane == 0) {
        out[index] = sum * (scales ? scales[batch] : 1.0f);
    }
}

// A wave accumulates both halves of one Inkling gate/up column, sharing the input loads.
// Each dot follows the selected shared-input projection's lane and reduction order.
__global__ __launch_bounds__(wave * waves_per_block) void gguf_nvfp4_selected_shared_situ_f32_kernel(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids, const float* scales,
        int routes, int experts, int in_features, int width, int routes_per_input, float gate_cap, float up_cap) {
    const size_t index = static_cast<size_t>(blockIdx.x) * waves_per_block + threadIdx.x / wave;
    if (index >= static_cast<size_t>(routes) * width) return;
    const int lane = threadIdx.x % wave;
    const int route = index / width;
    const int column = index % width;
    const int expert = ids[route];
    if (expert < 0 || expert >= experts) {
        if (lane == 0) out[index] = 0.0f;
        return;
    }

    const int blocks = in_features / values_per_block;
    const size_t stride = static_cast<size_t>(blocks) * bytes_per_block;
    const uint8_t* gate_row = weights + (static_cast<size_t>(expert) * 2 * width + column) * stride;
    const uint8_t* up_row = gate_row + width * stride;
    const float* input = x + static_cast<size_t>(route / routes_per_input) * in_features;
    const int group = lane / 8;
    const int first = group * 16 + lane % 8;
    float gate = 0.0f, up = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float gate_scale = decode_scale(gate_row[group]);
        const float up_scale = decode_scale(up_row[group]);
        const unsigned gate_codes = gate_row[4 + lane], up_codes = up_row[4 + lane];
        const float lo = input[first], hi = input[first + 8];
        gate = fmaf(gate_scale * decode_fp4<true>(gate_codes & 15), lo, gate);
        gate = fmaf(gate_scale * decode_fp4<true>(gate_codes >> 4), hi, gate);
        up = fmaf(up_scale * decode_fp4<true>(up_codes & 15), lo, up);
        up = fmaf(up_scale * decode_fp4<true>(up_codes >> 4), hi, up);
        gate_row += bytes_per_block;
        up_row += bytes_per_block;
        input += values_per_block;
    }
    for (int shift = wave / 2; shift; shift /= 2) {
        gate += __shfl_down(gate, shift, wave);
        up += __shfl_down(up, shift, wave);
    }
    if (lane == 0) {
        const float scale = scales ? scales[route] : 1.0f;
        gate *= scale;
        up *= scale;
        // Same operation order as inkling2_split_activation, after outer scaling.
        const float e = expf(-fabsf(gate));
        const float sigmoid = (gate >= 0.0f ? 1.0f : e) / (1.0f + e);
        out[index] = (gate_cap * tanhf(gate / gate_cap) * sigmoid) * (up_cap * tanhf(up / up_cap));
    }
}

template<bool shared_input, int active_routes, int outputs>
__device__ __forceinline__ void selected_tile_f32(
        const float* x, const uint8_t* weights, float* out, const int32_t* records, const float* scales,
        int routes, int experts, int in_features, int out_features, int routes_per_input) {
    const int row = outputs * (blockIdx.x * waves_per_block + threadIdx.x / wave);
    if (row >= out_features) return;
    const int32_t* tile = records + blockIdx.y * (route_tile + 1);
    const int expert = tile[0], first_route = tile[1];
    if (expert < 0 || expert >= experts || first_route < 0 || first_route >= routes) return;
    const int blocks = in_features / values_per_block;
    const size_t weight_row = static_cast<size_t>(expert) * out_features + row;
    const uint8_t* packed = weights + weight_row * blocks * bytes_per_block;
    const size_t row_bytes = static_cast<size_t>(blocks) * bytes_per_block;
    const int lane = threadIdx.x % wave;
    const int group = lane / 8;
    const int first = group * 16 + lane % 8;
    const float* inputs[active_routes];
    float sum[outputs][active_routes] = {};
    int route[active_routes];
    #pragma unroll
    for (int t = 0; t < active_routes; ++t) {
        route[t] = tile[t + 1];
        const bool valid = route[t] >= 0 && route[t] < routes;
        int input_row = valid ? route[t] : first_route;
        if constexpr (shared_input) input_row /= routes_per_input;
        inputs[t] = x + static_cast<size_t>(input_row) * in_features + first;
    }
    // Expose independent loads from successive blocks without reordering the dot products.
    #pragma unroll 4
    for (int b = 0; b < blocks; ++b) {
        float low[outputs], high[outputs];
        #pragma unroll
        for (int r = 0; r < outputs; ++r) {
            const auto* block = packed + r * row_bytes;
            const float scale = decode_scale(block[group]);
            const unsigned codes = block[4 + lane];
            low[r] = scale * decode_fp4<true>(codes & 15);
            high[r] = scale * decode_fp4<true>(codes >> 4);
        }
        #pragma unroll
        for (int t = 0; t < active_routes; ++t) {
            const float a = inputs[t][0], b = inputs[t][8];
            #pragma unroll
            for (int r = 0; r < outputs; ++r) {
                sum[r][t] = fmaf(low[r], a, sum[r][t]);
                sum[r][t] = fmaf(high[r], b, sum[r][t]);
            }
            inputs[t] += values_per_block;
        }
        packed += bytes_per_block;
    }
    #pragma unroll
    for (int t = 0; t < active_routes; ++t) {
        #pragma unroll
        for (int r = 0; r < outputs; ++r) {
            float value = sum[r][t];
            for (int shift = wave / 2; shift; shift /= 2) value += __shfl_down(value, shift, wave);
            if (lane == 0 && route[t] >= 0 && route[t] < routes) {
                out[static_cast<size_t>(route[t]) * out_features + row + r] = value * (scales ? scales[route[t]] : 1.0f);
            }
        }
    }
}

template<bool shared_input, int outputs>
__global__ __launch_bounds__(wave * waves_per_block) void gguf_nvfp4_selected_tile4_f32_kernel(
        const float* x, const uint8_t* weights, float* out, const int32_t* records, const float* scales,
        int routes, int experts, int in_features, int out_features, int routes_per_input) {
    // Skip trailing padded routes; interior holes still use the per-route validity check.
    const auto* tile = records + blockIdx.y * (route_tile + 1);
    if (tile[4] >= 0) {
        selected_tile_f32<shared_input, 4, outputs>(x, weights, out, records, scales, routes, experts,
                                                    in_features, out_features, routes_per_input);
    } else if (tile[3] >= 0) {
        selected_tile_f32<shared_input, 3, outputs>(x, weights, out, records, scales, routes, experts,
                                                    in_features, out_features, routes_per_input);
    } else if (tile[2] >= 0) {
        selected_tile_f32<shared_input, 2, outputs>(x, weights, out, records, scales, routes, experts,
                                                    in_features, out_features, routes_per_input);
    } else {
        selected_tile_f32<shared_input, 1, outputs>(x, weights, out, records, scales, routes, experts,
                                                    in_features, out_features, routes_per_input);
    }
}

template<bool selected, bool register_fp4 = false>
int launch(const float * x, const uint8_t * weights, float * out, int batch, int in_features, int out_features,
           float outer_scale, hipStream_t stream, const int32_t * ids, const float * scales, int experts) {
    if (!x || !weights || !out || batch <= 0 || in_features <= 0 || in_features % values_per_block
            || out_features <= 0 || (selected && (!ids || experts <= 0))) {
        return hipErrorInvalidValue;
    }
    const size_t output_values = static_cast<size_t>(batch) * out_features;
    const size_t blocks = (output_values + waves_per_block - 1) / waves_per_block;
    if (blocks > INT32_MAX) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL((gguf_nvfp4_gemv_f32_kernel<selected, register_fp4>), dim3(blocks), dim3(wave * waves_per_block),
                       0, stream, x, weights, out, in_features, out_features, output_values, outer_scale,
                       ids, scales, experts);
    return hipGetLastError();
}
template<bool shared_input>
int launch_tile4(const float* x, const uint8_t* weights, float* out, const int32_t* tiles, const float* scales,
                 int tile_count, int routes, int experts, int in_features, int out_features,
                 int routes_per_input, hipStream_t stream) {
    if (!x || !weights || !out || !tiles || tile_count <= 0 || tile_count > 65535 || routes <= 0 || experts <= 0 ||
            in_features <= 0 || in_features % values_per_block || out_features <= 0 ||
            routes_per_input <= 0 || routes % routes_per_input) return hipErrorInvalidValue;
    // Reuse activation loads only across complete output groups on wide matrices.
    if constexpr (!shared_input) {
        if (out_features >= 2048 && out_features % (8 * waves_per_block) == 0) {
            const dim3 grid(out_features / (8 * waves_per_block), tile_count);
            hipLaunchKernelGGL((gguf_nvfp4_selected_tile4_f32_kernel<false, 8>), grid, dim3(wave * waves_per_block),
                               0, stream, x, weights, out, tiles, scales, routes, experts, in_features, out_features,
                               routes_per_input);
            return hipGetLastError();
        }
    }
    if (out_features >= 2048 && out_features % (4 * waves_per_block) == 0) {
        const dim3 grid(out_features / (4 * waves_per_block), tile_count);
        hipLaunchKernelGGL((gguf_nvfp4_selected_tile4_f32_kernel<shared_input, 4>), grid, dim3(wave * waves_per_block),
                           0, stream, x, weights, out, tiles, scales, routes, experts, in_features, out_features,
                           routes_per_input);
    } else if (out_features >= 2048 && out_features % (2 * waves_per_block) == 0) {
        const dim3 grid(out_features / (2 * waves_per_block), tile_count);
        hipLaunchKernelGGL((gguf_nvfp4_selected_tile4_f32_kernel<shared_input, 2>), grid, dim3(wave * waves_per_block),
                           0, stream, x, weights, out, tiles, scales, routes, experts, in_features, out_features,
                           routes_per_input);
    } else {
        const dim3 grid(1 + (out_features - 1) / waves_per_block, tile_count);
        hipLaunchKernelGGL((gguf_nvfp4_selected_tile4_f32_kernel<shared_input, 1>), grid, dim3(wave * waves_per_block),
                           0, stream, x, weights, out, tiles, scales, routes, experts, in_features, out_features,
                           routes_per_input);
    }
    return hipGetLastError();
}
template<bool register_fp4>
int launch_shared_selected(const float * x, const uint8_t * weights, float * out, const int32_t * ids,
                           const float * scales, int routes, int experts, int in_features, int out_features,
                           int routes_per_input, hipStream_t stream) {
    if (!x || !weights || !out || !ids || routes <= 0 || experts <= 0 || in_features <= 0
            || in_features % values_per_block || out_features <= 0 || routes_per_input <= 0
            || routes % routes_per_input) {
        return hipErrorInvalidValue;
    }
    const size_t output_values = static_cast<size_t>(routes) * out_features;
    const size_t blocks = (output_values + waves_per_block - 1) / waves_per_block;
    if (blocks > INT32_MAX) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL((gguf_nvfp4_selected_shared_f32_kernel<register_fp4>), dim3(blocks),
                       dim3(wave * waves_per_block), 0, stream, x, weights, out, routes, experts, in_features,
                       out_features, routes_per_input, ids, scales);
    return hipGetLastError();
}
// One wave per route, one block per output. Keep the selected projection's
// reduction order and the separate rounding of each weighted contribution.
__global__ __launch_bounds__(8 * wave) void gguf_nvfp4_top8_down_mix_kernel(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids,
        const float* scales, const float* mix, int experts) {
    constexpr int inputs = 1152, outputs = 2304, blocks = inputs / values_per_block;
    const int route = threadIdx.x / wave, lane = threadIdx.x % wave;
    const int group = lane / 8, first = group * 16 + lane % 8;
    const int expert = ids[route];
    float sum = 0.0f;
    if (expert >= 0 && expert < experts) {
        const size_t row = static_cast<size_t>(expert) * outputs + blockIdx.x;
        const auto* packed = weights + row * blocks * bytes_per_block;
        const float* input = x + route * inputs + first;
        #pragma unroll 3
        for (int b = 0; b < blocks; ++b) {
            const float scale = decode_scale(packed[group]);
            const unsigned codes = packed[4 + lane];
            sum = fmaf(scale * decode_fp4<true>(codes & 15), input[0], sum);
            sum = fmaf(scale * decode_fp4<true>(codes >> 4), input[8], sum);
            packed += bytes_per_block;
            input += values_per_block;
        }
        for (int shift = wave / 2; shift; shift /= 2) sum += __shfl_down(sum, shift, wave);
        if (scales) sum *= scales[route];
    }
    __shared__ float parts[8];
    if (lane == 0) parts[route] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma clang fp contract(off)
        float total = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) total += parts[j] * mix[j];
        out[blockIdx.x] = total;
    }
}

// gfx1151 decode variants: same per-column arithmetic and reduction as the
// parent kernels, with four-way loop unrolling for memory-level parallelism.
// The SITU variant uses two waves per block and reads each route's input row
// once per wave; the down-mix variant pairs two adjacent outputs per wave to
// share the input loads across both columns.
__global__ __launch_bounds__(2 * wave) void gguf_nvfp4_selected_shared_situ_wave2_unroll4_f32_kernel(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids, const float* scales,
        int routes, int experts, int in_features, int width, int routes_per_input, float gate_cap, float up_cap) {
    const int route = blockIdx.y;
    const int wave_id = threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const int column = blockIdx.x * 2 + wave_id;
    if (column >= width) return;
    const int expert = ids[route];
    const size_t index = static_cast<size_t>(route) * width + column;
    if (expert < 0 || expert >= experts) {
        if (lane == 0) out[index] = 0.0f;
        return;
    }
    const int blocks = in_features / values_per_block;
    const size_t stride = static_cast<size_t>(blocks) * bytes_per_block;
    const uint8_t* gate_row = weights + (static_cast<size_t>(expert) * 2 * width + column) * stride;
    const uint8_t* up_row = gate_row + static_cast<size_t>(width) * stride;
    const float* input = x + static_cast<size_t>(route / routes_per_input) * in_features;
    const int group = lane / 8;
    const int first = group * 16 + lane % 8;
    float gate = 0.0f, up = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < blocks; ++b) {
        const float gate_scale = decode_scale(gate_row[group]);
        const float up_scale = decode_scale(up_row[group]);
        const unsigned gate_codes = gate_row[4 + lane], up_codes = up_row[4 + lane];
        const float lo = input[first], hi = input[first + 8];
        gate = fmaf(gate_scale * decode_fp4<true>(gate_codes & 15), lo, gate);
        gate = fmaf(gate_scale * decode_fp4<true>(gate_codes >> 4), hi, gate);
        up = fmaf(up_scale * decode_fp4<true>(up_codes & 15), lo, up);
        up = fmaf(up_scale * decode_fp4<true>(up_codes >> 4), hi, up);
        gate_row += bytes_per_block;
        up_row += bytes_per_block;
        input += values_per_block;
    }
    for (int shift = wave / 2; shift; shift /= 2) {
        gate += __shfl_down(gate, shift, wave);
        up += __shfl_down(up, shift, wave);
    }
    if (lane == 0) {
        const float scale = scales ? scales[route] : 1.0f;
        gate *= scale;
        up *= scale;
        const float e = expf(-fabsf(gate));
        const float sigmoid = (gate >= 0.0f ? 1.0f : e) / (1.0f + e);
        out[index] = (gate_cap * tanhf(gate / gate_cap) * sigmoid) * (up_cap * tanhf(up / up_cap));
    }
}

__global__ __launch_bounds__(8 * wave, 2) void gguf_nvfp4_top8_down_mix_outs2_unroll6_f32_kernel(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids,
        const float* scales, const float* mix, int experts) {
    constexpr int inputs = 1152, outputs = 2304, blocks = inputs / values_per_block;
    const int route = threadIdx.x / wave, lane = threadIdx.x % wave;
    const int group = lane / 8, first = group * 16 + lane % 8;
    const int col_base = blockIdx.x * 2;
    const int expert = ids[route];
    float sum0 = 0.0f, sum1 = 0.0f;
    if (expert >= 0 && expert < experts) {
        const size_t row = static_cast<size_t>(expert) * outputs + col_base;
        const uint8_t* packed0 = weights + row * blocks * bytes_per_block;
        const uint8_t* packed1 = packed0 + blocks * bytes_per_block;
        const float* input = x + route * inputs + first;
        #pragma unroll 6
        for (int b = 0; b < blocks; ++b) {
            const float lo = input[0], hi = input[8];
            const float scale0 = decode_scale(packed0[group]);
            const float scale1 = decode_scale(packed1[group]);
            const unsigned codes0 = packed0[4 + lane], codes1 = packed1[4 + lane];
            sum0 = fmaf(scale0 * decode_fp4<true>(codes0 & 15), lo, sum0);
            sum0 = fmaf(scale0 * decode_fp4<true>(codes0 >> 4), hi, sum0);
            sum1 = fmaf(scale1 * decode_fp4<true>(codes1 & 15), lo, sum1);
            sum1 = fmaf(scale1 * decode_fp4<true>(codes1 >> 4), hi, sum1);
            packed0 += bytes_per_block;
            packed1 += bytes_per_block;
            input += values_per_block;
        }
        for (int shift = wave / 2; shift; shift /= 2) {
            sum0 += __shfl_down(sum0, shift, wave);
            sum1 += __shfl_down(sum1, shift, wave);
        }
        if (scales) {
            sum0 *= scales[route];
            sum1 *= scales[route];
        }
    }
    __shared__ float parts0[8], parts1[8];
    if (lane == 0) {
        parts0[route] = sum0;
        parts1[route] = sum1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma clang fp contract(off)
        float total0 = 0.0f, total1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            total0 += parts0[j] * mix[j];
            total1 += parts1[j] * mix[j];
        }
        out[col_base] = total0;
        out[col_base + 1] = total1;
    }
}
}  // namespace

extern "C" int hipengine_gguf_nvfp4_selected_shared_situ_wave2_unroll4_f32_f32_out(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids, const float* scales,
        int routes, int experts, int in_features, int width, int routes_per_input,
        float gate_cap, float up_cap, hipStream_t stream) {
    if (!x || !weights || !out || !ids || routes <= 0 || routes > 65535 || experts <= 0 || in_features <= 0 ||
        in_features % values_per_block || width <= 0 || routes_per_input <= 0 || routes % routes_per_input ||
        !(gate_cap > 0.0f) || !(up_cap > 0.0f)) return hipErrorInvalidValue;
    const size_t blocks = (static_cast<size_t>(width) + 1) / 2;
    if (blocks > INT32_MAX) return hipErrorInvalidValue;
    hipLaunchKernelGGL(gguf_nvfp4_selected_shared_situ_wave2_unroll4_f32_kernel, dim3(blocks, routes),
                       dim3(2 * wave), 0, stream, x, weights, out, ids, scales, routes, experts, in_features,
                       width, routes_per_input, gate_cap, up_cap);
    return hipGetLastError();
}

extern "C" int hipengine_gguf_nvfp4_selected_top8_down_mix_outs2_unroll6_f32_f32_out(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids,
        const float* scales, const float* mix, int experts, hipStream_t stream) {
    if (!x || !weights || !out || !ids || !mix || experts <= 0) return hipErrorInvalidValue;
    hipLaunchKernelGGL(gguf_nvfp4_top8_down_mix_outs2_unroll6_f32_kernel, dim3(1152), dim3(8 * wave), 0, stream,
                       x, weights, out, ids, scales, mix, experts);
    return hipGetLastError();
}

extern "C" int hipengine_gguf_nvfp4_selected_top8_down_mix_f32_f32_out(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids,
        const float* scales, const float* mix, int experts, hipStream_t stream) {
    if (!x || !weights || !out || !ids || !mix || experts <= 0) return hipErrorInvalidValue;
    hipLaunchKernelGGL(gguf_nvfp4_top8_down_mix_kernel, dim3(2304), dim3(8 * wave), 0, stream,
                       x, weights, out, ids, scales, mix, experts);
    return hipGetLastError();
}

extern "C" int hipengine_gguf_nvfp4_gemv_f32_f32_out(
        const float * x, const uint8_t * weights, float * out, int batch,
        int in_features, int out_features, float outer_scale, hipStream_t stream) {
    return launch<false>(x, weights, out, batch, in_features, out_features, outer_scale, stream, nullptr, nullptr, 0);
}

extern "C" int hipengine_gguf_nvfp4_selected_f32_f32_out(
        const float * x, const uint8_t * weights, float * out, const int32_t * ids, const float * scales,
        int batch, int experts, int in_features, int out_features, hipStream_t stream) {
    return launch<true>(x, weights, out, batch, in_features, out_features, 1.0f, stream, ids, scales, experts);
}

extern "C" int hipengine_gguf_nvfp4_selected_register_fp4_f32_f32_out(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids, const float* scales,
        int batch, int experts, int in_features, int out_features, hipStream_t stream) {
    return launch<true, true>(x, weights, out, batch, in_features, out_features, 1.0f, stream, ids, scales, experts);
}

extern "C" int hipengine_gguf_nvfp4_selected_shared_f32_f32_out(
        const float * x, const uint8_t * weights, float * out, const int32_t * ids, const float * scales,
        int routes, int experts, int in_features, int out_features, int routes_per_input, hipStream_t stream) {
    return launch_shared_selected<false>(x, weights, out, ids, scales, routes, experts, in_features, out_features,
                                         routes_per_input, stream);
}

extern "C" int hipengine_gguf_nvfp4_selected_shared_register_fp4_f32_f32_out(
        const float * x, const uint8_t * weights, float * out, const int32_t * ids, const float * scales,
        int routes, int experts, int in_features, int out_features, int routes_per_input, hipStream_t stream) {
    return launch_shared_selected<true>(x, weights, out, ids, scales, routes, experts, in_features, out_features,
                                        routes_per_input, stream);
}

extern "C" int hipengine_gguf_nvfp4_selected_shared_situ_f32_f32_out(
        const float* x, const uint8_t* weights, float* out, const int32_t* ids, const float* scales,
        int routes, int experts, int in_features, int width, int routes_per_input,
        float gate_cap, float up_cap, hipStream_t stream) {
    if (!x || !weights || !out || !ids || routes <= 0 || routes > 65535 || experts <= 0 || in_features <= 0 ||
        in_features % values_per_block || width <= 0 || routes_per_input <= 0 || routes % routes_per_input ||
        !(gate_cap > 0.0f) || !(up_cap > 0.0f)) return hipErrorInvalidValue;
    const size_t blocks = (static_cast<size_t>(routes) * width + waves_per_block - 1) / waves_per_block;
    if (blocks > INT32_MAX) return hipErrorInvalidValue;
    hipLaunchKernelGGL(gguf_nvfp4_selected_shared_situ_f32_kernel, dim3(blocks), dim3(wave * waves_per_block), 0,
                       stream, x, weights, out, ids, scales, routes, experts, in_features, width, routes_per_input,
                       gate_cap, up_cap);
    return hipGetLastError();
}

extern "C" int hipengine_gguf_nvfp4_selected_tile4_f32_f32_out(
        const float* x, const uint8_t* weights, float* out, const int32_t* tiles, const float* scales,
        int tile_count, int routes, int experts, int in_features, int out_features, hipStream_t stream) {
    return launch_tile4<false>(x, weights, out, tiles, scales, tile_count, routes, experts, in_features,
                              out_features, 1, stream);
}

extern "C" int hipengine_gguf_nvfp4_selected_tile4_shared_input_f32_f32_out(
        const float* x, const uint8_t* weights, float* out, const int32_t* tiles, const float* scales,
        int tile_count, int routes, int experts, int in_features, int out_features, int routes_per_input,
        hipStream_t stream) {
    return launch_tile4<true>(x, weights, out, tiles, scales, tile_count, routes, experts, in_features,
                             out_features, routes_per_input, stream);
}
