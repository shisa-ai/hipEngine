/* Diagnostic FP32 pointwise passes; NumPy supplies exp between the two. */
#include <math.h>
#include <stddef.h>

void hy4_activation_prepare(size_t n, float limit, const float *restrict gate,
                            float *restrict out, float *restrict exponent) {
    for (size_t i = 0; i < n; ++i) {
        const float g = gate[i] > limit ? limit : gate[i];
        out[i] = g;
        exponent[i] = -fabsf(g);
    }
}

void hy4_activation_finish(size_t n, float limit, const float *restrict up,
                           const float *restrict exponent, float *restrict out) {
    for (size_t i = 0; i < n; ++i) {
        const float g = out[i], z = exponent[i];
        const float low = up[i] < -limit ? -limit : up[i];
        const float u = low > limit ? limit : low;
        const float sigmoid = (g >= 0.0f ? 1.0f : z) / (1.0f + z);
        out[i] = (g * sigmoid) * u;
    }
}
