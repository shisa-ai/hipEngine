"""Compare dense Q8_0 prefill pipelines on real Hy4 projection inputs."""
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

import numpy as np

from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as q8
from hipengine.quant.gguf import GGMLQuantizationType as Q
import dense_q8_mmq_screen as replay


ARMS = {
    'parent': q8.gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out,
    'checked': q8.gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out,
    'rows8': q8.gguf_q8_0_gemv_coltile4_rowbatch8_pipelined_f32_f32_out,
}


def screen(w, name, x, original, library):
    ptr, shape, codec, _ = w._device[name]
    n, k = shape
    assert codec == Q.Q8_0 and x.shape == (32, k) and x.dtype == np.float32
    assert q8.q8_0_coltile_checked_int32_admissible(32, k, n)
    assert w._dense_launch(codec, 32, k, n) is ARMS['parent']
    assert x.size <= w._max_input and 32 * n <= w._max_output
    x = np.ascontiguousarray(x)
    outputs = {arm: np.empty((32, n), dtype=np.float32) for arm in ARMS}
    rt = w.runtime

    def run(arm):
        y = outputs[arm]
        rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
        ARMS[arm](w._input, ptr, w._output, 32, k, n, library=library, runtime=rt)
        rt.memcpy(y.ctypes.data, w._output, y.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return y

    control = original(w, name, x)
    assert np.isfinite(control).all()
    gold = control.astype(np.float64)
    norm = max(np.linalg.norm(gold.ravel()), 1e-20)
    expected = {}
    error = {}
    for arm in ARMS:
        y = run(arm)
        assert np.isfinite(y).all()
        difference = y.astype(np.float64) - gold
        bits = expected[arm] = y.view('u4').copy()
        exact = np.array_equal(bits, control.view('u4'))
        if arm in ('parent', 'checked'):
            assert exact, (name, arm)
        error[arm] = dict(exact=bool(exact), max_abs=float(np.abs(difference).max()),
                          relative_l2=float(np.linalg.norm(difference.ravel()) / norm),
                          output_sha256=sha256(bits.tobytes()).hexdigest())

    names = tuple(ARMS)
    samples = {arm: [] for arm in names}
    for i in range(12):
        shift = (i // 2) % len(names)
        order = names[shift:] + names[:shift]
        for arm in order if i % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            y = run(arm)
            samples[arm].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(y.view('u4'), expected[arm])
    return control, dict(matrix=name, shape=shape, rows=32, operand_sha256=sha256(x.tobytes()).hexdigest(),
                         errors=error, samples_ns=samples,
                         speedup={arm: median(samples['parent']) / median(samples[arm]) for arm in names[1:]})


if __name__ == '__main__':
    replay.main(screen_projection=screen, build_library=q8.build_gguf_k_gemv)
