"""Direct HIP execution of externally supplied Qwen4 Loom source and GGUF."""
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.loom import find_loom_compiler
from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant.loom_q6 import LoomQ6Head
from hipengine.loading.gguf import GGUFReader
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.quant.gguf import dequantize_gguf_data


@pytest.mark.parametrize('bundled', [True, False])
def test_loom_q6_head(hip_test_target_arch, bundled):
    package = os.environ.get('LOOM_QWEN4_PACKAGE')
    if not package or not find_loom_compiler():
        pytest.skip('requires LOOM_QWEN4_PACKAGE and loom-compile')
    package = Path(package)
    reader = GGUFReader(next((package / 'parameter').glob('*UD-Q4_K_XL-00001*.gguf')))
    n, k = 248320, 2048
    w = np.ascontiguousarray(reader.tensor_data('output.weight')).reshape(n, 1680)
    x = float_array_to_bf16_bits(np.random.default_rng(321).normal(0, .2, (16, k)))
    xf = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    ref = np.empty((16, n), np.float64)
    for start in range(0, n, 4096):
        block = dequantize_gguf_data(w[start:start + 4096], 14).reshape(-1, k)
        ref[:, start:start + 4096] = xf @ block.astype(np.float64).T
    rt = get_hip_runtime()
    with ExitStack() as stack:
        def alloc(size):
            buf = malloc(size, runtime=rt)
            stack.callback(free, buf, runtime=rt)
            return buf

        dx, dw, dy = alloc(x.nbytes), alloc(w.nbytes), alloc(16 * n * 4)
        for buf, host in ((dx, x), (dw, w)):
            copy_host_array_to_device(buf, host, host.nbytes, runtime=rt)
        stream = rt.stream_create()
        stack.callback(rt.stream_destroy, stream)
        head = stack.enter_context(LoomQ6Head(None if bundled else package, arch=hip_test_target_arch, runtime=rt))
        for rows in (1, 2, 3, 4, 7, 15, 16):
            def launch():
                head.launch(dx.ptr, dw.ptr, dy.ptr, rows, stream=stream)

            def read(fn):
                rt.memset_async(dy.ptr, 255, 16 * n * 4, stream)
                fn()
                rt.stream_synchronize(stream)
                y = np.empty((16, n), np.float32)
                copy_device_to_host(host_array_ptr(y), dy, y.nbytes, runtime=rt)
                assert np.isnan(y[rows:]).all() and np.isfinite(y[:rows]).all()
                return y[:rows]

            output = read(launch)
            delta = output - ref[:rows]
            error = np.linalg.norm(delta) / np.linalg.norm(ref[:rows])
            print(rows, 'relative L2', error, 'max abs', np.abs(delta).max())
            assert error <= 8e-3
            rt.stream_begin_capture(stream)
            launch()
            graph = rt.stream_end_capture(stream)
            stack.callback(rt.graph_destroy, graph)
            executable = rt.graph_instantiate(graph)
            stack.callback(rt.graph_exec_destroy, executable)
            assert np.array_equal(read(lambda: rt.graph_launch(executable, stream)), output)
        for rows in (0, 17, 33, 4096):
            with pytest.raises(ValueError):
                head.launch(dx.ptr, dw.ptr, dy.ptr, rows, stream=stream)
