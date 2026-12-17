"""Bundled Loom matrix tile with native HIP conversions on the same stream."""
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.loom import find_loom_compiler
from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.backends import HIP_TARGET_ARCH_BACKEND
from hipengine.kernels.hip_gfx1100.quant.loom_q8 import LoomQ8, SHAPES, VARIANT
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.gguf import GGUFReader
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.quant.gguf import dequantize_gguf_data


def test_loom_dense(hip_test_target_arch):
    package = os.getenv('LOOM_QWEN4_PACKAGE')
    if not package or not find_loom_compiler():
        pytest.skip('requires LOOM_QWEN4_PACKAGE and loom-compile')
    package = Path(package)
    backend = HIP_TARGET_ARCH_BACKEND[hip_test_target_arch]
    key = dict(backend=backend, layer='linear', quant='gguf_q8_0', variant=VARIANT)
    assert is_registered(KernelKey(**key))
    launch = resolve(**key)
    reader = GGUFReader(next((package / 'parameter').glob('*UD-Q4_K_XL-00001*.gguf')))
    rng = np.random.default_rng(832)
    rt = get_hip_runtime()
    with ExitStack() as stack:
        def alloc(size):
            buf = malloc(size, runtime=rt)
            stack.callback(free, buf, runtime=rt)
            return buf

        stream = rt.stream_create()
        stack.callback(rt.stream_destroy, stream)
        op = LoomQ8(backend=backend, runtime=rt)
        stack.callback(op.close)
        dx, dw, dy = alloc(4096 * 4096 * 4), alloc(2048 * 8192 * 34 // 32), alloc(4097 * 8192 * 4)
        for k, n in SHAPES:
            name = 'ssm_out' if k == 4096 else 'attn_qkv_gate'
            w = reader.tensor_data(f'blk.0.{name}.weight').reshape(-1, k // 32 * 34)
            w = np.ascontiguousarray(w[-n:])
            copy_host_array_to_device(dw, w, w.nbytes, runtime=rt)
            pick = np.unique(np.r_[0, n - 1, np.arange(255, n, 256), rng.choice(n, 128)])
            ref_w = dequantize_gguf_data(w[pick], 8).reshape(-1, k).astype(np.float64)
            for rows in (1, 7, 33, 127, 128, 129, 511, 512, 513, 4095, 4096):
                def run():
                    launch(dx.ptr, dw.ptr, dy.ptr, rows, k, n, runtime=rt, stream=stream, library=op)

                rt.stream_begin_capture(stream)
                run()
                graph = rt.stream_end_capture(stream)
                stack.callback(rt.graph_destroy, graph)
                exe = rt.graph_instantiate(graph)
                stack.callback(rt.graph_exec_destroy, exe)
                for replay in (False, True):
                    x = rng.normal(0, .2, (rows, k)).astype(np.float32)
                    copy_host_array_to_device(dx, x, x.nbytes, runtime=rt)
                    y = np.empty((rows + 1, n), np.float32)
                    rt.memset_async(dy.ptr, 255, y.nbytes, stream)
                    if replay:
                        rt.graph_launch(exe, stream)
                    else:
                        run()
                    rt.stream_synchronize(stream)
                    copy_device_to_host(host_array_ptr(y), dy, y.nbytes, runtime=rt)
                    assert np.isnan(y[-1]).all() and np.isfinite(y[:-1]).all()
                    bf = float_array_to_bf16_bits(x)
                    ref = (bf.astype(np.uint32) << 16).view(np.float32).astype(np.float64) @ ref_w.T
                    delta = y[:-1, pick] - ref
                    error = np.linalg.norm(delta) / np.linalg.norm(ref)
                    print(k, n, rows, replay, 'relative L2', error, 'max abs', np.abs(delta).max())
                    assert error <= 8e-3
