"""Exercise the raw drafter ABI on non-padded blocks and guard the output tail."""
from contextlib import ExitStack

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.loom import find_loom_compiler
from hipengine.core.memory import copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant.loom_draft import prepare
from hipengine.quant.gguf import dequantize_gguf_data
from hipengine.speculative.dflash2_native import _from_bf16_bits, _quantize_q8_0_raw, _to_bf16_bits


def test_raw_draft(hip_test_target_arch):
    if hip_test_target_arch != 'gfx1100' or not find_loom_compiler():
        pytest.skip('requires gfx1100 and loom-compile')
    rt = get_hip_runtime()
    rng = np.random.default_rng(173)
    with ExitStack() as stack:
        def upload(a):
            buf = malloc(a.nbytes, runtime=rt)
            stack.callback(free, buf, runtime=rt)
            copy_host_array_to_device(buf, a, runtime=rt)
            return buf.ptr

        op, library = prepare(rt)
        stack.callback(library.close)
        for rows, k, n in [(1, 128, 16), (4, 512, 128), (7, 2048, 256), (8, 6144, 128)]:
            x = _to_bf16_bits(rng.normal(size=(rows, k)))
            w = _quantize_q8_0_raw(rng.normal(size=(n, k)))
            y = np.full((rows + 1, n), 65535, np.uint16)
            out = upload(y)
            op(upload(x), upload(w), out, rows, k, n, library=library,
               epoch=upload(np.array([rows, 1, rows], np.int32)))
            rt.memcpy(host_array_ptr(y), out, y.nbytes, 2)
            assert (y[-1] == 65535).all()
            ref = _from_bf16_bits(x).astype('d') @ dequantize_gguf_data(w, 8).reshape(n, k).T
            assert np.linalg.norm(_from_bf16_bits(y[:-1]) - ref) / np.linalg.norm(ref) <= .008
