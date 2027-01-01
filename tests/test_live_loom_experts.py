"""Check complete route coverage and sampled projections against float64."""
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant.loom_experts import LoomExperts, PADDED_FFN, PADDED_HIDDEN, TASK_BYTES, VARIANT
from hipengine.kernels.registry import resolve
from hipengine.loading.gguf import GGUFReader
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.quant.gguf import dequantize_gguf_data


@pytest.mark.parametrize('layer,rows,g,d', [(0, 17, 4, 5), (0, 128, 4, 5), (16, 513, 4, 6), (24, 4096, 5, 6)])
def test_loom_experts(loom_backend, layer, rows, g, d):
    package = os.getenv('LOOM_QWEN4_PACKAGE')
    if not package:
        pytest.skip('requires LOOM_QWEN4_PACKAGE')
    reader = GGUFReader(next((Path(package) / 'parameter').glob('*UD-Q4_K_XL-00001*.gguf')))
    rt = get_hip_runtime()
    rng = np.random.default_rng(412)
    count = rows * 8
    ids = np.array([rng.choice(256, 8, replace=False) for _ in range(rows)], np.int64).ravel()
    x = float_array_to_bf16_bits(rng.normal(0, .3, (rows, 2048)).astype('f'))
    weights = [np.ascontiguousarray(reader.tensor_data(f'blk.{layer}.ffn_{part}_exps.weight'))
               for part in ('gate', 'up', 'down')]
    with ExitStack() as stack:
        def device(data):
            size = data if isinstance(data, int) else data.nbytes
            buf = malloc(size, runtime=rt)
            stack.callback(free, buf, runtime=rt)
            if isinstance(data, int):
                rt.memset(buf.ptr, 255, size)
            else:
                copy_host_array_to_device(buf, data, runtime=rt)
            return buf.ptr

        def read(ptr, shape, dtype):
            a = np.empty(shape, dtype)
            rt.memcpy(host_array_ptr(a), ptr, a.nbytes, 2)
            return a

        lib = LoomExperts(backend=loom_backend, runtime=rt)
        stack.callback(lib.close)
        op = resolve(backend=lib.backend, layer='moe_routed', quant=f'gguf_q{g}_k+gguf_q{d}_k', variant=VARIANT)
        tasks, mid, out = device(TASK_BYTES), device(count * 512 * 2), device(count * 2048 * 2)
        dx = device(x)
        routes, matrices = device(ids), [*map(device, weights)]
        op(dx, routes, tasks, *matrices, mid, out, rows, library=lib)
        # Preconversion must not overwrite the input used by other projections.
        np.testing.assert_array_equal(read(dx, x.shape, 'u2'), x)
        records = read(tasks, TASK_BYTES // 4, 'i4')
        assert 0 < records[0] <= 512
        lanes = []
        for rec in records[1:].reshape(-1, 130)[:records[0]]:
            assert 0 < rec[1] <= 128
            indices = rec[2:2 + rec[1]]
            assert np.all(ids[indices] == rec[0])
            lanes.extend(indices)
        np.testing.assert_array_equal(np.sort(lanes), np.arange(count))
        h = read(mid, (count, 512), 'f2')
        y = (read(out, (count, 2048), 'u2').astype('u4') << 16).view('f')
        assert np.isfinite(h).all() and np.isfinite(y).all()
        # The set for padded FP16 rows has the same bits and leaves the padding alone.
        padded = LoomExperts(backend=loom_backend, runtime=rt, padded=True)
        stack.callback(padded.close)
        half = np.zeros((rows, PADDED_HIDDEN), 'f2')
        half[:, :2048] = (x.astype('u4') << 16).view('f')
        wide_mid, wide_out = device(count * PADDED_FFN * 2), device(count * PADDED_HIDDEN * 2)
        op(device(half), routes, tasks, *matrices, wide_mid, wide_out, rows, library=padded)
        for ptr, width, stride, packed in ((wide_mid, 512, PADDED_FFN, h.view('u2')), (wide_out, 2048, PADDED_HIDDEN, read(out, (count, 2048), 'u2'))):
            spread = read(ptr, (count, stride), 'u2')
            np.testing.assert_array_equal(spread[:, :width], packed)
            assert (spread[:, width:] == 0xffff).all()
        pick = np.unique(np.r_[0, count - 1, rng.choice(count, 32)])

        def project(w, q, a):
            matrix = dequantize_gguf_data(w[ids[pick]], q + 8).reshape(len(pick), -1, a.shape[1])
            return np.einsum('bij,bj->bi', matrix, a, dtype='d')

        a = (x[pick // 8].astype('u4') << 16).view('f')
        gate, up = (project(w, g, a) for w in weights[:2])
        expected = gate / (1 + np.exp(-gate)) * up
        for actual, ref in [(h[pick], expected), (y[pick], project(weights[2], d, h[pick]))]:
            assert np.linalg.norm(actual - ref) / np.linalg.norm(ref) <= .008
