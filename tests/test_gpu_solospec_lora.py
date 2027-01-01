"""SoloSpec LoRA kernels against FP64 on the prepared INT8 activations."""
from contextlib import ExitStack

import numpy as np
import pytest


def _f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize('block,first,rows,hidden,rank,outputs', [
    (16, 5, 11, 6656, 64, (4096, 256, 256)),
    (16, 5, 11, 4096, 64, (6656,)),
    (16, 0, 16, 512, 8, (300, 33, 1)),
    (9, 8, 1, 256, 3, (7,)),
])
def test_lora_delta_matches_fp64_on_draft_rows_only(hip_test_target_arch, block, first, rows, hidden, rank, outputs):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import prepare, workspace_bytes
    from hipengine.kernels.hip_gfx1100.speculative import solospec  # noqa: F401
    from hipengine.kernels.registry import resolve
    from hipengine.loading.materialize import float_array_to_bf16_bits

    backend = f'hip_{hip_test_target_arch}'
    down = resolve(backend=backend, layer='solospec_lora_down', quant='group_int8', variant='fp16_factors')
    up = resolve(backend=backend, layer='solospec_lora_up', quant='bf16', variant='fp16_factors')
    rng = np.random.default_rng(hidden + rows)
    n, scale = len(outputs), 2.0
    x = float_array_to_bf16_bits(rng.normal(0, 2, (block, hidden)).astype('f'))
    a = rng.normal(0, .02, (n * rank, hidden)).astype(np.float16)
    bs = [rng.normal(0, .02, (m, rank)).astype(np.float16) for m in outputs]
    ys = [float_array_to_bf16_bits(rng.normal(0, 1, (block, m)).astype('f')) for m in outputs]
    rt = get_hip_runtime()
    with ExitStack() as stack:
        def alloc(size):
            buf = malloc(size)
            stack.callback(free, buf)
            return buf

        def upload(values):
            buf = alloc(values.nbytes)
            copy_host_array_to_device(buf, np.ascontiguousarray(values))
            return buf

        def read(buf, dtype, shape):
            out = np.empty(shape, dtype)
            copy_device_to_host(out.ctypes.data, buf)
            return out

        work = alloc(workspace_bytes(block, hidden))
        prepare(upload(x).ptr, work.ptr, block, hidden)
        h = alloc(rows * n * rank * 4)
        down(work.ptr, upload(a).ptr, h.ptr, block_rows=block, first=first, rows=rows, hidden=hidden, rank=n * rank)
        y_dev = [upload(y) for y in ys]
        up(h.ptr, [(upload(b).ptr, y.ptr, m) for b, y, m in zip(bs, y_dev, outputs)],
           first=first, rows=rows, rank=rank, scale=scale)
        rt.device_synchronize()

        raw = read(work, np.uint8, workspace_bytes(block, hidden))
        groups = hidden // 256
        codes = raw[:block * hidden].view(np.int8).reshape(block, groups, 256).astype(np.float64)
        scales = raw[-block * groups * 4:].view(np.float32).reshape(block, groups, 1).astype(np.float64)
        seen = (codes * scales).reshape(block, hidden)[first:first + rows]
        want_h = seen @ a.astype(np.float64).T
        np.testing.assert_allclose(read(h, np.float32, want_h.shape), want_h, rtol=0,
                                   atol=2e-6 * np.abs(seen).max() * hidden ** .5)
        for i, (b, y, m) in enumerate(zip(bs, ys, outputs)):
            got = read(y_dev[i], np.uint16, y.shape)
            keep = np.r_[0:first, first + rows:block]
            np.testing.assert_array_equal(got[keep], y[keep])
            want = _f32(y[first:first + rows]).astype(np.float64) + scale * (
                want_h[:, i * rank:(i + 1) * rank] @ b.astype(np.float64).T)
            error = np.abs(_f32(got[first:first + rows]) - want)
            # BF16 output rounding plus one FP16 rounding of each rank value.
            slack = scale * 2 ** -11 * (np.abs(want_h[:, i * rank:(i + 1) * rank]) @ np.abs(b.astype(np.float64)).T)
            assert np.all(error <= np.abs(want) * 2 ** -8 + slack + 1e-5), error.max()


def test_drop_logit_touches_one_token_on_draft_rows(hip_test_target_arch):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, malloc
    from hipengine.kernels.hip_gfx1100.speculative.solospec import drop_logit

    logits = np.arange(6 * 50, dtype=np.uint16).reshape(6, 50)
    buf = malloc(logits.nbytes)
    try:
        copy_host_array_to_device(buf, logits)
        drop_logit(buf.ptr, 50, 7, first=2, rows=3)
        get_hip_runtime().device_synchronize()
        got = np.empty_like(logits)
        copy_device_to_host(got.ctypes.data, buf)
    finally:
        free(buf)
    logits[2:5, 7] = 0xFF80
    np.testing.assert_array_equal(got, logits)
