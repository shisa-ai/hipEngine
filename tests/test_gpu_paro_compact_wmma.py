"""Compare compact PARO projections to independent unpacked float64 products."""
import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, malloc
from hipengine.kernels.hip_gfx1100.wmma import paro_awq_wmma as wmma


@pytest.mark.parametrize('width,group', [(512, 128), (2048, 128), (256, 64), (512, 256)])
@pytest.mark.parametrize('dual,equal', [(True, False), (True, True), (False, False), (False, True)])
def test_compact_projection(hip_test_target_arch, width, group, dual, equal):
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.core.hip import get_hip_runtime

    with hip_target_arch_environment(hip_test_target_arch):
        library = wmma.build_paro_awq_wmma(load=True)
    rt = get_hip_runtime()
    rng = np.random.default_rng(211 + width)
    # An odd starting tile, empty expert, partial pair and unpaired tail.
    starts = np.array([0, 1, 1, 18, 83], np.int64)
    padded = np.array([0, 16, 16, 48, 128], np.int64)
    tiles = np.array([0, 2, 2, 3, 3, 3, 3, 3, -1], np.int64)
    x = rng.normal(0, .3, (starts[-1], width)).astype(np.float16)
    buffers = []

    def upload(a):
        buf = malloc(a.nbytes, runtime=rt)
        buffers.append(buf)
        copy_host_to_device(buf, a.ctypes.data, a.nbytes, runtime=rt)
        return buf.ptr

    def unpack(a):
        shifts = np.array([0, 16, 4, 20, 8, 24, 12, 28], np.uint32)
        return ((a[..., None] >> shifts) & 15).reshape(*a.shape[:-1], -1).astype(np.float64)

    try:
        args = [upload(a) for a in (x, starts, padded, tiles)]
        packs = [8, 8 if equal else 6] if dual else [8 if equal else 5]
        refs = []
        for pack in packs:
            w = rng.integers(2**32, size=(4, pack, width), dtype=np.uint32)
            z = rng.integers(2**32, size=(4, width // group, pack), dtype=np.uint32)
            scales = rng.uniform(.01, .1, (4, width // group, pack * 8)).astype(np.float16)
            args.extend(upload(a) for a in (w, z, scales))
            weights = (unpack(w.transpose(0, 2, 1)) - unpack(z).repeat(group, axis=1)) * scales.repeat(group, axis=1)
            refs.append(np.concatenate([x[a:b] @ weights[e] for e, (a, b) in enumerate(zip(starts[:-1], starts[1:]))]))
        ref = np.concatenate(refs, axis=1)
        out = np.full(ref.shape, np.nan, np.float16)
        launch = (wmma.gemm_awq_selected_dual_pack8_wmma_compact_fp16 if dual
                  else wmma.gemm_awq_selected_pack8_wmma_compact_fp16)
        launch(*args, upload(out), len(x), width, *packs, 4, group, len(tiles) * 16, library=library, runtime=rt)
        copy_device_to_host(out.ctypes.data, buffers[-1], out.nbytes, runtime=rt)
        assert np.isfinite(out).all()
        assert np.linalg.norm(out - ref) / np.linalg.norm(ref) <= 2e-3
    finally:
        for buf in buffers:
            free(buf, runtime=rt)
