"""Exercise the mapped MXFP4 path without a large checkpoint."""

import ctypes

import numpy as np
import pytest

from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint


@pytest.mark.parametrize('n', [31, 32, 33, 128])
def test_grouped_mxfp4_nibbles_and_tail(n):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.runtime.nemochonk_device import DeviceAllocator

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    runtime = get_hip_runtime()
    alloc = DeviceAllocator(runtime)

    def upload(a):
        ptr = alloc.alloc(a.nbytes)
        runtime.memcpy(ptr, a.ctypes.data, a.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    try:
        k = 128
        codes = (np.arange(n)[:, None] + np.arange(k)) % 16
        packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        strips = np.ascontiguousarray(packed.reshape(n, -1, 16).transpose(1, 0, 2))
        x = np.random.default_rng(42).integers(-2, 3, (2, k)).astype(np.float32)
        bits = (x.view(np.uint32) >> 16).astype(np.uint16)
        got = np.empty((2, n), np.float32)
        out = alloc.alloc(got.nbytes)
        NemochonkGlue(arch).mxfp4_grouped_accum(
            upload(bits), upload(strips), upload(np.full((k // 32, n), 127, np.uint8)),
            upload(np.zeros(2, np.int32)), upload(np.ones(2, np.float32)), out, 2, 1, k, n)
        runtime.memcpy(got.ctypes.data, out, got.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        mag = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], np.float64)
        expected = x.astype(np.float64) @ np.concatenate((mag, -mag))[codes].T
        np.testing.assert_array_equal(got, expected)
    finally:
        alloc.free_all()


def test_mapped_experts_match_resident(tmp_path, monkeypatch):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.loading.nemochonk import load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner, NemochonkDeviceWeights
    from hipengine.runtime.nemochonk_residency import ExpertResidency

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    path, _, _ = write_tiny_nemochonk_checkpoint(tmp_path / 'model', params=tiny_params(pattern='ME', num_experts=32))
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)

    def forward(spill, cached=False):
        weights = NemochonkDeviceWeights(spec, index, target_arch=arch)
        try:
            assert bool(weights.residency.cold) == spill
            if cached:
                assert weights.residency.caches
            else:
                weights.residency.caches.clear()
            runner = NemochonkDeviceRunner(spec, weights, context_length=128)
            try:
                results = []
                for rows, start in ((1, 1), (2, 2), (4, 5), (4, 5), (5, 9), (65, 1), (1, 1)):
                    runner.reset()
                    results.append(runner.forward(list(range(start, start + rows))).copy())
                return results
            finally:
                runner.close()
        finally:
            weights.free()

    expected = forward(False)
    plan = ExpertResidency.plan
    def spill_with_cache(self, blocks, *, budget, bank_bytes, **kwargs):
        plan(self, blocks, bank_bytes=bank_bytes, budget=bank_bytes // 2, **kwargs)

    monkeypatch.setattr(ExpertResidency, 'plan', spill_with_cache)
    for cached in (False, True):
        for got, reference in zip(forward(True, cached), expected, strict=True):
            np.testing.assert_array_equal(got, reference)
