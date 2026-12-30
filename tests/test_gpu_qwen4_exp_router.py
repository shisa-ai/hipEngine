"""The router in one launch, against float64 and against itself at other widths."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.moe import qwen4_exp_router as router
from hipengine.kernels.registry import resolve
from hipengine.speculative.dflash2_native import _to_bf16_bits
from tests.test_gpu_dflash2_native_forward import _from_bf16_bits, _has_gpu

gpu = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


class _Device:
    def __init__(self):
        from hipengine.core.hip import get_hip_runtime

        self.runtime, self.buffers = get_hip_runtime(), []

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def get(self, buffer, shape, dtype):
        self.runtime.device_synchronize()
        out = np.empty(shape, dtype)
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=self.runtime)
        return out


@pytest.fixture
def device():
    owner = _Device()
    yield owner
    for buffer in owner.buffers:
        free(buffer, runtime=owner.runtime)


def _route(device, x, weight, counters, *, half, top_k):
    rows, hidden, experts = *x.shape, weight.shape[0]
    shapes = {"logits": ((rows, experts), np.float32), "selected": ((rows, top_k), np.int64),
              "routing": ((rows, top_k), np.float32), "bf16": ((rows, hidden), np.uint16)}
    out = {name: device.put(np.zeros(shape, dtype)) for name, (shape, dtype) in shapes.items()}
    router.qwen4_exp_router(
        device.put(x).ptr, device.put(x.astype(np.float16)).ptr if half else 0, device.put(weight).ptr,
        *(buffer.ptr for buffer in out.values()), counters.ptr, rows=rows, hidden=hidden, experts=experts, top_k=top_k,
        weight_bf16=weight.dtype == np.uint16, runtime=device.runtime)
    return {name: device.get(out[name], *shapes[name]) for name in out}


@gpu
@pytest.mark.parametrize("hidden,experts,top_k", [(2048, 256, 8), (2560, 512, 10)])
@pytest.mark.parametrize("half", (False, True))
@pytest.mark.parametrize("bf16", (False, True))
def test_the_choice_and_its_weights_match_float64_at_every_width(device, hidden, experts, top_k, half, bf16):
    rng = np.random.default_rng(experts)
    x = rng.normal(0, 1, (8, hidden)).astype(np.float32)
    weight = _to_bf16_bits(rng.normal(0, 0.05, (experts, hidden)).astype(np.float32))
    seen = (x.astype(np.float16) if half else x).astype(np.float64)
    exact = seen @ _from_bf16_bits(weight).astype(np.float64).T
    weight = weight if bf16 else _from_bf16_bits(weight)
    counters = device.put(np.zeros(4, np.uint32))
    full = _route(device, x, weight, counters, half=half, top_k=top_k)
    assert np.abs(full["logits"] - exact).max() < 1e-5 * np.abs(exact).max()
    order = np.argsort(-full["logits"], axis=1, kind="stable")[:, :top_k]
    np.testing.assert_array_equal(full["selected"], order)
    top = np.take_along_axis(exact, order, 1)
    want = np.exp(top - top.max(1, keepdims=True))
    np.testing.assert_allclose(full["routing"], want / want.sum(1, keepdims=True), rtol=2e-5)
    np.testing.assert_array_equal(full["bf16"], _to_bf16_bits(x))
    for rows in range(1, 8):
        some = _route(device, x[8 - rows:], weight, counters, half=half, top_k=top_k)
        for name in full:
            np.testing.assert_array_equal(some[name], full[name][8 - rows:], err_msg=f"{name}, {rows} rows")
        assert not device.get(counters, 4, np.uint32).any()


@gpu
def test_equal_and_missing_numbers_still_choose_different_experts(device):
    x = np.zeros((3, 2048), np.float32)
    x[1] = np.nan
    x[2, 0] = 1
    weight = np.zeros((256, 2048), np.float32)
    weight[[7, 200], 0] = 2
    chosen = _route(device, x, weight, device.put(np.zeros(4, np.uint32)), half=False, top_k=8)["selected"]
    np.testing.assert_array_equal(chosen, [range(8), range(8), [7, 200, 0, 1, 2, 3, 4, 5]])


def test_what_it_cannot_do_is_refused_before_a_launch():
    for rows, hidden, experts, top_k in ((0, 2048, 256, 8), (9, 2048, 256, 8), (2, 2048, 512, 8), (2, 2048, 256, 17)):
        assert not router.supports(rows, hidden, experts, top_k)
        with pytest.raises(ValueError):
            router.qwen4_exp_router(*[1] * 8, rows=rows, hidden=hidden, experts=experts, top_k=top_k, weight_bf16=True)


def test_it_is_registered_for_gfx1151():
    assert resolve(backend="hip_gfx1151", layer="router", quant="f32", variant=router.ROUTER_VARIANT)
