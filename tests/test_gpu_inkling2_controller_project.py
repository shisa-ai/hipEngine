"""The fused loop-controller projections of one decode row (HIP): up to three controllers' down, forget and
gain products in two launches, against an FP64 oracle and against the chain they replace."""

import ctypes
from contextlib import ExitStack

import numpy as np
import pytest

from hipengine.core.hip import HipMemcpyKind as Copy, get_hip_runtime
from hipengine.core.rocblas import Rocblas
from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
from hipengine.kernels.hip_gfx1100.norm.inkling2_controller import (
    launch_controller_input_direct,
    launch_controller_project,
)

_EPS = 1e-6
NAMES = ("gate", "forget", "gain")
# (controllers, hidden width, controller rank): the model's shape, then widths and ranks unrelated to it
SHAPES = [(1, 2304, 64), (3, 2304, 64), (2, 1000, 32), (3, 37, 128), (1, 5, 7)]


def _available():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    backend = resolve_backend("auto", execution_device=True)
    if backend not in ("hip_gfx1100", "hip_gfx1151"):
        pytest.skip("test requires gfx1100 or gfx1151")
    return hip_target_arch_for_backend(backend)


def _oracle(x, message, down, forget, gain):
    """The FP64 reference of the chain: the normalized pair, then the three products."""
    wide = x.astype(np.float64)
    other = message.astype(np.float64)
    pair = np.concatenate((wide / np.sqrt((wide * wide).mean(-1, keepdims=True) + _EPS),
                           other / np.sqrt((other * other).mean(-1, keepdims=True) + _EPS)), axis=-1)
    gate = np.einsum("ck,crk->cr", pair, down.astype(np.float64))
    return gate, np.einsum("cr,cwr->cw", gate, forget.astype(np.float64)), np.einsum("cr,cwr->cw", gate,
                                                                                gain.astype(np.float64))


def _relative(got, want):
    return np.max(np.abs(got.astype(np.float64) - want)) / np.max(np.abs(want))


class _Case:
    """Weights and rows of `count` controllers on the device, with the fused launch and its download."""

    def __init__(self, owned, count, width, rank, seed):
        self.runtime = get_hip_runtime()
        self.count, self.width, self.rank = count, width, rank
        rng = np.random.default_rng(seed)
        scale = 1 / np.sqrt(width)
        self.inputs = rng.standard_normal((count, width)).astype(np.float32)
        self.messages = rng.standard_normal((count, width)).astype(np.float32)
        self.downs = (rng.standard_normal((count, rank, 2 * width)) * scale).astype(np.float32)
        self.forgets = (rng.standard_normal((count, width, rank)) * 0.1).astype(np.float32)
        self.gains = (rng.standard_normal((count, width, rank)) * 0.1).astype(np.float32)
        self.host = {name: np.full((count, n), np.nan, np.float32) for name, n in zip(NAMES, (rank, width, width))}
        self.x = [self._upload(owned, self.inputs[i]) for i in range(count)]
        self.m = [self._upload(owned, self.messages[i]) for i in range(count)]
        self.d = [self._upload(owned, self.downs[i]) for i in range(count)]
        self.f = [self._upload(owned, self.forgets[i]) for i in range(count)]
        self.g = [self._upload(owned, self.gains[i]) for i in range(count)]
        self.out = [self._upload(owned, self.host[name]) for name in NAMES]
        self._keep = []

    def _upload(self, owned, data):
        data = np.ascontiguousarray(data, dtype=np.float32)
        ptr = self.runtime.malloc(data.nbytes)
        owned.callback(self.runtime.free, ptr)
        self.runtime.memcpy(ptr, data.ctypes.data, data.nbytes, Copy.HOST_TO_DEVICE)
        return ptr

    def fused_all(self, arch):
        """The fused launch over every controller, downloaded into the case's own arrays."""
        launch_controller_project(self.x, self.m, self.d, self.f, self.g, *self.out, self.count, self.width,
                                  self.rank, _EPS, target_arch=arch)
        for name, ptr in zip(NAMES, self.out):
            self.runtime.memcpy(self.host[name].ctypes.data, ptr, self.host[name].nbytes, Copy.DEVICE_TO_HOST)
        return {name: self.host[name].copy() for name in NAMES}

    def unfused(self, arch, blas):
        """The chain the fused launch replaces: the normalized pair on the device, then a GEMV per product."""
        width, rank, item = self.width, self.rank, 4
        pair = self.runtime.malloc(width * 2 * self.count * 4)
        self._keep.append(pair)
        launch_controller_input_direct(self.x, self.m, pair, 1, width, self.count, _EPS, target_arch=arch)
        gate_p, forget_p, gain_p = self.out
        for i in range(self.count):
            blas.sgemv_rowmajor_nt(pair + i * 2 * width * item, self.d[i], gate_p + i * rank * item,
                                   in_features=2 * width, out_features=rank)
        for i in range(self.count):
            for w, dst in ((self.f[i], forget_p), (self.g[i], gain_p)):
                blas.sgemv_rowmajor_nt(gate_p + i * rank * item, w, dst + i * width * item, in_features=rank,
                                       out_features=width)
        result = {}
        for name, ptr in zip(NAMES, self.out):
            host = np.empty_like(self.host[name])
            self.runtime.memcpy(host.ctypes.data, ptr, host.nbytes, Copy.DEVICE_TO_HOST)
            result[name] = host
        return result

    def close(self):
        for ptr in self._keep:
            self.runtime.free(ptr)


@pytest.mark.parametrize(("count", "width", "rank"), SHAPES)
def test_the_fused_projections_match_the_fp64_chain(count, width, rank):
    arch = _available()
    blas = Rocblas.load()
    try:
        with ExitStack() as owned:
            case = _Case(owned, count, width, rank, 700 + count * 8 + rank)
            fused = case.fused_all(arch)
            unfused = case.unfused(arch, blas)
    finally:
        case.close()
        blas.close()
    want = _oracle(case.inputs, case.messages, case.downs, case.forgets, case.gains)
    for name, expected in zip(NAMES, want, strict=True):
        assert np.isfinite(fused[name]).all(), name
        error = _relative(fused[name], expected)
        # The control is the GEMV chain the launch replaces; its own error is the bar, with room for
        # a different summation tree.
        control = _relative(unfused[name], expected)
        assert error <= max(4 * control, 1e-6), (name, error, control)


@pytest.mark.parametrize(("count", "width", "rank"), SHAPES)
def test_the_fused_projections_repeat_bit_for_bit(count, width, rank):
    arch = _available()
    with ExitStack() as owned:
        case = _Case(owned, count, width, rank, 800 + width)
        first, second = case.fused_all(arch), case.fused_all(arch)
    for name in NAMES:
        np.testing.assert_array_equal(second[name].view(np.uint32), first[name].view(np.uint32))


def test_controllers_in_one_launch_give_the_bits_of_separate_launches():
    """Three controllers together read only their own rows and weights: each one's bits equal its lone launch."""
    arch = _available()
    with ExitStack() as owned:
        case = _Case(owned, 3, 2304, 64, 901)
        together = case.fused_all(arch)
        alone = {}
        for i in range(3):
            gate = np.full((1, 64), np.nan, np.float32)
            forget = np.full((1, 2304), np.nan, np.float32)
            gain = np.full((1, 2304), np.nan, np.float32)
            gate_p, forget_p, gain_p = (case._upload(owned, array) for array in (gate, forget, gain))
            launch_controller_project([case.x[i]], [case.m[i]], [case.d[i]], [case.f[i]], [case.g[i]],
                                      gate_p, forget_p, gain_p, 1, 2304, 64, _EPS, target_arch=arch)
            for host, ptr in zip((gate, forget, gain), (gate_p, forget_p, gain_p)):
                case.runtime.memcpy(host.ctypes.data, ptr, host.nbytes, Copy.DEVICE_TO_HOST)
            alone[i] = (gate, forget, gain)
    for i in range(3):
        for name, host in zip(NAMES, alone[i]):
            assert np.isfinite(host).all(), (i, name)
            np.testing.assert_array_equal(host.view(np.uint32), together[name][i:i + 1].view(np.uint32))


@pytest.mark.parametrize("rows", (2, 3, 8))
@pytest.mark.parametrize(("count", "width", "rank"), SHAPES)
def test_rows_that_share_weights_keep_the_bits_they_have_alone(count, width, rank, rows):
    arch = _available()
    rng = np.random.default_rng(rows)
    with ExitStack() as owned:
        case = _Case(owned, count, width, rank, 902 + rows)
        inputs, messages = ([rng.standard_normal((rows, width)).astype(np.float32) for _ in range(count)] for _ in range(2))
        xs, ms = ([case._upload(owned, host) for host in hosts] for hosts in (inputs, messages))
        shapes = [(count, rows, rank), (count, rows, width), (count, rows, width)]

        def project(x, m, rows, hosts):
            out = [case._upload(owned, host) for host in hosts]
            launch_controller_project(x, m, case.d, case.f, case.g, *out, count, width, rank, _EPS, rows=rows, target_arch=arch)
            for host, ptr in zip(hosts, out, strict=True):
                case.runtime.memcpy(host.ctypes.data, ptr, host.nbytes, Copy.DEVICE_TO_HOST)
            return hosts

        together = project(xs, ms, rows, [np.full(shape, np.nan, np.float32) for shape in shapes])
        for row in range(rows):
            step = row * width * 4
            alone = project([x + step for x in xs], [m + step for m in ms], 1,
                            [np.full((count, 1, shape[2]), np.nan, np.float32) for shape in shapes])
            for name, one, many in zip(NAMES, alone, together, strict=True):
                assert np.isfinite(one).all(), name
                np.testing.assert_array_equal(many[:, row].view(np.uint32), one[:, 0].view(np.uint32))


def test_the_launch_refuses_what_it_does_not_compute():
    arch = _available()
    with pytest.raises(ValueError, match="at most three controllers"):
        launch_controller_project([1] * 4, [1] * 4, [1] * 4, [1] * 4, [1] * 4, 1, 1, 1, 4, 8, 64, _EPS,
                                  target_arch=arch)
    with pytest.raises(ValueError, match="one pointer per controller"):
        launch_controller_project([1, 2], [1, 2], [1], [1, 2], [1, 2], 1, 1, 1, 2, 8, 64, _EPS, target_arch=arch)
