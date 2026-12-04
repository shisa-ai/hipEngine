"""The short convolution with the residual add that follows it (HIP): the two kernels' bits in one launch."""

import ctypes
from contextlib import ExitStack, closing

import numpy as np
import pytest

from hipengine.core.hip import HipError, HipMemcpyKind as Copy, get_hip_runtime
from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
from hipengine.runtime.inkling2_device_convolution import Inkling2DeviceConvolution
from hipengine.kernels.hip_gfx1100.norm.inkling2_residual import launch_row_add
from hipengine.kernels.hip_gfx1100.quant.inkling2_short_conv import (
    launch_short_conv,
    launch_short_conv_residual,
)

# (channels, taps): the FFN output convolution's 2,304 by 4, then sizes unrelated to it
SHAPES = [(2304, 4), (1024, 1), (37, 3), (5, 16)]


def _available():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    backend = resolve_backend("auto", execution_device=True)
    if backend not in ("hip_gfx1100", "hip_gfx1151"):
        pytest.skip("test requires gfx1100 or gfx1151")
    return hip_target_arch_for_backend(backend)


@pytest.mark.parametrize(("channels", "width"), SHAPES)
def test_the_convolution_with_its_residual_is_the_two_kernels_bit_for_bit(channels, width):
    """After zero to three earlier rows: a zero history sums one product and cannot tell contraction apart."""
    arch = _available()
    runtime = get_hip_runtime()
    rng = np.random.default_rng(1200 + channels + width)
    taps = rng.standard_normal((channels, width)).astype(np.float32)
    rows = rng.standard_normal((4, channels)).astype(np.float32)
    residual = rng.standard_normal(channels).astype(np.float32)
    scale = np.float32(1 / np.sqrt(width + 1))
    zeros = np.zeros(channels * width, np.float32)
    with ExitStack() as owned:

        def upload(data):
            ptr = runtime.malloc(data.nbytes)
            owned.callback(runtime.free, ptr)
            runtime.memcpy(ptr, data.ctypes.data, data.nbytes, Copy.HOST_TO_DEVICE)
            return ptr

        def download(ptr, like):
            host = np.empty_like(like)
            runtime.memcpy(host.ctypes.data, ptr, host.nbytes, Copy.DEVICE_TO_HOST)
            return host

        tp, rp = upload(taps), upload(residual)
        for warm in range(4):
            # The chain: the earlier rows over one buffer, then the last row's convolution and add.
            history, source = upload(zeros), upload(rows[0])
            for row in rows[1:warm + 1]:
                launch_short_conv(history, source, tp, source, channels, width, scale, target_arch=arch)
                source = upload(row)
            launch_short_conv(history, source, tp, source, channels, width, scale, target_arch=arch)
            launch_row_add(rp, source, source, 1, channels, target_arch=arch)
            expected, expected_history = download(source, rows[0]), download(history, zeros)
            # One launch over the same earlier rows, for each place its output may take.
            for place in ("apart", "residual", "input"):
                fused_history, fused_source, rest = upload(zeros), upload(rows[0]), upload(residual)
                for row in rows[1:warm + 1]:
                    launch_short_conv(fused_history, fused_source, tp, fused_source, channels, width, scale,
                                      target_arch=arch)
                    fused_source = upload(row)
                out = {"apart": upload(rows[0]), "residual": rest, "input": fused_source}[place]
                launch_short_conv_residual(fused_history, fused_source, tp, rest, out, channels, width, scale,
                                           target_arch=arch)
                got = download(out, rows[0])
                assert np.isfinite(got).all(), (warm, place)
                np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32)), (warm, place)
                np.testing.assert_array_equal(download(fused_history, zeros).view(np.uint32),
                                              expected_history.view(np.uint32)), (warm, place)


def test_the_device_convolution_adds_the_residual_in_the_launch_and_keeps_the_history():
    """`apply_static_residual` is `apply_static` and the add: the same bits, the input as it was, the same
    history."""
    arch = _available()
    runtime = get_hip_runtime()
    rng = np.random.default_rng(1301)
    channels, width, rows = 131, 4, 4
    taps = rng.standard_normal((channels, width)).astype(np.float32)
    xs = rng.standard_normal((rows, channels)).astype(np.float32)
    residual = rng.standard_normal(channels).astype(np.float32)
    with ExitStack() as owned:
        chain = owned.enter_context(closing(Inkling2DeviceConvolution(
            runtime=runtime, launch=launch_short_conv, channels=channels, width=width)))
        fused = owned.enter_context(closing(Inkling2DeviceConvolution(
            runtime=runtime, launch=launch_short_conv, launch_residual=launch_short_conv_residual,
            channels=channels, width=width)))

        def upload(data):
            ptr = runtime.malloc(data.nbytes)
            owned.callback(runtime.free, ptr)
            runtime.memcpy(ptr, data.ctypes.data, data.nbytes, Copy.HOST_TO_DEVICE)
            return ptr

        def download(ptr):
            host = np.empty_like(xs[0])
            runtime.memcpy(host.ctypes.data, ptr, host.nbytes, Copy.DEVICE_TO_HOST)
            return host

        # Two owners over the same rows: one history each, in their own visit slots.
        for i in range(rows - 1):
            np.testing.assert_array_equal(fused.step(1, "mlp", xs[i], taps, position=i).view(np.uint32),
                                          chain.step(0, "mlp", xs[i], taps, position=i).view(np.uint32))
        # The last row on the device: the chain convolves in place and adds; the fused owner writes h.
        source, rest = upload(xs[-1]), upload(residual)
        plain, merged = upload(xs[-1]), upload(xs[-1])
        chain.apply_static(0, "mlp", taps, plain, xs[-1].shape, position=rows - 1)
        launch_row_add(rest, plain, plain, 1, channels, target_arch=arch)
        fused.apply_static_residual(1, "mlp", taps, source, xs[-1].shape, residual=rest, out=merged,
                                    position=rows - 1)
        got = download(merged)
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(got.view(np.uint32), download(plain).view(np.uint32))
        # The input row is as it was, and the two histories give the next row the same bits.
        np.testing.assert_array_equal(download(source).view(np.uint32), xs[-1].view(np.uint32))
        np.testing.assert_array_equal(fused.step(1, "mlp", xs[0], taps, position=rows).view(np.uint32),
                                      chain.step(0, "mlp", xs[0], taps, position=rows).view(np.uint32))
        with pytest.raises(ValueError, match="one nonempty row"):
            fused.apply_static_residual(1, "mlp", taps, source, (2, channels), residual=rest, out=merged)
        plain_owner = owned.enter_context(closing(Inkling2DeviceConvolution(
            runtime=runtime, launch=launch_short_conv, channels=channels, width=width)))
        with pytest.raises(RuntimeError, match="unavailable"):
            plain_owner.apply_static_residual(0, "mlp", taps, source, xs[-1].shape, residual=rest, out=merged)


def test_the_residual_convolution_refuses_what_the_plain_one_refuses():
    arch = _available()
    with pytest.raises(HipError):
        launch_short_conv_residual(0, 0, 0, 0, 0, 8, 4, 1.0, target_arch=arch)
