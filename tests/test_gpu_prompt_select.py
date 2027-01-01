"""The experts of a prompt's tokens, against NumPy and the general kernel."""
import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.moe.prompt_select import prompt_select
from hipengine.kernels.hip_gfx1100.moe.router import qwen35_router_select
from tests.test_gpu_dflash2_native_forward import _has_gpu

pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


@pytest.mark.parametrize("tokens", [1, 7, 8, 33, 4096])
@pytest.mark.parametrize("step", [0.0, 0.5])
def test_the_choice_is_exact_and_has_the_weights_of_the_general_kernel(tokens, step):
    rng, runtime = np.random.default_rng(tokens), get_hip_runtime()
    logits = rng.normal(0, 3, (tokens, 256)).astype(np.float32)
    if step:
        logits = np.round(logits / step) * np.float32(step)  # Many ties.
    buffers = [malloc(n, runtime=runtime) for n in (logits.nbytes, *(tokens * 64 + 64, tokens * 32 + 64) * 2)]
    try:
        copy_host_to_device(buffers[0], host_array_ptr(logits), runtime=runtime)
        for buffer in buffers[1:]:
            runtime.memset(buffer.ptr, 0x5A, buffer.nbytes)
        prompt_select(*(b.ptr for b in buffers[:3]), tokens=tokens, runtime=runtime)
        qwen35_router_select(buffers[0].ptr, buffers[3].ptr, buffers[4].ptr, tokens, 256, 256, 8, runtime=runtime)
        runtime.device_synchronize()
        got = [np.empty(b.nbytes, np.uint8) for b in buffers[1:]]
        for array, buffer in zip(got, buffers[1:], strict=True):
            copy_device_to_host(host_array_ptr(array), buffer, runtime=runtime)
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)
    if not step:  # Of equal logits the general kernel takes them in another order.
        np.testing.assert_array_equal(got[0], got[2])
    np.testing.assert_array_equal(got[1], got[3])
    exact = np.argsort(-logits, axis=1, kind="stable")[:, :8]
    np.testing.assert_array_equal(got[0][:tokens * 64].view(np.int64).reshape(tokens, 8), exact)
