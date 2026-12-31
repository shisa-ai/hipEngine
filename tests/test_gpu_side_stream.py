"""The order that a fork and a join keep on the GPU."""
import numpy as np
import pytest

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import copy_device_to_host, free, host_array_ptr, malloc
from hipengine.runtime.side_stream import SideStream
from tests.test_gpu_dflash2_native_forward import _has_gpu

pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")
BYTES = 64 << 20  # Long enough for a launch without an order to overtake.


@pytest.mark.parametrize("null_stream", [True, False])
def test_the_side_reads_what_came_before_and_the_stream_what_the_side_wrote(null_stream):
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    first, second, third = (malloc(BYTES, runtime=runtime) for _ in range(3))
    stream = 0 if null_stream else runtime.stream_create(nonblocking=True)
    side = SideStream(runtime)
    out = np.empty(BYTES, np.uint8)
    try:
        for value in range(1, 9):
            runtime.memset_async(first.ptr, value, BYTES, stream)
            side.fork(stream, lambda other: runtime.memcpy_async(
                second.ptr, first.ptr, BYTES, HipMemcpyKind.DEVICE_TO_DEVICE, other))
            side.join(stream)
            runtime.memcpy_async(third.ptr, second.ptr, BYTES, HipMemcpyKind.DEVICE_TO_DEVICE, stream)
            runtime.stream_synchronize(stream)
            copy_device_to_host(host_array_ptr(out), third, BYTES, runtime=runtime)
            assert (out == value).all()
    finally:
        side.close()
        if stream:
            runtime.stream_destroy(stream)
        for buffer in (first, second, third):
            free(buffer, runtime=runtime)
