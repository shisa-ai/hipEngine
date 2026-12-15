"""Exercise nonzero HIP handle observations; no driver-wide leak claim."""
import ctypes
import pytest


def test_real_hip_stream_and_event_balance():
    try:
        library = ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP runtime unavailable')
    count = ctypes.c_int()
    if library.hipGetDeviceCount(ctypes.byref(count)) != 0 or count.value < 1:
        pytest.skip('HIP device unavailable')
    from hipengine.core.hip import HipRuntime
    from audit.hipaudit.perflint.native_lifecycle import observe_handles
    runtime = HipRuntime.load()
    with observe_handles(HipRuntime) as snapshot:
        stream = runtime.stream_create()
        try:
            event = runtime.event_create()
            try:
                assert snapshot()['stream']['live'] == 1
                assert snapshot()['event']['live'] == 1
                runtime.event_record(event, stream)
                runtime.event_synchronize(event)
            finally:
                runtime.event_destroy(event)
        finally:
            runtime.stream_destroy(stream)
        for kind in ('stream', 'event'):
            assert snapshot()[kind] == {
                'created': 1, 'destroyed': 1, 'live': 0, 'unmatched_destroy': 0}
