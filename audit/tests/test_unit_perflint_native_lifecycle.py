"""Runtime handles, including failures and cached lifetime controls."""
import pytest
from audit.hipaudit.perflint.native_lifecycle import observe_handles


class Runtime:
    def stream_create(self): return 1
    def event_create(self): return 2
    def stream_destroy(self, stream):
        if stream < 0: raise ValueError('invalid')
    def event_destroy(self, event): pass


def test_success_failure_and_restoration():
    original = Runtime.stream_create
    runtime = Runtime()
    with observe_handles(Runtime) as snapshot:
        runtime.stream_create()
        runtime.event_create()
        runtime.event_destroy(event=2)
        with pytest.raises(ValueError): runtime.stream_destroy(-1)
        assert snapshot()['stream'] == {'created': 1, 'destroyed': 0, 'unmatched_destroy': 0, 'live': 1}
        assert snapshot()['event']['live'] == 0
        runtime.stream_destroy(1)
        runtime.stream_destroy(99)
        assert snapshot()['stream']['live'] == 0
        assert snapshot()['stream']['unmatched_destroy'] == 1
    assert Runtime.stream_create is original


def test_exception_and_nested_capture_restore():
    original = Runtime.stream_create
    with pytest.raises(ValueError):
        with observe_handles(Runtime):
            with pytest.raises(RuntimeError, match='already active'):
                with observe_handles(Runtime): pass
            raise ValueError('body')
    assert Runtime.stream_create is original
    with observe_handles(Runtime) as snapshot:
        assert snapshot()['event']['live'] == 0
