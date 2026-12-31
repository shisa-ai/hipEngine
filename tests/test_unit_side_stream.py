"""Launches on a second stream, beside those of the caller's."""
import pytest

from hipengine.runtime.side_stream import SideStream


class _Runtime:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append((name, *args))
            return {"stream_create": 7, "event_create": 100 + len(self.calls)}.get(name)

        return call

    def names(self):
        return [call[0] for call in self.calls]


def test_the_side_waits_for_the_stream_and_the_stream_for_the_side():
    runtime = _Runtime()
    side = SideStream(runtime)
    assert not runtime.calls, "nothing is made before it is needed"
    for _ in range(2):
        side.fork(3, lambda stream: runtime.calls.append(("launch", stream)))
        side.join(3)
    start, done = [call[1] for call in runtime.calls if call[0] == "event_record"][:2]
    once = [("event_record", start, 3), ("stream_wait_event", 7, start), ("launch", 7),
            ("event_record", done, 7), ("stream_wait_event", 3, done)]
    assert runtime.calls == [("stream_create",), ("event_create",), ("event_create",), *once, *once]
    assert "stream_synchronize" not in runtime.names(), "the host does not wait"
    side.close()
    assert runtime.names()[-4:] == ["stream_synchronize", "stream_destroy", "event_destroy", "event_destroy"]


def test_an_error_waits_for_what_is_queued_already():
    runtime = _Runtime()
    side = SideStream(runtime)

    def fails(stream):
        raise ValueError("launch")

    with pytest.raises(ValueError, match="launch"):
        side.fork(0, fails)
    assert runtime.calls[-1] == ("stream_synchronize", 7)
    side.fork(0, lambda stream: None)
    side.abandon()
    assert runtime.calls[-1] == ("stream_synchronize", 7)
    side.fork(0, lambda stream: None)
    side.join(0)


def test_every_fork_is_joined_once():
    side = SideStream(_Runtime())
    with pytest.raises(RuntimeError, match="nothing to join"):
        side.join(0)
    side.fork(0, lambda stream: None)
    with pytest.raises(RuntimeError, match="not joined"):
        side.fork(0, lambda stream: None)


def test_an_error_beside_the_shared_expert_waits_for_it():
    from types import SimpleNamespace

    from hipengine.runtime.qwen4_exp_runner import run_qwen4_exp_moe

    runtime = _Runtime()
    side = SideStream(runtime)
    side.fork(0, lambda stream: None)
    # The closed scratch stands for any failure while the shared expert still runs.
    with pytest.raises(RuntimeError, match="closed"):
        run_qwen4_exp_moe(1, {}, scratch=SimpleNamespace(side=side, closed=True), rows=64, hidden=1, ffn=1, experts=1, top_k=1)
    assert runtime.calls[-1] == ("stream_synchronize", 7)
