"""The side queue ties its work to the main stream with events, also when something fails."""
import pytest

from hipengine.runtime.side_queue import SideQueue


class _Runtime:
    def __init__(self):
        self.log, self.made = [], 0

    def _make(self):
        self.made += 1
        return 100 + self.made

    stream_create = event_create = _make

    def __getattr__(self, name):
        return lambda *args: self.log.append((name, *args))


def test_work_beside_starts_after_the_main_stream_and_is_joined_once():
    runtime = _Runtime()
    queue = SideQueue(runtime)
    side, fork, done = 101, 102, 103
    with queue.beside(7) as stream:
        assert stream == side and runtime.log == [("event_record", fork, 7), ("stream_wait_event", side, fork)]
    queue.join(7)
    queue.join(7)
    assert runtime.log[2:] == [("event_record", done, side), ("stream_wait_event", 7, done)]
    runtime.log.clear()
    queue.close()
    assert sorted(runtime.log) == [("event_destroy", fork), ("event_destroy", done), ("stream_destroy", side)]


def test_a_failure_on_either_side_leaves_nothing_behind():
    runtime = _Runtime()
    queue = SideQueue(runtime)
    with pytest.raises(ValueError), queue.beside(0):
        raise ValueError
    assert runtime.log[-1] == ("stream_synchronize", 101) and not queue.pending
    with queue.beside(0):
        pass
    runtime.log.clear()  # The main stream's part failed here, so nobody joined.
    with queue.beside(0):
        pass
    assert runtime.log[0] == ("stream_wait_event", 0, 103), "new work waits for the old"
