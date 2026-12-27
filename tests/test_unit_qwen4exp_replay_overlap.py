"""Which launches a retained step may run side by side."""
from types import SimpleNamespace

import pytest

from hipengine.core.pm4 import transport
from hipengine.runtime import qwen4_exp_step_replay as replay


class Runtime:
    def __init__(self):
        self.nodes = 0

    def stream_captured_nodes(self, stream):
        return self.nodes

    def stream_create(self, nonblocking):
        return 7

    def stream_begin_capture(self, stream, mode):
        self.nodes = 0

    def stream_end_capture(self, stream):
        return 11

    def graph_destroy(self, graph):
        pass


def record(monkeypatch, transport_name):
    seen = {}

    def submit(**options):
        seen.update(options)
        return SimpleNamespace(launch=lambda stream: None, close=lambda: None)

    monkeypatch.setattr(replay, "create_graph_submission", submit)
    monkeypatch.setattr(replay, "create_graph_submission_context", lambda **_: None)
    runtime = Runtime()

    def execute(stream):
        runtime.nodes = 1
        marked = replay.overlap_next(runtime, stream)
        runtime.nodes = 3
        replay.overlap_next(runtime, stream)
        return marked

    owner = replay.StepReplay(runtime, "hip_gfx1100", transport_name)
    return owner.run((), 0, False, "policy", execute), seen["overlaps"]


def test_marks_are_the_positions_of_the_next_launches(monkeypatch):
    assert record(monkeypatch, "pm4") == (True, frozenset({1, 3}))
    assert not replay.recording_overlaps()


def test_a_transport_that_orders_launches_itself_gets_no_marks(monkeypatch):
    assert record(monkeypatch, "aql") == (False, frozenset())


def test_eager_launches_are_never_marked():
    assert replay.overlap_next(None, 0) is False


@pytest.mark.parametrize("edges, accepted", [(((1, 2), (2, 3)), True), (((1, 2), (1, 3)), False)])
def test_marks_need_a_graph_in_stream_order(monkeypatch, edges, accepted):
    manifest = SimpleNamespace(order=(1, 2, 3), edges=edges)
    monkeypatch.setattr(transport, "inspect_hip_graph", lambda *a, **k: manifest)
    options = {}
    runtime = object()
    context = transport.NativeGraphSubmissionContext(
        backend="hip_gfx1100", gfx_arch="gfx1100", runtime=runtime, name="pm4",
        context=SimpleNamespace(handle=1, instantiate=lambda m, **k: options.update(k)),
    )
    request = transport.GraphSubmissionRequest(
        "hip_gfx1100", "gfx1100", runtime, 5, 7, overlaps=frozenset({1}))
    if accepted:
        context.instantiate(request, "pm4")
        assert options["overlaps"] == {1}
    else:
        with pytest.raises(RuntimeError, match="one stream"):
            context.instantiate(request, "pm4")


def test_the_shared_down_kernel_names_its_workgroup_size():
    """Without it 7 and 8 rows spill to scratch memory, which PM4 replay refuses."""
    from pathlib import Path

    import hipengine

    source = Path(hipengine.__file__).parent / "kernels/hip_gfx1100/quant/gguf_k_gemv.hip"
    assert "__launch_bounds__(128, 2) void q8_shared_down_combine_kernel(" in source.read_text()
