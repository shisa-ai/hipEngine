"""CPU tests for the opt-in whole-token decode graph's capture rules (no GPU)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hipengine.runtime.inkling2_device_attention import Inkling2DeviceAttention
from hipengine.runtime.inkling2_gguf import Inkling2GGUFText

# (KV capacity, query heads, KV heads, head width, relative-bias extent) per state slot, as the
# generator builds them for a 4,096-token session: one sliding-window visit and one global visit.
UNSATURATED = ((1024, 24, 8, 128, 1024), (4096, 24, 8, 128, 8192))


def _session(position, geometry=UNSATURATED):
    attention = SimpleNamespace(geometry=tuple(geometry), capture_headers=None, decode_table=None)
    return SimpleNamespace(position=position, attention=attention, _undo=None)


def _model():
    model = Inkling2GGUFText.__new__(Inkling2GGUFText)
    model.config = {"log_scaling_n_floor": 8192, "sconv_kernel_size": 4}
    model._graphs = {}
    model.projection = SimpleNamespace(scratch_generation=0, _prepare_decode_kv=None)
    model._graph_replays = 0
    model._graph_captures = 0
    model._graph_capture_seconds = 0.0
    return model


def test_capture_is_offered_right_after_a_short_prompt():
    # The graph used to wait for every KV window to saturate, which needs about 1,024 prompt
    # tokens, so ordinary prompts never ran it.
    model = _model()
    model._capture_graph = Mock(return_value="eager result")
    session = _session(46)
    assert model._graph_step(session, None) == "eager result"
    model._capture_graph.assert_called_once_with(session, None, boundaries=(), captured=None)


def test_capture_is_offered_once_every_window_is_saturated():
    model = _model()
    model._capture_graph = Mock(return_value="eager result")
    session = _session(4095)
    assert model._graph_step(session, None) == "eager result"


def test_fused_decode_can_capture_and_replay_across_the_log_scale_floor():
    model = _model()
    model.projection._prepare_decode_kv = Mock()
    model._resident_body = Mock(return_value='eager')
    model._record_graph = lambda s, h, boundaries: dict(session=s, boundaries=boundaries)
    model._replay_graph = Mock(return_value='replayed')
    for position in (8191, 8192, 10101):
        session = _session(position, ((16384, 24, 8, 128, 8192),))
        session.attention.decode_table = Mock()
        assert model._graph_step(session, None) == 'eager'
        session.position += 1
        assert model._graph_step(session, None) == 'replayed'


def test_separate_preparation_refuses_capture_past_the_log_scale_floor():
    # The clip kernels bake the position they were recorded with; the factor is 1 only below it.
    model = _model()
    model._capture_graph = Mock()
    assert model._graph_step(_session(8192), None) is None
    model._capture_graph.assert_not_called()


def test_capture_is_refused_without_attention_state_or_once_disabled():
    model = _model()
    model._capture_graph = Mock()
    assert model._graph_step(SimpleNamespace(position=46, attention=None), None) is None
    assert model._graph_step(SimpleNamespace(position=46, attention=SimpleNamespace(geometry=())), None) is None
    model._graph_disabled = True
    assert model._graph_step(_session(46), None) is None
    model._capture_graph.assert_not_called()


class _Runtime:
    """Device pointers from a rising counter; every copy, event and stream call does nothing."""

    def __init__(self):
        self.next = 0x100000

    def malloc(self, nbytes):
        self.next += (nbytes + 255) // 256 * 256 + 256
        return self.next - ((nbytes + 255) // 256 * 256 + 256)

    def free(self, ptr):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _block_table_args(*, recording, positions, capacity=1024, extent=1024):
    seen = {}
    attention = Inkling2DeviceAttention(
        runtime=_Runtime(), launch=None, write=None,
        geometry=[(capacity, 4, 2, 8, extent), (capacity, 4, 2, 8, extent)],
        block_table=lambda *args, **kwargs: seen.update(args=args),
    )
    if recording:
        attention.capture_headers = [0x100000, 0x100008]
    for position in positions:
        attention.step_block_resident(0, position, 1, 2, 3, 4, 5, 6, 7, 8, 2, 1)
    return seen["args"]


def test_eager_attention_limits_the_relative_bias_to_the_live_window():
    # query, keys, values, rel, sink, out, spans, nq, nk, dim, extent, key, value, rows
    args = _block_table_args(recording=False, positions=[0, 1, 2, 3])
    assert args[10] == 4
    args = _block_table_args(recording=False, positions=range(5001))
    assert args[10] == 1024


def test_captured_attention_bakes_the_largest_extent_the_table_holds():
    # A replay serves later positions with more live keys, so the recorded kernel must be able to
    # reach every lag the window can hold. Keys beyond the live count are never visited.
    args = _block_table_args(recording=True, positions=[0, 1, 2, 3])
    assert args[10] == 1024
    args = _block_table_args(recording=True, positions=[0, 1, 2, 3], capacity=64, extent=1024)
    assert args[10] == 64


def test_captured_attention_reads_its_header_from_the_device_slot():
    pointers = []
    attention = Inkling2DeviceAttention(
        runtime=_Runtime(), launch=None, write=None, geometry=[(16, 4, 2, 8, 16), (16, 4, 2, 8, 16)], block_table=None,
    )

    def table(*args, **kwargs):
        pointers.append((args[6].live_counts.ptr, args[6].row_positions.ptr))

    attention.block_table = table
    attention.capture_headers = [0x200000, 0x200008]
    attention.step_block_resident(1, 3, 1, 2, 3, 4, 5, 6, 7, 8, 2, 1)
    attention.capture_headers = None
    attention.step_block_resident(1, 4, 1, 2, 3, 4, 5, 6, 7, 8, 2, 1)
    # Recording: the (live, position) pair comes from the tick kernel's slot for this visit.
    assert pointers[0] == (0x200008, 0x20000C)
    # Eager: the pair is uploaded into the shared block header for every visit.
    assert pointers[1][1] - pointers[1][0] == 4 and pointers[1][0] != 0x200008


def _replay_state(submission):
    import numpy as np

    pin = np.zeros(4, np.float32)
    return {"runtime": Mock(), "stream": 7, "pin": pin, "pin_ptr": pin.ctypes.data, "base": 0x1000,
            "offsets": {"h": 0, "stack": 256}, "count": 1, "submission": submission}


def test_draft_graph_replays_collect_fresh_visit_inputs_and_final_norm():
    import numpy as np

    model = _model()
    model.decode_graph = True
    model.plan = SimpleNamespace(visits=range(4))
    model.project_logits = model.cap_logits = lambda x: x
    session = _session(3)
    session._undo = None
    session.attention.positions = {0: 3, 1: 3}
    session._embed_step = lambda token, embedding: np.full(4, token, np.float32)
    session._output_hidden = lambda row, blocks: row + blocks[0]
    state = _replay_state(Mock())
    state.update(session=session, boundaries=(1, 3, 4))
    state['offsets']['taps'] = 512
    model._graphs[id(session)] = state
    model.projection = Mock(scratch_generation=0)
    state.update(next_position=3, scratch_generation=0)

    def download(ptr, dst):
        if ptr == state['base'] + 512:
            dst[0] = session.position
            dst[1] = session.position + 10
        else:
            dst.fill(2 if ptr == state['base'] else 3)

    model.projection.download.side_effect = download
    frames = []
    for i in (3, 4):
        frame = {}
        result = model.decode_with_taps(session, 7, {3, 1, 4}, frame)
        frames.append(frame)
        np.testing.assert_array_equal(result, np.full(4, 5))
        assert session.position == i + 1
    for i, frame in enumerate(frames, 3):
        assert set(frame) == {1, 3, 4}
        for key, value in ((1, i), (3, i + 10), (4, 5)):
            np.testing.assert_array_equal(frame[key], np.full(4, value))
    assert model._graph_replays == 2

    consume = Mock()
    frame = {}
    model.projection.download.reset_mock()
    model.decode_with_taps(session, 7, {1, 3, 4}, frame, consume=consume)
    assert not frame and session.position == 6
    assert model.projection.download.call_count == 2  # h and stack only
    consume.assert_called_once()
    ptr, hidden = consume.call_args.args
    assert ptr == state['base'] + 512
    np.testing.assert_array_equal(hidden, np.full(4, 5))


def test_ordinary_decode_drops_a_tapped_graph_even_for_the_same_session():
    model = _model()
    session = _session(3)
    model._graphs[id(session)] = dict(session=session, boundaries=(1, 3, 4))
    model._discard_capture = Mock()
    model._capture_graph = Mock(return_value='ordinary')
    assert model._graph_step(session, None) == 'ordinary'
    model._discard_capture.assert_called_once()


def test_greedy_replay_uses_resident_stack_without_host_downloads():
    import numpy as np

    model = _model()
    model.config.update(rms_norm_eps=float(np.float32(1e-6)), final_logit_softcapping=20.)
    model.decode_graph = model.resident_decode = True
    model.resident_block = model._resident_block
    model._graph_disabled = False
    model.projection = Mock(scratch_generation=0)
    model.projection.greedy_head_device.return_value = 17
    model.weights = Mock()
    model.weights.names = {'norm.weight': SimpleNamespace(name='norm')}
    model.projection.resident_vector.side_effect = [41, 42]
    session = _session(3)
    session.attention.positions = {0: 3}
    session._embed_step = lambda token, state: np.ones(4, np.float32)
    session._residual_capacity = 2
    session._output_hidden = Mock(side_effect=AssertionError('unexpected host read'))
    state = _replay_state(Mock())
    state['offsets']['normalized'] = 512
    state.update(next_position=3, scratch_generation=0)
    model._graphs[id(session)] = state
    assert model.decode_greedy(session, 9) == 17
    model.projection.download.assert_not_called()
    model.projection.optional_residual_kernel.return_value.assert_called_once_with(
        0x1000, None, None, 0x1100, 0x1110, 41, 0, 1, 1, 1, 4, 1e-6, norm_out=0x1200, norm_weights=[42])
    model.projection.greedy_head_device.assert_called_once_with(0x1200, 4, 20.)
    assert session.position == state['next_position'] == session.attention.positions[0] == 4


def test_replay_launches_through_the_submission_transport_and_counts_itself():
    import numpy as np

    model = _model()
    model.projection = Mock()
    submission = Mock()
    state = _replay_state(submission)
    session = _session(3)
    session.attention.positions = {0: 3, 1: 3}
    result, blocks = model._replay_graph(session, np.ones((1, 4), np.float32), state)
    submission.launch.assert_called_once_with(7)
    state["runtime"].graph_launch.assert_not_called()
    state["runtime"].stream_synchronize.assert_called_once_with(7)
    assert session.attention.positions == {0: 4, 1: 4}
    assert model._graph_replays == 1 and model._graph_captures == 0 and model._graph_capture_seconds == 0.0
    assert model.projection.download.call_count == 2
    assert result.shape == (1, 4) and len(blocks) == 1


def test_recorded_graph_goes_to_the_submission_transport_with_the_capture_stream(monkeypatch):
    import hipengine.runtime.inkling2_gguf as runtime_module

    created = []
    submission = Mock()
    monkeypatch.setattr(runtime_module, "create_graph_submission",
                        lambda **kwargs: created.append(kwargs) or submission)
    model = _model()
    model.projection = SimpleNamespace(backend="hip_gfx1100", target_arch="gfx1100")
    state = {"runtime": Mock(), "stream": 9}
    assert model._graph_submission(state, 0x1234) is submission
    assert created == [{"backend": "hip_gfx1100", "gfx_arch": "gfx1100", "runtime": state["runtime"],
                        "graph": 0x1234, "stream": 9}]
    assert state["submission"] is submission and state["graph_object"] == 0x1234
    state["runtime"].graph_instantiate.assert_not_called()


def test_discarding_a_capture_closes_the_submission_and_the_graph():
    model = _model()
    submission, rt = Mock(), Mock()
    model._discard_capture({"runtime": rt, "submission": submission, "graph_object": 0x1234, "pin": None},
                           _session(3))
    submission.close.assert_called_once()
    rt.graph_destroy.assert_called_once_with(0x1234)
    rt.graph_exec_destroy.assert_not_called()


def test_session_close_releases_the_graph_recorded_against_it(monkeypatch):
    # The graph pins a host page for its input row. Unmapped while still registered, that page
    # made a later model in the same process fault on copies through the same addresses.
    import mmap

    import hipengine.runtime.inkling2_gguf as runtime_module

    freed = []
    monkeypatch.setattr(runtime_module, "free", lambda buffer, runtime: freed.append((buffer, runtime)))
    model = _model()
    session = _session(3)
    session.attention.capture_headers = [0x10, 0x18]
    pin = mmap.mmap(-1, mmap.PAGESIZE)
    rt, submission = Mock(), Mock()
    model._graphs[id(session)] = dict(session=session, runtime=rt, stream=7, graph_object=0x1234, pin=pin,
                                      pin_ptr=0x5000, counter='c', headers='h', caps='p', submission=submission)
    model.release_session(session)
    assert not model._graphs and session.attention.capture_headers is None
    submission.close.assert_called_once()
    rt.graph_destroy.assert_called_once_with(0x1234)
    rt.stream_destroy.assert_called_once_with(7)
    rt.host_unregister.assert_called_once_with(0x5000)
    assert freed == [("c", rt), ("h", rt), ("p", rt)]
    with pytest.raises(ValueError):
        pin[0] = b"\0"
    # Releasing again, or for another session, touches nothing.
    model.release_session(session)
    other = _session(5)
    model._graphs[id(other)] = {'session': other, 'runtime': rt}
    model.release_session(session)
    assert id(other) in model._graphs
    assert rt.host_unregister.call_count == 1 and rt.stream_destroy.call_count == 1


def test_closing_a_session_tells_its_model_before_the_attention_state_goes():
    from hipengine.runtime.inkling2_mini_reference import Inkling2TextSession

    events = []
    session = Inkling2TextSession.__new__(Inkling2TextSession)
    session.model = SimpleNamespace(release_session=lambda s: events.append(
        ("release", s is session, s.attention is not None)))
    session.attention = SimpleNamespace(close=lambda: events.append("attention"))
    session.convolution = SimpleNamespace(close=lambda: events.append("convolution"))
    session.close()
    assert events == ["convolution", ("release", True, True), "attention"]
    # A model that records nothing closes as before.
    events.clear()
    session.model = SimpleNamespace()
    session.attention = SimpleNamespace(close=lambda: events.append("attention"))
    session.convolution = None
    session.close()
    assert events == ["attention"]


def test_the_floor_retires_one_sessions_graph_and_not_the_next_ones():
    model = _model()
    session = _session(8192)
    model._discard_capture = Mock()
    model._graphs[id(session)] = dict(session=session, next_position=8192, scratch_generation=0)
    assert model._graph_step(session, None) is None
    model._discard_capture.assert_called_once()
    assert not model._graphs and not getattr(model, '_graph_disabled', False)
    # The same session stays eager; it is past the floor.
    model._capture_graph = Mock(return_value="recorded")
    assert model._graph_step(session, None) is None
    model._capture_graph.assert_not_called()
    assert model._graph_step(_session(46), None) == "recorded"


def test_interleaved_sessions_replay_independently_and_reject_stale_scratch():
    model = _model()
    model._resident_body = Mock(return_value='eager')
    model._record_graph = lambda s, h, boundaries: dict(session=s, boundaries=boundaries)
    model._replay_graph = lambda s, h, state, **kw: state['session']
    a, b = _session(2), _session(8)
    for session in (a, b):
        assert model._graph_step(session, None) == 'eager'
        session.position += 1
    for session in (b, a):
        assert model._graph_step(session, None) is session
        session.position += 1
    a.position += 1
    assert model._graph_step(a, None) == 'eager'
    model.projection.scratch_generation += 1
    assert model._graph_step(b, None) == 'eager'
    assert len(model._graphs) == 2
    model._drop_graph_state()
    assert not model._graphs


def test_committed_cohort_runs_resident_steps_in_request_order():
    model = _model()
    model.decode_graph = model.resident_decode = True
    model.resident_block = Mock()
    model.projection.supports_shared_head = False
    rows = [(SimpleNamespace(_undo=None, step=lambda t: t * 2), i) for i in (9, 2, 7)]
    assert model.decode_rows(rows) == (18, 4, 14)


def test_generator_close_drops_a_graph_before_the_owned_resources():
    from contextlib import ExitStack

    from hipengine.generation.inkling2_gguf import Inkling2GGUFGenerator

    events = []
    generator = Inkling2GGUFGenerator.__new__(Inkling2GGUFGenerator)
    generator.model = SimpleNamespace(_drop_graph_state=lambda: events.append("graph"))
    owned = ExitStack()
    owned.callback(events.append, "owned")
    generator._owned = owned
    generator.close()
    assert events == ["graph", "owned"]
    generator.model = SimpleNamespace()
    generator._owned = ExitStack()
    generator.close()
    assert events == ["graph", "owned"]
