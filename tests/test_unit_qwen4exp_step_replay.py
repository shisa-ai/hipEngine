"""Replay of a single row owns its queue and advances host mirrors only once."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hipengine.core.pm4.errors import Pm4InspectionError
from hipengine.runtime import qwen4_exp_step_replay as replay


def index(position, pooled):
    return SimpleNamespace(cursor_host=[position], pooled_count_host=[pooled],
                           block_budget=2, compression_ratio=4, complete_blocks=16,
                           reuse_attention_positions_after_append=Mock())


@pytest.mark.parametrize('position,pooled,expected', [
    (3, 0, False), (10, 0, False), (11, 0, None), (11, 2, True),
    (12, 2, None), (12, 3, True), (27, 6, True), (34, 8, True),
])
def test_capture_mode_requires_current_pool(position, pooled, expected):
    ix = index(position, pooled)
    assert replay.capture_mode([ix], position) is expected
    assert replay.capture_mode([ix, index(position + 1, pooled)], position) is None


@pytest.mark.parametrize('slots,injected,override,expected', [
    (1, True, None, 'pm4'), (1, True, 'hipgraph', None), (1, True, 'aql', 'aql'),
    (8, True, None, 'pm4'), (1, False, None, None),
])
def test_transport_policy(monkeypatch, slots, injected, override, expected):
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    if override:
        monkeypatch.setenv('HIPENGINE_SUBMISSION_TRANSPORT', override)
    gr = SimpleNamespace(inject=object() if injected else None)
    layer = SimpleNamespace(attention_gr=gr, ffn_gr=gr)
    batch = SimpleNamespace(runtime=Mock(), backend='hip_gfx1100', state_slots=slots,
                            gdn_bindings={0: layer}, qsa_bindings={1: layer},
                            selection=SimpleNamespace(ordered_c1_workspace=object()))
    owner = replay.create_step_replay(batch)
    assert (owner.options['transport'] if owner else None) == expected


@pytest.mark.parametrize('remaining,expected', [(8, False), (95, False), (96, True), (97, True), (512, True)])
def test_capture_budget_is_per_mode_and_policy(remaining, expected):
    owner = replay.StepReplay(Mock(), 'hip_gfx1151', 'pm4', min_capture_steps=96)
    assert owner.can_run(False, (), remaining) is expected
    owner.entries[False, (), 0] = Mock()
    assert owner.can_run(False, (), 1)
    assert not owner.can_run(False, ('changed',), 1)
    assert not owner.can_run(True, (), 1)
    assert owner.can_run(True, (), remaining) is expected
    # A short context is recorded for every slot at once, a long one for each.
    assert owner.can_run(False, (), 1, 5)
    owner.entries[True, (), 5] = Mock()
    assert owner.can_run(True, (), 1, 5) and not owner.can_run(True, (), 1, 4)


@pytest.mark.parametrize('position,end,sparse,expected', [
    (512, 608, False, 96), (2040, 4096, False, 11), (2051, 2150, True, 99),
    (512, None, False, 0), (3000, 3001, True, 1),
])
def test_capture_span_excludes_transitions_after_the_dense_boundary(position, end, sparse, expected):
    assert replay.capture_span(position, end, sparse, 2051) == expected


def verifier(start, *, capacity=65536, **changes):
    ix = SimpleNamespace(closed=False, count=start, dense_equivalent_limit=2051, compression_ratio=4,
                         pooled_count=start // 4, capacity=capacity)
    return SimpleNamespace(**{**dict(
        backend='hip_gfx1151', mixed_taps=None, qsa_batched_selection=True, index_states=[ix],
        qsa_flash_prefill_policy=SimpleNamespace(split_sparse=True, enabled=False),
        config=SimpleNamespace(attention_head_count=16),
        qsa_prefill_metadata=SimpleNamespace(score_blocks=capacity // 4)), **changes})


@pytest.mark.parametrize('start,rows,expected', [
    (100, 2, (False, 1)), (2046, 5, (False, 1)), (2047, 5, None), (2051, 5, (True, 1024)),
    (4091, 5, (True, 1024)), (4094, 5, (True, 1024)), (4095, 5, (True, 2048)), (50000, 8, (True, 16384)),
])
def test_a_check_scores_as_many_blocks_as_the_context_needs(start, rows, expected):
    plan = replay.verify_replay_plan(verifier(start), start, rows)
    assert (plan and plan[:2]) == expected
    if plan and plan[0]:
        assert (start + rows) // 4 <= plan[1] < (start + rows) // 2


def test_a_check_never_scores_more_blocks_than_there_is_room_for():
    assert replay.verify_replay_plan(verifier(5000, capacity=6000), 5000, 5)[1] == 1500


def test_only_a_kind_of_check_that_comes_often_is_recorded(monkeypatch):
    owner = replay.StepReplay(Mock(), 'hip_gfx1151', 'pm4')
    often = [owner.pays(True, 'five rows') for _ in range(replay.VERIFY_CAPTURE_CHECKS)]
    assert often == [False] * (replay.VERIFY_CAPTURE_CHECKS - 1) + [True]
    assert not owner.pays(True, 'two rows') and not owner.pays(False, 'five rows')
    owner.entries[False, 'two rows', 0] = Mock()  # Recorded before: replayed from the first check.
    assert owner.pays(False, 'two rows')


def test_each_slot_has_its_own_cursors(monkeypatch):
    monkeypatch.setattr(replay, 'create_graph_submission_context', lambda **kw: Mock())
    monkeypatch.setattr(replay, 'create_graph_submission', lambda **kw: Mock())
    owner = replay.StepReplay(Mock(), 'hip_gfx1151', 'pm4')
    ix = index(14, 3)
    ix.cursor_host, ix.pooled_count_host = [2, 14], [0, 3]
    assert replay.capture_mode([ix], 14) is None and replay.capture_mode([ix], 14, 1) is True
    captured = []

    def capture(stream):
        captured.append(stream)
        ix.cursor_host[1] += 1

    owner.run([ix], 14, True, (), capture, slot=1)
    owner.run([ix], 15, True, (), capture, slot=1)
    assert len(captured) == 1 and ix.cursor_host == [2, 16] and ix.pooled_count_host == [0, 4]
    assert set(owner.entries) == {(True, (), 1)}


def test_verify_replay_tracks_tap_owner_and_publishes_only_after_launch(monkeypatch):
    sub, rt = Mock(), Mock()
    monkeypatch.setattr(replay, 'create_graph_submission_context', lambda **kw: Mock())
    monkeypatch.setattr(replay, 'create_graph_submission', lambda **kw: sub)
    owner = replay.StepReplay(rt, 'hip_gfx1100', 'pm4')
    runner = SimpleNamespace(qsa_prefill_metadata=Mock(), index_states=[])

    def layers(stream):
        runner.mixed_taps.captured[7] = 4
        yield from ()
        return 42

    from hipengine.generation.qwen4_dflash2 import MixedTaps
    for _ in range(2):
        taps = runner.mixed_taps = MixedTaps({7: Mock()}, {})
        for pos in (0, 4):
            assert owner.verify(runner, pos, 4, False, 1, (), layers) == 42
            assert taps.captured == {7: 4}
            taps.captured.clear()
    assert (owner.captures, owner.replays) == (2, 2)
    sub.launch.side_effect = RuntimeError('failed')
    with pytest.raises(RuntimeError, match='failed'):
        owner.verify(runner, 8, 4, False, 1, (), layers)
    assert not taps.captured
    owner.close()


def test_replay_publishes_cursors_once_and_retires_children_first(monkeypatch):
    events = []
    context, sub, rt = Mock(), Mock(), Mock()
    context.close.side_effect = lambda: events.append('context')
    sub.close.side_effect = lambda: events.append('child')
    rt.stream_create.return_value = 7
    rt.stream_end_capture.return_value = 12
    monkeypatch.setattr(replay, 'create_graph_submission_context', lambda **kw: context)
    monkeypatch.setattr(replay, 'create_graph_submission', lambda **kw: sub)
    owner = replay.StepReplay(rt, 'hip_gfx1100', 'pm4')
    ix = index(14, 3)

    def capture(stream):
        assert stream == 7 and ix.capture_step and replay.AR_CAPTURE.get()
        ix.cursor_host[0] += 1

    owner.run([ix], 14, True, (), capture)
    assert not replay.AR_CAPTURE.get()
    assert not ix.capture_step and ix.cursor_host == [15]
    owner.run([ix], 15, True, (), capture)
    assert ix.cursor_host == [16] and ix.pooled_count_host == [4]
    ix.reuse_attention_positions_after_append.assert_called_once()
    assert sub.launch.call_count == 2
    sub.launch.side_effect = RuntimeError('submission failed')
    with pytest.raises(RuntimeError, match='submission failed'):
        owner.run([ix], 16, True, (), capture)
    assert ix.cursor_host == [16]
    owner.close()
    owner.close()
    assert events == ['child', 'context']
    rt.graph_destroy.assert_called_once_with(12)
    rt.stream_destroy.assert_called_once_with(7)


def test_a_recording_scores_the_context_and_not_the_window():
    from types import SimpleNamespace

    from hipengine.runtime.qwen4_exp_batch_runner import Qwen4ExpGGUFBatchRunner

    def scored(longest, window):
        owner = SimpleNamespace(index_states=[SimpleNamespace(compression_ratio=4, complete_blocks=window // 4)])
        return Qwen4ExpGGUFBatchRunner._blocks_to_score(owner, longest)

    # Position 4,098 is the last with 1,024 whole blocks.
    assert [scored(at, 262_144) for at in (2_048, 4_098, 4_099, 8_194, 8_195, 31_269, 262_143)] == [
        1_024, 1_024, 2_048, 2_048, 4_096, 8_192, 65_536]
    assert [scored(at, 4_352) for at in (2_048, 4_098, 4_099, 4_351)] == [1_024, 1_024, 1_088, 1_088]


def test_only_a_shape_of_several_rows_that_comes_often_is_recorded():
    owner = replay.StepReplay(Mock(), 'hip_gfx1151', 'pm4')
    assert [owner.often('two') for _ in range(replay.ROWS_CAPTURE_STEPS)] == [False] * (
        replay.ROWS_CAPTURE_STEPS - 1) + [True]
    assert not owner.often('three')


def test_a_frequent_shape_takes_the_place_of_the_rarest(monkeypatch):
    """Else the first shapes keep all places, and a shape that comes later runs unrecorded for good."""

    made = []

    def submission(**kw):
        made.append(Mock())
        return made[-1]

    monkeypatch.setattr(replay, 'create_graph_submission_context', lambda **kw: Mock())
    monkeypatch.setattr(replay, 'create_graph_submission', submission)
    monkeypatch.setattr(replay, 'MOST_ROWS_RECORDINGS', 3)
    owner = replay.StepReplay(Mock(), 'hip_gfx1151', 'pm4')

    def step(key, times=1):
        for _ in range(times):
            if owner.often(key):
                owner.run_rows(key, lambda stream: key, single=False)

    single = Mock()  # The recording of a single request has a place of its own.
    owner.entries[(True, ())], owner.outputs[(True, ())] = single, None
    step('often', 200)
    step('rare', 30)
    step('some', 60)
    assert owner.recorded_rows == {'often', 'rare', 'some'} and len(made) == 3
    step('new', 60)
    assert 'new' not in owner.entries, "it has not come twice as often as the rarest"
    step('new')
    assert owner.recorded_rows == {'often', 'some', 'new'} and set(owner.outputs) == {*owner.recorded_rows, (True, ())}
    made[1].close.assert_called_once()
    assert not single.close.called and not made[0].close.called and not made[2].close.called
    # What was frequent long ago gives way too.
    monkeypatch.setattr(replay, 'ROWS_MEMORY', 100)
    owner._until_fade = 100
    step('new', 600)
    step('rare', 100)
    assert owner.recorded_rows == {'rare', 'new', 'often'} or owner.recorded_rows == {'rare', 'new', 'some'}
    owner.close()
    assert not owner.recorded_rows and not owner.entries


def test_a_recorded_step_of_several_rows_says_when_the_caller_must_advance(monkeypatch):
    submission = Mock()
    monkeypatch.setattr(replay, 'create_graph_submission_context', lambda **kw: Mock())
    monkeypatch.setattr(replay, 'create_graph_submission', lambda **kw: submission)
    owner, seen = replay.StepReplay(Mock(), 'hip_gfx1151', 'pm4'), []

    def execute(stream):
        seen.append((replay.RECORDING.get(), replay.AR_CAPTURE.get()))
        return 42

    assert owner.run_rows('two', execute, single=False) == (42, True)
    assert owner.run_rows('two', execute, single=False) == (42, False)
    assert owner.run_rows('one', execute, single=True) == (42, True)
    assert seen == [(True, False), (True, True)] and not replay.RECORDING.get()
    assert submission.launch.call_count == 3 and owner.recorded_rows == {'one', 'two'}


def test_a_shape_the_transport_cannot_hold_runs_unrecorded_from_then_on(monkeypatch):
    monkeypatch.setattr(replay, 'create_graph_submission_context', lambda **kw: Mock())
    monkeypatch.setattr(replay, 'create_graph_submission', Mock(side_effect=Pm4InspectionError('a memory fill')))
    monkeypatch.setattr(replay, 'ROWS_CAPTURE_STEPS', 1)
    owner = replay.StepReplay(Mock(), 'hip_gfx1151', 'pm4')
    assert owner.often('two')
    with pytest.raises(replay.CannotRecord, match='a memory fill'):
        owner.run_rows('two', lambda stream: 42, single=False)
    assert not owner.often('two') and not owner.entries and not owner.recorded_rows
    assert not replay.RECORDING.get()
