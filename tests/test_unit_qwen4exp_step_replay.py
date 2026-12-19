"""One-slot replay owns its queue and advances host mirrors only once."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
    (2, True, None, None), (1, False, None, None),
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
    owner.entries[False, ()] = Mock()
    assert owner.can_run(False, (), 1)
    assert not owner.can_run(False, ('changed',), 1)
    assert not owner.can_run(True, (), 1)
    assert owner.can_run(True, (), remaining) is expected


@pytest.mark.parametrize('position,end,sparse,expected', [
    (512, 608, False, 96), (2040, 4096, False, 11), (2051, 2150, True, 99),
    (512, None, False, 0), (3000, 3001, True, 1),
])
def test_capture_span_excludes_transitions_after_the_dense_boundary(position, end, sparse, expected):
    assert replay.capture_span(position, end, sparse, 2051) == expected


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
            assert owner.verify(runner, pos, 4, False, (), layers) == 42
            assert taps.captured == {7: 4}
            taps.captured.clear()
    assert (owner.captures, owner.replays) == (2, 2)
    sub.launch.side_effect = RuntimeError('failed')
    with pytest.raises(RuntimeError, match='failed'):
        owner.verify(runner, 8, 4, False, (), layers)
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
