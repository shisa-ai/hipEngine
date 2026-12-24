"""Host-only target graph warmup cache ownership."""
from types import SimpleNamespace

import pytest

from hipengine.runtime.gguf_target_graph_alias import (
    clear_native_target_graph_aliases, native_target_graph_alias, set_native_target_graph_alias,
)
from hipengine.runtime import gguf_native_spec_cycle as cycle
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession


@pytest.mark.parametrize('budget', range(1, 8))
@pytest.mark.parametrize('suffix', ['', '_n2', '_n2_sampled'])
def test_alias_store_keeps_capture_identities_and_sessions_separate(budget, suffix):
    first = object.__new__(Qwen35GGUFResidentSession)
    second = object.__new__(Qwen35GGUFResidentSession)
    name = f'_native_spec_b{budget}_target_graph{suffix}'
    graph = object()
    assert getattr(first, name) is None
    setattr(first, name, graph)
    assert getattr(first, name) is graph
    assert native_target_graph_alias(
        first, budget, device_accept=bool(suffix), sampled=suffix.endswith('_sampled'),
    ) is graph
    assert getattr(second, name) is None
    assert name not in first.__dict__
    assert len(first._native_target_graph_aliases) == 1
    other = '_n2' if not suffix else ''
    assert getattr(first, f'_native_spec_b{budget}_target_graph{other}') is None
    setattr(first, name, None)
    assert first._native_target_graph_aliases == {}


def test_keyed_clear_removes_only_retired_graph_across_aliases():
    session = object.__new__(Qwen35GGUFResidentSession)
    retired, peer = object(), object()
    for budget in (1, 4, 7):
        set_native_target_graph_alias(session, budget, retired, device_accept=True)
    set_native_target_graph_alias(session, 4, peer, device_accept=True, sampled=True)
    clear_native_target_graph_aliases(session, retired)
    clear_native_target_graph_aliases(session, retired)
    assert session._native_target_graph_aliases == {(4, True, True): peer}
    assert session._native_spec_b4_target_graph_n2 is None
    assert session._native_spec_b4_target_graph_n2_sampled is peer


def test_eviction_close_failure_keeps_graph_reachable_for_retry(monkeypatch):
    monkeypatch.setattr(cycle, '_NATIVE_TARGET_GRAPH_CACHE_MAX_ENTRIES', 1)
    session = SimpleNamespace()
    events = []
    failing = True
    def close():
        if failing:
            raise RuntimeError('injected close failure')
        events.append('closed')
    first = SimpleNamespace(close=close)
    second = SimpleNamespace(close=lambda: None)
    first_key = (1, True, 256, False)
    second_key = (2, True, 256, False)
    cycle._cache_native_target_graph(session, first_key, first)
    with pytest.raises(RuntimeError, match='injected close failure'):
        cycle._cache_native_target_graph(session, second_key, second)
    assert session._native_spec_target_graphs[first_key] is first
    assert session._native_spec_target_graphs[second_key] is second
    failing = False
    cycle._cache_native_target_graph(session, second_key, second)
    assert events == ['closed']
    assert session._native_spec_target_graphs == {second_key: second}


def test_same_key_replacement_closes_previous_graph_once():
    session = SimpleNamespace()
    closed = []
    first = SimpleNamespace(close=lambda: closed.append('first'))
    second = SimpleNamespace(close=lambda: closed.append('second'))
    key = (2, True, 256, False)
    cycle._cache_native_target_graph(session, key, first)
    cycle._cache_native_target_graph(session, key, first)
    assert closed == []
    cycle._cache_native_target_graph(session, key, second)
    assert closed == ['first']
    assert session._native_spec_target_graphs == {key: second}


def test_warmup_uses_bounded_cache_insertion(monkeypatch):
    monkeypatch.setattr(cycle, '_NATIVE_TARGET_GRAPH_CACHE_MAX_ENTRIES', 1)
    session = object.__new__(Qwen35GGUFResidentSession)
    session._capture_prefill_gdn_for_call = lambda value: False
    closed = []
    graphs = []
    def capture(tokens, **kwargs):
        graph = SimpleNamespace(context_limit=256, closed=False)
        graph.close = lambda: closed.append(len(tokens))
        graphs.append(graph)
        return graph
    session.capture_native_spec_target_graph = capture
    assert session.prepare_native_spec_target_graph((1, 2), request_id=1)
    assert session.prepare_native_spec_target_graph((1, 2, 3), request_id=1, sampled_accept=True)
    assert len(session._native_spec_target_graphs) == 1
    assert closed == [2]
    assert list(session._native_spec_target_graphs.values()) == [graphs[-1]]


@pytest.mark.parametrize("grows", (True, False))
def test_a_deeper_capture_restores_the_graphs_its_buffer_growth_closed(grows):
    session = object.__new__(Qwen35GGUFResidentSession)
    session._capture_prefill_gdn_for_call = lambda value: False
    captured, live = [], []

    def capture(tokens, *, sampled_accept, **kwargs):
        drafts = len(tokens) - 1
        if grows and drafts > max((graph.drafts for graph in live), default=drafts):
            for graph in tuple(live):
                graph.close()
        graph = SimpleNamespace(context_limit=256, closed=False, drafts=drafts,
                                compatible_with=lambda *a, **k: True)

        def close():
            if graph.closed:
                return
            graph.closed = True
            live.remove(graph)
            cycle.clear_native_target_graph_aliases(session, graph)

        graph.close = close
        live.append(graph)
        captured.append((drafts, sampled_accept))
        return graph

    session.capture_native_spec_target_graph = capture
    session.prepare_native_spec_target_graph((5, 0, 0, 0), request_id=1)
    session.prepare_native_spec_target_graph((5, 0, 0, 0), request_id=1, sampled_accept=True)
    session.prepare_native_spec_target_graph((5, 0, 0, 0, 0, 0), request_id=1)

    first = [(3, False), (3, True), (5, False)]
    assert captured == first + ([(3, False), (3, True)] if grows else [])
    for drafts, sampled in first:
        graph = cycle.native_target_graph_alias(
            session, drafts, device_accept=True, sampled=sampled)
        assert graph.drafts == drafts and not graph.closed
