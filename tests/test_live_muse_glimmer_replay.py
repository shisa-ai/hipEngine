"""Gfx1151: public AR replay, a short-to-long upgrade and attention recapture."""
from contextlib import closing
from pathlib import Path

import pytest

from hipengine import LLM, SamplingParams
from hipengine.core.memory import memory_stats

TARGET = Path(
    '/models/gguf/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
)


def test_muse_glimmer_replay(hip_test_target_arch, monkeypatch):
    if hip_test_target_arch != 'gfx1151' or not TARGET.is_file():
        pytest.skip('requires gfx1151 and local Muse Glimmer 1.5 weights')
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    before = memory_stats()
    expected = []
    for profile in ('strict', None):
        with closing(LLM(str(TARGET), backend='hip_gfx1151', execution_profile=profile,
                         max_sequence_length=4096, max_active_requests=1,
                         prefix_cache='off', speculative_mtp_serving='off')) as llm:
            assert llm.resolved_execution_profile == (profile or 'production')
            session = llm._get_text_generator()._ensure_session()
            context = None
            for i, (length, count) in enumerate(((128, 9), (128, 33), (2045, 41), (128, 9))):
                prompt = tuple(100 + j % 1000 for j in range(length))
                params = SamplingParams(temperature=0, max_tokens=count, ignore_eos=True)
                result, = llm.generate_detailed([prompt], params)
                ids = result.generated_token_ids
                assert len(ids) == count and tuple(session.history) == prompt + ids[:-1]
                stats = result.telemetry.diagnostics['decode_graph']
                assert not stats['fallback'] and sum(stats['launches'].values()) == count - 1
                if profile == 'strict' or i == 0:
                    assert stats['launches']['hipgraph'] == count - 1
                    assert session._graph_context is None
                else:
                    assert stats['launches']['pm4'] == count - 1
                    graph = session._graph_exec
                    assert graph.launch_attempts == graph.launches and not session._pending_graph
                    if i == 1:
                        context = session._graph_context
                        first = graph
                    if i == 2:
                        assert first.closed and graph is not first
                        assert graph.context_owner is context and context.generations == 2
                    assert context.children == 1
                if profile == 'strict':
                    expected.append(ids)
                else:
                    assert ids == expected[i]
            if context is not None:
                prior = graph.launches
                assert llm.generate([prompt], params) == [result.text]
                assert graph.launches == prior + count - 1
        assert session._closed and not session._pending_graph and not session._graph_exec
        if context is not None:
            assert graph.closed and context.closed and not context.children
    after = memory_stats()
    for key in ('active_allocations', 'current_allocated_bytes'):
        assert before[key] == after[key]
