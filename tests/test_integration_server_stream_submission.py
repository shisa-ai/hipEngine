"""Single-stream queue admission and rollback between role and submission."""
from __future__ import annotations

import asyncio

import pytest

from hipengine.server import ServerConfig, create_app
from tests.support.server_api_fakes import FakeLLM, RealizedGroupArtifactScopedSpeculativeMTPFakeLLM
from tests.support.server_api_support import _sse_payloads
from tests.test_integration_server_stream_admission import _assert_stream_ok, _body, _collect, _start_response


@pytest.mark.parametrize('chat', [False, True], ids=['completion', 'chat'])
def test_single_stream_queue_saturation(chat, monkeypatch):
    fake = FakeLLM(stream_chunks=['ok'])
    app = create_app(ServerConfig(
        model='fake', served_model_name='fake-model', eager_load=False,
        max_queued_requests=1, generation_batch_window_ms=0.0,
    ), llm=fake)
    batcher = app.state.hipengine_generation_batcher
    original_run = batcher._run

    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def held_run():
            entered.set()
            await release.wait()
            await original_run()

        monkeypatch.setattr(batcher, '_run', held_run)
        first = await _start_response(app, chat, _body(chat, 'held-first'))
        task = asyncio.create_task(_collect(first))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert batcher.queue_depth() == 1
            second = await _start_response(app, chat, _body(chat, 'rejected-second'))
            raw = await asyncio.wait_for(_collect(second), timeout=5)
        finally:
            release.set()
            first_raw = await asyncio.wait_for(task, timeout=5)
        _assert_stream_ok(first_raw, chat)
        assert raw.endswith('data: [DONE]\n\n')
        rows = _sse_payloads(raw)
        assert [row['hipengine']['event'] for row in rows] == (['role', 'error'] if chat else ['error'])
        if chat:
            assert rows[0]['choices'][0]['delta'] == {'role': 'assistant'}
        assert rows[-1]['choices'][0]['finish_reason'] == 'error'
        error = rows[-1]['error']
        assert error['message'] == 'generation queue is full'
        assert error['code'] == 'engine_busy' and error['type'] == 'rate_limit_error'
        assert error['hipengine']['status_code'] == 429 and error['hipengine']['retryable'] is True
        routing = error['hipengine']['routing']
        assert routing['requested_model'] == routing['served_model'] == 'fake-model'
        assert routing['reason'] == 'engine_busy'
        assert routing['overload_source'] == 'generation_queue_cap'
        assert routing['max_queued_requests'] == 1
        assert len(fake.stream_calls) == len(fake.calls) == 1
        assert 'held-first' in str(fake.stream_calls[0][0])
        assert batcher.active_requests() == batcher.queue_depth() == 0

    asyncio.run(run())


@pytest.mark.parametrize('explicit', [False, True], ids=['implicit', 'explicit'])
@pytest.mark.parametrize('controlled', [False, True], ids=['grouped', 'controlled'])
def test_chat_stream_rollback_after_role_before_submission(explicit, controlled, monkeypatch):
    fake = RealizedGroupArtifactScopedSpeculativeMTPFakeLLM()
    fake.supports_controlled_streaming = controlled
    app = create_app(ServerConfig(
        model='fake-path', served_model_name='fake-model', eager_load=False,
        speculative_mtp_serving='enabled', generation_batch_window_ms=0.0,
    ), llm=fake)
    batcher = app.state.hipengine_generation_batcher
    original_stream = batcher.stream
    submitted = []

    def record_submission(*args, **kwargs):
        submitted.append(kwargs)
        return original_stream(*args, **kwargs)

    monkeypatch.setattr(batcher, 'stream', record_submission)

    async def run():
        body = dict(_body(True, 'hello'), temperature=0.0, max_tokens=3)
        if explicit:
            body['speculative_mtp'] = True
        response = await _start_response(app, True, body)
        role, = _sse_payloads(await anext(response.body_iterator))
        assert role['choices'][0]['delta'] == {'role': 'assistant'}
        assert not submitted
        app.state.hipengine_mtp_circuit_breaker.disable_new_mtp(reason='mtp_operator_rollback')
        raw = await asyncio.wait_for(_collect(response), timeout=5)
        assert raw.endswith('data: [DONE]\n\n')
        intent, = submitted
        assert intent['route'] == 'speculative_mtp'
        assert intent['route_decision']['request_mode'] == ('explicit' if explicit else 'automatic')
        rows = _sse_payloads(raw)
        if explicit:
            refusal, = rows
            assert refusal['choices'][0]['finish_reason'] == 'error'
            error = refusal['error']
            assert error['code'] == 'speculation_unavailable' and error['param'] == 'speculative_mtp'
            assert error['hipengine']['status_code'] == 503 and error['hipengine']['retryable'] is False
            detail = error['hipengine']['speculative_mtp']
            assert detail['reason'] == 'mtp_operator_rollback'
            assert detail['circuit_breaker']['state'] == 'operator_disabled'
            assert not fake.calls and not fake.stream_calls
        else:
            assert not any(row.get('error') for row in rows)
            done, = [c for row in rows for c in row['choices'] if c.get('finish_reason')]
            shape = done['hipengine']['generation_shape']
            decision = shape['route_decision']
            assert shape['route'] == decision['selected_route'] == 'default'
            assert decision['evidence'] == 'operator_runtime_rollback'
            assert decision['circuit_breaker']['state'] == 'operator_disabled'
            summary = done['hipengine']['speculative_mtp']
            assert summary['effective_route'] == 'default'
            assert summary['used'] is False and summary['draft_tokens'] == 0
            assert summary['requested_route'] == decision['requested_route'] == 'speculative_mtp'
            assert summary['decision_reason'] == decision['reason'] == 'mtp_operator_rollback'
            assert len(fake.stream_calls) == len(fake.calls) == 1
            assert fake.stream_calls[0][1].speculative_mtp_static_eligibility is None
        assert not fake.mtp_calls
        assert batcher.active_requests() == batcher.queue_depth() == 0

    asyncio.run(run())
