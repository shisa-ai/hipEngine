"""Provider-declared controls must reach actual resident MTP through HTTP."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.support.server_api_support import EXPLICIT
from hipengine.server import create_app
from tests.test_integration_server_sampled_speculation import ResidentLLM
from tests.test_integration_server_speculative_provider import _config
from tests.test_unit_qwen4exp_mtp_resident_sampling import driver
from tests.test_unit_qwen4exp_mtp_structured import ByteTokenizer, TOOL, CALL


@pytest.fixture(autouse=True)
def _request_owned_c1_path(monkeypatch):
    """These cases drive the request-owned c1 path with a stand-in resident.

    The shared Flash-Next decode batch is the default; its own suite is
    ``tests/test_unit_qwen4exp_ar_batch_decode.py``.
    """

    from tests._qwen4_exp_c1_control import select_request_owned_c1
    select_request_owned_c1(monkeypatch)


def setup(monkeypatch, text, *, invalid_argmax=False):
    api, target, draft = driver(monkeypatch)
    model = api.inner
    model.tokenizer = ByteTokenizer()
    model._grammar_tokenizer = model.tokenizer.grammar
    # Byte pieces must not be decoded separately when generating Japanese.
    model.tokenizer.decode_token_bytes = lambda i: bytes([i]) if i < 256 else model.tokenizer.decode((i,)).encode()
    target.max_sequence_length = draft.max_sequence_length = 4096
    # ResidentLLM owns the only service; the tests' ``close()`` stops its thread.
    llm = ResidentLLM(api)
    service = llm.api
    llm.tokenize, llm.detokenize = model.tokenize, model.detokenize
    llm.count_tokens = model.count_tokens
    from hipengine.chat.qwen4_exp import Qwen4ExpReasoningParser
    model.chat_reasoning_parser = Qwen4ExpReasoningParser(model.tokenizer)
    def render(messages, **kwargs):
        return llm.render_chat_prompt(messages, **kwargs) + ('<think>' if kwargs.get('enable_thinking') else '')
    monkeypatch.setattr(model, 'render_chat_prompt', render)
    original = target.prefill_append
    def prefill(ids, **kwargs):
        target.prompt_length = len(target.history) + len(ids)
        return original(ids, **kwargs)
    monkeypatch.setattr(target, 'prefill_append', prefill)
    ids = (*model.tokenizer.encode(text), 256)
    def scores():
        logits = np.full(261, -20., dtype=np.float32)
        index = max(0, len(target.history) - target.prompt_length)
        logits[ids[min(index, len(ids) - 1)]] = 20.
        if invalid_argmax:
            logits[ord('!')] = 40.
        return logits
    target.scores = scores
    draft.candidate = ord('x')
    cfg = _config(speculative_provider='qwen4_exp_mtp', speculative_candidate_budget=3,
                  speculative_mtp_serving='opt_in', speculative_mtp_thinking='hard')
    return service, llm, target, draft, cfg


def extract(response, stream):
    assert response.status_code == 200, response.text
    if not stream:
        body = response.json()
        choice = body['choices'][0]
        return choice, {**body['hipengine'], **choice.get('hipengine', {})}, [body]
    payloads = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: {')]
    assert payloads and not any('error' in p for p in payloads), response.text
    terminal, = [c for p in payloads for c in p.get('choices', []) if c.get('finish_reason')]
    return terminal, terminal['hipengine'], payloads


def prove_mtp(llm, target, draft, extra, spelling):
    assert not llm.ar_calls, 'AR fallback cannot qualify an MTP control'
    assert any(c[0] == 'verify' for c in target.calls)
    assert extra['generation_shape']['route'] == spelling
    assert extra['speculative_mtp']['used'] is True
    assert extra['timing']['mtp_cycles_count'] > 0
    assert extra['timing']['mtp_generated_draft_tokens'] > 0
    assert target.position == draft.position


@pytest.mark.parametrize('spelling', ['speculative', 'speculative_mtp'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('temperature', [0., .8])
@pytest.mark.parametrize('logprobs', [False, True])
@pytest.mark.parametrize('kind,text,controls,visible,finish', [
    ('ascii_stop', 'alphaENDignored', {'stop': 'END'}, 'alpha', 'stop'),
    ('japanese_stop', '回答。終わり尾', {'stop': ['終わり', 'never']}, '回答。', 'stop'),
    ('alternate_eos', 'abcdXtail', {'eos_token_id': ord('X')}, 'abcd', 'stop'),
    ('ignore_eos', 'abc</s>def', {'ignore_eos': True, 'max_tokens': 7}, 'abcdef', 'length'),
    ('min_tokens', 'ab</s>def', {'min_tokens': 5, 'eos_token_id': 256}, None, 'stop'),
])
def test_stops_and_eos_execute_mtp(monkeypatch, spelling, stream, temperature, logprobs, kind, text, controls, visible, finish):
    api, llm, target, draft, cfg = setup(monkeypatch, text)
    body = dict(model='fake-model', prompt='request', max_tokens=50, temperature=temperature,
                seed=41, stream=stream, **{spelling: True})
    if logprobs:
        body['logprobs'] = 2
    body.update(controls)
    if stream:
        body['stream_options'] = dict(include_usage=True, include_hipengine=True)
    try:
        with TestClient(create_app(cfg, llm=llm)) as client:
            response = client.post('/v1/completions', json=body)
        choice, extra, payloads = extract(response, stream)
        prove_mtp(llm, target, draft, extra, spelling)
        output = ''.join(c.get('text', '') for p in payloads for c in p.get('choices', []))
        if visible is not None:
            assert output == visible
        assert choice['finish_reason'] == finish
        if kind == 'min_tokens':
            assert len(extra['generated_token_ids']) >= 5
            assert 256 not in extra['generated_token_ids'][:4]
        if logprobs:
            entries = [c['logprobs'] for p in payloads for c in p.get('choices', []) if c.get('logprobs')]
            raw = b''.join(bytes(piece) for e in entries for piece in e['hipengine']['token_bytes'])
            assert raw.decode(errors='replace') == output
    finally:
        api.close()


@pytest.mark.parametrize('chat', [False, True])
@pytest.mark.parametrize('spelling', ['speculative', 'speculative_mtp'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('logprobs', [False, True])
def test_text_stop_not_matching_standalone_tokenization_never_leaks(monkeypatch, chat, spelling, stream, logprobs):
    api, llm, target, draft, cfg = setup(monkeypatch, 'alphaENDignored')
    tokenize = llm.tokenize
    # Real BPE tokenization of a standalone stop can differ from its in-context
    # token sequence. Force that case while keeping normal prompt tokenization.
    llm.tokenize = lambda text, **kw: [259, 260] if text == 'END' else tokenize(text, **kw)
    body = dict(model='fake-model', max_tokens=40, temperature=0, stop='END', stream=stream, **{spelling: True})
    if logprobs:
        body.update({'logprobs': True, 'top_logprobs': 2} if chat else {'logprobs': 2})
    if chat:
        body.update(messages=[dict(role='user', content='request')], enable_thinking=False)
    else:
        body['prompt'] = 'request'
    if stream:
        body['stream_options'] = dict(include_usage=True, include_hipengine=True)
    try:
        with TestClient(create_app(cfg, llm=llm)) as client:
            response = client.post('/v1/chat/completions' if chat else '/v1/completions', json=body)
        choice, extra, payloads = extract(response, stream)
        prove_mtp(llm, target, draft, extra, spelling)
        text = ''.join(((c.get('delta') or c.get('message') or {}).get('content') or '') if chat else c.get('text', '')
                       for p in payloads for c in p.get('choices', []))
        assert text == 'alpha'
        if stream:
            assert not llm.speculative_calls, 'text stops must not route to buffered generation'
        if logprobs:
            entries = [c['logprobs'] for p in payloads for c in p.get('choices', []) if c.get('logprobs')]
            pieces = [t['bytes'] for e in entries for t in e['content']] if chat else [b for e in entries for b in e['hipengine']['token_bytes']]
            assert b''.join(bytes(b) for b in pieces).decode() == text
        assert choice['finish_reason'] == 'stop'
        assert extra['generated_token_ids']
        usage = next(p['usage'] for p in reversed(payloads) if p.get('usage'))
        assert usage['completion_tokens'] == len(extra['generated_token_ids'])
    finally:
        api.close()


def test_queue_does_not_coalesce_hard_and_hint_policies():
    from hipengine import SamplingParams
    from hipengine.server.batcher import _GenerationBatcher, _QueuedGeneration
    batcher = _GenerationBatcher(engine_factory=lambda: None, batch_window_seconds=0)
    hard = _QueuedGeneration(('prompt',), SamplingParams(), route='speculative_mtp', intent=EXPLICIT, thinking_policy='hard')
    hint = _QueuedGeneration(('prompt',), SamplingParams(), route='speculative_mtp', intent=EXPLICIT, thinking_policy='hint')
    assert batcher._group_key(hard) != batcher._group_key(hint)


@pytest.mark.parametrize('text', ['', 'Calling tools now.'])
def test_buffered_tool_logprobs_publish_once_across_calls_and_fragments(text):
    from hipengine.server.sse import _chat_stream_parsed
    from hipengine.server.chat_output import _ParsedChatOutput, _ParsedToolCall
    logs = {'content': [{'token': '<tool_call>', 'bytes': list(b'<tool_call>'), 'logprob': 0.0}]}
    calls = tuple(_ParsedToolCall(f'call_{i}', 'ping', json.dumps({'data': 'x' * 3000})) for i in range(2))
    events = list(_chat_stream_parsed('id', 0, 'model', _ParsedChatOutput(text, calls), 'stop', logprobs=logs))
    choices = [c for event in events for c in json.loads(event.removeprefix('data: '))['choices']]
    assert [c['logprobs'] for c in choices if c.get('logprobs')] == [logs]
    assert sum(bool(c.get('delta', {}).get('tool_calls')) for c in choices) > 2


SCHEMA = {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': {'const': {'x': 7}}}}


@pytest.mark.parametrize('spelling', ['speculative', 'speculative_mtp'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('temperature', [0., .8])
@pytest.mark.parametrize('logprobs', [False, True])
@pytest.mark.parametrize('kind,text,controls', [
    ('schema_bound', '{"x":7}', {'response_format': SCHEMA, 'max_tokens': 7}),
    ('required_tool', CALL, {'tools': [TOOL], 'tool_choice': 'required', 'parallel_tool_calls': False}),
    ('auto_tool', CALL, {'tools': [TOOL], 'tool_choice': 'auto', 'parallel_tool_calls': False}),
    ('auto_answer', '{"x":7}', {'tools': [TOOL], 'tool_choice': 'auto', 'response_format': SCHEMA}),
    ('hard_thinking', 'ab</think>{"x":7}', {'response_format': SCHEMA, 'enable_thinking': True,
                                          'hard_think_cap': 2, 'min_answer_tokens': 7}),
])
def test_structured_chat_controls_execute_mtp(monkeypatch, spelling, stream, temperature, logprobs, kind, text, controls):
    api, llm, target, draft, cfg = setup(monkeypatch, text, invalid_argmax=kind not in ('hard_thinking', 'auto_tool'))
    body = dict(model='fake-model', messages=[dict(role='user', content='request')], max_tokens=80,
                temperature=temperature, seed=41,
                enable_thinking=False, stream=stream, **{spelling: True})
    if logprobs:
        body.update(logprobs=True, top_logprobs=2)
    body.update(controls)
    if stream:
        body['stream_options'] = dict(include_usage=True, include_hipengine=True)
    try:
        with TestClient(create_app(cfg, llm=llm)) as client:
            response = client.post('/v1/chat/completions', json=body)
        choice, extra, payloads = extract(response, stream)
        prove_mtp(llm, target, draft, extra, spelling)
        messages = [c.get('delta', c.get('message', {})) for p in payloads for c in p.get('choices', [])]
        if kind in ('required_tool', 'auto_tool'):
            calls = [call for m in messages for call in m.get('tool_calls', [])]
            assert ''.join(call['function'].get('name', '') for call in calls) == 'ping'
            assert json.loads(''.join(call['function'].get('arguments', '') for call in calls)) == {}
            assert choice['finish_reason'] == 'tool_calls'
            if logprobs:
                entries = [token for p in payloads for c in p.get('choices', [])
                           for token in (c.get('logprobs') or {}).get('content', [])]
                assert entries, 'tool SSE must not discard requested raw model logprobs'
                raw = bytes(b for token in entries for b in token['bytes']).decode()
                assert raw == CALL
        else:
            assert json.loads(''.join(m.get('content') or '' for m in messages)) == {'x': 7}
            assert choice['finish_reason'] == 'stop'
        if kind == 'hard_thinking':
            assert extra['speculative_mtp']['thinking_policy'] == 'hard'
            assert extra['speculative_mtp']['thinking_controls'] == 'hard_controls_preserved'
            assert ''.join(m.get('reasoning_content') or '' for m in messages) == 'ab'
            details = extra['finish_details']
            assert details['reasoning_tokens'] <= 3
            assert details['phase'] == 'answer'
    finally:
        api.close()


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('request_policy', [None, 'auto', 'hint'])
def test_auto_keeps_the_budget_when_the_provider_verifies_it(monkeypatch, stream, request_policy):
    # The model keeps reasoning past the cap. Relaxing the budget would let it
    # reason through max_tokens; this provider verifies the budget itself, so
    # auto resolves to hard, the cap closes reasoning, and MTP still runs. An
    # explicit hint is honored: the budget is relaxed and reasoning runs on.
    api, llm, target, draft, _ = setup(monkeypatch, 'abcdefgh</think>ok')
    cfg = _config(speculative_provider='qwen4_exp_mtp', speculative_candidate_budget=3,
                  speculative_mtp_serving='opt_in')
    assert cfg.speculative_mtp_thinking == 'auto'
    body = dict(model='fake-model', messages=[dict(role='user', content='request')], max_tokens=40,
                temperature=0, enable_thinking=True, hard_think_cap=2, min_answer_tokens=4,
                stream=stream,
                speculative_mtp=True if request_policy is None else {'enabled': True, 'thinking': request_policy})
    if stream:
        body['stream_options'] = dict(include_usage=True, include_hipengine=True)
    try:
        with TestClient(create_app(cfg, llm=llm)) as client:
            response = client.post('/v1/chat/completions', json=body)
        choice, extra, payloads = extract(response, stream)
        prove_mtp(llm, target, draft, extra, 'speculative_mtp')
        messages = [c.get('delta', c.get('message', {})) for p in payloads for c in p.get('choices', [])]
        reasoning = ''.join(m.get('reasoning_content') or '' for m in messages)
        details = extra['finish_details']
        if request_policy == 'hint':
            assert reasoning == 'abcdefgh'
            assert not details.get('forced_close')
            assert extra['speculative_mtp']['thinking_policy'] == 'hint'
            assert extra['speculative_mtp']['thinking_controls'] == 'prompt_hint_only'
        else:
            assert reasoning == 'ab'
            assert details['forced_close'] is True
            assert details['budget_pressure'] == 'hard_close'
            assert extra['speculative_mtp']['thinking_policy'] == 'hard'
            assert extra['speculative_mtp']['thinking_controls'] == 'hard_controls_preserved'
    finally:
        api.close()


JSON_OBJECT_FORMAT = {'type': 'json_object'}
JSON_OBJECT_SCHEMA = {
    'type': 'json_schema',
    'json_schema': {
        'name': 'result',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {'x': {'type': 'integer'}},
            'required': ['x'],
            'additionalProperties': False,
        },
    },
}


def capture_mtp_dispatch(monkeypatch, llm):
    """Record the SamplingParams that actually reach the resident MTP engine."""
    dispatched = []
    generate = llm.generate_speculative_mtp_detailed
    stream = llm.stream_speculative_mtp_detailed

    def generate_and_capture(prompts, sampling_params=None):
        dispatched.append(sampling_params)
        return generate(prompts, sampling_params)

    def stream_and_capture(prompt, sampling_params=None):
        dispatched.append(sampling_params)
        yield from stream(prompt, sampling_params)

    monkeypatch.setattr(llm, 'generate_speculative_mtp_detailed', generate_and_capture)
    monkeypatch.setattr(llm, 'stream_speculative_mtp_detailed', stream_and_capture)
    return dispatched


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('response_format,cap', [
    (None, 2),
    (JSON_OBJECT_FORMAT, 2),
    (JSON_OBJECT_SCHEMA, 2),
    (JSON_OBJECT_FORMAT, 32),
], ids=['omitted', 'json_object', 'json_schema_object', 'nonbinding'])
def test_hint_mtp_reports_dispatched_controls_and_json_force_close(
    monkeypatch, stream, response_format, cap,
):
    api, llm, target, draft, cfg = setup(monkeypatch, 'ab</think>{"x":7}')
    dispatched = capture_mtp_dispatch(monkeypatch, llm)
    body = dict(
        model='fake-model',
        messages=[dict(role='user', content='request')],
        max_tokens=80,
        temperature=0,
        enable_thinking=True,
        hard_think_cap=cap,
        min_answer_tokens=7,
        stream=stream,
        speculative_mtp={'enabled': True, 'thinking': 'hint'},
    )
    if response_format is not None:
        body['response_format'] = response_format
    if stream:
        body['stream_options'] = dict(include_usage=True, include_hipengine=True)
    try:
        with TestClient(create_app(cfg, llm=llm)) as client:
            response = client.post('/v1/chat/completions', json=body)
        choice, extra, payloads = extract(response, stream)
        prove_mtp(llm, target, draft, extra, 'speculative_mtp')
        assert len(dispatched) == 1
        sampling = dispatched[0]
        assert sampling is not None
        messages = [c.get('delta', c.get('message', {})) for p in payloads for c in p.get('choices', [])]
        reasoning = ''.join(m.get('reasoning_content') or '' for m in messages)
        content = ''.join(m.get('content') or '' for m in messages)
        details = extra['finish_details']
        summary = extra['speculative_mtp']
        assert summary['thinking_policy'] == 'hint'
        assert choice['finish_reason'] == 'stop'
        assert reasoning == 'ab'
        assert content == '{"x":7}'
        if response_format is None:
            assert sampling.thinking_hard_token_cap is None
            assert sampling.thinking_close_token_ids == ()
            assert sampling.json_object_close_forcing is False
            assert not details.get('forced_close')
            assert details.get('budget_pressure') is None
            assert summary['thinking_controls'] == 'prompt_hint_only'
        else:
            # json_object and a root-object schema activate JSON close forcing;
            # the fixture's const-only schema did not, so this is the
            # precondition for retaining the budget under an explicit hint.
            assert sampling.json_object_close_forcing is True
            assert sampling.thinking_hard_token_cap == cap
            assert sampling.thinking_close_token_ids
            if cap == 2:
                assert details['forced_close'] is True
                assert details['budget_pressure'] == 'hard_close'
            else:
                assert not details.get('forced_close')
            assert details['phase'] == 'answer'
            assert summary['thinking_controls'] == 'hard_controls_preserved'
    finally:
        api.close()


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('request_policy', [None, 'auto', 'hard'], ids=['auto_default', 'auto', 'hard'])
def test_mtp_without_thinking_budget_reports_not_applicable_controls(
    monkeypatch, stream, request_policy,
):
    api, llm, target, draft, _ = setup(monkeypatch, 'ab</think>{"x":7}')
    cfg = _config(
        speculative_provider='qwen4_exp_mtp',
        speculative_candidate_budget=3,
        speculative_mtp_serving='opt_in',
        speculative_mtp_thinking='auto',
    )
    assert cfg.speculative_mtp_thinking == 'auto'
    dispatched = capture_mtp_dispatch(monkeypatch, llm)
    body = dict(
        model='fake-model',
        messages=[dict(role='user', content='request')],
        max_tokens=80,
        temperature=0,
        enable_thinking=False,
        stream=stream,
        speculative_mtp=(
            True if request_policy is None
            else {'enabled': True, 'thinking': request_policy}
        ),
    )
    if stream:
        body['stream_options'] = dict(include_usage=True, include_hipengine=True)
    try:
        with TestClient(create_app(cfg, llm=llm)) as client:
            response = client.post('/v1/chat/completions', json=body)
        choice, extra, payloads = extract(response, stream)
        prove_mtp(llm, target, draft, extra, 'speculative_mtp')
        assert len(dispatched) == 1
        sampling = dispatched[0]
        assert sampling is not None
        assert sampling.thinking_hard_token_cap is None
        assert sampling.thinking_close_token_ids == ()
        assert sampling.json_object_close_forcing is False
        details = extra['finish_details']
        assert not details.get('forced_close')
        assert details.get('budget_pressure') is None
        assert choice['finish_reason'] == 'stop'
        summary = extra['speculative_mtp']
        assert summary['thinking_policy'] == 'hard'
        assert summary['thinking_controls'] == 'not_applicable'
    finally:
        api.close()
