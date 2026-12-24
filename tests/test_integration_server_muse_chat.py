"""Exercise Muse chat over HTTP without requiring weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from hipengine.chat.muse_glimmer import MuseGlimmerReasoningParser, MuseGlimmerToolParser
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
from hipengine.server.api import create_app
from hipengine.server.config import ServerConfig


class MuseEngine:
    max_sequence_length = None
    vision_uses_chat_template = MuseGlimmerGGUFGenerator.vision_uses_chat_template
    vision_prompt_marker = MuseGlimmerGGUFGenerator.vision_prompt_marker
    vision_chat_media_parts = MuseGlimmerGGUFGenerator.vision_chat_media_parts

    def generate_multimodal_detailed(self, prompt, media, sampling):
        from hipengine.generation.registry import GenerationOutput
        self.prompt = prompt
        return GenerationOutput(text=self.reply, generated_token_ids=(1, 2))

    def __init__(self, reply):
        self.reply = reply
        target = object.__new__(MuseGlimmerGGUFGenerator)
        # The media route reads the generator's capability, just like LLM.
        target.vision_model_path = 'fake-mmproj.gguf'
        target.chat_tool_parser = MuseGlimmerToolParser()
        target.chat_reasoning_parser = MuseGlimmerReasoningParser(
            SimpleNamespace(decode=lambda ids, skip_special=False: '<|start|>assistant')
        )
        self._text_generator = target

    @property
    def supports_vision(self):
        return self._text_generator.supports_vision

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, prompts, sampling_params):
        self.prompt = prompts[0]
        self.sampling = sampling_params
        return [SimpleNamespace(text=self.reply, generated_token_ids=(1, 2))]


def test_muse_image_chat():
    import base64
    import io
    from PIL import Image

    image = io.BytesIO()
    Image.new('RGB', (32, 32)).save(image, 'PNG')
    url = 'data:image/png;base64,' + base64.b64encode(image.getvalue()).decode()
    engine = MuseEngine(' to=user<|message|>black')
    config = ServerConfig(model='fake', served_model_name='muse', eager_load=False,
                          startup_chat_smoke=False, startup_scratch_probe=False)
    with TestClient(create_app(config, llm=engine)) as client:
        response = client.post('/v1/chat/completions', json={
            'model': 'muse', 'max_tokens': 10, 'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': url}},
                {'type': 'text', 'text': 'color?'},
            ]}],
        })
    assert response.status_code == 200, response.text
    assert '<|patch|>' in engine.prompt and engine.prompt.endswith('<|start|>assistant')
    assert response.json()['choices'][0]['message']['content'] == 'black'


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('tool', [False, True])
def test_muse_chat(stream, tool):
    reply = ' to=self<|message|>check<|eom|><|start|>assistant' + (
        ' to=weather<|message|><atem:function_calls><atem:invoke name="weather">'
        '<atem:parameter name="city">Paris</atem:parameter></atem:invoke></atem:function_calls>'
        if tool else ' to=user<|message|>sunny'
    )
    engine = MuseEngine(reply)
    config = ServerConfig(model='fake', served_model_name='muse', eager_load=False,
                          startup_chat_smoke=False, startup_scratch_probe=False)
    request = dict(model='muse', messages=[dict(role='user', content='weather?')],
                   stream=stream, chat_template_kwargs={'reasoning_strength': 'low'})
    if tool:
        request['tools'] = [dict(type='function', function=dict(name='weather', parameters={
            'type': 'object', 'properties': {'city': {'type': 'string'}}}))]
    with TestClient(create_app(config, llm=engine)) as client:
        response = client.post('/v1/chat/completions', json=request)
    assert response.status_code == 200, response.text
    assert 'Reasoning strength: low.' in engine.prompt
    assert '<|start|>user<|message|>weather?<|eot|>' in engine.prompt
    if stream:
        choices = [json.loads(line[6:])['choices'][0] for line in response.text.splitlines()
                   if line.startswith('data: {')]
        parts = [choice['delta'] for choice in choices]
    else:
        choices = response.json()['choices']
        parts = [choices[0]['message']]
    assert choices[-1]['finish_reason'] == ('tool_calls' if tool else 'stop')
    assert ''.join(p.get('reasoning_content') or '' for p in parts) == 'check'
    assert ''.join(p.get('content') or '' for p in parts) == ('' if tool else 'sunny')
    if tool:
        calls = [c['function'] for p in parts for c in p.get('tool_calls') or []]
        assert calls[0]['name'] == 'weather'
        assert json.loads(''.join(c.get('arguments', '') for c in calls)) == {'city': 'Paris'}


_MINI_TEMPLATE = (
    Path(__file__).parent / 'fixtures' / 'muse_glimmer' / 'reasoning_mini.jinja'
).read_text()


def _post_15(body, reply=' to=user<|message|>ok'):
    engine = MuseEngine(reply)
    engine._text_generator.tokenizer = SimpleNamespace(chat_template=_MINI_TEMPLATE)
    engine.tokenize = lambda text: [1, 2, 3]
    engine.detokenize = lambda token_ids, skip_special=False: '</think>'
    config = ServerConfig(model='fake', served_model_name='muse', eager_load=False,
                          startup_chat_smoke=False, startup_scratch_probe=False)
    request = dict(model='muse', max_tokens=10,
                   messages=[{'role': 'user', 'content': 'hi'}])
    request.update(body)
    with TestClient(create_app(config, llm=engine)) as client:
        return engine, client.post('/v1/chat/completions', json=request)


@pytest.mark.parametrize(
    ('body', 'expected_strength'),
    [
        ({}, '512'),
        ({'enable_thinking': True}, '512'),
        ({'reasoning_effort': 'minimal'}, '8'),
        ({'reasoning_effort': 'low'}, '8'),
        ({'reasoning_effort': 'medium'}, '32'),
        ({'reasoning_effort': 'high'}, '256'),
        ({'reasoning_effort': 'xhigh'}, '512'),
        ({'reasoning_effort': 'max'}, '512'),
        ({'chat_template_kwargs': {'reasoning_effort': 'medium'}}, '32'),
        ({'chat_template_kwargs': {'reasoning_strength': 'low'}}, '8'),
    ],
)
def test_muse_15_reasoning_effort_controls(body, expected_strength):
    engine, response = _post_15(body)
    assert response.status_code == 200, response.text
    assert f'Reasoning strength: {expected_strength}.' in str(engine.prompt)
    # Muse reasoning is template-controlled; effort defaults must not attach
    # the Qwen-style </think> token budget this generator rejects.
    assert engine.sampling.thinking_hard_token_cap is None
    assert not engine.sampling.thinking_close_token_ids


@pytest.mark.parametrize(
    ('body', 'param'),
    [
        ({'reasoning_effort': 'none'}, 'reasoning_effort'),
        ({'reasoning_effort': 'off'}, 'reasoning_effort'),
        ({'enable_thinking': False}, 'enable_thinking'),
        ({'chat_template_kwargs': {'enable_thinking': False}}, 'chat_template_kwargs.enable_thinking'),
        ({'thinking': {'type': 'disabled'}}, 'thinking.type'),
        ({'reasoning_effort': 'bogus'}, 'reasoning_effort'),
        ({'chat_template_kwargs': {'reasoning_strength': 'bogus'}},
         'chat_template_kwargs.reasoning_strength'),
    ],
)
def test_muse_15_unsupported_reasoning_controls_are_400(body, param):
    engine, response = _post_15(body)
    assert response.status_code == 400, response.text
    error = response.json()['error']
    assert error['type'] == 'invalid_request_error' and error['param'] == param
    assert not hasattr(engine, 'prompt')


def test_muse_15_rejects_explicit_budget_fields():
    engine, response = _post_15({'hard_think_cap': 12})
    assert response.status_code == 400, response.text
    error = response.json()['error']
    assert error['param'] == 'hard_think_cap'
    assert 'thinking-budget' in error['message']


def test_muse_15_reports_resolved_level_and_reasoning_usage():
    reply = ' to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>ok'
    engine, response = _post_15({'reasoning_effort': 'minimal'}, reply=reply)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['hipengine']['reasoning_controls'] == {
        'enabled': True,
        'requested_effort': 'minimal',
        'resolved_level': 'low',
        'rounded': True,
    }
    assert body['usage']['reasoning_tokens'] == 1
    assert body['usage']['completion_tokens_details']['reasoning_tokens'] == 1

    engine, response = _post_15(
        {'chat_template_kwargs': {'reasoning_strength': '8'}},
        reply=reply,
    )
    assert response.status_code == 200, response.text
    metadata = response.json()['hipengine']['reasoning_controls']
    assert metadata['requested_effort'] == '8'
    assert metadata['resolved_level'] == 'low'
    assert 'rounded' not in metadata


def test_muse_15_conflicting_reasoning_controls_are_400():
    engine, response = _post_15({
        'reasoning_effort': 'high',
        'chat_template_kwargs': {'reasoning_strength': 'low'},
    })
    assert response.status_code == 400, response.text
    error = response.json()['error']
    assert error['type'] == 'invalid_request_error'
    assert error['param'] in {'reasoning_effort', 'chat_template_kwargs.reasoning_strength'}
    assert 'conflicting reasoning controls' in error['message']
    assert not hasattr(engine, 'prompt')


def test_muse_15_commentary_with_tools_is_content():
    reply = (' to=commentary<|message|>Checking.<|eom|><|start|>assistant to=weather'
             '<|message|><atem:function_calls><atem:invoke name="weather">'
             '<atem:parameter name="city">Paris</atem:parameter></atem:invoke>'
             '</atem:function_calls><|eot|>')
    tools = [dict(type='function', function=dict(name='weather', parameters={
        'type': 'object', 'properties': {'city': {'type': 'string'}}}))]
    engine, response = _post_15({'tools': tools}, reply=reply)
    assert response.status_code == 200, response.text
    choice = response.json()['choices'][0]
    assert choice['finish_reason'] == 'tool_calls'
    assert choice['message']['content'] == 'Checking.'
    assert choice['message']['tool_calls'][0]['function']['name'] == 'weather'


def test_muse_explicit_thinking_budget_still_fails_loudly():
    from hipengine.generation.registry import GenerationRequest

    engine = MuseEngine(' to=user<|message|>ok')
    request = GenerationRequest(
        prompts=((1,),), max_tokens=10, temperature=0.0, top_p=1.0,
        ignore_eos=False, thinking_hard_token_cap=100, thinking_close_token_ids=(1, 2),
    )
    with pytest.raises(NotImplementedError, match='thinking budgets'):
        MuseGlimmerGGUFGenerator._validate_request(engine._text_generator, request)


def _png_url():
    import base64
    import io
    from PIL import Image

    image = io.BytesIO()
    Image.new('RGB', (32, 32)).save(image, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(image.getvalue()).decode()


@pytest.mark.parametrize(
    ('parts', 'expected_user', 'images'),
    [
        ([('image',), ('text', 'color?')], '<|patch|>color?', 1),
        ([('text', 'Before '), ('image',), ('text', ' after')], 'Before <|patch|> after', 1),
        ([('text', 'A:'), ('image',), ('text', 'B:'), ('image',), ('text', 'same?')],
         'A:<|patch|>B:<|patch|>same?', 2),
        # A control token typed by the user stays escaped; only typed image
        # parts become native markers.
        ([('text', 'literal <|patch|> '), ('image',)], 'literal < |patch|> <|patch|>', 1),
        ([('text', 'literal <'), ('text', '|patch|> '), ('image',), ('text', 'after')],
         'literal < |patch|> <|patch|>after', 1),
    ],
)
def test_muse_15_image_parts_render_native_markers(parts, expected_user, images):
    url = _png_url()
    content = [
        {'type': 'text', 'text': part[1]} if part[0] == 'text'
        else {'type': 'image_url', 'image_url': {'url': url}}
        for part in parts
    ]
    engine, response = _post_15({'messages': [{'role': 'user', 'content': content}]},
                                reply=' to=user<|message|>black')
    assert response.status_code == 200, response.text
    assert f'<|start|>user<|message|>{expected_user}<|eot|>' in engine.prompt
    assert engine.prompt.count('<|patch|>') == images
    assert engine.prompt.startswith('<|begin_of_text|><|start|>system<|message|>')
    assert response.json()['choices'][0]['message']['content'] == 'black'


@pytest.mark.parametrize(('body', 'expected_strength'), [
    ({'thinking': {'effort': '32'}}, '32'),
    ({'reasoning': {'effort': '256'}}, '256'),
    ({'thinking': {'effort': 'medium'}}, '32'),
    ({'chat_template_kwargs': {'reasoning_strength': '512'}}, '512'),
])
def test_muse_15_nested_and_numeric_strengths(body, expected_strength):
    engine, response = _post_15(body)
    assert response.status_code == 200, response.text
    assert f'Reasoning strength: {expected_strength}.' in str(engine.prompt)


@pytest.mark.parametrize('body', [
    {'reasoning_effort': 'low', 'thinking': {'effort': 'high'}},
    {'reasoning_effort': 'low', 'reasoning': {'effort': '256'}},
    {'thinking': {'effort': 'medium'}, 'chat_template_kwargs': {'reasoning_strength': '8'}},
])
def test_muse_15_nested_conflicts_are_400(body):
    engine, response = _post_15(body)
    assert response.status_code == 400, response.text
    assert 'conflicting reasoning controls' in response.json()['error']['message']
    assert not hasattr(engine, 'prompt')


@pytest.mark.parametrize('body', [
    {'reasoning_effort': 'low', 'thinking': {'effort': '8'}},
    {'reasoning_effort': 'xhigh', 'chat_template_kwargs': {'reasoning_strength': '512'}},
])
def test_muse_15_equivalent_spellings_do_not_conflict(body):
    engine, response = _post_15(body)
    assert response.status_code == 200, response.text


@pytest.mark.parametrize('field', [
    'max_think_tokens', 'hard_think_cap', 'soft_close_window', 'thinking_token_budget',
])
def test_muse_15_every_budget_field_is_400(field):
    engine, response = _post_15({field: 12})
    assert response.status_code == 400, response.text
    assert response.json()['error']['param'] == field
    assert not hasattr(engine, 'prompt')


def test_muse_15_streaming_commentary_reasoning_and_tool():
    reply = (' to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Checking.'
             '<|eom|><|start|>assistant to=weather<|message|><atem:function_calls>'
             '<atem:invoke name="weather"><atem:parameter name="city">Paris</atem:parameter>'
             '</atem:invoke></atem:function_calls><|eot|>')
    tools = [dict(type='function', function=dict(name='weather', parameters={
        'type': 'object', 'properties': {'city': {'type': 'string'}}}))]
    engine, response = _post_15({'tools': tools, 'stream': True}, reply=reply)
    assert response.status_code == 200, response.text
    choices = [json.loads(line[6:])['choices'][0] for line in response.text.splitlines()
               if line.startswith('data: {') and json.loads(line[6:]).get('choices')]
    deltas = [c['delta'] for c in choices]
    assert ''.join(d.get('reasoning_content') or '' for d in deltas) == 'plan'
    assert ''.join(d.get('content') or '' for d in deltas) == 'Checking.'
    calls = [c['function'] for d in deltas for c in d.get('tool_calls') or []]
    assert calls[0]['name'] == 'weather'
    assert json.loads(''.join(c.get('arguments', '') for c in calls)) == {'city': 'Paris'}
    assert choices[-1]['finish_reason'] == 'tool_calls'
