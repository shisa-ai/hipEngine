import json
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _request_owned_c1_path(monkeypatch):
    """These cases drive the request-owned c1 path with a stand-in resident.

    The shared Flash-Next decode batch is the default; its own suite is
    ``tests/test_unit_qwen4exp_ar_batch_decode.py``.
    """

    from tests._qwen4_exp_c1_control import select_request_owned_c1
    select_request_owned_c1(monkeypatch)


def tokenizer():
    from tokenizers import Tokenizer,models,decoders,pre_tokenizers,AddedToken
    from hipengine.tokenization.gguf import bytes_to_unicode
    from llguidance import LLTokenizer
    vocab = {value:key for key,value in bytes_to_unicode().items()}
    special = ["</s>","<tool_call>","</tool_call>","<think>","</think>"]
    vocab.update({token:256+i for i,token in enumerate(special)})
    encoder = Tokenizer(models.BPE(vocab=vocab,merges=[]))
    encoder.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    encoder.decoder = decoders.ByteLevel()
    encoder.add_special_tokens([AddedToken(token,special=True) for token in special])
    return LLTokenizer(encoder.to_str(),n_vocab=261,eos_token=256)


def test_mask_precedes_argmax_and_enforces_enum():
    from hipengine.generation.grammar import GrammarSession
    grammar = GrammarSession(tokenizer(),{"format":"json_schema","value":{
        "type":"object","properties":{"x":{"const":7}},"required":["x"],"additionalProperties":False}})
    output = []
    desired = b'{"x":7}'
    for byte in desired:
        logits = np.zeros(261,np.float32)
        logits[ord("!")] = 100
        logits[byte] = 10
        chosen = grammar.select(logits)
        assert chosen == byte
        output.append(chosen)
    logits = np.zeros(261,np.float32)
    logits[256]=100
    assert grammar.select(logits)==256 and grammar.done
    assert json.loads(bytes(output))=={"x":7}


def test_xml_tool_schema_and_independent_matchers():
    from hipengine.generation.grammar import GrammarSession
    spec = {"format":"qwen4exp_tools","mode":"required","tools":[{"type":"function","function":{
        "name":"lookup","parameters":{"type":"object","properties":{"key":{"type":"string","enum":["A","B"]}},
                                    "required":["key"],"additionalProperties":False}}}]}
    first,second = GrammarSession(tokenizer(),spec),GrammarSession(tokenizer(),spec)
    text = b"<tool_call>\n<function=lookup>\n<parameter=key>\nA\n</parameter>\n</function>\n</tool_call>"
    for token in tokenizer().tokenize_bytes(text,parse_special=True):
        logits=np.zeros(261,np.float32); logits[token]=10
        assert first.select(logits)==token
    logits=np.zeros(261,np.float32); logits[256]=10
    assert first.select(logits)==256
    assert not second.done


def test_server_schema_does_not_use_json_tool_prefix_for_xml_engine():
    from hipengine.server.request_sampling import (
        _grammar_sampling_spec,
        _required_tool_sampling_forced_prefix,
    )
    from hipengine.server.schemas import ChatCompletionRequest
    engine=SimpleNamespace(supports_grammar=True,model_owned_tool_grammar=True)
    req=ChatCompletionRequest(model="test",messages=[{"role":"user","content":"x"}],
                              response_format={"type":"json_schema","json_schema":{"name":"x","schema":{
                                  "type":"object","properties":{"x":{"type":"integer"}}}}})
    assert _grammar_sampling_spec(req,engine)["format"]=="json_schema"
    assert _grammar_sampling_spec(req,None) is None
    assert _required_tool_sampling_forced_prefix(req,engine)==((),False)


def test_auto_tool_grammar_and_open_reasoning_special_tokens():
    from hipengine.generation.grammar import GrammarSession
    spec = {"format":"qwen4exp_tools","mode":"auto","tools":[{"type":"function","function":{
        "name":"ping","parameters":{"type":"object","properties":{}}}}]}
    for reasoning in (False,True):
        grammar = GrammarSession(tokenizer(),{**spec,"reasoning_open":reasoning})
        text = ("checking</think>" if reasoning else "")+"<tool_call>\n<function=ping>\n</function>\n</tool_call>"
        tokens = tokenizer().tokenize_str(text,parse_special=True)
        for token in tokens:
            logits = np.zeros(261,np.float32); logits[token] = 10
            assert grammar.select(logits)==token
        logits = np.zeros(261,np.float32); logits[256] = 10
        assert grammar.select(logits)==256


@pytest.mark.parametrize("last_token,expected_reason,visible", [
    (ord("}"),"stop",(ord("{"),ord("}"))),
    (256,"eos",(ord("{"),)),
])
def test_grammar_completion_only_strips_actual_eos(last_token,expected_reason,visible):
    from hipengine.generation.qwen4_exp_gguf import Qwen4ExpResidentServingRunner
    owner = Qwen4ExpResidentServingRunner.__new__(Qwen4ExpResidentServingRunner)
    owner.generator = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=256))
    row = SimpleNamespace(
        generated_ids=[ord("{"),last_token],request=SimpleNamespace(temperature=0.0, eos_token_id=None),
        grammar=SimpleNamespace(done=True), sampling_state=None, mtp_output=None)
    finish = owner._finish(row)
    assert finish.reason==expected_reason
    assert owner._visible_ids(row,finish)==visible


def test_tools_and_schema_allow_only_call_or_valid_answer():
    from hipengine.generation.grammar import GrammarSession
    spec = {"format":"qwen4exp_tools","mode":"auto","tools":[{"type":"function","function":{
        "name":"ping","parameters":{"type":"object","properties":{}}}}],
        "answer":{"format":"json_schema","value":{"const":{"result":7}}}}
    for text in ('{"result":7}',"<tool_call>\n<function=ping>\n</function>\n</tool_call>"):
        grammar = GrammarSession(tokenizer(),spec)
        for token in tokenizer().tokenize_str(text,parse_special=True):
            scores=np.zeros(261,np.float32); scores[token]=10
            assert grammar.select(scores)==token
        scores=np.zeros(261,np.float32); scores[256]=10
        assert grammar.select(scores)==256


def test_xml_string_constraints_do_not_weaken_enums():
    from hipengine.generation.grammar import _string_rule
    assert _string_rule({"type":"string","enum":["a","abc"],"minLength":2})=='("abc")'
    with pytest.raises(ValueError):
        _string_rule({"type":"string","enum":["a"],"minLength":2})
    with pytest.raises(ValueError):
        _string_rule({"type":"string","not":{"const":"x"}})
    assert _string_rule({"type":"string","pattern":"foo"}).startswith("/(.|\\n)*")
    assert "\\$" in _string_rule({"type":"string","pattern":r"\$"})


def test_mask_words_pack_and_parallel_batch_preserve_order_and_errors():
    from hipengine.generation.grammar import GrammarSession, compute_grammar_mask_words
    spec = {"format": "json_schema", "value": {
        "type": "object", "properties": {"x": {"const": 7}},
        "required": ["x"], "additionalProperties": False,
    }}
    sessions = [GrammarSession(tokenizer(), spec) for _ in range(5)]
    for session in sessions:
        logits = np.zeros(261, np.float32)
        logits[ord("{")] = 10
        assert session.select(logits) == ord("{")
    # A second state proves each row's mask is independent, not a shared mask.
    logits = np.zeros(261, np.float32)
    logits[ord('"')] = 10
    assert sessions[1].select(logits) == ord('"')
    words = sessions[0].compute_mask_words()
    assert words.dtype == np.uint32 and words.size == 9
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")[:261]
    host = (np.frombuffer(sessions[0].matcher.compute_logit_bias(), dtype=np.uint8) != 0).astype(np.uint8)
    np.testing.assert_array_equal(bits, host)
    assert not np.array_equal(sessions[0].compute_mask_words(), sessions[1].compute_mask_words())
    batch = compute_grammar_mask_words(sessions)
    assert len(batch) == len(sessions)
    for session, actual in zip(sessions, batch, strict=True):
        np.testing.assert_array_equal(actual, session.compute_mask_words())
    serial = compute_grammar_mask_words(sessions[:2])
    assert len(serial) == 2 and all(np.array_equal(a, b) for a, b in zip(serial, batch[:2], strict=True))

    class Broken:
        def compute_mask_words(self):
            raise ValueError("bad matcher")

    with pytest.raises(ValueError, match="bad matcher"):
        compute_grammar_mask_words([sessions[0], sessions[1], Broken()])


def test_controlled_runner_feeds_selected_token_not_raw_argmax(monkeypatch):
    from hipengine.generation.engine_loop import EngineLoopConfig,SubmitPollTextGenerator
    from hipengine.generation.registry import GenerationRequest
    from tests.test_unit_qwen4_exp_resident_serving import _generator
    generator = _generator()
    calls = []
    class Matcher:
        done = False
        def mask_logits(self, logits):
            scores = np.full_like(logits, -np.inf)
            scores[99 if calls else 42] = 0
            return scores
        def accept_token(self, token):
            self.done = token == 99
    monkeypatch.setattr(generator,"_grammar_session",lambda request: Matcher())
    def prefill(tokens,**kwargs):
        assert kwargs["capture_logits"] is True
        return SimpleNamespace(token_id=7,logits=np.zeros(100,np.float32))
    def step(token,**kwargs):
        calls.append((token,kwargs))
        return SimpleNamespace(token_id=8,logits=np.zeros(100,np.float32))
    generator.runner.prefill_append = prefill
    generator.runner.step = step
    driver = SubmitPollTextGenerator(generator,config=EngineLoopConfig(max_active_requests=1))
    try:
        output = driver.generate_detailed(GenerationRequest(
            prompts=("x",),max_tokens=2,temperature=0.,top_p=1.,ignore_eos=False,
            grammar={"format":"choice","value":["x"]}))
        assert calls[0][0] == 42
        assert calls[0][1]["token_id_resident"] is False
        assert calls[0][1]["capture_logits"] is True
        assert output[0].text == "42"
    finally:
        driver.close()


def test_mask_words_match_host_allowed_sets_across_grammar_formats():
    from hipengine.generation.grammar import GrammarSession
    specs = (
        {"format": "json_schema", "value": {
            "type": "object", "properties": {"x": {"const": 7}},
            "required": ["x"], "additionalProperties": False,
        }},
        {"format": "regex", "value": r"[0-9]{3}"},
        {"format": "choice", "value": ["x", "yz"]},
        {"format": "qwen4exp_tools", "mode": "required", "tools": [{
            "type": "function", "function": {
                "name": "ping", "parameters": {
                    "type": "object", "properties": {},
                    "additionalProperties": False,
                },
            },
        }]},
    )
    for spec in specs:
        session = GrammarSession(tokenizer(), spec)
        host = np.isfinite(session.mask_logits(np.zeros(261, np.float32)))
        words = session.compute_mask_words()
        bits = np.unpackbits(words.view(np.uint8), bitorder="little")[:261]
        np.testing.assert_array_equal(bits.astype(bool), host, err_msg=str(spec["format"]))
        assert words.size == 9


def test_native_gpu_grammar_route_uses_device_mask_and_skips_logits_readback(monkeypatch):
    from hipengine.generation.registry import GenerationRequest
    from tests.test_unit_qwen4_exp_resident_serving import _generator

    generator = _generator()
    accepted = []
    sample_calls = []
    prefill_kwargs = []
    step_calls = []

    class Matcher:
        done = False

        def compute_mask_words(self):
            return np.asarray([0x00000001, 0x00000002], dtype=np.uint32)

        def accept_token(self, token):
            accepted.append(int(token))
            self.done = len(accepted) >= 2

    def prefill(tokens, **kwargs):
        prefill_kwargs.append(dict(kwargs))
        return SimpleNamespace(token_id=0)

    def step(token, **kwargs):
        step_calls.append((int(token), dict(kwargs)))
        return SimpleNamespace(token_id=0)

    def sample_native_with_grammar(request, state, words):
        sample_calls.append((state.step_index, tuple(int(w) for w in words)))
        token = 7 if len(sample_calls) == 1 else 8
        state.observe(token)
        return SimpleNamespace(
            native_sample=SimpleNamespace(
                token_id=token,
                logit=1.5,
                logprob=-0.25,
                top_logprobs=((token, -0.25),),
            )
        )

    monkeypatch.setattr(generator, "_grammar_session", lambda request: Matcher())
    generator.runner.prefill = prefill
    generator.runner.step = step
    generator.runner.sample_native_with_grammar = sample_native_with_grammar
    request = GenerationRequest(
        prompts=("x",), max_tokens=2, temperature=0.0, top_p=1.0,
        ignore_eos=False, grammar={"format": "choice", "value": ["x"]},
    )
    try:
        output = generator.generate_detailed(request)[0]
        assert output.generated_token_ids == (7, 8)
        assert accepted == [7, 8]
        assert prefill_kwargs[0]["capture_logits"] is False
        assert step_calls[0][0] == 7
        assert step_calls[0][1]["capture_logits"] is False
        assert step_calls[0][1]["token_id_resident"] is False
        assert [call[0] for call in sample_calls] == [0, 1]
        assert all(call[1] == (1, 2) for call in sample_calls)
    finally:
        generator.close()


def test_native_gpu_grammar_resident_serving_uses_device_mask(monkeypatch):
    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.registry import GenerationRequest
    from tests.test_unit_qwen4_exp_resident_serving import _generator

    generator = _generator()
    accepted = []
    sample_calls = []
    prefill_kwargs = []
    step_calls = []

    class Matcher:
        done = False

        def compute_mask_words(self):
            return np.asarray([0x00000001, 0x00000002], dtype=np.uint32)

        def accept_token(self, token):
            accepted.append(int(token))
            self.done = len(accepted) >= 2

    def prefill_append(tokens, **kwargs):
        prefill_kwargs.append(dict(kwargs))
        return SimpleNamespace(token_id=0)

    def step(token, **kwargs):
        step_calls.append((int(token), dict(kwargs)))
        return SimpleNamespace(token_id=0)

    def sample_native_with_grammar(request, state, words):
        sample_calls.append((state.step_index, tuple(int(w) for w in words)))
        token = 7 if len(sample_calls) == 1 else 8
        state.observe(token)
        return SimpleNamespace(
            native_sample=SimpleNamespace(
                token_id=token,
                logit=1.0,
                logprob=-0.25,
                top_logprobs=((token, -0.25),),
            )
        )

    monkeypatch.setattr(generator, "_grammar_session", lambda request: Matcher())
    generator.runner.prefill_append = prefill_append
    generator.runner.step = step
    generator.runner.sample_native_with_grammar = sample_native_with_grammar
    driver = SubmitPollTextGenerator(generator, config=EngineLoopConfig(max_active_requests=1))
    try:
        output = driver.generate_detailed(
            GenerationRequest(
                prompts=("x",), max_tokens=2, temperature=0.0, top_p=1.0,
                ignore_eos=False, grammar={"format": "choice", "value": ["x"]},
            )
        )[0]
        assert output.generated_token_ids == (7, 8)
        assert accepted == [7, 8]
        assert prefill_kwargs[0]["capture_logits"] is False
        assert step_calls[0][0] == 7
        assert step_calls[0][1]["capture_logits"] is False
        assert step_calls[0][1]["token_id_resident"] is False
        assert [call[0] for call in sample_calls] == [0, 1]
        assert all(call[1] == (1, 2) for call in sample_calls)
    finally:
        driver.close()


def test_speculative_grammar_cannot_silently_bypass_mask():
    from hipengine.generation.engine_loop import SubmitPollTextGenerator
    from hipengine.generation.registry import GenerationRequest
    driver = SubmitPollTextGenerator.__new__(SubmitPollTextGenerator)
    driver._inner = SimpleNamespace(supports_grammar=True)  # AR grammar is not MTP grammar.
    driver._has_resident_runner = False
    request = GenerationRequest(prompts=("x",),max_tokens=2,temperature=0.,top_p=1.,
        ignore_eos=False,grammar={"format":"choice","value":["x"]})
    with pytest.raises(NotImplementedError,match="grammar"):
        driver.submit_speculative_detailed(request)
    with pytest.raises(NotImplementedError,match="grammar"):
        driver.submit_speculative_many_detailed((request,))
    # A drafter asked for by name, in a runner that buffers its drafts.
    driver._has_resident_runner, driver._inner.supports_speculative_mtp = True, False
    driver._runner = SimpleNamespace(supports_buffered_speculative_decode=True)
    with pytest.raises(NotImplementedError,match="grammar"):
        driver.submit_speculative_detailed(request)


def test_single_tool_contract_masks_second_call():
    from hipengine.generation.grammar import GrammarSession
    spec={"format":"qwen4exp_tools","mode":"auto","parallel":False,"tools":[{"type":"function","function":{
        "name":"ping","parameters":{"type":"object","properties":{}}}}]}
    grammar=GrammarSession(tokenizer(),spec)
    for token in tokenizer().tokenize_str(
        "Checking\n<tool_call>\n<function=ping>\n</function>\n</tool_call>",parse_special=True):
        scores=np.zeros(261,np.float32); scores[token]=10
        assert grammar.select(scores)==token
    mask=np.frombuffer(grammar.matcher.compute_logit_bias(),dtype=np.uint8)
    assert mask[257]==0 and mask[256]>0


def test_direct_unsupported_modes_reject_grammar():
    from hipengine.generation.registry import GenerationRequest
    from tests.test_unit_qwen4_exp_resident_serving import _generator
    generator = _generator()
    request = GenerationRequest(prompts=("x",),max_tokens=2,temperature=0.,top_p=1.,
        ignore_eos=False,grammar={"format":"choice","value":["x"]})
    try:
        with pytest.raises(NotImplementedError,match="grammar"):
            generator.generate_speculative_detailed(request)
        with pytest.raises(NotImplementedError,match="grammar"):
            list(generator.stream_speculative_detailed(request))
    finally:
        generator.close()
