"""Inkling 2 message-framed output grammar (hipengine/generation/grammar.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

from hipengine.generation.grammar import GrammarSession, compile_spec, make_tokenizer

IDS = {"message_model": 1, "end_message": 2, "content_thinking": 3, "content_text": 4, "content_tool_json": 5}
JSON_ANSWER = {"format": "json_schema", "value": {"type": "object", "properties": {"capital": {"type": "string"}},
                                                    "required": ["capital"]}}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def _root(spec):
    return json.loads(compile_spec(spec))["grammars"][0]["lark_grammar"]


def test_thinking_is_optional_only_when_reasoning_is_open():
    spec = {"format": "inkling2_messages", "answer": JSON_ANSWER, "special_token_ids": IDS}
    assert _root({**spec, "reasoning_open": True}).startswith("start: thinking? text_message")
    assert _root({**spec, "reasoning_open": False}).startswith("start: text_message")


def test_tool_modes_and_named_choice():
    spec = {"format": "inkling2_messages", "tools": TOOLS, "special_token_ids": IDS, "reasoning_open": False}
    assert _root({**spec, "mode": "required"}).startswith("start: call+")
    assert _root({**spec, "mode": "auto"}).startswith("start: (text_message | text_message? call+)")
    assert "call_0: <[1]> \"get_weather\" <[5]>" in _root({**spec, "mode": "required", "name": "get_weather"})
    with pytest.raises(ValueError, match="no available tool"):
        compile_spec({**spec, "mode": "required", "name": "missing"})


def test_missing_special_ids_fail_loudly():
    with pytest.raises(ValueError, match="special token ids"):
        compile_spec({"format": "inkling2_messages", "answer": JSON_ANSWER, "special_token_ids": {}})


_GGUF = Path("/models/inkling2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf")


@pytest.fixture(scope="module")
def real_tokenizer():
    if not _GGUF.is_file():
        pytest.skip("Inkling 2 GGUF not present")
    from hipengine.loading.gguf import scan_gguf
    from hipengine.tokenization.inkling2_gguf import inkling2_gguf_tokenizer

    info = scan_gguf(_GGUF)
    tok, eos = inkling2_gguf_tokenizer(info, len(info.metadata["tokenizer.ggml.tokens"]))
    ids = {role: tok.token_to_id(f"<|{name}|>") for role, name in (
        ("message_model", "message_model"), ("end_message", "end_message"),
        ("content_thinking", "content_thinking"), ("content_text", "content_text"),
        ("content_tool_json", "content_invoke_tool_json"))}
    return tok, eos, make_tokenizer(tok, eos_token=eos), ids


def _accepts(real_tokenizer, spec, text):
    tok, eos, llt, _ids = real_tokenizer
    session = GrammarSession(llt, spec)
    for token in tok.encode(text, add_special_tokens=False).ids + [eos]:
        if not np.isfinite(session.mask_logits(np.zeros(tok.get_vocab_size(), dtype=np.float32))[token]):
            return False
        session.accept_token(token)
    return session.done


M, E, THINK, TEXT, TOOL = ("<|message_model|>", "<|end_message|>", "<|content_thinking|>",
                           "<|content_text|>", "<|content_invoke_tool_json|>")


@pytest.mark.parametrize(
    ("overrides", "text", "accepted"),
    [
        ({"reasoning_open": True}, f'{M}{THINK}Tokyo.{E}{M}{TEXT}{{"capital": "Tokyo"}}{E}', True),
        ({"reasoning_open": False}, f'{M}{TEXT}{{"capital":"Tokyo"}}{E}', True),
        ({"reasoning_open": False}, f'{M}{THINK}x{E}{M}{TEXT}{{"capital":"Tokyo"}}{E}', False),
        ({"reasoning_open": True}, f"{M}{TEXT}Tokyo{E}", False),
        ({"answer": None, "tools": TOOLS, "mode": "required", "reasoning_open": True},
         f'{M}{THINK}need it{E}{M}get_weather{TOOL}{{"name":"get_weather","args":{{"city":"Paris"}}}}{E}', True),
        ({"answer": None, "tools": TOOLS, "mode": "required", "reasoning_open": True}, f"{M}{TEXT}Hello{E}", False),
        ({"answer": None, "tools": TOOLS, "mode": "auto", "reasoning_open": True}, f"{M}{TEXT}Hello{E}", True),
    ],
)
def test_real_tokenizer_accepts_only_framed_output(real_tokenizer, overrides, text, accepted):
    spec = {"format": "inkling2_messages", "answer": JSON_ANSWER, "special_token_ids": real_tokenizer[3], **overrides}
    assert _accepts(real_tokenizer, spec, text) is accepted
