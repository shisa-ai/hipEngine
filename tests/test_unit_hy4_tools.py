"""Hy4 native tool calls: template history, parser and output grammar."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine.chat.hy4 import (
    HY4_GRAMMAR_MARKERS, HY4_THINK_CLOSE, Hy4ToolParser, argument_types, decode_argument,
)
from hipengine.kvcache.prompt_reuse import PromptReuse

ROLES = {role: index + 1 for index, role in enumerate(HY4_GRAMMAR_MARKERS)}


def hy(text: str) -> str:
    """``[tool_call]`` -> ``<tool_call:opensource>``; keeps the cases readable."""

    for name in ("think", "tool_calls", "tool_call", "arg_key", "arg_value"):
        text = text.replace(f"[{name}]", f"<{name}:opensource>").replace(f"[/{name}]", f"</{name}:opensource>")
    return text


def call(name: str, **arguments: str) -> str:
    body = "".join(f"[arg_key]{k}[/arg_key][arg_value]{v}[/arg_value]" for k, v in arguments.items())
    return f"[tool_call]{name}{body}[/tool_call]"


def tool(name: str, parameters: dict | None) -> dict:
    function = {"name": name} if parameters is None else {"name": name, "parameters": parameters}
    return {"type": "function", "function": function}


SEARCH = tool("search", {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "limit": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "unit": {"$ref": "#/$defs/Unit"},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["query"],
    "$defs": {"Unit": {"type": "string", "enum": ["c", "f"]}},
})
CLOCK = tool("clock", {"type": "object", "properties": {}})
TOOLS = [SEARCH, CLOCK]


def parse(text: str, tools=TOOLS):
    return Hy4ToolParser().parse(hy(text), tools=tools)


# --- argument typing -------------------------------------------------------

@pytest.mark.parametrize(("schema", "types"), [
    ({"type": "string"}, {"string"}),
    ({"type": ["integer", "null"]}, {"integer", "null"}),
    ({"enum": ["a", 1]}, {"string", "integer"}),
    ({"const": True}, {"boolean"}),
    ({"$ref": "#/$defs/U"}, {"string"}),
    ({"allOf": [{"$ref": "#/$defs/U"}]}, {"string"}),
    ({"anyOf": [{"type": "string"}, {"type": "null"}]}, {"string", "null"}),
    ({"anyOf": [{"type": "string"}, {}]}, None),
    ({"description": "?"}, None),
    (None, None),
])
def test_argument_types(schema, types):
    root = {"$defs": {"U": {"type": "string", "enum": ["c"]}}}
    assert argument_types(schema, root) == (None if types is None else frozenset(types))


def test_a_cyclic_reference_terminates():
    root = {"$defs": {"A": {"$ref": "#/$defs/A"}}}
    assert argument_types({"$ref": "#/$defs/A"}, root) is None


@pytest.mark.parametrize(("text", "types", "value"), [
    ("5", {"string"}, "5"),
    (" null\n", {"string"}, " null\n"),
    ("5", {"integer"}, 5),
    ("5", {"number"}, 5),
    ("null", {"string", "null"}, None),
    ("5", {"string", "null"}, "5"),
    ('"quoted"', {"string", "null"}, '"quoted"'),
    ("[1, 2]", {"array"}, [1, 2]),
    ("5", None, 5),
    ("plain", None, "plain"),
])
def test_decode_argument(text, types, value):
    assert decode_argument(text, None if types is None else frozenset(types)) == value


@pytest.mark.parametrize(("text", "types"), [("five", {"integer"}), ("true", {"integer"}), ("NaN", {"number"})])
def test_decode_argument_refuses_the_wrong_type(text, types):
    with pytest.raises(ValueError):
        decode_argument(text, frozenset(types))


# --- parser ----------------------------------------------------------------

def test_typed_arguments_and_verbatim_strings():
    out = parse("[tool_calls]" + call(
        "search", query='if a < b:\n  print("</x>")', limit="3", tags='["1", "é"]', unit="c", note="null",
    ) + "[/tool_calls]")
    assert out.content == "" and not out.invalid_blocks
    assert json.loads(out.tool_calls[0].arguments) == {
        "query": 'if a < b:\n  print("</x>")', "limit": 3, "tags": ["1", "é"], "unit": "c", "note": None}


def test_parallel_calls_keep_order_and_leading_text():
    out = parse("Checking.[tool_calls]" + call("clock") + call("search", query="1") + "[/tool_calls]")
    assert out.content == "Checking."
    assert [(c.name, json.loads(c.arguments)) for c in out.tool_calls] == [("clock", {}), ("search", {"query": "1"})]


def test_reasoning_is_passed_through_for_the_server_split():
    out = parse("I should look.[/think][tool_calls]" + call("clock") + "[/tool_calls]")
    assert out.content == "I should look." + HY4_THINK_CLOSE and out.tool_calls[0].name == "clock"
    open_turn = Hy4ToolParser().parse_with_initial_reasoning("still thinking", tools=TOOLS, initially_open=True)
    assert open_turn.content == "still thinking" and not open_turn.tool_calls


@pytest.mark.parametrize(("prefix", "initially_open"), [("", False), ("plan[/think]", True), ("plan[/think]", False)])
def test_an_argument_may_spell_out_the_reasoning_marker(prefix, initially_open):
    text = hy(prefix + "[tool_calls]" + call("search", query="close with [/think] here") + "[/tool_calls]")
    out = Hy4ToolParser().parse_with_initial_reasoning(text, tools=TOOLS, initially_open=initially_open)
    assert out.content == hy(prefix) and not out.invalid_blocks
    assert json.loads(out.tool_calls[0].arguments) == {"query": hy("close with [/think] here")}


def test_a_turn_cut_after_a_complete_call_keeps_it():
    out = parse("[tool_calls]" + call("clock"))
    assert [c.name for c in out.tool_calls] == ["clock"] and not out.invalid_blocks


@pytest.mark.parametrize("text", [
    "[tool_calls]",
    "[tool_calls][tool_call]search[arg_key]query[/arg_key][arg_value]hal",
    "[tool_calls]" + call("clock") + "[tool_call]search[arg_key]que",
    "[tool_calls][tool_call][/tool_call][/tool_calls]",
    "[tool_calls]" + call("search", limit="five") + "[/tool_calls]",
    "[tool_calls][tool_call]search[arg_key]query[/arg_key]Osaka[/tool_call][/tool_calls]",
    "[tool_calls][tool_call]search[arg_key]a[/arg_key][arg_value]1[/arg_value]"
    "[arg_key]a[/arg_key][arg_value]2[/arg_value][/tool_call][/tool_calls]",
])
def test_broken_calls_are_reported(text):
    assert parse(text).invalid_blocks


def test_text_without_calls_is_untouched():
    out = parse("  2 + 2 = 4 <tool_call>\n")
    assert out.content == "  2 + 2 = 4 <tool_call>\n" and not out.tool_calls and not out.invalid_blocks


# --- grammar (structure) ---------------------------------------------------

def spec(tools=TOOLS, **overrides):
    return {"format": "hy4_tools", "tools": tools, "mode": "auto", "special_token_ids": ROLES, **overrides}


def root(**overrides):
    from hipengine.generation.grammar import compile_spec
    return json.loads(compile_spec(spec(**overrides)))["grammars"][0]["lark_grammar"]


def test_grammar_modes():
    assert root().startswith("start: text calls?")
    assert root(mode="required").startswith("start: calls\n")
    assert "(call_0 | call_1)+ " in root() and "(call_0 | call_1) <" in root(parallel=False)
    assert '"clock"' not in root(mode="required", name="search")
    with pytest.raises(ValueError, match="no available tool"):
        root(mode="required", name="missing")
    with pytest.raises(ValueError, match="special token ids"):
        root(special_token_ids={})


def test_reasoning_closes_on_the_model_token_and_defaults_to_the_text_marker():
    from hipengine.generation.grammar import compile_spec
    close = f"<[{ROLES['think_close']}]>"
    assert close in root(reasoning_open=True).splitlines()[0]
    plain = json.loads(compile_spec({"format": "choice", "value": ["a"], "reasoning_open": True}))
    assert "</think>" in plain["grammars"][0]["lark_grammar"]


# --- real tokenizer and template -------------------------------------------

_GGUF = Path(os.environ.get(
    "HIPENGINE_HY4_MODEL", "/models/gguf/nace-ai-Hy4-flash-Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00003.gguf"))


@pytest.fixture(scope="module")
def tokenizer():
    if not _GGUF.is_file():
        pytest.skip("Hy4 GGUF not present")
    from hipengine.loading.gguf import scan_gguf
    from hipengine.tokenization.gguf import Hy4GGUFTokenizer
    return Hy4GGUFTokenizer.from_gguf_info(scan_gguf(_GGUF))


@pytest.fixture(scope="module")
def llt(tokenizer):
    from hipengine.generation.grammar import make_tokenizer
    return make_tokenizer(tokenizer)


def accepts(tokenizer, llt, text, **overrides) -> bool:
    from hipengine.generation.grammar import GrammarSession
    ids = {role: tokenizer.token_to_id[marker] for role, marker in HY4_GRAMMAR_MARKERS.items()}
    session = GrammarSession(llt, spec(**{"special_token_ids": ids, **overrides}))
    row = np.zeros(len(tokenizer.tokens), dtype=np.float32)
    for token in [*tokenizer.encode(hy(text)), tokenizer.eos_token_id]:
        if not np.isfinite(session.mask_logits(row)[token]):
            return False
        session.accept_token(token)
    return session.done


@pytest.mark.parametrize(("text", "overrides", "accepted"), [
    ("Hello.", {}, True),
    ("Hello.", {"mode": "required"}, False),
    ("[tool_calls]" + call("clock") + "[/tool_calls]", {"mode": "required"}, True),
    ("Sure.[tool_calls]" + call("clock") + "[/tool_calls]", {}, True),
    ("Sure.[tool_calls]" + call("clock") + "[/tool_calls]", {"mode": "required"}, False),
    ("[tool_calls][/tool_calls]", {}, False),
    ("[tool_calls]" + call("clock") + "[/tool_calls]", {"mode": "required", "name": "search"}, False),
    ("[tool_calls]" + call("search") + "[/tool_calls]", {}, False),
    ("[tool_calls]" + call("search", query="a <b>\n\"c\"", limit="3", unit="f", note="null") + "[/tool_calls]", {}, True),
    ("[tool_calls]" + call("search", query="a", limit="three") + "[/tool_calls]", {}, False),
    ("[tool_calls]" + call("search", query="a", unit="k") + "[/tool_calls]", {}, False),
    ("[tool_calls]" + call("search", query="a", bogus="1") + "[/tool_calls]", {}, False),
    ("[tool_calls]" + call("clock") * 2 + "[/tool_calls]", {}, True),
    ("[tool_calls]" + call("clock") * 2 + "[/tool_calls]", {"parallel": False}, False),
    ("[tool_calls]" + call("clock") + "[/tool_calls]", {"mode": "required", "name": "clock"}, True),
    ("[tool_calls]" + call("clock") * 2 + "[/tool_calls]", {"mode": "required", "name": "clock"}, False),
    ("need it[/think][tool_calls]" + call("clock") + "[/tool_calls]", {"mode": "required", "reasoning_open": True}, True),
    ("need it[tool_calls]" + call("clock") + "[/tool_calls]", {"mode": "required", "reasoning_open": True}, False),
    ('ok[/think]{"a": 1}', {"answer": {"format": "json_schema", "value": {"type": "object"}}, "reasoning_open": True}, True),
    ("ok[/think]prose", {"answer": {"format": "json_schema", "value": {"type": "object"}}, "reasoning_open": True}, False),
])
def test_grammar_on_the_real_tokenizer(tokenizer, llt, text, overrides, accepted):
    assert accepts(tokenizer, llt, text, **overrides) is accepted


@pytest.mark.parametrize("parameters", [
    None,
    {"type": "object"},
    {"type": "object", "additionalProperties": {"type": "integer"}},
    {"type": "object", "properties": {"x": {"type": "integer"}}, "anyOf": [{"required": ["x"]}]},
    {"type": "object", "properties": {"x": {"type": "string", "pattern": "^(?!a)b"}}},
    {"type": "object", "properties": {"x": {"not": {"type": "null"}}}},
])
def test_schemas_the_grammar_cannot_express_still_run(tokenizer, llt, parameters):
    # The name and framing stay enforced; the server validates the arguments.
    tools = [tool("f", parameters)]
    has_x = parameters is not None
    text = "[tool_calls]" + (call("f", x="1") if has_x else call("f")) + "[/tool_calls]"
    assert accepts(tokenizer, llt, text, tools=tools, mode="required")
    assert not accepts(tokenizer, llt, text.replace("]f", "]g"), tools=tools, mode="required")


def test_template_history_round_trips_through_the_parser(tokenizer):
    from hipengine.chat.embedded_template import render_embedded_chat_template
    arguments = {"query": '5 "x" <b>é', "limit": 2, "tags": ["a"], "note": None}
    prompt = render_embedded_chat_template(tokenizer.chat_template, [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "search", "arguments": json.dumps(arguments)}},
            {"id": "b", "type": "function", "function": {"name": "clock", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "noon"},
        {"role": "tool", "tool_call_id": "a", "content": "found"},
    ], tools=TOOLS, reasoning_effort="high")
    assert '"name": "search"' in prompt and prompt.endswith("<think:opensource>")
    # Results follow the call order, not the order the client sent them in.
    assert prompt.index("found") < prompt.index("noon")
    turn = prompt[prompt.index("</tools>"):]
    turn = turn[turn.index(HY4_THINK_CLOSE):turn.index("found")]
    out = Hy4ToolParser().parse(turn[:turn.index("</tool_calls:opensource>")], tools=TOOLS)
    assert [json.loads(c.arguments) for c in out.tool_calls] == [arguments, {}]


# --- generator loop --------------------------------------------------------

def _byte_tokenizer():
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from llguidance import LLTokenizer
    from hipengine.tokenization.gguf import bytes_to_unicode
    vocab = {value: key for key, value in bytes_to_unicode().items()}
    special = ["</s>", *HY4_GRAMMAR_MARKERS.values()]
    vocab.update({token: 256 + i for i, token in enumerate(special)})
    encoder = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    encoder.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    encoder.decoder = decoders.ByteLevel()
    encoder.add_special_tokens([AddedToken(token, special=True) for token in special])
    names = {256 + i: token for i, token in enumerate(special)}
    return LLTokenizer(encoder.to_str(), n_vocab=256 + len(special), eos_token=256), names


@pytest.mark.parametrize(("temperature", "mode"), [(0.0, "grammar_greedy"), (1.0, "grammar_host_logits_sample")])
def test_generator_masks_every_step_and_frees_the_session(monkeypatch, temperature, mode):
    from threading import RLock
    from types import SimpleNamespace
    from hipengine.generation import hy4_gguf
    from hipengine.generation.registry import GenerationRequest

    llt, names = _byte_tokenizer()
    vocab = 256 + len(names)
    row = np.zeros(vocab, dtype=np.float32)
    row[ord("!")] = 50.0  # the model always wants "!"
    closed = []
    session = SimpleNamespace(
        prefill_chunk=lambda tokens, logits=True, check=None: row if logits else None,
        step=lambda token, logits=True: row, close=lambda: closed.append(True))
    generator = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    generator.reuse = PromptReuse(64)
    generator.model = SimpleNamespace(config=SimpleNamespace(vocab=vocab))
    generator.weights = SimpleNamespace(prefill_rows=8)
    generator._lock, generator.max_sequence_length = RLock(), 256
    generator.prepare = lambda: None
    generator._make_session = lambda needed, prompt_length: session
    generator._grammar_tokenizer = llt
    generator.tokenizer = SimpleNamespace(
        eos_token_id=256, decode=lambda ids, **_: "".join(names.get(i) or chr(i) for i in ids),
        incremental_decoder=lambda: SimpleNamespace(feed=lambda _: ""))
    roles = {role: 257 + i for i, role in enumerate(HY4_GRAMMAR_MARKERS)}
    unit = tool("set", {"type": "object", "properties": {"u": {"enum": ["c"]}}, "required": ["u"]})
    request = GenerationRequest(((1, 2),), 64, temperature, 1.0, False, grammar=spec(
        [unit], mode="required", parallel=False, special_token_ids=roles))
    out, = generator.generate_detailed(request)
    assert out.text == hy("[tool_calls]" + call("set", u="c") + "[/tool_calls]")
    # Nothing can follow the closed call, so no step is spent on an EOS.
    assert out.finish_details.reason == "stop" and out.finish_details.sampler_mode == mode
    assert closed == [True]


def test_generator_rejects_a_bad_grammar_before_prefill():
    from threading import RLock
    from types import SimpleNamespace
    from hipengine.generation import hy4_gguf
    from hipengine.generation.registry import GenerationRequest

    llt, names = _byte_tokenizer()
    generator = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    generator.reuse = PromptReuse(64)
    generator.model = SimpleNamespace(config=SimpleNamespace(vocab=300))
    generator._lock, generator.max_sequence_length = RLock(), 64
    generator._grammar_tokenizer = llt
    generator.tokenizer = SimpleNamespace(eos_token_id=256)
    generator._make_session = lambda *_: pytest.fail("prefilled before the grammar compiled")
    with pytest.raises(ValueError):
        generator.generate_detailed(GenerationRequest(
            ((1,),), 4, 0.0, 1.0, False, grammar={"format": "grammar", "value": "start: missing_rule"}))
