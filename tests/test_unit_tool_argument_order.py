"""Tool-call grammars accept a call's arguments in any order (hipengine/generation/grammar.py).

A grammar that only admits the declared order does not make the model reorder: it forbids the closing
quote of a declared name that comes late, and the model goes on writing inside the name's string.
"""

import itertools
import json

import numpy as np
import pytest
from llguidance import LLMatcher, LLTokenizer

from hipengine.chat.hy4 import HY4_GRAMMAR_MARKERS
from hipengine.generation.grammar import GrammarSession, compile_spec
from tests.test_unit_grammar_masks import tokenizer as xml_tokenizer

VALUES = {"query": "tea", "page": 2, "scope": "all"}
RECALL = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "page": {"type": "number"},
        "scope": {"type": "string", "enum": ["lineage", "all"]},
    },
    "required": ["query"],
}


def tools(parameters):
    return [{"type": "function", "function": {"name": "recall", "parameters": parameters}}]


def _json_object(arguments):
    return "{" + ", ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in arguments) + "}"


def _mistral(arguments):
    return [1, *b"recall", 2, *_json_object(arguments).encode()]


def _inkling2(arguments):
    return [1, *b"recall", 5, *b'{"name":"recall","args":', *_json_object(arguments).encode(), *b"}", 2]


HY4_IDS = {role: number for number, role in enumerate(HY4_GRAMMAR_MARKERS, start=1)}


def _hy4(arguments):
    out = [HY4_IDS["tool_calls_open"], HY4_IDS["tool_call_open"], *b"recall"]
    for key, value in arguments:
        text = value if isinstance(value, str) else json.dumps(value)
        out += [HY4_IDS["arg_key_open"], *key.encode(), HY4_IDS["arg_key_close"],
                HY4_IDS["arg_value_open"], *text.encode(), HY4_IDS["arg_value_close"]]
    return [*out, HY4_IDS["tool_call_close"], HY4_IDS["tool_calls_close"]]


def _xml(arguments):
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in arguments)
    text = f"<tool_call>\n<function=recall>\n{body}</function>\n</tool_call>"
    return list(xml_tokenizer().tokenize_bytes(text.encode(), parse_special=True))


FORMATS = {
    "mistral_v15_tools": (_mistral, {"tool_calls": 1, "args": 2, "think_open": 3, "think_close": 4}),
    "inkling2_messages": (_inkling2, {"message_model": 1, "end_message": 2, "content_thinking": 3,
                                      "content_text": 4, "content_tool_json": 5}),
    "hy4_tools": (_hy4, HY4_IDS),
    "qwen4exp_tools": (_xml, None),
}
JSON_FORMATS = ("mistral_v15_tools", "inkling2_messages")
each_format = pytest.mark.parametrize("name", FORMATS)
each_json_format = pytest.mark.parametrize("name", JSON_FORMATS)


def spec(name, parameters=RECALL, mode="required"):
    ids = FORMATS[name][1]
    return {"format": name, "tools": tools(parameters), "mode": mode, "parallel": False,
            **({"special_token_ids": ids} if ids else {})}


def matcher(name, parameters=RECALL, mode="required"):
    vocabulary = xml_tokenizer() if name == "qwen4exp_tools" else LLTokenizer("byte")
    session = LLMatcher(vocabulary, compile_spec(spec(name, parameters, mode)))
    assert not session.is_error(), session.get_error()
    return session


def accepts(name, arguments, parameters=RECALL, mode="required"):
    session = matcher(name, parameters, mode)
    tokens = FORMATS[name][0](arguments)
    return session.try_consume_tokens(tokens) == len(tokens) and session.is_accepting()


@each_format
@pytest.mark.parametrize("mode", ("required", "auto"))
@pytest.mark.parametrize("keys", [keys for count in (1, 2, 3) for keys in itertools.permutations(VALUES, count)])
def test_any_order_is_accepted_when_the_required_argument_is_there(name, mode, keys):
    assert accepts(name, [(key, VALUES[key]) for key in keys], mode=mode) is ("query" in keys)


@each_format
@pytest.mark.parametrize("arguments", [
    [("query", "tea"), ("page", 1), ("page", 2)],
    [("query", "tea"), ("paeg", 1)],
    [("query", "tea"), ("page", "one")],
    [("scope", "none"), ("query", "tea")],
], ids=("twice", "undeclared", "wrong type", "not in the enum"))
def test_wrong_arguments_stay_refused(name, arguments):
    assert not accepts(name, arguments)


@each_json_format
def test_a_late_name_can_be_closed_and_nothing_else_can_follow_it(name):
    session = matcher(name)
    prefix = FORMATS[name][0]([("query", "tea"), ("scope", "all"), ("page", 1)])
    prefix = prefix[:bytes(prefix).index(b'"page') + len(b'"page')]
    assert session.try_consume_tokens(prefix) == len(prefix)
    allowed = np.flatnonzero(np.frombuffer(session.compute_logit_bias(), np.uint8))
    assert bytes(allowed.tolist()) == b'"'


@each_json_format
def test_nested_objects_take_any_order(name):
    edit = {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["old", "new"], "additionalProperties": False}
    parameters = {"type": "object", "required": ["path", "edits"], "properties": {
        "path": {"type": "string"}, "edits": {"type": "array", "items": edit, "minItems": 1}}}
    pair = [{"new": "b", "old": "a"}, {"old": "a", "new": "b"}]
    assert accepts(name, [("edits", pair), ("path", "x")], parameters)
    assert not accepts(name, [("edits", []), ("path", "x")], parameters)
    assert not accepts(name, [("edits", [{"new": "b"}]), ("path", "x")], parameters)


@each_json_format
def test_open_objects_take_undeclared_names_but_check_declared_ones(name):
    parameters = {**RECALL, "additionalProperties": {"type": "integer"}}
    assert accepts(name, [("extra", 3), ("page", 1), ("query", "tea")], parameters)
    assert not accepts(name, [("extra", "three"), ("query", "tea")], parameters)
    assert not accepts(name, [("page", "one"), ("query", "tea")], parameters)


@each_json_format
def test_references_resolve_inside_properties(name):
    parameters = {"type": "object", "$defs": {"n": {"type": "integer"}}, "required": ["b"],
                  "properties": {"a": {"$ref": "#/$defs/n"}, "b": {"type": "array", "items": {"$ref": "#/$defs/n"}}}}
    assert accepts(name, [("b", [1, 2]), ("a", 3)], parameters)
    assert not accepts(name, [("b", ["x"]), ("a", 3)], parameters)


@each_json_format
def test_a_reference_to_another_property_still_compiles(name):
    parameters = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"$ref": "#/properties/a"}}}
    assert accepts(name, [("a", 1), ("b", 2)], parameters)
    assert not accepts(name, [("a", 1), ("b", "x")], parameters)


@each_json_format
def test_a_recursive_definition_takes_any_order(name):
    node = {"type": "object", "properties": {"label": {"type": "string"},
                                             "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}}}
    parameters = {"type": "object", "$defs": {"node": node}, "properties": {"root": {"$ref": "#/$defs/node"}}}
    leaf = {"children": [], "label": "leaf"}
    assert accepts(name, [("root", {"children": [leaf, {"label": "x"}], "label": "top"})], parameters)
    assert not accepts(name, [("root", {"children": [{"label": 3}], "label": "top"})], parameters)


@each_format
def test_empty_calls_and_very_wide_tools_compile(name):
    assert accepts(name, [], {"type": "object", "properties": {}})
    wide = {"type": "object", "properties": {f"p{i}": {"type": "integer"} for i in range(80)}, "required": ["p79"]}
    assert accepts(name, [("p3", 1), ("p79", 2)], wide)


def test_the_session_drives_a_reordered_call_to_its_end():
    vocabulary = LLTokenizer("byte")
    session = GrammarSession(vocabulary, spec("mistral_v15_tools"))
    for token in _mistral([("scope", "all"), ("page", 1), ("query", "tea")]):
        logits = np.zeros(vocabulary.vocab_size, np.float32)
        logits[token] = 10
        assert session.select(logits) == token
