"""Torch-free, request-owned grammar masks applied before greedy selection."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
from llguidance import LLMatcher, LLTokenizer, StructTag, TokenizerWrapper, grammar_from


def _literal(value):
    return json.dumps(value,ensure_ascii=False)


def _string_rule(schema):
    supported = {"type","title","description","default","examples","deprecated","readOnly",
                 "writeOnly","$comment","enum","const","minLength","maxLength","pattern"}
    if set(schema)-supported:
        raise ValueError("unsupported XML string constraints: "+", ".join(sorted(set(schema)-supported)))
    values = schema.get("enum", [schema["const"]] if "const" in schema else None)
    if values is not None:
        if not all(isinstance(v,str) for v in values):
            raise ValueError("XML string enum must contain strings")
        values = [v for v in values if
                  ("const" not in schema or v==schema["const"]) and
                  len(v)>=schema.get("minLength",0) and
                  ("maxLength" not in schema or len(v)<=schema["maxLength"]) and
                  ("pattern" not in schema or re.search(schema["pattern"],v))]
        if not values:
            raise ValueError("XML string enum has no valid values")
        return "("+" | ".join(_literal(v) for v in values)+")"
    if "pattern" in schema:
        if "minLength" in schema or "maxLength" in schema:
            raise ValueError("XML string pattern combined with length bounds is not supported")
        pattern = schema["pattern"]
        prefix = "" if pattern.startswith("^") else "(.|\\n)*"
        end_anchor = pattern.endswith("$") and not pattern.endswith("\\$")
        suffix = "" if end_anchor else "(.|\\n)*"
        pattern = pattern.removeprefix("^")
        if end_anchor:
            pattern = pattern[:-1]
        return "/"+prefix+"(?:"+pattern.replace("/","\\/")+")"+suffix+"/"
    minimum = int(schema.get("minLength",0))
    maximum = schema.get("maxLength")
    extent = f"{{{minimum},{'' if maximum is None else int(maximum)}}}"
    return "/(.|\\n)"+extent+"/"


def _any_order(name, end, items, required, extra=None):
    """``(reference, rule)`` for ``end`` after each of ``items`` at most once, in any order.

    The first ``required`` items must be present; ``extra`` may repeat anywhere. Models do not keep to
    the declared order, and forbidding a late argument does not make them reorder: they continue the
    argument's name, or drop it. The rule's parameter has one bit per item used. It has 64 bits, so
    items beyond that may repeat.
    """

    if not items and extra is None:
        return name, f"{name}: {end}"
    present = f" %if is_ones([0:{min(required, 64)}])" if required else ""
    options = [end + present]
    for bit, item in enumerate(items):
        options.append(f"{item} {name}::set_bit({bit}) %if bit_clear({bit})" if bit < 64 else f"{item} {name}::_")
    if extra is not None:
        options.append(f"{extra} {name}::_")
    return f"{name}::0x0", f"{name}::_: " + "\n  | ".join(options)


_JSON_ANNOTATIONS = frozenset(("title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly",
                               "$comment", "$schema", "$id", "$defs", "definitions"))
_JSON_SPACE = "[ \\t\\r\\n]*"


def _json_member(lead, names):
    """Regex body for ``lead``, one of the JSON-encoded ``names`` and the colon, with optional whitespace."""

    names = "|".join(re.sub(r"[\\.^$|?*+()\[\]{}/]", r"\\\g<0>", json.dumps(n, ensure_ascii=False)) for n in names)
    return f"{_JSON_SPACE}{lead}({names}){_JSON_SPACE}:{_JSON_SPACE}"


def _json_rules(schema, root, prefix):
    """``(expression, rules)`` for JSON matching ``schema``, with object members in any order.

    ``%json`` admits members in declared order only. Objects are therefore written out here, along with
    the arrays, unions and references that lead to them. ``%json`` still checks every other value, and
    an object that uses keywords beyond its members. An object admits undeclared members only if its
    schema asks for them with ``additionalProperties``.
    """

    rules, references = [], {}
    definitions = {key: root[key] for key in ("$defs", "definitions") if key in root}

    def plain(schema):
        text = json.dumps(schema, ensure_ascii=False)
        if "$ref" in text and isinstance(schema, dict):
            text = json.dumps({**definitions, **schema}, ensure_ascii=False)
        return "%json " + text

    def new_rule():
        rules.append("")
        return len(rules) - 1, f"{prefix}_{len(rules) - 1}"

    def members(schema):
        properties, extra = schema["properties"], schema.get("additionalProperties", False)
        names = sorted(properties, key=lambda name: name not in schema.get("required", ()))  # required ones first
        required = len(set(schema.get("required", ())))
        values = [value(properties[name]) for name in names]
        slot, name = new_rule()
        close = f"/{_JSON_SPACE}\\}}/"
        if not names and extra is False:
            rules[slot] = f'{name}: "{{" {close}'
            return name
        first = [close] if not required else []
        first += [f"/{_json_member('', [key])}/ {item} {name}_more::{hex(1 << bit) if bit < 64 else '0x0'}"
                  for bit, (key, item) in enumerate(zip(names, values))]
        more = [f"/{_json_member(',' + _JSON_SPACE, [key])}/ {item}" for key, item in zip(names, values)]
        other = None
        if extra is not False:
            item = value({} if extra is True else extra)
            for role, lead in (("FIRST", ""), ("MORE", "," + _JSON_SPACE)):
                known = f" & ~/{_json_member(lead, names)}/" if names else ""
                rules.append(f'{prefix.upper()}_{slot}_{role}: /{_JSON_SPACE}{lead}"[^"\\\\\\x00-\\x1f]{{1,128}}"'
                             f"{_JSON_SPACE}:{_JSON_SPACE}/{known}")
            first.append(f"{prefix.upper()}_{slot}_FIRST {item} {name}_more::0x0")
            other = f"{prefix.upper()}_{slot}_MORE {item}"
        rules[slot] = f'{name}: "{{" ({" | ".join(first)})'
        rules.append(_any_order(f"{name}_more", close, more, required, other)[1])
        return name

    def value(schema):
        if not isinstance(schema, dict):
            return plain(schema)
        keys = set(schema) - _JSON_ANNOTATIONS
        if keys == {"$ref"}:
            reference = schema["$ref"]
            path = reference.split("/")
            target = definitions.get(path[1], {}).get(path[2]) if len(path) == 3 and path[0] == "#" else None
            if not isinstance(target, dict):
                return plain(schema)
            if reference not in references:
                slot, references[reference] = new_rule()
                rules[slot] = f"{references[reference]}: {value(target)}"
            return references[reference]
        if keys == {"anyOf"}:
            options = [value(option) for option in schema["anyOf"]]
            if options and not all(option.startswith("%json ") for option in options):
                return "(" + " | ".join(options) + ")"
        elif schema.get("type") == "array" and isinstance(schema.get("items"), dict) and keys <= {
                "type", "items", "minItems", "maxItems"}:
            item = value(schema["items"])
            low, high = int(schema.get("minItems", 0)), schema.get("maxItems")
            if not item.startswith("%json ") and (high is None or high >= max(low, 1)):
                more = f"(/{_JSON_SPACE},{_JSON_SPACE}/ {item}){{{max(low - 1, 0)},{'' if high is None else high - 1}}}"
                some = f"/{_JSON_SPACE}/ {item} {more}"
                slot, name = new_rule()
                rules[slot] = f'{name}: "[" {some if low else f"({some})?"} /{_JSON_SPACE}\\]/'
                return name
        elif schema.get("type") == "object" and isinstance(schema.get("properties"), dict) and keys <= {
                "type", "properties", "required", "additionalProperties"} and set(
                schema.get("required", ())) <= set(schema["properties"]):
            return members(schema)
        return plain(schema)

    if re.search(r'"\$ref": "(?!#/(\$defs|definitions)/)', json.dumps(schema)):
        return plain(schema), rules  # a reference into the schema itself needs all of it
    return value(schema), rules


def xml_tool_grammar(tools, *, mode="auto", selected_name=None, parallel=True):
    tags,required_rules = [],[]
    for tool in tools:
        function = tool.get("function",tool)
        name = function["name"]
        if not isinstance(name,str) or not re.fullmatch(r"[^<>\s]+",name):
            raise ValueError("tool name cannot be represented by the XML protocol")
        if selected_name is not None and name != selected_name:
            continue
        schema = deepcopy(function.get("parameters",{"type":"object","properties":{}}))
        properties = schema.get("properties",{})
        if schema.get("type","object") != "object" or any(
            key in schema for key in ("anyOf","oneOf","allOf","$ref","patternProperties","dependentRequired")):
            raise ValueError("XML tools require an object schema with explicit properties")
        required = set(schema.get("required",()))
        if not required <= set(properties):
            raise ValueError("XML tool requires an undeclared parameter")
        rules,arguments = [],[]
        for number,(key,value_schema) in enumerate(sorted(properties.items(),key=lambda item:item[0] not in required)):
            if not isinstance(key,str) or not re.fullmatch(r"[^<>\s]+",key):
                raise ValueError("parameter name cannot be represented by the XML protocol")
            if not isinstance(value_schema,dict):
                raise ValueError("XML parameter schema must be an object")
            rule = f"parameter_{number}"
            if value_schema.get("type")=="string":
                value_name = f"value_{number}"
                rules.append(f'{value_name}[suffix="\\n</parameter>\\n"]: '+_string_rule(value_schema))
                rules.append(f'{rule}: {_literal("<parameter="+key+">"+chr(10))} {value_name}')
            else:
                value,value_rules = _json_rules(value_schema,schema,f"json_{number}")
                rules.extend(value_rules)
                rules.append(f'{rule}: {_literal("<parameter="+key+">"+chr(10))} {value} '
                             f'{_literal(chr(10)+"</parameter>"+chr(10))}')
            arguments.append(rule)
        start,rule = _any_order("arguments",'"</function>\\n" </tool_call>',arguments,len(required))
        rules.append(rule)
        body = f"start: {start}\n"+"\n".join(rules)
        begin = "<tool_call>\n<function="+name+">\n"
        tags.append(StructTag(trigger="<tool_call>",begin=begin,grammar=body,end=""))
        index = len(required_rules)
        required_rules.append(dict(name=f"call_{index}",lark_grammar=
            'start: <tool_call> '+_literal(begin[len("<tool_call>"):])+f" {start}\n"+"\n".join(rules)))
    if not tags:
        raise ValueError("no available tool for requested tool choice")
    if mode=="auto" and parallel:
        return StructTag.to_grammar(tags)
    alternatives = " | ".join("@"+g["name"] for g in required_rules)
    if mode=="auto":
        root = dict(name="root",lark_grammar=f"start: text (({alternatives}) text)?\ntext: /(.|\\n)*/")
    else:
        suffix = f' ("\\n" ({alternatives}))*' if parallel else ""
        root = dict(name="root",lark_grammar=f"start: ({alternatives})"+suffix)
    return json.dumps(dict(grammars=[root,*required_rules]))



def _special_token_lark(token_id):
    if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
        raise ValueError(f"invalid special token id {token_id!r}")
    return f"<[{token_id}]>"


_MISTRAL_SPECIAL_DEFAULTS = {
    "tool_calls": 9,
    "args": 32,
    "think_open": 34,
    "think_close": 35,
}


def _mistral_special_ids(spec):
    special_ids = dict(_MISTRAL_SPECIAL_DEFAULTS)
    provided = spec.get("special_token_ids") if isinstance(spec, dict) else None
    if isinstance(provided, dict):
        for key in special_ids:
            if key in provided and provided[key] is not None:
                special_ids[key] = provided[key]
    return special_ids


def _mistral_thinking_rule(special_ids):
    return (
        f"thinking: {_special_token_lark(special_ids['think_open'])} "
        f"/(.|\\n)*/ {_special_token_lark(special_ids['think_close'])}"
    )


def _mistral_grammar(spec):
    """Build the complete JSON grammar document for Mistral tools."""

    thinking = bool(spec.get("thinking_markers"))
    tools = spec.get("tools") or ()
    mode = spec.get("mode", "auto")
    parallel = bool(spec.get("parallel", True))
    selected_name = spec.get("name")
    ids = _mistral_special_ids(spec)
    tool_calls = _special_token_lark(ids["tool_calls"])
    args = _special_token_lark(ids["args"])
    call_rules, value_rules = [], []
    for tool in tools:
        function = tool.get("function", tool)
        name = function["name"]
        if (
            not isinstance(name, str)
            or not name
            or re.search(r"[\[\]<>\s]", name)
        ):
            raise ValueError("tool name cannot be represented by the Mistral protocol")
        if selected_name is not None and name != selected_name:
            continue
        schema = deepcopy(function.get("parameters", {"type": "object", "properties": {}}))
        if schema is None:
            schema = {"type": "object", "properties": {}}
        if not isinstance(schema, dict):
            raise ValueError("Mistral tool parameters must be an object schema")
        if schema.get("type", "object") != "object":
            raise ValueError("Mistral tools require an object schema")
        value, rules = _json_rules({"type": "object", **schema}, schema, f"json_{len(call_rules)}")
        call_rules.append(f"call_{len(call_rules)}: {tool_calls} {_literal(name)} {args} {value}")
        value_rules.extend(rules)
    if not call_rules:
        raise ValueError("no available tool for requested tool choice")
    prefix = "thinking? " if thinking else ""
    thinking_rule = ("\n" + _mistral_thinking_rule(ids)) if thinking else ""
    call_alias = "call: " + " | ".join(
        f"call_{index}" for index in range(len(call_rules))
    )
    call_body = "\n".join([*call_rules, *value_rules, call_alias])
    if mode == "auto":
        # Calls end the turn: the parser refuses text after one, which by then has been streamed.
        repetition = "call*" if parallel else "call?"
        tool_root_lark = (
            f"start: {prefix}text {repetition}\n"
            "text: /(.|\\n)*/"
            f"{thinking_rule}\n{call_body}"
        )
    else:
        if parallel:
            start = f"start: {prefix}call (call)*"
        else:
            start = f"start: {prefix}call_0"
        tool_root_lark = start + f"{thinking_rule}\n{call_body}"
    answer = spec.get("answer")
    if answer is not None and mode == "auto":
        answer_body = _compile_body(answer)
        if answer_body.lstrip().startswith("{"):
            answer_grammars = json.loads(answer_body)["grammars"]
        else:
            answer_grammars = [{"lark_grammar": answer_body}]
        answer_inner_name = "answer_inner"
        answer_grammars[0]["name"] = answer_inner_name
        answer_start = f"start: {prefix}@{answer_inner_name}"
        if thinking:
            answer_start += "\n" + _mistral_thinking_rule(ids)
        answer_root = {"name": "answer_root", "lark_grammar": answer_start}
        tool_root = {"name": "tool_root", "lark_grammar": tool_root_lark}
        combined = {
            "name": "combined_root",
            "lark_grammar": "start: @tool_root | @answer_root",
        }
        return json.dumps(
            {
                "grammars": [
                    combined,
                    tool_root,
                    answer_root,
                    *answer_grammars,
                ]
            }
        )
    return json.dumps({"grammars": [{"name": "root", "lark_grammar": tool_root_lark}]})

_INKLING2_SPECIAL_ROLES = ("message_model", "end_message", "content_thinking", "content_text", "content_tool_json")


def _inkling2_grammar(spec):
    """Inkling 2 message framing around an answer grammar and/or tool calls.

    Output is a sequence of model messages (``<|message_model|>`` …
    ``<|end_message|>``): an optional thinking message when reasoning is open,
    then a text message holding the answer, and/or tool-call messages
    ``NAME<|content_invoke_tool_json|>{"name":NAME,"args":{…}}``.
    """

    ids = spec.get("special_token_ids") or {}
    missing = [role for role in _INKLING2_SPECIAL_ROLES if ids.get(role) is None]
    if missing:
        raise ValueError("Inkling 2 grammar needs special token ids: " + ", ".join(missing))
    m, e = _special_token_lark(ids["message_model"]), _special_token_lark(ids["end_message"])
    think, text = _special_token_lark(ids["content_thinking"]), _special_token_lark(ids["content_text"])
    tool = _special_token_lark(ids["content_tool_json"])
    grammars = []
    rules = [f"thinking: {m} {think} /(.|\\n)*/ {e}"]
    answer = spec.get("answer")
    if answer is not None:
        body = _compile_body(answer)
        answer_grammars = json.loads(body)["grammars"] if body.lstrip().startswith("{") else [
            {"lark_grammar": body}]
        answer_grammars[0]["name"] = "inkling2_answer"
        grammars.extend(answer_grammars)
        rules.append(f"text_message: {m} {text} @inkling2_answer {e}")
    else:
        rules.append(f"text_message: {m} {text} /(.|\\n)*/ {e}")
    tools = spec.get("tools") or ()
    mode = spec.get("mode", "auto")
    selected_name = spec.get("name")
    calls = []
    for tool_def in tools:
        function = tool_def.get("function", tool_def)
        name = function["name"]
        if not isinstance(name, str) or not name or re.search(r"<\|", name):
            raise ValueError("tool name cannot be represented by the Inkling 2 protocol")
        if selected_name is not None and name != selected_name:
            continue
        schema = deepcopy(function.get("parameters") or {"type": "object", "properties": {}})
        if not isinstance(schema, dict) or schema.get("type", "object") != "object":
            raise ValueError("Inkling 2 tools require an object parameter schema")
        prefix = _literal('{"name":' + json.dumps(name, ensure_ascii=False, separators=(",", ":")) + ',"args":')
        value, value_rules = _json_rules({"type": "object", **schema}, schema, f"json_{len(calls)}")
        rules.append(f"call_{len(calls)}: {m} {_literal(name)} {tool} {prefix} {value} " + _literal("}") + f" {e}")
        rules.extend(value_rules)
        calls.append(f"call_{len(calls)}")
    if tools and not calls:
        raise ValueError("no available tool for requested tool choice")
    lead = "thinking? " if spec.get("reasoning_open") else ""
    if calls:
        rules.append("call: " + " | ".join(calls))
        parallel = bool(spec.get("parallel", True))
        many = "call+" if parallel else "call"
        if mode == "auto":
            start = f"start: {lead}(text_message | text_message? {many})"
        else:
            start = f"start: {lead}{many}"
    else:
        start = f"start: {lead}text_message"
    root = {"name": "inkling2_root", "lark_grammar": start + "\n" + "\n".join(rules)}
    return json.dumps({"grammars": [root, *grammars]})


# Object keywords the per-argument grammar cannot express. The call's name and
# framing are still enforced; the server validates the arguments afterwards.
_HY4_FREE_FORM_KEYS = frozenset((
    "anyOf", "oneOf", "allOf", "not", "if", "$ref", "patternProperties", "propertyNames",
    "dependentRequired", "dependentSchemas", "minProperties", "maxProperties"))
_HY4_TEXT = "/(.|\\n)*/"


def _hy4_checked(rule, rules=()):
    """``(rule, rules)`` if llguidance can compile them, else unconstrained text."""

    error, warnings = LLMatcher.validate_grammar_with_warnings(
        json.dumps({"grammars": [{"name": "value", "lark_grammar": "\n".join(["start: " + rule, *rules])}]}))
    return (_HY4_TEXT, ()) if error or warnings else (rule, rules)


def _hy4_value_rule(schema, root, prefix):
    """``(rule, further rules)`` for one argument's value."""

    from hipengine.chat.hy4 import argument_types, resolve_schema

    types = argument_types(schema, root)
    schema = resolve_schema(schema, root)
    if types is None:
        return _HY4_TEXT, ()
    if types == {"string"}:
        try:
            return _hy4_checked(_string_rule(schema))
        except ValueError:
            return _HY4_TEXT, ()
    if "string" in types:
        # Strings are written bare, so only a closed value list narrows this.
        values = schema.get("enum")
        if not values:
            return _HY4_TEXT, ()
        return "(" + " | ".join(
            _literal(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
            for value in values) + ")", ()
    return _hy4_checked(*_json_rules(schema, root, prefix))


def _hy4_grammar(spec):
    """Hy4 tool calls, optionally after free text or instead of an answer.

    Every marker is a single special token, which a text or string rule cannot
    match, so values need no escaping and cannot run past their close marker.
    """

    from hipengine.chat.hy4 import HY4_GRAMMAR_MARKERS, resolve_schema

    ids = spec.get("special_token_ids") or {}
    missing = [role for role in HY4_GRAMMAR_MARKERS if ids.get(role) is None]
    if missing:
        raise ValueError("Hy4 grammar needs special token ids: " + ", ".join(missing))
    mark = {role: _special_token_lark(ids[role]) for role in HY4_GRAMMAR_MARKERS}

    def argument(key, value):
        return (f"{mark['arg_key_open']} {key} {mark['arg_key_close']} "
                f"{mark['arg_value_open']} {value} {mark['arg_value_close']}")

    selected_name = spec.get("name")
    rules, calls, any_free = [], [], False
    for tool in spec.get("tools") or ():
        function = tool.get("function", tool)
        name = function["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[^<>\s]+", name):
            raise ValueError("tool name cannot be represented by the Hy4 protocol")
        if selected_name is not None and name != selected_name:
            continue
        root = function.get("parameters") or {"type": "object", "properties": {}}
        parameters = resolve_schema(root, root)
        if not isinstance(parameters, dict) or parameters.get("type", "object") != "object":
            raise ValueError("Hy4 tools require an object parameter schema")
        properties = parameters.get("properties")
        extra = parameters.get("additionalProperties")
        required = set(parameters.get("required") or ())
        free_form = bool(_HY4_FREE_FORM_KEYS & set(parameters)) or not required <= set(properties or ())
        arguments = []
        if not free_form:
            for key in sorted(properties or {}, key=lambda key: key not in required):
                rule = f"arg_{len(calls)}_{len(arguments)}"
                value, value_rules = _hy4_value_rule(properties[key], root, f"json_{len(calls)}_{len(arguments)}")
                rules += [f"{rule}: " + argument(_literal(key), value), *value_rules]
                arguments.append(rule)
        free = free_form or extra or (properties is None and extra is not False)
        call = f"call_{len(calls)}"
        start, rule = _any_order(f"{call}_args", mark["tool_call_close"], arguments,
                                 0 if free_form else len(required), "free_arg" if free else None)
        rules += [f"{call}: {mark['tool_call_open']} {_literal(name)} {start}", rule]
        calls.append(call)
        any_free = any_free or free
    if not calls:
        raise ValueError("no available tool for requested tool choice")
    if any_free:
        rules.append("free_arg: " + argument("/(.|\\n)+/", _HY4_TEXT))
    # Naming a function asks for one call to it. Left open, Hy4 kept calling
    # the forced function with invented arguments.
    repeat = "+" if spec.get("parallel", True) and selected_name is None else ""
    rules.append(f"calls: {mark['tool_calls_open']} ({' | '.join(calls)}){repeat} {mark['tool_calls_close']}")

    grammars = []
    answer = spec.get("answer")
    if spec.get("mode", "auto") != "auto":
        start = "start: calls"
    elif answer is not None:
        body = _compile_body(answer)
        grammars = json.loads(body)["grammars"] if body.lstrip().startswith("{") else [{"lark_grammar": body}]
        grammars[0]["name"] = "hy4_answer"
        start = "start: @hy4_answer | calls"
    else:
        start = "start: text calls?"
        rules.append("text: " + _HY4_TEXT)
    root = {"name": "hy4_root", "lark_grammar": start + "\n" + "\n".join(rules)}
    return json.dumps({"grammars": [root, *grammars]})


def _compile_body(spec):
    if spec["format"] == "hy4_tools":
        return _hy4_grammar(spec)
    if spec["format"] == "inkling2_messages":
        return _inkling2_grammar(spec)
    if spec["format"] in {"mistral_tools", "mistral_v15_tools"}:
        return _mistral_grammar(spec)
    if spec["format"] == "qwen4exp_tools":
        if spec.get("answer") is not None and spec["mode"]=="auto":
            calls = json.loads(xml_tool_grammar(spec["tools"],mode="required",selected_name=spec.get("name"),
                                               parallel=spec.get("parallel",True)))["grammars"]
            calls[0]["name"] = "tool_root"
            answer = _compile_body(spec["answer"])
            answers = json.loads(answer)["grammars"] if answer.lstrip().startswith("{") else [
                {"lark_grammar":answer}]
            answers[0]["name"] = "answer_root"
            return json.dumps({"grammars":[
                {"name":"combined_root","lark_grammar":"start: @tool_root | @answer_root"},
                *calls,*answers]})
        return xml_tool_grammar(spec["tools"],mode=spec["mode"],selected_name=spec.get("name"),
                                parallel=spec.get("parallel",True))
    value = spec["value"]
    return grammar_from(spec["format"], value if isinstance(value,str) else json.dumps(value))


def compile_spec(spec):
    body = _compile_body(spec)
    if spec.get("format") == "inkling2_messages":
        # The message framing already carries the optional thinking message.
        return body
    thinking_markers = spec.get("thinking_markers")
    if thinking_markers and spec.get("format") not in {"mistral_tools", "mistral_v15_tools"}:
        if not isinstance(thinking_markers, (list, tuple)) or len(thinking_markers) != 2:
            raise ValueError("thinking_markers must be a pair of marker strings")
        ids = _mistral_special_ids(spec)
        grammars = json.loads(body)["grammars"] if body.lstrip().startswith("{") else [
            {"name": "answer", "lark_grammar": body}]
        first_name = grammars[0].get("name") or "answer"
        grammars[0]["name"] = first_name
        root = {
            "name": "thinking_root",
            "lark_grammar": (
                f"start: thinking? @{first_name}\n"
                f"thinking: {_special_token_lark(ids['think_open'])} "
                f"/(.|\\n)*/ {_special_token_lark(ids['think_close'])}"
            ),
        }
        return json.dumps({"grammars": [root, *grammars]})
    if not spec.get("reasoning_open"):
        return body
    grammars = json.loads(body)["grammars"] if body.lstrip().startswith("{") else [
        {"name":"answer","lark_grammar":body}]
    first_name = grammars[0].get("name") or "answer"
    grammars[0]["name"] = first_name
    # A model that closes reasoning on its own token names it by id.
    close_id = (spec.get("special_token_ids") or {}).get("think_close")
    close = "</think>" if close_id is None else _special_token_lark(close_id)
    root = {"name":"reasoning_root","lark_grammar":
            'start: /(.|\\n)*/ '+close+' @'+first_name}
    return json.dumps({"grammars":[root,*grammars]})


class GrammarSession:
    """One mutable matcher per request; a tokenizer may be shared read-only."""
    def __init__(self, tokenizer, spec):
        self.matcher = LLMatcher(tokenizer,compile_spec(spec))
        if self.matcher.is_error():
            raise ValueError("invalid output grammar: "+self.matcher.get_error())
        self.eos = set(tokenizer.eos_tokens)
        self.done = False

    def clone(self):
        """Checkpoint the matcher without replay or shared mutable parser state."""
        cloned = object.__new__(type(self))
        cloned.matcher = self.matcher.deep_copy()
        cloned.eos = set(self.eos)
        cloned.done = self.done
        return cloned

    def compute_mask_words(self):
        """Return the allowed-token bitmask as little-endian uint32 words.

        Bit ``i`` of word ``i // 32`` is set iff token ``i`` is allowed by the
        current matcher state. Does not consume a token or advance state.
        """
        allowed = self.allowed_tokens()
        packed = np.packbits(allowed, bitorder="little")
        pad = (-int(packed.size)) % 4
        if pad:
            packed = np.pad(packed, (0, pad))
        return packed.view(np.uint32).copy()

    def allowed_tokens(self):
        """Whether each token may come next. The matcher stays where it is.

        Its ``validate_tokens`` is no substitute: where only one text can follow, it also accepts the
        beginning of that text in tokens that a model does not continue from.
        """
        allowed = np.frombuffer(self.matcher.compute_logit_bias(),dtype=np.uint8)
        if self.matcher.is_error() or allowed.size == 0:
            raise ValueError("grammar mask failed: "+self.matcher.get_error())
        return allowed != 0

    def mask_logits(self, logits, allowed=None):
        """Return a masked copy without consuming a token or advancing state. ``allowed`` is ``allowed_tokens()``, if known."""
        scores = np.asarray(logits,dtype=np.float32).copy()
        allowed = self.allowed_tokens() if allowed is None else allowed
        if len(allowed)!=len(scores):
            raise ValueError("grammar mask failed: "+self.matcher.get_error())
        scores[~allowed] = -np.inf
        return scores

    def accept_token(self, token):
        """Advance the matcher after the caller has selected an allowed token."""
        if not self.matcher.consume_token(int(token)):
            raise ValueError("grammar rejected selected token: "+self.matcher.get_error())
        self.done = token in self.eos or self.matcher.is_stopped()

    def select(self, logits, *, suppress=(), logit_bias=()):
        scores = self.mask_logits(logits)
        for token,bias in logit_bias:
            scores[int(token)] += float(bias)
        for token in suppress:
            scores[int(token)] = -np.inf
        if not np.isfinite(scores).any():
            raise ValueError("grammar and token controls allow no finite token")
        token = int(np.argmax(scores))
        self.accept_token(token)
        return token


def compute_grammar_mask_words(sessions):
    """Compute per-row uint32 allowed-token masks, parallel for >2 rows.

    Preserves input order and raises the first matcher error. One or two rows
    stay serial to avoid thread-pool wake-up overhead, matching the source
    guidance.
    """
    items = tuple(sessions)
    if not items:
        return ()
    if len(items) <= 2:
        return tuple(session.compute_mask_words() for session in items)
    workers = min(32, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return tuple(pool.map(lambda session: session.compute_mask_words(), items))


class _TekkenTokenizerAdapter:
    """llguidance TokenizerWrapper adapter for the torch-free Tekken tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_id = int(tokenizer.eos_id)
        self.bos_token_id = int(tokenizer.bos_id)
        self.tokens = tuple(
            str(token).encode("utf-8") for token in tokenizer.special_tokens
        ) + tuple(tokenizer.token_bytes)
        self.special_token_ids = tuple(range(int(tokenizer.num_special_tokens)))

    def __call__(self, value):
        if isinstance(value, (bytes, bytearray)):
            raise TypeError("Tekken tokenizer adapter expects text")
        return [int(token) for token in self.tokenizer.encode_special(value)]


def make_tokenizer(tokenizer, *, eos_token=None):
    from tokenizers import Tokenizer as _HFTokenizer

    if isinstance(tokenizer, _HFTokenizer):
        if eos_token is None:
            raise ValueError("a Hugging Face tokenizers.Tokenizer needs an explicit eos_token")
        return LLTokenizer(tokenizer.to_str(), n_vocab=int(tokenizer.get_vocab_size()),
                           eos_token=int(eos_token))
    if hasattr(tokenizer, "encoder") and hasattr(tokenizer, "tokens"):
        return LLTokenizer(tokenizer.encoder.to_str(),n_vocab=len(tokenizer.tokens),
                           eos_token=tokenizer.eos_token_id)
    if hasattr(tokenizer, "encode_special") and hasattr(tokenizer, "token_bytes"):
        return LLTokenizer(
            TokenizerWrapper(_TekkenTokenizerAdapter(tokenizer)),
            n_vocab=int(tokenizer.vocab_size),
            eos_token=int(tokenizer.eos_id),
        )
    raise TypeError("unsupported tokenizer for grammar masks")
