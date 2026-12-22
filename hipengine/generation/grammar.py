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
        rules,sequence = [],[]
        for number,(key,value_schema) in enumerate(properties.items()):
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
                definition = dict(value_schema)
                if "$defs" in schema:
                    definition["$defs"] = schema["$defs"]
                value = "%json "+json.dumps(definition)
                rules.append(f'{rule}: {_literal("<parameter="+key+">"+chr(10))} {value} '
                             f'{_literal(chr(10)+"</parameter>"+chr(10))}')
            sequence.append(rule if key in required else f"{rule}?")
        body = ('start: arguments "</function>\\n" </tool_call>\narguments: '+
                " ".join(sequence)+"\n"+"\n".join(rules))
        begin = "<tool_call>\n<function="+name+">\n"
        tags.append(StructTag(trigger="<tool_call>",begin=begin,grammar=body,end=""))
        index = len(required_rules)
        required_rules.append(dict(name=f"call_{index}",lark_grammar=
            'start: <tool_call> '+_literal(begin[len("<tool_call>"):])+
            ' arguments "</function>\\n" </tool_call>\narguments: '+" ".join(sequence)+"\n"+"\n".join(rules)))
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
    call_rules = []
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
        call_rules.append(
            f'call_{len(call_rules)}: {tool_calls} {_literal(name)} {args} '
            f"%json {json.dumps(schema, ensure_ascii=False)}"
        )
    if not call_rules:
        raise ValueError("no available tool for requested tool choice")
    prefix = "thinking? " if thinking else ""
    thinking_rule = ("\n" + _mistral_thinking_rule(ids)) if thinking else ""
    call_alias = "call: " + " | ".join(
        f"call_{index}" for index in range(len(call_rules))
    )
    call_body = "\n".join(call_rules) + "\n" + call_alias
    if mode == "auto":
        repetition = "(call text)*" if parallel else "(call text)?"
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
        rules.append(
            f"call_{len(calls)}: {m} {_literal(name)} {tool} {prefix} "
            f"%json {json.dumps(schema, ensure_ascii=False)} " + _literal("}") + f" {e}"
        )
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


def _hy4_checked(rule):
    """``rule`` if llguidance can compile it, else unconstrained text."""

    error, warnings = LLMatcher.validate_grammar_with_warnings(
        json.dumps({"grammars": [{"name": "value", "lark_grammar": "start: " + rule}]}))
    return _HY4_TEXT if error or warnings else rule


def _hy4_value_rule(schema, root):
    from hipengine.chat.hy4 import argument_types, resolve_schema

    types = argument_types(schema, root)
    schema = resolve_schema(schema, root)
    if types is None:
        return _HY4_TEXT
    if types == {"string"}:
        try:
            return _hy4_checked(_string_rule(schema))
        except ValueError:
            return _HY4_TEXT
    if "string" in types:
        # Strings are written bare, so only a closed value list narrows this.
        values = schema.get("enum")
        if not values:
            return _HY4_TEXT
        return "(" + " | ".join(
            _literal(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
            for value in values) + ")"
    definition = dict(schema)
    for key in ("$defs", "definitions"):
        if key in root:
            definition[key] = root[key]
    return _hy4_checked("%json " + json.dumps(definition, ensure_ascii=False))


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
    rules, calls = [], []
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
        sequence = []
        if not free_form:
            for number, (key, schema) in enumerate((properties or {}).items()):
                rule = f"arg_{len(calls)}_{number}"
                rules.append(f"{rule}: " + argument(_literal(key), _hy4_value_rule(schema, root)))
                sequence.append(rule if key in required else rule + "?")
        if free_form or extra or (properties is None and extra is not False):
            sequence.append("free_arg*")
        call = f"call_{len(calls)}"
        rules.append(" ".join([f"{call}: {mark['tool_call_open']} {_literal(name)}", *sequence,
                               mark["tool_call_close"]]))
        calls.append(call)
    if not calls:
        raise ValueError("no available tool for requested tool choice")
    if any("free_arg*" in rule for rule in rules):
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
        allowed = np.frombuffer(self.matcher.compute_logit_bias(),dtype=np.uint8)
        if self.matcher.is_error() or allowed.size == 0:
            raise ValueError("grammar mask failed: "+self.matcher.get_error())
        packed = np.packbits(allowed != 0, bitorder="little")
        pad = (-int(packed.size)) % 4
        if pad:
            packed = np.pad(packed, (0, pad))
        return packed.view(np.uint32).copy()

    def mask_logits(self, logits):
        """Return a masked copy without consuming a token or advancing state."""
        scores = np.asarray(logits,dtype=np.float32).copy()
        allowed = np.frombuffer(self.matcher.compute_logit_bias(),dtype=np.uint8)
        if self.matcher.is_error() or len(allowed)!=len(scores):
            raise ValueError("grammar mask failed: "+self.matcher.get_error())
        scores[allowed==0] = -np.inf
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
