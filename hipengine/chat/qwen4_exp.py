"""Qwen4Exp's embedded-template renderer and XML-parameter tool protocol."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import json
import re

from jinja2.sandbox import ImmutableSandboxedEnvironment

from hipengine.chat.errors import ChatRequestError


_OUTPUT_DELIMITERS = frozenset(('<tool_call>', '</tool_call>', '<think>', '</think>'))


def decode_generated_text(tokenizer, token_ids):
    """Keep the parser's delimiters even when GGUF marks them as controls."""
    vocab = getattr(tokenizer, 'token_to_id', {})
    markers = {vocab[tag]: tag for tag in _OUTPUT_DELIMITERS if tag in vocab}
    if not markers:
        return tokenizer.decode(token_ids, skip_special=True)
    parts = []
    start = 0
    for index, token in enumerate(token_ids):
        if token in markers:
            if index > start:
                parts.append(tokenizer.decode(token_ids[start:index], skip_special=True))
            parts.append(markers[token])
            start = index + 1
    if not start:
        return tokenizer.decode(token_ids, skip_special=True)
    if start < len(token_ids):
        parts.append(tokenizer.decode(token_ids[start:], skip_special=True))
    return ''.join(parts)


class GeneratedTextStream:
    """Decode tokens as they arrive; the pieces add up to ``decode_generated_text``."""

    def __init__(self, tokenizer):
        vocab = getattr(tokenizer, 'token_to_id', {})
        self._markers = {vocab[tag]: tag for tag in _OUTPUT_DELIMITERS if tag in vocab}
        self._new_decoder = lambda: tokenizer.incremental_decoder(skip_special=True)
        self._decoder = self._new_decoder()

    def feed(self, token_ids):
        parts = []
        for token in token_ids:
            if token in self._markers:
                parts += self._decoder.feed((), final=True), self._markers[token]
                self._decoder = self._new_decoder()
            else:
                parts.append(self._decoder.feed((token,)))
        return ''.join(parts)


def _raise_template_error(message):
    raise ChatRequestError(str(message), param="messages")


# HuggingFace transformers extends Jinja with {% generation %} blocks. They mark
# the assistant spans it counts as generated (return_assistant_tokens_mask) and
# are transparent when the prompt is rendered, so each becomes a block that
# renders its body. The whitespace-control markers move with the tag. Qwen4's
# template carries one such block; the Flash-Next template has none.
_GENERATION_TAG = re.compile(r"(\{%[-+]?)\s*(end)?generation\s*([-+]?%\})")


def _jinja2_source(source):
    return _GENERATION_TAG.sub(
        lambda match: "{} {} {}".format(
            match.group(1), "endif" if match.group(2) else "if true", match.group(3)
        ),
        source,
    )


@lru_cache(maxsize=8)
def _compile_template(source):
    env = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    env.globals["raise_exception"] = _raise_template_error
    env.filters["tojson"] = lambda value,**kwargs: json.dumps(value,ensure_ascii=False,**kwargs)
    return env.from_string(_jinja2_source(source))


def render_qwen4_exp_chat(template, messages, *, tools=None, enable_thinking=None,
                         add_generation_prompt=True, reasoning_effort=None):
    if not template:
        raise ChatRequestError(
            "Qwen4Exp requires its embedded GGUF chat template", param="messages"
        )
    normalized = []
    for message in messages:
        row = deepcopy(dict(message) if isinstance(message,Mapping) else message.model_dump())
        for call in row.get("tool_calls") or ():
            function = call.get("function",call)
            arguments = function.get("arguments")
            if isinstance(arguments,str):
                try:
                    function["arguments"] = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError as exc:
                    raise ChatRequestError(
                        "tool_call.function.arguments must be valid JSON",
                        param="messages",
                    ) from exc
            if function.get("arguments") is not None and not isinstance(function["arguments"],dict):
                raise ChatRequestError(
                    "tool_call.function.arguments must be an object", param="messages"
                )
        normalized.append(row)
    kwargs = dict(messages=normalized,tools=tools,
                  add_generation_prompt=add_generation_prompt)
    if enable_thinking is not None:
        kwargs["enable_thinking"] = bool(enable_thinking)
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    try:
        return _compile_template(template).render(**kwargs)
    except ChatRequestError:
        raise
    except Exception as exc:
        raise ChatRequestError(str(exc), param="messages") from exc


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    arguments: str
    raw_text: str


@dataclass(frozen=True)
class ParsedToolOutput:
    content: str
    tool_calls: tuple[ParsedToolCall,...]
    invalid_blocks: tuple[str,...] = ()


_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>",re.DOTALL)
_FUNCTION = re.compile(r"\s*<function=([^<>\s]+)>(.*?)</function>\s*",re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^<>\s]+)>(.*?)</parameter>",re.DOTALL)


def _parameter_value(text,schema):
    # The trained format wraps each parameter in one newline, not JSON quoting.
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    kind = schema.get("type")
    if kind=="string":
        return text
    if kind in ("integer","number","boolean","object","array","null"):
        value = json.loads(text)
        valid = {
            "integer":type(value) is int,
            "number":type(value) in (int,float),
            "boolean":type(value) is bool,
            "object":isinstance(value,dict),
            "array":isinstance(value,list),
            "null":value is None,
        }
        if not valid[kind]:
            raise ValueError("parameter type mismatch")
        return value
    try:
        return json.loads(text)
    except ValueError:
        return text


class Qwen4ExpTextStream:
    """The text of an answer while the model writes it, up to the first tool call.

    Yields ``(field, tool_index, name, text)``. Thinking has been split off before. From a call on it is ``buffered``:
    the rest waits for ``Qwen4ExpToolParser.parse`` over the finished output. Space at both ends of the text is left out,
    as it is there.
    """

    _MARKS = ("<tool_call>", "</tool_call>")
    state = "text"

    def __init__(self):
        self.content,self.buffered,self._held = "",False,""

    def feed(self,text):
        if self.buffered:
            return
        text = self._held+text
        starts = [text.index(mark) for mark in self._MARKS if mark in text]
        self.buffered = bool(starts)
        end = min(starts) if starts else len(text)-max(
            (n for mark in self._MARKS for n in range(1,len(mark)) if text.endswith(mark[:n])),default=0)
        end = len(text[:end].rstrip())
        self._held = text[end:]
        yield from self._say(text[:end])

    def finish(self):
        held,self._held = self._held,""
        yield from self._say(held.rstrip())

    def _say(self,text):
        text = text if self.content else text.lstrip()
        if text:
            self.content += text
            yield "content",-1,"",text


class Qwen4ExpToolParser:
    name = "qwen4exp_xml_parameters"
    requires_declared_tools = True
    capabilities = {
        "parser":name,"format":"qwen_xml_parameters","strict_malformed_blocks_rejected":True,
        "json_compatibility":True,"streaming_validation":"buffer_then_emit_json_argument_fragments",
        "strict_decoding_scope":"xml_function_parameters_with_declared_schemas",
        "required_tool_start_forcing_scope":"grammar_mask",
        "specific_tool_name_prefix_forcing_scope":"grammar_mask",
        "strict_tool_schema_prefix_anchor":False,
        "tool_call_close_repair":False,
    }

    def tool_stream(self,names):
        return Qwen4ExpTextStream()

    def parse_with_initial_reasoning(self,text,*,tools=None,initially_open=False):
        result = self.parse("<think>"+text if initially_open else text,tools=tools)
        if initially_open:
            return ParsedToolOutput(result.content.removeprefix("<think>"),result.tool_calls,result.invalid_blocks)
        return result

    def parse(self,model_output,*,tools=None):
        text = str(model_output)
        thinking_spans = [(m.start(),m.end()) for m in
                          re.finditer(r"<think>.*?(?:</think>|$)",text,re.DOTALL)]
        masked = text
        for start,end in thinking_spans:
            masked = masked[:start]+" "*(end-start)+masked[end:]
        schemas = {}
        for tool in tools or ():
            function = tool.get("function",tool)
            schemas[function.get("name")] = function.get("parameters",{}).get("properties",{})
        calls,invalid,parts = [],[],[]
        cursor = 0
        for block in _BLOCK.finditer(masked):
            gap = text[cursor:block.start()]
            parts.append(gap)
            masked_gap = masked[cursor:block.start()]
            if "<tool_call>" in masked_gap or "</tool_call>" in masked_gap:
                invalid.append(gap)
            raw,body = block.group(0),block.group(1)
            try:
                match = _FUNCTION.fullmatch(body)
                if match:
                    name,args_text = match.groups()
                    arguments = {}
                    end = 0
                    for parameter in _PARAMETER.finditer(args_text):
                        key,value = parameter.groups()
                        if args_text[end:parameter.start()].strip() or key in arguments:
                            raise ValueError("invalid or duplicate parameter")
                        arguments[key] = _parameter_value(value,schemas.get(name,{}).get(key,{}))
                        end = parameter.end()
                    if args_text[end:].strip():
                        raise ValueError("unparsed function content")
                else:
                    obj = json.loads(body)
                    obj = obj.get("function",obj)
                    name,arguments = obj["name"],obj.get("arguments",{})
                    if isinstance(arguments,str):
                        arguments = json.loads(arguments)
                if not isinstance(name,str) or not name or not isinstance(arguments,dict):
                    raise ValueError("invalid tool call")
                calls.append(ParsedToolCall(name,json.dumps(arguments,ensure_ascii=False,allow_nan=False),raw))
            except (ValueError,TypeError,KeyError,AttributeError):
                invalid.append(raw)
                parts.append(raw)
            cursor = block.end()
        tail = text[cursor:]
        if "<tool_call>" in masked[cursor:] or "</tool_call>" in masked[cursor:]:
            invalid.append(tail)
        parts.append(tail)
        return ParsedToolOutput("".join(parts).strip(),tuple(calls),tuple(invalid))


class Qwen4ExpReasoningParser:
    def __init__(self,tokenizer):
        self.tokenizer = tokenizer

    def initially_open(self,prompt):
        assistant = str(prompt).rsplit("<|im_start|>assistant",1)[-1]
        return assistant.rfind("<think>") > assistant.rfind("</think>")

    def initially_open_ids(self,ids):
        return self.initially_open(self.tokenizer.decode(ids,skip_special=False))
