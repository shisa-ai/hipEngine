"""Sampling constraints derived from a request: stops, tools, grammar and budgets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hipengine.generation import GenerationStreamChunk
from hipengine.generation.constraints import ToolCallConstraintSpec
from hipengine.generation.logprobs import logprob_text
from hipengine.server.chat_output import _TOOL_CALL_END_MARKER, _TOOL_CALL_START_MARKER
from hipengine.server.chat_prompt import _render_chat_prompt_for_request
from hipengine.server.chat_result_policy import (
    json_schema_root_object,
    tool_choice_mode,
    tool_function,
)
from hipengine.server.config import (
    ServerConfig,
    _THINKING_CLOSE_MARKER,
    _THINKING_START_MARKER,
    _model_chat_protocol_target,
    _thinking_close_marker,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.finish import _stop_strings
from hipengine.server.prompt_tokens import _tokenize_text, _tokenizer_capability_flags
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.structured_requests import (
    _guided_choice_values,
    _guided_json_mode,
    _guided_json_mode_from_value,
    _guided_json_schema,
    _guided_regex_pattern,
    _response_format_json_schema,
    _response_format_mode,
)
from hipengine.server.thinking import (
    _THINKING_BUDGET_UNSET,
    _ThinkingControl,
    _effective_thinking_token_cap,
    _request_thinking_control,
    _request_waives_thinking_limit,
    _thinking_effectively_open,
    _thinking_generation_budget,
)


def _thinking_budget_sampling_kwargs(
    config: ServerConfig,
    request: ChatCompletionRequest,
    *,
    engine: Any,
    max_context_tokens: int | None,
    prepared_thinking: _ThinkingControl | None = None,
    generation_budget: Any = _THINKING_BUDGET_UNSET,
) -> dict[str, Any]:
    if prepared_thinking is None:
        _prompt, thinking = _render_chat_prompt_for_request(
            request,
            chat_default_max_tokens=config.chat_default_max_tokens,
            engine=engine,
            max_context_tokens=max_context_tokens,
            validate_tool_transcript=False,
        )
    else:
        thinking = prepared_thinking
    # The JSON-object constraint only defers to the reasoning phase through a
    # thinking-budget state. When the template opens reasoning and no budget
    # was asked for, install a phase tracker (close sequence, cap at the
    # generation budget) so the constraint starts after </think> instead of
    # forcing "{" as the first reasoning token.
    phase_tracking = (
        thinking.effective_enabled is True
        and _json_object_close_forcing(request)
        and bool(getattr(_model_chat_protocol_target(engine), "supports_thinking_budget", True))
    )
    if thinking.enabled is False or thinking.effective_enabled is False or (
        thinking.hard_think_cap is None and not thinking.min_answer_tokens and not phase_tracking
    ):
        return {}
    if generation_budget is _THINKING_BUDGET_UNSET:
        generation_budget = _thinking_generation_budget(
            request, chat_default_max_tokens=config.chat_default_max_tokens,
        )
    if generation_budget == 0:
        return {}  # No tokens will be selected, including closing tokens.
    close_text = thinking.hard_close_sequence or _thinking_close_marker(
        _model_chat_protocol_target(engine)
    )
    # A default is best effort. A limit the client named must not vanish here:
    # without closing tokens no route can enforce it.
    required = thinking.budget_requested and not _request_waives_thinking_limit(request)
    try:
        close_token_ids = _tokenize_text(engine, close_text)
    except OpenAIHTTPError as exc:
        if required:
            raise OpenAIHTTPError(
                exc.status_code,
                f"cannot enforce the requested thinking budget: {exc}",
                error_type=exc.error_type, code=exc.code, param="thinking_budget",
            ) from exc
        return {}
    if not close_token_ids:
        if required:
            raise OpenAIHTTPError(
                501,
                f"cannot enforce the requested thinking budget: {close_text!r} encodes to no tokens",
                error_type="server_error", code="unsupported_feature", param="thinking_budget",
            )
        return {}
    cap = _effective_thinking_token_cap(thinking, close_token_ids, generation_budget)
    if cap is None and phase_tracking and generation_budget is not None:
        cap = max(0, int(generation_budget) - len(close_token_ids))
    if cap is None:
        return {}
    return {
        "thinking_close_token_ids": close_token_ids,
        "thinking_hard_token_cap": cap,
        "thinking_soft_close_window": min(int(thinking.soft_close_window or 0), cap),
        "thinking_budget_requested": thinking.budget_requested,
    }


def _reasoning_off_suppress_token_ids(
    request: ChatCompletionRequest,
    engine: Any,
    *,
    prepared_thinking: _ThinkingControl | None,
    chat_default_max_tokens: int | None,
) -> tuple[int, ...]:
    """Tokens that open a reasoning block, suppressed while reasoning is off.

    A model whose off level is only a hint (Inkling 2 at effort 0 still opens
    its thinking channel) declares ``reasoning_off_suppress_markers``; each
    marker must be one token.
    """

    target = _model_chat_protocol_target(engine)
    markers = tuple(getattr(target, "reasoning_off_suppress_markers", ()) or ())
    if not markers:
        return ()
    thinking = _request_thinking_control(
        request, engine, chat_default_max_tokens=chat_default_max_tokens,
        prepared=prepared_thinking,
    )
    if thinking.enabled is not False and thinking.effective_enabled is not False:
        return ()
    token_ids: list[int] = []
    for marker in markers:
        ids = _tokenize_text(engine, str(marker))
        if len(ids) != 1:
            raise OpenAIHTTPError(
                500, f"reasoning-off marker {marker!r} is not a single token",
                code="server_error",
            )
        token_ids.append(int(ids[0]))
    return tuple(token_ids)


def _no_tool_sampling_suppress_token_ids(
    request: ChatCompletionRequest,
    engine: Any,
) -> tuple[int, ...]:
    if not request.tools:
        return ()
    mode, _name = tool_choice_mode(request.tool_choice)
    if mode != "none":
        return ()
    marker = str(
        getattr(_model_chat_protocol_target(engine), "tool_call_start_marker", None)
        or _TOOL_CALL_START_MARKER
    )
    try:
        token_ids = _tokenize_text(engine, marker)
    except OpenAIHTTPError:
        return ()
    # Only a marker that is one token can be suppressed without side effects:
    # the first piece of a multi-token marker is ordinary text (such as "<").
    if len(token_ids) != 1:
        return ()
    return (int(token_ids[0]),)


def _grammar_sampling_spec(request, engine, *, prepared_thinking: _ThinkingControl | None = None):
    target = _model_chat_protocol_target(engine)
    if not getattr(target,"supports_grammar",False):
        return None
    spec = None
    explicit = getattr(request,"grammar",None)
    guided = getattr(request,"guided_grammar",None)
    if explicit is not None and guided is not None:
        raise OpenAIHTTPError(400,"choose grammar or guided_grammar",param="grammar")
    grammar_text = explicit if explicit is not None else guided
    if _response_format_mode(request) in {"json_object","json_schema"}:
        spec = {"format":"json_schema","value":_response_format_json_schema(request) or {"type":"object"}}
    elif _guided_json_mode(request) in {"json_object","json_schema"}:
        spec = {"format":"json_schema","value":_guided_json_schema(request) or {"type":"object"}}
    elif getattr(request,"guided_regex",None) is not None:
        spec = {"format":"regex","value":_guided_regex_pattern(request.guided_regex,validate=True)}
    elif getattr(request,"guided_choice",None) is not None:
        spec = {"format":"choice","value":list(_guided_choice_values(request.guided_choice,validate=True))}
    if grammar_text is not None:
        if spec is not None or not isinstance(grammar_text,str) or not grammar_text.strip():
            raise OpenAIHTTPError(400,"grammar must be a nonempty string and cannot combine with other formats",param="grammar")
        spec = {"format":"grammar","value":grammar_text}
    tools = getattr(request,"tools",None)
    if tools:
        mode,name = tool_choice_mode(request.tool_choice)
        if mode!="none" and getattr(target,"model_owned_tool_grammar",False):
            grammar_format = str(
                getattr(target, "model_owned_tool_grammar_format", "qwen4exp_tools")
            )
            spec = {"format":grammar_format,"tools":tools,
                    "mode":"required" if mode in {"required","function"} else "auto",
                    "name":name,"answer":spec,"parallel":request.parallel_tool_calls is not False}
    envelope = getattr(target, "grammar_envelope", None)
    if spec is not None and envelope and spec.get("format") != envelope:
        # Models whose output is framed (message headers, channels) own the
        # framing; the requested format becomes the answer inside it.
        spec = {"format": str(envelope), "answer": spec}
    if spec is not None:
        thinking_markers = getattr(target, "grammar_thinking_markers", None)
        special_ids = getattr(target, "grammar_special_token_ids", None)
        if special_ids is not None:
            spec["special_token_ids"] = dict(special_ids)
        if isinstance(request,ChatCompletionRequest):
            if thinking_markers:
                spec["thinking_markers"] = list(thinking_markers)
            else:
                thinking = _request_thinking_control(
                    request, engine, chat_default_max_tokens=None, prepared=prepared_thinking
                )
                spec["reasoning_open"] = _thinking_effectively_open(thinking)
        from hipengine.generation.grammar import compile_spec
        from llguidance import LLMatcher
        try:
            grammar = compile_spec(spec)
            error,warnings = LLMatcher.validate_grammar_with_warnings(
                grammar,tokenizer=getattr(target,"grammar_tokenizer",None))
            if error or warnings:
                raise ValueError("; ".join(warnings))
        except (ValueError,AssertionError,TypeError) as exc:
            raise OpenAIHTTPError(400,str(exc),code="invalid_request",param="grammar") from exc
    return spec


def _tool_call_sampling_constraint(
    request: ChatCompletionRequest,
    engine: Any,
    *,
    chat_default_max_tokens: int | None,
    prepared_thinking: _ThinkingControl | None = None,
) -> ToolCallConstraintSpec | None:
    if getattr(_model_chat_protocol_target(engine),"model_owned_tool_grammar",False):
        return None
    tokenizer_caps = _tokenizer_capability_flags(engine)
    if not request.tools or not tokenizer_caps["tokenize"] or not tokenizer_caps["detokenize"]:
        return None
    mode, requested_name = tool_choice_mode(request.tool_choice)
    if mode == "none":
        return None
    if mode == "function":
        names = () if requested_name is None else (str(requested_name),)
        constraint_mode = "required"
    else:
        names = tuple(
            str(name)
            for tool in request.tools
            if isinstance((name := tool_function(tool).get("name")), str) and name
        )
        constraint_mode = "required" if mode == "required" else "auto"
    if not names:
        return None
    thinking = _request_thinking_control(
        request,
        engine,
        chat_default_max_tokens=chat_default_max_tokens,
        prepared=prepared_thinking,
    )
    # Whether a reasoning block may appear: the template's effective state
    # when known, otherwise anything not explicitly disabled.
    thinking_enabled = (
        thinking.effective_enabled
        if thinking.effective_enabled is not None
        else thinking.enabled is not False
    )
    forbidden = (_THINKING_START_MARKER,) if not thinking_enabled else ()
    return ToolCallConstraintSpec(
        tool_names=names,
        mode=constraint_mode,
        envelope="xml",
        parallel_tool_calls=request.parallel_tool_calls is not False,
        forbidden_text_prefixes=forbidden,
        thinking_start_marker=_THINKING_START_MARKER if thinking_enabled else None,
        thinking_end_marker=_THINKING_CLOSE_MARKER if thinking_enabled else None,
    )


def _required_tool_sampling_forced_prefix(
    request: ChatCompletionRequest,
    engine: Any,
) -> tuple[tuple[int, ...], bool]:
    if getattr(_model_chat_protocol_target(engine),"model_owned_tool_grammar",False):
        return (), False
    if not request.tools:
        return (), False
    mode, _name = tool_choice_mode(request.tool_choice)
    if mode not in {"required", "function"}:
        return (), False
    try:
        start_ids = _tokenize_text(engine, _TOOL_CALL_START_MARKER)
    except OpenAIHTTPError:
        return (), False
    start = tuple(int(token_id) for token_id in start_ids)
    name = _specific_tool_name_prefix_target(request)
    if name is None:
        return start, False
    try:
        prefix_ids = _tokenize_text(engine, f"{_TOOL_CALL_START_MARKER}\n<function={name}>\n")
    except OpenAIHTTPError:
        return start, False
    prefix = tuple(int(token_id) for token_id in prefix_ids)
    return (prefix or start), False


def _tool_call_sequence_completion_token_sequences(
    request: ChatCompletionRequest,
    engine: Any,
    forced_tool_token_ids: Sequence[int],
    *,
    include_object_close: bool,
) -> tuple[tuple[int, ...], ...]:
    if getattr(_model_chat_protocol_target(engine),"model_owned_tool_grammar",False):
        return ()
    return _tool_call_close_repair_token_sequences(
        request,
        engine,
        forced_tool_token_ids,
        include_object_close=include_object_close,
    )


def _specific_tool_name_prefix_target(request: ChatCompletionRequest) -> str | None:
    if not request.tools:
        return None
    mode, requested_name = tool_choice_mode(request.tool_choice)
    if mode == "function":
        return requested_name
    if mode != "required":
        return None
    names: list[str] = []
    for tool in request.tools:
        name = tool_function(tool).get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names[0] if len(names) == 1 else None


def _tool_call_close_repair_token_sequences(
    request: ChatCompletionRequest,
    engine: Any,
    forced_tool_token_ids: Sequence[int],
    *,
    include_object_close: bool,
) -> tuple[tuple[int, ...], ...]:
    if not request.tools:
        return ()
    mode, _name = tool_choice_mode(request.tool_choice)
    if mode not in {"auto", "required", "function"}:
        return ()
    try:
        marker_ids = _tokenize_text(engine, _TOOL_CALL_END_MARKER)
    except OpenAIHTTPError:
        return ()
    object_close_ids: tuple[int, ...] = ()
    if include_object_close:
        try:
            object_close_ids = _tokenize_text(engine, f"}}}}{_TOOL_CALL_END_MARKER}")
        except OpenAIHTTPError:
            pass
    full = tuple(int(token_id) for token_id in marker_ids)
    object_close = tuple(int(token_id) for token_id in object_close_ids)
    forced = tuple(int(token_id) for token_id in forced_tool_token_ids)
    sequences: list[tuple[int, ...]] = []
    for sequence in (object_close, full):
        if sequence and sequence not in sequences and not _token_sequence_occurs(forced, sequence):
            sequences.append(sequence)
    return tuple(sequences)


def _token_sequence_occurs(token_ids: Sequence[int], sequence: Sequence[int]) -> bool:
    tokens = tuple(int(token_id) for token_id in token_ids)
    target = tuple(int(token_id) for token_id in sequence)
    if not target or len(target) > len(tokens):
        return False
    return any(
        tokens[index : index + len(target)] == target
        for index in range(len(tokens) - len(target) + 1)
    )


def _json_object_close_forcing_for_phase(
    request: CompletionRequest | ChatCompletionRequest,
    engine: Any,
    *,
    thinking_budget: Mapping[str, Any],
    prepared_thinking: _ThinkingControl | None,
    chat_default_max_tokens: int | None,
) -> bool:
    """JSON-object forcing, unless it would start inside an open reasoning block.

    The constraint follows the reasoning phase only through a thinking-budget
    state. Without one (a model that cannot track ``</think>`` on the host), a
    prompt that opens reasoning would get ``{`` forced as its first reasoning
    token, so the forcing is skipped and the structured-output check still
    validates the answer.
    """

    if not _json_object_close_forcing(request):
        return False
    if not getattr(_model_chat_protocol_target(engine), "supports_json_object_close_forcing", True):
        # The generator enforces JSON another way (its output grammar) or not
        # at all; the answer is validated after generation either way.
        return False
    if not isinstance(request, ChatCompletionRequest) or thinking_budget:
        return True
    if request.continuation_id is not None:
        return True
    thinking = _request_thinking_control(
        request, engine, chat_default_max_tokens=chat_default_max_tokens,
        prepared=prepared_thinking,
    )
    return thinking.effective_enabled is not True


def _json_object_close_forcing(request: CompletionRequest | ChatCompletionRequest) -> bool:
    response_mode = _response_format_mode(request)
    guided_mode = _guided_json_mode_from_value(getattr(request, "guided_json", None), validate=False)
    if response_mode == "json_object" or guided_mode == "json_object":
        return True
    if response_mode == "json_schema" and json_schema_root_object(_response_format_json_schema(request)):
        return True
    return bool(guided_mode == "json_schema" and json_schema_root_object(_guided_json_schema(request)))


def _request_eos_token_id(
    request: CompletionRequest | ChatCompletionRequest,
    engine: Any,
) -> int | None:
    """Resolve the model EOS before validating a minimum-output request."""
    if request.eos_token_id is not None:
        return int(request.eos_token_id)
    if not request.min_tokens:
        return None
    target = _model_chat_protocol_target(engine, initialize=True)
    eos = getattr(getattr(target, "tokenizer", None), "eos_token_id", None)
    if eos is None:
        raise OpenAIHTTPError(
            400,
            "min_tokens requires eos_token_id when the model tokenizer does not declare one",
            code="invalid_request",
            param="min_tokens",
        )
    return int(eos)


def _stop_tokens_from_stop(
    stop: str | list[str] | None,
    engine: Any,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Lower tokenizable OpenAI stop strings to token stop metadata."""

    stops = tuple(item for item in _stop_strings(stop) if item)
    tokenizer = getattr(engine, "tokenize", None)
    if not stops or not callable(tokenizer):
        return (), ()
    token_ids: list[int] = []
    sequences: list[tuple[int, ...]] = []
    for item in stops:
        # BPE often merges the preceding whitespace into the first word.
        # Keep the standalone spelling and the common contextual spellings;
        # arbitrary token-boundary substrings still use response post-trimming.
        spellings = (item,) if item[0].isspace() else (item, " " + item, "\n" + item)
        for spelling in spellings:
            try:
                ids = tuple(int(token) for token in tokenizer(spelling))
            except (KeyError, NotImplementedError, TypeError, ValueError):
                continue
            if len(ids) == 1:
                if ids[0] not in token_ids:
                    token_ids.append(ids[0])
            elif len(ids) > 1 and ids not in sequences:
                sequences.append(ids)
    return tuple(token_ids), tuple(sequences)


def _has_partial_token_prefix(chunk: GenerationStreamChunk, text: str) -> bool:
    """A text stop may expose a prefix with no whole-token probability."""
    return bool(
        chunk.token_logprobs and text == chunk.text
        and logprob_text(chunk.token_logprobs).startswith(text)
        and len(logprob_text(chunk.token_logprobs)) > len(text)
    )
