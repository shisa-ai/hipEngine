"""A request's reasoning controls resolved to one ``_ThinkingControl``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hipengine.chat.reasoning import (
    REASONING_OFF_VALUES,
    ReasoningControlError,
    ReasoningControlSpec,
    ResolvedReasoning,
    STANDARD_REASONING_LEVELS,
)
from hipengine.generation import PromptInput
from hipengine.server.config import (
    _THINKING_CLOSE_MARKER,
    _model_chat_protocol_target,
    _thinking_close_marker,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.prompt_tokens import _remaining_context_tokens, _request_completion_cap
from hipengine.server.request_vocabulary import (
    _BINARY_ON_BUDGET_EFFORT,
    _THINKING_EFFORT_DEFAULTS,
    _budget_effort_name,
)
from hipengine.server.schemas import ChatCompletionRequest


_THINKING_BUDGET_UNSET = object()


@dataclass(frozen=True)
class _ThinkingControl:
    enabled: bool | None = None
    effort: str | None = None
    allow_unbounded: bool = False
    max_think_tokens: int | None = None
    min_answer_tokens: int | None = None
    hard_think_cap: int | None = None
    soft_close_window: int | None = None
    hard_close_message: str | None = None
    hard_close_sequence: str | None = None
    requested_effort: str | None = None
    resolved_level: str | None = None
    rounded_effort: bool = False
    # What the rendered prompt does with reasoning, including the template
    # default when the request omitted every control. None: unresolved.
    effective_enabled: bool | None = None
    # The request named the answer reserve, so it holds in full or the request
    # is refused. A default reserve yields to a short generation budget.
    answer_reserve_requested: bool = False
    # The request named a numeric limit (a cap or an answer reserve), not only
    # an effort alias or how to close. A limit is enforced on every route.
    budget_requested: bool = False


def _thinking_control_from_request(
    request: ChatCompletionRequest,
    *,
    chat_default_max_tokens: int | None = None,
    generation_budget: Any = _THINKING_BUDGET_UNSET,
    apply_effort_defaults: bool = True,
    spec: ReasoningControlSpec | None = None,
    supports_thinking_budget: bool = True,
    strength_alias: bool = False,
    close_marker: str = _THINKING_CLOSE_MARKER,
) -> _ThinkingControl:
    enabled_assignments: list[tuple[bool, str]] = []
    effort_assignments: list[tuple[str, str]] = []
    budget_params: list[str] = []
    max_think_tokens: int | None = None
    min_answer_tokens: int | None = None
    hard_think_cap: int | None = None
    soft_close_window: int | None = None
    hard_close_message: str | None = None
    hard_close_sequence: str | None = None
    allow_unbounded = False

    def add_enabled(value: Any, param: str) -> None:
        if value is None:
            return
        parsed = _maybe_bool(value, None)
        if parsed is None:
            raise OpenAIHTTPError(
                400,
                f"{param} must be a boolean",
                code="invalid_request",
                param=param,
            )
        enabled_assignments.append((bool(parsed), param))

    def add_effort(value: Any, param: str) -> None:
        if value is None:
            return
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            raise OpenAIHTTPError(
                400,
                f"{param} must be a string reasoning level, not a number",
                code="invalid_request",
                param=param,
            )
        text = str(value).strip().lower()
        if text:
            effort_assignments.append((text, param))

    budget_sources: dict[str, tuple[Any, str]] = {}
    unbounded_params: list[str] = []
    budget_kinds = {"max_tokens": "hard_think_cap", "budget_tokens": "hard_think_cap",
                    "thinking_budget": "hard_think_cap", "thinking_token_budget": "hard_think_cap"}

    def note_budget(value: Any, param: str) -> None:
        # Synonyms for one budget (hard_think_cap, thinking_token_budget,
        # thinking.budget_tokens, ...) must agree; a later one must not
        # silently replace an earlier, narrower one.
        leaf = param.rsplit(".", 1)[-1]
        kind = budget_kinds.get(leaf, leaf)
        previous = budget_sources.get(kind)
        if previous is not None and previous[0] != value:
            raise OpenAIHTTPError(
                400,
                f"conflicting reasoning budgets: {previous[1]}={previous[0]!r} "
                f"and {param}={value!r}",
                code="invalid_request",
                param=param,
            )
        if previous is None:
            budget_sources[kind] = (value, param)

    def budget_alias(value: Any, current: int | None, param: str) -> tuple[int | None, bool]:
        if value is None:
            return current, False
        # Presence is enough to make an unsupported-budget model reject the
        # field, even when the value is a string effort alias.
        budget_params.append(param)
        number = _coerce_nonnegative_int(value, param=param, allow_text_alias=True)
        if number is None:
            return current, False
        note_budget(number, param)
        return number, True

    def budget_int(value: Any, current: int | None, param: str) -> int | None:
        if value is None:
            return current
        budget_params.append(param)
        number = _maybe_nonnegative_int(value, None, param=param)
        if number is None:
            return current
        note_budget(number, param)
        return number

    def budget_text(value: Any, current: str | None, param: str) -> str | None:
        if value is None:
            return current
        budget_params.append(param)
        text = _maybe_text(value, None)
        if text is None:
            return current
        note_budget(text, param)
        return text

    if isinstance(request.chat_template_kwargs, Mapping):
        add_enabled(request.chat_template_kwargs.get("enable_thinking"),
                    "chat_template_kwargs.enable_thinking")
        add_effort(request.chat_template_kwargs.get("reasoning_effort"),
                   "chat_template_kwargs.reasoning_effort")
        if strength_alias and "reasoning_strength" in request.chat_template_kwargs:
            raw_strength = request.chat_template_kwargs.get("reasoning_strength")
            if raw_strength is not None and not isinstance(raw_strength, str):
                raise OpenAIHTTPError(
                    400,
                    "reasoning_strength must be a string",
                    code="invalid_request",
                    param="chat_template_kwargs.reasoning_strength",
                )
            add_effort(raw_strength, "chat_template_kwargs.reasoning_strength")
        thinking_budget = request.chat_template_kwargs.get("thinking_budget")
        hard_think_cap, was_budget = budget_alias(
            thinking_budget, hard_think_cap, "chat_template_kwargs.thinking_budget"
        )
        if not was_budget:
            add_effort(thinking_budget, "chat_template_kwargs.thinking_budget")

    add_enabled(request.enable_thinking, "enable_thinking")
    add_effort(request.reasoning_effort, "reasoning_effort")
    hard_think_cap, _ = budget_alias(
        request.thinking_token_budget, hard_think_cap, "thinking_token_budget"
    )
    max_think_tokens = budget_int(request.max_think_tokens, max_think_tokens, "max_think_tokens")
    min_answer_tokens = budget_int(
        request.min_answer_tokens, min_answer_tokens, "min_answer_tokens"
    )
    hard_think_cap = budget_int(request.hard_think_cap, hard_think_cap, "hard_think_cap")
    soft_close_window = budget_int(
        request.soft_close_window, soft_close_window, "soft_close_window"
    )
    hard_close_message = budget_text(
        request.hard_close_message, hard_close_message, "hard_close_message"
    )
    hard_close_sequence = budget_text(
        request.hard_close_sequence, hard_close_sequence, "hard_close_sequence"
    )

    def parse_thinking_object(
        value: Mapping[str, Any], prefix: str
    ) -> None:
        nonlocal allow_unbounded, hard_think_cap, max_think_tokens, min_answer_tokens
        nonlocal soft_close_window, hard_close_message, hard_close_sequence
        raw_type = value.get("type")
        if raw_type is not None:
            thinking_type = str(raw_type).strip().lower()
            if thinking_type in {"disabled", "disable", "off", "none"}:
                add_enabled(False, f"{prefix}.type")
            elif thinking_type in {"enabled", "enable", "on"}:
                add_enabled(True, f"{prefix}.type")
            elif thinking_type:
                raise OpenAIHTTPError(
                    400,
                    f"{prefix}.type must be enabled or disabled",
                    code="invalid_request",
                    param=f"{prefix}.type",
                )
        add_enabled(value.get("enabled"), f"{prefix}.enabled")
        raw_unbounded = value.get("allow_unbounded")
        if raw_unbounded is not None:
            param = f"{prefix}.allow_unbounded"
            parsed_unbounded = _maybe_bool(raw_unbounded, None)
            if parsed_unbounded is None:
                raise OpenAIHTTPError(
                    400, f"{param} must be a boolean", code="invalid_request", param=param
                )
            # Same rule as budgets: two objects must not disagree.
            note_budget(bool(parsed_unbounded), param)
            allow_unbounded = bool(parsed_unbounded)
            if allow_unbounded:
                unbounded_params.append(param)
        add_effort(value.get("effort"), f"{prefix}.effort")
        budget_tokens = value.get("budget_tokens")
        hard_think_cap, was_budget = budget_alias(
            budget_tokens, hard_think_cap, f"{prefix}.budget_tokens"
        )
        if not was_budget:
            add_effort(budget_tokens, f"{prefix}.budget_tokens")
        hard_think_cap = budget_int(
            value.get("max_tokens"), hard_think_cap, f"{prefix}.max_tokens"
        )
        max_think_tokens = budget_int(
            value.get("max_think_tokens"), max_think_tokens, f"{prefix}.max_think_tokens"
        )
        min_answer_tokens = budget_int(
            value.get("min_answer_tokens"), min_answer_tokens, f"{prefix}.min_answer_tokens"
        )
        hard_think_cap = budget_int(
            value.get("hard_think_cap"), hard_think_cap, f"{prefix}.hard_think_cap"
        )
        soft_close_window = budget_int(
            value.get("soft_close_window"), soft_close_window, f"{prefix}.soft_close_window"
        )
        hard_close_message = budget_text(
            value.get("hard_close_message"), hard_close_message, f"{prefix}.hard_close_message"
        )
        hard_close_sequence = budget_text(
            value.get("hard_close_sequence"), hard_close_sequence, f"{prefix}.hard_close_sequence"
        )

    if isinstance(request.thinking, Mapping):
        parse_thinking_object(request.thinking, "thinking")
    elif isinstance(request.thinking, str):
        add_effort(request.thinking, "thinking")
    if isinstance(request.reasoning, Mapping):
        parse_thinking_object(request.reasoning, "reasoning")
    elif isinstance(request.reasoning, str):
        add_effort(request.reasoning, "reasoning")

    if not supports_thinking_budget and budget_params:
        param = budget_params[0]
        raise OpenAIHTTPError(
            400,
            f"{param} requires thinking-budget support, which this model does not provide",
            code="unsupported_parameter",
            param=param,
        )

    resolved_entries: list[tuple[ResolvedReasoning, str, str]] = []
    for raw, param in effort_assignments:
        if spec is not None:
            try:
                resolved = spec.resolve(raw, param=param)
            except ReasoningControlError as exc:
                raise OpenAIHTTPError(
                    400,
                    str(exc),
                    code="invalid_request",
                    param=exc.param or param,
                ) from exc
        elif raw in REASONING_OFF_VALUES:
            resolved = ResolvedReasoning(
                enabled=False, level=None, requested=raw, rounded=False, off=True
            )
        elif raw in STANDARD_REASONING_LEVELS:
            resolved = ResolvedReasoning(
                enabled=True, level=raw, requested=raw, rounded=False, off=False
            )
        else:
            supported = ", ".join((*STANDARD_REASONING_LEVELS, "off"))
            raise OpenAIHTTPError(
                400,
                f"unsupported reasoning effort {raw!r}; this model supports {supported}",
                code="invalid_request",
                param=param,
            )
        resolved_entries.append((resolved, raw, param))

    def effort_key(entry: ResolvedReasoning, raw: str) -> tuple[Any, ...]:
        if entry.off:
            return ("off", None, None)
        # A binary model resolves every level to "on", but the host budget is
        # still chosen from the requested name; names with different budgets
        # are a conflict, not an equivalence.
        budget_name = _budget_effort_name(entry.level, raw)
        defaults = _THINKING_EFFORT_DEFAULTS.get(budget_name) if apply_effort_defaults else None
        budget = None if defaults is None else repr(sorted(defaults.items()))
        return ("level", entry.level, budget)

    if resolved_entries:
        first_resolved, first_raw, first_param = resolved_entries[0]
        for resolved, raw, param in resolved_entries[1:]:
            if effort_key(resolved, raw) != effort_key(first_resolved, first_raw):
                raise OpenAIHTTPError(
                    400,
                    f"conflicting reasoning controls: {first_param}={first_raw!r} "
                    f"and {param}={raw!r}",
                    code="invalid_request",
                    param=param,
                )
    enabled_value: bool | None = None
    enabled_param: str | None = None
    for value, param in enabled_assignments:
        if enabled_value is None:
            enabled_value, enabled_param = value, param
        elif value != enabled_value:
            raise OpenAIHTTPError(
                400,
                f"conflicting reasoning controls: {enabled_param} and {param}",
                code="invalid_request",
                param=param,
            )

    requested_effort: str | None = None
    resolved_level: str | None = None
    rounded_effort = False
    effort: str | None = None
    if resolved_entries:
        resolved, requested_effort, effort_param = resolved_entries[0]
        if resolved.off:
            if enabled_value is True:
                raise OpenAIHTTPError(
                    400,
                    f"conflicting reasoning controls: {enabled_param} and {effort_param}",
                    code="invalid_request",
                    param=effort_param,
                )
            enabled = False
            resolved_level = "off"
        else:
            if enabled_value is False:
                raise OpenAIHTTPError(
                    400,
                    f"conflicting reasoning controls: {enabled_param} and {effort_param}",
                    code="invalid_request",
                    param=effort_param,
                )
            enabled = True
            if spec is not None and spec.is_binary:
                resolved_level = "on"
                rounded_effort = resolved.rounded
            else:
                effort = resolved.level
                resolved_level = resolved.level
                rounded_effort = resolved.rounded
    elif enabled_value is not None:
        if enabled_value is False:
            if spec is not None and not spec.supports_off:
                raise OpenAIHTTPError(
                    400,
                    f"this model has no reasoning-off mode; supported levels: "
                    f"{spec.supported_description()}",
                    code="invalid_request",
                    param=enabled_param,
                )
            enabled = False
            resolved_level = "off"
        else:
            enabled = True
            resolved_level = (
                spec.default_level
                if spec is not None and not spec.is_binary
                else "on"
            )
    else:
        enabled = None

    if _effort_disables_thinking(effort):
        enabled = False
    # ``enabled`` stays None on omission so the renderer keeps the template's
    # own default; ``effective_enabled`` is what that default does, for the
    # grammar, tool constraint and sampler.
    effective_enabled: bool | None
    if enabled is not None:
        effective_enabled = bool(enabled)
    elif spec is None:
        # Generic renderer: no template default to know; each consumer keeps
        # its generic omission rule.
        effective_enabled = None
    elif spec.is_binary:
        effective_enabled = spec.default_enabled
    else:
        # Effort-scale templates open reasoning at their default level.
        effective_enabled = True
    if enabled is False and (budget_params or unbounded_params):
        param = (budget_params or unbounded_params)[0]
        raise OpenAIHTTPError(
            400,
            f"conflicting reasoning controls: {param} sets a reasoning budget "
            "but reasoning is disabled",
            code="invalid_request",
            param=param,
        )
    if enabled is None and effective_enabled is False and budget_params:
        # A reasoning budget asks for reasoning. On a template that defaults
        # to off, open it natively instead of enforcing a budget on a prompt
        # whose reasoning block the template already closed.
        # ``allow_unbounded`` only lifts a host cap: it never opens
        # reasoning, and with no host budget it is already satisfied.
        enabled = True
        effective_enabled = True
        resolved_level = "on"
    # With no separately declared hard cap, max_think_tokens is an enforceable
    # limit, not just a sentence in the prompt. Explicit hard caps still win.
    if hard_think_cap is None and max_think_tokens is not None:
        hard_think_cap = max_think_tokens
    # Read before effort defaults fill the same fields.
    budget_requested = hard_think_cap is not None or bool(min_answer_tokens)
    answer_reserve_requested = min_answer_tokens is not None
    if effective_enabled is not False:
        if generation_budget is _THINKING_BUDGET_UNSET:
            generation_budget = _thinking_generation_budget(
                request,
                chat_default_max_tokens=chat_default_max_tokens,
            )
        budget_effort = _budget_effort_name(resolved_level, requested_effort)
        if budget_effort is None and enabled is None and spec is not None and not spec.is_binary:
            # Omission renders the template's default level; give it that
            # level's host budget too, so it matches the explicit request.
            budget_effort = spec.default_level
        elif budget_effort is None and effective_enabled is True and spec is not None and spec.is_binary:
            # An on/off template has no level. "On" (omission on a default-on
            # template, or an explicit on) uses the high budget, so reasoning
            # is closed before max_tokens and an answer still fits.
            budget_effort = _BINARY_ON_BUDGET_EFFORT
        if not apply_effort_defaults:
            hard_think_cap, min_answer_tokens, soft_close_window = _clamp_thinking_budget_hints(
                generation_budget=None if generation_budget is None else int(generation_budget),
                hard_think_cap=hard_think_cap,
                min_answer_tokens=min_answer_tokens,
                soft_close_window=soft_close_window,
                keep_reserve=answer_reserve_requested,
            )
        elif allow_unbounded and hard_think_cap is None:
            defaults = _THINKING_EFFORT_DEFAULTS.get(str(budget_effort or "").strip().lower())
            if defaults is not None and min_answer_tokens is None:
                min_answer_tokens = int(defaults["min_answer_tokens"])
            hard_think_cap, min_answer_tokens, soft_close_window = _clamp_thinking_budget_hints(
                generation_budget=None if generation_budget is None else int(generation_budget),
                hard_think_cap=None,
                min_answer_tokens=min_answer_tokens,
                soft_close_window=None,
                keep_reserve=answer_reserve_requested,
            )
        else:
            hard_think_cap, min_answer_tokens, soft_close_window = _apply_thinking_effort_defaults(
                budget_effort,
                generation_budget=None if generation_budget is None else int(generation_budget),
                hard_think_cap=hard_think_cap,
                min_answer_tokens=min_answer_tokens,
                soft_close_window=soft_close_window,
                keep_reserve=answer_reserve_requested,
            )
    control = _ThinkingControl(
        enabled=enabled,
        effort=effort,
        allow_unbounded=allow_unbounded,
        max_think_tokens=max_think_tokens,
        min_answer_tokens=min_answer_tokens,
        hard_think_cap=hard_think_cap,
        soft_close_window=soft_close_window,
        hard_close_message=hard_close_message,
        hard_close_sequence=hard_close_sequence,
        requested_effort=requested_effort,
        resolved_level=resolved_level,
        rounded_effort=rounded_effort,
        effective_enabled=effective_enabled,
        answer_reserve_requested=answer_reserve_requested,
        budget_requested=budget_requested,
    )
    _validate_thinking_control(control, close_marker=close_marker)
    return control


def _reasoning_control_spec_for_target(target: Any | None) -> ReasoningControlSpec | None:
    if target is None:
        return None
    spec = getattr(target, "reasoning_control_spec", None)
    if callable(spec):
        spec = spec()
    return spec if isinstance(spec, ReasoningControlSpec) else None


def _request_thinking_control(
    request: ChatCompletionRequest,
    engine: Any | None,
    *,
    chat_default_max_tokens: int | None,
    prepared: _ThinkingControl | None = None,
) -> _ThinkingControl:
    """The request's reasoning control resolved against the served model.

    Grammar, tool constraints and the sampler must see the same state the
    renderer used; re-resolving generically would reject model-valid controls
    (a binary model's ``on``) and miss the template default.
    """

    if prepared is not None:
        return prepared
    target = _model_chat_protocol_target(engine)
    supports_thinking_budget = bool(getattr(target, "supports_thinking_budget", True))
    return _thinking_control_from_request(
        request,
        chat_default_max_tokens=chat_default_max_tokens,
        apply_effort_defaults=supports_thinking_budget,
        spec=_reasoning_control_spec_for_target(target),
        supports_thinking_budget=supports_thinking_budget,
        strength_alias=bool(getattr(target, "chat_template_reasoning_strength", False)),
        close_marker=_thinking_close_marker(target),
    )


def _thinking_effectively_open(thinking: _ThinkingControl) -> bool:
    if thinking.effective_enabled is not None:
        return bool(thinking.effective_enabled)
    return _model_template_thinking_enabled(thinking)


def _model_template_thinking_enabled(thinking: _ThinkingControl) -> bool:
    if thinking.enabled is not None:
        return bool(thinking.enabled)
    return bool(
        thinking.effort
        or thinking.allow_unbounded
        or thinking.max_think_tokens is not None
        or thinking.min_answer_tokens is not None
        or thinking.hard_think_cap is not None
        or thinking.soft_close_window is not None
        or thinking.hard_close_message
        or thinking.hard_close_sequence
    )


def _thinking_generation_budget_for_prompt(
    request: ChatCompletionRequest,
    prompt: PromptInput,
    engine: Any,
    max_context_tokens: int | None,
    *,
    chat_default_max_tokens: int | None,
) -> int | None:
    budget = _thinking_generation_budget(
        request,
        chat_default_max_tokens=chat_default_max_tokens,
    )
    remaining = _remaining_context_tokens((prompt,), engine, max_context_tokens)
    if remaining is None:
        return budget
    remaining_budget = max(0, int(remaining))
    if budget is None:
        return remaining_budget
    return min(max(0, int(budget)), remaining_budget)


def _thinking_generation_budget(
    request: ChatCompletionRequest,
    *,
    chat_default_max_tokens: int | None,
) -> int | None:
    cap = _request_completion_cap(request)
    if cap is not None:
        return cap
    if chat_default_max_tokens is not None:
        return max(0, int(chat_default_max_tokens))
    return None


def _apply_thinking_effort_defaults(
    effort: str | None,
    *,
    generation_budget: int | None,
    hard_think_cap: int | None,
    min_answer_tokens: int | None,
    soft_close_window: int | None,
    keep_reserve: bool,
) -> tuple[int | None, int | None, int | None]:
    defaults = _THINKING_EFFORT_DEFAULTS.get(str(effort or "").strip().lower())
    if defaults is not None:
        hard_think_cap = int(defaults["hard_think_cap"]) if hard_think_cap is None else hard_think_cap
        min_answer_tokens = int(defaults["min_answer_tokens"]) if min_answer_tokens is None else min_answer_tokens
        soft_close_window = int(defaults["soft_close_window"]) if soft_close_window is None else soft_close_window
    return _clamp_thinking_budget_hints(
        generation_budget=generation_budget,
        hard_think_cap=hard_think_cap,
        min_answer_tokens=min_answer_tokens,
        soft_close_window=soft_close_window,
        keep_reserve=keep_reserve,
    )


def _clamp_thinking_budget_hints(
    *,
    generation_budget: int | None,
    hard_think_cap: int | None,
    min_answer_tokens: int | None,
    soft_close_window: int | None,
    keep_reserve: bool,
) -> tuple[int | None, int | None, int | None]:
    """Fit the budget to the generation, except a reserve the client named.

    ``_effective_thinking_token_cap`` refuses that one if it does not fit.
    """

    if generation_budget is None:
        return hard_think_cap, min_answer_tokens, soft_close_window
    budget = max(0, int(generation_budget))
    if hard_think_cap == 0:
        if min_answer_tokens is not None and not keep_reserve:
            min_answer_tokens = min(int(min_answer_tokens), budget)
        return 0, min_answer_tokens, 0 if soft_close_window is not None else soft_close_window
    if min_answer_tokens is not None and not keep_reserve:
        min_answer_tokens = min(int(min_answer_tokens), max(0, budget // 2))
    reserved = 0 if min_answer_tokens is None else int(min_answer_tokens)
    if hard_think_cap is not None:
        hard_think_cap = min(int(hard_think_cap), max(0, budget - reserved))
    if soft_close_window is not None:
        soft_limit = budget if hard_think_cap is None else int(hard_think_cap)
        soft_close_window = min(int(soft_close_window), max(0, soft_limit))
    return (
        hard_think_cap,
        min_answer_tokens,
        soft_close_window,
    )


def _maybe_bool(value: Any, current: bool | None) -> bool | None:
    if value is None:
        return current
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on", "enabled", "enable"}:
            return True
        if lowered in {"0", "false", "no", "off", "disabled", "disable", "none"}:
            return False
    return current


def _maybe_effort(value: Any, current: str | None) -> str | None:
    if value is None:
        return current
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "low" if float(value) <= 1024 else "medium" if float(value) <= 4096 else "high"
    text = str(value).strip().lower()
    return text or current


def _maybe_budget_alias(value: Any, current: int | None, *, param: str) -> int | None:
    budget = _coerce_nonnegative_int(value, param=param, allow_text_alias=True)
    return current if budget is None else budget


def _maybe_nonnegative_int(value: Any, current: int | None, *, param: str) -> int | None:
    number = _coerce_nonnegative_int(value, param=param, allow_text_alias=False)
    return current if number is None else number


def _coerce_nonnegative_int(value: Any, *, param: str, allow_text_alias: bool) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        _raise_invalid_nonnegative_int(param)
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not value.is_integer():
            _raise_invalid_nonnegative_int(param)
        number = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            if allow_text_alias:
                return None
            _raise_invalid_nonnegative_int(param)
        try:
            number = int(text, 10)
        except ValueError:
            if allow_text_alias:
                return None
            _raise_invalid_nonnegative_int(param)
    else:
        _raise_invalid_nonnegative_int(param)
    if number < 0:
        _raise_invalid_nonnegative_int(param)
    return number


def _raise_invalid_nonnegative_int(param: str) -> None:
    raise OpenAIHTTPError(
        400,
        f"{param} must be a non-negative integer",
        code="invalid_request",
        param=param,
    )


def _maybe_text(value: Any, current: str | None) -> str | None:
    if value is None:
        return current
    return str(value)


def _effort_disables_thinking(effort: str | None) -> bool:
    return effort in {"0", "false", "none", "off", "disabled", "disable", "nothink", "no_think"}


def _validate_thinking_control(
    control: _ThinkingControl, *, close_marker: str = _THINKING_CLOSE_MARKER,
) -> None:
    sequence = control.hard_close_sequence
    if sequence is not None and close_marker not in sequence:
        raise OpenAIHTTPError(
            400,
            f"hard_close_sequence must contain {close_marker!r}",
            code="invalid_request",
            param="hard_close_sequence",
        )


def _request_mtp_thinking_mode(request: Any) -> str | None:
    """The thinking mode named inside the request's own ``speculative_mtp``."""

    raw = getattr(request, "speculative_mtp", None)
    value = raw.get("thinking") if isinstance(raw, Mapping) else None
    return None if value is None else str(value).strip().lower().replace("-", "_")


def _request_waives_thinking_limit(request: Any) -> bool:
    """Whether the request asks for speculation with its limit as a hint only."""

    raw = getattr(request, "speculative_mtp", None)
    return _request_mtp_thinking_mode(request) == "hint" and raw.get("enabled") is not False


def _effective_thinking_token_cap(thinking, close_token_ids, generation_budget):
    """Leave space for the full closing sequence and the admitted answer reserve."""
    cap = thinking.hard_think_cap
    reserve = int(thinking.min_answer_tokens or 0)
    if cap is None and reserve == 0:
        return None
    if generation_budget is not None:
        available = int(generation_budget) - reserve - len(close_token_ids)
        if available < 0 and not thinking.answer_reserve_requested:
            # A default reserve yields to a short max_tokens.
            available = int(generation_budget) - len(close_token_ids)
        if available < 0:
            if not thinking.budget_requested:
                return None  # Only defaults: enforce nothing.
            raise OpenAIHTTPError(
                400, "generation budget cannot fit the thinking close sequence and answer reserve",
                code="invalid_request", param="max_tokens",
            )
        cap = available if cap is None else min(int(cap), available)
    return cap
