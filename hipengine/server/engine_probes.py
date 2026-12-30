"""What the loaded engine says it can do.

Read-only questions about an engine object: which generation surfaces it has and
which speculative features it declares. Nothing here decides what a request does
with the answer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from hipengine import SamplingParams
from hipengine.generation import PromptInput
from hipengine.generation.speculative_controls import SESSION_CONTROL, ControlSupport

if TYPE_CHECKING:
    from hipengine.server.config import ServerConfig


def _kv_capability_provenance(engine: Any | None) -> dict[str, Any]:
    """Return loaded-engine approximate-KV capability provenance."""

    pending = [engine]
    seen: set[int] = set()
    while pending:
        target = pending.pop(0)
        if target is None or id(target) in seen:
            continue
        seen.add(id(target))
        raw = getattr(target, "kv_capability_provenance", None)
        payload = raw() if callable(raw) else raw
        if isinstance(payload, Mapping):
            return dict(payload)
        pending.extend(
            (
                getattr(target, "_text_generator", None),
                getattr(target, "inner", None),
            )
        )
    return {
        "schema_version": 1,
        "status": "unavailable",
        "runtime_action": "not_applicable",
        "promotion_eligible": False,
        "diagnostic_override": False,
        "requested": None,
        "effective_kv_storage": None,
        "artifact": None,
        "evidence": None,
        "reason": "loaded engine does not expose artifact-scoped KV capability provenance",
    }


def _engine_stream_many_callable(engine: Any | None) -> Callable[[tuple[str, ...], SamplingParams], Iterator[Any]] | None:
    if engine is None:
        return None
    streamer = getattr(engine, "stream_many_detailed", None)
    if callable(streamer):
        return streamer
    return None


def _engine_supports_controlled_streaming(engine: Any | None) -> bool:
    if engine is None:
        return False
    for target in (engine, getattr(engine, "_text_generator", None)):
        if target is not None and bool(getattr(target, "supports_controlled_streaming", False)):
            return True
    return False


def _engine_supports_independent_generation(engine: Any | None) -> bool:
    """Whether one model service independently owns child progress/output."""

    if engine is None:
        return False
    for target in (engine, getattr(engine, "_text_generator", None)):
        if target is not None and bool(
            getattr(target, "supports_independent_generation", False)
        ):
            return True
    return False


def _engine_supports_stream_many(engine: Any | None) -> bool:
    if engine is None:
        return False
    if _engine_stream_many_callable(engine) is None:
        return False
    for target in (engine, getattr(engine, "_text_generator", None)):
        if target is None:
            continue
        if bool(getattr(target, "supports_stream_many", False)):
            return True
        if bool(getattr(target, "supports_stream_many_detailed", False)):
            return True
    return False


def _engine_speculative_callable(
    engine: Any | None,
) -> Callable[[tuple[PromptInput, ...], SamplingParams], Any] | None:
    if engine is None:
        return None
    supports = getattr(engine, "supports_speculative", None)
    if supports is not None and not bool(supports):
        return None
    runner = getattr(engine, "generate_speculative_detailed", None)
    return runner if callable(runner) else None


def _engine_speculative_stream_callable(
    engine: Any | None,
) -> Callable[[PromptInput, SamplingParams], Any] | None:
    if engine is None:
        return None
    supports = getattr(engine, "supports_speculative", None)
    if supports is not None and not bool(supports):
        return None
    streamer = getattr(engine, "stream_speculative_detailed", None)
    return streamer if callable(streamer) else None


def _engine_supports_speculative(engine: Any | None) -> bool:
    return _engine_speculative_callable(engine) is not None


def _engine_supports_speculative_streaming(engine: Any | None) -> bool:
    return _engine_speculative_stream_callable(engine) is not None


def _engine_speculative_capabilities(engine: Any | None) -> dict[str, Any]:
    if engine is None:
        return {}
    raw = getattr(engine, "speculative_capabilities", {})
    capabilities = raw() if callable(raw) else raw
    if capabilities is None:
        return {}
    if not isinstance(capabilities, Mapping):
        raise TypeError("engine speculative_capabilities must be a mapping")
    return deepcopy(dict(capabilities))


def _independent_provider(config: ServerConfig, engine: Any | None) -> str | None:
    """The provider that serves ``speculative`` requests: configured, or found by the engine."""

    return config.speculative_provider or getattr(engine, "independent_speculative_provider", None)


def _independent_provider_is_loaded(config: ServerConfig, engine: Any | None) -> bool:
    """Whether this engine runs an independent provider."""

    return _independent_provider(config, engine) is not None and _engine_supports_speculative(engine)


def _provider_max_active_requests(engine: Any | None) -> int:
    """How many requests the loaded provider drafts for at once; one unless it says more."""

    return max(1, int(_engine_speculative_capabilities(engine).get("max_active_requests") or 1))


def _provider_is_automatic(engine: Any | None) -> bool:
    """Whether the loaded provider asks to serve requests that do not name it."""

    return bool(
        _engine_supports_speculative(engine)
        and _engine_speculative_capabilities(engine).get("policy") == "automatic"
    )


# A provider that publishes no declaration owns stop filtering and nothing else.
_UNDECLARED_PROVIDER_CONTROLS = ControlSupport(("stop_token_ids", "stop_token_sequences"))
# The model's own MTP route applies its controls in the shared engine loop.
_UNDECLARED_MTP_CONTROLS = ControlSupport((SESSION_CONTROL,))


def _provider_control_support(
    capabilities: Mapping[str, Any], *, generic: bool = False,
) -> ControlSupport:
    """The controls the loaded provider declares, read by the provider's own rule."""

    return ControlSupport.from_capabilities(
        capabilities,
        undeclared=_UNDECLARED_PROVIDER_CONTROLS if generic else _UNDECLARED_MTP_CONTROLS,
    )


def _engine_speculative_mtp_callable(engine: Any | None) -> Callable[[tuple[str, ...], SamplingParams], Any] | None:
    if engine is None:
        return None
    supports = getattr(engine, "supports_speculative_mtp", None)
    if supports is not None and not bool(supports):
        return None
    runner = getattr(engine, "generate_speculative_mtp_detailed", None)
    if callable(runner):
        return runner
    return None


def _engine_supports_speculative_mtp(engine: Any | None) -> bool:
    return _engine_speculative_mtp_callable(engine) is not None


def _engine_speculative_mtp_serving_capability(
    engine: Any | None,
) -> dict[str, Any] | None:
    if engine is None:
        return None
    raw = getattr(engine, "speculative_mtp_serving_capability", None)
    value = raw() if callable(raw) else raw
    if value is None:
        return None
    payload = value.as_dict() if callable(getattr(value, "as_dict", None)) else value
    if not isinstance(payload, Mapping):
        raise TypeError("engine speculative_mtp_serving_capability must be a mapping")
    return deepcopy(dict(payload))


def _engine_supports_mtp_mode(engine: Any | None, mode: str) -> bool:
    """Check the modes advertised by the model plugin for this engine."""

    modes = getattr(engine, "speculative_mtp_sampling_modes", None)
    if modes is None:
        return False
    try:
        return not isinstance(modes, str) and mode in tuple(modes)
    except TypeError:
        return False


def _engine_supports_default_mtp(engine: Any | None) -> bool:
    """Whether immutable model-plugin evidence admits automatic MTP."""

    plan = _engine_speculative_mtp_serving_capability(engine)
    return bool(
        plan is not None
        and plan.get("admitted")
        and plan.get("automatic_eligible")
    )


def _mtp_provider_verifies_thinking_budget(engine: Any | None) -> bool:
    """Whether the loaded MTP provider verifies a thinking budget itself.

    Such a provider (processed target verification declaring
    ``thinking_budget``) serves the budget on its own speculative route, so
    relaxing the budget buys no route and only drops enforcement.
    """

    return _mtp_provider_verifies(engine, "thinking_budget")


def _mtp_provider_verifies(engine: Any | None, control: str) -> bool:
    """Whether the loaded MTP provider declares that it verifies ``control``."""

    for name in ("speculative_mtp_verifier_capabilities", "speculative_capabilities"):
        raw = getattr(engine, name, None) if engine is not None else None
        capabilities = raw() if callable(raw) else raw
        if isinstance(capabilities, Mapping) and control in (
            _provider_control_support(capabilities).fields
        ):
            return True
    return False
