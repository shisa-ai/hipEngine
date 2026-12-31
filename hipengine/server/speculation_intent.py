"""What one request asked for about speculation, before anything is derived.

``SpeculationIntent`` is read from the request once and carried unchanged to
the engine call. Plans, routes and ``SamplingParams`` are results: they are
rebuilt, relaxed and replaced along the way, so nothing may work out what the
client asked for from them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hipengine.server.config import ServerConfig, _SPECULATIVE_MTP_THINKING_MODES
from hipengine.server.engine_probes import (
    _engine_supports_speculative_mtp,
    _independent_provider,
    _mtp_provider_verifies_thinking_budget,
)
from hipengine.server.errors import SpeculationRefusal, SpeculationRefused
from hipengine.server.thinking import RequestedThinkingLimits

_SPECULATIVE_PROVIDER_ALLOWED_REQUEST_KEYS = frozenset(
    {"enabled", "provider", "candidate_budget"}
)
_SPECULATIVE_MTP_ALLOWED_REQUEST_KEYS = frozenset({"enabled", "thinking"})


@dataclass(frozen=True)
class SpeculationIntent:
    """``None`` means the request did not say."""

    mtp: bool | None = None
    # The separately configured provider (DFlash). ``speculative: true`` on a
    # server without one is a request for MTP and is recorded as ``mtp``.
    provider: bool | None = None
    provider_name: str | None = None
    candidate_budget: int | None = None
    # ``speculative_mtp.thinking``: how MTP may treat a reasoning limit.
    thinking_mode: str | None = None
    thinking_limits: RequestedThinkingLimits = RequestedThinkingLimits()

    @property
    def automatic(self) -> bool:
        """Neither route was requested or disabled by the client."""

        return self.mtp is None and self.provider is None

    @property
    def explicit_mtp(self) -> bool:
        """The request asked for MTP, so it runs or is refused by name."""

        return self.mtp is True

    @property
    def request_mode(self) -> str:
        return "explicit" if self.explicit_mtp else "automatic"

    @property
    def requires_thinking_limit(self) -> bool:
        """A limit was named, and not handed over as a hint for speculation."""

        hint_only = self.thinking_mode == "hint" and self.mtp is not False
        return self.thinking_limits.named and not hint_only

    def thinking_policy(self, server_mode: str, engine: Any | None) -> str:
        """Return the MTP thinking policy, resolved to "hint" or "hard".

        A numeric limit the client named is a contract: it is ``hard`` unless
        the same request asks for another policy. The server's setting decides
        only what happens to budgets the client did not ask for.

        ``hint`` keeps the thinking hints in the rendered prompt but relaxes the
        host-sampler thinking-budget enforcement (soft-close bias, EOS
        suppression, hard-close forcing) so the request can use the exact
        raw-argmax MTP route.  ``hard`` keeps full host-sampler enforcement; a
        budget-carrying request is served by the sampled route, which applies
        the request's own per-row law, and the raw-argmax route keeps refusing
        it.

        ``auto`` (the default) resolves to ``hard`` when the loaded provider
        verifies the budget itself, and to ``hint`` otherwise: relaxation exists
        to reach the MTP route, and such a provider serves the budgeted request
        on it. Measured on Qwen3.8-Flash-Next (gfx1151): the two policies give
        identical tokens below the cap at the same speed, while ``hint`` let an
        ``xhigh`` request reason through all of ``max_tokens`` without
        answering. On Qwen3.8-27B, whose route serves a budget through host
        processing, ``hard`` cost 16-36% wall time, so ``auto`` keeps ``hint``
        there. A ``hint`` or ``hard`` named in the request is honored as given.

        Planning can publish the provider's capabilities, so ask again after it.
        """

        if self.thinking_mode in {"hint", "hard"}:
            return self.thinking_mode
        if self.thinking_limits.named:
            return "hard"
        return _resolve_mtp_thinking_policy(self.thinking_mode or str(server_mode), engine)


def _resolve_mtp_thinking_policy(mode: str, engine: Any | None) -> str:
    """Resolve against current capabilities, which planning can change."""
    if mode == "auto":
        return "hard" if _mtp_provider_verifies_thinking_budget(engine) else "hint"
    return mode


def _speculation_intent(
    config: ServerConfig,
    request: Any,
    *,
    engine: Any | None,
    thinking_limits: RequestedThinkingLimits = RequestedThinkingLimits(),
) -> SpeculationIntent:
    """Read the request's speculation fields, refusing any that conflict."""

    provider, provider_name, candidate_budget = _request_speculative_provider_config(request)
    mtp = _request_speculative_mtp_enabled(request)
    if provider and mtp:
        raise _bad_field("speculative", "speculative and speculative_mtp cannot both be enabled")
    independent = _independent_provider(config, engine)
    if provider and independent is None and _engine_supports_speculative_mtp(engine):
        # ``speculative: true`` is the generic client spelling. With no separate
        # provider configured it asks for the model's own MTP route, on the
        # same terms as ``speculative_mtp: true``.
        if mtp is False:
            raise _bad_field(
                "speculative", "speculative needs MTP on this server, but speculative_mtp is disabled",
            )
        if provider_name is not None:
            raise _bad_field(
                "speculative", f"speculative provider {provider_name!r} is not configured on this server",
            )
        mtp, provider = True, None
    elif provider is False and independent is None:
        # The same spelling turns it off: there is nothing else it could mean.
        if mtp:
            raise _bad_field(
                "speculative", "speculative is disabled, but speculative_mtp asks for it",
            )
        mtp, provider = False, None
    return SpeculationIntent(
        mtp=mtp,
        provider=provider,
        provider_name=provider_name,
        candidate_budget=candidate_budget,
        thinking_mode=_request_mtp_thinking_mode(request),
        thinking_limits=thinking_limits,
    )


def _bad_field(param: str, message: str) -> SpeculationRefused:
    return SpeculationRefused(SpeculationRefusal.INVALID, message, param=param)


def _require_known_keys(field: str, raw: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(str(key) for key in set(raw) - allowed)
    if unknown:
        raise _bad_field(field, f"{field} contains unsupported fields: " + ", ".join(unknown))


def _request_speculative_provider_config(
    request: Any,
) -> tuple[bool | None, str | None, int | None]:
    raw = getattr(request, "speculative", None)
    if raw is None:
        return None, None, None
    if isinstance(raw, bool):
        return raw, None, None
    if not isinstance(raw, Mapping):
        raise _bad_field("speculative", "speculative must be a boolean or object")
    _require_known_keys("speculative", raw, _SPECULATIVE_PROVIDER_ALLOWED_REQUEST_KEYS)
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise _bad_field("speculative", "speculative.enabled must be a boolean")
    provider = raw.get("provider")
    if provider is not None:
        provider = str(provider).strip()
        if not provider:
            raise _bad_field("speculative", "speculative.provider must be non-empty")
    budget = raw.get("candidate_budget")
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise _bad_field("speculative", "speculative.candidate_budget must be a positive integer")
    return enabled, provider, budget


def _request_speculative_mtp_enabled(request: Any) -> bool | None:
    raw = getattr(request, "speculative_mtp", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, Mapping):
        _require_known_keys("speculative_mtp", raw, _SPECULATIVE_MTP_ALLOWED_REQUEST_KEYS)
        enabled = raw.get("enabled", True)
        if isinstance(enabled, bool):
            return enabled
        raise _bad_field("speculative_mtp", "speculative_mtp.enabled must be a boolean")
    raise _bad_field("speculative_mtp", "speculative_mtp must be a boolean or object")


def _request_mtp_thinking_mode(request: Any) -> str | None:
    raw = getattr(request, "speculative_mtp", None)
    value = raw.get("thinking") if isinstance(raw, Mapping) else None
    if value is None:
        return None
    mode = str(value).strip().lower().replace("-", "_")
    if mode not in _SPECULATIVE_MTP_THINKING_MODES:
        raise _bad_field(
            "speculative_mtp", "speculative_mtp.thinking must be 'auto', 'hint' or 'hard'",
        )
    return mode
