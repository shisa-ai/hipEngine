"""Model reasoning-control capability declarations and standard-name resolution.

A model's chat template (or vendor card where the template does not validate)
owns the native reasoning names, the default and whether off exists. This module
only normalizes standard request names onto that native scale; it does not
encode per-model dispatch tables.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping

STANDARD_REASONING_LEVELS: tuple[str, ...] = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
REASONING_OFF_VALUES: frozenset[str] = frozenset(
    {"none", "off", "disabled", "disable", "0", "false", "nothink", "no_think"}
)


class ReasoningControlError(ValueError):
    """A reasoning control is not representable by this model."""

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        supported: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.param = param
        self.supported = tuple(supported)


@dataclass(frozen=True)
class ResolvedReasoning:
    """One request's reasoning control after model-capability resolution."""

    enabled: bool | None = None
    level: str | None = None
    requested: str | None = None
    rounded: bool = False
    off: bool = False


def _level_index(level: str) -> int:
    try:
        return STANDARD_REASONING_LEVELS.index(level)
    except ValueError:
        return -1


def nearest_native_level(requested: str, native_levels: Iterable[str]) -> str:
    """Round a standard level to the nearest native level, upward on a tie."""

    native = tuple(native_levels)
    if not native:
        raise ValueError("nearest_native_level requires at least one native level")
    if requested in native:
        return requested
    if requested not in STANDARD_REASONING_LEVELS:
        raise ValueError(f"unknown standard reasoning level {requested!r}")
    target = _level_index(requested)
    return min(
        native,
        key=lambda name: (
            abs(_level_index(name) - target),
            -_level_index(name),
        ),
    )


@dataclass(frozen=True)
class ReasoningControlSpec:
    """What one model artifact can natively express for reasoning.

    ``native_levels`` empty means the model is binary on/off (a level request
    enables thinking). ``default_level`` names the template default for an
    effort-scale model; ``default_enabled`` is the default for a binary model.
    ``numeric_strengths`` maps native names to template numeric strengths (Muse
    1.5) so numeric strength strings resolve to their name.
    """

    native_levels: tuple[str, ...] = ()
    supports_off: bool = True
    default_level: str | None = None
    default_enabled: bool | None = None
    off_value: str | None = None
    numeric_strengths: tuple[tuple[str, int], ...] = ()
    system_override: str = "none"
    round_standard_levels: bool = True

    @property
    def is_binary(self) -> bool:
        return not self.native_levels and self.default_level is None

    @property
    def default_mode(self) -> str:
        if self.is_binary:
            return "on" if self.default_enabled else "off"
        return self.default_level or (self.native_levels[-1] if self.native_levels else "on")

    def supported_description(self) -> str:
        if self.is_binary:
            return "on, off" if self.supports_off else "on"
        levels = ", ".join(self.native_levels)
        return f"{levels}, and off" if self.supports_off else levels

    def capabilities(self) -> dict[str, Any]:
        if self.is_binary:
            resolution = {name: "on" for name in STANDARD_REASONING_LEVELS}
        else:
            resolution = {
                name: (
                    nearest_native_level(name, self.native_levels)
                    if self.round_standard_levels or name in self.native_levels
                    else "unsupported"
                )
                for name in STANDARD_REASONING_LEVELS
            }
        resolution["off"] = "off" if self.supports_off else "unsupported"
        payload: dict[str, Any] = {
            "native_levels": list(self.native_levels),
            "standard_levels": list(STANDARD_REASONING_LEVELS),
            "standard_resolution": resolution,
            "supports_off": bool(self.supports_off),
            "default": self.default_mode,
            "binary": self.is_binary,
            "system_override": self.system_override,
        }
        if self.default_level is not None:
            payload["default_level"] = self.default_level
        if self.default_enabled is not None:
            payload["default_enabled"] = bool(self.default_enabled)
        if self.off_value is not None:
            payload["off_value"] = self.off_value
        if self.numeric_strengths:
            payload["numeric_strengths"] = {
                name: int(value) for name, value in self.numeric_strengths
            }
        return payload

    def resolve(self, requested: Any, *, param: str = "reasoning_effort") -> ResolvedReasoning:
        if requested is None:
            return ResolvedReasoning()
        if not isinstance(requested, str):
            raise ReasoningControlError(
                "reasoning effort must be a string",
                param=param,
                supported=self.native_levels or ("on",),
            )
        raw = requested.strip()
        if not raw:
            return ResolvedReasoning()
        lowered = raw.lower()
        if lowered in REASONING_OFF_VALUES:
            if not self.supports_off:
                raise ReasoningControlError(
                    f"this model has no reasoning-off mode; supported levels: "
                    f"{self.supported_description()}",
                    param=param,
                    supported=self.native_levels,
                )
            return ResolvedReasoning(
                enabled=False,
                level=None,
                requested=lowered,
                rounded=False,
                off=True,
            )
        if self.is_binary:
            if lowered in STANDARD_REASONING_LEVELS or lowered in {"on", "enable", "enabled", "true"}:
                return ResolvedReasoning(
                    enabled=True,
                    level="on",
                    requested=lowered,
                    rounded=lowered != "on",
                    off=False,
                )
            raise ReasoningControlError(
                f"unsupported reasoning effort {raw!r}; this model supports "
                f"{self.supported_description()}",
                param=param,
                supported=self.native_levels or ("on",),
            )
        numeric = {int(value): name for name, value in self.numeric_strengths}
        if raw in {str(value) for value in numeric}:
            name = numeric[int(raw)]
            return ResolvedReasoning(
                enabled=True,
                level=name,
                requested=raw,
                rounded=False,
                off=False,
            )
        if lowered in self.native_levels:
            return ResolvedReasoning(
                enabled=True,
                level=lowered,
                requested=lowered,
                rounded=False,
                off=False,
            )
        if lowered in STANDARD_REASONING_LEVELS:
            if not self.round_standard_levels:
                raise ReasoningControlError(
                    f"unsupported reasoning effort {raw!r}; this model supports "
                    f"{self.supported_description()}",
                    param=param,
                    supported=self.native_levels,
                )
            resolved = nearest_native_level(lowered, self.native_levels)
            return ResolvedReasoning(
                enabled=True,
                level=resolved,
                requested=lowered,
                rounded=resolved != lowered,
                off=False,
            )
        raise ReasoningControlError(
            f"unsupported reasoning effort {raw!r}; this model supports "
            f"{self.supported_description()}",
            param=param,
            supported=self.native_levels,
        )


def _quoted_items(text: str) -> tuple[str, ...]:
    return tuple(item.lower() for item in re.findall(r"['\"]([^'\"]+)['\"]", text))


def parse_template_reasoning_spec(template: str | None) -> ReasoningControlSpec | None:
    """Derive a capability declaration from common chat-template shapes.

    Returns ``None`` when the template does not expose a recognizable reasoning
    control; the model adapter should then declare its spec from the vendor card.
    """

    if not template:
        return None

    # Muse Glimmer 1.5: ``reasoning_effort_map = {"low": 8, ...}``.
    muse_map = re.search(r"reasoning_effort_map\s*=\s*\{([^}]*)\}", template, re.DOTALL)
    if muse_map:
        pairs = [
            (name.lower(), int(value))
            for name, value in re.findall(r"['\"]([^'\"]+)['\"]\s*:\s*([0-9]+)", muse_map.group(1))
        ]
        if pairs:
            pairs.sort(key=lambda item: item[1])
            levels = tuple(name for name, _ in pairs)
            default_match = re.search(
                r"reasoning_effort\s*\|\s*default\(\s*['\"]([^'\"]+)['\"]", template
            )
            default = default_match.group(1).lower() if default_match else levels[-1]
            if default not in levels:
                default = levels[-1]
            return ReasoningControlSpec(
                native_levels=levels,
                supports_off=False,
                default_level=default,
                numeric_strengths=tuple(pairs),
                system_override="system_message_reasoning_strength",
            )

    # Inkling 2: ``effort_map = {"none": 0.0, "minimal": 0.1, ...}``.
    effort_map = re.search(r"effort_map\s*=\s*\{([^}]*)\}", template, re.DOTALL)
    if effort_map:
        entries = [
            (name.lower(), float(value))
            for name, value in re.findall(
                r"['\"]([^'\"]+)['\"]\s*:\s*([0-9.]+)", effort_map.group(1)
            )
        ]
        if entries:
            supports_off = any(name in REASONING_OFF_VALUES for name, _ in entries)
            levels = tuple(name for name, _ in sorted(entries, key=lambda item: item[1])
                           if name not in REASONING_OFF_VALUES)
            default_match = re.search(
                r"reasoning_effort[^\n]*?else\s+([0-9.]+)", template
            )
            default = levels[-1]
            if default_match:
                wanted = float(default_match.group(1))
                for name, value in entries:
                    if abs(value - wanted) < 1e-9:
                        default = name
                        break
            if default not in levels:
                default = levels[-1]
            return ReasoningControlSpec(
                native_levels=levels,
                supports_off=supports_off,
                default_level=default,
                off_value="none" if supports_off else None,
            )

    # Qwen-style: ``reasoning_effort not in ('xhigh', 'high', 'low', 'off')``.
    allowed_match = re.search(
        r"reasoning_effort\s+not\s+in\s*\(([^)]*)\)", template
    )
    if allowed_match:
        allowed = _quoted_items(allowed_match.group(1))
        supports_off = any(name in REASONING_OFF_VALUES for name in allowed)
        # Templates such as Qwen3.8/Qwen4Exp express off through
        # enable_thinking=false even when their effort list omits ``off``.
        if "enable_thinking is defined and enable_thinking is false" in template:
            supports_off = True
        levels = tuple(name for name in STANDARD_REASONING_LEVELS if name in allowed)
        if not levels:
            return None
        default_match = re.search(
            r"reasoning_effort\s*\|\s*default\(\s*['\"]([^'\"]+)['\"]", template
        )
        if default_match:
            default = default_match.group(1).lower()
        else:
            fallback = re.search(
                r"reasoning_effort[^\n]*?else\s+['\"]([^'\"]+)['\"]", template
            )
            default = fallback.group(1).lower() if fallback else levels[-1]
        if default == "high" and "high" not in levels and "xhigh" in levels:
            default = "xhigh"
        if default not in levels:
            default = levels[-1]
        return ReasoningControlSpec(
            native_levels=levels,
            supports_off=supports_off,
            default_level=default,
        )

    # Binary templates: only enable_thinking is read.
    if "enable_thinking" not in template:
        return None
    lowered = template
    if (
        re.search(r"enable_thinking\s*\|\s*default\(\s*false\s*\)", lowered)
        or "enable_thinking is defined and enable_thinking is true" in lowered
    ):
        default_enabled = False
    elif (
        re.search(r"enable_thinking\s*\|\s*default\(\s*true\s*\)", lowered)
        or "enable_thinking is defined and enable_thinking is false" in lowered
    ):
        default_enabled = True
    elif "enable_thinking is undefined or enable_thinking is true" in lowered:
        default_enabled = True
    else:
        default_enabled = None
    return ReasoningControlSpec(
        native_levels=(),
        supports_off=True,
        default_enabled=default_enabled,
    )


__all__ = [
    "REASONING_OFF_VALUES",
    "ReasoningControlError",
    "ReasoningControlSpec",
    "ResolvedReasoning",
    "STANDARD_REASONING_LEVELS",
    "nearest_native_level",
    "parse_template_reasoning_spec",
]
