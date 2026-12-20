"""Resolve the gated-DeltaNet RMSNorm output-gate activation.

Qwen3.5-family checkpoints (Qwen3.5, Qwen3.6 PARO, Surya OCR 2, EVIE) use
``silu`` on the GDN output gate; Qwen3.8/Qwen4-Exp checkpoints use ``sigmoid``.
The activation is an arithmetic property of the checkpoint, so it is resolved
once by each loader and carried as an explicit field rather than inferred from
model identity. Unknown values fail loudly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

GDN_OUTPUT_GATE_SIGMOID = "sigmoid"
GDN_OUTPUT_GATE_SILU = "silu"
GDN_OUTPUT_GATE_TYPES = (GDN_OUTPUT_GATE_SIGMOID, GDN_OUTPUT_GATE_SILU)
_FAMILY_DEFAULT_SOURCE = "family_default"
_CHECKPOINT_SOURCE = "checkpoint_config"
_GGUF_SOURCE = "gguf_metadata"
_ALIASES = {"swish": GDN_OUTPUT_GATE_SILU}


def normalize_gdn_output_gate_type(
    value: Any,
    *,
    field: str = "output_gate_type",
) -> str:
    """Return the canonical activation name for a non-null checkpoint value."""

    if not isinstance(value, str):
        raise ValueError(
            f"{field} must be 'sigmoid' or 'silu', got {value!r}"
        )
    normalized = _ALIASES.get(value.strip().lower(), value.strip().lower())
    if normalized not in GDN_OUTPUT_GATE_TYPES:
        valid = ", ".join(GDN_OUTPUT_GATE_TYPES)
        raise ValueError(
            f"unknown GDN output gate activation {value!r} for {field}; "
            f"expected one of: {valid}"
        )
    return normalized


def resolve_gdn_output_gate_type(
    value: Any,
    *,
    family_default: str,
    source: str = _CHECKPOINT_SOURCE,
    field: str = "output_gate_type",
) -> tuple[str, str]:
    """Resolve one explicit value against a family default.

    Returns ``(canonical_type, source)``. A missing value (``None``) takes the
    family default and reports ``source="family_default"``.
    """

    default = normalize_gdn_output_gate_type(
        family_default, field=f"family_default for {field}"
    )
    if value is None:
        return default, _FAMILY_DEFAULT_SOURCE
    return normalize_gdn_output_gate_type(value, field=field), source


def resolve_gdn_output_gate_from_config(
    config: Mapping[str, Any],
    *,
    family_default: str,
    field: str = "output_gate_type",
) -> tuple[str, str]:
    """Resolve from a Hugging Face ``config.json`` mapping.

    Reads ``text_config.output_gate_type`` and/or top-level
    ``output_gate_type``. Both may be present only when they agree; any
    unknown or conflicting value raises ``ValueError``.
    """

    default = normalize_gdn_output_gate_type(
        family_default, field=f"family_default for {field}"
    )
    candidates: list[tuple[str, Any]] = []
    text = config.get("text_config")
    if isinstance(text, Mapping) and "output_gate_type" in text:
        candidates.append(("text_config.output_gate_type", text["output_gate_type"]))
    if "output_gate_type" in config:
        candidates.append(("output_gate_type", config["output_gate_type"]))
    resolved: list[tuple[str, str]] = []
    for name, value in candidates:
        if value is None:
            continue
        resolved.append((name, normalize_gdn_output_gate_type(value, field=name)))
    if not resolved:
        return default, _FAMILY_DEFAULT_SOURCE
    kinds = {kind for _, kind in resolved}
    if len(kinds) > 1:
        details = ", ".join(f"{name}={kind!r}" for name, kind in resolved)
        raise ValueError(f"conflicting GDN output_gate_type values: {details}")
    return resolved[0][1], _CHECKPOINT_SOURCE


def resolve_gdn_output_gate_from_metadata(
    metadata: Mapping[str, Any],
    *,
    keys: Sequence[str],
    family_default: str,
) -> tuple[str, str]:
    """Resolve from GGUF metadata keys in precedence order.

    Every present candidate must agree; conflicting or unknown values raise
    ``ValueError``. A header with none of the keys takes ``family_default``.
    """

    default = normalize_gdn_output_gate_type(
        family_default, field="family_default for output_gate_type"
    )
    resolved: list[tuple[str, str]] = []
    for key in keys:
        if key not in metadata:
            continue
        value = metadata[key]
        if value is None:
            continue
        resolved.append((key, normalize_gdn_output_gate_type(value, field=key)))
    if not resolved:
        return default, _FAMILY_DEFAULT_SOURCE
    kinds = {kind for _, kind in resolved}
    if len(kinds) > 1:
        details = ", ".join(f"{key}={kind!r}" for key, kind in resolved)
        raise ValueError(f"conflicting GDN output_gate_type values: {details}")
    return resolved[0][1], _GGUF_SOURCE


__all__ = [
    "GDN_OUTPUT_GATE_SIGMOID",
    "GDN_OUTPUT_GATE_SILU",
    "GDN_OUTPUT_GATE_TYPES",
    "normalize_gdn_output_gate_type",
    "resolve_gdn_output_gate_from_config",
    "resolve_gdn_output_gate_from_metadata",
    "resolve_gdn_output_gate_type",
]
