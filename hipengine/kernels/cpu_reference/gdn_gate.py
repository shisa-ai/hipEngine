"""Shared CPU reference for the GDN RMSNorm output gate."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from hipengine.core.gdn_output_gate import normalize_gdn_output_gate_type

ArrayLike = np.ndarray | Sequence[float] | Sequence[int]


def gdn_output_gate_activation(
    gate_logits: ArrayLike,
    output_gate_type: str = "silu",
) -> np.ndarray:
    """Apply ``silu`` or ``sigmoid`` to GDN gate logits in float32."""

    kind = normalize_gdn_output_gate_type(output_gate_type)
    x = np.asarray(gate_logits, dtype=np.float32)
    sigmoid = np.float32(1.0) / (np.float32(1.0) + np.exp(-x))
    if kind == "sigmoid":
        return sigmoid.astype(np.float32)
    return (x * sigmoid).astype(np.float32)


def gdn_gated_rmsnorm(
    value: ArrayLike,
    weight: ArrayLike,
    gate_logits: ArrayLike,
    *,
    output_gate_type: str = "silu",
    eps: float = 1e-6,
) -> np.ndarray:
    """Per-head RMSNorm, then scale by ``weight`` and the GDN output gate."""

    kind = normalize_gdn_output_gate_type(output_gate_type)
    x = np.asarray(value, dtype=np.float32)
    gate = np.asarray(gate_logits, dtype=np.float32)
    gamma = np.asarray(weight, dtype=np.float32)
    if x.ndim < 2:
        raise ValueError("value must have at least two dimensions")
    if gate.shape != x.shape:
        raise ValueError("gate_logits must match value shape")
    if gamma.shape != (x.shape[-1],):
        raise ValueError("weight must have shape [head_dim]")
    variance = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    normalized = x * np.reciprocal(np.sqrt(variance + np.float32(eps)))
    sigmoid = np.float32(1.0) / (np.float32(1.0) + np.exp(-gate))
    activation = sigmoid if kind == "sigmoid" else gate * sigmoid
    return (normalized * gamma * activation).astype(np.float32)


__all__ = ["gdn_gated_rmsnorm", "gdn_output_gate_activation"]
