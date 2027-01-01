"""Compare a stored BF16 WMMA result with an independent float64 product."""

import numpy as np


# EXECUTION-PROFILES §4.1: F16 operands, FP32 accumulation. Output storage
# changes the comparison point, not the arithmetic class or its bound.
F16_BOUND = 2e-3


def bf16_output_errors(actual: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Model the final FP32 -> BF16 round-to-nearest, ties-to-even store."""
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if actual.shape != reference.shape or not actual.size:
        raise ValueError('expected matching, nonempty WMMA output shapes')
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError('expected finite WMMA outputs and reference')
    with np.errstate(over='ignore'):
        fp32 = reference.astype(np.float32)
    bits = fp32.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    stored = (rounded & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)
    if not np.isfinite(stored).all():
        raise ValueError('expected finite BF16 reference after storage')

    def errors(target: np.ndarray) -> tuple[float, float]:
        delta = actual - target
        relative = np.linalg.norm(delta) / max(np.linalg.norm(target), 1e-12)
        return float(relative), float(np.max(np.abs(delta)))

    relative, maximum = errors(stored)
    raw_relative, raw_maximum = errors(reference)
    return {
        'relative_l2': relative, 'max_abs': maximum,
        'unrounded_relative_l2': raw_relative, 'unrounded_max_abs': raw_maximum,
    }
