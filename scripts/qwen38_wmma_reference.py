"""Host-side operator comparison shared by the Qwen3.8 Q5/Q6 layout gates."""

import numpy as np

from hipengine.benchmark.correctness import evaluate_logits
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data


# EXECUTION-PROFILES §4.1: F16 matrix operands, FP32 accumulation.
F16_BOUND = 2e-3


def compare_wmma(
    x: np.ndarray, weight: np.ndarray, quant: GGMLQuantizationType, actual: np.ndarray
) -> dict[str, object]:
    """Check the numerical class at M16 independently of layout identity."""
    activations = x.astype(np.float16).astype(np.float64)
    weights = dequantize_gguf_data(weight, quant).astype(np.float16).astype(np.float64)
    reference = activations @ weights.T
    if actual.shape != reference.shape or not actual.size:
        raise ValueError("expected matching, nonempty WMMA output shapes")
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("expected finite WMMA outputs and reference")
    delta = actual - reference
    error = float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12))
    # Keep the old softmax diagnostics on these projections for comparison only.
    logits = evaluate_logits(reference, actual)
    return {
        "rows": int(x.shape[0]),
        "relative_l2": error,
        "bound": F16_BOUND,
        "operator_passed": error <= F16_BOUND,
        "max_abs": float(np.max(np.abs(delta))),
        "finite": True,
        "max_kl": logits.kl_max,
        "top1_matches": int(np.count_nonzero(reference.argmax(axis=-1) == actual.argmax(axis=-1))),
        "top1_total": int(x.shape[0]),
        "top1_agreement": logits.top1_agreement,
    }
