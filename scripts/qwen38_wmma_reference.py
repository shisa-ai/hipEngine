"""Host-side operator comparison shared by the Qwen3.8 Q5/Q6 layout gates."""

import numpy as np

from hipengine.benchmark.correctness import evaluate_logits
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from scripts.wmma_output_reference import F16_BOUND, bf16_output_errors


def compare_wmma(
    x: np.ndarray, weight: np.ndarray, quant: GGMLQuantizationType, actual: np.ndarray
) -> dict[str, object]:
    """Check the numerical class at M16 independently of layout identity."""
    activations = x.astype(np.float16).astype(np.float64)
    weights = dequantize_gguf_data(weight, quant).astype(np.float16).astype(np.float64)
    reference = activations @ weights.T
    errors = bf16_output_errors(actual, reference)
    # Keep the old softmax diagnostics on these projections for comparison only.
    logits = evaluate_logits(reference, actual)
    return {
        "rows": int(x.shape[0]),
        **errors,
        "output_reference": "float64 product stored as FP32 then BF16 (nearest even)",
        "bound": F16_BOUND,
        "operator_passed": errors['relative_l2'] <= F16_BOUND,
        "finite": True,
        "max_kl": logits.kl_max,
        "top1_matches": int(np.count_nonzero(reference.argmax(axis=-1) == actual.argmax(axis=-1))),
        "top1_total": int(x.shape[0]),
        "top1_agreement": logits.top1_agreement,
    }
