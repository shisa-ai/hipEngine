"""Noise-injection probes for KL resolution and error-character diagnostics.

Torch-free NumPy helpers for three diagnostic probes described in
``techniques/methodology/noise-injection-error-probes.md``:

* row-relative Gaussian noise injection (matched to a kernel's rounding
  change or a quantizer's error energy),
* per-layer relative-L2 amplification traces for a tiny perturbation, and
* KL/top-1 summaries comparing a baseline logit matrix against noisy or
  quantized logits.

The helpers operate on arrays supplied by a caller; a model runtime hook (or
an offline saved activation/logit dump) decides where noise enters.  No
production inference path is modified.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

KIND = "hipengine_noise_probe"


def sigma_for_energy_fraction(fraction: float) -> float:
    """Return the row-relative Gaussian sigma whose energy is ``fraction``."""

    value = float(fraction)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("energy fraction must be finite and nonnegative")
    return math.sqrt(value)


def _validate_float_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim not in (1, 2):
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def inject_row_noise(
    values: Any,
    rel_sigma: float,
    *,
    seed: int = 0,
    row_mask: Any | None = None,
) -> np.ndarray:
    """Add ``rel_sigma * rms(row) * N(0, 1)`` independently to each row.

    The last axis is the feature/row dimension for 2-D inputs; a 1-D input is
    one row.  Zero-RMS rows stay unchanged.  The relative noise energy is
    ``rel_sigma**2`` times the row's signal energy in expectation.
    """

    array = _validate_float_array(values, "values")
    sigma = float(rel_sigma)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("rel_sigma must be finite and nonnegative")
    rows = 1 if array.ndim == 1 else int(array.shape[0])
    mask: np.ndarray | None = None
    if row_mask is not None:
        mask_array = np.asarray(row_mask, dtype=bool)
        if array.ndim == 1:
            if mask_array.ndim != 0:
                raise ValueError("row_mask for 1-D input must be a scalar")
            mask = mask_array.reshape(1)
        else:
            if mask_array.shape != (rows,):
                raise ValueError("row_mask must have one entry per row")
            mask = mask_array
    rng = np.random.default_rng(int(seed))
    noise = rng.standard_normal(array.shape).astype(np.float64, copy=False)
    work = array.astype(np.float64, copy=False)
    if array.ndim == 1:
        rms = np.array([math.sqrt(float(np.mean(work * work)))])
        scale = (sigma * rms)[0]
        noisy = work + scale * noise
        if mask is not None and not bool(mask[0]):
            noisy = work.copy()
    else:
        rms = np.sqrt(np.mean(work * work, axis=1))
        scale = sigma * rms
        noisy = work + scale[:, None] * noise
        if mask is not None:
            noisy = np.where(mask[:, None], noisy, work)
    if np.issubdtype(array.dtype, np.floating):
        return noisy.astype(array.dtype, copy=False)
    return noisy


def inject_weight_noise(
    weights: Any,
    rel_sigma: float,
    *,
    seed: int = 0,
    scale: str = "mean_abs",
) -> np.ndarray:
    """Add Gaussian weight noise scaled by ``mean(|w|)`` or RMS of ``w``."""

    array = _validate_float_array(weights, "weights")
    sigma = float(rel_sigma)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("rel_sigma must be finite and nonnegative")
    if scale not in {"mean_abs", "rms"}:
        raise ValueError("scale must be 'mean_abs' or 'rms'")
    work = array.astype(np.float64, copy=False)
    if scale == "mean_abs":
        magnitude = float(np.mean(np.abs(work)))
    else:
        magnitude = float(np.sqrt(np.mean(work * work)))
    rng = np.random.default_rng(int(seed))
    noisy = work + sigma * magnitude * rng.standard_normal(array.shape)
    if np.issubdtype(array.dtype, np.floating):
        return noisy.astype(array.dtype, copy=False)
    return noisy


def relative_l2(
    reference: Any, candidate: Any, *, axis: int = -1
) -> np.ndarray:
    """Return per-row ``||candidate - reference|| / ||reference||``."""

    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(
            f"reference shape {ref.shape} != candidate shape {cand.shape}"
        )
    diff = cand - ref
    numerator = np.sqrt(np.sum(diff * diff, axis=axis))
    denominator = np.sqrt(np.sum(ref * ref, axis=axis))
    result = np.zeros_like(numerator, dtype=np.float64)
    nonzero = denominator > 0.0
    result[nonzero] = numerator[nonzero] / denominator[nonzero]
    zero_diff = numerator == 0.0
    result[~nonzero & ~zero_diff] = np.inf
    return result


def amplification_trace(
    baseline_layers: Sequence[Any], perturbed_layers: Sequence[Any]
) -> dict[str, Any]:
    """Report relative-L2 error and layer-to-layer gain across a trace."""

    if len(baseline_layers) != len(perturbed_layers) or not baseline_layers:
        raise ValueError("baseline_layers and perturbed_layers must have equal nonempty lengths")
    l2_rows: list[float] = []
    gains: list[float | None] = []
    previous: float | None = None
    for index, (baseline, perturbed) in enumerate(
        zip(baseline_layers, perturbed_layers)
    ):
        values = relative_l2(baseline, perturbed)
        row_l2 = float(np.mean(values))
        l2_rows.append(row_l2)
        if previous is None:
            gains.append(None)
        elif previous > 0.0:
            gains.append(row_l2 / previous)
        else:
            gains.append(None)
        previous = row_l2
    numeric_gains = [gain for gain in gains if gain is not None]
    max_gain = max(numeric_gains) if numeric_gains else None
    max_index = (
        gains.index(max_gain) if max_gain is not None and max_gain in gains else None
    )
    return {
        "layer_count": len(l2_rows),
        "relative_l2": l2_rows,
        "gains": gains,
        "max_gain": max_gain,
        "max_gain_layer": max_index,
        "final_relative_l2": l2_rows[-1],
    }


def _log_softmax_rows(logits: Any) -> np.ndarray:
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("logits must be a nonempty 1-D or 2-D array")
    if not np.isfinite(array).all():
        raise ValueError("logits contain non-finite values")
    maximum = np.max(array, axis=1, keepdims=True)
    shifted = array - maximum
    log_normalizer = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_normalizer


def kl_summary(
    baseline_logits: Any, noisy_logits: Any
) -> dict[str, Any]:
    """Summarize per-row KL(baseline || noisy) and top-1 agreement."""

    baseline = np.asarray(baseline_logits, dtype=np.float64)
    noisy = np.asarray(noisy_logits, dtype=np.float64)
    if baseline.ndim == 1:
        baseline = baseline[None, :]
    if noisy.ndim == 1:
        noisy = noisy[None, :]
    if baseline.shape != noisy.shape:
        raise ValueError(
            f"baseline logits shape {baseline.shape} != noisy shape {noisy.shape}"
        )
    log_p = _log_softmax_rows(baseline)
    log_q = _log_softmax_rows(noisy)
    per_row = np.sum(np.exp(log_p) * (log_p - log_q), axis=1)
    top1 = np.argmax(baseline, axis=1) == np.argmax(noisy, axis=1)
    return {
        "rows": int(per_row.size),
        "mean_kl": float(np.mean(per_row)),
        "p95_kl": float(np.percentile(per_row, 95)),
        "max_kl": float(np.max(per_row)),
        "top1_agreement_pct": float(100.0 * np.mean(top1)),
        "per_row_kl": [float(value) for value in per_row],
    }


def resolution_probe(
    run_noisy: Callable[..., Any],
    baseline_logits: Any,
    *,
    sigmas: Sequence[float],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Call ``run_noisy(sigma=..., seed=...)`` for each arm and summarize KL."""

    if not sigmas or not seeds:
        raise ValueError("sigmas and seeds must be nonempty")
    arms: list[dict[str, Any]] = []
    by_sigma: dict[str, dict[str, float]] = {}
    for sigma in sigmas:
        kl_values: list[float] = []
        top1_values: list[float] = []
        for seed in seeds:
            noisy = run_noisy(sigma=float(sigma), seed=int(seed))
            summary = kl_summary(baseline_logits, noisy)
            kl_values.append(summary["mean_kl"])
            top1_values.append(summary["top1_agreement_pct"])
            arms.append(
                {
                    "sigma": float(sigma),
                    "seed": int(seed),
                    "mean_kl": summary["mean_kl"],
                    "top1_agreement_pct": summary["top1_agreement_pct"],
                }
            )
        by_sigma[str(float(sigma))] = {
            "mean_kl_min": min(kl_values),
            "mean_kl_max": max(kl_values),
            "mean_kl_spread": max(kl_values) - min(kl_values),
            "top1_agreement_min": min(top1_values),
            "top1_agreement_max": max(top1_values),
        }
    return {
        "kind": KIND,
        "arms": arms,
        "by_sigma": by_sigma,
    }


def matched_energy_error_character(
    baseline_logits: Any,
    quantized_logits: Any,
    noisy_logits: Sequence[Any],
) -> dict[str, Any]:
    """Compare a quantizer's KL with random-noise KL at matched energy."""

    if not noisy_logits:
        raise ValueError("noisy_logits must be nonempty")
    quant = kl_summary(baseline_logits, quantized_logits)
    noise_summaries = [kl_summary(baseline_logits, item) for item in noisy_logits]
    noise_kl = [summary["mean_kl"] for summary in noise_summaries]
    mean_noise = float(np.mean(noise_kl))
    ratio = None if mean_noise == 0.0 else float(quant["mean_kl"] / mean_noise)
    return {
        "kind": KIND,
        "quantized": quant,
        "noise": {
            "count": len(noise_summaries),
            "mean_kl": mean_noise,
            "min_kl": float(min(noise_kl)),
            "max_kl": float(max(noise_kl)),
            "summaries": noise_summaries,
        },
        "quantized_to_noise_ratio": ratio,
        "interpretation": (
            "systematic"
            if ratio is not None and ratio > 1.5
            else "random-like"
            if ratio is not None and ratio < 0.67
            else "intermediate"
        ),
    }


__all__ = [
    "KIND",
    "amplification_trace",
    "inject_row_noise",
    "inject_weight_noise",
    "kl_summary",
    "matched_energy_error_character",
    "relative_l2",
    "resolution_probe",
    "sigma_for_energy_fraction",
]
