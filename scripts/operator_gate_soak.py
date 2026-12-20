#!/usr/bin/env python3
"""Soak one representative quantized linear operator gate with fresh inputs.

First built-in soak target: the raw Q4_K WMMA prefill kernel's BF16-output
route (`gguf_q4_k_wmma_prefill_bf16_bf16_out`), whose F16-operand/FP32-accum
arithmetic class has a relative-L2 bound of 2e-3 against the float64 reference.
The script records each fresh-input margin to that class bound, reports the
closest margin and a tail-based per-run failure probability with a confidence
interval, and compares against the existing fixed-shape BF16 gate case.

Example:
    python3 scripts/operator_gate_soak.py --trials 200 \
        --output /tmp/q4_k_wmma_bf16_soak.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hipengine.benchmark.operator_soak import (  # noqa: E402
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_CONFIDENCE,
    DEFAULT_TAIL_QUANTILE,
    margin_record,
    summarize_margins,
)
from hipengine.core.hip import get_hip_runtime  # noqa: E402
from hipengine.core.memory import (  # noqa: E402
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.cpu_reference import gguf_quant_gemv  # noqa: E402
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_prefill import (  # noqa: E402
    build_gguf_q4_k_prefill,
    gguf_q4_k_wmma_prefill_bf16_bf16_out,
)
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data  # noqa: E402
from tests._gguf_synthetic_weights import make_q4_k_weight  # noqa: E402

KERNEL = "gguf_q4_k_wmma_prefill_bf16_bf16_out"
METRIC = "relative_l2_f16_operands_f32_accumulate"
CLASS_BOUND = 2.0e-3
ROWS_GRID = (4, 16, 17, 32, 64)
SHAPE_GRID = ((256, 16), (256, 24), (512, 48), (512, 80), (768, 128))
FIXED_GATE_CASE = (32, 512, 80)
FIXED_GATE_TOLERANCE = {"rtol": 8e-3, "atol": 7.5e-1}


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    u32 += 0x7FFF + ((u32 >> 16) & 1)
    return (u32 >> 16).astype(np.uint16).reshape(f32.shape)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(u16.shape).copy()


def _fixed_gate_activation(rows: int, in_features: int) -> np.ndarray:
    # Mirrors tests/test_gpu_gguf_q4_k_wmma_prefill.py::_make_activation(seed=0).
    values = np.arange(rows * in_features, dtype=np.float32).reshape(
        rows, in_features
    )
    return ((values % 13) - 6) / 32.0


def _reference_input(host_bf16: np.ndarray) -> np.ndarray:
    # The WMMA kernel casts both operands to FP16; the declared reference uses
    # the same FP16 activation operand and FP32 accumulation.
    return _bf16_u16_to_f32(host_bf16).astype(np.float16).astype(np.float32)


def _relative_l2(actual: np.ndarray, reference: np.ndarray) -> float:
    actual64 = np.asarray(actual, dtype=np.float64)
    reference64 = np.asarray(reference, dtype=np.float64)
    return float(
        np.linalg.norm(actual64 - reference64)
        / max(np.linalg.norm(reference64), 1e-12)
    )


class _Runner:
    def __init__(self) -> None:
        self.runtime = get_hip_runtime()
        self.library = build_gguf_q4_k_prefill(load=True)
        self._weights: dict[tuple[int, int], np.ndarray] = {}
        self._weights64: dict[tuple[int, int], np.ndarray] = {}
        self._weight_dev: dict[tuple[int, int], Any] = {}
        self._allocated = []

    def _device(self, array: np.ndarray):
        buffer = malloc(int(array.nbytes), runtime=self.runtime)
        self._allocated.append(buffer)
        copy_host_to_device(
            buffer, host_array_ptr(np.ascontiguousarray(array)), runtime=self.runtime
        )
        return buffer

    def weights(self, in_features: int, out_features: int) -> np.ndarray:
        key = (in_features, out_features)
        if key not in self._weights:
            weight = make_q4_k_weight(out_features, in_features)
            self._weights[key] = weight
            self._weights64[key] = dequantize_gguf_data(
                weight, GGMLQuantizationType.Q4_K
            ).astype(np.float64)
            self._weight_dev[key] = self._device(weight)
        return self._weights[key]

    def weight64(self, in_features: int, out_features: int) -> np.ndarray:
        self.weights(in_features, out_features)
        return self._weights64[(in_features, out_features)]

    def weight_device(self, in_features: int, out_features: int):
        self.weights(in_features, out_features)
        return self._weight_dev[(in_features, out_features)]

    def run(self, host_bf16: np.ndarray, in_features: int, out_features: int) -> np.ndarray:
        rows = int(host_bf16.shape[0])
        x_dev = malloc(int(host_bf16.nbytes), runtime=self.runtime)
        copy_host_to_device(
            x_dev,
            host_array_ptr(np.ascontiguousarray(host_bf16)),
            runtime=self.runtime,
        )
        out_host = np.empty((rows, out_features), dtype=np.uint16)
        out_dev = malloc(int(out_host.nbytes), runtime=self.runtime)
        try:
            gguf_q4_k_wmma_prefill_bf16_bf16_out(
                x_dev.ptr,
                self.weight_device(in_features, out_features).ptr,
                out_dev.ptr,
                rows,
                in_features,
                out_features,
                library=self.library,
                runtime=self.runtime,
            )
            self.runtime.device_synchronize()
            copy_device_to_host(
                host_array_ptr(out_host), out_dev, runtime=self.runtime
            )
        finally:
            free(x_dev, runtime=self.runtime)
            free(out_dev, runtime=self.runtime)
        return _bf16_u16_to_f32(out_host)

    def close(self) -> None:
        for buffer in reversed(self._allocated):
            free(buffer, runtime=self.runtime)
        self._allocated.clear()


def _fixed_gate(runner: _Runner) -> dict[str, Any]:
    rows, in_features, out_features = FIXED_GATE_CASE
    weight = runner.weights(in_features, out_features)
    activation = _fixed_gate_activation(rows, in_features)
    host_bf16 = _f32_to_bf16_u16(activation)
    reference = gguf_quant_gemv(
        _reference_input(host_bf16), weight, GGMLQuantizationType.Q4_K
    )
    actual = runner.run(host_bf16, in_features, out_features)
    existing_pass = bool(
        np.allclose(
            actual,
            reference,
            rtol=float(FIXED_GATE_TOLERANCE["rtol"]),
            atol=float(FIXED_GATE_TOLERANCE["atol"]),
        )
    )
    reference64 = _reference_input(host_bf16).astype(np.float64) @ runner.weight64(
        in_features, out_features
    ).T
    rel_l2 = _relative_l2(actual, reference64)
    record = margin_record(
        "fixed-bf16-bf16-32x512x80",
        METRIC,
        rel_l2,
        CLASS_BOUND,
        shape=(rows, in_features, out_features),
        metadata={"gate": "existing_fixed_shape_case"},
    )
    return {
        "case": "bf16_bf16-rows32-k512-n80",
        "rows": rows,
        "in_features": in_features,
        "out_features": out_features,
        "existing_tolerance": dict(FIXED_GATE_TOLERANCE),
        "existing_gate_passed": existing_pass,
        "class_bound_relative_l2": rel_l2,
        "class_bound_margin": rel_l2 / CLASS_BOUND,
        "class_bound_record": record,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument(
        "--rows", default=",".join(str(value) for value in ROWS_GRID)
    )
    parser.add_argument(
        "--shapes",
        default=",".join(f"{k}x{n}" for k, n in SHAPE_GRID),
        help="comma-separated in_features x out_features pairs",
    )
    parser.add_argument("--checks-per-run", type=int, default=25)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--tail-quantile", type=float, default=DEFAULT_TAIL_QUANTILE)
    parser.add_argument("--tail-threshold", type=float, default=None)
    parser.add_argument(
        "--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES
    )
    parser.add_argument("--bootstrap-seed", type=int, default=20261221)
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.checks_per_run < 1:
        parser.error("--checks-per-run must be positive")

    rows_grid = [int(value) for value in args.rows.split(",") if value.strip()]
    shape_grid = []
    for item in args.shapes.split(","):
        if not item.strip():
            continue
        in_text, out_text = item.lower().split("x")
        shape_grid.append((int(in_text), int(out_text)))
    if not rows_grid or not shape_grid:
        parser.error("rows and shapes must be nonempty")

    runner = _Runner()
    try:
        fixed = _fixed_gate(runner)
        grid = [(rows, in_features, out_features)
                for rows in rows_grid
                for in_features, out_features in shape_grid]
        records = []
        for trial in range(args.trials):
            grid_index = trial % len(grid)
            rows, in_features, out_features = grid[grid_index]
            rows_grid_index = grid_index // len(shape_grid)
            shape_grid_index = grid_index % len(shape_grid)
            seed = int(args.seed) + trial * 104729
            rng = np.random.default_rng(seed)
            activation = rng.normal(0.0, 0.5, size=(rows, in_features)).astype(
                np.float32
            )
            host_bf16 = _f32_to_bf16_u16(activation)
            actual = runner.run(host_bf16, in_features, out_features)
            reference64 = _reference_input(host_bf16).astype(np.float64) @ runner.weight64(
                in_features, out_features
            ).T
            if not np.all(np.isfinite(actual)):
                record = margin_record(
                    f"trial-{trial}",
                    METRIC,
                    CLASS_BOUND,
                    CLASS_BOUND,
                    shape=(rows, in_features, out_features),
                    seed=seed,
                    metadata={
                        "nonfinite_output": True,
                        "rows_grid_index": rows_grid_index,
                        "shape_grid_index": shape_grid_index,
                    },
                )
                record["passed"] = False
            else:
                rel_l2 = _relative_l2(actual, reference64)
                record = margin_record(
                    f"trial-{trial}",
                    METRIC,
                    rel_l2,
                    CLASS_BOUND,
                    shape=(rows, in_features, out_features),
                    seed=seed,
                    metadata={
                        "rows_grid_index": rows_grid_index,
                        "shape_grid_index": shape_grid_index,
                    },
                )
            records.append(record)
            if (trial + 1) % 50 == 0:
                print(
                    f"  soak {trial + 1}/{args.trials}: closest margin "
                    f"{max(r['margin'] for r in records):.4f}",
                    flush=True,
                )
    finally:
        runner.close()

    summary = summarize_margins(
        records,
        checks_per_run=args.checks_per_run,
        confidence=args.confidence,
        tail_threshold=args.tail_threshold,
        tail_quantile=args.tail_quantile,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        include_records=True,
    )
    by_shape: dict[str, Any] = {}
    grouped: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for record in records:
        shape_key = tuple(int(value) for value in record["shape"])
        grouped.setdefault(shape_key, []).append(record)
    for shape_key in sorted(grouped):
        group_summary = summarize_margins(
            grouped[shape_key],
            checks_per_run=1,
            confidence=args.confidence,
            tail_threshold=args.tail_threshold,
            tail_quantile=args.tail_quantile,
            bootstrap_samples=min(args.bootstrap_samples, 100),
            bootstrap_seed=args.bootstrap_seed,
        )
        by_shape["x".join(str(value) for value in shape_key)] = {
            "checks": group_summary["checks"],
            "failures": group_summary["failures"],
            "closest_margin": group_summary["closest_margin"],
            "method": group_summary["method"],
            "per_check_failure_probability": group_summary[
                "per_check_failure_probability"
            ],
        }

    artifact = {
        "schema": 1,
        "kind": "operator_gate_soak",
        "performance_claim": False,
        "kernel": KERNEL,
        "metric": METRIC,
        "class": "F16 operands, FP32 accumulate",
        "bound": CLASS_BOUND,
        "oracle": (
            "float64 matmul over Q4_K-dequantized weights with the declared FP16 "
            "activation operand cast; fixed-shape case uses CPU gguf_quant_gemv "
            "with the same FP16 activation cast"
        ),
        "protocol": {
            "fresh_inputs": True,
            "input_distribution": "normal(0, 0.5), BF16 device input",
            "weights": "fixed make_q4_k_weight per shape",
            "rows_grid": rows_grid,
            "shape_grid": [list(shape) for shape in shape_grid],
            "trials": args.trials,
            "seed": args.seed,
            "checks_per_run": args.checks_per_run,
            "confidence": args.confidence,
            "tail_quantile": args.tail_quantile,
            "tail_threshold": args.tail_threshold,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "fixed_gate": fixed,
        "summary": summary,
        "by_shape": by_shape,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(
        f"fixed gate pass={fixed['existing_gate_passed']} "
        f"margin={fixed['class_bound_margin']:.4f}"
    )
    print(
        f"soak checks={summary['checks']} failures={summary['failures']} "
        f"closest_margin={summary['closest_margin']:.4f} "
        f"P(run fail)={summary['per_run_failure_probability']['point']:.3e} "
        f"CI=[{summary['per_run_failure_probability']['ci_lower']:.3e}, "
        f"{summary['per_run_failure_probability']['ci_upper']:.3e}]"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
