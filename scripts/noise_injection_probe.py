#!/usr/bin/env python3
"""Offline NumPy noise-injection probes for KL resolution and error growth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hipengine.benchmark.noise_probe import (
    amplification_trace,
    inject_row_noise,
    inject_weight_noise,
    kl_summary,
)


def _load(path: str) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    row = sub.add_parser("inject-row", help="Add row-relative Gaussian noise.")
    row.add_argument("--input", required=True)
    row.add_argument("--output", required=True)
    row.add_argument("--rel-sigma", type=float, required=True)
    row.add_argument("--seed", type=int, default=0)
    row.add_argument("--row-mask", help="Optional .npy boolean row mask.")

    weight = sub.add_parser("inject-weight", help="Add weight noise.")
    weight.add_argument("--input", required=True)
    weight.add_argument("--output", required=True)
    weight.add_argument("--rel-sigma", type=float, required=True)
    weight.add_argument("--seed", type=int, default=0)
    weight.add_argument("--scale", choices=("mean_abs", "rms"), default="mean_abs")

    amp = sub.add_parser("amplification", help="Relative-L2 trace across layers.")
    amp.add_argument("--baseline", action="append", required=True)
    amp.add_argument("--perturbed", action="append", required=True)

    kl = sub.add_parser("kl", help="KL/top-1 summary between logit arrays.")
    kl.add_argument("--baseline", required=True)
    kl.add_argument("--noisy", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "inject-row":
        mask = _load(args.row_mask) if args.row_mask else None
        result = inject_row_noise(
            _load(args.input), args.rel_sigma, seed=args.seed, row_mask=mask
        )
        np.save(args.output, result)
        print(json.dumps({"output": args.output, "shape": list(result.shape)}))
        return 0
    if args.command == "inject-weight":
        result = inject_weight_noise(
            _load(args.input),
            args.rel_sigma,
            seed=args.seed,
            scale=args.scale,
        )
        np.save(args.output, result)
        print(json.dumps({"output": args.output, "shape": list(result.shape)}))
        return 0
    if args.command == "amplification":
        if len(args.baseline) != len(args.perturbed):
            raise SystemExit("--baseline and --perturbed counts must match")
        trace = amplification_trace(
            [_load(path) for path in args.baseline],
            [_load(path) for path in args.perturbed],
        )
        print(json.dumps(trace, indent=2))
        return 0
    if args.command == "kl":
        print(
            json.dumps(
                kl_summary(_load(args.baseline), _load(args.noisy)), indent=2
            )
        )
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
