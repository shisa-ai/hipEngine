#!/usr/bin/env python3
"""Offline per-shape hipBLASLt tuner for the versioned override table.

For each production problem shape the script enumerates the executable
heuristics returned by the installed hipBLASLt, times them with GPU events and
rotating/flushed buffers, verifies the winner against the default heuristic on
the same quantized operands, and writes only shapes whose winner beats the
default by ``--min-gain``.  Entries are keyed by gfx architecture, CU count,
hipBLASLt version, shape, dtypes and workspace ceiling; a missing or mismatched
host falls back to the normal heuristic in ``HipblasLtProblem.fast_algorithm``.

Usage:
    .venv/bin/python scripts/hipblaslt_tune.py --group all
    .venv/bin/python scripts/hipblaslt_tune.py --shape 121,1536,8960
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hipengine.core.hip import get_hip_runtime
from hipengine.core.hipblaslt import HIP_R_16F, HIP_R_32F, HipblasLt
from hipengine.core.hipblaslt_tuning import TUNING_SCHEMA_VERSION, TUNING_TABLE_PATH
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)

# Production problem shapes (rows, in_features, out_features, workspace_bytes).
# The rows are the common graph/prefill buckets of the local routes; exact
# shapes absent from the table keep the existing heuristic fallback.
GROUPS: dict[str, tuple[tuple[int, ...], tuple[tuple[int, int], ...], int]] = {
    "vibevoice": (
        (1, 8, 16, 32, 64, 89, 121, 128, 256, 512),
        ((1536, 1536), (1536, 256), (1536, 8960), (8960, 1536)),
        0,
    ),
    "yue2": (
        (1, 8, 16, 32, 64, 128, 256, 512, 1024, 1299, 2048),
        ((2048, 2048), (2048, 1024), (6144, 2048), (2048, 6144)),
        0,
    ),
    "q6": (
        (512, 1024, 2048),
        ((17408, 5120), (5120, 17408), (6144, 5120), (5120, 1024)),
        64 * 1024 * 1024,
    ),
    "laguna": (
        (16, 32, 64, 128, 256, 512),
        ((3072, 6144), (3072, 9216), (3072, 1024), (3072, 48), (3072, 72), (6144, 3072), (9216, 3072)),
        0,
    ),
}


def _parse_shape(value: str) -> tuple[int, int, int, int]:
    parts = [int(item) for item in value.split(",") if item.strip()]
    if len(parts) not in (3, 4) or any(item <= 0 for item in parts):
        raise argparse.ArgumentTypeError("shape must be rows,in,out[,workspace_bytes]")
    if len(parts) == 3:
        parts.append(0)
    return tuple(parts)  # type: ignore[return-value]


def _algo_identity(algorithm) -> tuple[bytes, int]:
    return bytes(algorithm.algo.data), int(algorithm.workspace_size)


def _rel_l2(candidate, reference) -> float:
    import numpy as np

    difference = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    denominator = float(np.linalg.norm(np.asarray(reference, dtype=np.float64)))
    return float(np.linalg.norm(difference) / max(denominator, 1e-12))


def _time_candidate(
    runtime,
    problem,
    algorithm,
    copies,
    workspace_ptr: int,
    flush_ptr: int,
    flush_nbytes: int,
    *,
    warmup: int,
    repeats: int,
) -> list[float]:
    for index in range(warmup):
        a, b, c = copies[index % len(copies)]
        problem.launch(algorithm, a.ptr, b.ptr, c.ptr, workspace_ptr)
    runtime.device_synchronize()
    samples: list[float] = []
    for index in range(repeats):
        a, b, c = copies[index % len(copies)]
        if flush_ptr and flush_nbytes:
            runtime.memset_async(flush_ptr, 0, flush_nbytes, 0)
        start = runtime.event_create()
        stop = runtime.event_create()
        try:
            runtime.event_record(start)
            problem.launch(algorithm, a.ptr, b.ptr, c.ptr, workspace_ptr)
            runtime.event_record(stop)
            runtime.event_synchronize(stop)
            samples.append(runtime.event_elapsed_time_ms(start, stop))
        finally:
            runtime.event_destroy(start)
            runtime.event_destroy(stop)
    return samples


def _download(runtime, buffer, nbytes: int):
    import numpy as np

    result = np.empty(nbytes // 4, dtype=np.float32)
    copy_device_to_host(host_array_ptr(result), buffer, nbytes, runtime=runtime)
    return result


def tune_shape(
    runtime,
    library: HipblasLt,
    rows: int,
    in_features: int,
    out_features: int,
    workspace_nbytes: int,
    *,
    max_candidates: int,
    warmup: int,
    repeats: int,
    rotation_mb: int,
    flush_mb: int,
    min_gain: float,
    weight_layout: str = "tn",
) -> dict | None:
    import numpy as np

    problem = library.problem(
        rows,
        in_features,
        out_features,
        workspace_nbytes,
        ab_type=HIP_R_16F,
        cd_type=HIP_R_32F,
        weight_layout=weight_layout,
    )
    algorithms = [
        algorithm
        for algorithm in problem.algorithms(max_candidates)
        if int(algorithm.workspace_size) <= workspace_nbytes
    ]
    if not algorithms:
        problem.close()
        return None
    reference_index = min(4, len(algorithms) - 1)
    reference = algorithms[reference_index]

    bytes_per_copy = rows * in_features * 2 + in_features * out_features * 2 + rows * out_features * 4
    rotation = max(1, min(4, int(rotation_mb * 1024 * 1024) // max(1, bytes_per_copy)))
    copies = []
    flush = None
    workspace = None
    try:
        for _ in range(rotation):
            a = malloc(rows * in_features * 2, runtime=runtime)
            b = malloc(in_features * out_features * 2, runtime=runtime)
            c = malloc(rows * out_features * 4, runtime=runtime)
            copies.append((a, b, c))
        if workspace_nbytes:
            workspace = malloc(workspace_nbytes, runtime=runtime)
        if flush_mb:
            flush = malloc(flush_mb * 1024 * 1024, runtime=runtime)
        # Give the candidates finite random inputs so output checks are meaningful.
        rng = np.random.default_rng(20261220)
        a_host = rng.normal(0.0, 0.2, (rows, in_features)).astype(np.float16)
        b_host = rng.normal(0.0, 0.2, (in_features, out_features)).astype(np.float16)
        for a, b, _c in copies:
            copy_host_to_device(a, host_array_ptr(a_host), a_host.nbytes, runtime=runtime)
            copy_host_to_device(b, host_array_ptr(b_host), b_host.nbytes, runtime=runtime)
        workspace_ptr = 0 if workspace is None else int(workspace.ptr)
        flush_ptr = 0 if flush is None else int(flush.ptr)
        flush_nbytes = 0 if flush is None else int(flush.nbytes)

        timings: list[tuple[float, int, object]] = []
        for index, algorithm in enumerate(algorithms):
            try:
                samples = _time_candidate(
                    runtime,
                    problem,
                    algorithm,
                    copies,
                    workspace_ptr,
                    flush_ptr,
                    flush_nbytes,
                    warmup=warmup,
                    repeats=repeats,
                )
            except Exception as error:
                print(f"  [{index}] failed: {error}", flush=True)
                continue
            median = sorted(samples)[len(samples) // 2]
            timings.append((median, index, algorithm))
        if not timings:
            return None
        timings.sort(key=lambda item: (item[0], item[1]))
        best_ms, best_index, best = timings[0]
        reference_ms = next(
            (time_ms for time_ms, index, _algo in timings if index == reference_index),
            None,
        )
        if reference_ms is None:
            return None
        gain = reference_ms / best_ms if best_ms > 0 else 0.0

        # Validate the winner against the default candidate on the same operands.
        if best_index != reference_index:
            a, b, c_best = copies[0]
            _a2, _b2, c_reference = copies[-1]
            problem.launch(best, a.ptr, b.ptr, c_best.ptr, workspace_ptr)
            problem.launch(reference, a.ptr, b.ptr, c_reference.ptr, workspace_ptr)
            runtime.device_synchronize()
            output_nbytes = rows * out_features * 4
            best_values = _download(runtime, c_best, output_nbytes)
            reference_values = _download(runtime, c_reference, output_nbytes)
            if not np.all(np.isfinite(best_values)) or not np.all(np.isfinite(reference_values)):
                print(f"  reject winner idx {best_index}: non-finite output", flush=True)
                return None
            relative = _rel_l2(best_values, reference_values)
            if relative > 2.0e-3:
                print(f"  reject winner idx {best_index}: relative L2 {relative:.3e} > 2e-3", flush=True)
                return None
        else:
            relative = 0.0

        print(
            f"  rows={rows} in={in_features} out={out_features}: best idx {best_index} "
            f"{best_ms:.4f} ms vs default idx {reference_index} {reference_ms:.4f} ms "
            f"({gain:.2f}x), rel_l2={relative:.2e}",
            flush=True,
        )
        if best_index == reference_index or gain < min_gain:
            return None
        return {
            "rows": int(rows),
            "in_features": int(in_features),
            "out_features": int(out_features),
            "ab_type": int(HIP_R_16F),
            "cd_type": int(HIP_R_32F),
            "workspace_nbytes": int(workspace_nbytes),
            "workspace_size": int(best.workspace_size),
            "weight_layout": str(weight_layout),
            "algorithm_index": int(best_index),
            "algo_data": bytes(best.algo.data).hex(),
            "measured_ms": round(float(best_ms), 6),
            "baseline_ms": round(float(reference_ms), 6),
            "gain": round(float(gain), 4),
        }
    finally:
        for a, b, c in copies:
            free(a, runtime=runtime)
            free(b, runtime=runtime)
            free(c, runtime=runtime)
        if workspace is not None:
            free(workspace, runtime=runtime)
        if flush is not None:
            free(flush, runtime=runtime)
        problem.close()


def _load_existing(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {"schema": TUNING_SCHEMA_VERSION, "targets": []}
    if not isinstance(raw, dict) or raw.get("schema") not in (1, TUNING_SCHEMA_VERSION):
        return {"schema": TUNING_SCHEMA_VERSION, "targets": []}
    raw["schema"] = TUNING_SCHEMA_VERSION
    for target in raw.get("targets", []):
        if isinstance(target, dict):
            for entry in target.get("entries", []):
                if isinstance(entry, dict):
                    entry.setdefault("weight_layout", "tn")
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("all", *GROUPS), default="all")
    parser.add_argument("--shape", action="append", type=_parse_shape, default=None,
                        help="rows,in,out[,workspace_bytes] (repeatable; overrides --group)")
    parser.add_argument("--max-candidates", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--rotation-mb", type=int, default=512)
    parser.add_argument("--flush-mb", type=int, default=64)
    parser.add_argument("--min-gain", type=float, default=1.05)
    parser.add_argument("--weight-layout", choices=("tn", "nn"), default="tn")
    parser.add_argument("--output", type=Path, default=TUNING_TABLE_PATH)
    args = parser.parse_args()

    runtime = get_hip_runtime()
    library = HipblasLt()
    identity = library.tuning_identity()
    if identity is None:
        raise SystemExit("could not determine (arch, compute_units, hipblasLt version)")
    arch, compute_units, version = identity
    print(f"target: {arch} / {compute_units} CUs / hipBLASLt {version}", flush=True)

    shapes: list[tuple[int, int, int, int]] = []
    if args.shape:
        shapes = list(args.shape)
    else:
        groups = tuple(GROUPS) if args.group == "all" else (args.group,)
        for group in groups:
            rows_list, pairs, workspace = GROUPS[group]
            for rows in rows_list:
                for in_features, out_features in pairs:
                    shapes.append((rows, in_features, out_features, workspace))
    seen = set()
    ordered_shapes = []
    for shape in shapes:
        if shape not in seen:
            seen.add(shape)
            ordered_shapes.append(shape)

    existing = _load_existing(args.output)
    target = None
    for item in existing.setdefault("targets", []):
        if (
            isinstance(item, dict)
            and str(item.get("arch")) == arch
            and int(item.get("compute_units", -1)) == compute_units
            and int(item.get("hipblaslt_version", -1)) == version
        ):
            target = item
            break
    if target is None:
        target = {
            "arch": arch,
            "compute_units": compute_units,
            "hipblaslt_version": version,
            "entries": [],
        }
        existing["targets"].append(target)
    entries_by_key = {
        (
            str(entry.get("weight_layout", "tn")),
            int(entry["rows"]),
            int(entry["in_features"]),
            int(entry["out_features"]),
            int(entry["ab_type"]),
            int(entry["cd_type"]),
            int(entry.get("workspace_nbytes", 0)),
        ): entry
        for entry in target.get("entries", [])
        if isinstance(entry, dict)
    }

    started = time.perf_counter()
    tuned = 0
    for rows, in_features, out_features, workspace in ordered_shapes:
        key = (
            args.weight_layout,
            rows,
            in_features,
            out_features,
            HIP_R_16F,
            HIP_R_32F,
            workspace,
        )
        entry = tune_shape(
            runtime,
            library,
            rows,
            in_features,
            out_features,
            workspace,
            max_candidates=args.max_candidates,
            warmup=args.warmup,
            repeats=args.repeats,
            rotation_mb=args.rotation_mb,
            flush_mb=args.flush_mb,
            min_gain=args.min_gain,
            weight_layout=args.weight_layout,
        )
        if entry is None:
            entries_by_key.pop(key, None)
        else:
            entries_by_key[key] = entry
            tuned += 1
    library.close()

    target["entries"] = [entries_by_key[key] for key in sorted(entries_by_key)]
    existing["schema"] = TUNING_SCHEMA_VERSION
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")
    print(
        f"wrote {len(target['entries'])} entries ({tuned} updated) to {args.output} "
        f"in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
