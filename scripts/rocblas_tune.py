#!/usr/bin/env python3
"""Offline per-shape rocBLAS solution tuner for the versioned override table.

For each production row-major NT FP16 GEMM shape the script enumerates the
solutions accepted by ``rocblas_gemm_ex_get_solutions``, times them with GPU
events, rotating buffers and a cold-L2 flush, verifies the winner against the
standard rocBLAS dispatch on the same operands, and writes only shapes whose
winner beats the standard dispatch by ``--min-gain``.  Entries are keyed by gfx
architecture, CU count, rocBLAS version, operation, shape and compute/output
datatypes; a missing or mismatched host falls back to standard dispatch.

Usage:
    .venv/bin/python scripts/rocblas_tune.py --group all
    .venv/bin/python scripts/rocblas_tune.py --shape 128,1280,3840
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.rocblas import (
    ROCBLAS_DATATYPE_F16_R,
    ROCBLAS_DATATYPE_F32_R,
    Rocblas,
)
from hipengine.core.rocblas_tuning import (
    ROWMAJOR_NT_OP,
    TUNING_SCHEMA_VERSION,
    TUNING_TABLE_PATH,
)

_F16 = ROCBLAS_DATATYPE_F16_R
_F32 = ROCBLAS_DATATYPE_F32_R

# Production projection shapes (rows, in_features, out_features) by compute
# and output dtype.  Rows cover the common graph/prefill buckets of the local
# dense F16 routes; shapes absent from the table keep standard rocBLAS dispatch.
GROUPS: dict[str, tuple[tuple[int, ...], tuple[tuple[int, int], ...], int, int]] = {
    "timesfm": (
        (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
        (
            (64, 1280),
            (1280, 1280),
            (1280, 3840),
            (1280, 10240),
        ),
        _F32,
        _F16,
    ),
    "timesfm3": (
        (272, 816, 1632, 3264, 6528),
        (
            (192, 1280),
            (1280, 1280),
            (1280, 3840),
            (1280, 576),
        ),
        _F32,
        _F16,
    ),
    "evie45": (
        (12, 17, 96, 128, 150, 151, 512, 560, 1024, 1200, 1208, 2048),
        (
            (2560, 2560),
            (2560, 9216),
            (9216, 2560),
            (2560, 8192),
            (2560, 4096),
            (4096, 2560),
            (2560, 1024),
            (2560, 32),
            (1024, 1024),
            (1024, 4096),
            (4096, 1024),
            (1536, 1024),
            (1024, 3072),
        ),
        _F32,
        _F16,
    ),
    "evie8": (
        (12, 17, 96, 128, 150, 151, 512, 560, 1024, 1200, 1208, 2048),
        (
            (4096, 4096),
            (4096, 12288),
            (12288, 4096),
            (4096, 8192),
            (4096, 1024),
            (4096, 32),
            (1152, 1152),
            (1152, 4304),
            (4304, 1152),
            (4608, 4096),
            (1536, 1152),
            (1152, 3456),
        ),
        _F32,
        _F16,
    ),
    "q6_f16": (
        (512, 1024, 2048),
        (
            (17408, 5120),
            (5120, 17408),
            (6144, 5120),
            (5120, 1024),
        ),
        _F16,
        _F16,
    ),
}


def _dtype(value: str) -> int:
    text = value.strip().lower()
    if text in {"f16", "fp16", "150"}:
        return _F16
    if text in {"f32", "fp32", "151"}:
        return _F32
    raise argparse.ArgumentTypeError("dtype must be f16 or f32")


def _parse_shape(value: str) -> tuple[int, int, int, int, int]:
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if len(parts) not in (3, 4, 5):
        raise argparse.ArgumentTypeError(
            "shape must be rows,in,out[,compute_dtype[,output_dtype]]"
        )
    try:
        rows, in_features, out_features = (int(item) for item in parts[:3])
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape dimensions must be integers") from error
    if min(rows, in_features, out_features) <= 0:
        raise argparse.ArgumentTypeError("shape dimensions must be positive")
    compute = _dtype(parts[3]) if len(parts) >= 4 else _F32
    output = _dtype(parts[4]) if len(parts) >= 5 else _F16
    return rows, in_features, out_features, compute, output


def _rel_l2(candidate, reference) -> float:
    import numpy as np

    difference = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    denominator = float(np.linalg.norm(np.asarray(reference, dtype=np.float64)))
    return float(np.linalg.norm(difference) / max(denominator, 1e-12))


def _launch(
    blas: Rocblas,
    x_ptr: int,
    weight_ptr: int,
    out_ptr: int,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    compute_datatype: int,
    output_datatype: int,
    solution_index: int | None,
) -> None:
    blas._gemm_ex_rowmajor_nt_fp16(
        x_ptr,
        weight_ptr,
        out_ptr,
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        output_datatype=output_datatype,
        compute_datatype=compute_datatype,
        stream=0,
        solution_index=solution_index,
        use_tuned=False,
    )


def _warm_gpu(
    runtime,
    blas: Rocblas,
    copies,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    compute_datatype: int,
    output_datatype: int,
    milliseconds: int,
) -> None:
    if milliseconds <= 0:
        return
    started = time.perf_counter()
    count = 0
    while (time.perf_counter() - started) * 1000.0 < milliseconds:
        x, weight, out = copies[count % len(copies)]
        _launch(
            blas,
            x.ptr,
            weight.ptr,
            out.ptr,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            compute_datatype=compute_datatype,
            output_datatype=output_datatype,
            solution_index=None,
        )
        count += 1
        if count % 8 == 0:
            runtime.device_synchronize()
    runtime.device_synchronize()


def _time_interleaved(
    runtime,
    blas: Rocblas,
    copies,
    flush_ptr: int,
    flush_nbytes: int,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    compute_datatype: int,
    output_datatype: int,
    solutions: list[int],
    warmup: int,
    repeats: int,
) -> tuple[dict[int | None, list[float]], set[int | None]]:
    """Time standard dispatch and every solution in interleaved rounds.

    Interleaving keeps GPU clocks and cache state comparable between the
    standard baseline and candidate solutions; timing the baseline in a
    separate first block measurably biases gains on APUs whose clocks ramp
    during sustained GEMM load.  The candidate order rotates each round so
    neither baseline nor any solution always occupies the same slot.
    """

    candidates: list[int | None] = [None, *solutions]
    samples: dict[int | None, list[float]] = {candidate: [] for candidate in candidates}
    failed: set[int | None] = set()
    for _ in range(max(1, int(warmup))):
        for index, candidate in enumerate(candidates):
            if candidate in failed:
                continue
            x, weight, out = copies[index % len(copies)]
            try:
                _launch(
                    blas,
                    x.ptr,
                    weight.ptr,
                    out.ptr,
                    rows=rows,
                    in_features=in_features,
                    out_features=out_features,
                    compute_datatype=compute_datatype,
                    output_datatype=output_datatype,
                    solution_index=candidate,
                )
            except Exception:
                failed.add(candidate)
        runtime.device_synchronize()

    for round_index in range(max(1, int(repeats))):
        shift = round_index % len(candidates)
        order = candidates[shift:] + candidates[:shift]
        for position, candidate in enumerate(order):
            if candidate in failed:
                continue
            x, weight, out = copies[
                (round_index * len(candidates) + position) % len(copies)
            ]
            if flush_ptr and flush_nbytes:
                runtime.memset_async(flush_ptr, 0, flush_nbytes, 0)
            start = runtime.event_create()
            stop = runtime.event_create()
            try:
                runtime.event_record(start)
                _launch(
                    blas,
                    x.ptr,
                    weight.ptr,
                    out.ptr,
                    rows=rows,
                    in_features=in_features,
                    out_features=out_features,
                    compute_datatype=compute_datatype,
                    output_datatype=output_datatype,
                    solution_index=candidate,
                )
                runtime.event_record(stop)
                runtime.event_synchronize(stop)
                samples[candidate].append(runtime.event_elapsed_time_ms(start, stop))
            except Exception:
                failed.add(candidate)
            finally:
                runtime.event_destroy(start)
                runtime.event_destroy(stop)
    return samples, failed


def _download(runtime, buffer, nbytes: int, output_datatype: int):
    import numpy as np

    dtype = np.float32 if output_datatype == _F32 else np.float16
    result = np.empty(nbytes // np.dtype(dtype).itemsize, dtype=dtype)
    copy_device_to_host(host_array_ptr(result), buffer, nbytes, runtime=runtime)
    return result


def tune_shape(
    runtime,
    blas: Rocblas,
    rows: int,
    in_features: int,
    out_features: int,
    compute_datatype: int,
    output_datatype: int,
    *,
    max_candidates: int,
    warmup: int,
    repeats: int,
    rotation_mb: int,
    flush_mb: int,
    gpu_warmup_ms: int,
    min_gain: float,
    max_rel_l2: float,
) -> dict | None:
    import numpy as np

    solutions = blas.gemm_ex_rowmajor_nt_fp16_solutions(
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        compute_datatype=compute_datatype,
        output_datatype=output_datatype,
        max_solutions=max_candidates,
    )
    if not solutions:
        print(
            f"  rows={rows} in={in_features} out={out_features} "
            f"compute={compute_datatype} output={output_datatype}: no solutions",
            flush=True,
        )
        return None

    output_bytes = rows * out_features * (4 if output_datatype == _F32 else 2)
    bytes_per_copy = rows * in_features * 2 + in_features * out_features * 2 + output_bytes
    # Keep at least two copies so winner/reference validation never writes to
    # the same output buffer twice.
    rotation = max(2, min(4, int(rotation_mb * 1024 * 1024) // max(1, bytes_per_copy)))
    copies = []
    flush = None
    try:
        for _ in range(rotation):
            x = malloc(rows * in_features * 2, runtime=runtime)
            weight = malloc(in_features * out_features * 2, runtime=runtime)
            out = malloc(output_bytes, runtime=runtime)
            copies.append((x, weight, out))
        if flush_mb:
            flush = malloc(flush_mb * 1024 * 1024, runtime=runtime)
        rng = np.random.default_rng(20261220)
        x_host = rng.normal(0.0, 0.2, (rows, in_features)).astype(np.float16)
        weight_host = rng.normal(0.0, 0.2, (in_features, out_features)).astype(np.float16)
        for x, weight, _out in copies:
            copy_host_to_device(x, host_array_ptr(x_host), x_host.nbytes, runtime=runtime)
            copy_host_to_device(weight, host_array_ptr(weight_host), weight_host.nbytes, runtime=runtime)
        flush_ptr = 0 if flush is None else int(flush.ptr)
        flush_nbytes = 0 if flush is None else int(flush.nbytes)

        _warm_gpu(
            runtime,
            blas,
            copies,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            compute_datatype=compute_datatype,
            output_datatype=output_datatype,
            milliseconds=gpu_warmup_ms,
        )
        samples, failed = _time_interleaved(
            runtime,
            blas,
            copies,
            flush_ptr,
            flush_nbytes,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            compute_datatype=compute_datatype,
            output_datatype=output_datatype,
            solutions=solutions,
            warmup=warmup,
            repeats=repeats,
        )
        baseline_samples = samples.get(None, [])
        if not baseline_samples:
            print(
                f"  rows={rows} in={in_features} out={out_features}: "
                f"standard dispatch failed",
                flush=True,
            )
            return None
        baseline_ms = sorted(baseline_samples)[len(baseline_samples) // 2]
        timings = sorted(
            (
                (sorted(values)[len(values) // 2], solution)
                for solution, values in samples.items()
                if solution is not None and values
            ),
            key=lambda item: (item[0], item[1]),
        )
        if not timings:
            return None
        failed_count = len(failed - {None})
        if failed_count:
            print(f"  {failed_count} solution(s) failed to launch", flush=True)

        # Compute the standard-dispatch reference once, then accept the
        # fastest candidate whose output passes the parity threshold.  Trying
        # candidates in speed order matters when a strict threshold (for
        # example bit-identical output on a multimodal route) rejects the
        # fastest kernel but a slightly slower one still beats standard.
        x, weight, out_candidate = copies[0]
        _x2, _w2, out_reference = copies[-1]
        blas._gemm_ex_rowmajor_nt_fp16(
            x.ptr,
            weight.ptr,
            out_reference.ptr,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            output_datatype=output_datatype,
            compute_datatype=compute_datatype,
            stream=0,
            solution_index=None,
            use_tuned=False,
        )
        runtime.device_synchronize()
        reference_values = _download(runtime, out_reference, output_bytes, output_datatype)
        if not np.all(np.isfinite(reference_values)):
            print(
                f"  rows={rows} in={in_features} out={out_features}: "
                f"standard output is non-finite",
                flush=True,
            )
            return None

        accepted = None
        rejected = 0
        for best_ms, best_solution in timings:
            blas._gemm_ex_rowmajor_nt_fp16(
                x.ptr,
                weight.ptr,
                out_candidate.ptr,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                output_datatype=output_datatype,
                compute_datatype=compute_datatype,
                stream=0,
                solution_index=best_solution,
                use_tuned=False,
            )
            runtime.device_synchronize()
            candidate_values = _download(
                runtime, out_candidate, output_bytes, output_datatype
            )
            if not np.all(np.isfinite(candidate_values)):
                rejected += 1
                continue
            relative = _rel_l2(candidate_values, reference_values)
            if relative > max_rel_l2:
                rejected += 1
                continue
            accepted = (best_ms, best_solution, relative)
            break
        if accepted is None:
            print(
                f"  rows={rows} in={in_features} out={out_features}: "
                f"reject all {rejected} timed solutions: parity threshold {max_rel_l2:.1e}",
                flush=True,
            )
            return None
        best_ms, best_solution, relative = accepted
        gain = baseline_ms / best_ms if best_ms > 0 else 0.0
        if rejected:
            print(
                f"  rows={rows} in={in_features} out={out_features}: "
                f"skipped {rejected} faster solution(s) below parity threshold",
                flush=True,
            )

        print(
            f"  rows={rows} in={in_features} out={out_features} "
            f"compute={compute_datatype} output={output_datatype}: "
            f"solution {best_solution} {best_ms:.4f} ms vs standard {baseline_ms:.4f} ms "
            f"({gain:.2f}x), rel_l2={relative:.2e}",
            flush=True,
        )
        if gain < min_gain:
            return None
        return {
            "op": ROWMAJOR_NT_OP,
            "rows": int(rows),
            "in_features": int(in_features),
            "out_features": int(out_features),
            "compute_datatype": int(compute_datatype),
            "output_datatype": int(output_datatype),
            "solution_index": int(best_solution),
            "measured_ms": round(float(best_ms), 6),
            "baseline_ms": round(float(baseline_ms), 6),
            "gain": round(float(gain), 4),
            "rel_l2": float(f"{relative:.6g}"),
        }
    finally:
        for x, weight, out in copies:
            free(x, runtime=runtime)
            free(weight, runtime=runtime)
            free(out, runtime=runtime)
        if flush is not None:
            free(flush, runtime=runtime)


def _load_existing(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {"schema": TUNING_SCHEMA_VERSION, "targets": []}
    if not isinstance(raw, dict) or raw.get("schema") != TUNING_SCHEMA_VERSION:
        return {"schema": TUNING_SCHEMA_VERSION, "targets": []}
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("all", *GROUPS), default="all")
    parser.add_argument("--shape", action="append", type=_parse_shape, default=None,
                        help="rows,in,out[,compute_dtype[,output_dtype]] (repeatable; overrides --group)")
    parser.add_argument("--row", action="append", type=int, default=None,
                        help="restrict --group shapes to this row count (repeatable)")
    parser.add_argument("--max-candidates", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rotation-mb", type=int, default=512)
    parser.add_argument("--flush-mb", type=int, default=64)
    parser.add_argument("--gpu-warmup-ms", type=int, default=50)
    parser.add_argument("--min-gain", type=float, default=1.05)
    parser.add_argument("--max-rel-l2", type=float, default=2.0e-3)
    parser.add_argument("--output", type=Path, default=TUNING_TABLE_PATH)
    args = parser.parse_args()

    runtime = get_hip_runtime()
    blas = Rocblas.load()
    # Match the production EVIE/Surya contract: validate candidates with the
    # same null, zero-sized caller workspace those routes install.
    blas.set_workspace(0, 0)
    identity = blas.tuning_identity()
    if identity is None:
        blas.close()
        raise SystemExit("could not determine (arch, compute_units, rocBLAS version)")
    arch, compute_units, version = identity
    print(f"target: {arch} / {compute_units} CUs / rocBLAS {version}", flush=True)

    shapes: list[tuple[int, int, int, int, int]] = []
    if args.shape:
        shapes = list(args.shape)
    else:
        groups = tuple(GROUPS) if args.group == "all" else (args.group,)
        for group in groups:
            rows_list, pairs, compute, output = GROUPS[group]
            allowed_rows = None if args.row is None else set(args.row)
            for rows in rows_list:
                if allowed_rows is not None and rows not in allowed_rows:
                    continue
                for in_features, out_features in pairs:
                    shapes.append((rows, in_features, out_features, compute, output))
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
            and str(item.get("rocblas_version")) == version
        ):
            target = item
            break
    if target is None:
        target = {
            "arch": arch,
            "compute_units": compute_units,
            "rocblas_version": version,
            "entries": [],
        }
        existing["targets"].append(target)
    entries_by_key = {
        (
            str(entry["op"]),
            int(entry["rows"]),
            int(entry["in_features"]),
            int(entry["out_features"]),
            int(entry["compute_datatype"]),
            int(entry["output_datatype"]),
        ): entry
        for entry in target.get("entries", [])
        if isinstance(entry, dict)
    }

    started = time.perf_counter()
    tuned = 0
    for rows, in_features, out_features, compute, output in ordered_shapes:
        key = (ROWMAJOR_NT_OP, rows, in_features, out_features, compute, output)
        entry = tune_shape(
            runtime,
            blas,
            rows,
            in_features,
            out_features,
            compute,
            output,
            max_candidates=args.max_candidates,
            warmup=args.warmup,
            repeats=args.repeats,
            rotation_mb=args.rotation_mb,
            flush_mb=args.flush_mb,
            gpu_warmup_ms=args.gpu_warmup_ms,
            min_gain=args.min_gain,
            max_rel_l2=args.max_rel_l2,
        )
        if entry is None:
            entries_by_key.pop(key, None)
        else:
            entries_by_key[key] = entry
            tuned += 1
    blas.close()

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
