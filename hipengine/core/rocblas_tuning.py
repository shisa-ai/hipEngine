"""Versioned per-shape rocBLAS solution overrides.

The table is keyed by GPU architecture, compute-unit count, rocBLAS build
version, operation, shape and compute/output datatypes.  Entries store the raw
``solution_index`` accepted by ``rocblas_gemm_ex_get_solutions``; a runtime
lookup only accepts an entry when the current library still enumerates that
index for the exact problem.  Missing, mismatched or unreadable tables fall
back to rocBLAS's standard shape dispatch.  No host timing happens at runtime.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

TUNING_TABLE_PATH = Path(__file__).with_name("rocblas_tuning.json")
TUNING_SCHEMA_VERSION = 1
ROWMAJOR_NT_OP = "gemm_ex_rowmajor_nt_fp16"


def _entry_key(
    op: str,
    rows: int,
    in_features: int,
    out_features: int,
    compute_datatype: int,
    output_datatype: int,
) -> tuple[str, int, int, int, int, int]:
    return (
        str(op),
        int(rows),
        int(in_features),
        int(out_features),
        int(compute_datatype),
        int(output_datatype),
    )


@lru_cache(maxsize=4)
def _load_table(path: str) -> dict[tuple[str, int, str], dict[tuple[Any, ...], dict[str, Any]]]:
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or int(raw.get("schema", -1)) != TUNING_SCHEMA_VERSION:
        return {}
    targets: dict[tuple[str, int, str], dict[tuple[Any, ...], dict[str, Any]]] = {}
    raw_targets = raw.get("targets")
    if not isinstance(raw_targets, list):
        return {}
    for target in raw_targets:
        if not isinstance(target, dict):
            continue
        try:
            identity = (
                str(target["arch"]),
                int(target["compute_units"]),
                str(target["rocblas_version"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        entries: dict[tuple[Any, ...], dict[str, Any]] = {}
        raw_entries = target.get("entries")
        if not isinstance(raw_entries, list):
            continue
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            try:
                op = str(entry["op"])
                key = _entry_key(
                    op,
                    entry["rows"],
                    entry["in_features"],
                    entry["out_features"],
                    entry["compute_datatype"],
                    entry["output_datatype"],
                )
                solution_index = int(entry["solution_index"])
            except (KeyError, TypeError, ValueError):
                continue
            if not -(1 << 31) <= solution_index < (1 << 31):
                continue
            entries[key] = {"solution_index": solution_index}
        if entries:
            targets[identity] = entries
    return targets


def load_tuning_table(
    path: str | Path | None = None,
) -> dict[tuple[str, int, str], dict[tuple[Any, ...], dict[str, Any]]]:
    """Load and validate a tuning table, returning an empty map on failure."""

    return _load_table(str(path or TUNING_TABLE_PATH))


def clear_table_cache() -> None:
    """Drop cached table data (for tests and re-tuning)."""

    _load_table.cache_clear()


def lookup_tuned_solution(
    blas: Any,
    *,
    op: str = ROWMAJOR_NT_OP,
    rows: int,
    in_features: int,
    out_features: int,
    compute_datatype: int,
    output_datatype: int,
    table_path: str | Path | None = None,
) -> int | None:
    """Return the table-selected rocBLAS solution index, or ``None``.

    A hit is accepted only when the running rocBLAS handle enumerates the same
    solution for this exact shape and dtype pair.  The enumeration is cached
    by the handle, so validation runs once per problem and the hot path only
    compares a dictionary key before launching.
    """

    resolver = getattr(blas, "tuning_identity", None)
    if not callable(resolver):
        return None
    try:
        identity = resolver()
    except Exception:
        return None
    if identity is None:
        return None
    table = load_tuning_table(table_path)
    entries = table.get(tuple(identity))
    if not entries:
        return None
    key = _entry_key(
        op,
        rows,
        in_features,
        out_features,
        compute_datatype,
        output_datatype,
    )
    entry = entries.get(key)
    if entry is None:
        return None
    solution_index = int(entry["solution_index"])
    enumerator = getattr(blas, "gemm_ex_rowmajor_nt_fp16_solutions", None)
    if not callable(enumerator):
        return None
    try:
        solutions = enumerator(
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            compute_datatype=compute_datatype,
            output_datatype=output_datatype,
            max_solutions=1024,
        )
    except Exception:
        return None
    if solution_index not in solutions:
        return None
    return solution_index


__all__ = [
    "ROWMAJOR_NT_OP",
    "TUNING_SCHEMA_VERSION",
    "TUNING_TABLE_PATH",
    "clear_table_cache",
    "load_tuning_table",
    "lookup_tuned_solution",
]
