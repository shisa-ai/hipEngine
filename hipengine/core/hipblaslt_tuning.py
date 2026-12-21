"""Versioned per-shape hipBLASLt algorithm overrides.

The table is keyed by GPU architecture, compute-unit count, hipBLASLt library
version, problem shape, operand/output dtypes and workspace ceiling.  Entries
store the selected algorithm's 16-byte ``hipblasLtMatmulAlgo_t`` data, so a
runtime lookup only accepts an entry when the current library returns the same
algorithm; a missing, mismatched or unreadable table falls back to the caller's
normal heuristic selection.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

TUNING_TABLE_PATH = Path(__file__).with_name("hipblaslt_tuning.json")
TUNING_SCHEMA_VERSION = 2


@lru_cache(maxsize=1)
def _default_host_identity(device: int) -> tuple[str, int] | None:
    from hipengine.core.hip import device_compute_units
    from hipengine.kernels.backends import selected_device_arches

    arches = selected_device_arches(current_device=device)
    if not arches:
        return None
    compute_units = device_compute_units(device)
    if compute_units is None:
        return None
    return str(arches[0]), int(compute_units)


def default_host_identity(device: int) -> tuple[str, int] | None:
    """Return ``(gfx_arch, compute_units)`` for the current logical device."""

    try:
        return _default_host_identity(int(device))
    except Exception:
        return None


def _entry_key(
    rows: int,
    in_features: int,
    out_features: int,
    ab_type: int,
    cd_type: int,
    workspace_nbytes: int,
    weight_layout: str = "tn",
) -> tuple[str, int, int, int, int, int, int]:
    layout = str(weight_layout).lower()
    if layout not in ("tn", "nn"):
        raise ValueError("weight_layout must be 'tn' or 'nn'")
    return (
        layout,
        int(rows),
        int(in_features),
        int(out_features),
        int(ab_type),
        int(cd_type),
        int(workspace_nbytes),
    )


@lru_cache(maxsize=4)
def _load_table(path: str) -> dict[tuple[str, int, int], dict[tuple[int, ...], dict[str, Any]]]:
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or int(raw.get("schema", -1)) not in (1, TUNING_SCHEMA_VERSION):
        return {}
    targets: dict[tuple[str, int, int], dict[tuple[int, ...], dict[str, Any]]] = {}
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
                int(target["hipblaslt_version"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        entries: dict[tuple[int, ...], dict[str, Any]] = {}
        raw_entries = target.get("entries")
        if not isinstance(raw_entries, list):
            continue
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            try:
                key = _entry_key(
                    entry["rows"],
                    entry["in_features"],
                    entry["out_features"],
                    entry["ab_type"],
                    entry["cd_type"],
                    entry.get("workspace_nbytes", 0),
                    entry.get("weight_layout", "tn"),
                )
                data = bytes.fromhex(str(entry["algo_data"]))
                workspace_size = int(entry["workspace_size"])
            except (KeyError, TypeError, ValueError):
                continue
            if len(data) != 16 or workspace_size < 0:
                continue
            entries[key] = {
                "algo_data": data,
                "workspace_size": workspace_size,
            }
        if entries:
            targets[identity] = entries
    return targets


def load_tuning_table(
    path: str | Path | None = None,
) -> dict[tuple[str, int, int], dict[tuple[int, ...], dict[str, Any]]]:
    """Load and validate a tuning table, returning an empty map on failure."""

    return _load_table(str(path or TUNING_TABLE_PATH))


def clear_table_cache() -> None:
    """Drop cached table and host identity data (for tests and re-tuning)."""

    _load_table.cache_clear()
    _default_host_identity.cache_clear()


def lookup_tuned_algorithm(
    problem: Any,
    *,
    identity: tuple[str, int, int] | None = None,
    maximum: int = 256,
    table_path: str | Path | None = None,
) -> Any | None:
    """Return the table-selected candidate for ``problem``, or ``None``.

    ``identity`` is ``(gfx_arch, compute_units, hipblaslt_version)``.  When it
    is omitted the problem owner resolves it from the current device and
    library.  A table hit is accepted only if the current library returns an
    algorithm with identical data and workspace size.
    """

    if identity is None:
        resolver = getattr(problem.owner, "tuning_identity", None)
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
        problem.rows,
        problem.in_features,
        problem.out_features,
        problem.ab_type,
        problem.cd_type,
        problem.workspace_nbytes,
        getattr(problem, "weight_layout", "tn"),
    )
    entry = entries.get(key)
    if entry is None:
        return None
    if int(entry["workspace_size"]) > int(problem.workspace_nbytes):
        return None
    try:
        algorithms = problem.algorithms(int(maximum))
    except Exception:
        return None
    target = entry["algo_data"]
    workspace_size = int(entry["workspace_size"])
    for algorithm in algorithms:
        if int(algorithm.workspace_size) != workspace_size:
            continue
        if bytes(algorithm.algo.data) == target:
            return algorithm
    return None


__all__ = [
    "TUNING_SCHEMA_VERSION",
    "TUNING_TABLE_PATH",
    "clear_table_cache",
    "default_host_identity",
    "load_tuning_table",
    "lookup_tuned_algorithm",
]
