"""ctypes launcher for NemoChonk exact panel index scoring."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HipError, get_hip_runtime

_V = ctypes.c_void_p
_I = ctypes.c_int
_F = ctypes.c_float
_S = ctypes.c_void_p

INDEX_PANEL_KEYS = 16384
INDEX_PANEL_BYTES = 8 * 6 * 16 * 16  # sizeof(IndexPanel) = 12288

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_FUNCTIONS: dict[tuple[str, str], object] = {}


def build_nemochonk_index(target_arch: str = "gfx1151") -> ctypes.CDLL:
    library = _LIBRARIES.get(target_arch)
    if library is None:
        library = build_hip(
            sources=[Path(__file__).with_suffix(".hip")],
            family="nemochonk_index",
            target_arch=target_arch,
            extra_flags=("-ffp-contract=off",),
        )
        _LIBRARIES[target_arch] = library
    return library


def _function(lib: ctypes.CDLL, name: str, argtypes: tuple[object, ...]):
    key = (id(lib), name)
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(lib, name, argtypes, ctypes.c_int)
    return fn


def nemochonk_index_pack_query_panels(
    q_ptr: int,
    weights_ptr: int,
    panels_ptr: int,
    q_weights_ptr: int,
    rows: int,
    heads: int,
    head_start: int,
    weights_scale: float,
    amax_floor: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
) -> None:
    if rows <= 0:
        return
    lib = library or build_nemochonk_index("gfx1151")
    fn = _function(
        lib,
        "hipengine_nemochonk_index_pack_query_panels",
        (_V, _V, _V, _V, _I, _I, _I, _F, _F, _S),
    )
    status = fn(
        q_ptr, weights_ptr, panels_ptr, q_weights_ptr, int(rows), int(heads), int(head_start),
        float(weights_scale), float(amax_floor), int(stream),
    )
    if status != 0:
        raise HipError(status, "nemochonk_index_pack_query_panels failed")


def nemochonk_index_pack_key_panels(
    k_cache_ptr: int,
    k_scales_ptr: int,
    block_table_ptr: int,
    live_counts_ptr: int,
    panels_ptr: int,
    panel_scales_ptr: int,
    key_start: int,
    key_end: int,
    block_shift: int,
    max_blocks: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
) -> None:
    if key_end <= key_start:
        return
    lib = library or build_nemochonk_index("gfx1151")
    fn = _function(
        lib,
        "hipengine_nemochonk_index_pack_key_panels",
        (_V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _S),
    )
    status = fn(
        k_cache_ptr, k_scales_ptr, block_table_ptr, live_counts_ptr,
        panels_ptr, panel_scales_ptr, int(key_start), int(key_end),
        int(block_shift), int(max_blocks), int(stream),
    )
    if status != 0:
        raise HipError(status, "nemochonk_index_pack_key_panels failed")


def nemochonk_index_panel_scores(
    q_weights_ptr: int,
    key_panels_ptr: int,
    query_panels_ptr: int,
    key_scales_ptr: int,
    scores_ptr: int,
    rows: int,
    start_pos: int,
    capacity: int,
    key_start: int,
    key_end: int,
    *,
    accumulate: bool = False,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
) -> None:
    if rows <= 0 or key_end <= key_start:
        return
    lib = library or build_nemochonk_index("gfx1151")
    fn = _function(
        lib,
        "hipengine_nemochonk_index_panel_scores",
        (_V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _I, _S),
    )
    status = fn(
        q_weights_ptr, key_panels_ptr, query_panels_ptr, key_scales_ptr,
        scores_ptr, int(rows), int(start_pos), int(capacity),
        int(key_start), int(key_end), int(accumulate), int(stream),
    )
    if status != 0:
        raise HipError(status, "nemochonk_index_panel_scores failed")


def nemochonk_index_topk(
    scores_ptr: int,
    indices_ptr: int,
    rows: int,
    start_pos: int,
    capacity: int,
    topk: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
) -> None:
    if rows <= 0 or topk <= 0:
        return
    lib = library or build_nemochonk_index("gfx1151")
    fn = _function(
        lib,
        "hipengine_nemochonk_index_topk",
        (_V, _V, _I, _I, _I, _I, _S),
    )
    status = fn(
        scores_ptr, indices_ptr, int(rows), int(start_pos),
        int(capacity), int(topk), int(stream),
    )
    if status != 0:
        raise HipError(status, "nemochonk_index_topk failed")
