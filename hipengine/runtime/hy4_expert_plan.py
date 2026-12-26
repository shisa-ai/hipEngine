"""Host-side expert tile plan for the grouped Hy4 expert projection.

Routes are grouped by expert into tiles of 16 compact rows so one wavefront can
serve two tiles of one expert each. The plan is built on the host from the
route ids a prefill chunk already reads back.
"""
from __future__ import annotations

import numpy as np

TILE = 16


def expert_tile_plan(ids: np.ndarray, *, max_tiles: int | None = None, tile: int = TILE) -> dict | None:
    """Group routes by expert into tiles of ``tile`` compact rows.

    ``ids`` is ``[rows, top_k]`` with route ``r = row * top_k + j``. Returns
    ``None`` when more than ``max_tiles`` tiles are needed (the plan always
    holds an even tile count). The arrays are int32:

    ``tile_expert``, ``tile_row0``, ``tile_cnt`` ``[tiles]``: expert, first
    compact row and valid row count of each tile (an appended tile is empty);
    ``row_route`` ``[tiles * tile]``: route of a compact row, ``-1`` for padding;
    ``row_src``: the route's source row (0 for padding);
    ``rowmask``: 1 for a valid row, 0 for padding;
    ``units`` ``[units, 4]``: one or two adjacent tiles of an expert, which one
    wavefront serves together: first tile, tiles, the expert's first unit and
    its number of units.
    """
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] <= 0 or tile <= 0:
        raise ValueError("expert ids must be [rows, top_k] and the tile size positive")
    experts = int(ids.max()) + 1 if ids.size else 0
    routes = ids.reshape(-1)
    # NumPy sorts 16-bit keys by radix, several times faster than 64-bit ones.
    order = np.argsort(routes.astype(np.uint16) if experts <= 1 << 16 else routes, kind="stable")
    counts = np.bincount(routes, minlength=experts)
    per_expert = (counts + tile - 1) // tile
    tiles = int(per_expert.sum())
    if max_tiles is not None and tiles + (tiles & 1) > max_tiles:
        return None
    tile_expert = np.repeat(np.arange(experts, dtype=np.int64), per_expert)
    first_tile = np.concatenate([[0], np.cumsum(per_expert)[:-1]])
    in_expert = np.arange(len(tile_expert)) - np.repeat(first_tile, per_expert) if len(tile_expert) else np.zeros(0, np.int64)
    first_route = np.concatenate([[0], np.cumsum(counts)])
    tile_start = first_route[tile_expert] + in_expert * tile
    tile_cnt = np.minimum(tile, counts[tile_expert] - in_expert * tile)
    live = np.flatnonzero(per_expert)
    pairs = (per_expert[live] + 1) // 2
    first_unit = np.repeat(np.cumsum(pairs) - pairs, pairs)
    offset = 2 * (np.arange(int(pairs.sum())) - first_unit)
    units = np.stack([np.repeat(first_tile[live], pairs) + offset,
                      np.minimum(2, np.repeat(per_expert[live], pairs) - offset), first_unit, np.repeat(pairs, pairs)], 1)
    if len(tile_expert) % 2:  # tiles are served in pairs: append one empty tile
        tile_expert = np.concatenate([tile_expert, np.zeros(1, np.int64)])
        tile_start = np.concatenate([tile_start, np.zeros(1, np.int64)])
        tile_cnt = np.concatenate([tile_cnt, np.zeros(1, np.int64)])
    tiles = len(tile_expert)
    r = np.arange(tiles * tile)
    valid = (r % tile) < tile_cnt[r // tile]
    idx = np.minimum(tile_start[r // tile] + r % tile, max(len(routes) - 1, 0))
    row_route = np.where(valid, order[idx], -1)
    row_src = np.where(valid, row_route // ids.shape[1], 0)
    return {
        "tiles": int(tiles),
        "rows": int(tiles * tile),
        "tile_expert": tile_expert.astype(np.int32),
        "tile_row0": (np.arange(tiles) * tile).astype(np.int32),
        "tile_cnt": tile_cnt.astype(np.int32),
        "row_route": row_route.astype(np.int32),
        "row_src": row_src.astype(np.int32),
        "rowmask": valid.astype(np.int32),
        "units": units.astype(np.int32),
    }
