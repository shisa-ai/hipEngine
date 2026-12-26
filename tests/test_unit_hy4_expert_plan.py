"""Host-side expert tile plan for the grouped Hy4 expert projection."""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.runtime.hy4_expert_plan import TILE, expert_tile_plan


def _check_plan(ids: np.ndarray, plan: dict) -> None:
    routes = ids.reshape(-1)
    assert plan["tiles"] % 2 == 0
    assert plan["rows"] == plan["tiles"] * TILE == len(plan["row_route"])
    valid = plan["rowmask"] == 1
    # every route lands in exactly one valid compact row
    seen = plan["row_route"][valid]
    assert sorted(seen.tolist()) == list(range(routes.size))
    # ... in a tile of its own expert, with the tile counts and row offsets in agreement
    tile_of_row = np.arange(plan["rows"]) // TILE
    assert (routes[seen] == plan["tile_expert"][tile_of_row[valid]]).all()
    assert (np.bincount(tile_of_row[valid], minlength=plan["tiles"]) == plan["tile_cnt"]).all()
    assert (plan["tile_row0"] == np.arange(plan["tiles"]) * TILE).all()
    # tiles are expert-ordered; only an appended empty tile may break the order
    assert (np.diff(plan["tile_expert"][:-1]) >= 0).all()
    # padding rows carry no route and no source row
    assert (plan["row_route"][~valid] == -1).all() and (plan["row_src"][~valid] == 0).all()
    assert (plan["row_src"][valid] == plan["row_route"][valid] // ids.shape[1]).all()
    # units cover each used tile once, never mix experts, and know their siblings
    covered = [(first + at) for first, tiles, _, _ in plan["units"] for at in range(tiles)]
    assert covered == np.flatnonzero(plan["tile_cnt"]).tolist()
    owner = plan["tile_expert"][plan["units"][:, 0]]
    assert (plan["tile_expert"][plan["units"][:, 0] + plan["units"][:, 1] - 1] == owner).all()
    assert (plan["units"][:, 2] == np.searchsorted(owner, owner)).all()
    assert (plan["units"][:, 3] == np.bincount(owner)[owner]).all()
    for key in ("tile_expert", "tile_row0", "tile_cnt", "row_route", "row_src", "rowmask", "units"):
        assert plan[key].dtype == np.int32


def test_unit_hy4_expert_plan_covers_every_route_once_in_its_experts_tile():
    rng = np.random.default_rng(20261126)
    ids = rng.integers(0, 512, size=(37, 16))
    ids[0, :20] = 7  # one hot expert spanning two tiles
    _check_plan(ids, expert_tile_plan(ids))


def test_unit_hy4_expert_plan_pads_an_odd_tile_count_with_an_empty_tile():
    plan = expert_tile_plan(np.array([[3, 3, 7]]))
    assert plan["units"].tolist() == [[0, 1, 0, 1], [1, 1, 1, 1]]
    assert plan["tiles"] == 2 and plan["tile_cnt"].tolist() == [2, 1]
    _check_plan(np.array([[3, 3, 7]]), plan)
    plan = expert_tile_plan(np.array([[1, 2], [3, 4]]))
    assert plan["tiles"] == 4 and plan["tile_cnt"].tolist() == [1, 1, 1, 1]
    plan = expert_tile_plan(np.array([[1, 2], [1, 3], [2, 3]]))  # three experts with two routes each
    assert plan["tiles"] == 4
    assert plan["tile_cnt"].tolist() == [2, 2, 2, 0] and plan["tile_expert"].tolist() == [1, 2, 3, 0]
    _check_plan(np.array([[1, 2], [1, 3], [2, 3]]), plan)


def test_unit_hy4_expert_plan_declines_beyond_the_tile_cap():
    ids = (np.arange(4096).reshape(256, 16) % 512)  # eight routes per expert: 512 tiles
    assert expert_tile_plan(ids, max_tiles=512) is not None
    assert expert_tile_plan(ids, max_tiles=511) is None
    odd = np.concatenate([ids, np.full((1, 16), 511)], 0)  # expert 511 grows to two tiles: 513, padded to 514
    assert expert_tile_plan(odd, max_tiles=514) is not None
    assert expert_tile_plan(odd, max_tiles=513) is None
    assert expert_tile_plan(odd, max_tiles=512) is None


def test_unit_hy4_expert_plan_rejects_shapes_it_cannot_plan():
    with pytest.raises(ValueError):
        expert_tile_plan(np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError):
        expert_tile_plan(np.zeros((4, 0), dtype=np.int64))
