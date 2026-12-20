from __future__ import annotations

import pytest

from hipengine.core.projection_sizing import (
    DEFAULT_COMPUTE_UNITS,
    SMALL_N_MAX_OUTPUTS,
    SMALL_N_WMMA_MAX_BLOCKS,
    SMALL_N_WMMA_TILE,
    plan_fp16_projection,
    plan_split_k,
)


def test_split_plan_whole_grid_when_target_already_filled() -> None:
    plan = plan_split_k(blocks=80, k=4096, compute_units=40)
    assert plan.splits == 1
    assert plan.k_chunk == 4096
    assert plan.blocks == 80
    assert plan.target_blocks == 80
    # Both sides of the target and an unrelated larger grid.
    assert plan_split_k(blocks=79, k=4096, compute_units=40).splits == 1
    assert plan_split_k(blocks=81, k=4096, compute_units=40).splits == 1
    assert plan_split_k(blocks=4096, k=2560, compute_units=40).splits == 1


def test_split_plan_respects_minimum_work_and_even_alignment() -> None:
    # 32 blocks on 40 CUs wants 3 splits to reach 80, but K=2560 cannot give
    # each split 4096 elements, so the production GDN shape stays whole-K.
    assert plan_split_k(blocks=32, k=2560, compute_units=40).splits == 1
    assert plan_split_k(blocks=32, k=4096, compute_units=40).splits == 1
    # Synthetic long-K shape clears the work bound and divides evenly.
    long_k = plan_split_k(blocks=32, k=8192, compute_units=40)
    assert long_k.splits == 2
    assert long_k.k_chunk == 4096
    assert long_k.blocks == 64
    # Unaligned chunk is rejected rather than split unevenly.
    assert plan_split_k(blocks=32, k=12280, compute_units=40, k_alignment=8).splits == 1
    # Per-architecture target: 96 CUs asks for 192 blocks and splits more.
    gfx1100 = plan_split_k(blocks=32, k=16384, compute_units=96)
    assert gfx1100.target_blocks == 192
    assert gfx1100.splits == 4
    assert gfx1100.k_chunk == 4096


def test_split_plan_default_units_and_validation() -> None:
    plan = plan_split_k(blocks=32, k=8192, compute_units=None)
    assert plan.target_blocks == 2 * DEFAULT_COMPUTE_UNITS
    assert plan.splits == 2
    with pytest.raises(ValueError, match="blocks"):
        plan_split_k(blocks=0, k=4096)
    with pytest.raises(ValueError, match="k"):
        plan_split_k(blocks=32, k=0)
    with pytest.raises(ValueError, match="compute_units"):
        plan_split_k(blocks=32, k=4096, compute_units=-1)


def test_fp16_projection_selects_dense_wmma_inside_small_n_band() -> None:
    # EVIE GDN a/b shapes: rows=17/151, K=2560/4096, N=32.
    for rows, k in ((17, 2560), (151, 2560), (17, 4096), (151, 4096)):
        plan = plan_fp16_projection(
            rows=rows, in_features=k, out_features=32, compute_units=40
        )
        assert plan.use_dense_wmma
        assert plan.split_k.splits == 1
        assert plan.reason == "narrow output small-N"
    # An unrelated small shape also uses the same shape rule.
    assert plan_fp16_projection(
        rows=4, in_features=1024, out_features=16, compute_units=40
    ).use_dense_wmma


def test_fp16_projection_boundaries_fall_back_to_rocblas() -> None:
    # Both sides of the output-width, tile-grid and K-width boundaries.
    assert plan_fp16_projection(
        rows=17, in_features=2560, out_features=SMALL_N_MAX_OUTPUTS, compute_units=40
    ).use_dense_wmma
    wide = plan_fp16_projection(
        rows=17, in_features=2560, out_features=SMALL_N_MAX_OUTPUTS + 1, compute_units=40
    )
    assert not wide.use_dense_wmma and wide.reason == "wide output"
    # N=32 has two column tiles; 128 row tiles is exactly 256 blocks.
    max_rows = SMALL_N_WMMA_MAX_BLOCKS // (SMALL_N_MAX_OUTPUTS // SMALL_N_WMMA_TILE) * SMALL_N_WMMA_TILE
    assert plan_fp16_projection(
        rows=max_rows, in_features=2560, out_features=64, compute_units=40
    ).use_dense_wmma
    long_rows = plan_fp16_projection(
        rows=max_rows + 1, in_features=2560, out_features=64, compute_units=40
    )
    assert not long_rows.use_dense_wmma and long_rows.reason == "tile grid exceeds small-N cache band"
    short_k = plan_fp16_projection(
        rows=17, in_features=255, out_features=32, compute_units=40
    )
    assert not short_k.use_dense_wmma and short_k.reason == "short K"
    unaligned = plan_fp16_projection(
        rows=17, in_features=257, out_features=32, compute_units=40
    )
    assert not unaligned.use_dense_wmma and unaligned.reason == "K not WMMA-aligned"
    # A grid that would need split-K keeps the rocBLAS fallback until a
    # deterministic split-K GEMM owner exists.
    split_needed = plan_fp16_projection(
        rows=17, in_features=16384, out_features=32, compute_units=40
    )
    assert split_needed.split_k.splits > 1
    assert not split_needed.use_dense_wmma and split_needed.reason == "dense WMMA grid needs split-K"
    with pytest.raises(ValueError):
        plan_fp16_projection(rows=0, in_features=2560, out_features=32)
