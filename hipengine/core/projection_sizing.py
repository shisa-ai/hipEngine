"""Shape- and device-qualified sizing for small-N dense projections.

The attention span kernels already size their split-K grid from the device's
compute-unit count.  Dense projections need the same kind of rule before they
choose between a library GEMM and a small-N tile owner: a library GEMM with a
128x128 tile can leave most of a 40-CU part idle when the output width is
narrow, while a split-K owner only pays when each split still has enough K work
to amortize its partial-sum combine.  This module owns that decision in one
place, with no model names or backend branches.
"""

from __future__ import annotations

from dataclasses import dataclass

# Smallest gfx11 target; an unknown device is treated as this rather than as a
# larger part, matching the attention split planner.
DEFAULT_COMPUTE_UNITS = 40

# Blocks wanted per compute unit.  A small-N projection block is one output
# tile; two blocks per CU gives latency hiding without asking a memory-bound
# small-N projection to split K unnecessarily.
SPLIT_K_BLOCKS_PER_UNIT = 2
# Minimum K elements each split must own.  On gfx1151, production GDN/router
# shapes at K<=5120 are launch-bound and measured split-K adds ~0.1-0.5 us
# over the whole-K kernel, so the planner keeps them at one split.
SPLIT_K_MIN_ELEMENTS_PER_SPLIT = 4096
SPLIT_K_MAX_SPLITS = 8
SPLIT_K_ALIGNMENT = 8

# The small-N WMMA owner computes 16x16 output tiles and is bit-identical to
# the rocBLAS 128x128 FP16 path for the measured narrow shapes (same WMMA K
# accumulation order) while filling more of the 40-CU device.  The limits are
# shape-only: a 64-output projection is at most four 16-wide tiles, and a
# 256-block grid keeps the repeated weight stream cache-resident.  EVIE GDN
# a/b (N=32, rows=17 or 151, K=2560/4096) sits inside; wider TimesFM/MLP shapes
# and long rows stay on rocBLAS, which reads each weight once.
SMALL_N_MAX_OUTPUTS = 64
SMALL_N_MIN_IN_FEATURES = 256
SMALL_N_WMMA_TILE = 16
SMALL_N_WMMA_MAX_BLOCKS = 256


@dataclass(frozen=True)
class SplitKPlan:
    """How a small-N projection grid is split along K.

    ``splits == 1`` means the whole-K owner already has enough blocks (or each
    split would be too short) and no partial-sum combine is needed.
    """

    splits: int
    k_chunk: int
    blocks: int
    target_blocks: int


@dataclass(frozen=True)
class Fp16ProjectionPlan:
    """Kernel owner and split-K metadata for one FP16-input projection."""

    kernel: str
    split_k: SplitKPlan
    reason: str

    @property
    def use_dense_wmma(self) -> bool:
        return self.kernel == "dense_wmma"


def plan_split_k(
    *,
    blocks: int,
    k: int,
    compute_units: int | None = None,
    blocks_per_unit: int = SPLIT_K_BLOCKS_PER_UNIT,
    min_k_per_split: int = SPLIT_K_MIN_ELEMENTS_PER_SPLIT,
    max_splits: int = SPLIT_K_MAX_SPLITS,
    k_alignment: int = SPLIT_K_ALIGNMENT,
) -> SplitKPlan:
    """Choose an even split factor for a small-N projection grid.

    The target is ``blocks_per_unit * compute_units`` blocks.  A split is only
    accepted when it divides K evenly, leaves each split at least
    ``min_k_per_split`` elements and keeps each chunk aligned to
    ``k_alignment``.  This makes the combine order fixed and the arithmetic
    deterministic; no float atomics or runtime timing are involved.
    """

    blocks = int(blocks)
    k = int(k)
    if blocks <= 0:
        raise ValueError("blocks must be positive")
    if k <= 0:
        raise ValueError("k must be positive")
    units = int(compute_units) if compute_units else DEFAULT_COMPUTE_UNITS
    if units <= 0:
        raise ValueError("compute_units must be positive")
    per_unit = max(1, int(blocks_per_unit))
    min_chunk = max(1, int(min_k_per_split))
    alignment = max(1, int(k_alignment))
    max_factor = max(1, int(max_splits))
    target = per_unit * units
    if blocks >= target:
        return SplitKPlan(splits=1, k_chunk=k, blocks=blocks, target_blocks=target)
    desired = min(max_factor, -(-target // blocks))
    max_by_work = k // min_chunk
    limit = min(desired, max_by_work)
    splits = 1
    for candidate in range(limit, 1, -1):
        if k % candidate == 0 and (k // candidate) % alignment == 0:
            splits = candidate
            break
    return SplitKPlan(
        splits=splits,
        k_chunk=k // splits,
        blocks=blocks * splits,
        target_blocks=target,
    )


def plan_fp16_projection(
    *,
    rows: int,
    in_features: int,
    out_features: int,
    compute_units: int | None = None,
) -> Fp16ProjectionPlan:
    """Choose the small-N dense WMMA owner or rocBLAS for an FP16-input GEMM.

    The caller must have an FP16 output and a rocBLAS NT path available; the
    returned ``kernel`` is ``"dense_wmma"`` or ``"rocblas"``.  The WMMA path is
    selected only when the output width, K alignment and total 16x16 tile grid
    stay in the measured small-N band and the grid does not require split-K.
    Any shape outside that band, or one whose plan would need split-K (no
    deterministic split-K GEMM owner is registered yet), keeps the rocBLAS
    fallback.
    """

    rows = int(rows)
    in_features = int(in_features)
    out_features = int(out_features)
    if rows <= 0 or in_features <= 0 or out_features <= 0:
        raise ValueError("rows, in_features and out_features must be positive")
    tile = SMALL_N_WMMA_TILE
    blocks = ((rows + tile - 1) // tile) * ((out_features + tile - 1) // tile)
    split_k = plan_split_k(
        blocks=blocks,
        k=in_features,
        compute_units=compute_units,
    )
    if out_features > SMALL_N_MAX_OUTPUTS:
        return Fp16ProjectionPlan("rocblas", split_k, "wide output")
    if in_features < SMALL_N_MIN_IN_FEATURES:
        return Fp16ProjectionPlan("rocblas", split_k, "short K")
    if in_features % tile != 0:
        return Fp16ProjectionPlan("rocblas", split_k, "K not WMMA-aligned")
    if blocks > SMALL_N_WMMA_MAX_BLOCKS:
        return Fp16ProjectionPlan("rocblas", split_k, "tile grid exceeds small-N cache band")
    if split_k.splits != 1:
        return Fp16ProjectionPlan("rocblas", split_k, "dense WMMA grid needs split-K")
    return Fp16ProjectionPlan("dense_wmma", split_k, "narrow output small-N")
