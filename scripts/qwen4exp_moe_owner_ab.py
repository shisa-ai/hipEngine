#!/usr/bin/env python3
"""Time the registered owners of a routed-MoE route against each other.

Two routes have more than one registered owner, and in both cases the owners have never
been measured against each other:

``gate-up`` (``moe_linear`` / ``prefill_rows_ge64_exact_grouped_q4_gate_up``):

* production default ``selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out``, one output
  column per lane, each lane reading its own weight row;
* strict default and production fallback
  ``selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out``, cooperative LDS
  metadata staging with the weight row reused across an expert's rows;
* ``selected_dual_wmma_prefill_compact_bf16_bf16_out``, the MX-1 F16-WMMA owner with no
  repair pass (the route a closed ``runner.q4_exact_grouped_gate`` selects, which the
  layer2 gate's ``f16_compact_gate_up`` candidate binds). MX-1's
  acceptance target is that this route come in at or below the production iu8-risk
  main kernel plus its repair; the main-kernel half of that comparison was never
  measured, which is what this arm adds. The repair half is not timed here - it is
  charged from the X-3 attribution (gate/up repair 595.921 ms at `code-p4096`).

``down`` (``moe_linear`` / ``prefill_rows_ge512_k640_exact_grouped_q5_1_down``):

* production default ``selected_grouped_prefill_pair2_row_publish_bf16_bf16_out``;
* strict default and production fallback
  ``selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out``;
* ``selected_wmma_iu8_risk_prefill_bf16_bf16_out``, the family the 2026-09-29 ED-1
  artifacts screened for LDS staging. ED-1 compared staged prototypes against this owner
  but never against the owner production actually selects for this shape.

This is a main-kernel timing comparison. It sets ``max_risks=0`` on wmma arms so the risk
queue is never written, matching ``qwen4exp_moe_main_kernel_cost.py``: it times the
arithmetic, not the risk bookkeeping, and it does not time a repair pass or engine work. It
makes no correctness claim and changes no default.

Each case is timed across random memory-placement groups (a pad is allocated before the
group's buffers), with the primary arm repeated for A/A calibration.  The report records
the A/A floor and applies the calibrated speed and fresh-confirmation keep rule from
``hipengine.benchmark.aa_calibration``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "_mkc", REPO / "scripts" / "qwen4exp_moe_main_kernel_cost.py"
)
_mkc = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mkc)

from hipengine.core.hip import get_hip_runtime  # noqa: E402
from hipengine.core.memory import (  # noqa: E402
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.benchmark.aa_calibration import (  # noqa: E402
    DEFAULT_CONFIRM_RUNS,
    DEFAULT_MIN_FLOOR,
    DEFAULT_PAD_MAX_BYTES,
    DEFAULT_PLACEMENTS,
    aa_floor,
    aa_floor_from_medians,
    calibrated_keep_rule,
    paired_aa_gains,
    random_placement_pad,
    speed_gain,
    speed_gate,
)

EXPERTS = _mkc.EXPERTS
HIDDEN = _mkc.HIDDEN
FFN = _mkc.FFN
QK_K = _mkc.QK_K
Q4_K_BLOCK_BYTES = _mkc.Q4_K_BLOCK_BYTES
WMMA_TILE_ROWS = _mkc.WMMA_TILE_ROWS

# Per-route geometry. Gate/up consumes the hidden state and produces two FFN-wide tensors;
# down consumes the FFN-width expert output and produces the hidden state.
ROUTES = {
    "gate-up": {
        "in_features": HIDDEN,
        "out_features": FFN,
        "dual": True,
        "quant": "gguf_q4_k",
        "row_bytes": (HIDDEN // QK_K) * Q4_K_BLOCK_BYTES,
        "owners": [
            "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out",
            "selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
            "selected_dual_wmma_prefill_compact_bf16_bf16_out",
            "gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out",
        ],
        # The iu8-risk owners are the same kernel at two template heights, so
        # each has to see a row map built at its own height or its launcher
        # rejects the grid (``wmma_total_rows % TILE_ROWS != 0``).  Timing them
        # against a shared map would compare a 16-tall kernel on a 32-padded row
        # space against a 32-tall one, which is the confound this field exists
        # to remove.
        "owner_tile_rows": {
            "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out": 16,
            "selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out": 32,
        },
    },
    "down": {
        "in_features": FFN,
        "out_features": HIDDEN,
        "dual": False,
        "quant": "gguf_q5_1",
        "row_bytes": (FFN // 32) * _mkc.Q5_1_BLOCK_BYTES,
        "owners": [
            "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out",
            "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
            "selected_wmma_iu8_risk_prefill_bf16_bf16_out",
            "selected_grouped_wmma_prefill_compact_bf16_bf16_out",
        ],
    },
}


def _down_launchers(gu: Any, dn: Any, route: dict[str, Any]) -> dict[str, Any]:
    """Bind the down-route owners. All share one Python signature."""

    def grouped(module: Any, name: str) -> Any:
        return getattr(module, f"qwen4_exp_q5_1_{name}")

    return {
        "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out": (
            lambda *a: grouped(dn, "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out")(*a)
        ),
        "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out": (
            lambda *a: grouped(
                dn, "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out"
            )(*a)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route", choices=sorted(ROUTES), default="gate-up")
    parser.add_argument("--repetitions", type=int, default=15)
    parser.add_argument("--rows", default="512,1024,4096,10240")
    parser.add_argument("--distribution", default="balanced,sparse")
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--tile-rows", type=int, default=WMMA_TILE_ROWS)
    parser.add_argument(
        "--aa-placements",
        type=int,
        default=DEFAULT_PLACEMENTS,
        help="random memory-placement groups for A/A calibration (minimum 3)",
    )
    parser.add_argument(
        "--pad-max-bytes",
        type=int,
        default=DEFAULT_PAD_MAX_BYTES,
        help="maximum random placement pad in bytes (0 disables pads)",
    )
    parser.add_argument(
        "--min-floor",
        type=float,
        default=DEFAULT_MIN_FLOOR,
        help="minimum multiplicative A/A noise floor",
    )
    parser.add_argument(
        "--aa-confirm-runs",
        type=int,
        default=DEFAULT_CONFIRM_RUNS,
        help="fresh placement runs required after the speed gate passes",
    )
    args = parser.parse_args()
    if args.aa_placements < 3:
        parser.error("--aa-placements must be at least 3 for the median-of-3 A/A gate")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if args.aa_confirm_runs < 3:
        parser.error("--aa-confirm-runs must be at least 3 for fresh confirmation")
    if args.pad_max_bytes < 0:
        parser.error("--pad-max-bytes must be non-negative")

    import numpy as np

    route = ROUTES[args.route]
    in_features = route["in_features"]
    out_features = route["out_features"]
    row_bytes = route["row_bytes"]
    weight_bytes = EXPERTS * out_features * row_bytes

    runtime = get_hip_runtime()

    from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_selected_prefill as gu
    from hipengine.kernels.hip_gfx1100.quant import qwen4_exp_q5_1 as dn

    t16mod = None
    t16_tiles = None
    if route["quant"] == "gguf_q4_k":
        gu.build_gguf_q4_k_selected_prefill(load=True)
        # T16 arm (2026-10-08): repack the synthesized raw weights into the
        # bit-lossless T16 layout and upload the tile buffers. The values are
        # memset patterns (the harness times the main kernel, not outputs),
        # but the layout is the exact production T16 repack.
        from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_t16_selected_prefill as t16mod
        from hipengine.quant.gguf_q4_k import repack_gguf_q4_k_tile16

        t16mod.build_gguf_q4_k_t16_selected_prefill(load=True)
        bytes_per_row = (route["in_features"] // 32) * 144
        raw_gate = np.full(
            (EXPERTS, route["out_features"], bytes_per_row), 0x3C, dtype=np.uint8
        )
        raw_up = np.full(
            (EXPERTS, route["out_features"], bytes_per_row), 0x5A, dtype=np.uint8
        )
        t16_tiles = (
            repack_gguf_q4_k_tile16(raw_gate).tiles,
            repack_gguf_q4_k_tile16(raw_up).tiles,
        )
    dn.build_qwen4_exp_q5_1(load=True)

    rows_list = [int(v) for v in args.rows.split(",") if v.strip()]
    distributions = [v for v in args.distribution.split(",") if v.strip()]
    case_specs = [
        (f"{distribution}-{rows}", distribution, rows)
        for distribution in distributions
        for rows in rows_list
    ]
    if not case_specs:
        parser.error("at least one rows/distribution case is required")
    max_rows = max(rows_list)
    max_padded = max_rows + args.tile_rows
    owner_tiles = route.get("owner_tile_rows", {})

    results: dict[str, Any] = {
        "schema": 1,
        "kind": "qwen4exp_moe_owner_ab",
        "performance_claim": False,
        "route": args.route,
        "quant": route["quant"],
        "owners": route["owners"],
        "question": (
            f"Among the registered owners of the {args.route} route, which is fastest on "
            "the main kernel at the real geometry, and is that comparison already archived?"
        ),
        "protocol": {
            "experts": EXPERTS,
            "in_features": in_features,
            "out_features": out_features,
            "row_bytes": row_bytes,
            "dual": route["dual"],
            "wmma_tile_rows": args.tile_rows,
            "repetitions": args.repetitions,
            "max_risks": 0,
            "timing": "median of per-launch HIP event pairs, 2 primed launches",
            "weights": (
                "synthesized at the real shapes and byte layout; the access pattern and "
                "byte counts are representative, the values are not"
            ),
            "scope": (
                "main kernel only; no risk queue writes, no repair pass, no packing, no "
                "engine work, no correctness claim"
            ),
            "aa_protocol": (
                "random placement pad before each group's buffers; A/A floor from "
                "primary placement medians plus paired primary repeats; candidate "
                "keep requires floor, run agreement and fresh placement confirmation"
            ),
            "aa_placements": args.aa_placements,
            "aa_pad_max_bytes": args.pad_max_bytes,
            "aa_min_floor": args.min_floor,
            "aa_confirm_runs": args.aa_confirm_runs,
        },
        "rows": {},
        "aa_calibration": {},
    }

    def allocate_buffers() -> dict[str, Any]:
        allocated = []

        def alloc(nbytes: int):
            buffer = malloc(nbytes, runtime=runtime)
            allocated.append(buffer)
            return buffer

        x = alloc(max_padded * in_features * 2)
        out_dual = alloc(max_padded * 2 * out_features * 2)
        out_a = alloc(max_rows * out_features * 2)
        out_b = alloc(max_rows * out_features * 2)
        w_a = alloc(weight_bytes)
        w_b = alloc(weight_bytes) if route["dual"] else None
        t16_gate = None
        t16_up = None
        if t16_tiles is not None:
            t16_gate = alloc(int(t16_tiles[0].nbytes))
            t16_up = alloc(int(t16_tiles[1].nbytes))
        for buffer, pattern in (
            (x, 0x2D),
            (out_dual, 0x00),
            (out_a, 0x00),
            (out_b, 0x00),
            (w_a, 0x3C),
        ):
            runtime.memset(buffer.ptr, pattern, min(int(buffer.nbytes), 64 << 20))
        if w_b is not None:
            runtime.memset(w_b.ptr, 0x5A, min(int(w_b.nbytes), 64 << 20))
        if t16_tiles is not None:
            for host, device in ((t16_tiles[0], t16_gate), (t16_tiles[1], t16_up)):
                copy_host_to_device(device, host_array_ptr(host), int(host.nbytes))
        return {
            "allocated": allocated,
            "x": x,
            "out_dual": out_dual,
            "out_a": out_a,
            "out_b": out_b,
            "w_a": w_a,
            "w_b": w_b,
            "t16_gate": t16_gate,
            "t16_up": t16_up,
        }

    def free_buffers(buffers: dict[str, Any]) -> None:
        for buffer in reversed(buffers["allocated"]):
            free(buffer, runtime=runtime)

    def build_case(rows: int, distribution: str, buffers: dict[str, Any]) -> dict[str, Any]:
        counts = _mkc._counts_for(rows, EXPERTS, distribution, seed=args.seed)
        if sum(counts) != rows:
            raise SystemExit("count synthesis failed")
        case_buffers = []

        # One row map *and device copy* per distinct owner height, so a
        # height-specific owner is never timed against another height's padding.
        def build(height: int):
            compact, padded, tile_expert, padded_rows = _mkc._maps(counts, height)
            devices = []
            for values in (compact, padded, tile_expert or [0]):
                host = np.asarray(values, dtype=np.int64)
                device = malloc(max(8, host.nbytes), runtime=runtime)
                case_buffers.append(device)
                copy_host_to_device(device, host_array_ptr(host), host.nbytes)
                devices.append(device)
            return (*devices, padded_rows)

        maps_by_tile = {args.tile_rows: build(args.tile_rows)}
        for height in sorted(set(owner_tiles.values())):
            if height not in maps_by_tile:
                maps_by_tile[height] = build(height)

        risk_count = malloc(4, runtime=runtime)
        risk_indices = malloc(4, runtime=runtime)
        case_buffers.extend((risk_count, risk_indices))
        runtime.memset(risk_count.ptr, 0, 4)

        x = buffers["x"]
        out_dual = buffers["out_dual"]
        out_a = buffers["out_a"]
        out_b = buffers["out_b"]
        w_a = buffers["w_a"]
        w_b = buffers["w_b"]
        t16_gate = buffers["t16_gate"]
        t16_up = buffers["t16_up"]

        if route["quant"] == "gguf_q4_k":

            def t16_compact32() -> None:
                compact_dev, padded_dev, tile_dev, padded_rows = maps_by_tile[
                    owner_tiles.get(
                        "gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out",
                        args.tile_rows,
                    )
                ]
                t16mod.gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, padded_dev.ptr, tile_dev.ptr,
                    t16_gate.ptr, t16_up.ptr, out_dual.ptr,
                    rows, in_features, out_features, out_features, EXPERTS, padded_rows,
                )

            def wmma() -> None:
                compact_dev, padded_dev, tile_dev, padded_rows = maps_by_tile[
                    owner_tiles.get(
                        "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out",
                        args.tile_rows,
                    )
                ]
                gu.gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, padded_dev.ptr, tile_dev.ptr,
                    w_a.ptr, w_b.ptr, out_dual.ptr,
                    risk_count.ptr, risk_indices.ptr, 0, _mkc.RISK_MULTIPLIER,
                    rows, in_features, out_features, out_features, EXPERTS, padded_rows,
                )

            def j32() -> None:
                compact_dev, padded_dev, tile_dev, padded_rows = maps_by_tile[
                    owner_tiles["selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out"]
                ]
                gu.gguf_q4_k_selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, padded_dev.ptr, tile_dev.ptr,
                    w_a.ptr, w_b.ptr, out_dual.ptr,
                    risk_count.ptr, risk_indices.ptr, 0, _mkc.RISK_MULTIPLIER,
                    rows, in_features, out_features, out_features, EXPERTS, padded_rows,
                )

            def grouped() -> None:
                compact_dev = maps_by_tile[args.tile_rows][0]
                gu.gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, w_a.ptr, w_b.ptr,
                    out_a.ptr, out_b.ptr, rows, EXPERTS, in_features, out_features,
                )

            def f16_compact() -> None:
                compact_dev, padded_dev, tile_dev, padded_rows = maps_by_tile[args.tile_rows]
                gu.gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, padded_dev.ptr, tile_dev.ptr,
                    w_a.ptr, w_b.ptr, out_dual.ptr,
                    rows, in_features, out_features, out_features, EXPERTS, padded_rows,
                    tile_m=64 if rows >= 512 else 16, tile_n=16,
                )

            arms = {
                "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out": wmma,
                "selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out": j32,
                "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out": grouped,
                "selected_dual_wmma_prefill_compact_bf16_bf16_out": f16_compact,
                "gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out": t16_compact32,
            }
            primary = "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out"
        else:

            def pair2() -> None:
                compact_dev = maps_by_tile[args.tile_rows][0]
                dn.qwen4_exp_q5_1_selected_grouped_prefill_pair2_row_publish_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, w_a.ptr, out_a.ptr,
                    rows, EXPERTS, in_features, out_features,
                )

            def compact8() -> None:
                compact_dev = maps_by_tile[args.tile_rows][0]
                dn.qwen4_exp_q5_1_selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, w_a.ptr, out_a.ptr,
                    rows, EXPERTS, in_features, out_features,
                )

            def wmma_down() -> None:
                compact_dev, padded_dev, tile_dev, padded_rows = maps_by_tile[args.tile_rows]
                dn.qwen4_exp_q5_1_selected_wmma_iu8_risk_prefill_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, padded_dev.ptr, tile_dev.ptr,
                    w_a.ptr, out_a.ptr,
                    risk_count.ptr, risk_indices.ptr, 0, _mkc.RISK_MULTIPLIER,
                    rows, in_features, out_features, EXPERTS, padded_rows,
                )

            def f16_compact_down() -> None:
                compact_dev, padded_dev, tile_dev, padded_rows = maps_by_tile[args.tile_rows]
                # Note the argument order differs from the iu8-risk arm above: this
                # owner takes (compact_rows, num_experts, in_features, out_features,
                # wmma_total_rows), matching qwen4_exp_runner.py:4874.
                dn.qwen4_exp_q5_1_selected_grouped_wmma_prefill_compact_bf16_bf16_out(
                    x.ptr, compact_dev.ptr, padded_dev.ptr, tile_dev.ptr,
                    w_a.ptr, out_a.ptr,
                    rows, EXPERTS, in_features, out_features, padded_rows,
                )

            arms = {
                "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out": pair2,
                "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out": compact8,
                "selected_wmma_iu8_risk_prefill_bf16_bf16_out": wmma_down,
                "selected_grouped_wmma_prefill_compact_bf16_bf16_out": f16_compact_down,
            }
            primary = "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out"

        # The reported padding belongs to the primary arm's own tile height. The
        # 8544227b7 refactor moved the map build into ``build()`` and dropped the
        # ``measure``-scope binding, so this is recomputed from the primary arm's
        # map rather than read from a closure-local name.
        padded_rows = maps_by_tile[owner_tiles.get(primary, args.tile_rows)][3]
        return {
            "arms": arms,
            "primary": primary,
            "padded_rows": padded_rows,
            "counts": counts,
            "case_buffers": case_buffers,
        }

    def free_case(case: dict[str, Any]) -> None:
        for buffer in reversed(case["case_buffers"]):
            free(buffer, runtime=runtime)

    def time_case(
        case: dict[str, Any],
        *,
        owner_names: set[str] | None,
        repetitions: int,
        repeat_primary: bool,
    ) -> dict[str, Any]:
        arms = case["arms"]
        primary = case["primary"]
        order = [
            name for name in route["owners"]
            if name in arms and (owner_names is None or name in owner_names)
        ]
        if primary not in order:
            raise RuntimeError("primary arm must be timed in every case")
        medians = {
            name: _mkc._time_launch(arms[name], runtime, repetitions)
            for name in order
        }
        repeat_ms = None
        if repeat_primary:
            repeat_ms = _mkc._time_launch(arms[primary], runtime, repetitions)
        return {"medians": medians, "primary_repeat_ms": repeat_ms, "order": order}

    def run_placement(
        placement_index: int,
        specs: list[tuple[str, str, int]],
        *,
        owner_names: set[str] | None = None,
        repeat_primary: bool = True,
    ) -> dict[str, Any]:
        with random_placement_pad(
            runtime,
            index=placement_index,
            seed=args.seed,
            max_bytes=args.pad_max_bytes,
        ) as pad:
            buffers = allocate_buffers()
            try:
                records = {}
                for key, distribution, rows in specs:
                    case = build_case(rows, distribution, buffers)
                    try:
                        timed = time_case(
                            case,
                            owner_names=owner_names,
                            repetitions=args.repetitions,
                            repeat_primary=repeat_primary,
                        )
                        timed.update(
                            {
                                "distribution": distribution,
                                "rows": rows,
                                "padded_rows": case["padded_rows"],
                                "counts": case["counts"],
                                "placement_pad_bytes": pad.nbytes,
                            }
                        )
                        records[key] = timed
                    finally:
                        free_case(case)
                return records
            finally:
                free_buffers(buffers)

    placement_results = []
    for placement_index in range(args.aa_placements):
        print(
            f"  placement {placement_index + 1}/{args.aa_placements} ...",
            flush=True,
        )
        placement_results.append(run_placement(placement_index, case_specs))

    primary = route["owners"][0]
    fresh_placement_index = {"value": args.aa_placements}

    def fresh_case_gains(
        key: str,
        distribution: str,
        rows: int,
        owner: str,
        count: int,
    ) -> list[float]:
        gains = []
        for _ in range(count):
            index = fresh_placement_index["value"]
            fresh_placement_index["value"] += 1
            record = run_placement(
                index,
                [(key, distribution, rows)],
                owner_names={primary, owner},
                repeat_primary=False,
            )[key]
            gains.append(
                speed_gain(record["medians"][primary], record["medians"][owner])
            )
        return gains

    for key, distribution, rows in case_specs:
        case_records = [placement[key] for placement in placement_results]
        order = [name for name in route["owners"] if name in case_records[0]["medians"]]
        placement_medians = {
            owner: [record["medians"][owner] for record in case_records]
            for owner in order
        }
        medians_ms = {
            owner: statistics.median(values)
            for owner, values in placement_medians.items()
        }
        primary_times = placement_medians[primary]
        repeat_times = [record["primary_repeat_ms"] for record in case_records]
        placement_floor = aa_floor_from_medians(
            primary_times, min_floor=args.min_floor
        )
        paired_gains = paired_aa_gains(primary_times, repeat_times)
        combined_floor = aa_floor(
            placement_floor["aa_gains"] + paired_gains, min_floor=args.min_floor
        )
        floor = combined_floor["floor"]
        repeat_drift_pct = statistics.median(
            [
                100.0 * (repeat - primary_time) / primary_time
                for primary_time, repeat in zip(primary_times, repeat_times)
            ]
        )
        aa_report = {
            "placements": len(case_records),
            "pad_max_bytes": args.pad_max_bytes,
            "min_floor": args.min_floor,
            "primary": primary,
            "placement_medians_ms": {
                owner: [round(value, 6) for value in values]
                for owner, values in placement_medians.items()
            },
            "placement_gains": [round(value, 6) for value in placement_floor["aa_gains"]],
            "paired_gains": [round(value, 6) for value in paired_gains],
            "placement_worst_abs_deviation": round(
                placement_floor["worst_abs_deviation"], 6
            ),
            "paired_worst_abs_deviation": round(
                max(abs(value - 1.0) for value in paired_gains), 6
            ),
            "worst_abs_deviation": round(
                combined_floor["worst_abs_deviation"], 6
            ),
            "floor": round(floor, 6),
            "primary_repeat_drift_pct": round(repeat_drift_pct, 4),
            "placement_pad_bytes": [
                record["placement_pad_bytes"] for record in case_records
            ],
        }
        results["aa_calibration"][key] = aa_report

        primary_ms = medians_ms[primary]
        keep_verdicts: dict[str, Any] = {}
        for owner in order:
            if owner == primary:
                continue
            gains = [
                speed_gain(primary_time, owner_time)
                for primary_time, owner_time in zip(
                    primary_times, placement_medians[owner]
                )
            ]
            speed_result = speed_gate(gains, floor=floor)
            if speed_result["status"] == "needs_extra_runs":
                gains.extend(
                    fresh_case_gains(
                        key,
                        distribution,
                        rows,
                        owner,
                        max(0, speed_result["max_runs"] - len(gains)),
                    )
                )
                speed_result = speed_gate(gains, floor=floor)
            if speed_result["status"] == "pass":
                confirmation = fresh_case_gains(
                    key, distribution, rows, owner, args.aa_confirm_runs
                )
                verdict = calibrated_keep_rule(
                    gains, floor=floor, confirmation_gains=confirmation
                )
            else:
                verdict = calibrated_keep_rule(gains, floor=floor)
            verdict["speed_gains"] = [round(value, 6) for value in gains]
            keep_verdicts[owner] = verdict

        record = {
            "distribution": distribution,
            "rows": rows,
            "padded_rows": case_records[0]["padded_rows"],
            "active_experts": sum(1 for count in case_records[0]["counts"] if count),
            "max_expert_rows": max(case_records[0]["counts"]),
            "medians_ms": {
                **{owner: round(value, 4) for owner, value in medians_ms.items()},
                f"{primary}__repeated_last": round(
                    statistics.median(repeat_times), 4
                ),
            },
            "vs_primary_pct": {
                owner: round(100.0 * (value - primary_ms) / primary_ms, 4)
                for owner, value in medians_ms.items()
                if owner != primary
            },
            "primary_repeat_drift_pct": round(repeat_drift_pct, 4),
            "aa_floor": round(floor, 6),
            "keep_verdicts": keep_verdicts,
        }
        results["rows"][key] = record
        print(f"  {key} ... aa_floor={floor:.4%}", flush=True)

    others = [owner for owner in route["owners"] if owner != primary]
    summary: dict[str, Any] = {
        "cases": len(results["rows"]),
        "primary": primary,
        "max_abs_repeat_drift_pct": round(
            max(abs(r["primary_repeat_drift_pct"]) for r in results["rows"].values()), 4
        ),
        "max_aa_floor": round(
            max(r["aa_floor"] for r in results["rows"].values()), 6
        ),
        "reading": (
            "vs_primary_pct is positive when that owner is SLOWER than the primary owner; "
            "keep_verdicts apply the A/A-calibrated speed and fresh-confirmation gates"
        ),
    }
    for other in others:
        deltas = [r["vs_primary_pct"][other] for r in results["rows"].values()]
        verdicts = [
            r["keep_verdicts"][other]["decision"] for r in results["rows"].values()
        ]
        summary[other] = {
            "slower_cases": sum(1 for delta in deltas if delta > 0),
            "faster_cases": sum(1 for delta in deltas if delta < 0),
            "median_pct": round(statistics.median(deltas), 4),
            "min_pct": round(min(deltas), 4),
            "max_pct": round(max(deltas), 4),
            "keep_decisions": {
                decision: verdicts.count(decision)
                for decision in sorted(set(verdicts))
            },
        }
    results["summary"] = summary

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print()
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
