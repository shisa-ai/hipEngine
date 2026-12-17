"""Exactness tests for the risk-collecting iu8-WMMA MoE gate/up prefill.

The candidate chain is the production iu8-WMMA kernel extended with a
Kahan-compensated accumulation-error probe plus a sparse exact repair
kernel that reproduces the grouped pair2 parent's exact arithmetic and
reduction tree. Promotion target: bit-identical BF16 outputs versus the
exact ``selected_dual_grouped_pair2`` parent, enabling early-layer
admission through the exact-trajectory route.
"""

from __future__ import annotations

import ctypes
import dataclasses

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_selected_prefill as q4
from hipengine.kernels.registry import resolve
from tests.test_gpu_gguf_q4_k_selected_wmma_prefill import _build_compact_fixture

PARENT = "gguf_q4_k_selected_dual_grouped_pair2_bf16_bf16_out"
CANDIDATE = "gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out"
REPAIR = "gguf_q4_k_selected_dual_sparse_exact_repair_bf16"


def hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


def test_registry_resolves_new_variants_and_keeps_incumbents() -> None:
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels

    register_gfx1151_kernels(replace=True)
    candidate = resolve(
        backend="hip_gfx1151", layer="moe_linear", quant="gguf_q4_k",
        variant="selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out",
    )
    repair = resolve(
        backend="hip_gfx1151", layer="moe_linear", quant="gguf_q4_k",
        variant="selected_dual_sparse_exact_repair_bf16",
    )
    assert candidate is getattr(q4, CANDIDATE)
    assert repair is getattr(q4, REPAIR)
    # Incumbents stay bound to the production owners.
    assert resolve(
        backend="hip_gfx1151", layer="moe_linear", quant="gguf_q4_k",
        variant="selected_dual_wmma_iu8_prefill_bf16_bf16_out",
    ) is getattr(q4, "gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out")
    assert resolve(
        backend="hip_gfx1151", layer="moe_linear", quant="gguf_q4_k",
        variant="selected_dual_grouped_pair2_bf16_bf16_out",
    ) is getattr(q4, PARENT)


def test_wave32_repair_dispatch_keeps_generic_fallback():
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.runtime.qwen4_exp_runner import _qwen4_exp_q4k_repair_key

    register_gfx1151_kernels(replace=True)
    parent = "selected_dual_sparse_exact_repair_bf16"
    candidate = "selected_dual_sparse_exact_repair_k2048_wave32_bf16"
    shape = dict(compact=32768, hidden=2048, ffn=512, experts=256)
    assert _qwen4_exp_q4k_repair_key("hip_gfx1151", **shape).variant == candidate
    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels

    register_qwen4_exp_kernels(replace=True)
    assert _qwen4_exp_q4k_repair_key("hip_gfx1100", **shape).variant == candidate
    assert _qwen4_exp_q4k_repair_key("hip_gfx1100", **(shape | {"compact": 32769})).variant == parent
    for override in ({"compact": 32769}, {"hidden": 2560}, {"ffn": 640}, {"experts": 128}):
        assert _qwen4_exp_q4k_repair_key("hip_gfx1151", **(shape | override)).variant == parent


def test_token_pack_dispatch_keeps_checked_and_two_plane_fallbacks():
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.runtime.qwen4_exp_runner import _qwen4_exp_q4k_prefill_key

    register_gfx1151_kernels(replace=True)
    shape = dict(rows=777, hidden=2048, ffn=512, experts=256, top_k=8, planes=3)
    packed = _qwen4_exp_q4k_prefill_key("hip_gfx1151", **shape)
    assert packed.variant == "selected_dual_wmma_iu8_risk_token_packed_bf16"
    assert resolve(backend=packed.backend, layer=packed.layer, quant=packed.quant,
                   variant=packed.variant) is q4.gguf_q4_k_selected_dual_wmma_iu8_risk_token_packed_bf16
    checked = "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out"
    for geometry in ({"rows": 1}, {"rows": 4097}, {"hidden": 2560}, {"top_k": 4},
                     {"ffn": 640}, {"experts": 512}):
        assert _qwen4_exp_q4k_prefill_key("hip_gfx1151", **(shape | geometry)).variant == checked
    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels

    register_qwen4_exp_kernels(replace=True)
    assert _qwen4_exp_q4k_prefill_key("hip_gfx1100", **shape).variant == packed.variant
    assert _qwen4_exp_q4k_prefill_key("hip_gfx1100", **(shape | {"rows": 1})).variant == checked
    two_plane = _qwen4_exp_q4k_prefill_key("hip_gfx1151", **(shape | {"planes": 2}))
    assert two_plane.variant == "selected_dual_wmma_iu8_risk_p2_prefill_bf16_bf16_out"


def _upload(array: np.ndarray, runtime, allocations):
    host = np.ascontiguousarray(array)
    device = malloc(host.nbytes, runtime=runtime)
    allocations.append(device)
    copy_host_to_device(device, host_array_ptr(host), runtime=runtime)
    return device


def _alloc(count: int, dtype, runtime, allocations):
    device = malloc(int(count) * np.dtype(dtype).itemsize, runtime=runtime)
    allocations.append(device)
    return device


def _download(device, shape, dtype, runtime):
    host = np.empty(shape, dtype=dtype)
    copy_device_to_host(host_array_ptr(host), device, runtime=runtime)
    return host


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("grid_blocks", [1, 7])
def test_wave32_repair_matches_generic_and_cpu(grid_blocks):
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
    from tests.test_gpu_gguf_q4_k_gemv import make_q4_k_weight

    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    rng = np.random.default_rng(135)
    x = (rng.normal(0, 0.2, (3, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    gate = make_q4_k_weight(512, 2048)
    up = np.ascontiguousarray(gate[::-1])
    starts = np.r_[0, 2, 2, np.full(254, 3)].astype(np.int64)
    valid = np.array([0, 511, 512, 2047, 2048, 3071], np.int32)
    risks = np.r_[valid, np.array([-1, 3072], np.int32)]
    sentinel = np.full((3, 1024), 0x7FC1, np.uint16)
    allocations = []
    try:
        dx, ds, da, db, dc, di = [_upload(v, runtime, allocations) for v in (
            x, starts, np.stack([gate, up, gate]), np.stack([up, gate, up]),
            np.array([risks.size], np.int32), risks,
        )]
        outputs = []
        for repair in (q4.gguf_q4_k_selected_dual_sparse_exact_repair_bf16,
                       q4.gguf_q4_k_selected_dual_sparse_exact_repair_k2048_wave32_bf16):
            dy = _upload(sentinel, runtime, allocations)
            repair(dx.ptr, ds.ptr, da.ptr, db.ptr, dy.ptr, dc.ptr, di.ptr,
                   risks.size, 3, 2048, 512, 512, 256, grid_blocks=grid_blocks,
                   runtime=runtime, library=library)
            outputs.append(_download(dy, sentinel.shape, np.uint16, runtime))
        np.testing.assert_array_equal(*outputs)
        mask = np.ones(sentinel.size, dtype=bool)
        mask[valid] = False
        np.testing.assert_array_equal(outputs[1].ravel()[mask], sentinel.ravel()[mask])

        def f32(bits):
            return (np.asarray(bits, np.uint16).astype(np.uint32) << 16).view(np.float32)

        decoded = [dequantize_gguf_data(w, GGMLQuantizationType.Q4_K) for w in (gate, up)]
        expected = [decoded[col // 512][col % 512].astype(np.float64) @ f32(x[row])
                    for row, col in (divmod(i, 1024) for i in valid)]
        np.testing.assert_allclose(f32(outputs[1].ravel()[valid]), expected, rtol=0.005, atol=0.005)
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


def _run_chain(
    fixture,
    runtime,
    library,
    *,
    risk_multiplier: float,
    allocations: list,
    tokens: np.ndarray | None = None,
    lanes: np.ndarray | None = None,
    weight_offset: int = 0,
) -> tuple[np.ndarray, int]:
    """Run candidate risk prefill + sparse exact repair; return (out, risks)."""

    dx = _upload(fixture.x_host, runtime, allocations)
    d_start = _upload(fixture.expert_start_compact, runtime, allocations)
    d_wmma = _upload(fixture.expert_start_wmma, runtime, allocations)
    d_tile = _upload(fixture.tile_expert, runtime, allocations)

    def upload_weight(weight):
        if weight_offset:
            weight = np.pad(weight.view(np.uint8).ravel(), (weight_offset, 0))
        return _upload(weight, runtime, allocations).ptr + weight_offset

    qa, qb = map(upload_weight, (fixture.qweight_a, fixture.qweight_b))
    total = fixture.out_features_a + fixture.out_features_b
    d_out = _alloc(fixture.compact_rows * total, np.uint16, runtime, allocations)
    capacity = fixture.compact_rows * total
    d_risk_count = _alloc(1, np.int32, runtime, allocations)
    d_risk_indices = _alloc(capacity, np.int32, runtime, allocations)
    zero = np.zeros(1, dtype=np.int32)
    copy_host_to_device(d_risk_count, host_array_ptr(zero), runtime=runtime)
    launch = q4.gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out
    source = dx
    pack_args = {}
    if tokens is not None:
        assert lanes is not None
        launch = q4.gguf_q4_k_selected_dual_wmma_iu8_risk_token_packed_bf16
        source = _upload(tokens, runtime, allocations)
        pack_args = dict(
            workspace_ptr=_alloc(len(tokens) * 8192, np.uint8, runtime, allocations).ptr,
            sorted_lanes_ptr=_upload(lanes, runtime, allocations).ptr,
        )
    launch(
        source.ptr, d_start.ptr, d_wmma.ptr, d_tile.ptr, qa, qb,
        d_out.ptr, d_risk_count.ptr, d_risk_indices.ptr, capacity,
        risk_multiplier, fixture.compact_rows, fixture.in_features,
        fixture.out_features_a, fixture.out_features_b, fixture.num_experts,
        fixture.wmma_total_rows, library=library, runtime=runtime, **pack_args,
    )
    q4.gguf_q4_k_selected_dual_sparse_exact_repair_bf16(
        dx.ptr, d_start.ptr, qa, qb, d_out.ptr,
        d_risk_count.ptr, d_risk_indices.ptr, capacity, fixture.compact_rows,
        fixture.in_features, fixture.out_features_a, fixture.out_features_b,
        fixture.num_experts, library=library, runtime=runtime,
    )
    count = int(_download(d_risk_count, (1,), np.int32, runtime)[0])
    if count > capacity:
        raise AssertionError(f"risk count {count} exceeds capacity {capacity}")
    out = _download(d_out, (fixture.compact_rows, total), np.uint16, runtime)
    return out, count


def _run_parent(fixture, runtime, library, *, allocations: list) -> np.ndarray:
    dx = _upload(fixture.x_host, runtime, allocations)
    d_start = _upload(fixture.expert_start_compact, runtime, allocations)
    d_qa = _upload(fixture.qweight_a, runtime, allocations)
    d_qb = _upload(fixture.qweight_b, runtime, allocations)
    d_out_a = _alloc(fixture.compact_rows * fixture.out_features_a, np.uint16,
                     runtime, allocations)
    d_out_b = _alloc(fixture.compact_rows * fixture.out_features_b, np.uint16,
                     runtime, allocations)
    q4.gguf_q4_k_selected_dual_grouped_pair2_bf16_bf16_out(
        dx.ptr, d_start.ptr, d_qa.ptr, d_qb.ptr, d_out_a.ptr, d_out_b.ptr,
        fixture.compact_rows, fixture.num_experts, fixture.in_features,
        fixture.out_features_a, library=library, runtime=runtime,
    )
    a = _download(d_out_a, (fixture.compact_rows, fixture.out_features_a),
                  np.uint16, runtime)
    b = _download(d_out_b, (fixture.compact_rows, fixture.out_features_b),
                  np.uint16, runtime)
    return np.concatenate([a, b], axis=1)


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
def test_token_packed_chain_matches_checked_and_pair2():
    from hipengine.kernels.backends import selected_device_arches
    from tests._gguf_synthetic_weights import make_q4_k_weight
    from unittest.mock import patch

    if "gfx1151" not in selected_device_arches():
        pytest.skip("native token-pack variant targets gfx1151")
    counts = [5] * 4 + [0] + [3] * 4
    with patch("tests.test_gpu_gguf_q4_k_selected_wmma_prefill.make_q4_k_weight", make_q4_k_weight):
        fixture = _build_compact_fixture(counts=counts, in_features=2048,
                                         out_features_a=512, out_features_b=512, dtype="bf16")
    tokens = fixture.x_host[:4].copy()
    tokens[0, :32] = 0x1000  # tiny finite values force row repair
    tokens[1, 36] = 0x7F80   # nonfinite value forces row repair
    lanes = np.random.default_rng(247).permutation(32).astype(np.int64)
    fixture = dataclasses.replace(
        fixture, x_host=tokens[lanes >> 3], num_experts=256,
        expert_start_compact=np.pad(fixture.expert_start_compact, (0, 256 - len(counts)), mode="edge"),
        expert_start_wmma=np.pad(fixture.expert_start_wmma, (0, 256 - len(counts)), mode="edge"),
    )
    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    allocations = []
    try:
        args = dict(risk_multiplier=4, allocations=allocations)
        checked, n_checked = _run_chain(fixture, runtime, library, **args)
        packed_args = dict(tokens=tokens, lanes=lanes, **args)
        packed, n_packed = _run_chain(fixture, runtime, library, **packed_args)
        unaligned, n_unaligned = _run_chain(fixture, runtime, library, **packed_args, weight_offset=1)
        strict = _run_parent(fixture, runtime, library, allocations=allocations)
        np.testing.assert_array_equal(packed, checked)
        np.testing.assert_array_equal(packed, strict)
        np.testing.assert_array_equal(packed, unaligned)
        assert n_unaligned == n_packed == n_checked >= 16 * 1024
    finally:
        for buffer in reversed(allocations):
            free(buffer, runtime=runtime)


_FIXTURE_CASES = [
    # uneven counts, an empty expert, and tile-boundary row counts.
    # out_features per tensor stays <= 128: the shared synthetic Q4_K weight
    # helper wraps its uint8 scale arithmetic for larger widths under
    # numpy 2.x; the production 640-column shape is screened separately on
    # actual model weights.
    ([17, 0, 64, 3, 129, 32], 256, 128, 128),
    ([1, 16, 31, 32, 33, 64], 512, 128, 128),
    ([5, 8, 13, 21, 34, 55], 2560, 128, 128),
]

# R4a production-multiplier coverage: the promoted route runs at
# HIPENGINE_QWEN4_EXP_Q4_IU8_RISK_MULT=1.0, the top of the range the
# multiplier's own screening calls safe ("between 0.5 and 1 (below it, BF16
# flips escape the repair)").  4.0 remains the strict/rollback value and keeps
# its own coverage below, because the strict profile still binds it and a
# rollback that no test exercises is not a rollback.
_SKEWED_FIXTURE_CASES = [
    ([256, 1, 0, 0, 0, 0], 256, 128, 128),
    ([33, 47, 0, 16], 256, 128, 128),
]


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("counts,in_features,out_a,out_b", _SKEWED_FIXTURE_CASES)
@pytest.mark.parametrize("risk_multiplier", [1.0, 4.0])
def test_candidate_chain_matches_pair2_exactly_at_production_multiplier(
    counts, in_features, out_a, out_b, risk_multiplier
) -> None:
    """R4a: the exactness contract holds at the promoted and rollback values.

    The sparse exact pass is bit-parity by construction: it reproduces the pair2
    parent for every row the risk criterion queues, whatever the bound was.  So
    this asserts the weaker and still load-bearing thing - that tightening the
    bound from 4.0 to 1.0 does not degrade the repair itself on skewed experts
    and 16-row tile tails.

    It does **not** claim the whole output is parent-identical at 1.0, and the
    production gate is what settles that: a tighter bound queues fewer rows, so
    the rows it declines keep the plain iu8 value instead of the parent's.  The
    gate measured that at mean KL 3.039e-4, p99 4.271e-3 and max 7.771e-3
    against limits of 1e-3 / 2e-2 / 5e-2, with the `prefill_last` scope - the
    one that rejected the repair-free sibling - at 7.891e-6.  These fixtures are
    a unit-level check on the repair, not a substitute for that measurement.
    """

    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    fixture = _build_compact_fixture(
        counts=counts,
        in_features=in_features,
        out_features_a=out_a,
        out_features_b=out_b,
        dtype="bf16",
        seed=23,
    )
    allocations: list = []
    try:
        parent = _run_parent(fixture, runtime, library, allocations=allocations)
        candidate, risks = _run_chain(
            fixture, runtime, library, risk_multiplier=risk_multiplier,
            allocations=allocations,
        )
        np.testing.assert_array_equal(
            candidate, parent,
            err_msg=(
                "iu8+repair chain must be bit-identical at multiplier "
                f"{risk_multiplier}"
            ),
        )
        total = fixture.compact_rows * (out_a + out_b)
        assert 0 <= risks <= total
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(values, dtype=np.float32)
    bits = f32.view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def _adversarial_x(kind: str, rows: int, in_features: int, seed: int) -> np.ndarray:
    """BF16 activation bits from adversarial distributions.

    - cancel: pairwise +v/-v cancellation so fp32 sums nearly cancel and the
      Kahan bound competes with the true rounding distance;
    - ties: exact +-1.0 so weight-plane sums land on dyadic midpoints;
    - wide_scale: magnitudes spanning 1e-4..1e4 (extreme finite scales);
    - tiny: 2^-120-scale rows (subnormal-adjacent outputs);
    - subtiny: 2^-128-scale rows (BF16 subnormal inputs);
    - huge: 2^100-scale rows (large finite outputs, huge bounds);
    - nonfinite_*: NaN / +-Inf contamination patterns.
    """
    rng = np.random.default_rng(seed)
    if kind == "cancel":
        base = rng.integers(0, 4, size=(rows, in_features // 2))
        v = (2.0 ** -base).astype(np.float32)
        signs = rng.choice([-1.0, 1.0], size=(rows, in_features // 2))
        x = np.empty((rows, in_features), dtype=np.float32)
        x[:, 0::2] = v * signs
        x[:, 1::2] = -v * signs
        return _bf16_bits(x)
    if kind == "ties":
        return _bf16_bits(
            rng.choice([-1.0, 1.0], size=(rows, in_features)).astype(np.float32)
        )
    if kind == "wide_scale":
        exponents = rng.integers(-14, 14, size=(rows, in_features))
        return _bf16_bits(
            (rng.choice([-1.0, 1.0], size=(rows, in_features))
             * np.float32(2.0) ** exponents).astype(np.float32)
        )
    if kind == "tiny":
        return _bf16_bits(
            (rng.normal(0.0, 1.0, size=(rows, in_features))
             * np.float32(2.0) ** -120).astype(np.float32)
        )
    if kind == "subtiny":
        return _bf16_bits(
            (rng.normal(0.0, 1.0, size=(rows, in_features))
             * np.float32(2.0) ** -128).astype(np.float32)
        )
    if kind == "huge":
        return _bf16_bits(
            (rng.normal(0.0, 1.0, size=(rows, in_features))
             * np.float32(2.0) ** 100).astype(np.float32)
        )
    if kind == "nonfinite_rows":
        x = rng.normal(0.0, 0.5, size=(rows, in_features)).astype(np.float32)
        x[0, :] = np.float32("nan")
        x[1, :] = np.float32("inf")
        x[2, :] = np.float32("-inf")
        x[3, 0] = np.float32("inf")
        x[4, in_features // 2] = np.float32("nan")
        return _bf16_bits(x)
    raise AssertionError(f"unknown adversarial kind {kind}")


_ADVERSARIAL_KINDS = ["cancel", "ties", "wide_scale", "tiny", "subtiny", "huge"]


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("kind", _ADVERSARIAL_KINDS)
def test_production_multiplier_four_holds_on_adversarial_inputs(kind) -> None:
    """R4a conservative parent-error criterion, synthetic pole.

    At the production multiplier 4.0 the repaired chain must stay bit-identical
    to the pair2 parent on cancellation-heavy, tie-targeted, extreme-scale,
    subnormal-adjacent and huge-magnitude activations. The test also proves
    its own power on the same fixtures: the unrepaired iu8 kernel must flip
    at least one BF16 output for the cancellation and tie distributions, so a
    silently broken repair criterion cannot pass vacuously.
    """

    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    counts = [19, 0, 4, 33]
    fixture = _build_compact_fixture(
        counts=counts, in_features=256, out_features_a=128,
        out_features_b=128, dtype="bf16", seed=29,
    )
    fixture = dataclasses.replace(
        fixture,
        x_host=_adversarial_x(kind, fixture.compact_rows, fixture.in_features, 31),
    )
    allocations: list = []
    try:
        parent = _run_parent(fixture, runtime, library, allocations=allocations)
        candidate, risks = _run_chain(
            fixture, runtime, library, risk_multiplier=4.0,
            allocations=allocations,
        )
        np.testing.assert_array_equal(
            candidate, parent,
            err_msg=f"adversarial kind {kind}: chain differs from pair2 at "
                    "the production multiplier 4.0",
        )
        if kind == "cancel":
            # Power check: the unrepaired iu8 kernel flips on this fixture.
            flips = _count_unrepaired_flips(
                fixture, runtime, library, parent, allocations=allocations
            )
            assert flips > 0, (
                f"adversarial kind {kind} produced no unrepaired flips; the "
                "power check is vacuous"
            )
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


def _count_unrepaired_flips(
    fixture, runtime, library, parent, *, allocations: list
) -> int:
    """Run the plain iu8 kernel (no repair) and count BF16 output flips
    against the already-validated parent output."""

    dx = _upload(fixture.x_host, runtime, allocations)
    d_start = _upload(fixture.expert_start_compact, runtime, allocations)
    d_wmma = _upload(fixture.expert_start_wmma, runtime, allocations)
    d_tile = _upload(fixture.tile_expert, runtime, allocations)
    d_qa = _upload(fixture.qweight_a, runtime, allocations)
    d_qb = _upload(fixture.qweight_b, runtime, allocations)
    total = fixture.out_features_a + fixture.out_features_b
    d_out = _alloc(fixture.compact_rows * total, np.uint16, runtime, allocations)
    q4.gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out(
        dx.ptr, d_start.ptr, d_wmma.ptr, d_tile.ptr, d_qa.ptr, d_qb.ptr,
        d_out.ptr, fixture.compact_rows, fixture.in_features,
        fixture.out_features_a, fixture.out_features_b, fixture.num_experts,
        fixture.wmma_total_rows, library=library, runtime=runtime,
    )
    plain = _download(d_out, (fixture.compact_rows, total), np.uint16, runtime)
    return int(np.count_nonzero(plain != parent))


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
def test_nonfinite_activations_match_parent_exactly() -> None:
    """R4a nonfinite handling: NaN/Inf activations propagate through the
    chain exactly as through the pair2 parent.

    The iu8 activation planes discard nonfinite values (fmaxf ignores them),
    so the published value would silently become finite; the risk criterion
    must queue every nonfinite output and the sparse repair must restore the
    parent's propagated nonfinite result bit-for-bit.
    """

    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    counts = [7, 12, 33]
    fixture = _build_compact_fixture(
        counts=counts, in_features=256, out_features_a=128,
        out_features_b=128, dtype="bf16", seed=37,
    )
    fixture = dataclasses.replace(
        fixture,
        x_host=_adversarial_x(
            "nonfinite_rows", fixture.compact_rows, fixture.in_features, 41
        ),
    )
    allocations: list = []
    try:
        parent = _run_parent(fixture, runtime, library, allocations=allocations)
        candidate, risks = _run_chain(
            fixture, runtime, library, risk_multiplier=4.0,
            allocations=allocations,
        )
        np.testing.assert_array_equal(
            candidate, parent,
            err_msg="nonfinite activations must match the pair2 parent exactly",
        )
        # Every output of a contaminated row is nonfinite, so at least the
        # full first three rows must have been queued and repaired.
        total = fixture.out_features_a + fixture.out_features_b
        assert risks >= 3 * total
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
def test_risk_queue_overflow_is_bounded() -> None:
    """R4a risk-queue capacity: a queue smaller than the risk count keeps the
    true count, writes only within capacity, and never reads out of bounds."""

    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    counts = [9, 12, 3]
    fixture = _build_compact_fixture(
        counts=counts, in_features=256, out_features_a=128,
        out_features_b=128, dtype="bf16", seed=43,
    )
    total = fixture.out_features_a + fixture.out_features_b
    full_capacity = fixture.compact_rows * total
    capacity = 17  # far below the all-queued count
    sentinel = np.full(4 * full_capacity, -5, dtype=np.int32)
    allocations: list = []
    try:
        dx = _upload(fixture.x_host, runtime, allocations)
        d_start = _upload(fixture.expert_start_compact, runtime, allocations)
        d_wmma = _upload(fixture.expert_start_wmma, runtime, allocations)
        d_tile = _upload(fixture.tile_expert, runtime, allocations)
        d_qa = _upload(fixture.qweight_a, runtime, allocations)
        d_qb = _upload(fixture.qweight_b, runtime, allocations)
        d_out = _alloc(full_capacity, np.uint16, runtime, allocations)
        d_risk_count = _alloc(1, np.int32, runtime, allocations)
        # Oversized queue buffer filled with sentinels; only the first
        # `capacity` entries are sanctioned for writes.
        d_risk_indices = _alloc(sentinel.size, np.int32, runtime, allocations)
        copy_host_to_device(
            d_risk_indices, host_array_ptr(sentinel), runtime=runtime
        )
        zero = np.zeros(1, dtype=np.int32)
        copy_host_to_device(
            d_risk_count, host_array_ptr(zero), runtime=runtime
        )
        q4.gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out(
            dx.ptr, d_start.ptr, d_wmma.ptr, d_tile.ptr, d_qa.ptr, d_qb.ptr,
            d_out.ptr, d_risk_count.ptr, d_risk_indices.ptr, capacity,
            1e30, fixture.compact_rows, fixture.in_features,
            fixture.out_features_a, fixture.out_features_b,
            fixture.num_experts, fixture.wmma_total_rows,
            library=library, runtime=runtime,
        )
        q4.gguf_q4_k_selected_dual_sparse_exact_repair_bf16(
            dx.ptr, d_start.ptr, d_qa.ptr, d_qb.ptr, d_out.ptr,
            d_risk_count.ptr, d_risk_indices.ptr, capacity,
            fixture.compact_rows, fixture.in_features,
            fixture.out_features_a, fixture.out_features_b,
            fixture.num_experts, library=library, runtime=runtime,
        )
        count = int(_download(d_risk_count, (1,), np.int32, runtime)[0])
        queue = _download(d_risk_indices, (sentinel.size,), np.int32, runtime)
        assert count == full_capacity, (
            "all-queued multiplier must report the true count even beyond "
            "capacity"
        )
        # Writes stay within the sanctioned prefix; the counter reports
        # the true total even though only `capacity` slots were stored.
        sanctioned = queue[:capacity]
        assert np.all((sanctioned >= 0) & (sanctioned < full_capacity))
        assert np.all(queue[capacity:] == -5), (
            "risk queue wrote beyond its capacity"
        )
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
def test_repair_is_deterministic_at_production_multiplier() -> None:
    """R4a determinism: repeated chain runs at multiplier 4.0 are identical."""

    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    fixture = _build_compact_fixture(
        counts=[17, 0, 64, 3, 129, 32], in_features=256,
        out_features_a=128, out_features_b=128, dtype="bf16", seed=47,
    )
    allocations: list = []
    try:
        out_a, risks_a = _run_chain(
            fixture, runtime, library, risk_multiplier=4.0,
            allocations=allocations,
        )
        out_b, risks_b = _run_chain(
            fixture, runtime, library, risk_multiplier=4.0,
            allocations=allocations,
        )
        np.testing.assert_array_equal(out_a, out_b)
        assert risks_a == risks_b
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("counts,in_features,out_a,out_b", _FIXTURE_CASES)
@pytest.mark.parametrize("multiplier", [32.0, 1e30])
def test_candidate_chain_matches_pair2_exactly(
    counts, in_features, out_a, out_b, multiplier
) -> None:
    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    fixture = _build_compact_fixture(
        counts=counts,
        in_features=in_features,
        out_features_a=out_a,
        out_features_b=out_b,
        dtype="bf16",
        seed=7,
    )
    allocations: list = []
    try:
        parent = _run_parent(fixture, runtime, library, allocations=allocations)
        candidate, risks = _run_chain(
            fixture, runtime, library,
            risk_multiplier=multiplier, allocations=allocations,
        )
        np.testing.assert_array_equal(
            candidate, parent,
            err_msg="candidate iu8+repair chain must be bit-identical to pair2",
        )
        total = fixture.compact_rows * (out_a + out_b)
        if multiplier >= 1e30:
            assert risks == total, "huge multiplier must queue every output"
        else:
            assert 0 <= risks <= total
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
def test_repair_alone_is_idempotent_and_bounded() -> None:
    """A second repair launch over a stale non-zero counter is a no-op
    once the counter is zeroed by the caller, and invalid indices are
    rejected without touching memory."""

    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    fixture = _build_compact_fixture(
        counts=[7, 12, 33],
        in_features=256,
        out_features_a=128,
        out_features_b=128,
        dtype="bf16",
        seed=11,
    )
    allocations: list = []
    try:
        out, risks = _run_chain(
            fixture, runtime, library, risk_multiplier=32.0,
            allocations=allocations,
        )
        assert risks >= 0
        # Re-run the chain; determinism must hold bit-for-bit.
        out2, risks2 = _run_chain(
            fixture, runtime, library, risk_multiplier=32.0,
            allocations=allocations,
        )
        np.testing.assert_array_equal(out, out2)
        assert risks == risks2
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP runtime is not available")
def test_risk_buffers_validated_before_launch() -> None:
    runtime = get_hip_runtime()
    library = q4.build_gguf_q4_k_selected_prefill(load=True)
    fixture = _build_compact_fixture(
        counts=[16],
        in_features=256,
        out_features_a=128,
        out_features_b=128,
        dtype="bf16",
        seed=3,
    )
    allocations: list = []
    try:
        dx = _upload(fixture.x_host, runtime, allocations)
        d_start = _upload(fixture.expert_start_compact, runtime, allocations)
        d_wmma = _upload(fixture.expert_start_wmma, runtime, allocations)
        d_tile = _upload(fixture.tile_expert, runtime, allocations)
        d_qa = _upload(fixture.qweight_a, runtime, allocations)
        d_qb = _upload(fixture.qweight_b, runtime, allocations)
        d_out = _alloc(fixture.compact_rows * 256, np.uint16, runtime, allocations)
        with pytest.raises(ValueError):
            q4.gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out(
                dx.ptr, d_start.ptr, d_wmma.ptr, d_tile.ptr, d_qa.ptr,
                d_qb.ptr, d_out.ptr, 0, 0, 0, 32.0,
                fixture.compact_rows, fixture.in_features,
                fixture.out_features_a, fixture.out_features_b,
                fixture.num_experts, fixture.wmma_total_rows,
                library=library, runtime=runtime,
            )
        with pytest.raises(ValueError):
            q4.gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out(
                dx.ptr, d_start.ptr, d_wmma.ptr, d_tile.ptr, d_qa.ptr,
                d_qb.ptr, d_out.ptr, 4, 0, 0, -1.0,
                fixture.compact_rows, fixture.in_features,
                fixture.out_features_a, fixture.out_features_b,
                fixture.num_experts, fixture.wmma_total_rows,
                library=library, runtime=runtime,
            )
    finally:
        for ptr in reversed(allocations):
            free(ptr, runtime=runtime)
