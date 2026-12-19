"""Correctness tests for the P9.C14 Q4T16 selected-dual WMMA prototype."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_t16_selected_prefill import (
    build_gguf_q4_k_t16_selected_prefill,
    gguf_q4_k_qmicro_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out,
    gguf_q4_k_qmicro_t16_selected_dual_wmma_prefill_compact32_fp16_fp16_out,
    gguf_q4_k_t16_selected_dual_q8_1_ds4_wmma32_prefill_compact32_bf16_bf16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_column_major_bf16_bf16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_shared_x_bf16_bf16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_fp16_fp16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_shared_x_fp16_fp16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_pair32_nwave_bf16_bf16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_pair32_nwave_fp16_fp16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_tile64_fused_bf16_bf16_out,
    gguf_q4_k_t16_selected_dual_wmma_prefill_tile64_fused_fp16_fp16_out,
    plan_gguf_q4_k_t16_selected_prefill_build,
)
from hipengine.kernels.hip_gfx1100.fused.paro_silu import (
    silu_mul_dual_out_bf16,
    silu_mul_dual_out_fp16,
)
from hipengine.kernels.registry import resolve
from hipengine.quant.gguf_q4_k import (
    GGUF_Q4_K_TILE16_BLOCK_BYTES,
    gguf_q4_k_mmq_tile16_preview_matmul,
    pack_gguf_q4_k_mmq_tile16_preview,
    pack_q8_1_mmq_ds4_from_bf16,
    repack_gguf_q4_k_tile16,
    repack_gguf_q4_k_tile16_qmicro,
)
from tests.test_gpu_gguf_q4_k_selected_wmma_prefill import (
    _TOLERANCE_BF16,
    _TOLERANCE_FP16,
    _build_compact_fixture,
    _decode_output,
    _hip_available,
)


# ---------------------------------------------------------------------------
# No-GPU surface checks.
# ---------------------------------------------------------------------------


def test_gguf_q4_k_t16_selected_wmma_registry_and_build_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HIPENGINE_GGUF_SELECTED_WMMA_LAUNCH_BOUNDS", raising=False)
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="moe_linear",
            quant="gguf_q4_k_t16_v1",
            variant="selected_dual_wmma_prefill_compact32_bf16_bf16_out",
        )
        is gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="moe_linear",
            quant="gguf_q4_k_t16_v1",
            variant="selected_dual_wmma_prefill_compact32_shared_x_bf16_bf16_out",
        )
        is gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_shared_x_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="moe_linear",
            quant="gguf_q4_k_t16_v1",
            variant="selected_dual_wmma_prefill_compact_bf16_bf16_out",
        )
        is gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="moe_linear",
            quant="gguf_q4_k_t16_v1",
            variant="selected_dual_q8_1_ds4_wmma32_prefill_compact32_bf16_bf16_out",
        )
        is gguf_q4_k_t16_selected_dual_q8_1_ds4_wmma32_prefill_compact32_bf16_bf16_out
    )
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="moe_linear",
            quant="gguf_q4_k_t16_v1",
            variant="selected_dual_wmma_prefill_tile64_fused_bf16_bf16_out",
        )
        is gguf_q4_k_t16_selected_dual_wmma_prefill_tile64_fused_bf16_bf16_out
    )

    artifact = plan_gguf_q4_k_t16_selected_prefill_build(compiler_version="test-compiler")
    assert artifact.output_path.name == "gguf_q4_k_t16_selected_prefill.so"
    assert "gguf_q4_k_t16_selected_prefill" in str(artifact.output_path)
    assert any(path.name == "gguf_q4_k_t16_selected_prefill.hip" for path in artifact.sources)
    assert "-DHIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS=4" not in artifact.flags

    dry_run = build_gguf_q4_k_t16_selected_prefill(dry_run=True, compiler_version="test-compiler")
    assert dry_run.output_path == artifact.output_path

    monkeypatch.setenv("HIPENGINE_GGUF_SELECTED_WMMA_LAUNCH_BOUNDS", "4")
    lb4 = plan_gguf_q4_k_t16_selected_prefill_build(compiler_version="test-compiler")
    assert "-DHIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS=4" in lb4.flags
    assert lb4.cache_key != artifact.cache_key


def test_gguf_q4_k_t16_selected_wmma_wrapper_validates_common_contract() -> None:
    kwargs = dict(
        x_ptr=1,
        expert_start_compact_ptr=2,
        expert_start_wmma_ptr=3,
        tile_expert_ptr=4,
        tiles_a_ptr=5,
        tiles_b_ptr=6,
        out_ptr=7,
        compact_rows=17,
        in_features=256,
        out_features_a=32,
        out_features_b=32,
        num_experts=2,
        wmma_total_rows=32,
    )

    with pytest.raises(ValueError, match="compact_rows"):
        gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out(
            **{**kwargs, "compact_rows": 0}
        )
    with pytest.raises(ValueError, match="Q4_K block size 256"):
        gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out(
            **{**kwargs, "in_features": 128}
        )
    with pytest.raises(ValueError, match="out_features_a.*multiple of 16"):
        gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out(
            **{**kwargs, "out_features_a": 24}
        )
    with pytest.raises(ValueError, match="out_features_b.*multiple of 16"):
        gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out(
            **{**kwargs, "out_features_b": 24}
        )
    with pytest.raises(ValueError, match="wmma_total_rows.*multiple of 16"):
        gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out(
            **{**kwargs, "wmma_total_rows": 31}
        )


# ---------------------------------------------------------------------------
# HIP correctness fixtures.
# ---------------------------------------------------------------------------


def _q8_1_ds4_selected_reference(fixture) -> np.ndarray:
    q8_ds4 = pack_q8_1_mmq_ds4_from_bf16(fixture.x_host)
    ref = np.zeros((fixture.compact_rows, fixture.out_features_a + fixture.out_features_b), dtype=np.float32)
    for expert in range(fixture.num_experts):
        start = int(fixture.expert_start_compact[expert])
        stop = int(fixture.expert_start_compact[expert + 1])
        if stop == start:
            continue
        ref[start:stop, : fixture.out_features_a] = gguf_q4_k_mmq_tile16_preview_matmul(
            q8_ds4[start:stop], pack_gguf_q4_k_mmq_tile16_preview(fixture.qweight_a[expert])
        )
        ref[start:stop, fixture.out_features_a :] = gguf_q4_k_mmq_tile16_preview_matmul(
            q8_ds4[start:stop], pack_gguf_q4_k_mmq_tile16_preview(fixture.qweight_b[expert])
        )
    return ref


def _run_t16_selected_dual_gpu(
    fixture,
    dtype: str,
    *,
    shared_x: bool = False,
    qmicro: bool = False,
    column_major: bool = False,
    pair32_nwave: bool = False,
    raw_bits: bool = False,
) -> np.ndarray:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    library = build_gguf_q4_k_t16_selected_prefill(load=True)
    if shared_x and qmicro:
        raise ValueError("shared_x and qmicro are mutually exclusive test routes")
    if column_major and (shared_x or qmicro or dtype != "bf16"):
        raise ValueError("the K-major decode is bf16 row-major-route only")
    if pair32_nwave and (shared_x or qmicro or column_major):
        raise ValueError("pair32_nwave is a plain row-major T16 route")
    if pair32_nwave:
        wrapper = (
            gguf_q4_k_t16_selected_dual_wmma_prefill_pair32_nwave_bf16_bf16_out
            if dtype == "bf16"
            else gguf_q4_k_t16_selected_dual_wmma_prefill_pair32_nwave_fp16_fp16_out
        )
    elif dtype == "bf16":
        wrapper = (
            gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_column_major_bf16_bf16_out
            if column_major
            else gguf_q4_k_qmicro_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out
            if qmicro
            else gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_shared_x_bf16_bf16_out
            if shared_x
            else gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_bf16_bf16_out
        )
    else:
        wrapper = (
            gguf_q4_k_qmicro_t16_selected_dual_wmma_prefill_compact32_fp16_fp16_out
            if qmicro
            else gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_shared_x_fp16_fp16_out
            if shared_x
            else gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_fp16_fp16_out
        )
    out_dtype = np.uint16 if dtype == "bf16" else np.float16
    host_out = np.zeros(
        (fixture.compact_rows, fixture.out_features_a + fixture.out_features_b),
        dtype=out_dtype,
    )
    if qmicro:
        repack = repack_gguf_q4_k_tile16_qmicro
    else:
        repack = lambda raw: repack_gguf_q4_k_tile16(raw, column_major=column_major)  # noqa: E731
    tiles_a = repack(fixture.qweight_a).tiles
    tiles_b = repack(fixture.qweight_b).tiles
    if not qmicro:
        assert tiles_a.shape[-1] == GGUF_Q4_K_TILE16_BLOCK_BYTES
        assert tiles_b.shape[-1] == GGUF_Q4_K_TILE16_BLOCK_BYTES

    bufs = []
    try:
        x_dev = malloc(fixture.x_host.nbytes, runtime=runtime)
        start_compact_dev = malloc(fixture.expert_start_compact.nbytes, runtime=runtime)
        start_wmma_dev = malloc(fixture.expert_start_wmma.nbytes, runtime=runtime)
        tile_expert_dev = malloc(fixture.tile_expert.nbytes, runtime=runtime)
        tiles_a_dev = malloc(tiles_a.nbytes, runtime=runtime)
        tiles_b_dev = malloc(tiles_b.nbytes, runtime=runtime)
        out_dev = malloc(host_out.nbytes, runtime=runtime)
        bufs.extend((x_dev, start_compact_dev, start_wmma_dev, tile_expert_dev, tiles_a_dev, tiles_b_dev, out_dev))
        for dev, arr in (
            (x_dev, fixture.x_host),
            (start_compact_dev, fixture.expert_start_compact),
            (start_wmma_dev, fixture.expert_start_wmma),
            (tile_expert_dev, fixture.tile_expert),
            (tiles_a_dev, tiles_a),
            (tiles_b_dev, tiles_b),
        ):
            copy_host_to_device(dev, host_array_ptr(np.ascontiguousarray(arr)), runtime=runtime)

        wrapper(
            x_dev.ptr,
            start_compact_dev.ptr,
            start_wmma_dev.ptr,
            tile_expert_dev.ptr,
            tiles_a_dev.ptr,
            tiles_b_dev.ptr,
            out_dev.ptr,
            fixture.compact_rows,
            fixture.in_features,
            fixture.out_features_a,
            fixture.out_features_b,
            fixture.num_experts,
            fixture.wmma_total_rows,
            library=library,
            runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(host_out), out_dev, runtime=runtime)
    finally:
        for buf in reversed(bufs):
            free(buf, runtime=runtime)

    if raw_bits:
        return host_out.view(np.uint16).copy()
    return _decode_output(host_out, dtype)


def _run_dual_silu_gpu(gate_up_raw: np.ndarray, dtype: str, features: int) -> np.ndarray:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    rows = int(gate_up_raw.shape[0])
    host_out = np.zeros((rows, features), dtype=np.uint16)
    bufs = []
    try:
        gate_dev = malloc(gate_up_raw.nbytes, runtime=runtime)
        out_dev = malloc(host_out.nbytes, runtime=runtime)
        bufs.extend((gate_dev, out_dev))
        copy_host_to_device(
            gate_dev,
            host_array_ptr(np.ascontiguousarray(gate_up_raw)),
            runtime=runtime,
        )
        (silu_mul_dual_out_bf16 if dtype == "bf16" else silu_mul_dual_out_fp16)(
            gate_dev.ptr,
            out_dev.ptr,
            rows=rows,
            features=features,
            runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(host_out), out_dev, runtime=runtime)
    finally:
        for buf in reversed(bufs):
            free(buf, runtime=runtime)
    return host_out


def _pad_compact_fixture_tile64(fixture, tile_rows: int = 64):
    counts = [
        int(fixture.expert_start_compact[i + 1] - fixture.expert_start_compact[i])
        for i in range(fixture.num_experts)
    ]
    padded = [((count + tile_rows - 1) // tile_rows) * tile_rows for count in counts]
    start_wmma = np.zeros(fixture.num_experts + 1, dtype=np.int64)
    start_wmma[1:] = np.cumsum(np.asarray(padded, dtype=np.int64))
    tile_expert = np.asarray(
        [
            expert
            for expert, count in enumerate(padded)
            for _ in range(count // tile_rows)
        ],
        dtype=np.int64,
    )
    return dataclasses.replace(
        fixture,
        expert_start_wmma=start_wmma,
        tile_expert=tile_expert,
        wmma_total_rows=int(start_wmma[-1]),
    )


def _run_t16_q8_1_ds4_wmma32_selected_dual_gpu(fixture) -> np.ndarray:
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    library = build_gguf_q4_k_t16_selected_prefill(load=True)
    host_out = np.zeros(
        (fixture.compact_rows, fixture.out_features_a + fixture.out_features_b),
        dtype=np.uint16,
    )
    q8_ds4 = pack_q8_1_mmq_ds4_from_bf16(fixture.x_host)
    tiles_a = repack_gguf_q4_k_tile16(fixture.qweight_a).tiles
    tiles_b = repack_gguf_q4_k_tile16(fixture.qweight_b).tiles

    bufs = []
    try:
        q8_dev = malloc(q8_ds4.nbytes, runtime=runtime)
        start_compact_dev = malloc(fixture.expert_start_compact.nbytes, runtime=runtime)
        start_wmma_dev = malloc(fixture.expert_start_wmma.nbytes, runtime=runtime)
        tile_expert_dev = malloc(fixture.tile_expert.nbytes, runtime=runtime)
        tiles_a_dev = malloc(tiles_a.nbytes, runtime=runtime)
        tiles_b_dev = malloc(tiles_b.nbytes, runtime=runtime)
        out_dev = malloc(host_out.nbytes, runtime=runtime)
        bufs.extend((q8_dev, start_compact_dev, start_wmma_dev, tile_expert_dev, tiles_a_dev, tiles_b_dev, out_dev))
        for dev, arr in (
            (q8_dev, q8_ds4),
            (start_compact_dev, fixture.expert_start_compact),
            (start_wmma_dev, fixture.expert_start_wmma),
            (tile_expert_dev, fixture.tile_expert),
            (tiles_a_dev, tiles_a),
            (tiles_b_dev, tiles_b),
        ):
            copy_host_to_device(dev, host_array_ptr(np.ascontiguousarray(arr)), runtime=runtime)

        gguf_q4_k_t16_selected_dual_q8_1_ds4_wmma32_prefill_compact32_bf16_bf16_out(
            q8_dev.ptr,
            start_compact_dev.ptr,
            start_wmma_dev.ptr,
            tile_expert_dev.ptr,
            tiles_a_dev.ptr,
            tiles_b_dev.ptr,
            out_dev.ptr,
            fixture.compact_rows,
            fixture.in_features,
            fixture.out_features_a,
            fixture.out_features_b,
            fixture.num_experts,
            fixture.wmma_total_rows,
            library=library,
            runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(host_out), out_dev, runtime=runtime)
    finally:
        for buf in reversed(bufs):
            free(buf, runtime=runtime)

    return _decode_output(host_out, "bf16")


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize(
    ("counts", "in_features", "out_features_a", "out_features_b"),
    [
        pytest.param([4, 0, 5], 256, 16, 16, id="empty-middle-small-boundary"),
        pytest.param([16, 17, 31], 256, 32, 32, id="exact-plus-padding"),
        pytest.param([0, 33, 1, 16], 512, 48, 32, id="empty-first-multi-block"),
        pytest.param([7, 18, 0, 33], 512, 64, 16, id="empty-third-wide-gate"),
    ],
)
def test_p9_c14_q4_k_t16_selected_wmma_bf16_matches_cpu_selected_reference(
    counts: list[int], in_features: int, out_features_a: int, out_features_b: int
) -> None:
    fixture = _build_compact_fixture(
        counts=counts,
        in_features=in_features,
        out_features_a=out_features_a,
        out_features_b=out_features_b,
        dtype="bf16",
    )
    actual = _run_t16_selected_dual_gpu(fixture, "bf16")
    np.testing.assert_allclose(actual, fixture.reference, **_TOLERANCE_BF16)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_sh2_m4_q4_qmicro_wmma_matches_t16_production_bytes(dtype: str) -> None:
    fixture = _build_compact_fixture(
        counts=[0, 16, 17, 31],
        in_features=512,
        out_features_a=48,
        out_features_b=64,
        dtype=dtype,
        seed=20260806,
    )
    baseline = _run_t16_selected_dual_gpu(fixture, dtype, raw_bits=True)
    compact = _run_t16_selected_dual_gpu(
        fixture, dtype, qmicro=True, raw_bits=True
    )
    np.testing.assert_array_equal(compact, baseline)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_q4_k_t16_shared_x_candidate_matches_baseline_bytes(dtype: str) -> None:
    fixture = _build_compact_fixture(
        counts=[0, 16, 17, 31],
        in_features=512,
        out_features_a=48,
        out_features_b=64,
        dtype=dtype,
        seed=17,
    )
    baseline = _run_t16_selected_dual_gpu(fixture, dtype, raw_bits=True)
    candidate = _run_t16_selected_dual_gpu(fixture, dtype, shared_x=True, raw_bits=True)
    np.testing.assert_array_equal(candidate, baseline)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize(
    "counts",
    [[0, 16, 17, 31], [5, 11, 0, 23], [16, 16], [1, 31, 16, 16]],
)
def test_q4_k_t16_pair32_nwave_matches_baseline_bytes(dtype: str, counts: list[int]) -> None:
    """The multi-wave 32-row-pair gate+up kernel reproduces compact32 bit for bit.

    Both launches decode the same tiles with the same K order and operand
    order, so any byte difference is a decode or addressing bug.  Odd nibbles
    are the ones a wrong per-lane shift corrupts, so every fixture spans full
    16-column tiles on both legs.
    """

    fixture = _build_compact_fixture(
        counts=counts,
        in_features=512,
        out_features_a=48,
        out_features_b=64,
        dtype=dtype,
        seed=23,
    )
    baseline = _run_t16_selected_dual_gpu(fixture, dtype, raw_bits=True)
    candidate = _run_t16_selected_dual_gpu(fixture, dtype, pair32_nwave=True, raw_bits=True)
    np.testing.assert_array_equal(candidate, baseline)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("counts", [[0, 16, 17, 31], [5, 11, 0, 23], [1, 63, 65, 7]])
def test_q4_k_t16_tile64_fused_matches_baseline_silu_bytes(
    dtype: str, counts: list[int]
) -> None:
    """The fused 64-row gate+up+SiLU owner reproduces baseline bytes exactly."""

    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    library = build_gguf_q4_k_t16_selected_prefill(load=True)
    features = 64
    fixture = _build_compact_fixture(
        counts=counts,
        in_features=512,
        out_features_a=features,
        out_features_b=features,
        dtype=dtype,
        seed=31,
    )
    baseline = _run_t16_selected_dual_gpu(fixture, dtype, raw_bits=True)
    expected = _run_dual_silu_gpu(baseline, dtype, features)
    fixture64 = _pad_compact_fixture_tile64(fixture)
    tiles_a = repack_gguf_q4_k_tile16(fixture64.qweight_a).tiles
    tiles_b = repack_gguf_q4_k_tile16(fixture64.qweight_b).tiles
    host_out = np.zeros((fixture64.compact_rows, features), dtype=np.uint16)
    wrapper = (
        gguf_q4_k_t16_selected_dual_wmma_prefill_tile64_fused_bf16_bf16_out
        if dtype == "bf16"
        else gguf_q4_k_t16_selected_dual_wmma_prefill_tile64_fused_fp16_fp16_out
    )
    bufs = []
    try:
        x_dev = malloc(fixture64.x_host.nbytes, runtime=runtime)
        start_compact_dev = malloc(
            fixture64.expert_start_compact.nbytes, runtime=runtime
        )
        start_wmma_dev = malloc(fixture64.expert_start_wmma.nbytes, runtime=runtime)
        tile_expert_dev = malloc(fixture64.tile_expert.nbytes, runtime=runtime)
        tiles_a_dev = malloc(tiles_a.nbytes, runtime=runtime)
        tiles_b_dev = malloc(tiles_b.nbytes, runtime=runtime)
        out_dev = malloc(host_out.nbytes, runtime=runtime)
        bufs.extend(
            (
                x_dev,
                start_compact_dev,
                start_wmma_dev,
                tile_expert_dev,
                tiles_a_dev,
                tiles_b_dev,
                out_dev,
            )
        )
        for dev, arr in (
            (x_dev, fixture64.x_host),
            (start_compact_dev, fixture64.expert_start_compact),
            (start_wmma_dev, fixture64.expert_start_wmma),
            (tile_expert_dev, fixture64.tile_expert),
            (tiles_a_dev, tiles_a),
            (tiles_b_dev, tiles_b),
        ):
            copy_host_to_device(
                dev, host_array_ptr(np.ascontiguousarray(arr)), runtime=runtime
            )
        wrapper(
            x_dev.ptr,
            start_compact_dev.ptr,
            start_wmma_dev.ptr,
            tile_expert_dev.ptr,
            tiles_a_dev.ptr,
            tiles_b_dev.ptr,
            out_dev.ptr,
            fixture64.compact_rows,
            fixture64.in_features,
            features,
            features,
            fixture64.num_experts,
            fixture64.wmma_total_rows,
            library=library,
            runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(host_out), out_dev, runtime=runtime)
    finally:
        for buf in reversed(bufs):
            free(buf, runtime=runtime)
    np.testing.assert_array_equal(host_out, expected)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_q4_k_t16_column_major_tiles_match_baseline_bytes() -> None:
    """The K-major repack and decode are a pure permutation of the row-major pair.

    Same tile bytes, same tile size, same decoded values, so the two launches
    must agree bit for bit.  The fixture exercises a partial row tile (17 rows),
    a one-row expert, an empty expert and a short final column tile.
    """

    fixture = _build_compact_fixture(
        counts=[0, 16, 17, 31],
        in_features=512,
        out_features_a=48,
        out_features_b=64,
        dtype="bf16",
        seed=17,
    )
    baseline = _run_t16_selected_dual_gpu(fixture, "bf16", raw_bits=True)
    candidate = _run_t16_selected_dual_gpu(fixture, "bf16", column_major=True, raw_bits=True)
    np.testing.assert_array_equal(candidate, baseline)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize(
    ("counts", "in_features", "out_features_a", "out_features_b"),
    [
        pytest.param([4, 0, 5], 256, 16, 16, id="empty-middle-small-boundary"),
        pytest.param([16, 17, 31], 512, 32, 32, id="exact-plus-padding-multiblock"),
    ],
)
def test_q4_k_t16_q8_1_ds4_wmma32_selected_prefill_bf16_matches_ds4_cpu_reference(
    counts: list[int], in_features: int, out_features_a: int, out_features_b: int
) -> None:
    fixture = _build_compact_fixture(
        counts=counts,
        in_features=in_features,
        out_features_a=out_features_a,
        out_features_b=out_features_b,
        dtype="bf16",
        seed=7,
    )
    actual = _run_t16_q8_1_ds4_wmma32_selected_dual_gpu(fixture)
    expected = _q8_1_ds4_selected_reference(fixture)
    np.testing.assert_allclose(actual, expected, **_TOLERANCE_BF16)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize(
    ("counts", "in_features", "out_features_a", "out_features_b"),
    [
        pytest.param([5, 11, 0, 23], 256, 32, 16, id="fp16-uneven-empty"),
        pytest.param([0, 16, 17], 512, 48, 48, id="fp16-empty-first-wide"),
    ],
)
def test_p9_c14_q4_k_t16_selected_wmma_fp16_matches_cpu_selected_reference(
    counts: list[int], in_features: int, out_features_a: int, out_features_b: int
) -> None:
    fixture = _build_compact_fixture(
        counts=counts,
        in_features=in_features,
        out_features_a=out_features_a,
        out_features_b=out_features_b,
        dtype="fp16",
        seed=5,
    )
    actual = _run_t16_selected_dual_gpu(fixture, "fp16")
    np.testing.assert_allclose(actual, fixture.reference, **_TOLERANCE_FP16)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_p9_c14_q4_k_t16_selected_wmma_runs_exported_bf16_symbol_on_w7900() -> None:
    fixture = _build_compact_fixture(
        counts=[1, 0],
        in_features=256,
        out_features_a=16,
        out_features_b=16,
        dtype="bf16",
        seed=9,
    )
    actual = _run_t16_selected_dual_gpu(fixture, "bf16")
    np.testing.assert_allclose(actual, fixture.reference, **_TOLERANCE_BF16)
