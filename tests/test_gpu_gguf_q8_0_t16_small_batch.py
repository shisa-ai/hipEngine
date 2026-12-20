"""GPU correctness fixtures for the Q8T16 rows 4-8 iu8-WMMA small batch."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_gemv import (
    build_gguf_q8_0_t16_gemv,
    gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out,
    gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out,
    gguf_q8_0_t16_gemv_decode_bf16_bf16_out,
    gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_small_batch import (
    build_gguf_q8_0_t16_small_batch,
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out,
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out,
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out,
    gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out,
    plan_gguf_q8_0_t16_small_batch_build,
    register_gguf_q8_0_t16_small_batch_kernels,
)
from hipengine.kernels.registry import resolve
from hipengine.quant.gguf_t16 import repack_gguf_q8_0_tile16
from tests._gguf_synthetic_weights import make_q8_0_weight


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


HIP_AVAILABLE = _hip_available()


@pytest.fixture(scope="module")
def libraries():
    if not HIP_AVAILABLE:
        pytest.skip("HIP runtime is not available")
    return (
        build_gguf_q8_0_t16_small_batch(load=True),
        build_gguf_q8_0_t16_gemv(load=True),
    )


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    u32 += 0x7FFF + ((u32 >> 16) & 1)
    return (u32 >> 16).astype(np.uint16).reshape(f32.shape)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(u16.shape).copy()


def _tiles(out_features: int, in_features: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    qweight = make_q8_0_weight(out_features, in_features)
    tiles = repack_gguf_q8_0_tile16(qweight).tiles.copy()
    # Replace the quantized payload with random signed bytes while keeping
    # valid FP16 scales, so every column and K block is exercised.
    ot, bl, _ = tiles.shape
    tiles[:, :, 32:] = rng.integers(0, 256, size=(ot, bl, 512), dtype=np.uint8)
    return tiles


def _check_close(actual: np.ndarray, expected: np.ndarray, *, label: str) -> None:
    a = _bf16_u16_to_f32(actual).astype(np.float64)
    b = _bf16_u16_to_f32(expected).astype(np.float64)
    assert np.all(np.isfinite(a))
    rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-9))
    assert rel < 5e-4, f"{label}: rel_l2={rel:.3e}"


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
@pytest.mark.parametrize(
    "rows,in_features,out_features",
    [
        (4, 256, 80),
        (7, 512, 48),
        (8, 512, 256),
        (5, 2048, 512),
    ],
)
def test_small_batch_single_matches_gemv(rows, in_features, out_features, libraries) -> None:
    small_batch, gemv = libraries
    tiles = _tiles(out_features, in_features, rows * 100 + out_features)
    rng = np.random.default_rng(rows * 7 + in_features)
    x = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(rows, in_features)).astype(np.float32))
    x_buf = malloc(x.nbytes)
    tiles_buf = malloc(tiles.nbytes)
    expected_buf = malloc(rows * out_features * 2)
    actual_buf = malloc((rows + 1) * out_features * 2)
    sentinel = np.full((rows + 1, out_features), 0x7FFF, dtype=np.uint16)
    copy_host_to_device(x_buf, host_array_ptr(x), x.nbytes)
    copy_host_to_device(tiles_buf, host_array_ptr(tiles), tiles.nbytes)
    copy_host_to_device(actual_buf, host_array_ptr(sentinel), sentinel.nbytes)
    try:
        gguf_q8_0_t16_gemv_decode_bf16_bf16_out(
            x_buf.ptr, tiles_buf.ptr, expected_buf.ptr, rows, in_features,
            out_features, library=gemv,
        )
        gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out(
            x_buf.ptr, tiles_buf.ptr, actual_buf.ptr, rows, in_features,
            out_features, library=small_batch,
        )
        expected = np.empty((rows, out_features), dtype=np.uint16)
        actual = sentinel.copy()
        copy_device_to_host(host_array_ptr(expected), expected_buf, expected.nbytes)
        copy_device_to_host(host_array_ptr(actual), actual_buf, actual.nbytes)
        assert np.all(actual[rows:] == 0x7FFF), "small batch wrote past rows"
        _check_close(actual[:rows], expected, label="single")
    finally:
        for buf in (x_buf, tiles_buf, expected_buf, actual_buf):
            free(buf)


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
@pytest.mark.parametrize("rows", [4, 8])
def test_small_batch_dual_triple_and_concat_match_gemv(rows, libraries) -> None:
    small_batch, gemv = libraries
    in_features = 512
    outs = (80, 48, 64)
    tiles = [_tiles(out, in_features, 1000 + rows * 10 + i) for i, out in enumerate(outs)]
    rng = np.random.default_rng(rows + in_features)
    x = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(rows, in_features)).astype(np.float32))
    x_buf = malloc(x.nbytes)
    tile_bufs = [malloc(t.nbytes) for t in tiles]
    copy_host_to_device(x_buf, host_array_ptr(x), x.nbytes)
    for buf, tile in zip(tile_bufs, tiles):
        copy_host_to_device(buf, host_array_ptr(tile), tile.nbytes)
    try:
        # Split-output dual.
        ref_a, ref_b = (malloc(rows * out * 2) for out in outs[:2])
        act_a, act_b = (malloc(rows * out * 2) for out in outs[:2])
        try:
            gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out(
                x_buf.ptr, tile_bufs[0].ptr, tile_bufs[1].ptr, ref_a.ptr, ref_b.ptr,
                rows, in_features, outs[0], outs[1], library=gemv,
            )
            gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out(
                x_buf.ptr, tile_bufs[0].ptr, tile_bufs[1].ptr, act_a.ptr, act_b.ptr,
                rows, in_features, outs[0], outs[1], library=small_batch,
            )
            for label, ref, act, out in (
                ("dual_a", ref_a, act_a, outs[0]),
                ("dual_b", ref_b, act_b, outs[1]),
            ):
                ref_arr = np.empty((rows, out), dtype=np.uint16)
                act_arr = np.empty((rows, out), dtype=np.uint16)
                copy_device_to_host(host_array_ptr(ref_arr), ref, ref_arr.nbytes)
                copy_device_to_host(host_array_ptr(act_arr), act, act_arr.nbytes)
                _check_close(act_arr, ref_arr, label=label)
        finally:
            for buf in (ref_a, ref_b, act_a, act_b):
                free(buf)

        # Concatenated dual.
        total = outs[0] + outs[1]
        ref = malloc(rows * total * 2)
        act = malloc(rows * total * 2)
        try:
            gguf_q8_0_t16_dual_gate_up_gemv_decode_bf16_bf16_out(
                x_buf.ptr, tile_bufs[0].ptr, tile_bufs[1].ptr, ref.ptr,
                rows, in_features, outs[0], outs[1], library=gemv,
            )
            gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out(
                x_buf.ptr, tile_bufs[0].ptr, tile_bufs[1].ptr, act.ptr,
                rows, in_features, outs[0], outs[1], library=small_batch,
            )
            ref_arr = np.empty((rows, total), dtype=np.uint16)
            act_arr = np.empty((rows, total), dtype=np.uint16)
            copy_device_to_host(host_array_ptr(ref_arr), ref, ref_arr.nbytes)
            copy_device_to_host(host_array_ptr(act_arr), act, act_arr.nbytes)
            _check_close(act_arr, ref_arr, label="dual_concat")
        finally:
            free(ref)
            free(act)

        # Split-output triple.
        refs = [malloc(rows * out * 2) for out in outs]
        acts = [malloc(rows * out * 2) for out in outs]
        try:
            gguf_q8_0_t16_triple_gemv_decode_bf16_bf16_out(
                x_buf.ptr, tile_bufs[0].ptr, tile_bufs[1].ptr, tile_bufs[2].ptr,
                refs[0].ptr, refs[1].ptr, refs[2].ptr,
                rows, in_features, outs[0], outs[1], outs[2], library=gemv,
            )
            gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out(
                x_buf.ptr, tile_bufs[0].ptr, tile_bufs[1].ptr, tile_bufs[2].ptr,
                acts[0].ptr, acts[1].ptr, acts[2].ptr,
                rows, in_features, outs[0], outs[1], outs[2], library=small_batch,
            )
            for index, out in enumerate(outs):
                ref_arr = np.empty((rows, out), dtype=np.uint16)
                act_arr = np.empty((rows, out), dtype=np.uint16)
                copy_device_to_host(host_array_ptr(ref_arr), refs[index], ref_arr.nbytes)
                copy_device_to_host(host_array_ptr(act_arr), acts[index], act_arr.nbytes)
                _check_close(act_arr, ref_arr, label=f"triple_{index}")
        finally:
            for buf in refs + acts:
                free(buf)
    finally:
        free(x_buf)
        for buf in tile_bufs:
            free(buf)


def test_small_batch_registry_and_build_plan() -> None:
    register_gguf_q8_0_t16_small_batch_kernels()
    for variant in (
        "small_batch_iu8_wmma_w8_bf16_bf16_out",
        "small_batch_iu8_wmma_w8_dual_bf16_bf16_out",
        "small_batch_iu8_wmma_w8_triple_bf16_bf16_out",
        "small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out",
    ):
        assert resolve(
            backend="hip_gfx1100",
            layer="linear",
            quant="gguf_q8_0_t16_v1",
            variant=variant,
        ) is not None
    plan = plan_gguf_q8_0_t16_small_batch_build()
    assert plan.output_path.name == "gguf_q8_0_t16_small_batch.so"


def test_small_batch_wrappers_validate_args() -> None:
    with pytest.raises(ValueError, match="rows must be between 1 and 8"):
        gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out(0, 0, 0, 9, 32, 16)
    with pytest.raises(ValueError, match="positive multiple of 32"):
        gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out(0, 0, 0, 4, 31, 16)
    with pytest.raises(ValueError, match="positive multiples of 16"):
        gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out(
            0, 0, 0, 0, 0, 4, 32, 16, 8,
        )
