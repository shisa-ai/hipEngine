"""GPU correctness tests for PARO staged rotate+GEMV cross-block barriers.

The staged kernels publish rotated activations through a global barrier before
the GEMV blocks read them.  Only thread 0 of each block polls the barrier-ready
word; every other thread waits at the CTA barrier instead of issuing a global
atomic on each retry.  These tests pin all three staged kernels to the
separate rotate + GEMV kernels bit-for-bit, including repeated non-keyed and
cumulative keyed barrier launches.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest


def _has_hip() -> bool:
    try:
        from hipengine.core.hip import get_hip_runtime

        get_hip_runtime()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_hip(), reason="HIP runtime not available")


@pytest.fixture(scope="module")
def _libs(hip_test_target_arch):
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.fused.paro_silu import build_paro_silu
    from hipengine.kernels.hip_gfx1100.quant.paro_awq_gemv import build_paro_awq_gemv
    from hipengine.kernels.hip_gfx1100.rotary.paro_rotate import build_paro_rotate

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        awq = build_paro_awq_gemv(load=True, compiler_version=compiler_version)
        rotate = build_paro_rotate(load=True, compiler_version=compiler_version)
        silu = build_paro_silu(load=True, compiler_version=compiler_version)
    return awq, rotate, silu


@pytest.fixture(scope="module")
def _runtime():
    from hipengine.core.hip import get_hip_runtime

    return get_hip_runtime()


def _upload(runtime, bufs, array):
    from hipengine.core.memory import copy_host_to_device, host_array_ptr, malloc

    arr = np.ascontiguousarray(array)
    buf = malloc(max(arr.nbytes, 4), runtime=runtime)
    bufs.append(buf)
    if arr.nbytes:
        copy_host_to_device(buf, host_array_ptr(arr), runtime=runtime)
    return buf


def _alloc(runtime, bufs, nbytes):
    from hipengine.core.memory import malloc

    buf = malloc(max(nbytes, 4), runtime=runtime)
    bufs.append(buf)
    return buf


def _download(runtime, buf, shape, dtype):
    from hipengine.core.memory import copy_device_to_host, host_array_ptr

    arr = np.empty(shape, dtype=dtype)
    copy_device_to_host(host_array_ptr(arr), buf, runtime=runtime)
    return arr


def _free(runtime, bufs) -> None:
    from hipengine.core.memory import free

    for buf in reversed(bufs):
        free(buf, runtime=runtime)


def _f32_to_bf16_u16(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, np.float32)
    u = a.view(np.uint32).copy()
    lsb = (u >> 16) & 1
    return (((u + 0x7FFF + lsb) >> 16).astype(np.uint16)).reshape(a.shape)


def _make_pairs(rng: np.random.Generator, krot: int, hidden: int, group_size: int) -> np.ndarray:
    pairs = np.empty((krot, hidden), dtype=np.int16)
    half = group_size // 2
    for r in range(krot):
        for group in range(hidden // group_size):
            base = group * group_size
            perm = rng.permutation(group_size)
            for lane in range(half):
                pairs[r, base + 2 * lane] = base + perm[2 * lane]
                pairs[r, base + 2 * lane + 1] = base + perm[2 * lane + 1]
    return pairs


def _packed_u4(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.integers(0, 2**32, size=shape, dtype=np.uint64).astype(np.uint32).view(np.int32)


def test_dual_rotate_staged_bf16_matches_separate_and_keyed_reuse(_libs, _runtime) -> None:
    from hipengine.kernels.hip_gfx1100.quant.paro_awq_gemv import (
        gemv_awq_dual_pack8_transposed_rotate_staged_bf16,
        gemv_awq_dual_pack8_transposed_rotate_staged_keyed_bf16,
        gemv_awq_pack8_transposed_bf16,
    )
    from hipengine.kernels.hip_gfx1100.rotary.paro_rotate import paro_rotate1_bf16

    awq_lib, rotate_lib, _ = _libs
    rng = np.random.default_rng(0x51A6ED)
    rows, in_features, group_size, krot = 1, 256, 128, 2
    out_packed_a, out_packed_b = 64, 16
    out_a, out_b = out_packed_a * 8, out_packed_b * 8
    groups = in_features // group_size

    x = _f32_to_bf16_u16((rng.standard_normal((rows, in_features)) * 0.05).astype(np.float32))
    pairs_a = _make_pairs(rng, krot, in_features, group_size)
    pairs_b = _make_pairs(rng, krot, in_features, group_size)
    theta_a = _f32_to_bf16_u16(rng.uniform(-1.0, 1.0, (krot, in_features // 2)).astype(np.float32))
    theta_b = _f32_to_bf16_u16(rng.uniform(-1.0, 1.0, (krot, in_features // 2)).astype(np.float32))
    scales_a = _f32_to_bf16_u16(rng.uniform(0.5, 1.5, in_features).astype(np.float32))
    scales_b = _f32_to_bf16_u16(rng.uniform(0.5, 1.5, in_features).astype(np.float32))
    qw_a = _packed_u4(rng, (out_packed_a, in_features))
    qz_a = _packed_u4(rng, (groups, out_packed_a))
    qs_a = _f32_to_bf16_u16(rng.uniform(0.001, 0.04, (groups, out_a)).astype(np.float32))
    qw_b = _packed_u4(rng, (out_packed_b, in_features))
    qz_b = _packed_u4(rng, (groups, out_packed_b))
    qs_b = _f32_to_bf16_u16(rng.uniform(0.001, 0.04, (groups, out_b)).astype(np.float32))

    bufs = []
    try:
        x_dev = _upload(_runtime, bufs, x)
        pa_dev = _upload(_runtime, bufs, pairs_a)
        pb_dev = _upload(_runtime, bufs, pairs_b)
        ta_dev = _upload(_runtime, bufs, theta_a)
        tb_dev = _upload(_runtime, bufs, theta_b)
        sa_dev = _upload(_runtime, bufs, scales_a)
        sb_dev = _upload(_runtime, bufs, scales_b)
        qwa_dev = _upload(_runtime, bufs, qw_a)
        qza_dev = _upload(_runtime, bufs, qz_a)
        qsa_dev = _upload(_runtime, bufs, qs_a)
        qwb_dev = _upload(_runtime, bufs, qw_b)
        qzb_dev = _upload(_runtime, bufs, qz_b)
        qsb_dev = _upload(_runtime, bufs, qs_b)

        rot_ref_a = _alloc(_runtime, bufs, rows * in_features * 2)
        rot_ref_b = _alloc(_runtime, bufs, rows * in_features * 2)
        ref_a = _alloc(_runtime, bufs, rows * out_a * 2)
        ref_b = _alloc(_runtime, bufs, rows * out_b * 2)
        rot_a = _alloc(_runtime, bufs, rows * in_features * 2)
        rot_b = _alloc(_runtime, bufs, rows * in_features * 2)
        out_dev = _alloc(_runtime, bufs, rows * (out_a + out_b) * 2)
        barrier_dev = _alloc(_runtime, bufs, 8)
        keyed_barrier_dev = _alloc(_runtime, bufs, 8)
        from hipengine.core.memory import copy_host_to_device, host_array_ptr

        barrier_init = np.zeros(2, dtype=np.int32)
        copy_host_to_device(keyed_barrier_dev, host_array_ptr(barrier_init), runtime=_runtime)

        paro_rotate1_bf16(
            x_dev.ptr, rot_ref_a.ptr, pa_dev.ptr, ta_dev.ptr, sa_dev.ptr,
            rows, in_features, group_size, krot, library=rotate_lib, runtime=_runtime,
        )
        paro_rotate1_bf16(
            x_dev.ptr, rot_ref_b.ptr, pb_dev.ptr, tb_dev.ptr, sb_dev.ptr,
            rows, in_features, group_size, krot, library=rotate_lib, runtime=_runtime,
        )
        gemv_awq_pack8_transposed_bf16(
            rot_ref_a.ptr, qwa_dev.ptr, qza_dev.ptr, qsa_dev.ptr, ref_a.ptr,
            rows, in_features, out_packed_a, group_size, library=awq_lib, runtime=_runtime,
        )
        gemv_awq_pack8_transposed_bf16(
            rot_ref_b.ptr, qwb_dev.ptr, qzb_dev.ptr, qsb_dev.ptr, ref_b.ptr,
            rows, in_features, out_packed_b, group_size, library=awq_lib, runtime=_runtime,
        )
        gemv_awq_dual_pack8_transposed_rotate_staged_bf16(
            x_dev.ptr, rot_a.ptr, rot_b.ptr, pa_dev.ptr, pb_dev.ptr,
            ta_dev.ptr, tb_dev.ptr, sa_dev.ptr, sb_dev.ptr,
            qwa_dev.ptr, qza_dev.ptr, qsa_dev.ptr,
            qwb_dev.ptr, qzb_dev.ptr, qsb_dev.ptr,
            out_dev.ptr, barrier_dev.ptr, rows, in_features,
            out_packed_a, out_packed_b, group_size, krot,
            library=awq_lib, runtime=_runtime,
        )
        _runtime.stream_synchronize(0)

        ref = np.concatenate(
            [
                _download(_runtime, ref_a, (rows, out_a), np.uint16),
                _download(_runtime, ref_b, (rows, out_b), np.uint16),
            ],
            axis=1,
        )
        got = _download(_runtime, out_dev, (rows, out_a + out_b), np.uint16)
        np.testing.assert_array_equal(got, ref)
        np.testing.assert_array_equal(
            _download(_runtime, rot_a, (rows, in_features), np.uint16),
            _download(_runtime, rot_ref_a, (rows, in_features), np.uint16),
        )
        np.testing.assert_array_equal(
            _download(_runtime, rot_b, (rows, in_features), np.uint16),
            _download(_runtime, rot_ref_b, (rows, in_features), np.uint16),
        )

        # Cumulative keyed launches reuse a zero-initialized barrier without a
        # memset and must stay bit-identical to the separate path.
        total_rotate = groups * 2 * rows
        for epoch in (1, 2, 3):
            gemv_awq_dual_pack8_transposed_rotate_staged_keyed_bf16(
                x_dev.ptr, rot_a.ptr, rot_b.ptr, pa_dev.ptr, pb_dev.ptr,
                ta_dev.ptr, tb_dev.ptr, sa_dev.ptr, sb_dev.ptr,
                qwa_dev.ptr, qza_dev.ptr, qsa_dev.ptr,
                qwb_dev.ptr, qzb_dev.ptr, qsb_dev.ptr,
                out_dev.ptr, keyed_barrier_dev.ptr, rows, in_features,
                out_packed_a, out_packed_b, group_size, krot,
                total_rotate * epoch, epoch,
                library=awq_lib, runtime=_runtime,
            )
            _runtime.stream_synchronize(0)
            np.testing.assert_array_equal(
                _download(_runtime, out_dev, (rows, out_a + out_b), np.uint16), ref
            )
    finally:
        _free(_runtime, bufs)


@pytest.mark.parametrize("rows", [1, 4])
def test_selected_dual_rotate_staged_fp16_matches_separate(_libs, _runtime, rows: int) -> None:
    from hipengine.kernels.hip_gfx1100.quant.paro_awq_gemv import (
        gemv_awq_selected_dual_pack8_transposed_fp16,
        gemv_awq_selected_dual_pack8_transposed_rotate_staged_fp16,
    )
    from hipengine.kernels.hip_gfx1100.rotary.paro_rotate import paro_rotate1_fp16

    awq_lib, rotate_lib, _ = _libs
    rng = np.random.default_rng(0x5E1EC7ED + rows)
    x_rows, in_features, group_size, krot = 1, 256, 128, 2
    out_packed_a, out_packed_b, num_experts = 16, 16, 4
    out_a, out_b = out_packed_a * 8, out_packed_b * 8
    groups = in_features // group_size

    x = (rng.standard_normal((x_rows, in_features)) * 0.05).astype(np.float16)
    pairs = _make_pairs(rng, krot, in_features, group_size)
    theta = rng.uniform(-1.0, 1.0, (krot, in_features // 2)).astype(np.float16)
    scales = rng.uniform(0.5, 1.5, in_features).astype(np.float16)
    selected = rng.integers(0, num_experts, size=rows, dtype=np.int64)
    qw_a = _packed_u4(rng, (num_experts, out_packed_a, in_features))
    qz_a = _packed_u4(rng, (num_experts, groups, out_packed_a))
    qs_a = rng.uniform(0.001, 0.04, (num_experts, groups, out_a)).astype(np.float16)
    qw_b = _packed_u4(rng, (num_experts, out_packed_b, in_features))
    qz_b = _packed_u4(rng, (num_experts, groups, out_packed_b))
    qs_b = rng.uniform(0.001, 0.04, (num_experts, groups, out_b)).astype(np.float16)

    bufs = []
    try:
        x_dev = _upload(_runtime, bufs, x)
        sel_dev = _upload(_runtime, bufs, selected)
        p_dev = _upload(_runtime, bufs, pairs)
        t_dev = _upload(_runtime, bufs, theta)
        sc_dev = _upload(_runtime, bufs, scales)
        qwa_dev = _upload(_runtime, bufs, qw_a)
        qza_dev = _upload(_runtime, bufs, qz_a)
        qsa_dev = _upload(_runtime, bufs, qs_a)
        qwb_dev = _upload(_runtime, bufs, qw_b)
        qzb_dev = _upload(_runtime, bufs, qz_b)
        qsb_dev = _upload(_runtime, bufs, qs_b)

        rot_ref = _alloc(_runtime, bufs, x_rows * in_features * 2)
        rot_dev = _alloc(_runtime, bufs, x_rows * in_features * 2)
        ref_dev = _alloc(_runtime, bufs, rows * (out_a + out_b) * 2)
        out_dev = _alloc(_runtime, bufs, rows * (out_a + out_b) * 2)
        barrier_dev = _alloc(_runtime, bufs, 8)

        # x_rows=1 broadcasts the single rotated row to every selected row.
        paro_rotate1_fp16(
            x_dev.ptr, rot_ref.ptr, p_dev.ptr, t_dev.ptr, sc_dev.ptr,
            x_rows, in_features, group_size, krot, library=rotate_lib, runtime=_runtime,
        )
        rot_ref_row = _download(_runtime, rot_ref, (1, in_features), np.float16)
        rot_ref_all = np.repeat(rot_ref_row, rows, axis=0)
        rot_ref_all_dev = _upload(_runtime, bufs, rot_ref_all)

        gemv_awq_selected_dual_pack8_transposed_fp16(
            rot_ref_all_dev.ptr, sel_dev.ptr,
            qwa_dev.ptr, qza_dev.ptr, qsa_dev.ptr,
            qwb_dev.ptr, qzb_dev.ptr, qsb_dev.ptr,
            ref_dev.ptr, x_rows, rows, in_features,
            out_packed_a, out_packed_b, num_experts, group_size,
            library=awq_lib, runtime=_runtime,
        )
        gemv_awq_selected_dual_pack8_transposed_rotate_staged_fp16(
            x_dev.ptr, rot_dev.ptr, sel_dev.ptr, p_dev.ptr, t_dev.ptr, sc_dev.ptr,
            qwa_dev.ptr, qza_dev.ptr, qsa_dev.ptr,
            qwb_dev.ptr, qzb_dev.ptr, qsb_dev.ptr,
            out_dev.ptr, barrier_dev.ptr,
            x_rows, rows, in_features,
            out_packed_a, out_packed_b, num_experts, group_size, krot,
            library=awq_lib, runtime=_runtime,
        )
        _runtime.stream_synchronize(0)

        np.testing.assert_array_equal(
            _download(_runtime, rot_dev, (x_rows, in_features), np.float16).view(np.uint16),
            rot_ref_row.view(np.uint16),
        )
        np.testing.assert_array_equal(
            _download(_runtime, out_dev, (rows, out_a + out_b), np.float16).view(np.uint16),
            _download(_runtime, ref_dev, (rows, out_a + out_b), np.float16).view(np.uint16),
        )
    finally:
        _free(_runtime, bufs)


@pytest.mark.parametrize("rows", [1, 4])
def test_selected_pack8_silu_rotate_staged_fp16_matches_separate(_libs, _runtime, rows: int) -> None:
    from hipengine.kernels.hip_gfx1100.fused.paro_silu import silu_mul_dual_out_fp16
    from hipengine.kernels.hip_gfx1100.quant.paro_awq_gemv import (
        gemv_awq_selected_pack8_transposed_fp16,
        gemv_awq_selected_pack8_transposed_silu_rotate_staged_fp16,
    )
    from hipengine.kernels.hip_gfx1100.rotary.paro_rotate import paro_rotate1_fp16

    awq_lib, rotate_lib, silu_lib = _libs
    rng = np.random.default_rng(0x51A0F16 + rows)
    in_features, group_size, krot, out_packed, num_experts = 256, 128, 2, 16, 4
    out_features = out_packed * 8
    groups = in_features // group_size

    gate_up = rng.uniform(-2.0, 2.0, (rows, 2 * in_features)).astype(np.float16)
    pairs = _make_pairs(rng, krot, in_features, group_size)
    theta = rng.uniform(-1.0, 1.0, (krot, in_features // 2)).astype(np.float16)
    scales = rng.uniform(0.5, 1.5, in_features).astype(np.float16)
    selected = rng.integers(0, num_experts, size=rows, dtype=np.int64)
    qw = _packed_u4(rng, (num_experts, out_packed, in_features))
    qz = _packed_u4(rng, (num_experts, groups, out_packed))
    qs = rng.uniform(0.001, 0.04, (num_experts, groups, out_features)).astype(np.float16)

    bufs = []
    try:
        gu_dev = _upload(_runtime, bufs, gate_up)
        sel_dev = _upload(_runtime, bufs, selected)
        p_dev = _upload(_runtime, bufs, pairs)
        t_dev = _upload(_runtime, bufs, theta)
        sc_dev = _upload(_runtime, bufs, scales)
        qw_dev = _upload(_runtime, bufs, qw)
        qz_dev = _upload(_runtime, bufs, qz)
        qs_dev = _upload(_runtime, bufs, qs)

        act_ref = _alloc(_runtime, bufs, rows * in_features * 2)
        rot_ref = _alloc(_runtime, bufs, rows * in_features * 2)
        ref_dev = _alloc(_runtime, bufs, rows * out_features * 2)
        act_dev = _alloc(_runtime, bufs, rows * in_features * 2)
        rot_dev = _alloc(_runtime, bufs, rows * in_features * 2)
        out_dev = _alloc(_runtime, bufs, rows * out_features * 2)
        barrier_dev = _alloc(_runtime, bufs, 8)

        silu_mul_dual_out_fp16(
            gu_dev.ptr, act_ref.ptr, rows, in_features,
            library=silu_lib, runtime=_runtime,
        )
        paro_rotate1_fp16(
            act_ref.ptr, rot_ref.ptr, p_dev.ptr, t_dev.ptr, sc_dev.ptr,
            rows, in_features, group_size, krot, library=rotate_lib, runtime=_runtime,
        )
        gemv_awq_selected_pack8_transposed_fp16(
            rot_ref.ptr, sel_dev.ptr, qw_dev.ptr, qz_dev.ptr, qs_dev.ptr, ref_dev.ptr,
            rows, in_features, out_packed, num_experts, group_size,
            library=awq_lib, runtime=_runtime,
        )
        gemv_awq_selected_pack8_transposed_silu_rotate_staged_fp16(
            gu_dev.ptr, rot_dev.ptr, sel_dev.ptr, p_dev.ptr, t_dev.ptr, sc_dev.ptr,
            qw_dev.ptr, qz_dev.ptr, qs_dev.ptr, out_dev.ptr, barrier_dev.ptr,
            rows, in_features, out_packed, num_experts, group_size, krot,
            library=awq_lib, runtime=_runtime,
        )
        _runtime.stream_synchronize(0)

        np.testing.assert_array_equal(
            _download(_runtime, out_dev, (rows, out_features), np.float16).view(np.uint16),
            _download(_runtime, ref_dev, (rows, out_features), np.float16).view(np.uint16),
        )
        np.testing.assert_array_equal(
            _download(_runtime, rot_dev, (rows, in_features), np.float16).view(np.uint16),
            _download(_runtime, rot_ref, (rows, in_features), np.float16).view(np.uint16),
        )
    finally:
        _free(_runtime, bufs)
