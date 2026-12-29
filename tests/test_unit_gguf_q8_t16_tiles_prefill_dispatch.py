"""Dual-resident Q8 projections retain the repaired T16 WMMA prefill owner."""

from types import SimpleNamespace

import pytest

from hipengine.kernels.registry import KernelKey, _KERNELS
from hipengine.runtime.gguf_linear import (
    GGUFLinearDispatch,
    _q8_t16_tiles_prefill_dispatch,
    _q8_t16_tiles_small_rows_dispatch,
    clear_gguf_linear_dispatch_cache,
    launch_gguf_linear,
)


@pytest.mark.parametrize("rows", [2, 4, 17, 128])
@pytest.mark.parametrize("tiles", [False, True])
def test_dual_resident_wmma_uses_t16_when_available(monkeypatch, rows, tiles):
    target = KernelKey("hip_gfx1100", "linear", "gguf_q8_0_t16_v1", "t16_wmma_prefill_bf16_bf16_out")
    monkeypatch.setitem(_KERNELS, target, lambda *a, **kw: None)
    base = GGUFLinearDispatch(KernelKey("hip_gfx1100", "linear", "gguf_q8_0",
                                       "wmma_prefill_bf16_bf16_out"), "wmma_raw")
    weight = SimpleNamespace(has_allocation=lambda name: tiles and name == "tiles")
    got = _q8_t16_tiles_prefill_dispatch(base, weight=weight, rows=rows,
                                        in_features=256, out_features=256)
    if tiles:
        assert got.key == target
        assert got.abi == "t16"
    else:
        assert got is base


@pytest.mark.parametrize("rows", [9, 17, 128])
def test_launch_dual_resident_prefill_reads_tiles_after_wmma_selection(monkeypatch, rows):
    from tests.test_unit_gguf_q8_t16_tiles_decode_dispatch import _Weight

    target = KernelKey("hip_gfx1100", "linear", "gguf_q8_0_t16_v1",
                       "t16_wmma_prefill_bf16_bf16_out")
    calls = []
    monkeypatch.setitem(_KERNELS, target, lambda *a, **kw: calls.append(a))
    clear_gguf_linear_dispatch_cache()
    launch_gguf_linear(
        _Weight(tiles=True), x_ptr=100, out_ptr=200, rows=rows,
        in_features=256, out_features=256, use_wmma_prefill=True,
        runtime="fake-runtime", stream=7,
    )
    assert calls == [(100, 14, 200, rows, 256, 256)]


_GEMV = KernelKey("hip_gfx1100", "linear", "gguf_q8_0_t16_v1", "t16_gemv_decode_bf16_bf16_out")
_SMALL_BATCH = KernelKey(
    "hip_gfx1100", "linear", "gguf_q8_0_t16_v1",
    "small_batch_iu8_wmma_w8_bf16_bf16_out",
)
_RAW_PREFILL = GGUFLinearDispatch(
    KernelKey("hip_gfx1100", "linear", "gguf_q8_0", "prefill_bf16_bf16_out"), "raw")
_T16_WMMA = GGUFLinearDispatch(
    KernelKey("hip_gfx1100", "linear", "gguf_q8_0_t16_v1", "t16_wmma_prefill_bf16_bf16_out"), "t16")


def _small_rows(dispatch, *, rows, out_features=2816, tiles=True, quant_key="gguf_q8_0"):
    from tests.test_unit_gguf_q8_t16_tiles_decode_dispatch import _Weight

    weight = _Weight(tiles=tiles)
    weight.spec.quant_key = quant_key
    return _q8_t16_tiles_small_rows_dispatch(
        dispatch, weight=weight, rows=rows, in_features=4096, out_features=out_features)


@pytest.mark.parametrize("rows", [2, 3])
@pytest.mark.parametrize("source", [_RAW_PREFILL, _T16_WMMA])
def test_two_and_three_rows_take_the_one_row_gemv(rows, source):
    got = _small_rows(source, rows=rows)
    assert got.key == _GEMV
    assert got.abi == "t16"


@pytest.mark.parametrize("rows", [4, 5, 8])
@pytest.mark.parametrize("source", [_RAW_PREFILL, _T16_WMMA])
def test_four_to_eight_rows_take_the_iu8_small_batch(rows, source):
    got = _small_rows(source, rows=rows)
    assert got.key == _SMALL_BATCH
    assert got.abi == "t16"


@pytest.mark.parametrize("in_features, out_features, expected", [
    (4096, 2816, _SMALL_BATCH),
    (4096, 24, _RAW_PREFILL),
    (4096, 23, _RAW_PREFILL),
    (4080, 2816, _GEMV),
])
def test_small_batch_requires_t16_alignment(in_features, out_features, expected):
    from tests.test_unit_gguf_q8_t16_tiles_decode_dispatch import _Weight

    weight = _Weight(tiles=True)
    weight.spec.quant_key = "gguf_q8_0"
    got = _q8_t16_tiles_small_rows_dispatch(
        _RAW_PREFILL, weight=weight, rows=5,
        in_features=in_features, out_features=out_features,
    )
    if isinstance(expected, KernelKey):
        assert got.key == expected
    else:
        assert got is expected


@pytest.mark.parametrize("rows", [1, 9, 64])
def test_rows_outside_two_to_eight_keep_their_route(rows):
    assert _small_rows(_RAW_PREFILL, rows=rows) is _RAW_PREFILL
    assert _small_rows(_T16_WMMA, rows=rows) is _T16_WMMA


@pytest.mark.parametrize("rows, expected", [(2, _GEMV), (4, _SMALL_BATCH),
                                            (5, _SMALL_BATCH), (8, _SMALL_BATCH)])
def test_small_batch_owns_four_to_eight_rows_at_any_width(rows, expected):
    got = _small_rows(_T16_WMMA, rows=rows, out_features=8192)
    assert got.key == expected
    # Disabling ordinary WMMA prefill alone does not request exact rows.
    assert _small_rows(_RAW_PREFILL, rows=rows, out_features=8192).key == expected


@pytest.mark.parametrize("rows", [3, 4, 6, 8, 9, 36])
def test_exact_rows_share_the_decode_gemv_without_changing_prefill(monkeypatch, rows):
    from hipengine.kernels.hip_gfx1100.gemma4.gemma4_layer import gemma4_project
    from tests.test_unit_gguf_q8_t16_tiles_decode_dispatch import _Weight

    calls = []
    for key in (_GEMV, _SMALL_BATCH, _T16_WMMA.key):
        def record(*args, key=key, **kwargs):
            calls.append((key, args, kwargs["stream"]))
        monkeypatch.setitem(_KERNELS, key, record)
    clear_gguf_linear_dispatch_cache()
    weight = _Weight(tiles=True)
    prefill = _GEMV if rows < 4 else _SMALL_BATCH if rows <= 8 else _T16_WMMA.key
    # The same weight, dimensions and addresses serve prefill and verification.
    for wmma, expected in ((True, prefill), (False, _GEMV), (True, prefill)):
        calls.clear()
        gemma4_project(100, weight, 200, rows, 256, 256, stream=7, use_wmma_prefill=wmma)
        assert calls == [(expected, (100, 14, 200, rows, 256, 256), 7)]


def test_only_tiles_backed_q8_0_and_t16_are_routed():
    assert _small_rows(_RAW_PREFILL, rows=5, tiles=False) is _RAW_PREFILL
    assert _small_rows(_RAW_PREFILL, rows=5, quant_key="gguf_q8_0_t16_v1").key == _SMALL_BATCH
    other = GGUFLinearDispatch(
        KernelKey("hip_gfx1100", "linear", "gguf_q8_0", "pack8_gemv_bf16_bf16_out"), "raw")
    assert _small_rows(other, rows=5) is other


@pytest.mark.parametrize("use_wmma", [False, True])
@pytest.mark.parametrize("rows, key", [(3, _GEMV), (5, _SMALL_BATCH)])
def test_launch_runs_small_blocks_on_the_selected_owner(
    monkeypatch, use_wmma, rows, key,
):
    from tests.test_unit_gguf_q8_t16_tiles_decode_dispatch import _Weight

    calls = []
    monkeypatch.setitem(_KERNELS, key, lambda *a, **kw: calls.append(a))
    clear_gguf_linear_dispatch_cache()
    launch_gguf_linear(
        _Weight(tiles=True), x_ptr=100, out_ptr=200, rows=rows,
        in_features=256, out_features=256, use_wmma_prefill=use_wmma,
        runtime="fake-runtime", stream=7,
    )
    assert calls == [(100, 14, 200, rows, 256, 256)]
