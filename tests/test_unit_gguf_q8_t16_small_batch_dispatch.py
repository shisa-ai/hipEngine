"""Routing tests for the Q8T16 rows 4-8 iu8-WMMA small-batch owner.

The small-batch kernel owns 4-8 row verify/short-prefill blocks for resident
Q8_0 T16 projections: single, split-output dual, concatenated dual, and
split-output triple.  Rows 2-3 keep the faster per-row GEMV, rows > 8 keep the
existing prefill owners, and explicit thread overrides or T16 alignment misses
fall back to the incumbent owner.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

import hipengine.runtime.gguf_linear as gl
from hipengine.kernels.registry import KernelKey, _KERNELS
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_GGUF_Q8_0_T16

_Q8 = "gguf_q8_0_t16_v1"
_SMALL_BATCH = KernelKey(
    "hip_gfx1100", "linear", _Q8, "small_batch_iu8_wmma_w8_bf16_bf16_out"
)
_DUAL_SMALL_BATCH = KernelKey(
    "hip_gfx1100", "linear", _Q8, "small_batch_iu8_wmma_w8_dual_bf16_bf16_out"
)
_CONCAT_SMALL_BATCH = KernelKey(
    "hip_gfx1100", "linear", _Q8, "small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out"
)
_TRIPLE_SMALL_BATCH = KernelKey(
    "hip_gfx1100", "linear", _Q8, "small_batch_iu8_wmma_w8_triple_bf16_bf16_out"
)
_GEMV = KernelKey("hip_gfx1100", "linear", _Q8, "t16_gemv_decode_bf16_bf16_out")
_DUAL_GEMV = KernelKey("hip_gfx1100", "linear", _Q8, "t16_dual_gemv_decode_bf16_bf16_out")
_DUAL_CONCAT = KernelKey(
    "hip_gfx1100", "linear", _Q8, "t16_dual_gate_up_gemv_decode_bf16_bf16_out"
)
_TRIPLE_GEMV = KernelKey(
    "hip_gfx1100", "linear", _Q8, "t16_triple_gemv_decode_bf16_bf16_out"
)


def _fake_weight(
    *,
    out_features: int = 4096,
    in_features: int = 2048,
    slot_path: str = "layers.0.attn_q",
):
    tiles_shape = (out_features // 16, in_features // 32, 544)
    tiles_nbytes = math.prod(tiles_shape)
    allocations = {
        "tiles": SimpleNamespace(
            tensor=SimpleNamespace(ptr=14, shape=tiles_shape),
            buffer=SimpleNamespace(nbytes=tiles_nbytes),
        ),
    }
    spec = SimpleNamespace(
        layout=LAYOUT_GGUF_Q8_0_T16,
        quant_key=_Q8,
        slot_path=slot_path,
        source=SimpleNamespace(shape=(out_features, in_features)),
    )

    class Weight:
        def __init__(self) -> None:
            self.spec = spec
            self.allocations = allocations

        def has_allocation(self, name: str) -> bool:
            return name in allocations

        def allocation(self, name: str = "raw"):
            return allocations[name]

    return Weight()


@pytest.mark.parametrize("rows", [4, 5, 8])
def test_single_rows_four_to_eight_route_to_small_batch(monkeypatch, rows) -> None:
    calls = []
    monkeypatch.setitem(_KERNELS, _SMALL_BATCH, lambda *a, **kw: calls.append((a, kw)))
    gl.clear_gguf_linear_dispatch_cache()
    weight = _fake_weight()
    gl.launch_gguf_linear(
        weight, x_ptr=100, out_ptr=200, rows=rows, in_features=2048,
        out_features=4096, runtime="runtime-sentinel", stream=7,
    )
    assert calls == [
        ((100, 14, 200, rows, 2048, 4096), {"stream": 7, "runtime": "runtime-sentinel"})
    ]


@pytest.mark.parametrize("rows", [2, 3])
def test_single_rows_two_and_three_keep_the_gemv(monkeypatch, rows) -> None:
    calls = []
    monkeypatch.setitem(_KERNELS, _GEMV, lambda *a, **kw: calls.append(a))
    gl.clear_gguf_linear_dispatch_cache()
    gl.launch_gguf_linear(
        _fake_weight(), x_ptr=100, out_ptr=200, rows=rows, in_features=2048,
        out_features=4096, runtime="runtime-sentinel",
    )
    assert calls == [(100, 14, 200, rows, 2048, 4096)]


@pytest.mark.parametrize("rows", [4, 8])
def test_dual_pair_rows_four_to_eight_route_to_small_batch(monkeypatch, rows) -> None:
    calls = []
    monkeypatch.setattr(
        gl, "gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_bf16_bf16_out",
        lambda *a, **kw: calls.append((a, kw)),
    )
    gl.clear_gguf_linear_dispatch_cache()
    assert gl.launch_gguf_linear_pair(
        _fake_weight(out_features=8192), _fake_weight(out_features=4096),
        x_ptr=100, out_a_ptr=200, out_b_ptr=300, rows=rows, in_features=2048,
        out_features=8192, out_features_b=4096, runtime="runtime-sentinel", stream=7,
    )
    assert calls == [
        ((100, 14, 14, 200, 300, rows, 2048, 8192, 4096),
         {"stream": 7, "runtime": "runtime-sentinel"})
    ]


def test_dual_pair_rows_three_keeps_the_exact_gemv(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        gl, "gguf_q8_0_t16_dual_gemv_decode_bf16_bf16_out",
        lambda *a, **kw: calls.append((a, kw)),
    )
    gl.clear_gguf_linear_dispatch_cache()
    assert gl.launch_gguf_linear_pair(
        _fake_weight(out_features=8192), _fake_weight(out_features=4096),
        x_ptr=100, out_a_ptr=200, out_b_ptr=300, rows=3, in_features=2048,
        out_features=8192, out_features_b=4096, runtime="runtime-sentinel", stream=7,
    )
    assert calls == [
        ((100, 14, 14, 200, 300, 3, 2048, 8192, 4096),
         {"threads": 0, "stream": 7, "runtime": "runtime-sentinel"})
    ]


@pytest.mark.parametrize("rows", [4, 8])
def test_concat_pair_rows_four_to_eight_route_to_small_batch(monkeypatch, rows) -> None:
    calls = []
    monkeypatch.setattr(
        gl, "gguf_q8_0_t16_small_batch_iu8_wmma_w8_dual_concat_bf16_bf16_out",
        lambda *a, **kw: calls.append((a, kw)),
    )
    gl.clear_gguf_linear_dispatch_cache()
    assert gl.launch_gguf_linear_pair_concat(
        _fake_weight(out_features=512), _fake_weight(out_features=512),
        x_ptr=100, out_ptr=200, rows=rows, in_features=2048, out_features=512,
        runtime="runtime-sentinel", stream=7,
    )
    assert calls == [
        ((100, 14, 14, 200, rows, 2048, 512, 512),
         {"stream": 7, "runtime": "runtime-sentinel"})
    ]


@pytest.mark.parametrize("rows", [4, 8])
def test_triple_rows_four_to_eight_route_to_small_batch(monkeypatch, rows) -> None:
    calls = []
    monkeypatch.setattr(
        gl, "gguf_q8_0_t16_small_batch_iu8_wmma_w8_triple_bf16_bf16_out",
        lambda *a, **kw: calls.append((a, kw)),
    )
    gl.clear_gguf_linear_dispatch_cache()
    weights = (
        _fake_weight(out_features=8192, slot_path="layers.0.attn_q"),
        _fake_weight(out_features=512, slot_path="layers.0.attn_k"),
        _fake_weight(out_features=512, slot_path="layers.0.attn_v"),
    )
    assert gl.launch_gguf_linear_triple(
        *weights, x_ptr=100, out_a_ptr=200, out_b_ptr=300, out_c_ptr=400,
        rows=rows, in_features=2048, out_features=8192,
        out_features_b=512, out_features_c=512,
        runtime="runtime-sentinel", stream=7,
    )
    assert calls == [
        ((100, 14, 14, 14, 200, 300, 400, rows, 2048, 8192, 512, 512),
         {"stream": 7, "runtime": "runtime-sentinel"})
    ]


@pytest.mark.parametrize("kwargs, expected_operation", [
    ({"threads": 64}, "q8_t16_dual_split"),
    ({"in_features": 2040}, "q8_t16_dual_split"),
])
def test_pair_small_batch_declines_on_override_or_alignment(
    monkeypatch, kwargs, expected_operation,
) -> None:
    gl.clear_gguf_linear_dispatch_cache()
    monkeypatch.setenv("HIPENGINE_GGUF_Q8_T16_PAIR_ROWTILE", "0")
    plan = gl._resolve_gguf_linear_pair_plan(
        _fake_weight(out_features=8192), _fake_weight(out_features=4096),
        rows=5, out_features=8192, out_features_b=4096,
        use_wmma_prefill=False, **{"in_features": 2048, **kwargs},
    )
    assert plan.operation == expected_operation
    assert plan.q8_split_mode == "exact"
