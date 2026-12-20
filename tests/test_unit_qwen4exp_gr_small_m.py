from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.kernels.registry import KernelKey
from hipengine.runtime import qwen4_exp_runner as runner


def _route(monkeypatch, *, rows=5, branches=4, hidden=2048, low_rank=256,
           verify_scope=True, partial_bytes=1 << 20, registered=True,
           down_quant="gguf_q8_0", up_quant="gguf_q8_0", inject_quant="f32",
           backend="hip_gfx1151"):
    monkeypatch.setattr(runner, "is_registered", lambda key: registered)
    return runner._qwen4_exp_gr_small_m_wmma_route(
        rows=rows, branches=branches, hidden=hidden, low_rank=low_rank,
        backend=backend, down_quant=down_quant, up_quant=up_quant,
        inject_quant=inject_quant, verify_scope=verify_scope,
        partial_bytes=partial_bytes,
    )


def test_small_m_route_requires_verify_scope_and_rows_2_to_8(monkeypatch):
    assert _route(monkeypatch, verify_scope=False) == (None, None, 0)
    assert _route(monkeypatch, rows=1) == (None, None, 0)
    assert _route(monkeypatch, rows=9) == (None, None, 0)
    assert _route(monkeypatch, registered=False) == (None, None, 0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("branches", 2), ("hidden", 2047), ("low_rank", 255),
        ("down_quant", "gguf_q4_k"), ("up_quant", "gguf_q4_k"),
        ("inject_quant", "gguf_q8_0"),
    ],
)
def test_small_m_route_rejects_unsupported_capabilities(monkeypatch, field, value):
    kwargs = {field: value}
    assert _route(monkeypatch, **kwargs) == (None, None, 0)


def test_k256_geometry_selects_wmma_at_measured_row_thresholds(monkeypatch):
    down, up, split = _route(monkeypatch, rows=2, hidden=2048, low_rank=256)
    assert down is None and up is None and split == 0
    down, up, split = _route(monkeypatch, rows=3, hidden=2048, low_rank=256)
    assert down is None and up.variant == "gr_up_mean_wmma_small_m" and split == 8
    down, up, split = _route(monkeypatch, rows=4, hidden=2048, low_rank=256)
    assert down is None and up.variant == "gr_up_mean_wmma_small_m"
    down, up, split = _route(monkeypatch, rows=5, hidden=2048, low_rank=256)
    assert down.variant == "gr_down_inject_wmma_small_m"
    assert up.variant == "gr_up_mean_wmma_small_m"
    assert split == 8


def test_k320_geometry_selects_up_from_row_two_and_down_from_row_four(monkeypatch):
    down, up, _ = _route(monkeypatch, rows=2, hidden=2560, low_rank=320)
    assert down is None and up.variant == "gr_up_mean_wmma_small_m"
    down, up, _ = _route(monkeypatch, rows=3, hidden=2560, low_rank=320)
    assert down is None and up.variant == "gr_up_mean_wmma_small_m"
    down, up, _ = _route(monkeypatch, rows=4, hidden=2560, low_rank=320)
    assert down.variant == "gr_down_inject_wmma_small_m"
    assert up.variant == "gr_up_mean_wmma_small_m"


def test_generic_geometry_uses_wmma_from_row_four_down_and_row_three_up(monkeypatch):
    down, up, _ = _route(monkeypatch, rows=3, hidden=1536, low_rank=192)
    assert down is None and up.variant == "gr_up_mean_wmma_small_m"
    down, up, _ = _route(monkeypatch, rows=4, hidden=1536, low_rank=192)
    assert down.variant == "gr_down_inject_wmma_small_m"
    assert up.variant == "gr_up_mean_wmma_small_m"


def test_partial_capacity_disables_down_but_keeps_up(monkeypatch):
    # 8 splits * 5 rows * 256 low-rank * 4 bytes = 40960 bytes.
    down, up, _ = _route(monkeypatch, rows=5, partial_bytes=40959)
    assert down is None and up.variant == "gr_up_mean_wmma_small_m"
    down, up, _ = _route(monkeypatch, rows=5, partial_bytes=40960)
    assert down is not None and up is not None


def test_missing_individual_leaf_falls_back_independently(monkeypatch):
    def registered(key):
        return key.variant != "gr_down_inject_wmma_small_m"

    monkeypatch.setattr(runner, "is_registered", registered)
    down, up, split = runner._qwen4_exp_gr_small_m_wmma_route(
        rows=5, branches=4, hidden=2048, low_rank=256,
        backend="hip_gfx1151", down_quant="gguf_q8_0", up_quant="gguf_q8_0",
        inject_quant=None, verify_scope=True, partial_bytes=1 << 20,
    )
    assert down is None and up.variant == "gr_up_mean_wmma_small_m"
    assert split == 8
