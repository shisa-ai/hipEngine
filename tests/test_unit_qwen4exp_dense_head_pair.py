"""The two-head prefill leaf is limited to its measured initial-chunk scope."""

import pytest

from hipengine.kernels.hip_gfx1100.attention.paged_attn_decode import qwen4_qsa_dense_head_pair_spans
from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
from hipengine.kernels.registry import resolve
from hipengine.runtime import qwen4_exp_runner as rr


def test_gfx1151_registers_the_dense_head_pair_leaf():
    register_gfx1151_kernels()
    assert resolve(backend="hip_gfx1151", layer="qsa_dense_prefill", quant="bf16_kv",
                   variant="h256_head_pair_initial_spans_exact") is qwen4_qsa_dense_head_pair_spans


@pytest.mark.parametrize("start,rows,heads,capacity,registered,selected", [
    (0, 319, 16, 4352, True, False),
    (0, 320, 16, 4352, True, True),
    (0, 617, 16, 4352, True, True),
    (0, 768, 16, 4352, True, True),
    (0, 769, 16, 4352, True, False),
    (0, 2051, 16, 4352, True, False),
    (1, 512, 16, 4352, True, False),
    (0, 512, 24, 4352, True, False),
    (0, 512, 16, 1 << 22, True, False),
    (0, 512, 16, 4352, False, False),
])
def test_dense_head_pair_scope(monkeypatch, start, rows, heads, capacity, registered, selected):
    seen = []

    def present(key):
        seen.append(key)
        return registered

    monkeypatch.setattr(rr, 'is_registered', present)
    key = rr._qwen4_exp_qsa_dense_head_pair_key(
        'hip_gfx1151', start=start, rows=rows, block_size=256, query_heads=heads,
        kv_heads=2, head_dim=256, capacity=capacity,
    )
    if selected:
        assert key == rr.KernelKey('hip_gfx1151', 'qsa_dense_prefill', 'bf16_kv',
                                   'h256_head_pair_initial_spans_exact')
        assert seen == [key]
    else:
        assert key is None
