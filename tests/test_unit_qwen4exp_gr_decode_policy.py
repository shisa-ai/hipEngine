"""Fused GR decode admission depends on geometry, not a retired opt-out."""

import pytest

from hipengine.runtime.qwen4_exp_runner import _qwen4_exp_gr_decode_fused_enabled


@pytest.mark.parametrize("stale", ["0", "false", "1"])
@pytest.mark.parametrize("shape,expected", [
    ((1, 4, 2560, 320), True),
    ((1, 4, 512, 64), True),
    ((2, 4, 512, 64), False),
    ((1, 2, 512, 64), False),
    ((1, 4, 513, 64), False),
    ((1, 4, 512, 0), False),
    ((1, 4, 512, 65), False),
])
def test_gr_decode_fusion_ignores_retired_environment(monkeypatch, stale, shape, expected):
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GR_DECODE_FUSED", stale)
    assert _qwen4_exp_gr_decode_fused_enabled(*shape) is expected


def test_gfx1100_registers_rank_256_gr_decode_grid():
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as k
    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels
    from hipengine.kernels.registry import resolve

    register_qwen4_exp_kernels()
    for variant, expected in (
        (k.GR_DOWN_K256_COL2_DPP_VARIANT, k.qwen4_exp_gr_down_k256_col2_dpp_decode),
        (k.GR_UP_K256_DPP_VARIANT, k.qwen4_exp_gr_up_mean_k256_dpp_decode),
    ):
        assert resolve(backend='hip_gfx1100', layer='gr_decode', quant='gguf_q8_0',
                       variant=variant) is expected


def test_gfx1100_registers_fixed_q8_decode():
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as k
    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels
    from hipengine.kernels.registry import resolve

    register_qwen4_exp_kernels()
    assert resolve(
        backend='hip_gfx1100', layer='linear', quant='gguf_q8_0',
        variant=k.Q8_FIXED_DECODE_VARIANT,
    ) is k.gguf_q8_0_pack8_gemv_fixed_dpp_f32_f32_out


@pytest.mark.parametrize('rows', [0, 65536])
def test_gr_row_grid_rejects_invalid_height(rows):
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as k

    with pytest.raises(ValueError, match='rows'):
        k.qwen4_exp_gr_down_k256_col2_dpp_decode(0, 0, 0, 0, 0, rows, 8192, 256, 0.25)
    with pytest.raises(ValueError, match='rows'):
        k.qwen4_exp_gr_up_mean_k256_dpp_decode(0, 0, 0, 0, rows, 4, 2048, 256)
