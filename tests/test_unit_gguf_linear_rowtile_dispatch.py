"""Raw prefill rows reuse weights through the rowtile owner; decode aliases do not."""

from __future__ import annotations

from hipengine.kernels.registry import KernelKey
from hipengine.runtime.gguf_linear import GGUFLinearDispatch, _rowtile_dispatch


def _base(variant: str = "prefill_f32_f32_out", quant: str = "gguf_q8_0", abi: str = "raw"):
    return GGUFLinearDispatch(KernelKey("hip_gfx1100", "linear", quant, variant), abi)


def test_supported_prefill_rows_use_rowtile() -> None:
    for variant, expected in (
        ("prefill_f32_f32_out", "rowtile_f32_f32_out"),
        ("prefill_bf16_bf16_out", "rowtile_bf16_bf16_out"),
    ):
        for rows in (2, 3, 4, 8):
            out = _rowtile_dispatch(
                _base(variant), rows=rows, in_features=2048, use_rowtile=True)
            assert out.key.variant == expected and out.abi == "raw"


def test_pack8_gemv_decode_variant_is_not_rewritten_to_rowtile() -> None:
    for rows in (2, 4, 8):
        base = _base("pack8_gemv_f32_f32_out")
        assert _rowtile_dispatch(
            base, rows=rows, in_features=2048, use_rowtile=True) is base


def test_rowtile_boundaries() -> None:
    for rows in (1, 9):
        base = _base()
        assert _rowtile_dispatch(base, rows=rows, in_features=2048, use_rowtile=True) is base
    base = _base()
    assert _rowtile_dispatch(base, rows=4, in_features=2048, use_rowtile=False) is base
    assert _rowtile_dispatch(base, rows=4, in_features=2047, use_rowtile=True) is base
    for variant in ("pack8_gemv_bf16_f32_out", "pack8_gemv_bf16_bf16_out"):
        other = _base(variant)
        assert _rowtile_dispatch(other, rows=4, in_features=2048, use_rowtile=True) is other
