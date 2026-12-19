from __future__ import annotations

from hipengine.kernels.hip_gfx1100.attention.flash_prefill_wmma import (
    flash_prefill_wmma_admits,
    qwen35_flash_prefill_wmma_bf16_head_major,
)


def test_flash_prefill_wmma_admits_geometry_and_bounds() -> None:
    assert flash_prefill_wmma_admits(
        rows=8,
        start=0,
        capacity=8,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
    ) is None
    assert flash_prefill_wmma_admits(
        rows=1,
        start=4096,
        capacity=4097,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
    ) is None
    assert flash_prefill_wmma_admits(
        rows=0,
        start=0,
        capacity=8,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
    ) is not None
    assert flash_prefill_wmma_admits(
        rows=8,
        start=8,
        capacity=15,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
    ) is not None
    assert flash_prefill_wmma_admits(
        rows=8,
        start=0,
        capacity=8,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim=256,
    ) is not None


def test_flash_prefill_wmma_registered_on_gfx1151() -> None:
    import hipengine.kernels.hip_gfx1151  # noqa: F401 - registers backend aliases
    from hipengine.kernels.registry import resolve

    fn = resolve(
        backend="hip_gfx1151",
        layer="full_attn_prefill",
        quant="gguf_qwen35",
        variant="flash_prefill_wmma_bf16_head_major",
        missing="none",
    )
    assert fn is qwen35_flash_prefill_wmma_bf16_head_major
