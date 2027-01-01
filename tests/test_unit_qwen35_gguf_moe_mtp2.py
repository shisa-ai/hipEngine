from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.core.dtype import DType
from hipengine.core.memory import DeviceBuffer
from hipengine.core.specdec2_scope import moe_physical_c2_numerics_session
from hipengine.generation.qwen35_gguf_moe_mtp2 import create_qwen35_gguf_moe_mtp2_adapter
from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter
from hipengine.generation.qwen35_gguf_mtp2_registry import (
    register_builtin_gguf_mtp2_adapters,
    resolve_gguf_mtp2_adapter,
)
from hipengine.runtime.gguf_native_spec_cycle import native_target_attention_mode
from hipengine.runtime.qwen35_gguf_runner import _gguf_verify_f32_residual_enabled


def test_moe_physical_c2_numerics_scope_is_request_local(monkeypatch) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_VERIFY_F32_RESIDUAL", "1")

    assert _gguf_verify_f32_residual_enabled() is True
    with moe_physical_c2_numerics_session(True):
        assert _gguf_verify_f32_residual_enabled() is False
    assert _gguf_verify_f32_residual_enabled() is True


@pytest.mark.parametrize("fail_index", (0, 1))
def test_shared_dense_kv_allocation_rolls_back_partial_failure(monkeypatch, fail_index):
    from hipengine.core import memory
    from hipengine.generation.qwen35_gguf import _allocate_mtp_dense_kv

    allocated, freed = [], []
    runtime = object()

    def allocate(nbytes, *, runtime):
        if len(allocated) == fail_index:
            raise MemoryError("injected draft allocation failure")
        buffer = SimpleNamespace(ptr=17, nbytes=nbytes)
        allocated.append(buffer)
        return buffer

    monkeypatch.setattr(memory, "malloc", allocate)
    monkeypatch.setattr(memory, "free", lambda buffer, **kwargs: freed.append(buffer))
    with pytest.raises(MemoryError, match="injected draft allocation failure"):
        _allocate_mtp_dense_kv(runtime=runtime, capacity=37, qk_head_dim=128)
    assert freed == list(reversed(allocated))


@pytest.mark.parametrize("capacity", [1, 2, 8])
@pytest.mark.parametrize("bound", [False, True])
def test_moe_factory_binds_the_shared_adapter_at_every_width(capacity, bound) -> None:
    from hipengine.core.specdec2_scope import PhysicalTargetArithmeticPlan
    owner = SimpleNamespace(
        capacity=capacity,
        generator=SimpleNamespace(
            execution_profile=SimpleNamespace(value="production"),
            backend="hip_gfx1100",
        ),
    )
    if bound:
        owner.generator.physical_target_arithmetic = PhysicalTargetArithmeticPlan(
            disable_f32_residual=False, pairreuse=True, exact_linear=False,
        )
    kwargs = {
        "enabled": True,
        "target_verify_mode": "native",
        "candidate_budget": 2,
        "quant": "gguf_q4_k_m",
    }

    adapter = create_qwen35_gguf_moe_mtp2_adapter(owner, **kwargs)

    assert isinstance(adapter, Qwen35GGUFMTP2Adapter)
    assert adapter.production_physical_extra_rowtiles is False
    assert adapter.production_physical_q5_rowtile is False
    assert adapter.production_physical_q6_rowtile is False
    assert adapter.physical_target_rows.extra_q4_rowtiles is False
    assert adapter.physical_target_rows.q5_rowtiles is False
    assert adapter.physical_target_rows.q6_rowtiles is False
    assert adapter.physical_target_arithmetic.disable_f32_residual is (not bound)
    assert adapter.physical_target_arithmetic.pairreuse is True
    assert adapter.physical_target_arithmetic.exact_linear is (not bound)
    if bound:
        assert adapter.physical_target_arithmetic is owner.generator.physical_target_arithmetic
    from dataclasses import FrozenInstanceError
    with pytest.raises(FrozenInstanceError):
        adapter.physical_target_arithmetic.exact_linear = False
    assert adapter.target_key == "qwen_moe_gguf"
    assert adapter.provider_key == "qwen_nextn_moe"
    assert adapter.policy_prefix == "moe-nextn"


def test_moe_factory_prefers_unified_arithmetic_over_legacy_view():
    from hipengine.core.specdec2_scope import PhysicalTargetArithmeticPlan
    from hipengine.generation.physical_target_rows import bind_physical_target_plan

    generator = SimpleNamespace(backend="hip_gfx1151", execution_profile="production")
    arithmetic = PhysicalTargetArithmeticPlan(False, True, False)
    bind_physical_target_plan(
        generator, "hip_gfx1151", "production", arithmetic=arithmetic,
    )
    generator.physical_target_arithmetic = PhysicalTargetArithmeticPlan()
    adapter = create_qwen35_gguf_moe_mtp2_adapter(
        SimpleNamespace(capacity=2, generator=generator), enabled=True,
        target_verify_mode="native", candidate_budget=2, quant="gguf_q4_k_m",
    )
    assert adapter.physical_target_arithmetic is arithmetic


def test_builtin_registry_exposes_distinct_dense_and_moe_factories() -> None:
    register_builtin_gguf_mtp2_adapters()

    assert resolve_gguf_mtp2_adapter("dense_nextn").__name__ == "Qwen35GGUFMTP2Adapter"
    assert (
        resolve_gguf_mtp2_adapter("moe_nextn")
        is create_qwen35_gguf_moe_mtp2_adapter
    )


def test_moe_dense_kv_size_helper_matches_what_the_allocator_allocates(monkeypatch) -> None:
    """The priced bytes are the allocated bytes, not a second estimate."""

    from hipengine.generation import qwen35_gguf as gguf

    allocated: list[int] = []

    def fake_malloc(nbytes, *, runtime):
        allocated.append(int(nbytes))
        return DeviceBuffer(ptr=0x1000, nbytes=int(nbytes))

    monkeypatch.setattr("hipengine.core.memory.malloc", fake_malloc)
    key_cache, value_cache, buffers = gguf._allocate_mtp_dense_kv(
        runtime=SimpleNamespace(), capacity=64, qk_head_dim=128, kv_heads=2
    )

    priced = gguf._mtp_dense_kv_nbytes(capacity=64, qk_head_dim=128, kv_heads=2)
    assert priced == sum(allocated) == int(key_cache.nbytes) + int(value_cache.nbytes)
    assert len(buffers) == 2


@pytest.mark.parametrize(
    ("moe", "storage", "position", "mode", "backend"),
    [
        (True, DType.BF16, 300, "bulk", "hip_gfx1151"),
        (True, DType.BF16, 1020, "bulk", "hip_gfx1151"),
        (True, DType.BF16, 1021, "native", "hip_gfx1151"),  # These rows cross 1,024.
        (True, DType.BF16, 1500, "native", "hip_gfx1151"),
        (True, DType.BF16, 300, "bulk", "hip_gfx1100"),
        (True, DType.BF16, 1020, "bulk", "hip_gfx1100"),
        (True, DType.BF16, 1021, "native", "hip_gfx1100"),
        (True, DType.BF16, 1500, "native", "hip_gfx1100"),
        (True, DType.INT8_PER_TOKEN_HEAD, 300, "native", "hip_gfx1100"),
        (False, DType.BF16, 300, "native", "hip_gfx1100"),
        (True, DType.INT8_PER_TOKEN_HEAD, 300, "native", "hip_gfx1151"),
        (False, DType.BF16, 300, "native", "hip_gfx1151"),
    ],
)
def test_only_short_moe_verification_uses_bulk_attention(
    moe, storage, position, mode, backend
) -> None:
    config = SimpleNamespace(is_moe=moe, head_count=16, head_count_kv=2, key_length=256)
    session = SimpleNamespace(
        backend=backend, position=position, kv_storage_dtype=storage,
        scratch=SimpleNamespace(max_positions=4096, block_size=256),
        runner=SimpleNamespace(weights=SimpleNamespace(config=config)),
    )
    assert native_target_attention_mode(session, rows=3) == mode
