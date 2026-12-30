from __future__ import annotations

from types import SimpleNamespace

from hipengine.kernels.backends import backend_package_capability
from hipengine.runtime.gguf_native_spec_cycle import native_target_attention_mode
from hipengine.speculative.registry import (
    SpeculativeProviderKey,
    register_builtin_speculative_providers,
    registered_speculative_providers,
    resolve_speculative_provider_candidate_budget,
)


def test_gfx1100_keeps_the_fixed_mtp_depth_and_staged_moe_verification():
    assert backend_package_capability("hip_gfx1100", "GGUF_MTP_CONFIDENT_EXTRA_DRAFTS") == 0
    assert backend_package_capability("hip_gfx1151", "GGUF_MTP_CONFIDENT_EXTRA_DRAFTS") == 2
    assert backend_package_capability("hip_gfx1100", "GGUF_MOE_STAGE_VERIFY_ROWS") is True
    assert backend_package_capability("hip_gfx1100", "GGUF_MOE_VERIFY_BULK_ATTENTION") is False
    assert backend_package_capability("hip_gfx1151", "GGUF_MOE_VERIFY_BULK_ATTENTION") is True

    config = SimpleNamespace(is_moe=True, head_count=16, head_count_kv=2, key_length=256)
    session = SimpleNamespace(
        backend="hip_gfx1100", position=300, kv_storage_dtype="bf16",
        scratch=SimpleNamespace(max_positions=4096, block_size=256),
        runner=SimpleNamespace(weights=SimpleNamespace(config=config)),
    )
    assert native_target_attention_mode(session, rows=3) == "native"


def test_gfx1100_publishes_measured_shared_check_costs():
    costs = backend_package_capability("hip_gfx1100", "GGUF_SHARED_TARGET_CHECK_COSTS")
    assert set(costs["rows"]) == set(range(1, 33))
    values = [costs["rows"][rows] for rows in range(1, 33)]
    assert all(value > 0 for value in values)
    assert costs["rows"][8] < costs["rows"][9] < costs["rows"][32]
    assert costs["request"] > 0


def test_gfx1100_dflash2_provider_is_registered_for_qwen35_gguf():
    register_builtin_speculative_providers()
    key = SpeculativeProviderKey(
        provider="dflash2", target_model="qwen3_5_gguf",
        backend="hip_gfx1100", quant="gguf_q4_k_m",
    )
    assert key in registered_speculative_providers()
    assert resolve_speculative_provider_candidate_budget(
        "dflash2", target_model="qwen3_5_gguf",
        backend="hip_gfx1100", quant="gguf_q4_k_m",
    ) == 7


def test_gfx1100_bf16_small_block_owners_cover_target_check_rows():
    from hipengine.kernels.hip_gfx1100 import (
        GGUF_Q4_T16_BF16_MEASURED_OWNERS,
        GGUF_Q5_T16_BF16_MEASURED_OWNERS,
    )

    assert (5_120, 17_408, 7, 11, "shared_b1r1") in GGUF_Q4_T16_BF16_MEASURED_OWNERS
    assert (17_408, 5_120, 33, 64, "shared_b_row64") in GGUF_Q4_T16_BF16_MEASURED_OWNERS
    assert (5_120, 1_024, 2, 64, "shared2r1n1") in GGUF_Q5_T16_BF16_MEASURED_OWNERS
    assert (6_144, 5_120, 2, 32, "shared2r1n1") in GGUF_Q5_T16_BF16_MEASURED_OWNERS
