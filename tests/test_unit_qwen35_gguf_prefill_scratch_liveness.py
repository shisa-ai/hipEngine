from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.kernels.policy import (
    GGUFModelGeometry,
    QWEN35_DENSE_H5120_GEOMETRY,
)
from hipengine.runtime import qwen35_gguf_prefill_plan as prefill_plan
from hipengine.runtime import qwen35_gguf_runner as gguf_runner
from hipengine.runtime.gguf_linear import native_batch_decode_session
from hipengine.runtime.qwen35_gguf_runner import _GGUFFullAttentionPrefillScratch

_MIB = 1 << 20


def _fake_runner(backend: str = "hip_gfx1100") -> SimpleNamespace:
    cfg = SimpleNamespace(
        expert_used_count=8,
        is_moe=True,
        expert_count=256,
        expert_shared_feed_forward_length=512,
        ssm_inner_size=4096,
        ssm_conv_kernel=4,
        ssm_time_step_rank=32,
        ssm_state_size=128,
        ssm_group_count=16,
        head_count_kv=2,
        key_length=256,
        rope_dimension_count=64,
        rope_freq_base=10_000_000.0,
        head_count=16,
    )
    return SimpleNamespace(
        backend=backend,
        hidden_size=2048,
        q_width=4096,
        kv_width=512,
        ffn_size=512,
        linear_qkv_width=8192,
        ssm_value_dim=128,
        weights=SimpleNamespace(config=cfg),
    )


def _fake_dense_qwen36_runner() -> SimpleNamespace:
    cfg = SimpleNamespace(
        expert_used_count=0,
        is_moe=False,
        expert_count=0,
        expert_shared_feed_forward_length=0,
        ssm_inner_size=6144,
        ssm_conv_kernel=4,
        ssm_time_step_rank=48,
        ssm_state_size=128,
        ssm_group_count=16,
        head_count_kv=4,
        key_length=256,
        rope_dimension_count=64,
        rope_freq_base=10_000_000.0,
        head_count=24,
    )
    return SimpleNamespace(
        backend="hip_gfx1100",
        hidden_size=5120,
        q_width=6144,
        kv_width=1024,
        ffn_size=17408,
        linear_qkv_width=10240,
        ssm_value_dim=128,
        weights=SimpleNamespace(
            config=cfg,
            geometry=QWEN35_DENSE_H5120_GEOMETRY,
            model_name="arbitrary-finetune-name",
            file_type_name="MOSTLY_Q4_K_M",
        ),
    )


def _fake_dense_qwen38_q4ks_runner() -> SimpleNamespace:
    runner = _fake_dense_qwen36_runner()
    runner.backend = "hip_gfx1151"
    runner.weights.file_type_name = "MOSTLY_Q4_K_S"
    return runner


def _fake_dense_qwen35_08b_runner() -> SimpleNamespace:
    cfg = SimpleNamespace(
        architecture="qwen35",
        block_count=24,
        hidden_size=1_024,
        vocab_size=248_320,
        feed_forward_length=3_584,
        head_count=8,
        head_count_kv=2,
        key_length=256,
        value_length=256,
        full_attention_interval=4,
        layer_types=tuple(
            "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
            for index in range(24)
        ),
        ssm_inner_size=2_048,
        ssm_group_count=16,
        ssm_state_size=128,
        ssm_conv_kernel=4,
        ssm_time_step_rank=16,
        expert_count=0,
        expert_used_count=0,
        expert_feed_forward_length=0,
        expert_shared_feed_forward_length=0,
        is_moe=False,
    )
    return SimpleNamespace(
        backend="hip_gfx1151",
        hidden_size=1_024,
        ffn_size=3_584,
        weights=SimpleNamespace(
            config=cfg,
            geometry=GGUFModelGeometry.from_config(cfg),
            model_name="arbitrary-renamed-finetune",
            file_type_name="MOSTLY_Q4_K_M",
        ),
    )


def _install_fake_device(monkeypatch):
    next_ptr = 0x10000000
    allocations: list[DeviceBuffer] = []

    def fake_malloc(nbytes: int, *, runtime):
        nonlocal next_ptr
        size = int(nbytes)
        buffer = DeviceBuffer(ptr=next_ptr, nbytes=size)
        next_ptr += max(256, ((size + 255) // 256) * 256 + 256)
        allocations.append(buffer)
        return buffer

    from hipengine.runtime import qwen35_gguf_kv

    monkeypatch.setattr(gguf_runner, "malloc", fake_malloc)
    monkeypatch.setattr(qwen35_gguf_kv, "malloc", fake_malloc)
    monkeypatch.setattr(gguf_runner, "copy_host_array_to_device", lambda *args, **kwargs: None)
    return allocations


def _clear_diagnostic_environment(monkeypatch) -> None:
    for name in tuple(gguf_runner.os.environ):
        if name.startswith("HIPENGINE_GGUF_VERIFY_") or name in {
            "HIPENGINE_GGUF_GDN_PREFILL_MODE",
            "HIPENGINE_GGUF_Q4K_SELECTED_DUAL_DP4A",
            "HIPENGINE_GGUF_T16_SELECTED_DP4A",
            "HIPENGINE_GGUF_RAW_SELECTED_DP4A",
            "HIPENGINE_GGUF_DENSE_Q8_DP4A",
            "HIPENGINE_GGUF_DENSE_Q8_DP4A_ALL",
            "HIPENGINE_GGUF_DENSE_Q8_DP4A_F32",
        }:
            monkeypatch.delenv(name, raising=False)


def test_unequal_q4_pair_owner_is_geometry_backend_scoped(monkeypatch) -> None:
    runner = _fake_dense_qwen36_runner()
    assert gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    runner.backend = "hip_gfx1151"
    assert not gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    runner.backend = "hip_gfx1100"
    runner.weights.model_name = "other"
    assert gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    runner.weights.geometry = replace(
        QWEN35_DENSE_H5120_GEOMETRY,
        head_count=23,
    )
    assert not gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    runner.weights.geometry = QWEN35_DENSE_H5120_GEOMETRY
    runner.weights.config.is_moe = True
    assert not gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    runner.weights.config.is_moe = False
    monkeypatch.setattr(gguf_runner, "backend_package_capability", lambda *args: {})
    assert not gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    monkeypatch.setattr(gguf_runner, "backend_package_capability", lambda *args: True)
    assert not gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)


def test_pack8_dual_wmma_silu_prefill_is_model_quant_request_scoped() -> None:
    runner = _fake_dense_qwen35_08b_runner()
    assert gguf_runner._gguf_q4_pack8_dual_wmma_silu_prefill_applies(runner, 512)
    assert not gguf_runner._gguf_q4_pack8_dual_wmma_silu_prefill_applies(runner, 511)
    runner.backend = "hip_gfx1100"
    assert not gguf_runner._gguf_q4_pack8_dual_wmma_silu_prefill_applies(runner, 512)
    runner.backend = "hip_gfx1151"
    runner.weights.file_type_name = "MOSTLY_Q8_0"
    assert not gguf_runner._gguf_q4_pack8_dual_wmma_silu_prefill_applies(runner, 512)
    runner.weights.file_type_name = "MOSTLY_Q4_K_M"
    runner.weights.geometry = replace(runner.weights.geometry, head_count=7)
    assert not gguf_runner._gguf_q4_pack8_dual_wmma_silu_prefill_applies(runner, 512)


def test_q8_t16_dual_wmma_prefill_is_model_quant_request_scoped() -> None:
    runner = _fake_dense_qwen35_08b_runner()
    for quant in ("MOSTLY_Q4_K_M", "MOSTLY_Q8_0"):
        runner.weights.file_type_name = quant
        assert gguf_runner._gguf_q8_t16_dual_wmma_prefill_applies(runner, 512)
        assert not gguf_runner._gguf_q8_t16_dual_wmma_prefill_applies(runner, 511)
    runner.backend = "hip_gfx1100"
    assert not gguf_runner._gguf_q8_t16_dual_wmma_prefill_applies(runner, 512)
    runner.backend = "hip_gfx1151"
    runner.weights.geometry = replace(runner.weights.geometry, head_count=7)
    assert not gguf_runner._gguf_q8_t16_dual_wmma_prefill_applies(runner, 512)


def test_dense_pair_silu_decode_variant_is_model_backend_shape_scoped() -> None:
    dense_27b = _fake_dense_qwen36_runner()
    dense_27b.backend = "hip_gfx1151"
    expected_27b = "dense_dual_local32_bf16_bf16_out"
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        dense_27b, rows=1, in_features=5_120, out_features=17_408
    ) == expected_27b
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        dense_27b, rows=2, in_features=5_120, out_features=17_408
    ) is None
    with native_batch_decode_session(True):
        assert gguf_runner._gguf_dense_pair_silu_decode_variant(
            dense_27b, rows=1, in_features=5_120, out_features=17_408
        ) == "dense_dual_q8_1x2_dp4a_bf16_bf16_out"

    dense_27b.weights.file_type_name = "MOSTLY_Q4_K_S"
    q4ks_c1 = "dense_dual_q8_1x2_split_weight_dp4a_bf16_bf16_out"
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        dense_27b, rows=1, in_features=5_120, out_features=17_408
    ) == q4ks_c1
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        dense_27b, rows=2, in_features=5_120, out_features=17_408
    ) is None
    with native_batch_decode_session(True):
        assert gguf_runner._gguf_dense_pair_silu_decode_variant(
            dense_27b, rows=1, in_features=5_120, out_features=17_408
        ) == q4ks_c1
        for rows in (2, 3, 5, 8):
            assert gguf_runner._gguf_dense_pair_silu_decode_variant(
                dense_27b, rows=rows, in_features=5_120, out_features=17_408
            ) == "dense_dual_q8_1x2_rowtile8_dp4a_bf16_bf16_out"
        assert gguf_runner._gguf_dense_pair_silu_decode_variant(
            dense_27b, rows=4, in_features=5_120, out_features=17_408
        ) == "dense_dual_q8_1x2_rowtile8_interleaved_dp4a_bf16_bf16_out"
        # The decode regime goes to rows 511; bulk prefill (>=512) stays None.
        assert gguf_runner._gguf_dense_pair_silu_decode_variant(
            dense_27b, rows=512, in_features=5_120, out_features=17_408
        ) is None
    dense_27b.backend = "hip_gfx1100"
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        dense_27b, rows=1, in_features=5_120, out_features=17_408
    ) is None

    runner = _fake_dense_qwen35_08b_runner()
    expected = "pack8_dual_decode_t128_bf16_bf16_out"
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        runner, rows=1, in_features=1_024, out_features=3_584
    ) == expected
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        runner, rows=2, in_features=1_024, out_features=3_584
    ) is None
    runner.backend = "hip_gfx1100"
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        runner, rows=1, in_features=1_024, out_features=3_584
    ) is None
    runner.backend = "hip_gfx1151"
    runner.weights.file_type_name = "MOSTLY_Q8_0"
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        runner, rows=1, in_features=1_024, out_features=3_584
    ) is None
    runner.weights.file_type_name = "MOSTLY_Q4_K_M"
    runner.weights.geometry = replace(runner.weights.geometry, head_count=7)
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        runner, rows=1, in_features=1_024, out_features=3_584
    ) is None


def test_dense_down_residual_decode_policy_is_model_backend_shape_scoped() -> None:
    dense_27b = _fake_dense_qwen36_runner()
    dense_27b.backend = "hip_gfx1151"
    assert gguf_runner._gguf_dense_down_residual_decode_fused(
        dense_27b, rows=1, in_features=17_408, out_features=5_120
    )
    assert not gguf_runner._gguf_dense_down_residual_decode_fused(
        dense_27b, rows=2, in_features=17_408, out_features=5_120
    )
    dense_27b.backend = "hip_gfx1100"
    assert not gguf_runner._gguf_dense_down_residual_decode_fused(
        dense_27b, rows=1, in_features=17_408, out_features=5_120
    )

    runner = _fake_dense_qwen35_08b_runner()
    assert gguf_runner._gguf_dense_down_residual_decode_fused(
        runner, rows=1, in_features=3_584, out_features=1_024
    )
    assert not gguf_runner._gguf_dense_down_residual_decode_fused(
        runner, rows=2, in_features=3_584, out_features=1_024
    )
    runner.backend = "hip_gfx1100"
    assert not gguf_runner._gguf_dense_down_residual_decode_fused(
        runner, rows=1, in_features=3_584, out_features=1_024
    )
    runner.backend = "hip_gfx1151"
    runner.weights.file_type_name = "MOSTLY_Q8_0"
    assert not gguf_runner._gguf_dense_down_residual_decode_fused(
        runner, rows=1, in_features=3_584, out_features=1_024
    )
    runner.weights.file_type_name = "MOSTLY_Q4_K_M"
    runner.weights.geometry = replace(runner.weights.geometry, head_count=7)
    assert not gguf_runner._gguf_dense_down_residual_decode_fused(
        runner, rows=1, in_features=3_584, out_features=1_024
    )


def test_fixed1024_norm_residual_decode_kernel_is_exactly_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _fake_dense_qwen35_08b_runner()
    resolved: list[dict[str, object]] = []

    def candidate(*args, **kwargs):
        return None

    def fake_resolve(**kwargs):
        resolved.append(kwargs)
        return candidate

    monkeypatch.setattr(gguf_runner, "resolve", fake_resolve)
    for layer in ("rmsnorm", "add_rmsnorm"):
        selected = gguf_runner._gguf_norm_residual_decode_kernel(
            runner,
            layer=layer,
            rows=1,
            hidden_size=1_024,
        )
        assert selected.func is candidate
        assert selected.keywords == {"_prevalidated": True}
    assert resolved == [
        {
            "backend": "hip_gfx1151",
            "layer": "rmsnorm",
            "quant": "gguf_f32_weight",
            "variant": "bf16_out_fixed1024_wave256",
        },
        {
            "backend": "hip_gfx1151",
            "layer": "add_rmsnorm",
            "quant": "gguf_f32_weight",
            "variant": "bf16_out_fixed1024_wave256",
        },
    ]

    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="rmsnorm", rows=2, hidden_size=1_024
    ) is gguf_runner.gguf_rmsnorm_bf16_f32_weight
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add_rmsnorm", rows=1, hidden_size=2_048
    ) is gguf_runner.gguf_add_rmsnorm_bf16_f32_weight
    runner.backend = "hip_gfx1100"
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="rmsnorm", rows=1, hidden_size=1_024
    ) is gguf_runner.gguf_rmsnorm_bf16_f32_weight
    runner.backend = "hip_gfx1151"
    runner.weights.file_type_name = "MOSTLY_Q8_0"
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add_rmsnorm", rows=1, hidden_size=1_024
    ) is gguf_runner.gguf_add_rmsnorm_bf16_f32_weight
    runner.weights.file_type_name = "MOSTLY_Q4_K_M"
    runner.weights.geometry = replace(runner.weights.geometry, head_count=7)
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add_rmsnorm", rows=1, hidden_size=1_024
    ) is gguf_runner.gguf_add_rmsnorm_bf16_f32_weight
    assert len(resolved) == 2


def test_fixed5120_norm_residual_decode_kernel_is_exactly_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _fake_dense_qwen36_runner()
    runner.backend = "hip_gfx1151"
    resolved: list[dict[str, object]] = []

    def candidate(*args, **kwargs):
        return None

    def fake_resolve(**kwargs):
        resolved.append(kwargs)
        return candidate

    monkeypatch.setattr(gguf_runner, "resolve", fake_resolve)
    for layer in ("rmsnorm", "add_rmsnorm"):
        selected = gguf_runner._gguf_norm_residual_decode_kernel(
            runner,
            layer=layer,
            rows=1,
            hidden_size=5_120,
        )
        assert selected.func is candidate
        assert selected.keywords == {"_prevalidated": True}
    assert resolved == [
        {
            "backend": "hip_gfx1151",
            "layer": "rmsnorm",
            "quant": "gguf_f32_weight",
            "variant": "bf16_out_fixed5120_wave256",
        },
        {
            "backend": "hip_gfx1151",
            "layer": "add_rmsnorm",
            "quant": "gguf_f32_weight",
            "variant": "bf16_out_fixed5120_wave256",
        },
    ]

    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="rmsnorm", rows=2, hidden_size=5_120
    ) is gguf_runner.gguf_rmsnorm_bf16_f32_weight
    runner.backend = "hip_gfx1100"
    # 2026-09-13: this backend now declares the same rows 1-8 fixed-5120
    # add+rmsnorm leaf instead of falling through to the generic local256
    # owner; a shape the policy does not cover still falls back.
    selected = gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add_rmsnorm", rows=1, hidden_size=5_120
    )
    assert selected.func is candidate
    assert selected.keywords == {"_prevalidated": True}
    assert resolved[-1] == {
        "backend": "hip_gfx1100",
        "layer": "add_rmsnorm",
        "quant": "gguf_f32_weight",
        "variant": "bf16_out_fixed5120_wave256",
    }
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add_rmsnorm", rows=9, hidden_size=5_120
    ) is gguf_runner.gguf_add_rmsnorm_bf16_f32_weight
    # 2026-09-13: the rounded layer resolves its own register-cached sibling
    # from a separate capability table, and the layer is part of the memo key
    # so the two layers cannot serve each other's shape.
    selected = gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add+rmsnorm", rows=3, hidden_size=5_120
    )
    assert selected.func is candidate
    assert selected.keywords == {"_prevalidated": True}
    assert resolved[-1] == {
        "backend": "hip_gfx1100",
        "layer": "add+rmsnorm",
        "quant": "gguf_f32_weight",
        "variant": "rounded_bf16_out_fixed5120_wave256",
    }
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add+rmsnorm", rows=1, hidden_size=5_120
    ) is gguf_runner.gguf_rounded_add_rmsnorm_bf16_f32_weight
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add+rmsnorm", rows=3, hidden_size=1_024
    ) is gguf_runner.gguf_rounded_add_rmsnorm_bf16_f32_weight
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner,
        layer="add+rmsnorm",
        rows=3,
        hidden_size=1_024,
        fallback="sentinel",
    ) == "sentinel"
    runner.backend = "hip_gfx1151"
    runner.weights.file_type_name = "MOSTLY_Q8_0"
    assert gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="rmsnorm", rows=1, hidden_size=5_120
    ) is gguf_runner.gguf_rmsnorm_bf16_f32_weight
    assert len(resolved) == 4


@pytest.mark.parametrize('stale_value', ('0', '1', 'invalid'))
@pytest.mark.parametrize('rows', (2, 3, 7, 8))
def test_rounded_norm_residual_fixed5120_ignores_retired_switch(
    monkeypatch: pytest.MonkeyPatch, stale_value: str, rows: int,
) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_ROUNDED_NORM_FIXED5120", stale_value)
    runner = _fake_dense_qwen36_runner()
    runner.backend = "hip_gfx1100"
    selected = gguf_runner._gguf_norm_residual_decode_kernel(
        runner, layer="add+rmsnorm", rows=rows, hidden_size=5_120
    )
    assert selected.func.__name__ == (
        "gguf_rounded_add_rmsnorm_bf16_f32_weight_fixed5120_wave256"
    )
    for outside_rows, hidden in ((1, 5_120), (9, 5_120), (3, 1_024)):
        assert gguf_runner._gguf_norm_residual_decode_kernel(
            runner, layer="add+rmsnorm", rows=outside_rows, hidden_size=hidden
        ) is gguf_runner.gguf_rounded_add_rmsnorm_bf16_f32_weight


def test_attention_norm_rows_uses_fixed1024_registry_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _fake_dense_qwen35_08b_runner()
    calls: list[tuple[tuple, dict]] = []

    def candidate(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(
        gguf_runner,
        "_gguf_norm_residual_decode_kernel",
        lambda *args, **kwargs: candidate,
    )
    gguf_runner.Qwen35GGUFFullStackRunner._run_attention_norm_rows(
        runner,
        hidden_ptr=1,
        hidden_f32_ptr=None,
        weight_ptr=2,
        out_ptr=3,
        rows=1,
        eps=1.0e-6,
        stream=4,
        runtime="runtime",
    )
    assert calls == [
        (
            (1, 2, 3),
            {
                "rows": 1,
                "hidden_size": 1_024,
                "eps": 1.0e-6,
                "stream": 4,
                "runtime": "runtime",
            },
        )
    ]


def test_post_attention_norm_rows_uses_fixed1024_registry_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StopAfterNorm(Exception):
        pass

    calls: list[tuple[tuple, dict]] = []

    def candidate(*args, **kwargs):
        calls.append((args, kwargs))
        raise StopAfterNorm

    layer = SimpleNamespace(
        weight=lambda name: SimpleNamespace(
            allocation=lambda: SimpleNamespace(tensor=SimpleNamespace(ptr=5))
        )
    )
    runner = object.__new__(gguf_runner.Qwen35GGUFFullStackRunner)
    runner.backend = "hip_gfx1151"
    runner.runtime = "runtime"
    runner.weights = SimpleNamespace(
        config=SimpleNamespace(
            is_moe=False,
            hidden_size=1_024,
            rms_norm_eps=1.0e-6,
        ),
        model_name="Qwen3.5-0.8B",
        file_type_name="MOSTLY_Q4_K_M",
        layer=lambda layer_id: layer,
    )
    scratch = SimpleNamespace(
        post_norm=SimpleNamespace(ptr=3),
        residual=SimpleNamespace(ptr=4),
    )
    monkeypatch.setattr(
        gguf_runner,
        "_gguf_norm_residual_decode_kernel",
        lambda *args, **kwargs: candidate,
    )
    with pytest.raises(StopAfterNorm):
        runner._run_post_attention_ffn_rows(
            0,
            1,
            2,
            6,
            scratch,
            rows=1,
        )
    assert calls == [
        (
            (1, 2, 5, 3, 4),
            {
                "rows": 1,
                "hidden_size": 1_024,
                "eps": 1.0e-6,
                "stream": 0,
                "runtime": "runtime",
            },
        )
    ]


def test_dense_down_residual_decode_policy_caches_owner_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _fake_dense_qwen35_08b_runner()
    original = gguf_runner.backend_package_capability
    calls: list[tuple] = []

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(gguf_runner, "backend_package_capability", counted)
    for _ in range(2):
        assert gguf_runner._gguf_dense_down_residual_decode_fused(
            runner, rows=1, in_features=3_584, out_features=1_024
        )
    assert len(calls) == 1


def test_gfx1100_dense_qwen36_prefill_scratch_uses_model_scoped_liveness_arena(
    monkeypatch,
) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_dense_qwen36_runner(),
        rows=768,
        capacity=768,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.allocation_mode == "liveness_aliased"
    source_f16_policy = gguf_runner._gguf_t16_f16_rocblas_prefill_policy(
        _fake_dense_qwen36_runner()
    )
    assert source_f16_policy is not None
    assert source_f16_policy["gguf_q5_k_t16_v1"][(6_144, 5_120)] == {
        512: 1_280,
        1_024: 1_280,
        4_096: 1_024,
    }
    assert source_f16_policy["gguf_q4_k_t16_v1"][(5_120, 12_288)] == {
        512: 2_048,
        1_024: 512,
    }
    assert source_f16_policy["max_rows_by_quant_shape"] == {
        "gguf_q4_k_t16_v1": {(5_120, 12_288): 2_047},
    }
    assert source_f16_policy["pair_only_second_operand_policies"] == {
        (
            "gguf_q6_k_t16_qmicro_planar_v1",
            5_120,
            10_240,
            "gguf_q4_k_t16_v1",
            6_144,
        ): {
            (512, 1_023): (
                2_048,
                "f16_rocblas_t16_pair_bf16_bf16_out",
                False,
            ),
            (1_024, 2_047): (
                512,
                "f16_rocblas_t16_pair_bf16_bf16_out",
                False,
            ),
        },
    }
    assert source_f16_policy["linear_variant_intervals_by_quant"] == {
        "gguf_q4_k_t16_v1": {
            (17_408, 5_120): {
                (512, 4_096): "f16_rocblas_t16_pair_bf16_bf16_out",
            },
            (5_120, 1_024): {
                (512, 1_024): "f16_rocblas_t16_pair_bf16_bf16_out",
                (4_096, 4_096): "f16_rocblas_t16_pair_bf16_bf16_out",
            },
            (6_144, 5_120): {
                (512, 768): "f16_rocblas_t16_pair_bf16_bf16_out",
            },
            (5_120, 12_288): {
                (512, 2_047): "f16_rocblas_t16_pair_bf16_bf16_out",
            },
        },
        "gguf_q5_k_t16_v1": {
            (6_144, 5_120): {
                (512, 4_096): "f16_rocblas_t16_octet_bf16_bf16_out",
            },
        },
    }
    # Q4/Q5/Q6 source-F16 prefill shares three liveness-aliased transient
    # planes while preserving each sole resident T16 weight allocation. Q5
    # recurrent output and dense FFN down cast their dead BF16 inputs in place,
    # so K6,144 admission does not grow the K5,120 activation workspace. The
    # plan-owned Q8_1 plane stays live for the default C8 target Q5/Q6 owners
    # (768 rows x 544 blocks x 36 bytes = 14.34 MiB). The attention query and
    # gate stay live while full_gated is written, which costs about 3.5 MiB.
    assert sum(buffer.nbytes for buffer in scratch.buffers) <= 123 * _MIB
    assert max(buffer.nbytes for buffer in scratch.buffers) <= 116 * _MIB
    assert scratch.q6_f16_x.ptr != 0
    assert scratch.q6_f16_x.nbytes == 768 * 5_120 * 2
    assert scratch.q6_f16_weight.ptr != 0
    assert not hasattr(scratch, "q6_f16_out")
    # The package-default compact-peer GDN route stores normalized Q/K once
    # per K head, while V remains per V head.
    compact_qk_bytes = 768 * 16 * 128 * 4
    value_bytes = 768 * 48 * 128 * 4
    assert scratch.prefill_query.nbytes == compact_qk_bytes
    assert scratch.prefill_key.nbytes == compact_qk_bytes
    assert scratch.prefill_value.nbytes == value_bytes
    assert scratch.ffn_gate_up.ptr != 0
    # Dense SiLU reads gate/up before replacing the gate half in place, so the
    # down-projection input reuses the dead gate plane exactly.
    assert scratch.ffn_intermediate.ptr == scratch.ffn_gate_up.ptr
    assert scratch.ffn_intermediate.nbytes * 2 == scratch.ffn_gate_up.nbytes
    assert scratch.ffn_down.ptr != 0
    assert scratch.moe_q8_1.ptr != 0
    assert scratch.moe_q8_1.nbytes == 768 * (17_408 // 32) * 36
    assert scratch.moe_shared_gate == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.moe_shared_intermediate == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.moe_down_out == DeviceBuffer(ptr=0, nbytes=0)
    offsets = dict(scratch.allocation_offsets)
    lifetimes = dict(scratch.allocation_lifetimes)
    assert offsets
    gate_up_offset, gate_up_size = offsets["ffn_gate_up"]
    intermediate_offset, intermediate_size = offsets["ffn_intermediate"]
    down_offset, down_size = offsets["ffn_down"]
    assert (intermediate_offset, intermediate_size) == (
        gate_up_offset,
        gate_up_size // 2,
    )
    assert dict(scratch.allocation_inplace_aliases) == {
        "ffn_intermediate": "ffn_gate_up"
    }
    assert (
        intermediate_offset + intermediate_size <= down_offset
        or down_offset + down_size <= intermediate_offset
    )
    # Attention-output F16 arithmetic owns full-attention stage 5-6. Q5
    # recurrent-output F16 arithmetic also owns the shared weight plane
    # at linear stage 5-6 while casting its dead K6,144 input in place.
    for name in ("q6_f16_x", "q6_f16_weight"):
        assert ("full", 5, 6) in lifetimes[name]
    for name in ("q6_f16_weight",):
        assert ("linear", 5, 6) in lifetimes[name]

    entries = list(offsets.items())
    for index, (name_a, (offset_a, size_a)) in enumerate(entries):
        for name_b, (offset_b, size_b) in entries[index + 1 :]:
            allocations_conflict = prefill_plan._prefill_scratch_allocations_conflict(
                name_a,
                offset_a,
                size_a,
                name_b,
                offset_b,
                size_b,
                lifetimes=lifetimes,
                allocation_subranges=scratch.allocation_subranges,
            )
            inplace_aliases = dict(scratch.allocation_inplace_aliases)
            intentional_inplace_alias = (
                inplace_aliases.get(name_a) == name_b
                or inplace_aliases.get(name_b) == name_a
            )
            assert not (allocations_conflict and not intentional_inplace_alias), (
                f"live dense scratch buffers overlap: {name_a}={offsets[name_a]}, "
                f"{name_b}={offsets[name_b]}"
            )


def test_gfx1100_dense_scratch_retains_c8_target_q8_1_workspace(monkeypatch) -> None:
    """Default C8 Q5/Q6 target owners consume the plan-owned Q8_1 slot.

    The dense liveness optimization must not disable ``moe_q8_1`` on a backend
    that declares those owners: every public C8 physical cycle opens its target
    sessions against this plane, and an empty plane fails the whole cycle
    closed (``Q5 raw MMQ target session requires a device workspace``),
    silently downgrading explicit C8 MTP requests to AR.
    """
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)

    rows = 768
    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_dense_qwen36_runner(),
        rows=rows,
        capacity=rows,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )
    # The Q6 grouped owner needs rows*(in_features/32)*36 at the widest
    # declared target shape (17408 input columns); the Q5 D4S4 owner needs
    # fewer bytes per element. The plane must cover any target row count up
    # to the scratch row capacity.
    required_q6 = rows * (17_408 // 32) * 36
    assert scratch.moe_q8_1.ptr != 0
    assert scratch.moe_q8_1.nbytes >= required_q6

    # Opening the C8 target contexts against the allocated scratch must
    # succeed and bind exactly that plan-owned plane.
    monkeypatch.setattr(gguf_runner, "build_gguf_k_mmq_prefill", lambda **kwargs: object())
    monkeypatch.setattr(gguf_runner, "build_gguf_q5_k_source_mmq_prefill", lambda **kwargs: object())
    monkeypatch.setattr(gguf_runner, "build_gguf_q5_k_qmicro_planar_gemv", lambda **kwargs: object())
    fake_session = SimpleNamespace(
        runner=SimpleNamespace(backend="hip_gfx1100"),
        _q5_raw_mmq_target_library=None,
        _q5_source_mmq_target_library=None,
        _q5_planar_dp4a_library=None,
        compiler_version=None,
        require_cached_build=False,
        use_q6_dp4a_grouped=True,
    )
    from hipengine.runtime.gguf_linear import _q5_raw_mmq_target_session

    with gguf_runner.Qwen35GGUFResidentSession._q5_raw_mmq_target_context(
        fake_session, scratch, request_count=8
    ):
        q5_session = _q5_raw_mmq_target_session.get()
        assert q5_session is not None
        assert q5_session.workspace_ptr == scratch.moe_q8_1.ptr
        assert q5_session.workspace_nbytes == scratch.moe_q8_1.nbytes
    with gguf_runner.Qwen35GGUFResidentSession._q6_dp4a_grouped_target_context(
        fake_session, scratch, request_count=8
    ):
        from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_t16_gemv import (
            _Q6_DP4A_GROUPED_SESSION,
        )

        q6_session = _Q6_DP4A_GROUPED_SESSION.get()
        assert q6_session is not None
        assert q6_session.workspace_ptr == scratch.moe_q8_1.ptr
        assert q6_session.workspace_nbytes == scratch.moe_q8_1.nbytes


def test_dense_scratch_q8_1_workspace_is_capability_scoped(monkeypatch) -> None:
    """Backends without C8 target consumers keep the dense memory optimization."""
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)

    runner = _fake_dense_qwen36_runner()
    real_capability = gguf_runner.backend_package_capability

    def no_c8_consumers(backend, name, default=None):
        if name in {
            "GGUF_C8_Q5_RAW_MMQ_SSM_OUT",
            "GGUF_Q6_DP4A_GROUPED_TARGET_REQUEST_COUNTS",
        }:
            return default
        return real_capability(backend, name, default)

    monkeypatch.setattr(gguf_runner, "backend_package_capability", no_c8_consumers)
    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        runner,
        rows=768,
        capacity=768,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )
    assert scratch.moe_q8_1 == DeviceBuffer(ptr=0, nbytes=0)


def test_gfx1100_dense_qwen36_hidden_reuse_is_long_row_only(monkeypatch) -> None:
    allocations = _install_fake_device(monkeypatch)
    runner = _fake_dense_qwen36_runner()

    short_a, short_b = gguf_runner._allocate_prefill_hidden_buffers(
        runner,
        rows=64,
        nbytes=64 * 5_120 * 2,
        runtime=SimpleNamespace(),
    )
    assert short_a.ptr != short_b.ptr
    assert len(allocations) == 2

    long_a, long_b = gguf_runner._allocate_prefill_hidden_buffers(
        runner,
        rows=4_096,
        nbytes=4_096 * 5_120 * 2,
        runtime=SimpleNamespace(),
    )
    assert long_a.ptr == long_b.ptr
    assert len(allocations) == 3


def test_verify_hidden_scratch_recycles_after_bounded_prefill_capacity() -> None:
    assert gguf_runner._gguf_verify_hidden_scratch_row_start(
        start=2_048,
        rows=4,
        hidden_capacity_rows=4_096,
        prebuilt=False,
    ) == 2_048
    assert gguf_runner._gguf_verify_hidden_scratch_row_start(
        start=4_096,
        rows=4,
        hidden_capacity_rows=4_096,
        prebuilt=False,
    ) == 0
    assert gguf_runner._gguf_verify_hidden_scratch_row_start(
        start=4_094,
        rows=4,
        hidden_capacity_rows=4_096,
        prebuilt=False,
    ) == 0
    assert gguf_runner._gguf_verify_hidden_scratch_row_start(
        start=2_048,
        rows=4,
        hidden_capacity_rows=4_096,
        prebuilt=True,
    ) == 0
    with pytest.raises(ValueError, match="exceed hidden scratch capacity"):
        gguf_runner._gguf_verify_hidden_scratch_row_start(
            start=0,
            rows=4_097,
            hidden_capacity_rows=4_096,
            prebuilt=False,
        )


def test_gfx1100_dense_qwen36_recoloring_is_long_row_only() -> None:
    runner = _fake_dense_qwen36_runner()

    assert (
        gguf_runner._gguf_prefill_scratch_priority_min_live_stages(
            runner,
            rows=64,
        )
        is None
    )
    assert gguf_runner._gguf_prefill_scratch_priority_min_live_stages(
        runner,
        rows=4_096,
    ) == 5


def test_gfx1100_dense_qwen36_split_gdn_keeps_conv_output_disjoint(monkeypatch) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_dense_qwen36_runner(),
        rows=4_096,
        capacity=4_352,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.rows == 4_096
    assert scratch.linear_qkv_f32.nbytes == 4_096 * 10_240 * 4
    assert scratch.full_query_raw.nbytes == 4_096 * 6_144 * 4
    assert scratch.ffn_gate_up.nbytes == 2 * 4_096 * 17_408 * 2
    assert scratch.ffn_intermediate.ptr == scratch.ffn_gate_up.ptr
    value_bytes = 4_096 * 48 * 128 * 4
    assert scratch.prefill_value.nbytes == value_bytes
    assert scratch.recurrent_out.nbytes == value_bytes
    # 59fd48631 briefly let conv_out share arena pages with recurrent_out
    # (stage 2-4) on a false consume-before-recurrence claim; the exact
    # recurrence reads the full conv sequence while writing recurrent_out, so
    # the aliasing corrupted state (packed c2/c8 vs independent c1 diverged).
    # conv_out must keep its full (2, 5) lifetime and stay page-disjoint.
    assert scratch.allocation_lifetimes["conv_out"] == (("linear", 2, 5),)
    conv_offset, conv_bytes = scratch.allocation_offsets["conv_out"]
    recurrent_offset, recurrent_bytes = scratch.allocation_offsets["recurrent_out"]
    assert max(conv_offset, recurrent_offset) >= min(
        conv_offset + conv_bytes,
        recurrent_offset + recurrent_bytes,
    )
    # The disjoint conv_out plane restores the pre-59fd48631 arena footprint
    # (~66.5 MiB larger than the invalid page-sharing variant). Standalone RoPE
    # cos/sin ownership adds less than 2 MiB to the retained arena ceiling.
    # The fused segmented writer also publishes BF16 during recurrence, so
    # that output cannot reuse convolution input pages. The C8 target Q8_1
    # plane adds 76.5 MiB (4096 rows x 544 blocks x 36 bytes).
    assert sum(buffer.nbytes for buffer in scratch.buffers) <= 597 * _MIB
    assert max(buffer.nbytes for buffer in scratch.buffers) == 621_805_568
    # attn_out no longer reuses the query/gate pages: they stay live until
    # full_gated is written.
    assert scratch.allocation_offsets["attn_out"] == (426_704_896, 40 * _MIB)


def test_gfx1100_explicit_peer_gdn_keeps_full_qk_scratch_fallback(monkeypatch) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)
    monkeypatch.setenv("HIPENGINE_GGUF_GDN_PREFILL_MODE", "chain_peer_wave32")

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_dense_qwen36_runner(),
        rows=768,
        capacity=768,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    full_qkv_bytes = 768 * 48 * 128 * 4
    assert scratch.prefill_query.nbytes == full_qkv_bytes
    assert scratch.prefill_key.nbytes == full_qkv_bytes
    assert scratch.prefill_value.nbytes == full_qkv_bytes


def _source_f16_session(**attributes):
    """Build a resident session shell that keeps the class's own methods."""

    session = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    for name, value in attributes.items():
        setattr(session, name, value)
    return session


@pytest.mark.parametrize(
    ("scratch_rows", "request_rows", "expected_intervals"),
    (
        (768, None, {(512, 1_023)}),
        (1_024, None, {(1_024, 2_047)}),
        (2_048, None, set()),
        (4_096, None, set()),
        (836, 517, {(512, 1_023)}),
        (2_176, 1_024, {(1_024, 2_047)}),
        (4_224, 2_048, set()),
        (4_224, 4_096, set()),
    ),
)
def test_gfx1100_pair_only_source_f16_owner_keeps_current_row_interval(
    monkeypatch,
    scratch_rows: int,
    request_rows: int | None,
    expected_intervals: set[tuple[int, int]],
) -> None:
    runner = _fake_dense_qwen36_runner()
    runner._cast_library = lambda: "cast-library"
    scratch = SimpleNamespace(
        rows=scratch_rows,
        q6_f16_x=DeviceBuffer(ptr=0x10000000, nbytes=1 << 40),
        q6_f16_weight=DeviceBuffer(ptr=0x20000000, nbytes=1 << 40),
    )
    session = _source_f16_session(
        runner=runner,
        _bulk_prefill_scratch=scratch,
        use_t16_f16_rocblas_prefill=None,
        _t16_f16_rocblas_prefill_library="dequant-library",
        compiler_version=None,
        require_cached_build=False,
    )
    monkeypatch.setattr(
        gguf_runner,
        "t16_f16_rocblas_prefill_session",
        lambda owner: owner,
    )

    owner = gguf_runner.Qwen35GGUFResidentSession._t16_f16_rocblas_prefill_context(
        session, request_rows=request_rows
    )

    pair_only = owner.pair_only_second_operand_policies
    assert pair_only is not None
    intervals = next(iter(pair_only.values()), {})
    assert set(intervals) == expected_intervals


def test_gfx1100_source_f16_owner_keeps_exact_fallback_beyond_scratch_rows(
    monkeypatch,
) -> None:
    runner = _fake_dense_qwen36_runner()
    scratch = SimpleNamespace(rows=768)
    session = _source_f16_session(
        runner=runner,
        _bulk_prefill_scratch=scratch,
        use_t16_f16_rocblas_prefill=None,
    )
    fallback = object()
    monkeypatch.setattr(
        gguf_runner,
        "t16_f16_rocblas_prefill_session",
        lambda owner: fallback if owner is None else owner,
    )

    owner = gguf_runner.Qwen35GGUFResidentSession._t16_f16_rocblas_prefill_context(
        session, request_rows=769
    )

    assert owner is fallback


@pytest.mark.parametrize("file_type", ("MOSTLY_Q4_K_M", "MOSTLY_Q4_K_S"))
def test_gfx1151_source_f16_policy_omissions_keep_other_quants_exact(file_type) -> None:
    runner = _fake_dense_qwen38_q4ks_runner()
    runner.weights.file_type_name = file_type
    policy = gguf_runner._gguf_t16_f16_rocblas_prefill_policy(runner)

    assert policy is not None
    assert "gguf_q4_k_t16_v1" not in policy
    assert "gguf_q6_k_t16_qmicro_planar_v1" not in policy
    assert policy["gguf_q5_k_t16_v1"] == {
        (6_144, 5_120): {512: 1_280, 1_024: 1_280, 4_096: 1_024},
    }


@pytest.mark.parametrize("rows", (257, 513, 1_025, 4_096))
def test_gfx1151_dense_source_f16_planes_have_dedicated_owners(
    monkeypatch, rows,
) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)
    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_dense_qwen38_q4ks_runner(),
        rows=rows,
        capacity=rows,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    # Dense gfx1151 has no liveness policy. The MoE owner-slot policy does not
    # apply to this geometry; preserve this boundary until a dense plan exists.
    assert scratch.allocation_mode == "dedicated"
    for name in ("q6_f16_x", "q6_f16_weight"):
        plane = getattr(scratch, name)
        assert plane.ptr and plane.nbytes
        assert plane in scratch.buffers
    assert not hasattr(scratch, "q6_f16_out")
    assert not scratch.allocation_groups


def test_source_f16_runner_uses_quant_neutral_owner_names() -> None:
    fields = gguf_runner.Qwen35GGUFResidentSession.__dataclass_fields__
    assert fields["use_t16_f16_rocblas_prefill"].default is None
    assert "use_q6_f16_rocblas_prefill" not in fields
    # The K16 consumer owns its FP32 accumulator, so the resident owner holds
    # no rocBLAS handle: only the dequant library it actually launches.
    assert "_t16_f16_rocblas" not in fields
    assert "_t16_f16_rocblas_prefill_library" in fields
    assert not hasattr(gguf_runner, "Q6T16F16RocblasPrefillSession")
    assert not hasattr(gguf_runner, "q6_t16_f16_rocblas_prefill_session")


def test_source_f16_explicit_opt_out_preserves_exact_fallback(monkeypatch) -> None:
    session = _source_f16_session(
        runner=_fake_dense_qwen36_runner(),
        _bulk_prefill_scratch=SimpleNamespace(rows=768),
        use_t16_f16_rocblas_prefill=False,
    )
    fallback = object()
    monkeypatch.setattr(
        gguf_runner,
        "t16_f16_rocblas_prefill_session",
        lambda owner: fallback if owner is None else owner,
    )

    assert gguf_runner.Qwen35GGUFResidentSession._t16_f16_rocblas_prefill_context(
        session, request_rows=517
    ) is fallback


def test_gfx1100_source_f16_owner_rejects_nonpositive_request_rows() -> None:
    session = _source_f16_session(
        runner=_fake_dense_qwen36_runner(),
        _bulk_prefill_scratch=SimpleNamespace(rows=768),
        use_t16_f16_rocblas_prefill=None,
    )

    with pytest.raises(ValueError, match="request rows must be positive"):
        gguf_runner.Qwen35GGUFResidentSession._t16_f16_rocblas_prefill_context(
            session, request_rows=0
        )


def test_gfx1100_peer_prefill_scratch_uses_bounded_liveness_arena(monkeypatch) -> None:
    allocations = _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_runner(),
        rows=4096,
        capacity=4352,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.allocation_mode == "liveness_aliased"
    assert sum(buffer.nbytes for buffer in scratch.buffers) <= 512 * _MIB
    assert max(buffer.nbytes for buffer in scratch.buffers) <= 512 * _MIB
    assert scratch.prefill_query.ptr != 0
    assert scratch.prefill_key.ptr != 0
    assert scratch.prefill_value.ptr != 0
    assert scratch.linear_z_f32 == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.moe_down_out_f32 == DeviceBuffer(ptr=0, nbytes=0)

    offsets = dict(scratch.allocation_offsets)
    lifetimes = dict(scratch.allocation_lifetimes)
    assert offsets
    assert offsets.keys() == lifetimes.keys()
    entries = list(offsets.items())
    for index, (name_a, (offset_a, size_a)) in enumerate(entries):
        for name_b, (offset_b, size_b) in entries[index + 1 :]:
            lifetimes_overlap = prefill_plan._prefill_scratch_lifetimes_overlap(
                lifetimes[name_a],
                lifetimes[name_b],
            )
            ranges_overlap = offset_a < offset_b + size_b and offset_b < offset_a + size_a
            assert not (lifetimes_overlap and ranges_overlap), (
                f"live scratch buffers overlap: {name_a}={offsets[name_a]}, "
                f"{name_b}={offsets[name_b]}"
            )

    # One arena owner plus small independently-owned metadata allocations.
    arena = max(allocations, key=lambda buffer: buffer.nbytes)
    assert arena in scratch.buffers
    for name, (offset, size) in offsets.items():
        field = getattr(scratch, name)
        assert field.ptr == arena.ptr + offset
        assert field.nbytes == size


@pytest.mark.parametrize(
    "mode",
    ("chain_lds32_direct", "chain_lds32_direct_nonvolatile", "exact"),
)
def test_gfx1100_explicit_exact_direct_liveness_omits_materialized_qkv(
    monkeypatch, mode: str
) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)
    monkeypatch.setenv("HIPENGINE_GGUF_GDN_PREFILL_MODE", mode)

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_runner(),
        rows=4096,
        capacity=4352,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.allocation_mode == "liveness_aliased"
    assert scratch.prefill_query == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.prefill_key == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.prefill_value == DeviceBuffer(ptr=0, nbytes=0)


def test_gfx1151_dense_qwen38_q4ks_prefill_keeps_dedicated_fields_and_caps_rows(
    monkeypatch,
) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)
    runner = _fake_dense_qwen38_q4ks_runner()

    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner,
        capacity=4_352,
    ) == 4_096
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner,
        capacity=8_192,
    ) == 1_024
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner,
        capacity=1_280,
    ) is None
    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        runner,
        rows=1_024,
        capacity=4_352,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.allocation_mode == "dedicated"
    assert scratch.allocation_offsets == {}
    assert scratch.allocation_inplace_aliases == {}
    hidden_a, hidden_b = gguf_runner._allocate_prefill_hidden_buffers(
        runner,
        rows=1_024,
        nbytes=1_024 * 5_120 * 2,
        runtime=SimpleNamespace(),
    )
    assert hidden_a.ptr != hidden_b.ptr


def test_gfx1151_right_sized_short_scratch_uses_owner_slots(monkeypatch) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_runner("hip_gfx1151"),
        rows=768,
        capacity=768,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.allocation_mode == "liveness_aliased"
    # Includes standalone full-attention RoPE cos/sin buffers. Split-K
    # partials are demand-driven: sized for one query row here (was 16),
    # grown via ensure_full_attn_split_query_rows by the native fallback.
    # BF16 QKV remains live throughout the FP32 Conv write; it no longer
    # shares the Conv owner while that launch is reading its input.
    # 768 × 8 lanes plus 64 rows per expert, mapped at 16 rows per tile.
    assert scratch.moe_tile_expert.nbytes == 1_408 * 8
    assert sum(buffer.nbytes for buffer in scratch.buffers) == 78_908_840
    assert len(set(scratch.allocation_groups.values())) == 21
    assert scratch.moe_down_out_f32 == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.conv_out.ptr == scratch.moe_down_out.ptr
    assert scratch.linear_qkv_f32.ptr != scratch.conv_out.ptr
    assert scratch.allocation_offsets


def test_gfx1151_short_diagnostics_keep_dedicated_scratch_fallback(monkeypatch) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)
    monkeypatch.setenv("HIPENGINE_GGUF_VERIFY_F32_MOE_COMBINE", "1")

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_runner("hip_gfx1151"),
        rows=768,
        capacity=768,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.allocation_mode == "dedicated"
    # Includes standalone full-attention RoPE cos/sin buffers. Split-K
    # partials are demand-driven: sized for one query row here (was 16),
    # grown via ensure_full_attn_split_query_rows by the native fallback.
    assert scratch.moe_tile_expert.nbytes == 1_408 * 8
    assert sum(buffer.nbytes for buffer in scratch.buffers) == 354_838_984
    assert scratch.moe_down_out_f32.ptr != 0
    assert not scratch.allocation_offsets
    assert not scratch.allocation_groups


def test_gfx1151_exact_prefill_scratch_uses_bounded_liveness_owners(monkeypatch) -> None:
    allocations = _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)

    scratch = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_runner("hip_gfx1151"),
        rows=4096,
        capacity=4352,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )

    assert scratch.allocation_mode == "liveness_aliased"
    # The indexed Conv input/output must be disjoint even though bulk
    # prefill normally consumes the separate FP32 QKV projection plane.
    assert scratch.moe_tile_expert.nbytes == 3_072 * 8
    assert sum(buffer.nbytes for buffer in scratch.buffers) == 421_021_864
    assert max(buffer.nbytes for buffer in scratch.buffers) <= 384 * _MIB
    assert scratch.linear_qkv.ptr != scratch.conv_out.ptr
    assert scratch.prefill_query == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.prefill_key == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.prefill_value == DeviceBuffer(ptr=0, nbytes=0)
    assert scratch.linear_qkv_f32.ptr != 0
    assert scratch.conv_out.ptr != 0
    assert scratch.moe_down_out.ptr != 0
    assert scratch.moe_down_out_f32 == DeviceBuffer(ptr=0, nbytes=0)

    offsets = dict(scratch.allocation_offsets)
    lifetimes = dict(scratch.allocation_lifetimes)
    # SH-M2 graph-colors route/stage-disjoint fields into allocator-owned
    # slots. The 128-MiB conv and post-attention outputs reuse one owner, while
    # simultaneously-live linear_qkv_f32 remains on another owner.
    groups = dict(scratch.allocation_groups)
    assert groups["conv_out"] == groups["moe_down_out"]
    assert groups["conv_out"].startswith("owner_slot_")
    assert scratch.conv_out.ptr == scratch.moe_down_out.ptr
    assert scratch.linear_qkv_f32.ptr != scratch.conv_out.ptr
    linear_qkv_offset, linear_qkv_size = offsets["linear_qkv_f32"]
    conv_offset, conv_size = offsets["conv_out"]
    assert linear_qkv_offset >= conv_offset + conv_size or conv_offset >= linear_qkv_offset + linear_qkv_size
    entries = list(offsets.items())
    for index, (name_a, (offset_a, size_a)) in enumerate(entries):
        for name_b, (offset_b, size_b) in entries[index + 1 :]:
            lifetimes_overlap = prefill_plan._prefill_scratch_lifetimes_overlap(
                lifetimes[name_a],
                lifetimes[name_b],
            )
            ranges_overlap = offset_a < offset_b + size_b and offset_b < offset_a + size_a
            assert not (lifetimes_overlap and ranges_overlap), (
                f"live scratch buffers overlap: {name_a}={offsets[name_a]}, "
                f"{name_b}={offsets[name_b]}"
            )

    largest_owner = max(allocations, key=lambda buffer: buffer.nbytes)
    assert largest_owner in scratch.buffers
    assert largest_owner.nbytes <= 384 * _MIB


def test_prefill_scratch_keeps_dedicated_layout_for_diagnostics_and_unvalidated_backend(monkeypatch) -> None:
    _install_fake_device(monkeypatch)
    _clear_diagnostic_environment(monkeypatch)
    monkeypatch.setenv("HIPENGINE_GGUF_VERIFY_F32_MOE_COMBINE", "1")

    diagnostic = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_runner(),
        rows=4096,
        capacity=4352,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )
    assert diagnostic.allocation_mode == "dedicated"
    assert sum(buffer.nbytes for buffer in diagnostic.buffers) > 1700 * _MIB
    assert diagnostic.moe_down_out_f32.ptr != 0
    assert not diagnostic.allocation_offsets

    monkeypatch.delenv("HIPENGINE_GGUF_VERIFY_F32_MOE_COMBINE")
    unvalidated = _GGUFFullAttentionPrefillScratch.allocate(
        _fake_runner("cpu_reference"),
        rows=4096,
        capacity=4352,
        allocate_kv_cache=False,
        runtime=SimpleNamespace(),
    )
    assert unvalidated.allocation_mode == "dedicated"
    assert sum(buffer.nbytes for buffer in unvalidated.buffers) > 1700 * _MIB


def _source_f16_owner_session(*, scratch_rows: int = 4096):
    runner = _fake_dense_qwen36_runner()
    runner._cast_library = lambda: "cast-library"
    return _source_f16_session(
        runner=runner,
        _bulk_prefill_scratch=SimpleNamespace(
            rows=scratch_rows,
            q6_f16_x=DeviceBuffer(ptr=0x10000000, nbytes=1 << 40),
            q6_f16_weight=DeviceBuffer(ptr=0x20000000, nbytes=1 << 40),
        ),
        use_t16_f16_rocblas_prefill=None,
        _t16_f16_rocblas_prefill_library="dequant-library",
        compiler_version=None,
        require_cached_build=False,
    )


def test_source_f16_owner_builds_without_an_output_plane() -> None:
    """Resident owner construction reads only the activation and weight planes.

    The K16 consumer publishes BF16 into the destination, so the owner must
    not require an F16 output plane to exist at all.
    """

    runner = _fake_dense_qwen36_runner()
    runner._cast_library = lambda: "cast-library"
    session = _source_f16_session(
        runner=runner,
        _bulk_prefill_scratch=SimpleNamespace(
            rows=4096,
            q6_f16_x=DeviceBuffer(ptr=0x10000000, nbytes=1 << 40),
            q6_f16_weight=DeviceBuffer(ptr=0x20000000, nbytes=1 << 40),
        ),
        use_t16_f16_rocblas_prefill=None,
        _t16_f16_rocblas_prefill_library="dequant-library",
        compiler_version=None,
        require_cached_build=False,
    )
    assert not hasattr(session._bulk_prefill_scratch, "q6_f16_out")

    owner = session._source_f16_prefill_owner(request_rows=517)

    assert owner is not None
    assert owner.x_f16_ptr == 0x10000000
    assert owner.weight_f16_ptr == 0x20000000
    assert not hasattr(owner, "out_f16_ptr")
    assert not hasattr(owner, "out_f16_nbytes")


def test_source_f16_owner_construction_does_not_acquire_rocblas(monkeypatch) -> None:
    """Owner construction is bounded scratch plus policy, not a rocBLAS handle.

    The K16 consumer publishes BF16 from its own FP32 accumulator, so resident
    owner construction must neither load rocBLAS nor version-query it: an
    absent or unqualified rocBLAS build must not decide whether source-F16
    arithmetic can run.
    """

    from hipengine.core.rocblas import Rocblas

    def reject_load(*_args, **_kwargs):
        pytest.fail("source-F16 owner construction acquired a rocBLAS handle")

    monkeypatch.setattr(Rocblas, "load", classmethod(reject_load))
    monkeypatch.setattr(
        Rocblas,
        "version_string",
        lambda self: pytest.fail(
            "source-F16 owner construction version-queried rocBLAS"
        ),
    )

    session = _source_f16_session(
        runner=_fake_dense_qwen36_runner(),
        _bulk_prefill_scratch=SimpleNamespace(
            rows=4096,
            q6_f16_x=DeviceBuffer(ptr=0x10000000, nbytes=1 << 40),
            q6_f16_weight=DeviceBuffer(ptr=0x20000000, nbytes=1 << 40),
        ),
        use_t16_f16_rocblas_prefill=None,
        _t16_f16_rocblas_prefill_library="dequant-library",
        # The owner has not acquired a handle yet: pre-repair construction
        # loads one here, which is exactly what this test forbids.
        _t16_f16_rocblas=None,
        compiler_version=None,
        require_cached_build=False,
    )
    session.runner._cast_library = lambda: "cast-library"
    owner = session._source_f16_prefill_owner(request_rows=517)

    assert owner is not None
    assert owner.tile_out_features(
        512, 6_144, 5_120, quant="gguf_q5_k_t16_v1"
    ) == 1_280
    assert owner.linear_variant(
        512,
        6_144,
        5_120,
        quant="gguf_q5_k_t16_v1",
        default="f16_rocblas_t16_bf16_bf16_out",
    ) == "f16_rocblas_t16_octet_bf16_bf16_out"


def test_source_f16_owner_filters_by_complete_length_not_physical_rows() -> None:
    """A 517-row chunk of a 1027-token request keeps the 1024-2047 interval."""

    session = _source_f16_owner_session()
    full = session._source_f16_prefill_owner(request_rows=1027)
    short = session._source_f16_prefill_owner(request_rows=517)

    assert set(next(iter(full.pair_only_second_operand_policies.values()))) == {
        (1_024, 2_047)
    }
    assert set(next(iter(short.pair_only_second_operand_policies.values()))) == {
        (512, 1_023)
    }


def test_source_f16_slab_spans_carry_rows_lengths_and_owners() -> None:
    session = _source_f16_owner_session()

    spans = session._source_f16_slab_spans(
        (0, 517),
        (517, 1_024),
        (1_027, 1_024),
    )

    assert spans is not None
    assert spans.slab_rows == 1_541
    assert [span.row_start for span in spans.spans] == [0, 517]
    assert [span.rows for span in spans.spans] == [517, 1_024]
    assert [span.request_rows for span in spans.spans] == [1_027, 1_024]
    # The 1027-token request's owner keeps the interval its complete length
    # selects, not the one its 517 physical rows would select.
    first, second = spans.spans
    assert set(
        next(iter(first.owner.pair_only_second_operand_policies.values()))
    ) == {(1_024, 2_047)}
    assert set(
        next(iter(second.owner.pair_only_second_operand_policies.values()))
    ) == {(1_024, 2_047)}


def test_source_f16_slab_spans_drop_inactive_slots_and_decline_without_owners() -> None:
    session = _source_f16_owner_session()

    spans = session._source_f16_slab_spans(
        (0, 517, 1_541),
        (517, 1_024, 0),
        (1_027, 1_024, 8),
    )

    assert spans is not None
    assert spans.slab_rows == 1_541
    assert [span.rows for span in spans.spans] == [517, 1_024]

    session.use_t16_f16_rocblas_prefill = False
    assert (
        session._source_f16_slab_spans((0, 517), (517, 1_024), (1_027, 1_024))
        is None
    )


def test_source_f16_slab_spans_reject_a_layout_that_disagrees() -> None:
    session = _source_f16_owner_session()

    with pytest.raises(ValueError, match="layout and request lengths disagree"):
        session._source_f16_slab_spans((0, 517), (517,), (1_027, 1_024))


def test_owner_bound_moe_verifier_keeps_dedicated_prefill_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_diagnostic_environment(monkeypatch)
    runner = _fake_runner("hip_gfx1100")
    fields = gguf_runner._gguf_prefill_scratch_liveness_disabled_fields(
        runner, rows=2, effective_mode="chain_rowsplit"
    )
    assert fields is not None and "post_norm_f32" in fields
    for name in ("verify_f32_post_norm", "verify_f32_residual", "target_verifier_prefill_gdn_capture"):
        setattr(runner, name, True)
        assert gguf_runner._gguf_prefill_scratch_liveness_disabled_fields(
            runner, rows=2, effective_mode="chain_rowsplit"
        ) is None
        setattr(runner, name, False)
