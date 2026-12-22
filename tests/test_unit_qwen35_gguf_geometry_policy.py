from __future__ import annotations

import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine.kernels.backends import backend_package_capability
from hipengine.kernels.policy import (
    GGUFModelGeometry,
    QWEN35_DENSE_H1024_GEOMETRY,
    QWEN35_DENSE_H5120_GEOMETRY,
    QWEN35_MOE_H2048_E256_GEOMETRY,
)
from hipengine.runtime import qwen35_gguf_runner as gguf_runner
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
from hipengine.runtime.qwen35_gguf_mtp import _resolve_gguf_verifier_backend

_Q4_K_M = "MOSTLY_Q4_K_M"
_Q4_K_S = "MOSTLY_Q4_K_S"


def _dense_config() -> SimpleNamespace:
    return SimpleNamespace(
        architecture="qwen35",
        block_count=64,
        hidden_size=5_120,
        vocab_size=248_320,
        feed_forward_length=17_408,
        head_count=24,
        head_count_kv=4,
        key_length=256,
        value_length=256,
        full_attention_interval=4,
        layer_types=tuple(
            "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
            for index in range(64)
        ),
        ssm_inner_size=6_144,
        ssm_group_count=16,
        ssm_state_size=128,
        ssm_conv_kernel=4,
        ssm_time_step_rank=48,
        expert_count=0,
        expert_used_count=0,
        expert_feed_forward_length=0,
        expert_shared_feed_forward_length=0,
        is_moe=False,
    )


def _dense_runner(*, model_name: str = "arbitrary-finetune") -> SimpleNamespace:
    config = _dense_config()
    return SimpleNamespace(
        backend="hip_gfx1100",
        weights=SimpleNamespace(
            config=config,
            geometry=GGUFModelGeometry.from_config(config),
            model_name=model_name,
            file_type_name=_Q4_K_M,
        ),
    )


def test_qwen35_geometry_keys_describe_architecture_not_model_names() -> None:
    geometry = GGUFModelGeometry.from_config(_dense_config())

    assert geometry == QWEN35_DENSE_H5120_GEOMETRY
    assert geometry != QWEN35_MOE_H2048_E256_GEOMETRY
    assert replace(geometry, hidden_size=geometry.hidden_size + 1) != geometry
    assert "Qwen3.6" not in repr(geometry)
    assert "Qwen3.8" not in repr(geometry)


@pytest.mark.parametrize("backend", ["hip_gfx1100", "hip_gfx1151"])
@pytest.mark.parametrize(
    ("geometry", "gfx1100", "gfx1151"),
    [
        (QWEN35_DENSE_H5120_GEOMETRY, 256, 256),
        (replace(QWEN35_DENSE_H5120_GEOMETRY, ssm_inner_size=4096), 256, 1024),
        (QWEN35_DENSE_H1024_GEOMETRY, 256, 1024),
        (QWEN35_MOE_H2048_E256_GEOMETRY, 512, 2048),
        (replace(QWEN35_MOE_H2048_E256_GEOMETRY, expert_count=128), 256, 1024),
    ],
)
def test_q4_k_m_single_request_chunk_tracks_geometry(
    monkeypatch, backend: str, geometry: GGUFModelGeometry, gfx1100: int, gfx1151: int,
) -> None:
    from hipengine.generation import EngineLoopConfig
    from hipengine.generation import qwen35_gguf as generation
    from hipengine.llm import (
        _apply_single_request_prefill_chunk_default,
        _engine_loop_config_with_generator_defaults,
    )

    info = generation.GGUFModelInfo(Path("renamed-finetune.gguf"), 3, 32, {}, (), 0)
    monkeypatch.setattr(generation.Qwen35GGUFTokenizer, "from_gguf_info", lambda _: object())
    monkeypatch.setattr(generation, "qwen35_gguf_config_from_metadata", lambda _: geometry)
    expected = gfx1100 if backend == "hip_gfx1100" else gfx1151
    factory = generation._GGUF_GENERATOR_FACTORY_OVERRIDES[backend, "gguf_q4_k_m"]
    generator = factory(model_path=info.path, weight_index=info, model_plugin=object())
    base = _engine_loop_config_with_generator_defaults(EngineLoopConfig(), generator, environ={})
    assert base.max_prefill_chunk_tokens == 256
    for capacity, size in ((1, expected), (2, 256), (8, 256)):
        resolved = _apply_single_request_prefill_chunk_default(
            base, generator, resident_capacity=capacity, environ={},
        )
        assert resolved.max_prefill_chunk_tokens == size
    pinned = replace(base, max_prefill_chunk_tokens=768)
    assert _apply_single_request_prefill_chunk_default(
        pinned, generator, resident_capacity=1,
        environ={"HIPENGINE_MAX_PREFILL_CHUNK_TOKENS": "768"},
    ) == pinned


def test_dense_backend_policies_are_geometry_keyed() -> None:
    identity = (QWEN35_DENSE_H5120_GEOMETRY, _Q4_K_M)
    for capability in (
        "GGUF_DECODE_GRAPH_SUBMISSION_POLICIES",
        "GGUF_PRIVATE_C1_SMALL_WEIGHT_ARENA_POLICIES",
        "GGUF_PRIVATE_C1_DECODE_SCRATCH_ARENA_POLICIES",
        "GGUF_DENSE_PAIR_SILU_DECODE_POLICIES",
        "GGUF_Q4_T16_UNEQUAL_PAIR_PREFILL_POLICIES",
        "GGUF_DENSE_PREFILL_SCRATCH_LIVENESS_POLICIES",
        "GGUF_DENSE_PREFILL_SCRATCH_ROW_CAP_POLICIES",
    ):
        policies = backend_package_capability("hip_gfx1100", capability, {})
        assert identity in policies
        assert all(not isinstance(key[0], str) for key in policies)


@pytest.mark.parametrize("backend", ["hip_gfx1100", "hip_gfx1151"])
@pytest.mark.parametrize("preset", [None, "gguf_ud_q4_k_m", "gguf-unqualified-manifest"])
@pytest.mark.parametrize("file_type", [_Q4_K_M, _Q4_K_S, "UNKNOWN"])
def test_source_f16_admission_uses_geometry_not_artifact_stamp(
    backend: str, preset: str | None, file_type: str,
) -> None:
    runner = _dense_runner(model_name="unfamiliar-compatible-artifact")
    runner.backend = backend
    runner.weights.artifact_preset_key = preset
    runner.weights.file_type_name = file_type
    policy = gguf_runner._gguf_t16_f16_rocblas_prefill_policy(runner)
    if backend == "hip_gfx1151":
        # The route is slower than the T16 owners there, whatever the artifact.
        assert policy is None
        return
    assert policy is not None
    assert policy["gguf_q5_k_t16_v1"][(6_144, 5_120)]
    runner.weights.config.is_moe = True
    assert gguf_runner._gguf_t16_f16_rocblas_prefill_policy(runner) is None
    runner.weights.config.is_moe = False
    runner.weights.geometry = replace(runner.weights.geometry, head_count=20)
    assert gguf_runner._gguf_t16_f16_rocblas_prefill_policy(runner) is None


def test_source_f16_backend_capability_is_geometry_only() -> None:
    for backend, expected in (
        ("hip_gfx1100", {QWEN35_DENSE_H5120_GEOMETRY: True}),
        ("hip_gfx1151", {}),
    ):
        policies = backend_package_capability(
            backend, "GGUF_DENSE_T16_F16_ROCBLAS_PREFILL_POLICIES", None
        )
        assert policies == expected


def test_gfx1100_qwen38_dense_prefill_scratch_row_cap_bounds_declared_context() -> None:
    """Declared 1K+ contexts must not size bulk-prefill scratch by max_positions.

    On the 24GB-class XTX the retained >1K policy resolves a 4096-row full-attn
    query chunk, so any declared context at or below 4096 made
    ``_prefill_scratch_rows`` return the full declared capacity and the session
    scratch scaled ~1 MiB per declared token (measured 2026-09-06: BF16
    3,328->3,840 cost +0.496 GiB peak for +512 declared tokens while KV payload
    is 64 KiB/token). The geometry policy bounds scratch rows to the retained
    1024-row chunk that the low-memory and 8K+ policies already use; prompts
    below 1,024 rows keep today's unchunked scratch. The d512 concurrency arm
    (declared 1,280, ~0.99 GiB/request slope) is dominated by the same scratch
    (2026-09-06: N=4/5 warmup OOM unchanged with only the 2,048 threshold).
    """

    runner = _dense_runner()
    identity = (QWEN35_DENSE_H5120_GEOMETRY, _Q4_K_M)
    policies = backend_package_capability(
        "hip_gfx1100", "GGUF_DENSE_PREFILL_SCRATCH_ROW_CAP_POLICIES", {}
    )
    assert identity in policies
    assert all(not isinstance(key[0], str) for key in policies)

    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner, capacity=768
    ) is None
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner, capacity=1_024
    ) == 1_024
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner, capacity=2_048
    ) == 1_024
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner, capacity=3_840
    ) == 1_024
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner, capacity=4_864
    ) == 1_024
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner, capacity=8_192
    ) == 1_024

    session = SimpleNamespace(
        runner=runner,
        prefill_config=None,
        prefill_chunk_size=0,
    )
    for method in (
        "_manual_prefill_chunk_size",
        "_linear_prefill_layer_chunk_size",
        "_full_attention_prefill_layer_chunk_size",
        "_dense_prefill_scratch_row_cap",
        "_prefill_scratch_rows",
    ):
        setattr(
            session,
            method,
            types.MethodType(getattr(Qwen35GGUFResidentSession, method), session),
        )
    # Static helper: must stay an unbound plain function on the fake session.
    session._smallest_positive_or_total = (
        Qwen35GGUFResidentSession._smallest_positive_or_total
    )
    assert session._prefill_scratch_rows(3_840) == 1_024
    assert session._prefill_scratch_rows(1_280) == 1_024
    assert session._prefill_scratch_rows(768) == 768


@pytest.mark.parametrize("backend", ("hip_gfx1100", "hip_gfx1151"))
@pytest.mark.parametrize("retired_value", ("0", "false", "off"))
def test_weight_arena_ignores_retired_environment_rollback(
    monkeypatch: pytest.MonkeyPatch, backend: str, retired_value: str
) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_PRIVATE_C1_SMALL_WEIGHT_ARENA", retired_value)
    common = {
        "backend": backend,
        "geometry": QWEN35_DENSE_H5120_GEOMETRY,
        "file_type_name": _Q4_K_M if backend == "hip_gfx1100" else _Q4_K_S,
        "max_batch_size": 1,
        "has_shared_runner": False,
    }
    resolve = gguf_runner._resolve_gguf_private_c1_small_weight_arena
    assert resolve(**common) == (True, "private_c1_selective")
    assert resolve(**common, requested=False) == (False, "disabled")
    assert resolve(**common, requested=True) == (True, "private_c1_selective")
    assert resolve(**{**common, "max_batch_size": 2}) == (False, "multi_row_fallback")
    assert resolve(**{**common, "has_shared_runner": True}) == (
        False, "shared_runner_fallback"
    )


def test_gfx1151_qwen38_memory_policies_are_geometry_and_quant_scoped() -> None:
    runner = _dense_runner(model_name="community/Qwen3.8-27B-finetune")
    runner.backend = "hip_gfx1151"
    runner.weights.file_type_name = _Q4_K_S
    identity = (QWEN35_DENSE_H5120_GEOMETRY, _Q4_K_S)

    for capability in (
        "GGUF_PRIVATE_C1_SMALL_WEIGHT_ARENA_POLICIES",
        "GGUF_PRIVATE_C1_DECODE_SCRATCH_ARENA_POLICIES",
        "GGUF_DENSE_PREFILL_SCRATCH_ROW_CAP_POLICIES",
    ):
        policies = backend_package_capability("hip_gfx1151", capability, {})
        assert identity in policies
        assert all(not isinstance(key[0], str) for key in policies)

    assert gguf_runner._resolve_gguf_private_c1_small_weight_arena(
        backend=runner.backend,
        max_batch_size=1,
        has_shared_runner=False,
        geometry=runner.weights.geometry,
        file_type_name=runner.weights.file_type_name,
    ) == (True, "private_c1_selective")
    assert gguf_runner._resolve_gguf_private_c1_weight_arena_max_allocation_bytes(
        backend=runner.backend,
        geometry=runner.weights.geometry,
        file_type_name=runner.weights.file_type_name,
    ) == 80 * 1024 * 1024
    assert gguf_runner._resolve_gguf_private_c1_decode_scratch_arena(
        backend=runner.backend,
        max_batch_size=1,
        has_shared_runner=False,
        geometry=runner.weights.geometry,
        file_type_name=runner.weights.file_type_name,
    ) == (True, "private_c1_geometry_policy")
    assert gguf_runner._gguf_dense_prefill_scratch_policy(runner) is None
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
    assert gguf_runner._resolve_gguf_token_embedding_placement(
        backend=runner.backend,
        max_batch_size=1,
        has_shared_runner=False,
        token_embedding_type_name="Q4_K",
    ) == ("host", "mapped_host_private_c1_auto")
    assert backend_package_capability(
        runner.backend,
        "GGUF_MAPPED_HOST_TOKEN_EMBEDDING_C1_COPY",
        False,
    ) is True

    runner.weights.file_type_name = _Q4_K_M
    assert gguf_runner._gguf_dense_prefill_scratch_policy(runner) is None
    assert gguf_runner._gguf_dense_prefill_scratch_row_cap(
        runner,
        capacity=4_352,
    ) is None
    assert gguf_runner._resolve_gguf_private_c1_decode_scratch_arena(
        backend=runner.backend,
        max_batch_size=1,
        has_shared_runner=False,
        geometry=runner.weights.geometry,
        file_type_name=runner.weights.file_type_name,
    ) == (False, "backend_capability_fallback")


def test_08b_decode_policies_are_geometry_keyed() -> None:
    identity = (QWEN35_DENSE_H1024_GEOMETRY, _Q4_K_M)
    for capability in (
        "GGUF_DENSE_PAIR_SILU_DECODE_POLICIES",
        "GGUF_DENSE_DOWN_RESIDUAL_DECODE_POLICIES",
        "GGUF_NORM_RESIDUAL_DECODE_POLICIES",
    ):
        policies = backend_package_capability("hip_gfx1151", capability, {})
        assert identity in policies
        assert all(not isinstance(key[0], str) for key in policies)


def test_dense_policy_admission_ignores_finetune_name_but_rejects_geometry_drift() -> None:
    runner = _dense_runner(model_name="community/Qwen3.8-27B-finetune")

    assert gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    assert gguf_runner._gguf_t16_f16_rocblas_prefill_policy(runner) is not None
    assert gguf_runner._gguf_dense_prefill_scratch_policy(runner) is not None
    assert gguf_runner._resolve_gguf_private_c1_small_weight_arena(
        backend=runner.backend,
        max_batch_size=1,
        has_shared_runner=False,
        geometry=runner.weights.geometry,
        file_type_name=runner.weights.file_type_name,
    ) == (True, "private_c1_selective")
    assert gguf_runner._resolve_gguf_private_c1_decode_scratch_arena(
        backend=runner.backend,
        max_batch_size=1,
        has_shared_runner=False,
        geometry=runner.weights.geometry,
        file_type_name=runner.weights.file_type_name,
    ) == (True, "private_c1_geometry_policy")
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        runner,
        rows=1,
        in_features=5_120,
        out_features=17_408,
    ) == "dense_dual_local32_bf16_bf16_out"

    runner.weights.model_name = "totally-different-name"
    assert gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    runner.weights.geometry = replace(runner.weights.geometry, head_count=23)
    assert not gguf_runner._gguf_q4_t16_unequal_pair_prefill_applies(runner)
    assert gguf_runner._gguf_t16_f16_rocblas_prefill_policy(runner) is None
    assert gguf_runner._gguf_dense_prefill_scratch_policy(runner) is None
    assert gguf_runner._gguf_dense_pair_silu_decode_variant(
        runner,
        rows=1,
        in_features=5_120,
        out_features=17_408,
    ) is None


def test_verifier_inherits_target_backend_and_rejects_cross_backend_override() -> None:
    target = SimpleNamespace(backend="hip_gfx1151")

    assert _resolve_gguf_verifier_backend(target, None) == "hip_gfx1151"
    assert _resolve_gguf_verifier_backend(target, "auto") == "hip_gfx1151"
    assert _resolve_gguf_verifier_backend(target, "hip_gfx1151") == "hip_gfx1151"
    with pytest.raises(ValueError, match="does not match target backend"):
        _resolve_gguf_verifier_backend(target, "hip_gfx1100")
