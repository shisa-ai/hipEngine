"""Routing tests for the P9.B6 compact MoE c=1 decode dispatch.

These tests cover the new ``_try_run_post_attention_moe_c1_compact_gemv``
opt-in branch in ``_run_post_attention_moe_c1``:

* Off by default: c=1 decode keeps using the legacy per-row selected GEMV
  via ``_launch_selected_raw_gguf_moe_pair`` + ``_linear``.
* Opt-in routes through the compact scheduler (P8.6 ``group_count`` /
  ``group_prefix`` / ``group_scatter_gather``; no ``wmma_tile_map`` because
  GEMV does not consume the WMMA tile space) and the new P9.B1 / P9.B2
  selected GEMV decode kernels.
* When any registry key for the new GEMV decode chain is missing, the
  c=1 path falls back to the legacy decoder without raising.
* The shared-expert and combine paths reuse the same primitives as the
  bulk WMMA compact path, including the aggregate-tail + next-RMS decode ABI.

Mirrors :mod:`tests/test_unit_qwen35_gguf_compact_moe_wmma_routing.py`. The
fake-scratch / fake-layer / fake-resolve harness keeps the tests no-GPU
and focused on the dispatch decision tree.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.specdec2_scope import moe_physical_c2_pairreuse_session
from hipengine.kernels.backends import backend_package_capability
from hipengine.kernels.registry import KernelKey
from hipengine.runtime import qwen35_gguf_runner as qgr
from hipengine.runtime.gguf_linear import set_gemv_decode_enabled


@pytest.fixture(autouse=True)
def _reset_gemv_decode_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HIPENGINE_GGUF_GEMV_DECODE", raising=False)
    monkeypatch.setenv("HIPENGINE_GGUF_DECODE_REPACK", "0")
    monkeypatch.delenv("HIPENGINE_GGUF_Q4K_SELECTED_DUAL_DP4A", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_DP4A", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_RAW_SELECTED_DP4A", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_VERIFY_F32_POST_NORM_ROUTER", raising=False)
    monkeypatch.setenv("HIPENGINE_GGUF_ROUTER_F32W_COOP", "0")
    monkeypatch.delenv("HIPENGINE_GGUF_ROUTER_F32W_PERSISTENT_COUNTER", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_VERIFY_F32_POST_NORM_SELECTED_Q8", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_VERIFY_F32_POST_NORM_SHARED_Q8", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_SELECTED_DOWN_RAW", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_SELECTED_X8_REPACK", raising=False)
    set_gemv_decode_enabled(None)
    yield
    set_gemv_decode_enabled(None)


def test_compact_gemv_off_by_default_uses_legacy_selected_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("legacy_pair", None) in calls
    assert [payload for name, payload in calls if name == "legacy_linear"] == [
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
    ]
    assert "compact_gate_up" not in [name for name, _ in calls]


@pytest.mark.parametrize("coop_enabled", ("0", "1"))
def test_c1_decode_coop_optout_uses_f32_router_logits_and_select(
    monkeypatch: pytest.MonkeyPatch,
    coop_enabled: str,
) -> None:
    runner, scratch = _fake_runner_and_scratch()
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    runner.router_f32w_coop = coop_enabled == "1"
    attempts: list[bool] = []
    monkeypatch.setattr(
        qgr,
        "_try_launch_qwen35_router_topk_split_shared_bf16_f32w",
        lambda *args, **kwargs: attempts.append(True) or False,
    )
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    names = [name for name, _ in calls]
    assert names[:3] == ["router", "router", "router_select"]
    assert ("router", ("ffn_gate_inp", 1, 4)) in calls
    assert ("router", ("ffn_gate_inp_shexp", 1, 1)) in calls
    assert "router_split_coop" not in names
    assert attempts == ([True] if coop_enabled == "1" else [])


@pytest.mark.parametrize("persistent", (None, "0", "1"))
def test_c1_decode_can_route_exact_f32w_cooperative_router(
    monkeypatch: pytest.MonkeyPatch,
    persistent: str | None,
) -> None:
    runner, scratch = _fake_runner_and_scratch()
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    runner.router_f32w_coop = True
    runner.router_f32w_persistent_counter = persistent != "0"
    monkeypatch.setattr(
        qgr,
        "_try_launch_qwen35_router_topk_split_shared_bf16_f32w",
        lambda hidden_ptr, expert_weight, shared_weight, logits_ptr, selected_ptr, routing_ptr, counter_ptr, **kwargs: (
            calls.append(
                (
                    "router_f32w_coop",
                    (
                        hidden_ptr,
                        expert_weight.spec.source.name,
                        shared_weight.spec.source.name,
                        logits_ptr,
                        selected_ptr,
                        routing_ptr,
                        counter_ptr,
                        kwargs.get("top_k"),
                        kwargs.get("persistent_counter"),
                        kwargs.get("stream"),
                    ),
                )
            )
            or True
        ),
    )
    monkeypatch.setattr(
        qgr,
        "_launch_qwen35_router_logits_bf16_hidden",
        lambda *args, **kwargs: pytest.fail("separate router logits should not run"),
    )
    monkeypatch.setattr(qgr, "qwen35_router_select", lambda *args, **kwargs: pytest.fail("select should be fused"))
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert (
        "router_f32w_coop",
        (100, "ffn_gate_inp", "ffn_gate_inp_shexp", 110, 130, 140, 125, 2, persistent != "0", 7),
    ) in calls


def test_c1_f32_post_norm_routes_f32_router_and_selected_source(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(
        qgr,
        "_launch_qwen35_router_logits_bf16_hidden",
        lambda *args, **kwargs: pytest.fail("bf16 router should not run"),
    )
    monkeypatch.setattr(
        qgr,
        "_launch_qwen35_router_logits_f32_hidden",
        lambda *args, **kwargs: calls.append(("router_f32", (args[0], args[1].spec.source.name, args[3], args[5]))),
    )
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair_silu",
        lambda *args, **kwargs: pytest.fail("bf16 selected pair silu should not run"),
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", kwargs.get("x_f32_ptr"))) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(
            ("legacy_linear", (weight.spec.source.name, kwargs.get("x_f32_ptr")))
        ),
    )

    runner._run_post_attention_moe_c1(
        0,
        out_ptr=9000,
        scratch=scratch,
        stream=7,
        post_norm_f32_ptr=1234,
    )

    assert ("router_f32", (1234, "ffn_gate_inp", 1, 4)) in calls
    assert ("router_f32", (1234, "ffn_gate_inp_shexp", 1, 1)) in calls
    assert ("legacy_pair", 1234) in calls
    assert ("legacy_linear", ("ffn_gate_exps", 1234)) in calls
    assert ("legacy_linear", ("ffn_up_exps", 1234)) in calls
    assert ("legacy_linear", ("ffn_down_exps", None)) in calls


def test_c1_f32_post_norm_shared_q8_routes_shared_singletons(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_shexp"] = _FakeWeight(
        "ffn_gate_shexp", "gguf_q8_0_t16_v1", 15, experts=1, out_features=16, in_features=256
    )
    layer._weights["ffn_up_shexp"] = _FakeWeight(
        "ffn_up_shexp", "gguf_q8_0_t16_v1", 16, experts=1, out_features=16, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(
        qgr,
        "_launch_qwen35_router_logits_f32_hidden",
        lambda *args, **kwargs: calls.append(("router_f32", (args[1].spec.source.name, args[3], args[5]))),
    )
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(qgr, "launch_gguf_linear_pair_concat", _fail_if_called("shared_pair_concat"))
    monkeypatch.setattr(qgr, "launch_gguf_linear_pair", _fail_if_called("shared_pair"))
    monkeypatch.setattr(
        qgr,
        "launch_gguf_linear",
        lambda weight, x_ptr, out_ptr, rows, in_features, out_features, **kwargs: calls.append(
            (
                "linear",
                (
                    weight.spec.source.name,
                    x_ptr,
                    out_ptr,
                    rows,
                    in_features,
                    out_features,
                    kwargs.get("activation_dtype"),
                ),
            )
        ),
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )

    runner._run_post_attention_moe_c1(
        0,
        out_ptr=9000,
        scratch=scratch,
        stream=7,
        post_norm_f32_ptr=1234,
    )

    assert (
        "linear",
        ("ffn_gate_shexp", 1234, 310, 1, 256, 16, qgr.GGUF_ACTIVATION_F32),
    ) in calls
    assert (
        "linear",
        ("ffn_up_shexp", 1234, 320, 1, 256, 16, qgr.GGUF_ACTIVATION_F32),
    ) in calls
    assert ("linear", ("ffn_down_shexp", 330, 340, 1, 16, 256, None)) in calls



def test_compact_gemv_opt_in_routes_grouped_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_COMPACT_MOE_C1", "1")
    runner, scratch = _fake_runner_and_scratch()
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    _patch_compact_scheduler(monkeypatch, calls)
    _patch_compact_gemv_registry(monkeypatch, calls, down_quant="gguf_q6_k")
    monkeypatch.setattr(qgr, "_launch_selected_raw_gguf_moe_pair", _fail_if_called("legacy_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_raw_gguf_moe_linear", _fail_if_called("legacy_linear"))
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    names = [name for name, _ in calls]
    # Compact scheduler runs in order, and `tile_map` (WMMA-only) is NOT in the
    # GEMV decode chain even when registered.
    assert names.index("group_count") < names.index("group_scatter_gather")
    assert "tile_map" not in names
    # Compact GEMV kernels are called with rows=top_k=2.
    assert ("compact_gate_up", (2, 256, 256, 256, 4)) in calls
    assert ("silu_dual", (2, 256)) in calls
    assert ("compact_down", (2, 256, 256, 4)) in calls
    # Weighted lane combine and shared-gate residual combine fire at rows=1.
    assert ("weighted_lanes", (1, 2, 256)) in calls
    assert ("shared_batch", (1, 256, 1)) in calls


def test_compact_gemv_fuses_already_weighted_tail_with_next_rms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_COMPACT_MOE_C1", "1")
    runner, scratch = _fake_runner_and_scratch()
    runner.weights.config.rms_norm_eps = 1e-6
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    _patch_compact_scheduler(monkeypatch, calls)
    _patch_compact_gemv_registry(monkeypatch, calls, down_quant="gguf_q6_k")
    monkeypatch.setattr(qgr, "_launch_selected_raw_gguf_moe_pair", _fail_if_called("legacy_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_raw_gguf_moe_linear", _fail_if_called("legacy_linear"))
    monkeypatch.setattr(
        qgr,
        "shared_gate_combine_residual_rmsnorm_gguf_bf16_out",
        lambda *args, **kwargs: calls.append(("shared_next_rms", (args, kwargs))),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(
        0,
        out_ptr=9000,
        scratch=scratch,
        next_norm_weight_ptr=8000,
        next_norm_out_ptr=8100,
        stream=7,
    )

    fused_args, fused_kwargs = next(payload for name, payload in calls if name == "shared_next_rms")
    assert fused_args[4:10] == (8000, 8100, 9000, 1, 256, 1)
    assert fused_kwargs["stream"] == 7
    assert "shared_batch" not in [name for name, _ in calls]


def test_t16_weights_route_direct_selected_tiles_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q6_k_t16_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_silu_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair_silu", (args[2], args[3], args[4], args[5:10]))),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q6_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_down", (args[2], args[3], args[4:9]))),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("t16_pair_silu", (1012, 1013, 160, (1, 2, 4, 256, 256))) in calls
    assert ("t16_down", (1014, 180, (2, 2, 4, 256, 256))) in calls
    assert ("weighted_shared", None) in calls


def test_t16_c1_retired_tile8_env_keeps_tile8_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retired rollback variable cannot change the selected tile8 owner."""

    monkeypatch.setenv("HIPENGINE_GGUF_SELECTED_Q4_GATE_UP_TILE8", "0")
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q6_k_t16_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_silu_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair_silu_tile8", args[:10])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_silu_gemv_bf16_bf16_out",
        _fail_if_called("t16_pair_silu_col16"),
        raising=False,
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q6_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_down", (args[2], args[3], args[4:9]))),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("t16_pair_silu_tile8", (100, 130, 1012, 1013, 160, 1, 2, 4, 256, 256)) in calls


def test_t16_c1_dp4a_env_keeps_fused_silu_on_float_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_Q4K_SELECTED_DUAL_DP4A", "1")
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q6_k_t16_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_silu_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair_silu", args[:10])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_quantize_bf16_q8_1",
        _fail_if_called("q8_quantize"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_q8_1_dp4a_gemv_bf16_bf16_out",
        _fail_if_called("t16_pair_dp4a"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q6_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_down", (args[2], args[3], args[4:9]))),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("t16_pair_silu", (100, 130, 1012, 1013, 160, 1, 2, 4, 256, 256)) in calls
    assert ("t16_down", (1014, 180, (2, 2, 4, 256, 256))) in calls


def test_t16_c1_selected_dp4a_env_routes_down_through_q8_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_DP4A", "1")
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k_t16_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_silu_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair_silu", args[:10])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_quantize_bf16_q8_1",
        lambda *args, **kwargs: calls.append(("q8_quantize", args[:4])),
    )
    monkeypatch.setattr(qgr, "gguf_q5_k_t16_selected_gemv_bf16_bf16_out", _fail_if_called("t16_down_float"))
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_q8_1_dp4a_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_down_dp4a", args[:9])),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("t16_pair_silu", (100, 130, 1012, 1013, 160, 1, 2, 4, 256, 256)) in calls
    assert ("q8_quantize", (160, 360, 2, 256)) in calls
    assert ("t16_down_dp4a", (360, 130, 1014, 180, 2, 2, 4, 256, 256)) in calls


def test_x8_c1_routes_down_through_q8_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k_x8_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_silu_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair_silu", args[:10])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_quantize_bf16_q8_1",
        lambda *args, **kwargs: calls.append(("q8_quantize", args[:4])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_x8_selected_q8_1_dp4a_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("x8_down_dp4a", args[:9])),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("t16_pair_silu", (100, 130, 1012, 1013, 160, 1, 2, 4, 256, 256)) in calls
    assert ("q8_quantize", (160, 360, 2, 256)) in calls
    assert ("x8_down_dp4a", (360, 130, 1014, 180, 2, 2, 4, 256, 256)) in calls



def test_row_bulk_t16_direct_selected_prefill_routes_without_compact_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k_t16_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_pair", _fail_if_called("sidecar_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_linear", _fail_if_called("sidecar_linear"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair", (args[2], args[3], args[4], args[5], args[6:11]))),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_down", (args[2], args[3], args[4:9]))),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_rows(0, rows=2, out_ptr=9000, scratch=scratch, stream=7)

    names = [name for name, _ in calls]
    assert "group_count" not in names
    assert "tile_map" not in names
    assert "weighted_lanes" not in names
    assert ("t16_pair", (1012, 1013, 150, 150 + 4 * 256 * 2, (2, 4, 4, 256, 256))) in calls
    assert ("t16_down", (1014, 180, (4, 4, 4, 256, 256))) in calls
    assert ("weighted_shared_batch", None) in calls


@pytest.mark.parametrize(
    "x_rows,rows,expected",
    [(8, 64, "pairreuse"), (7, 56, "baseline"), (9, 72, "baseline"), (4, 32, "baseline")],
)
def test_physical_c8_t16_pairreuse_uses_backend_scope_and_env_rollback(
    monkeypatch: pytest.MonkeyPatch,
    x_rows: int,
    rows: int,
    expected: str,
) -> None:
    gate = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=256, out_features=512, in_features=2048
    )
    up = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=256, out_features=512, in_features=2048
    )
    calls: list[str] = []
    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_PAIRREUSE", raising=False)
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_pairreuse_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("pairreuse"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("baseline"),
    )

    kwargs = dict(
        x_rows=x_rows,
        rows=rows,
        num_experts=256,
        in_features=2048,
        out_features=512,
        stream=7,
        runtime=object(),
    )
    with qgr._gguf_t16_selected_pairreuse_min_rows_scope(8):
        assert qgr._launch_selected_raw_gguf_moe_pair(
            gate,
            up,
            100,
            130,
            150,
            160,
            **kwargs,
        )
    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_PAIRREUSE", "0")
    with qgr._gguf_t16_selected_pairreuse_min_rows_scope(8):
        assert qgr._launch_selected_raw_gguf_moe_pair(
            gate,
            up,
            100,
            130,
            150,
            160,
            **kwargs,
        )

    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_PAIRREUSE", "1")
    with qgr._gguf_t16_selected_pairreuse_min_rows_scope(0):
        assert qgr._launch_selected_raw_gguf_moe_pair(
            gate, up, 100, 130, 150, 160, **kwargs
        )

    assert calls == [expected, "baseline", expected]


@pytest.mark.parametrize(
    "x_rows,rows,in_features,out_features,expected",
    [(1, 8, 2048, 512, "baseline"),
     (2, 16, 2048, 512, "pairreuse"),
     (4, 32, 2048, 512, "pairreuse"),
     (6, 48, 2048, 512, "pairreuse"),
     (7, 56, 2048, 512, "baseline"),
     (6, 47, 2048, 512, "baseline"),
     (6, 48, 1024, 512, "baseline"),
     (6, 48, 2048, 256, "baseline")],
)
def test_physical_c2_t16_pairreuse_is_request_scoped(
    monkeypatch: pytest.MonkeyPatch,
    x_rows, rows, in_features, out_features, expected,
) -> None:
    gate = _FakeWeight(
        "ffn_gate_exps",
        "gguf_q4_k_t16_v1",
        12,
        experts=256,
        out_features=512,
        in_features=2048,
    )
    up = _FakeWeight(
        "ffn_up_exps",
        "gguf_q4_k_t16_v1",
        13,
        experts=256,
        out_features=512,
        in_features=2048,
    )
    calls: list[str] = []
    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_PAIRREUSE", raising=False)
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_pairreuse_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("pairreuse"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("baseline"),
    )
    kwargs = dict(
        x_rows=x_rows,
        rows=rows,
        num_experts=256,
        in_features=in_features,
        out_features=out_features,
        stream=7,
        runtime=object(),
    )

    assert qgr._launch_selected_raw_gguf_moe_pair(
        gate, up, 100, 130, 150, 160, **kwargs
    )
    with moe_physical_c2_pairreuse_session(True):
        assert qgr._launch_selected_raw_gguf_moe_pair(
            gate, up, 100, 130, 150, 160, **kwargs
        )

        with pytest.raises(RuntimeError, match="scope failure"):
            with moe_physical_c2_pairreuse_session(False):
                assert qgr._launch_selected_raw_gguf_moe_pair(
                    gate, up, 100, 130, 150, 160, **kwargs
                )
                raise RuntimeError("scope failure")
        assert qgr._launch_selected_raw_gguf_moe_pair(
            gate, up, 100, 130, 150, 160, **kwargs
        )
    assert qgr._launch_selected_raw_gguf_moe_pair(
        gate, up, 100, 130, 150, 160, **kwargs
    )
    assert calls == ["baseline", expected, "baseline", expected, "baseline"]


def test_qwen_q5_t16_tile8_uses_gfx1151_capability_and_peer_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    down = _FakeWeight(
        "ffn_down_exps",
        "gguf_q5_k_t16_v1",
        14,
        experts=256,
        out_features=2048,
        in_features=512,
    )
    calls: list[str] = []
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_qwen_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("tile8"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("baseline"),
    )
    kwargs = dict(
        x_rows=8,
        rows=8,
        num_experts=256,
        in_features=512,
        out_features=2048,
        stream=7,
        runtime=object(),
    )

    qgr._launch_selected_raw_gguf_moe_linear(
        down, 100, 130, 150, backend="hip_gfx1151", **kwargs
    )
    qgr._launch_selected_raw_gguf_moe_linear(
        down, 100, 130, 150, backend="hip_gfx1100", **kwargs
    )

    assert calls == ["tile8", "baseline"]


def test_qwen_q6_t16_selected_down_chunk8_is_production_capability_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hipengine.runtime.gguf_launch_policy import (
        LaunchDecisionOwner,
        launch_decision_session,
    )

    def weight_for(in_features: int, out_features: int) -> _FakeWeight:
        return _FakeWeight(
            "ffn_down_exps",
            "gguf_q6_k_t16_v1",
            14,
            experts=256,
            out_features=out_features,
            in_features=in_features,
        )

    calls: list[str] = []
    chunk8_variant = "selected_chunk8_gemv_bf16_bf16_out"

    def resolve_selected(quant_key: str, variant: str):
        if quant_key == "gguf_q6_k_t16_v1" and variant == chunk8_variant:
            return lambda *args, **kwargs: calls.append("chunk8")
        return None

    monkeypatch.setattr(qgr, "_resolve_exact_selected_moe_kernel", resolve_selected)
    monkeypatch.setattr(
        qgr,
        "gguf_q6_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("baseline"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q6_k_t16_selected_pairreuse_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("pairreuse"),
    )
    kwargs = dict(
        num_experts=256,
        stream=7,
        runtime=object(),
    )

    def launch(weight, *, x_rows: int, rows: int, in_features: int, out_features: int) -> None:
        qgr._launch_selected_raw_gguf_moe_linear(
            weight,
            100,
            130,
            150,
            x_rows=x_rows,
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            backend="hip_gfx1151",
            **kwargs,
        )

    # Production admits any 256/16-aligned shape, not only the measured one.
    with launch_decision_session(LaunchDecisionOwner(production=True)):
        launch(weight_for(512, 2048), x_rows=8, rows=8, in_features=512, out_features=2048)
        launch(weight_for(1024, 4096), x_rows=8, rows=8, in_features=1024, out_features=4096)
        launch(weight_for(512, 2040), x_rows=8, rows=8, in_features=512, out_features=2040)
    # Strict and unprofiled calls retain the exact direct owner.
    with launch_decision_session(LaunchDecisionOwner(production=False)):
        launch(weight_for(512, 2048), x_rows=8, rows=8, in_features=512, out_features=2048)
    launch(weight_for(512, 2048), x_rows=8, rows=8, in_features=512, out_features=2048)

    # The physical C8 Q6 pairreuse owner takes precedence over chunk8.
    with launch_decision_session(LaunchDecisionOwner(production=True)), \
            qgr._gguf_t16_selected_q6_down_pairreuse_min_rows_scope(8):
        launch(weight_for(512, 2048), x_rows=64, rows=64, in_features=512, out_features=2048)

    assert calls == [
        "chunk8",
        "chunk8",
        "baseline",
        "baseline",
        "baseline",
        "pairreuse",
    ]


def test_qwen_q4_t16_selected_dual_silu_chunk8_is_production_capability_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hipengine.runtime.gguf_launch_policy import (
        LaunchDecisionOwner,
        launch_decision_session,
    )

    def weight_for(in_features: int, out_features: int, ptr: int) -> _FakeWeight:
        weight = _FakeWeight(
            "ffn_gate_exps",
            "gguf_q4_k_t16_v1",
            ptr,
            experts=256,
            out_features=out_features,
            in_features=in_features,
        )
        weight.backend = "hip_gfx1151"
        return weight

    calls: list[str] = []
    chunk8_variant = "selected_dual_silu_chunk8_gemv_bf16_bf16_out"

    def resolve_selected(quant_key: str, variant: str):
        if quant_key == "gguf_q4_k_t16_v1" and variant == chunk8_variant:
            return lambda *args, **kwargs: calls.append("chunk8")
        return None

    monkeypatch.setattr(qgr, "_resolve_exact_selected_moe_kernel", resolve_selected)
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_silu_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("tile8"),
    )

    def launch(
        *,
        x_rows: int,
        rows: int,
        in_features: int,
        out_features: int,
    ) -> None:
        qgr._launch_selected_raw_gguf_moe_pair_silu(
            weight_for(in_features, out_features, 12),
            weight_for(in_features, out_features, 13),
            100,
            130,
            150,
            x_rows=x_rows,
            rows=rows,
            num_experts=256,
            in_features=in_features,
            out_features=out_features,
            stream=7,
            runtime=object(),
        )

    with launch_decision_session(LaunchDecisionOwner(production=True)):
        launch(x_rows=1, rows=8, in_features=2048, out_features=512)
        launch(x_rows=2, rows=16, in_features=4096, out_features=1024)
        launch(x_rows=1, rows=8, in_features=2048, out_features=500)
        launch(x_rows=3, rows=8, in_features=2048, out_features=512)
    with launch_decision_session(LaunchDecisionOwner(production=False)):
        launch(x_rows=1, rows=8, in_features=2048, out_features=512)
    launch(x_rows=1, rows=8, in_features=2048, out_features=512)

    assert calls == [
        "chunk8",
        "chunk8",
        "tile8",
        "tile8",
        "tile8",
        "tile8",
    ]


def test_qwen_q5_t16_tile8_gfx1100_keeps_16col_fallback_off_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    down = _FakeWeight(
        "ffn_down_exps",
        "gguf_q5_k_t16_v1",
        14,
        experts=256,
        out_features=2048,
        in_features=512,
    )
    calls: list[str] = []
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_qwen_tile8_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("tile8"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("baseline"),
    )

    # Off-gate shape (rows 4) and prefer_f32_out stay on the strict 16-column
    # owner on every backend.
    qgr._launch_selected_raw_gguf_moe_linear(
        down,
        100,
        130,
        150,
        backend="hip_gfx1100",
        x_rows=4,
        rows=4,
        num_experts=256,
        in_features=512,
        out_features=2048,
        stream=7,
        runtime=object(),
    )
    qgr._launch_selected_raw_gguf_moe_linear(
        down,
        100,
        130,
        150,
        backend="hip_gfx1151",
        x_rows=4,
        rows=4,
        num_experts=256,
        in_features=512,
        out_features=2048,
        stream=7,
        runtime=object(),
    )

    assert calls == ["baseline", "baseline"]


@pytest.mark.parametrize(
    "x_rows,rows,expected",
    [(64, 64, "pairreuse"), (56, 56, "baseline"), (72, 72, "baseline"), (16, 16, "baseline")],
)
def test_physical_c8_t16_selected_down_pairreuse_env_routes_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
    x_rows: int,
    rows: int,
    expected: str,
) -> None:
    down = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k_t16_v1", 14, experts=256, out_features=2048, in_features=512
    )
    calls: list[str] = []
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_pairreuse_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("pairreuse"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("baseline"),
    )
    kwargs = dict(
        x_rows=x_rows,
        rows=rows,
        num_experts=256,
        in_features=512,
        out_features=2048,
        stream=7,
        runtime=object(),
    )

    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_DOWN_PAIRREUSE", raising=False)
    with qgr._gguf_t16_selected_down_pairreuse_min_rows_scope(8):
        qgr._launch_selected_raw_gguf_moe_linear(down, 100, 130, 150, **kwargs)
    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_DOWN_PAIRREUSE", "0")
    with qgr._gguf_t16_selected_down_pairreuse_min_rows_scope(8):
        qgr._launch_selected_raw_gguf_moe_linear(down, 100, 130, 150, **kwargs)

    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_DOWN_PAIRREUSE", "1")
    with qgr._gguf_t16_selected_down_pairreuse_min_rows_scope(0):
        qgr._launch_selected_raw_gguf_moe_linear(down, 100, 130, 150, **kwargs)

    assert calls == [expected, "baseline", expected]


@pytest.mark.parametrize(
    "x_rows,rows,expected",
    [(64, 64, "pairreuse"), (56, 56, "baseline"), (72, 72, "baseline"), (16, 16, "baseline")],
)
def test_physical_c8_q6_selected_down_pairreuse_scope_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
    x_rows: int,
    rows: int,
    expected: str,
) -> None:
    down = _FakeWeight(
        "ffn_down_exps", "gguf_q6_k_t16_v1", 14, experts=256, out_features=2048, in_features=512
    )
    calls: list[str] = []
    monkeypatch.setattr(
        qgr,
        "gguf_q6_k_t16_selected_pairreuse_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("pairreuse"),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q6_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append("baseline"),
    )
    kwargs = dict(
        x_rows=x_rows,
        rows=rows,
        num_experts=256,
        in_features=512,
        out_features=2048,
        stream=7,
        runtime=object(),
    )

    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_Q6_DOWN_PAIRREUSE", raising=False)
    with qgr._gguf_t16_selected_q6_down_pairreuse_min_rows_scope(8):
        qgr._launch_selected_raw_gguf_moe_linear(down, 100, 130, 150, **kwargs)
    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_Q6_DOWN_PAIRREUSE", "0")
    with qgr._gguf_t16_selected_q6_down_pairreuse_min_rows_scope(8):
        qgr._launch_selected_raw_gguf_moe_linear(down, 100, 130, 150, **kwargs)

    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_Q6_DOWN_PAIRREUSE", "1")
    with qgr._gguf_t16_selected_q6_down_pairreuse_min_rows_scope(0):
        qgr._launch_selected_raw_gguf_moe_linear(down, 100, 130, 150, **kwargs)

    assert calls == [expected, "baseline", expected]


def test_row_bulk_f32_post_norm_shared_q8_routes_shared_singletons(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_shexp"] = _FakeWeight(
        "ffn_gate_shexp", "gguf_q8_0_t16_v1", 15, experts=1, out_features=16, in_features=256
    )
    layer._weights["ffn_up_shexp"] = _FakeWeight(
        "ffn_up_shexp", "gguf_q8_0_t16_v1", 16, experts=1, out_features=16, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(
        qgr,
        "_launch_qwen35_router_logits_f32_hidden",
        lambda *args, **kwargs: calls.append(("router_f32", (args[1].spec.source.name, args[3], args[5]))),
    )
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(qgr, "launch_gguf_linear_pair_concat", _fail_if_called("shared_pair_concat"))
    monkeypatch.setattr(qgr, "launch_gguf_linear_pair", _fail_if_called("shared_pair"))
    monkeypatch.setattr(
        qgr,
        "launch_gguf_linear",
        lambda weight, x_ptr, out_ptr, rows, in_features, out_features, **kwargs: calls.append(
            (
                "linear",
                (
                    weight.spec.source.name,
                    x_ptr,
                    out_ptr,
                    rows,
                    in_features,
                    out_features,
                    kwargs.get("activation_dtype"),
                ),
            )
        ),
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )

    runner._run_post_attention_moe_rows(
        0,
        rows=2,
        out_ptr=9000,
        scratch=scratch,
        stream=7,
        post_norm_f32_ptr=1234,
    )

    assert (
        "linear",
        ("ffn_gate_shexp", 1234, 310, 2, 256, 16, qgr.GGUF_ACTIVATION_F32),
    ) in calls
    assert (
        "linear",
        ("ffn_up_shexp", 1234, 320, 2, 256, 16, qgr.GGUF_ACTIVATION_F32),
    ) in calls
    assert ("linear", ("ffn_down_shexp", 330, 340, 2, 16, 256, None)) in calls
    assert ("weighted_shared_batch", None) in calls


def test_row_bulk_t16_dp4a_env_routes_pair_through_q8_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_Q4K_SELECTED_DUAL_DP4A", "1")
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k_t16_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_pair", _fail_if_called("sidecar_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_linear", _fail_if_called("sidecar_linear"))
    monkeypatch.setattr(qgr, "gguf_q4_k_t16_selected_dual_gemv_bf16_bf16_out", _fail_if_called("t16_pair"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_quantize_bf16_q8_1",
        lambda *args, **kwargs: calls.append(("q8_quantize", args[:4])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_q8_1_dp4a_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair_dp4a", args[:11])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_down", (args[2], args[3], args[4:9]))),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_rows(0, rows=2, out_ptr=9000, scratch=scratch, stream=7)

    assert ("q8_quantize", (100, 360, 2, 256)) in calls
    assert ("t16_pair_dp4a", (360, 130, 1012, 1013, 150, 150 + 4 * 256 * 2, 2, 4, 4, 256, 256)) in calls
    assert ("t16_down", (1014, 180, (4, 4, 4, 256, 256))) in calls


def test_row_bulk_t16_selected_dp4a_env_routes_pair_and_down_through_q8_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_DP4A", "1")
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k_t16_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_pair", _fail_if_called("sidecar_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_linear", _fail_if_called("sidecar_linear"))
    monkeypatch.setattr(qgr, "gguf_q4_k_t16_selected_dual_gemv_bf16_bf16_out", _fail_if_called("t16_pair_float"))
    monkeypatch.setattr(qgr, "gguf_q5_k_t16_selected_gemv_bf16_bf16_out", _fail_if_called("t16_down_float"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_quantize_bf16_q8_1",
        lambda *args, **kwargs: calls.append(("q8_quantize", args[:4])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_q8_1_dp4a_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair_dp4a", args[:11])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_t16_selected_q8_1_dp4a_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_down_dp4a", args[:9])),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_rows(0, rows=2, out_ptr=9000, scratch=scratch, stream=7)

    assert ("q8_quantize", (100, 360, 2, 256)) in calls
    assert ("t16_pair_dp4a", (360, 130, 1012, 1013, 150, 150 + 4 * 256 * 2, 2, 4, 4, 256, 256)) in calls
    assert ("q8_quantize", (160, 360, 4, 256)) in calls
    assert ("t16_down_dp4a", (360, 130, 1014, 180, 4, 4, 4, 256, 256)) in calls


def test_row_bulk_x8_direct_routes_down_through_q8_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k_t16_v1", 12, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k_t16_v1", 13, experts=4, out_features=256, in_features=256
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k_x8_v1", 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_pair", _fail_if_called("sidecar_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_linear", _fail_if_called("sidecar_linear"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_t16_selected_dual_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("t16_pair", (args[2], args[3], args[4], args[5], args[6:11]))),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_quantize_bf16_q8_1",
        lambda *args, **kwargs: calls.append(("q8_quantize", args[:4])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q5_k_x8_selected_q8_1_dp4a_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("x8_down_dp4a", args[:9])),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_rows(0, rows=2, out_ptr=9000, scratch=scratch, stream=7)

    names = [name for name, _ in calls]
    assert "group_count" not in names
    assert ("t16_pair", (1012, 1013, 150, 150 + 4 * 256 * 2, (2, 4, 4, 256, 256))) in calls
    assert ("q8_quantize", (160, 360, 4, 256)) in calls
    assert ("x8_down_dp4a", (360, 130, 1014, 180, 4, 4, 4, 256, 256)) in calls
    assert ("weighted_shared_batch", None) in calls


@pytest.mark.parametrize(
    "down_quant,down_float_attr,down_dp4a_attr,down_name",
    [
        (
            "gguf_q5_k",
            "gguf_q5_k_selected_pack8_gemv_bf16_bf16_out",
            "gguf_q5_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out",
            "raw_q5_down_dp4a",
        ),
        (
            "gguf_q6_k",
            "gguf_q6_k_selected_pack8_gemv_bf16_bf16_out",
            "gguf_q6_k_selected_pack8_q8_1_dp4a_gemv_bf16_bf16_out",
            "raw_q6_down_dp4a",
        ),
    ],
)
def test_row_bulk_raw_selected_dp4a_env_routes_down_pack8_through_q8_workspace(
    monkeypatch: pytest.MonkeyPatch,
    down_quant: str,
    down_float_attr: str,
    down_dp4a_attr: str,
    down_name: str,
) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_RAW_SELECTED_DP4A", "1")
    runner, scratch = _fake_runner_and_scratch()
    layer = runner.weights.layer(0)
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", down_quant, 14, experts=4, out_features=256, in_features=256
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_pair", _fail_if_called("sidecar_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_expert_pack8_moe_linear", _fail_if_called("sidecar_linear"))
    monkeypatch.setattr(qgr, "gguf_q4_k_selected_dual_gemv_bf16_bf16_out", _fail_if_called("raw_pair_float"))
    monkeypatch.setattr(qgr, down_float_attr, _fail_if_called("raw_down_float"))
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_quantize_bf16_q8_1",
        lambda *args, **kwargs: calls.append(("q8_quantize", args[:4])),
    )
    monkeypatch.setattr(
        qgr,
        "gguf_q4_k_selected_dual_q8_1_dp4a_gemv_bf16_bf16_out",
        lambda *args, **kwargs: calls.append(("raw_pair_dp4a", args[:11])),
    )
    monkeypatch.setattr(
        qgr,
        down_dp4a_attr,
        lambda *args, **kwargs: calls.append((down_name, args[:9])),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_rows(0, rows=2, out_ptr=9000, scratch=scratch, stream=7)

    assert ("q8_quantize", (100, 360, 2, 256)) in calls
    assert ("raw_pair_dp4a", (360, 130, 12, 13, 150, 150 + 4 * 256 * 2, 2, 4, 4, 256, 256)) in calls
    assert ("q8_quantize", (160, 360, 4, 256)) in calls
    assert (down_name, (360, 130, 14, 180, 4, 4, 4, 256, 256)) in calls



def test_compact_gemv_missing_kernel_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch()
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    # The registry resolver returns ``None`` for every compact key -> the
    # opt-in branch should detect the registry miss and fall back.
    monkeypatch.setattr(qgr, "resolve", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert [payload for name, payload in calls if name == "legacy_linear"] == [
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
    ]
    assert "compact_gate_up" not in [name for name, _ in calls]


def test_compact_gemv_missing_compact_scratch_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, scratch = _fake_runner_and_scratch(strip_compact_scratch=True)
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("legacy_pair", None) in calls
    assert "compact_gate_up" not in [name for name, _ in calls]


def test_compact_gemv_q5_1_down_ffn704_routes_compact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemma 4 26B-A4B geometry: raw Q5_1 down blocks are 32 elements, so
    ffn=704 compact-routes with Q4_K dual gate/up once the Q5_1 down GEMV
    resolves. Dimensions mirror the artifact: hidden 2816, FFN 704."""
    monkeypatch.setenv("HIPENGINE_GGUF_COMPACT_MOE_C1", "1")
    runner, scratch = _fake_runner_and_scratch(hidden=2816, ffn=704)
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k", 12, experts=4, out_features=704, in_features=2816
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k", 13, experts=4, out_features=704, in_features=2816
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_1", 14, experts=4, out_features=2816, in_features=704
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    _patch_compact_scheduler(monkeypatch, calls)
    _patch_compact_gemv_registry(monkeypatch, calls, down_quant="gguf_q5_1")
    monkeypatch.setattr(qgr, "_launch_selected_raw_gguf_moe_pair", _fail_if_called("legacy_pair"))
    monkeypatch.setattr(qgr, "_launch_selected_raw_gguf_moe_linear", _fail_if_called("legacy_linear"))
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    names = [name for name, _ in calls]
    assert "legacy_pair" not in names
    assert "legacy_linear" not in names
    assert ("compact_gate_up", (2, 2816, 704, 704, 4)) in calls
    assert ("silu_dual", (2, 704)) in calls
    assert ("compact_down", (2, 704, 2816, 4)) in calls


def test_compact_gemv_wide_block_down_ffn704_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 256-superblock down quant at ffn=704 keeps the legacy fallback even
    when every compact kernel key resolves -- the FFN alignment guard, not
    registry availability, rejects it, per layer."""
    monkeypatch.setenv("HIPENGINE_GGUF_COMPACT_MOE_C1", "1")
    runner, scratch = _fake_runner_and_scratch(hidden=2816, ffn=704)
    layer = runner.weights.layer(0)
    layer._weights["ffn_gate_exps"] = _FakeWeight(
        "ffn_gate_exps", "gguf_q4_k", 12, experts=4, out_features=704, in_features=2816
    )
    layer._weights["ffn_up_exps"] = _FakeWeight(
        "ffn_up_exps", "gguf_q4_k", 13, experts=4, out_features=704, in_features=2816
    )
    layer._weights["ffn_down_exps"] = _FakeWeight(
        "ffn_down_exps", "gguf_q5_k", 14, experts=4, out_features=2816, in_features=704
    )
    calls: list[tuple[str, object]] = []
    _patch_common_moe_kernels(monkeypatch, calls)
    _patch_compact_gemv_registry(monkeypatch, calls, down_quant="gguf_q5_k")
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", _fail_if_called("group_count"))
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_pair",
        lambda *args, **kwargs: calls.append(("legacy_pair", None)) or False,
    )
    monkeypatch.setattr(
        qgr,
        "_launch_selected_raw_gguf_moe_linear",
        lambda weight, *args, **kwargs: calls.append(("legacy_linear", weight.spec.source.name)),
    )
    set_gemv_decode_enabled(True)

    runner._run_post_attention_moe_c1(0, out_ptr=9000, scratch=scratch, stream=7)

    assert ("legacy_pair", None) in calls
    assert [payload for name, payload in calls if name == "legacy_linear"] == [
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
    ]
    assert "compact_down" not in [name for name, _ in calls]


# ---------------------------------------------------------------------------
# Fake fixtures (mirrors test_unit_qwen35_gguf_compact_moe_wmma_routing.py).
# ---------------------------------------------------------------------------


def _fake_runner_and_scratch(
    *, strip_compact_scratch: bool = False, hidden: int = 256, ffn: int = 256
):
    cfg = SimpleNamespace(
        is_moe=True,
        expert_used_count=2,
        expert_count=4,
        hidden_size=hidden,
        expert_feed_forward_length=ffn,
        expert_shared_feed_forward_length=16,
    )
    layer = _FakeLayer()
    weights = SimpleNamespace(config=cfg, layer=lambda layer_id: layer)
    runner = object.__new__(qgr.Qwen35GGUFFullStackRunner)
    runner.weights = weights
    runner.router_f32w_coop = False
    runner.runtime = "runtime-sentinel"
    # object.__new__ bypasses __post_init__, which normally resolves `auto`.
    runner.backend = "hip_gfx1100"
    fields = dict(
        post_norm=_buf(100),
        moe_router_logits=_buf(110),
        moe_router_counter=_buf(125),
        moe_shared_gate_logits=_buf(120),
        moe_selected_experts=_buf(130),
        moe_routing_weights=_buf(140),
        ffn_gate_up=_buf(150),
        ffn_intermediate=_buf(160),
        ffn_down=_buf(170),
        moe_q8_1=_buf(360, nbytes=4 * (256 // 32) * 36),
        moe_down_out=_buf(180),
        moe_shared_gate=_buf(310),
        moe_shared_up=_buf(320),
        moe_shared_intermediate=_buf(330),
        moe_shared_out=_buf(340),
        residual=_buf(350),
        moe_selected_host=np.empty((4,), dtype=np.int64),
    )
    if not strip_compact_scratch:
        fields.update(
            moe_group_counts=_buf(190),
            moe_padded_counts=_buf(200),
            moe_scatter_offsets=_buf(210),
            moe_expert_start_compact=_buf(220),
            moe_total_compact=_buf(240),
            moe_sorted_lanes=_buf(270),
            moe_sorted_experts=_buf(280),
            moe_sorted_weights=_buf(290),
            moe_lane_to_row=_buf(300),
            moe_group_counts_zero=np.zeros((4,), dtype=np.int32),
            moe_scatter_offsets_zero=np.zeros((4,), dtype=np.int32),
            moe_selected_rows_capacity=4,
        )
    return runner, SimpleNamespace(**fields)


class _FakeWeight:
    def __init__(
        self,
        name: str,
        quant_key: str,
        ptr: int,
        *,
        experts: int,
        out_features: int,
        in_features: int,
    ):
        row_bytes = max(1, in_features // 2)
        layout = "gguf_q8_0_t16_v1" if quant_key.endswith("_t16_v1") else ("raw_gguf" if quant_key.startswith("gguf_") else "dense_bf16")
        self.spec = SimpleNamespace(
            quant_key=quant_key,
            layout=layout,
            source=SimpleNamespace(
                name=name,
                shape=(experts, out_features, in_features),
                byte_shape=(experts, out_features, row_bytes),
            ),
        )
        self._allocations = {
            "raw": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr), buffer=SimpleNamespace(nbytes=1)),
            "tiles": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr + 1000), buffer=SimpleNamespace(nbytes=1)),
        }

    def allocation(self, name: str = "raw"):
        return self._allocations[name]


class _FakeLayer:
    def __init__(self):
        self._weights = {
            "ffn_gate_inp": _FakeWeight("ffn_gate_inp", "dense", 10, experts=1, out_features=1, in_features=1),
            "ffn_gate_inp_shexp": _FakeWeight("ffn_gate_inp_shexp", "dense", 11, experts=1, out_features=1, in_features=1),
            "ffn_gate_exps": _FakeWeight("ffn_gate_exps", "gguf_q4_k", 12, experts=4, out_features=256, in_features=256),
            "ffn_up_exps": _FakeWeight("ffn_up_exps", "gguf_q4_k", 13, experts=4, out_features=256, in_features=256),
            "ffn_down_exps": _FakeWeight("ffn_down_exps", "gguf_q6_k", 14, experts=4, out_features=256, in_features=256),
            "ffn_gate_shexp": _FakeWeight("ffn_gate_shexp", "dense", 15, experts=1, out_features=1, in_features=1),
            "ffn_up_shexp": _FakeWeight("ffn_up_shexp", "dense", 16, experts=1, out_features=1, in_features=1),
            "ffn_down_shexp": _FakeWeight("ffn_down_shexp", "dense", 17, experts=1, out_features=1, in_features=1),
        }

    def weight(self, slot: str):
        return self._weights[slot]


def _buf(ptr: int, *, nbytes: int = 8):
    return SimpleNamespace(ptr=ptr, nbytes=nbytes)


def _patch_common_moe_kernels(monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, object]]) -> None:
    monkeypatch.setattr(
        qgr,
        "_launch_qwen35_router_logits_bf16_hidden",
        lambda *args, **kwargs: calls.append(("router", (args[1].spec.source.name, args[3], args[5]))),
    )
    monkeypatch.setattr(qgr, "qwen35_router_select", lambda *args, **kwargs: calls.append(("router_select", None)))
    monkeypatch.setattr(qgr, "copy_host_array_to_device", lambda *args, **kwargs: calls.append(("zero", None)))
    monkeypatch.setattr(qgr, "silu_mul_separate_out_bf16", lambda *args, **kwargs: calls.append(("silu_separate", None)))
    monkeypatch.setattr(
        qgr,
        "weighted_sum_shared_gate_combine_residual_batch_out_bf16_f32w",
        lambda *args, **kwargs: calls.append(("weighted_shared_batch", None)),
    )
    monkeypatch.setattr(
        qgr,
        "weighted_sum_shared_gate_combine_residual_out_bf16_f32w",
        lambda *args, **kwargs: calls.append(("weighted_shared", None)),
    )
    monkeypatch.setattr(qgr, "launch_gguf_linear_pair", lambda *args, **kwargs: calls.append(("linear_pair", None)) or False)
    monkeypatch.setattr(qgr, "launch_gguf_linear", lambda *args, **kwargs: calls.append(("linear", None)))


def _patch_compact_scheduler(monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, object]]) -> None:
    monkeypatch.setattr(qgr, "qwen35_moe_group_count", lambda *args, **kwargs: calls.append(("group_count", None)))
    monkeypatch.setattr(qgr, "qwen35_moe_group_prefix", lambda *args, **kwargs: calls.append(("group_prefix", None)))
    monkeypatch.setattr(
        qgr,
        "qwen35_moe_group_scatter_gather_lowp",
        lambda *args, **kwargs: calls.append(("group_scatter_gather", None)),
    )
    monkeypatch.setattr(
        qgr,
        "qwen35_moe_wmma_tile_map",
        _fail_if_called("tile_map"),
    )
    monkeypatch.setattr(
        qgr,
        "silu_mul_dual_out_bf16",
        lambda gate_up, out, *, rows, features, **kwargs: calls.append(("silu_dual", (rows, features))),
    )
    monkeypatch.setattr(
        qgr,
        "weighted_lanes_sum_out_bf16_f32w",
        lambda *args, **kwargs: calls.append(("weighted_lanes", args[5:8])),
    )
    monkeypatch.setattr(
        qgr,
        "shared_gate_combine_residual_batch_out_bf16",
        lambda *args, **kwargs: (
            calls.append(("shared_batch", args[5:8])),
            calls.append(("shared_batch_gate_ptr", args[2])),
        ),
    )


def _patch_compact_gemv_registry(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, object]],
    *,
    down_quant: str,
    gate_quant: str = "gguf_q4_k",
    up_quant: str = "gguf_q4_k",
) -> None:
    gate_key = qgr._COMPACT_MOE_Q4_DUAL_GEMV_KEYS[(gate_quant, up_quant)]
    down_key = qgr._COMPACT_MOE_DOWN_GEMV_KEYS[down_quant]
    scheduler_keys = (
        KernelKey("hip_gfx1100", "moe_group_count", "w4_paro", "qwen35"),
        KernelKey("hip_gfx1100", "moe_group_prefix", "w4_paro", "qwen35"),
        KernelKey("hip_gfx1100", "moe_group_scatter_gather", "w4_paro", "qwen35_lowp"),
    )

    def fake_gate_up(*args, **kwargs):
        # compact_dual_*_gemv signature:
        # (x, expert_start, qa, qb, out, compact_rows, in_f, out_a, out_b, num_experts)
        calls.append(("compact_gate_up", args[5:10]))
        calls.append(("compact_gate_up_ptrs", args[2:4]))

    def fake_down(*args, **kwargs):
        # compact_*_gemv signature:
        # (x, expert_start, qweight, out, compact_rows, in_f, out_f, num_experts)
        calls.append(("compact_down_input", args[0]))
        calls.append(("compact_down", args[4:8]))
        calls.append(("compact_down_ptr", args[2]))

    available = {
        gate_key: fake_gate_up,
        down_key: fake_down,
        **{key: (lambda *args, **kwargs: None) for key in scheduler_keys},
        **{key: (lambda *args, **kwargs: None) for key in qgr._COMPACT_MOE_FUSED_KEYS},
    }

    def fake_resolve(*, backend: str, layer: str, quant: str, variant: str = "", missing: str = "error"):
        key = KernelKey(backend, layer, quant, variant)
        fn = available.get(key)
        if fn is not None or missing == "none":
            return fn
        raise AssertionError(f"unexpected resolve miss for {key}")

    monkeypatch.setattr(qgr, "resolve", fake_resolve)


def _fail_if_called(name: str):
    def fail(*args, **kwargs):
        raise AssertionError(f"{name} should not be called")

    return fail


def test_gfx1100_q6_selected_down_pairreuse_floor_stays_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W7900 Q6-down pairreuse (audit packet D3): until independently
    qualified, the Q6 down-pairreuse route stays off — floor 0 keeps the
    per-row down owner, and the env remains the only diagnostic override."""

    min_rows = int(
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS",
            0,
        )
    )
    assert min_rows == 0

    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_Q6_DOWN_PAIRREUSE", raising=False)

    def admits(x_rows: int, rows: int) -> bool:
        # Mirror the packed-decode selected-down admission exactly.
        return (
            qgr._gguf_t16_selected_q6_down_pairreuse_enabled()
            and x_rows == 64
            and rows == 64
        )

    with qgr._gguf_t16_selected_q6_down_pairreuse_min_rows_scope(min_rows):
        assert not admits(64, 64)
    with qgr._gguf_t16_selected_q6_down_pairreuse_min_rows_scope(8):
        assert admits(64, 64)

    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_Q6_DOWN_PAIRREUSE", "0")
    with qgr._gguf_t16_selected_q6_down_pairreuse_min_rows_scope(8):
        assert not admits(64, 64)


def test_gfx1100_q5_selected_down_pairreuse_floor_stays_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W7900 selected-down pairreuse rejection (audit packet D2): the Q5
    down-pairreuse route stays unqualified on gfx1100 — floor 0 keeps the
    per-row down owner at every geometry, and the env remains the only
    diagnostic override."""

    min_rows = int(
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS",
            0,
        )
    )
    assert min_rows == 0

    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_DOWN_PAIRREUSE", raising=False)

    def admits(x_rows: int, rows: int) -> bool:
        # Mirror the packed-decode selected-down admission exactly.
        return (
            qgr._gguf_t16_selected_down_pairreuse_enabled()
            and x_rows == 64
            and rows == 64
        )

    with qgr._gguf_t16_selected_down_pairreuse_min_rows_scope(min_rows):
        assert not admits(64, 64)
    with qgr._gguf_t16_selected_down_pairreuse_min_rows_scope(8):
        assert admits(64, 64)

    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_DOWN_PAIRREUSE", "0")
    with qgr._gguf_t16_selected_down_pairreuse_min_rows_scope(8):
        assert not admits(64, 64)


def test_gfx1100_q4_selected_pairreuse_floor_admits_c8_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W7900 selected pairreuse retention (audit packet D1): the package
    floor enables the exact Q4 dual pairreuse owner at physical c8 without
    any env override; explicit env 0 still rolls back, and the geometry gate
    keeps non-c8 shapes on the per-row dual owner."""

    min_rows = int(
        backend_package_capability(
            "hip_gfx1100",
            "GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS",
            0,
        )
    )
    assert min_rows == 8

    monkeypatch.delenv("HIPENGINE_GGUF_T16_SELECTED_PAIRREUSE", raising=False)

    def admits(x_rows: int, rows: int) -> bool:
        # Mirror the packed-decode selected-dual admission exactly.
        return (
            qgr._gguf_t16_selected_pairreuse_enabled()
            and x_rows == 8
            and rows == 64
        )

    with qgr._gguf_t16_selected_pairreuse_min_rows_scope(min_rows):
        assert admits(8, 64)
        assert not admits(4, 32)
        assert not admits(2, 16)
    with qgr._gguf_t16_selected_pairreuse_min_rows_scope(0):
        assert not admits(8, 64)

    monkeypatch.setenv("HIPENGINE_GGUF_T16_SELECTED_PAIRREUSE", "0")
    with qgr._gguf_t16_selected_pairreuse_min_rows_scope(min_rows):
        assert not admits(8, 64)
