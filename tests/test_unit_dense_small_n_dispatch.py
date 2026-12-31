"""Unit tests for the small-N BF16 WMMA dispatch and eligibility gates."""

from __future__ import annotations

import pytest

from hipengine.kernels.hip_gfx1100.linear.dense_small_n import (
    SMALL_N_VARIANT_BF16_BF16,
    SMALL_N_VARIANT_BF16_F32,
    SMALL_N_VARIANT_F32_BF16W_F32,
    register_dense_small_n_kernels,
    small_n_eligible,
)
from hipengine.kernels.registry import KernelKey, is_registered
from hipengine.runtime.gguf_launch_policy import (
    LaunchDecisionOwner,
    launch_decision_session,
)
from hipengine.runtime.gguf_linear import (
    GGUFLinearDispatch,
    _dense_small_n_dispatch,
    clear_gguf_linear_dispatch_cache,
    dense_small_n_session,
)


def _dispatch(variant: str, *, backend: str = "hip_gfx1151") -> GGUFLinearDispatch:
    return GGUFLinearDispatch(
        KernelKey(backend, "dense_gemv", "bf16", variant), "dense_bf16"
    )


def test_small_n_eligibility_boundaries() -> None:
    assert small_n_eligible(rows=2, in_features=2560, out_features=512)
    assert small_n_eligible(rows=8, in_features=2048, out_features=128)
    assert small_n_eligible(rows=4, in_features=64, out_features=16)
    assert not small_n_eligible(rows=1, in_features=2560, out_features=512)
    assert not small_n_eligible(rows=9, in_features=2560, out_features=512)
    assert not small_n_eligible(rows=4, in_features=2559, out_features=512)
    assert not small_n_eligible(rows=4, in_features=2560, out_features=511)
    assert not small_n_eligible(
        rows=4, in_features=2560, out_features=512, threads=256
    )


def test_more_rows_go_in_eights_and_none_alone(monkeypatch) -> None:
    from hipengine.kernels.hip_gfx1100.linear import dense_small_n as dense

    assert dense.small_n_parts(8) == [(0, 8)]
    assert dense.small_n_parts(24) == [(0, 8), (8, 8), (16, 8)]
    assert dense.small_n_parts(17) == [(0, 8), (8, 7), (15, 2)]
    for rows in range(2, 64):
        parts = dense.small_n_parts(rows)
        assert [row for first, count in parts for row in range(first, first + count)] == list(range(rows))
        assert all(2 <= count <= 8 for _, count in parts)
    launches = []
    monkeypatch.setattr(dense, "_launch", lambda symbol, *args, **kwargs: launches.append(args))
    dense.dense_small_n_f32_bf16w_f32_out(1000, 7, 5000, 10, 64, 16)
    assert launches == [(1000, 7, 5000, 8, 64, 16), (1000 + 8 * 256, 7, 5000 + 8 * 64, 2, 64, 16)]


def test_full_tile_selects_paired_compute_units_only_for_16_rows(monkeypatch) -> None:
    from unittest.mock import Mock

    from hipengine.kernels.hip_gfx1100.linear import dense_small_n as dense

    library = Mock()
    monkeypatch.setattr(dense, '_library', library)
    monkeypatch.setattr(dense, 'signed_kernel_fn', Mock(return_value=Mock(return_value=0)))
    runtime = Mock()
    dense.dense_16_split_k_bf16_out(1, 2, 3, 16, 6656, 1664, runtime=runtime)
    library.assert_called_once_with('prefill')
    library.reset_mock()
    dense.dense_small_n_bf16_bf16_out(1, 2, 3, 8, 2560, 512, runtime=runtime)
    library.assert_called_once_with('decode')
    runtime.check.assert_not_called()


def test_small_n_dispatch_maps_variants_and_shape_gates() -> None:
    register_dense_small_n_kernels()
    cases = (
        ("out", 4, 2560, 512, SMALL_N_VARIANT_BF16_BF16),
        ("f32_out", 4, 2560, 512, SMALL_N_VARIANT_BF16_F32),
        ("f32_hidden_f32_out", 4, 2560, 512, SMALL_N_VARIANT_F32_BF16W_F32),
        ("f32_hidden_f32_out", 8, 2560, 128, SMALL_N_VARIANT_F32_BF16W_F32),
        ("out", 2, 2048, 256, SMALL_N_VARIANT_BF16_BF16),
        ("out", 2, 2560, 512, SMALL_N_VARIANT_BF16_BF16),
        ("f32_hidden_f32_out", 9, 2048, 8192, SMALL_N_VARIANT_F32_BF16W_F32),
        ("f32_hidden_f32_out", 63, 2048, 512, SMALL_N_VARIANT_F32_BF16W_F32),
    )
    for variant, rows, k, n, expected in cases:
        out = _dense_small_n_dispatch(
            _dispatch(variant), rows=rows, in_features=k, out_features=n, threads=0
        )
        assert out.key.variant == expected
    # Shape boundaries that stay on the scalar parent.
    unchanged = (
        ("out", 2, 2560, 128),
        ("out", 4, 2048, 32),
        ("out", 2, 5120, 256),
        ("f32_hidden_f32_out", 2, 2560, 128),
        ("f32_hidden_f32_out", 4, 2048, 32),
        ("f32_hidden_f32_out", 64, 2048, 8192),
        ("f32_hidden_f32_out", 24, 2048, 128),
        ("out", 9, 2048, 8192),
    )
    for variant, rows, k, n in unchanged:
        out = _dense_small_n_dispatch(
            _dispatch(variant), rows=rows, in_features=k, out_features=n, threads=0
        )
        assert out.key.variant == variant
    # Explicit thread overrides never select the small-N tile.
    out = _dense_small_n_dispatch(
        _dispatch("out"), rows=4, in_features=2560, out_features=512, threads=256
    )
    assert out.key.variant == "out"


def test_small_n_dispatch_respects_profile_owner_and_clears_cache() -> None:
    register_dense_small_n_kernels()
    assert is_registered(
        KernelKey("hip_gfx1151", "dense_gemv", "bf16", SMALL_N_VARIANT_F32_BF16W_F32)
    )
    with launch_decision_session(LaunchDecisionOwner(production=False)):
        strict = _dense_small_n_dispatch(
            _dispatch("f32_hidden_f32_out"),
            rows=4,
            in_features=2560,
            out_features=512,
            threads=0,
        )
        assert strict.key.variant == "f32_hidden_f32_out"
    with launch_decision_session(LaunchDecisionOwner(production=True)):
        production = _dense_small_n_dispatch(
            _dispatch("f32_hidden_f32_out"),
            rows=4,
            in_features=2560,
            out_features=512,
            threads=0,
        )
        assert production.key.variant == SMALL_N_VARIANT_F32_BF16W_F32
    with dense_small_n_session(False):
        bound_strict = _dense_small_n_dispatch(
            _dispatch("f32_hidden_f32_out"),
            rows=4,
            in_features=2560,
            out_features=512,
            threads=0,
        )
        assert bound_strict.key.variant == "f32_hidden_f32_out"
    with dense_small_n_session(True):
        bound_production = _dense_small_n_dispatch(
            _dispatch("f32_hidden_f32_out"),
            rows=4,
            in_features=2560,
            out_features=512,
            threads=0,
        )
        assert bound_production.key.variant == SMALL_N_VARIANT_F32_BF16W_F32
    clear_gguf_linear_dispatch_cache()
    unprofiled = _dense_small_n_dispatch(
        _dispatch("f32_hidden_f32_out"),
        rows=4,
        in_features=2560,
        out_features=512,
        threads=0,
    )
    assert unprofiled.key.variant == SMALL_N_VARIANT_F32_BF16W_F32


def test_bf16_router_adapter_uses_small_n_variant(monkeypatch) -> None:
    from types import SimpleNamespace

    from hipengine.loading import qwen35_gguf_consumer_surface as surface
    from hipengine.runtime import qwen35_gguf_runner as runner

    calls = []
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    monkeypatch.setattr(
        runner,
        "resolve",
        lambda *, backend, layer, quant, variant: (
            calls.append(("resolve", backend, layer, quant, variant))
            or (lambda *a, **k: calls.append(("launch", a, k)))
        ),
    )

    def fake_contract(*args, **kwargs):
        return SimpleNamespace(
            key=lambda backend: SimpleNamespace(
                backend=backend,
                layer="router_logits",
                quant="bf16",
                variant="bf16_hidden",
            ),
            call=lambda fn, values, **kw: calls.append(("fallback", values["tokens"])),
        )

    monkeypatch.setattr(surface, "resolve_router_consumer_contract", fake_contract)
    weight = SimpleNamespace(
        spec=SimpleNamespace(layout="dense_bf16", quant_key="bf16"),
        backend="hip_gfx1151",
        allocation=lambda: SimpleNamespace(tensor=SimpleNamespace(ptr=77)),
    )
    runner._launch_qwen35_router_logits_bf16_hidden(
        11, weight, 12, 4, 2048, 256, stream=9, runtime=None
    )
    assert calls[0] == (
        "resolve", "hip_gfx1151", "router_logits", "bf16",
        "small_n_w8_bf16_hidden",
    )
    assert calls[1][0] == "launch"
    assert calls[1][1][:3] == (11, 77, 12)
    calls.clear()
    # One-row decode and non-aligned outputs keep the shared contract.
    runner._launch_qwen35_router_logits_bf16_hidden(
        11, weight, 12, 1, 2048, 256, stream=9, runtime=None
    )
    assert ("fallback", 1) in calls
    assert any(
        call[0] == "resolve" and call[-1] == "bf16_hidden" for call in calls
    )
