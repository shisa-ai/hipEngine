"""gfx1151 256-tile prefill routing: layouts, thresholds and launch validation."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace

import pytest

import hipengine.kernels.hip_gfx1151 as gfx1151
from hipengine.kernels.hip_gfx1151 import gguf_tile256_prefill as tile256
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import iq_dense_mmq_session
from hipengine.kernels.registry import KernelKey, is_registered
from hipengine.runtime import gguf_linear

VARIANT = tile256.VARIANT


@pytest.fixture(autouse=True)
def _registered():
    gfx1151.register_gfx1151_kernels(replace=True)


def _weight(quant: str, slot: str = "layers.3.ffn_gate"):
    name = "tiles" if quant.endswith("t16_v1") else "raw"
    allocation = SimpleNamespace(tensor=SimpleNamespace(ptr=0x1000))
    return SimpleNamespace(
        spec=SimpleNamespace(quant_key=quant, slot_path=slot),
        backend="hip_gfx1151",
        has_allocation=lambda wanted: wanted == name,
        allocation=lambda wanted: allocation,
    )


def test_every_source_and_pair_is_registered() -> None:
    for quant in tile256.SOURCES:
        assert is_registered(KernelKey("hip_gfx1151", "linear", quant, VARIANT))
    assert len(tile256.PAIR_LAUNCHERS) == len(tile256.SOURCES) ** 2
    for pair in tile256.PAIR_LAUNCHERS:
        assert is_registered(KernelKey("hip_gfx1151", "linear_pair_silu", pair, VARIANT))
    for policy in gfx1151._capability("GGUF_TILE256_PREFILL_MIN_ROWS").values():
        assert all(in_features % 256 == 0 for in_features, _out in policy)


@pytest.mark.parametrize("quant", ("gguf_q4_k_t16_v1", "gguf_q5_k_t16_v1"))
def test_t16_router_uses_the_tile_owner_from_its_threshold(quant) -> None:
    policy = gfx1151._capability("GGUF_TILE256_PREFILL_MIN_ROWS")[quant]
    for shape, min_rows in policy.items():
        assert gfx1151._tile256_owner(quant, shape, min_rows - 1) is None
        assert gfx1151._tile256_owner(quant, shape, min_rows) is tile256.LAUNCHERS[quant]
        # A short tail past one tile would pay for a whole second tile.
        assert gfx1151._tile256_owner(quant, shape, 257) is None
        assert gfx1151._tile256_owner(quant, shape, 512) is tile256.LAUNCHERS[quant]
    assert gfx1151._tile256_owner(quant, (5_120, 1_024), 256) is None


def _prefill_session(stack: ExitStack, *, strict_slots=()):
    stack.enter_context(
        gguf_linear.prefill_f16_staging_session(
            True, workspace_ptr=0x9000, workspace_nbytes=1024 * 17_408 * 2
        )
    )
    stack.enter_context(
        iq_dense_mmq_session(
            workspace_ptr=0xA000, workspace_nbytes=1 << 20, strict_slots=strict_slots
        )
    )


@pytest.mark.parametrize(
    ("quant", "inline", "rows", "staged"),
    (
        ("gguf_iq4_nl", "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out", 128, None),
        ("gguf_iq4_nl", "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out", 129, VARIANT),
        ("gguf_iq4_xs", "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out", 256, VARIANT),
        # The strict parent never reaches a staged owner.
        ("gguf_iq4_xs", "dense_strict_bf16_bf16_out", 256, None),
    ),
)
def test_raw_iq_staging_selects_the_tile_owner(quant, inline, rows, staged) -> None:
    with ExitStack() as stack:
        _prefill_session(stack)
        assert (
            gguf_linear._iq_prefill_f16_staged_variant(
                "hip_gfx1151", "linear", quant, inline, rows, 17_408, 5_120
            )
            == staged
        )


def _pair(monkeypatch, first, second, *, rows=256, shape=(5_120, 17_408)):
    launches = []
    monkeypatch.setattr(
        "hipengine.kernels.hip_gfx1100.fused.gguf_ops.gguf_cast_bf16_to_f16",
        lambda *args, **kwargs: launches.append("cast"),
    )
    monkeypatch.setattr(
        gguf_linear,
        "resolve",
        lambda **key: lambda *args, **kwargs: launches.append((key["quant"], args[:4])),
    )
    fused = gguf_linear._launch_tile256_pair_silu(
        first, second, 0x2000, 0x3000, rows, *shape,
        backend="hip_gfx1151", stream=0, runtime=None,
    )
    return fused, launches


def test_pair_mixes_layouts_and_stages_once(monkeypatch) -> None:
    gate, up = _weight("gguf_q4_k_t16_v1"), _weight("gguf_iq4_xs")
    with ExitStack() as stack:
        _prefill_session(stack)
        fused, launches = _pair(monkeypatch, gate, up)
    assert fused
    assert launches == [
        "cast",
        ("gguf_q4_k_t16_v1+gguf_iq4_xs", (0x9000, 0x1000, 0x1000, 0x3000)),
    ]


def test_pair_declines_outside_its_admission(monkeypatch) -> None:
    gate, up = _weight("gguf_q4_k_t16_v1"), _weight("gguf_iq4_xs")
    assert _pair(monkeypatch, gate, up) == (False, [])  # no prefill session
    with ExitStack() as stack:
        _prefill_session(stack)
        assert _pair(monkeypatch, gate, up, rows=128) == (False, [])
        assert _pair(monkeypatch, gate, up, rows=300) == (False, [])
        assert _pair(monkeypatch, gate, up, shape=(5_120, 10_240)) == (False, [])
        unsupported = _weight("gguf_q3_k")
        assert _pair(monkeypatch, gate, unsupported) == (False, [])
    with ExitStack() as stack:
        _prefill_session(stack, strict_slots=("layers.3.ffn_up",))
        pinned = _weight("gguf_iq4_xs", "layers.3.ffn_up")
        assert _pair(monkeypatch, gate, pinned) == (False, [])


def test_launchers_validate_before_loading() -> None:
    with pytest.raises(ValueError, match="multiple of 256"):
        tile256.gguf_tile256_prefill(1, 1, 1, 256, 5_000, 5_120, quant="gguf_iq4_xs")
    with pytest.raises(ValueError, match="multiple of 16"):
        tile256.gguf_tile256_prefill(1, 1, 1, 256, 5_120, 100, quant="gguf_q4_k_t16_v1")
    with pytest.raises(ValueError, match="non-zero"):
        tile256.gguf_tile256_prefill_pair_silu(
            1, 0, 1, 1, 256, 5_120, 17_408,
            gate_quant="gguf_iq4_xs", up_quant="gguf_iq4_xs",
        )
    assert tile256.plan_gguf_tile256_prefill_build(
        compiler_version="unit"
    ).sources[0].name == "gguf_tile256_prefill.hip"
