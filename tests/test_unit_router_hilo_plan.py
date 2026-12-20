from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.kernels.hip_gfx1100.linear.dense_f16_gemm import (
    ROUTER_BF16_HILO_VARIANT,
    ROUTER_F32_HILO_VARIANT,
    ROUTER_HILO_MIN_OUTPUTS,
    ROUTER_HILO_MIN_ROWS,
    plan_router_hilo,
)


@pytest.mark.parametrize(
    "rows,k,out,act,weight,want",
    [
        (ROUTER_HILO_MIN_ROWS, 2048, ROUTER_HILO_MIN_OUTPUTS, "bf16", "f32", ROUTER_BF16_HILO_VARIANT),
        (512, 2560, 512, "bf16", "f32", ROUTER_BF16_HILO_VARIANT),
        (512, 2048, 256, "f32", "bf16", ROUTER_F32_HILO_VARIANT),
        # Both-F32 four-term split loses to the existing F16 WMMA owner.
        (512, 2048, 256, "f32", "f32", None),
        (512, 2048, 256, "bf16", "bf16", None),
        # Boundaries below the row/output/K-alignment floors.
        (ROUTER_HILO_MIN_ROWS - 1, 2048, 256, "bf16", "f32", None),
        (512, 2048, ROUTER_HILO_MIN_OUTPUTS - 1, "bf16", "f32", None),
        (512, 2047, 256, "bf16", "f32", None),
    ],
)
def test_plan_router_hilo_shape_gate(rows, k, out, act, weight, want):
    assert plan_router_hilo(
        rows=rows, in_features=k, out_features=out,
        activation_dtype=act, weight_dtype=weight,
    ) == want


def test_plan_router_hilo_validates_positive_shape():
    with pytest.raises(ValueError):
        plan_router_hilo(
            rows=0, in_features=2048, out_features=256,
            activation_dtype="bf16", weight_dtype="f32",
        )


def test_qwen35_adapter_dispatches_hilo_for_router_and_falls_back(monkeypatch):
    from hipengine.runtime import qwen35_gguf_runner as runner
    from hipengine.loading import qwen35_gguf_consumer_surface as surface

    calls = []
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    monkeypatch.setattr(
        runner,
        "resolve",
        lambda *, backend, layer, quant, variant: (
            (calls.append(("hilo", backend, variant)) if variant == ROUTER_BF16_HILO_VARIANT else None)
            or (lambda *a, **k: calls.append(("launch", a, k)))
        ),
    )

    def fake_contract(*args, **kwargs):
        return SimpleNamespace(
            key=lambda backend: SimpleNamespace(
                backend=backend, layer="router_logits", quant="f32", variant="bf16_hidden"
            ),
            call=lambda fn, values, **kw: calls.append(("fallback", values["tokens"])),
        )

    monkeypatch.setattr(surface, "resolve_router_consumer_contract", fake_contract)
    weight = SimpleNamespace(
        spec=SimpleNamespace(layout="dense_f32", quant_key="f32"),
        backend="hip_gfx1100",
        allocation=lambda: SimpleNamespace(tensor=SimpleNamespace(ptr=99)),
    )
    runner._launch_qwen35_router_logits_bf16_hidden(
        1, weight, 2, 512, 2048, 256, stream=7, runtime=None
    )
    assert calls[0] == ("hilo", "hip_gfx1100", ROUTER_BF16_HILO_VARIANT)
    assert calls[1][0] == "launch"
    assert calls[1][1][:3] == (1, 99, 2)
    calls.clear()
    # The one-column shared gate keeps the scalar fallback.
    runner._launch_qwen35_router_logits_bf16_hidden(
        1, weight, 2, 512, 2048, 1, stream=7, runtime=None
    )
    assert calls == [("fallback", 512)]
    calls.clear()
    # Small prefill rows keep the scalar fallback too.
    runner._launch_qwen35_router_logits_bf16_hidden(
        1, weight, 2, 17, 2048, 256, stream=7, runtime=None
    )
    assert calls == [("fallback", 17)]
