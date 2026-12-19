"""IQ4_XS prefill activation staging preserves launch and scratch ownership."""
from types import SimpleNamespace

import pytest

import hipengine.kernels.hip_gfx1151  # noqa: F401
from hipengine.kernels.hip_gfx1100.convert import cast
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
    iq_dense_mmq_session,
)
from hipengine.kernels.registry import KernelKey, register
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF
from hipengine.runtime import gguf_linear as gl
from hipengine.runtime import qwen35_gguf_runner as runner


_BACKEND = "hip_gfx1151"
_QUANT = "gguf_iq4_xs"
_PARENT = "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out"
_STAGED = "dense_wmma_w4a16_prefill_coop64_fp16_in_bf16_out"


def test_staging_uses_the_current_scratch_after_a_dispatch_cache_hit(monkeypatch):
    allocation = SimpleNamespace(tensor=SimpleNamespace(ptr=2))
    weight = SimpleNamespace(
        spec=SimpleNamespace(layout=LAYOUT_RAW_GGUF, quant_key=_QUANT,
                             slot_path="layers.3.ffn_up"),
        allocation=lambda name: allocation,
    )
    events = []
    stream, runtime = 7, object()

    def fake_cast(src, dst, count, **kwargs):
        events.append(("cast", src, dst, count, kwargs))

    def record(name):
        def launch(x, w, out, rows, k, n, **kwargs):
            events.append((name, x, w, out, rows, k, n, kwargs))
        return launch

    for variant, name in ((_PARENT, "inline"), (_STAGED, "staged")):
        register(KernelKey(_BACKEND, "linear", _QUANT, variant), record(name), replace=True)
    monkeypatch.setattr(cast, "bf16_to_fp16", fake_cast)
    gl.clear_gguf_linear_dispatch_cache()

    def launch():
        gl.launch_gguf_linear(
            weight, 1, 3, 256, 5120, 12288, backend=_BACKEND,
            runtime=runtime, stream=stream, use_wmma_prefill=True,
            libraries={f"{_QUANT}:{_STAGED}": "staged-dso", _QUANT: "parent-dso"},
        )

    try:
        with iq_dense_mmq_session(True), gl.record_gguf_linear_dispatch() as records:
            launch()
            for ptr in (5000, 8000):
                with gl.prefill_f16_staging_session(
                    workspace_ptr=ptr, workspace_nbytes=256 * 5120 * 2,
                    cast_library="cast-dso", enable_t16=False,
                ):
                    assert not gl.prefill_f16_staging_enabled()
                    launch()
            launch()
        assert [entry["key"]["variant"] for entry in records] == [_PARENT, _STAGED, _STAGED, _PARENT]
        inline = ("inline", 1, 2, 3, 256, 5120, 12288,
                  dict(stream=stream, runtime=runtime, library="parent-dso"))
        assert events == [
            inline,
            ("cast", 1, 5000, 256 * 5120, dict(stream=stream, runtime=runtime, library="cast-dso")),
            ("staged", 5000, 2, 3, 256, 5120, 12288,
             dict(stream=stream, runtime=runtime, library="staged-dso")),
            ("cast", 1, 8000, 256 * 5120, dict(stream=stream, runtime=runtime, library="cast-dso")),
            ("staged", 8000, 2, 3, 256, 5120, 12288,
             dict(stream=stream, runtime=runtime, library="staged-dso")),
            inline,
        ]
    finally:
        gl.clear_gguf_linear_dispatch_cache()


@pytest.mark.parametrize("backend,quant,enabled", [
    (_BACKEND, _QUANT, True),
    (_BACKEND, "gguf_iq4_nl", True),
    (_BACKEND, "gguf_iq3_s", False),
    ("hip_gfx1100", _QUANT, False),
    (None, _QUANT, False),
])
def test_resident_binds_iq_staging_without_enabling_t16(monkeypatch, backend, quant, enabled):
    session = object.__new__(runner.Qwen35GGUFResidentSession)
    session.use_prefill_f16_staging = False
    layer = SimpleNamespace(weights={"ffn_up": SimpleNamespace(spec=SimpleNamespace(quant_key=quant))})
    session.runner = SimpleNamespace(
        backend=backend,
        weights=SimpleNamespace(layers=(layer,)),
        _cast_library=lambda: "cast-dso",
    )
    created = []

    def allocate():
        created.append(True)
        return SimpleNamespace(ptr=5000, nbytes=4000)

    monkeypatch.setattr(session, "_ensure_prefill_f16_staging_buffer", allocate)
    with session._prefill_f16_staging_context():
        assert not gl.prefill_f16_staging_enabled()
        workspace = gl.prefill_f16_staging_workspace()
        if enabled:
            assert (workspace.ptr, workspace.nbytes, workspace.cast_library) == (5000, 4000, "cast-dso")
        else:
            assert workspace is None
    assert created == ([True] if enabled else [])
    assert gl.prefill_f16_staging_workspace() is None


def test_prefill_f16_staged_group_reuses_cast_for_shared_activation(monkeypatch):
    import hipengine.kernels.hip_gfx1100.fused.gguf_ops as gguf_ops

    quant = "gguf_test_staged_group"
    casts = []
    launches = []

    def fake_cast(src, dst, count, **kwargs):
        casts.append((src, dst, count, kwargs))

    def staged(x, weight_ptr, out, rows, in_features, out_features, **kwargs):
        launches.append((x, out, rows, in_features, out_features, kwargs))

    register(
        KernelKey(_BACKEND, "linear", quant, gl.PREFILL_F16_STAGING_VARIANT),
        staged,
        replace=True,
    )
    monkeypatch.setattr(gguf_ops, "gguf_cast_bf16_to_f16", fake_cast)
    runtime = object()
    kwargs = {"stream": 7}
    allocation = SimpleNamespace(tensor=SimpleNamespace(ptr=2))
    weight = SimpleNamespace(allocation=lambda name: allocation)

    def launch(x_ptr, out_ptr):
        assert gl._launch_prefill_f16_staged(
            None, weight, x_ptr, out_ptr, 64, 128, 256, kwargs,
            backend=_BACKEND, quant=quant, layer="linear", runtime=runtime,
        )

    with gl.prefill_f16_staging_session(
        workspace_ptr=5000, workspace_nbytes=64 * 128 * 2,
        cast_library="cast-dso", enable_t16=True,
    ):
        with gl.prefill_f16_staged_group():
            launch(11, 101)
            launch(11, 102)
            launch(12, 103)
        launch(11, 104)
    assert [c[0] for c in casts] == [11, 12, 11]
    assert [entry[0] for entry in launches] == [5000, 5000, 5000, 5000]
    assert [entry[1] for entry in launches] == [101, 102, 103, 104]
