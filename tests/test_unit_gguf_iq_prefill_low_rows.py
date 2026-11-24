"""The one-row-tile IQ4_XS prefill owner reaches the launch only in its band."""
from types import SimpleNamespace

import pytest

import hipengine.kernels.hip_gfx1151  # noqa: F401
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
    iq_dense_mmq_session,
)
from hipengine.kernels.registry import KernelKey, register
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF
from hipengine.runtime import gguf_linear as gl

_BACKEND = "hip_gfx1151"
_QUANT = "gguf_iq4_xs"
_PARENT = "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out"
_LOW = "dense_wmma_w4a16_prefill_coop64_r1_bf16_bf16_out"


@pytest.mark.parametrize(("rows", "shape", "expected"), [
    (8, (17408, 5120), _LOW),
    (40, (17408, 5120), _LOW),
    (64, (5120, 17408), _LOW),
    (40, (6144, 5120), _LOW),
    (65, (17408, 5120), _PARENT),
    (128, (17408, 5120), _PARENT),
    (40, (4096, 5120), _PARENT),
])
def test_low_rows_owner_runs_only_inside_its_band(monkeypatch, rows, shape, expected):
    allocation = SimpleNamespace(tensor=SimpleNamespace(ptr=2))
    weight = SimpleNamespace(
        spec=SimpleNamespace(layout=LAYOUT_RAW_GGUF, quant_key=_QUANT,
                             slot_path="layers.3.ffn_up"),
        allocation=lambda name: allocation,
    )
    events = []
    stream, runtime = 7, object()

    def record(name):
        def launch(x, w, out, rows, k, n, **kwargs):
            events.append((name, x, w, out, rows, k, n, kwargs))
        return launch

    for variant, name in ((_PARENT, "parent"), (_LOW, "low")):
        register(KernelKey(_BACKEND, "linear", _QUANT, variant), record(name), replace=True)
    gl.clear_gguf_linear_dispatch_cache()
    try:
        with iq_dense_mmq_session(True), gl.record_gguf_linear_dispatch() as records:
            gl.launch_gguf_linear(
                weight, 1, 3, rows, *shape, backend=_BACKEND,
                runtime=runtime, stream=stream, use_wmma_prefill=True,
                libraries={_QUANT: "parent-dso", f"{_QUANT}:{_LOW}": "low-dso"},
            )
        owner = "low" if expected == _LOW else "parent"
        assert [entry["key"]["variant"] for entry in records] == [expected]
        assert events == [(owner, 1, 2, 3, rows, *shape,
                           dict(stream=stream, runtime=runtime, library=f"{owner}-dso"))]
    finally:
        gl.clear_gguf_linear_dispatch_cache()
