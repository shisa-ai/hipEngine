"""Mixed-quant GR fusion keeps the gate result's sigmoid semantics."""

from types import SimpleNamespace

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime import qwen4_exp_runner as runner_module
from hipengine.runtime.qwen4_exp_runner import Qwen4ExpGRScratch


def _weight(quant: str, ptr: int):
    return SimpleNamespace(
        backend="hip_gfx1100",
        spec=SimpleNamespace(quant_key=quant),
        allocations={"raw": object()},
        allocation=lambda name: SimpleNamespace(tensor=SimpleNamespace(ptr=ptr)),
    )


def test_mixed_quant_gr_read_stores_the_sigmoid_gate(monkeypatch) -> None:
    scratch = Qwen4ExpGRScratch(
        *(DeviceBuffer(0x1000 + index * 0x100, 0x100) for index in range(5)),
        runtime=object(),
    )
    calls = []
    monkeypatch.setattr(runner_module, "_qwen4_exp_gr_decode_fused_enabled", lambda *a: True)
    monkeypatch.setattr(runner_module, "is_registered", lambda key: False)
    monkeypatch.setattr(runner_module, "qwen4_exp_grouped_rmsnorm_bf16_f32", lambda *a, **k: None)
    monkeypatch.setattr(
        runner_module, "_qwen4_exp_gr_small_m_wmma_route",
        lambda **kwargs: (None, None, 0),
    )
    monkeypatch.setattr(runner_module, "qwen4_exp_gr_down_pack8_decode", lambda *a, **k: None)
    monkeypatch.setattr(runner_module, "launch_gguf_linear", lambda *a, **k: None)

    def gated_mean(normalized, gate, mixed, rows, branches, hidden, **kwargs):
        calls.append(kwargs.get("store_gate", True))

    monkeypatch.setattr(runner_module, "qwen4_exp_gated_mean_sigmoid_f32", gated_mean)
    result = runner_module.run_qwen4_exp_gr_read(
        0x2000,
        0x3000,
        _weight("gguf_q8_0", 0x4000),
        _weight("gguf_q6_k", 0x5000),
        None,
        scratch,
        rows=1,
        branches=4,
        hidden=2048,
        low_rank=256,
    )
    assert calls == [True]
    assert result.gate is scratch.gate
