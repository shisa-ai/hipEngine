"""Raw routed experts are one operation; FP16 intermediates never reach HIP down."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

from hipengine.runtime import qwen4_exp_runner as rr


def test_routed_loom_selection(monkeypatch):
    rt = object()
    owner = NS(loom_q8_enabled=True, backend='hip_gfx1100', runtime=rt)
    def weight(q):
        return NS(backend=owner.backend, spec=NS(layout=rr.LAYOUT_RAW_GGUF, quant_key=q),
                  allocation=lambda name: NS(tensor=NS(ptr=8)))
    weights = dict(expert_gate=weight('gguf_q4_k'), expert_up=weight('gguf_q4_k'),
                   expert_down=weight('gguf_q5_k'))
    buf = NS(ptr=7, nbytes=1 << 24)
    scratch = NS(selected=buf, hidden_bf16=buf, expert_intermediate=buf, expert_down=buf,
                 routed=buf, routing=buf, group_gate_up=buf)
    op, combine = Mock(), Mock()
    monkeypatch.setattr(rr, 'LoomExperts', Mock(return_value=object()))
    monkeypatch.setattr(rr, 'resolve', lambda **key: op)
    monkeypatch.setattr(rr, 'weighted_sum_batch_out_bf16_f32w', combine)
    def run(rows=512, ffn=512):
        return rr._try_loom_experts(weights, scratch, rows, 2048, ffn, 256, 8, 3, rt)
    assert not run()
    with rr._loom_prefill(owner, 4096):
        assert not run(127) and not run(4097) and not run(ffn=768)
        for rows in (128, 129, 1024, 4095, 4096):
            assert run(rows)
        weights['expert_up'].spec.quant_key = 'gguf_q5_k'
        assert not run()
        weights['expert_gate'].spec.quant_key = 'gguf_q5_k'
        weights['expert_down'].spec.quant_key = 'gguf_q6_k'
        assert run()
        weights['expert_down'].spec.layout = 'packed'
        assert not run()
    assert not run()
    assert op.call_count == combine.call_count == 6
