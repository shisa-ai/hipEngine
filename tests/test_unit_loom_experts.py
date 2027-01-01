"""Raw routed experts are one operation; FP16 intermediates never reach HIP down."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

from hipengine.runtime import qwen4_exp_runner as rr


def test_preconvert_reuses_down_output_until_gate_finishes(monkeypatch):
    from hipengine.kernels.hip_gfx1100.quant import loom_experts as ex

    events = []
    def kernel(name):
        return NS(root=name, launch=lambda args, **kw: events.append((name, tuple(args), kw['stream'])))
    lib = NS(route=kernel('routes'), gates={4: kernel('gate')}, downs={5: kernel('down')},
             spans=NS(ptr=100), runtime=object(), padded=False)
    monkeypatch.setattr(ex, 'bf16_to_fp16', lambda *args, **kw: events.append(('cast', args, kw['stream'])))
    ex._run(4, 5, 1, 2, 3, 4, 5, 6, 7, 8, 513, library=lib, stream=9)
    assert events == [('routes', (100 + 512 * 12, 2, 3), 9), ('cast', (1, 8, 513 * 2048), 9),
                      ('gate', (8, 3, 4, 5, 7), 9), ('down', (7, 3, 6, 8), 9)]
    # A padded set takes FP16 rows as they are.
    lib.padded, events[:] = True, []
    ex._run(4, 5, 1, 2, 3, 4, 5, 6, 7, 8, 513, library=lib, stream=9)
    assert events == [('routes', (100 + 512 * 12, 2, 3), 9), ('gate', (1, 3, 4, 5, 7), 9), ('down', (7, 3, 6, 8), 9)]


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
        assert not run(16) and not run(4097) and not run(ffn=768)
        for rows in (17, 129, 1024, 4095, 4096):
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
    # The padded set has longer rows, so it asks for more room.
    weights['expert_down'].spec.layout = rr.LAYOUT_RAW_GGUF
    with rr._loom_prefill(owner, 4096):
        assert rr._loom_experts(weights, scratch, 496, 2048, 512, 256, 8, rt, padded=True)
        assert rr._loom_experts(weights, scratch, 512, 2048, 512, 256, 8, rt)
        assert rr._loom_experts(weights, scratch, 512, 2048, 512, 256, 8, rt, padded=True) is None
