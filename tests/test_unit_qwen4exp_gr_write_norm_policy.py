"""Residual-write deferral preserves row policy and pending-write ownership."""
import pytest
from hipengine.runtime import qwen4_exp_runner as runtime


@pytest.mark.parametrize('legacy', ['0', 'false', '1'])
@pytest.mark.parametrize('rows', [1, 512, 1023, 1024, 1025, 3073])
def test_pending_write_ignores_retired_switch(monkeypatch, legacy, rows):
    monkeypatch.setenv('HIPENGINE_QWEN4_EXP_GR_WRITE_NORM', legacy)
    expected = runtime.ResidualWrite(11,22,33) if rows >= 1024 else None
    assert runtime._qwen4_exp_gr_pending_write(rows,11,22,33) == expected
    handoff=[]
    assert runtime._qwen4_exp_gr_defer_write(handoff,rows,11,22,33) is (rows >= 1024)
    assert handoff == ([runtime.ResidualWrite(11,22,33,True)] if rows >= 1024 else [])
    assert runtime._qwen4_exp_gr_defer_write(None,rows,11,22,33) is False


@pytest.mark.parametrize('rows', [1, 2, 3, 4, 5, 8, 9, 37])
def test_narrow_verifier_defers_both_writes_only_in_scope(rows):
    assert runtime._qwen4_exp_gr_pending_write(rows, 11, 22, 33) is None
    token = runtime._VERIFY_GR_DECODE_ROWS.set(True)
    try:
        narrow = 2 <= rows <= 8
        assert runtime._qwen4_exp_gr_pending_write(rows, 11, 22, 33) == (
            runtime.ResidualWrite(11, 22, 33) if narrow else None
        )
        handoff = []
        assert runtime._qwen4_exp_gr_defer_write(handoff, rows, 11, 22, 33) is narrow
        assert handoff == ([runtime.ResidualWrite(11, 22, 33, True)] if narrow else [])
    finally:
        runtime._VERIFY_GR_DECODE_ROWS.reset(token)


def test_verifier_scalar_fallback_does_not_reenter_row_split(monkeypatch):
    scratch = runtime.Qwen4ExpGRScratch(*(runtime.DeviceBuffer(1024, 4096) for _ in range(5)),
                                      runtime=object())
    calls = []

    def scalar(*args, **kwargs):
        calls.append(args[0])
        raise StopIteration

    monkeypatch.setattr(runtime, '_run_qwen4_exp_gr_norm_down', scalar)
    token = runtime._VERIFY_GR_DECODE_ROWS.set(True)
    try:
        with pytest.raises(StopIteration):
            runtime.run_qwen4_exp_gr_read(128, 256, None, None, None, scratch,
                                         rows=3, branches=2, hidden=64, low_rank=32)
    finally:
        runtime._VERIFY_GR_DECODE_ROWS.reset(token)
    assert calls == [128]


@pytest.mark.parametrize('bf16', [False,True])
def test_flush_keeps_payload_dtype(monkeypatch,bf16):
    calls=[]
    monkeypatch.setattr(runtime,'qwen4_exp_gr_write_bf16_bf16',lambda *a,**kw:calls.append(('bf16',a,kw)))
    monkeypatch.setattr(runtime,'qwen4_exp_gr_write_bf16_f32',lambda *a,**kw:calls.append(('f32',a,kw)))
    runtime._qwen4_exp_gr_flush_write(runtime.ResidualWrite(11,22,33,bf16),44,1024,4,256,stream=7,runtime='hip')
    assert calls == [('bf16' if bf16 else 'f32',(11,22,33,44,1024,4,256),dict(stream=7,runtime='hip'))]


def test_a_held_write_goes_with_the_one_that_ends_the_layer(monkeypatch):
    sums = runtime.qwen4_exp_prompt_mixer.ExpertSum(1, 2, 3, 4, 8, 256)
    handoff, held = [], runtime.ResidualWrite(11, 22, 33)
    assert runtime._qwen4_exp_gr_defer_write(handoff, 1024, 55, 66, 77, experts=sums, held=held)
    assert handoff == [runtime.ResidualWrite(11, 66, 77, True, 22, 33, sums)] and handoff[0].settles
    assert not held.settles and not runtime.ResidualWrite(11, 22, 33, True).settles
    calls = []
    monkeypatch.setattr(runtime.qwen4_exp_prompt_mixer, 'qwen4_exp_prompt_settle', lambda *a, **kw: calls.append((a, kw)))
    runtime._qwen4_exp_gr_flush_write(handoff[0], 44, 1024, 4, 256, stream=7, runtime='hip')
    assert calls == [((11, 77, 44), dict(rows=1024, hidden=256, eps=1e-6, block_ptr=0, experts=sums, prior_ptr=22,
                                         prior_logits_ptr=33, stream=7, runtime='hip'))]
