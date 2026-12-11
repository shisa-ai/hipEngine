"""Synthetic physical rows establish addressing, not GPU execution."""
import ctypes
from types import SimpleNamespace as NS
import numpy as np
import pytest
from audit.hipaudit.perflint.decode_output_probe import read_decode_outputs


def test_decode_hook_reads_at_return_and_restores_on_failure():
    from audit.hipaudit.perflint.decode_output_probe import capture_decode_outputs
    class Session:
        def step_batch_native(self, tokens, *, sessions=None, active_slot_indices=None, physical_rows=None):
            if not tokens:
                raise ValueError('empty')
            self.value = tokens[0]
            return 'result'
    owner, neighbor = Session(), Session()
    original = Session.step_batch_native
    def read(owner, sessions, slots, width):
        return (owner.value, sessions, slots, width)
    with pytest.raises(ValueError):
        with capture_decode_outputs(Session, read=read) as records:
            assert owner.step_batch_native([7], sessions=(neighbor,),
                active_slot_indices=(2,), physical_rows=3) == 'result'
            assert records[-1]['readback'] == (7, (neighbor,), (2,), 3)
            owner.step_batch_native([9])
            assert records[-1]['readback'] == (9, (owner,), (0,), 1)
            owner.step_batch_native([])
    assert len(records) == 2
    assert Session.step_batch_native is original


def test_sparse_decode_rows_do_not_read_padding(monkeypatch):
    from hipengine.core import memory
    source = np.array([[1, 2], [99, 99], [3, 4]], dtype=np.float32)
    calls = []
    def copy(dst, buffer, size, **kwargs):
        calls.append((buffer.ptr, size))
        ctypes.memmove(dst, buffer.ptr, size)
    monkeypatch.setattr(memory, 'copy_device_to_host', copy)
    owner = NS(runner=NS(vocab_size=2), runtime=None,
               _verify_logits_buf=NS(ptr=source.ctypes.data, nbytes=source.nbytes))
    a, b = object(), object()
    result = read_decode_outputs(owner, [a, b], [2, 0], 3)
    assert result[0][0] is a and result[1][0] is b
    assert [values.tolist() for _, values in result] == [[3, 4], [1, 2]]
    assert calls == [(source.ctypes.data + 16, 8), (source.ctypes.data, 8)]
    for slots in ([0, 0], [0, 3], [0], [False, 2]):
        with pytest.raises(ValueError, match='mapping'):
            read_decode_outputs(owner, [a, b], slots, 3)
    owner._verify_logits_buf.nbytes = 8
    with pytest.raises(ValueError, match='buffer'):
        read_decode_outputs(owner, [a, b], [0, 2], 3)
    assert len(calls) == 2
