"""Synthetic physical rows establish addressing, not GPU execution."""
import ctypes
from types import SimpleNamespace as NS
import numpy as np
import pytest
from audit.hipaudit.perflint.decode_output_probe import read_decode_outputs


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
