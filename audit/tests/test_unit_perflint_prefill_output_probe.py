"""Output row order follows the slab's explicit sampled-slot order."""
from audit.hipaudit.perflint.prefill_output_probe import capture_prefill_outputs


def test_output_subset_order_and_restoration():
    class Session:
        def _prefill_batch_native_single_slab(self, prompts, *, sessions=None,
                sample_output=True, _sample_output_slot_indices=None):
            self._verify_logits_buf = 'buffer'
            return 'result'
    owner, first, second = Session(), Session(), Session()
    original = Session._prefill_batch_native_single_slab
    with capture_prefill_outputs(Session) as records:
        assert owner._prefill_batch_native_single_slab([[1], [2]],
            sessions=(first, second), _sample_output_slot_indices=(1, 0)) == 'result'
        assert records[-1]['output_slot_indices'] == (1, 0)
        assert records[-1]['sessions'] == (first, second)
        assert records[-1]['logits_buffer'] == 'buffer'
        owner._prefill_batch_native_single_slab([[1]], sample_output=False)
        assert records[-1]['output_slot_indices'] == ()
    assert Session._prefill_batch_native_single_slab is original


def test_readback_runs_before_shared_buffer_is_overwritten():
    class Session:
        def __init__(self):
            self._verify_logits_buf = [0]
        def _prefill_batch_native_single_slab(self, prompts, *, sessions=None,
                sample_output=True, _sample_output_slot_indices=None):
            self._verify_logits_buf[0] = prompts[0][0]
    owner = Session()
    def read(record):
        return list(record['logits_buffer'])
    with capture_prefill_outputs(Session, read=read) as records:
        owner._prefill_batch_native_single_slab([[7]])
        owner._prefill_batch_native_single_slab([[9]])
    assert [r['readback'] for r in records] == [[7], [9]]
    assert records[0]['logits_buffer'] is records[1]['logits_buffer']


def test_logits_reader_maps_output_order_and_checks_extent(monkeypatch):
    import ctypes
    import numpy as np
    import pytest
    from types import SimpleNamespace as NS
    from hipengine.core import memory
    from audit.hipaudit.perflint.prefill_output_probe import read_prefill_outputs
    source = np.array([[1, 2], [3, 4]], dtype=np.float32)
    copies = []
    def copy(dst, buffer, size, **kwargs):
        copies.append(size)
        ctypes.memmove(dst, source.ctypes.data, size)
    monkeypatch.setattr(memory, 'copy_device_to_host', copy)
    a, b = object(), object()
    record = dict(owner=NS(runner=NS(vocab_size=2), runtime=None), sessions=(a, b),
                  output_slot_indices=(1, 0), logits_buffer=NS(ptr=1234, nbytes=16))
    result = read_prefill_outputs(record)
    assert result[0][0] is b and result[1][0] is a
    np.testing.assert_array_equal(result[0][1], [1, 2])
    np.testing.assert_array_equal(result[1][1], [3, 4])
    record['logits_buffer'].nbytes = 8
    with pytest.raises(ValueError, match='buffer'):
        read_prefill_outputs(record)
    assert copies == [16]


def test_default_single_session_and_exception_restore():
    class Session:
        def _prefill_batch_native_single_slab(self, prompts, *, sessions=None,
                sample_output=True, _sample_output_slot_indices=None):
            if not prompts:
                raise ValueError('empty')
    owner = Session()
    original = Session._prefill_batch_native_single_slab
    import pytest
    with pytest.raises(ValueError):
        with capture_prefill_outputs(Session) as records:
            owner._prefill_batch_native_single_slab([[1]])
            assert records[0]['sessions'] == (owner,)
            assert records[0]['output_slot_indices'] == (0,)
            owner._prefill_batch_native_single_slab([])
    assert len(records) == 1
    assert Session._prefill_batch_native_single_slab is original
