"""Diagnostic reads preserve actual metadata and never invent absent tensors."""
from types import SimpleNamespace

import pytest

from audit.hipaudit.perflint.device_controls import capture_spans


def test_capture_reads_actual_values_and_preserves_missing_fields():
    values = {'base_offsets': [9, 12], 'live_counts': [7]}
    spans = SimpleNamespace(spans_mode='uniform', span_role='decode', max_live_count=32,
                            **{name: object() for name in values})
    seen = []
    def read(tensor):
        name = next(k for k in values if getattr(spans, k) is tensor)
        seen.append(name)
        return values[name]
    result = capture_spans(spans, read=read)
    assert result['tensors']['base_offsets']['values'] == [9, 12]
    assert result['tensors']['live_counts']['values'] == [7]
    assert result['tensors']['request_ids']['values'] is None
    assert result['tensors']['request_ids']['status'] == 'unavailable'
    assert seen == ['base_offsets', 'live_counts']
    assert not result['complete_ownership_contract']


@pytest.mark.parametrize('dtype,count', [('float32', 1), ('int64', 65537), ('int32', -1)])
def test_invalid_or_oversize_reads_fail_before_device_access(dtype, count):
    from audit.hipaudit.perflint.device_controls import read_integer_tensor
    tensor = SimpleNamespace(dtype=SimpleNamespace(value=dtype), numel=count)
    with pytest.raises(ValueError):
        read_integer_tensor(tensor, runtime=None)


def test_absent_spans_are_unavailable_without_reads():
    def read(tensor):
        raise AssertionError('must not read absent spans')
    assert capture_spans(None, read=read)['status'] == 'unavailable'
