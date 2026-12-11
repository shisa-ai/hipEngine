"""Write submission is not GPU completion, and exceptions survive probing."""
from types import SimpleNamespace as NS
import pytest
from audit.hipaudit.perflint.kv_write_probe import capture_kv_writes


def test_overlapping_capture_refused_and_other_thread_calls_unchanged():
    from concurrent.futures import ThreadPoolExecutor
    original = lambda *args: 'original'
    name = 'qwen35_write_paged_kv_mixed_value_bf16_spans'
    module = NS(**{name: original})
    with capture_kv_writes(module, read=lambda x: x) as records:
        installed = getattr(module, name)
        with pytest.raises(RuntimeError, match='already active'):
            with capture_kv_writes(module, read=lambda x: x):
                pass
        assert getattr(module, name) is installed
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(getattr(module, name)).result() == 'original'
        assert records == []
    assert getattr(module, name) is original
    with capture_kv_writes(module, read=lambda x: x):
        pass
    assert getattr(module, name) is original


def test_actual_arguments_return_and_failure(monkeypatch):
    from audit.hipaudit.perflint import kv_write_probe
    monkeypatch.setattr(kv_write_probe, 'capture_spans', lambda spans, **kw: {'observed': spans})
    def write(key_ptr, value_ptr, key_cache_ptr, value_cache_ptr, spans,
              block_size, num_kv_heads, head_dim, *, stream=0):
        if key_ptr < 0:
            raise ValueError('bad input')
        return 'unchanged'
    module = NS(qwen35_write_paged_kv_mixed_value_bf16_spans=write)
    with capture_kv_writes(module, read=lambda x: x) as records:
        assert module.qwen35_write_paged_kv_mixed_value_bf16_spans(1, 2, 3, 4, 'actual', 256, 2, 128) == 'unchanged'
        with pytest.raises(ValueError, match='bad input'):
            module.qwen35_write_paged_kv_mixed_value_bf16_spans(-1, 2, 3, 4, 'actual', 256, 2, 128)
    assert module.qwen35_write_paged_kv_mixed_value_bf16_spans is write
    assert [r['status'] for r in records] == ['submitted', 'raised']
    assert records[0]['key_cache_ptr'] == 3
    assert records[0]['spans']['observed'] == 'actual'
    assert records[0]['spans']['observation_point'] == 'before_kv_write_wrapper'
