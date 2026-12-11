"""Scoped BF16 KV-write argument observations, not device completion evidence."""
from contextlib import contextmanager
import inspect
import threading

from .device_controls import capture_spans


def check_kv_writes(rows):
    """Validate observed c1 BF16 append positions, not cache ownership."""
    failures, unknown, observed = [], [], 0
    for index, row in enumerate(rows):
        if row.get('phase') != 'decode':
            continue
        calls = row.get('kv_write_calls') or []
        if not calls:
            unknown.append(f'row {index}: write calls unavailable')
        for call in calls:
            if call.get('status') == 'raised':
                failures.append(f'row {index}: write wrapper raised')
            elif call.get('status') != 'submitted':
                unknown.append(f'row {index}: submission outcome unavailable')
            spans = call.get('spans', {})
            if (call.get('wrapper') != 'qwen35_write_paged_kv_mixed_value_bf16_spans'
                    or spans.get('spans_mode') != 'uniform' or spans.get('span_role') != 'decode'):
                unknown.append(f'row {index}: unsupported write contract')
                continue
            count = spans.get('tensors', {}).get('live_counts', {})
            if type(row.get('position')) is not int or count.get('status') != 'observed':
                unknown.append(f'row {index}: append position unavailable')
            elif count.get('values') != [row['position']]:
                failures.append(f'row {index}: wrapper append position differs from request')
            else:
                observed += 1
    return {'status': 'failed' if failures else 'unknown' if unknown or not observed else 'passed',
            'failures': failures, 'unknown': unknown, 'observed_calls': observed,
            'complete_ownership_contract': False,
            'scope': 'Observed BF16 append positions only; not device completion or page ownership'}


_capture_lock = threading.Lock()


@contextmanager
def capture_kv_writes(module, *, read):
    """Reject overlapping diagnostic patches; ordinary writes never take this lock."""
    if not _capture_lock.acquire(blocking=False):
        raise RuntimeError('KV write capture already active in this process')
    try:
        with _capture_kv_writes(module, read=read) as records:
            yield records
    finally:
        _capture_lock.release()


@contextmanager
def _capture_kv_writes(module, *, read):
    """Observe this thread's calls through the layer owner's imported wrapper."""
    name = 'qwen35_write_paged_kv_mixed_value_bf16_spans'
    original = getattr(module, name, None)
    records = []
    if original is None:
        yield records
        return
    signature = inspect.signature(original)
    thread = threading.get_ident()

    def wrapped(*args, **kwargs):
        if threading.get_ident() != thread:
            return original(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        record = {key: values[key] for key in
                  ('key_cache_ptr', 'value_cache_ptr', 'block_size', 'num_kv_heads', 'head_dim', 'stream')}
        spans = capture_spans(values['spans'], read=read)
        spans['observation_point'] = 'before_kv_write_wrapper'
        spans['limitations'] = ['Actual wrapper input snapshot; submission does not prove device completion.',
                               'Other write variants and graph replay are not covered by this hook.']
        record.update(wrapper=name, ordinal=len(records), status='entered', spans=spans)
        records.append(record)
        try:
            result = original(*args, **kwargs)
        except BaseException as error:
            record.update(status='raised', exception_type=type(error).__name__)
            raise
        record['status'] = 'submitted'
        return result

    setattr(module, name, wrapped)
    try:
        yield records
    finally:
        setattr(module, name, original)
