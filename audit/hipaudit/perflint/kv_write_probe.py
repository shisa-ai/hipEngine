"""Scoped BF16 KV-write argument observations, not device completion evidence."""
from contextlib import contextmanager
import inspect
import threading

from .device_controls import capture_spans


@contextmanager
def capture_kv_writes(module, *, read):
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
