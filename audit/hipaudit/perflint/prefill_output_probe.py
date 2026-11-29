"""Diagnostic observation of packed prefill output ordering."""
from contextlib import contextmanager
from inspect import signature


def read_prefill_outputs(record):
    """Copy at slab return; later calls may overwrite the device buffer."""
    import numpy as np
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
    sessions, indices = record['sessions'], record['output_slot_indices']
    if (any(type(i) is not int or i < 0 or i >= len(sessions) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('invalid prefill output slot mapping')
    if not indices:
        return []
    owner = record['owner']
    vocab = int(owner.runner.vocab_size)
    if vocab <= 0:
        raise ValueError('invalid prefill vocabulary extent')
    host = np.empty((len(indices), vocab), dtype=np.float32)
    buffer = record.get('logits_buffer')
    if buffer is None or int(buffer.nbytes) < host.nbytes:
        raise ValueError('prefill output logits buffer is incomplete')
    copy_device_to_host(host_array_ptr(host), DeviceBuffer(int(buffer.ptr), host.nbytes),
                        host.nbytes, runtime=owner.runtime)
    return [(sessions[slot], host[index].copy()) for index, slot in enumerate(indices)]


@contextmanager
def capture_prefill_outputs(session_type, *, read=None):
    name = '_prefill_batch_native_single_slab'
    original = getattr(session_type, name, None)
    records = []
    if original is None:
        yield records
        return
    call_signature = signature(original)
    had, prior = name in vars(session_type), vars(session_type).get(name)

    def wrapped(owner, *args, **kwargs):
        bound = call_signature.bind(owner, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        sessions = values.get('sessions')
        sessions = (owner,) if sessions is None else tuple(sessions)
        indices = values.get('_sample_output_slot_indices')
        sample = values.get('sample_output')
        # Mirror only the executor's explicit output-order contract. Session
        # references remain local; they are not serializable request identities.
        if sample is True:
            indices = tuple(range(len(sessions))) if indices is None else tuple(indices)
        else:
            indices = ()
        result = original(owner, *args, **kwargs)
        records.append({'owner': owner, 'sessions': sessions, 'output_slot_indices': indices,
                        'logits_buffer': getattr(owner, '_verify_logits_buf', None),
                        'status': 'returned'})
        if read is not None and indices:
            records[-1]['readback'] = read(records[-1])
        return result

    setattr(session_type, name, wrapped)
    try:
        yield records
    finally:
        if had:
            setattr(session_type, name, prior)
        else:
            delattr(session_type, name)
