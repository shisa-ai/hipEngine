"""Read explicitly mapped physical decode rows without assuming compact order."""


from contextlib import contextmanager
from inspect import signature


@contextmanager
def capture_decode_outputs(session_type, *, read=None):
    """Observe eager packed calls only; graph replay needs its own boundary."""
    name = 'step_batch_native'
    original = getattr(session_type, name, None)
    records = []
    if original is None:
        yield records
        return
    had, prior = name in vars(session_type), vars(session_type).get(name)
    call_signature = signature(original)
    reader = read_decode_outputs if read is None else read

    def wrapped(owner, *args, **kwargs):
        bound = call_signature.bind(owner, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        sessions = values.get('sessions')
        sessions = (owner,) if sessions is None else tuple(sessions)
        slots = values.get('active_slot_indices')
        slots = tuple(range(len(sessions))) if slots is None else tuple(slots)
        width = values.get('physical_rows')
        width = len(sessions) if width is None else width
        result = original(owner, *args, **kwargs)
        records.append({'sessions': sessions, 'active_slots': slots, 'physical_rows': width,
                        'readback': reader(owner, sessions, slots, width),
                        'observation_point': 'step_batch_native_return'})
        return result

    setattr(session_type, name, wrapped)
    try:
        yield records
    finally:
        if had:
            setattr(session_type, name, prior)
        else:
            delattr(session_type, name)


def read_decode_outputs(owner, sessions, active_slots, physical_rows):
    import numpy as np
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr

    sessions, active_slots = tuple(sessions), tuple(active_slots)
    if (type(physical_rows) is not int or physical_rows <= 0
            or len(sessions) != len(active_slots) or not sessions
            or len({id(session) for session in sessions}) != len(sessions)
            or any(session is None for session in sessions)
            or any(type(slot) is not int or slot < 0 or slot >= physical_rows for slot in active_slots)
            or len(set(active_slots)) != len(active_slots)):
        raise ValueError('invalid physical decode row mapping')
    vocab = int(owner.runner.vocab_size)
    if vocab <= 0:
        raise ValueError('invalid decode vocabulary extent')
    row_bytes = vocab * np.dtype(np.float32).itemsize
    buffer = getattr(owner, '_verify_logits_buf', None)
    if buffer is None or int(buffer.nbytes) < physical_rows * row_bytes:
        raise ValueError('physical decode logits buffer is incomplete')
    result = []
    for session, slot in zip(sessions, active_slots, strict=True):
        host = np.empty(vocab, dtype=np.float32)
        copy_device_to_host(host_array_ptr(host),
                            DeviceBuffer(int(buffer.ptr) + slot * row_bytes, row_bytes),
                            row_bytes, runtime=owner.runtime)
        result.append((session, host))
    return result
