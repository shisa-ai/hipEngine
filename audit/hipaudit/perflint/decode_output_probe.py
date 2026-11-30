"""Read explicitly mapped physical decode rows without assuming compact order."""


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
