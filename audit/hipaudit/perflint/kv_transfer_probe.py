"""Opt-in packed/session transfer observations; not device completion evidence."""
from contextlib import contextmanager


@contextmanager
def capture_kv_transfers(session_type):
    name = '_copy_session_packed_kv_segments'
    original = getattr(session_type, name, None)
    records = []
    if original is None:
        yield records
        return
    had, prior = name in vars(session_type), vars(session_type).get(name)

    def wrapped(owner, session, packed_state, slot_index, layer_id, **kwargs):
        allocation = getattr(session, '_device_kv_allocation', None)
        pages = getattr(packed_state, 'page_ids', None)
        blocks = getattr(allocation, 'block_ids', None)
        record = {
            'request_id': getattr(allocation, 'request_id', None),
            'request_block_ids': list(blocks) if blocks is not None else None,
            'packed_page_ids': list(pages) if pages is not None else None,
            'slot_index': slot_index, 'layer_id': layer_id,
            'start_position': kwargs.get('start_position'), 'rows': kwargs.get('rows'),
            'packed_to_session': kwargs.get('packed_to_session'),
            'status': 'entered', 'observation_point': name,
            'device_completion_observed': False,
        }
        records.append(record)
        try:
            result = original(owner, session, packed_state, slot_index, layer_id, **kwargs)
        except BaseException as exc:
            record.update(status='raised', exception_type=type(exc).__name__)
            raise
        record['status'] = 'returned'
        return result

    setattr(session_type, name, wrapped)
    try:
        yield records
    finally:
        if had:
            setattr(session_type, name, prior)
        else:
            delattr(session_type, name)
