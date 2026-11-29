"""Opt-in packed/session transfer observations; not device completion evidence."""
from contextlib import contextmanager


def check_kv_transfers(rows):
    """Validate observed call ownership/ranges, not copy completeness or contents."""
    failures, unknown, observed = [], [], 0
    for index, row in enumerate(rows):
        if row.get('phase') != 'prefill':
            continue
        calls = row.get('kv_transfer_calls') or []
        if not calls:
            unknown.append(f'row {index}: transfer calls unavailable')
        for call in calls:
            label = f'row {index} layer {call.get("layer_id")}'
            if call.get('status') in ('entered', 'raised'):
                failures.append(label + ': transfer did not return')
            elif call.get('status') != 'returned':
                unknown.append(label + ': transfer return unavailable')
            request, owner = call.get('request_id'), row.get('request_id')
            if request is None or owner is None:
                unknown.append(label + ': request identity unavailable')
            elif request != owner:
                failures.append(label + ': transfer belongs to another request')
            start, count, end = call.get('start_position'), call.get('rows'), row.get('context_length')
            if any(type(value) is not int for value in (start, count, end)):
                unknown.append(label + ': transfer bounds unavailable')
            elif start < 0 or count <= 0 or start + count > end:
                failures.append(label + ': transfer outside request context')
            observed += 1
    return {'status': 'failed' if failures else 'unknown' if unknown or not observed else 'passed',
            'failures': failures, 'unknown': unknown, 'observed_calls': observed,
            'complete_ownership_contract': False,
            'scope': 'Observed transfer request identity and logical bounds; not page mapping, coverage or device completion.'}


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
