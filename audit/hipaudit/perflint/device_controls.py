"""Bounded opt-in reads of live KV metadata; never infer missing ownership."""
from __future__ import annotations


def read_integer_tensor(tensor, *, runtime, max_elements=65536):
    import numpy as np
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
    types = {'int32': np.int32, 'int64': np.int64, 'bool': np.bool_}
    dtype = types.get(tensor.dtype.value)
    if dtype is None:
        raise ValueError('device-control tensor must be integer or bool')
    count = int(tensor.numel)
    if count < 0 or count > max_elements:
        raise ValueError('device-control tensor exceeds bounded diagnostic read')
    host = np.empty(count, dtype=dtype)
    if count:
        copy_device_to_host(host_array_ptr(host), DeviceBuffer(int(tensor.ptr), host.nbytes),
                            host.nbytes, runtime=runtime)
    return host.tolist()


def check_span_rows(rows):
    """Check exposed uniform c1 metadata; not the full ownership contract."""
    failures, unknown = [], []
    observed = 0
    for index, row in enumerate(rows):
        state = row.get('state', {})
        spans = state.get('device_spans', {})
        tensors = spans.get('tensors', {})
        if spans.get('spans_mode') != 'uniform':
            unknown.append(f'row {index}: uniform spans not observed')
            continue
        counts = tensors.get('live_counts', {})
        if counts.get('status') != 'observed' or row.get('context_length') is None:
            unknown.append(f'row {index}: live count or context unavailable')
        elif counts.get('values') != [row['context_length']]:
            failures.append(f'row {index}: device live count differs from host context')
        else:
            observed += 1
        # Compare pages only when the allocation audit declares global page IDs.
        layout = state.get('kv_layout', {})
        pages = tensors.get('base_offsets', {})
        if not str(layout.get('pool_storage_layout', '')).startswith('global-arbitrary-pages:'):
            unknown.append(f'row {index}: page-table coordinate system not established')
        elif pages.get('status') != 'observed' or not layout.get('request_block_ids'):
            unknown.append(f'row {index}: page table or allocation unavailable')
        elif pages.get('values') != layout['request_block_ids']:
            failures.append(f'row {index}: device pages differ from request allocation')
    return {'status': 'failed' if failures else 'unknown' if unknown or not observed else 'passed',
            'failures': failures, 'unknown': unknown, 'observed_rows': observed,
            'complete_ownership_contract': False}


def capture_spans(spans, *, read):
    if spans is None:
        return {'status': 'unavailable', 'reason': 'no live spans exposed',
                'complete_ownership_contract': False, 'tensors': {}}
    tensors = {}
    for name in ('base_offsets', 'live_counts', 'token_positions', 'evict_mask',
                 'request_ids', 'row_positions'):
        tensor = getattr(spans, name, None)
        if tensor is None:
            tensors[name] = {'status': 'unavailable', 'values': None,
                             'reason': 'tensor absent in this layout; no default inferred'}
        else:
            tensors[name] = {'status': 'observed', 'values': read(tensor)}
    return {'status': 'partial', 'spans_mode': spans.spans_mode,
            'span_role': spans.span_role, 'max_live_count': int(spans.max_live_count),
            'tensors': tensors, 'complete_ownership_contract': False,
            'limitations': ['Post-step diagnostic snapshot, not proof of every kernel argument.',
                           'Transaction, routing and neighbor-isolation contracts are separate.']}
