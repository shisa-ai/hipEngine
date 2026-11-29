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
