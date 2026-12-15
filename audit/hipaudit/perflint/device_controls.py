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


def check_cache_views(rows):
    """Check observed prefill views against session backing, not page identity."""
    failures, unknown, observed = [], [], 0
    for index, row in enumerate(rows):
        if row.get('phase') != 'prefill':
            continue
        backing = (row.get('state') or {}).get('cache_backing') or {}
        layers = backing.get('layers', [])
        arguments = row.get('prefill_layer_arguments') or []
        if not arguments:
            unknown.append(f'row {index}: prefill cache views unavailable')
        for arg in arguments:
            matches = [layer for layer in layers if layer.get('layer') == arg.get('layer_id')]
            if len(matches) != 1:
                unknown.append(f'row {index}: unique layer backing unavailable')
                continue
            for name in ('key_cache', 'value_cache'):
                base = matches[0].get(name) or {}
                view = (arg.get('cache_views') or {}).get(name) or {}
                values = [base.get('ptr'), base.get('nbytes'), view.get('ptr'), view.get('nbytes')]
                if any(value is None for value in values):
                    unknown.append(f'row {index}: {name} address or extent unavailable')
                elif any(type(value) is not int or value <= 0 for value in values):
                    failures.append(f'row {index}: invalid {name} address or extent')
                elif view['ptr'] < base['ptr'] or view['ptr'] + view['nbytes'] > base['ptr'] + base['nbytes']:
                    failures.append(f'row {index}: {name} view outside session backing')
                else:
                    observed += 1
    return {'status': 'failed' if failures else 'unknown' if unknown or not observed else 'passed',
            'failures': failures, 'unknown': unknown, 'observed_views': observed,
            'scope': 'Prefill cache view containment only, not exact request-page addressing or device writes.'}


def check_allocation_coordinates(rows):
    """Validate host allocation coordinates without requiring contiguous pages."""
    failures, unknown = [], [] if rows else ['no allocation rows observed']
    for index, row in enumerate(rows):
        allocation = row.get('kv_allocation') or {}
        label = f'row {index}'
        owner, expected = allocation.get('request_id'), row.get('request_id')
        if owner is None or expected is None:
            unknown.append(label + ': allocation owner unavailable')
        elif owner != expected:
            failures.append(label + ': foreign allocation owner')
        pages, origin = allocation.get('block_ids'), allocation.get('chunk_start_block_id')
        if pages is None or origin is None:
            unknown.append(label + ': page coordinates unavailable')
            continue
        if (not isinstance(pages, list) or not pages or type(origin) is not int or origin < 0
                or any(type(page) is not int or page < origin for page in pages)):
            failures.append(label + ': invalid page coordinates')
            continue
        if len(set(pages)) != len(pages):
            failures.append(label + ': duplicate allocation pages')
        capacity = allocation.get('pool_page_capacity')
        if capacity is None:
            unknown.append(label + ': pool page bound unavailable')
        elif type(capacity) is not int or capacity <= 0 or any(page >= capacity for page in pages):
            failures.append(label + ': page outside pool capacity')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown,
            'scope': 'Host allocation coordinates only; cache pointer mapping and device writes are separate.'}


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


def check_prefill_arguments(rows):
    """Check observed uniform c1 layer arguments, not complete layer coverage."""
    failures, unknown, observed = [], [], 0
    for index, row in enumerate(rows):
        if row.get('phase') != 'prefill':
            continue
        readback = row.get('prefill_output_readback') or {}
        if readback.get('last_output_matches') is False:
            failures.append(f'row {index}: slab-return logits differ from post-prefill readback')
        arguments = row.get('prefill_layer_arguments', [])
        if not arguments:
            unknown.append(f'row {index}: prefill arguments not observed')
        for arg in arguments:
            label = f"row {index} layer {arg.get('layer_id')}"
            start, count, context = arg.get('start'), arg.get('rows'), row.get('context_length')
            if any(type(v) is not int for v in (start, count, context)):
                unknown.append(label + ': schedule bounds unavailable')
                continue
            if start < 0 or count <= 0 or start + count > context:
                failures.append(label + ': chunk lies outside request context')
                continue
            spans = arg.get('spans', {})
            if spans.get('spans_mode') != 'uniform' or spans.get('span_role') != 'prefill':
                unknown.append(label + ': uniform prefill spans unavailable')
                continue
            tensors = spans.get('tensors', {})
            complete = True
            for field, offset in (('row_positions', 0), ('live_counts', 1)):
                tensor = tensors.get(field, {})
                if tensor.get('status') != 'observed':
                    unknown.append(label + ': ' + field + ' unavailable')
                    complete = False
                elif tensor.get('values') != list(range(start + offset, start + count + offset)):
                    failures.append(label + ': ' + field + ' differs from chunk schedule')
                    complete = False
            append = arg.get('append_spans', {})
            if append.get('spans_mode') != 'uniform' or append.get('span_role') != 'prefill':
                unknown.append(label + ': uniform prefill append spans unavailable')
                complete = False
            else:
                for field in ('row_positions', 'live_counts'):
                    tensor = append.get('tensors', {}).get(field, {})
                    if tensor.get('status') != 'observed':
                        unknown.append(label + ': append ' + field + ' unavailable')
                        complete = False
                    elif tensor.get('values') != list(range(start, start + count)):
                        failures.append(label + ': append ' + field + ' differs from chunk schedule')
                        complete = False
            observed += int(complete)
    return {'status': 'failed' if failures else 'unknown' if unknown or not observed else 'passed',
            'failures': failures, 'unknown': unknown, 'observed_layer_calls': observed,
            'complete_ownership_contract': False,
            'limitations': ['Checks only observed c1 chunk positions/counts; layer completeness, page ownership and transactions are separate.']}


def check_decode_arguments(rows):
    """Check observed c1 uniform decode calls without inferring absent tensors."""
    failures, unknown, observed = [], [], 0
    for index, row in enumerate(rows):
        if row.get('phase') != 'decode':
            continue
        arguments = row.get('decode_layer_arguments', [])
        if not arguments:
            unknown.append(f'row {index}: decode arguments not observed')
        for arg in arguments:
            label = f"row {index} layer {arg.get('layer_id')}"
            position = arg.get('position')
            spans = arg.get('spans', {})
            if type(position) is not int or spans.get('spans_mode') != 'uniform' or spans.get('span_role') != 'decode':
                unknown.append(label + ': uniform decode position/spans unavailable')
                continue
            counts = spans.get('tensors', {}).get('live_counts', {})
            if counts.get('status') != 'observed':
                unknown.append(label + ': live counts unavailable')
                continue
            if position != row.get('position') or counts.get('values') != [position + 1]:
                failures.append(label + ': layer position/live count differs from request')
            else:
                observed += 1
    return {'status': 'failed' if failures else 'unknown' if unknown or not observed else 'passed',
            'failures': failures, 'unknown': unknown, 'observed_layer_calls': observed,
            'complete_ownership_contract': False,
            'limitations': ['Observed c1 positions/counts only; not complete layer, page ownership or transaction coverage.']}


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
