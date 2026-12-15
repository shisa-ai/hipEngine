"""Allocation metadata checks do not certify device pointer addressing."""
from audit.hipaudit.perflint.device_controls import check_allocation_coordinates


def test_allocation_owner_pages_bounds_and_unknown():
    allocation = dict(request_id=7, block_ids=[12, 13], chunk_start_block_id=8, pool_page_capacity=32)
    row = dict(request_id=7, kv_allocation=allocation)
    assert check_allocation_coordinates([row])['status'] == 'passed'
    allocation['block_ids'] = [12, 12]
    assert check_allocation_coordinates([row])['status'] == 'failed'
    allocation['block_ids'] = [12, 14]  # Noncontiguous allocations are legitimate.
    assert check_allocation_coordinates([row])['status'] == 'passed'
    allocation['block_ids'] = [32]
    assert check_allocation_coordinates([row])['status'] == 'failed'
    allocation['block_ids'] = None
    assert check_allocation_coordinates([row])['status'] == 'unknown'
    allocation['request_id'] = 9
    assert check_allocation_coordinates([row])['status'] == 'failed'
    assert check_allocation_coordinates([])['status'] == 'unknown'
