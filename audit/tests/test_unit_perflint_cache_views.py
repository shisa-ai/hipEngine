"""Cache view containment is distinct from exact request page addressing."""
from audit.hipaudit.perflint.device_controls import check_cache_views


def test_cache_view_containment_and_missing_backing():
    backing = {'ptr': 1000, 'nbytes': 400}
    view = {'ptr': 1100, 'nbytes': 300}
    row = {'phase': 'prefill', 'state': {'cache_backing': {'layers': [
        {'layer': 3, 'key_cache': backing, 'value_cache': backing}]}},
        'prefill_layer_arguments': [{'layer_id': 3, 'cache_views': {
            'key_cache': view, 'value_cache': view}}]}
    assert check_cache_views([row])['status'] == 'passed'
    view['ptr'] = 1200
    assert check_cache_views([row])['status'] == 'failed'
    view.update(ptr=1000, nbytes=400)  # Whole backing is a legitimate view.
    assert check_cache_views([row])['status'] == 'passed'
    row['state']['cache_backing']['layers'] = []
    assert check_cache_views([row])['status'] == 'unknown'
    assert check_cache_views([])['status'] == 'unknown'
