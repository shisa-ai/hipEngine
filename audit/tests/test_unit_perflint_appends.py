"""Scheduler append observations are distinct from device transactions."""
import copy
import json
from pathlib import Path

from audit.hipaudit.perflint.quality_report import _scheduler_appends


def fixture():
    path = Path(__file__).parents[1] / 'fixtures/perflint/public-scheduler-appends-gfx1151.json'
    return [(sample, None) for profile in json.loads(path.read_text())['profiles'].values()
            for sample in profile['samples']]


def test_public_capture_appends_match_events():
    assert _scheduler_appends(fixture())['status'] == 'passed'


def test_missing_observations_are_unknown():
    assert _scheduler_appends([])['status'] == 'unknown'
    assert _scheduler_appends([({}, None)])['status'] == 'unknown'


def test_matching_missing_fields_do_not_pass():
    for field in ('request_id', 'token_id', 'finished', 'request_completed'):
        samples = fixture()
        del samples[0][0]['scheduler_appends'][0][field]
        del samples[0][0]['scheduler_events'][0][field]
        assert _scheduler_appends(samples)['status'] == 'unknown', field


def test_observed_failure_survives_missing_events():
    samples = fixture()
    samples[0][0]['scheduler_appends'][0]['status'] = 'raised'
    samples[0][0]['scheduler_events'] = None
    assert _scheduler_appends(samples)['status'] == 'failed'


def test_failed_reordered_and_wrong_owner_appends_fail():
    for field, value in [('status', 'raised'), ('ordinal', 9), ('request_id', -1),
                         ('token_id', -1), ('request_completed', True)]:
        samples = copy.deepcopy(fixture())
        samples[0][0]['scheduler_appends'][0][field] = value
        assert _scheduler_appends(samples)['status'] == 'failed', field
    samples = fixture()
    samples[0][0]['scheduler_appends'].pop()
    assert _scheduler_appends(samples)['status'] == 'failed'
