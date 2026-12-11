"""Closeout never turns unbound verdicts or selected tests into measured wins."""
import copy

import pytest

from audit.hipaudit.perflint.closeout import closeout_report
from audit.tests.test_unit_perflint_census import run_record


@pytest.mark.parametrize('field', [
    'kv_transfer_consistency', 'cache_view_consistency',
    'allocation_coordinate_consistency', 'prefill_argument_consistency',
])
@pytest.mark.parametrize('bound', [True, False])
@pytest.mark.parametrize('status', ['passed', 'failed', 'unknown'])
def test_observed_ownership_checks_require_capture_binding(field, bound, status):
    quality = {'census_binding': {'status': 'observed' if bound else 'unknown'},
               field: {'status': status}}
    report = closeout_report(run_record(), quality=quality)
    checks = {check['name']: check['status'] for check in report['checks']}
    assert checks[field] == (status if bound else 'unknown')
    assert report['measurement_validity'] == (
        'invalid' if bound and status == 'failed' else 'unknown')
    assert not report['eligible_for_measured_best']


def test_self_certified_pass_does_not_substantiate_a_win():
    run = run_record()
    run["correctness"]["status"] = "passed"
    run["work_valid"] = True
    run["source_changed_during_capture"] = False
    report = closeout_report(run, baseline=copy.deepcopy(run))
    assert report["measurement_validity"] == "unknown"
    assert not report["eligible_for_measured_best"]
    assert next(c for c in report["checks"] if c["name"] == "independent_profile_evaluation")["status"] == "unknown"


def test_incomplete_work_is_invalid_and_impact_gaps_are_visible():
    run = run_record(); run["work_valid"] = False
    report = closeout_report(run, impact={"tests": [], "unresolved": [{"path": "new.hip"}], "findings": []})
    assert report["measurement_validity"] == "invalid"
    tests = next(c for c in report["checks"] if c["name"] == "owning_tests")
    assert tests["status"] == "unknown" and tests["evidence"]["unresolved"]


def test_bound_smoke_is_not_full_profile_pass():
    quality = {'census_binding': {'status': 'observed'},
               'numerical': {'hard_gates_passed': True},
               'host_ownership': {'status': 'passed'}}
    report = closeout_report(run_record(), quality=quality)
    checks = {c['name']: c['status'] for c in report['checks']}
    assert checks['public_numerical_smoke'] == 'passed'
    assert checks['independent_profile_evaluation'] == 'unknown'
    assert not report['eligible_for_measured_best']
    quality['census_binding']['status'] = 'unknown'
    report = closeout_report(run_record(), quality=quality)
    assert next(c for c in report['checks'] if c['name'] == 'public_numerical_smoke')['status'] == 'unknown'


def test_bound_numerical_failure_invalidates_evidence_but_unbound_does_not():
    quality = {'census_binding': {'status': 'observed'},
               'numerical': {'hard_gates_passed': False}}
    assert closeout_report(run_record(), quality=quality)['measurement_validity'] == 'invalid'
    quality['census_binding']['status'] = 'unknown'
    assert closeout_report(run_record(), quality=quality)['measurement_validity'] == 'unknown'


def test_repeat_state_failure_requires_bound_diagnostic():
    for bound in (True, False):
        for status in ('passed', 'failed', 'unknown'):
            quality = {'census_binding': {'status': 'observed' if bound else 'unknown'},
                       'repeat_state_consistency': {'status': status}}
            report = closeout_report(run_record(), quality=quality)
            checks = {c['name']: c['status'] for c in report['checks']}
            assert checks['repeat_state_consistency'] == (status if bound else 'unknown')
            assert report['measurement_validity'] == ('invalid' if bound and status == 'failed' else 'unknown')
            assert not report['eligible_for_measured_best']


def test_sampling_failure_requires_bound_diagnostic():
    for bound in (True, False):
        for status in ('passed', 'failed', 'unknown'):
            quality = {'census_binding': {'status': 'observed' if bound else 'unknown'},
                       'sampling_consistency': {'status': status}}
            report = closeout_report(run_record(), quality=quality)
            checks = {c['name']: c['status'] for c in report['checks']}
            assert checks['sampling_consistency'] == (status if bound else 'unknown')
            assert report['measurement_validity'] == ('invalid' if bound and status == 'failed' else 'unknown')
            assert not report['eligible_for_measured_best']


def test_bound_repeat_failure_is_visible_and_invalid():
    for bound in (True, False):
        for repeat in (True, False, None):
            quality = {'census_binding': {'status': 'observed' if bound else 'unknown'},
                       'repeat_logits_exact': repeat, 'state_finiteness': 'passed'}
            report = closeout_report(run_record(), quality=quality)
            checks = {c['name']: c['status'] for c in report['checks']}
            expected = ('passed' if repeat else 'failed') if bound and repeat is not None else 'unknown'
            assert checks['public_repeat_determinism'] == expected
            assert checks['state_finiteness'] == ('passed' if bound else 'unknown')
            assert report['measurement_validity'] == ('invalid' if bound and repeat is False else 'unknown')
            assert not report['eligible_for_measured_best']


def test_span_coverage_is_selected_by_measured_phase():
    quality = {'census_binding': {'status': 'observed'},
               'device_span_consistency': {'status': 'unknown'},
               'device_span_consistency_by_phase': {'decode': {'status': 'passed'},
                                                     'prefill': {'status': 'unknown'}}}
    for phase in ('decode', 'prefill'):
        run = run_record()
        run['scenario']['phase'] = phase
        report = closeout_report(run, quality=quality)
        checks = {c['name']: c['status'] for c in report['checks']}
        assert checks['measured_phase_device_spans'] == ('passed' if phase == 'decode' else 'unknown')
        assert checks['device_span_consistency'] == 'unknown'
        assert report['measurement_validity'] == 'unknown'


def test_owning_test_failure_invalidates_only_matching_source():
    run = run_record()
    execution = {'verdict': 'failed', 'source': dict(run['source']),
                 'impact': {'findings': []}}
    assert closeout_report(run, test_execution=execution)['measurement_validity'] == 'invalid'
    execution['source']['commit'] = 'other'
    assert closeout_report(run, test_execution=execution)['measurement_validity'] == 'unknown'
    execution['source'] = dict(run['source'])
    execution['verdict'] = 'unknown'
    assert closeout_report(run, test_execution=execution)['measurement_validity'] == 'unknown'


def test_baseline_advisory_missing_compatible_and_incompatible_controls():
    run = run_record()
    missing = closeout_report(run)
    assert 'PERF015' in {f['rule_id'] for f in missing['findings']}
    matched = closeout_report(run, baseline=copy.deepcopy(run))
    assert 'PERF015' not in {f['rule_id'] for f in matched['findings']}
    different = copy.deepcopy(run)
    different['scenario']['shape']['batch_width'] = 99
    report = closeout_report(run, baseline=different)
    assert 'PERF015' in {f['rule_id'] for f in report['findings']}
    assert report['measurement_validity'] == 'unknown'
    assert not report['eligible_for_measured_best']


def test_resolved_group_failure_requires_matching_census():
    quality = {'census_binding': {'status': 'observed'},
               'resolved_group_consistency': {'status': 'failed'}}
    report = closeout_report(run_record(), quality=quality)
    assert report['measurement_validity'] == 'invalid'
    assert next(c for c in report['checks'] if c['name'] == 'resolved_group_consistency')['status'] == 'failed'
    quality['census_binding']['status'] = 'unknown'
    assert closeout_report(run_record(), quality=quality)['measurement_validity'] == 'unknown'
    quality['census_binding']['status'] = 'observed'
    quality['resolved_group_consistency']['status'] = 'passed'
    assert not closeout_report(run_record(), quality=quality)['eligible_for_measured_best']


def test_profile_binding_names_missing_producer_inputs():
    report = closeout_report(run_record())
    binding = next(c for c in report['checks'] if c['name'] == 'evaluation_to_measurement_binding')
    assert binding['status'] == 'unknown'
    assert 'source differs or is unavailable' in binding['evidence']['reasons']
    assert 'producer controls are not recorded as observed' in binding['evidence']['reasons']
    assert not report['eligible_for_measured_best']


def test_matching_producer_identity_does_not_manufacture_schedule_binding():
    run = run_record()
    run['builds'] = [{'sha256': 'binary'}]
    receipt = {'status': 'observed', 'coverage': {'controls': 'schedule_derived'},
               'identity': {'source': copy.deepcopy(run['source']), 'builds': run['builds'],
                            'entry_point': run['scenario']['entry_point'],
                            'model': {'fingerprint': run['scenario']['model']}}}
    report = closeout_report(run, replay={'status': 'observed', 'producer_provenance': receipt})
    binding = next(c for c in report['checks'] if c['name'] == 'evaluation_to_measurement_binding')
    assert binding['status'] == 'unknown'
    assert not any('differs' in reason for reason in binding['evidence']['reasons'])
    assert any('schedule' in reason for reason in binding['evidence']['reasons'])
    assert 'producer controls are not recorded as observed' in binding['evidence']['reasons']
    assert not report['eligible_for_measured_best']


def test_unbound_profile_failure_is_not_a_census_finding():
    run = run_record()
    replay = {'status': 'observed', 'evaluation': {
        'decision': {'status': 'failed'},
        'variant_manifest_sha256': 'unrelated',
        'execution_profile': run['scenario']['profile']}}
    report = closeout_report(run, replay=replay)
    checks = {c['name']: c['status'] for c in report['checks']}
    assert checks['independent_profile_evaluation'] == 'failed'
    assert checks['evaluation_to_measurement_binding'] == 'unknown'
    assert 'PERF026' not in {f['rule_id'] for f in report['findings']}
    assert report['measurement_validity'] == 'unknown'


def test_profile_schedule_association_requires_exact_bound_public_rows():
    row = {'request_id': 'r', 'input_token_id': 4, 'position': 3, 'context_length': 4}
    quality = {'census_binding': {'status': 'observed'},
               'observed_schedules': [[dict(row, phase='decode')]]}
    run = run_record()
    run['builds'] = [{'sha256': 'binary'}]
    receipt = {'status': 'observed', 'identity': {
        'source': copy.deepcopy(run['source']), 'builds': copy.deepcopy(run['builds']),
        'model': {'fingerprint': run['scenario']['model']},
        'entry_point': run['scenario']['entry_point']}}
    replay = {'status': 'observed', 'producer_provenance': receipt, 'capture_inputs': {
        'candidate_capture': [{'control_schedule': [dict(row)]}]}}
    def association():
        report = closeout_report(run, quality=quality, replay=replay)
        assert not report['eligible_for_measured_best']
        schedule = next(c for c in report['checks'] if c['name'] == 'profile_public_schedule_match')
        binding = next(c for c in report['checks'] if c['name'] == 'evaluation_to_measurement_binding')
        assert binding['status'] == 'unknown'
        missing_schedule = 'Producer receipt has no measured workload/row schedule association.'
        assert (missing_schedule in binding['evidence']['reasons']) == (schedule['status'] != 'observed')
        assert 'Complete observed profile-control and task coverage is not established.' in binding['evidence']['reasons']
        return schedule
    assert association()['status'] == 'observed'
    for key in ('source', 'builds', 'model', 'entry_point'):
        original = receipt['identity'][key]
        receipt['identity'][key] = None
        assert association()['status'] == 'unknown'
        receipt['identity'][key] = original
    receipt['status'] = 'invalid'
    assert association()['status'] == 'unknown'
    receipt['status'] = 'observed'
    quality['observed_schedules'].append([dict(row, request_id='r2', phase='decode')])
    assert association()['status'] == 'unknown'
    replay['capture_inputs']['repeat_capture'] = [{'control_schedule': [dict(row, request_id='r2')]}]
    assert association()['status'] == 'observed'
    replay['capture_inputs']['repeat_capture'][0]['control_schedule'][0]['request_id'] = 'r'
    assert association()['status'] == 'unknown'
    quality['observed_schedules'].pop()
    replay['capture_inputs'].pop('repeat_capture')
    replay['capture_inputs']['candidate_capture'][0]['control_schedule'][0]['input_token_id'] = 99
    assert association()['status'] == 'unknown'
    replay['capture_inputs']['candidate_capture'][0]['control_schedule'][0]['input_token_id'] = 4
    quality['census_binding']['status'] = 'unknown'
    assert association()['status'] == 'unknown'


def test_control_match_requires_evaluator_schedule_and_logits_binding():
    from dataclasses import asdict
    from hipengine.benchmark.control_capture import RowControlPrimitives, derive_control_record
    control = asdict(derive_control_record(RowControlPrimitives(
        scenario_id='s', scenario_step=0, request_id='r', input_token_id=2,
        position=3, context_length=4, route_top_k=1, graph_bucket='eager', rng_seed=0)))
    quality = {'census_binding': {'status': 'observed'}, 'observed_controls': [[control]]}
    replay = {'status': 'observed', 'capture_inputs': {
        'candidate_capture': [{'controls': [control]}]}}
    report = closeout_report(run_record(), quality=quality, replay=replay)
    check = next(c for c in report['checks'] if c['name'] == 'profile_public_controls_match')
    assert check['status'] == 'unknown'
    assert check['evidence']['status'] == 'unknown'  # No per-sample logits association.


def test_complete_control_match_is_reachable_but_not_full_profile_acceptance():
    from dataclasses import asdict
    from hipengine.benchmark.control_capture import RowControlPrimitives, derive_control_record
    from hipengine.execution_profiles import manifest_sha256
    control = asdict(derive_control_record(RowControlPrimitives(
        scenario_id='s', scenario_step=0, request_id='r', input_token_id=2,
        position=3, context_length=4, route_top_k=1, graph_bucket='eager', rng_seed=0)))
    run = run_record()
    run['builds'] = [{'sha256': 'binary'}]
    from hipengine.execution_profiles import build_variant_manifest, VariantSelection
    run['variant_manifest'] = build_variant_manifest(
        profile='strict', backend='hip_gfx1151', model='fixture', quant='q4',
        kv_policy='paged_bf16', graph_policy='eager',
        selections=(VariantSelection(layer='linear', scope='c1', selected_variant='exact',
                                     strict_fallback_variant='exact'),))
    quality = {'census_binding': {'status': 'observed'},
               'observed_controls': [[dict(control)]],
               'observed_schedules': [[dict(control)]], 'observed_logits_sha256': ['logits']}
    replay = {'status': 'observed', 'evaluation': {
        'decision': {'status': 'passed'}, 'execution_profile': run['scenario']['profile'],
        'variant_manifest_sha256': manifest_sha256(run['variant_manifest'])},
        'producer_provenance': {'status': 'observed', 'identity': {
            'source': copy.deepcopy(run['source']), 'builds': copy.deepcopy(run['builds']),
            'entry_point': run['scenario']['entry_point'],
            'model': {'fingerprint': run['scenario']['model']}}},
        'capture_inputs': {'candidate_capture': [{'controls': [dict(control)],
            'control_schedule': [dict(control)], 'logits': {'sha256': 'logits'}}]}}
    def status():
        report = closeout_report(run, quality=quality, replay=replay)
        assert not report['eligible_for_measured_best']
        return next(c['status'] for c in report['checks'] if c['name'] == 'profile_public_controls_match')
    assert status() == 'matched'
    quality['observed_controls'][0][0]['kv_base_offset'] = 8
    assert status() == 'mismatch'
    assert closeout_report(run, quality=quality, replay=replay)['measurement_validity'] == 'invalid'
    quality['census_binding']['status'] = 'unknown'
    assert closeout_report(run, quality=quality, replay=replay)['measurement_validity'] == 'unknown'
    quality['census_binding']['status'] = 'observed'
    quality['observed_controls'][0][0]['kv_base_offset'] = control['kv_base_offset']
    for target, key, value in [
        (quality, 'observed_logits_sha256', ['other']),
        (replay['producer_provenance']['identity'], 'source', {}),
        (replay['evaluation'], 'variant_manifest_sha256', 'other'),
        (quality, 'observed_schedules', [[dict(control, position=99)]]),
    ]:
        original = target[key]
        target[key] = value
        assert status() == 'unknown'
        target[key] = original


def test_changed_source_is_not_a_stable_measurement():
    run = run_record(); run["source_changed_during_capture"] = True
    assert closeout_report(run)["measurement_validity"] == "invalid"
