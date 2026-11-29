"""Closeout never turns unbound verdicts or selected tests into measured wins."""
import copy

from audit.hipaudit.perflint.closeout import closeout_report
from audit.tests.test_unit_perflint_census import run_record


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


def test_changed_source_is_not_a_stable_measurement():
    run = run_record(); run["source_changed_during_capture"] = True
    assert closeout_report(run)["measurement_validity"] == "invalid"
