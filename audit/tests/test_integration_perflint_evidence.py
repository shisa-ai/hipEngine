"""Real CPU evaluator replay; synthetic logits/controls do not establish GPU coverage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audit.hipaudit.perflint.evidence import replay_evaluator
from hipengine.benchmark.control_capture import schedule_c1_control_records, build_control_fixture
from hipengine.benchmark.execution_profiles import EXECUTION_PROFILE_CAPTURE_KIND
from hipengine.execution_profiles import build_variant_manifest, VariantSelection, manifest_sha256

ROOT = Path(__file__).resolve().parents[2]


def packet_fixture(root):
    def save(name, payload):
        (root / name).write_text(json.dumps(payload))
        return name
    manifests = {}
    for profile in ("strict", "production"):
        manifests[profile] = build_variant_manifest(
            profile=profile, backend="hip_gfx1151", model="fixture", quant="fixture",
            kv_policy="paged_bf16", graph_policy="eager",
            selections=(VariantSelection(layer="linear", scope="c1", selected_variant="exact",
                                         strict_fallback_variant="exact"),))
        save(f"{profile}-manifest.json", manifests[profile])
    np.save(root / "logits.npy", np.array([[4., 1., 0., -1.], [4., 1., 0., -1.]], dtype=np.float32))
    for name, profile, scenario in (("strict", "strict", "main"), ("candidate", "production", "main"),
                                    ("repeat", "production", "main"), ("isolation", "production", "neighbor")):
        controls = schedule_c1_control_records(scenario_id=scenario, request_id="request", prompt_ids=[1, 2],
                                               teacher_token_ids=[0], route_top_k=1, graph_bucket="eager")
        save(f"{scenario}-expected.json", build_control_fixture(scenario_id=scenario, records=controls))
        save(f"{name}.json", {"kind": EXECUTION_PROFILE_CAPTURE_KIND, "schema_version": 1,
            "execution_profile": profile, "scenario_id": scenario, "run_id": name,
            "variant_manifest_sha256": manifest_sha256(manifests[profile]), "repeat_index": int(name == "repeat"),
            "logits_path": "logits.npy", "selected_token_ids": [0, 0],
            "controls": [c.to_dict() for c in controls],
            "rows": [{"scenario_id": scenario, "scenario_step": i, "request_id": "request", "teacher_step": i,
                      "category": "fixture", "shape": "c1", "transition": "steady", "teacher_token_id": 0} for i in range(2)]})
    save("tasks.json", {"synthetic_task": {"passed": True, "evidence": "synthetic control"}})
    packet = {"schema_version": 1, "arithmetic_class": "T0",
              "variant_manifest": "production-manifest.json", "strict_manifest": "strict-manifest.json",
              "strict_capture": "strict.json", "candidate_capture": "candidate.json",
              "repeat_capture": ["repeat.json"], "isolation_capture": ["isolation.json"],
              "comparison_controls": ["neighbor-expected.json"], "expected_controls": "main-expected.json",
              "strict_expected_controls": "main-expected.json", "task_results": "tasks.json"}
    save("packet.json", packet)
    return root / "packet.json"


def test_replay_existing_gate_without_trusting_stored_pass(tmp_path):
    packet = packet_fixture(tmp_path)
    result = replay_evaluator(packet, root=ROOT)
    assert result["status"] == "observed", result
    assert result["evaluation"]["decision"]["status"] == "passed"
    assert not result["eligible_for_performance_claim"]
    assert any(i["path"].endswith("logits.npy") for i in result["inputs"])
    candidate_ref = result['capture_inputs']['candidate_capture'][0]
    assert candidate_ref['path'] == str(tmp_path / 'candidate.json')
    assert candidate_ref['run_id'] == 'candidate'
    assert candidate_ref['logits']['sha256']
    assert candidate_ref['rows'] == json.loads((tmp_path / 'candidate.json').read_text())['rows']
    assert candidate_ref['controls'] == json.loads((tmp_path / 'candidate.json').read_text())['controls']
    assert candidate_ref['control_schedule'][0]['input_token_id'] == 2
    assert candidate_ref['control_schedule'][1]['position'] == 2
    assert candidate_ref['sha256'] == next(i['sha256'] for i in result['inputs']
                                           if i['path'] == candidate_ref['path'])
    candidate = tmp_path / "candidate.json"
    bad = json.loads(candidate.read_text())
    bad["controls"][1]["state_owner_request_id"] = "wrong-owner"
    candidate.write_text(json.dumps(bad))
    result = replay_evaluator(packet, root=ROOT)
    assert result["status"] == "observed"
    assert result["evaluation"]["decision"]["status"] == "failed"
    assert not result["evaluation"]["control_semantics"]["passed"]


def test_real_evaluator_schedule_reaches_closeout_without_profile_promotion(tmp_path):
    from scripts.execution_profile_gguf_control_smoke import _write_capture_provenance
    from audit.hipaudit.perflint.closeout import closeout_report
    from audit.tests.test_unit_perflint_census import run_record
    packet = packet_fixture(tmp_path)
    run = run_record()
    run['builds'] = [{'output_sha256': {'binary': 'fixture'}}]
    run['variant_manifest'] = json.loads((tmp_path / 'production-manifest.json').read_text())
    run['scenario']['profile'] = 'production'
    receipt_path = _write_capture_provenance(
        tmp_path, source_before=run['source'], source_after=run['source'],
        model={'fingerprint': run['scenario']['model']}, builds=run['builds'],
        backend='fixture', target_arch='fixture',
        capture_paths=[tmp_path / f'{name}.json' for name in ('strict', 'candidate', 'repeat', 'isolation')])
    # This fixture explicitly models a public producer; it is not a GPU run.
    receipt = json.loads(receipt_path.read_text())
    receipt['entry_point'] = run['scenario']['entry_point']
    receipt_path.write_text(json.dumps(receipt))
    payload = json.loads(packet.read_text())
    payload['capture_provenance'] = receipt_path.name
    packet.write_text(json.dumps(payload))
    replay = replay_evaluator(packet, root=ROOT)
    assert replay['evaluation']['decision']['status'] == 'passed'
    quality = {'census_binding': {'status': 'observed'}, 'observed_schedules': [[
        {'phase': 'prefill', 'request_id': 'request', 'input_token_id': 2, 'position': 1, 'context_length': 2},
        {'phase': 'decode', 'request_id': 'request', 'input_token_id': 0, 'position': 2, 'context_length': 3}]]}
    import copy
    quality['observed_schedules'].append(copy.deepcopy(quality['observed_schedules'][0]))
    from audit.hipaudit.perflint.evidence import file_digest
    quality['observed_logits_sha256'] = [file_digest(tmp_path / 'logits.npy')] * 2
    report = closeout_report(run, replay=replay, quality=quality)
    checks = {c['name']: c for c in report['checks']}
    assert checks['profile_public_schedule_match']['status'] == 'observed'
    assert checks['evaluation_provenance_association']['status'] == 'observed'
    assert checks['evaluation_to_measurement_binding']['status'] == 'unknown'
    assert 'producer controls are not recorded as observed' in checks['evaluation_to_measurement_binding']['evidence']['reasons']
    assert not report['eligible_for_performance_claim']
    # Coverage labels are producer assertions, not additional observed controls.
    claimed = copy.deepcopy(replay)
    claimed['producer_provenance']['coverage'] = {
        'controls': 'observed', 'task_quality': 'passed', 'full_profile_contract': 'passed'}
    claimed_report = closeout_report(run, replay=claimed, quality=quality)
    assert not claimed_report['eligible_for_measured_best']
    assert next(c for c in claimed_report['checks']
                if c['name'] == 'evaluation_to_measurement_binding')['status'] == 'unknown'
    run['scenario']['profile'] = 'strict'
    mismatch = closeout_report(run, replay=replay, quality=quality)
    assert next(c for c in mismatch['checks'] if c['name'] == 'evaluation_provenance_association')['status'] == 'unknown'
    run['scenario']['profile'] = 'production'
    candidate_path = tmp_path / 'candidate.json'
    candidate = json.loads(candidate_path.read_text())
    candidate['controls'][1]['state_owner_request_id'] = 'foreign'
    candidate_path.write_text(json.dumps(candidate))
    # Refresh the synthetic producer receipt, not the evaluator verdict.
    from audit.hipaudit.perflint.evidence import file_digest
    receipt = json.loads(receipt_path.read_text())
    for ref in receipt['captures']:
        if ref['path'] == str(candidate_path):
            ref['sha256'] = file_digest(candidate_path)
    receipt_path.write_text(json.dumps(receipt))
    failed_replay = replay_evaluator(packet, root=ROOT)
    assert failed_replay['evaluation']['decision']['status'] == 'failed'
    failed_report = closeout_report(run, replay=failed_replay, quality=quality)
    assert failed_report['measurement_validity'] == 'invalid'
    assert 'PERF026' in {f['rule_id'] for f in failed_report['findings']}
    original = quality['observed_logits_sha256'][0]
    quality['observed_logits_sha256'][0] = 'different'
    assert closeout_report(run, replay=failed_replay, quality=quality)['measurement_validity'] == 'unknown'
    quality['observed_logits_sha256'][0] = original
    quality['observed_schedules'][0][1]['input_token_id'] = 3
    unbound = closeout_report(run, replay=failed_replay, quality=quality)
    assert unbound['measurement_validity'] == 'unknown'
    quality['observed_schedules'][0][1]['input_token_id'] = 3
    report = closeout_report(run, replay=replay, quality=quality)
    assert next(c for c in report['checks'] if c['name'] == 'profile_public_schedule_match')['status'] == 'unknown'


def test_replay_checks_producer_receipt_without_promoting_smoke(tmp_path):
    from scripts.execution_profile_gguf_control_smoke import _write_capture_provenance
    packet = packet_fixture(tmp_path)
    receipt = _write_capture_provenance(
        tmp_path, source_before={'commit': 'a'}, source_after={'commit': 'a'},
        model={}, builds=[], backend='fixture', target_arch='fixture',
        capture_paths=[tmp_path / f'{name}.json'
                       for name in ('strict', 'candidate', 'repeat', 'isolation')])
    payload = json.loads(packet.read_text())
    payload['capture_provenance'] = receipt.name
    packet.write_text(json.dumps(payload))
    result = replay_evaluator(packet, root=ROOT)
    assert result['producer_provenance']['status'] == 'observed'
    assert result['producer_provenance']['coverage']['full_profile_contract'] == 'unknown'
    assert not result['eligible_for_performance_claim']
    from audit.hipaudit.perflint.closeout import closeout_report
    from audit.tests.test_unit_perflint_census import run_record
    checks = {c['name']: c for c in closeout_report(run_record(), replay=result)['checks']}
    assert checks['producer_capture_association']['status'] == 'observed'
    assert checks['evaluation_to_measurement_binding']['status'] == 'unknown'
    original = receipt.read_text()
    for mutation in ('source', 'duplicate', 'missing'):
        content = json.loads(original)
        if mutation == 'source':
            content['source_after'] = {'commit': 'different'}
        elif mutation == 'duplicate':
            content['captures'].append(content['captures'][0])
        else:
            content['captures'] = []
        receipt.write_text(json.dumps(content))
        assert replay_evaluator(packet, root=ROOT)['producer_provenance']['status'] == 'invalid'
    receipt.write_text(original)
    logits = tmp_path / 'logits.npy'
    saved_logits = logits.read_bytes()
    np.save(logits, np.array([[5., 1., 0., -1.], [5., 1., 0., -1.]], dtype=np.float32))
    result = replay_evaluator(packet, root=ROOT)
    assert result['producer_provenance']['status'] == 'invalid'
    logits.write_bytes(saved_logits)
    capture = tmp_path / 'candidate.json'
    capture.write_text(capture.read_text() + '\n')
    result = replay_evaluator(packet, root=ROOT)
    assert result['producer_provenance']['status'] == 'invalid'
    assert result['evaluation']['decision']['status'] == 'passed'
    assert not result['eligible_for_performance_claim']


def test_nonfinite_logits_and_missing_repeat_cannot_win(tmp_path):
    packet = packet_fixture(tmp_path)
    np.save(tmp_path / "bad.npy", np.full((2, 4), np.nan, dtype=np.float32))
    path = tmp_path / "candidate.json"
    payload = json.loads(path.read_text()); payload["logits_path"] = "bad.npy"; path.write_text(json.dumps(payload))
    result = replay_evaluator(packet, root=ROOT)
    assert result["status"] == "observed", result
    assert result["evaluation"]["decision"]["status"] == "failed"
    packet_fixture(tmp_path)
    payload = json.loads(packet.read_text()); payload["repeat_capture"] = []; packet.write_text(json.dumps(payload))
    result = replay_evaluator(packet, root=ROOT)
    assert result["evaluation"]["decision"]["status"] == "failed"


def test_missing_raw_input_is_unavailable_not_pass(tmp_path):
    packet = packet_fixture(tmp_path)
    (tmp_path / "logits.npy").unlink()
    result = replay_evaluator(packet, root=ROOT)
    assert result["status"] == "unavailable" and result["evaluation"] is None


def test_threshold_override_is_not_accepted(tmp_path):
    packet = packet_fixture(tmp_path)
    payload = json.loads(packet.read_text()); payload["thresholds"] = "loosened.json"; packet.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unknown fields"):
        replay_evaluator(packet, root=ROOT)


def test_timeout_is_a_tool_error_not_a_verdict(tmp_path):
    packet = packet_fixture(tmp_path)
    result = replay_evaluator(packet, root=ROOT, timeout=0.000001)
    assert result["status"] == "error" and result["evaluation"] is None


def test_cli_replays_packet_and_keeps_unbound_census_unknown(tmp_path):
    import subprocess
    import sys
    from audit.tests.test_unit_perflint_census import run_record
    packet = packet_fixture(tmp_path)
    run = run_record()
    run["variant_manifest"] = json.loads((tmp_path / "production-manifest.json").read_text())
    run["scenario"]["profile"] = "production"
    path = tmp_path / "run.json"; path.write_text(json.dumps(run))
    result = subprocess.run([sys.executable, str(ROOT / "audit/audit.py"), "perflint", "closeout",
                             "--run", str(path), "--packet", str(packet), "--root", str(ROOT), "--format", "json"],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    checks = {c["name"]: c for c in report["checks"]}
    assert checks["independent_profile_evaluation"]["status"] == "passed"
    assert checks["profile_manifest_match"]["status"] == "observed"
    assert checks["evaluation_to_measurement_binding"]["status"] == "unknown"
    assert not report["eligible_for_measured_best"]


def test_frozen_scorer_ignores_candidate_edits(tmp_path):
    import subprocess
    from audit.hipaudit.perflint.evidence import SCORER_FILES
    repo = tmp_path / "repo"; repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for name in SCORER_FILES:
        path = repo / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes((ROOT / name).read_bytes())
    subprocess.run(["git", "add", *SCORER_FILES], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture scorer"], cwd=repo, check=True)
    (repo / SCORER_FILES[0]).write_text('raise RuntimeError("candidate scorer must not execute")\n')
    packet = packet_fixture(tmp_path)
    result = replay_evaluator(packet, root=repo)
    assert result["evaluation"]["decision"]["status"] == "passed", result
    assert result["scorer"]["worktree_differences"] == [SCORER_FILES[0]]
