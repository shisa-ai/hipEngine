"""Process boundary checks for the local advisory command."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_quality_text_exposes_state_checks_without_numerical_result(capsys):
    from types import SimpleNamespace
    from audit.hipaudit.perflint.cli import emit
    emit({'kind': 'perflint_public_quality_comparison', 'numerical': None,
          'repeat_state_consistency': {'status': 'failed'},
          'sampling_consistency': {'status': 'unknown'}},
         SimpleNamespace(output=None, format='text', action='quality'))
    text = capsys.readouterr().out
    assert 'Repeat state: failed' in text
    assert 'Sampler observations: unknown' in text


def test_perflint_help_from_another_directory(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "audit/audit.py"), "perflint", "--help"],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "scaling" in result.stdout


def test_replay_cli_distinguishes_bad_input_and_missed_detection(tmp_path):
    path = tmp_path / 'replay.json'
    command = [sys.executable, str(ROOT / 'audit/audit.py'), 'perflint', 'replay',
               '--input', str(path), '--format', 'json']
    for payload in ([], {'schema_version': 1, 'cases': [None]}):
        path.write_text(json.dumps(payload))
        result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True)
        assert result.returncode == 2
        assert 'Traceback' not in result.stderr
    path.write_text(json.dumps({'schema_version': 1, 'cases': [
        {'id': 'miss', 'expected': ['PERF003'], 'source': 'def decode(): pass'}]}))
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0  # advisory result, not a tool failure
    assert json.loads(result.stdout)['status'] == 'failed'
    assert json.loads(result.stdout)['summary']['false_negatives'] == 1


def test_trace_unavailable_is_success_not_zero(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "audit/audit.py"), "perflint", "trace",
                             "--input", str(tmp_path), "--marker", "perflint.decode", "--format", "json"],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "unavailable"
    assert all(row["value"] is None for row in payload["observations"])


def test_malformed_analysis_is_tool_error(tmp_path):
    bad = tmp_path / "bad.json"; bad.write_text("{}")
    result = subprocess.run([sys.executable, str(ROOT / "audit/audit.py"), "perflint", "compare",
                             "--base", str(bad), "--candidate", str(bad)], text=True, capture_output=True)
    assert result.returncode == 2
    assert "missing fields" in result.stderr


def test_closeout_text_exposes_binding_reasons(capsys):
    from argparse import Namespace
    from audit.hipaudit.perflint.cli import emit
    emit({'checks': [{'name': 'evaluation_to_measurement_binding', 'status': 'unknown',
                     'evidence': {'reasons': ['source differs or is unavailable',
                                              'producer controls are not recorded as observed']}}]},
         Namespace(output=None, format='text', action='closeout'))
    text = capsys.readouterr().out
    assert 'source differs or is unavailable' in text
    assert 'producer controls are not recorded as observed' in text


def test_lifecycle_text_distinguishes_allocation_growth(capsys):
    from argparse import Namespace
    from audit.hipaudit.perflint.cli import emit
    emit({'tracked_memory_returned': False, 'post_close_growth_bytes': [0, 0],
          'post_close_growth_allocations': [1, 1]},
         Namespace(output=None, format='text', action='lifecycle'))
    text = capsys.readouterr().out
    assert 'Post-close growth bytes: [0, 0]' in text
    assert 'Post-close growth allocations: [1, 1]' in text


def test_text_residency_shows_capacity_separately(capsys):
    from argparse import Namespace
    from audit.hipaudit.perflint.cli import emit
    emit({'residency_capacity': {'required_bytes': 1024, 'resident_bytes': 2048}},
         Namespace(output=None, format='text', action='traffic'))
    text = capsys.readouterr().out
    assert 'residency_capacity' in text and '2048' in text and '1024' in text


def test_text_trace_keeps_dispatch_rows_usable(tmp_path, capsys):
    from argparse import Namespace
    from audit.hipaudit.perflint.cli import emit
    emit({"status": "observed", "kernels": [{"name": "actual_kernel", "dispatches": 2}]},
         Namespace(output=None, format="text", action="trace"))
    assert "actual_kernel: 2 dispatches" in capsys.readouterr().out
    emit({'kernel_timing_scope': 'activity, not wall time',
          'kernels': [{'name': 'actual_kernel', 'dispatches': 2, 'summed_duration_ns': 40}]},
         Namespace(output=None, format='text', action='trace'))
    text = capsys.readouterr().out
    assert 'not wall time' in text
    assert 'summed device activity 40 ns' in text


def test_preflight_docs_only_is_read_only_and_selects_no_gpu(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "audit/audit.py"), "perflint", "preflight",
                             "--root", str(tmp_path), "--path", "docs/example.md", "--format", "json"],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert not payload["probes"] and not payload["tests"]
    assert list(tmp_path.iterdir()) == []


def test_reviewed_findings_remain_in_json_not_text(capsys):
    from argparse import Namespace
    from audit.hipaudit.perflint.cli import emit
    from audit.hipaudit.perflint.dispositions import apply_dispositions, finding_scope
    from audit.hipaudit.perflint.rules import finding
    from audit.tests.test_unit_perflint_census import run_record
    run = run_record()
    run['findings'] = [finding('PERF007', 'reviewed wait', [])]
    packet = {'schema_version': 1, 'entries': [{'scope': finding_scope(run, run['findings'][0]),
              'disposition': 'reviewed_tradeoff', 'reason': 'output readiness'}]}
    result = apply_dispositions(run, packet)
    emit(result, Namespace(output=None, format='text', action='report'))
    assert 'reviewed wait' not in capsys.readouterr().out
    emit(result, Namespace(output=None, format='json', action='report'))
    assert json.loads(capsys.readouterr().out)['findings'][0]['disposition_reason'] == 'output readiness'


def test_evaluator_text_shows_receipt_scope_and_unbound_eligibility(capsys):
    from argparse import Namespace
    from audit.hipaudit.perflint.cli import emit
    payload = {'evaluation': {'decision': {'status': 'passed'}},
               'producer_provenance': {'status': 'observed', 'coverage': {
                   'controls': 'schedule_derived', 'task_quality': 'smoke_only',
                   'full_profile_contract': 'unknown'}},
               'eligible_for_performance_claim': False}
    emit(payload, Namespace(output=None, format='text', action='evaluate'))
    text = capsys.readouterr().out
    assert 'schedule_derived' in text and 'smoke_only' in text
    assert 'full_profile_contract=unknown' in text
    assert 'Performance claim eligible: False' in text


def test_product_import_does_not_import_audit():
    result = subprocess.run([sys.executable, "-c", "import hipengine, hipengine.generation.qwen35_gguf, sys; assert not any(k == 'audit' or k.startswith('audit.') or k.startswith('hipaudit') for k in sys.modules)"],
                            cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
