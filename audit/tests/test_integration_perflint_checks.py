"""Executed owning tests are evidence, not preflight recommendations."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from audit.hipaudit.perflint.checks import execute_checks, replay_checks
from audit.hipaudit.perflint.capture import source_identity
from audit.hipaudit.perflint.closeout import closeout_report
from audit.tests.test_unit_perflint_census import run_record

ROOT = Path(__file__).resolve().parents[2]


def repository(tmp_path, body="def test_ok(): assert True\n"):
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "tests/test_unit_owner.py").write_text(body)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "add", "tests/test_unit_owner.py"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "fixture"], cwd=root, check=True)
    return root


def execute(root, tmp_path, **kwargs):
    return execute_checks(root, ["tests/test_unit_owner.py"], results_dir=tmp_path / "results", **kwargs)


def test_real_pytest_results_are_reopened_and_bound_to_source(tmp_path):
    root = repository(tmp_path)
    result = execute(root, tmp_path)
    assert result["status"] == "observed"
    assert result["verdict"] == "passed"
    assert result["summary"]["passed"] == 1
    receipt = tmp_path / "results/checks.json"
    replay = replay_checks(receipt, root=root, source=source_identity(root))
    assert replay["verdict"] == "passed"
    run = run_record(); run["source"] = source_identity(root)
    report = closeout_report(run, test_execution=replay)
    check = next(c for c in report["checks"] if c["name"] == "owning_tests")
    assert check["status"] == "passed"
    assert not report["eligible_for_measured_best"]  # tests do not certify numerics
    (root / "tests/test_unit_owner.py").write_text("def test_ok(): assert False\n")
    stale = replay_checks(receipt, root=root, source=source_identity(root))
    assert stale["verdict"] == "unknown"
    assert any("source" in reason for reason in stale["reasons"])


@pytest.mark.parametrize(("body", "verdict", "status"), [
    ("def test_bad(): assert False\n", "failed", "observed"),
    ("import pytest\ndef test_skip(): pytest.skip('no device')\n", "unknown", "partial"),
    ("import pytest\npytest.skip('no device', allow_module_level=True)\n", "unknown", "partial"),
    ("x = 1\n", "unknown", "partial"),
    ("def broken(\n", "failed", "error"),
])
def test_failure_skip_empty_and_collection_error_are_not_passes(tmp_path, body, verdict, status):
    root = repository(tmp_path, body)
    result = execute(root, tmp_path)
    assert result["verdict"] == verdict
    assert result["status"] == status


def test_tiers_are_explicit_and_report_commands_are_not_executed(tmp_path):
    root = repository(tmp_path)
    (root / "tests/test_gpu_owner.py").write_text("raise RuntimeError('must not import')\n")
    result = execute_checks(root, ["tests/test_unit_owner.py", "tests/test_gpu_owner.py"],
                            results_dir=tmp_path / "results")
    assert result["summary"]["passed"] == 1
    assert result["verdict"] == "unknown"
    assert result["omitted_tests"] == ["tests/test_gpu_owner.py"]
    assert result["runs"][0]["modules"] == ["tests/test_unit_owner.py"]


def test_timeout_and_source_mutation_cannot_pass(tmp_path):
    root = repository(tmp_path, "import time\ndef test_wait(): time.sleep(60)\n")
    result = execute(root, tmp_path, timeout=0.2)
    assert result["status"] == "error" and result["verdict"] == "unknown"
    assert any("timed out" in reason for reason in result["reasons"])


def test_modified_junit_or_stored_verdict_cannot_certify_pass(tmp_path):
    root = repository(tmp_path, "def test_bad(): assert False\n")
    execute(root, tmp_path)
    receipt = tmp_path / "results/checks.json"
    payload = json.loads(receipt.read_text())
    payload["verdict"] = "passed"
    payload["summary"] = {"passed": 999}
    receipt.write_text(json.dumps(payload))
    assert replay_checks(receipt, root=root)["verdict"] == "failed"
    (tmp_path / "results" / payload["runs"][0]["junit"]["path"]).write_text("<testsuites/>")
    replay = replay_checks(receipt, root=root)
    assert replay["verdict"] == "unknown"
    assert any("hash" in reason for reason in replay["reasons"])


def test_environment_cannot_silently_deselect_tests(tmp_path, monkeypatch):
    root = repository(tmp_path)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k never_matches")
    result = execute(root, tmp_path)
    assert result["summary"]["passed"] == 1
    assert result["verdict"] == "passed"


def test_conftest_deselection_does_not_hide_missing_contracts(tmp_path):
    root = repository(tmp_path, "def test_ok(): pass\ndef test_other(): assert False\n")
    (root / "conftest.py").write_text(
        "def pytest_collection_modifyitems(config, items):\n"
        "    removed = items[1:]\n"
        "    items[:] = items[:1]\n"
        "    config.hook.pytest_deselected(items=removed)\n")
    result = execute(root, tmp_path)
    assert result["summary"]["passed"] == 1
    assert result["verdict"] == "unknown"
    assert any("deselected" in reason for reason in result["reasons"])


def test_source_changed_during_execution_is_unknown(tmp_path):
    root = repository(tmp_path, "from pathlib import Path\ndef test_mutate(): Path('changed.py').write_text('x = 1')\n")
    result = execute(root, tmp_path)
    assert result["summary"]["passed"] == 1
    assert result["verdict"] == "unknown"
    assert any("source" in reason for reason in result["reasons"])


def test_output_directory_cannot_modify_source_or_overwrite_results(tmp_path):
    root = repository(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        execute_checks(root, ["tests/test_unit_owner.py"], results_dir=root / "results")
    execute(root, tmp_path)
    with pytest.raises(FileExistsError, match="exist"):
        execute(root, tmp_path)


def test_replay_reports_impact_mismatch(tmp_path):
    root = repository(tmp_path)
    execute(root, tmp_path)
    replay = replay_checks(tmp_path / "results/checks.json", root=root,
                           impact={"changed_paths": ["hipengine/runtime/new.py"]})
    assert replay["verdict"] == "unknown"
    assert any("changed paths" in reason for reason in replay["reasons"])


def test_new_native_family_diff_automatically_runs_owning_unit_test(tmp_path):
    root = repository(tmp_path)
    native = root / "hipengine/kernels/example/op.hip"
    native.parent.mkdir(parents=True)
    for directory in (native.parent, native.parent.parent, native.parent.parent.parent):
        (directory / "__init__.py").write_text("")
    native.write_text("__global__ void op() {}\n")
    native.with_suffix(".py").write_text("from pathlib import Path\nSOURCE = Path(__file__).with_suffix('.hip')\n")
    (root / "tests/test_unit_new_family.py").write_text(
        "from hipengine.kernels.example.op import SOURCE\n"
        "def test_source(): assert SOURCE.read_text() == '__global__ void op() {}\\n'\n")
    (root / "pytest.ini").write_text("[pytest]\npythonpath = .\n")
    command = [sys.executable, str(ROOT / "audit/audit.py"), "perflint", "check",
               "--root", str(root), "--base", "HEAD", "--results-dir", str(tmp_path / "results"),
               "--format", "json"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["summary"]["passed"] == 1
    assert payload["runs"][0]["modules"] == ["tests/test_unit_new_family.py"]
    assert any(p["kind"] == "public_route_census" for p in payload["impact"]["probes"])


def test_ci_mode_fails_only_executed_tests_not_coverage_gaps(tmp_path):
    root = repository(tmp_path, "def test_bad(): assert False\n")
    command = [sys.executable, str(ROOT / "audit/audit.py"), "perflint", "check",
               "--root", str(root), "--path", "tests/test_unit_owner.py", "--format", "json"]
    ordinary = subprocess.run([*command, "--results-dir", str(tmp_path / "ordinary")],
                              capture_output=True, text=True)
    assert ordinary.returncode == 0
    ci = subprocess.run([*command, "--results-dir", str(tmp_path / "ci"), "--fail-on-test-failure"],
                         capture_output=True, text=True)
    assert ci.returncode == 1, ci.stderr
    assert json.loads(ci.stdout)["summary"]["failed"] == 1
    (root / "tests/test_unit_owner.py").write_text("import pytest\ndef test_skip(): pytest.skip('absent optional dependency')\n")
    skipped = subprocess.run([*command, "--results-dir", str(tmp_path / "skip"), "--fail-on-test-failure"],
                              capture_output=True, text=True)
    assert skipped.returncode == 0, skipped.stderr
    assert json.loads(skipped.stdout)["verdict"] == "unknown"


def test_real_cli_executes_generated_selection_and_replays_in_closeout(tmp_path):
    root = repository(tmp_path)
    command = [sys.executable, str(ROOT / "audit/audit.py"), "perflint", "check",
               "--root", str(root), "--path", "tests/test_unit_owner.py",
               "--results-dir", str(tmp_path / "results"), "--format", "json"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["verdict"] == "passed"
    run = run_record(); run["source"] = source_identity(root)
    path = tmp_path / "run.json"; path.write_text(json.dumps(run))
    close = subprocess.run([sys.executable, str(ROOT / "audit/audit.py"), "perflint", "closeout",
                            "--root", str(root), "--run", str(path), "--test-results",
                            str(tmp_path / "results/checks.json"), "--format", "json"],
                           capture_output=True, text=True)
    assert close.returncode == 0, close.stderr
    assert next(c for c in json.loads(close.stdout)["checks"] if c["name"] == "owning_tests")["status"] == "passed"
