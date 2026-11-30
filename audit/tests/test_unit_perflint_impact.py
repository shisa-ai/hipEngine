"""Impact selection follows concrete imports/source references, not test-name cost."""
from pathlib import Path

from audit.hipaudit.perflint.impact import impact_report


def put(root, path, text):
    p = root / path; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)


def test_new_kernel_family_automatically_selects_owner_tests(tmp_path):
    kernel = "hipengine/kernels/example/op.hip"
    put(tmp_path, kernel, "__global__ void op(){}")
    put(tmp_path, "hipengine/kernels/example/op.py", 'from pathlib import Path\nsource = Path(__file__).with_suffix(".hip")\n')
    put(tmp_path, "hipengine/runtime/owner.py", "from hipengine.kernels.example import op\n")
    put(tmp_path, "tests/test_gpu_new_family.py", "from hipengine.runtime.owner import run\n")
    put(tmp_path, "tests/test_unit_owner.py", "from hipengine.kernels.example.op import build\n")
    put(tmp_path, "tests/test_unit_unrelated.py", "def test_ok(): pass\n")
    report = impact_report(tmp_path, [kernel], selected_tests=["tests/test_unit_owner.py"])
    assert {t["path"] for t in report["tests"]} == {"tests/test_gpu_new_family.py", "tests/test_unit_owner.py"}
    assert report["missing_selected_tests"] == ["tests/test_gpu_new_family.py"]
    assert report["findings"][0]["rule_id"] == "PERF027"
    assert any(p["kind"] == "compiled_resources" for p in report["probes"])
    assert not report["unresolved"]
    covered = impact_report(tmp_path, [kernel], selected_tests=[t["path"] for t in report["tests"]])
    assert not covered["missing_selected_tests"] and not covered["findings"]
    assert report["commands"]["gpu"][0][:3] == ["python3", "-m", "pytest"]


def test_relative_import_and_literal_native_reference(tmp_path):
    put(tmp_path, "hipengine/kernels/x/core.hip", "")
    put(tmp_path, "hipengine/kernels/x/wrapper.py", 'SOURCE = "core.hip"\n')
    put(tmp_path, "hipengine/kernels/x/other.py", 'from .wrapper import f\n')
    put(tmp_path, "tests/test_integration_route.py", 'from hipengine.kernels.x import other\n')
    report = impact_report(tmp_path, ["hipengine/kernels/x/core.hip"])
    assert report["tests"][0]["tier"] == "integration"
    assert report["tests"][0]["dependency_chain"][-1] == "hipengine/kernels/x/core.hip"


def test_unknown_dependency_expands_tiers_not_silent_success(tmp_path):
    put(tmp_path, "hipengine/kernels/x/new.hip", "")
    report = impact_report(tmp_path, ["hipengine/kernels/x/new.hip"])
    assert report["status"] == "partial"
    assert report["unresolved"]
    assert report["fallback_commands"]
    assert "--suite" in report["fallback_commands"][0]


def test_model_and_quant_plugins_select_public_phase_probes(tmp_path):
    for path in ('hipengine/models/example.py', 'hipengine/quant/example.py'):
        put(tmp_path, path, 'def run(): pass\n')
        report = impact_report(tmp_path, [path])
        probes = [p for p in report['probes'] if p['kind'] == 'public_route_census']
        assert len(probes) == 1
        assert probes[0]['phases'] == ['prefill', 'decode']
        assert report['unresolved']  # A probe recommendation is not owning-test coverage.


def test_docs_only_does_not_scan_or_select_gpu(tmp_path):
    put(tmp_path, "tests/test_gpu_broken.py", "def broken(")
    report = impact_report(tmp_path, ["docs/example.md"])
    assert not report["tests"] and not report["probes"] and not report["unresolved"]
    assert report["commands"] == {"docs": [["python3", "scripts/docs/check_all.py"]]}


def test_parse_failure_and_missing_old_owner_remain_unresolved(tmp_path):
    put(tmp_path, "hipengine/runtime/x.py", "def broken(")
    put(tmp_path, "tests/test_unit_x.py", "from hipengine.runtime.x import f\n")
    report = impact_report(tmp_path, ["hipengine/runtime/x.py"])
    assert report["unresolved"] and report["tests"]
    assert impact_report(tmp_path, ["hipengine/runtime/deleted.py"])["unresolved"]


def test_changed_tests_and_evaluator_cannot_disappear_from_review(tmp_path):
    put(tmp_path, "tests/test_unit_quality.py", "def test_x(): pass\n")
    put(tmp_path, "hipengine/benchmark/execution_profiles.py", "")
    report = impact_report(tmp_path, ["tests/test_unit_quality.py", "hipengine/benchmark/execution_profiles.py"])
    assert report["scoring_changes"] == ["hipengine/benchmark/execution_profiles.py", "tests/test_unit_quality.py"]
    assert "PERF028" in {f["rule_id"] for f in report["findings"]}
    assert report["tests"][0]["path"] == "tests/test_unit_quality.py"
    put(tmp_path, 'hipengine/runtime/ordinary.py', 'def run(): pass\n')
    ordinary = impact_report(tmp_path, ['hipengine/runtime/ordinary.py'])
    assert not ordinary['scoring_changes']
    assert 'PERF028' not in {f['rule_id'] for f in ordinary['findings']}


def test_multiline_and_inline_imports_are_not_filtered_out(tmp_path):
    put(tmp_path, "hipengine/runtime/owner.py", "")
    put(tmp_path, "tests/test_unit_inline.py", "def test_x(): import hipengine.runtime.owner\n")
    put(tmp_path, "tests/test_unit_multiline.py", "from hipengine.runtime import (\n owner,\n)\n")
    put(tmp_path, "tests/test_unit_continuation.py", "from hipengine.runtime import \\\n owner\n")
    report = impact_report(tmp_path, ["hipengine/runtime/owner.py"])
    assert len(report["tests"]) == 3


def test_python_owner_selects_tests_through_wrapper(tmp_path):
    put(tmp_path, 'hipengine/runtime/leaf.py', '')
    put(tmp_path, 'hipengine/runtime/wrapper.py', 'from .leaf import run\n')
    put(tmp_path, 'tests/test_integration_wrapped.py', 'from hipengine.runtime.wrapper import run\n')
    report = impact_report(tmp_path, ['hipengine/runtime/leaf.py'])
    assert [t['path'] for t in report['tests']] == ['tests/test_integration_wrapped.py']
    assert not report['unresolved']


def test_depth_bound_is_reported_not_silently_complete(tmp_path):
    put(tmp_path, "hipengine/runtime/a.py", "")
    for name, dep in (("b", "a"), ("c", "b"), ("d", "c")):
        put(tmp_path, f"hipengine/runtime/{name}.py", f"from hipengine.runtime.{dep} import f\n")
    put(tmp_path, "tests/test_unit_deep.py", "from hipengine.runtime.d import f\n")
    report = impact_report(tmp_path, ["hipengine/runtime/a.py"])
    assert any("depth bound" in gap["reason"] for gap in report["unresolved"])


def test_existing_kernel_tests_selected_without_importing_them():
    root = Path(__file__).resolve().parents[2]
    report = impact_report(root, ["hipengine/kernels/hip_gfx1151/attention/hy4_sink_softmax.hip"])
    assert "tests/test_gpu_hy4_glue.py" in {t["path"] for t in report["tests"]}
