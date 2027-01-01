from __future__ import annotations

import json
from pathlib import Path

import pytest

from hipengine.benchmark.perf_baseline import (
    E2E_TOLERANCE,
    KERNEL_TOLERANCE,
    PerfBaselineError,
    compare_metrics,
    default_baseline_path,
    gpu_identity,
    load_baseline,
    metric_sample,
    run_regression_check,
    save_baseline,
    select_best,
    toolchain_mismatch,
)


def _sample(key: str, group: str, value: float, *, higher: bool = False,
            kind: str = "kernel", unit: str = "us") -> dict:
    return metric_sample(
        key=key,
        group=group,
        value=value,
        unit=unit,
        higher_is_better=higher,
        kind=kind,
    )


def test_gpu_identity_slug_and_default_path(tmp_path: Path) -> None:
    gpu = gpu_identity("gfx1151", "AMD Radeon 8060S Graphics")
    assert gpu == {
        "arch": "gfx1151",
        "device_name": "AMD Radeon 8060S Graphics",
        "slug": "gfx1151-amd-radeon-8060s-graphics",
    }
    assert default_baseline_path(gpu, directory=tmp_path, host='Test Host') == (
        tmp_path / 'test-host' / "gfx1151-amd-radeon-8060s-graphics.json"
    )
    # Device name already prefixed by the architecture is not duplicated.
    assert gpu_identity("gfx1100", "gfx1100 Radeon 7900 XTX")["slug"] == "gfx1100-radeon-7900-xtx"
    assert gpu_identity("gfx1151", "")["slug"] == "gfx1151"


def test_metric_sample_defaults_and_validation() -> None:
    kernel = _sample("linear.a.us", "linear", 10.0)
    assert kernel["tolerance"] == KERNEL_TOLERANCE == 0.08
    assert kernel["higher_is_better"] is False
    e2e = _sample("load.c1.tok_s", "load", 100.0, higher=True, kind="e2e", unit="tok_s")
    assert e2e["tolerance"] == E2E_TOLERANCE == 0.06
    with pytest.raises(PerfBaselineError):
        _sample("bad", "linear", 0.0)
    with pytest.raises(PerfBaselineError):
        _sample("bad", "linear", float("nan"))
    with pytest.raises(PerfBaselineError):
        _sample("bad", "", 1.0)


def test_compare_metrics_kernel_and_e2e_boundaries() -> None:
    baseline = {
        "linear.a.us": _sample("linear.a.us", "linear", 100.0),
        "load.c1.tok_s": _sample(
            "load.c1.tok_s", "load", 100.0, higher=True, kind="e2e", unit="tok_s"
        ),
    }
    # Both sides of the 8% time limit and an unrelated point.
    for current, expected in ((100.0, False), (107.0, False), (109.0, True), (90.0, False)):
        result = compare_metrics(baseline, {"linear.a.us": _sample("linear.a.us", "linear", current)})
        assert result["rows"]["linear.a.us"]["regressed"] is expected
        assert result["passed"] is not expected
    # Throughput is higher-is-better: a 7% drop fails, a 5% drop passes.
    for current, expected in ((100.0, False), (95.0, False), (93.0, True), (110.0, False)):
        result = compare_metrics(
            baseline,
            {
                "load.c1.tok_s": _sample(
                    "load.c1.tok_s", "load", current, higher=True, kind="e2e", unit="tok_s"
                )
            },
        )
        assert result["rows"]["load.c1.tok_s"]["regressed"] is expected
        assert result["passed"] is not expected


def test_compare_metrics_overrides_tolerances_and_reports_new_and_skipped() -> None:
    baseline = {
        "linear.a.us": _sample("linear.a.us", "linear", 100.0),
        "load.c1.tok_s": _sample(
            "load.c1.tok_s", "load", 100.0, higher=True, kind="e2e", unit="tok_s"
        ),
    }
    result = compare_metrics(
        baseline,
        {"linear.a.us": _sample("linear.a.us", "linear", 105.0)},
        tolerances={"kernel": 0.04, "e2e": 0.06},
    )
    assert result["rows"]["linear.a.us"]["regressed"] is True
    assert [row["key"] for row in result["skipped_metrics"]] == ["load.c1.tok_s"]
    result = compare_metrics(
        baseline,
        {
            "linear.a.us": _sample("linear.a.us", "linear", 100.0),
            "linear.new.us": _sample("linear.new.us", "linear", 12.0),
        },
    )
    assert result["passed"] is True
    assert [row["key"] for row in result["new_metrics"]] == ["linear.new.us"]


def test_select_best_uses_metric_direction() -> None:
    first = {
        "time": _sample("time", "g", 10.0),
        "rate": _sample("rate", "g", 100.0, higher=True, kind="e2e", unit="tok_s"),
    }
    second = {
        "time": _sample("time", "g", 9.0),
        "rate": _sample("rate", "g", 110.0, higher=True, kind="e2e", unit="tok_s"),
    }
    selected = select_best(first, second)
    assert selected["time"]["value"] == 9.0
    assert selected["rate"]["value"] == 110.0


def test_save_baseline_merges_and_rejects_other_arch(tmp_path: Path) -> None:
    path = tmp_path / "gfx1151.json"
    gpu = gpu_identity("gfx1151", "Radeon 8060S Graphics")
    toolchain = {"hipcc_version": "HIP version: 7.17", "compiler_version": "clang 24"}
    save_baseline(
        path,
        gpu=gpu,
        samples={"linear.a.us": _sample("linear.a.us", "linear", 10.0)},
        commit="abc123",
        toolchain=toolchain,
    )
    payload = load_baseline(path)
    assert payload["schema"] == "hipengine.perf_regression_baseline.v1"
    assert payload["commit"] == "abc123"
    assert payload["metrics"]["linear.a.us"]["value"] == 10.0
    assert payload["toolchain"] == toolchain
    save_baseline(
        path,
        gpu=gpu,
        toolchain=toolchain,
        samples={"load.m.q4.c1.tok_s": _sample(
            "load.m.q4.c1.tok_s", "load.m.q4", 50.0, higher=True, kind="e2e", unit="tok_s"
        )},
    )
    payload = load_baseline(path)
    assert set(payload["metrics"]) == {"linear.a.us", "load.m.q4.c1.tok_s"}
    assert payload["metrics"]["linear.a.us"]["value"] == 10.0
    assert payload["metrics"]["load.m.q4.c1.tok_s"]["value"] == 50.0
    assert payload["toolchain"] == toolchain
    samples = {'linear.a.us': _sample('linear.a.us', 'linear', 11.0)}
    assert payload['host']
    for bad in (None, {}, {'hipcc_version': '7.18'}, dict(toolchain, hipcc_version='7.18')):
        with pytest.raises(PerfBaselineError, match='toolchain'):
            save_baseline(path, gpu=gpu, samples=samples, toolchain=bad)
    with pytest.raises(PerfBaselineError, match='host'):
        save_baseline(path, gpu=gpu, samples=samples, toolchain=toolchain, host='another-host')
    with pytest.raises(PerfBaselineError, match='belongs to'):
        save_baseline(path, gpu=gpu_identity('gfx1151', 'other'), samples=samples, toolchain=toolchain)
    assert load_baseline(path) == payload
    with pytest.raises(PerfBaselineError, match="belongs to"):
        save_baseline(
            path,
            gpu=gpu_identity("gfx1100", "Radeon 7900 XTX"), toolchain=toolchain,
            samples={"linear.a.us": _sample("linear.a.us", "linear", 11.0)},
        )


def test_toolchain_mismatch_reports_changed_fields() -> None:
    recorded = {"hipcc_version": "HIP version: 7.17", "compiler_version": "clang 24"}
    assert toolchain_mismatch(recorded, recorded) == {}
    assert toolchain_mismatch(recorded, {
        "hipcc_version": "HIP version: 7.18",
        "compiler_version": "clang 24",
    }) == {"hipcc_version": ("HIP version: 7.17", "HIP version: 7.18")}
    for bad in (None, {}, {'compiler_version': 'clang'}):
        with pytest.raises(PerfBaselineError, match='toolchain'):
            toolchain_mismatch(bad, recorded)
        with pytest.raises(PerfBaselineError, match='toolchain'):
            toolchain_mismatch(recorded, bad)


def test_check_toolchain_refuses_changed_compiler(tmp_path: Path) -> None:
    from scripts.perf_regression_check import _check_toolchain

    path = tmp_path / "baseline.json"
    recorded = {"hipcc_version": "HIP version: 7.17", "compiler_version": "clang 24"}
    _check_toolchain(path, {"toolchain": recorded}, recorded)
    with pytest.raises(PerfBaselineError, match='toolchain'):
        _check_toolchain(path, {}, recorded)
    with pytest.raises(PerfBaselineError, match="different toolchain"):
        _check_toolchain(path, {"toolchain": recorded}, {
            "hipcc_version": "HIP version: 7.18", "compiler_version": "clang 24"
        })
    with pytest.raises(PerfBaselineError, match="could not be read"):
        _check_toolchain(path, {"toolchain": recorded}, None)


def test_load_baseline_rejects_invalid_toolchain(tmp_path: Path) -> None:
    path = tmp_path / "bad-toolchain.json"
    path.write_text(json.dumps({
        "schema": "hipengine.perf_regression_baseline.v1",
        "gpu": {"arch": "gfx1100", "device_name": "GPU"},
        "toolchain": "HIP 7.17",
        "metrics": {"linear.a.us": _sample("linear.a.us", "linear", 10.0)},
    }))
    with pytest.raises(PerfBaselineError, match="toolchain"):
        load_baseline(path)


def test_load_baseline_rejects_invalid_payload(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema": "wrong", "gpu": {}, "metrics": {}}))
    with pytest.raises(PerfBaselineError, match="schema"):
        load_baseline(path)
    path.write_text(json.dumps({
        "schema": "hipengine.perf_regression_baseline.v1",
        "gpu": {"arch": "gfx1151", "device_name": "GPU"},
        "metrics": {"bad": {"group": "g", "value": 0}},
    }))
    with pytest.raises(PerfBaselineError, match="positive"):
        load_baseline(path)


def test_run_regression_check_confirms_second_strike() -> None:
    baseline = {"linear.a.us": _sample("linear.a.us", "group-a", 100.0)}
    calls: list[tuple[str, ...] | None] = []
    def measure(groups):
        calls.append(None if groups is None else tuple(groups))
        if groups is None:
            return {
                "linear.a.us": _sample("linear.a.us", "group-a", 120.0),
                "linear.b.us": _sample("linear.b.us", "group-b", 100.0),
            }
        return {
            "linear.a.us": _sample("linear.a.us", "group-a", 121.0),
        }

    result = run_regression_check(baseline, measure)
    assert calls == [None, ("group-a",)]
    assert result["passed"] is False
    assert result["remeasured_groups"] == ["group-a"]
    row = result["rows"]["linear.a.us"]
    assert row["confirmed"] is True
    assert row["first_current"] == 120.0
    assert row["current"] == 121.0
    assert result["regressions"][0]["key"] == "linear.a.us"


def test_run_regression_check_transient_recovers_and_passes() -> None:
    baseline = {"linear.a.us": _sample("linear.a.us", "group-a", 100.0)}

    def measure(groups):
        if groups is None:
            return {
                "linear.a.us": _sample("linear.a.us", "group-a", 120.0),
                "linear.b.us": _sample("linear.b.us", "group-b", 100.0),
            }
        return {"linear.a.us": _sample("linear.a.us", "group-a", 105.0)}

    result = run_regression_check(baseline, measure)
    assert result["passed"] is True
    row = result["rows"]["linear.a.us"]
    assert row["confirmed"] is False
    assert row["status"] == "transient"
    assert row["current"] == 105.0
    assert [item["key"] for item in result["transient"]] == ["linear.a.us"]


def test_run_regression_check_passes_without_remeasurement() -> None:
    baseline = {"linear.a.us": _sample("linear.a.us", "group-a", 100.0)}
    calls: list[tuple[str, ...] | None] = []

    def measure(groups):
        calls.append(None if groups is None else tuple(groups))
        return {"linear.a.us": _sample("linear.a.us", "group-a", 101.0)}

    result = run_regression_check(baseline, measure)
    assert calls == [None]
    assert result["passed"] is True
    assert result["remeasured_groups"] == []
    assert result["rows"]["linear.a.us"]["confirmed"] is False


def test_run_regression_check_remeasures_only_failing_groups() -> None:
    baseline = {
        "linear.a.us": _sample("linear.a.us", "group-a", 100.0),
        "linear.b.us": _sample("linear.b.us", "group-b", 100.0),
    }
    remeasured: list[tuple[str, ...]] = []

    def measure(groups):
        if groups is None:
            return {
                "linear.a.us": _sample("linear.a.us", "group-a", 100.0),
                "linear.b.us": _sample("linear.b.us", "group-b", 120.0),
            }
        remeasured.append(tuple(groups))
        return {"linear.b.us": _sample("linear.b.us", "group-b", 119.0)}

    result = run_regression_check(baseline, measure)
    assert remeasured == [("group-b",)]
    assert result["passed"] is False
    assert result["rows"]["linear.a.us"]["remeasured"] is False
    assert result["rows"]["linear.b.us"]["remeasured"] is True
