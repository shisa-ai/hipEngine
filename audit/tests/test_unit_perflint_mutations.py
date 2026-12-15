"""Isolated diagnostic mutations never imported by the product runtime."""
from types import SimpleNamespace

import pytest

from audit.hipaudit.perflint.mutations import DiagnosticMutation


def test_real_mutation_cost_summary_recomputes_from_raw_samples():
    import json
    import statistics
    from pathlib import Path
    evidence = json.loads((Path(__file__).resolve().parents[1] /
        'fixtures/perflint/mutations-gfx1151-20261129.json').read_text())
    captures = evidence['captures']
    for capture in captures.values():
        assert capture['work_valid'] is True
        assert capture['source_changed_during_capture'] is False
        assert capture['raw_sha256']
    control = statistics.median(captures['cost-disabled-before']['wall_ns'] +
                                captures['cost-disabled-after']['wall_ns'])
    owner = statistics.median(captures['cost-owner']['wall_ns'])
    summary = evidence['owner_hook_cost']
    assert summary['control_median_ns'] == control
    assert summary['owner_median_ns'] == owner
    assert summary['relative_percent'] == pytest.approx((owner / control - 1) * 100)
    assert 'not evidence of a speedup' in summary['interpretation']


class Runner:
    def __init__(self):
        self.calls = []
        self._last_execution_manifest = {}

    def _step_native_rows(self, rows, **kwargs):
        self.calls.append(tuple(rows))
        if rows == [-1]:
            raise RuntimeError("injected")
        self._last_execution_manifest = {"mode": "native", "active_rows": len(rows)}


def test_serial_mutation_and_unmodified_control():
    runner = Runner()
    with DiagnosticMutation(runner, "serial_rows"):
        runner._step_native_rows([1, 2], work="batch")
        assert runner._last_execution_manifest["mode"] == "diagnostic_serial_rows"
        assert len(runner._last_execution_manifest["children"]) == 2
    assert runner.calls == [(1,), (2,)]
    assert "_step_native_rows" not in vars(runner)
    with DiagnosticMutation(runner, "none"):
        runner._step_native_rows([1, 2])
    assert runner.calls[-1] == (1, 2)


def test_mutation_restores_on_exception():
    runner = Runner()
    with pytest.raises(RuntimeError, match="injected"):
        with DiagnosticMutation(runner, "serial_rows"):
            runner._step_native_rows([-1])
    assert "_step_native_rows" not in vars(runner)


def test_allocation_is_balanced_and_not_present_in_control(monkeypatch):
    import hipengine.core.memory as memory
    calls = []
    monkeypatch.setattr(memory, "malloc", lambda n: calls.append(("alloc", n)) or "buffer")
    monkeypatch.setattr(memory, "free", lambda b: calls.append(("free", b)))
    runner = Runner()
    with DiagnosticMutation(runner, "warm_allocation"):
        runner._step_native_rows([1])
    assert calls == [("alloc", 4096), ("free", "buffer")]


def test_copy_tags_enclose_real_boundary_calls_and_publication_control(monkeypatch):
    import hipengine.core.memory as memory
    calls = []
    monkeypatch.setattr(memory, "copy_device_to_host", lambda *a, **k: calls.append("d2h"))
    monkeypatch.setattr(memory, "copy_host_to_device", lambda *a, **k: calls.append("h2d"))
    marker = SimpleNamespace(push=lambda s: calls.append(s), pop=lambda: calls.append("pop"))
    runner = Runner()
    runner._resident_batch_owner = SimpleNamespace(_logits_buf=memory.DeviceBuffer(1234, 64), runtime=object())
    with DiagnosticMutation(runner, "intermediate_roundtrip", marker):
        runner._step_native_rows([1])
    assert calls == ["perflint.copy:intermediate:64", "d2h", "h2d", "pop"]
    calls.clear()
    with DiagnosticMutation(runner, "required_output", marker):
        runner._step_native_rows([1])
    assert calls == ["perflint.copy:required_output:64", "d2h", "pop"]
