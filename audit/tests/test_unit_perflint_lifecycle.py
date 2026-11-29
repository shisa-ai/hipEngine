"""Lifecycle findings need repeated comparable observations, not peak capacity."""
from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from audit.hipaudit.perflint.lifecycle import lifecycle_report
from audit.hipaudit.perflint.capture import PhaseWindows


def packet(values=(0, 0, 0)):
    cycles = []
    for index, value in enumerate(values):
        cycles.append({"run_id": str(index), "source": {"commit": "a", "dirty_fingerprint": "b"},
                       "source_changed_during_capture": False, "environment": {"host": "fixture"},
                       "model": "fixture", "quant": "q4", "profile": "strict", "shape": {"batch_width": 1},
                       "entry_point": "LLM.generate_detailed", "collector_mode": "owner", "decode_tokens": 4,
                       "diagnostic_mutation": "none", "work_valid": True, "process_id": 123,
                       "prompt_token_ids": [1], "prefix_cache": "off", "builds": [],
                       "memory_before_create": {"current_allocated_bytes": values[index-1] if index else 0,
                                                "active_allocations": values[index-1] // 16 if index else 0},
                       "memory_after_close": {"current_allocated_bytes": value, "active_allocations": value // 16},
                       "samples": [{"memory_after": {"peak_allocated_bytes": 999}}]})
    return {"schema_version": 1, "kind": "perflint_owner_lifecycle", "cycles": cycles}


def test_leaking_repaired_and_intentionally_longer_cache_controls():
    bad = lifecycle_report(packet((16, 32, 48)))
    assert bad["findings"][0]["rule_id"] == "PERF021"
    assert bad["findings"][0]["confidence"] == "strong"
    fixed = lifecycle_report(packet())
    assert not fixed["findings"] and fixed["tracked_memory_returned"] is True
    cache = lifecycle_report(packet((32, 32, 32)))
    assert not cache["findings"] and cache["tracked_memory_returned"] is False
    assert cache["post_close_growth_bytes"] == [0, 0]
    assert "streams" in cache["unavailable"]  # never infer native resource balance


@pytest.mark.parametrize('values,leak,returned', [((1, 2, 3), True, False), ((0, 0, 0), False, True), ((1, 1, 1), False, False)])
def test_native_handles_bad_repaired_and_cache(values, leak, returned):
    p = packet()
    for index, cycle in enumerate(p['cycles']):
        for stage, value in [('before_create', values[index - 1] if index else 0), ('after_close', values[index])]:
            cycle['native_handles_' + stage] = {
                kind: {'live': value, 'created': value, 'destroyed': 0, 'unmatched_destroy': 0}
                for kind in ('stream', 'event')}
    result = lifecycle_report(p)
    assert bool(result['findings']) == leak
    assert result['native_handles']['stream']['returned'] is returned
    p['cycles'][1]['native_handles_after_close']['stream']['unmatched_destroy'] = 1
    assert lifecycle_report(p)['native_handles']['stream']['status'] == 'unknown'


def test_inconsistent_native_handle_accounting_is_unknown():
    p = packet()
    for cycle in p['cycles']:
        for stage in ('before_create', 'after_close'):
            cycle['native_handles_' + stage] = {
                kind: {'live': 0, 'created': 2, 'destroyed': 1, 'unmatched_destroy': 0}
                for kind in ('stream', 'event')}
    result = lifecycle_report(p)
    assert result['native_handles']['stream']['status'] == 'unknown'
    assert not result['findings']


def test_allocation_count_growth_is_independent_of_live_bytes():
    p = packet((32, 32, 32))
    for index, cycle in enumerate(p['cycles']):
        cycle['memory_before_create']['active_allocations'] = index
        cycle['memory_after_close']['active_allocations'] = index + 1
    result = lifecycle_report(p)
    assert result['post_close_growth_bytes'] == [0, 0]
    assert result['post_close_growth_allocations'] == [1, 1]
    assert [f['rule_id'] for f in result['findings']] == ['PERF021']
    for index, cycle in enumerate(p['cycles']):
        cycle['memory_before_create']['active_allocations'] = 1 if index else 0
        cycle['memory_after_close']['active_allocations'] = 1
    assert not lifecycle_report(p)['findings']


def test_missing_or_incompatible_cycles_remain_unknown():
    p = packet(); p["cycles"][1].pop("memory_after_close")
    assert lifecycle_report(p)["status"] == "partial"
    assert lifecycle_report(p)["tracked_memory_returned"] is None
    for key, value in (("shape", {"batch_width": 2}), ("profile", "production"),
                       ("source_changed_during_capture", True), ("work_valid", False),
                       ("process_id", 456), ("prompt_token_ids", [2])):
        p = packet((16, 32, 48)); p["cycles"][1][key] = value
        result = lifecycle_report(p)
        assert result["status"] == "partial" and not result["findings"]
        assert result["tracked_memory_returned"] is None
    with pytest.raises(ValueError): lifecycle_report(packet((0,)))


def test_retained_public_capture_replays_without_gpu():
    path = Path(__file__).resolve().parents[1] / "fixtures/perflint/lifecycle-gfx1151-20261129.json"
    result = lifecycle_report(json.loads(path.read_text()))
    assert result["status"] == "observed"
    assert result["tracked_memory_returned"] is True
    assert not result["findings"]


def test_retained_native_lifecycle_capture_replays_without_gpu():
    path = Path(__file__).resolve().parents[1] / 'fixtures/perflint/native-lifecycle-gfx1151.json'
    captured = json.loads(path.read_text())
    assert captured['raw_capture']['sha256']
    result = lifecycle_report(captured)
    assert not result['findings']
    for kind in ('stream', 'event'):
        assert result['native_handles'][kind] == {
            'status': 'observed', 'post_close_growth': [0, 0], 'returned': True}
        assert all(c['native_handles_after_close'][kind]['created'] == 0 for c in captured['cycles'])


def test_phase_windows_restore_instance_overrides_after_exception():
    calls = []
    def fail(*args): raise RuntimeError("injected")
    runner = SimpleNamespace(prefill_batch=fail, _step_native_rows=fail)
    originals = dict(vars(runner))
    marker = SimpleNamespace(push=lambda s: calls.append(s), pop=lambda: calls.append("pop"))
    with pytest.raises(RuntimeError, match="injected"):
        with PhaseWindows(runner, marker): runner._step_native_rows([1])
    assert vars(runner) == originals
    assert calls == ["perflint.decode", "pop"]


def test_phase_windows_partial_install_is_rolled_back():
    runner = SimpleNamespace(prefill_batch=lambda rows: None)
    originals = dict(vars(runner))
    with pytest.raises(AttributeError):
        with PhaseWindows(runner): pass
    assert vars(runner) == originals
