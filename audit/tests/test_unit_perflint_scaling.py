"""Scaling is a structural comparison, never numerical certification."""
import pytest

from audit.hipaudit.perflint.records import observation
from audit.hipaudit.perflint.rules import scaling
from audit.tests.test_unit_perflint_census import run_record


def points(phase="decode", axis="batch_width", metric="gpu.actual_dispatches"):
    runs = []
    for width in (1, 4, 9):
        run = run_record(); run["run_id"] = f"{phase}-{width}"
        run["scenario"]["phase"] = phase
        run["scenario"]["shape"][axis] = width
        run["work"].update(input_positions=width * 2, logical_steps=2, useful_tokens=width * 2)
        run["observations"] = [observation(metric, width * 10, "count", coverage="observed")]
        runs.append(run)
    return runs


@pytest.mark.parametrize("field,value", [("method", "counter"), ("scope", "request"), ("region", "warmup"), ("unit", "bytes"), ("collector", "other"), ("coverage", "partial"), ("aggregation", "max")])
def test_metric_compatibility_required_for_ratios(field, value):
    runs = points(); runs[-1]["observations"][0][field] = value
    result = scaling(runs, metric="gpu.actual_dispatches")
    assert not result["comparable"] and not result["findings"]
    assert all(p["ratio_to_first"] is None for p in result["points"])


def test_missing_and_ambiguous_metric_is_unknown():
    for obs in ([], [observation("gpu.actual_dispatches", None, "count", coverage="unavailable")],
                [observation("gpu.actual_dispatches", 10, "count"), observation("gpu.actual_dispatches", 10, "count", scope="request")]):
        runs = points(); runs[1]["observations"] = obs
        assert not scaling(runs, metric="gpu.actual_dispatches")["comparable"]


def test_prefill_uses_actual_positions_and_context_not_called_serial_batch():
    runs = points("prefill", "context_length")
    result = scaling(runs, axis="context_length", metric="gpu.actual_dispatches")
    assert all(p["per_input_position"] == 5 for p in result["points"])
    assert result["findings"][0]["rule_id"] == "PERF018"
    # Bulk prefill control, not a dispatch per token.
    for run in runs: run["observations"][0]["value"] = 10
    assert not scaling(runs, axis="context_length", metric="gpu.actual_dispatches")["findings"]
    # Attention dispatches may grow with context; do not call that KV copying.
    for run in runs: run["scenario"]["phase"] = "decode"
    assert not scaling(runs, axis="context_length", metric="gpu.actual_dispatches")["findings"]


def test_quadratic_relocation_repair_and_attention_control():
    metric = 'kv.relocation_bytes'
    runs = points('decode', 'context_length', metric)
    for run in runs:
        width = run['scenario']['shape']['context_length']
        run['observations'][0].update(value=width * width * 64, unit='bytes')
        run['work']['input_positions'] = 2  # Fixed appended work, varying retained context.
    result = scaling(runs, axis='context_length', metric=metric)
    assert [f['rule_id'] for f in result['findings']] == ['PERF024']
    for run in runs:
        run['observations'][0]['role'] = 'required_compaction'
    assert not scaling(runs, axis='context_length', metric=metric)['findings']
    for run in runs:
        run['observations'][0].pop('role')
    runs[-1]['work']['input_positions'] = 4
    assert not scaling(runs, axis='context_length', metric=metric)['findings']
    runs[-1]['work']['input_positions'] = 2
    for run in runs:
        run['observations'][0]['value'] = 64
    assert not scaling(runs, axis='context_length', metric=metric)['findings']
    for run in runs:
        width = run['scenario']['shape']['context_length']
        run['observations'][0].update(metric='attention.read_bytes', value=width * width * 64)
    assert not scaling(runs, axis='context_length', metric='attention.read_bytes')['findings']


def test_invalid_work_source_or_route_prevents_ratio():
    for change in (lambda r: r.update(work_valid=False),
                   lambda r: r.update(source_changed_during_capture=True),
                   lambda r: r["work"].update(logical_steps=0),
                   lambda r: r["source"].update(commit="different"),
                   lambda r: r["scenario"].update(route="chunked")):
        runs=points(); change(runs[-1]); result=scaling(runs, metric="gpu.actual_dispatches")
        assert not result["comparable"]
        assert not result["findings"]
        assert result["points"][-1]["ratio_to_first"] is None


def test_retained_public_phase_scaling_replays_without_gpu():
    import json
    from pathlib import Path
    evidence = json.loads((Path(__file__).resolve().parents[1] / "fixtures/perflint/scaling-gfx1151-20261129.json").read_text())
    common = evidence["common"]
    for phase in ("prefill", "decode"):
        runs = [dict(evidence["runs"][f"{n}-{phase}"], **{k: common[k] for k in ("source", "environment", "builds")}) for n in (16, 65, 192)]
        report = scaling(runs, axis="context_length", metric="gpu.actual_dispatches")
        assert report == evidence["reports"][phase]
        assert report["comparable"] and not report["findings"]
        assert all(r["scenario"]["route_observed"] for r in runs)
        assert all(o["value"] is None for r in runs for o in r["observations"] if o["metric"] == "memory.dram_bytes")


def test_structural_ratio_does_not_certify_quality_and_unknown_input_is_not_zero():
    runs=points()
    for run in runs: run["work"].pop("input_positions")
    result=scaling(runs, metric="gpu.actual_dispatches")
    assert result["comparable"]
    assert all(p["per_input_position"] is None for p in result["points"])
    assert result["eligible_for_performance_claim"] is False
