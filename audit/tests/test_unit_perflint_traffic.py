"""Traffic levels and algorithm-specific controls; these are not GPU measurements."""
import pytest

from audit.hipaudit.perflint.traffic import traffic_report


def test_scratch_clear_descriptor_bad_repaired_and_required_control():
    spec = dict(family='scratch_clear', phase='decode', required_clear_bytes=64,
                cleared_bytes=4096, updates=3, role='discardable_scratch')
    bad = traffic_report(spec)
    assert bad['implementation_estimate']['total_bytes'] == 12288
    assert bad['ideal_logical']['total_bytes'] == 192
    assert [f['rule_id'] for f in bad['findings']] == ['PERF019']
    assert bad['observed']['dram_bytes'] is None
    spec['cleared_bytes'] = 64
    assert not traffic_report(spec)['findings']
    spec.update(cleared_bytes=4096, role='required_initialization')
    assert not traffic_report(spec)['findings']
    spec['cleared_bytes'] = None
    assert traffic_report(spec)['implementation_estimate'] is None


def test_residency_capacity_is_not_traffic_and_needs_shared_owner():
    spec = dict(family='residency', phase='decode', owner='weights-generation-1',
                required_bytes=1024, resident_bytes=2048, role='shared_immutable')
    result = traffic_report(spec)
    assert [f['rule_id'] for f in result['findings']] == ['PERF017']
    assert result['residency_capacity'] == {'required_bytes': 1024, 'resident_bytes': 2048}
    assert result['implementation_estimate'] is None
    assert result['ideal_logical'] is None
    for role in ('staging', 'sharding', 'request_state', 'unknown'):
        spec['role'] = role
        assert not traffic_report(spec)['findings']
    spec.update(role='shared_immutable', resident_bytes=1024)
    assert not traffic_report(spec)['findings']
    spec['resident_bytes'] = None
    assert traffic_report(spec)['residency_capacity']['resident_bytes'] is None
    spec['owner'] = ''
    with pytest.raises(ValueError, match='owner'):
        traffic_report(spec)


def dense(**kw):
    return dict(family="dense_matmul", phase="decode", rows=4, input_features=256,
                output_features=64, ggml_type=12, activation_bytes=2, output_bytes=2,
                row_tile=1, **kw)


def test_serial_weight_reuse_repaired_and_chunked_control():
    bad = traffic_report(dense())
    assert bad["implementation_estimate"]["weight_bytes"] == 4 * bad["ideal_logical"]["weight_bytes"]
    assert bad["findings"][0]["rule_id"] == "PERF008"
    repaired = dense(); repaired["row_tile"] = 4
    assert not traffic_report(repaired)["findings"]
    chunked = dense(); chunked.update(row_tile=2, tradeoff={"reason": "workspace cap", "evidence": "fixture:bounded-memory"})
    assert not traffic_report(chunked)["findings"]
    assert traffic_report(chunked)["weight_amplification"] == 2
    assert bad["observed"]["dram_bytes"] is None
    assert bad["observed"]["explicit_copy_bytes"] is None


def test_padding_and_materialization_not_hidden_in_useful_rows():
    spec = dense(padded_rows=8, intermediate_bytes=512, intermediate_consumers=1)
    r = traffic_report(spec)
    assert r["semantic_work"]["rows"] == 4
    assert r["implementation_estimate"]["weight_bytes"] == r["ideal_logical"]["weight_bytes"] * 8
    assert r["implementation_estimate"]["materialization_bytes"] == 1024
    assert "PERF009" in {f["rule_id"] for f in r["findings"]}
    spec["intermediate_consumers"] = 2
    assert "PERF009" not in {f["rule_id"] for f in traffic_report(spec)["findings"]}
    # Repair removes the temporary buffer, rather than relabeling its consumers.
    spec.update(intermediate_bytes=0, intermediate_consumers=1)
    repaired = traffic_report(spec)
    assert repaired["implementation_estimate"]["materialization_bytes"] == 0
    assert "PERF009" not in {f["rule_id"] for f in repaired["findings"]}


def test_kv_copy_growth_does_not_misclassify_attention_reads():
    spec = dict(family="kv_append", phase="decode", appended_positions=1,
                existing_positions=32, bytes_per_position=128, relocated_positions=32,
                attention_read_bytes=4096)
    bad = traffic_report(spec)
    assert bad["ideal_logical"]["append_bytes"] == 128
    assert bad["implementation_estimate"]["relocation_bytes"] == 8192
    assert bad["findings"][0]["rule_id"] == "PERF016"
    for context in (1, 17, 100):
        spec.update(existing_positions=context, relocated_positions=0, attention_read_bytes=context * 128)
        good = traffic_report(spec)
        assert not good["findings"]
        assert good["implementation_estimate"]["total_bytes"] == 128
        assert good["excluded_attention_read_bytes"] == context * 128
    spec.update(relocated_positions=100, tradeoff={"reason": "explicit cache compaction", "evidence": "fixture:compaction"})
    assert not traffic_report(spec)["findings"]


def test_selected_experts_use_actual_histogram_not_all_model_weights():
    spec = dense(); spec.update(family="selected_experts", expert_rows=[3, 0, 1], row_tile=4)
    r = traffic_report(spec)
    assert r["semantic_work"]["selected_experts"] == 2
    assert r["semantic_work"]["expert_row_assignments"] == 4
    assert r["implementation_estimate"]["weight_bytes"] == r["ideal_logical"]["weight_bytes"]
    spec["expert_rows"] = [1, 1, 1, 1]
    assert traffic_report(spec)["ideal_logical"]["weight_bytes"] == 2 * r["ideal_logical"]["weight_bytes"]


def test_missing_estimate_unknown_and_invalid_input_not_zero():
    spec = dense(); spec.pop("row_tile")
    r = traffic_report(spec)
    assert r["implementation_estimate"] is None and not r["findings"]
    for field, value in (("rows", -1), ("row_tile", 0), ("input_features", 255)):
        bad = dense(); bad[field] = value
        with pytest.raises(ValueError): traffic_report(bad)
    bad = dense(); bad["tradeoff"] = {"reason": "fine"}
    with pytest.raises(ValueError): traffic_report(bad)


def test_actual_cpu_append_mutation_preserves_output_but_copies_history():
    # An executable memory-movement adversary, not GPU behavior evidence.
    width = 8
    for positions in (2, 19, 64):
        history = bytearray(range(width)) * positions
        incoming = bytearray([99]) * width
        appended = history + incoming
        stable = bytearray(len(appended)); stable[:len(history)] = history
        stable[len(history):] = incoming
        assert stable == appended
        spec = dict(family="kv_append", phase="decode", appended_positions=1,
                    existing_positions=positions, bytes_per_position=width,
                    relocated_positions=len(history) // width)
        assert traffic_report(spec)["findings"][0]["rule_id"] == "PERF016"
        spec["relocated_positions"] = 0
        assert not traffic_report(spec)["findings"]


def test_phase_observations_are_separate_and_missing_stays_unknown():
    from audit.tests.test_unit_perflint_census import run_record
    from audit.hipaudit.perflint.records import observation
    run = run_record()
    run["observations"] = [observation(f"copy.{d}.bytes", 16, "bytes", coverage="observed") for d in ("h2d", "d2h", "d2d", "other")]
    report = traffic_report(dense(), run)
    assert report["observed"]["explicit_copy_bytes"] == 64
    assert report["observed"]["scope"] == "whole_phase_not_operation"
    assert report["observed"]["dram_bytes"] is None
    run["observations"].pop()
    assert traffic_report(dense(), run)["observed"]["explicit_copy_bytes"] is None
    run["scenario"]["phase"] = "prefill"
    with pytest.raises(ValueError, match="phase differ"):
        traffic_report(dense(), run)


def test_observation_cannot_be_supplied_as_a_claimed_dram_number():
    spec = dense(); spec["dram_bytes"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        traffic_report(spec)
