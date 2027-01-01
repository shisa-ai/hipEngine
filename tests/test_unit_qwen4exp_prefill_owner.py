import json
from pathlib import Path

import pytest

from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_mixer as mixer
from hipengine.kernels.hip_gfx1100.moe import qwen4_exp_router as router
from hipengine.loading.qwen4_exp_gguf import qwen4_exp_gguf_config_from_metadata
from hipengine.loading.qwen4_exp_scratch import qwen4_exp_scratch_breakdown
from hipengine.runtime.qwen4_exp_runner import Qwen4ExpPrefillWorkspace
from hipengine.kernels.hip_gfx1100.linear.f16_mirror import ROW_PAD
from scripts.qwen4exp_allocation_census import census, simulated_runner
from scripts.qwen4exp_chunk_workspace import capture_workspace, use_workspace
from tests._qwen4_exp_gguf_fixtures import _info


def config():
    return qwen4_exp_gguf_config_from_metadata(_info())


def test_allocation_sequence_matches_frozen_census_with_moe_and_barrier_deltas():
    path = Path(__file__).resolve().parents[1] / (
        "benchmarks/results/2026-09-15-chunk4096-accounting/artifact.json")
    frozen = json.loads(path.read_bytes())["captures"]["resume-scratch-census.json"]
    for row in frozen["records"]:
        actual = census(config(), context=row["context"], chunk=row["chunk"])
        # Keep the old artifact intact. Account explicitly for the retired MoE
        # buffers, grid barriers and split-K partials after each GR mixed plane.
        partial_bytes = 16 * 8 * config().residual_low_rank * 4
        rows = min(row["context"], row["chunk"])
        hidden = config().hidden_size
        retired = {
            "gdn_scratch.moe_f32": 4 * hidden,
            "qsa_scratch.moe_f32": 4 * hidden,
            "gdn_prefill_scratch.moe_f32": 4 * rows * hidden,
            "qsa_prefill_scratch.moe_f32": 4 * rows * hidden,
            "gdn_scratch.moe.shared_down_bf16": 2 * hidden,
            "qsa_scratch.moe.shared_down_bf16": 2 * hidden,
            "gdn_prefill_scratch.moe.shared_down_bf16": 2 * rows * hidden,
            "qsa_prefill_scratch.moe.shared_down_bf16": 2 * rows * hidden,
        }
        assert {item["owner"]: item["nbytes"] for item in row["allocations"]
                if item["owner"] in retired} == retired
        gr_owners = {"head_scratch"} | {
            f"{layer}.{part}"
            for layer in ("gdn_scratch", "qsa_scratch", "gdn_prefill_scratch", "qsa_prefill_scratch")
            for part in ("attention_gr", "ffn_gr")
        }
        expected = []
        owners = dict(row["owner_bytes"])
        for item in row["allocations"]:
            if item["owner"] in retired:
                continue
            owner, _, field = item["owner"].rpartition(".")
            if field in ("expert_intermediate", "expert_down"):
                # Their rows are padded since 2027-01-01.
                layer_rows = 1 if owner in ("gdn_scratch.moe", "qsa_scratch.moe") else rows
                pad = layer_rows * config().expert_used_count * ROW_PAD * 2
                item = {**item, "nbytes": item["nbytes"] + pad}
                owners[owner.split(".")[0]] += pad
            expected.append(item)
            if field == "group_lane_to_row":
                expected.append({"owner": f"{owner}.router_counters", "nbytes": router.COUNTER_BYTES})
                owners[owner.split(".")[0]] += router.COUNTER_BYTES
            if field == "mixed" and owner in gr_owners:
                gr_owners.remove(owner)
                expected.append({"owner": f"{owner}.wmma_partial", "nbytes": partial_bytes})
                owners[owner.split(".")[0]] += partial_bytes
                if mixer.supports(1, config().residual_branch_count, hidden, config().residual_low_rank):
                    expected.append({"owner": f"{owner}.mixer_state", "nbytes": mixer.STATE_BYTES})
                    owners[owner.split(".")[0]] += mixer.STATE_BYTES
        assert not gr_owners
        for name, nbytes in retired.items():
            owners[name.split(".")[0]] -= nbytes
        assert actual["allocations"] == expected
        assert actual["owner_bytes"] == owners


def test_extra_workspace_owns_no_decode_or_kv_state():
    cfg = config()
    with simulated_runner(cfg, context=256, chunk=16) as (runner, runtime):
        before = sum(runtime.live.values())
        primary = runner.gdn_prefill_scratch
        state = runner.state
        extra = runner._allocate_extra_prefill_workspace(32)
        extra.gdn_prefill_scratch.moe.ensure_group_risk_buffers(
            compact_rows=32 * cfg.expert_used_count,
            out_features_total=max(cfg.hidden_size, 2 * cfg.expert_feed_forward_length))
        extra.qsa_prefill_scratch.moe.ensure_group_risk_buffers(
            compact_rows=32 * cfg.expert_used_count,
            out_features_total=max(cfg.hidden_size, 2 * cfg.expert_feed_forward_length))
        plan = qwen4_exp_scratch_breakdown(cfg, context_tokens=256, prefill_chunk_size=32)
        keys = ("gdn_prefill_scratch", "qsa_prefill_scratch", "ple_prefill_scratch",
                "qsa_prefill_metadata", "_prefill_buffers")
        assert sum(runtime.live.values()) - before == sum(plan[key] for key in keys)
        with use_workspace(runner, capture_workspace(extra)):
            assert runner.prefill_chunk_size == 32
            assert runner.gdn_prefill_scratch is extra.gdn_prefill_scratch
            assert runner.state is state
        assert runner.prefill_chunk_size == 16
        assert runner.gdn_prefill_scratch is primary
        assert len(runner._prefill_workspaces) == 2
    assert extra.closed


def test_runner_close_does_not_free_foreign_borrowed_workspace():
    with simulated_runner(config(), context=256, chunk=16) as (runner, runtime):
        foreign = Qwen4ExpPrefillWorkspace.allocate_scratch(runner, 32)
        foreign.allocate_inputs()
        try:
            with use_workspace(runner, capture_workspace(foreign)):
                runner.close()
                assert runner.closed
                assert not foreign.closed
                assert runtime.live
        finally:
            foreign.close()
        assert not runtime.live


def test_extra_workspace_allocation_failure_closes_partial_owner(monkeypatch):
    with simulated_runner(config(), context=256, chunk=16) as (runner, runtime):
        before = dict(runtime.live)
        original = runtime.malloc
        count = 0

        def fail(nbytes):
            nonlocal count
            count += 1
            if count == 10:
                raise MemoryError("injected allocation failure")
            return original(nbytes)

        monkeypatch.setattr(runtime, "malloc", fail)
        with pytest.raises(MemoryError, match="injected"):
            runner._allocate_extra_prefill_workspace(32)
        assert runtime.live == before
        assert len(runner._prefill_workspaces) == 1


def test_extra_input_failure_closes_scratch_and_partial_inputs(monkeypatch):
    with simulated_runner(config(), context=256, chunk=16) as (runner, runtime):
        before = dict(runtime.live)
        allocate_inputs = Qwen4ExpPrefillWorkspace.allocate_inputs
        malloc = runtime.malloc

        def fail_inputs(workspace):
            count = 0

            def fail(nbytes):
                nonlocal count
                count += 1
                if count == 3:
                    raise MemoryError("input failure")
                return malloc(nbytes)

            runtime.malloc = fail
            try:
                return allocate_inputs(workspace)
            finally:
                runtime.malloc = malloc

        monkeypatch.setattr(Qwen4ExpPrefillWorkspace, "allocate_inputs", fail_inputs)
        with pytest.raises(MemoryError, match="input failure"):
            runner._allocate_extra_prefill_workspace(32)
        assert runtime.live == before
        assert len(runner._prefill_buffers) == 5
        assert len(runner._prefill_workspaces) == 1
