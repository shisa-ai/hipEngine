"""Routed F16 always indexes token rows; other grouped routes still gather."""

import ast
import inspect
import os
from types import SimpleNamespace

import pytest

from hipengine.runtime import qwen4_exp_runner as runner

RETIRED = "HIPENGINE_QWEN4_EXP_ROUTED_F16_INDEXED"


def _tree():
    return ast.parse(inspect.getsource(runner.run_qwen4_exp_moe))


@pytest.mark.parametrize("value", ["0", "1", "", "false", "caller-sentinel"])
@pytest.mark.parametrize("routed", [False, True])
def test_scatter_selection_ignores_retired_environment(monkeypatch, value, routed):
    monkeypatch.setenv(RETIRED, value)
    guard = ast.parse('grouped_prefill and not loom_routed', mode='eval').body
    grouped = next(node for node in ast.walk(_tree())
                   if isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(guard)
                   and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                           and call.func.id == "qwen35_moe_group_scatter"
                           for statement in node.body for call in ast.walk(statement)))
    # Execute the production scatter selection with inert launchers. Include
    # the old assignment when present so this regression fails before removal.
    selected = []
    for node in grouped.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "routed_indexed"
                for target in node.targets):
            selected.append(node)
        if isinstance(node, ast.If) and any(
                isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == "qwen35_moe_group_scatter"
                for call in ast.walk(node)):
            selected.append(node)
            break
    assert selected
    calls = []
    names = {node.attr for statement in selected for node in ast.walk(statement)
             if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
             and node.value.id == "scratch"}
    scratch = SimpleNamespace(**{name: SimpleNamespace(ptr=index)
                                for index, name in enumerate(sorted(names), 1)})
    namespace = dict(os=os, routed_f16=routed, scratch=scratch,
                     compact=12, experts=4, top_k=2, hidden=256,
                     stream=7, active_runtime=object(),
                     qwen35_moe_group_scatter=lambda *a, **k: calls.append("indexed"),
                     qwen35_moe_group_scatter_gather_lowp=lambda *a, **k: calls.append("gathered"))
    exec(compile(ast.Module(body=selected, type_ignores=[]), "<scatter-route>", "exec"), namespace)
    assert calls == (["indexed"] if routed else ["gathered"])
    assert os.environ[RETIRED] == value


@pytest.mark.parametrize('routed, exact_down, exact_gate, q5, expected_tiles', [
    (True, False, False, False, 0), (False, False, False, True, 8),
    (False, True, False, False, 0), (False, False, True, False, 0),
])
def test_device_counted_routes_do_not_read_back_wmma_tiles(
        routed, exact_down, exact_gate, q5, expected_tiles):
    grouped = next(node for node in ast.walk(_tree())
                   if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                   and node.test.id == 'grouped_prefill')
    readback = next(node for node in grouped.body if isinstance(node, ast.If)
                    and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                            and call.func.id == 'copy_device_to_host' for call in ast.walk(node)))
    maps = []
    scratch = SimpleNamespace(**{name: SimpleNamespace(ptr=i) for i, name in enumerate(
        ('group_expert_start', 'group_wmma_expert_start', 'group_tile_expert', 'group_wmma_total'), 1)})
    flags = dict(routed_f16=routed, exact_grouped_down=exact_down,
                 exact_grouped_q4_gate=exact_gate, q5_k_iu8_exact=q5, compact=24,
                 experts=7, tile_capacity=32, wmma_total_rows=0, scratch=scratch, stream=7,
                 active_runtime=object(), _qwen4_exp_q8_static_tile_count=runner._qwen4_exp_q8_static_tile_count,
                 qwen35_moe_wmma_tile_map=lambda *a, **kw: maps.append(kw['tile_capacity']))
    exec(compile(ast.Module(body=[readback], type_ignores=[]), '<tile-count>', 'exec'), flags)
    assert maps == ([expected_tiles] if expected_tiles else [])
    assert flags['wmma_total_rows'] == expected_tiles * 16


def test_routed_gate_up_receives_token_rows_and_lane_map():
    source = inspect.getsource(runner.run_qwen4_exp_moe)
    assert RETIRED not in source
    calls = [node for node in ast.walk(_tree()) if isinstance(node, ast.Call)
             and any(keyword.arg == "row_lanes_ptr" for keyword in node.keywords)]
    assert len(calls) == 2  # Single tile size and per-cohort dispatch.
    for call in calls:
        assert ast.unparse(call.args[0]) == "scratch.hidden_bf16.ptr"
        lanes = next(keyword.value for keyword in call.keywords if keyword.arg == "row_lanes_ptr")
        assert ast.unparse(lanes) == "scratch.group_sorted_lanes.ptr"
