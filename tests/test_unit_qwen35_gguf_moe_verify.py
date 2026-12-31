"""Attention schedules for the mixture-of-experts verifier."""
from types import SimpleNamespace

import pytest

from hipengine.core.dtype import DType
from hipengine.loading.qwen35_gguf import FULL_ATTENTION, LINEAR_ATTENTION
from hipengine.runtime.gguf_launch_policy import LaunchDecisionOwner, launch_decision_session
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFFullStackRunner


def _schedule(monkeypatch, layer, start, rows, *, backend="hip_gfx1151", storage=DType.BF16, fp16=False):
    monkeypatch.setenv("HIPENGINE_GGUF_FULL_ATTN_DECODE_PAGED_MIN_CONTEXT", "1024")
    runner = object.__new__(Qwen35GGUFFullStackRunner)
    runner.backend = backend
    runner.fp16_recurrent_state = fp16
    runner.weights = SimpleNamespace(config=SimpleNamespace(
        hidden_size=2048, is_moe=True, head_count=16, head_count_kv=2, key_length=256,
    ))
    runner.runtime = SimpleNamespace(memcpy_async=lambda *args: None)
    scratch = SimpleNamespace(attn_out=SimpleNamespace(ptr=0x5000), full_attn_split_count=32)
    state = {1: SimpleNamespace(ptr=0x6000, nbytes=32)}
    views = tuple(SimpleNamespace(position_host=[start + row], block_size=256, kv_storage_dtype=DType.BF16,
                                  layer_conv_states=state, layer_recurrent_states=state)
                  for row in range(rows))
    if storage is None:
        del views[-1].kv_storage_dtype
    else:
        views[-1].kv_storage_dtype = storage
    journal = (SimpleNamespace(ptr=0x7000), SimpleNamespace(ptr=0x8000))
    snapshot = (SimpleNamespace(ptr=0x9000, nbytes=32), SimpleNamespace(ptr=0xA000, nbytes=32))
    calls = []

    def record(name):
        return lambda *args, **kwargs: calls.append((name, kwargs))

    for kind in ("full", "linear"):
        monkeypatch.setattr(runner, f"_run_{kind}_attention_attn_chain_rows_exact", record(kind))
        monkeypatch.setattr(runner, f"_run_{kind}_attention_attn_only", record("scalar"))
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", record("ffn"))
    runner._run_native_attention_bulk_ffn_layer_rows(
        1, layer, 0x1000, 0x2000, scratch, rows=rows, decode_scratch=views[0],
        start_position=start, decode_row_scratches=views, attention_context_limit=start + rows,
        linear_state_rows=journal if layer == LINEAR_ATTENTION else None,
        initial_state_snapshot=snapshot if layer == LINEAR_ATTENTION else None,
        commit_final_linear_state=False,
    )
    return calls, views, journal, snapshot


@pytest.mark.parametrize("layer", [LINEAR_ATTENTION, FULL_ATTENTION])
@pytest.mark.parametrize("start,rows", [(1016, 8), (1024, 8), (1541, 3), (4100, 2)])
@pytest.mark.parametrize("backend", ["hip_gfx1151", "hip_gfx1100"])
def test_native_moe_verify_stages_projections_but_keeps_each_rows_state(monkeypatch, layer, start, rows, backend):
    calls, views, journal, snapshot = _schedule(monkeypatch, layer, start, rows, backend=backend)
    assert [name for name, _ in calls] == ["linear" if layer == LINEAR_ATTENTION else "full", "ffn"]
    assert [args["rows"] for _, args in calls] == [rows, rows]
    staged = calls[0][1]
    if layer == LINEAR_ATTENTION:
        assert staged["linear_state_rows"] is journal
        assert staged["initial_state_snapshot"] is snapshot
        assert not staged["commit_final_linear_state"]
    else:
        assert staged["decode_row_scratches"] is views
        assert staged["start_position"] == start
        assert staged["attention_context_limit"] == start + rows


@pytest.mark.parametrize("layer", [LINEAR_ATTENTION, FULL_ATTENTION])
def test_strict_moe_verify_keeps_the_serial_reference(monkeypatch, layer):
    for production in (True, False, True):
        with launch_decision_session(LaunchDecisionOwner(production=production)):
            calls, *_ = _schedule(monkeypatch, layer, 1511, 8)
        assert [name for name, _ in calls[:-1]] == (
            ["linear" if layer == LINEAR_ATTENTION else "full"] if production else ["scalar"] * 8
        )


@pytest.mark.parametrize("layer", [LINEAR_ATTENTION, FULL_ATTENTION])
@pytest.mark.parametrize("start,rows,options", [
    (1015, 8, {}), (300, 3, {}), (1024, 1, {}), (1541, 9, {}),
    (1024, 8, {"backend": "cuda_sm120a"}), (1024, 8, {"fp16": True}),
    (1024, 8, {"storage": DType.INT8}), (1024, 8, {"storage": None}),
])
def test_other_moe_verifiers_keep_scalar_attention_and_bulk_ffn(monkeypatch, layer, start, rows, options):
    calls, *_ = _schedule(monkeypatch, layer, start, rows, **options)
    assert [name for name, _ in calls] == ["scalar"] * rows + ["ffn"]
    assert calls[-1][1]["rows"] == rows
