"""A slot view takes what it names from its batch owner. Everything else is its own."""

from __future__ import annotations

import ast
from dataclasses import MISSING, dataclass, field, fields
import inspect
import textwrap
from types import SimpleNamespace

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime import qwen35_gguf_runner as gguf_runner
from hipengine.runtime.qwen35_gguf_runner import (
    _SLOT_VIEW_SCRATCH, _SLOT_VIEW_SETTINGS, Qwen35GGUFResidentSession,
)

# Set for each view by ``resident_slot_view``, or held in the slot's own state storage.
_MADE_PER_SLOT = {
    "_hidden_a", "_hidden_b", "_owns_runner", "scratch", "_target_scratch_owner",
    "_target_layout", "_position", "_device_kv_pool", "_device_kv_allocation",
}
# What construction sets on the owner and a view starts without.
_STARTS_EMPTY = {
    "_buffers",                       # each session frees its own
    "_dflash_commit_library",         # loaded on first use
    "_hidden_seed_fp32_populated", "_last_pre_output_norm_hidden", "_last_layer_output_hidden",
    "_verify_hidden_seed_rows_populated", "_target_hidden_row", "last_packed_execution_manifest",
    "_last_packed_lm_head_decode_path", "_last_packed_sampler_decode_path",
    # External DMS serves one slot, so its owner has no views.
    "_dms_source", "_dms_decode_projector", "_dms_decode_decisions", "_dms_decode_logits",
    "_dms_decode_decisions_host", "_dms_dense_prefill_pool", "_dms_pending_allocation",
}


def _owner(cls=Qwen35GGUFResidentSession, **values: object) -> Qwen35GGUFResidentSession:
    owner = object.__new__(cls)
    for name, value in values.items():
        setattr(owner, name, value)
    owner.scratch = object()
    owner._target_scratch_owner = SimpleNamespace(slot_count=4, for_slot=lambda slot: ("slot", slot))
    owner._target_layout = gguf_runner.Qwen35GGUFResidentTargetLayout(
        max_batch_size=4, hidden_size=8, vocab_size=16, max_sequence_length=256)
    owner._hidden_a = owner._hidden_b = DeviceBuffer(0x1000, 4 * 8 * 2)
    return owner


def test_a_view_shares_exactly_what_is_named() -> None:
    names = [spec.name for spec in fields(Qwen35GGUFResidentSession)]
    arguments = {spec.name for spec in fields(Qwen35GGUFResidentSession) if spec.init}
    marks = {name: object() for name in {*names, *_SLOT_VIEW_SETTINGS, *_SLOT_VIEW_SCRATCH}}
    view = _owner(**marks).resident_slot_view(2)

    shared = {name for name, mark in marks.items() if view.__dict__.get(name) is mark}
    assert shared == {*arguments, *_SLOT_VIEW_SETTINGS, *_SLOT_VIEW_SCRATCH} - {"max_batch_size"}
    for spec in fields(Qwen35GGUFResidentSession):
        if spec.name in shared or spec.name in _MADE_PER_SLOT or spec.name == "max_batch_size":
            continue
        default = spec.default if spec.default_factory is MISSING else spec.default_factory()
        if spec.name != "_reset_current_slot_only":
            assert view.__dict__[spec.name] == default, spec.name


def test_a_new_field_belongs_to_each_slot() -> None:
    @dataclass
    class Extended(Qwen35GGUFResidentSession):
        new_buffer: object | None = field(default=None, init=False)
        new_results: dict = field(default_factory=dict, init=False)

        def __post_init__(self) -> None:
            raise AssertionError("a view does not run the constructor")

    owner = _owner(Extended, new_buffer=object(), new_results={1: 2})
    owner.never_declared = object()
    first, second = owner.resident_slot_view(1), owner.resident_slot_view(2)

    assert type(first) is Extended
    assert first.new_buffer is None and first.new_results == {}
    assert first.new_results is not second.new_results
    assert not hasattr(first, "never_declared")


def test_everything_construction_sets_is_accounted_for() -> None:
    """A setting that nobody names here would silently be its default in every slot."""

    tree = ast.parse(textwrap.dedent(inspect.getsource(Qwen35GGUFResidentSession)))
    methods = {node.name: node for node in tree.body[0].body if isinstance(node, ast.FunctionDef)}
    pending, seen, assigned = ["__post_init__"], set(), set()
    while pending:
        name = pending.pop()
        if name in seen or name not in methods:
            continue
        seen.add(name)
        for node in ast.walk(methods[name]):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                    and node.value.id == "self":
                if isinstance(node.ctx, ast.Store):
                    assigned.add(node.attr)
                else:
                    pending.append(node.attr)
    assert {"runner", "kv_storage_dtype", "_prefill_hidden_a"} <= assigned  # the walk works

    arguments = {spec.name for spec in fields(Qwen35GGUFResidentSession) if spec.init}
    named = {*arguments, *_SLOT_VIEW_SETTINGS, *_SLOT_VIEW_SCRATCH, *_MADE_PER_SLOT, *_STARTS_EMPTY}
    assert assigned - named == set()


def test_a_slot_releases_the_stream_bridge_it_made(monkeypatch) -> None:
    made, destroyed = [], []

    class Runtime:
        def stream_create(self): made.append(len(made) + 1); return made[-1]
        event_create = stream_create
        def device_synchronize(self): destroyed.append("wait")
        def stream_destroy(self, handle): destroyed.append(handle)
        event_destroy = stream_destroy

    monkeypatch.setattr(gguf_runner, "free", lambda *_a, **_k: None)
    owner = _owner(runtime=Runtime())
    owner._ensure_prefill_aotriton_bridge()
    view = owner.resident_slot_view(1)
    view._ensure_prefill_aotriton_bridge()
    assert made == [1, 2, 3, 4, 5, 6]  # a view does not adopt the owner's

    view._close_resident_slot_view_buffers(runtime=owner.runtime)
    view._close_resident_slot_view_buffers(runtime=owner.runtime)
    assert destroyed[0] == "wait" and sorted(destroyed[1:]) == [4, 5, 6]
