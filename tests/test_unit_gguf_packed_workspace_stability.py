"""Stability contracts for the GGUF packed verify workspace.

These tests pin the serving-load requirements reviewed in the concurrency2
load-fault investigation:

1. Interleaved prefill/decode geometry requests must not free/reallocate the
   packed workspace (the churn that wedged the HIP allocator under load).
2. Any workspace free must fail closed while packed decode graphs still bind
   the buffers (use-after-free via graph replay page-faulted the load gate).
3. Scratch allocation must be atomic on failure (no leaked buffers).
4. Resident slot views must share the batch owner's packed workspace.
5. Packed prefill must invalidate decode graphs before reusing their bound
   private slots, then flush canonical state before the overwrite.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest

import hipengine.runtime.qwen35_gguf_kv as gguf_kv
import hipengine.runtime.qwen35_gguf_runner as gguf_runner
from tests.test_unit_qwen35_gguf_prefill_scratch_liveness import (
    _install_fake_device,
)


class _AllocRecorder:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.state_allocations: list[SimpleNamespace] = []
        self.scratch_allocations: list[SimpleNamespace] = []
        self.freed: list[int] = []
        self._monkeypatch = monkeypatch

    def install(self) -> None:
        self._monkeypatch.setattr(
            gguf_runner._GGUFPackedTargetState,
            "allocate",
            lambda runner, **kwargs: self._allocate_state(**kwargs),
        )
        self._monkeypatch.setattr(
            gguf_runner._GGUFFullAttentionPrefillScratch,
            "allocate",
            lambda runner, **kwargs: self._allocate_scratch(**kwargs),
        )

    def _allocate_state(self, *, slot_count, max_sequence_length, **_kwargs):
        state = SimpleNamespace(
            slot_count=int(slot_count),
            max_sequence_length=int(max_sequence_length),
            kv_layout=None,
            ptr=id(("state", len(self.state_allocations))),
        )
        self.state_allocations.append(state)
        return state

    def _allocate_scratch(self, *, rows, capacity, **_kwargs):
        scratch = SimpleNamespace(
            rows=int(rows),
            max_positions=int(capacity),
            gdn_segment_capacity=int(_kwargs.get("segments", 1)),
            ptr=id(("scratch", len(self.scratch_allocations))),
        )
        self.scratch_allocations.append(scratch)
        return scratch


def _make_owner(recorder: _AllocRecorder) -> gguf_runner.Qwen35GGUFResidentSession:
    owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    owner.use_iq_dense_mmq = False
    owner.runner = SimpleNamespace(weights=None)
    owner.scratch = None
    owner._device_kv_layout = None
    # The fake must declare the serving cap the scheduler guarantees: the
    # capacity-honest union (b753495b4) sizes the first packed allocation to
    # ``max_batch_size`` instead of the historical 8-slot floor. Without this,
    # the dataclass class default of 1 makes the interleave churn by design.
    owner.max_batch_size = 4
    owner._packed_verify_state = None
    owner._packed_verify_scratch = None
    owner._packed_ar_attention_workspace = None
    owner._packed_slots.deferred_layout = None

    def fake_free(self, *, runtime):
        for workspace in (
            getattr(self, "_packed_ar_attention_workspace", None),
            self._packed_verify_scratch,
            self._packed_verify_state,
        ):
            if workspace is not None and hasattr(workspace, "ptr"):
                recorder.freed.append(workspace.ptr)
        self._packed_ar_attention_workspace = None
        self._packed_verify_scratch = None
        self._packed_verify_state = None

    owner._free_packed_verify_workspace = MethodType(fake_free, owner)
    return owner


def test_packed_workspace_interleave_is_alloc_stable(monkeypatch) -> None:
    """Alternating prefill (1x128) and decode (NxN) geometry must not churn."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()

    owner._ensure_packed_verify_workspace(
        slot_count=1, rows=128, max_sequence_length=1024, runtime=runtime, continues=None
    )
    assert len(recorder.state_allocations) == 1
    assert len(recorder.scratch_allocations) == 1

    # Decode-shaped request, then prefill-shaped again, several cycles.
    for _ in range(3):
        owner._ensure_packed_verify_workspace(
            slot_count=4, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
        )
        owner._ensure_packed_verify_workspace(
            slot_count=2, rows=2, max_sequence_length=1024, runtime=runtime, continues=None
        )
        owner._ensure_packed_verify_workspace(
            slot_count=1, rows=128, max_sequence_length=1024, runtime=runtime, continues=None
        )

    assert len(recorder.state_allocations) == 1, "packed state must not be reallocated"
    assert len(recorder.scratch_allocations) == 1, "packed scratch must not be reallocated"
    assert recorder.freed == [], "no workspace buffer may be freed during interleave"


def test_packed_workspace_growth_keeps_union_geometry(monkeypatch) -> None:
    """A larger request grows axes monotonically; smaller requests reuse it."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()

    owner._ensure_packed_verify_workspace(
        slot_count=1, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    grown_state, grown_scratch = owner._ensure_packed_verify_workspace(
        slot_count=8, rows=128, max_sequence_length=1024, runtime=runtime, continues=None
    )
    assert int(grown_state.slot_count) >= 8
    assert int(grown_scratch.rows) >= 128
    assert int(grown_scratch.gdn_segment_capacity) >= 8

    reused_state, reused_scratch = owner._ensure_packed_verify_workspace(
        slot_count=1, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    assert reused_state is grown_state, "workspace must not shrink back"
    assert reused_scratch is grown_scratch


def test_packed_workspace_long_packed_prefill_covers_total_rows(monkeypatch) -> None:
    """Scratch capacity covers packed rows even when per-slot context is smaller."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)

    _state, scratch = owner._ensure_packed_verify_workspace(
        slot_count=2,
        rows=4096,
        max_sequence_length=1024,
        runtime=SimpleNamespace(), continues=None,
    )

    assert int(scratch.rows) >= 4096
    assert int(scratch.max_positions) >= 4096


def test_packed_workspace_first_allocation_covers_declared_cap(monkeypatch) -> None:
    """The capacity-honest union sizes the first allocation to the serving cap.

    Guards both regressions: per-request sizing (churn on the first wider
    geometry) and the historical fixed 8-slot floor (wasting resident memory
    at small caps).
    """

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)

    owner._ensure_packed_verify_workspace(
        slot_count=1, rows=4, max_sequence_length=1024, runtime=SimpleNamespace(), continues=None
    )
    assert int(recorder.state_allocations[0].slot_count) == 4
    assert int(recorder.scratch_allocations[0].gdn_segment_capacity) == 4


def test_packed_workspace_growth_invalidates_live_graph_first(monkeypatch) -> None:
    """Growth closes binding graphs before freeing; a close-less graph fails closed."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()

    owner._ensure_packed_verify_workspace(
        slot_count=1, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    graph = SimpleNamespace(closed=False)
    graph.close = lambda: setattr(graph, "closed", True)
    owner._graph_lifetime().register(graph)

    # Growth beyond the default union capacity closes the binding graph and
    # proceeds (the scheduler re-captures); it never frees while it is open.
    state, _ = owner._ensure_packed_verify_workspace(
        slot_count=16, rows=128, max_sequence_length=1024, runtime=runtime, continues=None
    )
    assert graph.closed is True
    assert int(state.slot_count) >= 16
    reused_state, _ = owner._ensure_packed_verify_workspace(
        slot_count=1, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    assert reused_state is state

    # A graph that cannot be closed still fails the resize closed.
    uncloseable = SimpleNamespace(closed=False)
    owner._graph_lifetime().register(uncloseable)
    with pytest.raises(RuntimeError, match="close"):
        owner._ensure_packed_verify_workspace(
            slot_count=64, rows=128, max_sequence_length=1024, runtime=runtime, continues=None
        )
    assert uncloseable.closed is False


def test_slot_views_delegate_packed_workspace_to_batch_owner(monkeypatch) -> None:
    """resident_slot_view sessions share one packed workspace via the owner."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()
    delegated: list[tuple[int, int, int]] = []

    original_ensure = gguf_runner.Qwen35GGUFResidentSession._ensure_packed_verify_workspace

    def owner_ensure(self, *, slot_count, rows, max_sequence_length, **options):
        delegated.append((int(slot_count), int(rows), int(max_sequence_length)))
        return original_ensure(
            self, slot_count=slot_count, rows=rows, max_sequence_length=max_sequence_length,
            **options)

    owner._ensure_packed_verify_workspace = MethodType(owner_ensure, owner)
    view = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    view.use_iq_dense_mmq = False
    view.runner = owner.runner
    view.scratch = None
    view._device_kv_layout = None
    view._packed_verify_state = None
    view._packed_verify_scratch = None
    view._packed_ar_attention_workspace = None
    view._packed_slots.deferred_layout = None
    view._resident_batch_owner = owner

    view._ensure_packed_verify_workspace(
        slot_count=4, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )

    assert delegated == [(4, 4, 1024)], "slot views must delegate to the batch owner"
    assert view._packed_verify_state is owner._packed_verify_state
    assert view._packed_verify_scratch is owner._packed_verify_scratch


def test_slot_view_graph_invalidation_delegates_to_batch_owner() -> None:
    owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    owner.use_iq_dense_mmq = False
    owner._resident_batch_owner = None
    owner._resident_slot_views = []
    graph = SimpleNamespace(closed=False)
    graph.close = lambda: setattr(graph, "closed", True)
    owner._graph_lifetime().register(graph)

    view = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    view.use_iq_dense_mmq = False
    view._resident_batch_owner = owner

    assert view._invalidate_live_packed_decode_graphs() == 1
    assert graph.closed is True


def test_packed_prefill_invalidates_graph_before_flush_and_slot_reuse() -> None:
    """A replay graph must not survive a prefill overwrite of its private slots."""

    owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    owner.use_iq_dense_mmq = False
    owner._packed_slots.deferred_layout = object()
    owner._resident_batch_owner = None
    events: list[object] = []
    result = [SimpleNamespace(token_id=7)]
    graph = SimpleNamespace(closed=False)

    def close_graph():
        events.append("invalidate")
        graph.closed = True

    graph.close = close_graph
    owner._graph_lifetime().register(graph)

    def flush(self, *, stream=0):
        assert graph.closed is True
        events.append(("flush", int(stream)))
        self._packed_slots.deferred_layout = None
        return True

    def prefill(self, *args, **kwargs):
        events.append("prefill")
        return result

    owner.flush_packed_decode_state = MethodType(flush, owner)
    owner._prefill_batch_native_impl = MethodType(prefill, owner)
    owner._release_int8_prefill_oracle_buffers = MethodType(
        lambda self: None, owner
    )

    observed = owner.prefill_batch_native([[1]], sessions=(owner,), stream=9)

    assert observed is result
    assert events == ["invalidate", ("flush", 9), "prefill"]


def test_prefill_scratch_allocate_is_atomic_on_failure(monkeypatch) -> None:
    """A mid-allocation malloc failure must free every earlier buffer."""

    next_ptr = 0x100000
    live: dict[int, int] = {}

    def fake_malloc(nbytes: int, *, runtime):
        nonlocal next_ptr
        from hipengine.core.memory import DeviceBuffer

        if len(live) == 4:
            raise MemoryError("injected allocation failure")
        ptr = next_ptr
        next_ptr += max(8, int(nbytes) + 8)
        buffer = DeviceBuffer(ptr=ptr, nbytes=int(nbytes))
        live[ptr] = int(nbytes)
        return buffer

    freed: list[int] = []

    def fake_free(buffer, *, runtime):
        if int(buffer.ptr) in live:
            freed.append(int(buffer.ptr))

    monkeypatch.setattr(gguf_runner, "malloc", fake_malloc)
    monkeypatch.setattr(gguf_runner, "free", fake_free)
    cfg = SimpleNamespace(
        expert_used_count=2,
        is_moe=True,
        expert_count=4,
        expert_shared_feed_forward_length=8,
        ssm_inner_size=6,
        ssm_conv_kernel=4,
        ssm_group_count=2,
        ssm_time_step_rank=2,
        ssm_state_size=3,
        head_count_kv=2,
        key_length=4,
        rope_dimension_count=4,
        rope_freq_base=10000.0,
        head_count=4,
    )
    runner = SimpleNamespace(
        hidden_size=8,
        q_width=16,
        kv_width=8,
        ffn_size=12,
        linear_qkv_width=10,
        ssm_value_dim=2,
        backend="hip_gfx1151",
        weights=SimpleNamespace(config=cfg),
    )

    with pytest.raises(MemoryError):
        gguf_runner._GGUFFullAttentionPrefillScratch.allocate(
            runner,
            rows=6,
            capacity=1024,
            allocate_kv_cache=False,
            segments=4,
            runtime=SimpleNamespace(),
        )

    leaked = [ptr for ptr in live if ptr not in freed]
    assert leaked == [], f"{len(leaked)} buffer(s) leaked by partial allocation failure"


def _shared_view_of(owner: gguf_runner.Qwen35GGUFResidentSession) -> (
    gguf_runner.Qwen35GGUFResidentSession
):
    """A slot view: same workspace objects, different session identity."""

    view = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    view.use_iq_dense_mmq = False
    view._resident_batch_owner = owner
    view._packed_ar_attention_workspace = owner._packed_ar_attention_workspace
    view._packed_verify_scratch = owner._packed_verify_scratch
    view._packed_verify_state = owner._packed_verify_state
    return view


def test_packed_workspace_nbytes_counts_split_growth_owners(monkeypatch) -> None:
    """The split-growth buffers are freed with the workspace, so they count."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()
    owner._ensure_packed_verify_workspace(
        slot_count=2, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    scratch = owner._packed_verify_scratch
    if scratch is None:
        pytest.skip("workspace allocation is not available on this host")
    # The recorder fakes the state/scratch as SimpleNamespaces; give them the
    # buffer tuples the accounting walks.
    owner._packed_verify_state.buffers = (
        gguf_runner.DeviceBuffer(ptr=0xA0000, nbytes=1024),
    )
    scratch.buffers = (gguf_runner.DeviceBuffer(ptr=0xB0000, nbytes=512),)
    before = owner.packed_workspace_nbytes()
    growth = tuple(
        gguf_runner.DeviceBuffer(ptr=0xBEEF000 + index, nbytes=256)
        for index in range(2)
    )
    object.__setattr__(scratch, "full_attn_split_growth_buffers", growth)
    try:
        after = owner.packed_workspace_nbytes()
    finally:
        object.__setattr__(scratch, "full_attn_split_growth_buffers", ())
    assert after == before + 512


def test_packed_workspace_owner_bytes_dedupes_shared_views(monkeypatch) -> None:
    """Owner-deduplicated bytes: views of one workspace report it once."""

    from hipengine.generation.qwen35_gguf import (
        packed_workspace_owner_inventory,
    )

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()
    owner._ensure_packed_verify_workspace(
        slot_count=2, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    if owner._packed_verify_scratch is None:
        pytest.skip("workspace allocation is not available on this host")
    owner._packed_verify_state.buffers = (
        gguf_runner.DeviceBuffer(ptr=0xA0000, nbytes=1024),
    )
    owner._packed_verify_scratch.buffers = (
        gguf_runner.DeviceBuffer(ptr=0xB0000, nbytes=512),
    )
    single = owner.packed_workspace_nbytes()
    assert single > 0

    views = tuple(_shared_view_of(owner) for _ in range(3))
    unique_bytes, contributing_sessions = packed_workspace_owner_inventory(
        (owner, *views)
    )
    assert unique_bytes == single
    assert contributing_sessions == 4
    # The per-session sum that the old counter used inflates by the view count.
    assert sum(view.packed_workspace_nbytes() for view in views) == 3 * single


def test_packed_workspace_owner_inventory_independent_allocations(monkeypatch) -> None:
    """Independent workspaces on distinct sessions still sum."""

    from hipengine.generation.qwen35_gguf import (
        packed_workspace_owner_inventory,
    )

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    first = _make_owner(recorder)
    second = _make_owner(recorder)
    runtime = SimpleNamespace()
    first._ensure_packed_verify_workspace(
        slot_count=2, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    second._ensure_packed_verify_workspace(
        slot_count=2, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    if first._packed_verify_scratch is None or second._packed_verify_scratch is None:
        pytest.skip("workspace allocation is not available on this host")
    first._packed_verify_state.buffers = (
        gguf_runner.DeviceBuffer(ptr=0xA0000, nbytes=1024),
    )
    first._packed_verify_scratch.buffers = (
        gguf_runner.DeviceBuffer(ptr=0xB0000, nbytes=512),
    )
    second._packed_verify_state.buffers = (
        gguf_runner.DeviceBuffer(ptr=0xC0000, nbytes=1024),
    )
    second._packed_verify_scratch.buffers = (
        gguf_runner.DeviceBuffer(ptr=0xD0000, nbytes=512),
    )
    expected = first.packed_workspace_nbytes() + second.packed_workspace_nbytes()
    unique_bytes, contributing = packed_workspace_owner_inventory((first, second))
    assert unique_bytes == expected
    assert contributing == 2


def test_prefill_transient_inventory_reports_owners_and_modes() -> None:
    """Oracle/hidden owners and actual-vs-legacy executor mode, deduped."""

    from hipengine.generation.qwen35_gguf import prefill_transient_owner_inventory

    owner = _make_owner(_AllocRecorder.__new__(_AllocRecorder))
    owner._int8_prefill_oracle_buffers = {
        3: (gguf_runner.DeviceBuffer(ptr=0x1000, nbytes=2048),
            gguf_runner.DeviceBuffer(ptr=0x2000, nbytes=2048)),
        5: (gguf_runner.DeviceBuffer(ptr=0x3000, nbytes=2048),
            gguf_runner.DeviceBuffer(ptr=0x4000, nbytes=2048)),
    }
    owner._int8_prefill_oracle_capacity_positions = lambda: 65_536
    owner._int8_prefill_lifetime_plan = SimpleNamespace(mode="layer_outer_shared_oracle")
    owner.last_packed_prefill_plan = {"route": "slot_fair_bounded_rounds", "chunk_count": 2}
    owner._int8_prefill_oracle_per_layer = True
    owner._prefill_hidden_a = gguf_runner.DeviceBuffer(ptr=0x5000, nbytes=4096)
    owner._prefill_hidden_b = gguf_runner.DeviceBuffer(ptr=0x6000, nbytes=4096)
    owner._prefill_token_buf = None
    owner._bulk_prefill_scratch = None

    view = _shared_view_of(owner)
    view._int8_prefill_oracle_buffers = {}
    view._int8_prefill_oracle_capacity_positions = lambda: 65_536
    view._int8_prefill_lifetime_plan = None
    view.last_packed_prefill_plan = {}
    view._int8_prefill_oracle_per_layer = False
    view._prefill_hidden_a = owner._prefill_hidden_a
    view._prefill_hidden_b = None
    view._prefill_token_buf = None
    view._bulk_prefill_scratch = None

    report = prefill_transient_owner_inventory((owner, view))
    # Two per-layer oracle pairs, counted once despite the view.
    assert report["oracle_owner_bytes"] == 4 * 2048
    assert report["oracle_owner_count_total"] == 2
    assert report["oracle_capacity_positions"] == [65_536, 65_536]
    # The hidden plane is shared with the view and counted once.
    assert report["hidden_and_bulk_owner_bytes"] == 2 * 4096
    # The legacy plan and the actual executor disagree, and both are visible.
    assert report["int8_prefill_lifetime_plan_modes"] == [
        "layer_outer_shared_oracle", "None",
    ]
    assert report["last_packed_executor_routes"] == [
        "slot_fair_bounded_rounds", "None",
    ]
    assert report["oracle_per_layer_flags"] == [True, False]
    # A closed/partial session has no live KV layout. The scrape reports that
    # as unknown (exported as "none") instead of raising out of the telemetry
    # path, which is what broke this test when the field was first added.
    assert report["kv_attention_sources"] == [None, None]


def test_slot_local_prefill_leases_no_packed_kv_planes(monkeypatch) -> None:
    """P4: slot-local packed prefill must not pin the pool KV plane lease.

    The packed KV planes are read only by non-slot-local packed attention,
    packed batch decode, and the MTP verifier - all of which pass
    require_kv_planes=True. A slot-local prefill resolves the route before
    the workspace ensure, so it can represent the absence of a packed KV
    consumer in the resolved workspace plan (roadmap F2) instead of pinning
    a second full-context reservation.
    """

    from hipengine.runtime.qwen35_gguf_runner import (
        _GGUFPackedTargetState,
        _rebind_packed_verify_layout_pages,
    )

    state = object.__new__(_GGUFPackedTargetState)
    state.__dict__.update(
        slot_count=1,
        max_sequence_length=4096,
        block_size=256,
        blocks_per_slot=16,
        total_positions=4096,
        kv_layout=SimpleNamespace(
            layer_storage_dtypes=(None, "int8_per_token_head"),
            bf16_mirror_layer_indices=(),
        ),
        layer_conv_states=(SimpleNamespace(ptr=1, nbytes=8), None),
        layer_recurrent_states=(SimpleNamespace(ptr=2, nbytes=8), None),
        full_key_caches=(None, None),
        full_value_caches=(None, None),
        full_bf16_mirror_key_caches=(None, None),
        full_bf16_mirror_value_caches=(None, None),
        full_k_scale_caches=(None, None),
        full_v_scale_caches=(None, None),
        full_kv_scale_metadata=(None, None),
        buffers=(),
        page_ids=(),
        kv_backing_kind="unleased",
    )
    # post_init accepts the unleased kind.
    _GGUFPackedTargetState.__post_init__(state)

    # Fail closed: an unleased state cannot serve packed-scratch attention.
    with pytest.raises(ValueError, match="no packed full-attention KV cache"):
        state.full_cache(1)
    # The linear state slots are present and unaffected.
    assert state.linear_state_pair(0) == (
        state.layer_conv_states[0],
        state.layer_recurrent_states[0],
    )
    # The layout rebind is the identity binding: slot-local execution never
    # consumes the packed block table.
    layout = SimpleNamespace(
        slot_count=1,
        blocks_per_slot=16,
        cu_seqlens=(0, 4),
        active_mask=(True,),
        block_table=object(),
    )
    assert _rebind_packed_verify_layout_pages(layout, state) is layout

    # Non-int8 or plane-requiring routes must not produce unleased states:
    # the allocate flag only skips the lease for INT8 storage layouts.
    assert (
        _GGUFPackedTargetState.__dataclass_fields__["kv_backing_kind"].default
        == "private"
    )


def test_ensure_packed_workspace_upgrades_unleased_for_plane_consumers(
    monkeypatch,
) -> None:
    """A plane-requiring call reallocates an unleased state with planes."""

    real_ensure = gguf_runner.Qwen35GGUFResidentSession._ensure_packed_verify_workspace

    def fake_ensure(self, **kwargs):
        # Emulate the growth decision: an unleased state is not ready when
        # planes are required, and the allocate call then leases them.
        state = getattr(self, "_packed_verify_state", None)
        require = bool(kwargs.get("require_kv_planes", True))
        if (
            state is not None
            and require
            and getattr(state, "kv_backing_kind", "private") == "unleased"
        ):
            upgraded = SimpleNamespace(
                slot_count=state.slot_count,
                max_sequence_length=state.max_sequence_length,
                kv_backing_kind="pool_lease",
            )
            self._packed_verify_state = upgraded
            self._packed_verify_scratch = SimpleNamespace(
                rows=kwargs["rows"],
                max_positions=kwargs["max_sequence_length"],
                gdn_segment_capacity=kwargs["slot_count"],
            )
            return upgraded, self._packed_verify_scratch
        return real_ensure(self, **kwargs)

    owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    owner.use_iq_dense_mmq = False
    owner._packed_verify_state = SimpleNamespace(
        slot_count=1,
        max_sequence_length=4096,
        kv_backing_kind="unleased",
    )
    owner._packed_verify_scratch = SimpleNamespace(
        rows=8, max_positions=4096, gdn_segment_capacity=1
    )
    owner._invalidate_live_packed_decode_graphs = lambda: None
    owner._free_packed_verify_workspace = lambda **kwargs: None
    owner._packed_verify_union_geometry = lambda **kwargs: (1, 8, 4096, 1)
    owner._workspace_kv_pool = object()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            gguf_runner.Qwen35GGUFResidentSession,
            "_ensure_packed_verify_workspace",
            fake_ensure,
        )
        runtime = SimpleNamespace()
        state, scratch = owner._ensure_packed_verify_workspace(
            slot_count=1,
            rows=8,
            max_sequence_length=4096,
            runtime=runtime,
            require_kv_planes=True, continues=None,
        )
    assert state.kv_backing_kind == "pool_lease"


# ---------------------------------------------------------------------------
# P4 allocator: real allocate + real upgrade, only device operations mocked
# (reviewer corrective unit, 2026-09-10)
# ---------------------------------------------------------------------------


def _allocator_fake_runner():
    """Minimal runner satisfying _GGUFPackedTargetState.allocate's reads."""

    cfg = SimpleNamespace(
        layer_types=("linear_attention", "full_attention", "linear_attention", "full_attention"),
        ssm_time_step_rank=48,
        ssm_state_size=128,
        ssm_value_dim=128,
        ssm_conv_kernel=4,
        ssm_inner_size=6144,
        ssm_group_count=16,
        is_moe=False,
        expert_count=0,
        expert_used_count=0,
        expert_shared_feed_forward_length=0,
        head_count_kv=4,
        key_length=256,
        value_length=256,
        full_attention_interval=2,
        head_count=24,
        rope_dimension_count=64,
        rope_freq_base=10_000_000.0,
        feed_forward_length=17408,
    )
    return SimpleNamespace(
        backend="hip_gfx1100",
        hidden_size=5120,
        q_width=6144,
        kv_width=1024,
        ffn_size=17408,
        vocab_size=248320,
        linear_qkv_width=10240,
        ssm_value_dim=128,
        fp16_recurrent_state=False,
        weights=SimpleNamespace(config=cfg),
    )


def _int8_kv_layout() -> "gguf_runner.Qwen35GGUFKVChunkLayout":
    return gguf_runner.Qwen35GGUFKVChunkLayout(
        storage_dtype=gguf_runner.DType.INT8_PER_TOKEN_HEAD,
        storage_layout="uniform",
        scale_dtype=gguf_runner.DType.FP32,
        scale_granularity="per_token_head",
        int8_kv_value_bf16=False,
        layer_storage_dtypes=(
            None,
            gguf_runner.DType.INT8_PER_TOKEN_HEAD,
            None,
            gguf_runner.DType.INT8_PER_TOKEN_HEAD,
        ),
    )


def _fake_kv_pool(layout, pages):
    full = tuple(SimpleNamespace(ptr=0x2000 + i, nbytes=4096) for i in range(4))
    backing = SimpleNamespace(
        layout=layout,
        full_key_caches=full,
        full_value_caches=full,
        full_bf16_mirror_key_caches=(None,) * 4,
        full_bf16_mirror_value_caches=(None,) * 4,
        full_k_scale_caches=full,
        full_v_scale_caches=full,
        full_kv_scale_metadata=full,
        buffers=(),
    )
    return SimpleNamespace(
        workspace_pages=lambda key: tuple(pages),
        reserve_private_workspace=lambda nbytes: object(),
        release_private_workspace=lambda token: None,
        backing=backing,
    )


def test_real_allocate_unleased_makes_zero_private_allocations(
    monkeypatch,
) -> None:
    """The unleased branch must be terminal: no private KV chunk, ever."""

    from hipengine.runtime.qwen35_gguf_runner import _GGUFPackedTargetState

    _install_fake_device(monkeypatch)
    private_calls: list[int] = []

    def fake_private_chunk(*args, **kwargs):
        private_calls.append(1)
        raise AssertionError("unleased allocate must not touch the private KV chunk allocator")

    monkeypatch.setattr(
        gguf_runner, "_allocate_qwen35_gguf_kv_chunk", fake_private_chunk
    )
    runtime = SimpleNamespace(memset=lambda ptr, value, nbytes: None)

    state = _GGUFPackedTargetState.allocate(
        _allocator_fake_runner(),
        slot_count=1,
        max_sequence_length=1024,
        runtime=runtime,
        kv_layout=_int8_kv_layout(),
        kv_pool=_fake_kv_pool(_int8_kv_layout(), pages=(0, 1, 2, 3)),
        lease_kv_planes=False,
    )
    assert private_calls == []
    assert state.kv_backing_kind == "unleased"
    # page_ids keep the class invariant's derived identity mapping (never
    # consumed on the unleased route: the layout rebind early-returns and
    # full_cache fails closed).
    assert state.page_ids == (0, 1, 2, 3)
    # Layer-indexed geometry: full-length tuples, None at LINEAR positions.
    assert len(state.full_key_caches) == 4
    assert state.full_key_caches[0] is None and state.full_key_caches[2] is None
    with pytest.raises(ValueError, match="no packed full-attention KV cache"):
        state.full_cache(1)
    with pytest.raises(ValueError, match="no packed full-attention KV cache"):
        state.full_cache(3)
    # Only the conv/recurrent state buffers are owned.
    assert len(state.buffers) == 4  # two LINEAR layers x (conv, recurrent)


def test_real_allocate_leased_uses_the_pool_planes(monkeypatch) -> None:
    from hipengine.runtime.qwen35_gguf_runner import _GGUFPackedTargetState

    _install_fake_device(monkeypatch)
    monkeypatch.setattr(
        gguf_runner,
        "_allocate_qwen35_gguf_kv_chunk",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("leased allocate must not use the private allocator")
        ),
    )
    runtime = SimpleNamespace(memset=lambda ptr, value, nbytes: None)
    layout = _int8_kv_layout()
    pool = _fake_kv_pool(layout, pages=(7, 8, 9, 10))

    state = _GGUFPackedTargetState.allocate(
        _allocator_fake_runner(),
        slot_count=1,
        max_sequence_length=1024,
        runtime=runtime,
        kv_layout=layout,
        kv_pool=pool,
        lease_kv_planes=True,
    )
    assert state.kv_backing_kind == "pool_lease"
    assert state.page_ids == (7, 8, 9, 10)
    # The caches are the arena planes, layer-indexed.
    assert state.full_key_caches[1] is pool.backing.full_key_caches[1]


def test_real_ensure_upgrades_unleased_for_plane_consumers(monkeypatch) -> None:
    """The REAL ensure growth path upgrades an unleased state with planes."""

    from hipengine.runtime.qwen35_gguf_runner import _GGUFPackedTargetState

    _install_fake_device(monkeypatch)
    monkeypatch.setattr(
        gguf_runner,
        "_allocate_qwen35_gguf_kv_chunk",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("upgrade must lease pool planes, not allocate privately")
        ),
    )
    layout = _int8_kv_layout()
    pool = _fake_kv_pool(layout, pages=(0, 1, 2, 3))

    owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    owner.use_iq_dense_mmq = False
    owner.__dict__.update(
        runner=_allocator_fake_runner(),
        runtime=SimpleNamespace(memset=lambda ptr, value, nbytes: None),
        _packed_verify_state=None,
        _packed_verify_scratch=None,
        _workspace_kv_pool=pool,
        # Pin the device KV layout so the ensure path uses this exact
        # layout object (the fake pool's backing carries it).
        _device_kv_layout=layout,
        _invalidate_live_packed_decode_graphs=lambda: None,
    )
    owner.scratch = SimpleNamespace(max_positions=1024)

    def fake_free(**kwargs):
        # Mirror the real free: clear the cached state so the growth path
        # reallocates instead of returning the stale object.
        owner._packed_verify_state = None
        owner._packed_verify_scratch = None

    owner._free_packed_verify_workspace = fake_free
    runtime_arg = owner.runtime

    def union_geometry(**kwargs):
        return (kwargs["slot_count"], kwargs["rows"], kwargs["max_sequence_length"], kwargs["slot_count"])

    owner._packed_verify_union_geometry = union_geometry

    state, _ = owner._ensure_packed_verify_workspace(
        slot_count=1,
        rows=8,
        max_sequence_length=1024,
        runtime=runtime_arg,
        require_kv_planes=False, continues=None,
    )
    assert state.kv_backing_kind == "unleased"

    upgraded, _ = owner._ensure_packed_verify_workspace(
        slot_count=1,
        rows=8,
        max_sequence_length=1024,
        runtime=runtime_arg,
        require_kv_planes=True, continues=None,
    )
    assert upgraded.kv_backing_kind == "pool_lease"
    assert upgraded.page_ids == (0, 1, 2, 3)
    assert upgraded.full_key_caches[1] is pool.backing.full_key_caches[1]


# ---------------------------------------------------------------------------
# Workspace lease sizing vs the union geometry (2026-09-17)
#
# The lease is taken once at pool creation, before any packed layout exists,
# while the workspace is allocated for the union geometry - which unions the
# realized layout slots with the serving capacity. A one-slot lease therefore
# went short on the first packed prefill: 32 leased pages against a 4-slot x
# 9-page workspace at an 8192-token session, and 4 against 16 at 1024, where
# it failed during startup warmup.
# ---------------------------------------------------------------------------


def test_packed_verify_lease_slot_ceiling_mirrors_union_capacity() -> None:
    """The lease slot term must match the union geometry's capacity term."""

    ceiling = gguf_runner.packed_verify_lease_slot_ceiling

    assert ceiling(None) == gguf_runner._PACKED_VERIFY_DEFAULT_SLOT_CAPACITY
    assert ceiling("not-a-number") == gguf_runner._PACKED_VERIFY_DEFAULT_SLOT_CAPACITY
    assert ceiling(0) == 1
    assert ceiling(1) == 1
    assert ceiling(9) == 9


def test_union_geometry_never_exceeds_the_lease_slot_ceiling() -> None:
    """A single-slot request still packs the full serving capacity."""

    owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    owner.max_batch_size = 4
    owner._packed_verify_state = None
    owner._packed_verify_scratch = None
    owner._packed_verify_prefill_row_cap = lambda: 8

    union_slots, _rows, _max_seq, _segments = owner._packed_verify_union_geometry(
        slot_count=1,
        rows=8,
        max_sequence_length=1024,
    )

    # A one-slot request opens the full capacity, so a lease sized for one
    # slot cannot cover the workspace the allocation asks for.
    assert union_slots == 4
    assert union_slots == gguf_runner.packed_verify_lease_slot_ceiling(4)
    assert union_slots > 1


def test_long_context_union_sizes_kv_slots_to_live_demand() -> None:
    """Past the short-context floor the KV slot axis follows the live request.

    A C4 runner serving one long-context request must not open the four-slot
    resident capacity: the per-slot KV planes dominate the workspace, so idle
    scheduler capacity only multiplies the allocation.
    """

    owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    owner.max_batch_size = 4
    owner._packed_verify_state = None
    owner._packed_verify_scratch = None
    owner._packed_verify_prefill_row_cap = lambda: 8

    union_slots, _rows, union_max_seq, union_segments = (
        owner._packed_verify_union_geometry(
            slot_count=1,
            rows=8,
            max_sequence_length=12544,
        )
    )
    assert union_slots == 1
    assert union_max_seq == 12544
    # The GDN scratch keeps the capacity floor; it is cheap and must stay
    # wide enough for any concurrent slot.
    assert union_segments == 4


def test_wide_short_state_does_not_bloat_a_narrow_long_request(monkeypatch) -> None:
    """A wide short-context shape must not carry into a narrow long request."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()

    # A short-context round opens the full C4 capacity floor.
    owner._ensure_packed_verify_workspace(
        slot_count=4, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    assert int(recorder.state_allocations[0].slot_count) == 4

    # The long-context round that forces a resize must size to one live slot,
    # not retain the four-slot short-context width (a 4x KV bloat).
    state, _scratch = owner._ensure_packed_verify_workspace(
        slot_count=1, rows=8, max_sequence_length=12544, runtime=runtime, continues=None
    )
    assert len(recorder.state_allocations) == 2
    assert int(state.slot_count) == 1
    assert int(state.max_sequence_length) == 12544


def test_long_narrow_state_is_reused_by_smaller_shapes(monkeypatch) -> None:
    """A later smaller request reuses the long narrow workspace."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()

    long_state, long_scratch = owner._ensure_packed_verify_workspace(
        slot_count=1, rows=8, max_sequence_length=12544, runtime=runtime, continues=None
    )
    reused_state, reused_scratch = owner._ensure_packed_verify_workspace(
        slot_count=1, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    assert reused_state is long_state
    assert reused_scratch is long_scratch
    assert len(recorder.state_allocations) == 1
    assert len(recorder.scratch_allocations) == 1


def test_wide_to_narrow_long_resize_is_lifecycle_safe(monkeypatch) -> None:
    """Shrinking to demand still invalidates graphs and scatters state first."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()
    events: list[str] = []

    owner._ensure_packed_verify_workspace(
        slot_count=4, rows=4, max_sequence_length=1024, runtime=runtime, continues=None
    )
    graph = SimpleNamespace(closed=False)
    graph.close = lambda: (events.append("graph-close"), setattr(graph, "closed", True))
    owner._graph_lifetime().register(graph)
    owner._packed_slots.deferred_layout = object()

    def fake_flush(self, *, stream=0):
        events.append("flush")
        self._packed_slots.deferred_layout = None
        return True

    owner.flush_packed_decode_state = MethodType(fake_flush, owner)
    real_free = owner._free_packed_verify_workspace

    def recording_free(self, *, runtime):
        events.append("free")
        real_free(runtime=runtime)

    owner._free_packed_verify_workspace = MethodType(recording_free, owner)

    state, _scratch = owner._ensure_packed_verify_workspace(
        slot_count=1, rows=8, max_sequence_length=12544, runtime=runtime, continues=None
    )

    assert events == ["graph-close", "flush", "free"]
    assert graph.closed is True
    assert int(state.slot_count) == 1


def test_lease_pages_helper_covers_every_capacity_bounded_geometry() -> None:
    """The eager floor is bounded; larger union geometry uses private backing."""

    for capacity in (1, 2, 4, 8):
        for max_positions in (256, 512, 1024, 2048, 8192):
            leased = gguf_runner.packed_verify_workspace_lease_pages(
                capacity, max_positions
            )

            owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
            owner.max_batch_size = capacity
            owner._packed_verify_state = None
            owner._packed_verify_scratch = None
            owner._packed_verify_prefill_row_cap = lambda: 8

            # The loop cannot request more slots than its own capacity; an MTP
            # verify group that packs wider is the documented exception and is
            # covered by the degradation test below, not by the lease.
            for slot_count in range(1, capacity + 1):
                union_slots, _rows, union_max_seq, _segments = (
                    owner._packed_verify_union_geometry(
                        slot_count=slot_count,
                        rows=8,
                        max_sequence_length=max_positions,
                    )
                )
                needed = union_slots * ((union_max_seq + 255) // 256)
                # The eager lease is bounded at the short-context floor and
                # never scales with the admitted context.
                assert leased == capacity * 4
                # Within the short-context floor the eager floor covers the
                # union geometry. Past it, the union sizes the KV slot axis to
                # the live request and any excess is backed by private KV, so
                # no upper bound on `needed` is asserted here.
                if max_positions <= 1024:
                    assert needed <= leased


def test_lease_pages_helper_applies_the_context_floor_and_capacity_term() -> None:
    """Both terms are load-bearing and neither silently disappears."""

    # 1024-token per-slot floor: a short request context does not shrink below it.
    assert gguf_runner.packed_verify_workspace_lease_pages(1, 256) == 4
    assert gguf_runner.packed_verify_workspace_lease_pages(1, 1024) == 4
    # Longer admission ceilings do not increase eager reservation.
    assert gguf_runner.packed_verify_workspace_lease_pages(1, 2048) == 4
    # Capacity scales slots.
    assert gguf_runner.packed_verify_workspace_lease_pages(4, 2048) == 16
    # An unusable capacity falls back to the historical floor rather than 0.
    assert gguf_runner.packed_verify_workspace_lease_pages(None, 1024) == (
        gguf_runner._PACKED_VERIFY_DEFAULT_SLOT_CAPACITY * 4
    )


def test_short_lease_degrades_to_private_instead_of_failing_closed(
    monkeypatch,
) -> None:
    """A lease too small for the request must not wedge serving.

    The lease is sized once at pool creation from the caps known then, but
    `_packed_verify_union_geometry` lets a caller pack more slots than the
    serving capacity (an MTP verify group does exactly this at C1). That used
    to raise from `allocate`, turning a legitimate geometry into a hard prefill
    failure. The private branch allocates the identical geometry, so the lease
    is a fast path and never a correctness dependency.
    """

    from hipengine.runtime.qwen35_gguf_runner import _GGUFPackedTargetState

    _install_fake_device(monkeypatch)
    private_calls: list[dict] = []
    real_chunk = gguf_runner._allocate_qwen35_gguf_kv_chunk

    def recording_chunk(*args, **kwargs):
        private_calls.append(dict(kwargs))
        return real_chunk(*args, **kwargs)

    monkeypatch.setattr(
        gguf_runner, "_allocate_qwen35_gguf_kv_chunk", recording_chunk
    )
    runtime = SimpleNamespace(memset=lambda ptr, value, nbytes: None)
    layout = _int8_kv_layout()
    # 1 slot x 1024 positions needs 4 pages; the lease holds 2.
    pool = _fake_kv_pool(layout, pages=(0, 1))
    runner = _allocator_fake_runner()

    state = _GGUFPackedTargetState.allocate(
        runner,
        slot_count=1,
        max_sequence_length=1024,
        runtime=runtime,
        kv_layout=layout,
        kv_pool=pool,
        lease_kv_planes=True,
    )

    assert state.kv_backing_kind == "private"
    assert len(private_calls) == 1
    assert private_calls[0]["pages"] == 4
    # The shortfall is recorded, not silently swallowed: chronic under-leasing
    # is a perf defect that must stay visible.
    shortfalls = getattr(runner, "_packed_workspace_lease_shortfalls", [])
    assert len(shortfalls) == 1
    assert shortfalls[0]["leased_pages"] == 2
    assert shortfalls[0]["needed_pages"] == 4


def test_short_lease_grows_from_idle_arena_pages_before_going_private(
    monkeypatch,
) -> None:
    """Outgrowing the eager lease leases idle arena pages, not a private copy.

    On a 24 GB card the pool already holds committed pages for the declared
    context; four concurrent short requests used to allocate a second private
    KV chunk for batched decode and were refused by the admission budget.
    """

    from hipengine.runtime.qwen35_gguf_runner import _GGUFPackedTargetState

    _install_fake_device(monkeypatch)
    monkeypatch.setattr(
        gguf_runner,
        "_allocate_qwen35_gguf_kv_chunk",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("growth from the arena must not fall back to private")
        ),
    )
    runtime = SimpleNamespace(memset=lambda ptr, value, nbytes: None)
    layout = _int8_kv_layout()
    pool = _fake_kv_pool(layout, pages=(0, 1))
    leased: dict[str, int] = {}
    released: list[str] = []

    def lease_workspace(key, pages):
        leased[key] = int(pages)
        return tuple(range(10, 10 + int(pages)))

    pool.lease_workspace = lease_workspace
    pool.release_workspace = lambda key: released.append(key) or ()
    runner = _allocator_fake_runner()

    state = _GGUFPackedTargetState.allocate(
        runner,
        slot_count=1,
        max_sequence_length=1024,
        runtime=runtime,
        kv_layout=layout,
        kv_pool=pool,
        lease_kv_planes=True,
    )

    assert state.kv_backing_kind == "pool_lease"
    assert state.page_ids == (0, 1, 10, 11)
    assert list(leased.values()) == [2]
    assert state.growth_lease_key in leased
    assert state.growth_lease_pool is pool
    assert released == []


def test_refused_growth_lease_still_degrades_to_private(monkeypatch) -> None:
    from hipengine.runtime.qwen35_gguf_runner import _GGUFPackedTargetState

    _install_fake_device(monkeypatch)
    runtime = SimpleNamespace(memset=lambda ptr, value, nbytes: None)
    layout = _int8_kv_layout()
    pool = _fake_kv_pool(layout, pages=(0, 1))

    def refuse(key, pages):
        raise MemoryError("pool is full")

    pool.lease_workspace = refuse
    state = _GGUFPackedTargetState.allocate(
        _allocator_fake_runner(),
        slot_count=1,
        max_sequence_length=1024,
        runtime=runtime,
        kv_layout=layout,
        kv_pool=pool,
        lease_kv_planes=True,
    )
    assert state.kv_backing_kind == "private"
    assert state.growth_lease_key is None


def test_sufficient_lease_still_prefers_the_arena(monkeypatch) -> None:
    """The degradation path must not cost the arena win in the normal case."""

    from hipengine.runtime.qwen35_gguf_runner import _GGUFPackedTargetState

    _install_fake_device(monkeypatch)
    monkeypatch.setattr(
        gguf_runner,
        "_allocate_qwen35_gguf_kv_chunk",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("a sufficient lease must not fall back to private")
        ),
    )
    runtime = SimpleNamespace(memset=lambda ptr, value, nbytes: None)
    layout = _int8_kv_layout()
    runner = _allocator_fake_runner()

    state = _GGUFPackedTargetState.allocate(
        runner,
        slot_count=1,
        max_sequence_length=1024,
        runtime=runtime,
        kv_layout=layout,
        kv_pool=_fake_kv_pool(layout, pages=(4, 5, 6, 7)),
        lease_kv_planes=True,
    )

    assert state.kv_backing_kind == "pool_lease"
    assert getattr(runner, "_packed_workspace_lease_shortfalls", []) == []


def test_pool_pressure_callbacks_tolerate_a_session_without_a_batch_owner() -> None:
    """A pool-owning session has no ``_resident_batch_owner`` and still invalidates.

    The attribute is only ever assigned onto the per-slot views a resident batch
    owner creates. A session that owns its own device KV pool never has it, and
    that session is the graph owner: the capacity-1 resident batch owner holds
    the leased packed workspace and its replay graphs while ``_resident_batch_owner``
    stays unset on it. The pool's grow/shrink callbacks used to guard on the
    attribute and skip the call for exactly that session, leaving replay graphs
    live across a grow or shrink that frees the per-plane pointer tables they
    captured. They also raised ``AttributeError`` before the guard existed, so
    both the raise and the silent skip are pinned here. The callback wiring that
    now calls this method is pinned by
    ``test_pool_growth_closes_a_self_owning_session_graphs`` in
    ``test_unit_gguf_global_pool_growth.py``.
    """

    session = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    assert not hasattr(session, "_resident_batch_owner")

    # Pressure never reads ``_resident_batch_owner``: it resolves the published
    # prefix-cache owner instead (see the published-owner contract below).
    assert session._on_device_kv_pool_pressure(8) is None

    # A session with nothing bound closes nothing and must not raise.
    assert session._invalidate_live_packed_decode_graphs() == 0

    # The self-owning case is the regression: the callback must close its own
    # graphs rather than treat the missing attribute as "nothing to do".
    closed: list[str] = []
    session._graph_lifetime().register(
        SimpleNamespace(closed=False, close=lambda: closed.append("packed")),
    )
    session._graph_lifetime().pin(
        SimpleNamespace(closed=False, close=lambda: closed.append("device")),
        allocation=SimpleNamespace(block_ids=(1,)),
        pool=SimpleNamespace(pin=lambda _ids: None, unpin=lambda _ids: None),
    )
    assert session._invalidate_live_packed_decode_graphs() == 2
    assert closed == ["packed", "device"]

    # With an owner attached a view still delegates, and closes exactly once.
    delegated: list[str] = []
    session._resident_batch_owner = SimpleNamespace(
        _invalidate_live_packed_decode_graphs=lambda: (
            delegated.append("invalidate") or 1
        ),
    )
    session._invalidate_live_packed_decode_graphs()
    assert delegated == ["invalidate"]
    assert closed == ["packed", "device"]


def test_pool_pressure_reclaims_through_the_published_prefix_cache_owner() -> None:
    """Pool pressure must reach the owner of the retained prefix snapshots.

    The device KV pool is created by a resident session, but the retained
    snapshots that pressure may reclaim live on the generation runner that owns
    the session. ``_resident_batch_owner`` cannot serve that callback: on a
    session it names the *session* holding shared session-level resources, and a
    session has no prefix cache. Resolving the handler through it raised
    ``AttributeError`` the first time a request needed more pages than the pool
    floor held, and a fatal execution failure closes the engine for every later
    request.
    """

    session = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    # A session-shaped batch owner owns shared buffers, not the prefix cache.
    session._resident_batch_owner = SimpleNamespace(
        _invalidate_live_packed_decode_graphs=lambda: None,
    )
    assert session._on_device_kv_pool_pressure(8) is None

    calls: list[int] = []
    session._kv_pool_pressure_owner = SimpleNamespace(
        evict_prefix_cache_for_pressure=lambda required: calls.append(required) or 4,
    )
    assert session._on_device_kv_pool_pressure(8) == 4
    assert calls == [8]


def test_bound_blocks_validate_against_pool_capacity_after_growth() -> None:
    """A grown pool's pages must bind, not fail against the first chunk's count.

    The global pool grows by appending backing chunks while keeping page ids
    stable and reaching every page through its pointer tables. Validating an
    allocation against the first chunk's page count rejected any request whose
    pages landed past that chunk, which is what a retained-snapshot prefix-cache
    run hits the moment the pool grows.
    """

    validate = gguf_runner._validate_bound_blocks_against_capacity

    # Pages inside the first chunk, and pages past it, are both in range once
    # the bound is the pool capacity.
    validate((0, 1, 2), start_block_id=0, page_capacity=128)
    validate((126, 127, 200), start_block_id=0, page_capacity=256)

    with pytest.raises(ValueError, match="must contain pages"):
        validate((), start_block_id=0, page_capacity=128)
    with pytest.raises(ValueError, match="must be unique"):
        validate((3, 3), start_block_id=0, page_capacity=128)
    with pytest.raises(ValueError, match="outside its pool page range"):
        validate((0, 128), start_block_id=0, page_capacity=128)
    with pytest.raises(ValueError, match="outside its pool page range"):
        validate((1,), start_block_id=4, page_capacity=128)


@pytest.mark.parametrize("fail_at", [*range(1, 17), None, "budget"])
def test_private_workspace_budget_and_buffer_lifecycle(monkeypatch, fail_at):
    from dataclasses import replace

    from hipengine.kvcache.device_global import GlobalDeviceKVPool

    _install_fake_device(monkeypatch)
    runner = _allocator_fake_runner()

    layout = replace(_int8_kv_layout(), bf16_mirror_layer_indices=(1, 3))
    page_bytes = gguf_runner._qwen35_gguf_kv_page_bytes(runner.weights.config, layout)
    pool = GlobalDeviceKVPool(
        page_bytes=page_bytes, backend_fingerprint="test", generation=1,
        backing=SimpleNamespace(layout=layout),
        plane_page_pointers={"key": (100, 200)},
        pointer_table_pointers={"key": 300}, metadata_descriptor_pointer=400,
        close_storage=lambda: None, max_pages=2 if fail_at == "budget" else 20,
    )
    pool.lease_workspace("qwen35_gguf_packed_execution", 2)
    live = set()
    real_malloc = gguf_runner.malloc
    calls = 0

    def malloc(nbytes, **kwargs):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise MemoryError("injected allocation failure")
        buffer = real_malloc(nbytes, **kwargs)
        live.add(buffer.ptr)
        return buffer

    monkeypatch.setattr(gguf_runner, "malloc", malloc)
    monkeypatch.setattr(gguf_runner, "free", lambda buffer, **kwargs: live.remove(buffer.ptr))
    monkeypatch.setattr(gguf_kv, "malloc", malloc)
    monkeypatch.setattr(gguf_kv, "free", gguf_runner.free)

    def allocate():
        return gguf_runner._GGUFPackedTargetState.allocate(
            runner, slot_count=1, max_sequence_length=1024,
            runtime=SimpleNamespace(), kv_layout=layout, kv_pool=pool,
        )

    if fail_at is None:
        state = allocate()
        assert state.kv_backing_kind == "private"
        scratch_bytes = sum(
            int(buffer.nbytes)
            for buffer in (*state.layer_conv_states, *state.layer_recurrent_states)
            if buffer is not None
        )
        assert scratch_bytes > 0
        assert state.resident_charge_token is not None
        # Both resident consumers of this state are charged: its own scratch
        # buffers first, then the private KV payload.
        assert [item.name for item in pool.resident_consumers] == [
            "kv_arena",
            "packed_verify_scratch",
            "private_workspace",
        ]
        assert pool.private_workspace_bytes == 4 * page_bytes + scratch_bytes
        assert pool.accounted_bytes == 6 * page_bytes + scratch_bytes
        owner = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
        owner._packed_verify_state = state
        owner._packed_verify_scratch = None
        owner._free_packed_verify_workspace(runtime=SimpleNamespace())
        owner._free_packed_verify_workspace(runtime=SimpleNamespace())
    else:
        with pytest.raises(MemoryError, match="budget" if fail_at == "budget" else "injected"):
            allocate()
        if fail_at == "budget":
            # A two-page budget cannot hold the scratch buffers, and the scratch
            # is priced before they are allocated, so the refusal lands with
            # nothing allocated at all rather than after four buffers existed.
            assert calls == 0
    assert live == set()
    assert pool.private_workspace_bytes == 0
    pool.release_workspace("qwen35_gguf_packed_execution")
    pool.close()


def test_private_kv_payload_is_refused_by_name_once_the_scratch_fits(monkeypatch) -> None:
    """The KV-payload charge is still refused, by name, when the scratch fits.

    This is the same refusal the two-page case used to exercise; pricing the
    scratch first moved that case earlier, so the payload refusal needs a budget
    that holds the scratch and not the payload.
    """

    from dataclasses import replace

    from hipengine.kvcache.device_global import GlobalDeviceKVPool
    from hipengine.runtime.memory_admission import MemoryAdmissionRefused

    _install_fake_device(monkeypatch)
    runner = _allocator_fake_runner()
    layout = replace(_int8_kv_layout(), bf16_mirror_layer_indices=(1, 3))
    page_bytes = gguf_runner._qwen35_gguf_kv_page_bytes(runner.weights.config, layout)
    pool = GlobalDeviceKVPool(
        page_bytes=page_bytes, backend_fingerprint="test", generation=1,
        backing=SimpleNamespace(layout=layout),
        plane_page_pointers={"key": (100, 200)},
        pointer_table_pointers={"key": 300}, metadata_descriptor_pointer=400,
        close_storage=lambda: None, max_pages=5,
    )
    pool.lease_workspace("qwen35_gguf_packed_execution", 2)
    live = set()
    calls = 0
    real_malloc = gguf_runner.malloc

    def malloc(nbytes, **kwargs):
        nonlocal calls
        calls += 1
        buffer = real_malloc(nbytes, **kwargs)
        live.add(buffer.ptr)
        return buffer

    monkeypatch.setattr(gguf_runner, "malloc", malloc)
    monkeypatch.setattr(gguf_runner, "free", lambda buffer, **kwargs: live.remove(buffer.ptr))

    with pytest.raises(MemoryAdmissionRefused) as caught:
        gguf_runner._GGUFPackedTargetState.allocate(
            runner, slot_count=1, max_sequence_length=1024,
            runtime=SimpleNamespace(), kv_layout=layout, kv_pool=pool,
        )

    refusal = caught.value
    assert refusal.refused_consumer == "private_workspace"
    assert "private_workspace" in str(refusal)
    # The scratch charge fit, so its four buffers exist and are freed with it.
    assert calls == 4
    assert live == set()
    assert pool.private_workspace_bytes == 0
    pool.release_workspace("qwen35_gguf_packed_execution")
    pool.close()


def test_explicit_pool_budget_rejects_initial_overcommit_without_hip_query():
    session = object.__new__(gguf_runner.Qwen35GGUFResidentSession)
    session.defer_kv_allocation = True
    session.runner = _allocator_fake_runner()
    session.scratch = SimpleNamespace()
    session.runtime = SimpleNamespace()
    session._device_kv_layout = _int8_kv_layout()
    session.kv_pool_memory_budget_mib = 1
    with pytest.raises(MemoryError, match="budget"):
        session.create_global_device_kv_pool(page_capacity=20, generation=1)


def test_mtp_verify_width_packs_rows_inside_one_slot() -> None:
    """Candidate tokens are rows within each target request's slot."""

    layout = gguf_runner._build_gguf_packed_verify_layout(
        (
            gguf_runner._GGUFPackedVerifySlotBlock(
                input_token_ids=(11, 12, 13, 14),
                start_position=7,
            ),
        ),
        block_size=4,
    )
    assert layout.rows == 4
    assert layout.slot_count == 1
    assert layout.max_live_count == 11
    assert gguf_runner.packed_verify_lease_slot_ceiling(1) == layout.slot_count

    four_rows = gguf_runner._build_gguf_packed_verify_layout(
        tuple(
            gguf_runner._GGUFPackedVerifySlotBlock(
                input_token_ids=(11 + slot, 21 + slot, 31 + slot, 41 + slot),
                start_position=7,
            )
            for slot in range(4)
        ),
        block_size=4,
    )
    assert four_rows.rows == 16
    assert four_rows.slot_count == 4
    assert gguf_runner.packed_verify_lease_slot_ceiling(4) == four_rows.slot_count


def test_engine_close_releases_the_owner_workspace_before_the_pool(monkeypatch) -> None:
    """Engine close must free the packed workspace before closing the pool.

    The owner's packed workspace holds a private-workspace reservation in the
    pool, and ``GlobalDeviceKVPool.close`` refuses to close while one is held.
    The guarded release is what frees it, so a close that skips the release
    fails at the pool with "cannot close global device KV pool with private
    workspace" -- which is what an INT8 MTP server session hit on shutdown
    (the bench's own artifact write is what surfaced it, after every cell had
    already run). Reconfigure/resize already release the idle workspace first;
    close is pinned here to the same order.
    """

    from dataclasses import replace

    from hipengine.generation import qwen35_gguf as gguf_engine
    from hipengine.kvcache.device_global import GlobalDeviceKVPool

    _install_fake_device(monkeypatch)
    layout = replace(_int8_kv_layout(), bf16_mirror_layer_indices=(1, 3))
    page_bytes = gguf_runner._qwen35_gguf_kv_page_bytes(
        _allocator_fake_runner().weights.config, layout
    )
    pool = GlobalDeviceKVPool(
        page_bytes=page_bytes,
        backend_fingerprint="test",
        generation=1,
        backing=SimpleNamespace(layout=layout),
        plane_page_pointers={"key": (100, 200)},
        pointer_table_pointers={"key": 300},
        metadata_descriptor_pointer=400,
        close_storage=lambda: None,
        max_pages=20,
    )
    token = pool.reserve_private_workspace(4 * page_bytes, "packed_verify_scratch")
    assert pool.private_workspace_bytes == 4 * page_bytes
    # The refusal below is the one the release has to prevent: without it the
    # pool is exactly as unclosable as the failed shutdown reported.
    with pytest.raises(RuntimeError, match="private workspace"):
        pool.close()

    order: list[str] = []

    class _Owner:
        def release_idle_packed_workspace(self) -> int:
            order.append("release_workspace")
            pool.release_private_workspace(token)
            return 4 * page_bytes

        def bind_workspace_kv_pool(self, value) -> None:
            order.append("bind")

        def close(self) -> None:
            order.append("owner_close")

    runner = object.__new__(gguf_engine.Qwen35GGUFResidentModelRunner)
    runner._closed = False
    runner._rows = {}
    runner._outputs = {}
    runner._completed_metadata = {}
    runner._mtp2_adapter = None
    runner._kv_pool = pool
    runner._resident_batch_owner = _Owner()
    runner._available = []
    runner._resident_batch_owner_pool_key = None
    runner.generator = SimpleNamespace(
        target_arch="gfx1151", close=lambda: order.append("generator_close")
    )
    monkeypatch.setattr(
        gguf_engine.Qwen35GGUFResidentModelRunner,
        "_flush_all_packed_owners",
        lambda self: None,
    )
    monkeypatch.setattr(
        gguf_engine.Qwen35GGUFResidentModelRunner,
        "_clear_prefix_snapshots",
        lambda self: None,
    )

    runner.close()

    assert order[0] == "release_workspace"
    assert order[-1] == "generator_close"
    assert runner._kv_pool is None
    assert pool.private_workspace_bytes == 0


@pytest.mark.parametrize("route", ("another group", "same group", "same group grows"))
def test_fetching_the_slot_buffers_takes_the_slots(monkeypatch, route) -> None:
    """No route can hold the buffers while another request's results wait in them."""

    recorder = _AllocRecorder(monkeypatch)
    recorder.install()
    owner = _make_owner(recorder)
    runtime = SimpleNamespace()
    size = dict(slot_count=2, rows=2, max_sequence_length=1024, runtime=runtime)
    owner._ensure_packed_verify_workspace(**size, continues=None)
    events = []

    def flush(*, stream=0):
        events.append(("flush", stream))
        owner._packed_slots.deferred_layout = None
        return True

    owner.flush_packed_decode_state = flush
    owner._invalidate_live_packed_decode_graphs = lambda: events.append("close graphs")
    group = (object(), object())
    owner._packed_slots.hold(group, (5, 7), linear_current=True, deferred_layout=object())
    if route == "same group grows":
        size["max_sequence_length"] = 8192
    owner._ensure_packed_verify_workspace(
        **size, stream=3, continues=(object(), object()) if route == "another group" else group)
    assert events == ([] if route == "same group" else ["close graphs", ("flush", 3)])
