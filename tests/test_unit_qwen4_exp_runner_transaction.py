from __future__ import annotations

from types import MappingProxyType, MethodType, SimpleNamespace

import numpy as np
import pytest

import hipengine.runtime.qwen4_exp_runner as runner_module
from hipengine.core.memory import DeviceBuffer
from hipengine.runtime.qwen4_exp_runner import (
    Qwen4ExpGGUFResidentModelRunner,
    Qwen4ExpTargetVerifyResult,
)


class _Snapshot:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _State:
    def __init__(self) -> None:
        self.snapshot = _Snapshot()
        self.restored = []

    def device_snapshot(self, snapshot=None):
        return self.snapshot if snapshot is None else snapshot

    def restore_device_snapshot(self, snapshot) -> None:
        self.restored.append(snapshot)


class _Attention:
    def __init__(self) -> None:
        self.positions = []

    def set_position(self, position: int) -> None:
        self.positions.append(int(position))


class _Index:
    def __init__(self) -> None:
        self.counts = []

    def restore_count(self, count: int) -> None:
        self.counts.append(int(count))


def _runner() -> Qwen4ExpGGUFResidentModelRunner:
    runner = object.__new__(Qwen4ExpGGUFResidentModelRunner)
    runner.closed = False
    runner.state = _State()
    runner.position = 7
    runner._ple_hash_states = {1: "before"}
    runner.attention_states = (_Attention(), _Attention())
    runner.index_states = (_Index(), _Index())
    runner._device_transaction_snapshot = None
    runner._device_transaction_lease = False
    runner._shared_position_context = None
    runner._shared_position_context_host = None
    return runner


class _CompactAttention:
    """``Qwen4ExpDenseAttentionState`` surface ``adopt_prefix_cursor`` touches.

    Mirrors the real state's checks and its two per-state 8-byte uploads, so a
    test can count uploads on both the compact and the per-state route.
    """

    def __init__(self, *, max_positions: int = 64, closed: bool = False) -> None:
        self.max_positions = max_positions
        self.closed = closed
        self.runtime = None
        self.position = DeviceBuffer(0x100, 8)
        self.context = DeviceBuffer(0x108, 8)
        self.position_host = np.zeros(1, dtype=np.int64)
        self.context_host = np.ones(1, dtype=np.int64)
        self.positions: list[int] = []

    def set_position(self, value: int) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp attention state is closed")
        position = int(value)
        if not 0 <= position < self.max_positions:
            raise ValueError("attention position exceeds state capacity")
        self.positions.append(position)
        self.position_host[0] = position
        self.context_host[0] = position + 1
        runner_module.copy_host_array_to_device(
            self.position, self.position_host, runtime=self.runtime
        )
        runner_module.copy_host_array_to_device(
            self.context, self.context_host, runtime=self.runtime
        )


class _CompactIndex:
    """``Qwen4ExpQSAIndexDeviceState.restore_count`` without device buffers."""

    def __init__(
        self, *, capacity: int = 64, closed: bool = False, compression_ratio: int = 4
    ) -> None:
        self.capacity = capacity
        self.closed = closed
        self.compression_ratio = compression_ratio
        self.count = 0
        self.pooled_count = 0
        self.counts: list[int] = []

    def restore_count(self, count: int) -> None:
        if self.closed:
            raise RuntimeError("QSA index state is closed")
        restored = int(count)
        if restored < 0 or restored > self.capacity:
            raise ValueError("QSA index restore count exceeds capacity")
        self.counts.append(restored)
        self.count = restored
        self.pooled_count = min(self.pooled_count, restored // self.compression_ratio)


@pytest.fixture
def uploads(monkeypatch):
    """Record every host-to-device copy the cursor path issues."""

    calls: list[tuple[int, int]] = []

    def record(buffer, array, nbytes=None, *, runtime=None):
        calls.append((int(buffer.ptr), array.nbytes if nbytes is None else int(nbytes)))

    monkeypatch.setattr(runner_module, "copy_host_array_to_device", record)
    monkeypatch.setattr(runner_module, "enqueue_host_array_to_device", record)
    return calls


def _cursor_runner(
    *,
    states: int = 2,
    shared: bool = True,
    max_positions: int = 64,
    capacity: int = 64,
    attention_closed: bool = False,
    index_closed: bool = False,
) -> Qwen4ExpGGUFResidentModelRunner:
    runner = _runner()
    runner.runtime = None
    runner.attention_states = tuple(
        _CompactAttention(max_positions=max_positions, closed=attention_closed)
        for _ in range(states)
    )
    runner.index_states = tuple(
        _CompactIndex(capacity=capacity, closed=index_closed) for _ in range(states)
    )
    if shared:
        nbytes = 2 * states * 8
        runner._shared_position_context = DeviceBuffer(0x2000, nbytes)
        runner._shared_position_context_host = np.zeros(2 * states, dtype=np.int64)
        runner._shared_position_context_host[1::2] = 1
    return runner


def test_qwen4_exp_device_transaction_rolls_back_all_owned_cursors() -> None:
    runner = _runner()
    transaction = runner.begin_device_transaction()
    assert transaction.position == 7
    assert transaction.ple_hash_states == MappingProxyType({1: "before"})

    runner.position = 11
    runner._ple_hash_states = {2: "after"}
    runner._pending_verify_block = ((10, 11), 7, {1: "before"}, 2)
    runner._pending_verify_replay = True
    runner.rollback_device_transaction(transaction)

    assert runner.position == 7
    assert runner._ple_hash_states == {1: "before"}
    assert runner._pending_verify_block is None
    assert runner._pending_verify_replay is False
    assert runner.state.restored == [transaction.decode_state]
    assert [row.positions for row in runner.attention_states] == [[6], [6]]
    assert [row.counts for row in runner.index_states] == [[7], [7]]
    assert transaction.rolled_back and not transaction.committed
    assert transaction.closed
    with pytest.raises(RuntimeError, match="already finalized"):
        runner.rollback_device_transaction(transaction)


def test_qwen4_exp_serial_verify_oracle_returns_every_row() -> None:
    runner = _runner()
    calls = []

    def step(self, token_id, **kwargs):
        calls.append((int(token_id), dict(kwargs)))
        self.position += 1
        return SimpleNamespace(
            token_id=int(token_id) + 10,
            logits=np.asarray([token_id, token_id + 1], dtype=np.float32),
            hidden_seeds=np.full((1, 3), token_id, dtype=np.float32),
        )

    runner.step = MethodType(step, runner)
    result = runner.verify_target_block_serial_exact(
        (1, 2, 3), capture_logits=True, capture_hidden_seeds=True
    )

    assert result.token_ids == (11, 12, 13)
    assert len(result.logits) == 3
    assert result.hidden_seeds.shape == (3, 3)
    assert runner.position == 10
    assert [row[0] for row in calls] == [1, 2, 3]
    assert all(row[1]["capture_target_hidden"] for row in calls)
    with pytest.raises(ValueError, match="rows must be in 1..8"):
        runner.verify_target_block_serial_exact(())


def test_qwen4_exp_reusable_device_transaction_leases_one_snapshot() -> None:
    runner = _runner()
    first = runner.begin_device_transaction(reuse_snapshot=True)
    pooled = first.decode_state
    with pytest.raises(RuntimeError, match="already leased"):
        runner.begin_device_transaction(reuse_snapshot=True)
    runner.commit_device_transaction(first)
    assert not pooled.closed

    second = runner.begin_device_transaction(reuse_snapshot=True)
    assert second.decode_state is pooled
    runner.rollback_device_transaction(second)
    assert not pooled.closed
    assert not runner._device_transaction_lease


@pytest.mark.parametrize("rejection_depth", (0, 1, 2, 3, None))
def test_qwen4_exp_acceptance_replays_only_rejected_prefix(rejection_depth) -> None:
    runner = _runner()
    candidates = (11, 12, 13, 14)
    truths = list(candidates)
    if rejection_depth is not None:
        truths[rejection_depth] += 100
    block = Qwen4ExpTargetVerifyResult(
        token_ids=tuple(truths), logits=None, hidden_seeds=None
    )
    calls = []
    transaction = SimpleNamespace()
    runner.begin_device_transaction = lambda **kwargs: (
        calls.append(("begin", kwargs)) or transaction
    )
    runner.verify_target_block_deferred_head = lambda inputs: (
        calls.append(("verify", tuple(inputs))) or block
    )
    runner.commit_device_transaction = lambda tx: calls.append(("commit", tx))
    runner.rollback_device_transaction = lambda tx: calls.append(("rollback", tx))

    def replay(inputs, **kwargs):
        calls.append(("replay", tuple(inputs), kwargs))
        count = len(inputs)
        return Qwen4ExpTargetVerifyResult(
            token_ids=tuple(truths[:count]), logits=None, hidden_seeds=None
        )

    runner.verify_target_block_serial_exact = replay
    result = runner.verify_target_block_with_acceptance(
        (10, 11, 12, 13), candidates
    )

    accepted = 4 if rejection_depth is None else rejection_depth
    consumed = 4 if rejection_depth is None else rejection_depth + 1
    assert result.accepted == accepted
    assert result.consumed == consumed
    assert result.replayed == (rejection_depth is not None and consumed < 4)
    assert result.verify.token_ids == tuple(truths[:consumed])
    if consumed < 4:
        assert ("rollback", transaction) in calls
        assert any(call[0] == "replay" and len(call[1]) == consumed for call in calls)
    else:
        assert ("commit", transaction) in calls


def test_qwen4_exp_adopt_prefix_cursor_uploads_the_compact_slots_once(uploads) -> None:
    runner = _cursor_runner(states=3)

    runner.adopt_prefix_cursor(7, {1: "before"})

    # One interleaved [position, context] copy for all three QSA states.
    assert uploads == [(0x2000, 48)]
    assert runner._shared_position_context_host.tolist() == [6, 7, 6, 7, 6, 7]
    for state in runner.attention_states:
        assert state.positions == [], "the compact route must not run per-state copies"
        assert state.position_host[0] == 6
        assert state.context_host[0] == 7
    assert [index.counts for index in runner.index_states] == [[7], [7], [7]]
    assert runner.position == 7
    assert runner._ple_hash_states == {1: "before"}


def test_qwen4_exp_adopt_prefix_cursor_keeps_the_per_state_path(uploads) -> None:
    runner = _cursor_runner(states=2, shared=False)

    runner.adopt_prefix_cursor(7, {1: "before"})

    # Two 8-byte copies per state, as before, when there is no shared staging.
    assert len(uploads) == 4
    assert [state.positions for state in runner.attention_states] == [[6], [6]]
    for state in runner.attention_states:
        assert state.position_host[0] == 6
        assert state.context_host[0] == 7
    assert [index.counts for index in runner.index_states] == [[7], [7]]
    assert runner.position == 7


def test_qwen4_exp_adopt_prefix_cursor_owns_index_ple_and_zero_cursor(uploads) -> None:
    runner = _cursor_runner(states=2)
    states = {1: "before"}

    runner.adopt_prefix_cursor(3, states)
    states[2] = "later"

    assert runner._ple_hash_states == {1: "before"}
    assert runner._ple_hash_states is not states
    assert [index.count for index in runner.index_states] == [3, 3]
    # Dense rows restore a raw count; pooled blocks can only be clamped.
    assert [index.pooled_count for index in runner.index_states] == [0, 0]

    uploads.clear()
    runner.adopt_prefix_cursor(0, {})
    assert uploads == [(0x2000, 32)]
    assert runner.position == 0
    assert runner._ple_hash_states == {}
    assert [state.position_host[0] for state in runner.attention_states] == [0, 0]
    assert [state.context_host[0] for state in runner.attention_states] == [1, 1]


@pytest.mark.parametrize(
    "case,position,kwargs,error,match",
    [
        ("closed_attention", 4, {"attention_closed": True}, RuntimeError,
         "attention state is closed"),
        ("closed_index", 4, {"index_closed": True}, RuntimeError,
         "QSA index state is closed"),
        ("attention_bounds", 8, {"max_positions": 4}, ValueError,
         "attention position exceeds state capacity"),
        ("index_bounds", 5, {"capacity": 4}, ValueError,
         "QSA index restore count exceeds capacity"),
        ("negative_position", -1, {}, ValueError,
         "QSA index restore count exceeds capacity"),
    ],
)
def test_qwen4_exp_adopt_prefix_cursor_refuses_before_uploading(
    uploads, case, position, kwargs, error, match
) -> None:
    runner = _cursor_runner(states=2, **kwargs)

    with pytest.raises(error, match=match):
        runner.adopt_prefix_cursor(position, {1: "before"})

    assert uploads == [], f"{case} must refuse before any device write"
    assert runner.position == 7
    assert runner._ple_hash_states == {1: "before"}
    assert all(state.positions == [] for state in runner.attention_states)
    assert all(index.counts == [] for index in runner.index_states)


def test_qwen4_exp_adopt_prefix_cursor_refuses_a_closed_runner(uploads) -> None:
    runner = _cursor_runner(states=2)
    runner.closed = True

    with pytest.raises(RuntimeError, match="closed"):
        runner.adopt_prefix_cursor(4, {1: "before"})

    assert uploads == []
    assert runner.position == 7


@pytest.mark.parametrize('layers,matrix,conv,fast', [
    (0, 16, 16, False), (1, 16, 16, True), (30, 2048, 128, True),
    (2, 12, 32, False), (3, 32, 20, False),
])
def test_restore_row_requires_vector_aligned_states(layers, matrix, conv, fast):
    select = runner_module._verify_restore_kernel
    assert callable(select('hip_gfx1100', layers, matrix, conv)) is fast
    assert select('unregistered_backend', layers, matrix, conv) is None


@pytest.mark.parametrize('layers,conv,fast', [
    (0, 16, False), (1, 16, True), (2, 12, False), (30, 8192, True),
])
def test_restore_conv_row_requires_vector_aligned_state(layers, conv, fast):
    select = runner_module._verify_restore_conv_kernel
    assert callable(select('hip_gfx1100', layers, conv)) is fast
    assert select('unregistered_backend', layers, conv) is None


def test_verify_replay_capability_gating():
    runner = _runner()
    runner.backend = 'hip_gfx1151'
    runner.gdn_tile16_variant = 'rowsplit'
    runner.config = SimpleNamespace(
        gdn_state_size=128, gdn_group_count=16, gdn_time_step_rank=48,
    )
    replay = lambda **kwargs: None
    tile16 = SimpleNamespace(supports_replay_records=True)
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(runner_module, '_verify_replay_kernel', lambda backend: replay)
        monkeypatch.setattr(runner_module, 'resolve', lambda **kwargs: tile16)
        assert runner._verify_replay_records_available()
        assert runner._verify_replay_record_bytes() == (64 * 128 + 3 * 48) * 4

        tile16.supports_replay_records = False
        assert not runner._verify_replay_records_available()
        tile16.supports_replay_records = True
        monkeypatch.setattr(runner_module, '_verify_replay_kernel', lambda backend: None)
        assert not runner._verify_replay_records_available()
        monkeypatch.setattr(runner_module, '_verify_replay_kernel', lambda backend: replay)
        runner.config.gdn_time_step_rank = 46
        assert not runner._verify_replay_records_available()
    finally:
        monkeypatch.undo()


def test_verify_rows_workspace_replay_omits_matrix_snapshot(monkeypatch):
    runner = _runner()
    runner.runtime = object()
    runner.state = SimpleNamespace(ple_conv=SimpleNamespace(nbytes=32))
    runner.gdn_bindings = {0: SimpleNamespace(gdn_state_index=0)}
    runner._verify_replay = None
    runner.config = SimpleNamespace(
        gdn_time_step_rank=48, gdn_state_size=128, gdn_group_count=16,
        gdn_inner_size=48 * 128, gdn_conv_kernel=4, residual_width=512, vocab_size=1024,
    )
    allocations = []
    next_ptr = 0x10000

    def fake_malloc(nbytes, *, runtime):
        nonlocal next_ptr
        buffer = DeviceBuffer(next_ptr, nbytes)
        next_ptr += ((nbytes + 255) // 256) * 256
        allocations.append((buffer, nbytes))
        return buffer

    monkeypatch.setattr(runner_module, 'malloc', fake_malloc)
    monkeypatch.setattr(runner_module, 'free', lambda buffer, *, runtime: None)

    buffers = runner._verify_rows_workspace(4, replay=True)
    assert set(buffers) == {
        'replay_records', 'gdn_conv_rows', 'ple_conv', 'ple_out', 'argmax_ids',
        'argmax_values', 'argmax_blocks',
    }
    matrix_bytes = 48 * 128 * 128 * 4
    conv_bytes = (2 * 16 * 128 + 48 * 128) * 4 * 4
    record_bytes = (64 * 128 + 3 * 48) * 4
    # Sized for the widest block at once: growing would drop the recorded replays.
    assert buffers['replay_records'].nbytes == 8 * record_bytes
    assert buffers['gdn_conv_rows'].nbytes == 8 * conv_bytes
    assert runner._verify_rows_workspace(8, replay=True) is buffers
    assert 'gdn_matrix_rows' not in buffers
    assert runner._verify_rows_replay is True

    allocations.clear()
    buffers = runner._verify_rows_workspace(4, replay=False)
    assert 'gdn_matrix_rows' in buffers
    assert buffers['gdn_matrix_rows'].nbytes == 4 * matrix_bytes
    assert 'replay_records' not in buffers
    assert runner._verify_rows_replay is False


def test_replay_commit_replays_matrix_for_full_acceptance():
    runner = _runner()
    runner.state.gdn_matrix = DeviceBuffer(0x1000, 16)
    runner.state.gdn_conv = DeviceBuffer(0x2000, 16)
    runner.state.ple_conv = DeviceBuffer(0x3000, 32)
    runner._pending_verify_block = ((10, 11, 12, 13), 7, {1: 'start'}, 4)
    runner._pending_verify_replay = True
    runner._verify_rows_buffers = {
        'replay_records': DeviceBuffer(0x5000, 64),
        'gdn_conv_rows': DeviceBuffer(0x6000, 64),
        'ple_conv': DeviceBuffer(0x7000, 32),
        'ple_out': DeviceBuffer(0x8000, 16),
    }
    runner._state_row_strides = lambda: (16, 8)
    runner.gdn_bindings = {0: SimpleNamespace(gdn_state_index=0)}
    runner.backend = 'hip_gfx1151'
    runner.runtime = SimpleNamespace(memcpy_async=lambda *args: pytest.fail('unexpected copy'))
    runner.config = SimpleNamespace(
        gdn_group_count=16, gdn_time_step_rank=48, ple_layers=(),
    )
    calls = []
    replay = lambda *args, **kwargs: calls.append((args, kwargs))
    old = runner_module._verify_replay_kernel
    runner_module._verify_replay_kernel = lambda backend: replay
    try:
        runner.commit_target_block_rows(4)
    finally:
        runner_module._verify_replay_kernel = old
    assert calls == [((
        0x1000, 0x5000, 1, 4, 4, 16, 48,
    ), {'runtime': runner.runtime})]
    assert runner._pending_verify_block is None
    assert runner._pending_verify_replay is False


@pytest.mark.parametrize('consumed', [1, 2, 3])
def test_replay_commit_partial_restores_conv_and_rewinds_ple(
    uploads, monkeypatch, consumed
):
    runner = _cursor_runner(states=2)
    runner.state.gdn_matrix = DeviceBuffer(0x1000, 16)
    runner.state.gdn_conv = DeviceBuffer(0x2000, 16)
    runner.state.ple_conv = DeviceBuffer(0x3000, 32)
    runner.ple_prefill_scratch = SimpleNamespace()
    runner._pending_verify_block = ((10, 11, 12, 13), 7, {1: 'start'}, 4)
    runner._pending_verify_replay = True
    runner._verify_rows_buffers = {
        'replay_records': DeviceBuffer(0x5000, 64),
        'gdn_conv_rows': DeviceBuffer(0x6000, 64),
        'ple_conv': DeviceBuffer(0x7000, 32),
        'ple_out': DeviceBuffer(0x8000, 16),
    }
    runner._state_row_strides = lambda: (16, 8)
    runner.gdn_bindings = {0: SimpleNamespace(gdn_state_index=0)}
    runner.backend = 'hip_gfx1151'
    runner.runtime = SimpleNamespace(memcpy_async=lambda *args: copies.append(args))
    copies = []
    runner.config = SimpleNamespace(
        gdn_group_count=16, gdn_time_step_rank=48, ple_layers=(),
        ple_eos_token_id=0, ple_layer_multipliers=(), ple_head_offsets=(),
        ple_head_vocab_sizes=(), ple_heads_per_ngram=1, ple_ngram_size=3,
    )
    replay_calls = []
    conv_calls = []
    monkeypatch.setattr(
        runner_module, '_verify_replay_kernel',
        lambda backend: lambda *args, **kwargs: replay_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        runner_module, '_verify_restore_conv_kernel',
        lambda backend, layers, conv: lambda *args, **kwargs: conv_calls.append(
            (args, kwargs)
        ),
    )
    hashes = {2: 'accepted'}
    monkeypatch.setattr(
        runner_module, 'ple_hash_rows',
        lambda tokens, **kwargs: (None, hashes),
    )

    runner.commit_target_block_rows(consumed)

    assert replay_calls == [((
        0x1000, 0x5000, 1, 4, consumed, 16, 48,
    ), {'runtime': runner.runtime})]
    assert conv_calls == [((
        0x2000, 0x6000, 8, 4, consumed - 1, 1,
    ), {'runtime': runner.runtime})]
    assert len(copies) == 1
    assert copies[0][0] == 0x3000 and copies[0][1] == 0x7000
    assert runner.position == 7 + consumed
    assert runner.ple_hash_states == hashes
    assert runner._pending_verify_block is None
    assert runner._pending_verify_replay is False


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("consumed", [1, 2, 3])
def test_partial_verify_commit_publishes_cursors_through_shared_helper(
    uploads, monkeypatch, shared, consumed
):
    runner = _cursor_runner(states=3, shared=shared)
    runner._pending_verify_block = ((10, 11, 12, 13), 7, {1: "start"}, 4)
    runner.state.ple_conv = DeviceBuffer(0x3000, 32)
    runner.ple_prefill_scratch = object()
    runner._verify_rows_buffers = {"ple_conv": DeviceBuffer(0x4000, 32)}
    runner._state_row_strides = lambda: (16, 8)
    runner.gdn_bindings = {}
    copies = []
    runner.runtime = SimpleNamespace(memcpy_async=lambda *args: copies.append(args))
    runner.config = SimpleNamespace(
        ple_layers=(), ple_eos_token_id=0, ple_layer_multipliers=(),
        ple_head_offsets=(), ple_head_vocab_sizes=(), ple_heads_per_ngram=1,
        ple_ngram_size=3,
    )
    hashes = {2: "accepted"}
    hash_calls = []
    def hash_rows(tokens, **kwargs):
        hash_calls.append((tokens, kwargs))
        return None, hashes
    monkeypatch.setattr(runner_module, "ple_hash_rows", hash_rows)

    runner.commit_target_block_rows(consumed)

    assert runner._pending_verify_block is None
    assert runner.position == 7 + consumed
    assert runner.ple_hash_states == hashes
    assert hash_calls[0][0] == [10, 11, 12][:consumed]
    assert hash_calls[0][1]["positions"] == list(range(7, 7 + consumed))
    assert hash_calls[0][1]["states"] == {1: "start"}
    assert len(copies) == 1  # PLE history restoration is unchanged.
    assert len(uploads) == (1 if shared else 6)
    if shared:
        assert uploads == [(0x2000, 48)]
    assert all(s.position_host[0] == 6 + consumed for s in runner.attention_states)
    assert all(s.context_host[0] == 7 + consumed for s in runner.attention_states)
    assert all(s.count == 7 + consumed for s in runner.index_states)


def test_qwen4_exp_device_transaction_commit_keeps_current_state() -> None:
    runner = _runner()
    transaction = runner.begin_device_transaction()
    runner.position = 9
    runner._ple_hash_states = {3: "committed"}

    runner.commit_device_transaction(transaction)

    assert runner.position == 9
    assert runner._ple_hash_states == {3: "committed"}
    assert runner.state.restored == []
    assert transaction.committed and not transaction.rolled_back
    assert transaction.closed
    with pytest.raises(RuntimeError, match="already finalized"):
        runner.commit_device_transaction(transaction)


def test_failed_native_verify_sampling_rolls_back_and_allows_reuse(monkeypatch) -> None:
    from contextlib import nullcontext
    import ctypes

    runner = _runner()
    runner.closed = False
    runner.config = SimpleNamespace(vocab_size=128)
    runner._pending_verify_block = ((10, 11, 12), 7, {1: "before"}, 3)
    runner._pending_verify_replay = True
    runner._native_sampler_workspace_obj = SimpleNamespace(
        sample=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("sampler failed")),
    )
    runner.target_verify_output = lambda count: SimpleNamespace(
        logits_rows=DeviceBuffer(0x1000, count * 128 * 4),
    )
    transaction = runner.begin_device_transaction()
    runner.position = 10
    with pytest.raises(RuntimeError, match="sampler failed"):
        runner.sample_verify_row_native(0, "params", "state")
    assert runner._pending_verify_block is not None
    runner.rollback_device_transaction(transaction)
    assert runner._pending_verify_block is None
    assert runner._pending_verify_replay is False
    assert runner.position == 7
    # The restored runner can establish and sample a subsequent verification
    # through the normal verification path, without restoring pending state by
    # hand.
    plane = SimpleNamespace(ptr=0x3000, nbytes=32)
    runner.state = SimpleNamespace(ple_conv=plane)
    runner.config = SimpleNamespace(
        residual_width=8, hidden_size=8, vocab_size=128,
        residual_branch_count=1, residual_low_rank=1,
    )
    runner.mixed_taps = None
    runner.gr_wave_scale = False
    runner.gr_wide = False
    runner.gr_dpp_reduction = False
    runner.gr_iu8_policy = None
    runner.runtime = SimpleNamespace(memcpy_async=lambda *args: None)
    runner._ple_hash_states = {}
    runner._shared_position_context = None
    runner._shared_position_context_host = None
    runner.gdn_bindings = {}
    runner.backend = "hip_gfx1151"
    runner.resident = SimpleNamespace(
        weight=lambda name: SimpleNamespace(
            allocation=lambda stage: SimpleNamespace(tensor=SimpleNamespace(ptr=0x4000)),
        )
    )
    runner._verify_rows_workspace = lambda count, *, replay: {
        "ple_conv": plane,
        "argmax_ids": DeviceBuffer(0x5000, count * 4),
        "argmax_values": DeviceBuffer(0x5100, count * 16),
        "argmax_blocks": DeviceBuffer(0x5200, count * 4),
    }
    runner._state_row_strides = lambda: (1, 1)
    runner._verify_replay_records_available = lambda: False
    runner._verify_replay = None
    runner.target_verify_output = lambda count: SimpleNamespace(
        logits_rows=DeviceBuffer(0x6000, count * 128 * 4),
        head_scratch=SimpleNamespace(ptr=0x6100),
    )
    runner._prefill_chunk = lambda tokens, **kwargs: (0x7000, None)
    monkeypatch.setattr(runner_module, "_qwen4_exp_q8_tile_scope", lambda owner: nullcontext())
    monkeypatch.setattr(runner_module, "small_block_kernels", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(
        runner_module, "run_qwen4_exp_gr_read",
        lambda *args, **kwargs: SimpleNamespace(mixed=SimpleNamespace(ptr=0x8000)),
    )
    monkeypatch.setattr(runner_module, "launch_qwen4_exp_lm_head", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner_module, "argmax_f32_rows_i32", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner_module, "copy_device_to_host",
        lambda dst, src, nbytes, *, runtime=None: ctypes.memmove(
            int(dst), np.array([5, 6, 7], dtype=np.int32).ctypes.data, int(nbytes)
        ),
    )
    result = runner.verify_target_block_state_rows((20, 21, 22))
    assert result.token_ids == (5, 6, 7)
    assert runner._pending_verify_block == ((20, 21, 22), 7, {}, 3)
    runner._native_sampler_workspace_obj = SimpleNamespace(
        sample=lambda *args, **kwargs: SimpleNamespace(token_id=5),
    )
    assert runner.sample_verify_row_native(1, "params", "state").token_id == 5
    runner.commit_target_block_rows(3)
    assert runner._pending_verify_block is None


def test_reset_clears_a_pending_verify_block() -> None:
    runner = _runner()
    runner.state = SimpleNamespace(zero=lambda: None)
    runner.attention_states = ()
    runner.index_states = ()
    runner._pending_prefill_append = None
    runner._pending_verify_block = ((10, 11), 7, {1: "before"}, 2)
    runner._pending_verify_replay = True
    runner.position = 9
    runner._ple_hash_states = {1: "after"}

    runner.reset()

    assert runner._pending_verify_block is None
    assert runner._pending_verify_replay is False
    assert runner.position == 0
    assert runner._ple_hash_states == {}


@pytest.mark.parametrize("way", ["rollback", "restore", "reset"])
def test_a_check_that_failed_before_its_commit_does_not_block_the_next_request(uploads, way) -> None:
    # Whoever draws the tokens can raise between a check and its commit.
    runner = _cursor_runner(states=2)
    runner.bounded_kv_reset = True
    runner.state.zero = lambda: None
    for attention in runner.attention_states:
        attention.clear_written_cache = lambda: None
    for index in runner.index_states:
        index.reset = lambda index=index: index.restore_count(0)
    transaction = runner.begin_device_transaction()
    runner._pending_verify_block = ((10, 11), int(runner.position), {}, 2)
    runner._pending_verify_replay = True
    if way == "rollback":
        runner.rollback_device_transaction(transaction)
    elif way == "restore":
        runner.adopt_prefix_cursor(3, {})  # What ``restore`` does with a snapshot's cursor.
    else:
        runner.reset()
    assert runner._pending_verify_block is None
    assert runner._pending_verify_replay is False
    with pytest.raises(RuntimeError, match="no Qwen4Exp verify block is pending"):
        runner.commit_target_block_rows(1)
    with pytest.raises(ValueError, match="needs 2..8 rows"):  # Past the check for a pending block.
        runner._verify_state_rows([1])
