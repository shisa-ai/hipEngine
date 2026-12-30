from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.memory import DeviceBuffer
from hipengine.core.tensor import Tensor
from hipengine.runtime import laguna_gguf_runner as runner_module
from hipengine.runtime.laguna_gguf_runner import (
    LagunaDFlashVerifyResult,
    LagunaGGUFResidentSession,
    LagunaVerifierRowsResult,
)
from hipengine.speculative.interfaces import DraftBatch, TargetVerifyBatch
from hipengine.speculative.laguna_dflash import (
    LagunaDFlashDraftResult,
    LagunaDFlashResidentCycle,
    LagunaDFlashResidentDrafter,
)


def test_laguna_dflash_accept_payload_covers_reject_partial_full_and_budget() -> None:
    validate = runner_module._validate_laguna_dflash_accept_payload
    tokens = (10, 20, 30)
    positions = (5, 6, 7)

    validate(
        tokens=tokens,
        positions=positions,
        target_top1=(99, 88, 77),
        remaining_decode=None,
        payload=(0, 0, 10, 5, 99, 0, 1),
    )
    validate(
        tokens=tokens,
        positions=positions,
        target_top1=(20, 99, 77),
        remaining_decode=None,
        payload=(1, 1, 20, 6, 99, 0, 2),
    )
    validate(
        tokens=tokens,
        positions=positions,
        target_top1=(20, 30, 77),
        remaining_decode=None,
        payload=(2, 2, 30, 7, 77, 1, 3),
    )
    validate(
        tokens=tokens,
        positions=positions,
        target_top1=(20, 30, 77),
        remaining_decode=1,
        payload=(0, 0, 10, 5, 20, 0, 1),
    )
    with pytest.raises(RuntimeError, match="GPU accept summary"):
        validate(
            tokens=tokens,
            positions=positions,
            target_top1=(20, 99, 77),
            remaining_decode=None,
            payload=(2, 2, 30, 7, 77, 1, 3),
        )


@pytest.mark.parametrize("remaining", [None, 0, 1, 2, 3, 4, 9])
@pytest.mark.parametrize("matching", [0, 1, 2, 3])
def test_laguna_accept_check_follows_the_shared_accept_rule(remaining, matching) -> None:
    drafts = (20, 30, 40)
    batch = TargetVerifyBatch.from_draft(
        DraftBatch(
            request_ids=(0,), candidate_tokens=drafts, parent_positions=(5, 6, 7),
            draft_depths=(1, 2, 3), row_to_request=(0, 0, 0), tree_parents=(-1, 0, 1),
            active_mask=(True,) * 3, mode="verify_chain",
        ),
        root_tokens=(10,), root_positions=(5,),
    )
    top1 = (*drafts[:matching], *(90 + row for row in range(4 - matching)))
    shared = batch.accept_from_top1(
        top1, remaining_decode=None if remaining is None else (remaining,))
    accepted = row = shared.accepted_counts[0]  # a single chain: row N holds draft N
    next_token = shared.next_tokens[0]
    runner_module._validate_laguna_dflash_accept_payload(
        tokens=batch.tokens, positions=batch.positions, target_top1=top1,
        remaining_decode=remaining,
        payload=(accepted, row, batch.tokens[row], batch.positions[row],
                 -1 if next_token is None else next_token, int(accepted == 3), accepted + 1),
    )


class _FakeKV:
    def __init__(self) -> None:
        self.pending_positions = (511, 512, 513, 514)
        self.calls: list[tuple] = []
        self.position = 510

    def discard_rows(self) -> None:
        self.calls.append(("discard", self.pending_positions))
        self.pending_positions = ()

    def prepare_rows(self, positions) -> None:
        parsed = tuple(positions)
        self.calls.append(("prepare", parsed))
        self.pending_positions = parsed

    def append_rows(self, layer, key, value, rows, **kwargs) -> None:
        del kwargs
        self.calls.append(("append", layer, key, value, rows))

    def commit_rows(self) -> None:
        self.calls.append(("commit", self.pending_positions))
        self.position = self.pending_positions[-1]
        self.pending_positions = ()


class _FakeStaging:
    @staticmethod
    def key_ptr(layer: int) -> int:
        return 0x1000 + layer * 0x100

    @staticmethod
    def value_ptr(layer: int) -> int:
        return 0x2000 + layer * 0x100


def test_laguna_staged_verifier_commits_only_prefix_across_swa_wrap() -> None:
    session = object.__new__(LagunaGGUFResidentSession)
    session._closed = False
    session._staged_verifier_tokens = (1, 2, 3, 4)
    session.kv_cache = _FakeKV()
    session.verifier_scratch = _FakeStaging()
    session.weights = SimpleNamespace(config=SimpleNamespace(block_count=3))
    session.libraries = SimpleNamespace(kv_attention=object())
    session.position = 510

    session._commit_staged_verifier_rows(2, stream=7)

    assert session.position == 512
    assert session._staged_verifier_tokens is None
    assert session.kv_cache.calls == [
        ("discard", (511, 512, 513, 514)),
        ("prepare", (511, 512)),
        ("append", 0, 0x1000, 0x2000, 2),
        ("append", 1, 0x1100, 0x2100, 2),
        ("append", 2, 0x1200, 0x2200, 2),
        ("commit", (511, 512)),
    ]


def test_laguna_staged_verifier_cancel_leaves_committed_cursor_unchanged() -> None:
    session = object.__new__(LagunaGGUFResidentSession)
    session._closed = False
    session._staged_verifier_tokens = (1, 2, 3)
    session.kv_cache = _FakeKV()
    session.position = 510

    session._discard_staged_verifier_rows()

    assert session.position == 510
    assert session._staged_verifier_tokens is None
    assert session.kv_cache.calls == [("discard", (511, 512, 513, 514))]


def _draft_result(candidates: tuple[int, ...]) -> LagunaDFlashDraftResult:
    device = Device("hip", 0)
    rows = len(candidates)
    return LagunaDFlashDraftResult(
        candidate_token_ids=candidates,
        candidate_values=tuple(float(index) for index in range(rows)),
        topk_token_ids=tuple((token,) for token in candidates),
        topk_values=tuple((float(index),) for index in range(rows)),
        query_rows=rows + 1,
        candidate_budget=rows,
        logits=Tensor.from_handle(0x5000, (rows, 100), DType.FP32, device),
        final_hidden=Tensor.from_handle(0x6000, (rows + 1, 8), DType.BF16, device),
    )


class _FakeCapture:
    def __init__(self, rows: int, base: int) -> None:
        self.rows = rows
        self.targets = SimpleNamespace(rows=rows)
        self.buffers = tuple(SimpleNamespace(ptr=base + index * 0x100) for index in range(2))
        self.freed = False

    def prefix_tensors(self, rows: int, *, start: int = 0):
        assert start + rows <= self.rows
        return tuple((start, rows, index) for index in range(2))

    def prefix_targets(self, rows: int):
        return SimpleNamespace(rows=rows)

    def free(self) -> None:
        self.freed = True


class _FakeTarget:
    prefill = LagunaGGUFResidentSession.prefill

    def __init__(self) -> None:
        self.position = 4
        self.closed = False
        self.prefill_chunk_size = 64
        self.verify_calls: list[tuple] = []

    def verifier_address_signature(self) -> dict[str, int]:
        return {"target.rows": 0x100}

    def verify_dflash_chain(self, root, candidates, **kwargs) -> LagunaDFlashVerifyResult:
        self.verify_calls.append((root, tuple(candidates), kwargs))
        self.position = 6
        rows = LagunaVerifierRowsResult(
            start_position=5,
            input_token_ids=(10, 20, 30),
            logits=DeviceBuffer(0x7000, 3 * 100 * 4),
            final_hidden=DeviceBuffer(0x8000, 3 * 8 * 2),
            post_layer_hidden=DeviceBuffer(0x9000, 3 * 8 * 2),
            logits_row_stride=100,
        )
        return LagunaDFlashVerifyResult(
            rows_result=rows,
            target_top1_ids=(20, 99, 77),
            target_top1_values=(3.0, 2.0, 1.0),
            accepted_draft_count=1,
            accepted_token_ids=(20,),
            commit_row=1,
            commit_token_id=20,
            commit_position=6,
            next_token_id=99,
            full_accept=False,
            committed_input_ids=(10, 20),
            visible_output_ids=(20, 99),
            packed_payload=(1, 1, 20, 6, 99, 0, 2),
        )

    def close(self) -> None:
        self.closed = True


class _FakeDrafter:
    def __init__(self, target: _FakeTarget) -> None:
        self.target = target
        self._closed = False
        self.candidate_budget = 2
        self.max_append_rows = 3
        self.context_window = 100
        self.committed_context_tokens = 5
        self.allocations = 0
        self.append_calls: list[tuple] = []

    def allocate_captures(self, *, rows: int) -> _FakeCapture:
        self.allocations += 1
        return _FakeCapture(rows, 0xA000 + self.allocations * 0x1000)

    def skip_context(self, rows: int) -> None:
        self.committed_context_tokens += rows

    def append_target_hidden(self, captures, *, positions, stream=0) -> None:
        parsed = tuple(positions)
        assert parsed[0] == self.committed_context_tokens
        self.append_calls.append((captures, parsed, stream))
        self.committed_context_tokens = parsed[-1] + 1

    def close(self) -> None:
        self._closed = True


def test_laguna_dflash_drafter_reset_retains_owner_and_resets_kv() -> None:
    class ResetKV:
        def __init__(self) -> None:
            self.calls = 0

        def reset(self) -> None:
            self.calls += 1

    drafter = object.__new__(LagunaDFlashResidentDrafter)
    drafter._closed = False
    drafter.kv_cache = ResetKV()

    drafter.reset_state()

    assert drafter.kv_cache.calls == 1
    assert drafter._closed is False


def test_laguna_resident_cycle_requires_b_plus_one_append_capacity() -> None:
    target = _FakeTarget()
    drafter = _FakeDrafter(target)
    drafter.max_append_rows = drafter.candidate_budget

    with pytest.raises(ValueError, match=r"B\+1"):
        LagunaDFlashResidentCycle(target, drafter)


@pytest.mark.parametrize("calls", [[7], [4, 3]])  # A whole prompt, or steps that tell what follows.
@pytest.mark.parametrize("window", [100, 7, 5, 3, 1])
@pytest.mark.parametrize("target_rows", [2, 3, 8])
def test_the_drafter_gets_the_rows_it_can_still_see_at_absolute_positions(target_rows, window, calls):
    target = _FakeTarget()
    target.prefill_chunk_size = target_rows
    target._check_open = target._check_no_staged_verifier = lambda: None
    drafter = _FakeDrafter(target)
    drafter.max_append_rows, drafter.context_window = 3, window
    executed = []

    def execute(tokens, *, capture_rows=None, capture_last=None, stream=0):
        assert stream == 7 and capture_last is None
        assert capture_rows is None or capture_rows.rows == len(tokens)
        executed.append((target.position + 1, tuple(tokens), capture_rows is not None))
        target.position += len(tokens)

    def forward(token, *, captures, stream):
        execute([token], stream=stream)
        return SimpleNamespace(position=target.position, input_token_id=token, row_index=0)

    target._execute_rows, target.forward_token = execute, forward
    target._project_rows_last = lambda **kw: SimpleNamespace(**kw)
    cycle = LagunaDFlashResidentCycle(target, drafter)
    addresses = cycle.address_signature()
    done = 0
    for count in calls:
        prompt = range(10 + done, 10 + done + count)
        done += count
        result = cycle.prefill(prompt, more=7 - done, stream=7)
        assert target.position == drafter.committed_context_tokens - 1
    assert [token for _, tokens, _ in executed for token in tokens] == list(range(10, 17))
    seen = list(range(5, 12))[-window:]
    assert [p for _, positions, _ in drafter.append_calls for p in positions] == seen
    # Every row comes from the place where its own chunk put it.
    for taps, positions, stream in drafter.append_calls:
        first = next(at for at, tokens, _ in executed if at <= positions[0] < at + len(tokens))
        assert taps == tuple((positions[0] - first, len(positions), index) for index in range(2)) and stream == 7
        assert len(positions) <= 3
    # Chunks that the drafter no longer sees run without captures.
    assert [captured for at, tokens, captured in executed] == [at + len(tokens) > seen[0] for at, tokens, _ in executed]
    assert result.position == 11 and result.input_token_id == 16
    assert addresses == cycle.address_signature() and drafter.allocations == 2
    cycle.close()


@pytest.mark.parametrize("rows,limit,last", [(1, 3, False), (3, 2, False), (3, 3, True)])
def test_prompt_capture_rejects_mismatched_rows_before_execution(rows, limit, last):
    target = _FakeTarget()
    target.prefill_chunk_size = limit
    target._check_open = target._check_no_staged_verifier = lambda: None
    with pytest.raises(ValueError, match="capture"):
        target.prefill(
            [10, 11, 12], capture_rows=SimpleNamespace(rows=rows),
            capture_last=SimpleNamespace(rows=1) if last else None,
        )
    assert target.position == 4


def test_cycle_releases_both_capture_sets_when_verifier_setup_fails():
    target = _FakeTarget()
    drafter = _FakeDrafter(target)
    captures = []
    allocate = drafter.allocate_captures

    def record(*, rows):
        captures.append(allocate(rows=rows))
        return captures[-1]

    def fail():
        raise MemoryError("verifier scratch")

    drafter.allocate_captures = record
    target.verifier_address_signature = fail
    with pytest.raises(MemoryError, match="verifier scratch"):
        LagunaDFlashResidentCycle(target, drafter)
    assert len(captures) == 2 and all(capture.freed for capture in captures)
    assert not target.closed and not drafter._closed


def test_failed_prompt_append_cannot_resume_partial_context():
    target = _FakeTarget()
    drafter = _FakeDrafter(target)
    cycle = LagunaDFlashResidentCycle(target, drafter)

    def fail(*args, **kwargs):
        raise RuntimeError("broken projection")

    target.prefill = lambda tokens, **kw: SimpleNamespace(position=8)
    drafter.append_target_hidden = fail
    with pytest.raises(RuntimeError, match="broken projection"):
        cycle.prefill([1, 2, 3, 4])
    assert target.closed and drafter._closed and cycle.failed
    with pytest.raises(RuntimeError, match="failed closed"):
        cycle.prefill([1])
    cycle.close()


def test_laguna_resident_cycle_normalizes_chain_and_commits_capture_prefix() -> None:
    target = _FakeTarget()
    drafter = _FakeDrafter(target)
    cycle = LagunaDFlashResidentCycle(target, drafter, request_id=17)
    proposal = _draft_result((20, 30))

    with pytest.raises(TypeError, match="remaining_decode"):
        cycle.run_cycle(10, proposal=proposal, remaining_decode=True)
    result = cycle.run_cycle(10, proposal=proposal)

    assert result.target_batch.request_ids == (17,)
    assert result.target_batch.tokens == (10, 20, 30)
    assert result.target_batch.positions == (5, 6, 7)
    assert result.target_batch.parent_rows == (-1, 0, 1)
    assert result.target_batch.draft_depths == (0, 1, 2)
    assert result.accept_summary.accepted_counts == (1,)
    assert result.accept_summary.commit_rows == (1,)
    assert result.visible_output_ids == (20, 99)
    assert result.verifier_addresses_stable
    assert result.proposal_seconds == 0.0
    assert result.target_verify_seconds >= 0.0
    assert result.draft_commit_enqueue_seconds >= 0.0
    assert result.cycle_host_seconds >= result.target_verify_seconds
    captures, positions, stream = drafter.append_calls[-1]
    assert captures == ((0, 2, 0), (0, 2, 1))
    assert positions == (5, 6)
    assert stream == 0
    assert target.position == 6
    assert drafter.committed_context_tokens == 7

    cycle.close()
    assert cycle.closed


@pytest.mark.parametrize("target_rows,append_rows,expected", [(5, 128, 4), (128, 6, 5), (128, 128, 7)])
def test_prompt_and_copy_captures_fit_both_sessions(target_rows, append_rows, expected):
    target = _FakeTarget()
    target.prefill_chunk_size = target_rows
    drafter = _FakeDrafter(target)
    drafter.candidate_budget = 4
    drafter.max_append_rows = append_rows
    cycle = LagunaDFlashResidentCycle(target, drafter)
    try:
        assert cycle._context_capture.rows == cycle.prefill_chunk_size == target_rows
        assert cycle.max_copied == expected
        assert cycle._verify_capture.rows == expected + 1  # The root also needs a row.
    finally:
        cycle.close()


def test_laguna_resident_cycle_checks_copies_without_the_drafter() -> None:
    target = _FakeTarget()
    drafter = _FakeDrafter(target)  # It has no propose(), so asking it fails.
    cycle = LagunaDFlashResidentCycle(target, drafter)
    assert cycle.max_copied == 2  # The three rows that this drafter can read at once.
    with pytest.raises(ValueError, match="at most 2 copied"):
        cycle.run_cycle(10, copied=(20, 30, 40))
    result = cycle.run_cycle(10, copied=(20, 30))
    assert result.proposal is None and result.visible_output_ids == (20, 99)
    assert drafter.append_calls[-1][1] == (5, 6) and drafter.committed_context_tokens == 7
    cycle.close()


def test_laguna_resident_cycle_truncates_at_eos_correction_without_bonus() -> None:
    class StopTarget(_FakeTarget):
        def verify_dflash_chain(self, root, candidates, **kwargs) -> LagunaDFlashVerifyResult:
            assert tuple(candidates) == (20,)
            assert kwargs["remaining_decode"] == 1
            assert kwargs["captures"].rows == 2
            self.position = 6
            rows = LagunaVerifierRowsResult(
                start_position=5,
                input_token_ids=(10, 20),
                logits=DeviceBuffer(0x7000, 2 * 100 * 4),
                final_hidden=DeviceBuffer(0x8000, 2 * 8 * 2),
                post_layer_hidden=DeviceBuffer(0x9000, 2 * 8 * 2),
                logits_row_stride=100,
            )
            return LagunaDFlashVerifyResult(
                rows_result=rows,
                target_top1_ids=(20, 99),
                target_top1_values=(3.0, 2.0),
                accepted_draft_count=0,
                accepted_token_ids=(),
                commit_row=0,
                commit_token_id=10,
                commit_position=5,
                next_token_id=20,
                full_accept=False,
                committed_input_ids=(10,),
                visible_output_ids=(20,),
                packed_payload=(0, 0, 10, 5, 20, 0, 1),
            )

    target = StopTarget()
    drafter = _FakeDrafter(target)
    cycle = LagunaDFlashResidentCycle(target, drafter)

    result = cycle.run_cycle(
        10,
        proposal=_draft_result((20, 30)),
        remaining_decode=8,
        stop_token_ids=(20,),
    )

    assert result.target_batch.tokens == (10, 20)
    assert result.visible_output_ids == (20,)
    assert result.target_result.next_token_id == 20
    assert drafter.append_calls[-1][1] == (5,)
    cycle.close()
