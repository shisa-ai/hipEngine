"""What a stored prompt keeps of a drafter, and what a request that drafts gets from it."""
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen35_gguf_prompts import DrafterPrompt, PromptSlot
from hipengine.kvcache import prompt_reuse
from tests.support.failures import FAULTS, shortage
from tests.support.gguf_prompts import begin_prompt, drafter_copy, prompt_runner, store_prompt, stored
from tests.support.gguf_prompts import without_header  # noqa: F401  (for all tests here)

TOKENS = (1,) * 513


def _begin(runner, tokens=TOKENS):
    row = SimpleNamespace(prompt_ids=tokens, slot=None, mtp2_candidate_budget=3, drafter=DrafterPrompt(),
                          kv_allocation=SimpleNamespace(block_ids=(3, 4, 5)))
    return row, begin_prompt(runner, row)


@pytest.mark.parametrize("copies, known", [((), 0), ((256,), 256), ((512,), 512), ((256, 512), 512)])
def test_a_drafter_that_knows_less_does_not_cost_the_target_anything(copies, known):
    """The target goes on from the longest beginning. The drafter gets the most that is stored of it."""

    runner = prompt_runner()
    for end, pages in ((256, (3,)), (512, (3, 4))):
        store_prompt(runner, TOKENS[:end], pages, drafter=drafter_copy(end) if end in copies else None)
    row, run = _begin(runner)
    run.close()
    assert (run.start, row.drafter.start, runner.placed) == (512, 512, [(3, 4)])
    assert (0 if row.drafter.copy is None else row.drafter.copy.prefix_len) == known
    # What it got is its own: the stored prompt may go before the drafter has read it.
    runner._prompts.clear()
    assert not known or row.drafter.copy.rows[0].nbytes == known


def _plain(runner, tokens=TOKENS):
    def snapshot(*, position):
        return SimpleNamespace(position=position, block_ids=(3, 4, 5)[:position // 256], close=lambda: None)

    session = SimpleNamespace(
        runner=None, scratch=SimpleNamespace(max_positions=1024), capture_prefix_state_snapshot=snapshot,
        clone_prefix_state_from_snapshot=lambda snapshot: 1,
        runtime=SimpleNamespace(memcpy=lambda dst, src, count, kind: ctypes.memmove(dst, src, count)),
    )
    runner.place_on_stored_pages = lambda slot, pages: None
    runner.release_request_pages = lambda row, session: None
    runner.generator.supports_speculative_mtp = True
    runner._mtp2_adapter = SimpleNamespace()
    row = SimpleNamespace(request_id=7, prompt_ids=tokens, mtp2_candidate_budget=0, drafter=DrafterPrompt(),
                          kv_allocation=SimpleNamespace(block_ids=(3, 4, 5)), lease=SimpleNamespace(session=session))
    slot = PromptSlot(runner, row, session, runner._prompt_pages)
    row.prompt_run = runner._prompts.begin(slot, tokens)
    row.prefix_reused_tokens = row.prompt_run.start
    row.drafter.ends = row.prompt_run.ends
    session.runner = SimpleNamespace(hidden_size=2)
    return row


def _publish_plain(runner, row, data):
    (sink,) = runner._begin_mtp2_prompt_streaming((row,))
    assert sink is not None
    for offset in range(0, len(data), 177):
        chunk = data[offset:offset + 177]
        sink.consume(request_id=7, chunk_start=offset, hidden_ptr=chunk.ctypes.data, rows=len(chunk), stream=0)
    runner._finish_mtp2_prompt_streaming((row,), (sink,), success=True)
    row.prompt_run.done(row.prompt_run.last)
    row.prompt_run.close()


@pytest.mark.parametrize("known", [0, 256])
def test_plain_prefill_keeps_the_missing_rows_until_a_drafter_catches_up(known):
    runner = prompt_runner()
    if known:
        store_prompt(runner, TOKENS[:known], (3,), drafter=drafter_copy(known))
    row = _plain(runner)
    assert row.prefix_reused_tokens == known
    data = np.arange((len(TOKENS) - known) * 4, dtype=np.uint8).reshape(-1, 4)
    expected = data[:-1].copy()
    _publish_plain(runner, row, data)
    data.fill(0)
    borrower, run = _begin(runner)
    assert run.start == 512
    history = borrower.drafter.inputs
    assert (history.base.prefix_len if history.base else 0) == known
    assert all(not chunk.flags.writeable for chunk in history.chunks)
    np.testing.assert_array_equal(np.concatenate(history.chunks), expected)
    assert runner._prompts.nbytes == expected.nbytes + (2 * drafter_copy(known).nbytes if known else 0)
    # Add the real checkpoint without touching target pages. The larger input
    # history goes away, but a concurrent borrower can finish using its copy.
    borrower.drafter.copies[512] = drafter_copy(512)
    run.caught_up()
    run.close()
    other, run = _begin(runner)
    assert other.drafter.copy.prefix_len == 512 and other.drafter.inputs is None
    assert runner._prompts.nbytes == drafter_copy(512).nbytes + (drafter_copy(known).nbytes if known else 0)
    run.close()
    runner._prompts.clear()
    assert runner._prompts.nbytes == 0
    np.testing.assert_array_equal(np.concatenate(history.chunks), expected)


@pytest.mark.parametrize("known", [0, 256])
@pytest.mark.parametrize("abort", [False, True])
def test_replay_feeds_each_shifted_row_once_and_cleans_up(monkeypatch, known, abort):
    from hipengine.core.memory import DeviceBuffer
    from hipengine.generation import qwen35_gguf_mtp2 as mtp
    from hipengine.runtime import gguf_linear as linear
    from hipengine.runtime.gguf_launch_policy import LaunchDecisionOwner, production_profile_enabled
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession

    runner = prompt_runner()
    # Replay runs before target prefill. The packed owner, not the leased slot,
    # supplies the projection settings that a live prompt sink would inherit.
    def settings():
        return (production_profile_enabled(), linear.gguf_wmma_prefill_enabled(),
                linear.gguf_gemv_decode_enabled(), linear.prefill_f16_staging_enabled())

    original = settings()
    owner = runner._resident_batch_owner = object.__new__(Qwen35GGUFResidentSession)
    owner.runner = object()
    owner.launch_decision_owner = LaunchDecisionOwner(production=not original[0])
    owner.use_wmma_prefill, owner.use_gemv_decode = not original[1], not original[2]
    owner.use_pack8_moe_prefill = owner.use_wide_f16_activation = owner.use_iq_dense_mmq = False
    owner._prefill_f16_staging_context = lambda **_: linear.prefill_f16_staging_session(not original[3])
    carry = bytes(4)
    if known:
        previous = drafter_copy(known)
        previous.hidden[:] = [1, 2, 3, 4]
        carry = previous.hidden.tobytes()
        store_prompt(runner, TOKENS[:known], (3,), drafter=previous)
    data = np.arange((len(TOKENS) - known) * 4, dtype=np.uint8).reshape(-1, 4)
    _publish_plain(runner, _plain(runner), data)
    row, run = _begin(runner)
    row.request_id, row.prefix_reused_tokens, row.prompt_run = 7, run.start, run
    row.drafter.ends = run.ends
    buffers, positions, snapshots, restored = {}, [], [], []

    allocations = []

    def allocate(n):
        allocations.append(n)
        block = np.empty(n, np.uint8)
        buffers[block.ctypes.data] = block
        return block.ctypes.data

    def enqueue(request_id, tokens, *, position_start, target_hidden_base_ptr, hidden_stride_bytes, stream):
        assert request_id == 7 and hidden_stride_bytes == 4 and stream == 0
        if position_start < run.start:
            assert settings() == tuple(not flag for flag in original)
        for i, token in enumerate(tokens):
            positions.append((position_start + i, token, ctypes.string_at(target_hidden_base_ptr + i * 4, 4)))

    def snapshot(request_id, *, prefix_len, boundary_hidden):
        snapshots.append((prefix_len, ctypes.string_at(boundary_hidden.ptr, 4)))
        return drafter_copy(prefix_len)

    def transform(src, weight, dst, *, rows, **kwargs):
        assert rows <= 13
        values = np.ctypeslib.as_array((ctypes.c_uint8 * (rows * 4)).from_address(src))
        buffers[dst][:rows * 4] = values ^ 123

    runtime = SimpleNamespace(malloc=allocate, free=buffers.pop, memset=ctypes.memset,
                              memcpy=lambda dst, src, n, kind: ctypes.memmove(dst, src, n),
                              memcpy_async=lambda dst, src, n, kind, stream: ctypes.memmove(dst, src, n))
    executor = SimpleNamespace(hidden_size=2, max_requests=1, enqueue_prompt_rows=enqueue,
                               restore_prefix_state=lambda copy, rid, at: restored.append((copy.prefix_len, rid, at)),
                               snapshot_prefix_state=snapshot)
    provider = SimpleNamespace(executor=executor, reset_request=lambda rid: None, release_request=lambda rid: None)
    runner.generator._acquire_dense_mtp_draft_provider = lambda *a, **kw: (provider, 123, False)
    runner.generator._release_mtp_draft_runner = lambda *a: None
    weights = SimpleNamespace(root=lambda name: SimpleNamespace(
        allocation=lambda: SimpleNamespace(tensor=SimpleNamespace(ptr=123))), config=SimpleNamespace(rms_norm_eps=1e-6))
    storage = np.empty(13 * 4, np.uint8)
    row.lease = SimpleNamespace(session=SimpleNamespace(
        runtime=runtime, runner=SimpleNamespace(weights=weights, hidden_size=2),
        _prefill_hidden_a=DeviceBuffer(storage.ctypes.data, storage.nbytes),
        target_layout=SimpleNamespace(max_sequence_length=1024)))
    runner._rows[7] = row
    monkeypatch.setattr(mtp, "gguf_rmsnorm_bf16_f32_weight", transform)
    adapter = mtp.Qwen35GGUFMTP2Adapter(runner, enabled=True, target_verify_mode="native", candidate_budget=2)
    adapter.register_request(7, 2)

    def check():
        if abort and len(positions) >= 13:
            raise TimeoutError("deadline")

    if abort:
        with pytest.raises(TimeoutError, match="deadline"):
            adapter.begin_prompt_streaming((7,), checkpoints={7: check})
        assert not snapshots and _begin(runner)[0].drafter.inputs is not None
    else:
        (sink,) = adapter.begin_prompt_streaming((7,), checkpoints={7: check})
        assert sink.consumed_rows == 512 - known
        assert restored == ([(known, 7, known)] if known else [])
        sink.consume(request_id=7, chunk_start=512 - known, hidden_ptr=data[-1].ctypes.data, rows=1, stream=0)
        expected = [carry, *(bytes(x ^ 123) for x in data[:-1])]
        assert positions == [(i + known, 1, hidden) for i, hidden in enumerate(expected)]
        assert snapshots == [(512, expected[-1])]
        assert _begin(runner)[0].drafter.copy.prefix_len == 512
        adapter.finish_prompt_streaming((7,), success=False)
    assert settings() == original
    run.close()
    assert not buffers and not adapter._prompt_streaming_sinks and not adapter._provider_groups
    assert allocations == [storage.nbytes, 4]  # Normalization scratch and carry; no extra replay plane.


def test_plain_extension_keeps_the_whole_input_even_after_the_first_entry_is_evicted():
    runner = prompt_runner(limit=3200)
    first = _plain(runner)
    data = np.arange(769 * 4, dtype=np.uint8).reshape(-1, 4)
    _publish_plain(runner, first, data[:513])
    longer = (1,) * 769
    second = _plain(runner, longer)
    assert second.prefix_reused_tokens == 512
    _publish_plain(runner, second, data[512:])
    assert stored(runner) == [longer[:768]]
    hit, run = _begin(runner, longer)
    assert run.start == 768
    np.testing.assert_array_equal(np.concatenate(hit.drafter.inputs.chunks), data[:-1])
    runner._prompts.clear()
    hit.drafter.copies[768] = drafter_copy(768)
    run.caught_up()  # Do not resurrect pages after eviction.
    assert runner._prompts.nbytes == 0 and not stored(runner)
    run.close()


def test_plain_prefill_never_stores_a_hole_or_exceeds_the_host_limit():
    for limit in (2047, 2048, 9000):
        runner = prompt_runner(limit=limit)
        row = _plain(runner)
        sink = runner._plain_prompt_sink(row)
        if limit < 2048:
            assert sink is None
        else:
            assert sink is not None
            data = np.ones((256, 4), np.uint8)
            sink.consume(request_id=7, chunk_start=256, hidden_ptr=data.ctypes.data, rows=256, stream=0)
        row.prompt_run.done(512)
        row.prompt_run.close()
        hit, run = _begin(runner)
        assert run.start == 512 and hit.drafter.inputs is None
        assert runner._prompts.nbytes == 0
        run.close()


@pytest.mark.parametrize("failure", [*FAULTS, "device OOM", "host OOM"])
def test_a_failed_plain_copy_never_publishes_partial_rows(failure):
    runner = prompt_runner()
    row = _plain(runner)
    sink = runner._plain_prompt_sink(row)
    data = np.ones((256, 4), np.uint8)
    sink.consume(request_id=7, chunk_start=0, hidden_ptr=data.ctypes.data, rows=256, stream=0)
    assert sink.cursor == 256 and sink.pending
    error = {**FAULTS, "device OOM": shortage, "host OOM": MemoryError}[failure]()

    def fail(*args):
        raise error

    row.lease.session.runtime.memcpy = fail
    if failure in FAULTS:
        with pytest.raises(type(error)) as caught:
            sink.consume(request_id=7, chunk_start=256, hidden_ptr=data.ctypes.data, rows=256, stream=0)
        assert caught.value is error
        runner._finish_mtp2_prompt_streaming((row,), (sink,), success=False)
        assert row.drafter.capture is None
    else:
        sink.consume(request_id=7, chunk_start=256, hidden_ptr=data.ctypes.data, rows=256, stream=0)
        assert not sink.pending and not sink.chunks
        row.prompt_run.done(512)
        hit, run = _begin(runner)
        assert run.start == 512 and hit.drafter.inputs is None
        run.close()
    row.prompt_run.close()
    assert runner._prompts.nbytes == 0


def test_plain_prefills_share_one_pending_host_budget_and_release_it_at_publication():
    runner = prompt_runner(limit=3000)
    first = _plain(runner)
    second = _plain(runner, (2,) * len(TOKENS))
    second.request_id = 8
    runner._rows = {7: first, 8: second}
    sink = runner._plain_prompt_sink(first)
    assert sink is not None
    assert runner._plain_prompt_sink(second) is None
    first.lease.session.position = len(first.prompt_ids)
    first.prefill_ms = first.prefill_chunk_count = 0
    runner._publish_prefill(first, 1.0)
    assert first.drafter.capture is None
    assert runner._plain_prompt_sink(second) is not None


@pytest.mark.parametrize("sampled", [False, True])
def test_a_plain_sink_stops_at_the_last_reusable_row(monkeypatch, sampled):
    """Do not run the full last layer for a plain suffix that nobody can reuse."""

    runner = prompt_runner()
    row = _plain(runner, (1,) * 555)
    row.slot = row.resumable_prefill = row.incremental_prefill = None
    row.native_sampler = False
    row.prefill_ms = row.prefill_chunk_count = row.prefill_tokens_seen = 0
    session = row.lease.session
    session.position = 0
    seen = []

    def prefill(prompts, **kwargs):
        (chunk,) = prompts
        (sink,) = kwargs.get("target_hidden_chunk_sinks", (None,))
        seen.append((session.position, len(chunk), sink is not None))
        if sink is not None:
            data = np.ones((len(chunk), 4), dtype=np.uint8)
            sink.consume(request_id=row.request_id, chunk_start=session.position,
                         hidden_ptr=data.ctypes.data, rows=len(chunk), stream=0)
        session.position += len(chunk)
        return [SimpleNamespace(logits=[1., 2.], token_id=1)]

    session.prefill_batch_native = prefill
    monkeypatch.setattr(runner, "_prepare_sampled_prefill", lambda row: (None, None))
    monkeypatch.setattr(runner, "_finish_sampled_prefill", lambda *args, **kw: None)
    monkeypatch.setattr(runner, "_finish_native_prefill", lambda *args, **kw: None)
    if sampled:
        runner._prefill_sampled_chunk(row, row.prompt_ids, final_chunk=True)
    else:
        for chunk in (row.prompt_ids[:512], row.prompt_ids[512:]):
            row.prefill_tokens_seen += len(chunk)
            runner._prefill_native_chunk(row, chunk, final_chunk=session.position == 512)
    row.prompt_run.close()
    assert seen == [(0, 512, True), (512, 43, False)]
    assert runner._prompts.nbytes == 512 * 4
    assert row.drafter.capture is None


def test_a_plain_sink_cannot_start_after_the_target_passed_the_first_row():
    runner = prompt_runner()
    row = _plain(runner)
    row.lease.session.position = 256
    assert runner._plain_prompt_sink(row) is None


def test_a_passive_copy_neither_hides_a_refused_provider_nor_owns_a_draft_slot():
    runner = prompt_runner()
    plain = _plain(runner)
    active = SimpleNamespace(request_id=8, request=SimpleNamespace(), mtp2_candidate_budget=3)
    rows = (plain, active)
    adapter = runner._mtp2_adapter
    adapter.begin_prompt_streaming = lambda ids, **kw: (None,)
    assert runner._begin_mtp2_prompt_streaming(rows) == (None, None)
    assert plain.drafter.capture is None

    closed, provider_sink = [], object()
    adapter.begin_prompt_streaming = lambda ids, **kw: (provider_sink,)
    adapter.finish_prompt_streaming = lambda ids, **kw: closed.append((ids, kw["success"]))
    sinks = runner._begin_mtp2_prompt_streaming(rows)
    assert sinks == (plain.drafter.capture, provider_sink) and sinks[0] is not None
    runner._finish_mtp2_prompt_streaming(rows, sinks, success=False)
    assert closed == [((8,), False)]
    assert plain.drafter.capture is None
    assert runner._plain_prompt_sink(plain) is not sinks[0]


def test_plain_prefill_without_a_future_drafter_or_boundary_copies_nothing():
    runner = prompt_runner()
    assert runner._plain_prompt_sink(_plain(runner, TOKENS[:128])) is None
    runner._prompts.mode = "off"
    assert runner._plain_prompt_sink(_plain(runner)) is None
    runner._prompts.mode = "radix"
    row = _plain(runner)
    runner._engine_loop_config = SimpleNamespace(speculative_mtp_serving="off")
    assert runner._plain_prompt_sink(row) is None


def test_a_prompt_that_starts_cold_has_a_drafter_that_starts_cold():
    row, run = _begin(prompt_runner())
    assert (run.start, row.drafter.start, row.drafter.copy) == (0, 0, None)


def test_a_drafter_that_was_behind_is_stored_when_it_has_caught_up():
    """A request without drafts stored the prompt. The next one adds the drafter's state, and copies nothing else."""

    runner, copied = prompt_runner(), []
    store_prompt(runner, TOKENS[:512], (3, 4), nbytes=10)
    before = runner._prompts.nbytes
    store_prompt(runner, TOKENS[:512], (3, 4), drafter=drafter_copy(512), close=lambda: copied.append(1))
    assert stored(runner) == [TOKENS[:512]] and not copied and runner._prompts.counts["saves"] == 1
    assert runner._prompts.nbytes == before + drafter_copy(512).nbytes
    assert _begin(runner)[0].drafter.copy.prefix_len == 512


def test_where_the_drafter_is_asked_to_stop_is_where_the_prompt_is_stored():
    runner = prompt_runner()
    row, run = _begin(runner)
    assert run.ends() == [512]
    run.close()
    assert run.ends() == []


def test_a_copy_that_no_stored_prompt_took_goes_with_its_request():
    """No room for the target's state: the drafter's alone is of no use."""

    runner = prompt_runner(limit=5)
    store_prompt(runner, TOKENS[:512], (3, 4), nbytes=10, drafter=drafter_copy(512))
    assert stored(runner) == [] and runner._prompts.nbytes == 0


def test_copies_have_one_limit_on_the_host_and_none_on_the_device():
    one = drafter_copy(256).nbytes
    runner = prompt_runner(limit=2 * one + 1)
    for token in range(1, 5):
        store_prompt(runner, (token,) * 256, (token,), drafter=drafter_copy(256))
        assert runner._prompts.nbytes <= runner._prefix_host_bytes_limit
    assert stored(runner) == [(3,) * 256, (4,) * 256]
    assert runner._retained_prefix_device_bytes(runner._prompts.states()) == 0
    assert isinstance(_begin(runner, (4,) * 300)[0].drafter.copy.rows[0], np.ndarray)


def test_plain_prefix_before_the_header_can_leave_one_token_on_a_shorter_request(monkeypatch):
    monkeypatch.setattr(prompt_reuse, "HEADER_TOKENS", 8)
    runner = prompt_runner()
    for length, start, stop in ((513, 0, 256), (529, 256, 512)):
        row = _plain(runner, (1,) * length)
        assert (row.prompt_run.start, row.prompt_run.last) == (start, stop)
        _publish_plain(runner, row, np.ones((length - start, 4), dtype=np.uint8))
    row, run = _begin(runner, TOKENS)
    try:
        assert run.start == 512 and run.last == 256
        assert sum(len(chunk) for chunk in row.drafter.inputs.chunks) == 512
    finally:
        run.close()


@pytest.mark.parametrize("length, last", [(512, 256), (519, 256), (520, 512), (263, 0)])
def test_a_prompt_that_ends_in_its_header_is_stored_a_step_before(monkeypatch, length, last):
    monkeypatch.setattr(prompt_reuse, "HEADER_TOKENS", 8)
    row, run = _begin(prompt_runner(), (1,) * length)
    assert (run.last, run.ends()) == (last, [last] if last else [])
