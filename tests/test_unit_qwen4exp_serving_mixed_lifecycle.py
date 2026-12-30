"""Shared Flash-Next target serving lifecycle through the resident scheduler.

Every test here drives the real resident surface: ``SubmitPollTextGenerator``
builds a real ``Qwen4ExpResidentServingRunner``, a real
``Qwen4ExpARBatchOwner`` and a real ``ResidentEngineLoop``, then each tick runs
the scheduler's own admission, prefill, plan, decode and reclaim path. Only the
device work is replaced:

* the c1 staging runner, the shared batch runner and the draft runner are the
  shared fakes from ``tests/_qwen4exp_ar_batch_fixtures.py``;
* a draft is a deterministic host chain, and ``_CheckedBatch`` accepts all of
  it, so a test decides what a cycle commits.

The assertions are control, not arithmetic: which request ids one shared pass
committed, how many target inputs each request contributed, that a forced K0
pass publishes the target's own row token once, that a cancelled peer rolls the
whole pass back without publishing, that the freed slot is reused by the next
arrival, and that an EOS or stop token in the middle of a chain stops the cycle
instead of publishing the rest of the chain. The last check in every test
compares the scheduler's published token events with the request's committed
output, so a duplicated or dropped publication fails.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from hipengine.generation.deadline import GenerationCancellationToken
from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
AR_BATCH_ENV = "HIPENGINE_QWEN4_EXP_AR_BATCH"
from hipengine.generation.registry import GenerationRequest
from tests._qwen4exp_ar_batch_fixtures import (
    VOCAB,
    FakeBatchRunner,
    FakeC1Runner,
    FakeDraft,
    FakeMTPProvider,
    make_generator,
)

#: The fake tokenizer's end-of-sequence id.
EOS = VOCAB - 1
#: First token id the host target emits. Target tokens stay above every
#: prompt-derived root (``sum(prompt) % 50``) so a published duplicate is visible,
#: and below the vocabulary so a host-sampled row's argmax round-trips exactly.
FIRST_TARGET_TOKEN = 30
#: A stop-token id that is distinct from EOS and from every emitted target token.
STOP_TOKEN = VOCAB - 2


class _Pass:
    """One pass of the batch, as the tests look at it."""

    def __init__(self, harness: "_Lifecycle", batch, requests) -> None:
        by_slot = {batch_lease[0]: request_id for request_id, batch_lease in harness.leases().items()}
        self.request_ids = tuple(by_slot[slot] for slot, _, _ in requests)
        self.candidate_counts = tuple(len(tokens) - 1 for _, _, tokens in requests)
        self.total_rows = sum(len(tokens) for _, _, tokens in requests)
        self.truth: dict[int, tuple[int, ...]] = {}
        self.depths: tuple[int, ...] | None = None
        self.aborted = False


class _CheckedBatch(FakeBatchRunner):
    """Accepts every draft, then goes on with the next fresh token."""

    harness: "_Lifecycle"

    def check(self, requests, **kwargs):
        shared = _Pass(self.harness, self, requests)
        self.harness.passes.append(shared)
        for request_id, (slot, _, tokens) in zip(shared.request_ids, requests, strict=True):
            shared.truth[request_id] = (*tokens[1:], self.harness.emit())
        by_slot = {slot: shared.truth[request_id]
                   for request_id, (slot, _, _) in zip(shared.request_ids, requests, strict=True)}
        self.answer = lambda slot, tokens: by_slot[slot]
        self.on_check = None if self.harness.on_verify is None else (lambda: self.harness.on_verify(shared))
        return super().check(requests, **kwargs)

    def commit_check(self, kept):
        super().commit_check(kept)
        self.harness.passes[-1].depths = tuple(count - 1 for count in kept)

    def discard_check(self):
        if self._checking is not None:
            self.harness.passes[-1].aborted = True
        super().discard_check()


class _Lifecycle:
    """One resident scheduler over fake device owners and a host target pass."""

    def __init__(self, monkeypatch, *, capacity: int, chain=None) -> None:
        self.passes: list[_Pass] = []
        self.published: dict[int, list[int]] = {}
        self.submissions: dict[int, object] = {}
        self.on_verify = None
        self._next_token = FIRST_TARGET_TOKEN
        self._chain = chain
        monkeypatch.delenv(AR_BATCH_ENV, raising=False)
        monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.check_kernels", lambda *args: ("kernels",))
        monkeypatch.setattr(
            "hipengine.runtime.qwen4_exp_batch_runner.Qwen4ExpGGUFBatchRunner",
            type("Batch", (_CheckedBatch,), {"harness": self}),
        )
        monkeypatch.setattr(
            "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
            lambda *args, **kwargs: FakeC1Runner(bias=10),
        )
        monkeypatch.setattr(
            "hipengine.generation.qwen4_exp_serving_mtp.Qwen4ExpGGUFMTPDraftRunner",
            lambda *args, **kwargs: self.draft(),
        )
        self.generator = make_generator()
        self.generator._speculative_provider = FakeMTPProvider()
        self.generator._speculative_provider.draft = self.draft()
        self.driver = SubmitPollTextGenerator(
            self.generator,
            config=EngineLoopConfig(
                max_active_requests=capacity,
                max_prefill_chunk_tokens=8,
                prefill_decode_policy="protect_ttft",
            ),
        )
        self.native = self.generator._resident_model_runner
        self.fake = self.native._ar_batch.runner
        self.fake.runtime = SimpleNamespace(device_synchronize=lambda: None)

    # -- host stand-ins ---------------------------------------------------

    def emit(self) -> int:
        token = self._next_token
        self._next_token += 1
        if token >= VOCAB:
            raise AssertionError("the host target ran out of in-vocabulary tokens")
        return token

    def chain(self, root_token: int, count: int) -> tuple[int, ...]:
        """The draft chain a test wants, or one fresh target token per depth."""

        if self._chain is not None:
            return tuple(self._chain(self, root_token, count))
        return tuple(self.emit() for _ in range(count))

    def draft(self) -> FakeDraft:
        draft = FakeDraft()
        draft.chain = self.chain
        return draft

    def leases(self) -> dict[int, tuple[int, int]]:
        batch = self.native._ar_batch
        return {request_id: batch.lease(request_id) for request_id in batch.live_request_ids}

    # -- driver surface ---------------------------------------------------

    def submit_speculative(self, prompt, *, max_tokens, **kwargs) -> int:
        request = GenerationRequest(
            prompts=(prompt,), max_tokens=max_tokens, temperature=0.0, top_p=1.0,
            ignore_eos=kwargs.pop("ignore_eos", True), **kwargs,
        )
        return self._record(self.driver.submit_speculative_detailed(request))

    def submit_plain(self, prompt, *, max_tokens, **kwargs) -> int:
        request = GenerationRequest(
            prompts=(prompt,), max_tokens=max_tokens, temperature=0.0, top_p=1.0,
            ignore_eos=kwargs.pop("ignore_eos", True), **kwargs,
        )
        return self._record(self.driver.submit_detailed(request))

    def _record(self, submission) -> int:
        request_id = int(submission.request_ids[0])
        self.submissions[request_id] = submission
        return request_id

    def poll(self, ticks: int = 1):
        events = self.driver.poll(max_ticks=ticks)
        for event in events:
            if event.kind == "token":
                self.published.setdefault(int(event.request_id), []).append(
                    int(event.token_id)
                )
        return events

    def poll_until_complete(self, request_ids, *, limit: int = 24) -> None:
        wanted = tuple(int(request_id) for request_id in request_ids)
        for _ in range(limit):
            if all(
                self.driver.generation_complete(self.submissions[request_id])
                for request_id in wanted
            ):
                return
            self.poll()
        raise AssertionError(f"requests {list(wanted)} did not complete in {limit} ticks")

    def output(self, request_id: int):
        return self.driver.take_result(self.submissions[int(request_id)])[0]

    def close(self) -> None:
        self.driver.close()

    # -- assertions -------------------------------------------------------

    def assert_published_once(self, request_id: int, output) -> None:
        """The scheduler published the committed ids, in order, each one once."""

        request_id = int(request_id)
        published = tuple(self.published[request_id])
        assert published == tuple(output.generated_token_ids)
        assert len(set(published)) == len(published), "a token was published twice"


def test_forced_k0_pass_publishes_one_target_row_per_due_request(monkeypatch):
    """Out of chain room, the group still advances through one shared K0 pass."""

    lifecycle = _Lifecycle(monkeypatch, capacity=2)
    try:
        mixed = lifecycle.submit_speculative((1, 2), max_tokens=5)
        peer = lifecycle.submit_plain((3, 4), max_tokens=5)
        lifecycle.poll(ticks=1)  # admit both rows
        mixed_slot, _ = lifecycle.native._ar_batch.lease(mixed)
        peer_slot, _ = lifecycle.native._ar_batch.lease(peer)
        lifecycle.poll_until_complete((mixed, peer))

        k0 = lifecycle.passes[-1]
        # The previous tick did propose, so this pass is forced, not incidental:
        # the mixed row has one token of output room left and cannot verify a chain.
        assert lifecycle.passes[-2].candidate_counts == (2, 0)
        assert k0.request_ids == (mixed, peer)
        assert k0.candidate_counts == (0, 0)
        assert k0.total_rows == 2
        assert k0.depths == (0, 0)
        assert not k0.aborted
        assert lifecycle.native._last_mixed_pass["candidate_counts"] == [0, 0]
        assert lifecycle.native._last_mixed_pass["committed_input_rows"] == [1, 1]
        # The pass's row token is published exactly once per request. The mixed
        # row publishes it in the pass (it is its last token); an AR peer
        # publishes the token the pass produced on its next decode.
        for request_id in (mixed, peer):
            assert lifecycle.published[request_id].count(k0.truth[request_id][0]) == 1
        assert lifecycle.published[mixed][-1] == k0.truth[mixed][0]

        outputs = {request_id: lifecycle.output(request_id) for request_id in (mixed, peer)}
        assert len(outputs[mixed].generated_token_ids) == 5
        assert len(outputs[peer].generated_token_ids) == 5
        assert outputs[mixed].finish_details.reason == "length"
        assert outputs[peer].finish_details.reason == "length"
        for request_id, output in outputs.items():
            lifecycle.assert_published_once(request_id, output)
        # The mixed row never took a one-token AR batch step: every batch step
        # in the run was the AR peer's own single row.
        assert {call[0] for call in lifecycle.fake.step_calls} == {(peer_slot,)}
        assert mixed_slot != peer_slot
    finally:
        lifecycle.close()


def test_late_first_root_is_published_beside_a_running_mixed_row(monkeypatch):
    """A row admitted mid-flight gets its root without stalling the mixed row."""

    lifecycle = _Lifecycle(monkeypatch, capacity=2)
    try:
        mixed = lifecycle.submit_speculative((1, 2), max_tokens=8)
        lifecycle.poll(ticks=2)
        assert lifecycle.native._row(mixed).generated_ids
        # The prompt's initial root is emitted by decode_batch, never by a pass.
        assert lifecycle.passes == []

        peer = lifecycle.submit_plain((3, 4), max_tokens=6)
        lifecycle.poll(ticks=1)  # prefill the arrival
        assert not lifecycle.native._row(peer).generated_ids

        lifecycle.poll(ticks=1)  # first tick where both rows are due
        arrival = lifecycle.passes[-1]
        assert arrival.request_ids == (mixed,)
        assert arrival.candidate_counts == (2,)
        assert arrival.total_rows == 3
        assert arrival.depths == (2,)
        # The mixed row kept its chain while the peer's root was published by
        # exactly one single-row batch step.
        peer_root = list(lifecycle.native._row(peer).generated_ids)
        assert len(peer_root) == 1
        assert len(lifecycle.fake.step_calls) == 1
        assert lifecycle.fake.step_calls[0][2] == (peer_root[0],)
        assert len(lifecycle.fake.step_calls[0][0]) == 1

        lifecycle.poll(ticks=1)  # both rows ready: one shared width-2 pass
        shared = lifecycle.passes[-1]
        assert shared.request_ids == (mixed, peer)
        assert shared.candidate_counts == (2, 0)
        assert shared.total_rows == 4
        assert shared.depths == (2, 0)
        assert lifecycle.native._last_mixed_pass["request_width"] == 2
        assert lifecycle.native._last_mixed_pass["committed_input_rows"] == [3, 1]

        lifecycle.poll_until_complete((mixed, peer))
        for request_id in (mixed, peer):
            lifecycle.assert_published_once(request_id, lifecycle.output(request_id))
    finally:
        lifecycle.close()


def test_a_peer_cancelled_during_a_pass_ends_after_it_and_its_slot_is_used_again(monkeypatch):
    """The other request keeps what the pass gave it."""

    lifecycle = _Lifecycle(monkeypatch, capacity=2)
    try:
        mixed = lifecycle.submit_speculative((1, 2), max_tokens=16)
        lifecycle.poll(ticks=2)
        token = GenerationCancellationToken()
        peer = lifecycle.submit_plain((3, 4), max_tokens=6, cancellation_token=token)
        lifecycle.poll(ticks=2)  # prefill the peer, then publish its first root
        peer_root = list(lifecycle.native._row(peer).generated_ids)
        assert len(peer_root) == 1
        peer_slot, peer_owner = lifecycle.native._ar_batch.lease(peer)
        before = len(lifecycle.published[mixed])
        passes_before = len(lifecycle.passes)

        def cancel_peer(target):
            # The cancellation lands while the shared target pass is running,
            # after every due row was projected into the same layout.
            if peer in target.request_ids:
                lifecycle.on_verify = None
                token.cancel()

        lifecycle.on_verify = cancel_peer
        lifecycle.poll(ticks=1)
        cancelled = lifecycle.passes[passes_before]
        assert cancelled.request_ids == (mixed, peer)
        assert not cancelled.aborted and cancelled.depths == (2, 0)
        assert len(lifecycle.published[mixed]) == before + 3
        peer_tokens = list(lifecycle.published[peer])
        assert peer_tokens[:1] == peer_root and len(peer_tokens) == 2
        lifecycle.poll(ticks=1)  # The cancellation is acted on before the next pass.
        assert lifecycle.passes[-1].request_ids == (mixed,)
        assert lifecycle.native._ar_batch.lease(peer) is None
        assert (peer_slot, peer_owner) in lifecycle.fake.release_calls
        assert lifecycle.fake.owners_of((peer_slot,)) == (0,)

        survivor = lifecycle.passes[-1]
        assert survivor.depths is not None and len(lifecycle.published[mixed]) > before + 3

        # The freed slot goes to the next arrival with a fresh owner token.
        arrival = lifecycle.submit_plain((5, 6), max_tokens=4)
        lifecycle.poll(ticks=2)
        reused = lifecycle.native._ar_batch.lease(arrival)
        assert reused is not None
        assert reused[0] == peer_slot
        assert reused[1] != peer_owner
        assert lifecycle.fake.owners_of((peer_slot,)) == (reused[1],)

        lifecycle.poll_until_complete((mixed, arrival))
        cancelled_output = lifecycle.output(peer)
        assert cancelled_output.finish_details.cancelled
        assert cancelled_output.generated_token_ids == tuple(peer_tokens)
        lifecycle.assert_published_once(peer, cancelled_output)
        for request_id in (mixed, arrival):
            lifecycle.assert_published_once(request_id, lifecycle.output(request_id))
        # The reused slot carried the new request, not the cancelled one.
        assert lifecycle.native._ar_batch.lease(arrival) is None
        assert (peer_slot, reused[1]) in lifecycle.fake.release_calls
    finally:
        lifecycle.close()


def test_the_others_go_on_when_the_only_drafting_request_is_cancelled_beside_an_arrival(monkeypatch):
    """The pass loses its last drafter while a third request still waits for its first token."""

    lifecycle = _Lifecycle(monkeypatch, capacity=3)
    try:
        token = GenerationCancellationToken()
        # Three tokens leave no room for a draft in the second pass, so the group decodes plainly.
        drafting = lifecycle.submit_speculative((1, 2), max_tokens=5, cancellation_token=token)
        peer = lifecycle.submit_plain((3, 4), max_tokens=9)
        for _ in range(12):
            lifecycle.poll()
            if len(lifecycle.native._row(drafting).generated_ids) == 4:
                break
        else:
            raise AssertionError("the drafting request never came to its last token")
        arrival = lifecycle.submit_plain((5, 6), max_tokens=4)
        lifecycle.poll()  # reads the prompt of the arrival
        assert not lifecycle.native._row(arrival).generated_ids

        begin, passes = lifecycle.native._mixed_transaction, len(lifecycle.passes)

        def cancel(plan, *args):
            assert plan.request_ids == (drafting, peer)
            lifecycle.native._mixed_transaction = begin
            token.cancel()  # Between the look at the scheduler's row set and the pass.
            return begin(plan, *args)

        lifecycle.native._mixed_transaction = cancel
        lifecycle.poll_until_complete((peer, arrival))
        assert lifecycle.native._mixed_transaction == begin and len(lifecycle.passes) == passes
        assert lifecycle.output(drafting).finish_details.cancelled
        for request_id, count in ((peer, 9), (arrival, 4)):
            output = lifecycle.output(request_id)
            assert len(output.generated_token_ids) == count
            lifecycle.assert_published_once(request_id, output)
    finally:
        lifecycle.close()


@pytest.mark.parametrize("drafts", [True, False])
@pytest.mark.parametrize("max_tokens", [3, 4, 5, 7])
def test_a_stream_ends_with_the_report_of_the_complete_answer(monkeypatch, max_tokens, drafts):
    """Whether the last token comes from a pass with drafts, from one without, or from a pass where others draft."""

    from hipengine.generation.engine_service import EngineService

    def request(prompt, tokens):
        return GenerationRequest(prompts=(prompt,), max_tokens=tokens, temperature=0.0, top_p=1.0, ignore_eos=True)

    lifecycle = _Lifecycle(monkeypatch, capacity=2)
    service = EngineService(lifecycle.driver, idle_wait_seconds=0.0)

    def wait_for_the_second_request(_):
        lifecycle.on_verify = None
        end = time.monotonic() + 5
        while service._commands.empty() and time.monotonic() < end:
            time.sleep(0.0005)

    lifecycle.on_verify = wait_for_the_second_request
    try:
        service.submit_speculative_child(request((1, 2), 12))
        if drafts:
            handle = service.submit_speculative_child(request((3, 4), max_tokens), streaming=True)
        else:
            handle, = service.submit_children((request((3, 4), max_tokens),), streaming=True)
        last = list(handle.iter_chunks())[-1]
        report = handle.result().telemetry.diagnostics
        assert last.finish_details.reason == "length"
        assert report["physical_target_rows"] > 0
        assert last.telemetry.diagnostics == report
    finally:
        service.close()


@pytest.mark.parametrize("terminal", ["eos", "stop"])
def test_terminal_token_in_the_middle_of_a_chain_stops_the_cycle(monkeypatch, terminal):
    """A terminal candidate ends the cycle before the rest of the chain commits."""

    terminal_id = EOS if terminal == "eos" else STOP_TOKEN

    def chain(lifecycle, root_token, count):
        del root_token
        # The first candidate is terminal. The plan still prepares every depth,
        # so a cycle that consumed more than its root row would publish the rest.
        return (terminal_id, *tuple(lifecycle.emit() for _ in range(count - 1)))

    lifecycle = _Lifecycle(monkeypatch, capacity=2, chain=chain)
    try:
        # A stop token is a sampler processor, so that row is host-sampled: the
        # pass's one-hot logits are what make its argmax the row token exactly.
        terminal_request = (
            {"ignore_eos": False}
            if terminal == "eos"
            else {"stop_token_ids": (terminal_id,)}
        )
        mixed = lifecycle.submit_speculative((1, 2), max_tokens=8, **terminal_request)
        peer = lifecycle.submit_plain((3, 4), max_tokens=3)
        lifecycle.poll_until_complete((mixed, peer))

        finished = lifecycle.passes[-1]
        assert finished.request_ids == (mixed, peer)
        assert finished.candidate_counts == (2, 0)
        # Only the root row was committed: the terminal candidate ended the cycle
        # with the second candidate never consumed or published.
        assert finished.depths == (0, 0)
        assert not finished.aborted
        assert finished.truth[mixed][0] == terminal_id
        output = lifecycle.output(mixed)
        assert output.finish_details.reason == terminal
        assert output.generated_token_ids[-1] == terminal_id
        assert output.generated_token_ids.count(terminal_id) == 1
        # The terminal token is published once and held out of the visible text.
        assert output.text == ":".join(
            str(token) for token in output.generated_token_ids[:-1]
        )
        lifecycle.assert_published_once(mixed, output)
        lifecycle.assert_published_once(peer, lifecycle.output(peer))
    finally:
        lifecycle.close()
