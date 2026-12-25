"""A failed speculative cycle, seen from the client.

The engine loop, the staged delegation, the recovery decision and the containment
are the real ones. Only the device is a toy: the n-th token of request r is always
``1000 * r + n``, however it is produced, so a lost or repeated token shows.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from hipengine.core.hip import HipError
from hipengine.generation.batch_scheduler import GeneratedToken
from hipengine.generation.engine_loop import GenerationExecutionFailed, ResidentEngineLoop
from hipengine.generation.speculative_failure import (
    CycleRecovery,
    TargetReplayOwnershipError,
    contain_cycle_failure,
)
from hipengine.speculative.delegation import StagedAdapterDelegation
from hipengine.speculative.transaction import SpecCycleResult
from tests.test_unit_specdec2_engine_frontier import _StagedCycleRunner

DEPTH = 2


class _Adapter(CycleRecovery):
    """Facts and mechanics of the toy device. The policy is ``CycleRecovery``'s."""

    def __init__(self, owner) -> None:
        self.owner, self._disabled_requests = owner, set()
        self.shapes = _StagedCycleRunner()  # builds valid capabilities, claims and graphs
        self._active_claims, self.undo = None, {}
        self.cycles: list[tuple[int, ...]] = []  # every attempt, failed or not
        self.committed: list[tuple[int, ...]] = []
        self.fail_at: Counter = Counter()
        self.error: type[BaseException] = RuntimeError
        self.broken_undo: set[int] = set()

    def reach(self, point: str) -> None:
        if self.fail_at[point]:
            self.fail_at[point] -= 1
            raise self.error(f"failed at {point}")

    def capability(self, semantics):
        if any(row.request_id in self._disabled_requests for row in semantics):
            return None
        return self.shapes.speculative_capability(semantics)

    def claims_fit(self, plan) -> bool:
        return self._active_claims is None  # like the production adapters

    @property
    def staged_frontier(self) -> bool:
        self.reach("frontier")
        return True

    def component_claims(self, plan):
        self.reach("claims")
        return self.shapes.speculative_component_claims(plan)

    def reserve_claims(self, claims):
        self.reach("reserve")
        if self._active_claims is not None:
            raise RuntimeError("claims are already reserved")
        self._active_claims = claims
        return claims.claim_id

    def release_claims(self, reservation) -> None:
        if self.fail_at["foreign claims"]:
            self._active_claims = replace(self._active_claims, claim_id="another cycle")
        self.reach("release")
        if self._active_claims.claim_id != reservation:
            raise RuntimeError("the claims belong to another cycle")
        self._active_claims = None

    def prepare_requests(self, plan, semantics, *, stream=None) -> None:
        self.reach("prepare")

    def propose_batch(self, plan, semantics, *, stream=None):
        self.reach("propose")
        return self.shapes.propose_speculative_batch(plan, semantics)

    def execute_target_frontier(self, plan, frontier, claims, *, commit, cancelled_request_ids):
        rows = [self.owner._row(rid) for rid in plan.request_ids]
        for row, drafted in zip(rows, plan.candidate_counts, strict=True):
            self.undo[row.request_id] = row.slot.seq_position
            row.lease.session.position += drafted + 1
        self.reach("target")
        done = self.shapes.execute_speculative_cycle(plan, commit=True)
        outputs = []
        for row, drafted in zip(rows, plan.candidate_counts, strict=True):
            del self.undo[row.request_id]
            self.owner.note_execution_commit(row.request_id)
            row.slot.seq_position = row.lease.session.position
            outputs.append(tuple(row.next_token() for _ in range(drafted + 1)))
        self.committed.append(plan.request_ids)
        self.reach("result")
        accept = replace(
            done.accept_result,
            accepted_tokens=tuple(tokens[:-1] for tokens in outputs),
            correction_or_bonus_tokens=tuple(tokens[-1] for tokens in outputs),
        )
        if self.fail_at["other claims"]:
            self.fail_at["other claims"] -= 1
        else:
            done = replace(done, transaction=replace(done.transaction, reserved_claims=claims))
        return SpecCycleResult.committed(done.transaction, accept, telemetry=done.telemetry)

    def rollback_cycle(self, plan, graph, error) -> None:
        for rid in plan.request_ids:
            if rid in self.undo and rid not in self.broken_undo:
                self.owner._row(rid).lease.session.position = self.undo.pop(rid)
        if self.undo:
            raise RuntimeError("undo failed")

    def pending_undo(self, plan):
        return tuple(self.undo)

    def prepare_k0(self, plan, semantics, *, stream=None) -> None: ...
    def register_request(self, request_id, depth) -> None: ...
    def close(self) -> None: ...


class _Row(NS):
    def next_token(self) -> int:
        self.count += 1
        return 1000 * self.request_id + self.count - 1


class _Runner(StagedAdapterDelegation):
    def __init__(self) -> None:
        self._execution_speculative_plan, self._execution_committed_request_ids = None, set()
        self.rows: dict[int, _Row] = {}
        self.failure_reasons: dict[int, list[str]] = {}
        self.adapter = _Adapter(self)
        self.quiet = True

    _row = property(lambda self: self.rows.get)

    def note_speculative_plan(self, plan) -> None:
        if plan.has_speculative_rows:
            self.adapter.cycles.append(plan.request_ids)

    def staged_speculative_owner(self):
        self.adapter.reach("owner")
        return super().staged_speculative_owner()

    def _staged_adapter(self):
        return self.adapter

    def _quiesce_after_execution_failure(self, request_ids) -> bool:
        return self.quiet

    def contain_execution_failure(self, error, *, phase, request_ids, work_kind):
        return contain_cycle_failure(
            self, error, phase=phase, request_ids=request_ids, work_kind=work_kind)

    def prefill_batch(self, work, *, commit) -> None:
        for rid in work.request_ids:
            self.rows[rid] = _Row(
                request_id=rid, count=0, slot=NS(seq_position=1),
                lease=NS(session=NS(position=1)), mtp2_recoverable_failures=0,
                mtp2_failure_reasons=self.failure_reasons.setdefault(rid, []),
            )

    def decode_batch(self, work, *, commit):
        tokens = []
        for rid in work.request_ids:
            row = self.rows[rid]
            assert row.lease.session.position == row.slot.seq_position, "decoded an advanced row"
            row.lease.session.position += 1
            row.slot.seq_position += 1
            tokens.append(GeneratedToken(rid, row.next_token()))
        return tuple(tokens)

    def compact_batch(self, moves) -> None: ...

    def reclaim(self, completed) -> None:
        self.rows.pop(completed.request_id)
        self.adapter.undo.pop(completed.request_id, None)
        self.adapter._disabled_requests.discard(completed.request_id)


class _Service:
    def __init__(self, requests: int = 1, *, tokens: int = 24) -> None:
        self.runner = _Runner()
        self.adapter = self.runner.adapter
        self.loop = ResidentEngineLoop(
            self.runner, capacity=2, prefill_chunk_size=8, prefill_decode_policy="protect_ttft")
        self.tokens, self.stream, self.failed = tokens, {}, {}
        self.ids = [self.submit() for _ in range(requests)]
        # One good cycle with every request in it comes first.
        while tuple(self.ids) not in self.adapter.committed:
            assert self.tick(), "the requests never shared a cycle"

    def submit(self) -> int:
        rid = self.loop.submit_speculative(
            [10], max_new_tokens=self.tokens, desired_candidate_count=DEPTH)
        self.stream[rid] = []
        return rid

    def tick(self) -> bool:
        events = self.loop.poll()
        for event in events:
            if event.kind == "token":
                self.stream[event.request_id].append(event.token_id)
            elif event.kind == "failed":
                self.failed[event.request_id] = event.error
        return bool(events)

    def finish(self) -> None:
        for _ in range(200):
            if not self.tick():
                return
        raise AssertionError("the engine never finished")

    def serve_and_draft(self) -> None:
        """A new request gets every token, and none of its cycles fails."""

        good, tried = len(self.adapter.committed), len(self.adapter.cycles)
        rid = self.submit()
        self.finish()
        assert self.got_every_token(rid) and rid not in self.failed
        assert set(self.adapter.committed[good:]) == {(rid,)}, "it never drafted"
        assert len(self.adapter.committed) - good == len(self.adapter.cycles) - tried

    def got_every_token(self, rid: int) -> bool:
        return self.stream[rid] == [1000 * rid + n for n in range(self.tokens)]


BEFORE_COMMIT = ("owner", "frontier", "claims", "reserve", "prepare", "propose", "target")
AFTER_COMMIT = ("result", "other claims", "release")


@pytest.mark.parametrize("point", BEFORE_COMMIT)
def test_one_failure_costs_one_plain_step(point) -> None:
    """The cycle before it committed tokens. That must not count against this one."""

    service = _Service()
    rid, = service.ids
    good = len(service.adapter.committed)
    service.adapter.fail_at[point] = 1
    service.tick()
    assert service.stream[rid][-1] == 1000 * rid + (DEPTH + 1) * good, "not one plain token"
    service.finish()

    assert service.got_every_token(rid) and not service.failed
    assert len(service.adapter.cycles) == len(service.adapter.committed) + 1
    assert len(service.adapter.committed) > good, "drafting never came back"
    assert service.runner.failure_reasons[rid][0] == "precommit_failure_ar_fallback"


@pytest.mark.parametrize("point", BEFORE_COMMIT)
def test_the_second_failure_ends_drafting(point) -> None:
    """Also when it strikes before there is anything to roll back."""

    service = _Service()
    rid, = service.ids
    good = len(service.adapter.cycles)
    service.adapter.fail_at[point] = 1000
    service.finish()

    assert service.got_every_token(rid) and not service.failed
    assert len(service.adapter.cycles) == good + 2


@pytest.mark.parametrize("point", AFTER_COMMIT)
def test_a_failure_after_the_commit_ends_only_that_request(point) -> None:
    """The runner has tokens the client will never get, so the request may not go on."""

    service = _Service(tokens=48)
    rid, = service.ids
    service.adapter.fail_at[point] = 1
    service.tick()
    error = service.failed[rid]
    assert isinstance(error, GenerationExecutionFailed)
    assert (error.mutation, error.request_ids) == ("committed", (rid,))
    # What was streamed is a prefix: nothing skipped, nothing repeated.
    assert service.stream[rid] == [1000 * rid + n for n in range(len(service.stream[rid]))]

    for _ in range(2):
        service.serve_and_draft()


def test_a_release_that_fails_after_a_failed_cycle_costs_nothing_more() -> None:
    service = _Service()
    rid, = service.ids
    good = len(service.adapter.committed)
    service.adapter.fail_at["target"] = service.adapter.fail_at["release"] = 1
    service.finish()

    assert service.got_every_token(rid) and not service.failed
    assert len(service.adapter.cycles) == len(service.adapter.committed) + 1
    assert len(service.adapter.committed) > good, "drafting never came back"


@pytest.mark.parametrize("unowned", ("foreign claims", "device not quiet"))
@pytest.mark.parametrize("point", ("release", "target"))
def test_a_reservation_that_cannot_be_freed_stops_the_service(point, unowned) -> None:
    """Kept in service, it would silently end drafting for every later request."""

    service = _Service()
    service.adapter.fail_at[point] = service.adapter.fail_at["release"] = 1
    service.adapter.fail_at[unowned] = 1
    service.runner.quiet = unowned != "device not quiet"
    with pytest.raises(GenerationExecutionFailed) as failure:
        service.tick()
    assert failure.value.mutation == "unknown"
    assert service.adapter._active_claims is not None, "freed a reservation nobody could vouch for"


def test_a_lost_request_does_not_change_its_peer() -> None:
    """Both fail in one cycle. One undo works, so that request goes on and drafts again."""

    service = _Service(requests=2)
    lost, peer = service.ids
    service.adapter.broken_undo, service.adapter.fail_at["target"] = {lost}, 1
    service.tick()
    assert set(service.failed) == {lost} and service.failed[lost].mutation == "partial"
    good = len(service.adapter.committed)
    service.finish()

    assert service.got_every_token(peer) and set(service.failed) == {lost}
    assert (peer,) in service.adapter.committed[good:]


def test_a_request_that_ran_out_of_retries_does_not_end_its_peers_drafting() -> None:
    service = _Service(requests=2, tokens=48)
    spent, peer = service.ids
    service.runner.rows[spent].mtp2_recoverable_failures = 1
    service.adapter.fail_at["target"] = 1
    service.tick()
    assert service.adapter._disabled_requests == {spent}
    good = len(service.adapter.committed)
    service.finish()

    assert service.got_every_token(spent) and service.got_every_token(peer)
    assert set(service.adapter.committed[good:]) == {(peer,)}


@pytest.mark.parametrize("point", ("reserve", "target"))
@pytest.mark.parametrize("error", (TargetReplayOwnershipError, lambda text: HipError(719, text)))
def test_a_failure_of_shared_state_stops_the_service(point, error) -> None:
    """A broken page lease or a lost device says nothing good about any request."""

    service = _Service()
    service.adapter.error, service.adapter.fail_at[point] = error, 1
    with pytest.raises(GenerationExecutionFailed) as failure:
        service.tick()
    assert failure.value.mutation == "unknown"


@pytest.mark.parametrize("error,stops", [
    (RuntimeError("busy"), False),
    (HipError(719, "x"), True),
    (TargetReplayOwnershipError("bad lease"), True),
    (KeyboardInterrupt(), True),
])
def test_releasing_the_drafts_may_fail_but_not_the_shared_state(error, stops) -> None:
    service = _Service()
    rid, = service.ids

    def drop(_request_id) -> None:
        raise error

    service.adapter.drop_drafts, service.adapter.fail_at["target"] = drop, 2
    if stops:
        with pytest.raises(GenerationExecutionFailed) as failure:
            service.finish()
        assert failure.value.mutation == "unknown"
        return
    service.finish()
    assert service.got_every_token(rid)
    assert "draft_release_failed" in service.runner.failure_reasons[rid]
    service.serve_and_draft()
