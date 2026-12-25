"""One assessment decides what a failed speculative cycle left behind."""
from types import SimpleNamespace as NS

import pytest

from hipengine.core.hip import HipError
from hipengine.generation.speculative_failure import (
    CycleFailure,
    CycleRecovery,
    NextStep,
    TargetReplayOwnershipError,
    _PhysicalTargetCommitError,
)
from hipengine.speculative.native_cycle import NativeSpecTargetCommitUncertainError


def _owner(*, committed=(), moved=(), missing=()):
    rows = {
        rid: None if rid in missing else NS(
            slot=NS(seq_position=5),
            lease=NS(session=NS(position=6 if rid in moved else 5)),
        )
        for rid in (1, 2, 3)
    }
    return NS(_row=rows.get, execution_committed_request_ids=lambda: frozenset(committed))


def _recovery(owner, *, undo=()):
    """A new adapter: facts only, no policy."""

    recovery = CycleRecovery()
    recovery.owner, recovery._disabled_requests = owner, set()
    recovery.pending_undo = undo if callable(undo) else lambda _plan: undo
    return recovery


def _assess(error=None, *, undo=(), **owner):
    failure = _recovery(_owner(**owner), undo=undo).assess_cycle_failure(
        NS(speculative_request_ids=(1, 2, 3)), error or RuntimeError("cycle failed"),
    )
    return failure.fallback_refusal, failure.containment()


@pytest.mark.parametrize("facts,refusal,containment", [
    ({}, None, None),
    ({"moved": (2,)}, "uncertain_target_commit", ("partial", (2,))),
    ({"missing": (3,)}, "uncertain_target_commit", ("partial", (3,))),
    ({"undo": (3,)}, "provider_restore_pending", ("partial", (3,))),
    ({"moved": (1,), "undo": (1, 3)}, "uncertain_target_commit", ("partial", (1, 3))),
    # A published row is reported once, and a damaged peer is lost with it.
    ({"committed": (2,), "moved": (2, 3)}, "postcommit_eager_commit", ("committed", (2, 3))),
    ({"committed": (9,)}, None, None),
])
def test_live_rows_decide_fallback_and_loss_together(facts, refusal, containment):
    got, lost = _assess(**facts)
    assert got == (None if refusal is None else f"{refusal}_ar_fallback_refused")
    assert lost == containment
    # Every failure is one or the other: canonical rows fall back, others are lost.
    assert (got is None) == (lost is None)


def test_an_unrestored_target_graph_loses_the_whole_plan():
    error = NativeSpecTargetCommitUncertainError("readback failed", graph_completed=True)
    assert _assess(error) == ("uncertain_target_commit_ar_fallback_refused", ("partial", (1, 2, 3)))
    error.target_restored = True
    assert _assess(error) == (None, None)


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("kind", ["device", "physical"])
def test_an_error_that_settles_the_outcome_never_reads_the_rows(kind, wrap):
    def unreadable(*_args):
        raise AssertionError("row state was read")

    error = HipError(999, "device lost") if kind == "device" else _PhysicalTargetCommitError("commit")
    if wrap:
        outer = RuntimeError("rollback failed")
        outer.__context__ = error
        error, inner = outer, error
    else:
        inner = error
    owner = NS(_row=unreadable, execution_committed_request_ids=unreadable)
    plan = NS(speculative_request_ids=(1, 2))
    failure = _recovery(owner, undo=unreadable).assess_cycle_failure(plan, error)
    assert failure.fallback_refusal is not None and failure.containment() is None
    if kind == "physical":
        inner.retire_ids = (1,)  # Not the group that ran: stay fatal.
        assert failure.containment() is None
        inner.retire_ids = (1, 2)
        assert failure.containment() == ("partial", (1, 2))


def _landed(refusal, retire=()):
    error = _PhysicalTargetCommitError("commit")
    error.refusal, error.retire_ids = refusal, retire
    return error


DRAFT, PLAIN, RETIRE, STOP = NextStep


@pytest.mark.parametrize("facts,steps", [
    ({}, (DRAFT, DRAFT)),
    ({"plain_only": (1,)}, (PLAIN, DRAFT)),
    # One lost request changes nothing for its peer, in either direction.
    ({"advanced": (1,)}, (RETIRE, DRAFT)),
    ({"pending_undo": (2,)}, (DRAFT, RETIRE)),
    ({"committed": (1,), "plain_only": (1, 2)}, (RETIRE, PLAIN)),
    ({"committed": (1,), "advanced": (2,)}, (RETIRE, RETIRE)),
    ({"refused": True}, (RETIRE, RETIRE)),
    # A rebuilt target goes on, but without the row its drafts need.
    ({"physical": _landed(None), "plain_only": (1, 2)}, (PLAIN, PLAIN)),
    ({"physical": _landed("postcommit_rebuild_failed", (1, 2))}, (RETIRE, RETIRE)),
    ({"physical": _landed("postcommit_failure_fatal")}, (STOP, STOP)),
    # Nothing outweighs unproven shared state.
    ({"unproven": "device_fault_ar_fallback_refused", "committed": (1,)}, (STOP, STOP)),
])
def test_the_facts_decide_what_each_request_does_next(facts, steps):
    failure = CycleFailure(planned=(1, 2), **facts)
    assert failure.next_steps() == dict(zip((1, 2), steps, strict=True))
    # The group falls back only if nobody is lost, and the runner retires who is.
    assert (failure.fallback_refusal is None) == (not {RETIRE, STOP} & set(steps))
    lost = tuple(rid for rid, step in zip((1, 2), steps, strict=True) if step is RETIRE)
    assert (failure.containment() or ("", ()))[1] == lost


def test_a_broken_page_lease_stops_the_service():
    error = RuntimeError("rollback failed")
    error.__context__ = TargetReplayOwnershipError("a page has two owners")
    recovery = _recovery(_owner())
    plan = NS(speculative_request_ids=(1, 2, 3))
    assert recovery.recover_cycle_failure(NS(speculative_request_ids=()), error) is False
    assert set(recovery.assess_cycle_failure(plan, error).next_steps().values()) == {STOP}
    assert recovery.containment_evidence(plan, error) is None
