"""One assessment decides what a failed speculative cycle left behind."""
from types import SimpleNamespace as NS

import pytest

from hipengine.core.hip import HipError
from hipengine.generation.speculative_failure import (
    _PhysicalTargetCommitError,
    assess_cycle_failure,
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


def _assess(error=None, *, undo=(), **owner):
    failure = assess_cycle_failure(
        _owner(**owner), NS(speculative_request_ids=(1, 2, 3)),
        error or RuntimeError("cycle failed"), pending_undo=lambda _plan: undo,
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
    failure = assess_cycle_failure(owner, plan, error, pending_undo=unreadable)
    assert failure.fallback_refusal is not None and failure.containment() is None
    if kind == "physical":
        inner.retire_ids = (1,)  # Not the group that ran: stay fatal.
        assert failure.containment() is None
        inner.retire_ids = (1, 2)
        assert failure.containment() == ("partial", (1, 2))
