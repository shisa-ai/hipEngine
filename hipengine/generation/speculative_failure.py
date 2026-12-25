"""What each request does after its speculative cycle failed, decided in one place.

``CycleRecovery`` is the decision. Every MTP adapter inherits it and supplies only
facts (what is still undone, what may have advanced) and mechanics (rebuild the
target, drop draft state). For each request of the cycle the answer is one of:

* ``DRAFT``: its state is proven. It takes one plain step and drafts again.
* ``PLAIN``: its state is proven, but it goes on without drafting.
* ``RETIRE``: its state is not proven, or it is ahead of what the client has.
  Only this request ends.
* ``STOP``: nothing is proven, so the service stops.

The facts are taken in this order:

1. A device fault, or a broken page lease, makes shared state unproven.
2. A reservation is still held that could not be freed. Every later cycle needs
   it, so serving on would end drafting for all requests without a word.
3. A group commit that may have landed is settled by rebuilding the target.
4. A refusal was raised before the device was touched. The request asked for
   something its cycle cannot do, and must hear so.
5. Tokens are committed that the scheduler does not have. Going on would drop
   them from the stream.
6. The target may have advanced without anyone restoring it.
7. An undo has not completed.

An undo that worked is not enough to go on: the runner must also prove the device
is quiet before it retires anything. See ``docs/reference/EXECUTION-OWNERSHIP.md``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any

from hipengine.core.hip import HipError
from hipengine.core.hipblaslt import HipblasLtError
from hipengine.generation.engine_loop import ExecutionFailure
from hipengine.kvcache import ResourceClaimSet
from hipengine.speculative.native_cycle import NativeSpecTargetCommitUncertainError


class _PhysicalTargetCommitError(RuntimeError):
    """Target state may be committed; AR fallback requires canonical rebuild.

    The executor that ran the group names it in ``target_ids``. The rest records
    how the rebuild went: ``refusal`` is ``None`` once the target is back.
    """

    target_ids: tuple[int, ...] = ()
    retire_ids: tuple[int, ...] = ()
    rebuild_failure: str | None = None
    refusal: str | None = "postcommit_rebuild_required_ar_fallback_refused"

    def __str__(self) -> str:
        message = super().__str__()
        if self.rebuild_failure is None:
            return message
        return f"{message}; target rebuild failed: {self.rebuild_failure}"


class SharedPrefixReplayUnavailable(RuntimeError):
    """The target group cannot replay without rewriting a shared page."""


class TargetReplayOwnershipError(RuntimeError):
    """KV lease ownership is inconsistent, so no row can be safely retired."""


def error_chain(error: BaseException) -> Iterator[BaseException]:
    """Walk every cause, context and group member of a failure once."""
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend((current.__cause__, current.__context__))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


def has_device_fault(error: BaseException) -> bool:
    """Whether a failure involves a device fault or a non-recoverable interrupt."""
    return any(
        not isinstance(item, Exception) or isinstance(item, (HipError, HipblasLtError))
        for item in error_chain(error)
    )


def physical_commit_failure(error: BaseException) -> _PhysicalTargetCommitError | None:
    """Find an uncertain target commit, even behind a later rollback failure."""
    return next(
        (item for item in error_chain(error) if isinstance(item, _PhysicalTargetCommitError)),
        None,
    )


def _uncertain_target_commit(error: BaseException) -> bool:
    """Whether a target graph may have advanced a row nobody restored.

    The host cursor cannot show this: it moves only after the graph's result is
    read back.
    """
    return any(
        isinstance(item, NativeSpecTargetCommitUncertainError) and not item.target_restored
        for item in error_chain(error)
    )


def shared_state_refusal(error: BaseException) -> str | None:
    """Why a failure leaves no request's state proven, or ``None`` if it does not."""

    if has_device_fault(error):
        return "device_fault_ar_fallback_refused"
    if any(isinstance(item, TargetReplayOwnershipError) for item in error_chain(error)):
        return "broken_page_lease_ar_fallback_refused"
    return None


def _cursor_canonical(row: Any) -> bool:
    """Whether the target cursor still matches the row's published tokens."""

    return (
        row is not None
        and row.slot is not None
        and row.lease is not None
        and int(row.lease.session.position) == int(row.slot.seq_position)
    )


# A failure that does not repeat costs one plain step. One that does would cost a
# failed cycle per token, so the second ends drafting for the request.
RECOVERED_FAILURES_BEFORE_PLAIN = 1


class NextStep(Enum):
    """What one request of a failed cycle does next."""

    DRAFT = "draft"
    PLAIN = "plain"
    RETIRE = "retire"
    STOP = "stop"


@dataclass(frozen=True)
class CycleFailure:
    """The facts about one failed cycle, and what they allow."""

    planned: tuple[int, ...]
    unproven: str | None = None
    physical: _PhysicalTargetCommitError | None = None
    refused: bool = False
    committed: tuple[int, ...] = ()
    advanced: tuple[int, ...] = ()
    pending_undo: tuple[int, ...] = ()
    # Requests that may not draft again even if their state is proven.
    plain_only: tuple[int, ...] = ()

    @property
    def fallback_refusal(self) -> str | None:
        """Why the cycle may not continue autoregressively, or ``None``."""

        if self.unproven is not None:
            return self.unproven
        if self.physical is not None and self.physical.refusal is not None:
            return self.physical.refusal
        if self.refused:
            return "request_refused_by_speculative_route"
        if self.committed:
            return "postcommit_eager_commit_ar_fallback_refused"
        if self.advanced:
            return "uncertain_target_commit_ar_fallback_refused"
        if self.pending_undo:
            return "provider_restore_pending_ar_fallback_refused"
        return None

    def containment(self) -> tuple[str, tuple[int, ...]] | None:
        """Mutation class and the requests to retire, or ``None`` to stop.

        ``committed`` means a canonical commit was recorded before the failure;
        ``partial`` means none was, but the named rows cannot be proven
        canonical. Every planned row left out is canonical.
        """

        if self.unproven is not None:
            return None
        if self.physical is not None and self.physical.refusal is not None:
            retire = self.physical.retire_ids
            return ("partial", retire) if retire and retire == self.planned else None
        if self.refused:
            return "none", self.planned
        lost = {*self.advanced, *self.pending_undo} - set(self.committed)
        rows = (*self.committed, *(rid for rid in self.planned if rid in lost))
        if not rows:
            return None
        return "committed" if self.committed else "partial", rows

    def next_steps(self) -> dict[int, NextStep]:
        """What each planned request does next. A peer's loss does not change it."""

        lost: tuple[int, ...] = ()
        if self.fallback_refusal is not None:
            claim = self.containment()
            if claim is None:
                return dict.fromkeys(self.planned, NextStep.STOP)
            lost = claim[1]
        steps = dict.fromkeys(self.planned, NextStep.DRAFT)
        steps.update(dict.fromkeys(self.plain_only, NextStep.PLAIN))
        steps.update(dict.fromkeys(lost, NextStep.RETIRE))
        return steps


class CycleRecovery:
    """The recovery decision every MTP adapter shares.

    An adapter supplies the class attributes and the first four methods. It must
    also undo its own cycle in ``rollback_cycle``, and hold ``owner``, the
    ``_disabled_requests`` that may not draft, and the ``_active_claims`` that the
    running cycle reserved. ``owner`` can wait until the device is quiet.
    """

    #: Errors this adapter raises, before it touches the device, for a request
    #: whose cycle it cannot run.
    cycle_refusals: tuple[type[BaseException], ...] = ()
    #: Whether a draft can follow a plain step.
    drafts_follow_plain_steps = True

    owner: Any
    _disabled_requests: set[int]
    _active_claims: ResourceClaimSet | None = None

    def pending_undo(self, plan: Any) -> Iterable[int]:
        """Requests of the plan whose undo has not completed."""

        del plan
        return ()

    def advanced_targets(self, plan: Any, error: BaseException) -> Iterable[int]:
        """Requests of the plan whose target may be past their published tokens."""

        uncertain = _uncertain_target_commit(error)
        return tuple(
            rid for rid in map(int, plan.speculative_request_ids)
            if uncertain or not _cursor_canonical(self.owner._row(rid))
        )

    def rebuild_target(self, plan: Any) -> bool:
        """Replay the plan's targets from their tokens after an uncertain group commit."""

        del plan
        return False

    def drop_drafts(self, request_id: int) -> None:
        """Release the draft state of a request that decodes plainly from here on."""

    def assess_cycle_failure(self, plan: Any, error: BaseException) -> CycleFailure:
        """Gather the facts about a failed cycle from the error and the live rows.

        When the error alone settles the outcome, the rows are not read: their
        state proves nothing, and reading it could fail again.
        """

        planned = tuple(int(value) for value in plan.speculative_request_ids)
        physical = physical_commit_failure(error)
        unproven = shared_state_refusal(error)
        if unproven is None and self._active_claims is not None:
            unproven = "reservation_still_held_ar_fallback_refused"
        if unproven is not None:
            return CycleFailure(planned, unproven, physical)
        if physical is not None and physical.refusal is not None:
            return CycleFailure(planned, physical=physical)
        if isinstance(error, self.cycle_refusals):
            return CycleFailure(planned, refused=True)
        recorded = getattr(self.owner, "execution_committed_request_ids", None)
        committed: Collection[int] = recorded() if callable(recorded) else ()
        # Nothing puts back the hidden row a draft needs after a target rebuild.
        resumable = self.drafts_follow_plain_steps and physical is None
        return CycleFailure(
            planned=planned,
            physical=physical,
            committed=tuple(rid for rid in planned if rid in committed),
            advanced=tuple(map(int, self.advanced_targets(plan, error))),
            pending_undo=tuple(map(int, self.pending_undo(plan))),
            plain_only=tuple(
                rid for rid in planned
                if not resumable or getattr(self.owner._row(rid), "mtp2_recoverable_failures", 0)
                >= RECOVERED_FAILURES_BEFORE_PLAIN
            ),
        )

    def recover_cycle_failure(self, plan: Any, error: BaseException) -> bool:
        """Settle every request of a failed cycle; return whether the cycle may go on plainly.

        The engine calls this after every failure, also one raised before there was
        anything to undo.
        """

        physical = physical_commit_failure(error)
        if shared_state_refusal(error) is None:
            if physical is not None:
                self._settle_group_commit(plan, physical)
            self._settle_reservation(plan)
        failure = self.assess_cycle_failure(plan, error)
        refusal = failure.fallback_refusal
        reason = f"{type(error).__name__}:{error}"
        if physical is not None and physical is not error:
            # Rollback failed too. Its error must not hide the commit's.
            reason = f"{reason}; commit={type(physical).__name__}:{physical}"
        recovered = (
            "precommit_failure_ar_fallback" if physical is None
            else "postcommit_target_rebuild_ar_fallback"
        )
        for rid, step in failure.next_steps().items():
            row = self.owner._row(rid)
            goes_on = step in (NextStep.DRAFT, NextStep.PLAIN)
            if row is not None:
                row.mtp2_recoverable_failures += goes_on
                row.mtp2_failure_reasons.extend((recovered if goes_on else refusal, reason))
            if step is not NextStep.DRAFT:
                self._disabled_requests.add(rid)
            if step is NextStep.PLAIN:
                # A request that ends keeps its draft state: it may hold the only undo.
                self._drop_drafts_of(rid, row)
        return bool(failure.planned) and refusal is None

    def containment_evidence(
        self, plan: Any, error: BaseException,
    ) -> tuple[str, tuple[int, ...]] | None:
        """Mutation class and the requests to retire, or ``None`` to stop."""

        return self.assess_cycle_failure(plan, error).containment()

    def _settle_group_commit(self, plan: Any, physical: _PhysicalTargetCommitError) -> None:
        """Rebuild the targets of a group commit that may have landed."""

        scoped = True
        physical.refusal = "postcommit_rebuild_failed"
        try:
            if self.rebuild_target(plan):
                physical.refusal = None
                return
            physical.rebuild_failure = "target replay was refused"
        except Exception as error:
            if isinstance(error, SharedPrefixReplayUnavailable):
                physical.refusal = "shared_prefix_replay_unavailable"
            physical.rebuild_failure = f"{type(error).__name__}: {error}"
            # A failure of shared state can affect other requests.
            scoped = shared_state_refusal(error) is None
        # Only the executor that ran the group can say which rows it touched.
        if scoped and physical.target_ids == tuple(plan.speculative_request_ids):
            physical.retire_ids = physical.target_ids
        else:
            physical.refusal = "postcommit_failure_fatal"

    def _settle_reservation(self, plan: Any) -> None:
        """Free what the failed cycle still holds because its release failed too.

        Only its own reservation, and only once the device is quiet. Anything else
        stays held, and that stops the service.
        """

        claims = self._active_claims
        if claims is None or claims.claim_id != plan.operation_id:
            return
        if self.owner._quiesce_after_execution_failure(plan.request_ids):
            self._active_claims = None

    def _drop_drafts_of(self, request_id: int, row: Any) -> None:
        """Release draft state. The request decodes without it, unless shared state failed."""

        try:
            self.drop_drafts(request_id)
        except Exception as error:
            if shared_state_refusal(error) is not None:
                raise
            if row is not None:
                row.mtp2_failure_reasons.extend(
                    ("draft_release_failed", f"{type(error).__name__}:{error}"))


def contain_cycle_failure(
    runner: Any, error: BaseException, *, phase: str, request_ids: Iterable[int], work_kind: str,
) -> ExecutionFailure | None:
    """Retire the requests a failed cycle lost, or return ``None`` to stop the service.

    ``runner`` remembers the cycle's plan, resolves its adapter and can wait until
    the device is quiet.
    """

    plan, adapter = runner._execution_speculative_plan, runner._staged_adapter()
    if phase not in {"speculative_prepare", "speculative_cycle"} or plan is None:
        return None
    evidence = getattr(adapter, "containment_evidence", None)
    verdict = evidence(plan, error) if callable(evidence) else None
    if verdict is None:
        return None
    mutation, affected = str(verdict[0]), tuple(int(rid) for rid in verdict[1])
    # A scope outside the failed work is a runner bug, not a containment.
    if not affected or not set(affected) <= {int(rid) for rid in request_ids}:
        return None
    if not runner._quiesce_after_execution_failure(affected):
        return None
    return ExecutionFailure(
        request_ids=affected, phase=phase, work_kind=str(work_kind), mutation=mutation,
        reason=f"{type(error).__name__}: {error}", error=error,
    )
