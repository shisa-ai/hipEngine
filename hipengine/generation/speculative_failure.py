"""What a failed speculative cycle left behind, decided in one place.

After a cycle fails and rollback has run, two questions follow. May the requests
continue autoregressively? If not, which of them are lost and which are intact?
Both answers come from the same facts, so ``assess_cycle_failure`` gathers the
facts and ``CycleFailure`` applies one order of precedence to them:

1. A device fault makes shared device state unproven. Nothing is recoverable.
2. A failed physical group commit is settled by rebuilding the target. The
   executor that ran the group records which requests may be retired.
3. Tokens already published: falling back would drop them from the stream.
4. The target may have advanced without anyone restoring it.
5. The draft provider still holds an undo that has not completed.

Only when none applies are the requests canonical and free to fall back. The
runner must still prove the device is quiet before it retires anything; see
``docs/reference/EXECUTION-OWNERSHIP.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from hipengine.core.hip import HipError
from hipengine.core.hipblaslt import HipblasLtError
from hipengine.speculative.native_cycle import NativeSpecTargetCommitUncertainError


class _PhysicalTargetCommitError(RuntimeError):
    """Target state may be committed; AR fallback requires canonical rebuild."""

    target_ids: tuple[int, ...] = ()
    retire_ids: tuple[int, ...] = ()
    rebuild_failure: str | None = None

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


def _cursor_canonical(row: Any) -> bool:
    """Whether the target cursor still matches the row's published tokens."""

    return (
        row is not None
        and row.slot is not None
        and row.lease is not None
        and int(row.lease.session.position) == int(row.slot.seq_position)
    )


@dataclass(frozen=True)
class CycleFailure:
    """The facts about one failed cycle, and what they allow."""

    planned: tuple[int, ...]
    device_fault: bool
    physical: _PhysicalTargetCommitError | None
    committed: tuple[int, ...] = ()
    advanced: tuple[int, ...] = ()
    pending_undo: tuple[int, ...] = ()

    @property
    def fallback_refusal(self) -> str | None:
        """Why the cycle may not continue autoregressively, or ``None``."""

        if self.device_fault:
            return "device_fault_ar_fallback_refused"
        if self.physical is not None:
            # Only an adapter that rebuilt the target may fall back.
            return "postcommit_rebuild_required_ar_fallback_refused"
        if self.committed:
            # The outer scheduler is behind the row. Decoding from the advanced
            # position would drop its committed tokens from the client stream.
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

        if self.device_fault:
            return None
        if self.physical is not None:
            retire = self.physical.retire_ids
            return ("partial", retire) if retire and retire == self.planned else None
        lost = {*self.advanced, *self.pending_undo} - set(self.committed)
        rows = (*self.committed, *(rid for rid in self.planned if rid in lost))
        if not rows:
            return None
        return "committed" if self.committed else "partial", rows


def assess_cycle_failure(
    owner: Any,
    plan: Any,
    error: BaseException,
    *,
    pending_undo: Callable[[Any], Iterable[int]] | None = None,
) -> CycleFailure:
    """Gather the facts about a failed cycle from the error and the live rows.

    ``pending_undo`` names the plan's requests whose draft provider still owes a
    restore. When the error alone settles the outcome, the rows are not read:
    their state proves nothing, and reading it could fail again.
    """

    planned = tuple(int(value) for value in plan.speculative_request_ids)
    device_fault = has_device_fault(error)
    physical = physical_commit_failure(error)
    if device_fault or physical is not None:
        return CycleFailure(planned, device_fault, physical)
    recorded = getattr(owner, "execution_committed_request_ids", None)
    committed: Collection[int] = recorded() if callable(recorded) else ()
    uncertain = _uncertain_target_commit(error)
    return CycleFailure(
        planned=planned,
        device_fault=False,
        physical=None,
        committed=tuple(rid for rid in planned if rid in committed),
        advanced=tuple(
            rid for rid in planned if uncertain or not _cursor_canonical(owner._row(rid))
        ),
        pending_undo=() if pending_undo is None else tuple(map(int, pending_undo(plan))),
    )


def record_failure_reason(
    rows: Iterable[Any], category: str, reason: str, *, recovered: bool = False,
) -> None:
    """Attach one outcome to every request the failure reached."""

    for row in rows:
        if row is None:
            continue
        if recovered:
            row.mtp2_recoverable_failures += 1
        row.mtp2_failure_reasons.extend((category, reason))
