"""Decide which rows decode together in one engine tick.

:func:`plan_decode_groups` is the only place that splits a tick's due rows. It asks
the runner what it can serve, changes no device or draft state, and returns ordered
groups that hold every row once. The engine loop runs them as given. What happens
after a group starts, including a failed cycle, is not decided here.

Two runner answers bind every cycle. ``speculative_partition_max_requests`` is the
most rows one cycle may hold, plain ones included, whatever the capability accepts.
``speculative_live_candidate_count`` is how deep a row drafts now: a row at zero is
planned as a plain row even where it could still draft, and its plan keeps the depth
it registered.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from hipengine.dispatch import WorkItem
from hipengine.speculative.frontier import SpeculativeCapability
from hipengine.speculative.policy import (
    SpecRequestPlan,
    plan_plain_decode,
    plan_speculative_requests,
)
from hipengine.speculative.provider import SpeculativeRequestSemantics


@dataclass(frozen=True, slots=True)
class DecodeGroup:
    """Rows of one physical step, and the plan that says why each drafts or not.

    ``plan`` is ``None`` only when no row of the tick asked for drafts.
    """

    work: WorkItem
    plan: SpecRequestPlan | None = None
    semantics: tuple[SpeculativeRequestSemantics, ...] = ()
    capability: SpeculativeCapability | None = None

    @property
    def drafts(self) -> bool:
        return self.plan is not None and self.plan.has_speculative_rows


def plan_decode_groups(
    runner: Any,
    work: WorkItem,
    *,
    registered: Sequence[int],
    describe: Callable[[int], SpeculativeRequestSemantics],
    next_cycle_id: Callable[[], int],
    context_bucket_size: int,
    singleton_cycles: bool = False,
) -> tuple[DecodeGroup, ...]:
    """Return the groups that serve every due row of ``work`` once, in order.

    ``registered`` is the draft depth each row asked for, zero for a plain row.
    ``singleton_cycles`` reproduces a rejected route: one cycle per row the
    provider serves alone when it refuses the group.
    """

    if not any(registered):
        return (DecodeGroup(work),)
    return _Tick(
        runner, work, registered, describe, next_cycle_id, context_bucket_size, singleton_cycles,
    ).groups()


class _Tick:
    """The queries and answers of one planning pass."""

    def __init__(self, runner, work, registered, describe, next_cycle_id, bucket, singleton_cycles):
        self.runner, self.work = runner, work
        self.next_cycle_id, self.bucket = next_cycle_id, bucket
        self.singleton_cycles = singleton_cycles
        ids = tuple(int(request_id) for request_id in work.request_ids)
        self.registered = dict(zip(ids, registered, strict=True))
        # A runner may stop drafting for a registered row, whatever it could still serve.
        live = getattr(runner, "speculative_live_candidate_count", None)
        self.live = {
            rid: int(live(rid, count) if callable(live) and count else count)
            for rid, count in self.registered.items()
        }
        self.semantics = {rid: describe(rid) for rid in ids}
        self.ids = ids

    # ---------------------------------------------------------------- grouping

    def groups(self) -> tuple[DecodeGroup, ...]:
        """The cycles of this tick, then every remaining row in one plain batch."""

        parts = self._parts()
        plain = tuple(group for group in parts if not group.drafts)
        if len(plain) > 1:
            left = {rid for group in plain for rid in group.work.request_ids}
            plain = (self._plain(tuple(rid for rid in self.ids if rid in left), *plain),)
        return (*(group for group in parts if group.drafts), *plain)

    def _parts(self) -> tuple[DecodeGroup, ...]:
        drafting, resting = self._split(self.ids)
        if not drafting:
            return (self._plain(self.ids),)
        if not resting:
            return self._offer(self.ids)
        parts = self._serve(self.ids)
        if any(group.drafts for group in parts):
            return parts
        # The provider refused the group as a whole, and some rows never wanted
        # drafts. Offer it the rows that do.
        offered = self._offer(drafting)
        if not any(group.drafts for group in offered):
            return parts
        return (*offered, self._plain(resting))

    def _split(self, ids: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The rows that want drafts now, and the rest."""

        return (tuple(rid for rid in ids if self.live[rid]),
                tuple(rid for rid in ids if not self.live[rid]))

    def _offer(self, ids: tuple[int, ...]) -> tuple[DecodeGroup, ...]:
        """Offer rows in groups no wider than one draft cycle may be."""

        width = self._limit(ids)
        if width >= len(ids):
            return self._serve(ids)
        drafting, resting = self._split(ids)
        if drafting and resting:
            # Too wide: the plain rows leave first, since they need no cycle.
            return (*self._offer(drafting), self._plain(resting))
        if width <= 0 or not drafting:
            # Zero means this group must not draft at all, not "do not split".
            return (self._plain(ids),)
        return tuple(
            group
            for start in range(0, len(ids), width)
            for group in self._serve(ids[start:start + width])
        )

    def _serve(self, ids: tuple[int, ...]) -> tuple[DecodeGroup, ...]:
        """One cycle for these rows, or one per part when a peer spoils the group."""

        whole = self._decide(ids)
        if whole.drafts:
            return (whole,)
        if self.singleton_cycles:
            alone = tuple(
                group for rid in ids if self._serves_alone(rid)
                for group in (self._decide((rid,)),) if group.drafts)
            served = {rid for group in alone for rid in group.work.request_ids}
            rest = tuple(rid for rid in ids if rid not in served)
            return (*alone, *((self._plain(rest, whole),) if rest else ()))
        if whole.capability is None and len(ids) > 1:
            # The provider serves one shape, so one row it cannot serve refuses the
            # whole group. A group it refuses although it serves every row alone is
            # too wide instead; splitting that measured slower than decoding plainly.
            able = tuple(rid for rid in ids if self._serves_alone(rid))
            if able and len(able) < len(ids):
                return (
                    *self._offer(able),
                    *self._offer(tuple(rid for rid in ids if rid not in able)),
                )
        return (whole,)

    # ----------------------------------------------------------------- queries

    def _limit(self, ids: tuple[int, ...]) -> int:
        """The most of these rows one cycle may hold. A row on its own always may."""

        limit = getattr(self.runner, "speculative_partition_max_requests", None)
        if len(ids) < 2 or not callable(limit):
            return len(ids)
        return int(limit(self._subset(ids)))

    def _capability(self, ids: tuple[int, ...]) -> SpeculativeCapability | None:
        resolve = getattr(self.runner, "speculative_capability", None)
        capability = (
            resolve(tuple(self.semantics[rid] for rid in ids)) if callable(resolve) else None
        )
        if capability is not None and not isinstance(capability, SpeculativeCapability):
            raise TypeError(
                "runner speculative_capability must return SpeculativeCapability or None")
        return capability

    def _serves_alone(self, rid: int) -> bool:
        return self._capability((rid,)) is not None

    def _flag(self, name: str, work: WorkItem) -> bool:
        value = getattr(self.runner, name, True)
        return bool(value(work) if callable(value) else value)

    def _decide(self, ids: tuple[int, ...]) -> DecodeGroup:
        """Ask the provider to serve exactly these rows, and plan its answer."""

        desired = tuple(self.live[rid] for rid in ids)
        work = self._subset(ids)
        semantics = tuple(self.semantics[rid] for rid in ids)
        capability = self._capability(ids) if any(desired) else None
        if capability is not None and len(ids) > self._limit(ids):
            capability = None
        cycle_id = self.next_cycle_id()

        def plan(**fit: bool) -> SpecRequestPlan:
            return plan_speculative_requests(
                capability,
                semantics,
                resident_slots=work.slot_ids,
                desired_candidate_counts=desired,
                requested_candidate_counts=tuple(self.registered[rid] for rid in ids),
                operation_id=f"specdec2-cycle:{cycle_id}",
                cycle_id=cycle_id,
                context_bucket_size=self.bucket,
                graph_available=graph,
                target_physical_available=target,
                declared_logical_c=work.declared_logical_c,
                **fit,
            )

        graph = self._flag("speculative_graph_available", work)
        target = self._flag("speculative_target_physical_available", work)
        planned = plan()
        fits = getattr(self.runner, "speculative_claims_fit", None)
        if planned.has_speculative_rows and callable(fits) and not fits(planned):
            planned = plan(claims_fit=False)
        return DecodeGroup(work, planned, semantics, capability)

    def _plain(self, ids: tuple[int, ...], *refusals: DecodeGroup) -> DecodeGroup:
        """One plain batch whose rows keep the reason their own refusal gave."""

        given = {
            rid: reason
            for group in refusals
            for rid, reason in zip(group.plan.request_ids, group.plan.reasons, strict=True)
        }
        work = self._subset(ids)
        semantics = tuple(self.semantics[rid] for rid in ids)
        cycle_id = self.next_cycle_id()
        return DecodeGroup(work, plan_plain_decode(
            semantics,
            resident_slots=work.slot_ids,
            desired_candidate_counts=tuple(self.live[rid] for rid in ids),
            requested_candidate_counts=tuple(self.registered[rid] for rid in ids),
            reasons=tuple(given[rid] for rid in ids) if refusals else None,
            operation_id=f"specdec2-cycle:{cycle_id}",
            cycle_id=cycle_id,
            context_bucket_size=self.bucket,
        ), semantics)

    def _subset(self, ids: tuple[int, ...]) -> WorkItem:
        return self.work if ids == self.ids else decode_work_subset(self.work, ids)


def decode_work_subset(work: WorkItem, request_ids: Sequence[int]) -> WorkItem:
    """Return ``work`` for some of its rows, with their slots and mask."""

    selected = tuple(int(request_id) for request_id in request_ids)
    if not selected or any(request_id not in work.request_ids for request_id in selected):
        raise ValueError("decode work subset must be a non-empty request subset")
    chosen = set(selected)
    rows = tuple(
        index for index, request_id in enumerate(work.row_to_request) if int(request_id) in chosen)
    slots = ()
    if work.slot_ids:
        slot_by_request = dict(zip(work.request_ids, work.slot_ids, strict=True))
        slots = tuple(int(slot_by_request[request_id]) for request_id in selected)
    return WorkItem(
        kind=work.kind,
        request_ids=selected,
        row_to_request=tuple(work.row_to_request[index] for index in rows),
        token_rows=tuple(work.token_rows[index] for index in rows) if work.token_rows else (),
        slot_ids=slots,
        active_mask=(
            tuple(index in slots for index in range(len(work.active_mask)))
            if work.active_mask else ()
        ),
    )


__all__ = ["DecodeGroup", "decode_work_subset", "plan_decode_groups"]
