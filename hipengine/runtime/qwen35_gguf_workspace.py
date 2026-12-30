"""Shared packed storage lifetime, independent of scheduling and session views."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


def allocate_private_packed_backing(
    *, pages: int, page_bytes: int, pool: object | None, allocate: Callable,
) -> tuple[object, object | None]:
    """Acquire budget and storage atomically for a private packed KV backing.

    The returned token transfers to the packed storage owner, which releases it
    after freeing the returned backing's buffers. No-pool diagnostics own only
    the buffers. The allocator callback owns partial-buffer rollback.
    """
    token = None
    if pool is not None:
        token = pool.reserve_private_workspace(int(pages) * int(page_bytes))
    try:
        backing = allocate()
    except BaseException:
        if token is not None:
            pool.release_private_workspace(token)
        raise
    return backing, token


@dataclass
class StandalonePackedBackingLease:
    """Own standalone fallback storage with the same lifetime as arena leases."""

    backing: object
    pool: object | None
    token: object | None
    remaining_buffers: list

    @classmethod
    def acquire(cls, *, pages: int, page_bytes: int, pool: object | None, allocate: Callable):
        backing, token = allocate_private_packed_backing(
            pages=pages, page_bytes=page_bytes, pool=pool, allocate=allocate,
        )
        return cls(backing, pool, token, list(backing.buffers))

    def close(self, *, runtime: object, release: Callable) -> None:
        while self.remaining_buffers:
            release(self.remaining_buffers[-1], runtime=runtime)
            self.remaining_buffers.pop()
        if self.token is not None:
            self.pool.release_private_workspace(self.token)
            self.token = None


def slots_holding(session: object) -> tuple["PackedSlots", ...]:
    """Every record that lists ``session``: a session can be checked in the slots of another one."""

    return getattr(session, "_held_in_slots", ())


@dataclass
class PackedSlots:
    """What each packed slot holds, and whether a newer copy waits there.

    Prefill, decode, verification and graph replay reuse the same slots, so they
    share this one record. A row is listed only once its session has committed
    it: a rejected or failed speculative row is imported again. A listed session
    knows of the record, and tells it when it is reset, replaced or rewound:
    a pool gives the same object to the next request.
    """

    sessions: tuple = ()
    # Leading KV rows of each slot that equal its session's committed rows.
    kv_rows: tuple[int, ...] = ()
    # The packed Conv/GDN states equal the sessions' states at ``kv_rows``.
    # False when the last pass read and wrote the sessions' own state instead.
    linear_current: bool = False
    # Layout of a decode whose packed results the sessions do not have yet.
    deferred_layout: object | None = None
    # One per slot, new whenever the slots are taken and gone once the slot is
    # released. Rows left in a slot for a later commit remember its ticket.
    tickets: tuple = field(default=(), compare=False)

    @property
    def deferred(self) -> bool:
        return self.deferred_layout is not None

    def waits_for(self, session: object) -> bool:
        """Results of ``session`` exist only here."""

        return self.deferred and any(held is session for held in self.sessions)

    def forget(self) -> None:
        self.tickets = ()
        self.sessions = ()
        self.kv_rows = ()
        self.linear_current = False
        self.deferred_layout = None

    def hold(
        self, sessions, kv_rows, *, linear_current: bool, deferred_layout: object | None = None,
    ) -> None:
        self.sessions = tuple(sessions)
        self.kv_rows = tuple(int(rows) for rows in kv_rows)
        if len(self.kv_rows) != len(self.sessions):
            raise ValueError("packed slots need one KV row count per session")
        for session in self.sessions:
            attributes = getattr(session, "__dict__", None)
            if attributes is not None:
                others = (slots for slots in slots_holding(session) if slots is not self and slots.sessions)
                attributes["_held_in_slots"] = (self, *others)
        self.tickets = tuple(object() for _ in self.sessions)
        self.linear_current = bool(linear_current)
        self.deferred_layout = deferred_layout

    def holds(self, sessions) -> bool:
        """The slots belong to exactly these sessions, in this order."""

        wanted = tuple(sessions)
        return len(wanted) == len(self.sessions) and all(
            held is session for held, session in zip(self.sessions, wanted, strict=True)
        )

    def ticket(self, slot: int) -> object | None:
        return self.tickets[slot] if 0 <= slot < len(self.tickets) else None

    def left_for(self, slot: int, ticket: object | None, session: object) -> bool:
        """The rows left under ``ticket`` are still there, and are ``session``'s."""

        return (
            ticket is not None
            and self.ticket(slot) is ticket
            and self.sessions[slot] is session
        )

    def rows_held(self, slot: int, session: object) -> int:
        if slot < len(self.sessions) and self.sessions[slot] is session:
            return self.kv_rows[slot]
        return 0

    def linear_held(self, slot: int, session: object, position: int) -> bool:
        """The packed Conv/GDN state is this session's state at ``position``."""

        return (
            self.linear_current
            and slot < len(self.sessions)
            and self.sessions[slot] is session
            and self.kv_rows[slot] == position
        )

    def commit(self, session: object, position: int) -> None:
        """Rows below ``position`` were accepted from the slot of ``session``."""

        self.kv_rows = tuple(
            int(position) if held is session else rows
            for held, rows in zip(self.sessions, self.kv_rows, strict=True)
        )

    def rewind(self, session: object, position: int) -> None:
        """``session`` continues from ``position``, maybe with other tokens."""

        if any(
            held is session and rows > position
            for held, rows in zip(self.sessions, self.kv_rows, strict=True)
        ):
            if self.deferred:
                raise RuntimeError("cannot rewind a session with deferred packed decode state")
            self.release(session)

    def release(self, session: object) -> None:
        """``session`` was reset or replaced; its slot matches nobody."""

        self.tickets = tuple(
            None if held is session else ticket
            for held, ticket in zip(self.sessions, self.tickets, strict=True)
        )
        self.sessions = tuple(None if held is session else held for held in self.sessions)


@dataclass
class PackedWorkspaceOwner:
    """One buffer/charge owner shared by the batch session and its slot views."""

    verify_state: object | None = None
    verify_scratch: object | None = None
    ar_attention_workspace: object | None = None
    slots: PackedSlots = field(default_factory=PackedSlots)

    def nbytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for workspace in (self.ar_attention_workspace, self.verify_scratch, self.verify_state):
            if workspace is None:
                continue
            for buffer in (
                *workspace.buffers,
                *(getattr(workspace, "full_attn_split_growth_buffers", ())
                  if workspace is self.verify_scratch else ()),
            ):
                if buffer is None or int(buffer.ptr) == 0 or int(buffer.ptr) in seen:
                    continue
                seen.add(int(buffer.ptr))
                total += int(buffer.nbytes)
        return total

    def close(self, *, runtime: object, release: Callable) -> None:
        """Quiesce device work, release buffers, then release backing pool charges.

        Graph teardown and canonical state scatter are caller preconditions.
        The session's guarded release API enforces them before entering here.
        """
        synchronize = getattr(runtime, "device_synchronize", None)
        if callable(synchronize):
            synchronize()
        if self.ar_attention_workspace is not None:
            for buffer in reversed(self.ar_attention_workspace.buffers):
                if buffer is not None:
                    release(buffer, runtime=runtime)
        self.ar_attention_workspace = None
        if self.verify_scratch is not None:
            for buffer in reversed(getattr(self.verify_scratch, "full_attn_split_growth_buffers", ())):
                if buffer is not None:
                    release(buffer, runtime=runtime)
            if hasattr(self.verify_scratch, "full_attn_split_growth_buffers"):
                object.__setattr__(self.verify_scratch, "full_attn_split_growth_buffers", ())
            for buffer in reversed(self.verify_scratch.buffers):
                if buffer is not None:
                    release(buffer, runtime=runtime)
        self.verify_scratch = None
        if self.verify_state is not None:
            lease = getattr(self.verify_state, "backing_lease", None)
            leased_buffers = (
                {id(buffer) for buffer in lease.backing.buffers}
                if lease is not None else set()
            )
            for buffer in reversed(self.verify_state.buffers):
                if buffer is not None and id(buffer) not in leased_buffers:
                    release(buffer, runtime=runtime)
            if lease is not None:
                lease.close(runtime=runtime, release=release)
            charge_pool = getattr(self.verify_state, "resident_charge_pool", None)
            charge_token = getattr(self.verify_state, "resident_charge_token", None)
            if charge_token is not None:
                charge_pool.release_private_workspace(charge_token)
            growth_pool = getattr(self.verify_state, "growth_lease_pool", None)
            growth_key = getattr(self.verify_state, "growth_lease_key", None)
            if growth_key is not None:
                growth_pool.release_workspace(growth_key)
        self.verify_state = None
        self.slots.forget()
