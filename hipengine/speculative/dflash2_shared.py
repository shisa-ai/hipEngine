"""One pass of the target for the drafts of several requests.

A request takes a step when the engine gives it a turn. The first one to get there drafts and
checks for every other request that is waiting for its turn too. Those find their update ready
when their turn comes, so the engine advances each request as if it were alone.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import time
from typing import Any

from hipengine.core.failure import is_device_fault, is_out_of_memory
from hipengine.speculative.dflash2_cycle import DFlash2Cycle, Drafts


@dataclass(frozen=True)
class CheckCosts:
    """What a cycle of several requests costs. Only the proportions matter."""

    # By the target rows of all requests together. Counts in between cost as much as the next one here.
    rows: Mapping[int, float]
    # For each request: a draft, and the commit of what was accepted.
    request: float

    def __call__(self, requests: int, rows: int) -> float:
        last = max(self.rows)
        check = self.rows[last] * rows / last if rows > last else self.rows[min(n for n in self.rows if n >= rows)]
        return check + requests * self.request


# A pass reads all the weights whatever it computes with them, so the first rows are nearly free.
ANY_TARGET = CheckCosts({rows: 80.0 + 7.0 * rows for rows in range(1, 65)}, request=20.0)


def rows_worth_checking(likely: Sequence[Sequence[float]], cost: Callable[[int], float]) -> list[int]:
    """How many drafts of each request to check, for the most tokens per time.

    ``likely`` holds the chance of every draft that it and all before it are right, which falls along
    a request. ``cost`` is the time of a cycle by the target rows of all requests together. Each request
    has a row for its last token, which yields one more, and the likeliest drafts of all come next.
    """

    order = sorted((-chance, place, request) for request, chances in enumerate(likely)
                   for place, chance in enumerate(chances))
    least = len(likely)
    best, best_rate, tokens = 0, least / cost(least), float(least)
    for count, (chance, _, _) in enumerate(order, 1):
        tokens -= chance
        rate = tokens / cost(least + count)
        if rate > best_rate:
            best, best_rate = count, rate
    counts = [0] * least
    for _, _, request in order[:best]:
        counts[request] += 1
    return counts


class _Member:
    def __init__(self, checks: "SharedChecks", cycle: DFlash2Cycle) -> None:
        self.checks, self.cycle = checks, cycle
        self.ready: deque[Any] = deque()

    def step(self) -> dict:
        """The next update of this request.

        What went wrong for another one is raised in its own step, but a device fault at once: it concerns
        everybody, and the other one may never take a step again.
        """
        if not self.ready:
            self.checks.run(self)
        result = self.ready.popleft()
        if isinstance(result, BaseException):
            raise result
        return result


class SharedChecks:
    """The requests that draft for one target. All steps come from one thread, one after another.

    ``lease`` opens a session of that target. It reads no prompt: it holds the rows of a shared check,
    from the first one until fewer than two requests are left.
    """

    def __init__(self, costs: CheckCosts, *, lease: Callable[[], contextlib.AbstractContextManager[Any]],
                 with_room: Callable[[Callable[[], Any]], Any]) -> None:
        self._cost, self._lease, self._with_room = costs, lease, with_room
        self._members: list[_Member] = []
        self._leased: contextlib.ExitStack | None = None
        self._checker: Any = None
        self._no_room = False
        self.refused: str | None = None  # Why this target checks each request by itself.

    @contextlib.contextmanager
    def joined(self, cycle: DFlash2Cycle) -> Iterator[_Member]:
        member = _Member(self, cycle)
        self._members.append(member)
        try:
            yield member
        finally:
            self._members.remove(member)
            self._no_room = False
            if len(self._members) < 2:
                self._close_checker()

    def run(self, first: _Member) -> None:
        """One cycle for ``first`` and every other request that has no update waiting."""
        try:
            self._run(first)
        except Exception as error:
            if is_device_fault(error):
                self._close_checker(error)  # Not to be used again.
            raise

    def _run(self, first: _Member) -> None:
        started = time.perf_counter()
        members = [first, *(
            member for member in self._members
            if member is not first and not member.ready and not member.cycle.finished)]
        if len(members) == 1 or self.refused or self._no_room:
            first.ready.append(first.cycle.step())
            return
        offers: list[tuple[_Member, Drafts]] = []
        for member in members:
            try:
                offers.append((member, member.cycle.offer()))
            except Exception as error:
                if member is first or is_device_fault(error):
                    raise
                member.ready.append(error)
        counts = rows_worth_checking(
            [drafts.likely for _, drafts in offers], lambda rows: self._cost(len(offers), rows))
        offers = [(member, drafts.first(count)) for (member, drafts), count in zip(offers, counts)]
        checking = time.perf_counter()
        try:
            results = self._with_room(lambda: self._check(offers))
        except Exception as error:
            # Nothing is committed yet, so the others can try again in their own steps.
            self._close_checker(error)
            if is_device_fault(error):
                raise
            if isinstance(error, NotImplementedError):
                self.refused = str(error)
            elif is_out_of_memory(error):
                self._no_room = True  # Until there are fewer requests.
            else:
                raise
            first.ready.append(first.cycle.check(offers[0][1], started))
            return
        checked = time.perf_counter() - checking
        for (member, drafts), verified in zip(offers, results):
            cycle, session = member.cycle, member.cycle.session
            position = int(session.position)

            def commit(row: int) -> None:
                self._checker._commit_deferred_packed_verify_state(
                    verified.deferred_packed_state, session, commit_row_index=row,
                    position=position + row + 1, hidden_rows=row + 1)

            cycle.stage_s["verify"] += checked
            cycle.shared_checks += 1
            try:
                member.ready.append(cycle.settle(drafts, verified, commit, started))
            except Exception as error:
                if is_device_fault(error):
                    raise
                member.ready.append(error)

    def _check(self, offers: Sequence[tuple[_Member, Drafts]]) -> Sequence[Any]:
        if self._leased is None:
            with contextlib.ExitStack() as stack:
                self._checker = stack.enter_context(self._lease())
                self._leased = stack.pop_all()
        return self._checker.verify_target_blocks_batch(
            [dict(
                session=member.cycle.session, input_token_ids=[member.cycle.root, *drafts.tokens],
                bulk_attention_mode="bulk", use_wmma_prefill=True, capture_linear_state_rows=True,
                defer_linear_state_commit=True, defer_state_scatter=True,
                require_logits=member.cycle.control.needs_prefill_logits,
            ) for member, drafts in offers],
            capture_prefill_gdn=True, capture_layer_output_hidden=offers[0][0].cycle.tap_layers)

    def _close_checker(self, error: BaseException | None = None) -> None:
        leased, self._leased, self._checker = self._leased, None, None
        if leased is None:
            return
        try:
            leased.__exit__(type(error) if error else None, error, None)
        except BaseException as raised:
            if raised is not error:
                raise


__all__ = ["ANY_TARGET", "CheckCosts", "SharedChecks", "rows_worth_checking"]
