"""Which rows run together in one engine tick, and what each of them receives.

Each case names the due rows by letter and the groups that must run, in order:

====  ==========================================================
 M    wants drafts; the provider serves it alone
 x    wants drafts; the provider refuses it
 j    wants drafts; the provider serves it only beside another j
 d    registered for drafts, but its runner has stopped drafting it
 D    the same, and the provider would still accept it in a cycle
 p    plain; the provider refuses it
 q    plain; the provider would accept it in a shared cycle
====  ==========================================================

``MM+p`` is one cycle of two rows, then plain decoding of the third. Upper-case
groups in ``[..]`` ran a cycle; bare ones decoded plainly.
"""

from __future__ import annotations

import pytest
from test_unit_speculative_peer_capability import _PeerEligibilityRunner

from hipengine.generation.engine_loop import ExecutionFailure, ResidentEngineLoop


class _Runner(_PeerEligibilityRunner):
    def __init__(self, *, together: int, width: int | None) -> None:
        super().__init__(max_group_rows=together)
        self.steps: list[tuple[str, tuple[int, ...]]] = []
        self.made: dict[int, list[int]] = {}
        self.stopped: set[int] = set()
        if width is not None:
            self.speculative_partition_max_requests = lambda work: width

    def speculative_live_candidate_count(self, request_id, registered):
        return 0 if request_id in self.stopped else registered

    def decode_batch(self, work, *, commit):
        out = super().decode_batch(work, commit=commit)
        self.steps.append(("plain", tuple(work.request_ids)))
        for token in out:
            self.made.setdefault(token.request_id, []).append(token.token_id)
        return out

    def execute_speculative_cycle(self, plan, *, commit):
        result = super().execute_speculative_cycle(plan, commit=commit)
        self.steps.append(("cycle", tuple(plan.request_ids)))
        accept = result.accept_result
        for rid, drafts, last in zip(
                accept.request_ids, accept.accepted_tokens, accept.correction_or_bonus_tokens, strict=True):
            self.made.setdefault(rid, []).extend((*drafts, last))
        return result


class _Bench:
    """A loop whose rows are named by letter, in submission order."""

    def __init__(self, *, together: int = 8, width: int | None = None, capacity: int = 9) -> None:
        self.runner = _Runner(together=together, width=width)
        self.loop = ResidentEngineLoop(
            self.runner, capacity=capacity, prefill_chunk_size=8, prefill_decode_policy="protect_ttft")
        self.letters: dict[int, str] = {}
        self.got: dict[int, list[int]] = {}

    def add(self, letters: str, *, tokens: int = 40) -> tuple[int, ...]:
        ids = []
        for letter in letters:
            if letter in "pq":
                rid = self.loop.submit([10], max_new_tokens=tokens)
            else:
                rid = self.loop.submit_speculative([10], max_new_tokens=tokens, desired_candidate_count=1)
            self.letters[rid] = letter
            ids.append(rid)
            if letter in "MDq":
                self.runner.eligible.add(rid)
            if letter == "j":
                self.runner.joint_rows.add(rid)
            if letter in "dD":
                self.runner.stopped.add(rid)
        return tuple(ids)

    def tick(self) -> str:
        """Run ticks until one decodes; return its groups and check what clients got."""

        for _ in range(20):
            self.runner.steps.clear()
            self.runner.made.clear()
            self.runner.plans.clear()
            self.runner.k0_prepares.clear()
            received: dict[int, list[int]] = {}
            for event in self.loop.poll(max_ticks=1):
                if event.kind == "token":
                    received.setdefault(event.request_id, []).append(event.token_id)
            if self.runner.steps:
                break
        ran = [rid for _, ids in self.runner.steps for rid in ids]
        assert len(ran) == len(set(ran)), "a row ran twice in one tick"
        assert received == self.runner.made, "a client got something other than its row produced"
        self.last = {rid: route for route, ids in self.runner.steps for rid in ids}
        published = [rid for plan in self.runner.plans for rid in plan.request_ids]
        assert len(published) == len(set(published)), "a row was reported in two groups"
        if any(self.loop._speculative_candidate_counts.get(rid) for rid in ran):
            assert set(ran) <= set(published), "a row ran without a reason"
        for plan in self.runner.plans:
            for rid, asked, planned in zip(
                    plan.request_ids, plan.requested_candidate_counts, plan.candidate_counts, strict=True):
                assert asked == (self.letters[rid] not in "pq"), "a plan forgot what its row registered"
                assert not planned or self.letters[rid] in "Mj", "a row that does not draft was planned to"
        limit = getattr(self.runner, "speculative_partition_max_requests", None)
        cycles = [ids for route, ids in self.runner.steps if route == "cycle" and len(ids) > 1]
        assert limit is None or all(len(ids) <= limit(None) for ids in cycles), "a cycle broke the limit"
        prepared = [rid for ids, _ in self.runner.k0_prepares for rid in ids]
        assert len(prepared) == len(set(prepared)), "a row was prepared twice"
        assert all(self.last[rid] == "plain" for rid in prepared), "a drafting row was prepared to stop"
        return "+".join(
            f"[{names}]" if route == "cycle" else names
            for route, ids in self.runner.steps
            for names in ("".join(self.letters[rid] for rid in ids),)
        )


@pytest.mark.parametrize(("rows", "together", "width", "groups"), [
    # Nobody drafts, or the provider serves everyone.
    ("p", 8, None, "p"),
    ("ppp", 8, None, "ppp"),
    ("M", 8, None, "[M]"),
    ("MMM", 8, None, "[MMM]"),
    ("Mq", 8, None, "[Mq]"),
    ("jj", 8, None, "[jj]"),
    # The provider serves each row but not the group: it stays one plain batch.
    ("MM", 1, None, "MM"),
    ("MMM", 2, None, "MMM"),
    # A plain or refused row beside rows that can draft.
    ("Mp", 8, None, "[M]+p"),
    ("pMpM", 8, None, "[MM]+pp"),
    ("Mxp", 8, None, "[M]+xp"),
    ("Mjj", 8, None, "[M]+[jj]"),
    ("MMp", 1, None, "MMp"),
    ("xMq", 8, None, "[Mq]+x"),
    # Nobody can draft right now.
    ("x", 8, None, "x"),
    ("xp", 8, None, "xp"),
    ("jp", 8, None, "jp"),
    ("xxp", 8, None, "xxp"),
    # A row that stopped drafting is a plain row.
    ("dd", 8, 1, "dd"),
    ("dMd", 8, 1, "[M]+dd"),
    # Also when the provider would still take it: it rides along without drafts.
    ("D", 8, None, "D"),
    ("DD", 8, None, "DD"),
    ("Dq", 8, None, "Dq"),
    ("Dp", 8, None, "Dp"),
    ("DM", 8, None, "[DM]"),
    ("DMq", 8, None, "[DMq]"),
    ("DMp", 8, None, "[DM]+p"),
    ("DdM", 8, None, "[DM]+d"),
    ("DMM", 8, 2, "[MM]+D"),
    ("DM", 8, 1, "[M]+D"),
    ("DMM", 8, 0, "DMM"),
    # Below, at and above the width limit.
    ("M", 2, 2, "[M]"),
    ("MM", 2, 2, "[MM]"),
    ("MMM", 2, 2, "[MM]+[M]"),
    ("MMMMM", 2, 2, "[MM]+[MM]+[M]"),
    ("MM", 1, 1, "[M]+[M]"),
    ("MxM", 2, 2, "[M]+[M]+x"),
    ("MMMq", 2, 2, "[MM]+[M]+q"),
    # A limit of zero means: no cycles for this group.
    ("M", 8, 0, "[M]"),
    ("MM", 8, 0, "MM"),
    ("MMMMM", 8, 0, "MMMMM"),
    # The same limit beside a plain row.
    ("MMMp", 2, 2, "[MM]+[M]+p"),
    ("MMMp", 8, 2, "[MM]+[M]+p"),
    ("MMp", 1, 1, "[M]+[M]+p"),
    ("MxMp", 1, 1, "[M]+[M]+xp"),
    ("MMp", 8, 0, "MMp"),
    # The limit counts every row of a cycle, so plain rows leave one that is too wide.
    ("Mq", 8, 2, "[Mq]"),
    ("Mq", 8, 1, "[M]+q"),
    ("Mq", 8, 0, "[M]+q"),
    ("MMq", 8, 3, "[MMq]"),
    ("MMq", 8, 2, "[MM]+q"),
    ("MMq", 8, 1, "[M]+[M]+q"),
    ("MMq", 8, 0, "MMq"),
    ("MMMq", 8, 4, "[MMMq]"),
    ("MMMq", 8, 3, "[MMM]+q"),
    ("MMMq", 8, 2, "[MM]+[M]+q"),
    ("qMqM", 8, 2, "[MM]+qq"),
    # The same rows group the same way beside one the provider refuses.
    ("MMMqp", 8, 2, "[MM]+[M]+qp"),
    ("xMMMq", 8, 2, "[MM]+[M]+xq"),
    ("MMqp", 8, 3, "[MMq]+p"),
    # Whatever the reason, the rows that do not draft share one plain batch.
    ("xxp", 8, 0, "xxp"),
    ("xxp", 8, 1, "xxp"),
    ("xxx", 8, 2, "xxx"),
    ("xMxMp", 2, 2, "[MM]+xxp"),
    ("jjqp", 8, None, "[jj]+qp"),
    ("Mjj", 8, 1, "[M]+jj"),
])
def test_groups_of_one_tick(rows, together, width, groups) -> None:
    bench = _Bench(together=together, width=width)
    bench.add(rows)
    assert bench.tick() == groups
    assert "".join(sorted(bench.letters[rid] for rid in bench.last)) == "".join(sorted(rows))


@pytest.mark.parametrize(("rows", "groups"), [
    ("MM", "[M]+[M]"), ("MMp", "[M]+[M]+p"), ("Mx", "[M]+x"), ("xx", "xx")])
def test_groups_with_the_singleton_measurement_flag(monkeypatch, rows, groups) -> None:
    monkeypatch.setenv("HIPENGINE_SPEC_MTP_SPLIT_REFUSED_GROUPS", "1")
    bench = _Bench(together=1)
    bench.add(rows)
    assert bench.tick() == groups


def test_a_row_that_stops_drafting_stays_in_the_shared_cycle_without_drafts() -> None:
    bench = _Bench()
    first, second = bench.add("MM")
    assert bench.tick() == "[MM]"
    assert bench.runner.plans[-1].candidate_counts == (1, 1)
    bench.runner.stopped.add(first)
    bench.letters[first] = "D"
    assert bench.tick() == "[DM]"
    plan = bench.runner.plans[-1]
    assert (plan.candidate_counts, plan.requested_candidate_counts) == ((0, 1), (1, 1))
    assert [reason.value for reason in plan.reasons] == ["policy_selected_ar", "speculative_qualified"]
    bench.loop.cancel(second)
    assert bench.tick() == "D"
    plan = bench.runner.plans[-1]
    assert (plan.candidate_counts, plan.requested_candidate_counts) == ((0,), (1,))
    assert [reason.value for reason in plan.reasons] == ["policy_selected_ar"]


def test_a_late_arrival_joins_at_the_next_tick() -> None:
    bench = _Bench(together=2, width=2)
    bench.add("MM")
    assert bench.tick() == "[MM]"
    bench.add("M")
    assert bench.tick() == "[MM]+[M]"


def test_groups_follow_rows_that_leave() -> None:
    bench = _Bench()
    first, _second, plain = bench.add("MMp")
    assert bench.tick() == "[MM]+p"
    bench.loop.cancel(first)
    assert bench.tick() == "[M]+p"
    bench.loop.cancel(plain)
    assert bench.tick() == "[M]"
    bench.add("p")
    assert bench.tick() == "[M]+p"


def test_a_row_that_finishes_in_one_group_does_not_disturb_the_next() -> None:
    bench = _Bench(together=2, width=2)
    bench.add("MM", tokens=2)
    bench.add("MM")
    assert bench.tick() == "[MM]+[MM]"
    assert bench.loop.active_count == 2
    assert bench.tick() == "[MM]"


def test_a_contained_failure_retires_its_own_group_and_the_rest_still_run() -> None:
    bench = _Bench(together=2, width=2)
    lost = bench.add("MM")
    bench.add("MM")
    execute = bench.runner.execute_speculative_cycle

    def fail(plan, *, commit):
        if set(plan.request_ids) <= set(lost):
            raise RuntimeError("verify failed")
        return execute(plan, commit=commit)

    bench.runner.execute_speculative_cycle = fail
    bench.runner.contain_execution_failure = (
        lambda error, *, phase, request_ids, work_kind: ExecutionFailure(
            request_ids=request_ids, phase=phase, work_kind=work_kind,
            mutation="none", reason=str(error), error=error))
    assert bench.tick() == "[MM]"
    assert not set(bench.last) & set(lost)
    assert bench.loop.active_count == 2
    assert bench.tick() == "[MM]"


def test_a_failed_cycle_costs_only_its_own_group_its_drafts() -> None:
    """The rows of a recovered cycle still decode in the same tick."""

    bench = _Bench(together=2, width=2)
    first = bench.add("MMMM")[:2]
    execute = bench.runner.execute_speculative_cycle

    def fail(plan, *, commit):
        if set(plan.request_ids) <= set(first):
            raise RuntimeError("no verify graph")
        return execute(plan, commit=commit)

    bench.runner.execute_speculative_cycle = fail
    bench.runner.recover_speculative_cycle_failure = lambda plan, error: True
    assert bench.tick() == "MM+[MM]"
