"""What a request does after one of its speculative cycles fails, for every MTP adapter."""
from types import SimpleNamespace as NS

import pytest

from hipengine.core.hip import HipError
from hipengine.generation.qwen35_gguf_moe_mtp2 import Qwen35GGUFMoEMTP2Adapter
from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter, _MTP2RequestState
from hipengine.generation.qwen35_paro_mtp2 import Qwen35ParoMTP2Adapter
from hipengine.runtime.qwen35_gguf_state import TargetHiddenRow
from hipengine.speculative.native_cycle import NativeSpecTargetCommitUncertainError

COPY = 0xC0  # the proposal's own copy of the committed hidden row
PLAN = NS(request_ids=(7,), speculative_request_ids=(7,))


class Cycle:
    """One adapter with request 7 at token 9, and a cycle that fails at a chosen point."""

    def __init__(self, kind: str, monkeypatch) -> None:
        self.kind, self.undone = kind, []
        self.session = NS(position=9, _target_hidden_row=TargetHiddenRow(0xA0, False),
                          runtime=NS(device_synchronize=lambda: None))
        self.row = NS(request_id=7, slot=NS(seq_position=9), lease=NS(session=self.session),
                      mtp2_recoverable_failures=0, mtp2_failure_reasons=[])
        self.published: set[int] = set()  # what the runner recorded, until the next cycle
        owner = NS(_row=lambda _rid: self.row, _session=self.session,
                   execution_committed_request_ids=lambda: self.published)
        cls = {"dense": Qwen35GGUFMTP2Adapter, "moe": Qwen35GGUFMoEMTP2Adapter,
               "paro": Qwen35ParoMTP2Adapter}[kind]
        self.adapter = adapter = object.__new__(cls)
        adapter.owner, adapter._disabled_requests, adapter._proposer_pool = owner, set(), []
        adapter._streaming_refused_requests, adapter._sampling_mode_by_request = set(), {}
        self.broken_undo = False
        if kind == "dense":
            executor = NS(restore_request_checkpoint=self.undo,
                          release_request_checkpoint=lambda _backup: None)
            self.state = _MTP2RequestState(7, NS(executor=executor), None, (7,), None, NS(ptr=1))
            monkeypatch.setattr(cls, "_release_request_owners", lambda *_args: None)
            monkeypatch.setattr(cls, "drop_c1_shadow_lifecycle", lambda *_a, **_k: None)
        elif kind == "paro":
            self.state = NS(journal=None, checkpoint=None, prompt_sink=None,
                            draft_snapshots=(), proposer=NS(closed=False, close=lambda: None))
        else:
            self.state = NS()
        adapter._states = {7: self.state}

    def undo(self, _backup=None) -> None:
        if self.broken_undo:
            raise RuntimeError("undo failed")
        self.undone.append(7)

    def draft(self) -> None:
        if self.kind == "dense":
            self.state.proposal_checkpoint = "backup"
            self.state.proposal_checkpoint_restorable = True
            self.state.proposal_context = NS(target_hidden=NS(ptr=COPY))
            self.session._target_hidden_row = TargetHiddenRow(0xBAD, False)
        elif self.kind == "paro":
            self.state.journal = NS(rollback=self.undo)

    def fail(self, point: str, *, undone_inside: bool = False) -> bool:
        """Run the cycle up to ``point``, fail there, and do what the engine does.

        It undoes a cycle only once it holds the cycle's claims. Before that,
        recovery is all that runs.
        """

        error: BaseException = RuntimeError(f"failed: {point}")
        if point != "before drafting":
            self.draft()
        if point == "target may have advanced":
            error = NativeSpecTargetCommitUncertainError("readback", graph_completed=True)
        elif point == "device fault":
            error = HipError(719, "launch")
        elif point == "after publication":
            self.published.add(7)
            if self.kind == "paro":
                self.state.journal = None  # committed
        self.broken_undo = point == "undo"
        if undone_inside:  # a failed target pass undoes itself before it raises
            self.adapter._undo_cycle(self.state)
        # The one-slot MoE cycle runs whole, so the engine calls no rollback for it.
        if self.kind != "moe" and point != "before drafting":
            try:
                self.adapter.rollback_cycle(PLAN, None, error)
            except RuntimeError as failure:
                failure.__context__ = error
                error = failure
        return self.adapter.recover_cycle_failure(PLAN, error)

    @property
    def drafts_again(self) -> bool:
        return 7 in self.adapter._states and 7 not in self.adapter._disabled_requests


ADAPTERS = ("dense", "moe", "paro")
RECOVERED = "precommit_failure_ar_fallback"


@pytest.mark.parametrize("kind", ADAPTERS)
@pytest.mark.parametrize("point", ("before drafting", "after drafting"))
def test_an_undone_cycle_costs_one_plain_step(kind, point, monkeypatch) -> None:
    cycle = Cycle(kind, monkeypatch)
    assert cycle.fail(point)
    assert cycle.row.mtp2_recoverable_failures == 1
    assert cycle.row.mtp2_failure_reasons == [RECOVERED, f"RuntimeError:failed: {point}"]
    # PARO's drafts cannot follow a plain step.
    assert cycle.drafts_again is (kind != "paro")
    if kind == "dense" and point == "after drafting":
        assert cycle.undone == [7] and cycle.state.proposal_context is None
        assert cycle.session._target_hidden_row == TargetHiddenRow(COPY, True)


def test_a_target_pass_that_undid_itself_still_returns_the_hidden_row(monkeypatch) -> None:
    cycle = Cycle("dense", monkeypatch)
    assert cycle.fail("after drafting", undone_inside=True) and cycle.drafts_again
    assert cycle.undone == [7]
    assert cycle.session._target_hidden_row == TargetHiddenRow(COPY, True)


@pytest.mark.parametrize("kind", ("dense", "moe"))
@pytest.mark.parametrize("first", ("before drafting", "after drafting"))
@pytest.mark.parametrize("second", ("before drafting", "after drafting"))
def test_a_second_failure_ends_drafting_but_not_the_request(
    kind, first, second, monkeypatch,
) -> None:
    cycle = Cycle(kind, monkeypatch)
    assert cycle.fail(first) and cycle.drafts_again
    assert cycle.fail(second) and not cycle.drafts_again
    assert cycle.row.mtp2_recoverable_failures == 2


@pytest.mark.parametrize("kind,point,refusal", [
    (kind, point, refusal)
    for point, refusal, kinds in (
        ("target may have advanced", "uncertain_target_commit", ("dense", "moe")),
        ("after publication", "postcommit_eager_commit", ADAPTERS),
        ("device fault", "device_fault", ADAPTERS),
        ("undo", "provider_restore_pending", ("dense", "paro")),
    )
    for kind in kinds
])
def test_an_unproven_request_never_continues(kind, point, refusal, monkeypatch) -> None:
    cycle = Cycle(kind, monkeypatch)
    assert not cycle.fail(point)
    assert cycle.row.mtp2_recoverable_failures == 0
    assert cycle.row.mtp2_failure_reasons[0] == f"{refusal}_ar_fallback_refused"
    if point == "undo":
        assert 7 in cycle.adapter._states, "the only backup was dropped"
