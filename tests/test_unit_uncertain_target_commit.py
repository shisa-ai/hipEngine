"""A target graph that may have committed must not be continued from.

The graph advances the target on the device before the host cursor moves, so a
failure between the two leaves cursors that look canonical over state that is
not. These tests cover the launch that names it, the verifier that can undo it,
and both adapters that decide what happens to the row.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import hipengine.runtime.qwen35_gguf_mtp as mtp_module
from hipengine.core.hip import HipError
from hipengine.core.hipblaslt import HipblasLtError
from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner
from hipengine.generation.qwen35_gguf_moe_mtp2 import Qwen35GGUFMoEMTP2Adapter
from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter
from hipengine.runtime.gguf_native_spec_cycle import _report_uncertain_commit
from hipengine.speculative.native_cycle import NativeSpecTargetCommitUncertainError

ADAPTERS = (Qwen35GGUFMTP2Adapter, Qwen35GGUFMoEMTP2Adapter)
PLAN = SimpleNamespace(speculative_request_ids=(7,))


def _uncertain(cause=None, *, completed=True, restored=False):
    error = NativeSpecTargetCommitUncertainError("uncertain", graph_completed=completed)
    error.__cause__ = cause
    error.target_restored = restored
    return error


def _adapter(cls, *, position=9, committed=()):
    row = SimpleNamespace(
        request_id=7,
        slot=SimpleNamespace(seq_position=9),
        lease=SimpleNamespace(session=SimpleNamespace(position=position)),
        mtp2_recoverable_failures=0,
        mtp2_failure_reasons=[],
    )
    adapter = object.__new__(cls)
    adapter._disabled_requests = set()
    adapter.owner = SimpleNamespace(
        _row=lambda _rid: row,
        execution_committed_request_ids=lambda: frozenset(committed),
    )
    return adapter, row


@pytest.mark.parametrize("phase", ["staging", "submitted", "completed"])
@pytest.mark.parametrize("commits", [True, False])
def test_launch_names_a_failure_only_once_a_committing_graph_was_submitted(phase, commits):
    @_report_uncertain_commit
    def launch(self):
        assert self.launch_phase == "staging", "a retained graph kept its last phase"
        self.launch_phase = phase
        raise HipError(719, "boom")

    graph = SimpleNamespace(device_accept_commit=commits, launch_phase="completed")
    with pytest.raises(RuntimeError) as caught:
        launch(graph)
    if phase == "staging" or not commits:
        assert type(caught.value) is HipError
        return
    assert isinstance(caught.value, NativeSpecTargetCommitUncertainError)
    assert caught.value.graph_completed is (phase == "completed")
    assert isinstance(caught.value.__cause__, HipError)


@pytest.mark.parametrize("cls", ADAPTERS)
def test_uncertain_commit_retires_the_row_although_its_cursor_matches(cls):
    adapter, row = _adapter(cls)
    error = RuntimeError("cleanup failed later")
    error.__context__ = _uncertain(RuntimeError("readback"))
    assert adapter.recover_cycle_failure(PLAN, error) is False
    assert row.mtp2_failure_reasons[0] == "uncertain_target_commit_ar_fallback_refused"
    assert adapter.containment_evidence(PLAN, error) == ("partial", (7,))


@pytest.mark.parametrize("cls", ADAPTERS)
def test_uncertain_commit_behind_a_device_fault_stays_fatal(cls):
    adapter, _row = _adapter(cls)
    error = _uncertain(HipError(719, "launch"), completed=False)
    assert adapter.recover_cycle_failure(PLAN, error) is False
    assert adapter.containment_evidence(PLAN, error) is None


@pytest.mark.parametrize("cls", ADAPTERS)
def test_restored_target_still_falls_back_to_autoregressive(cls):
    adapter, _row = _adapter(cls)
    assert adapter.recover_cycle_failure(PLAN, _uncertain(restored=True)) is True


def test_moe_cursor_past_the_published_tokens_retires_only_that_row():
    adapter, _row = _adapter(Qwen35GGUFMoEMTP2Adapter, position=11)
    error = RuntimeError("draft KV repair failed")
    assert adapter.recover_cycle_failure(PLAN, error) is False
    assert adapter.containment_evidence(PLAN, error) == ("partial", (7,))
    wrapped = RuntimeError("draft KV repair failed")
    wrapped.__cause__ = HipError(719, "copy")
    assert adapter.containment_evidence(PLAN, wrapped) is None


def test_moe_published_and_unplaced_failures_keep_their_verdicts():
    adapter, _row = _adapter(Qwen35GGUFMoEMTP2Adapter, position=11, committed=(7,))
    assert adapter.containment_evidence(PLAN, RuntimeError("late")) == ("committed", (7,))
    adapter, _row = _adapter(Qwen35GGUFMoEMTP2Adapter)
    assert adapter.recover_cycle_failure(PLAN, RuntimeError("early")) is True
    assert adapter.containment_evidence(PLAN, RuntimeError("early")) is None


def _faults():
    launch = HipError(719, "launch")
    matmul = HipblasLtError(6, "matmul")
    wrapped = RuntimeError("cleanup")
    wrapped.__context__ = launch
    return (launch, matmul, wrapped, ExceptionGroup("undo", [matmul]),
            _uncertain(launch, restored=True), KeyboardInterrupt())


@pytest.mark.parametrize("cls", ADAPTERS)
@pytest.mark.parametrize("error", _faults())
def test_fault_precludes_fallback_and_retirement_even_with_matching_cursors(cls, error):
    adapter, row = _adapter(cls)
    assert not adapter.recover_cycle_failure(PLAN, error)
    assert row.mtp2_recoverable_failures == 0
    for committed in ((), (7,)):
        adapter, _ = _adapter(cls, position=11, committed=committed)
        assert adapter.containment_evidence(PLAN, error) is None


@pytest.mark.parametrize("phase", ["prefill", "decode", "speculative_cycle"])
@pytest.mark.parametrize("error", _faults())
def test_runner_rejects_fault_before_claiming_rows(phase, error):
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner._execution_stepped_request_ids = {7}
    runner._execution_step_request_id = 7
    runner._execution_speculative_plan = PLAN
    runner._resolved_mtp2_adapter = lambda: SimpleNamespace(
        containment_evidence=lambda *_: ("partial", (7,))
    )
    runner._quiesce_after_execution_failure = lambda _: True
    assert runner.contain_execution_failure(
        error, phase=phase, request_ids=(7,), work_kind=phase,
    ) is None


class _Journal:
    """Restore the recurrent state only from a snapshot somebody marked."""

    def __init__(self, *, producer: bool) -> None:
        self.producer_capture_initial_state = producer
        self.initial_state_only = True
        self.initial_state_captured = False
        self.state_restored = False

    def capture_initial(self, **_kwargs) -> None:
        self.initial_state_captured = not self.producer_capture_initial_state

    def mark_initial_state_captured(self) -> None:
        self.initial_state_captured = True

    def restore_initial(self, **_kwargs) -> None:
        self.state_restored = self.initial_state_captured


def _failing_prepare(journal, target_call):
    verifier = object.__new__(mtp_module.Qwen35GGUFTransactionalVerifier)
    verifier.capture_prefill_gdn = None
    verifier.target = SimpleNamespace(
        position=25,
        verify_target_from_device_proposal=target_call,
        last_native_spec_target_submitted=True,
        last_native_spec_target_capture_ms=0.0,
        last_native_spec_target_submit_ms=0.0,
        last_native_spec_target_readback_ms=0.0,
        last_native_spec_target_fallback_reason=None,
    )
    verifier.backend = "hip_gfx1100"
    verifier.target_verify_mode = "native"
    verifier.max_candidate_budget = 3
    verifier.closed = False
    verifier._prepared = None
    verifier.journal = verifier._primary_journal = journal
    verifier._serial_journal = None
    verifier._validate_chain = lambda _batch: None
    verifier._publish_position = lambda *_a, **_kw: None
    verifier._synchronize = lambda _stream: None
    batch = SimpleNamespace(
        mode="verify_chain", rows=3, request_ids=(0,), positions=(25, 26, 27),
        root_rows=(0,), tokens=(7, 0, 0),
    )
    bucket = SimpleNamespace(
        replay_count=0,
        owner=SimpleNamespace(spec=SimpleNamespace(mode="verify_chain", max_rows=3)),
    )
    with pytest.raises(RuntimeError) as caught:
        verifier.prepare(
            batch, transaction_id=1, graph_bucket=bucket, remaining_decode=(2,),
            device_proposal=SimpleNamespace(budget=2, request_id=0),
        )
    return caught.value


@pytest.mark.parametrize(
    ("producer", "completed", "restored"),
    [(True, True, True), (True, False, False), (False, False, True)],
)
def test_prepare_restores_only_from_a_whole_snapshot(producer, completed, restored):
    def target_call(*_args, **_kwargs):
        raise _uncertain(RuntimeError("readback"), completed=completed)

    journal = _Journal(producer=producer)
    error = _failing_prepare(journal, target_call)
    assert journal.state_restored is restored
    assert error.target_restored is restored


def test_prepare_restores_a_committed_graph_whose_result_fails_a_check():
    journal = _Journal(producer=True)
    error = _failing_prepare(
        journal,
        lambda *_a, **_kw: SimpleNamespace(device_accept_commit=True, start_position=99),
    )
    assert "changed the declared root position" in str(error)
    assert journal.state_restored is True
