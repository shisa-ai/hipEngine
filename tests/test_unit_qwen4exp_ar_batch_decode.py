"""CPU unit: opt-in full-model AR batch decode inside the Qwen4Exp generator.

Every test drives fake c1 runners and a fake batch runner, so the assertions are
about the wiring contracts and never about device arithmetic:

* one N-row batch call per decode tick, never N c1 ``step`` calls;
* physical slots follow the request, not the scheduler's slot order, and a
  scheduler compaction moves no state;
* the c1 prefill is imported exactly once per request, at its own position;
* cancel/discard/admission-rollback release the pinned slot, and a reused slot
  gets a fresh owner token;
* a poisoned step releases every participating slot, fails the tick, and leaves
  nothing that could silently continue on the c1 path;
* In a server for one request, a drafting row never holds a batch slot.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.dispatch import SlotMove, WorkItem, WorkKind
from hipengine.generation.deadline import GenerationCancellationToken
from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.qwen4_exp_ar_batch import Qwen4ExpARBatchOwner, Qwen4ExpARBatchStepError
AR_BATCH_ENV = "HIPENGINE_QWEN4_EXP_AR_BATCH"
from hipengine.generation.qwen4_exp_gguf import Qwen4ExpResidentServingRunner
from hipengine.generation.registry import GenerationRequest
from tests._qwen4exp_ar_batch_fixtures import (
    FakeBatchRunner,
    FakeC1Runner,
    FakeDraft,
    FakeMTPProvider,
    make_generator,
)


def _request(prompt, *, max_tokens=3, **kwargs):
    return GenerationRequest(
        prompts=(prompt,), max_tokens=max_tokens, temperature=0.0, top_p=1.0,
        ignore_eos=True, **kwargs,
    )


def _register(native, request_id, prompt, *, max_tokens=3, **kwargs):
    native.register_batch(
        (request_id,), _request(prompt, max_tokens=max_tokens, **kwargs),
        prompt_rows=(prompt,),
    )


def _prefill_work(request_id, prompt):
    return WorkItem(
        kind=WorkKind.PREFILL, request_ids=(request_id,),
        row_to_request=(request_id,) * len(prompt), token_rows=(prompt,),
    )


def _prefill(native, request_id, prompt, *, max_tokens=3, **kwargs):
    _register(native, request_id, prompt, max_tokens=max_tokens, **kwargs)
    native.reserve_admission(SimpleNamespace(request_id=request_id))
    native.prefill_batch(_prefill_work(request_id, prompt), commit=True)


def _decode(native, request_ids, *, slot_ids=()):
    return native.decode_batch(
        WorkItem(
            kind=WorkKind.DECODE, request_ids=tuple(request_ids),
            row_to_request=tuple(request_ids),
            token_rows=tuple((0,) for _ in request_ids),
            slot_ids=tuple(slot_ids),
            active_mask=tuple(True for _ in request_ids) if slot_ids else (),
        ),
        commit=True,
    )


@pytest.fixture
def batch_env(monkeypatch):
    monkeypatch.delenv(AR_BATCH_ENV, raising=False)
    monkeypatch.setattr(
        "hipengine.runtime.qwen4_exp_batch_runner.Qwen4ExpGGUFBatchRunner",
        FakeBatchRunner,
    )


def _patch_extra_runners(monkeypatch):
    """Only the primary runner is real; the c2 pool grows with fakes."""

    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        lambda *args, **kwargs: FakeC1Runner(bias=10),
    )


def _native(monkeypatch):
    _patch_extra_runners(monkeypatch)
    generator = make_generator()
    native = generator.create_resident_model_runner(capacity=2)
    assert isinstance(native, Qwen4ExpResidentServingRunner)
    return generator, native


def _batch(native):
    return native.decode_telemetry()["ar_batch"]


def test_external_runner_keeps_the_request_owned_c1_step(monkeypatch) -> None:
    """An external runner lacks resident batch storage and keeps c1 ownership."""

    generator, native = _native(monkeypatch)
    resident = generator._resident
    generator._resident = None
    native._prepare_ar_batch()
    # Supply owned weights for the existing c2 staging fixture after checking
    # external-runner route selection; no production rollback control is used.
    generator._resident = resident
    try:
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4))
        generated = _decode(native, (1, 2))
        assert [item.request_id for item in generated] == [1, 2]
        telemetry = native.decode_telemetry()
        assert telemetry["decode_path"] == "qwen4exp_c1_request_owned_step"
        assert telemetry["ar_batch"] is None
        for request_id in (1, 2):
            row = native._row(request_id)
            assert [name for name, _ in row.runner.calls] == ["prefill_append", "step"]
            assert row.runner.position == len(row.prompt_ids) + 1
    finally:
        native.close()


def test_the_first_token_is_announced_before_its_step_and_sampled_once(batch_env, monkeypatch) -> None:
    generator, native = _native(monkeypatch)
    try:
        sampled, sample = [], native.generator._controlled_token
        monkeypatch.setattr(native.generator, "_controlled_token", lambda *args: sampled.append(1) or sample(*args))
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4), max_tokens=1)
        steps = _batch(native)["steps"]
        announced = native.announce_first_tokens((1, 2))
        # The second request ends with its first token, which no step delays.
        assert [item.request_id for item in announced] == [1] and not announced[0].finished
        assert _batch(native)["steps"] == steps and len(sampled) == 2
        assert native.announce_first_tokens((1, 2)) == (), "one announcement per request"
        first, last = _decode(native, (1, 2))
        assert (first.token_id, first.finished, last.finished) == (announced[0].token_id, False, True)
        assert announced[0].stream_chunk.text and len(sampled) == 2
        assert first == announced[0], "a stream that ignores the announcement misses nothing"
        second, = _decode(native, (1,))
        assert len(sampled) == 3 and native._row(1).generated_ids == [first.token_id, second.token_id]
        assert native.announce_first_tokens((1,)) == ()
    finally:
        native.close()


def test_one_shared_step_per_tick_replaces_n_c1_steps(batch_env, monkeypatch) -> None:
    """Two rows advance in one 2-row call, and no c1 runner is stepped."""

    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4))
        fake = native._ar_batch.runner
        assert _batch(native)["imports"] == 2
        assert fake.import_calls == [(0, 1, 2), (1, 2, 2)]
        first = _decode(native, (1, 2))
        assert [item.request_id for item in first] == [1, 2]
        assert len(fake.step_calls) == 1
        slots, owners, tokens, capture = fake.step_calls[0]
        assert slots == (0, 1)
        assert owners == fake.owners_of(slots)
        assert capture is False
        assert _batch(native)["step_widths"] == {"2": 1}
        # The sampled token is the c1 prefill's argmax; the batch step only
        # produces the next tick's logits, so it shows up on the second tick.
        second = _decode(native, (1, 2))
        assert second[0].token_id == tokens[0] + FakeBatchRunner.token_bias
        assert second[1].token_id == tokens[1] + 2 * FakeBatchRunner.token_bias
        assert len(fake.step_calls) == 2
        assert _batch(native)["step_widths"] == {"2": 2}
        # Both staging runners went back to the pool after their imports and
        # were never stepped.
        for request_id in (1, 2):
            assert native._row(request_id).runner is None
        assert len(native._available) == 2
        # A returned runner is the next one handed out, so one runner may have
        # prefilled both rows; none was ever stepped.
        calls = [name for runner in native._available for name, _ in runner.calls]
        assert calls == ["prefill_append", "prefill_append"]
    finally:
        native.close()


def test_driver_decodes_two_rows_with_one_step_per_tick(batch_env, monkeypatch) -> None:
    """End to end through the scheduler: 3 tokens each, two shared steps."""

    _patch_extra_runners(monkeypatch)
    generator = make_generator()
    driver = SubmitPollTextGenerator(
        generator,
        config=EngineLoopConfig(
            max_active_requests=2, max_prefill_chunk_tokens=8,
            # Complete both prefills before decoding so the shared step's width
            # is the batch's, not the TTFT policy's.
            prefill_decode_policy="protect_ttft",
        ),
    )
    try:
        outputs = driver.generate_detailed(
            GenerationRequest(
                prompts=((1, 2, 3), (4, 5)), max_tokens=3, temperature=0.0,
                top_p=1.0, ignore_eos=True,
            )
        )
        native = generator._resident_model_runner
        assert native is not None
        fake = native._ar_batch.runner
        # Tick 1 samples the prefill logits and steps; tick 2 samples and steps;
        # tick 3 samples the final token, which finishes on length.
        assert [call[0] for call in fake.step_calls] == [(0, 1), (0, 1)]
        assert [len(output.generated_token_ids) for output in outputs] == [3, 3]
        assert outputs[0].generated_token_ids != outputs[1].generated_token_ids
        assert native.decode_telemetry()["decode_path"] == "qwen4exp_full_model_ar_batch"
        assert _batch(native)["step_widths"] == {"2": 2}
        assert _batch(native)["imports"] == 2
        # Each response names the physical width its own steps ran at, so a
        # caller cannot read a per-request "1" and conclude it was serial.
        for output in outputs:
            batch = (output.telemetry.diagnostics or {})["decode_batch"]
            assert batch["execution_path"] == "qwen4exp_full_model_ar_batch"
            assert batch["step_widths"] == {"2": 2}
            assert batch["max_width"] == 2
            assert batch["steps"] == 2
            assert output.telemetry.decode_state.execution_path == (
                "qwen4exp_full_model_ar_batch"
            )
        # No c1 runner took a decode step: every c1 position still equals the
        # prompt it prefilled.
        assert sorted(int(runner.position) for runner in native._all_runners) == sorted(
            len(prompt) for prompt in ((1, 2, 3), (4, 5))
        )
    finally:
        driver.close()


def test_chunked_prefill_imports_once_at_the_final_position(batch_env, monkeypatch) -> None:
    """A multi-chunk c1 prefill imports one complete state, never a partial one."""

    generator, native = _native(monkeypatch)
    try:
        _register(native, 1, (1, 2, 3, 4))
        native.reserve_admission(SimpleNamespace(request_id=1))
        fake = native._ar_batch.runner
        native.prefill_batch(
            WorkItem(
                kind=WorkKind.PREFILL, request_ids=(1,),
                row_to_request=(1, 1), token_rows=((1, 2),),
            ),
            commit=True,
        )
        assert fake.import_calls == []
        assert native._ar_batch.owns(1)
        native.prefill_batch(
            WorkItem(
                kind=WorkKind.PREFILL, request_ids=(1,),
                row_to_request=(1, 1), token_rows=((3, 4),),
            ),
            commit=True,
        )
        assert fake.import_calls == [(fake.admit_calls[0], 1, 4)]
        assert native._row(1).next_result is not None
    finally:
        native.close()


def test_prepared_context_answers_only_for_a_prepared_open_runner(batch_env, monkeypatch) -> None:
    """A server asks before every request, from its own thread, instead of queueing behind a pass."""

    generator = make_generator()
    assert generator.prepared_context(max_sequence_length=8) is None
    generator, native = _native(monkeypatch)
    try:
        assert generator.prepared_context(max_sequence_length=8) is None
        native.prepare()
        assert generator.prepared_context(max_sequence_length=8) == generator.prepare(max_sequence_length=8) == 8
        assert generator.prepared_context() == generator.runner.max_sequence_length
        with pytest.raises(ValueError, match="admitted sequence capacity"):
            generator.prepared_context(max_sequence_length=generator.runner.max_sequence_length + 1)
        with pytest.raises(NotImplementedError, match="kv_storage"):
            generator.prepared_context(sampling_params=SimpleNamespace(kv_storage="int8"))
    finally:
        native.close()
    assert generator.prepared_context(max_sequence_length=8) is None


def test_physical_slots_follow_the_request_not_the_scheduler_order(batch_env, monkeypatch) -> None:
    """Descending free slots and shuffled scheduler slots keep row identity."""

    generator, native = _native(monkeypatch)
    try:
        native.prepare()
        native._ar_batch.runner.free_slot_order = "descending"
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4))
        assert native._ar_batch.lease(1) == (1, 1)
        assert native._ar_batch.lease(2) == (0, 2)
        fake = native._ar_batch.runner
        _decode(native, (1, 2))
        slots, _, tokens, _ = fake.step_calls[0]
        assert slots == (1, 0)
        _decode(native, (2, 1), slot_ids=(0, 1))
        assert fake.step_calls[1][0] == (0, 1)
        # Row 2's state lives in slot 0 and row 1's in slot 1, whatever order
        # the work item names them in.
        assert native._row(2).generated_ids[1] == tokens[1] + FakeBatchRunner.token_bias
        assert native._row(1).generated_ids[1] == tokens[0] + 2 * FakeBatchRunner.token_bias
    finally:
        native.close()


def test_compaction_moves_no_state(batch_env, monkeypatch) -> None:
    """Scheduler slot moves leave the pinned physical slot and owner alone."""

    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4))
        before = {rid: native._ar_batch.lease(rid) for rid in (1, 2)}
        native.compact_batch((SlotMove(request_id=1, old_slot=1, new_slot=0),))
        assert {rid: native._ar_batch.lease(rid) for rid in (1, 2)} == before
        fake = native._ar_batch.runner
        _decode(native, (1, 2), slot_ids=(0, 1))
        assert fake.step_calls[0][0] == tuple(lease[0] for lease in before.values())
        assert fake.step_calls[0][1] == tuple(lease[1] for lease in before.values())
    finally:
        native.close()


def test_discard_releases_the_slot_and_a_reused_slot_gets_a_new_owner(batch_env, monkeypatch) -> None:
    """A cancelled row frees its slot; the old owner token can no longer step."""

    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4))
        fake = native._ar_batch.runner
        slot, owner = native._ar_batch.lease(1)
        native.discard((1,))
        assert native._ar_batch.lease(1) is None
        assert fake.release_calls == [(slot, owner)]
        assert fake.owners_of((slot,)) == (0,)

        _prefill(native, 3, (5, 6))
        reused = native._ar_batch.lease(3)
        assert reused[0] == slot and reused[1] != owner
        with pytest.raises(RuntimeError, match="owned by request"):
            fake.step([7], slots=[slot], owners=[owner])
        _decode(native, (2, 3))
        assert len(fake.step_calls) == 1
    finally:
        native.close()


def test_cancel_between_sampling_and_the_shared_step_publishes_nothing(batch_env, monkeypatch) -> None:
    """A row that cancels while the step runs is not published, and is released."""

    token = GenerationCancellationToken()
    generator, native = _native(monkeypatch)
    try:
        _register(native, 1, (1, 2), cancellation_token=token)
        native.reserve_admission(SimpleNamespace(request_id=1))
        native.prefill_batch(_prefill_work(1, (1, 2)), commit=True)
        fake = native._ar_batch.runner
        slot, owner = native._ar_batch.lease(1)
        original_step = fake.step

        def cancel_then_step(*args, **kwargs):
            token.cancel()
            return original_step(*args, **kwargs)

        fake.step = cancel_then_step
        assert _decode(native, (1,)) == ()
        assert native._row(1).generated_ids == []
        native.discard((1,))
        assert fake.release_calls == [(slot, owner)]
    finally:
        native.close()


def test_admission_rollback_returns_the_pinned_slot(batch_env, monkeypatch) -> None:
    """A failed admission reservation leaves no lease and no lost c1 runner."""

    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2))
        assert native._ar_batch.live_request_ids == (1,)
        available = len(native._available)
        _register(native, 2, (3, 4))
        native.reserve_admission(SimpleNamespace(request_id=2))
        assert native._ar_batch.live_request_ids == (1, 2)
        native.rollback_admission(SimpleNamespace(request_id=2))
        assert native._ar_batch.live_request_ids == (1,)
        assert len(native._available) == available
    finally:
        native.close()


def test_staging_runner_returns_after_import(batch_env, monkeypatch) -> None:
    """A batch row gives its c1 runner back, so a third request can prefill."""

    _patch_extra_runners(monkeypatch)
    generator = make_generator()
    native = generator.create_resident_model_runner(capacity=3)
    try:
        assert native.staging_capacity == 2
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4))
        assert native._row(1).runner is None and native._row(2).runner is None
        assert len(native._available) == 2
        _prefill(native, 3, (5, 6))
        generated = _decode(native, (1, 2, 3))
        assert [item.request_id for item in generated] == [1, 2, 3]
        assert [len(call[0]) for call in native._ar_batch.runner.step_calls] == [3]
    finally:
        native.close()


def test_full_pool_keeps_the_extra_request_pending(batch_env, monkeypatch) -> None:
    """``plan_admission`` waits for blocks instead of failing a tick."""

    monkeypatch.setattr(FakeBatchRunner, "auto_pool_blocks", 1)
    generator, native = _native(monkeypatch)
    try:
        native.prepare()
        _register(native, 1, (1, 2))
        _register(native, 2, (3, 4))
        pending = (SimpleNamespace(request_id=1), SimpleNamespace(request_id=2))
        assert native.plan_admission(pending, max_items=2) == (1,)
        native.reserve_admission(SimpleNamespace(request_id=1))
        assert native.plan_admission(pending[1:], max_items=1) == ()
        native.prefill_batch(_prefill_work(1, (1, 2)), commit=True)
        native.discard((1,))
        assert native.plan_admission(pending[1:], max_items=1) == (2,)
    finally:
        native.close()


def test_pool_bound_driver_steps_at_the_width_that_fits(batch_env, monkeypatch) -> None:
    """With one request's blocks free, two requests run one after the other."""

    monkeypatch.setattr(FakeBatchRunner, "auto_pool_blocks", 1)
    _patch_extra_runners(monkeypatch)
    generator = make_generator()
    driver = SubmitPollTextGenerator(
        generator,
        config=EngineLoopConfig(
            max_active_requests=2, max_prefill_chunk_tokens=8,
            prefill_decode_policy="protect_ttft",
        ),
    )
    try:
        outputs = driver.generate_detailed(
            GenerationRequest(
                prompts=((1, 2), (4, 5)), max_tokens=2, temperature=0.0,
                top_p=1.0, ignore_eos=True,
            )
        )
        assert [len(output.generated_token_ids) for output in outputs] == [2, 2]
        native = generator._resident_model_runner
        assert [len(call[0]) for call in native._ar_batch.runner.step_calls] == [1, 1]
    finally:
        driver.close()


def test_a_request_longer_than_the_pool_decodes_on_its_c1_runner(batch_env, monkeypatch) -> None:
    """An extent no batch slot can hold runs on its staging runner, not never."""

    monkeypatch.setattr(FakeBatchRunner, "auto_pool_blocks", 1)
    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2, 3, 4, 5), max_tokens=4)
        row = native._row(1)
        assert not native._ar_batch.owns(1)
        assert row.runner is not None
        generated = _decode(native, (1,))
        assert [item.request_id for item in generated] == [1]
        assert [name for name, _ in row.runner.calls] == ["prefill_append", "step"]
        assert native._ar_batch.runner.step_calls == []
    finally:
        native.close()


def test_poisoned_step_releases_every_slot_and_disables_the_path(batch_env, monkeypatch) -> None:
    """A failed shared step fails the tick and leaves no stale owner to step."""

    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2))
        _prefill(native, 2, (3, 4))
        fake = native._ar_batch.runner
        leases = {rid: native._ar_batch.lease(rid) for rid in (1, 2)}
        fake.fail_next_step = RuntimeError("device state lost")
        with pytest.raises(Qwen4ExpARBatchStepError) as excinfo:
            _decode(native, (1, 2))
        assert excinfo.value.request_ids == (1, 2)
        assert sorted(fake.release_calls) == sorted(leases.values())
        assert native._ar_batch.live_request_ids == ()
        assert _batch(native)["failure"]
        assert fake.step_calls[-1][0] == "failed"
        steps_before = len(fake.step_calls)
        # No stale-owner stepping, and no silent continuation on the c1 path.
        with pytest.raises(RuntimeError, match="lost its AR batch slot"):
            _decode(native, (1,))
        assert len(fake.step_calls) == steps_before
        # A new admission fails closed instead of mixing decode paths, once the
        # engine has reclaimed the failed rows' c1 runners.
        native.discard((1, 2))
        _register(native, 3, (5, 6))
        with pytest.raises(RuntimeError, match="disabled after a failed call"):
            native.reserve_admission(SimpleNamespace(request_id=3))
        assert native._row(3).runner is None
    finally:
        native.close()


def test_failed_import_releases_the_slot_and_fails_closed(batch_env, monkeypatch) -> None:
    """A prefill import that cannot copy stops the row instead of approximating."""

    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2))
        fake = native._ar_batch.runner
        fake.fail_next_import = ValueError("index count disagrees with position")
        with pytest.raises(ValueError, match="index count"):
            _prefill(native, 2, (3, 4))
        assert native._ar_batch.live_request_ids == (1,)
        assert len(fake.release_calls) == 1
        assert _batch(native)["failure"]
        assert _batch(native)["imports"] == 1
    finally:
        native.close()


def test_a_lone_drafting_row_never_holds_a_batch_slot(batch_env, monkeypatch) -> None:
    """Where the backend keeps a lone slot's drafts out of the shared pass, its row stays on its own runner and draft."""

    _patch_extra_runners(monkeypatch)
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.backend_package_capability", lambda *args: False)
    generator = make_generator()
    native = generator.create_resident_model_runner(capacity=1)
    provider = FakeMTPProvider()
    generator._speculative_provider = provider
    native._prepare_mtp()
    try:
        draft = FakeDraft()
        native._available_drafts.append(draft)
        _register(native, 1, (1, 2))
        native._row(1).mtp_budget = 1
        native.reserve_admission(SimpleNamespace(request_id=1))
        assert native._ar_batch.live_request_ids == ()
        native.prefill_batch(_prefill_work(1, (1, 2)), commit=True)
        assert native._ar_batch.live_request_ids == ()
        generated = _decode(native, (1,))
        assert [item.token_id for item in generated] == [provider.root_token]
        assert native._ar_batch.runner.step_calls == []
        assert native._ar_batch.runner.import_calls == []
        assert native._row(1).draft is draft
    finally:
        native.close()


@pytest.mark.parametrize("shares", [True, False])
def test_a_lone_slot_checks_drafts_in_the_shared_pass_where_the_backend_says_so(monkeypatch, shares) -> None:
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.backend_package_capability",
                        lambda backend, name, default: shares if name == "QWEN4_LONE_SLOT_SHARES_CHECKS" else default)
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.check_kernels", lambda *args: ("kernels",))
    generator = make_generator()
    native = generator.create_resident_model_runner(capacity=1)
    generator._speculative_provider = FakeMTPProvider()
    try:
        assert bool(native._check_rows(1)) is shares and native._check_rows(2)
        generator._speculative_provider = None
        assert not native._check_rows(1) and not native._check_rows(2)
    finally:
        native.close()


def _mtp_native(monkeypatch, *, capacity=2):
    _patch_extra_runners(monkeypatch)
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_serving_mtp.Qwen4ExpGGUFMTPDraftRunner",
        lambda *args, **kwargs: FakeDraft(),
    )
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.check_kernels", lambda *args: ("kernels",))
    generator = make_generator()
    native = generator.create_resident_model_runner(capacity=capacity)
    provider = FakeMTPProvider()
    generator._speculative_provider = provider
    native.prepare()
    return generator, native, provider


def test_owner_reservation_checks_the_position_bound() -> None:
    """An oversized request is refused before it takes a slot."""

    built = []

    def factory():
        built.append(FakeBatchRunner(state_slots=2, max_positions=8))
        return built[-1]

    owner = Qwen4ExpARBatchOwner(batch_factory=factory, state_slots=2, max_positions=8)
    try:
        with pytest.raises(ValueError, match="needs 9 positions"):
            owner.reserve(1, positions=9)
        assert built == []
        owner.reserve(1, positions=8)
        assert owner.telemetry()["live_slots"] == 1
        with pytest.raises(ValueError, match="already owns an AR batch slot"):
            owner.reserve(1, positions=1)
    finally:
        owner.close()


def test_controlled_row_requests_the_logits_readback(batch_env, monkeypatch) -> None:
    """A row with host-side sampling takes the full-logits batch step."""

    generator, native = _native(monkeypatch)
    try:
        _prefill(native, 1, (1, 2), max_tokens=2, logit_bias={5: 50.0})
        generated = _decode(native, (1,))
        fake = native._ar_batch.runner
        assert fake.step_calls[0][3] is True
        assert generated[0].token_id == 5
    finally:
        native.close()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_admission_binding_failure_never_publishes_request(monkeypatch, cleanup_fails) -> None:
    owner = _standalone_owner(state_slots=1)
    batch = owner.ensure()
    original = ValueError("binding failed")

    def fail_binding(slot, token):
        raise original

    monkeypatch.setattr(batch, "admission", fail_binding)
    if cleanup_fails:
        def fail_release(slot, token):
            raise RuntimeError("release failed")
        monkeypatch.setattr(batch, "release", fail_release)
    try:
        with pytest.raises(ValueError, match="binding failed") as caught:
            owner.reserve(17, positions=2)
        assert caught.value is original
        assert owner.live_request_ids == ()
        if cleanup_fails:
            assert "release failed" in " ".join(original.__notes__)
            assert owner.failure is not None
            with pytest.raises(RuntimeError, match="disabled"):
                owner.reserve(18, positions=2)
        else:
            assert batch.free_slots == (0,)
            assert owner.failure is None
    finally:
        owner.close()


def test_owner_lease_shares_physical_admission_identity() -> None:
    from tests.test_unit_qwen4exp_batch_runner import _fake_runner

    batch = _fake_runner(slots=2)
    owner = Qwen4ExpARBatchOwner(
        batch_factory=lambda: batch, state_slots=2, max_positions=8,
    )
    slot = owner.reserve(17, positions=8)
    lease = owner._leases[17]
    assert lease.admission is batch.admission(slot, lease.owner)
    lease.admission.position = 3
    assert batch.position(slot) == 3
    assert owner.release(17)
    owner.reserve(18, positions=8)
    assert owner._leases[18].admission is not lease.admission


def _standalone_owner(*, state_slots=2, max_positions=8):
    """An owner over a fake batch, without a generator or serving runner."""

    return Qwen4ExpARBatchOwner(
        batch_factory=lambda: FakeBatchRunner(
            state_slots=state_slots, max_positions=max_positions
        ),
        state_slots=state_slots,
        max_positions=max_positions,
    )


def test_close_keeps_the_runner_reachable_until_the_free_succeeds() -> None:
    """A failed free is retryable, and work is refused while it is outstanding."""

    owner = _standalone_owner(state_slots=1)
    try:
        owner.reserve(1, positions=2)
        owner.import_prefilled(1, SimpleNamespace(position=2))
        fake = owner.runner
        fake.fail_next_close = RuntimeError("hipFree failed")
        with pytest.raises(RuntimeError, match="hipFree failed"):
            owner.close()
        # The handle and the leases survive a partial free so close can retry.
        assert owner.runner is fake
        assert fake.closed is False
        assert owner.live_request_ids == (1,)
        assert "close failed" in (owner.failure or "")
        for refused in (
            owner.ensure,
            lambda: owner.reserve(2, positions=1),
            lambda: owner.step([(1, 3)], capture_logits=False),
            lambda: owner.import_prefilled(1, SimpleNamespace(position=2)),
        ):
            with pytest.raises(RuntimeError, match="closing"):
                refused()
        assert fake.step_calls == []
        owner.close()
        assert fake.closed is True
        assert owner.runner is None
        assert owner.live_request_ids == ()
        owner.close()
        assert fake.close_calls == 2
    finally:
        owner.close()


def test_step_requires_an_imported_lease() -> None:
    """A reserved slot with no imported prefill is refused before any step."""

    owner = _standalone_owner(state_slots=1)
    try:
        owner.reserve(1, positions=2)
        fake = owner.runner
        with pytest.raises(RuntimeError, match="no imported prefilled state"):
            owner.step([(1, 5)], capture_logits=False)
        assert fake.step_calls == []
        assert owner.live_request_ids == (1,)
        assert owner.failure is None
    finally:
        owner.close()


def test_repeated_import_is_refused_and_keeps_the_live_history() -> None:
    """A second import cannot silently reset a slot that already has history."""

    owner = _standalone_owner(state_slots=1)
    try:
        owner.reserve(1, positions=2)
        source = SimpleNamespace(position=2)
        assert owner.import_prefilled(1, source) == 2
        assert owner.imported(1) is True
        fake = owner.runner
        with pytest.raises(RuntimeError, match="already imported"):
            owner.import_prefilled(1, source)
        assert fake.import_calls == [(0, 1, 2)]
        assert owner.failure is None
        assert owner.imported(1) is True
        # The imported history is still the slot's, and it can be stepped.
        assert owner.step([(1, 5)], capture_logits=False)[1].token_id == (
            5 + FakeBatchRunner.token_bias
        )
        assert owner.telemetry()["imports"] == 1
    finally:
        owner.close()


@pytest.mark.parametrize("bad", [3.7, True, "5", None, np.float32(2.0)])
def test_step_rejects_a_non_integer_token_before_touching_the_slot(bad) -> None:
    """A float or bool token is refused instead of being truncated to an int."""

    owner = _standalone_owner(state_slots=1)
    try:
        owner.reserve(1, positions=2)
        owner.import_prefilled(1, SimpleNamespace(position=2))
        fake = owner.runner
        with pytest.raises(ValueError, match="token id"):
            owner.step([(1, bad)], capture_logits=False)
        with pytest.raises(ValueError, match="request id"):
            owner.step([(bad, 5)], capture_logits=False)
        assert fake.step_calls == []
        assert owner.failure is None
        assert owner.imported(1) is True
        decoded = owner.step([(1, 5)], capture_logits=False)
        assert decoded[1].token_id == 5 + FakeBatchRunner.token_bias
    finally:
        owner.close()


@pytest.mark.parametrize(
    "mode", ["short_tokens", "wrong_logits_rows", "no_logits", "nan_logits"]
)
def test_malformed_step_output_fails_the_rows_and_blocks_a_retry(mode) -> None:
    """A step that advances state but returns an unusable row set fails closed."""

    owner = _standalone_owner()
    try:
        for request_id, position in ((1, 2), (2, 3)):
            owner.reserve(request_id, positions=position)
            owner.import_prefilled(request_id, SimpleNamespace(position=position))
        fake = owner.runner
        fake.malformed = mode
        with pytest.raises(Qwen4ExpARBatchStepError) as excinfo:
            owner.step([(1, 5), (2, 6)], capture_logits=True)
        assert excinfo.value.request_ids == (1, 2)
        assert owner.live_request_ids == ()
        assert owner.failed(1) and owner.failed(2)
        assert "malformed result" in (owner.failure or "")
        assert len(fake.step_calls) == 1
        # The rows cannot be re-stepped or re-attributed.
        with pytest.raises(RuntimeError, match="disabled after a failed call"):
            owner.step([(1, 5)], capture_logits=True)
        assert len(fake.step_calls) == 1
    finally:
        owner.close()


def test_automatic_mtp_falls_back_for_a_request_mtp_cannot_serve(batch_env, monkeypatch) -> None:
    """A resident-session request never sees an MTP refusal it did not ask for."""

    generator, native, provider = _mtp_native(monkeypatch)

    def refuse_sessions(request):
        if request.resident_session_key:
            raise NotImplementedError("Qwen4Exp MTP does not yet support resident session reuse")

    provider._validate_sampling = refuse_sessions
    try:
        _register(native, 1, (1, 2), speculative_mtp_automatic=True, resident_session_key="s")
        native.register_speculative_request(1, 2)
        assert native._row(1).mtp_budget == 0
        _register(native, 2, (3, 4), resident_session_key="s")
        with pytest.raises(NotImplementedError, match="resident session"):
            native.register_speculative_request(2, 2)
    finally:
        native.close()

def test_shared_batch_native_sampler_skips_host_logits(batch_env, monkeypatch) -> None:
    """A stochastic batch row samples its device logits without a full readback."""

    def fake_c1_sample_native(self, params, state):
        token = state.step_index + 1
        state.observe(token)
        return SimpleNamespace(
            token_id=token,
            native_sample=SimpleNamespace(
                token_id=token, logit=1.0, logprob=-0.5,
                top_logprobs=((token, -0.5),),
            ),
        )

    class NativeFakeBatchRunner(FakeBatchRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.require_logits_calls = []
            self.native_calls = []

        def step(self, token_ids, *, slots=None, owners=None,
                 capture_logits=True, require_logits=False):
            self.require_logits_calls.append(bool(require_logits))
            return super().step(
                token_ids, slots=slots, owners=owners,
                capture_logits=capture_logits,
            )

        def sample_native_row(self, row, params, state):
            token = state.step_index + 1
            state.observe(token)
            self.native_calls.append((int(row), token))
            return SimpleNamespace(
                token_id=token, logit=1.0, logprob=-0.5,
                top_logprobs=((token, -0.5),),
            )

    monkeypatch.setattr(FakeC1Runner, "sample_native", fake_c1_sample_native, raising=False)
    monkeypatch.setattr(
        "hipengine.runtime.qwen4_exp_batch_runner.Qwen4ExpGGUFBatchRunner",
        NativeFakeBatchRunner,
    )
    generator, native = _native(monkeypatch)
    try:
        native.register_batch(
            (1,),
            GenerationRequest(
                prompts=((1, 2),), max_tokens=3, temperature=1.0,
                top_p=1.0, ignore_eos=True, seed=7,
            ),
            prompt_rows=((1, 2),),
        )
        native.reserve_admission(SimpleNamespace(request_id=1))
        native.prefill_batch(_prefill_work(1, (1, 2)), commit=True)
        row = native._row(1)
        prefill_calls = [
            call for runner in native._all_runners
            for call in runner.calls if call[0] == "prefill_append"
        ]
        assert prefill_calls
        assert all(call[1]["capture_logits"] is False for call in prefill_calls)
        assert row.native_sampling is True
        generated = []
        for _ in range(3):
            generated.extend(_decode(native, (1,)))
        assert [item.token_id for item in generated] == [1, 2, 3]
        fake = native._ar_batch.runner
        assert fake.require_logits_calls == [True, True]
        assert [call[3] for call in fake.step_calls] == [False, False]
        assert fake.native_calls == [(0, 2), (0, 3)]
        assert generated[-1].stream_chunk.finish_details.sampler_mode == "gpu_sample"
    finally:
        native.close()

