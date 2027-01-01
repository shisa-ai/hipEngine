"""Requests with and without a drafter share one pass of the target."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.hip import HipError
from hipengine.dispatch import WorkItem, WorkKind
from hipengine.generation import qwen4_exp_serving_mixed as module
from hipengine.generation.decode_groups import plan_decode_groups
from hipengine.generation.qwen4_exp_request_drafts import RequestDrafts
from hipengine.generation.qwen4_exp_serving_mtp import _RequestRetired
from hipengine.generation.sampling import RowSamplingState, select_token
from hipengine.speculative import SpecCycleStage, SpecTransactionMode
from hipengine.speculative.draft_policy import ChainPolicy
from hipengine.speculative.provider import SpeculativeRequestSemantics
from tests._qwen4exp_ar_batch_fixtures import (
    VOCAB, FakeBatchRunner, FakeC1Runner, FakeDraft, FakeMTPProvider, make_generator,
)
from tests.test_unit_qwen4exp_ar_batch_decode import _decode, _prefill_work, _register


@pytest.fixture
def serving(monkeypatch):
    """A serving runner whose batch can check drafts, with a drafter for every request."""

    monkeypatch.setattr("hipengine.runtime.qwen4_exp_batch_runner.Qwen4ExpGGUFBatchRunner", FakeBatchRunner)
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
                        lambda *args, **kwargs: FakeC1Runner(bias=10))
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.check_kernels", lambda *args: ("kernels",))
    monkeypatch.setattr("hipengine.generation.qwen4_exp_serving_mtp.Qwen4ExpGGUFMTPDraftRunner",
                        lambda *args, **kwargs: FakeDraft())
    made = []

    def build(capacity):
        generator = make_generator()
        generator._set_resident_capacity(capacity)
        generator._speculative_provider = FakeMTPProvider()
        native = generator.create_resident_model_runner(capacity=capacity)
        native.prepare()
        made.append(native)
        return native

    yield build
    for native in made:
        native.close()


@pytest.mark.parametrize("automatic", [False, True])
def test_a_drafting_request_decodes_in_the_batch(serving, automatic):
    native = serving(3)
    assert native._ar_batch.checks_drafts and native._ar_batch.runner.check_rows == 8  # A chunk of the prompt.
    _register(native, 1, (1, 2), speculative_mtp_automatic=automatic)
    native.register_speculative_request(1, 2)
    native.reserve_admission(SimpleNamespace(request_id=1))
    row = native._row(1)
    assert row.mixed_mtp and row.draft is not None
    native.prefill_batch(_prefill_work(1, (1, 2)), commit=True)
    assert row.runner is None and native._ar_batch.imported(1) and row.mtp_steps is None
    assert native.generator._speculative_provider.iter_calls == []
    assert len(_decode(native, (1,))) == 1 and row.generated_ids == [13]
    assert not native._ar_batch.runner.step_calls and not native._ar_batch.runner.check_calls
    draft = row.draft
    native.discard((1,))
    assert row.drafts is None and draft in native._available_drafts


def test_every_request_that_may_run_has_a_drafter(serving):
    native = serving(4)
    assert len(native._all_drafts) == 4
    rows = []
    for request_id in range(1, 5):
        _register(native, request_id, (1, 2), speculative_mtp_automatic=True)
        native.register_speculative_request(request_id, 2)
        native.reserve_admission(SimpleNamespace(request_id=request_id))
        rows.append(native._row(request_id))
        native.prefill_batch(_prefill_work(request_id, (1, 2)), commit=True)
    assert all(row.mixed_mtp for row in rows) and len({id(row.draft) for row in rows}) == 4


def test_a_request_that_joins_does_not_split_the_pass_of_the_others(serving):
    """It emits its first token beside them. They once ran one pass each until it had."""

    native = serving(4)
    for request_id in (1, 2, 3):
        _register(native, request_id, (1, 2), speculative_mtp_automatic=True, max_tokens=8)
        native.register_speculative_request(request_id, 2)
        native.reserve_admission(SimpleNamespace(request_id=request_id))
        native.prefill_batch(_prefill_work(request_id, (1, 2)), commit=True)
    _decode(native, (1, 2))
    work = WorkItem(WorkKind.DECODE, (1, 2, 3), row_to_request=(1, 2, 3), slot_ids=(0, 1, 2))

    def groups():
        planned = plan_decode_groups(
            native, work, registered=(2, 2, 2), next_cycle_id=iter(range(1, 99)).__next__, context_bucket_size=64,
            describe=lambda rid: SpeculativeRequestSemantics(
                request_id=rid, sampling_mode="greedy", mode="verify_chain", context_tokens=3, remaining_decode=7))
        return [(group.work.request_ids, group.drafts) for group in planned]

    assert groups() == [((1, 2), True), ((3,), False)]
    _decode(native, (3,))
    assert groups() == [((1, 2, 3), True)]


@pytest.mark.parametrize("shares", [True, False])
def test_a_lone_slot_drafts_in_the_shared_pass_or_on_the_runner_that_read_the_prompt(serving, monkeypatch, shares):
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.backend_package_capability",
                        lambda backend, name, default: shares if name == "QWEN4_LONE_SLOT_SHARES_CHECKS" else default)
    native = serving(1)
    assert native._ar_batch.checks_drafts is shares
    _register(native, 1, (1, 2))
    native.register_speculative_request(1, 2)
    native.reserve_admission(SimpleNamespace(request_id=1))
    assert native._row(1).mixed_mtp is shares and native._ar_batch.owns(1) is shares


def test_a_backend_without_the_kernels_keeps_drafts_out_of_the_batch(serving, monkeypatch):
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.check_kernels", lambda *args: None)
    native = serving(2)
    assert not native._ar_batch.checks_drafts
    _register(native, 1, (1, 2))
    native.register_speculative_request(1, 2)
    assert not native._batch_row(native._row(1))


def test_only_a_request_that_asked_for_drafts_waits_for_a_drafter(serving):
    native = serving(3)
    for request_id, automatic in ((1, False), (2, False), (3, True)):
        _register(native, request_id, (1, 2), speculative_mtp_automatic=automatic)
        native.register_speculative_request(request_id, 2)
    native._available_drafts[:] = native._available_drafts[:1]
    asked = [SimpleNamespace(request_id=request_id) for request_id in (1, 2)]
    unasked = SimpleNamespace(request_id=3)
    assert native.plan_admission(asked, max_items=2) == (1,)
    assert native.plan_admission([asked[0], unasked], max_items=2) == (1, 3)
    native.reserve_admission(asked[0])
    native.prefill_batch(_prefill_work(1, (1, 2)), commit=True)
    native.reserve_admission(unasked)
    assert native._row(3).mtp_budget == 0 and native._row(3).draft is None
    assert native.speculative_live_candidate_count(3, 2) == 0


def test_drafters_beyond_the_memory_are_left_out(monkeypatch, serving):
    made = []

    def draft(*args, **kwargs):
        if len(made) == 2:
            raise MemoryError("no room for a third")
        made.append(FakeDraft())
        return made[-1]

    monkeypatch.setattr("hipengine.generation.qwen4_exp_serving_mtp.Qwen4ExpGGUFMTPDraftRunner", draft)
    assert len(serving(4)._all_drafts) == 3


# -- one cycle ------------------------------------------------------------

def _cycle_fixture(*, truth=(12, 29, 31, 18), ar_max_tokens=8, policy=None, room=8, slots=2,
                   batch_cls=FakeBatchRunner):
    """Request 1 drafts 12, 13 after 11. Request 2 has no drafter and emits 17."""

    from hipengine.generation.qwen4_exp_gguf import _Qwen4ExpServingRow, _token_finish
    from hipengine.generation.registry import GenerationRequest

    generator = make_generator()
    generator.backend = 'hip_gfx1100'
    rows = [_Qwen4ExpServingRow(i, i - 1, GenerationRequest(prompts=((1, 2),), max_tokens=8,
                                temperature=0.0, top_p=1.0, ignore_eos=True), (1, 2), 0.0) for i in (1, 2)]
    for row in rows:
        row.generated_ids = [11]
        row.next_result = SimpleNamespace(token_id=17, logits=None)
    draft = FakeDraft()
    draft.position = 2
    rows[0].mixed_mtp, rows[0].mtp_budget, rows[0].draft = True, 2, draft
    rows[0].drafts = RequestDrafts(draft, (1, 2), hidden=np.zeros(1), policy=policy)
    rows[1].request = replace(rows[1].request, max_tokens=ar_max_tokens)
    batch = batch_cls(state_slots=slots, max_positions=64, check_rows=room,
                      runtime=SimpleNamespace(device_synchronize=lambda: None))
    leases = {}
    for slot in range(slots):
        leases[slot + 1] = SimpleNamespace(slot=slot, owner=batch.admit(slot))
        batch._positions[slot] = 2
    # Row by row, as the pass has them: request 1's root and drafts, then request 2.
    batch.answer = lambda slot, tokens: (truth[:3][:len(tokens)] if slot == 0 else truth[3:])
    native = module.Qwen4ExpServingMixed()
    native.generator, native._ar_batch = generator, SimpleNamespace(runner=batch, _leases=leases)
    generator._speculative_provider = FakeMTPProvider()
    native._row, native._rows = lambda rid: rows[rid - 1], {row.request_id: row for row in rows}
    native._check_request_live = lambda row: None
    native._finish = lambda row: _token_finish(row.request, row.generated_ids, row.grammar,
                                               generator.tokenizer.eos_token_id)
    native.request_cancel_reason = lambda rid: None
    plan = SimpleNamespace(request_ids=(1, 2), candidate_counts=(2, 0), operation_id='test', cycle_id=1,
                           target_transaction_mode=SpecTransactionMode.REVERSIBLE_JOURNAL,
                           provider_transaction_mode=SpecTransactionMode.RESERVED_APPEND)
    return SimpleNamespace(native=native, rows=rows, plan=plan, batch=batch, draft=draft)


def test_a_cycle_checks_all_requests_in_one_pass():
    f = _cycle_fixture()
    result = f.native._execute_mixed_cycle(f.plan)
    assert f.batch.check_calls == [[(0, (11, 12, 13)), (1, (17,))]] and f.batch.commits == [(2, 1)]
    assert result.committed_output_ids == ((12, 29), (17,))
    assert [row.generated_ids for row in f.rows] == [[11, 12, 29], [11, 17]]
    assert f.rows[1].next_result.token_id == 18
    assert f.draft.position == f.rows[0].drafts.position == 4
    # The hidden row that 29 came from is the second one of the pass.
    assert f.rows[0].drafts.hidden.tolist() == [1.0]
    last = f.native._last_mixed_pass
    assert (last['request_width'], last['target_rows'], last['request_ids']) == (2, 4, [1, 2])
    assert last['accepted_draft_tokens'] == [1, 0] and last['committed_input_rows'] == [2, 1]
    assert set(last['stages_ms']) == {'proposal', 'verify', 'acceptance_catchup', 'commit'}
    assert 0 <= sum(last['stages_ms'].values()) <= last['wall_ms']




@pytest.fixture
def retire_after_two_rests(monkeypatch):
    """Exercise the optional permanent handoff without tying it to a production backend."""
    from hipengine.kernels import hip_gfx1100

    monkeypatch.setattr(hip_gfx1100, 'GGUF_AUTO_MTP_RESTS_BEFORE_PLAIN', 2, raising=False)


def test_an_automatic_request_that_rests_switches_to_the_plain_ar_path(retire_after_two_rests):
    from hipengine.generation.qwen4_exp_serving_mtp import Qwen4ExpServingMTP

    f = _cycle_fixture(policy=ChainPolicy())
    f.draft.likely = 0.1
    f.rows[0].request = replace(f.rows[0].request, speculative_mtp_automatic=True)
    f.plan.request_ids, f.plan.candidate_counts = (1,), (2,)
    f.rows[0].drafts.pace._seen = 100
    f.rows[0].drafts.pace._accepted = 0
    f.rows[0].drafts.pace._rows = 300
    f.rows[0].drafts.pace._cost = 300
    f.rows[0].mtp_rest_streak = 1
    f.native._available_drafts = []
    f.native._release_mtp = lambda row: Qwen4ExpServingMTP._release_mtp(f.native, row)
    f.native._ar_batch.step = lambda rows, **kwargs: {
        rid: SimpleNamespace(token_id=99, logits=None) for rid, _ in rows
    }
    f.native._execute_mixed_cycle(f.plan)
    row = f.rows[0]
    assert not row.mixed_mtp and row.mtp_budget == 0
    assert row.draft is None and row.drafts is None
    assert f.draft in f.native._available_drafts
    assert row.next_result.token_id == 99 and row.mtp_rest_streak == 0


@pytest.mark.parametrize('backend', ['hip_gfx1100', 'hip_gfx1151'])
def test_a_backend_that_does_not_say_so_lets_a_resting_request_keep_its_drafter(backend):
    """Prose may turn into code, and without the target's rows of the time between a drafter cannot go on."""

    f = _cycle_fixture(policy=ChainPolicy())
    f.native.generator.backend = backend
    f.draft.likely = 0.1
    f.rows[0].request = replace(f.rows[0].request, speculative_mtp_automatic=True)
    f.plan.request_ids, f.plan.candidate_counts = (1,), (2,)
    f.rows[0].drafts.pace._seen, f.rows[0].drafts.pace._rows, f.rows[0].drafts.pace._cost = 100, 300, 300
    f.rows[0].mtp_rest_streak = 50
    f.native._execute_mixed_cycle(f.plan)
    row = f.rows[0]
    assert row.mixed_mtp and row.draft is f.draft and row.mtp_rest_streak == 51
    # When the pace estimator favors drafting again, catch up on the skipped row.
    row.drafts.pace._accepted = row.drafts.pace._rows
    f.draft.likely = 1.0
    f.plan.cycle_id += 1
    f.native._execute_mixed_cycle(f.plan)
    assert f.native._last_mixed_pass['candidate_counts'] == [2]
    assert row.mtp_rest_streak == 0 and row.draft.position == f.batch.position(0)


def test_switching_to_plain_keeps_detailed_speculative_accounting(retire_after_two_rests):
    from hipengine.generation.qwen4_exp_serving_mtp import Qwen4ExpServingMTP

    f = _cycle_fixture(policy=ChainPolicy())
    f.rows[0].request = replace(f.rows[0].request, speculative_mtp_automatic=True)
    f.plan.request_ids, f.plan.candidate_counts = (1,), (2,)
    f.native._available_drafts = []
    f.native._release_mtp = lambda row: Qwen4ExpServingMTP._release_mtp(f.native, row)
    f.native._ar_batch.step = lambda rows, **kwargs: {
        rid: SimpleNamespace(token_id=99, logits=None) for rid, _ in rows
    }
    # A committed speculative cycle delivers tokens before the row rests.
    f.native._execute_mixed_cycle(f.plan)
    row = f.rows[0]
    assert row.mtp_budget == 2 and row.mixed_commits
    delivered = len(row.generated_ids)

    # The resting cycles then switch it to the plain AR path.
    f.draft.likely = 0.1
    row.drafts.pace._seen = 100
    row.drafts.pace._accepted = 0
    row.drafts.pace._rows = 300
    row.drafts.pace._cost = 300
    row.mtp_rest_streak = 1
    f.plan.cycle_id = 2
    f.native._execute_mixed_cycle(f.plan)
    assert not row.mixed_mtp and row.mtp_budget == 0
    assert row.mtp_accounting_budget == 2
    telemetry = f.native._mixed_telemetry(row)
    assert telemetry.decode_state.execution_path == "qwen4exp_shared_mtp_ar_target"
    assert telemetry.diagnostics["candidate_budget"] == 2
    assert telemetry.diagnostics["speculative_provider"] == "qwen4_exp_mtp"
    block = telemetry.diagnostics["specdec2_mtp2"]
    assert block["requested_budget"] == 2
    assert block["mtp_output_tokens"] > 0
    assert block["cycles"] >= 2
    assert block["first_fallback_position"] == delivered


def test_an_explicit_mtp_request_never_switches_to_plain_when_resting(retire_after_two_rests):
    f = _cycle_fixture(policy=ChainPolicy())
    f.draft.likely = 0.1
    f.plan.request_ids, f.plan.candidate_counts = (1,), (2,)
    f.rows[0].drafts.pace._seen = 100
    f.rows[0].drafts.pace._accepted = 0
    f.rows[0].drafts.pace._rows = 300
    f.rows[0].drafts.pace._cost = 300
    f.rows[0].mtp_rest_streak = 8
    f.native._execute_mixed_cycle(f.plan)
    row = f.rows[0]
    assert row.mixed_mtp and row.mtp_budget == 2 and row.draft is f.draft


@pytest.mark.parametrize('truth,depth,tokens', [
    ((28, 29, 31, 18), 0, (28,)),
    ((12, 29, 31, 18), 1, (12, 29)),
    ((12, 13, 31, 18), 2, (12, 13, 31)),
])
def test_only_the_accepted_prefix_is_kept(truth, depth, tokens):
    f = _cycle_fixture(truth=truth)
    result = f.native._execute_mixed_cycle(f.plan)
    assert result.committed_output_ids == (tokens, (17,)) and f.batch.commits == [(depth + 1, 1)]
    assert f.batch._positions == [3 + depth, 3] and f.draft.position == 3 + depth
    assert f.rows[0].drafts.hidden.tolist() == [float(depth)]


def test_unlikely_drafts_are_not_checked():
    f = _cycle_fixture(truth=(12, 13, 31, 18), policy=ChainPolicy())
    f.draft.likely = 0.1
    result = f.native._execute_mixed_cycle(f.plan)
    assert f.batch.check_calls == [[(0, (11,)), (1, (17,))]]
    assert result.committed_output_ids == ((12,), (17,)) and f.draft.position == 3


def test_the_likeliest_drafts_get_the_rows_of_a_full_pass():
    """Four rows in all: both requests' next tokens, and two of the four drafts."""

    f = _cycle_fixture(room=4, policy=ChainPolicy())
    second = FakeDraft()
    second.position = 2
    f.rows[1].mixed_mtp, f.rows[1].draft = True, second
    f.rows[1].drafts = RequestDrafts(second, (1, 2), hidden=np.zeros(1), policy=ChainPolicy())
    f.draft.likely, second.likely = 0.8, 0.95
    f.batch.answer = lambda slot, tokens: (*tokens[1:], 40 + slot)
    f.plan.candidate_counts = (2, 2)
    result = f.native._execute_mixed_cycle(f.plan)
    assert f.batch.check_calls == [[(0, (11,)), (1, (11, 12, 13))]]
    assert result.committed_output_ids == ((40,), (12, 13, 41))
    assert result.accept_result.target_cursor_deltas == (1, 3)


def test_a_server_with_many_slots_checks_no_more_rows_than_were_measured(monkeypatch):
    f = _cycle_fixture(room=128)
    seen = []
    from hipengine.generation import qwen4_exp_serving_mixed as mixed
    real = mixed.rows_to_check
    monkeypatch.setattr(mixed, "rows_to_check", lambda *args, **kwargs: seen.append(kwargs["most"]) or real(*args, **kwargs))
    f.native._execute_mixed_cycle(f.plan)
    assert seen == [mixed.CHECK_ROWS]


@pytest.mark.parametrize("policy", [ChainPolicy(), None])
@pytest.mark.parametrize(("active", "left"), [(4, 12), (15, 1), (16, 0), (17, 0), (32, 0)])
def test_a_full_pass_runs_no_drafter_for_nothing(monkeypatch, active, left, policy):
    """However many slots the server has, here 32."""

    monkeypatch.setattr("hipengine.generation.qwen4_exp_serving_mixed.CHECK_ROWS", 16)
    f = _cycle_fixture(room=32, slots=32)
    first, drafters = f.rows[0], []
    f.rows[:] = []
    for index in range(active):
        row = replace(first, request_id=index + 1, row_index=index, generated_ids=[11], token_logprobs=[])
        row.draft = FakeDraft()
        row.draft.position = 2
        row.drafts = RequestDrafts(row.draft, (1, 2), hidden=np.zeros(1), policy=policy)
        f.rows.append(row)
        drafters.append(row.draft)
    f.native._rows = {row.request_id: row for row in f.rows}
    f.batch.answer = lambda slot, tokens: (*tokens[1:], 40)
    f.plan.request_ids, f.plan.candidate_counts = tuple(range(1, active + 1)), (2,) * active
    asked = []
    for draft in drafters:
        draft.chain = lambda start, most: asked.append(most) or tuple(start + 1 + i for i in range(most))
    f.native._execute_mixed_cycle(f.plan)
    (call,), = [f.batch.check_calls]
    checked = sum(len(tokens) - 1 for _, tokens in call)
    assert len(call) == active and checked <= left
    assert sum(asked) == checked if policy is None or not left else checked <= sum(asked)
    if policy is None:
        assert checked == min(2 * active, left)


@pytest.mark.parametrize('adaptive', [False, True])
@pytest.mark.parametrize('slots,width', [(32, 4), (32, 15), (16, 16), (32, 16), (32, 17), (32, 32)])
def test_drafts_fit_the_check_and_resume_after_a_full_pass(monkeypatch, serving, adaptive, slots, width):
    for module in ("qwen4_exp_serving_mixed", "qwen4_exp_gguf"):
        monkeypatch.setattr(f"hipengine.generation.{module}.CHECK_ROWS", 16)
    native = serving(slots)
    native.generator._speculative_provider.chooses_depth = adaptive
    batch, calls = native._ar_batch.runner, []
    ids = tuple(range(1, width + 1))
    for rid in ids:
        _register(native, rid, (1, 2), max_tokens=8)
        native.register_speculative_request(rid, 2)
        native.reserve_admission(SimpleNamespace(request_id=rid))
        native.prefill_batch(_prefill_work(rid, (1, 2)), commit=True)
        draft = native._row(rid).draft
        chain = draft.chain
        draft.chain = lambda root, count, f=chain: calls.append(count) or f(root, count)
    _decode(native, ids)  # Publish the roots from prefill.

    def cycle(active, number):
        work = WorkItem(WorkKind.DECODE, active, row_to_request=active, slot_ids=tuple(range(len(active))))
        group, = plan_decode_groups(
            native, work, registered=(2,) * len(active), next_cycle_id=lambda: number, context_bucket_size=64,
            describe=lambda rid: SpeculativeRequestSemantics(
                request_id=rid, sampling_mode='greedy', mode='verify_chain', context_tokens=2 + number,
                remaining_decode=8 - number))
        # The drafter has two tokens. Copied text could have as many as the answer has left.
        assert group.drafts and group.plan.candidate_counts == (8 - number - 1 if adaptive else 2,) * len(active)
        native.execute_speculative_cycle(group.plan, commit=True)
        assert len(batch.check_calls) == len(batch.commits) == number and not batch.step_calls
        return native._last_mixed_pass

    first = cycle(ids, 1)
    expected = [2] * width if width == 4 else [1] if width == 15 and not adaptive else []
    assert calls == expected
    assert first['target_rows'] == width + sum(expected)
    assert first['candidate_counts'] == expected + [0] * (width - len(expected))
    if not calls:
        row = native._row(1)
        assert row.drafts.pace.rests == int(adaptive)
        assert row.generated_ids == [13, 14] and row.draft.position == 2
        assert row.drafts.position == batch.position(0) == 3
        native.discard(ids[1:])
        assert cycle((1,), 2)['candidate_counts'] == [2]
        assert calls == [2] and row.draft.read == [(13,)]
        assert row.generated_ids == [13, 14, 15, 16, 17]
        assert row.drafts.position == row.draft.position == batch.position(0) == 6


@pytest.mark.parametrize('cycle,first', [(1, 1), (2, 0), (3, 1)])
def test_requests_with_a_fixed_depth_take_turns_for_the_last_row(cycle, first):
    """Only one of them runs its drafter for it."""

    f = _cycle_fixture(room=3)
    second = FakeDraft()
    second.position = 2
    f.rows[1].mixed_mtp, f.rows[1].draft = True, second
    f.rows[1].drafts = RequestDrafts(second, (1, 2), hidden=np.zeros(1), policy=None)
    calls = []
    for place, draft in enumerate((f.draft, second)):
        draft.chain = lambda root, count, place=place: calls.append((place, count)) or (12, 13)[:count]
    f.plan.candidate_counts, f.plan.cycle_id = (2, 2), cycle
    f.batch.answer = lambda slot, tokens: (*tokens[1:], 40 + slot)
    f.native._execute_mixed_cycle(f.plan)
    assert calls == [(1 - first, 1)]
    assert f.batch.check_calls == [[(0, (11, 12)[:1 + first]), (1, (11, 12)[:2 - first])]]


def test_a_terminal_peer_frees_space_before_a_draft_is_made():
    f = _cycle_fixture(room=2, ar_max_tokens=2)
    offered = []
    f.draft.chain = lambda root, count: offered.append(count) or (12, 13)[:count]
    result = f.native._execute_mixed_cycle(f.plan)
    assert offered == [1] and f.batch.check_calls == [[(0, (11, 12))]]
    assert result.committed_output_ids == ((12, 29), (17,))


def test_a_finished_request_without_a_drafter_takes_no_row():
    f = _cycle_fixture(ar_max_tokens=2)
    result = f.native._execute_mixed_cycle(f.plan)
    assert f.batch.check_calls == [[(0, (11, 12, 13))]] and f.batch._positions == [4, 2]
    assert result.accept_result.target_cursor_deltas == (2, 0)
    assert result.accept_result.finish_reasons == (None, 'length')
    assert result.committed_output_ids == ((12, 29), (17,))
    last = f.native._last_mixed_pass
    assert (last['request_ids'], last['candidate_counts'], last['committed_input_rows']) == ([1], [2], [2])
    assert last['planned_candidate_counts'] == [2, 0]
    assert f.rows[1].mixed_widths == {} and f.rows[1].mixed_target_rows == 0 and f.rows[0].mixed_widths == {1: 1}


def test_logits_are_read_back_only_for_a_request_that_needs_them():
    seen = []
    for controlled in (False, True):
        f = _cycle_fixture()
        check = f.batch.check
        f.batch.check = lambda *args, **kwargs: seen.append(kwargs) or check(*args, **kwargs)
        if controlled:
            f.rows[0].sampling_state = RowSamplingState(
                prompt_tokens=(1, 2), generated_tokens=(11,), step_index=1, seed=1)
        f.native._execute_mixed_cycle(f.plan)
    assert [kwargs['capture_logits'] for kwargs in seen] == [False, [1.0, 1.0]]  # The temperatures of their draws.
    assert all(kwargs['capture_hidden'] for kwargs in seen)


# -- when it goes wrong ---------------------------------------------------

@pytest.mark.parametrize('room', [2, 8])
def test_cancellation_before_the_pass_puts_everything_back(room):
    f = _cycle_fixture(room=room)
    for row in f.rows:
        row.sampling_state = RowSamplingState(prompt_tokens=(1, 2), generated_tokens=(11,),
                                              step_index=1, seed=row.request_id)
        row.request = replace(row.request, temperature=0.7, logprobs=True)
        row.next_result = SimpleNamespace(token_id=17, logits=np.zeros(VOCAB, dtype=np.float32))
    snapshots, visits = [row.sampling_state.clone() for row in f.rows], []

    def check(row):
        visits.append(row.request_id)
        if len(visits) == 2:
            raise _RequestRetired()

    f.native._check_request_live = check
    f.native.request_cancel_reason = lambda rid: 'disconnect' if rid == 1 else None
    result = f.native._execute_mixed_cycle(f.plan)
    assert result.stage is SpecCycleStage.CANCELLED and result.transaction.rolled_back
    assert result.cancelled_request_ids == (1,)
    assert not f.batch.check_calls and not f.batch.commits and f.batch._positions == [2, 2]
    assert f.draft.position == f.rows[0].drafts.position == 2
    for row, state in zip(f.rows, snapshots, strict=True):
        assert row.generated_ids == [11] and not row.token_logprobs
        assert row.sampling_state.step_index == state.step_index
        assert row.sampling_state.generated_tokens == state.generated_tokens
        assert row.sampling_state.random_unit() == state.random_unit()


def test_a_request_cancelled_during_the_pass_ends_after_it():
    """The pass stands for all, as one without drafts has already advanced."""

    f = _cycle_fixture()
    f.batch.on_check = lambda: setattr(f.native, "request_cancel_reason", lambda rid: "disconnect" if rid == 1 else None)
    result = f.native._execute_mixed_cycle(f.plan)
    assert result.stage is SpecCycleStage.COMMITTED
    assert len(f.batch.commits) == 1 and f.batch.commits[0] is not None
    assert all(len(row.generated_ids) > 1 for row in f.rows)


def test_a_failure_before_the_commit_ends_the_requests_of_the_pass():
    f = _cycle_fixture()
    f.batch.fail_next_check = RuntimeError('injected')
    with pytest.raises(module.Qwen4ExpMixedCycleError, match='injected') as caught:
        f.native._execute_mixed_cycle(f.plan)
    assert f.batch.commits == [None] and f.draft.position == 2
    assert all(row.generated_ids == [11] for row in f.rows)
    failure = f.native.contain_execution_failure(
        caught.value, phase='speculative_cycle', request_ids=(1, 2, 3), work_kind='verify_chain')
    assert failure.request_ids == (1, 2) and failure.mutation == 'partial'


@pytest.mark.parametrize('failure', [ValueError('refused'), RuntimeError('copy failed')])
def test_a_failed_commit_stops_the_service(failure):
    """Nobody knows how much of it reached the device, so it is no failure of these requests alone."""

    f = _cycle_fixture(ar_max_tokens=2)
    synchronized = []
    f.batch.runtime.device_synchronize = lambda: synchronized.append(1)
    f.batch.fail_next_commit = failure
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    assert synchronized and caught.value.cause is failure and caught.value.mutation == 'unknown'
    # The peer that had finished took no part.
    assert caught.value.request_ids == (1,)
    assert f.rows[1].generated_ids == [11] and f.rows[1].next_result.token_id == 17
    assert f.native.contain_execution_failure(caught.value, phase='speculative_cycle',
                                              request_ids=(1, 2), work_kind='verify_chain') is None


@pytest.mark.parametrize('stage', ['proposal', 'verify', 'commit'])
def test_a_device_fault_stops_the_service(stage):
    f = _cycle_fixture()
    fault = HipError(719, 'unspecified launch failure')
    if stage == 'proposal':
        f.draft.chain = lambda *args: (_ for _ in ()).throw(fault)
    elif stage == 'verify':
        f.batch.fail_next_check = fault
    else:
        f.batch.fail_next_commit = fault
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    assert caught.value.mutation == 'unknown' and caught.value.cause is fault
    assert f.native.contain_execution_failure(caught.value, phase='speculative_cycle',
                                              request_ids=(1, 2), work_kind='verify_chain') is None


def test_containment_refuses_a_device_fault_even_in_a_partial_wrapper():
    error = module.Qwen4ExpMixedCycleError((1,), HipError(700, 'device fault'), mutation='partial')
    contain = module.Qwen4ExpServingMixed().contain_execution_failure
    assert contain(error, phase='speculative_cycle', request_ids=(1,), work_kind='verify_chain') is None
    assert contain(RuntimeError('unknown'), phase='decode', request_ids=(1,), work_kind='decode') is None

class NativeFakeBatchRunner(FakeBatchRunner):
    """Fake batch that exposes the native row sampler over the check's logits."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.native_rows = []
        self._last_logits = None

    def check(self, requests, *, taps=(), capture_logits=False, capture_hidden=False,
              require_logits=False):
        result = super().check(
            requests, taps=taps, capture_logits=capture_logits,
            capture_hidden=capture_hidden,
        )
        self._last_logits = result.logits
        return result

    def sample_native_row(self, row, params, state, *, grammar_mask_words=None):
        self.native_rows.append(int(row))
        return select_token(self._last_logits[int(row)], params, state)


def test_mixed_cycle_draws_sampled_mtp_rows_on_native_sampler():
    f = _cycle_fixture(batch_cls=NativeFakeBatchRunner)
    f.rows[0].request = replace(f.rows[0].request, temperature=0.001)
    f.rows[0].sampling_state = RowSamplingState(
        prompt_tokens=(1, 2), seed=7, generated_tokens=[11],
    )
    result = f.native._execute_mixed_cycle(f.plan)
    assert result.committed_output_ids == ((12, 29), (17,))
    assert f.batch.native_rows == [0, 1]
    assert [row.generated_ids for row in f.rows] == [[11, 12, 29], [11, 17]]



def _switch_fixture_with_owner():
    """A switch fixture over the real AR batch owner, with peer request 2 holding a slot."""

    from hipengine.generation.qwen4_exp_ar_batch import Qwen4ExpARBatchOwner
    from hipengine.generation.qwen4_exp_serving_mtp import Qwen4ExpServingMTP

    f = _cycle_fixture(policy=ChainPolicy(), slots=2)
    for slot in range(2):
        if f.batch._owners[slot]:
            f.batch.release(slot, f.batch._owners[slot])
    owner = Qwen4ExpARBatchOwner(
        batch_factory=lambda: f.batch, state_slots=2, max_positions=64,
    )
    for request_id in (1, 2):
        owner.reserve(request_id, positions=8)
        owner.import_prefilled(request_id, SimpleNamespace(position=2))
    f.owner = owner
    f.native._ar_batch = owner
    f.rows[0].request = replace(f.rows[0].request, speculative_mtp_automatic=True)
    f.plan.request_ids, f.plan.candidate_counts = (1,), (2,)
    f.draft.likely = 0.1
    f.rows[0].drafts.pace._seen = 100
    f.rows[0].drafts.pace._accepted = 0
    f.rows[0].drafts.pace._rows = 300
    f.rows[0].drafts.pace._cost = 300
    f.rows[0].mtp_rest_streak = 1
    f.native._available_drafts = []
    f.native._release_mtp = lambda row: Qwen4ExpServingMTP._release_mtp(f.native, row)
    return f


def test_switching_reports_actual_target_cursor_advance_and_route(retire_after_two_rests):
    f = _switch_fixture_with_owner()
    slot = f.owner.lease(1)[0]
    before = f.batch.position(slot)
    result = f.native._execute_mixed_cycle(f.plan)
    after = f.batch.position(slot)
    row = f.rows[0]
    assert result.accept_result.target_cursor_deltas == (after - before,)
    assert after - before == len(result.committed_output_ids[0]) + 1
    assert row.mtp_accounting_budget == 2
    assert row.next_result is not None
    telemetry = f.native._mixed_telemetry(row)
    assert telemetry.decode_state.execution_path == "qwen4exp_shared_mtp_ar_target"
    assert telemetry.diagnostics["candidate_budget"] == 2
    switch_position = row.mixed_plain_switch_position
    assert switch_position == len(row.generated_ids)
    row.generated_ids.append(int(row.next_result.token_id))
    telemetry = f.native._mixed_telemetry(row)
    block = telemetry.diagnostics["specdec2_mtp2"]
    # No speculative output was delivered in this fixture, so the ledger does
    # not invent a fallback position; the permanent switch is separate.
    assert block["first_fallback_position"] is None
    assert telemetry.diagnostics["plain_switch_position"] == switch_position


def test_switching_keeps_the_earliest_fallback_position(retire_after_two_rests):
    from hipengine.generation.qwen4_exp_serving_mtp import Qwen4ExpServingMTP

    f = _cycle_fixture(policy=ChainPolicy())
    f.rows[0].request = replace(f.rows[0].request, speculative_mtp_automatic=True)
    f.plan.request_ids, f.plan.candidate_counts = (1,), (2,)
    f.native._available_drafts = []
    f.native._release_mtp = lambda row: Qwen4ExpServingMTP._release_mtp(f.native, row)
    f.native._ar_batch.step = lambda rows, **kwargs: {
        rid: SimpleNamespace(token_id=99, logits=None) for rid, _ in rows
    }
    # A committed speculative cycle delivers tokens before the row rests.
    f.native._execute_mixed_cycle(f.plan)
    row = f.rows[0]
    delivered = len(row.generated_ids)
    f.draft.likely = 0.1
    row.drafts.pace._seen = 100
    row.drafts.pace._accepted = 0
    row.drafts.pace._rows = 300
    row.drafts.pace._cost = 300
    # The first resting cycle emits a depth-zero token and establishes the
    # first fallback position; the next resting cycle retires the drafter.
    f.plan.cycle_id = 2
    f.native._execute_mixed_cycle(f.plan)
    assert row.mixed_mtp and row.mtp_rest_streak == 1
    f.plan.cycle_id = 3
    f.native._execute_mixed_cycle(f.plan)
    assert not row.mixed_mtp
    row.generated_ids.append(int(row.next_result.token_id))
    telemetry = f.native._mixed_telemetry(row)
    block = telemetry.diagnostics["specdec2_mtp2"]
    assert block["first_fallback_position"] == delivered
    assert telemetry.diagnostics["plain_switch_position"] == row.mixed_plain_switch_position
    assert telemetry.diagnostics["plain_switch_position"] > delivered


@pytest.mark.parametrize("failure", ["before", "during", "after"])
def test_switch_handoff_failures_retire_only_the_switching_row(failure, retire_after_two_rests):
    f = _switch_fixture_with_owner()
    original_step = f.owner.step
    if failure == "before":
        f.owner.step = lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("handoff precheck failed"))
    elif failure == "during":
        f.batch.fail_next_step = RuntimeError("handoff step failed")
    else:
        f.native._release_mtp = lambda row: (_ for _ in ()).throw(
            RuntimeError("handoff release failed"))
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    contained = f.native.contain_execution_failure(
        caught.value, phase="speculative_cycle", request_ids=(1,), work_kind="verify_chain",
    )
    assert contained is not None
    assert contained.request_ids == (1,)
    assert f.owner.failure is None
    assert f.owner.owns(2)
    if failure == "during":
        assert not f.owner.owns(1)
    f.owner.step = original_step
    decoded = f.owner.step([(2, 5)], capture_logits=False)
    assert decoded[2].token_id == 5 + FakeBatchRunner.token_bias * 2


def test_switch_handoff_device_fault_stays_fatal(retire_after_two_rests):
    f = _switch_fixture_with_owner()
    f.batch.fail_next_step = HipError(700, "device fault")
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    assert f.native.contain_execution_failure(
        caught.value, phase="speculative_cycle", request_ids=(1,), work_kind="verify_chain",
    ) is None
    assert f.owner.failure is not None


def test_switch_handoff_release_failure_refuses_containment(retire_after_two_rests):
    from hipengine.generation.qwen4_exp_ar_batch import Qwen4ExpARBatchStepError

    f = _switch_fixture_with_owner()
    f.batch.fail_next_step = RuntimeError("handoff step failed")
    f.batch.fail_next_release = RuntimeError("slot release failed")
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    step_error = caught.value.cause
    assert isinstance(step_error, Qwen4ExpARBatchStepError)
    assert not step_error.contained and step_error.cleanup_error is not None
    assert caught.value.mutation == "unknown"
    assert f.native.contain_execution_failure(
        caught.value, phase="speculative_cycle", request_ids=(1,), work_kind="verify_chain",
    ) is None
    assert f.owner.failure is not None and "release of slot" in f.owner.failure
    assert f.owner.owns(2)


def test_switch_handoff_synchronization_failure_refuses_containment(retire_after_two_rests):
    f = _switch_fixture_with_owner()
    f.batch.fail_next_step = RuntimeError("handoff step failed")
    f.batch.runtime.device_synchronize = lambda: (_ for _ in ()).throw(
        RuntimeError("handoff synchronization failed"))
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    assert caught.value.mutation == "unknown"
    assert f.native.contain_execution_failure(
        caught.value, phase="speculative_cycle", request_ids=(1,), work_kind="verify_chain",
    ) is None
    assert f.owner.failure is not None and "synchronization failed" in f.owner.failure


@pytest.mark.parametrize("cleanup", ["release", "synchronize"])
def test_switch_handoff_hip_fault_during_cleanup_stays_fatal(cleanup, retire_after_two_rests):
    f = _switch_fixture_with_owner()
    f.batch.fail_next_step = RuntimeError("handoff step failed")
    if cleanup == "release":
        f.batch.fail_next_release = HipError(700, "cleanup release fault")
    else:
        f.batch.runtime.device_synchronize = lambda: (_ for _ in ()).throw(
            HipError(700, "cleanup synchronization fault"))
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    assert caught.value.mutation == "unknown"
    assert f.native.contain_execution_failure(
        caught.value, phase="speculative_cycle", request_ids=(1,), work_kind="verify_chain",
    ) is None
    assert f.owner.failure is not None


def test_switch_handoff_retirement_allows_released_slot_reuse(retire_after_two_rests):
    from hipengine.generation.qwen4_exp_ar_batch import Qwen4ExpARBatchStepError

    f = _switch_fixture_with_owner()
    f.batch.fail_next_step = RuntimeError("handoff step failed")
    with pytest.raises(module.Qwen4ExpMixedCycleError) as caught:
        f.native._execute_mixed_cycle(f.plan)
    step_error = caught.value.cause
    assert isinstance(step_error, Qwen4ExpARBatchStepError)
    assert step_error.contained and step_error.cleanup_error is None
    assert "unrelated batch slots remain available" in str(step_error)
    contained = f.native.contain_execution_failure(
        caught.value, phase="speculative_cycle", request_ids=(1,), work_kind="verify_chain",
    )
    assert contained is not None and contained.request_ids == (1,)
    assert not f.owner.owns(1) and f.owner.owns(2)
    assert f.owner.failure is None
    assert f.owner.reserve(3, positions=8) == 0
    f.owner.import_prefilled(3, SimpleNamespace(position=2))
    decoded = f.owner.step([(3, 5)], capture_logits=False)
    assert decoded[3].token_id == 5 + FakeBatchRunner.token_bias
