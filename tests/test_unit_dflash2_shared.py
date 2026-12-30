"""Several DFlash2 requests on one target: each gets what it would get alone, whoever does the work."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.generation.qwen35_gguf_dflash2 import TargetControl
from hipengine.speculative import dflash2_cycle as cycle
from hipengine.speculative.dflash2_shared import ANY_TARGET, CheckCosts, SharedChecks, rows_worth_checking
from tests.support.failures import fault, shortage
from tests.test_unit_qwen35_dflash2_cycle import _ar_reference, _logits, _request, _Tokenizer

PROMPT = [1, 2, 3]
RUNTIME = NS(device_synchronize=lambda: None)


class _Rows:
    """Layer rows on the device: which request's, and in which format."""

    def __init__(self, tokens, dtype):
        self.tokens, self.dtype = tokens, dtype


class _Session:
    def __init__(self, log):
        self.log, self.runner, self.history = log, NS(hidden_size=4), []
        self.last_native_spec_target_submitted = True

    @property
    def position(self):
        return len(self.history)

    def reset(self):
        self.history = []

    def prefill(self, ids, **_):
        self.history = list(ids)
        return NS(token_id=int(np.argmax(_logits(self.history))), logits=_logits(self.history))

    def result(self, tokens, dtype, *, logits=True, **fields):
        after = [_logits(self.history + tokens[:i + 1]) for i in range(len(tokens))]
        return NS(token_ids=[int(np.argmax(row)) for row in after], layer_output_device_dtype=dtype,
                  layer_output_hidden_device={0: _Rows(tokens, dtype)},
                  logits=NS(read=lambda k, runtime: after[k]) if logits else None, **fields)

    def verify(self, tokens):
        self.log.append((1, len(tokens)))
        self.pending = list(tokens)
        return self.result(self.pending, "fp32")

    def _commit_verify_linear_state_row(self, row, *, position):
        self.history += self.pending[:row + 1]
        assert position == len(self.history)

    def verify_target_blocks_batch(self, jobs, *, capture_prefill_gdn, capture_layer_output_hidden):
        assert capture_prefill_gdn and capture_layer_output_hidden == [0]
        assert len({id(job["session"]) for job in jobs}) == len(jobs)
        self.log.append((len(jobs), sum(len(job["input_token_ids"]) for job in jobs)))
        return [job["session"].result(
            list(job["input_token_ids"]), "bf16", logits=job["require_logits"],
            deferred_packed_state=NS(owner=self, session=job["session"], tokens=list(job["input_token_ids"]),
                                     start=job["session"].position)) for job in jobs]

    def _commit_deferred_packed_verify_state(self, state, session, *, commit_row_index, position, hidden_rows):
        assert state.owner is self and state.session is session and state.start == session.position
        assert hidden_rows == commit_row_index + 1
        session.history += state.tokens[:commit_row_index + 1]
        assert position == len(session.history)


class _Drafter:
    """Its context is the tokens whose rows it was given."""

    block_size, vocab_size, sliding_window = 8, 1000, 2048
    config = NS(target_layer_ids=(0,), mask_token_id=0)

    def __init__(self, accuracy, seed):
        self.context, self.accuracy, self.rng = [], accuracy, np.random.default_rng(seed)

    @property
    def ctx_len(self):
        return len(self.context)

    def append_target_taps_device(self, rows, count, positions, *, tap_dtype):
        assert rows[0].dtype == tap_dtype and list(positions) == list(range(self.ctx_len, self.ctx_len + count))
        self.context += rows[0].tokens[:count]


class _Rig:
    def __init__(self, monkeypatch, costs=ANY_TARGET, with_room=lambda make: make()):
        self.log, self.leases = [], []
        self.checks = SharedChecks(costs, lease=self.lease, with_room=with_room)
        monkeypatch.setattr(cycle, "malloc", lambda nbytes, runtime: object())
        monkeypatch.setattr(cycle, "free", lambda buffer, runtime: None)
        monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target",
                            lambda session, tokens, **_: session.verify(tokens))
        monkeypatch.setattr(cycle, "_propose", self.propose)
        monkeypatch.setattr(cycle, "_prefill_with_taps", self.prefill)

    @contextlib.contextmanager
    def lease(self):
        checker = _Session(self.log)
        self.leases.append("open")
        try:
            yield checker
        except BaseException:
            self.leases[-1] = "failed"
            raise
        self.leases[-1] = "returned"

    @staticmethod
    def prefill(session, native, ids, *_, **__):
        native.context = list(ids)
        return session.prefill(ids)

    @staticmethod
    def propose(session, native, _ids, root, _runtime, _scored=None):
        assert native.context == session.history, "the drafter missed rows, or got those of another request"
        history, tokens, chances = session.history + [root], [], native.rng.uniform(0.6, 1.0, 7)
        for _ in range(7):
            right = native.rng.random() < native.accuracy
            tokens.append(int(np.argmax(_logits(history))) if right else 5)
            history.append(tokens[-1])
        return cycle.Drafts(tokens, tuple(np.cumprod(chances).tolist()))

    def request(self, request, accuracy=0.8, seed=0):
        session, native = _Session(self.log), _Drafter(accuracy, seed)
        control = TargetControl(request, PROMPT, _Tokenizer())
        steps = cycle.iter_dflash2_cycle(
            session, native, prompt_ids=tuple(PROMPT), max_new_tokens=request.max_tokens, runtime=RUNTIME,
            candidate_budget=7, control=control, checks=self.checks)
        return NS(session=session, native=native, control=control, steps=steps, request=request,
                  updates=[], error=None, done=False)

    def turn(self, one):
        """One ``advance`` of the engine."""
        try:
            update = next(one.steps)
        except Exception as error:
            one.error, one.done = error, True
            return
        if update is not None:
            one.updates.append(one.control.annotate(update))
            one.done = update["finished"]
            if one.done:
                one.steps.close()

    def finish(self, requests, order=None):
        while live := [one for one in requests if not one.done]:
            self.turn(live[0 if order is None else int(order.integers(len(live)))])
            if order is None:  # The engine's own order: whoever had a turn goes to the end.
                requests = [*(one for one in requests if one is not live[0]), live[0]]


def _is_what_it_gets_alone(one):
    ids, samples, details, _ = _ar_reference(one.request)
    assert one.error is None and one.updates[-1]["output_ids"] == ids
    assert one.updates[-1]["finish_details"].to_json_dict() == details.to_json_dict()
    if one.request.logprobs:
        assert [t.logprob for t in one.updates[-1]["token_logprobs"]] == [s.logprob for s in samples]
    shown = [update["output_ids"] for update in one.updates]
    assert all(later[:len(earlier)] == earlier for earlier, later in zip(shown, shown[1:]))


KINDS = [
    {}, dict(temperature=0.8, seed=7), dict(logprobs=True, top_logprobs=3, max_tokens=25),
    dict(repetition_penalty=1.3, presence_penalty=0.4), dict(stop_token_ids=(11, 12)),
    dict(thinking_close_token_ids=(30, 31), thinking_hard_token_cap=12), dict(max_tokens=1), dict(max_tokens=2),
    dict(temperature=1.5, seed=4, stop_token_sequences=((5,), (6, 7))),
]


@pytest.mark.parametrize("schedule", [None, 1, 2])
@pytest.mark.parametrize("accuracy", [0.0, 0.8, 1.0])
def test_requests_of_every_kind_share_checks_and_get_what_they_would_get_alone(monkeypatch, accuracy, schedule):
    rig = _Rig(monkeypatch)
    requests = [rig.request(_request(**{"ignore_eos": True, **kind}), accuracy, seed)
                for seed, kind in enumerate(KINDS)]
    rig.finish(list(requests), None if schedule is None else np.random.default_rng(schedule))
    for one in requests:
        _is_what_it_gets_alone(one)
    assert max(count for count, _ in rig.log) >= 4
    assert not rig.checks._members and set(rig.leases) == {"returned"}


def test_requests_come_and_go(monkeypatch):
    rig = _Rig(monkeypatch)
    first = rig.request(_request(ignore_eos=True, max_tokens=60), 0.7, 1)
    for _ in range(6):
        rig.turn(first)
    assert {count for count, _ in rig.log} == {1}
    second = rig.request(_request(ignore_eos=True, max_tokens=10, temperature=0.9, seed=3), 0.7, 2)
    third = rig.request(_request(ignore_eos=True, max_tokens=50), 0.7, 3)
    for _ in range(4):
        rig.turn(second), rig.turn(third), rig.turn(first)
    third.steps.close()  # Its client went away, maybe with an update that it never saw.
    rig.finish([first, second])
    _is_what_it_gets_alone(first)
    _is_what_it_gets_alone(second)
    assert {1, 2, 3} == {count for count, _ in rig.log} and rig.leases == ["returned"]
    assert rig.log[-1][0] == 1  # The last one goes on alone, without the memory for several.


def test_the_last_tokens_of_several_answers_need_a_row_each(monkeypatch):
    rig = _Rig(monkeypatch, costs=CheckCosts({64: 1.0}, request=0.0))  # Rows are free: all drafts are checked.
    requests = [rig.request(_request(ignore_eos=True, max_tokens=2), 1.0, seed) for seed in range(4)]
    rig.finish(list(requests))
    for one in requests:
        _is_what_it_gets_alone(one)
        assert one.updates[-1]["draft_forwards"] == 0
    assert all(rows == count for count, rows in rig.log) and max(count for count, _ in rig.log) == 4


def test_the_same_schedule_gives_the_same_checks(monkeypatch):
    def run():
        rig = _Rig(monkeypatch)
        requests = [rig.request(_request(ignore_eos=True, seed=seed, temperature=0.7), 0.8, seed) for seed in range(3)]
        rig.finish(list(requests))
        return rig.log, [one.updates[-1]["output_ids"] for one in requests]

    assert run() == run()


def _three(monkeypatch, **kwargs):
    rig = _Rig(monkeypatch, **kwargs)
    requests = [rig.request(_request(ignore_eos=True, max_tokens=30 + 10 * seed), 0.8, seed) for seed in range(3)]
    for one in requests:
        for _ in range(3):  # Read the prompt, hand on the first token.
            if not one.updates:
                rig.turn(one)
    return rig, requests


PARTS = ["_commit_deferred_packed_verify_state", "append", "draft"]


def _break(monkeypatch, rig, part, one, error):
    """From now on this part of a cycle fails for ``one``, whoever runs it."""

    def broken(*args, **kwargs):
        raise error

    if part == "append":
        one.native.append_target_taps_device = broken
    elif part == "draft":
        propose = rig.propose
        monkeypatch.setattr(cycle, "_propose", lambda session, *rest: (
            broken if session is one.session else propose)(session, *rest))
    else:
        commit = _Session._commit_deferred_packed_verify_state
        monkeypatch.setattr(_Session, part, lambda self, state, session, **kwargs: (
            broken if session is one.session else commit)(self, state, session, **kwargs))


@pytest.mark.parametrize("part", PARTS)
def test_what_fails_for_one_request_is_raised_in_its_own_turn(monkeypatch, part):
    rig, (one, two, three) = _three(monkeypatch)
    _break(monkeypatch, rig, part, two, ValueError("only this one"))
    rig.turn(one)
    assert one.error is None and two.error is None and rig.log[-1][0] == (2 if part == "draft" else 3)
    rig.turn(two)
    assert str(two.error) == "only this one"
    rig.finish([three, one])
    _is_what_it_gets_alone(one)
    _is_what_it_gets_alone(three)


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("whose", [0, 1])
def test_a_device_fault_is_raised_at_once_whoever_it_happens_to(monkeypatch, part, whose):
    """Its own request may never have a turn again, and nobody may go on until the device is known to be safe."""

    rig, requests = _three(monkeypatch)
    rig.turn(requests[2])  # They have checked together before.
    for one in requests[:2]:
        rig.turn(one)
    checks, error = len(rig.log), RuntimeError("no draft")
    error.__cause__ = fault()  # As a wrapper would report it.
    _break(monkeypatch, rig, part, requests[whose], error)
    rig.turn(requests[0])
    assert requests[0].error is error and len(rig.log) == checks + (part != "draft")
    assert rig.leases == ["failed"]  # The session of the checks is not used again.
    # Retire the peers before the fake device is torn down. None gets another turn.
    for peer in requests[1:]:
        peer.steps.close()
    assert not rig.checks._members


def test_a_failed_check_costs_only_the_request_that_ran_it(monkeypatch):
    rig, (one, two, three) = _three(monkeypatch)
    with monkeypatch.context() as broken:
        broken.setattr(_Session, "verify_target_blocks_batch",
                       lambda *a, **k: (_ for _ in ()).throw(ValueError("no check")))
        rig.turn(one)
    assert str(one.error) == "no check" and not two.done and rig.leases == ["failed"]
    rig.finish([two, three])
    _is_what_it_gets_alone(two)
    _is_what_it_gets_alone(three)
    assert 2 in {count for count, _ in rig.log} and rig.leases == ["failed", "returned"]


@pytest.mark.parametrize("wrapper", [None, NotImplementedError, MemoryError])
def test_a_device_fault_in_a_check_is_never_taken_for_a_refusal(monkeypatch, wrapper):
    """Neither rows that the target cannot check nor a lack of memory: checking alone would go on."""

    rig, (one, *peers) = _three(monkeypatch)
    error = fault()
    if wrapper is not None:
        inner, error = error, wrapper("no check")
        error.__cause__ = inner
    monkeypatch.setattr(_Session, "verify_target_blocks_batch", lambda *a, **k: (_ for _ in ()).throw(error))
    rig.turn(one)
    assert one.error is error and rig.leases == ["failed"] and not rig.log and rig.checks.refused is None
    for peer in peers:
        peer.steps.close()
    assert not rig.checks._members


@pytest.mark.parametrize(("error", "lasts"), [(NotImplementedError("no such rows"), True), (shortage(), False)])
def test_requests_take_turns_when_they_cannot_share(monkeypatch, error, lasts):
    rig, requests = _three(monkeypatch)
    real, left = _Session.verify_target_blocks_batch, [error]

    def verify(self, jobs, **kwargs):
        if left:
            raise left.pop()
        return real(self, jobs, **kwargs)

    monkeypatch.setattr(_Session, "verify_target_blocks_batch", verify)
    rig.finish(list(requests))
    for one in requests:
        _is_what_it_gets_alone(one)
    assert rig.checks.refused == ("no such rows" if lasts else None)
    # Room may be found once a request has left.
    assert (max(count for count, _ in rig.log) == 1) is lasts and rig.log[0][0] == 1


def test_only_the_drafts_that_pay_are_checked():
    # The first eight rows cost the same, and so do the next eight.
    steps = CheckCosts({8: 100.0, 16: 150.0}, request=0.0)
    sure, unsure = [.99 ** (i + 1) for i in range(7)], [.4, .3]

    def counts(*likely, costs=steps):
        return rows_worth_checking(likely, lambda rows: costs(len(likely), rows))

    assert counts(sure, unsure) == [6, 0]
    assert counts(sure, sure) == [7, 7]  # Sixteen rows give 15.5 tokens, eight give 7.9.
    assert counts(sure, sure, costs=CheckCosts({8: 100.0, 16: 200.0}, request=0.0)) == [3, 3]
    assert counts(unsure, unsure) == [2, 2]
    assert counts([.9], [], [.8, .7]) == [1, 0, 2]
    # A draft is never checked without the ones before it, whatever the order of equal chances.
    assert counts([1.0] * 7, [1.0] * 7, costs=CheckCosts({5: 1.0, 14: 100.0}, request=0.0)) in ([2, 1], [1, 2])
    # Whatever a request costs by itself makes longer checks worth it.
    dear = CheckCosts({8: 100.0, 16: 200.0}, request=1000.0)
    middling = [.9 ** (i + 1) for i in range(7)]
    assert counts(middling, middling, costs=dear) == [7, 7]
    assert counts(middling, middling, costs=CheckCosts(dear.rows, request=0.0)) == [3, 3]


def test_costs_beyond_and_between_the_known_rows():
    costs = CheckCosts({2: 10.0, 4: 30.0}, request=5.0)
    assert [costs(1, rows) for rows in (1, 2, 3, 4, 8)] == [15.0, 15.0, 35.0, 35.0, 65.0]
    assert costs(3, 4) == 45.0


def test_the_session_for_shared_checks_gives_its_workspace_back(tmp_path):
    from hipengine.generation.qwen35_gguf_dflash2 import Qwen35DFlash2TextProvider

    calls = []

    @contextlib.contextmanager
    def scope(**kwargs):
        calls.append(kwargs)
        try:
            yield NS(
                runtime="runtime", release_idle_packed_workspace=lambda: calls.append("released"),
                _free_verify_linear_state_row_buffers=lambda *, runtime: calls.append(("rows", runtime))), False
        except RuntimeError:
            calls.append("closed")
            raise

    target = NS(prefix_cache_mode="off", _resident_session_scope=scope, _get_shared_runner=lambda: "runner")
    provider = Qwen35DFlash2TextProvider(target, NS(provider="dflash2", draft_model=tmp_path, candidate_budget=7))
    with provider._checking_session():
        assert calls == [dict(shared_runner="runner", pool_name="dflash2_checks", max_sequence_length=1024)]
    assert calls[1:] == ["released", ("rows", "runtime")]
    with pytest.raises(RuntimeError), provider._checking_session():
        raise RuntimeError("the check failed")
    assert calls[4:] == ["closed"]  # Its state is unknown, so nothing is kept.
