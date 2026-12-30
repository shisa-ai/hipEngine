"""A request the service ends must also be released by the driver.

These cases run the real submit/poll driver, so the scheduler, the model runner and
the service each hold their own record of a request and can be compared. When the
driver cannot release one, nobody knows what it still holds and the engine stops.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from hipengine.core.failure import is_device_fault
from hipengine.core.hip import HipError
from hipengine.generation import (
    EngineService,
    EngineServiceClosed,
    GeneratedToken,
    GenerationCancellationToken,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    SubmissionReclaimFailed,
    SubmitPollTextGenerator,
)
from tests.test_integration_generation_engine_service import _FakeSoleDriver, _wait_for
from tests.test_integration_generation_engine_service import _request as _fake_request

REFUSED = 99
FAULTY = 98
MANY = 1_000_000  # Still running when the test ends it.


class _Runner:
    """Decodes until told to stop, and holds one entry per admitted row."""

    capacity = 3

    def __init__(self) -> None:
        self.rows: set[int] = set()
        self.outputs: dict[int, GenerationOutput] = {}
        self.stepped = threading.Event()
        self.proceed = threading.Event()
        self.proceed.set()
        self.fail_reclaim = False
        self.closed = False

    def prompt_tokens(self, prompt):
        return tuple(prompt)

    def scheduler_max_new_tokens(self, request):
        return int(request.max_tokens)

    def register_batch(self, request_ids, request, *, prompt_rows):
        if prompt_rows[0][0] == REFUSED:
            raise ValueError("row refused")
        self.rows.update(request_ids)

    def prefill_batch(self, work, *, commit):
        pass

    def decode_batch(self, work, *, commit):
        self.stepped.set()
        assert self.proceed.wait(5)
        return tuple(
            GeneratedToken(rid, 7, finished=False, stream_chunk=GenerationStreamChunk(text="x"))
            for rid in work.request_ids
        )

    def compact_batch(self, moves):
        pass

    def reclaim(self, completed):
        rid = completed.request_id
        if rid not in self.rows:
            return
        if self.fail_reclaim:
            raise OSError("slot reset failed")
        self.outputs[rid] = GenerationOutput(
            text="", generated_token_ids=completed.generated_tokens,
            finish_details=completed.finish_details,
        )
        self.rows.discard(rid)

    def has_outputs(self, request_ids):
        return all(rid in self.outputs for rid in request_ids)

    def missing_outputs(self, request_ids):
        return [rid for rid in request_ids if rid not in self.outputs]

    def take_outputs(self, request_ids):
        return [self.outputs.pop(rid) for rid in request_ids]

    def discard(self, request_ids):
        for rid in request_ids:
            self.rows.discard(rid)
            self.outputs.pop(rid, None)

    def close(self):
        self.rows.clear()
        self.closed = True


class _Inner:
    def __init__(self) -> None:
        self.runner = _Runner()

    def create_resident_model_runner(self, *, capacity):
        return self.runner


def _request(*first_tokens: int, max_tokens: int = 4) -> GenerationRequest:
    return GenerationRequest(
        prompts=tuple((token,) for token in first_tokens), max_tokens=max_tokens,
        temperature=0.0, top_p=1.0, ignore_eos=True,
    )


@pytest.fixture
def engine():
    inner = _Inner()
    driver = SubmitPollTextGenerator(inner, capacity=3, prefill_chunk_size=4)
    service = EngineService(driver)
    yield service, driver, inner.runner
    inner.runner.proceed.set()
    service.close()


def _held(service, driver, runner):
    """What each owner still has: service, scheduler, submissions, model rows."""

    return (
        list(service._states_by_service_id), list(driver._loop._scheduled_request_ids()),
        list(driver._submissions_by_request), sorted(runner.rows),
    )


def test_a_refused_row_releases_the_rows_admitted_before_it(engine) -> None:
    service, driver, runner = engine
    with pytest.raises(ValueError, match="row refused"):
        service.generate_detailed(_request(1, 2, REFUSED))
    assert _held(service, driver, runner) == ([], [], [], [])
    assert service.generate_detailed(_request(3))[0].generated_token_ids == (7,) * 4
    assert service.health()["status"] == "ok"


def _assert_stopped(service, *, cause: str) -> None:
    """Refusing work and saying why, as seen by a caller that has just had its error."""

    assert service.service_health()["accepting_requests"] is False
    health = service.health()["unhealthy"]
    assert (health["exception_type"], health["phase"], health["cause_type"]) == (
        "SubmissionReclaimFailed", "reclaim", cause)
    with pytest.raises(EngineServiceClosed, match="fatal execution failure"):
        service.submit_child(_request(4))


def _cancel(service, runner):
    handle = service.submit_child(_request(2, max_tokens=MANY))
    runner.proceed.clear()
    runner.stepped.clear()
    assert runner.stepped.wait(5)
    with ThreadPoolExecutor(1) as pool:
        # Queued during a step, so the service's own command releases the request.
        cancelling = pool.submit(handle.cancel)
        _wait_for(lambda: service._commands.qsize() == 1)
        runner.proceed.set()
        cancelling.result(5)


def _expire(service, runner):
    request = replace(_request(2, max_tokens=MANY), deadline_at=time.monotonic() + 0.2)
    service.submit_child(request).result(5)


def _refuse_sibling(service, runner):
    service.generate_detailed(_request(2, REFUSED))


@pytest.mark.parametrize("end", [_cancel, _expire, _refuse_sibling])
def test_a_request_that_cannot_be_released_stops_the_engine(engine, end) -> None:
    service, _driver, runner = engine
    neighbour = service.submit_child(_request(1, max_tokens=MANY))
    assert runner.stepped.wait(5)
    runner.fail_reclaim = True
    with pytest.raises(SubmissionReclaimFailed, match="slot reset failed"):
        end(service, runner)
    _assert_stopped(service, cause="OSError")
    with pytest.raises(SubmissionReclaimFailed):
        neighbour.result(5)  # Answered, not left waiting.
    service.close()
    assert runner.closed


def test_release_failure_after_consuming_output_stops_the_engine(engine, monkeypatch) -> None:
    service, driver, _runner = engine
    release = driver._loop.release_completed

    def fail_after_removal(request_id):
        if release(request_id) is not None:
            raise OSError("completion release failed")

    monkeypatch.setattr(driver._loop, "release_completed", fail_after_removal)
    with pytest.raises(SubmissionReclaimFailed, match="completion release failed"):
        service.generate_detailed(_request(1))
    _assert_stopped(service, cause="OSError")


def test_the_first_failed_release_is_final() -> None:
    """The second attempt finds the row already forgotten, which proves nothing."""

    token = GenerationCancellationToken()

    class Driver(_FakeSoleDriver):
        aborts = 0

        def poll(self, *, max_ticks: int = 1):
            events = super().poll(max_ticks=max_ticks)
            if not self._outputs:
                return events
            token.cancel()  # In the last step, so it ends while its result is being read.
            return tuple(event for event in events if event.kind != "token")

        def abort_submission(self, submission, *, reason="cancel"):
            self.aborts += 1
            super().abort_submission(submission, reason=reason)
            if self.aborts == 1:
                raise OSError("slot reset failed")

    service = EngineService(Driver())
    try:
        with pytest.raises(SubmissionReclaimFailed, match="slot reset failed"):
            service.generate_detailed(_fake_request("last:2", cancellation_token=token))
        _assert_stopped(service, cause="OSError")
    finally:
        service.close()


class _ChildInner:
    """A provider whose private children fail where the test says."""

    supports_speculative_mtp = False

    def __init__(self, fail: str) -> None:
        self.fail = fail
        self.closes: list[str] = []

    def create_generic_speculative_child(self, request):
        owner, prompt = self, request.prompts[0]
        if prompt == (REFUSED,):
            raise ValueError("child refused")

        class Child:
            def advance(self):
                if owner.fail == "error":
                    raise RuntimeError("step failed")
                if owner.fail == "fault" and prompt == (FAULTY,):
                    raise RuntimeError("no draft") from HipError(719, "unspecified launch failure")
                if owner.fail == "fault":
                    return None
                return GenerationOutput(text="ok", generated_token_ids=(17,))

            def close(self, *, reason):
                owner.closes.append(reason)
                if reason == owner.fail:
                    raise OSError("session return failed")

        return Child()

    def generate_speculative_detailed(self, request):
        raise AssertionError("a whole request is not a child")

    def close(self):
        pass


@pytest.mark.parametrize("closing", ["completed", "error", "cancel"])
def test_a_provider_child_that_cannot_be_released_stops_the_engine(closing) -> None:
    """Such a child may hold a pooled session that the next request would be given."""

    inner = _ChildInner(closing)
    service = EngineService(SubmitPollTextGenerator(inner, capacity=2))
    # The first child of a parent is released when its second is refused.
    request = _request(1, REFUSED) if closing == "cancel" else _request(1)
    try:
        with pytest.raises(SubmissionReclaimFailed, match="session return failed"):
            service.generate_speculative_detailed(request)
        _assert_stopped(service, cause="OSError")
        assert inner.closes == [closing]
    finally:
        service.close()


def test_a_device_fault_of_one_provider_child_stops_the_engine() -> None:
    """What the device holds is uncertain then, for the other requests too."""

    inner = _ChildInner("fault")
    service = EngineService(SubmitPollTextGenerator(inner, capacity=2))
    try:
        other = service.submit_speculative_child(_request(1))
        faulty = service.submit_speculative_child(_request(FAULTY))
        with pytest.raises(RuntimeError, match="no draft") as caught:
            faulty.result()
        assert is_device_fault(caught.value)
        unhealthy = service.health()["unhealthy"]
        assert unhealthy is not None, "the engine goes on with the other request"
        assert unhealthy["cause_type"] == "HipError" and len(unhealthy["request_ids"]) == 1
        with pytest.raises(RuntimeError, match="no draft"):
            other.result()
        with pytest.raises(EngineServiceClosed, match="no draft"):
            service.submit_speculative_child(_request(2))
    finally:
        service.close()
    assert inner.closes == ["error", "cancel"]


def test_a_release_that_fails_during_shutdown_leaves_nobody_waiting(engine) -> None:
    """Closing the driver takes back what is left, so this is not an engine failure."""

    service, _driver, runner = engine
    handles = service.submit_children([_request(token, max_tokens=MANY) for token in (1, 2)])
    assert runner.stepped.wait(5)
    runner.fail_reclaim = True
    closing = threading.Thread(target=service.close)
    closing.start()
    for handle in handles:
        with pytest.raises(SubmissionReclaimFailed):
            handle.result(5)
    runner.fail_reclaim = False
    closing.join(5)
    assert not closing.is_alive()
    assert service.health()["status"] == "closed"
