"""A request the service ends must also be released by the driver.

These cases run the real submit/poll driver, so the scheduler, the model runner and
the service each hold their own record of a request and can be compared.
"""
from __future__ import annotations

import threading

import pytest

from hipengine.generation import (
    EngineService,
    GeneratedToken,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    SubmitPollTextGenerator,
)

REFUSED = 99


class _Runner:
    """Decodes until told to stop, and holds one entry per admitted row."""

    capacity = 3

    def __init__(self) -> None:
        self.rows: set[int] = set()
        self.outputs: dict[int, GenerationOutput] = {}
        self.stepped = threading.Event()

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
