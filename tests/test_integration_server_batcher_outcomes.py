"""Every queued request ends, and none runs on another request's terms."""
import asyncio
import dataclasses
import threading

import pytest

from hipengine.generation import FinishDetails, GenerationCancellationToken
from hipengine.generation.deadline import GenerationCancelled, GenerationDeadlineExceeded
from hipengine.llm import SamplingParams
from hipengine.server.batcher import _GenerationBatcher, _sampling_key
from hipengine.server.errors import SpeculationRefused
from hipengine.server.speculation_routing import _MTPDispatch
from tests.support.server_api_fakes import SpeculativeMTPFakeLLM
from tests.support.server_api_support import EXPLICIT, _test_static_eligibility

CANCELLED = FinishDetails(reason="cancelled", cancelled=True)
DEADLINE = FinishDetails(reason="deadline_exceeded", deadline_exceeded=True)
SINGLETON = {"plan_fingerprint": "p", "admitted": True,
             "key": {"realized_group_rows": 1}, "selected_candidate_count": 3}


class Planned(SpeculativeMTPFakeLLM):
    """Refuses pairs; ``after`` is its answer for one row once it has done so."""

    supports_controlled_streaming = False

    def __init__(self, after="admit"):
        super().__init__()
        self.after, self.widths = after, []

    def resolve_speculative_mtp_serving_plan(self, **key):
        rows = key["realized_group_rows"]
        self.widths.append(rows)
        if rows == 1 and self.after == "absent":
            return None
        admitted = rows == 1 and self.after == "admit"
        return {"plan_fingerprint": "p", "key": key, "admitted": admitted,
                "selected_candidate_count": 3 if admitted else 0,
                "reason": "qualified" if admitted else "no_longer_qualified"}


def _batcher(engine, **options):
    options = {"batch_window_seconds": 0.01, "max_active_requests": 4, **options}
    return _GenerationBatcher(engine_factory=lambda: engine, **options)


async def _finish(batcher, *requests):
    results = await asyncio.wait_for(asyncio.gather(*requests, return_exceptions=True), 5)
    await asyncio.sleep(0)
    assert batcher.active_requests() == 0 and batcher.queue_depth() == 0
    await batcher.shutdown(grace_seconds=1)
    return results


def _submit(batcher, prompt, streaming=False, *, token=None, **sampling):
    sampling = SamplingParams(max_tokens=2, cancellation_token=token, **sampling)
    route = dict(route="speculative_mtp", intent=EXPLICIT, route_decision=SINGLETON)
    if not streaming:
        return batcher.submit((prompt,), sampling, **route)

    async def consume():
        receipt = _MTPDispatch(stream_plan=SINGLETON)
        return [chunk async for chunk in batcher.stream((prompt,), sampling, mtp_dispatch=receipt, **route)]

    return consume()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("details,error", [
    (CANCELLED, GenerationCancelled), (DEADLINE, GenerationDeadlineExceeded),
])
def test_a_request_cancelled_while_its_peer_runs_still_ends(streaming, details, error):
    token = GenerationCancellationToken()

    class Engine(Planned):
        def generate_speculative_mtp_detailed(self, prompts, sampling_params):
            token.cancel(details)
            return super().generate_speculative_mtp_detailed(prompts, sampling_params)

    async def run():
        batcher = _batcher(Engine())
        return await _finish(
            batcher, _submit(batcher, "a"), _submit(batcher, "b", streaming, token=token),
        )

    first, second = asyncio.run(run())
    assert first == ["mtp:a"]
    assert type(second) is error


@pytest.mark.parametrize("position", ["first", "peer"])
def test_a_request_cancelled_in_the_queue_still_ends(position):
    async def run():
        batcher, token = _batcher(SpeculativeMTPFakeLLM()), GenerationCancellationToken()
        tokens = [token, None] if position == "first" else [None, token]
        requests = [asyncio.ensure_future(batcher.submit(
            (f"p{i}",), SamplingParams(max_tokens=2, cancellation_token=value),
        )) for i, value in enumerate(tokens)]
        await asyncio.sleep(0)
        token.cancel(DEADLINE)
        results = await _finish(batcher, *requests)
        return results if position == "first" else results[::-1]

    cancelled, served = asyncio.run(run())
    assert type(cancelled) is GenerationDeadlineExceeded
    assert isinstance(served, list)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("after,calls", [("admit", 2), ("refuse", 0), ("absent", 0)])
def test_each_half_of_a_split_needs_its_own_admission(streaming, after, calls):
    """The provider's answer may change; the plan from before the split is stale."""

    engine = Planned(after)

    async def run():
        batcher = _batcher(engine)
        return await _finish(batcher, *(_submit(batcher, name, streaming) for name in "ab"))

    results = asyncio.run(run())
    assert engine.widths == [2, 1, 1]
    assert len(engine.mtp_calls) == calls and not engine.calls and not engine.stream_calls
    for result in results:
        assert isinstance(result, list) if calls else (
            isinstance(result, SpeculationRefused) and result.fewer_rows_may_run
        )


def test_an_unexpected_planning_error_reaches_an_independent_caller():
    class Engine(Planned):
        supports_independent_generation = True
        server_mtp_batch_max_active_requests = 4

        def resolve_speculative_mtp_serving_plan(self, **key):
            raise TypeError("bad plan")

    async def run():
        batcher = _batcher(Engine())
        return await _finish(batcher, _submit(batcher, "a"))

    (error,) = asyncio.run(run())
    assert isinstance(error, TypeError)


@pytest.mark.parametrize("holder_streams", [False, True])
def test_a_full_engine_makes_the_other_kind_of_request_wait(holder_streams):
    started, release = threading.Event(), threading.Event()

    class Engine(SpeculativeMTPFakeLLM):
        supports_independent_generation = True
        supports_controlled_streaming = True

        def hold(self, prompt):
            if prompt == "holder":
                started.set()
                assert release.wait(5)

        def generate_detailed(self, prompts, sampling_params):
            self.hold(prompts[0])
            return super().generate_detailed(prompts, sampling_params)

        def stream(self, prompt, sampling_params):
            self.hold(prompt)
            return super().stream(prompt, sampling_params)

    async def run():
        batcher, workers = _batcher(Engine(), batch_window_seconds=0, max_active_requests=1), []
        original = batcher._run

        async def counted():
            workers.append(1)
            await original()

        batcher._run = counted

        async def request(prompt, streams):
            if streams:
                return [c async for c in batcher.stream((prompt,), SamplingParams(max_tokens=2))]
            return await batcher.submit((prompt,), SamplingParams(max_tokens=2))

        holder = asyncio.ensure_future(request("holder", holder_streams))
        assert await asyncio.to_thread(started.wait, 2)
        waiter = asyncio.ensure_future(request("waiter", not holder_streams))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        restarts = len(workers)
        release.set()
        return await _finish(batcher, holder, waiter), restarts

    results, restarts = asyncio.run(run())
    assert all(isinstance(result, list) and result for result in results)
    assert restarts <= 2  # One per submission, not one per failed attempt.


DIFFERENT = {
    "logit_bias": ((1, 2.0),), "suppress_token_ids": (1,), "eos_token_id": 7, "stop_token_ids": (1,),
    "stop_token_sequences": ((1, 2),), "forced_tokens_pending": (1,), "post_thinking_forced_tokens_pending": (1,),
    "force_sequence_completion_token_sequences": ((1, 2),), "tool_call_constraint": {"tool_names": ("a",)},
    "grammar": {"type": "object"}, "thinking_close_token_ids": (1,), "row_seeds": (1,),
    "speculative_mtp_static_eligibility": _test_static_eligibility(),
}


def _different(field):
    if field.name in DIFFERENT:
        return DIFFERENT[field.name]
    if isinstance(field.default, bool):
        return not field.default
    if isinstance(field.default, (int, float)):
        return field.default + 1
    return 3 if "int" in str(field.type) or "float" in str(field.type) else "other"


@pytest.mark.parametrize(
    "field", [f for f in dataclasses.fields(SamplingParams) if f.name != "cancellation_token"],
    ids=lambda f: f.name,
)
def test_requests_share_a_call_only_when_every_sampling_field_matches(field):
    """A shared call uses the first request's sampling for every row."""

    plain, other = SamplingParams(), SamplingParams()
    value = _different(field)
    if field.name == "tool_call_constraint":
        value = SamplingParams(tool_call_constraint=value).tool_call_constraint
    object.__setattr__(other, field.name, value)  # Some fields are only valid together.
    assert _sampling_key(plain) == _sampling_key(SamplingParams())
    assert _sampling_key(plain) != _sampling_key(other)
    hash(_sampling_key(other))


def test_queued_requests_with_different_tools_keep_their_own_constraint():
    async def run():
        engine = SpeculativeMTPFakeLLM()
        batcher = _batcher(engine)
        await _finish(batcher, *(batcher.submit(
            (name,), SamplingParams(max_tokens=2, tool_call_constraint={"tool_names": (name,)}),
        ) for name in ("search", "delete")))
        return engine.calls

    for prompts, sampling in asyncio.run(run()):
        assert prompts == sampling.tool_call_constraint.tool_names
