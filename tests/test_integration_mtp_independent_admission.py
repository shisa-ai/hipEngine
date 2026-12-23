"""Independent MTP clients must reach the resident scheduler before peers finish."""
import asyncio
import threading

import pytest

from tests.support.server_api_support import AUTOMATIC, EXPLICIT
from hipengine.llm import SamplingParams
from hipengine.generation import GenerationOutput
from hipengine.server.batcher import _GenerationBatcher
from hipengine.server.speculation_routing import _MTPCircuitBreaker
from tests.support.server_api_fakes import SpeculativeMTPFakeLLM


class ResidentEngine(SpeculativeMTPFakeLLM):
    supports_independent_generation = True
    server_mtp_batch_max_active_requests = 4

    def __init__(self):
        super().__init__()
        self.first_started = threading.Event()
        self.second_started = threading.Event()
        self.release_first = threading.Event()

    def submit_independent_batches_detailed(self, batches):
        raise AssertionError("MTP clients must not enter the AR cohort API")

    def generate_speculative_mtp_detailed(self, prompts, sampling_params):
        if prompts == ("slow",):
            self.first_started.set()
            assert self.release_first.wait(5)
        else:
            self.second_started.set()
        return super().generate_speculative_mtp_detailed(prompts, sampling_params)


async def _overlap(slow_request, fast_request, *, window=0):
    engine = ResidentEngine()
    batcher = _GenerationBatcher(engine_factory=lambda: engine, batch_window_seconds=window, max_active_requests=4)
    slow = asyncio.create_task(batcher.submit(("slow",), route="speculative_mtp", intent=EXPLICIT, **slow_request))
    fast = None
    try:
        assert await asyncio.to_thread(engine.first_started.wait, 2)
        fast = asyncio.create_task(batcher.submit(("fast",), route="speculative_mtp", intent=EXPLICIT, **fast_request))
        assert await asyncio.to_thread(engine.second_started.wait, 1), "MTP admission waited for the first request to finish"
        fast_result = await asyncio.wait_for(fast, 1)
        assert not slow.done()
        engine.release_first.set()
        slow_result = await asyncio.wait_for(slow, 2)
        assert engine.calls == []
        return engine, slow_result, fast_result
    finally:
        engine.release_first.set()
        await asyncio.gather(*(task for task in (slow, fast) if task is not None), return_exceptions=True)
        await batcher.shutdown(grace_seconds=1)


@pytest.mark.parametrize("batch_window_seconds", [0, 0.01])
def test_mtp_clients_with_different_seeds_can_overlap_without_ar_submission(batch_window_seconds):
    _, slow, fast = asyncio.run(_overlap(
        dict(sampling=SamplingParams(max_tokens=4, seed=1)),
        dict(sampling=SamplingParams(max_tokens=4, seed=2)),
        window=batch_window_seconds,
    ))
    assert fast == ["mtp:fast"]
    assert slow == ["mtp:slow"]


@pytest.mark.parametrize("slow_policy,fast_policy", [("hard", "hint"), ("hint", "hard")])
def test_mtp_clients_keep_own_dispatch_when_fast_finishes_first(slow_policy, fast_policy):
    def request(policy):
        params = SamplingParams(max_tokens=4, temperature=0, seed=1,
                                thinking_close_token_ids=(7,), thinking_hard_token_cap=8)
        return dict(sampling=params, thinking_policy=policy, include_batch_metadata=True)

    engine, slow, fast = asyncio.run(_overlap(request(slow_policy), request(fast_policy)))
    assert len(engine.mtp_calls) == 2
    dispatched = {prompt: params for (prompt,), params in engine.mtp_calls}
    assert slow.mtp_dispatch is not fast.mtp_dispatch
    for prompt, policy, result in (("slow", slow_policy, slow), ("fast", fast_policy, fast)):
        assert result.outputs == [f"mtp:{prompt}"]
        assert result.mtp_dispatch.policy == policy
        sent = dispatched[prompt]
        if policy == "hard":
            assert sent.thinking_hard_token_cap == 8 and sent.thinking_close_token_ids == (7,)
            assert result.mtp_dispatch.controls == "hard_controls_preserved"
        else:
            assert sent.thinking_hard_token_cap is None and sent.thinking_close_token_ids == ()
            assert result.mtp_dispatch.controls == "prompt_hint_only"


class _Handle:
    def __init__(self, prompt):
        self.prompt = prompt

    def result(self):
        return GenerationOutput(text=f"ar:{self.prompt}", generated_token_ids=(1,))


@pytest.mark.parametrize("independent", [True, False])
def test_requests_that_cannot_speculate_batch_across_prompt_lengths(independent):
    """K0 without static intent is ordinary AR: no breaker split, no serial queue."""

    class Engine(SpeculativeMTPFakeLLM):
        supports_independent_generation = independent

        def __init__(self):
            super().__init__()
            self.cohorts = []

        def submit_independent_batches_detailed(self, batches):
            self.cohorts.append([prompts for prompts, _ in batches])
            return [[_Handle(len(p)) for p in prompts] for prompts, _ in batches]

    async def run():
        engine = Engine()
        batcher = _GenerationBatcher(
            engine_factory=lambda: engine, batch_window_seconds=0.01, max_active_requests=4,
            mtp_circuit_breaker=_MTPCircuitBreaker(),
        )
        prompts = [(7,) * n for n in (10, 300, 600)]
        decision = {"plan_fingerprint": "p", "admitted": True, "automatic_eligible": False,
                    "static_intent_allowed": False,
                    "key": {"realized_group_rows": 1}, "selected_candidate_count": 3}
        results = await asyncio.wait_for(asyncio.gather(*(
            batcher.submit((p,), SamplingParams(max_tokens=2), route="speculative_mtp_k0", intent=AUTOMATIC,
                           route_decision=decision, detailed=True, include_batch_metadata=True)
            for p in prompts
        )), 5)
        await batcher.shutdown(grace_seconds=1)
        return engine, results

    engine, results = asyncio.run(run())
    assert not engine.mtp_calls
    if independent:
        assert [len(cohort) for cohort in engine.cohorts] == [3]
    else:
        assert [len(call[0]) for call in engine.calls] == [3]
    for result in results:
        shape = result.generation_shape
        assert shape["route"] == "default" and shape["queue_group"]["request_count"] == 3
        reported = shape["route_decision"]
        assert reported["requested_route"] == "speculative_mtp"
        assert reported["k0_class"] == "pure_k0" and reported["request_mode"] == "automatic"


@pytest.mark.parametrize("requests,widest,calls", [
    (2, 1, [1, 1]), (3, 2, [1, 2]), (4, 2, [2, 2]), (4, 4, [4]), (2, 0, []),
])
def test_a_width_refusal_splits_the_group_instead_of_failing_it(requests, widest, calls):
    """Being queued together must not refuse a request that can run alone."""

    class Engine(SpeculativeMTPFakeLLM):
        def resolve_speculative_mtp_serving_plan(self, **key):
            admitted = key["realized_group_rows"] <= widest
            return {
                "plan_fingerprint": "p", "key": key, "admitted": admitted,
                "selected_candidate_count": 3 if admitted else 0,
                "reason": "qualified" if admitted else "group_too_wide",
            }

    async def run():
        engine = Engine()
        batcher = _GenerationBatcher(
            engine_factory=lambda: engine, batch_window_seconds=0.01, max_active_requests=4,
        )
        decision = {"plan_fingerprint": "p", "admitted": True, "request_mode": "explicit",
                    "key": {"realized_group_rows": 1}, "selected_candidate_count": 3}
        results = await asyncio.wait_for(asyncio.gather(*(
            batcher.submit((f"p{i}",), SamplingParams(max_tokens=2), route="speculative_mtp", intent=EXPLICIT,
                           route_decision=decision, detailed=True, include_batch_metadata=True)
            for i in range(requests)
        ), return_exceptions=True), 5)
        assert batcher.active_requests() == 0 and batcher.queue_depth() == 0
        await batcher.shutdown(grace_seconds=1)
        return engine, results

    engine, results = asyncio.run(run())
    assert [len(prompts) for prompts, _ in engine.mtp_calls] == calls
    assert not engine.calls  # Explicit speculation never becomes ordinary decoding.
    for i, result in enumerate(results):
        if not widest:
            assert result.status_code == 501 and "group_too_wide" in str(result)
            continue
        assert result.outputs[0].text == f"mtp:p{i}"
        shape = result.generation_shape
        assert shape["route_decision"]["realized_group_rows"] == shape["queue_group"]["request_count"]
