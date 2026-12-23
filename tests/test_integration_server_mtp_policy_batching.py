"""A request's thinking policy is part of what makes a batch compatible.

``_mtp_dispatch_sampling`` reads the policy that travels on the queue item, so
two requests that differ only in policy must not share one dispatch:

- the batcher's group key ignored the policy, so a hint request and a hard
  request with identical sampling and plan fingerprint coalesced, and the whole
  group took ``group[0]``'s policy -- hint-first cleared both budgets, hard-first
  enforced both;
- the streaming path never called the helper at all, so an MTP hint stream kept
  the budget the blocking path clears.

These tests drive the real batcher with a recording fake: the policy has to
survive both the coalescing decision and the streaming dispatch.
"""

from __future__ import annotations

import asyncio

import pytest

from tests.support.server_api_support import EXPLICIT
from hipengine.llm import SamplingParams
from hipengine.server.batcher import _GenerationBatcher
from tests.support.server_api_fakes import SpeculativeMTPFakeLLM

_BUDGET = {"thinking_close_token_ids": (7,), "thinking_hard_token_cap": 8}


def _budgeted(**overrides) -> SamplingParams:
    values = {"max_tokens": 4, "temperature": 0.0, **_BUDGET}
    values.update(overrides)
    return SamplingParams(**values)


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('mode', ['auto', 'hint'])
@pytest.mark.parametrize('greedy_only', [False, True])
def test_dispatch_uses_verifier_published_during_planning(stream, mode, greedy_only):
    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app
    from hipengine.server.config import _THINKING_CLOSE_MARKER
    from tests.support.server_api_support import _sse_payloads

    class ColdProvider(SpeculativeMTPFakeLLM):
        speculative_mtp_verifier_capabilities = {}

        def resolve_speculative_mtp_serving_plan(self, **kwargs):
            self.speculative_mtp_verifier_capabilities = {
                'processed_target_verification': True,
                'supported_sampling_fields': ['thinking_budget'],
            }
            self.speculative_capabilities = self.speculative_mtp_verifier_capabilities
            if not greedy_only:
                return None
            admitted = kwargs['sampling_mode'] == 'greedy_fast'
            return dict(
                plan_fingerprint='sha256:' + ('a' if admitted else 'b') * 64,
                key=kwargs, admitted=admitted, selected_candidate_count=2 if admitted else 0,
                reason='qualified' if admitted else 'mtp_sampling_unsupported',
            )

    fake = ColdProvider(token_map={_THINKING_CLOSE_MARKER: [42, 43]})
    config = ServerConfig(
        model='fake-path', served_model_name='fake-model',
        speculative_mtp_serving='opt_in', eager_load=False,
        startup_chat_smoke=False, startup_scratch_probe=False,
    )
    body = dict(
        model='fake-model', messages=[dict(role='user', content='hello')],
        enable_thinking=True, hard_think_cap=2, min_answer_tokens=4,
        max_tokens=80, temperature=0, stream=stream,
        speculative_mtp=dict(enabled=True, thinking=mode),
    )
    if stream:
        body['stream_options'] = dict(include_hipengine=True, include_usage=True)
    with TestClient(create_app(config, llm=fake)) as client:
        for count in (1, 2):  # Cold and warm must agree.
            response = client.post('/v1/chat/completions', json=body)
            if greedy_only and mode == 'auto':
                assert not fake.mtp_calls and not fake.calls
                assert response.status_code == (200 if stream else 501)
                assert 'mtp_sampling_unsupported' in response.text
                continue
            assert response.status_code == 200, response.text
            assert len(fake.mtp_calls) == count
            sampling = fake.mtp_calls[-1][1]
            assert sampling.thinking_hard_token_cap == (2 if mode == 'auto' else None)
            assert sampling.thinking_close_token_ids == ((42, 43) if mode == 'auto' else ())
            if stream:
                terminal, = [c for p in _sse_payloads(response.text)
                             for c in p.get('choices', []) if c.get('finish_reason')]
                extra = terminal['hipengine']
            else:
                extra = response.json()['hipengine']
            summary = extra['speculative_mtp']
            assert summary['thinking_policy'] == ('hard' if mode == 'auto' else 'hint')
            assert summary['thinking_controls'] == (
                'hard_controls_preserved' if mode == 'auto' else 'prompt_hint_only'
            )


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('case', ['both', 'verifier', 'no_mode', 'no_plan', 'top_p', 'top_k', 'min_p'])
def test_budgeted_argmax_requires_matching_capabilities(stream, explicit, case):
    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app
    from hipengine.server.config import _THINKING_CLOSE_MARKER

    class BudgetVerifier(SpeculativeMTPFakeLLM):
        speculative_mtp_sampling_modes = ('greedy_fast', 'processed_argmax')
        speculative_mtp_verifier_capabilities = {}

        def resolve_speculative_mtp_serving_plan(self, **kwargs):
            self.speculative_mtp_verifier_capabilities = {
                'processed_target_verification': True,
                'supported_sampling_fields': ['thinking_budget'],
            }
            if case == 'both':
                self.speculative_capabilities = self.speculative_mtp_verifier_capabilities
            if case == 'no_plan':
                return None
            admitted = kwargs['sampling_mode'] == 'processed_argmax'
            return dict(
                plan_fingerprint='sha256:' + ('a' if admitted else 'b') * 64,
                key=kwargs, admitted=admitted, automatic_eligible=admitted,
                selected_candidate_count=2 if admitted else 0,
                reason='qualified' if admitted else 'mtp_sampling_unsupported',
            )

    fake = BudgetVerifier(token_map={_THINKING_CLOSE_MARKER: [42, 43]})
    if case == 'no_mode':
        fake.speculative_mtp_sampling_modes = ('greedy_fast',)
    config = ServerConfig(
        model='fake-path', served_model_name='fake-model',
        speculative_mtp_serving='auto', eager_load=False,
        startup_chat_smoke=False, startup_scratch_probe=False,
    )
    body = dict(
        model='fake-model', messages=[dict(role='user', content='hello')],
        enable_thinking=True, hard_think_cap=2, min_answer_tokens=4,
        max_tokens=80, temperature=0, stream=stream,
    )
    controls = {'top_p': 0.8, 'top_k': 5, 'min_p': 0.2}
    if case in controls:
        body[case] = controls[case]
    if explicit:
        body['speculative_mtp'] = dict(enabled=True, thinking='hard')
    with TestClient(create_app(config, llm=fake)) as client:
        for count in (1, 2):
            response = client.post('/v1/chat/completions', json=body)
            supported = case in ('both', 'verifier')
            if not supported and explicit:
                assert not fake.mtp_calls and not fake.calls
                assert response.status_code == (200 if stream else 400)
                assert 'unsupported_parameter' in response.text
                continue
            assert response.status_code == 200, response.text
            if supported:
                assert not fake.calls and len(fake.mtp_calls) == count, response.text
                dispatched = fake.mtp_calls[-1][1]
            else:
                assert not fake.mtp_calls, response.text
                dispatched = (fake.stream_calls if stream else fake.calls)[-1][1]
            assert dispatched.thinking_hard_token_cap == 2
            assert dispatched.thinking_close_token_ids == (42, 43)


def _batcher(fake) -> _GenerationBatcher:
    return _GenerationBatcher(
        engine_factory=lambda: fake,
        batch_window_seconds=0.0,
        mtp_circuit_breaker=None,
    )


def _mtp_samplings(fake) -> list[SamplingParams]:
    return [call[1] for call in fake.mtp_calls]


@pytest.mark.parametrize("first", ["hint", "hard"])
def test_mixed_policy_requests_do_not_coalesce_into_one_dispatch(first: str) -> None:
    """Both arrival orders: the group key has to separate the two policies."""

    async def run() -> None:
        fake = SpeculativeMTPFakeLLM()
        batcher = _batcher(fake)
        policies = [first, "hard" if first == "hint" else "hint"]
        results = await asyncio.gather(
            *(
                batcher.submit(
                    (f"prompt-{policy}",),
                    _budgeted(),
                    include_batch_metadata=True,
                    route="speculative_mtp", intent=EXPLICIT,
                    thinking_policy=policy,
                )
                for policy in policies
            )
        )
        assert len(results) == 2
        for policy, result in zip(policies, results, strict=True):
            assert result.mtp_dispatch.policy == policy
            assert result.mtp_dispatch.controls == (
                "hard_controls_preserved" if policy == "hard" else "prompt_hint_only"
            )
        calls = fake.mtp_calls
        assert len(calls) == 2, {
            "mixed_policy_requests_coalesced": {
                "arrival_order": policies,
                "dispatch_rows": [len(call[0]) for call in calls],
            }
        }
        by_prompt = {
            str(prompt): sampling
            for prompts, sampling in calls
            for prompt in prompts
        }
        # The hard request keeps its budget; the hint request is relaxed.
        assert by_prompt["prompt-hard"].thinking_hard_token_cap == 8
        assert by_prompt["prompt-hint"].thinking_hard_token_cap is None
        assert by_prompt["prompt-hint"].thinking_close_token_ids == ()

    asyncio.run(run())


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('change', [
    dict(thinking_hard_token_cap=None, thinking_close_token_ids=()),
    dict(thinking_hard_token_cap=2),
    dict(thinking_close_token_ids=(8,)),
    dict(thinking_soft_close_window=1),
    dict(json_object_close_forcing=True),
], ids=['absent', 'cap', 'close', 'window', 'json'])
def test_same_policy_keeps_distinct_enforcement_per_prompt(change, reverse):
    async def run():
        fake = SpeculativeMTPFakeLLM()
        batcher = _batcher(fake)
        rows = [('base', _budgeted()), ('other', _budgeted(**change))]
        if reverse:
            rows.reverse()
        results = await asyncio.gather(*(
            batcher.submit((prompt,), params, route='speculative_mtp', intent=EXPLICIT,
                           thinking_policy='hard', include_batch_metadata=True)
            for prompt, params in rows
        ))
        actual = {p: params for prompts, params in fake.mtp_calls for p in prompts}
        for (prompt, expected), result in zip(rows, results, strict=True):
            sent = actual[prompt]
            assert sent.thinking_hard_token_cap == expected.thinking_hard_token_cap
            assert sent.thinking_close_token_ids == expected.thinking_close_token_ids
            assert sent.thinking_soft_close_window == expected.thinking_soft_close_window
            assert sent.json_object_close_forcing == expected.json_object_close_forcing
            assert result.mtp_dispatch.controls == (
                'not_applicable' if expected.thinking_hard_token_cap is None else 'hard_controls_preserved'
            )

    asyncio.run(run())


def test_same_policy_requests_still_coalesce() -> None:
    """The key change must not split a genuinely compatible group."""

    async def run() -> None:
        fake = SpeculativeMTPFakeLLM()
        batcher = _batcher(fake)
        await asyncio.gather(
            *(
                batcher.submit(
                    (f"prompt-{index}",),
                    _budgeted(),
                    route="speculative_mtp", intent=EXPLICIT,
                    thinking_policy="hard",
                )
                for index in range(2)
            )
        )
        assert len(fake.mtp_calls) == 1, {
            "compatible_requests_stopped_coalescing": {
                "dispatch_rows": [len(call[0]) for call in fake.mtp_calls]
            }
        }
        assert len(fake.mtp_calls[0][0]) == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    "policy,expected_cap",
    [("hint", None), ("hard", 8)],
)
def test_streaming_mtp_applies_the_same_policy_as_blocking(
    policy: str, expected_cap: int | None
) -> None:
    """SSE must not disagree with the blocking path about the budget."""

    async def run() -> None:
        fake = SpeculativeMTPFakeLLM()
        batcher = _batcher(fake)
        chunks = [
            chunk
            async for chunk in batcher.stream(
                ("prompt",),
                _budgeted(),
                route="speculative_mtp", intent=EXPLICIT,
                thinking_policy=policy,
            )
        ]
        assert chunks
        samplings = _mtp_samplings(fake)
        assert len(samplings) == 1, "the stream must take the MTP route"
        assert samplings[0].thinking_hard_token_cap == expected_cap
        if policy == "hint":
            assert samplings[0].thinking_close_token_ids == ()

    asyncio.run(run())


@pytest.mark.parametrize(
    "policy,expected_cap",
    [("hint", None), ("hard", 8)],
)
def test_blocking_and_streaming_agree_on_the_budget(
    policy: str, expected_cap: int | None
) -> None:
    """One policy, both transports, one answer about enforcement."""

    async def run() -> None:
        blocking = SpeculativeMTPFakeLLM()
        await _batcher(blocking).submit(
            ("prompt",),
            _budgeted(),
            route="speculative_mtp", intent=EXPLICIT,
            thinking_policy=policy,
        )
        streaming = SpeculativeMTPFakeLLM()
        async for _ in _batcher(streaming).stream(
            ("prompt",),
            _budgeted(),
            route="speculative_mtp", intent=EXPLICIT,
            thinking_policy=policy,
        ):
            pass
        blocking_cap = _mtp_samplings(blocking)[0].thinking_hard_token_cap
        streaming_cap = _mtp_samplings(streaming)[0].thinking_hard_token_cap
        assert blocking_cap == streaming_cap == expected_cap

    asyncio.run(run())
