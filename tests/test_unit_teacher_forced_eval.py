from __future__ import annotations

import math
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hipengine import SamplingParams
from hipengine.benchmark.teacher_forced_eval import (
    evaluate_teacher_forced,
    score_teacher_forced_output,
)
from hipengine.generation import FinishDetails, GenerationOutput, TokenLogprob
from hipengine.server import ServerConfig, create_app


class EvalFakeLLM:
    def __init__(self, outputs: list[GenerationOutput]) -> None:
        self.outputs = list(outputs)
        self.calls: list[tuple[tuple[Any, ...], SamplingParams]] = []

    def generate_detailed(self, prompts: Any, sampling_params: SamplingParams) -> list[GenerationOutput]:
        self.calls.append((tuple(prompts), sampling_params))
        if not self.outputs:
            raise AssertionError("no fake eval output left")
        return [self.outputs.pop(0)]

    def count_tokens(self, text: str) -> int:
        return len(str(text).split())


def _output(ids: tuple[int, ...], logprobs: list[TokenLogprob]) -> GenerationOutput:
    return GenerationOutput(
        text="",
        generated_token_ids=ids,
        token_logprobs=tuple(logprobs),
        finish_details=FinishDetails(reason="stop"),
    )


def test_score_and_evaluate_teacher_forced_through_generate_detailed():
    first = _output(
        (11, 12),
        [
            TokenLogprob(11, "a", -0.5, ((11, "a", -0.5), (10, "b", -1.0))),
            TokenLogprob(12, "c", -1.5, ((10, "b", -0.2), (12, "c", -1.5))),
        ],
    )
    second = _output(
        (21,),
        [TokenLogprob(21, "d", -2.0, ((21, "d", -2.0),))],
    )
    fake = EvalFakeLLM([first, second])
    result = evaluate_teacher_forced(
        fake,
        [
            {"id": "p1", "prompt_ids": [1, 2, 3], "gold_ids": [11, 12]},
            {"id": "p2", "prompt_ids": [4], "gold_ids": [21]},
        ],
        top_logprobs=2,
    )
    assert result["kind"] == "hipengine_teacher_forced_eval"
    assert result["summary"]["items"] == 2
    assert result["summary"]["gold_tokens"] == 3
    assert result["summary"]["nll_mean"] == pytest.approx((0.5 + 1.5 + 2.0) / 3)
    assert result["summary"]["perplexity"] == pytest.approx(math.exp(4.0 / 3.0))
    assert result["summary"]["top1_matches"] == 2
    assert result["summary"]["top1_agreement"] == pytest.approx(2 / 3)
    assert result["summary"]["finite"] is True
    assert result["items"][0]["per_token_nll"] == pytest.approx([0.5, 1.5])
    assert result["items"][0]["top1_matches"] == 1
    assert result["items"][1]["top1_agreement"] == 1.0

    assert len(fake.calls) == 2
    prompts, sampling = fake.calls[0]
    assert prompts == ((1, 2, 3),) or prompts == ([1, 2, 3],)
    assert sampling.max_tokens == 2
    assert sampling.temperature == 0.0
    assert sampling.ignore_eos is True
    assert sampling.forced_tokens_pending == (11, 12)
    assert sampling.forced_token_reason == "server_eval"
    assert sampling.logprobs is True
    assert sampling.top_logprobs == 2


def test_score_validation_and_errors():
    good = _output((11,), [TokenLogprob(11, "a", -0.5, ((11, "a", -0.5),))])
    with pytest.raises(ValueError):
        score_teacher_forced_output("", good, [11])
    with pytest.raises(ValueError):
        score_teacher_forced_output("p", good, [])
    with pytest.raises(ValueError):
        score_teacher_forced_output("p", _output((12,), [TokenLogprob(12, "b", -1.0, ((12, "b", -1.0),))]), [11])
    with pytest.raises(ValueError):
        score_teacher_forced_output("p", _output((11,), []), [11])
    with pytest.raises(ValueError):
        score_teacher_forced_output(
            "p", _output((11,), [TokenLogprob(11, "a", float("nan"), ((11, "a", 0.0),))]), [11]
        )
    with pytest.raises(ValueError):
        evaluate_teacher_forced(EvalFakeLLM([]), [])
    with pytest.raises(ValueError):
        evaluate_teacher_forced(
            EvalFakeLLM([]),
            [
                {"id": "x", "prompt_ids": [1], "gold_ids": [2]},
                {"id": "x", "prompt_ids": [3], "gold_ids": [4]},
            ],
        )
    with pytest.raises(ValueError):
        evaluate_teacher_forced(EvalFakeLLM([]), [{"id": "x", "prompt_ids": [1], "gold_ids": [-1]}])


def test_server_eval_endpoint_uses_live_engine_and_reports_errors():
    fake = EvalFakeLLM(
        [
            _output(
                (11, 12),
                [
                    TokenLogprob(11, "a", -0.25, ((11, "a", -0.25),)),
                    TokenLogprob(12, "b", -0.75, ((10, "x", -0.1), (12, "b", -0.75))),
                ],
            )
        ]
    )
    client = TestClient(
        create_app(
            ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False),
            llm=fake,
        )
    )
    response = client.post(
        "/v1/hipengine/eval",
        json={
            "items": [{"id": "p1", "prompt_ids": [1, 2], "gold_ids": [11, 12]}],
            "top_logprobs": 1,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["object"] == "hipengine.eval"
    assert payload["model"] == "fake-model"
    assert payload["summary"]["nll_mean"] == pytest.approx(0.5)
    assert payload["summary"]["top1_agreement"] == pytest.approx(0.5)
    assert payload["items"][0]["id"] == "p1"
    assert fake.calls[0][1].forced_tokens_pending == (11, 12)

    invalid = client.post(
        "/v1/hipengine/eval",
        json={"items": [{"id": "p1", "prompt_ids": [], "gold_ids": [1]}]},
    )
    assert invalid.status_code == 422

    mismatch = EvalFakeLLM([_output((99,), [TokenLogprob(99, "x", -0.1, ((99, "x", -0.1),))])])
    mismatch_client = TestClient(
        create_app(
            ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False),
            llm=mismatch,
        )
    )
    failed = mismatch_client.post(
        "/v1/hipengine/eval",
        json={"items": [{"id": "p1", "prompt_ids": [1], "gold_ids": [11]}]},
    )
    assert failed.status_code == 400
    assert "invalid_eval_request" in failed.text
