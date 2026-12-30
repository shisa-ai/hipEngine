from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hipengine import SamplingParams
from hipengine.chat.reasoning import ReasoningControlSpec
from hipengine.generation import FinishDetails, GenerationOutput, GenerationStreamChunk
from hipengine.server import ServerConfig, create_app
from hipengine.server.__main__ import build_parser


class _SpeculativeFakeLLM:
    supports_speculative = True

    def __init__(self) -> None:
        self.ar_calls: list[tuple[tuple[str, ...], SamplingParams]] = []
        self.speculative_calls: list[tuple[tuple[str, ...], SamplingParams]] = []
        self.stream_calls: list[tuple[str, SamplingParams]] = []
        self.speculative_stream_calls: list[tuple[str, SamplingParams]] = []
        self.prepare_calls = 0
        self.max_sequence_length: int | None = None

    @property
    def speculative_capabilities(self) -> dict[str, Any]:
        return {
            "provider": "dflash",
            "policy": "explicit_only",
            "default_enabled": False,
            "streaming_compatible": True,
            "candidate_budget": 4,
            "exactness_mode": "target_corrected_greedy",
            "processed_target_verification": False,
            "target": {"model": "target", "sha256": "a" * 64},
            "drafter": {
                "model": "drafter",
                "revision": "revision",
                "sha256": "b" * 64,
            },
            "fallback_reason": "d4_full_suite_speedup_0p9469x_below_1p10",
            "performance_claim": False,
            "economics_evidence": "benchmarks/results/laguna-d4.json",
        }

    def prepare(
        self,
        *,
        max_sequence_length: int | None = None,
        sampling_params: SamplingParams,
    ) -> int:
        del sampling_params
        self.prepare_calls += 1
        self.max_sequence_length = 4096 if max_sequence_length is None else int(max_sequence_length)
        return self.max_sequence_length

    def generate_detailed(
        self,
        prompts,
        sampling_params: SamplingParams,
    ) -> list[GenerationOutput]:
        rows = tuple(str(prompt) for prompt in prompts)
        self.ar_calls.append((rows, sampling_params))
        return [
            GenerationOutput(
                text=f"ar:{prompt}",
                finish_details=FinishDetails(reason="length", length_limit=sampling_params.max_tokens),
            )
            for prompt in rows
        ]

    def generate_speculative_detailed(
        self,
        prompts,
        sampling_params: SamplingParams,
    ) -> list[GenerationOutput]:
        rows = tuple(str(prompt) for prompt in prompts)
        self.speculative_calls.append((rows, sampling_params))
        return [
            GenerationOutput(
                text=f"spec:{prompt}",
                finish_details=FinishDetails(reason="length", length_limit=sampling_params.max_tokens),
                generated_token_ids=(10, 11),
            )
            for prompt in rows
        ]

    def stream_detailed(self, prompt: str, sampling_params: SamplingParams):
        self.stream_calls.append((str(prompt), sampling_params))
        yield GenerationStreamChunk(
            text=f"ar:{prompt}",
            finish_details=FinishDetails(reason="length", length_limit=sampling_params.max_tokens),
        )

    def stream_speculative_detailed(
        self,
        prompt: str,
        sampling_params: SamplingParams,
    ):
        self.speculative_stream_calls.append((str(prompt), sampling_params))
        yield GenerationStreamChunk(text="spec:", generated_token_ids=(10,))
        yield GenerationStreamChunk(
            text=str(prompt),
            finish_details=FinishDetails(reason="length", length_limit=sampling_params.max_tokens),
            generated_token_ids=(10, 11),
        )

    def render_chat_prompt(self, messages, **kwargs) -> str:
        del kwargs
        return "chat:" + "|".join(
            str(
                message.get("content", "")
                if isinstance(message, dict)
                else getattr(message, "content", "")
            )
            for message in messages
        )

    def count_tokens(self, text: str) -> int:
        return max(1, len(str(text).split()))


def _config(**overrides: Any) -> ServerConfig:
    values: dict[str, Any] = {
        "model": "fake-path",
        "served_model_name": "fake-model",
        "eager_load": False,
        "startup_chat_smoke": False,
        "startup_scratch_probe": False,
        "speculative_provider": "dflash",
        "draft_model": "/models/drafter",
        "speculative_candidate_budget": 4,
    }
    values.update(overrides)
    return ServerConfig(**values)


def _sse_payloads(text: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in text.splitlines()
        if line.startswith("data: {")
    ]


def test_server_config_requires_complete_explicit_provider_owner() -> None:
    # A draft model alone is accepted here: the engine resolves its provider
    # from the model plugin at load and refuses a plugin that declares none.
    config = ServerConfig(model="target", draft_model="drafter")
    assert config.speculative_provider is None
    assert config.draft_model == "drafter"
    with pytest.raises(ValueError, match="speculative_provider requires draft_model"):
        ServerConfig(model="target", speculative_provider="dflash")
    with pytest.raises(ValueError, match="speculative_candidate_budget"):
        ServerConfig(
            model="target",
            speculative_provider="dflash",
            draft_model="drafter",
            speculative_candidate_budget=0,
        )


def test_capabilities_report_truthful_generic_speculative_provider() -> None:
    fake = _SpeculativeFakeLLM()
    client = TestClient(create_app(_config(), llm=fake))

    capability = client.get("/v1/hipengine/capabilities").json()["sampling"]["speculative"]

    assert capability["serving_route"] is True
    assert capability["request_field"] == "speculative"
    assert capability["configured_provider"] == "dflash"
    assert capability["policy"] == "explicit_only"
    assert capability["default_enabled"] is False
    assert capability["streaming_compatible"] is True
    assert capability["candidate_budget"] == 4
    assert capability["exactness_mode"] == "target_corrected_greedy"
    assert capability["processed_target_verification"] is False
    assert capability["target"]["sha256"] == "a" * 64
    assert capability["drafter"]["sha256"] == "b" * 64
    assert capability["fallback_reason"] == "d4_full_suite_speedup_0p9469x_below_1p10"
    assert capability["performance_claim"] is False
    models = client.get("/v1/models").json()
    assert models["data"][0]["hipengine"]["capabilities"]["speculative"] is True


def test_completion_default_stays_ar_and_explicit_request_routes_provider() -> None:
    fake = _SpeculativeFakeLLM()
    client = TestClient(create_app(_config(), llm=fake))

    default = client.post(
        "/v1/completions",
        json={"model": "fake-model", "prompt": "one", "max_tokens": 2},
    )
    explicit = client.post(
        "/v1/completions",
        json={
            "model": "fake-model",
            "prompt": "two",
            "max_tokens": 2,
            "speculative": {
                "enabled": True,
                "provider": "dflash",
                "candidate_budget": 4,
            },
        },
    )

    assert default.status_code == 200
    assert default.json()["choices"][0]["text"] == "ar:one"
    assert explicit.status_code == 200
    assert explicit.json()["choices"][0]["text"] == "spec:two"
    assert len(fake.ar_calls) == 1
    assert len(fake.speculative_calls) == 1
    assert explicit.json()["hipengine"]["generation_shape"]["route"] == "speculative"
    assert explicit.json()["hipengine"]["generation_shape"]["route_cap"] == {
        "scope": "queue_requests",
        "value": 1,
        "applied": True,
    }


def test_chat_streaming_explicit_request_uses_provider_stream() -> None:
    fake = _SpeculativeFakeLLM()
    client = TestClient(create_app(_config(), llm=fake))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2,
            "stream": True,
            "enable_thinking": False,
            "speculative": True,
        },
    )

    assert response.status_code == 200
    payloads = _sse_payloads(response.text)
    content = "".join(
        str(payload["choices"][0]["delta"].get("content", ""))
        for payload in payloads
        if payload.get("choices")
    )
    assert content == "spec:chat:hello"
    assert len(fake.speculative_stream_calls) == 1
    assert fake.stream_calls == []
    assert "data: [DONE]" in response.text


@pytest.mark.parametrize(
    ("request_update", "expected_blocker"),
    [
        ({"temperature": 0.2}, "temperature"),
        ({"temperature": 0.2, "top_p": 0.9}, "top_p"),
        ({"temperature": 0.2, "top_k": 2}, "top_k"),
        ({"temperature": 0.2, "min_p": 0.1}, "min_p"),
        ({"logit_bias": {"10": 1.0}}, "logit_bias"),
        ({"ignore_eos": True}, "ignore_eos"),
        ({"eos_token_id": 2}, "eos_token_id"),
        ({"logprobs": 1}, "logprobs"),
        ({"n": 2}, "c"),
    ],
)
def test_explicit_provider_rejects_unsupported_request_before_prepare(
    request_update: dict[str, Any],
    expected_blocker: str,
) -> None:
    fake = _SpeculativeFakeLLM()
    client = TestClient(create_app(_config(), llm=fake))
    request = {
        "model": "fake-model",
        "prompt": "one",
        "max_tokens": 2,
        "speculative": True,
    }
    request.update(request_update)

    response = client.post("/v1/completions", json=request)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "unsupported_parameter"
    assert error["param"] == "speculative"
    assert expected_blocker in error["hipengine"]["speculative"]["blockers"]
    assert fake.prepare_calls == 0
    assert fake.ar_calls == []
    assert fake.speculative_calls == []


def test_filters_that_cannot_change_a_greedy_token_do_not_block_the_provider() -> None:
    """Clients send these by default; at temperature 0 the best token always survives them."""

    fake = _SpeculativeFakeLLM()
    response = TestClient(create_app(_config(), llm=fake)).post("/v1/completions", json={
        "model": "fake-model", "prompt": "one", "max_tokens": 2, "speculative": True,
        "temperature": 0.0, "top_p": 0.9, "top_k": 2, "min_p": 0.1,
    })
    assert response.status_code == 200
    assert len(fake.speculative_calls) == 1 and fake.ar_calls == []


def test_chat_provider_rejects_sampling_before_target_prepare() -> None:
    fake = _SpeculativeFakeLLM()
    client = TestClient(create_app(_config(), llm=fake))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2,
            "temperature": 0.2,
            "enable_thinking": False,
            "speculative": True,
        },
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == "speculative"
    assert "temperature" in error["hipengine"]["speculative"]["blockers"]
    assert fake.prepare_calls == 0
    assert fake.ar_calls == []
    assert fake.speculative_calls == []


def test_explicit_provider_rejects_mismatch_budget_and_mtp_conflict() -> None:
    fake = _SpeculativeFakeLLM()
    client = TestClient(create_app(_config(), llm=fake))
    base = {"model": "fake-model", "prompt": "one", "max_tokens": 2}

    wrong_provider = client.post(
        "/v1/completions",
        json={**base, "speculative": {"provider": "other"}},
    )
    wrong_budget = client.post(
        "/v1/completions",
        json={**base, "speculative": {"candidate_budget": 2}},
    )
    conflict = client.post(
        "/v1/completions",
        json={**base, "speculative": True, "speculative_mtp": True},
    )

    assert wrong_provider.status_code == 400
    assert wrong_provider.json()["error"]["param"] == "speculative"
    assert wrong_budget.status_code == 400
    assert wrong_budget.json()["error"]["param"] == "speculative"
    assert conflict.status_code == 400
    assert conflict.json()["error"]["param"] == "speculative"
    assert fake.prepare_calls == 0


def test_lazy_server_forwards_speculative_owner_to_llm(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    fake = _SpeculativeFakeLLM()

    def build_llm(model: str, **kwargs: Any):
        captured["model"] = model
        captured.update(kwargs)
        return fake

    monkeypatch.setattr("hipengine.server.api.LLM", build_llm)
    client = TestClient(
        create_app(_config(execution_profile="strict"), llm=None)
    )

    response = client.post(
        "/v1/completions",
        json={"model": "fake-model", "prompt": "one", "max_tokens": 1},
    )

    assert response.status_code == 200
    assert captured["execution_profile"] == "strict"
    assert captured["speculative_provider"] == "dflash"
    assert captured["draft_model"] == "/models/drafter"
    assert captured["speculative_candidate_budget"] == 4


def test_server_cli_omits_candidate_budget_without_flag_or_env(monkeypatch) -> None:
    """An omitted budget reaches the engine as omitted, not as a constant."""

    monkeypatch.delenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET", raising=False)

    args = build_parser().parse_args(["--model", "target"])

    assert args.speculative_candidate_budget is None


def test_server_cli_reads_canonical_candidate_budget_env(monkeypatch) -> None:
    """The canonical name remains the omitted-flag default."""

    monkeypatch.delenv("HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET", raising=False)
    monkeypatch.setenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", "2")

    args = build_parser().parse_args(["--model", "target"])

    assert args.speculative_candidate_budget == 2


def test_server_cli_rejects_an_unusable_candidate_budget(monkeypatch, capsys) -> None:
    """A zero depth is rejected loudly instead of silently rewritten."""

    monkeypatch.delenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET", raising=False)
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["--model", "target", "--speculative-candidate-budget", "0"]
        )

    monkeypatch.setenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", "0")
    parser = build_parser()  # env is not read until the flag is known omitted
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--model", "target"])
    assert excinfo.value.code == 2
    assert "value must be >= 1" in capsys.readouterr().err


def test_server_cli_rejects_the_removed_candidate_budget_alias(
    monkeypatch, capsys
) -> None:
    """The removed generator-local name is an error, alone or with the canonical name."""

    monkeypatch.delenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", raising=False)
    monkeypatch.setenv("HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET", "3")
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--model", "target"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET has been removed" in err
    assert "HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET=3" in err

    monkeypatch.setenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", "3")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--model", "target"])
    assert "has been removed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "env",
    [
        {"HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET": "not-an-int"},
        {"HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET": "not-an-int"},
        {
            "HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET": "2",
            "HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET": "3",
        },
    ],
    ids=("malformed-canonical", "removed-alias", "canonical-with-removed-alias"),
)
def test_server_cli_explicit_budget_bypasses_unusable_env(monkeypatch, env) -> None:
    """An explicit CLI depth wins over an unusable env, as the constructor does."""

    monkeypatch.delenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", raising=False)
    monkeypatch.delenv("HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    args = build_parser().parse_args(
        ["--model", "target", "--speculative-candidate-budget", "2"]
    )

    assert args.speculative_candidate_budget == 2


def test_capabilities_report_resolved_candidate_budget() -> None:
    """Operators see the requested and resolved depth plus its source."""

    fake = _SpeculativeFakeLLM()
    fake.speculative_candidate_budget_resolution = {
        "requested_candidate_budget": None,
        "candidate_budget": 4,
        "candidate_budget_source": "provider_default",
    }
    client = TestClient(create_app(_config(speculative_candidate_budget=None), llm=fake))

    capability = client.get("/v1/hipengine/capabilities").json()["sampling"]["speculative"]

    assert capability["candidate_budget"] == 4
    assert capability["candidate_budget_resolution"] == {
        "requested": None,
        "resolved": 4,
        "source": "provider_default",
    }


def test_capabilities_report_an_unresolved_candidate_budget() -> None:
    """Without capability data the server says so instead of inventing a depth."""

    fake = _SpeculativeFakeLLM()
    config = _config(
        speculative_candidate_budget=None,
        speculative_provider=None,
        draft_model=None,
    )
    client = TestClient(create_app(config, llm=fake))

    capability = client.get("/v1/hipengine/capabilities").json()["sampling"]["speculative"]

    assert capability["candidate_budget"] is None
    assert capability["candidate_budget_resolution"] == {
        "requested": None,
        "resolved": None,
        "source": "unresolved",
    }


def test_capabilities_report_an_explicit_candidate_budget() -> None:
    """A pinned depth is reported as pinned, never rewritten."""

    fake = _SpeculativeFakeLLM()
    client = TestClient(create_app(_config(speculative_candidate_budget=7), llm=fake))

    capability = client.get("/v1/hipengine/capabilities").json()["sampling"]["speculative"]

    assert capability["candidate_budget"] == 7
    assert capability["candidate_budget_resolution"] == {
        "requested": 7,
        "resolved": 7,
        "source": "explicit",
    }


def test_server_cli_accepts_speculative_provider_owner(monkeypatch) -> None:
    monkeypatch.setenv("HIPENGINE_SPECULATIVE_PROVIDER", "dflash")
    monkeypatch.setenv("HIPENGINE_DRAFT_MODEL", "/models/env-drafter")
    monkeypatch.setenv("HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET", "4")
    monkeypatch.delenv("HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET", raising=False)

    env_args = build_parser().parse_args(["--model", "target"])
    cli_args = build_parser().parse_args(
        [
            "--model",
            "target",
            "--speculative-provider",
            "other",
            "--draft-model",
            "/models/cli-drafter",
            "--speculative-candidate-budget",
            "7",
        ]
    )

    assert env_args.speculative_provider == "dflash"
    assert env_args.draft_model == "/models/env-drafter"
    assert env_args.speculative_candidate_budget == 4
    assert cli_args.speculative_provider == "other"
    assert cli_args.draft_model == "/models/cli-drafter"
    assert cli_args.speculative_candidate_budget == 7


def _int8_resident(fake: _SpeculativeFakeLLM) -> _SpeculativeFakeLLM:
    """Mark the fake engine as an INT8-qualified, INT8-resident generator."""

    fake._text_generator = SimpleNamespace(
        kv_capability_provenance={
            "schema_version": 1,
            "status": "qualified",
            "runtime_action": "admit",
            "promotion_eligible": True,
            "diagnostic_override": False,
            "requested": {"kv_storage": "int8_per_token_head"},
            "effective_kv_storage": "int8_per_token_head",
            "artifact": {"sha256": "a" * 64, "content_verified": True},
            "evidence": {"quality_artifact": "benchmarks/results/fake.json"},
            "reason": "qualified fixture",
        }
    )
    return fake


@pytest.mark.parametrize("kv_storage", ["bf16", "auto"])
def test_bf16_kv_admits_generic_speculation_with_fp32_scale_metadata(
    kv_storage: str,
) -> None:
    """The normal server CLI defaults (--kv-scale-dtype fp32) must not reject BF16 KV."""

    fake = _SpeculativeFakeLLM()
    client = TestClient(
        create_app(
            _config(kv_storage=kv_storage, kv_scale_dtype="fp32"),
            llm=fake,
        )
    )

    response = client.post(
        "/v1/completions",
        json={"model": "fake-model", "prompt": "two", "max_tokens": 2, "speculative": True},
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["text"] == "spec:two"
    assert response.json()["hipengine"]["generation_shape"]["route"] == "speculative"
    assert len(fake.speculative_calls) == 1
    assert fake.speculative_calls[0][1].kv_scale_dtype == "fp32"
    assert fake.ar_calls == []


def test_chat_bf16_kv_admits_generic_speculation_with_fp32_scale_metadata() -> None:
    fake = _SpeculativeFakeLLM()
    client = TestClient(
        create_app(
            _config(kv_storage="bf16", kv_scale_dtype="fp32"),
            llm=fake,
        )
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2,
            "enable_thinking": False,
            "speculative": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "spec:chat:hello"
    assert len(fake.speculative_calls) == 1


def test_int8_resident_kv_still_rejects_fp32_scale_metadata() -> None:
    fake = _int8_resident(_SpeculativeFakeLLM())
    client = TestClient(
        create_app(
            _config(kv_storage="int8_per_token_head", kv_scale_dtype="fp32"),
            llm=fake,
        )
    )

    response = client.post(
        "/v1/completions",
        json={"model": "fake-model", "prompt": "two", "max_tokens": 2, "speculative": True},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "unsupported_parameter"
    speculative = error["hipengine"]["speculative"]
    assert "kv_scale_dtype" in speculative["blockers"]
    assert speculative["compatibility_guard"] == "raw_greedy_bf16_c1"
    assert fake.prepare_calls == 0
    assert fake.speculative_calls == []


def test_effective_int8_resident_kv_rejects_generic_speculation_with_valid_scales() -> None:
    """The BF16-only route must reject a resident INT8 engine, not its spelling.

    ``--kv-storage auto`` plus a qualified INT8 engine leaves the request
    spelling at ``auto`` with valid fp16/per_token_head scales. Neither is an
    admission argument for a route that only runs on BF16 KV.
    """

    fake = _int8_resident(_SpeculativeFakeLLM())
    client = TestClient(
        create_app(
            _config(kv_storage="auto", kv_scale_dtype="fp16"),
            llm=fake,
        )
    )

    response = client.post(
        "/v1/completions",
        json={"model": "fake-model", "prompt": "two", "max_tokens": 2, "speculative": True},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "unsupported_parameter"
    speculative = error["hipengine"]["speculative"]
    assert "kv_storage" in speculative["blockers"]
    assert "kv_scale_dtype" not in speculative["blockers"]
    assert speculative["compatibility_guard"] == "raw_greedy_bf16_c1"
    assert fake.prepare_calls == 0
    assert fake.speculative_calls == []


@pytest.mark.parametrize("always_reasons", [False, True])
def test_startup_warms_the_configured_provider(always_reasons) -> None:
    fake = _SpeculativeFakeLLM()
    if always_reasons:
        fake.reasoning_control_spec = ReasoningControlSpec(
            native_levels=("low", "high"), supports_off=False, default_level="high")
    fake.generate = lambda prompts, sampling: ["warm" for _ in prompts]
    config = _config(eager_load=True, startup_chat_smoke=True)
    with TestClient(create_app(config, llm=fake)) as client:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            checks = client.get("/ready").json()["startup"]["checks"]
            if checks["mtp_smoke"]["status"] != "pending" and checks["chat_smoke"]["status"] != "pending":
                break
            time.sleep(0.01)
    assert checks["mtp_smoke"]["status"] == "passed"
    assert checks["mtp_smoke"]["route"] == "speculative"
    ((_, sampling),) = fake.speculative_calls
    assert sampling.max_tokens == 8
    assert not sampling.thinking_close_token_ids


class _ProcessedFakeLLM(_SpeculativeFakeLLM):
    @property
    def speculative_capabilities(self) -> dict[str, Any]:
        return {
            **super().speculative_capabilities,
            "processed_target_verification": True,
            "supported_sampling_fields": ["temperature", "top_p", "seed", "logprobs"],
        }


def test_processed_provider_accepts_only_its_declared_sampling_controls() -> None:
    fake = _ProcessedFakeLLM()
    client = TestClient(create_app(_config(), llm=fake))
    body = {"model": "fake-model", "prompt": "two", "max_tokens": 2, "speculative": True}

    sampled = client.post("/v1/completions", json={**body, "temperature": 0.7, "top_p": 0.9, "seed": 3})
    refused = client.post("/v1/completions", json={**body, "presence_penalty": 0.5})

    assert sampled.status_code == 200
    ((_, sampling),) = fake.speculative_calls
    assert (sampling.temperature, sampling.top_p, sampling.seed) == (0.7, 0.9, 3)
    assert refused.status_code == 400
    assert refused.json()["error"]["hipengine"]["speculative"]["blockers"] == ["presence_penalty"]
