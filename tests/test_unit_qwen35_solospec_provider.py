"""Unit tests for the explicit SoloSpec speculative text provider."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine.generation.qwen35_gguf_solospec import (
    QWEN35_SOLOSPEC_EXECUTION_PATH,
    Qwen35SoloSpecTextProvider,
    make_qwen35_solospec_text_provider,
)
from hipengine.generation.registry import GenerationRequest
from hipengine.speculative.registry import (
    SpeculativeProviderConfig,
    SpeculativeProviderKey,
    register_builtin_speculative_providers,
    resolve_speculative_provider,
    resolve_speculative_provider_candidate_budget,
)


class _FakeLoraState:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def _request(**overrides):
    values = dict(
        prompts=((1, 2),),
        max_tokens=2,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=True,
    )
    values.update(overrides)
    return GenerationRequest(**values)


def test_solospec_provider_registration_and_capabilities() -> None:
    register_builtin_speculative_providers()
    key = SpeculativeProviderKey(
        provider="solospec",
        target_model="qwen3_5_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    )
    assert resolve_speculative_provider(
        provider="solospec",
        target_model="qwen3_5_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    ) is make_qwen35_solospec_text_provider
    assert resolve_speculative_provider_candidate_budget(
        "solospec",
        target_model="qwen3_5_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    ) == 8

    target = SimpleNamespace(tokenizer=SimpleNamespace())
    provider = Qwen35SoloSpecTextProvider(
        target,
        SpeculativeProviderConfig(
            provider="solospec", draft_model="unused", candidate_budget=32
        ),
    )
    capabilities = provider.capabilities()
    assert capabilities == {
        "provider": "solospec",
        "attachment_mode": "independent",
        "supported_modes": ["verify_chain"],
        "tree_supported": False,
        "transaction_mode": "target_state_rows",
        "resource_ownership": (
            "request-private uploaded LoRA state + target-owned pooled session"
        ),
        "policy": "explicit_attach",
        "streaming_compatible": True,
        "candidate_budget": 32,
        "block_width": 32,
        "max_verifier_rows": 32,
        "exactness_mode": "target_corrected_greedy",
        "execution_path": QWEN35_SOLOSPEC_EXECUTION_PATH,
        "sampling": "greedy_only",
    }
    assert capabilities["provider"] == key.provider
    with pytest.raises(ValueError, match="at least 2"):
        Qwen35SoloSpecTextProvider(
            target,
            SpeculativeProviderConfig(
                provider="solospec", draft_model="unused", candidate_budget=1
            ),
        )


def test_solospec_provider_borrows_target_session_and_reuses_lora_state(
    monkeypatch,
) -> None:
    calls = []
    runner = object()
    lora = _FakeLoraState()
    session = SimpleNamespace(
        runtime=object(),
    )

    @contextmanager
    def scope(**kwargs):
        calls.append(("scope", kwargs))
        try:
            yield session, len([c for c in calls if c[0] == "scope"]) > 1
        finally:
            calls.append(("release", session))

    target = SimpleNamespace(
        model_path="unused.gguf",
        backend="hip_gfx1151",
        target_arch=None,
        _prepared_max_sequence_length=256,
        _prepare_kv_policy=lambda req: calls.append(("kv", req)),
        _get_shared_runner=lambda: runner,
        _resident_session_scope=scope,
        tokenize=lambda text: (1, 2),
        tokenizer=SimpleNamespace(
            eos_token_id=99,
            stop_token_ids=(),
            token_to_id={"<|fim_pad|>": 248063},
            decode=lambda ids, **kw: "".join(map(str, ids)),
            tokenize=lambda text: (1, 2),
        ),
    )
    monkeypatch.setattr(
        "hipengine.runtime.qwen35_gguf_solospec.load_solospec_lora_state",
        lambda session, *, adapter, max_rows: (
            calls.append(("lora", adapter, max_rows)), lora)[1],
    )
    fake_adapter = object()
    monkeypatch.setattr(
        "hipengine.loading.solospec.load_solospec_adapter",
        lambda path: (calls.append(("adapter", path)), fake_adapter)[1],
    )

    def cycle(*args, **kwargs):
        assert args[0] is session
        assert args[1] is lora
        calls.append(("cycle", kwargs))
        yield dict(
            output_ids=[7, 8],
            elapsed_s=1.0,
            draft_forwards=1,
            finished=True,
            mean_acceptance=0.5,
            graph_verify_cycles=0,
            diagnostics=dict(
                accepted_draft_tokens=4, proposed_draft_tokens=7,
                draft_s=0.2, verify_s=0.7, commit_s=0.05,
            ),
            finish_reason="length",
            eos_token_id=None,
        )

    monkeypatch.setattr(
        "hipengine.speculative.solospec_cycle.iter_solospec_cycle", cycle
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("provider constructed an unowned target session")

    monkeypatch.setattr(
        "hipengine.runtime.qwen35_gguf_runner.Qwen35GGUFResidentSession",
        forbidden,
    )
    provider = Qwen35SoloSpecTextProvider(
        target,
        SpeculativeProviderConfig(
            provider="solospec", draft_model="unused", candidate_budget=8
        ),
    )
    for reused in (False, True):
        output = provider.generate_detailed(_request())[0]
        assert output.generated_token_ids == (7, 8)
        assert output.telemetry.decode_state.execution_path == QWEN35_SOLOSPEC_EXECUTION_PATH
        assert output.telemetry.diagnostics["target_session_reused"] is reused
        assert output.telemetry.diagnostics["graph_verify_cycles"] == 0
        assert output.telemetry.diagnostics["accepted_draft_tokens"] == 4
        assert output.telemetry.diagnostics["proposed_draft_tokens"] == 7
        assert output.telemetry.diagnostics["draft_s"] == 0.2
        assert output.telemetry.diagnostics["verify_s"] == 0.7
        assert output.telemetry.diagnostics["commit_s"] == 0.05

    scopes = [call[1] for call in calls if call[0] == "scope"]
    assert all(value["shared_runner"] is runner for value in scopes)
    assert all(value["pool_name"] == "solospec_target" for value in scopes)
    assert all(value["max_sequence_length"] == 256 for value in scopes)
    assert len([c for c in calls if c[0] == "release"]) == 2
    assert len([c for c in calls if c[0] == "kv"]) == 2
    assert [c for c in calls if c[0] == "adapter"] == [("adapter", Path("unused").resolve())]
    assert [c for c in calls if c[0] == "lora"] == [("lora", fake_adapter, 8)]
    cycle_kwargs = [call[1] for call in calls if call[0] == "cycle"]
    assert len(cycle_kwargs) == 2
    for kwargs in cycle_kwargs:
        assert kwargs["width"] == 8
        assert kwargs["mask_token_id"] == 248063
        assert kwargs["max_new_tokens"] == 2
        assert kwargs["ignore_eos"] is True

    stream = list(provider.stream_detailed(_request()))
    assert len(stream) >= 1
    assert "".join(chunk.text for chunk in stream) == "78"
    assert stream[-1].generated_token_ids == (7, 8)
    assert stream[-1].finish_details is not None

    provider.close()
    assert lora.closed == 1


def test_solospec_provider_rejects_sampling_and_missing_mask(monkeypatch) -> None:
    target = SimpleNamespace(
        model_path="unused.gguf",
        backend="hip_gfx1151",
        target_arch=None,
        _prepared_max_sequence_length=64,
        _prepare_kv_policy=lambda req: None,
        tokenizer=SimpleNamespace(token_to_id={}, encode=lambda text, **kw: (1, 2)),
        tokenize=lambda text: (1, 2),
    )
    provider = Qwen35SoloSpecTextProvider(
        target,
        SpeculativeProviderConfig(
            provider="solospec", draft_model="unused", candidate_budget=4
        ),
    )
    with pytest.raises(NotImplementedError, match="greedy"):
        provider.generate_detailed(_request(temperature=0.5))
    with pytest.raises(ValueError, match="<\\|fim_pad\\|>"):
        provider._resolve_mask_token_id()

    provider._loaded = True
    provider._adapter = object()
    provider._mask_token_id = 248063
    with pytest.raises(NotImplementedError, match="grammar-constrained"):
        provider._prepare_request(_request(grammar=object()))
    with pytest.raises(NotImplementedError, match="logprobs"):
        provider._prepare_request(_request(logprobs=True))
    with pytest.raises(ValueError, match="one prompt"):
        provider._prepare_request(_request(prompts=((1,), (2,))))
