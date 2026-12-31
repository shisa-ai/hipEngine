from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import hipengine.generation.qwen35_paro as qwen35
from hipengine.dispatch import NativeBatchWidthProfile, SlotMove
from hipengine.generation import (
    GenerationCancellationToken,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    GenerationRequest,
    GenerationStreamChunk,
    PreparedPromptInput,
    SubmitPollTextGenerator,
    TokenLogprob,
)
from hipengine.generation.sampling import select_token
from hipengine.kvcache import resolve_kv_policy
from hipengine.runtime.qwen35_paro_runner import (
    Qwen35ParoAutoregressiveStepResult,
    estimate_qwen35_paro_kv_capacity,
    qwen35_paro_kv_bytes_per_token,
)


def _request(prompts=("hello",), max_tokens=1, *, ignore_eos=False, **overrides) -> GenerationRequest:
    values = {
        "prompts": tuple(prompts),
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": ignore_eos,
    }
    values.update(overrides)
    return GenerationRequest(**values)


def _result(
    token_id: int,
    text: str,
    *,
    logprob: float | None = None,
    top_logprobs: tuple[tuple[int, float], ...] = (),
    forced: bool = False,
    forced_reason: str | None = None,
    forced_tokens_remaining: int = 0,
) -> Qwen35ParoAutoregressiveStepResult:
    return Qwen35ParoAutoregressiveStepResult(
        token_id=token_id,
        token_text=text,
        logit=float(token_id),
        logprob=logprob,
        top_logprobs=top_logprobs,
        forced=forced,
        forced_reason=forced_reason,
        forced_tokens_remaining=forced_tokens_remaining,
    )


def _decode_state(output):
    assert output.telemetry is not None
    return output.telemetry.to_json_dict()["decode_state"]


def test_gfx1151_native_width_profile_is_package_default_with_env_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HIPENGINE_QWEN35_RETAINED_BATCH_DEFAULTS", raising=False)
    monkeypatch.delenv("HIPENGINE_QWEN35_EXPERIMENTAL_NATIVE_BATCH_DECODE", raising=False)
    loaded = object()
    calls: list[dict[str, object]] = []

    def fake_load(_artifact: str, **kwargs):
        calls.append(dict(kwargs))
        return loaded

    monkeypatch.setattr(qwen35, "load_qwen35_paro_native_batch_width_profile", fake_load)
    runner = SimpleNamespace(
        backend="hip_gfx1151",
        target_arch="gfx1151",
        model=Path("/tmp/model"),
    )
    kv_policy = resolve_kv_policy("bf16")

    assert qwen35._native_batch_width_profile_for_runner(runner, kv_policy) is loaded
    assert calls == [
        {
            "backend": "hip_gfx1151",
            "target_arch": "gfx1151",
            "model_path": Path("/tmp/model"),
            "kv_dtype": "bf16",
            "artifact_is_explicit": False,
        }
    ]

    monkeypatch.setenv("HIPENGINE_QWEN35_EXPERIMENTAL_NATIVE_BATCH_DECODE", "0")
    assert qwen35._native_batch_width_profile_for_runner(runner, kv_policy) is None


@pytest.mark.parametrize(
    ("backend", "expected_exact"),
    [
        ("hip_gfx1151", (2, 4, 8)),
        ("hip_gfx1100", (2,)),
    ],
)
def test_native_width_profile_for_runner_derives_backend_domain(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    expected_exact: tuple[int, ...],
) -> None:
    monkeypatch.setenv("HIPENGINE_QWEN35_RETAINED_BATCH_DEFAULTS", "1")
    monkeypatch.setenv("HIPENGINE_QWEN35_EXPERIMENTAL_NATIVE_BATCH_DECODE", "1")
    calls: list[dict[str, object]] = []

    def fake_load(_artifact: str, **kwargs):
        calls.append(dict(kwargs))
        return object()

    monkeypatch.setattr(qwen35, "load_qwen35_paro_native_batch_width_profile", fake_load)
    runner = SimpleNamespace(
        backend=backend,
        target_arch=backend.removeprefix("hip_"),
        model=Path("/tmp/model"),
    )

    assert (
        qwen35._native_batch_width_profile_for_runner(
            runner,
            resolve_kv_policy("bf16"),
            max_native_width=8,
        )
        is not None
    )
    assert calls == [
        {
            "backend": backend,
            "target_arch": backend.removeprefix("hip_"),
            "model_path": Path("/tmp/model"),
            "kv_dtype": "bf16",
            "artifact_is_explicit": False,
            "native_widths": (2, 3, 4, 5, 6, 7, 8),
            "exact_widths": expected_exact,
            "max_native_width": 8,
        }
    ]


def test_paro_resident_prepare_is_idempotent_while_requests_are_registered() -> None:
    owner = qwen35.Qwen35ParoResidentModelRunner.__new__(
        qwen35.Qwen35ParoResidentModelRunner
    )
    owner._closed = False
    owner._rows = {7: object()}
    owner._runner = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=4096)
    )
    owner._session = SimpleNamespace(max_sequence_length=1024)
    owner._session_kv_policy = resolve_kv_policy("bf16")
    owner._session_kv_key = owner._kv_key(owner._session_kv_policy)
    bf16_sampling = SimpleNamespace(
        kv_storage="bf16",
        kv_scale_dtype="fp16",
        kv_scale_granularity="per_token_head",
    )

    assert owner.prepare(
        max_sequence_length=512,
        sampling_params=bf16_sampling,
    ) == 1024

    with pytest.raises(ValueError, match="KV policy cannot change"):
        owner.prepare(
            max_sequence_length=512,
            sampling_params=SimpleNamespace(
                kv_storage="int8_per_token_head",
                kv_scale_dtype="fp16",
                kv_scale_granularity="per_token_head",
            ),
        )


@pytest.mark.parametrize("tokens", ((10,), (10, 11), (10, 11, 12)))
@pytest.mark.parametrize("sample", (False, True))
def test_qwen35_paro_short_prompt_prefill_uses_serial_c1_steps(tokens, sample) -> None:
    calls = []

    class FakeSession:
        config = SimpleNamespace(linear_conv_kernel_dim=4)
        last_prefill_execution = None

        def prefill_native(self, token_ids, *, sample: bool = True):  # pragma: no cover
            raise AssertionError("short prompt must not enter native prefill")

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append((int(token_id), int(position), bool(sample)))
            return _result(100 + position, chr(ord("A") + position)) if sample else None

    session = FakeSession()
    result = qwen35._prefill_prompt(session, tokens, sample=sample)

    final_position = len(tokens) - 1
    expected = _result(100 + final_position, chr(ord("A") + final_position)) if sample else None
    assert result == expected
    assert calls == [
        (token_id, position, bool(sample and position == final_position))
        for position, token_id in enumerate(tokens)
    ]
    assert session.last_prefill_execution == {
        "path": "short_prompt_serial_c1",
        "tokens": len(tokens),
        "full_native": False,
        "native_min_tokens": 4,
    }


@pytest.mark.parametrize("tokens", ((10, 11, 12, 13), (10, 11, 12, 13, 14, 15, 16)))
@pytest.mark.parametrize("sample", (False, True))
def test_qwen35_paro_normal_prompt_prefill_stays_native(tokens, sample) -> None:
    calls = []

    class FakeSession:
        config = SimpleNamespace(linear_conv_kernel_dim=4)

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append((tuple(token_ids), bool(sample)))
            return _result(100, "A")

        def step(self, token_id: int, *, position: int, sample: bool = True):  # pragma: no cover
            raise AssertionError("normal prompt must stay on native prefill")

    result = qwen35._prefill_prompt(FakeSession(), tokens, sample=sample)

    assert result == _result(100, "A")
    assert calls == [(tokens, sample)]


def test_qwen35_paro_row_sampling_state_binds_thinking_budget() -> None:
    request = _request(
        thinking_close_token_ids=(42, 43),
        thinking_hard_token_cap=1,
        thinking_soft_close_window=1,
    )

    state = qwen35.row_sampling_state(request, [1, 2], row_index=0)
    assert state.thinking_budget is not None
    assert state.thinking_budget.close_sequence == (42, 43)
    assert state.thinking_budget.hard_token_cap == 1

    state.observe(10)
    cloned = qwen35._clone_row_sampling_state(state)
    cloned.prepare_for_selection()

    assert cloned.forced_tokens == (42, 43)
    assert cloned.forced_token_reason == "thinking_hard_close"


def test_qwen35_paro_row_sampling_state_binds_request_forced_tokens() -> None:
    request = _request(
        forced_tokens_pending=(77, 78),
        forced_token_reason="tool_choice_required",
    )

    state = qwen35.row_sampling_state(request, [1, 2], row_index=0)

    assert state.forced_tokens == (77, 78)
    assert state.forced_token_reason == "tool_choice_required"


def test_qwen35_paro_row_sampling_state_queues_post_thinking_forced_tokens() -> None:
    request = _request(
        thinking_close_token_ids=(42, 43),
        thinking_hard_token_cap=8,
        post_thinking_forced_tokens_pending=(77, 78),
        post_thinking_forced_token_reason="tool_choice_required",
    )

    state = qwen35.row_sampling_state(request, [1, 2], row_index=0)
    state.observe(42)
    state.observe(43)
    state.prepare_for_selection()

    assert state.forced_tokens == (77, 78)
    assert state.forced_token_reason == "tool_choice_required"
    assert state.post_thinking_forced_tokens_pending.pending_tokens == ()


def test_qwen35_paro_row_sampling_state_repairs_tool_close_suffix() -> None:
    request = _request(
        force_sequence_completion_token_sequences=((70, 71),),
        force_sequence_completion_reason="tool_call_close_repair",
    )

    state = qwen35.row_sampling_state(request, [1, 2], row_index=0)
    state.observe(70)

    assert state.forced_tokens == (71,)
    assert state.forced_token_reason == "tool_call_close_repair"


def test_qwen35_paro_row_sampling_state_queues_json_object_close_suffix() -> None:
    request = _request(json_object_close_forcing=True)
    state = qwen35.row_sampling_state(request, [1, 2], row_index=0)
    tokenizer = SimpleNamespace(encode=lambda text: [71] if text == "}" else [])

    qwen35._queue_json_object_close_if_needed(
        state,
        tokenizer,
        "{",
        remaining_tokens=1,
    )

    assert state.forced_tokens == (71,)
    assert state.forced_token_reason == "json_object_close_forcing"


def test_qwen35_paro_telemetry_reports_post_thinking_forced_queue() -> None:
    request = _request(
        thinking_close_token_ids=(42, 43),
        thinking_hard_token_cap=8,
        post_thinking_forced_tokens_pending=(77, 78),
        post_thinking_forced_token_reason="tool_choice_required",
    )
    state = qwen35.row_sampling_state(request, [1, 2], row_index=0)
    state.observe(99)

    telemetry = qwen35._telemetry_for_tokens(
        [1, 2],
        [99],
        row_index=0,
        sampler_mode="processed_argmax",
        stop_token_sequences=(),
        sampling_state=state,
    )

    decode_state = telemetry.to_json_dict()["decode_state"]
    assert decode_state["phase"] == "think"
    assert decode_state["reasoning_tokens"] == 1
    assert decode_state["post_thinking_forced_tokens_pending"] == [77, 78]
    assert decode_state["post_thinking_forced_token_reason"] == "tool_choice_required"


def test_qwen35_paro_telemetry_reports_sequence_completion_repair() -> None:
    request = _request(
        force_sequence_completion_token_sequences=((70, 71),),
        force_sequence_completion_reason="tool_call_close_repair",
    )
    state = qwen35.row_sampling_state(request, [1, 2], row_index=0)
    state.observe(70)

    telemetry = qwen35._telemetry_for_tokens(
        [1, 2],
        [70],
        row_index=0,
        sampler_mode="processed_argmax",
        stop_token_sequences=(),
        sampling_state=state,
    )

    decode_state = telemetry.to_json_dict()["decode_state"]
    assert decode_state["forced_tokens_pending"] == [71]
    assert decode_state["force_sequence_completion_token_sequences"] == [[70, 71]]
    assert decode_state["force_sequence_completion_reason"] == "tool_call_close_repair"


def test_qwen35_paro_host_sampler_resolves_tokenizer_eos_for_thinking_budget(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(eos_token_id=(99,))

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_host_sampler(self, params, state):
            calls.append(("configure_host_sampler", None if params is None else params.eos_token_id))

        def prefill_native(self, token_ids, *, sample: bool = True):
            return _result(2, "C")

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(
        _request(
            max_tokens=1,
            thinking_close_token_ids=(2,),
            thinking_hard_token_cap=5,
        )
    )

    assert out == ["C"]
    assert calls == [("configure_host_sampler", 99), ("configure_host_sampler", None)]


def test_qwen35_paro_generate_preserves_exact_token_prompt(monkeypatch) -> None:
    calls = []

    class FakeSession:
        config = SimpleNamespace(linear_conv_kernel_dim=1)
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.max_sequence_length = max_sequence_length

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append((tuple(token_ids), bool(sample)))
            return _result(42, "X")

        def close(self):
            pass

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("raw token prompt was retokenized")),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    outputs = generator.generate_detailed(
        _request(prompts=((10, 11, 12, 13),), max_tokens=1, ignore_eos=True)
    )

    assert outputs[0].generated_token_ids == (42,)
    assert calls == [((10, 11, 12, 13), True)]
    assert _decode_state(outputs[0])["prompt_tokens"] == 4


def test_qwen35_paro_sampled_request_forced_token_overrides_logits(monkeypatch) -> None:
    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)
        vocab_size = 3

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.params = None
            self.state = None

        def configure_host_sampler(self, params, state):
            self.params = params
            self.state = state

        def prefill_native(self, token_ids, *, sample: bool = True):
            assert self.params is not None
            assert self.state is not None
            sample_result = select_token(
                np.array([0.0, 10.0, 1.0], dtype=np.float32),
                self.params,
                self.state,
            )
            return _result(
                sample_result.token_id,
                "C",
                forced=sample_result.forced,
                forced_reason=sample_result.forced_reason,
                forced_tokens_remaining=sample_result.forced_tokens_remaining,
            )

        def step(self, token_id: int, *, position: int, sample: bool = True):  # pragma: no cover - max_tokens=1
            raise AssertionError("forced-token fixture should finish after prefill")

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(
        _request(
            max_tokens=1,
            forced_tokens_pending=(2,),
            forced_token_reason="tool_choice_required",
        )
    )

    assert out == ["C"]
    assert generator.last_generation_outputs[0].finish_details is not None
    assert generator.last_generation_outputs[0].finish_details.to_json_dict()["sampler_mode"] == "processed_argmax"
    decode_state = _decode_state(generator.last_generation_outputs[0])
    assert decode_state["active_processors"] == ["forced_tokens_pending"]
    assert decode_state["forced_token_id"] == 2
    assert decode_state["forced_token_reason"] == "tool_choice_required"
    assert decode_state["forced_tokens_remaining"] == 0


def test_qwen35_paro_json_object_close_forcing_goes_through_decode(monkeypatch) -> None:
    class FakeSession:
        tokenizer = SimpleNamespace(
            encode=lambda text: [2] if text == "}" else [],
            token_to_id=lambda token: None,
        )
        vocab_size = 3

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.params = None
            self.state = None

        def configure_host_sampler(self, params, state):
            self.params = params
            self.state = state

        def prefill_native(self, token_ids, *, sample: bool = True):
            assert self.params is not None
            assert self.state is not None
            sample_result = select_token(
                np.array([0.0, 10.0, 1.0], dtype=np.float32),
                self.params,
                self.state,
            )
            assert sample_result.forced is False
            return _result(sample_result.token_id, "{")

        def step(self, token_id: int, *, position: int, sample: bool = True):
            assert self.params is not None
            assert self.state is not None
            sample_result = select_token(
                np.array([9.0, 8.0, 0.0], dtype=np.float32),
                self.params,
                self.state,
            )
            return _result(
                sample_result.token_id,
                "}",
                forced=sample_result.forced,
                forced_reason=sample_result.forced_reason,
                forced_tokens_remaining=sample_result.forced_tokens_remaining,
            )

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, json_object_close_forcing=True))

    assert out == ["{}"]
    decode_state = _decode_state(generator.last_generation_outputs[0])
    assert decode_state["active_processors"] == ["json_object_close_forcing"]
    assert decode_state["forced_token_id"] == 2
    assert decode_state["forced_token_reason"] == "json_object_close_forcing"
    assert decode_state["forced_tokens_remaining"] == 0
    assert decode_state["sampler_mode"] == "processed_argmax"


def test_qwen35_paro_kv_capacity_estimate_reports_int8_max_below_model_context() -> None:
    config = SimpleNamespace(
        layer_types=("linear_attention",) * 30 + ("full_attention",) * 10,
        num_key_value_heads=2,
        head_dim=256,
        max_position_embeddings=262144,
    )
    bytes_per_token = qwen35_paro_kv_bytes_per_token(
        config,
        storage_dtype="int8_per_token_head",
        scale_dtype="fp16",
    )
    estimate = estimate_qwen35_paro_kv_capacity(
        config,
        available_bytes=bytes_per_token * 131072 + 512 * 1024**2,
        requested_context_tokens=8192,
        storage_dtype="int8_per_token_head",
        scale_dtype="fp16",
        reserve_bytes=512 * 1024**2,
    )

    assert bytes_per_token == 10320
    assert 0 < estimate.allocatable_context_tokens < 131072
    assert estimate.requested_context_overhead_bytes > 0
    assert estimate.requested_total_bytes == estimate.requested_kv_bytes + estimate.requested_context_overhead_bytes
    assert estimate.model_max_context_tokens == 262144
    assert estimate.fits_requested is True
    assert estimate.fits_model_max is False


def test_qwen35_paro_tail4_hadamard_kv_capacity_matches_mixed_layout() -> None:
    config = SimpleNamespace(
        layer_types=("linear_attention",) * 30 + ("full_attention",) * 10,
        num_key_value_heads=2,
        head_dim=256,
    )

    bf16_bytes = qwen35_paro_kv_bytes_per_token(config, storage_dtype="bf16")
    mixed_bytes = qwen35_paro_kv_bytes_per_token(
        config,
        storage_dtype="int8_per_token_head",
        scale_dtype="fp16",
        quantized_full_attention_layers=4,
        scale_granularity="hadamard_group32",
    )

    assert bf16_bytes == 20480
    assert mixed_bytes == 16640
    assert mixed_bytes / bf16_bytes == 0.8125


def test_qwen35_paro_prepare_allocates_configured_resident_session(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length, kwargs["kv_policy"].storage_dtype.value))

        def close(self):
            calls.append(("close",))

    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner

    generator.prepare(
        max_sequence_length=131072,
        sampling_params=SimpleNamespace(
            kv_storage="int8_per_token_head",
            kv_scale_dtype="fp16",
            kv_scale_granularity="per_token_head",
        ),
    )

    assert calls == [("init", runner, 131072, "int8_per_token_head")]


def test_qwen35_paro_generator_runs_multi_token_resident_decode_graph(monkeypatch) -> None:
    calls = []

    class FakeGraph:
        def __enter__(self):
            calls.append(("graph_enter",))
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append(("graph_close",))

        def replay(self, steps: int):
            calls.append(("graph_replay", steps))

        def read_generated_token_ids(self, count: int):
            calls.append(("graph_read", count))
            return [101, 102]

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: 999 if token == "<|endoftext|>" else None,
            decode=lambda ids: {101: "B", 102: "C"}[int(ids[0])],
        )

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append(("close",))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def capture_decode_graph(self, *, position, steps_per_replay, max_replay_steps, record_steps):
            calls.append(
                (
                    "capture_decode_graph",
                    position,
                    steps_per_replay,
                    max_replay_steps,
                    record_steps,
                )
            )
            return FakeGraph()

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)

    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner

    out = generator.generate(_request(max_tokens=3))

    assert out == ["ABC"]
    assert generator.last_generation_outputs[0].finish_details is not None
    assert generator.last_generation_outputs[0].finish_details.to_json_dict() == {
        "reason": "length",
        "length_limit": 3,
        "sampler_mode": "greedy_fast",
    }
    assert _decode_state(generator.last_generation_outputs[0]) == {
        "row_index": 0,
        "step_index": 3,
        "prompt_tokens": 2,
        "generated_tokens": 3,
        "phase": "done",
        "continuation_eligible": False,
        "sampler_mode": "greedy_fast",
    }
    assert calls == [
        ("init", runner, 4096),
        ("prefill_native", (10, 11), True),
        ("capture_decode_graph", 2, 1, 2, 2),
        ("graph_enter",),
        ("graph_replay", 2),
        ("graph_read", 2),
        ("graph_close",),
    ]


class _BurstSession:
    """Counts up from the seed token, 100. The recorded steps run only when they are replayed."""

    def __init__(self, end_token=None, after_burst=lambda: None):
        self.tokenizer = SimpleNamespace(eos_token_id=end_token, decode=lambda ids: f"<{int(ids[0])}>")
        self.after_burst, self.bursts, self.closed = after_burst, [], False

    def prefill_native(self, token_ids, *, sample=True):
        return _result(100, "<100>")

    def capture_decode_graph(self, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.closed = True

    def replay(self, steps):
        self.bursts.append(steps)
        self.after_burst()

    def read_generated_token_ids(self, count):
        assert count == sum(self.bursts)
        return [101 + step for step in range(count)]


def _burst_output(monkeypatch, session, *, max_tokens, ignore_eos=False, cancellation_token=None):
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model", weight_index=SimpleNamespace(), model_plugin=SimpleNamespace(),
    )
    monkeypatch.setattr(generator, "_get_session", lambda *args, **kwargs: session)
    return generator._generate_one(
        object(), (10, 11), max_tokens, ignore_eos=ignore_eos, kv_policy=None,
        sampler_mode="greedy_fast", deadline_at=None, cancellation_token=cancellation_token,
    )


@pytest.mark.parametrize("max_tokens", [2, 16, 17, 18, 50])
def test_qwen35_paro_generator_replays_every_token_in_bursts(monkeypatch, max_tokens) -> None:
    session = _BurstSession()
    output = _burst_output(monkeypatch, session, max_tokens=max_tokens, ignore_eos=True)
    assert list(output.generated_token_ids) == list(range(100, 100 + max_tokens))
    assert sum(session.bursts) == max_tokens - 1 and max(session.bursts) <= qwen35._GREEDY_GRAPH_BURST
    assert session.closed


@pytest.mark.parametrize("end_token", [101, 116, 117, 120])
def test_qwen35_paro_generator_stops_replaying_soon_after_the_end_token(monkeypatch, end_token) -> None:
    session = _BurstSession(end_token)
    output = _burst_output(monkeypatch, session, max_tokens=4096)
    assert list(output.generated_token_ids) == list(range(100, end_token + 1))
    assert output.finish_details.reason == "eos"
    assert sum(session.bursts) < end_token - 100 + qwen35._GREEDY_GRAPH_BURST
    assert session.closed


def test_qwen35_paro_generator_can_be_cancelled_between_bursts(monkeypatch) -> None:
    from hipengine.generation.deadline import GenerationCancellationToken, GenerationCancelled

    token = GenerationCancellationToken()
    session = _BurstSession(after_burst=token.cancel)
    with pytest.raises(GenerationCancelled):
        _burst_output(monkeypatch, session, max_tokens=4096, cancellation_token=token)
    assert len(session.bursts) == 1 and session.closed


def test_qwen35_paro_generator_allows_inert_greedy_filters(monkeypatch) -> None:
    calls = []

    class FakeGraph:
        def __enter__(self):
            calls.append(("graph_enter",))
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append(("graph_close",))

        def replay(self, steps: int):
            calls.append(("graph_replay", steps))

        def read_generated_token_ids(self, count: int):
            return [101]

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {101: "B"}[int(ids[0])],
        )

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def capture_decode_graph(self, **kwargs):
            calls.append(("capture_decode_graph", kwargs["position"]))
            return FakeGraph()

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, top_p=0.5, top_k=4, min_p=0.5))

    assert out == ["AB"]
    assert ("graph_replay", 1) in calls



def test_qwen35_paro_generator_uses_host_sampler_for_non_greedy_when_native_sampler_disabled(
    monkeypatch,
) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)
        vocab_size = 128

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_host_sampler(self, params, state):
            calls.append(
                (
                    "configure_host_sampler",
                    None if params is None else params.temperature,
                    None if state is None else state.seed,
                    None if state is None else state.prompt_tokens,
                )
            )

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.setenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", "0")
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, temperature=0.7, seed=5))

    assert out == ["AB"]
    assert generator.last_generation_outputs[0].finish_details is not None
    assert generator.last_generation_outputs[0].finish_details.to_json_dict() == {
        "reason": "length",
        "length_limit": 2,
        "sampler_mode": "host_logits_sample",
    }
    assert _decode_state(generator.last_generation_outputs[0]) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "sampler_fast_path_blockers": ["temperature"],
        "sampler_fallback_reason": "host_sampling_required",
        "sampler_mode": "host_logits_sample",
        "full_vocab_logits_d2h": True,
        "logits_d2h_bytes": 512,
    }
    assert calls[0][0] == "configure_host_sampler"
    assert calls[0][1] == 0.7
    assert calls[0][3] == (10, 11)
    assert ("step", 100, 2, True) in calls
    assert calls[-1] == ("configure_host_sampler", None, None, None)


def test_qwen35_paro_stream_detailed_emits_live_greedy_telemetry(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner

    chunks = list(generator.stream_detailed(_request(max_tokens=2)))

    assert [chunk.text for chunk in chunks] == ["A", "B"]
    assert all(isinstance(chunk, GenerationStreamChunk) for chunk in chunks)
    assert [_decode_state(chunk) for chunk in chunks] == [
        {
            "row_index": 0,
            "step_index": 1,
            "prompt_tokens": 2,
            "generated_tokens": 1,
            "phase": "answer",
            "continuation_eligible": False,
            "sampler_mode": "greedy_fast",
        },
        {
            "row_index": 0,
            "step_index": 2,
            "prompt_tokens": 2,
            "generated_tokens": 2,
            "phase": "answer",
            "continuation_eligible": False,
            "sampler_mode": "greedy_fast",
        },
    ]
    assert [None if chunk.finish_details is None else chunk.finish_details.to_json_dict() for chunk in chunks] == [
        None,
        {"reason": "length", "length_limit": 2, "sampler_mode": "greedy_fast"},
    ]
    assert calls == [
        ("init", runner, 4096),
        ("prefill_native", (10, 11), True),
        ("step", 100, 2, True),
    ]


def test_qwen35_paro_stream_text_wrapper_preserves_plain_chunks(monkeypatch) -> None:
    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def prefill_native(self, token_ids, *, sample: bool = True):
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            return _result(101, "B") if sample else None

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    assert list(generator.stream(_request(max_tokens=2))) == ["A", "B"]


def test_qwen35_paro_stream_detailed_emits_live_sampled_telemetry_with_native_sampler_disabled(
    monkeypatch,
) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_host_sampler(self, params, state):
            calls.append(
                (
                    "configure_host_sampler",
                    None if params is None else params.temperature,
                    None if state is None else state.seed,
                    None if state is None else state.prompt_tokens,
                )
            )

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.setenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", "0")
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    chunks = list(generator.stream_detailed(_request(max_tokens=2, temperature=0.7, seed=5)))

    assert [chunk.text for chunk in chunks] == ["A", "B"]
    assert [_decode_state(chunk) for chunk in chunks] == [
        {
            "row_index": 0,
            "step_index": 1,
            "prompt_tokens": 2,
            "generated_tokens": 1,
            "phase": "answer",
            "continuation_eligible": False,
            "sampler_fast_path_blockers": ["temperature"],
            "sampler_fallback_reason": "host_sampling_required",
            "sampler_mode": "host_logits_sample",
        },
        {
            "row_index": 0,
            "step_index": 2,
            "prompt_tokens": 2,
            "generated_tokens": 2,
            "phase": "answer",
            "continuation_eligible": False,
            "sampler_fast_path_blockers": ["temperature"],
            "sampler_fallback_reason": "host_sampling_required",
            "sampler_mode": "host_logits_sample",
        },
    ]
    assert [None if chunk.finish_details is None else chunk.finish_details.to_json_dict() for chunk in chunks] == [
        None,
        {"reason": "length", "length_limit": 2, "sampler_mode": "host_logits_sample"},
    ]
    assert calls[0][0] == "configure_host_sampler"
    assert calls[0][1] == 0.7
    assert isinstance(calls[0][2], int)
    assert calls[0][3] == (10, 11)
    assert calls[1:] == [
        ("prefill_native", (10, 11), True),
        ("step", 100, 2, True),
        ("configure_host_sampler", None, None, None),
    ]


def test_qwen35_paro_stream_detailed_reports_native_sampler_route(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_native_sampler(self, params, state):
            calls.append(
                (
                    "configure_native_sampler",
                    None if params is None else params.temperature,
                    None if state is None else state.seed,
                    None if state is None else state.prompt_tokens,
                )
            )

        def configure_host_sampler(self, params, state):  # pragma: no cover
            raise AssertionError("supported native stream request should not use host sampler")

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    chunks = list(generator.stream_detailed(_request(max_tokens=2, temperature=0.7, top_k=4, seed=5)))

    assert [chunk.text for chunk in chunks] == ["A", "B"]
    assert [_decode_state(chunk) for chunk in chunks] == [
        {
            "row_index": 0,
            "step_index": 1,
            "prompt_tokens": 2,
            "generated_tokens": 1,
            "phase": "answer",
            "continuation_eligible": False,
            "sampler_fast_path_blockers": ["temperature"],
            "sampler_mode": "gpu_sample",
            "full_vocab_logits_d2h": False,
            "logits_d2h_bytes": 0,
        },
        {
            "row_index": 0,
            "step_index": 2,
            "prompt_tokens": 2,
            "generated_tokens": 2,
            "phase": "answer",
            "continuation_eligible": False,
            "sampler_fast_path_blockers": ["temperature"],
            "sampler_mode": "gpu_sample",
            "full_vocab_logits_d2h": False,
            "logits_d2h_bytes": 0,
        },
    ]
    assert [None if chunk.finish_details is None else chunk.finish_details.to_json_dict() for chunk in chunks] == [
        None,
        {"reason": "length", "length_limit": 2, "sampler_mode": "gpu_sample"},
    ]
    assert calls[0][0] == "configure_native_sampler"
    assert calls[0][1] == 0.7
    assert calls[0][3] == (10, 11)
    assert calls[1:] == [
        ("prefill_native", (10, 11), True),
        ("step", 100, 2, True),
        ("configure_native_sampler", None, None, None),
    ]


def test_qwen35_paro_stream_detailed_emits_live_sampled_logprobs(monkeypatch) -> None:
    monkeypatch.setenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", "0")

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {100: "A", 101: "B", 200: "X"}[int(ids[0])],
        )

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_host_sampler(self, params, state):
            pass

        def prefill_native(self, token_ids, *, sample: bool = True):
            return (
                _result(100, "A", logprob=-0.1, top_logprobs=((100, -0.1), (200, -1.5)))
                if sample
                else None
            )

        def step(self, token_id: int, *, position: int, sample: bool = True):
            return _result(101, "B", logprob=-0.2, top_logprobs=((101, -0.2),)) if sample else None

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    chunks = list(
        generator.stream_detailed(
            _request(max_tokens=2, temperature=0.7, logprobs=True, top_logprobs=2, seed=5)
        )
    )

    assert [chunk.text for chunk in chunks] == ["A", "B"]
    assert chunks[0].token_logprobs == (
        TokenLogprob(
            token_id=100,
            token_text="A",
            logprob=-0.1,
            top_logprobs=((100, "A", -0.1), (200, "X", -1.5)),
        ),
    )
    assert chunks[1].token_logprobs == (
        TokenLogprob(
            token_id=101,
            token_text="B",
            logprob=-0.2,
            top_logprobs=((101, "B", -0.2),),
        ),
    )
    assert [None if chunk.finish_details is None else chunk.finish_details.to_json_dict() for chunk in chunks] == [
        None,
        {"reason": "length", "length_limit": 2, "sampler_mode": "host_logits_sample"},
    ]


def test_qwen35_paro_stream_detailed_reports_thinking_budget_pressure(monkeypatch) -> None:
    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)
        vocab_size = 3

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.params = None
            self.state = None

        def configure_host_sampler(self, params, state):
            self.params = params
            self.state = state

        def prefill_native(self, token_ids, *, sample: bool = True):
            assert self.params is not None
            assert self.state is not None
            sample_result = select_token(
                np.array([0.0, 5.0, 1.0], dtype=np.float32),
                self.params,
                self.state,
            )
            return _result(
                sample_result.token_id,
                "C",
                forced=sample_result.forced,
                forced_reason=sample_result.forced_reason,
                forced_tokens_remaining=sample_result.forced_tokens_remaining,
            )

        def step(self, token_id: int, *, position: int, sample: bool = True):  # pragma: no cover - max_tokens=1
            raise AssertionError("hard-close stream fixture should finish after prefill")

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    chunks = list(
        generator.stream_detailed(
            _request(
                max_tokens=1,
                thinking_close_token_ids=(2,),
                thinking_hard_token_cap=0,
            )
        )
    )

    assert [chunk.text for chunk in chunks] == ["C"]
    assert _decode_state(chunks[0]) == {
        "row_index": 0,
        "step_index": 1,
        "prompt_tokens": 2,
        "generated_tokens": 1,
        "phase": "answer",
        "continuation_eligible": False,
        "reasoning_tokens": 1,
        "active_processors": ["thinking_budget"],
        "sampler_fast_path_blockers": ["thinking_budget"],
        "sampler_fallback_reason": "processed_logits_required",
        "forced_token_id": 2,
        "forced_token_reason": "thinking_hard_close",
        "forced_tokens_remaining": 0,
        "budget_pressure": "hard_close",
        "sampler_mode": "processed_argmax",
        "full_vocab_logits_d2h": True,
        "logits_d2h_bytes": 12,
    }


def test_qwen35_paro_generator_checks_deadline_after_prefill(monkeypatch) -> None:
    calls = []

    def check_deadline(value, **kwargs) -> None:
        calls.append(("deadline", None if value is None else getattr(value, "deadline_at", value)))
        if ("prefill_native", (10, 11), True) in calls:
            raise GenerationDeadlineExceeded(deadline_at=getattr(value, "deadline_at", value))

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def capture_decode_graph(self, **kwargs):  # pragma: no cover - deadline should stop first
            calls.append(("capture_decode_graph", kwargs))
            raise AssertionError("deadline should stop before graph replay")

    monkeypatch.setattr(qwen35, "raise_if_generation_deadline_expired", check_deadline)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    with pytest.raises(GenerationDeadlineExceeded):
        generator.generate(_request(max_tokens=2, deadline_at=123.0))

    assert ("prefill_native", (10, 11), True) in calls
    assert not any(call[0] == "capture_decode_graph" for call in calls)


def test_qwen35_paro_generator_checks_cancellation_after_prefill(monkeypatch) -> None:
    calls = []
    token = GenerationCancellationToken()

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            token.cancel()
            return _result(100, "A") if sample else None

        def capture_decode_graph(self, **kwargs):  # pragma: no cover - cancellation should stop first
            calls.append(("capture_decode_graph", kwargs))
            raise AssertionError("cancellation should stop before graph replay")

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    with pytest.raises(GenerationCancelled) as raised:
        generator.generate(_request(max_tokens=2, cancellation_token=token))

    assert raised.value.finish_details.to_json_dict() == {"reason": "cancelled", "cancelled": True}
    assert ("prefill_native", (10, 11), True) in calls
    assert not any(call[0] == "capture_decode_graph" for call in calls)


def test_qwen35_paro_finish_details_report_forced_thinking_close(monkeypatch) -> None:
    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.params = None
            self.state = None

        def configure_host_sampler(self, params, state):
            self.params = params
            self.state = state

        def prefill_native(self, token_ids, *, sample: bool = True):
            assert self.params is not None
            assert self.state is not None
            sample_result = select_token(
                np.array([0.0, 5.0, 1.0], dtype=np.float32),
                self.params,
                self.state,
            )
            return _result(
                sample_result.token_id,
                "C",
                forced=sample_result.forced,
                forced_reason=sample_result.forced_reason,
                forced_tokens_remaining=sample_result.forced_tokens_remaining,
            )

        def step(self, token_id: int, *, position: int, sample: bool = True):  # pragma: no cover - max_tokens=1
            raise AssertionError("hard-close fixture should finish after prefill")

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(
        _request(
            max_tokens=1,
            thinking_close_token_ids=(2,),
            thinking_hard_token_cap=0,
        )
    )

    assert out == ["C"]
    assert generator.last_generation_outputs[0].finish_details is not None
    assert generator.last_generation_outputs[0].finish_details.to_json_dict() == {
        "reason": "thinking_budget_exhausted",
        "length_limit": 1,
        "forced_close": True,
        "reasoning_tokens": 1,
        "budget_pressure": "hard_close",
        "sampler_mode": "processed_argmax",
        "phase": "answer",
    }
    decode_state = _decode_state(generator.last_generation_outputs[0])
    assert decode_state["phase"] == "answer"
    assert decode_state["reasoning_tokens"] == 1
    assert decode_state["forced_token_id"] == 2
    assert decode_state["forced_token_reason"] == "thinking_hard_close"
    assert decode_state["forced_tokens_remaining"] == 0
    assert decode_state["budget_pressure"] == "hard_close"


def test_qwen35_paro_generator_default_routes_supported_c1_request_to_native_sampler(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_native_sampler(self, params, state):
            calls.append(
                (
                    "configure_native_sampler",
                    None if params is None else params.temperature,
                    None if state is None else state.seed,
                    None if state is None else state.prompt_tokens,
                )
            )

        def configure_host_sampler(self, params, state):  # pragma: no cover - this path must not be used
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, temperature=0.7, top_k=4, seed=5))

    assert out == ["AB"]
    assert calls[0][0] == "configure_native_sampler"
    assert calls[0][1] == 0.7
    assert calls[0][3] == (10, 11)
    assert not any(call[0] == "configure_host_sampler" for call in calls)
    assert ("step", 100, 2, True) in calls
    assert calls[-1] == ("configure_native_sampler", None, None, None)
    assert _decode_state(generator.last_generation_outputs[0]) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "sampler_fast_path_blockers": ["temperature"],
        "sampler_mode": "gpu_sample",
        "full_vocab_logits_d2h": False,
        "logits_d2h_bytes": 0,
    }


def test_qwen35_paro_native_default_routes_bounded_top_logprobs_to_native_sampler(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {100: "A", 101: "B"}.get(int(ids[0]), ""),
        )

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_native_sampler(self, params, state):
            calls.append(
                (
                    "configure_native_sampler",
                    None if params is None else params.top_k,
                    None if params is None else params.top_logprobs,
                    None if state is None else state.prompt_tokens,
                )
            )

        def configure_host_sampler(self, params, state):  # pragma: no cover - this path must not be used
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A", logprob=-0.1, top_logprobs=((100, -0.1),)) if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B", logprob=-0.2, top_logprobs=((101, -0.2),)) if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, temperature=0.7, top_k=4, top_logprobs=1, seed=5))

    assert out == ["AB"]
    assert calls[0] == ("configure_native_sampler", 4, 1, (10, 11))
    assert not any(call[0] == "configure_host_sampler" for call in calls)
    assert calls[-1] == ("configure_native_sampler", None, None, None)
    output = generator.last_generation_outputs[0]
    assert [token.top_logprobs for token in output.token_logprobs] == [
        ((100, "A", -0.1),),
        ((101, "B", -0.2),),
    ]
    assert _decode_state(output) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "sampler_fast_path_blockers": ["temperature", "top_logprobs"],
        "sampler_mode": "gpu_sample",
        "full_vocab_logits_d2h": False,
        "logits_d2h_bytes": 0,
    }


def test_qwen35_paro_native_default_routes_suppress_and_min_tokens_to_native_sampler(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_native_sampler(self, params, state):
            calls.append(
                (
                    "configure_native_sampler",
                    None if params is None else params.suppress_token_ids,
                    None if params is None else params.min_tokens,
                    None if params is None else params.eos_token_id,
                    None if state is None else state.prompt_tokens,
                )
            )

        def configure_host_sampler(self, params, state):  # pragma: no cover - this path must not be used
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(
        _request(max_tokens=2, temperature=0.7, top_k=4, suppress_token_ids=(3,), min_tokens=2, eos_token_id=2, seed=5)
    )

    assert out == ["AB"]
    assert calls[0] == ("configure_native_sampler", (3,), 2, 2, (10, 11))
    assert not any(call[0] == "configure_host_sampler" for call in calls)
    assert calls[-1] == ("configure_native_sampler", None, None, None, None)
    assert _decode_state(generator.last_generation_outputs[0]) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "active_processors": ["suppress_token_ids", "min_tokens"],
        "sampler_fast_path_blockers": ["temperature", "suppress_token_ids", "min_tokens"],
        "sampler_mode": "gpu_sample",
        "full_vocab_logits_d2h": False,
        "logits_d2h_bytes": 0,
    }


def test_qwen35_paro_native_default_routes_bounded_top_k_probability_filters_to_native_sampler(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_native_sampler(self, params, state):
            calls.append(
                (
                    "configure_native_sampler",
                    None if params is None else params.top_k,
                    None if params is None else params.top_p,
                    None if params is None else params.min_p,
                    None if state is None else state.prompt_tokens,
                )
            )

        def configure_host_sampler(self, params, state):  # pragma: no cover - this path must not be used
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, temperature=0.7, top_k=4, top_p=0.9, min_p=0.05, seed=5))

    assert out == ["AB"]
    assert calls[0] == ("configure_native_sampler", 4, 0.9, 0.05, (10, 11))
    assert not any(call[0] == "configure_host_sampler" for call in calls)
    assert calls[-1] == ("configure_native_sampler", None, None, None, None)
    assert _decode_state(generator.last_generation_outputs[0]) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "sampler_fast_path_blockers": ["temperature"],
        "sampler_mode": "gpu_sample",
        "full_vocab_logits_d2h": False,
        "logits_d2h_bytes": 0,
    }


def test_qwen35_paro_native_sampler_honors_stop_sequence_after_selection(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_native_sampler(self, params, state):
            calls.append(("configure_native_sampler", None if params is None else params.temperature))

        def configure_host_sampler(self, params, state):  # pragma: no cover - this path must not be used
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(
        _request(
            max_tokens=3,
            temperature=0.7,
            top_k=4,
            seed=5,
            stop_token_sequences=((100, 101),),
        )
    )

    assert out == [""]
    assert calls[0] == ("configure_native_sampler", 0.7)
    assert not any(call[0] == "configure_host_sampler" for call in calls)
    assert ("step", 100, 2, True) in calls
    assert calls[-1] == ("configure_native_sampler", None)
    output = generator.last_generation_outputs[0]
    assert output.finish_details is not None
    assert output.finish_details.to_json_dict() == {
        "reason": "stop",
        "stop_sequence": [100, 101],
        "sampler_mode": "gpu_sample",
    }
    assert _decode_state(output) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "stop_suffix_state": {"matched_sequence": [100, 101]},
        "active_processors": ["stop_token_sequences"],
        "sampler_fast_path_blockers": ["temperature", "stop_token_sequences"],
        "sampler_mode": "gpu_sample",
        "full_vocab_logits_d2h": False,
        "logits_d2h_bytes": 0,
    }


def test_qwen35_paro_native_default_routes_full_vocab_top_logprobs_to_native_sampler(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {100: "A", 101: "B"}.get(int(ids[0]), ""),
        )

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_native_sampler(self, params, state):
            calls.append(
                (
                    "configure_native_sampler",
                    None if params is None else params.temperature,
                    None if params is None else params.top_logprobs,
                    None if state is None else state.prompt_tokens,
                )
            )

        def configure_host_sampler(self, params, state):  # pragma: no cover - this path must not be used
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A", logprob=-0.1, top_logprobs=((100, -0.1),)) if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B", logprob=-0.2, top_logprobs=((101, -0.2),)) if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, temperature=0.7, top_logprobs=1, seed=5))

    assert out == ["AB"]
    assert calls[0] == ("configure_native_sampler", 0.7, 1, (10, 11))
    assert not any(call[0] == "configure_host_sampler" for call in calls)
    assert calls[-1] == ("configure_native_sampler", None, None, None)
    output = generator.last_generation_outputs[0]
    assert [token.top_logprobs for token in output.token_logprobs] == [
        ((100, "A", -0.1),),
        ((101, "B", -0.2),),
    ]
    assert _decode_state(generator.last_generation_outputs[0]) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "sampler_fast_path_blockers": ["temperature", "top_logprobs"],
        "sampler_mode": "gpu_sample",
        "full_vocab_logits_d2h": False,
        "logits_d2h_bytes": 0,
    }


def test_qwen35_paro_native_default_stream_reports_unsupported_top_k_fallback(monkeypatch) -> None:
    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)
        vocab_size = 128

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_host_sampler(self, params, state):
            pass

        def configure_native_sampler(self, params, state):  # pragma: no cover - unsupported request must not use native
            raise AssertionError("unsupported native stream request should use host sampler")

        def prefill_native(self, token_ids, *, sample: bool = True):
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            return _result(101, "B") if sample else None

    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    chunks = list(generator.stream_detailed(_request(max_tokens=2, temperature=0.7, top_k=65, seed=5)))

    assert [chunk.text for chunk in chunks] == ["A", "B"]
    assert _decode_state(chunks[-1]) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "answer",
        "continuation_eligible": False,
        "sampler_fast_path_blockers": ["temperature"],
        "sampler_fallback_reason": "native_gpu_unsupported_request",
        "sampler_mode": "host_logits_sample",
        "full_vocab_logits_d2h": True,
        "logits_d2h_bytes": 512,
    }



def test_qwen35_paro_host_sampler_stops_on_stop_token_id(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_host_sampler(self, params, state):
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=2, stop_token_ids=(100,)))

    assert out == [""]
    assert generator.last_generation_outputs[0].finish_details is not None
    assert generator.last_generation_outputs[0].finish_details.to_json_dict() == {
        "reason": "stop",
        "stop_sequence": [100],
        "sampler_mode": "processed_argmax",
    }
    assert not any(call[0] == "step" for call in calls)



def test_qwen35_paro_host_sampler_stops_on_multi_token_stop_sequence(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def configure_host_sampler(self, params, state):
            calls.append(("configure_host_sampler", params is None))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            calls.append(("step", token_id, position, sample))
            return _result(101, "B") if sample else None

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=3, stop_token_sequences=((100, 101),)))

    assert out == [""]
    assert generator.last_generation_outputs[0].finish_details is not None
    assert generator.last_generation_outputs[0].finish_details.to_json_dict() == {
        "reason": "stop",
        "stop_sequence": [100, 101],
        "sampler_mode": "processed_argmax",
    }
    assert _decode_state(generator.last_generation_outputs[0]) == {
        "row_index": 0,
        "step_index": 2,
        "prompt_tokens": 2,
        "generated_tokens": 2,
        "phase": "done",
        "continuation_eligible": False,
        "stop_suffix_state": {"matched_sequence": [100, 101]},
        "active_processors": ["stop_token_sequences"],
        "sampler_fast_path_blockers": ["stop_token_sequences"],
        "sampler_fallback_reason": "processed_logits_required",
        "sampler_mode": "processed_argmax",
    }
    assert len([call for call in calls if call[0] == "step"]) == 1



def test_qwen35_paro_generator_uses_scheduler_packed_prefill_for_prompt_batch(monkeypatch) -> None:
    calls = []
    token_rows = {"alpha": [10, 11], "beta": [20]}

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)
        block_size = 256

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(
                (
                    "init",
                    runner,
                    max_sequence_length,
                    kwargs.get("max_batch_size"),
                    kwargs["kv_policy"].storage_dtype.value,
                )
            )
            self.max_sequence_length = max_sequence_length
            self.max_batch_size = kwargs.get("max_batch_size", 1)

        def prefill_native_packed(self, slab, *, sample: bool = True):
            calls.append(
                (
                    "prefill_native_packed",
                    slab.request_ids,
                    slab.token_rows,
                    slab.physical_slot_ids,
                    sample,
                )
            )
            return tuple(
                _result(100 + request_id, {0: "A", 1: "B"}[request_id])
                for request_id in slab.request_ids
            )

        def step_batch_serial(self, token_ids, *, positions, slots, sample: bool = True):
            calls.append(
                ("step_batch_serial", tuple(token_ids), tuple(positions), tuple(slots), sample)
            )
            return (_result(200, "C"), _result(201, "D"))

        def batch_execution_metadata(
            self, *, scheduler_owned: bool = False, native_decode: bool = False
        ):
            calls.append(("batch_execution_metadata", scheduler_owned, native_decode))
            return SimpleNamespace(
                native_compact_prefill=True,
                native_caware_decode=False,
                throughput_claim_eligible=False,
            )

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner

    out = generator._generate_batch(
        runner,
        ("alpha", "beta"),
        2,
        ignore_eos=False,
        kv_policy=qwen35.resolve_kv_policy(
            "auto",
            scale_dtype="fp16",
            scale_granularity="per_token_head",
        ),
        sampler_mode="greedy_fast",
        deadline_at=None,
        cancellation_token=None,
    )
    generator.last_generation_outputs = tuple(out)

    assert [output.text for output in out] == ["AC", "BD"]
    assert calls == [
        ("init", runner, 4096, 2, "bf16"),
        ("prefill_native_packed", (0, 1), ((10, 11), (20,)), (0, 1), True),
        ("step_batch_serial", (100, 101), (2, 1), (0, 1), True),
        ("batch_execution_metadata", True, False),
    ]
    batch_generation = generator.last_batch_generation
    assert batch_generation is not None
    scheduler_chunks = batch_generation["scheduler_token_chunks"]
    assert batch_generation["batch_id"].startswith("paro-decode-")
    assert {
        key: value
        for key, value in batch_generation.items()
        if key not in {"batch_id", "scheduler_token_chunks"}
    } == {
        "path": "scheduler_native_packed_prefill_serial_decode",
        "group_rows": 2,
        "timing_scope": "batch",
        "timing_owner": True,
        "batch_size": 2,
        "request_ids": [0, 1],
        "prompt_lengths": [2, 1],
        "packed_prefill_slabs": [
            {
                "request_ids": [0, 1],
                "slot_ids": [0, 1],
                "rows": 3,
                "request_count": 2,
                "block_count": 1,
            }
        ],
        "decode_steps": 1,
        "native_decode_steps": 0,
        "native_decode_group_calls": 0,
        "serial_decode_row_calls": 2,
        "partitioned_decode_steps": 0,
        "decode_partition_histogram": {"serial:2": 1},
        "native_width_profile": None,
        "serial_decode_fallback": True,
        "native_compact_prefill": True,
        "native_caware_decode": False,
        "throughput_claim_eligible": False,
        "batch_execution": None,
    }
    assert [
        (chunk["request_id"], chunk["token_index"], chunk["token_id"], chunk["finished"], chunk["chunk"]["text"])
        for chunk in scheduler_chunks
    ] == [
        (0, 0, 100, False, "A"),
        (0, 1, 200, True, "C"),
        (1, 0, 101, False, "B"),
        (1, 1, 201, True, "D"),
    ]
    assert scheduler_chunks[0]["chunk"]["telemetry"]["decode_state"] == {
        "row_index": 0,
        "step_index": 1,
        "prompt_tokens": 2,
        "generated_tokens": 1,
        "phase": "answer",
        "continuation_eligible": False,
        "request_id": "0",
        "sampler_mode": "greedy_fast",
        "execution_path": "scheduler_native_packed_prefill_serial_decode",
        "native_compact_prefill": True,
        "native_caware_decode": False,
        "serial_decode_fallback": True,
    }
    assert scheduler_chunks[1]["chunk"]["finish_details"] == {
        "reason": "length",
        "length_limit": 2,
        "sampler_mode": "greedy_fast",
    }
    assert [_decode_state(output)["row_index"] for output in generator.last_generation_outputs] == [0, 1]
    assert [_decode_state(output)["request_id"] for output in generator.last_generation_outputs] == ["0", "1"]
    assert [_decode_state(output)["prompt_tokens"] for output in generator.last_generation_outputs] == [2, 1]
    assert [_decode_state(output)["sampler_mode"] for output in generator.last_generation_outputs] == [
        "greedy_fast",
        "greedy_fast",
    ]
    assert [_decode_state(output)["execution_path"] for output in generator.last_generation_outputs] == [
        "scheduler_native_packed_prefill_serial_decode",
        "scheduler_native_packed_prefill_serial_decode",
    ]
    assert [_decode_state(output)["native_compact_prefill"] for output in generator.last_generation_outputs] == [
        True,
        True,
    ]
    assert [_decode_state(output)["native_caware_decode"] for output in generator.last_generation_outputs] == [
        False,
        False,
    ]
    assert [_decode_state(output)["serial_decode_fallback"] for output in generator.last_generation_outputs] == [
        True,
        True,
    ]
    telemetry = [output.telemetry for output in generator.last_generation_outputs]
    assert all(item is not None for item in telemetry)
    assert [item.timing_scope for item in telemetry if item is not None] == ["batch", "batch"]
    assert len({item.batch_id for item in telemetry if item is not None}) == 1
    assert [item.group_rows for item in telemetry if item is not None] == [2, 2]
    assert [item.timing_owner for item in telemetry if item is not None] == [True, False]
    owned_timing = [item for item in telemetry if item is not None and item.timing_owner]
    assert len(owned_timing) == 1
    assert sum(float(item.timing["batch_decode_ms"]) for item in owned_timing if item.timing) == float(
        telemetry[0].timing["batch_decode_ms"]
    )
    assert batch_generation["batch_id"] == telemetry[0].batch_id


def test_qwen35_paro_generator_uses_exact_hybrid_c2_without_native_profile(monkeypatch) -> None:
    calls = []
    token_rows = {"alpha": [10, 11], "beta": [20]}

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)
        block_size = 256

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.max_sequence_length = max_sequence_length
            self.max_batch_size = kwargs["max_batch_size"]

        def prefill_native_packed(self, slab, *, sample: bool = True):
            calls.append(("packed_prefill", slab.request_ids, slab.physical_slot_ids))
            return (_result(100, "A"), _result(101, "B"))

        def step_batch_native(
            self,
            token_ids,
            *,
            positions,
            slots,
            sample: bool = True,
            exact_hybrid: bool = False,
        ):
            calls.append(
                (
                    "decode",
                    tuple(token_ids),
                    tuple(positions),
                    tuple(slots),
                    bool(exact_hybrid),
                )
            )
            return (_result(200, "C"), _result(201, "D"))

        def step_batch_serial(self, *args, **kwargs):
            raise AssertionError("exact c2 hybrid must not enter the serial bridge")

        def batch_execution_metadata(self, *, scheduler_owned: bool = False, native_decode: bool = False):
            return SimpleNamespace(
                native_compact_prefill=True,
                native_caware_decode=False,
                throughput_claim_eligible=False,
                to_json_dict=lambda: {
                    "path": "scheduler_exact_hybrid_c2",
                    "exact_hybrid_c2": True,
                    "native_compact_prefill": True,
                    "native_caware_decode": False,
                    "throughput_claim_eligible": False,
                },
            )

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    monkeypatch.setattr(
        qwen35, "_native_batch_width_profile_for_runner", lambda runner, kv_policy, **kwargs: None
    )
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = SimpleNamespace(target_arch="gfx1151")

    out = generator.generate(_request(prompts=("alpha", "beta"), max_tokens=2, ignore_eos=True))

    assert out == ["AC", "BD"]
    assert calls == [
        ("packed_prefill", (0, 1), (0, 1)),
        ("decode", (100, 101), (2, 1), (0, 1), True),
    ]
    assert generator.last_batch_generation["path"] == "scheduler_native_packed_prefill_exact_hybrid_decode"
    assert generator.last_batch_generation["exact_hybrid_c2"] is True
    assert generator.last_batch_generation["serial_decode_fallback"] is False
    assert generator.last_batch_generation["native_compact_prefill"] is True
    assert generator.last_batch_generation["native_caware_decode"] is False
    assert generator.last_batch_generation["throughput_claim_eligible"] is False


def test_qwen35_paro_exact_hybrid_route_is_scoped_to_validated_architecture() -> None:
    kv_policy = SimpleNamespace(storage_dtype=SimpleNamespace(value="bf16"))
    common = {
        "model_path": Path("/tmp/model"),
        "prompts": ((10, 11), (20, 21)),
        "max_tokens": 8,
        "kv_policy": kv_policy,
    }

    assert qwen35._exact_hybrid_c2_route_blockers(**common, target_arch="gfx1151") == ()
    assert qwen35._exact_hybrid_c2_route_blockers(**common, target_arch="gfx1100") == (
        "exact PARO c2 hybrid is currently certified only on gfx1151",
    )


def test_qwen35_paro_generator_partitions_unsupported_native_width(monkeypatch) -> None:
    calls = []
    token_rows = {"alpha": [10], "beta": [20], "gamma": [30]}
    profile = NativeBatchWidthProfile(
        source_artifact="benchmarks/results/gfx1151-paro-shapes.json",
        native_step_ms=((2, 20.0),),
        serial_row_step_ms=15.0,
    )

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {202: "F"}.get(int(ids[0]), "?"),
        )
        block_size = 256

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.max_batch_size = kwargs.get("max_batch_size", 1)

        def reset(self):
            return None

        def close(self):
            return None

        def native_batch_width_profile(self):
            return profile

        def prefill_native_packed(self, slab, *, sample: bool = True):
            return tuple(
                _result(100 + row[0] // 10 - 1, chr(ord("A") + row[0] // 10 - 1))
                for row in slab.token_rows
            )

        def step_batch_native(self, token_ids, *, positions, slots, sample: bool = True):
            calls.append(("native", tuple(token_ids), tuple(positions), tuple(slots)))
            return tuple(_result(200 + token_id - 100, chr(ord("D") + token_id - 100)) for token_id in token_ids)

        def step_batch_serial(self, token_ids, *, positions, slots, sample: bool = True):
            calls.append(("serial", tuple(token_ids), tuple(positions), tuple(slots)))
            return tuple(_result(200 + token_id - 100, chr(ord("D") + token_id - 100)) for token_id in token_ids)

        def prefill_native(self, prompt_ids, *, sample: bool = True):
            calls.append(("true_c1_prefill", tuple(prompt_ids)))
            return _result(102, "C")

        def capture_decode_graph(self, *, position, steps_per_replay, max_replay_steps, record_steps):
            class FakeGraph:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return None

                def replay(self, steps):
                    calls.append(("true_c1_graph", position, steps))

                def read_generated_token_ids(self, steps):
                    return [202] * steps

            return FakeGraph()

        def batch_execution_metadata(self, *, scheduler_owned: bool = False, native_decode: bool = False):
            return SimpleNamespace(
                native_compact_prefill=True,
                native_caware_decode=native_decode,
                throughput_claim_eligible=False,
            )

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    monkeypatch.setattr(
        qwen35, "_native_batch_width_profile_for_runner", lambda runner, kv_policy, **kwargs: profile
    )
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(prompts=("alpha", "beta", "gamma"), max_tokens=2, ignore_eos=True))

    assert out == ["AD", "BE", "CF"]
    assert calls == [
        ("native", (100, 101), (1, 1), (0, 1)),
        ("true_c1_prefill", (30,)),
        ("true_c1_graph", 1, 1),
    ]
    assert generator.last_batch_generation["path"] == "scheduler_isolated_width_groups"
    assert generator.last_batch_generation["group_widths"] == [2, 1]
    assert generator.last_batch_generation["group_modes"] == ["native", "serial"]


def test_qwen35_paro_generator_caps_c9_diagnostic_profile_to_serial_groups(monkeypatch) -> None:
    session_widths = []
    prefill_widths = []
    decode_calls = []
    prompts = tuple(f"prompt-{index}" for index in range(9))
    token_rows = {prompt: [10 + index] for index, prompt in enumerate(prompts)}
    profile = NativeBatchWidthProfile(
        source_artifact="benchmarks/results/gfx1151-paro-shapes.json",
        native_step_ms=(),
        serial_row_step_ms=15.0,
        min_position=1,
        max_position=128,
        blockers=("diagnostic artifact is not an accepted performance claim",),
    )

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: "B" if int(ids[0]) == 200 else "?",
        )
        block_size = 256

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.max_sequence_length = max_sequence_length
            self.max_batch_size = kwargs.get("max_batch_size", 1)
            session_widths.append(self.max_batch_size)

        def reset(self):
            return None

        def close(self):
            return None

        def native_batch_width_profile(self):
            return profile

        def prefill_native(self, prompt_ids, *, sample: bool = True):
            prefill_widths.append(1)
            return _result(100, "A")

        def capture_decode_graph(self, *, position, steps_per_replay, max_replay_steps, record_steps):
            class FakeGraph:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return None

                def replay(self, steps):
                    decode_calls.append(("graph", position, steps))

                def read_generated_token_ids(self, steps):
                    return [200] * steps

            return FakeGraph()

        def prefill_native_packed(self, slab, *, sample: bool = True):
            prefill_widths.append(slab.request_count)
            return tuple(_result(100 + request_id, "A") for request_id in slab.request_ids)

        def step_batch_native(self, token_ids, *, positions, slots, sample: bool = True):
            decode_calls.append(("native", tuple(slots)))
            return tuple(_result(200 + slot, "B") for slot in slots)

        def step_batch_serial(self, token_ids, *, positions, slots, sample: bool = True):
            decode_calls.append(("serial", tuple(slots)))
            return tuple(_result(200 + slot, "B") for slot in slots)

        def batch_execution_metadata(self, *, scheduler_owned: bool = False, native_decode: bool = False):
            return SimpleNamespace(
                native_compact_prefill=True,
                native_caware_decode=native_decode,
                throughput_claim_eligible=False,
                to_json_dict=lambda: {
                    "native_compact_prefill": True,
                    "native_caware_decode": native_decode,
                    "throughput_claim_eligible": False,
                },
            )

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    monkeypatch.setattr(
        qwen35, "_native_batch_width_profile_for_runner", lambda runner, kv_policy, **kwargs: profile
    )
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(prompts=prompts, max_tokens=2, ignore_eos=True))

    assert out == ["AB"] * 9
    assert session_widths == [1]
    assert prefill_widths == [1] * 9
    assert decode_calls == [("graph", 1, 1)] * 9
    assert [_decode_state(output)["row_index"] for output in generator.last_generation_outputs] == list(range(9))
    assert generator.last_batch_generation["path"] == "scheduler_true_c1_fallback"
    assert generator.last_batch_generation["group_widths"] == [1] * 9
    assert generator.last_batch_generation["group_modes"] == ["true_c1_graph"] * 9
    assert generator.last_batch_generation["max_session_width"] == 1


def test_qwen35_paro_generator_keeps_sparse_live_slots_native(monkeypatch) -> None:
    calls = []
    token_rows = {"alpha": [10], "beta": [20], "gamma": [30]}
    profile = NativeBatchWidthProfile(
        source_artifact="benchmarks/results/gfx1151-paro-shapes.json",
        native_step_ms=((2, 20.0), (3, 25.0)),
        serial_row_step_ms=15.0,
    )

    class FakeSession:
        tokenizer = SimpleNamespace(eos_token_id=(999,))
        block_size = 256

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            self.max_batch_size = kwargs["max_batch_size"]

        def native_batch_width_profile(self):
            return profile

        def prefill_native_packed(self, slab, *, sample: bool = True):
            return (_result(100, "A"), _result(999, ""), _result(102, "C"))

        def step_batch_native(self, token_ids, *, positions, slots, sample: bool = True):
            calls.append(("native", tuple(token_ids), tuple(positions), tuple(slots)))
            return (_result(200, "D"), _result(202, "F"))

        def step_batch_serial(self, token_ids, *, positions, slots, sample: bool = True):
            raise AssertionError("sparse c2 should not fall back to serial decode")

        def batch_execution_metadata(self, *, scheduler_owned: bool = False, native_decode: bool = False):
            return SimpleNamespace(
                native_compact_prefill=True,
                native_caware_decode=native_decode,
                throughput_claim_eligible=False,
            )

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    monkeypatch.setattr(
        qwen35, "_native_batch_width_profile_for_runner", lambda runner, kv_policy, **kwargs: profile
    )
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(prompts=("alpha", "beta", "gamma"), max_tokens=2))

    assert out == ["AD", "", "CF"]
    assert calls == [("native", (100, 102), (1, 1), (0, 2))]
    assert generator.last_batch_generation["path"] == "scheduler_native_packed_prefill_native_decode"
    assert generator.last_batch_generation["decode_partition_histogram"] == {"native:2": 1}
    assert generator.last_batch_generation["serial_decode_fallback"] is False


def test_qwen35_paro_processed_batch_honors_stop_tokens_per_row(monkeypatch) -> None:
    calls = []
    token_rows = {"alpha": [10, 11], "beta": [20]}

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {100: "A", 101: "B", 200: "C"}.get(int(ids[0]), "?"),
        )
        block_size = 256
        vocab_size = 512

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length, kwargs.get("max_batch_size")))
            self.max_sequence_length = max_sequence_length
            self.max_batch_size = kwargs.get("max_batch_size", 1)

        def configure_host_sampler_rows(self, params, states_by_slot):
            calls.append(
                (
                    "configure_host_sampler_rows",
                    None if params is None else params.temperature,
                    None
                    if states_by_slot is None
                    else {slot: tuple(state.generated_tokens) for slot, state in states_by_slot.items()},
                )
            )

        def prefill_native_packed(self, slab, *, sample: bool = True):
            calls.append(("prefill_native_packed", slab.request_ids, slab.physical_slot_ids, sample))
            return tuple(
                _result(100, "A") if request_id == 0 else _result(101, "B")
                for request_id in slab.request_ids
            )

        def step_batch_serial(self, token_ids, *, positions, slots, sample: bool = True):
            calls.append(("step_batch_serial", tuple(token_ids), tuple(positions), tuple(slots), sample))
            assert tuple(token_ids) == (100,)
            assert tuple(slots) == (0,)
            return (_result(200, "C"),)

        def batch_execution_metadata(self, *, scheduler_owned: bool = False, native_decode: bool = False):
            calls.append(("batch_execution_metadata", scheduler_owned, native_decode))
            return SimpleNamespace(native_compact_prefill=True)

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner

    request = _request(
        prompts=("alpha", "beta"),
        max_tokens=3,
        stop_token_ids=(101,),
        stop_token_sequences=((100, 200),),
    )
    outputs = generator._generate_batch_sampled(
        runner,
        request.prompts,
        request.max_tokens,
        request=request,
        ignore_eos=request.ignore_eos,
        kv_policy=qwen35.resolve_kv_policy(
            "auto",
            scale_dtype="fp16",
            scale_granularity="per_token_head",
        ),
    )
    generator.last_generation_outputs = tuple(outputs)
    out = [output.text for output in outputs]

    assert out == ["", ""]
    assert calls == [
        ("init", runner, 4096, 2),
        ("configure_host_sampler_rows", 0.0, {0: (), 1: ()}),
        ("prefill_native_packed", (0, 1), (0, 1), True),
        ("configure_host_sampler_rows", 0.0, {0: (100,)}),
        ("step_batch_serial", (100,), (2,), (0,), True),
        ("configure_host_sampler_rows", None, None),
        ("batch_execution_metadata", True, False),
    ]
    outputs = generator.last_generation_outputs
    assert [output.finish_details.to_json_dict() for output in outputs] == [
        {"reason": "stop", "stop_sequence": [100, 200], "sampler_mode": "processed_argmax"},
        {"reason": "stop", "stop_sequence": [101], "sampler_mode": "processed_argmax"},
    ]
    assert [_decode_state(output)["sampler_mode"] for output in outputs] == [
        "processed_argmax",
        "processed_argmax",
    ]
    assert [_decode_state(output)["active_processors"] for output in outputs] == [
        ["stop_token_ids", "stop_token_sequences"],
        ["stop_token_ids", "stop_token_sequences"],
    ]
    assert [_decode_state(output)["sampler_fast_path_blockers"] for output in outputs] == [
        ["stop_token_ids", "stop_token_sequences"],
        ["stop_token_ids", "stop_token_sequences"],
    ]
    assert _decode_state(outputs[0])["stop_suffix_state"] == {"matched_sequence": [100, 200]}
    assert "stop_suffix_state" not in _decode_state(outputs[1])
    scheduler_chunks = generator.last_batch_generation["scheduler_token_chunks"]
    assert [
        (chunk["request_id"], chunk["token_index"], chunk["token_id"], chunk["finished"], chunk["chunk"]["text"])
        for chunk in scheduler_chunks
    ] == [
        (0, 0, 100, False, "A"),
        (0, 1, 200, True, "C"),
        (1, 0, 101, True, "B"),
    ]
    assert scheduler_chunks[0]["chunk"]["telemetry"]["decode_state"]["stop_suffix_state"] == {
        "partial_suffix": [100],
        "candidate_sequences": [[100, 200]],
    }
    assert scheduler_chunks[1]["chunk"]["telemetry"]["decode_state"]["stop_suffix_state"] == {
        "matched_sequence": [100, 200],
    }
    assert scheduler_chunks[1]["chunk"]["finish_details"] == {
        "reason": "stop",
        "stop_sequence": [100, 200],
        "sampler_mode": "processed_argmax",
    }


@pytest.mark.parametrize(
    ("native_sampler_env", "expected_fallback"),
    [
        ("0", "host_sampling_required"),
        (None, "native_gpu_unsupported_request"),
        ("1", "native_gpu_unsupported_request"),
    ],
)
def test_qwen35_paro_sampled_batch_uses_scheduler_packed_prefill(
    monkeypatch,
    native_sampler_env: str | None,
    expected_fallback: str,
) -> None:
    calls = []
    token_rows = {"alpha": [10, 11], "beta": [20]}

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {100: "A", 101: "B", 200: "C", 201: "D"}.get(int(ids[0]), "?"),
        )
        block_size = 256
        vocab_size = 512

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length, kwargs.get("max_batch_size")))
            self.max_sequence_length = max_sequence_length
            self.max_batch_size = kwargs.get("max_batch_size", 1)

        def configure_host_sampler_rows(self, params, states_by_slot):
            calls.append(
                (
                    "configure_host_sampler_rows",
                    None if params is None else params.temperature,
                    None if params is None else params.logit_bias,
                    None
                    if states_by_slot is None
                    else {slot: tuple(state.generated_tokens) for slot, state in states_by_slot.items()},
                )
            )

        def prefill_native_packed(self, slab, *, sample: bool = True):
            calls.append(("prefill_native_packed", slab.request_ids, slab.physical_slot_ids, sample))
            return tuple(
                _result(
                    100 + request_id,
                    {0: "A", 1: "B"}[request_id],
                    logprob={0: -0.1, 1: -0.2}[request_id],
                    top_logprobs=(
                        (100 + request_id, {0: -0.1, 1: -0.2}[request_id]),
                        (300 + request_id, -1.5),
                    ),
                )
                for request_id in slab.request_ids
            )

        def step_batch_serial(self, token_ids, *, positions, slots, sample: bool = True):
            calls.append(("step_batch_serial", tuple(token_ids), tuple(positions), tuple(slots), sample))
            return (
                _result(200, "C", logprob=-0.3, top_logprobs=((200, -0.3), (400, -1.7))),
                _result(201, "D", logprob=-0.4, top_logprobs=((201, -0.4), (401, -1.8))),
            )

        def batch_execution_metadata(self, *, scheduler_owned: bool = False, native_decode: bool = False):
            calls.append(("batch_execution_metadata", scheduler_owned, native_decode))
            return SimpleNamespace(native_compact_prefill=True)

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner
    if native_sampler_env is None:
        monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    else:
        monkeypatch.setenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", native_sampler_env)

    request = _request(
        prompts=("alpha", "beta"),
        max_tokens=2,
        temperature=0.7,
        seed=5,
        logit_bias={42: 1.5},
        logprobs=True,
    )
    outputs = generator._generate_batch_sampled(
        runner,
        request.prompts,
        request.max_tokens,
        request=request,
        ignore_eos=request.ignore_eos,
        kv_policy=qwen35.resolve_kv_policy(
            "auto",
            scale_dtype="fp16",
            scale_granularity="per_token_head",
        ),
    )
    generator.last_generation_outputs = tuple(outputs)
    out = [output.text for output in outputs]

    assert out == ["AC", "BD"]
    assert calls == [
        ("init", runner, 4096, 2),
        ("configure_host_sampler_rows", 0.7, ((42, 1.5),), {0: (), 1: ()}),
        ("prefill_native_packed", (0, 1), (0, 1), True),
        ("configure_host_sampler_rows", 0.7, ((42, 1.5),), {0: (100,), 1: (101,)}),
        ("step_batch_serial", (100, 101), (2, 1), (0, 1), True),
        ("configure_host_sampler_rows", None, None, None),
        ("batch_execution_metadata", True, False),
    ]
    assert generator.last_batch_generation["path"] == "scheduler_native_packed_prefill_serial_host_sampler_decode"
    assert generator.last_batch_generation["native_compact_prefill"] is True
    assert generator.last_batch_generation["native_sampler_rows"] is False
    assert generator.last_batch_generation["sampler_plan_metadata"] == [
        {
            "request_id": 0,
            "mode": "host_logits_sample",
            "active_processors": ["logit_bias"],
            "sampler_fast_path_blockers": ["temperature", "logit_bias", "logprobs"],
            "native_gpu_available": False,
            "uses_host_logits": True,
            "sampler_fallback_reason": expected_fallback,
        },
        {
            "request_id": 1,
            "mode": "host_logits_sample",
            "active_processors": ["logit_bias"],
            "sampler_fast_path_blockers": ["temperature", "logit_bias", "logprobs"],
            "native_gpu_available": False,
            "uses_host_logits": True,
            "sampler_fallback_reason": expected_fallback,
        },
    ]
    assert [_decode_state(output)["row_index"] for output in generator.last_generation_outputs] == [0, 1]
    assert [_decode_state(output)["sampler_mode"] for output in generator.last_generation_outputs] == [
        "host_logits_sample",
        "host_logits_sample",
    ]
    assert [_decode_state(output)["active_processors"] for output in generator.last_generation_outputs] == [
        ["logit_bias"],
        ["logit_bias"],
    ]
    assert [_decode_state(output)["sampler_fast_path_blockers"] for output in generator.last_generation_outputs] == [
        ["temperature", "logit_bias", "logprobs"],
        ["temperature", "logit_bias", "logprobs"],
    ]
    assert [_decode_state(output)["sampler_fallback_reason"] for output in generator.last_generation_outputs] == [
        expected_fallback,
        expected_fallback,
    ]
    assert [_decode_state(output)["execution_path"] for output in generator.last_generation_outputs] == [
        "scheduler_native_packed_prefill_serial_host_sampler_decode",
        "scheduler_native_packed_prefill_serial_host_sampler_decode",
    ]
    assert [_decode_state(output)["native_compact_prefill"] for output in generator.last_generation_outputs] == [
        True,
        True,
    ]
    assert [_decode_state(output)["native_caware_decode"] for output in generator.last_generation_outputs] == [
        False,
        False,
    ]
    assert [_decode_state(output)["serial_decode_fallback"] for output in generator.last_generation_outputs] == [
        True,
        True,
    ]
    assert [_decode_state(output)["native_sampler_rows"] for output in generator.last_generation_outputs] == [
        False,
        False,
    ]
    assert [_decode_state(output)["full_vocab_logits_d2h"] for output in generator.last_generation_outputs] == [
        True,
        True,
    ]
    assert [_decode_state(output)["logits_d2h_bytes"] for output in generator.last_generation_outputs] == [
        2048,
        2048,
    ]
    assert [
        [(token.token_id, token.token_text, token.logprob) for token in output.token_logprobs]
        for output in generator.last_generation_outputs
    ] == [
        [(100, "A", -0.1), (200, "C", -0.3)],
        [(101, "B", -0.2), (201, "D", -0.4)],
    ]
    assert [
        [token.top_logprobs for token in output.token_logprobs]
        for output in generator.last_generation_outputs
    ] == [
        [
            ((100, "A", -0.1), (300, "?", -1.5)),
            ((200, "C", -0.3), (400, "?", -1.7)),
        ],
        [
            ((101, "B", -0.2), (301, "?", -1.5)),
            ((201, "D", -0.4), (401, "?", -1.8)),
        ],
    ]
    scheduler_chunks = generator.last_batch_generation["scheduler_token_chunks"]
    assert [
        (chunk["request_id"], chunk["token_index"], chunk["token_id"], chunk["finished"], chunk["chunk"]["text"])
        for chunk in scheduler_chunks
    ] == [
        (0, 0, 100, False, "A"),
        (0, 1, 200, True, "C"),
        (1, 0, 101, False, "B"),
        (1, 1, 201, True, "D"),
    ]
    assert scheduler_chunks[0]["chunk"]["token_logprobs"] == [
        {
            "token_id": 100,
            "token_text": "A",
            "logprob": -0.1,
            "top_logprobs": [
                {"token_id": 100, "token_text": "A", "logprob": -0.1},
                {"token_id": 300, "token_text": "?", "logprob": -1.5},
            ],
        }
    ]
    first_decode_state = scheduler_chunks[0]["chunk"]["telemetry"]["decode_state"]
    assert first_decode_state["sampler_mode"] == "host_logits_sample"
    assert first_decode_state["active_processors"] == ["logit_bias"]
    assert first_decode_state["sampler_fast_path_blockers"] == ["temperature", "logit_bias", "logprobs"]
    assert first_decode_state["full_vocab_logits_d2h"] is True
    assert first_decode_state["logits_d2h_bytes"] == 2048
    assert first_decode_state["native_sampler_rows"] is False


def test_qwen35_paro_sampled_batch_uses_native_sampler_rows_when_available(monkeypatch) -> None:
    calls = []
    token_rows = {"alpha": [10, 11], "beta": [20]}

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {100: "A", 101: "B", 200: "C", 201: "D"}.get(int(ids[0]), "?"),
        )
        block_size = 256
        vocab_size = 512

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length, kwargs.get("max_batch_size")))
            self.max_sequence_length = max_sequence_length
            self.max_batch_size = kwargs.get("max_batch_size", 1)

        def configure_host_sampler_rows(self, params, states_by_slot):  # pragma: no cover - should not be selected
            raise AssertionError("native row sampler fixture should not configure host rows")

        def configure_native_sampler_rows(self, params, states_by_slot):
            calls.append(
                (
                    "configure_native_sampler_rows",
                    None if params is None else params.temperature,
                    None if params is None else params.logit_bias,
                    None
                    if states_by_slot is None
                    else {slot: tuple(state.generated_tokens) for slot, state in states_by_slot.items()},
                )
            )

        def prefill_native_packed(self, slab, *, sample: bool = True):
            calls.append(("prefill_native_packed", slab.request_ids, slab.physical_slot_ids, sample))
            return tuple(
                _result(100 + request_id, {0: "A", 1: "B"}[request_id], logprob={0: -0.1, 1: -0.2}[request_id])
                for request_id in slab.request_ids
            )

        def step_batch_serial(self, token_ids, *, positions, slots, sample: bool = True):
            calls.append(("step_batch_serial", tuple(token_ids), tuple(positions), tuple(slots), sample))
            return (
                _result(200, "C", logprob=-0.3),
                _result(201, "D", logprob=-0.4),
            )

        def batch_execution_metadata(self, *, scheduler_owned: bool = False, native_decode: bool = False):
            calls.append(("batch_execution_metadata", scheduler_owned, native_decode))
            return SimpleNamespace(native_compact_prefill=True)

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    monkeypatch.delenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", raising=False)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner

    request = _request(
        prompts=("alpha", "beta"),
        max_tokens=2,
        temperature=0.7,
        seed=5,
        logit_bias={42: 1.5},
        logprobs=True,
    )
    outputs = generator._generate_batch_sampled(
        runner,
        request.prompts,
        request.max_tokens,
        request=request,
        ignore_eos=request.ignore_eos,
        kv_policy=qwen35.resolve_kv_policy(
            "auto",
            scale_dtype="fp16",
            scale_granularity="per_token_head",
        ),
    )
    generator.last_generation_outputs = tuple(outputs)
    out = [output.text for output in outputs]

    assert out == ["AC", "BD"]
    assert calls == [
        ("init", runner, 4096, 2),
        ("configure_native_sampler_rows", 0.7, ((42, 1.5),), {0: (), 1: ()}),
        ("prefill_native_packed", (0, 1), (0, 1), True),
        ("configure_native_sampler_rows", 0.7, ((42, 1.5),), {0: (100,), 1: (101,)}),
        ("step_batch_serial", (100, 101), (2, 1), (0, 1), True),
        ("configure_native_sampler_rows", None, None, None),
        ("batch_execution_metadata", True, False),
    ]
    assert generator.last_batch_generation["path"] == "scheduler_native_packed_prefill_serial_native_sampler_decode"
    assert generator.last_batch_generation["native_compact_prefill"] is True
    assert generator.last_batch_generation["native_sampler_rows"] is True
    assert generator.last_batch_generation["sampler_plan_metadata"] == [
        {
            "request_id": 0,
            "mode": "gpu_sample",
            "active_processors": ["logit_bias"],
            "sampler_fast_path_blockers": ["temperature", "logit_bias", "logprobs"],
            "native_gpu_available": True,
            "uses_host_logits": False,
        },
        {
            "request_id": 1,
            "mode": "gpu_sample",
            "active_processors": ["logit_bias"],
            "sampler_fast_path_blockers": ["temperature", "logit_bias", "logprobs"],
            "native_gpu_available": True,
            "uses_host_logits": False,
        },
    ]
    assert [_decode_state(output)["sampler_mode"] for output in generator.last_generation_outputs] == [
        "gpu_sample",
        "gpu_sample",
    ]
    assert [
        _decode_state(output).get("sampler_fallback_reason") for output in generator.last_generation_outputs
    ] == [None, None]
    assert [_decode_state(output)["full_vocab_logits_d2h"] for output in generator.last_generation_outputs] == [
        False,
        False,
    ]
    assert [_decode_state(output)["logits_d2h_bytes"] for output in generator.last_generation_outputs] == [0, 0]
    assert [_decode_state(output)["native_sampler_rows"] for output in generator.last_generation_outputs] == [
        True,
        True,
    ]
    assert [_decode_state(output)["execution_path"] for output in generator.last_generation_outputs] == [
        "scheduler_native_packed_prefill_serial_native_sampler_decode",
        "scheduler_native_packed_prefill_serial_native_sampler_decode",
    ]
    scheduler_chunks = generator.last_batch_generation["scheduler_token_chunks"]
    first_decode_state = scheduler_chunks[0]["chunk"]["telemetry"]["decode_state"]
    assert first_decode_state["sampler_mode"] == "gpu_sample"
    assert first_decode_state["active_processors"] == ["logit_bias"]
    assert first_decode_state["full_vocab_logits_d2h"] is False
    assert first_decode_state["logits_d2h_bytes"] == 0
    assert first_decode_state["native_sampler_rows"] is True


def test_qwen35_paro_public_sampled_batch_uses_true_c1_sessions(monkeypatch) -> None:
    calls = []
    token_rows = {"alpha": [10, 11], "beta": [20]}

    class FakeSession:
        tokenizer = SimpleNamespace(
            token_to_id=lambda token: None,
            decode=lambda ids: {100: "A", 101: "B", 200: "C", 201: "D"}.get(int(ids[0]), "?"),
        )
        vocab_size = 512

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", kwargs.get("max_batch_size", 1)))
            self.max_sequence_length = max_sequence_length
            self.max_batch_size = kwargs.get("max_batch_size", 1)

        def reset(self):
            calls.append(("reset",))

        def configure_host_sampler(self, params, state):
            calls.append(
                (
                    "configure_host_sampler",
                    None if params is None else state.row_index,
                )
            )

        def prefill_native(self, prompt_ids, *, sample: bool = True):
            return _result(100, "A", logprob=-0.1) if prompt_ids[0] == 10 else _result(101, "B", logprob=-0.2)

        def step(self, token_id, *, position, sample: bool = True):
            return _result(200, "C", logprob=-0.3) if token_id == 100 else _result(201, "D", logprob=-0.4)

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (token_rows[prompt][-1], token_rows[prompt]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    monkeypatch.setenv("HIPENGINE_QWEN35_NATIVE_SAMPLER", "0")
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(
        _request(
            prompts=("alpha", "beta"),
            max_tokens=2,
            temperature=0.7,
            seed=5,
            logprobs=True,
        )
    )

    assert out == ["AC", "BD"]
    assert calls == [
        ("init", 1),
        ("configure_host_sampler", 0),
        ("configure_host_sampler", None),
        ("reset",),
        ("configure_host_sampler", 1),
        ("configure_host_sampler", None),
    ]
    assert generator.last_batch_generation["path"] == "scheduler_sampled_true_c1_fallback"
    assert generator.last_batch_generation["max_session_width"] == 1
    assert generator.last_batch_generation["native_compact_prefill"] is False
    assert [chunk["token_id"] for chunk in generator.last_batch_generation["scheduler_token_chunks"]] == [
        100,
        200,
        101,
        201,
    ]
    assert [_decode_state(output)["row_index"] for output in generator.last_generation_outputs] == [0, 1]


def test_qwen35_paro_generator_reuses_resident_session(monkeypatch) -> None:
    calls = []

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            calls.append(("init", runner, max_sequence_length))

        def reset(self):
            calls.append(("reset",))

        def close(self):
            calls.append(("close",))

        def prefill_native(self, token_ids, *, sample: bool = True):
            calls.append(("prefill_native", tuple(token_ids), sample))
            return _result(100, "A") if sample else None

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    runner = object()
    generator._runner = runner

    assert generator.generate(_request(max_tokens=1)) == ["A"]
    assert generator.generate(_request(max_tokens=1)) == ["A"]
    assert calls == [
        ("init", runner, 4096),
        ("prefill_native", (10, 11), True),
        ("reset",),
        ("prefill_native", (10, 11), True),
    ]


def test_qwen35_paro_generator_passes_int8_kv_policy_to_session(monkeypatch) -> None:
    captured = {}

    class FakeSession:
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        def __init__(self, runner, *, max_sequence_length, kv_policy, kv_scale_dtype, kv_scale_granularity):
            captured["storage_dtype"] = kv_policy.storage_dtype.value
            captured["scale_dtype"] = kv_scale_dtype.value
            captured["scale_granularity"] = kv_scale_granularity

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            pass

        def prefill_native(self, token_ids, *, sample: bool = True):
            return _result(100, "A") if sample else None

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (11, [10, 11]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    out = generator.generate(_request(max_tokens=1).__class__(
        prompts=("hello",),
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=False,
        kv_storage="int8_per_token_head",
        kv_scale_dtype="fp32",
        kv_scale_granularity="per_token_head",
    ))

    assert out == ["A"]
    assert captured == {
        "storage_dtype": "int8_per_token_head",
        "scale_dtype": "fp32",
        "scale_granularity": "per_token_head",
    }



def test_qwen35_paro_generator_handles_zero_tokens_without_loading(monkeypatch) -> None:
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not load")))
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )

    assert generator.generate(_request(prompts=("a", "b"), max_tokens=0)) == ["", ""]


def test_qwen35_paro_resident_model_owner_keeps_stable_slots_and_native_c2(monkeypatch) -> None:
    calls: list[tuple] = []
    prompt_rows = {
        "first": (10, 11, 12),
        "second": (20, 21),
    }
    profile = NativeBatchWidthProfile(
        source_artifact="benchmarks/results/paro-g4-host-profile.json",
        native_step_ms=((2, 1.0), (4, 1.8), (8, 3.6)),
        serial_row_step_ms=1.1,
        min_position=0,
        max_position=64,
    )

    class FakeTokenizer:
        eos_token_id = None

        @staticmethod
        def token_to_id(token: str):
            del token
            return None

    class FakeSession:
        tokenizer = FakeTokenizer()
        instances: list["FakeSession"] = []

        def __init__(self, runner, *, max_sequence_length, max_batch_size, **kwargs):
            del kwargs
            self.runner = runner
            self.max_sequence_length = int(max_sequence_length)
            self.max_batch_size = int(max_batch_size)
            self.block_size = 256
            self.closed = False
            self.configured_rows = None
            self.instances.append(self)
            calls.append(("session_init", self.max_sequence_length, self.max_batch_size))

        def native_batch_width_profile(self):
            return profile

        def prefill_native_packed(self, slab, *, sample=True):
            calls.append(
                (
                    "prefill",
                    tuple(slab.request_ids),
                    tuple(slab.token_ids),
                    tuple(slab.positions),
                    tuple(slab.physical_slot_ids),
                    bool(sample),
                )
            )
            if not sample:
                return (None,) * slab.request_count
            return tuple(
                _result(100 + int(tokens[-1]), f"T{100 + int(tokens[-1])}")
                for tokens in slab.token_rows
            )

        def step_batch_native(self, token_ids, *, positions, slots, sample=True):
            calls.append(
                (
                    "native",
                    tuple(int(token) for token in token_ids),
                    tuple(int(position) for position in positions),
                    tuple(int(slot) for slot in slots),
                    bool(sample),
                )
            )
            return tuple(_result(int(token) + 1, f"T{int(token) + 1}") for token in token_ids)

        def step_batch_serial(self, token_ids, *, positions, slots, sample=True):
            calls.append(
                (
                    "serial",
                    tuple(int(token) for token in token_ids),
                    tuple(int(position) for position in positions),
                    tuple(int(slot) for slot in slots),
                    bool(sample),
                )
            )
            return tuple(_result(int(token) + 1, f"T{int(token) + 1}") for token in token_ids)

        def configure_host_sampler_rows(self, params, states_by_slot):
            self.configured_rows = states_by_slot
            calls.append(
                (
                    "configure_host",
                    params is not None,
                    () if states_by_slot is None else tuple(sorted(states_by_slot)),
                )
            )

        def reset_slots(self, slots):
            calls.append(("reset_slots", tuple(int(slot) for slot in slots)))

        def close(self):
            self.closed = True
            calls.append(("session_close",))

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (prompt_rows[str(prompt)][-1], prompt_rows[str(prompt)]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = SimpleNamespace(
        backend="hip_gfx1151",
        target_arch="gfx1151",
        model=Path("/tmp/model"),
        config=SimpleNamespace(max_position_embeddings=64),
    )

    adapter = SubmitPollTextGenerator(generator, capacity=4, prefill_chunk_size=2)
    owner = adapter._runner
    assert isinstance(owner, qwen35.Qwen35ParoResidentModelRunner)

    prepared = PreparedPromptInput(
        source_text="first",
        token_ids=tuple(prompt_rows["first"]),
        tokenize_ms=1.25,
        render_ms=2.5,
        admission_prepare_ms=3.75,
    )
    outputs = adapter.generate_detailed(
        _request(prompts=(prepared, "second"), max_tokens=3, ignore_eos=True)
    )

    assert [output.generated_token_ids for output in outputs] == [
        (112, 113, 114),
        (121, 122, 123),
    ]
    assert [output.text for output in outputs] == ["T112T113T114", "T121T122T123"]
    for output in outputs:
        assert output.telemetry is not None
        assert output.telemetry.timing is not None
        assert output.telemetry.timing["tokenize_ms"] >= 0.0
    assert outputs[0].telemetry is not None
    assert outputs[0].telemetry.timing is not None
    assert outputs[0].telemetry.timing["tokenize_ms"] == 1.25
    assert outputs[0].telemetry.timing["prompt_encode_ms"] == 1.25
    assert outputs[0].telemetry.timing["render_ms"] == 2.5
    assert outputs[0].telemetry.timing["admission_prepare_ms"] == 3.75
    assert calls[0] == ("session_init", 4096, 4)
    assert [call for call in calls if call[0] == "prefill"] == [
        ("prefill", (0,), (10, 11), (0, 1), (0,), False),
        ("prefill", (0,), (12,), (2,), (0,), True),
        ("prefill", (1,), (20, 21), (0, 1), (1,), True),
    ]
    assert [call[3] for call in calls if call[0] == "native"] == [(0, 1), (0, 1)]
    assert [call for call in calls if call[0] == "serial"] == []
    assert owner.active_request_ids == ()
    assert owner.available_model_slots == (0, 1, 2, 3)

    request = _request(prompts=("first", "second"), max_tokens=1, ignore_eos=True)
    owner.register_batch((20, 21), request, prompt_rows=(prompt_rows["first"], prompt_rows["second"]))
    owner.reserve_admission(SimpleNamespace(request_id=20))
    owner.reserve_admission(SimpleNamespace(request_id=21))
    assert (owner._rows[20].model_slot, owner._rows[21].model_slot) == (0, 1)
    owner.compact_batch(
        (
            SlotMove(request_id=20, old_slot=3, new_slot=0),
            SlotMove(request_id=21, old_slot=2, new_slot=1),
        )
    )
    assert (owner._rows[20].model_slot, owner._rows[21].model_slot) == (0, 1)
    owner.discard((20,))
    owner.register_batch((22,), _request(prompts=("first",), max_tokens=1), prompt_rows=(prompt_rows["first"],))
    owner.reserve_admission(SimpleNamespace(request_id=22))
    assert owner._rows[21].model_slot == 1
    assert owner._rows[22].model_slot == 0

    snapshot = owner.observability_snapshot()
    assert snapshot["model_runner"]["fixed_session"] is True
    assert snapshot["model_runner"]["capacity"] == 4
    assert snapshot["routes"]["counts"]["native_group_calls"] == 2
    assert snapshot["routes"]["counts"]["serial_row_calls"] == 0
    assert snapshot["routes"]["last_width_plan"]["path"] == "direct_native"

    # The public submit/poll loop must admit and reclaim while a survivor stays
    # live without changing that survivor's model slot.
    owner.discard((21, 22))
    first_live = adapter.submit_detailed(
        _request(prompts=("first",), max_tokens=4, ignore_eos=True)
    )
    adapter.poll(max_ticks=1)  # first prompt chunk
    adapter.poll(max_ticks=1)  # final prompt chunk
    adapter.poll(max_ticks=1)  # publish the prefill token
    assert owner._rows[first_live.request_ids[0]].model_slot == 0

    second_live = adapter.submit_detailed(
        _request(prompts=("second",), max_tokens=3, ignore_eos=True)
    )
    admitted = adapter.poll(max_ticks=1)
    assert any(event.kind == "admitted" for event in admitted)
    assert owner._rows[first_live.request_ids[0]].model_slot == 0
    assert owner._rows[second_live.request_ids[0]].model_slot == 1
    adapter.poll(max_ticks=1)  # survivor serial c1 + second prefill token
    assert adapter.cancel_submission(second_live, reason="cancel") == (True,)
    assert owner._rows[first_live.request_ids[0]].model_slot == 0
    assert owner.available_model_slots[0] == 1

    third_live = adapter.submit_detailed(
        _request(prompts=("second",), max_tokens=2, ignore_eos=True)
    )
    adapter.poll(max_ticks=1)  # re-admit into reclaimed model slot 1
    assert owner._rows[first_live.request_ids[0]].model_slot == 0
    assert owner._rows[third_live.request_ids[0]].model_slot == 1
    assert adapter.cancel_submission(third_live, reason="cancel") == (True,)

    while not adapter.generation_complete(first_live):
        adapter.poll(max_ticks=1)
    first_output = adapter.take_result(first_live)
    second_output = adapter.take_result(second_live)
    third_output = adapter.take_result(third_live)
    assert first_output[0].generated_token_ids == (112, 113, 114, 115)
    assert second_output[0].generated_token_ids == (121,)
    assert second_output[0].finish_details is not None
    assert second_output[0].finish_details.cancelled is True
    assert third_output[0].generated_token_ids == ()
    assert third_output[0].finish_details is not None
    assert third_output[0].finish_details.cancelled is True
    owner.close()


def test_qwen35_paro_resident_model_owner_samples_each_row_serially(monkeypatch) -> None:
    calls: list[tuple] = []
    prompt_rows = {"first": (10, 11), "second": (20, 21)}
    profile = NativeBatchWidthProfile(
        source_artifact="benchmarks/results/paro-g4-host-profile.json",
        native_step_ms=((2, 1.0),),
        serial_row_step_ms=1.1,
        min_position=0,
        max_position=64,
    )

    class FakeTokenizer:
        eos_token_id = None

        @staticmethod
        def token_to_id(token: str):
            del token
            return None

    class FakeSession:
        tokenizer = FakeTokenizer()

        def __init__(self, runner, *, max_sequence_length, max_batch_size, **kwargs):
            del runner, kwargs
            self.max_sequence_length = int(max_sequence_length)
            self.max_batch_size = int(max_batch_size)
            self.block_size = 256
            self.states_by_slot = None

        def native_batch_width_profile(self):
            return profile

        def configure_host_sampler_rows(self, params, states_by_slot):
            self.states_by_slot = states_by_slot
            calls.append(
                (
                    "configure_host",
                    params is not None,
                    () if states_by_slot is None else tuple(sorted(states_by_slot)),
                )
            )

        def prefill_native_packed(self, slab, *, sample=True):
            assert sample
            slot = slab.physical_slot_ids[0]
            assert self.states_by_slot is not None and tuple(self.states_by_slot) == (slot,)
            token = 100 + int(slab.token_rows[0][-1])
            self.states_by_slot[slot].observe(token)
            calls.append(("prefill", slot, token))
            return (_result(token, f"T{token}", logprob=-0.1),)

        def step_batch_native(self, *args, **kwargs):
            raise AssertionError(f"sampled rows must not use native greedy decode: {args!r} {kwargs!r}")

        def step_batch_serial(self, token_ids, *, positions, slots, sample=True):
            assert sample and len(token_ids) == len(slots) == 1
            slot = int(slots[0])
            assert self.states_by_slot is not None and tuple(self.states_by_slot) == (slot,)
            token = int(token_ids[0]) + 1
            self.states_by_slot[slot].observe(token)
            calls.append(("serial", slot, int(positions[0]), token))
            return (_result(token, f"T{token}", logprob=-0.2),)

        def reset_slots(self, slots):
            calls.append(("reset_slots", tuple(int(slot) for slot in slots)))

        def close(self):
            pass

    monkeypatch.setattr(
        qwen35,
        "_select_token",
        lambda model, prompt, token_id: (prompt_rows[str(prompt)][-1], prompt_rows[str(prompt)]),
    )
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = SimpleNamespace(
        backend="hip_gfx1151",
        target_arch="gfx1151",
        model=Path("/tmp/model"),
        config=SimpleNamespace(max_position_embeddings=64),
    )
    adapter = SubmitPollTextGenerator(generator, capacity=2, prefill_chunk_size=8)

    outputs = adapter.generate_detailed(
        _request(
            prompts=("first", "second"),
            max_tokens=2,
            ignore_eos=True,
            temperature=0.7,
            seed=7,
            logprobs=True,
        )
    )

    assert [output.generated_token_ids for output in outputs] == [(111, 112), (121, 122)]
    assert [tuple(item.logprob for item in output.token_logprobs) for output in outputs] == [
        (-0.1, -0.2),
        (-0.1, -0.2),
    ]
    assert [call[:2] for call in calls if call[0] == "serial"] == [
        ("serial", 0),
        ("serial", 1),
    ]
    owner = adapter._runner
    snapshot = owner.observability_snapshot()
    assert snapshot["routes"]["counts"]["native_group_calls"] == 0
    assert snapshot["routes"]["counts"]["serial_row_calls"] == 2
    assert snapshot["routes"]["fallback_reasons"]["sampled_request"] == 2
    adapter.close()


def test_qwen35_paro_generator_stops_on_im_end_and_reports_eos(monkeypatch) -> None:
    class FakeSession:
        tokenizer = SimpleNamespace(
            eos_token_id=(248046, 248044),
        )

        def __init__(self, runner, *, max_sequence_length, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            pass

        def prefill_native(self, token_ids, *, sample: bool = True):
            return _result(248046, "<|im_end|>") if sample else None

        def step(self, token_id: int, *, position: int, sample: bool = True):
            raise AssertionError("generation must stop before decoding past <|im_end|>")

    monkeypatch.setattr(qwen35, "_select_token", lambda model, prompt, token_id: (1, [1]))
    monkeypatch.setattr(qwen35, "Qwen35ParoResidentSession", FakeSession)
    generator = qwen35.Qwen35ParoOneTokenGenerator(
        model_path="/tmp/model",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
    )
    generator._runner = object()

    outputs = generator.generate_detailed(_request(max_tokens=4, ignore_eos=False))

    assert [output.text for output in outputs] == [""]
    assert outputs[0].generated_token_ids == (248046,)
    assert outputs[0].finish_details is not None
    assert outputs[0].finish_details.to_json_dict() == {
        "reason": "eos",
        "eos_token_id": 248046,
        "sampler_mode": "greedy_fast",
    }
