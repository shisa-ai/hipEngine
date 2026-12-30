from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.dispatch import WorkItem, WorkKind
from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.qwen4_exp_gguf import (
    Qwen4ExpGGUFTextGenerator,
    Qwen4ExpResidentServingRunner,
)
from hipengine.generation.deadline import GenerationCancellationToken
from hipengine.generation.qwen4_exp_ar_batch import QWEN4_EXP_DEFAULT_REQUEST_CAPACITY, QWEN4_EXP_STAGING_RUNNERS
AR_BATCH_ENV = "HIPENGINE_QWEN4_EXP_AR_BATCH"
from hipengine.generation.registry import GenerationRequest
from tests._fake_streaming import StreamsByDecode


@pytest.fixture(autouse=True)
def _request_owned_c1_path(monkeypatch):
    """Exercise c1 ownership with a test-owned serving-path override.

    Production has no rollback flag; shared-batch tests live in the batch suite.
    """
    def prepare_c1(owner):
        if owner._ar_batch is None and owner._ar_batch_mode is None:
            owner._ar_batch_mode = "qwen4exp_c1_request_owned_step"

    monkeypatch.setattr(Qwen4ExpResidentServingRunner, "_prepare_ar_batch", prepare_c1)


class _Tokenizer(StreamsByDecode):
    eos_token_id = 99

    def encode(self, text):
        return [ord(char) % 32 + 1 for char in str(text)]

    def decode(self, ids, *, skip_special=False):
        del skip_special
        return ":".join(str(value) for value in ids)


class _FakeRunner:
    max_sequence_length = 64
    prefill_chunk_size = 8
    runtime = None

    def __init__(self, bias=0):
        self.bias = bias
        self.position = 0
        self.closed = False
        self.calls = []
        self.prompt_ids = []

    def reset(self):
        self.position = 0
        self.prompt_ids.clear()

    def prefill_append(self, tokens, **kwargs):
        self.prompt_ids.extend(tokens)
        self.position += len(tokens)
        self.calls.append(("prefill_append", dict(kwargs)))
        return SimpleNamespace(token_id=sum(self.prompt_ids) % 50 + self.bias)

    def prefill(self, tokens, **kwargs):
        self.position = len(tokens)
        self.calls.append(("prefill", dict(kwargs)))
        return SimpleNamespace(token_id=sum(tokens) % 50 + self.bias)

    def step(self, token, **kwargs):
        self.position += 1
        self.calls.append(("step", dict(kwargs)))
        return SimpleNamespace(token_id=int(token) + 1)

    def close(self):
        self.closed = True


def _generator():
    runner = _FakeRunner()
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf", weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(), tokenizer=_Tokenizer(), runner=runner,
    )
    generator._resident = SimpleNamespace(close=lambda: None)
    return generator


def test_qwen4_exp_resident_c2_preserves_request_owned_state(monkeypatch) -> None:
    generator = _generator()
    created = []

    def make_runner(*args, **kwargs):
        del args, kwargs
        runner = _FakeRunner(bias=10)
        created.append(runner)
        return runner

    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        make_runner,
    )
    driver = SubmitPollTextGenerator(
        generator,
        config=EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=8),
    )
    try:
        request = GenerationRequest(
            prompts=("alpha", "beta"), max_tokens=3, temperature=0.0,
            top_p=1.0, ignore_eos=True
        )
        native = generator._resident_model_runner
        assert isinstance(native, Qwen4ExpResidentServingRunner)
        outputs = driver.generate_detailed(request)
        assert len(outputs) == 2
        assert all(len(output.generated_token_ids or ()) == 3 for output in outputs)
        assert outputs[0].generated_token_ids != outputs[1].generated_token_ids
        assert len(native._all_runners) == 2
        assert len(created) == 1
    finally:
        driver.close()


def test_qwen4_exp_resident_c2_uses_compact_output_by_default(monkeypatch) -> None:
    generator = _generator()
    created = []

    def make_runner(*args, **kwargs):
        del args, kwargs
        runner = _FakeRunner(bias=10)
        created.append(runner)
        return runner

    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        make_runner,
    )
    driver = SubmitPollTextGenerator(
        generator,
        config=EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=8),
    )
    try:
        outputs = driver.generate_detailed(
            GenerationRequest(
                prompts=("alpha", "beta"), max_tokens=3, temperature=0.0,
                top_p=1.0, ignore_eos=True,
            )
        )
        assert len(outputs) == 2
        native = generator._resident_model_runner
        assert native is not None
        runners = native._all_runners
        assert len(runners) == 2
        assert len(created) == 1
        assert all(runner.calls for runner in runners)
        assert all(
            kwargs
            == (
                {
                    "capture_logits": False,
                    "capture_target_hidden": False,
                    "final_chunk": True,
                }
                if method == "prefill_append"
                else {
                    "capture_logits": False,
                    "capture_target_hidden": False,
                    "token_id_resident": True,
                }
            )
            for runner in runners
            for method, kwargs in runner.calls
        )
    finally:
        driver.close()


def test_qwen4_exp_resident_admission_rollback_and_cancellation(monkeypatch) -> None:
    generator = _generator()
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        lambda *args, **kwargs: _FakeRunner(bias=10),
    )
    native = generator.create_resident_model_runner(capacity=2)
    request = GenerationRequest(
        prompts=("a", "b", "c"), max_tokens=2, temperature=0.0,
        top_p=1.0, ignore_eos=True,
    )
    native.register_batch((1, 2, 3), request, prompt_rows=((1,), (2,), (3,)))
    native.reserve_admission(SimpleNamespace(request_id=1))
    native.reserve_admission(SimpleNamespace(request_id=2))
    assert native._row(1).runner is not native._row(2).runner
    with pytest.raises(RuntimeError, match="no free request runner"):
        native.reserve_admission(SimpleNamespace(request_id=3))
    native.rollback_admission(SimpleNamespace(request_id=1))
    native.reserve_admission(SimpleNamespace(request_id=3))
    assert native._row(3).runner is not None
    native.discard((1, 2, 3))
    native.close()

    generator = _generator()
    driver = SubmitPollTextGenerator(
        generator,
        config=EngineLoopConfig(max_active_requests=1, max_prefill_chunk_tokens=8),
    )
    token = GenerationCancellationToken()
    token.cancel()
    cancelled = GenerationRequest(
        prompts=("cancel",), max_tokens=2, temperature=0.0, top_p=1.0,
        ignore_eos=True, cancellation_token=token,
    )
    try:
        outputs = driver.generate_detailed(cancelled)
        assert len(outputs) == 1
        assert outputs[0].generated_token_ids == ()
        assert outputs[0].finish_details.reason == "cancelled"
        native = generator._resident_model_runner
        assert native is not None
        assert all(row.runner is None for row in native._rows.values())
    finally:
        driver.close()


@pytest.mark.parametrize('tail', [1, 8, 15, 16, 63, 256, 511, 512, 805, 4096, 4352])
def test_wide_tail_preserves_chunk_capacity_and_strict_schedule(tail):
    from hipengine.runtime.qwen4_exp_runner import Qwen4ExpGGUFResidentModelRunner

    runner = object.__new__(Qwen4ExpGGUFResidentModelRunner)
    runner.prefill_chunk_size = 4096
    runner.qsa_wmma_enabled = True
    runner.position = 0
    runner.config = SimpleNamespace(attention_head_count=16, attention_kv_head_count=2,
                                    attention_key_length=256, qsa_compression_ratio=4)
    limit = Qwen4ExpGGUFResidentModelRunner.prefill_chunk_limit
    expected = 3584 if 16 <= tail < 512 else 4096
    assert limit(runner, 4096 + tail, 4096) == expected
    assert limit(runner, 4096 + tail, 1024) == 1024
    grid = Qwen4ExpGGUFResidentModelRunner.prefill_chunk_grid
    final = 7680 if tail == 4352 else expected
    assert grid(runner, 4096 + tail) == (4096, final)
    assert grid(runner, 4096) is None
    runner.config.attention_head_count = 24
    assert grid(runner, 4096 + tail) is None
    runner.config.attention_head_count = 16
    runner.qsa_wmma_enabled = False
    assert grid(runner, 4096 + tail) is None
    assert limit(runner, 4096 + tail, 4096) == 4096


def test_resident_round_uses_the_staging_runners_prefill_limit():
    from hipengine.llm import _engine_loop_config_with_generator_defaults

    generator = _generator()
    generator.runner.prefill_chunk_limit = lambda remaining, cap: 6 if remaining == 10 else cap
    config = _engine_loop_config_with_generator_defaults(
        EngineLoopConfig(max_active_requests=1), generator, environ={})
    driver = SubmitPollTextGenerator(generator, config=config)
    try:
        prompt = tuple(range(10))
        driver.submit_detailed(GenerationRequest(
            prompts=(prompt,), max_tokens=2, temperature=0.0, top_p=1.0, ignore_eos=True))
        driver.poll(max_ticks=1)
        assert generator.runner.prompt_ids == list(prompt[:6])
        driver.poll(max_ticks=1)
        assert generator.runner.prompt_ids == list(prompt)
    finally:
        driver.close()


def test_resumed_short_quantum_does_not_consume_the_start_of_the_wide_tail():
    generator = _generator()
    native = generator.create_resident_model_runner(capacity=1)
    prompt = tuple(range(10))
    request = GenerationRequest(prompts=(prompt,), max_tokens=2, temperature=0.0,
                                top_p=1.0, ignore_eos=True)
    try:
        native.register_batch((1,), request, prompt_rows=request.prompts)
        state = SimpleNamespace(request_id=1, remaining_prefill=len(prompt))
        native.reserve_admission(state)
        runner = native._row(1).runner
        runner.prefill_chunk_limit = lambda remaining, cap: 6 if remaining == 10 and cap == 8 else cap
        runner._pending_prefill_append = (None, None, prompt[:6])
        assert native.prefill_quantum(state, 8) == 6
    finally:
        native.close()


def test_a_piece_ends_where_a_stored_prompt_wants_its_state():
    """What follows would otherwise run to its end in the same turn, however long it is."""

    generator = _generator()
    native = generator.create_resident_model_runner(capacity=1)
    prompt = tuple(range(10))
    request = GenerationRequest(prompts=(prompt,), max_tokens=2, temperature=0.0, top_p=1.0, ignore_eos=True)
    try:
        native.register_batch((1,), request, prompt_rows=request.prompts)
        state = SimpleNamespace(request_id=1, remaining_prefill=len(prompt))
        native.reserve_admission(state)
        row = native._row(1)
        row.prompt_run = SimpleNamespace(take=lambda at, most: min(most, 3 - at if at < 3 else most))
        assert native.prefill_quantum(state, 8) == 3
        row.prefill_tokens_seen, state.remaining_prefill = 3, 7
        assert native.prefill_quantum(state, 5) == 5
        row.prompt_run = None
    finally:
        native.close()


def test_native_prefill_executes_each_chunk_without_replaying_the_prompt():
    generator = _generator()
    native = generator.create_resident_model_runner(capacity=1)
    request = GenerationRequest(
        prompts=((1, 2, 3, 4),), max_tokens=2, temperature=0.0,
        top_p=1.0, ignore_eos=True,
    )
    try:
        native.register_batch((1,), request, prompt_rows=request.prompts)
        native.reserve_admission(SimpleNamespace(request_id=1))
        for chunk, position in [((1, 2), 2), ((3, 4), 4)]:
            native.prefill_batch(WorkItem(
                kind=WorkKind.PREFILL, request_ids=(1,),
                row_to_request=(1, 1), token_rows=(chunk,),
            ), commit=True)
            assert generator.runner.position == position
            assert native._row(1).prefill_tokens_seen == position
        assert generator.runner.prompt_ids == [1, 2, 3, 4]
        assert [method for method, _ in generator.runner.calls] == [
            "prefill_append", "prefill_append",
        ]
        assert native._row(1).next_result.token_id == 10
    finally:
        native.close()


def test_native_prefill_cancellation_stops_work_and_reuses_clean_owner():
    generator = _generator()
    driver = SubmitPollTextGenerator(
        generator, config=EngineLoopConfig(
            max_active_requests=1, max_prefill_chunk_tokens=2,
        ),
    )
    request = GenerationRequest(
        prompts=((1, 2, 3, 4, 5, 6),), max_tokens=2, temperature=0.0,
        top_p=1.0, ignore_eos=True,
    )
    try:
        submission = driver.submit_detailed(request)
        assert generator.runner.calls == []
        driver.poll(max_ticks=1)
        assert generator.runner.prompt_ids == [1, 2]
        assert not driver.generation_complete(submission)
        driver.cancel_submission(submission)
        output = driver.take_result(submission)[0]
        assert output.generated_token_ids == ()
        assert output.finish_details.cancelled
        assert generator.runner.prompt_ids == [1, 2]
        recovered = driver.generate_detailed(GenerationRequest(
            prompts=((7, 8),), max_tokens=2, temperature=0.0,
            top_p=1.0, ignore_eos=True,
        ))[0]
        assert recovered.generated_token_ids == (15, 16)
        assert generator.runner.prompt_ids == [7, 8]
    finally:
        driver.close()


def test_qwen4_exp_generator_advertises_bounded_native_capacity(monkeypatch) -> None:
    generator = _generator()
    try:
        assert generator.server_plain_ar_max_active_requests == QWEN4_EXP_DEFAULT_REQUEST_CAPACITY
        runner = generator.create_resident_model_runner(capacity=2)
        assert runner.capacity == 2
    finally:
        generator.close()
    monkeypatch.delenv(AR_BATCH_ENV, raising=False)
    batched = _generator()
    try:
        assert batched.server_plain_ar_max_active_requests == QWEN4_EXP_DEFAULT_REQUEST_CAPACITY
        runner = batched.create_resident_model_runner(capacity=None)
        assert runner.capacity == QWEN4_EXP_DEFAULT_REQUEST_CAPACITY
        assert runner.staging_capacity == QWEN4_EXP_STAGING_RUNNERS
    finally:
        batched.close()


def test_qwen4_exp_narrow_scratch_probe_reuses_live_wider_runner(monkeypatch) -> None:
    # A server started without --max-active-requests probes scratch at width 1
    # after the engine loop has already built the runner at the plugin's
    # default request capacity. The probe must reuse that runner instead of trying to
    # rebuild it at width 1, which failed startup.
    generator = _generator()
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        lambda *args, **kwargs: _FakeRunner(bias=10),
    )
    try:
        live = generator.create_resident_model_runner(capacity=None)
        assert live.capacity == QWEN4_EXP_DEFAULT_REQUEST_CAPACITY
        report = generator.prepare_request_scratch(max_prompt_tokens=32, max_batch_size=1)
        assert generator._resident_model_runner is live
        assert report["max_batch_size"] == 1
        assert len(live._all_runners) == 2
        report = generator.prepare_request_scratch(max_prompt_tokens=32, max_batch_size=2)
        assert report["max_batch_size"] == 2
    finally:
        generator.close()


def test_qwen4_exp_engine_loop_prefills_arrivals_while_decoding() -> None:
    # The engine-wide default ``protect_decode`` drains an active request
    # before it prefills an arrival, and ``fair`` still prefilled one request
    # to completion before the next. The generator declares the token-budget
    # round (prefill chunks rotate across requests, decode runs every round)
    # with its own chunk as the prefill budget; explicit env knobs still win.
    from hipengine.generation.engine_loop import EngineLoopConfig
    from hipengine.llm import _engine_loop_config_with_generator_defaults

    generator = _generator()
    try:
        assert generator.engine_loop_config_defaults == {
            "prefill_decode_policy": "token_budget",
            "max_prefill_chunk_tokens": _FakeRunner.prefill_chunk_size,
            "round_prefill_token_budget": _FakeRunner.prefill_chunk_size,
            "decode_prefill_token_budget": _FakeRunner.prefill_chunk_size,
            "round_decode_row_budget": 32,
        }
        base = EngineLoopConfig()
        assert base.prefill_decode_policy == "protect_decode"
        resolved = _engine_loop_config_with_generator_defaults(base, generator, environ={})
        assert resolved.prefill_decode_policy == "token_budget"
        assert resolved.round_prefill_token_budget == _FakeRunner.prefill_chunk_size
        pinned = _engine_loop_config_with_generator_defaults(
            base, generator, environ={"HIPENGINE_PREFILL_DECODE_POLICY": "protect_ttft"}
        )
        assert pinned.prefill_decode_policy == "protect_decode"
        assert pinned.round_prefill_token_budget == _FakeRunner.prefill_chunk_size
    finally:
        generator.close()


def test_a_short_request_is_not_held_behind_a_long_prefill(monkeypatch) -> None:
    """Prefill chunks rotate, so a short arrival finishes first."""

    from hipengine.llm import _engine_loop_config_with_generator_defaults

    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        lambda *args, **kwargs: _FakeRunner(bias=10),
    )
    generator = _generator()
    config = _engine_loop_config_with_generator_defaults(
        EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=8),
        generator, environ={},
    )
    driver = SubmitPollTextGenerator(generator, config=config)
    try:
        long_prompt = tuple(range(1, 49))
        long = driver.submit_detailed(GenerationRequest(
            prompts=(long_prompt,), max_tokens=2, temperature=0.0, top_p=1.0,
            ignore_eos=True,
        ))
        driver.poll(max_ticks=1)
        short = driver.submit_detailed(GenerationRequest(
            prompts=((5, 6, 7),), max_tokens=2, temperature=0.0, top_p=1.0,
            ignore_eos=True,
        ))
        native = generator._resident_model_runner
        long_prefill_when_short_done = None
        for _ in range(200):
            driver.poll(max_ticks=1)
            if driver.generation_complete(short) and long_prefill_when_short_done is None:
                rows = [row for row in native._rows.values() if row.prompt_ids == long_prompt]
                long_prefill_when_short_done = rows[0].prefill_tokens_seen if rows else len(long_prompt)
            if driver.generation_complete(long) and driver.generation_complete(short):
                break
        assert driver.generation_complete(short) and driver.generation_complete(long)
        assert long_prefill_when_short_done is not None
        assert long_prefill_when_short_done < len(long_prompt), (
            "the short request waited for the whole long prefill"
        )
        driver.take_result(short)
        driver.take_result(long)
    finally:
        driver.close()
