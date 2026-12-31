from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.deadline import GenerationCancellationToken, GenerationCancelled
from hipengine.generation.qwen4_exp_gguf import Qwen4ExpGGUFTextGenerator
from hipengine.generation.registry import GenerationRequest, resolve_text_generator
from tests._fake_streaming import StreamsByDecode


@dataclass
class _Admission:
    """Stand-in for the context-admission record; only ``context_tokens`` is read."""

    context_tokens: int
    mode: str = "auto"


class _Tokenizer(StreamsByDecode):
    eos_token_id = 9

    def encode(self, text):
        return [1, 2] if text == "hello" else [3]

    def decode(self, ids, *, skip_special=False):
        del skip_special
        return ":".join(str(value) for value in ids)


class _Runner:
    max_sequence_length = 8

    def __init__(self):
        self.steps = []

    def prefill(self, tokens, **kwargs):
        self.steps.append(
            ("prefill", tuple(tokens), kwargs)
            if kwargs
            else ("prefill", tuple(tokens))
        )
        return SimpleNamespace(token_id=4)

    def step(self, token, **kwargs):
        self.steps.append(
            ("step", int(token), kwargs) if kwargs else ("step", int(token))
        )
        return SimpleNamespace(token_id={4: 5, 5: 9}.get(int(token), 9))

    def close(self):
        self.steps.append(("close",))


def test_qwen4_exp_generator_rejects_cancelled_request_before_runner_mutation() -> None:
    runner = _Runner()
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf", weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(), tokenizer=_Tokenizer(), runner=runner,
    )
    token = GenerationCancellationToken(); token.cancel()
    try:
        with pytest.raises(GenerationCancelled):
            generator.generate_detailed(_request(cancellation_token=token))
        assert runner.steps == []
    finally:
        generator.close()


def test_an_image_prompt_reaches_the_runner_with_its_rows_and_places() -> None:
    class VisionTokenizer(_Tokenizer):
        token_to_id = {"<|image_pad|>": 6, "<|video_pad|>": 7}
        chat_template = "{% for part in messages[0].content %}{{ part.text or '<|image_pad|>' }}{% endfor %}"

        def encode(self, text):
            assert text == "<|image_pad|>describe"
            return [6, 2]

    class Vision:
        def begin(self, pixels, *, video, key):
            assert not video
            rows = np.ones((pixels.shape[0] * pixels.shape[1] // 1024, 4), np.float32)
            return SimpleNamespace(step=lambda: 0, features=SimpleNamespace(embeddings=rows))

    runner = _Runner()
    runner.config, runner.max_sequence_length = SimpleNamespace(hidden_size=4), 80
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf", weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(), tokenizer=VisionTokenizer(), runner=runner,
    )
    picture = np.zeros((256, 256, 3), np.uint8)
    with pytest.raises(NotImplementedError, match="not attached"):
        generator.image_prompt("describe", picture)
    generator._vision_runner = Vision()
    try:
        prompt = generator.image_prompt("describe", picture)
        assert prompt.token_ids == (*[6] * 64, 2) and generator.count_multimodal_tokens("describe", picture) == 65
        output, = generator.generate_detailed(_request(prompts=(prompt,), max_tokens=2))
        assert output.generated_token_ids == (4, 5)
        kind, tokens, given = runner.steps[0]
        assert (kind, tokens) == ("prefill", prompt.token_ids)
        assert given["rope"][:, 62:].tolist() == [[0, 0, 8], [7, 7, 8], [6, 7, 8]]
        (offset, rows), = given["images"].runs(60, 5)
        assert offset == 0 and rows.shape == (4, 4)
    finally:
        generator._vision_runner = None
        generator.close()


def test_decode_telemetry_reports_uninitialized_unknown_and_live_state() -> None:
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf", weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(), tokenizer=_Tokenizer(), runner=_Runner(),
    )
    try:
        assert generator.decode_telemetry() == {
            "decode_path": "uninitialized", "ar_batch": None,
        }
        generator._resident_model_runner = SimpleNamespace()
        assert generator.decode_telemetry() == {
            "decode_path": "unknown", "ar_batch": None,
        }
        generator._resident_model_runner = SimpleNamespace(
            decode_telemetry=lambda: {
                "decode_path": "qwen4exp_full_model_ar_batch",
                "ar_batch": {"state_slots": 2, "step_widths": {"2": 4}},
            }
        )
        assert generator.decode_telemetry()["ar_batch"]["step_widths"] == {"2": 4}
    finally:
        generator._resident_model_runner = None
        generator.close()


def test_qwen4_exp_generator_exposes_tokenizer_control_surface() -> None:
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
        tokenizer=_Tokenizer(),
        runner=_Runner(),
    )
    try:
        assert generator.count_tokens("hello") == 2
        assert generator.tokenize("hello") == (1, 2)
        assert generator.detokenize((1, 2)) == "1:2"
    finally:
        generator.close()


def _request(**overrides):
    values = dict(
        prompts=("hello",),
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=False,
    )
    values.update(overrides)
    return GenerationRequest(**values)


def test_qwen4_exp_generators_are_registered_for_local_and_unsloth_q4() -> None:
    for quant in ("gguf_q4_k_m", "gguf_ud_q4_k_xl"):
        assert callable(
            resolve_text_generator(
                model="qwen4_exp_gguf",
                backend="hip_gfx1151",
                quant=quant,
            )
        )


def test_qwen4_exp_generator_closes_resident_when_runner_construction_fails(
    monkeypatch,
) -> None:
    events: list[str] = []

    class Resident:
        def close(self):
            events.append("resident.close")

    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.discover_gguf_files",
        lambda path: (path,),
    )
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.GGUFReader",
        lambda path: SimpleNamespace(info=SimpleNamespace()),
    )
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.build_qwen4_exp_gguf_tensor_map",
        lambda infos: SimpleNamespace(config=SimpleNamespace(context_length=4096)),
    )
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.plan_qwen4_exp_residency",
        lambda model_map, **kwargs: SimpleNamespace(),
    )
    # Context admission normally reads live device memory. Supplying a synthetic
    # runtime and admission keeps this construction-failure case on CPU instead
    # of reaching real HIP context admission.
    monkeypatch.setattr(
        "hipengine.core.hip.get_hip_runtime",
        lambda: SimpleNamespace(mem_get_info=lambda: (64 << 30, 64 << 30)),
    )
    monkeypatch.setattr(
        "hipengine.loading.qwen4_exp_context.resolve_qwen4_exp_context",
        lambda plan, **kwargs: _Admission(context_tokens=4096),
    )
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.materialize_qwen4_exp_weights",
        lambda readers, **kwargs: Resident(),
    )

    def fail_runner(*args, **kwargs):
        raise RuntimeError("injected runner allocation failure")

    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        fail_runner,
    )
    with pytest.raises(RuntimeError, match="injected"):
        Qwen4ExpGGUFTextGenerator(
            model_path="unused.gguf",
            weight_index=SimpleNamespace(),
            model_plugin=SimpleNamespace(),
            tokenizer=_Tokenizer(),
        )
    assert events == ["resident.close"]


def test_qwen4_exp_generator_runs_greedy_serial_and_stops_at_eos() -> None:
    runner = _Runner()
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
        backend="hip_gfx1151",
        tokenizer=_Tokenizer(),
        runner=runner,
    )

    (output,) = generator.generate_detailed(_request())

    assert output.text == "4:5"
    assert output.generated_token_ids == (4, 5, 9)
    assert output.finish_details.reason == "eos"
    assert runner.steps == [
        (
            "prefill", (1, 2),
            {"capture_logits": False, "capture_target_hidden": False},
        ),
        (
            "step", 4,
            {
                "capture_logits": False,
                "capture_target_hidden": False,
                "token_id_resident": True,
            },
        ),
        (
            "step", 5,
            {
                "capture_logits": False,
                "capture_target_hidden": False,
                "token_id_resident": True,
            },
        ),
    ]
    generator.close()
    assert runner.steps[-1] == ("close",)


def test_qwen4_exp_generator_accepts_exact_ids_and_length_finish() -> None:
    runner = _Runner()
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
        tokenizer=_Tokenizer(),
        runner=runner,
    )
    (output,) = generator.generate_detailed(
        _request(prompts=((7, 8),), max_tokens=1, ignore_eos=True)
    )
    assert output.generated_token_ids == (4,)
    assert output.finish_details.reason == "length"
    assert runner.steps[0] == (
        "prefill", (7, 8),
        {"capture_logits": False, "capture_target_hidden": False}
    )


def test_qwen4_exp_generator_rejects_excess_capacity() -> None:
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
        tokenizer=_Tokenizer(),
        runner=_Runner(),
    )
    with pytest.raises(ValueError, match="capacity"):
        generator.generate_detailed(_request(prompts=((1, 2, 3, 4, 5, 6),), max_tokens=3))
