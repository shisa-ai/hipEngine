"""Pictures in the prompts of the real Qwen4-35B: shared steps, draft checks and stored prefixes go on from the same places."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.test_live_qwen4exp_staged_f32_interface import _hip_available, _unwrap

FOLDER = Path("/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL")
MODEL, VISION = FOLDER / "UD-Q4_K_XL", FOLDER / "mmproj-BF16.gguf"

pytestmark = pytest.mark.skipif(
    not (_hip_available() and MODEL.is_dir() and VISION.exists()), reason="requires ROCm, Qwen4-35B and its mmproj")


# Test teardown restores kernel registrations and profile bindings after each case.
@pytest.fixture
def llm(loom_backend):
    from hipengine import LLM

    llm = LLM(str(MODEL), backend=loom_backend, execution_profile="production", vision_model=str(VISION),
              max_sequence_length=4096, max_active_requests=2, prefix_cache="radix")
    yield llm
    llm.close()


def _picture(height: int, width: int) -> np.ndarray:
    """A red disc on white."""

    rows, columns = np.ogrid[:height, :width]
    disc = (rows - height / 2) ** 2 + (columns - width / 2) ** 2 < (min(height, width) / 3) ** 2
    return np.where(disc[..., None], np.array([220, 20, 20], np.uint8), np.uint8(255))


def _keys(owner, first: int, count: int) -> np.ndarray:
    """The stored keys of some positions. They are stored after their rotation, so they show the place of each."""

    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr

    attention, config = owner.attention_states[0], owner.config
    blocks = np.atleast_2d(attention.block_host)[0]  # Of the only request.
    width = int(config.attention_kv_head_count) * int(config.attention_key_length)
    bits = np.empty((count, width), np.uint16)
    for row, position in enumerate(range(first, first + count)):
        at = int(blocks[position // attention.block_size]) * attention.block_size + position % attention.block_size
        copy_device_to_host(host_array_ptr(bits[row]), DeviceBuffer(attention.key_cache.ptr + at * width * 2, width * 2),
                            width * 2, runtime=get_hip_runtime())
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _cosine(rows: np.ndarray, others: np.ndarray) -> np.ndarray:
    return np.sum(rows * others, 1) / np.linalg.norm(rows, axis=1) / np.linalg.norm(others, axis=1)


@pytest.mark.parametrize("before", [30, 2400])  # Beyond 2,051 tokens a step also selects blocks of the prompt.
def test_shared_steps_and_checks_stand_where_those_of_a_single_request_do(llm, before) -> None:
    from hipengine import SamplingParams

    llm.generate(["Hi"], SamplingParams(max_tokens=2, temperature=0))  # Builds the shared batch.
    generator = _unwrap(llm._get_text_generator())
    runner, batch = generator.runner, generator._resident_model_runner._ar_batch._batch
    filler = generator.detokenize(generator.tokenize(
        " ".join(f"Shelf {index} holds {index * 13 % 89} jars." for index in range(400)))[:before])
    prompt = generator.image_prompt(f"{filler}\n<|image_pad|>\nWhat is in this picture?", _picture(256, 512))
    answer = generator.tokenize("The picture shows a red disc on a white ground")[:5]
    images, places = generator._prompt_images(prompt)
    runner.prefill(prompt.token_ids, images=images, rope=places)
    length = len(prompt)

    def shared(*, forget: bool) -> np.ndarray:
        owner = batch.admit(0, positions=length + 16)
        try:
            batch.import_prefilled(0, owner, source=runner)
            assert batch.admission(0, owner).rope_shift == places.max() + 1 - length == -112
            if forget:
                batch.admission(0, owner).rope_shift = 0
            batch.step([answer[0]], slots=[0], owners=[owner])
            batch.check([(0, owner, answer[1:4])])
            batch.commit_check([3])
            batch.step([answer[4]], slots=[0], owners=[owner])
            return _keys(batch, length, 5)
        finally:
            batch.release(0, owner)

    right, wrong = shared(forget=False), shared(forget=True)
    for token in answer:
        runner.step(token)
    single = _keys(runner, length, 5)
    assert _cosine(right, single).min() > 0.999 and _cosine(wrong, single).max() < 0.99
    # And the prompt pass puts the same tokens there when it reads them itself.
    more = np.tile(places.max() + 1 + np.arange(5), (3, 1))
    runner.prefill((*prompt.token_ids, *answer), images=images, rope=np.concatenate([places, more], 1))
    assert _cosine(_keys(runner, length, 5), single).min() > 0.999


def test_answers_and_reuse_with_pictures(llm) -> None:
    from hipengine import SamplingParams

    def ask(prompt):
        output, = llm.generate_detailed([prompt], SamplingParams(max_tokens=12, temperature=0))
        return output.text.lower(), output.telemetry.diagnostics["prefix_cache"]["reused_tokens"]

    generator = _unwrap(llm._get_text_generator())

    def prompt(picture, question):
        chat = generator.render_chat_prompt([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": f"{question} Answer in a few words."}]}], enable_thinking=False)
        return generator.image_prompt(chat, picture)

    disc, blue = _picture(1024, 1024), _picture(1024, 1024)[..., ::-1].copy()
    assert generator.count_multimodal_tokens("Hi", disc) > 1024
    text, reused = ask(prompt(disc, "Which shape is it?"))
    assert "circle" in text and reused == 0
    assert "red" in ask(prompt(disc, "Which colour does it have?"))[0]
    text, reused = ask(prompt(disc, "Which colour is the shape?"))
    assert "red" in text and reused > 1024
    text, reused = ask(prompt(blue, "Which colour is the shape?"))
    assert "blue" in text and reused == 0
    output = llm.generate_multimodal_detailed("Is there a circle?", disc, SamplingParams(max_tokens=200, temperature=0))
    assert "circle" in output.text.lower() and output.prompt_tokens > 1024
