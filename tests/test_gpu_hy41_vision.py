"""Hy4.1 images end to end on a synthetic checkpoint."""
from __future__ import annotations

import base64
import json
import struct
import zlib
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from tests._hy41_checkpoint import checkpoint, config, tokenizer_files
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("hy41v")
    checkpoint(path, config(sparse=True, dfly=True, vision=True))
    tokenizer_files(path)
    return path


def picture(seed, height=96, width=160):
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


def test_image_rows_replace_token_embeddings(model):
    """Rows equal to some tokens' embeddings, at text positions, behave as those tokens."""
    from hipengine import LLM
    from hipengine.runtime.hy4_device import Hy4DeviceSession
    from hipengine.generation.prompt_images import ImageRows, ImageSpan, PromptImage, PromptImages
    from hipengine.runtime.hy4_multimodal import Hy4Media

    with closing(LLM(str(model), backend="hip_gfx1151", max_sequence_length=1024, execution_profile="strict")) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        # Engram reads token IDs, which differ here by design.
        cfg = replace(gen.model.config, engram=replace(gen.model.config.engram, layers=()))
        embedding = gen.model.weights["token_embd.weight"][1]
        table = (embedding.payload().view("<u2").astype("<u4") << 16).view("<f4").reshape(embedding.shape)
        ids = np.random.default_rng(1).integers(0, 58, 620)
        masked = ids.copy()
        masked[500:540] = 60  # Crosses a chunk boundary at 512.
        plain = np.tile(np.arange(610), (3, 1))
        shifted = plain.copy()
        shifted[2, 500:540] += 7

        def run(tokens, media=None):
            with closing(Hy4DeviceSession(cfg, gen.weights, gen.engram, 620, prompt_length=610)) as s:
                if media is not None:
                    s.set_media(media)
                out = [s.prefill_chunk(tokens[:512]), s.prefill_chunk(tokens[512:610])]
                return np.stack(out + [s.step(int(t)) for t in tokens[610:]])

        span = ImageSpan(PromptImage(picture(0)), 500, 540, np.arange(500, 540))
        rows = ImageRows(PromptImages(610, (span,)), lambda image: table[ids[500:540]], table.shape[1])
        expected = run(ids)
        np.testing.assert_array_equal(run(masked, Hy4Media(rows, plain, (12, 10, 10))), expected)
        assert np.abs(run(masked, Hy4Media(rows, shifted, (12, 10, 10))) - expected).max() > 1e-3


def test_public_image_generation(model):
    from hipengine import LLM, SamplingParams

    params = SamplingParams(max_tokens=12, temperature=0, ignore_eos=True)
    media = {"items": [{"type": "image", "data": picture(0)}, {"type": "image", "data": picture(1, 64, 64)}]}
    with closing(LLM(str(model), max_sequence_length=1024)) as llm:
        prompt = "compare <s1> with <s1> please"
        first, again = (llm.generate_multimodal_detailed(prompt, media, params) for _ in range(2))
        assert first.generated_token_ids == again.generated_token_ids and len(first.generated_token_ids) == 12
        # Each merged row of patches ends with a newline row.
        words = len(llm._get_text_generator().tokenize(prompt)) - 2
        assert first.prompt_tokens == words + 3 * 6 + 2 * 3 == llm.count_multimodal_tokens(prompt, media)
        gen = llm._get_text_generator()
        assert gen._vision is not None and gen.execution_profile == "production"
        # Text without a placeholder goes through the chat template.
        assert llm.generate_multimodal_detailed("what is it", picture(0), params).prompt_tokens == 10 + 18
        with pytest.raises(ValueError, match="positions but context is"):
            llm.generate_multimodal_detailed("x", picture(0, 1024, 1024), params)

        # Production features follow the FP32 reference.
        from hipengine.kernels.cpu_reference.hy4_vision import forward
        from hipengine.loading.hy4_vision import preprocess_image

        for span in gen._image_prompt(prompt, media).media.spans:
            got = gen._encode_image(span.image, None)
            ref = forward(gen.model.vision, preprocess_image(span.image.pixels, gen.model.vision.config),
                          dtype=np.float64)
            assert np.linalg.norm(got - ref) < 2e-3 * np.linalg.norm(ref)


def png(pixels):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    h, w, _ = pixels.shape
    raw = b"".join(b"\0" + row.tobytes() for row in pixels)
    body = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(body).decode()


def test_server_answers_an_image_request(model):
    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app

    app = create_app(ServerConfig(model=str(model), served_model_name="hy41", max_context_tokens=1024))
    content = [{"type": "text", "text": "what is "}, {"type": "image_url", "image_url": {"url": png(picture(0))}},
               {"type": "text", "text": " showing"}]
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "hy41", "messages": [{"role": "user", "content": content}], "max_tokens": 6, "temperature": 0})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["usage"]["prompt_tokens"] == 8 + 18 + 8


def test_server_reads_an_image_added_by_a_later_turn(model):
    """A streamed turn after a picture reuses its rows, and answers as a server that sees both anew."""
    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app

    def shown(text, *shape):
        return {"role": "user", "content": [{"type": "text", "text": text},
                                            {"type": "image_url", "image_url": {"url": png(picture(*shape))}}]}

    # 520 rows, so that the first stored chunk of 512 tokens ends inside the picture.
    first = [shown("what is ", 0, 640, 800)]
    later = [*first, {"role": "assistant", "content": "showing"}, shown("compare with ", 1, 320, 480)]

    def ask(client, messages):
        body = {"model": "hy41", "messages": messages, "max_tokens": 6, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}}
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200, response.text
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
        deltas = [event["choices"][0]["delta"] for event in events if event["choices"]]
        text = "".join((d.get("reasoning_content") or "") + (d.get("content") or "") for d in deltas)
        usage = next(event["usage"] for event in reversed(events) if event.get("usage"))
        return text, usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

    def serve():
        return TestClient(create_app(ServerConfig(model=str(model), served_model_name="hy41", max_context_tokens=2048)))

    with serve() as client:
        ask(client, first)
        text, length, reused = ask(client, later)
    with serve() as client:
        assert ask(client, later) == (text, length, 0)
    assert reused == 512


def test_server_separates_reasoning_the_prompt_opened(model, tmp_path):
    """A template that opens the thinking block leaves no opening marker in the output."""
    from fastapi.testclient import TestClient

    from hipengine.chat.hy4 import HY4_THINK_OPEN
    from hipengine.server import ServerConfig, create_app

    for item in model.iterdir():
        if item.name != "chat_template.jinja":
            (tmp_path / item.name).symlink_to(item)
    template = (model / "chat_template.jinja").read_text()
    (tmp_path / "chat_template.jinja").write_text(template + HY4_THINK_OPEN)
    content = [{"type": "image_url", "image_url": {"url": png(picture(0))}}, {"type": "text", "text": "what"}]
    with TestClient(create_app(ServerConfig(model=str(tmp_path), served_model_name="hy41",
                                            max_context_tokens=1024))) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "hy41", "messages": [{"role": "user", "content": content}], "max_tokens": 6, "temperature": 0})
    assert response.status_code == 200, response.text
    message = response.json()["choices"][0]["message"]
    assert message["reasoning_content"] and not message["content"]
