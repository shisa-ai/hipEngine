"""Hy4.1 images end to end on a synthetic checkpoint."""
from __future__ import annotations

import base64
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

        rows = ((500, table[ids[500:540]]),)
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
        with pytest.raises(ValueError, match="exceeds the context"):
            llm.generate_multimodal_detailed("x", picture(0, 1024, 1024), params)

        # Production features follow the FP32 reference.
        from hipengine.kernels.cpu_reference.hy4_vision import forward

        images, _, _ = gen._image_prompt(prompt, media)
        for image, got in zip(images, gen._encode_images(images, None), strict=True):
            ref = forward(gen.model.vision, image, dtype=np.float64)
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
    assert body["hipengine"]["multimodal"] and body["usage"]["prompt_tokens"] == 8 + 18 + 8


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
