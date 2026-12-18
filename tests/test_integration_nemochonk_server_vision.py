"""NemoChonk image chat through the shared OpenAI-compatible HTTP route."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
from PIL import Image  # noqa: E402

from hipengine.generation import FinishDetails, GenerationOutput  # noqa: E402
from hipengine.generation.nemochonk import render_nemochonk_chat_prompt  # noqa: E402
from hipengine.generation.nemochonk_multimodal import NEMOCHONK_IMAGE_MARKER  # noqa: E402
from hipengine.tokenization.nemochonk import TekkenTokenizer  # noqa: E402
from tests._nemochonk_tiny import write_tiny_tekken  # noqa: E402
from tests.test_integration_surya_server_multimodal import _client, _engine  # noqa: E402


class _NemochonkVisionGenerator:
    """Fake serving surface using the real Mistral v15 renderer and marker."""

    supports_vision = True
    vision_prompt_marker = NEMOCHONK_IMAGE_MARKER
    vision_media_input = "items"
    vision_uses_chat_template = True
    vision_max_pixels = 1540 * 1540
    chat_template_family = "mistral_v15"
    max_sequence_length = 1024

    def __init__(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        tekken = write_tiny_tekken(model_dir, vocab_size=1256)
        self.tokenizer = TekkenTokenizer.from_file(tekken)
        self.image_id = int(self.tokenizer.special_token_ids["[IMG]"])
        self.calls = []

    def render_chat_prompt(
        self, messages, *, tools=None, enable_thinking=True, add_generation_prompt=True, **kwargs
    ):
        return render_nemochonk_chat_prompt(
            messages,
            self.tokenizer,
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_generation_prompt,
            special_markers={NEMOCHONK_IMAGE_MARKER: self.image_id},
        )

    def tokenize(self, text):
        return tuple(text.token_ids) if hasattr(text, "token_ids") else tuple(self.tokenizer.encode(str(text)))

    def count_tokens(self, text):
        return len(self.tokenize(text))

    def count_multimodal_tokens(self, prompt, media):
        assert len(media["items"]) == 1
        assert tuple(prompt.token_ids).count(self.image_id) == 1
        # 4x4 merged tokens + break/end layout + surrounding text.
        return len(prompt.token_ids) + 4

    def generate_multimodal_detailed(self, prompt, media, request):
        self.calls.append((prompt, media, request))
        return GenerationOutput(
            text="blue",
            generated_token_ids=(7,),
            prompt_tokens=len(prompt.token_ids) + 4,
            finish_details=FinishDetails(reason="eos", eos_token_id=2, length_limit=1),
        )

    def close(self):
        pass


def _png_url(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize("default_cap", [None, 100])
def test_nemochonk_http_image_chat_keeps_structured_prompt_and_budget(tmp_path, default_cap):
    generator = _NemochonkVisionGenerator(tmp_path)
    image = np.full((4, 6, 3), (0, 0, 255), dtype=np.uint8)
    with _client(
        _engine(generator),
        model="nemochonk",
        chat_default_max_tokens=default_cap,
        max_context_tokens=1024,
    ) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "nemochonk",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Which color?"},
                            {"type": "image_url", "image_url": {"url": _png_url(image)}},
                        ],
                    }
                ],
                "temperature": 0,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "blue"
    assert body["hipengine"]["multimodal"] is True
    assert body["usage"]["prompt_tokens"] == len(generator.calls[0][0].token_ids) + 4
    prompt, media, request = generator.calls[0]
    assert hasattr(prompt, "token_ids")
    assert tuple(prompt.token_ids).count(generator.image_id) == 1
    np.testing.assert_array_equal(media["items"][0]["data"], image)
    expected = 1024 - body["usage"]["prompt_tokens"] - 1
    if default_cap is not None:
        expected = min(default_cap, expected)
    assert request.max_tokens == expected


def test_nemochonk_http_image_chat_rejects_tools(tmp_path):
    generator = _NemochonkVisionGenerator(tmp_path)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    with _client(_engine(generator), model="nemochonk", max_context_tokens=1024) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "nemochonk",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": _png_url(image)}},
                        ],
                    }
                ],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            },
        )
    assert response.status_code == 400
    assert not generator.calls
