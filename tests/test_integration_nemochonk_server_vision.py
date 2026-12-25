"""NemoChonk images in a conversation, through the chat route and the real Mistral v15 renderer."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
from PIL import Image  # noqa: E402

from hipengine.generation import FinishDetails, GenerationOutput  # noqa: E402
from hipengine.generation.nemochonk import render_nemochonk_chat_prompt  # noqa: E402
from hipengine.generation.nemochonk_multimodal import expand_nemochonk_images  # noqa: E402
from hipengine.generation.prompt_images import prompt_images  # noqa: E402
from hipengine.models.nemochonk import parse_nemochonk_spec  # noqa: E402
from hipengine.tokenization.nemochonk import TekkenTokenizer  # noqa: E402
from tests._nemochonk_tiny import tiny_params, write_tiny_tekken  # noqa: E402
from tests.test_integration_surya_server_multimodal import _client, _engine  # noqa: E402


class _NemochonkVisionGenerator:
    supports_vision = True
    chat_template_family = "mistral_v15"
    max_sequence_length = 1024

    def __init__(self, tmp_path):
        tekken = write_tiny_tekken(tmp_path, vocab_size=1256)
        self.tokenizer = TekkenTokenizer.from_file(tekken)
        self.vision = parse_nemochonk_spec(tiny_params(with_vision=True, vocab_size=1256)).vision
        self.requests = []

    def render_chat_prompt(self, messages, **options):
        options = {name: options[name] for name in ("tools", "enable_thinking", "add_generation_prompt")
                   if name in options}
        return render_nemochonk_chat_prompt(messages, self.tokenizer, **options)

    def tokenize(self, text):
        return tuple(text.token_ids) if hasattr(text, "token_ids") else tuple(self.tokenizer.encode(str(text)))

    def count_tokens(self, text):
        return len(self.tokenize(text))

    def expand_prompt_images(self, ids, images):
        return expand_nemochonk_images(ids, images, self.vision)

    def generate_detailed(self, request):
        self.requests.append(request)
        return [GenerationOutput(text="blue", generated_token_ids=(7,), prompt_tokens=len(request.prompts[0]),
                                 finish_details=FinishDetails(reason="eos"))]

    def close(self):
        pass


def _url(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize("tools", [False, True])
def test_images_of_a_conversation_become_image_tokens_in_place(tmp_path, tools):
    generator = _NemochonkVisionGenerator(tmp_path)
    shades = [np.full((8, 8, 3), shade, np.uint8) for shade in (10, 20)]
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "literal [IMG] and "}, {"type": "image_url", "image_url": {"url": _url(shades[0])}}]},
        {"role": "assistant", "content": "seen"},
        {"role": "user", "content": [
            {"type": "text", "text": "Attached image(s) from tool result:"},
            {"type": "image_url", "image_url": {"url": _url(shades[1])}}]},
    ]
    body = {"model": "nemochonk", "messages": messages, "temperature": 0, "max_tokens": 8}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    with _client(_engine(generator), model="nemochonk", max_context_tokens=1024) as client:
        response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "blue"
    (prompt,) = generator.requests[0].prompts
    assert response.json()["usage"]["prompt_tokens"] == len(prompt)
    images, special = prompt_images(prompt), generator.tokenizer.special_token_ids
    assert [int(span.image.pixels[0, 0, 0]) for span in images.spans] == [10, 20]
    # Every image token belongs to an image: the one spelled in the text stayed text.
    places = [index for index, token in enumerate(prompt) if token == special["[IMG]"]]
    assert places == [int(row) for span in images.spans for row in span.rows]
    assert all(prompt[span.end - 1] == generator.vision.image_end_token_id for span in images.spans)
    assert prompt[images.spans[0].end] == special["[/INST]"] and (special["[AVAILABLE_TOOLS]"] in prompt) == tools
