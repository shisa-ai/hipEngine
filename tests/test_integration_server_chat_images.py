"""Images anywhere in a chat, for models that offer ``expand_prompt_images``."""

from __future__ import annotations

import base64
import io
import json
import re

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from hipengine.generation import FinishDetails, GenerationOutput, GenerationStreamChunk  # noqa: E402
from hipengine.generation.prompt_images import place_images, prompt_images  # noqa: E402
from hipengine.server import ServerConfig, create_app  # noqa: E402
from hipengine.server.multimodal import decode_image_data_url  # noqa: E402

IMAGE, ROW = 1, 2


class _Model:
    """Renders ``role:content`` lines, one token per word, and four rows per image."""

    supports_vision = True
    supports_grammar = False
    max_sequence_length = 200

    def __init__(self) -> None:
        self.prompts: list = []
        self.words = ["", "<image>", "<row>"]

    def render_chat_prompt(self, messages, *, tools=None, enable_thinking=None, add_generation_prompt=True, **_):
        lines = [f"tools={len(tools)}"] if tools else []
        for message in messages:
            message = message if isinstance(message, dict) else message.model_dump()
            content = message["content"]
            if isinstance(content, list):
                content = " ".join("<image>" if part["type"] == "image" else part["text"] for part in content)
            lines.append(f"{message['role']}: {content}")
        return "\n".join(lines) + "\nassistant:"

    def tokenize(self, text):
        ids = []
        for word in str(text).split():
            if word not in self.words:
                self.words.append(word)
            ids.append(self.words.index(word))
        return tuple(ids)

    def count_tokens(self, text):
        return len(self.tokenize(text))

    def expand_prompt_images(self, ids, images):
        for image in images:
            if image.size[0] > 50 * image.size[1]:
                raise ValueError("this model needs an aspect ratio of at most 50")
        return place_images(ids, images, placeholder=IMAGE, row_token=ROW, tokens=lambda image: [ROW] * 4)

    def _finish(self, prompt):
        self.prompts.append(prompt)
        return dict(finish_details=FinishDetails(reason="eos"), generated_token_ids=(7, 8))

    def generate_detailed(self, prompts, sampling_params):
        return [GenerationOutput(text="a cat", prompt_tokens=len(p), **self._finish(p)) for p in prompts]

    def generate(self, prompts, sampling_params):
        return [output.text for output in self.generate_detailed(prompts, sampling_params)]

    def stream(self, prompts, sampling_params):
        prompt = prompts if not isinstance(prompts, (list, tuple)) else prompts[0]
        yield GenerationStreamChunk(text="a ")
        yield GenerationStreamChunk(text="cat", **self._finish(prompt))

    def close(self):
        pass


def _client(model=None, **config) -> tuple[_Model, TestClient]:
    model = model or _Model()
    app = create_app(
        ServerConfig(model="fake-path", served_model_name="m", eager_load=False, startup_chat_smoke=False,
                     startup_scratch_probe=False, max_context_tokens=200, **config),
        llm=model,
    )
    return model, TestClient(app)


def _url(shade=0, size=(6, 4), kind="PNG", mode="RGB", **options) -> str:
    buffer = io.BytesIO()
    color = shade if isinstance(shade, tuple) else (shade,) * len(mode)
    Image.new(mode, size, color).save(buffer, format=kind, **options)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def _part(*args, **kwargs) -> dict:
    return {"type": "image_url", "image_url": {"url": _url(*args, **kwargs)}}


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]


def _agent_turn() -> list[dict]:
    """How the Pi agent returns a screenshot: a tool result, then a user message that holds the image."""

    call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    return [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [_text("look at this:"), _part(10), _text("and the file")]},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "(see attached image)"},
        {"role": "user", "content": [_text("Attached image(s) from tool result:"), _part(20, kind="JPEG")]},
    ]


def _deltas(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]


@pytest.mark.parametrize("stream", [False, True])
def test_an_agent_turn_with_images_uses_the_normal_chat_path(stream) -> None:
    model, client = _client()
    with client:
        response = client.post("/v1/chat/completions", json={
            "model": "m", "messages": _agent_turn(), "tools": TOOLS, "stream": stream, "max_tokens": 9,
            "stream_options": {"include_usage": True} if stream else None,
        })
    assert response.status_code == 200, response.text
    if stream:
        events = _deltas(response)
        text = "".join(e["choices"][0]["delta"].get("content") or "" for e in events if e["choices"])
        usage = next(e["usage"] for e in reversed(events) if e.get("usage"))
    else:
        text, usage = response.json()["choices"][0]["message"]["content"], response.json()["usage"]
    assert text == "a cat"
    (prompt,) = model.prompts
    images = prompt_images(prompt)
    assert [int(span.image.pixels[0, 0, 0]) for span in images.spans] == [10, 20]
    # Each image sits where its message put it, and its rows count as prompt tokens.
    assert "look at this: <image> and the file" in prompt.source_text and "tools=1" in prompt.source_text
    words = [model.words[token] for token in prompt]
    assert words[images.spans[0].start - 1] == "this:" and words[images.spans[0].end] == "and"
    assert len(prompt) == images.length == len(prompt.source_text.split()) + 2 * 3 == usage["prompt_tokens"]


def test_the_default_output_limit_counts_image_rows() -> None:
    model, client = _client(chat_default_max_tokens=None)
    limits = []
    generate = model.generate_detailed
    model.generate_detailed = lambda prompts, sampling: (limits.append(sampling.max_tokens), generate(prompts, sampling))[1]
    with client:
        for content in ("hi", [_part(), _text("hi")]):
            response = client.post("/v1/chat/completions", json={
                "model": "m", "messages": [{"role": "user", "content": content}]})
            assert response.status_code == 200, response.text
    assert limits[0] - limits[1] == 4


def test_token_diagnostics_count_image_rows() -> None:
    _, client = _client()
    messages = [{"role": "user", "content": [_part(), _text("hi")]}]
    with client:
        count = client.post("/v1/hipengine/count_tokens", json={"messages": messages}).json()
        fit = client.post("/v1/hipengine/fit_context", json={"messages": messages, "max_tokens": 4}).json()
    # "user:", four rows, "hi", "assistant:"
    assert count["token_count"] == fit["prompt_tokens"] == 7


def test_a_prompt_too_long_with_its_images_is_refused_as_text_is() -> None:
    model, client = _client()
    with client:
        response = client.post("/v1/chat/completions", json={
            "model": "m", "max_tokens": 4,
            "messages": [{"role": "user", "content": [_part(shade) for shade in range(50)]}]})
    assert response.status_code == 400 and not model.prompts
    assert "maximum context length is 200 tokens" in response.json()["error"]["message"]


def test_a_stored_session_keeps_its_images() -> None:
    model, client = _client()
    session = {"id": "s", "commit": "append_all"}
    with client:
        for content in ([_part(30), _text("one")], "two"):
            response = client.post("/v1/chat/completions", json={
                "model": "m", "max_tokens": 4, "session": session, "messages": [{"role": "user", "content": content}]})
            assert response.status_code == 200, response.text
    assert [int(span.image.pixels[0, 0, 0]) for span in prompt_images(model.prompts[1]).spans] == [30]
    assert "one" in model.prompts[1].source_text and "two" in model.prompts[1].source_text


@pytest.mark.parametrize(("part", "message"), [
    ({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}, "remote URLs are not fetched"),
    ({"type": "image_url", "image_url": {}}, "must be inline"),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}, "not valid base64"),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, "not a readable"),
    ({"type": "image_url", "image_url": {"url": _url()[:-60]}}, "damaged|not a readable|base64"),
    ({"type": "image_url", "image_url": {"url": _url(kind="BMP").replace("bmp", "png")}}, "not a readable"),
    (_part(size=(2, 200)), "aspect ratio"),
    (_part(size=(5000, 4000)), "limit of 16777216 pixels"),
])
def test_an_unreadable_image_is_the_clients_error(part, message) -> None:
    model, client = _client()
    with client:
        response = client.post("/v1/chat/completions", json={
            "model": "m", "stream": True,
            "messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": [_text("x"), part]}]})
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert re.search(message, error["message"]) and error["param"].startswith("messages") and not model.prompts


def test_other_parts_beside_an_image_are_refused() -> None:
    _, client = _client()
    with client:
        for part in ({"type": "input_audio"}, {"type": "video_frames", "frames": [_url()]}, {"type": "image"}):
            response = client.post("/v1/chat/completions", json={
                "model": "m", "messages": [{"role": "user", "content": [_part(), part]}]})
            assert response.status_code == 400 and "messages[0].content[1]" == response.json()["error"]["param"]
        # The placeholder the server renders is not something a client can send.
        response = client.post("/v1/chat/completions", json={
            "model": "m", "messages": [{"role": "user", "content": [{"type": "image"}]}]})
        assert response.status_code == 400


def test_a_model_that_reads_video_frames_gets_them_as_one_video() -> None:
    from hipengine.generation.prompt_images import PromptVideo

    model = _Model()
    model.reads_video_frames = True
    render = model.render_chat_prompt
    model.render_chat_prompt = lambda messages, **given: render([
        {**m, "content": [{**part, "type": "image"} if part["type"] == "video" else part for part in m["content"]]}
        for m in (m if isinstance(m, dict) else m.model_dump() for m in messages)], **given)
    _, client = _client(model)
    with client:
        def ask(*frames):
            return client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": [
                _part(), _text("then"), {"type": "video_frames", "frames": list(frames)}]}]})

        assert ask(_url(1), _url(2)).status_code == 200
        first, second = (span.image for span in prompt_images(model.prompts[0]).spans)
        assert not isinstance(first, PromptVideo) and isinstance(second, PromptVideo)
        assert second.pixels.shape == (2, 4, 6, 3) and second.size == (4, 6)
        for frames in ((), (_url(1), _url(1, size=(2, 2)))):
            refused = ask(*frames)
            assert refused.status_code == 400 and refused.json()["error"]["param"] == "messages[0].content[2]"
        parts = client.get("/v1/hipengine/capabilities").json()["features"]["multimodal"]["content_parts"]
        assert "video_frames" in parts


def test_drafting_named_by_the_request_is_refused_and_automatic_drafting_steps_aside() -> None:
    from hipengine.server.errors import SpeculationRefused
    from hipengine.server.speculation_intent import SpeculationIntent
    from hipengine.server.speculation_routing import _generation_route_for_request

    model = _Model()
    ids, placed = model.expand_prompt_images((IMAGE,), [_decoded(_url())])
    from hipengine.generation import PreparedPromptInput

    def route(**intent):
        return _generation_route_for_request(
            ServerConfig(model="m"), SpeculationIntent(**intent), engine=model, sampling=None,
            prompts=(PreparedPromptInput("x", ids, media=placed),))

    assert route() == ("default", None)
    for intent in ({"mtp": True}, {"provider": True}):
        with pytest.raises(SpeculationRefused, match="images"):
            route(**intent)


def _decoded(url: str):
    from hipengine.generation.prompt_images import PromptImage

    return PromptImage(decode_image_data_url(url, max_pixels=1 << 20, max_bytes=1 << 20))


def test_images_decode_upright_and_on_white() -> None:
    def decode(url):
        return decode_image_data_url(url, max_pixels=1 << 20, max_bytes=1 << 20)

    for kind in ("PNG", "JPEG", "WEBP", "GIF"):
        pixels = decode(_url(200, kind=kind))
        assert pixels.shape == (4, 6, 3) and pixels.dtype == np.uint8 and abs(int(pixels.mean()) - 200) <= 2
    assert decode(_url((0, 0, 0, 0), mode="RGBA")).min() == 255
    assert decode(_url((9, 0, 0, 255), mode="RGBA"))[0, 0].tolist() == [9, 0, 0]
    assert decode(_url(7, mode="L"))[0, 0].tolist() == [7, 7, 7]
    sideways = Image.Exif()
    sideways[0x0112] = 6
    assert decode(_url(kind="JPEG", exif=sideways)).shape == (6, 4, 3)
    with pytest.raises(ValueError, match="limit of 10 bytes"):
        decode_image_data_url(_url(), max_pixels=1 << 20, max_bytes=10)


def test_capabilities_describe_images_in_conversations() -> None:
    _, client = _client(vision_max_pixels=1_000_000)
    with client:
        scope = client.get("/v1/hipengine/capabilities").json()["features"]["multimodal"]
    assert scope["available"] and scope["bounds"]["max_pixels"] == 1_000_000
    assert "image/jpeg" in scope["image_formats"] and not {"stream", "tools", "session"} & set(scope["unsupported"])
