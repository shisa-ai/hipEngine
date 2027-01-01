"""Images of a prompt: placement, content tags and rows encoded on demand."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hipengine.generation.prompt_images import (
    ImageRows, ImageSpan, PromptImage, PromptImages, RecentImages, place_images, prompt_images,
)
from hipengine.generation.registry import PreparedPromptInput


def _image(shade: int, height: int = 2, width: int = 3) -> PromptImage:
    return PromptImage(np.full((height, width, 3), shade, np.uint8))


def _place(ids, images):
    """A start token 8, two rows of 9 closed by a break 7."""

    return place_images(ids, images, placeholder=5, row_token=9, tokens=lambda image: [8, 9, 9, 7, 9, 9, 7])


def test_placeholders_grow_into_the_tokens_of_their_images() -> None:
    first, second = _image(1), _image(2)
    ids, placed = _place((1, 5, 2, 5), (first, second))
    assert ids == (1, 8, 9, 9, 7, 9, 9, 7, 2, 8, 9, 9, 7, 9, 9, 7) and placed.length == 16
    assert [(s.image, s.start, s.end, s.rows.tolist()) for s in placed.spans] == [
        (first, 1, 8, [2, 3, 5, 6]), (second, 9, 16, [10, 11, 13, 14])]
    assert placed.tags.tolist() == [0, *[first.tag] * 7, 0, *[second.tag] * 7]
    assert first.tag == _image(1).tag != second.tag != _image(2, 3, 2).tag
    for ids in ((1, 5), (5, 5, 5)):
        with pytest.raises(ValueError, match="placeholders for 2 images"):
            _place(ids, (first, second))


def test_rows_are_encoded_when_reached_and_dropped_when_passed() -> None:
    encoded = []

    def encode(image):
        encoded.append(int(image.pixels[0, 0, 0]))
        return np.arange(4)[:, None] * np.ones((1, 2)) + 10 * encoded[-1]

    _, placed = _place((1, 5, 2, 5), (_image(1), _image(2)))
    rows = ImageRows(placed, encode, 2)

    def cut(first, count):
        return [(offset, run[:, 0].tolist()) for offset, run in rows.runs(first, count)]

    assert cut(0, 2) == [] and encoded == [1]
    assert cut(0, 4) == [(2, [10, 11])]
    assert cut(3, 6) == [(0, [11]), (2, [12, 13])] and encoded == [1]
    assert cut(8, 8) == [(2, [20, 21]), (5, [22, 23])] and encoded == [1, 2] and len(rows._ready) == 1
    # A prompt that resumes behind the first image never encodes it.
    encoded.clear()
    rows = ImageRows(placed, encode, 2)
    assert cut(8, 8) and encoded == [2]


def test_what_a_tag_names_cannot_change() -> None:
    """MERGE-R2: the caller goes on using its arrays."""

    source, staging, positions = np.zeros((2, 3, 3), np.uint8), np.empty((4, 2), np.float32), np.array([1, 2, 3, 4])
    recent, encoded = RecentImages(), []

    def encode(image):
        encoded.append(int(image.pixels[0, 0, 0]))
        staging[:] = image.pixels[0, 0, 0]  # An encoder may use its output buffer again.
        return staging

    def read(image):
        placed = PromptImages(6, (ImageSpan(image, 0, 6, positions),))
        return placed, ImageRows(placed, encode, 2, recent)

    def values(rows):
        return [(offset, float(run[0, 0]), len(run)) for offset, run in rows.runs(0, 6)]

    black = PromptImage(source)
    placed, rows = read(black)
    tags = placed.tags
    assert values(rows) == [(1, 0.0, 4)]
    source[:], positions[:] = 255, 0
    white = PromptImage(source)
    assert black.tag == PromptImage(np.zeros((2, 3, 3), np.uint8)).tag != white.tag and not black.pixels.any()
    positions[:] = [1, 2, 3, 4]
    assert values(read(white)[1]) == [(1, 255.0, 4)] and encoded == [0, 255]
    assert values(rows) == values(read(black)[1]) == [(1, 0.0, 4)] and encoded == [0, 255]
    (_, kept), = rows.runs(0, 6)
    for array in (black.pixels, placed.spans[0].rows, tags, kept):
        with pytest.raises(ValueError):
            array[:] = 1
        with pytest.raises(ValueError):
            array.flags.writeable = True


@pytest.mark.parametrize("view", [lambda a: a[::-1], lambda a: a[:, ::2], lambda a: np.asfortranarray(a)])
def test_an_image_from_a_view_keeps_its_pixels(view) -> None:
    pixels = view(np.random.default_rng(1).integers(0, 256, (4, 6, 3), np.uint8))
    image = PromptImage(pixels)
    np.testing.assert_array_equal(image.pixels, pixels)
    assert image.pixels.flags.c_contiguous and image.tag == PromptImage(pixels.copy()).tag


def test_an_image_read_lately_is_not_encoded_again() -> None:
    encoded = []

    def encode(image):
        encoded.append(int(image.pixels[0, 0, 0]))
        return np.full((4, 2), encoded[-1], np.float32)

    recent = RecentImages(max_bytes=2 * 4 * 2 * 4)  # Two images.

    def read(shade):
        encoded.clear()
        _, placed = _place((5,), (_image(shade),))
        ((_, rows), *_rest) = ImageRows(placed, encode, 2, recent).runs(0, 7)
        assert rows[0, 0] == shade
        return bool(encoded)

    assert [read(shade) for shade in (1, 2, 1, 3, 1, 2)] == [True, True, False, True, False, True]
    recent.clear()
    assert read(1)


@pytest.mark.parametrize("bad", [np.zeros((3, 2)), np.zeros((4, 3)), np.full((4, 2), np.nan)])
def test_rows_that_do_not_fit_are_refused(bad) -> None:
    _, placed = _place((5,), (_image(1),))
    with pytest.raises(ValueError, match="image encoder must return"):
        ImageRows(placed, lambda image: bad, 2).load(0, 7)


def test_a_prepared_prompt_keeps_its_images() -> None:
    ids, placed = _place((5,), (_image(1),))
    prompt = PreparedPromptInput("text", ids, media=placed)
    assert prompt_images(replace(prompt, admission_prepare_ms=3.0)) is placed
    assert "PromptImages" not in repr(prompt)
    # Equal tokens over different images are different prompts.
    assert prompt != PreparedPromptInput("text", ids, media=_place((5,), (_image(2),))[1])
    assert prompt_images("text") is None is prompt_images((1, 2))


def test_an_encoder_that_works_in_steps_says_what_is_left_and_is_asked_once() -> None:
    from hipengine.generation.prompt_images import ImageRows, PromptVideo, RecentImages, place_images

    asked = []

    def encode(image):
        asked.append(image)
        yield 2
        yield 1
        return np.full((3, 2), image.pixels[0, 0, 0])

    ids, placed = place_images([9, 1, 9, 1], [_image(5), _image(6)], placeholder=1, row_token=1, tokens=lambda _: [1] * 3)
    rows = ImageRows(placed, encode, 2, RecentImages())
    assert list(rows.loading(0, 2)) == [2, 1] and list(rows.loading(2, 2)) == [] and len(asked) == 1
    (offset, values), = rows.runs(4, 3)  # ``runs`` goes through the steps itself.
    assert offset == 1 and values.tolist() == [[6, 6]] * 2 and len(asked) == 2
    with pytest.raises(ValueError, match=r"\[frames, height, width, 3\]"):
        PromptVideo(np.zeros((4, 4, 3), np.uint8))


@pytest.mark.parametrize("method,given", [
    ("generate_detailed", "list"), ("generate_detailed", "alone"), ("stream_detailed", "alone"),
    ("generate_speculative_mtp_detailed", "list"), ("generate_speculative_mtp_detailed", "alone"),
    ("stream_speculative_mtp_detailed", "list"), ("stream_speculative_mtp_detailed", "alone"),
])
def test_every_way_to_generate_keeps_the_images_of_a_prompt(method, given) -> None:
    """A prepared prompt is a sequence of its tokens too, and was read as those alone by a stream with drafts."""

    from types import SimpleNamespace

    from hipengine import LLM, SamplingParams
    from hipengine.generation import GenerationOutput, GenerationStreamChunk, PreparedPromptInput

    ids, placed = place_images([9, 1], [_image(5)], placeholder=1, row_token=1, tokens=lambda _: [1] * 3)
    prompt, requests = PreparedPromptInput("x", ids, media=placed), []

    def answer(request):
        requests.append(request)
        return [GenerationOutput(text="a")]

    def stream(request):
        requests.append(request)
        yield GenerationStreamChunk(text="a")

    llm = object.__new__(LLM)
    llm._get_text_generator = lambda: SimpleNamespace(
        generate_detailed=answer, stream_detailed=stream, generate_speculative_mtp_detailed=answer,
        stream_speculative_mtp_detailed=stream)
    llm._mtp_sampling_params = lambda params, **_: params
    list(getattr(llm, method)([prompt] if given == "list" else prompt, SamplingParams(max_tokens=1)))
    assert requests[0].prompts == (prompt,) and prompt_images(requests[0].prompts[0]) is placed
