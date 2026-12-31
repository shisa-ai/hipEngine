"""Where the images and videos of a Qwen4Exp prompt go."""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.generation.prompt_images import PromptImage, PromptVideo
from hipengine.generation.qwen4_exp_multimodal import (
    expand_qwen4_exp_images, qwen4_exp_image_grid, qwen4_exp_image_places, qwen4_exp_media, qwen4_exp_user_turn,
)

IMAGE, VIDEO = 90, 91


def _image(height: int, width: int, frames: int | None = None) -> PromptImage:
    if frames is None:
        return PromptImage(np.zeros((height, width, 3), np.uint8))
    return PromptVideo(np.zeros((frames, height, width, 3), np.uint8))


def _expand(ids, *images):
    return expand_qwen4_exp_images(ids, images, image_token=IMAGE, video_token=VIDEO)


def test_an_image_takes_its_grid_and_later_text_stands_behind_its_longer_side() -> None:
    ids, placed = _expand([10, IMAGE, 11, VIDEO, 12, 13], _image(256, 512), _image(256, 256, frames=3))
    assert ids == (10, *[IMAGE] * 128, 11, *[VIDEO] * 128, 12, 13) and placed.length == 260
    assert [(span.start, span.end) for span in placed.spans] == [(1, 129), (130, 258)]
    places = qwen4_exp_image_places(placed).T.tolist()
    # Text, the image's first row and its last token, text behind its 16 columns, the video's two pairs of frames, text.
    assert [places[at] for at in (0, 1, 2, 16, 17, 128)] == [
        [0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 1, 16], [1, 2, 1], [1, 8, 16]]
    assert [places[at] for at in (129, 130, 193, 194, 257)] == [
        [17, 17, 17], [18, 18, 18], [18, 25, 25], [19, 18, 18], [19, 25, 25]]
    assert places[258:] == [[26] * 3, [27] * 3]
    assert placed.tags[0] == 0 != placed.tags[1] != placed.tags[130] != 0


@pytest.mark.parametrize("height,width,grid", [
    (640, 640, (20, 20)), (1080, 1920, (34, 60)), (720, 1280, (22, 40)), (256, 256, (8, 8)),
    (37, 50, (7, 10)), (1, 1, (8, 8)), (100, 1000, (3, 31)), (3000, 4000, (39, 52)), (10, 9000, (1, 281)),
])
def test_the_tower_reads_a_picture_as_qwens_processor_sizes_it(height, width, grid) -> None:
    """Enlarged to 256 x 256 pixels at least. The limit is this tower's: full HD fits, a photograph shrinks to it."""

    assert qwen4_exp_image_grid(_image(height, width)) == (1, *grid)
    assert 64 <= grid[0] * grid[1] <= 2048


@pytest.mark.parametrize("ids", [[IMAGE], [IMAGE, IMAGE, IMAGE], [VIDEO, IMAGE], []])
def test_places_and_images_have_to_agree(ids) -> None:
    with pytest.raises(ValueError, match="places for"):
        _expand(ids, _image(32, 32), _image(32, 32, frames=2))


def test_media_of_the_python_api_keep_their_order_and_kind() -> None:
    picture, film = np.zeros((32, 32, 3), np.uint8), np.zeros((2, 32, 32, 3), np.uint8)
    assert [type(item) for item in qwen4_exp_media({"items": [
        {"type": "video", "data": film}, {"type": "image", "data": picture}]})] == [PromptVideo, PromptImage]
    assert [type(item) for item in qwen4_exp_media([picture, picture])] == [PromptImage] * 2
    assert [type(item) for item in qwen4_exp_media(film)] == [PromptVideo]
    with pytest.raises(ValueError, match="empty"):
        qwen4_exp_media([])
    with pytest.raises(ValueError, match="type=image"):
        qwen4_exp_media({"items": [{"type": "sound", "data": picture}]})


def test_a_plain_text_becomes_one_turn_with_its_images_in_place() -> None:
    image, film = _image(32, 32), _image(32, 32, frames=2)
    assert qwen4_exp_user_turn("say", (image,))[0]["content"] == [{"type": "image"}, {"type": "text", "text": "say"}]
    turn, = qwen4_exp_user_turn("a <|vision_start|><|image_pad|><|vision_end|> b <|video_pad|>", (image, film))
    assert [part["type"] for part in turn["content"]] == ["text", "image", "text", "video", "text"]
    with pytest.raises(ValueError, match="places for"):
        qwen4_exp_user_turn("<|image_pad|><|image_pad|>", (image,))
