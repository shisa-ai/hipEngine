"""Images and videos in a Qwen4Exp prompt: the tokens they take, and where those stand for the rotation."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

import numpy as np

from hipengine.generation.prompt_images import PromptImage, PromptImages, PromptVideo, place_images
from hipengine.loading.qwen4_exp_vision_materialize import QWEN4_EXP_VISION_MAX_PATCH_TOKENS
from hipengine.runtime.qwen4_exp_vision import qwen4_exp_vision_size

IMAGE_PAD, VIDEO_PAD = "<|image_pad|>", "<|video_pad|>"
_MARKER = re.compile(r"(?:<\|vision_start\|>)?<\|(image|video)_pad\|>(?:<\|vision_end\|>)?")


def qwen4_exp_image_grid(image: PromptImage) -> tuple[int, int, int]:
    """Its tokens as (pairs of frames, rows, columns), from its size alone."""

    height, width = qwen4_exp_vision_size(*image.size, max_patch_tokens=QWEN4_EXP_VISION_MAX_PATCH_TOKENS)
    frames = image.pixels.shape[0] if isinstance(image, PromptVideo) else 1
    return (frames + 1) // 2, height // 32, width // 32


def expand_qwen4_exp_images(
    ids: Sequence[int], images: Sequence[PromptImage], *, image_token: int, video_token: int,
) -> tuple[tuple[int, ...], PromptImages]:
    """``ids`` with the one pad of every image or video repeated for all its tokens, and where they sit."""

    pads = [video_token if isinstance(image, PromptVideo) else image_token for image in images]
    if (marks := [token for token in ids if token in (image_token, video_token)]) != pads:
        kinds = {image_token: "image", video_token: "video"}
        raise ValueError(f"the rendered prompt has places for {[kinds[mark] for mark in marks]}, "
                         f"and the request brings {[kinds[pad] for pad in pads]}")
    placed, media = place_images(
        [image_token if token == video_token else token for token in ids], images,
        placeholder=image_token, row_token=image_token,
        tokens=lambda image: [image_token] * int(np.prod(qwen4_exp_image_grid(image))))
    tokens = list(placed)
    for span, pad in zip(media.spans, pads, strict=True):
        tokens[span.start:span.end] = [pad] * (span.end - span.start)
    return tuple(tokens), media


def qwen4_exp_image_places(media: PromptImages) -> np.ndarray:
    """``[3, tokens]`` places for the rotation, as ``get_rope_index`` of Qwen3.5 and Qwen4Exp gives them.

    A text token advances all three by one. The tokens of an image stand in its grid, and what follows it stands behind
    its longer side.
    """

    places = np.empty((3, media.length), dtype=np.int64)
    at = cursor = 0
    for span in media.spans:
        text = span.start - cursor
        places[:, cursor:span.start] = np.arange(at, at + text)
        at += text
        grid = qwen4_exp_image_grid(span.image)
        places[:, span.start:span.end] = at + np.indices(grid).reshape(3, -1)
        at += max(grid[1:])
        cursor = span.end
    places[:, cursor:] = np.arange(at, at + media.length - cursor)
    return places


def qwen4_exp_media(media: Any) -> tuple[PromptImage, ...]:
    """The images and videos that a caller of the Python API gives, in their order."""

    if isinstance(media, dict):
        items = tuple(media["items"]) if "items" in media else (
            *({"type": "image", "data": value} for value in media.get("images", ())),
            *({"type": "video", "data": value} for value in media.get("videos", ())))
    elif isinstance(media, (list, tuple)):
        items = tuple({"type": "image", "data": value} for value in media)
    else:
        items = ({"type": "video" if getattr(media, "ndim", None) == 4 else "image", "data": media},)
    if not items:
        raise ValueError("Qwen4Exp multimodal input is empty")
    kinds = {"image": PromptImage, "video": PromptVideo}
    if any(not isinstance(item, dict) or item.get("type") not in kinds for item in items):
        raise ValueError("Qwen4Exp media items require type=image|video and data")
    return tuple(kinds[item["type"]](item.get("data")) for item in items)


def qwen4_exp_user_turn(text: str, images: Sequence[PromptImage]) -> list[dict[str, Any]]:
    """The one user turn of a plain text and its images. Without a marker for each, they come before the text."""

    pieces = _MARKER.split(text)  # text, kind, text, kind, ..., text
    kinds = ["video" if isinstance(image, PromptVideo) else "image" for image in images]
    if len(pieces) == 1:
        parts: list[dict[str, str]] = [*({"type": kind} for kind in kinds), {"type": "text", "text": text}]
    elif pieces[1::2] != kinds:
        raise ValueError(f"the text has places for {pieces[1::2]}, and the request brings {kinds}")
    else:
        parts = [{"type": piece} if index % 2 else {"type": "text", "text": piece} for index, piece in enumerate(pieces)]
    return [{"role": "user", "content": parts}]


__all__ = [
    "IMAGE_PAD", "VIDEO_PAD", "expand_qwen4_exp_images", "qwen4_exp_image_grid", "qwen4_exp_image_places",
    "qwen4_exp_media", "qwen4_exp_user_turn",
]
