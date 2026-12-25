"""Image spans of a Hy4.1 Flash prompt: token expansion, 3D positions and embedding rows."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hipengine.generation.prompt_images import ImageRows, PromptImage, PromptImages, place_images
from hipengine.loading.hy4_vision import Hy4VisionConfig, resize_target


def media_images(media: Any) -> tuple[Any, ...]:
    """One image, or an ordered ``{"items": [...]}`` mapping."""
    if not isinstance(media, Mapping):
        return (media,)
    items = tuple(media.get("items", ()))
    if not items:
        raise ValueError("Hy4 image input needs at least one image")
    for item in items:
        if item.get("type") != "image":
            raise NotImplementedError(f"Hy4 reads images; {item.get('type')} input is not implemented")
    return tuple(item["data"] for item in items)


def image_grid(image: PromptImage, c: Hy4VisionConfig) -> tuple[int, int]:
    """Merged patch rows and embedding rows per patch row, counting the newline that ends each."""
    height, width = resize_target(*image.size, c)
    return height // (c.patch * c.merge), width // (c.patch * c.merge) + 1


def expand_image_tokens(ids: Sequence[int], images: Sequence[PromptImage], c: Hy4VisionConfig):
    """Repeat each image placeholder for its embedding rows."""
    return place_images(ids, images, placeholder=c.image_token, row_token=c.image_token,
                        tokens=lambda image: [c.image_token] * math.prod(image_grid(image, c)))


def rope_positions(images: PromptImages, c: Hy4VisionConfig) -> np.ndarray:
    """Temporal, height and width positions ``[3, length]``.

    An image's rows share one temporal position, and the text after it resumes
    past the image's longer side, counting the newline column.
    """
    length = images.length
    out, cursor, position = np.empty((3, length), np.int64), 0, 0
    for span in images.spans:
        out[:, cursor:span.start] = np.arange(position, position + span.start - cursor)
        position += span.start - cursor
        h, w = image_grid(span.image, c)
        cursor = span.end
        out[0, span.start:cursor] = position
        out[1, span.start:cursor] = position + np.repeat(np.arange(h), w)
        out[2, span.start:cursor] = position + np.tile(np.arange(w), h)
        position += max(h, w)
    out[:, cursor:] = np.arange(position, position + length - cursor)
    return out


@dataclass(frozen=True)
class Hy4Media:
    """What a session needs beyond token IDs: embedding rows and positions of the prompt.

    Positions depend only on what comes before them, so the image tags alone
    tell the prefixes of two prompts apart.
    """

    rows: ImageRows = field(repr=False)
    positions: np.ndarray = field(repr=False)
    section: tuple[int, int, int]

    def rope_tables(self, base: float, rope: int, capacity: int) -> tuple[np.ndarray, np.ndarray]:
        """Cos/sin rows by sequence index. Height and width own every third frequency."""
        known = self.positions[:, :capacity]
        after = self.positions.max() + 1 + np.arange(capacity - known.shape[1])
        axes = np.concatenate((known, np.broadcast_to(after, (3, len(after)))), axis=1)
        owner = np.zeros(rope // 2, np.int64)
        for axis in (1, 2):
            owner[axis:self.section[axis] * 3:3] = axis
        angle = axes[owner].T * np.power(base, -np.arange(0, rope, 2, dtype=np.float64) / rope)
        return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
