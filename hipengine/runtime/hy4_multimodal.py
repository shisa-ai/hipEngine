"""Image spans of a Hy4.1 Flash prompt: token expansion, 3D positions and embedding rows."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import blake2b
from typing import Any

import numpy as np

from hipengine.loading.hy4_vision import Hy4Image, Hy4VisionConfig


def media_images(media: Any) -> tuple[Any, ...]:
    """One image, or the server's ordered ``{"items": [...]}`` mapping."""
    if not isinstance(media, Mapping):
        return (media,)
    items = tuple(media.get("items", ()))
    if not items:
        raise ValueError("Hy4 image input needs at least one image")
    for item in items:
        if item.get("type") != "image":
            raise NotImplementedError(f"Hy4 reads images; {item.get('type')} input is not implemented")
    return tuple(item["data"] for item in items)


def expand_image_tokens(ids: Sequence[int], images: Sequence[Hy4Image], c: Hy4VisionConfig):
    """Repeat each image placeholder for its embedding rows. Returns the IDs and span starts."""
    if (marks := sum(t == c.image_token for t in ids)) != len(images):
        raise ValueError(f"Hy4 prompt has {marks} image placeholders for {len(images)} images")
    out, starts, pending = [], [], iter(images)
    for token in ids:
        if token == c.image_token:
            starts.append(len(out))
            out.extend([token] * next(pending).rows(c.merge))
        else:
            out.append(token)
    return tuple(out), tuple(starts)


def rope_positions(length: int, starts: Sequence[int], images: Sequence[Hy4Image], c: Hy4VisionConfig) -> np.ndarray:
    """Temporal, height and width positions ``[3, length]``.

    An image's rows share one temporal position, and the text after it resumes
    past the image's longer side, counting the newline column.
    """
    out, cursor, position = np.empty((3, length), np.int64), 0, 0
    for start, image in zip(starts, images, strict=True):
        out[:, cursor:start] = np.arange(position, position + start - cursor)
        position += start - cursor
        h, w = image.grid[0] // c.merge, image.grid[1] // c.merge + 1
        cursor = start + h * w
        out[0, start:cursor] = position
        out[1, start:cursor] = position + np.repeat(np.arange(h), w)
        out[2, start:cursor] = position + np.tile(np.arange(w), h)
        position += max(h, w)
    out[:, cursor:] = np.arange(position, position + length - cursor)
    return out


@dataclass(frozen=True)
class Hy4Media:
    """What a session needs beyond token IDs: embedding rows and positions of the prompt."""

    spans: tuple[tuple[int, np.ndarray], ...] = field(repr=False)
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

    def tags(self) -> np.ndarray:
        """One content tag per token: a digest of its positions and, in an image, its embedding row."""
        embedded = {start + i: row for start, rows in self.spans for i, row in enumerate(rows)}
        tags = np.empty(self.positions.shape[1], np.uint64)
        for i, place in enumerate(np.ascontiguousarray(self.positions.T)):
            digest = blake2b(place.tobytes(), digest_size=8)
            if i in embedded:
                digest.update(np.ascontiguousarray(embedded[i]).tobytes())
            tags[i] = int.from_bytes(digest.digest(), "little") or 1
        return tags

    def rows(self, first: int, count: int):
        """(offset within the chunk, embedding rows) of each span overlapping ``count`` rows."""
        for start, rows in self.spans:
            lo, hi = max(first, start), min(first + count, start + len(rows))
            if lo < hi:
                yield lo - first, rows[lo - start:hi - start]
