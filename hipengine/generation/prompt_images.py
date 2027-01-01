"""Images inside a prompt: the tokens they take and the embedding rows behind those tokens.

A prompt carries its images in ``PreparedPromptInput.media``. Placing them needs
only their size, so a server can count tokens and refuse a prompt that is too
long without touching the GPU. Rows are encoded when the prompt pass reaches an
image: one that lies inside a reused prefix is never encoded again, and
``RecentImages`` keeps the rows of one that a stored prefix cuts.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, ClassVar

import numpy as np

from hipengine.generation.multimodal_prefix import visual_content_tags, visual_tags_from_ranges


def _own(array: np.ndarray) -> np.ndarray:
    """A copy that nobody can change. Tags name contents, so what they were made from has to stay as it was."""

    return np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class PromptImage:
    """One decoded image, as [height, width, RGB] bytes. It keeps its own copy of them."""

    pixels: np.ndarray = field(repr=False)
    _axes: ClassVar[tuple[str, ...]] = ("height", "width")

    def __post_init__(self) -> None:
        pixels = np.asarray(self.pixels)
        if pixels.dtype != np.uint8 or pixels.ndim != len(self._axes) + 1 or pixels.shape[-1] != 3 or not pixels.size:
            raise ValueError(f"a prompt image must be a non-empty [{', '.join(self._axes)}, 3] uint8 array")
        object.__setattr__(self, "pixels", _own(pixels))

    @property
    def size(self) -> tuple[int, int]:
        """(height, width)"""

        return self.pixels.shape[-3], self.pixels.shape[-2]

    @cached_property
    def tag(self) -> int:
        """Names the content, so that stored prefixes of different images never match."""

        return visual_content_tags((self.pixels,))[0]


class PromptVideo(PromptImage):
    """The frames of one video, as [frames, height, width, RGB] bytes. Only for a model that ``reads_video_frames``."""

    _axes = ("frames", "height", "width")


@dataclass(frozen=True, eq=False)
class ImageSpan:
    """Where one image sits: its tokens ``start:end``, and the positions among them that take a row."""

    image: PromptImage
    start: int
    end: int
    rows: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", _own(np.asarray(self.rows)))


@dataclass(frozen=True, eq=False)
class PromptImages:
    """The images of one prompt of ``length`` tokens, in order."""

    length: int
    spans: tuple[ImageSpan, ...]

    @cached_property
    def tags(self) -> np.ndarray:
        """One content tag per prompt token, 0 for text."""

        return _own(visual_tags_from_ranges(
            self.length,
            [(span.start, span.end) for span in self.spans],
            [span.image.tag for span in self.spans],
        ))


def place_images(
    ids: Sequence[int],
    images: Sequence[PromptImage],
    *,
    placeholder: int,
    row_token: int,
    tokens: Callable[[PromptImage], Sequence[int]],
) -> tuple[tuple[int, ...], PromptImages]:
    """Replace each ``placeholder`` by ``tokens(image)``, whose ``row_token``s take embedding rows."""

    ids = tuple(int(token) for token in ids)
    if (marks := ids.count(placeholder)) != len(images):
        raise ValueError(f"the rendered prompt has {marks} image placeholders for {len(images)} images")
    placed: list[int] = []
    spans: list[ImageSpan] = []
    pending = iter(images)
    for token in ids:
        if token != placeholder:
            placed.append(token)
            continue
        image, start = next(pending), len(placed)
        inserted = np.asarray(tokens(image), dtype=np.int64)
        placed.extend(inserted.tolist())
        spans.append(ImageSpan(image, start, len(placed), start + np.flatnonzero(inserted == row_token)))
    return tuple(placed), PromptImages(len(placed), tuple(spans))


def prompt_images(prompt: Any) -> PromptImages | None:
    """The images of a prompt given to a model, or ``None`` for text."""

    return getattr(prompt, "media", None)


class RecentImages:
    """Embedding rows of the images read last, in host memory.

    A stored prefix ends at a fixed step of the prompt, which often lies inside
    the last image: an agent's screenshot is the end of its prompt. The next
    turn needs the rest of that image's rows again.
    """

    def __init__(self, max_bytes: int = 512 << 20) -> None:
        self._max_bytes = int(max_bytes)
        self._rows: OrderedDict[tuple[int, tuple[int, int]], np.ndarray] = OrderedDict()

    def get(self, image: PromptImage) -> np.ndarray | None:
        key = image.tag, image.size
        if key in self._rows:
            self._rows.move_to_end(key)
        return self._rows.get(key)

    def put(self, image: PromptImage, rows: np.ndarray) -> None:
        self._rows[image.tag, image.size] = rows
        while sum(kept.nbytes for kept in self._rows.values()) > self._max_bytes:
            self._rows.popitem(last=False)

    def clear(self) -> None:
        self._rows.clear()


class ImageRows:
    """The embedding rows of a prompt's images, encoded as the prompt pass reaches them."""

    def __init__(
        self,
        images: PromptImages,
        encode: Callable[[PromptImage], np.ndarray | Generator[int, None, np.ndarray]],
        width: int,
        recent: RecentImages | None = None,
    ) -> None:
        self.images = images
        self._encode = encode
        self._width = int(width)
        self._recent = RecentImages(0) if recent is None else recent
        self._ready: dict[int, np.ndarray] = {}

    @property
    def tags(self) -> np.ndarray:
        return self.images.tags

    def load(self, first: int, count: int) -> None:
        """Encode what positions ``first : first + count`` need, and drop what lies before them."""

        for _ in self.loading(first, count):
            pass

    def loading(self, first: int, count: int) -> Iterator[int]:
        """``load`` step by step, where ``encode`` is a generator: yields how many it says are left after each."""

        for index, span in enumerate(self.images.spans):
            if span.end <= first:
                self._ready.pop(index, None)
            elif span.start < first + count and index not in self._ready:
                rows = self._recent.get(span.image)
                if rows is None:
                    rows = self._encode(span.image)
                    if isinstance(rows, Generator):
                        rows = yield from rows
                    rows = np.asarray(rows, dtype=np.float32)
                    expected = (len(span.rows), self._width)
                    if rows.shape != expected or not np.isfinite(rows).all():
                        raise ValueError(
                            f"the image encoder must return {expected} finite values, and returned {rows.shape}"
                        )
                    rows = _own(rows)  # Later prompts read them too.
                    self._recent.put(span.image, rows)
                self._ready[index] = rows

    def runs(self, first: int, count: int) -> Iterator[tuple[int, np.ndarray]]:
        """(offset from ``first``, rows) of each unbroken run of image rows in ``first : first + count``."""

        self.load(first, count)
        for index, rows in sorted(self._ready.items()):
            places = self.images.spans[index].rows
            lo, hi = np.searchsorted(places, (first, first + count))
            for run in np.split(np.arange(lo, hi), np.flatnonzero(np.diff(places[lo:hi]) != 1) + 1):
                if run.size:
                    yield int(places[run[0]]) - first, rows[run[0]:run[-1] + 1]

    def release(self) -> None:
        self._ready.clear()


__all__ = [
    "ImageRows", "ImageSpan", "PromptImage", "PromptImages", "PromptVideo", "RecentImages", "place_images", "prompt_images",
]
