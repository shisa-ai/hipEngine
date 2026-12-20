"""Content-aware prefix-cache keys for multimodal prompts.

An image placeholder is one token id in the prompt but many positions in the
KV cache.  Comparing raw token ids alone therefore either truncates reuse at
the first image or accepts a different image with the same placeholder ids.
These helpers give each visual span a stable content tag, repeat that tag over
the span's visual positions, and compare tags alongside token ids.  Text
positions carry tag ``0``; a real content tag is never zero.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import hashlib

import numpy as np

TEXT_VISUAL_TAG = 0


def _visual_tag(value: Any, namespace: bytes) -> int:
    array = np.ascontiguousarray(value)
    if array.dtype.hasobject:
        raise ValueError("visual content tag input must be a numeric array")
    digest = hashlib.blake2b(digest_size=8, person=b"hipengine-visual")
    digest.update(len(namespace).to_bytes(4, "little"))
    digest.update(namespace)
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.view(np.uint8).reshape(-1))
    tag = int.from_bytes(digest.digest(), "little")
    return tag or 1


def visual_content_tags(
    features: Sequence[Any], *, namespace: str = ""
) -> tuple[int, ...]:
    """Stable 64-bit content tags for projected visual feature arrays."""

    encoded = str(namespace).encode("utf-8")
    return tuple(_visual_tag(value, encoded) for value in features)


def _validate_tag(tag: int) -> int:
    value = int(tag)
    if value <= 0 or value >= 1 << 64:
        raise ValueError("visual content tags must be in 1..2**64-1")
    return value


def _check_spans_cover_tags(
    spans: Sequence[Any], tags: Sequence[int]
) -> tuple[tuple[Any, ...], tuple[int, ...]]:
    normalized_spans = tuple(spans)
    normalized_tags = tuple(_validate_tag(tag) for tag in tags)
    if len(normalized_spans) != len(normalized_tags):
        raise ValueError("visual span count does not match content tag count")
    return normalized_spans, normalized_tags


def visual_tags_from_ranges(
    length: int,
    ranges: Sequence[tuple[int, int]],
    tags: Sequence[int],
) -> np.ndarray:
    """Return a uint64 tag array with each tag repeated over ``[begin, end)``."""

    total = int(length)
    if total <= 0:
        raise ValueError("visual tag length must be positive")
    spans, values = _check_spans_cover_tags(ranges, tags)
    output = np.full(total, TEXT_VISUAL_TAG, dtype=np.uint64)
    previous = 0
    for (begin, end), tag in zip(spans, values, strict=True):
        a, b = int(begin), int(end)
        if a < previous or b <= a or b > total:
            raise ValueError("visual ranges must be ordered, disjoint and within the prompt")
        output[a:b] = np.uint64(tag)
        previous = b
    return output


def visual_tags_from_positions(
    length: int,
    position_spans: Sequence[Sequence[int]],
    tags: Sequence[int],
) -> np.ndarray:
    """Return a uint64 tag array for non-contiguous visual token positions."""

    total = int(length)
    if total <= 0:
        raise ValueError("visual tag length must be positive")
    spans, values = _check_spans_cover_tags(position_spans, tags)
    output = np.full(total, TEXT_VISUAL_TAG, dtype=np.uint64)
    seen: set[int] = set()
    for positions, tag in zip(spans, values, strict=True):
        items = tuple(int(position) for position in positions)
        if not items or items != tuple(sorted(set(items))):
            raise ValueError("visual position spans must be non-empty, sorted and unique")
        for position in items:
            if position < 0 or position >= total or position in seen:
                raise ValueError("visual positions must be unique and within the prompt")
            seen.add(position)
            output[position] = np.uint64(tag)
    return output


def _tag_array(tags: Any, needed: int) -> np.ndarray:
    if tags is None:
        return np.zeros(needed, dtype=np.uint64)
    array = np.asarray(tags, dtype=np.uint64).reshape(-1)
    if array.size >= needed:
        return array[:needed]
    padded = np.zeros(needed, dtype=np.uint64)
    padded[: array.size] = array
    return padded


def visual_prefix_common_length(
    cached_ids: Sequence[int],
    prompt_ids: Sequence[int],
    *,
    cached_tags: Any = None,
    prompt_tags: Any = None,
    limit: int | None = None,
) -> int:
    """Longest common prefix of token ids and visual content tags.

    At least one prompt token is left to prefill, matching the resident-session
    contract that the last prompt row produces the first logits.
    """

    cached = np.asarray(cached_ids, dtype=np.int64).reshape(-1)
    prompt = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
    bound = min(cached.size, prompt.size - 1)
    if limit is not None:
        bound = min(bound, int(limit))
    if bound <= 0:
        return 0
    mismatch = np.flatnonzero(cached[:bound] != prompt[:bound])
    common = int(mismatch[0]) if mismatch.size else bound
    if common <= 0:
        return 0
    cached_tag_array = _tag_array(cached_tags, bound)
    prompt_tag_array = _tag_array(prompt_tags, bound)
    tag_mismatch = np.flatnonzero(
        cached_tag_array[:common] != prompt_tag_array[:common]
    )
    return int(tag_mismatch[0]) if tag_mismatch.size else common


def visual_prefix_tags_match(
    cached_tags: Any,
    prompt_tags: Any,
    length: int,
) -> bool:
    """Whether cached visual tags equal prompt tags for ``length`` positions."""

    count = int(length)
    if count < 0:
        raise ValueError("tag comparison length must be non-negative")
    if count == 0:
        return True
    cached = _tag_array(cached_tags, count)
    prompt = _tag_array(prompt_tags, count)
    return bool(np.array_equal(cached, prompt))


def clamp_to_visual_boundary(
    tokens: int, ranges: Sequence[tuple[int, int]]
) -> int:
    """Move a prefix length out of the middle of a visual range.

    Callers whose attention is bidirectional inside an image must not resume at
    a position inside that image; this returns the range start in that case.
    """

    value = int(tokens)
    for begin, end in ranges:
        a, b = int(begin), int(end)
        if a < value < b:
            return max(0, a)
    return max(0, value)


__all__ = [
    "TEXT_VISUAL_TAG",
    "clamp_to_visual_boundary",
    "visual_content_tags",
    "visual_prefix_common_length",
    "visual_prefix_tags_match",
    "visual_tags_from_positions",
    "visual_tags_from_ranges",
]
