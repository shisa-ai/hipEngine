"""Content-aware multimodal prefix keys: tags, spans, and common lengths."""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.generation.multimodal_prefix import (
    TEXT_VISUAL_TAG,
    clamp_to_visual_boundary,
    visual_content_tags,
    visual_prefix_common_length,
    visual_prefix_tags_match,
    visual_tags_from_positions,
    visual_tags_from_ranges,
)


def test_visual_content_tags_are_stable_and_content_sensitive() -> None:
    image_a = np.arange(12, dtype=np.float32).reshape(3, 4)
    image_b = image_a.copy()
    image_b[1, 2] = 99.0
    tags_a = visual_content_tags([image_a], namespace="model-v1")
    assert tags_a == visual_content_tags([image_a], namespace="model-v1")
    assert tags_a[0] != TEXT_VISUAL_TAG
    assert tags_a[0] != visual_content_tags([image_b], namespace="model-v1")[0]
    assert tags_a[0] != visual_content_tags([image_a], namespace="model-v2")[0]
    assert tags_a[0] != visual_content_tags([image_a.astype(np.float16)], namespace="model-v1")[0]
    with pytest.raises(ValueError, match="numeric"):
        visual_content_tags([np.asarray([object()], dtype=object)])


def test_range_and_position_tag_builders_validate_layout() -> None:
    ranges = visual_tags_from_ranges(10, ((2, 5), (7, 9)), (11, 22))
    assert ranges.tolist() == [0, 0, 11, 11, 11, 0, 0, 22, 22, 0]
    positions = visual_tags_from_positions(8, ((1, 4), (6,)), (33, 44))
    assert positions.tolist() == [0, 33, 0, 0, 33, 0, 44, 0]
    with pytest.raises(ValueError, match="span count"):
        visual_tags_from_ranges(8, ((0, 2),), (1, 2))
    with pytest.raises(ValueError, match="ordered"):
        visual_tags_from_ranges(8, ((4, 6), (2, 3)), (1, 2))
    with pytest.raises(ValueError, match="unique"):
        visual_tags_from_positions(8, ((2, 2),), (1,))
    with pytest.raises(ValueError, match="uint64|1..2"):
        visual_tags_from_ranges(8, ((0, 2),), (0,))


def test_common_prefix_compares_ids_and_visual_tags() -> None:
    cached = list(range(20))
    tags = visual_tags_from_ranges(20, ((4, 8),), (1234,))
    assert visual_prefix_common_length(cached, cached + [99], cached_tags=tags, prompt_tags=tags) == 20
    # Different image content with identical placeholder ids stops at the
    # image start.
    other = visual_tags_from_ranges(20, ((4, 8),), (5678,))
    assert visual_prefix_common_length(cached, cached + [99], cached_tags=tags, prompt_tags=other) == 4
    # Text after an image shares the image and text when the suffix diverges.
    suffix = cached[:15] + [99]
    suffix_tags = visual_tags_from_ranges(len(suffix), ((4, 8),), (1234,))
    assert visual_prefix_common_length(
        cached, suffix, cached_tags=tags, prompt_tags=suffix_tags
    ) == 15
    # A text-only prompt cannot reuse cached image rows.
    assert visual_prefix_common_length(cached, cached + [99], cached_tags=tags) == 4
    # A multimodal prompt can reuse a text-only prefix before its image.
    text_cached = [TEXT_VISUAL_TAG] * 20
    assert visual_prefix_common_length(
        cached, cached + [99], cached_tags=text_cached, prompt_tags=tags
    ) == 4
    # At least one prompt token remains for logits.
    assert visual_prefix_common_length(cached, cached, cached_tags=tags, prompt_tags=tags) == 19
    assert visual_prefix_common_length(cached, cached, cached_tags=tags, prompt_tags=tags, limit=10) == 10


def test_tag_matching_and_boundary_clamp() -> None:
    tags = visual_tags_from_ranges(8, ((2, 6),), (77,))
    assert visual_prefix_tags_match(tags, tags, 8)
    assert visual_prefix_tags_match((), None, 8)
    assert not visual_prefix_tags_match(tags, None, 8)
    assert not visual_prefix_tags_match(tags, visual_tags_from_ranges(8, ((2, 6),), (78,)), 8)
    assert clamp_to_visual_boundary(3, ((2, 6),)) == 2
    assert clamp_to_visual_boundary(2, ((2, 6),)) == 2
    assert clamp_to_visual_boundary(6, ((2, 6),)) == 6
    assert clamp_to_visual_boundary(7, ((2, 6),)) == 7
