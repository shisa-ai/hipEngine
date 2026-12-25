"""Hy4.1 image prompts: sizes, placeholder expansion and 3D rotary positions."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.generation.prompt_images import PromptImage
from hipengine.loading.hy4_vision import Hy4VisionConfig, position_rows, preprocess_image, resize_target
from hipengine.runtime.hy4_multimodal import Hy4Media, expand_image_tokens, media_images, rope_positions

C = Hy4VisionConfig(1, 144, 208, 2, 16, 2, 8, 32, 1e-5, 60)


def image(h, w):
    return PromptImage(np.zeros((h * C.patch, w * C.patch, 3), np.uint8))


def test_expansion_and_positions():
    images = image(4, 4), image(4, 6)
    ids, placed = expand_image_tokens((7, 60, 8, 9, 60, 5), images, C)
    assert ids == (7, *[60] * 6, 8, 9, *[60] * 8, 5) and placed.length == 18
    assert [(span.start, span.end, span.rows.tolist()) for span in placed.spans] == [
        (1, 7, [*range(1, 7)]), (9, 17, [*range(9, 17)])]
    assert all(preprocess_image(i.pixels, C).rows(C.merge) == len(span.rows)
               for i, span in zip(images, placed.spans, strict=True))
    t, h, w = rope_positions(placed, C)
    # Rows of width + 1; text resumes after max(height, width + 1).
    assert t.tolist() == [0, *[1] * 6, 4, 5, *[6] * 8, 10]
    assert h.tolist() == [0, 1, 1, 1, 2, 2, 2, 4, 5, *[6] * 4, *[7] * 4, 10]
    assert w.tolist() == [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 7, 8, 9, 10]
    with pytest.raises(ValueError, match="1 image placeholders for 2"):
        expand_image_tokens((60,), images, C)


def test_rope_tables_interleave_axes_and_continue_after_the_prompt():
    positions = np.array([[0, 1, 1], [0, 1, 2], [0, 5, 6]])
    cos, sin = Hy4Media(None, positions, (12, 10, 10)).rope_tables(1e4, 64, 5)
    for row, axes in enumerate(((0, 0, 0), (1, 1, 5), (1, 2, 6), (7, 7, 7), (8, 8, 8))):
        for pair in range(32):
            angle = axes[pair % 3 if pair < 30 else 0] * 1e4 ** (-pair / 32)
            assert cos[row, pair] == np.float32(np.cos(angle)) and sin[row, pair] == np.float32(np.sin(angle))


def test_preprocessing():
    assert resize_target(500, 730, C) == (512, 736)
    assert resize_target(8, 8, C) == (64, 64)
    assert resize_target(4000, 6000, C) == (1664, 2496)
    with pytest.raises(ValueError, match="aspect ratio"):
        resize_target(10, 3000, C)
    pixels = np.zeros((64, 96, 3), np.uint8)
    pixels[16:32, 32:48, 1] = 255  # Patch (1, 2), green.
    patches, grid = preprocess_image(pixels, C)
    assert grid == (4, 6) and patches.shape == (24, 768)
    green = patches.reshape(24, 3, 256)[8]
    assert (green[1] == 1).all() and (green[[0, 2]] == -1).all() and (np.delete(patches, 8, 0) == -1).all()
    table = np.arange(65, dtype="f4")[:, None]
    flat = position_rows(table, (8, 8), 8)[:, 0]
    assert np.abs(flat - table[1:, 0]).max() < 1  # The published scale shifts samples slightly.


def test_media_forms():
    assert media_images("x") == ("x",)
    assert media_images({"items": [{"type": "image", "data": 1}, {"type": "image", "data": 2}]}) == (1, 2)
    with pytest.raises(NotImplementedError, match="video"):
        media_images({"items": [{"type": "video", "data": 1}]})
