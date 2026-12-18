"""Pixtral image preprocessing and prompt-span helpers for NemoChonk."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.models.nemochonk import NemochonkVisionConfig

# Server media insertion marker.  It is deliberately a private-use sentinel so
# ordinary user text cannot collide with it, and render_chat_prompt maps it to
# the model's [IMG] special token without ever special-token-splitting user
# content.
NEMOCHONK_IMAGE_MARKER = "\ue000nemochonk_image\ue001"

PIXTRAL_MEAN = np.asarray((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
PIXTRAL_STD = np.asarray((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)


@dataclass(frozen=True)
class NemochonkImage:
    """One preprocessed image and its patch/token geometry."""

    pixels_chw: np.ndarray
    grid: tuple[int, int]  # (height_tokens, width_tokens) of merged rows
    patch_grid: tuple[int, int]  # (patch_rows, patch_cols)
    target_size: tuple[int, int]  # (height, width) in pixels

    @property
    def num_soft_tokens(self) -> int:
        return self.grid[0] * self.grid[1]


def nemochonk_media_images(media: Any) -> tuple[Any, ...]:
    """Accept one RGB array/path/PIL image or the server's ordered item map."""

    if isinstance(media, Mapping):
        items = tuple(media.get("items", ()))
        if not items:
            raise ValueError("NemoChonk image input requires at least one image item")
        images = []
        for item in items:
            if not isinstance(item, Mapping) or item.get("type") != "image":
                raise NotImplementedError(
                    "NemoChonk multimodal input implements images, not video or audio"
                )
            if "data" not in item:
                raise ValueError("NemoChonk image item requires data")
            images.append(item["data"])
        return tuple(images)
    return (media,)


def nemochonk_image_rgb(image: Any) -> np.ndarray:
    """Return a contiguous uint8 HWC RGB image, compositing alpha on white."""

    if isinstance(image, np.ndarray):
        array = image
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(
                "NemoChonk image arrays must be integer RGB values in [0, 255]; "
                f"got dtype {array.dtype}"
            )
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("NemoChonk images must be HWC RGB arrays")
        if array.size and (int(array.min()) < 0 or int(array.max()) > 255):
            raise ValueError("NemoChonk image array values must lie in [0, 255]")
        return np.ascontiguousarray(array.astype(np.uint8, copy=False))

    from PIL import Image

    if isinstance(image, Image.Image):
        opened = image
    elif isinstance(image, (str, Path)):
        opened = Image.open(image)
    else:
        raise TypeError(
            "NemoChonk images accept an RGB array, Pillow image, or image path; "
            f"got {type(image).__name__}"
        )
    if opened.mode == "RGB":
        return np.ascontiguousarray(np.asarray(opened, dtype=np.uint8))
    rgba = opened.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "WHITE")
    white.paste(rgba, (0, 0), rgba)
    return np.ascontiguousarray(np.asarray(white.convert("RGB"), dtype=np.uint8))


def nemochonk_image_grid(
    height: int,
    width: int,
    vision: NemochonkVisionConfig,
) -> tuple[int, int]:
    """Mistral-common image token grid ``(height_tokens, width_tokens)``."""

    h, w = int(height), int(width)
    if h <= 0 or w <= 0:
        raise ValueError("image dimensions must be positive")
    max_size = int(vision.max_image_size)
    ratio = max(h / max_size, w / max_size)
    if ratio > 1:
        # mistral_common uses Python round() (banker's rounding) here.
        w = int(round(w / ratio))
        h = int(round(h / ratio))
    stride = vision.patch_merge_size
    width_tokens = (max(1, w) - 1) // stride + 1
    height_tokens = (max(1, h) - 1) // stride + 1
    return height_tokens, width_tokens


def _cubic_weights(distance: np.ndarray) -> np.ndarray:
    # OpenCV INTER_CUBIC cubic convolution (A = -0.75).
    a = -0.75
    d = np.abs(distance)
    weights = np.zeros_like(d)
    near = d <= 1.0
    far = (d > 1.0) & (d < 2.0)
    weights[near] = (
        (a + 2.0) * d[near] ** 3 - (a + 3.0) * d[near] ** 2 + 1.0
    )
    weights[far] = (
        a * d[far] ** 3 - 5.0 * a * d[far] ** 2 + 8.0 * a * d[far] - 4.0 * a
    )
    return weights


def _resize_axis(array: np.ndarray, out_len: int, axis: int) -> np.ndarray:
    in_len = array.shape[axis]
    scale = in_len / out_len
    coords = (np.arange(out_len, dtype=np.float64) + 0.5) * scale - 0.5
    base = np.floor(coords).astype(np.int64)
    frac = coords - base
    shape = list(array.shape)
    shape[axis] = out_len
    out = np.zeros(shape, dtype=np.float32)
    for tap in range(-1, 3):
        indices = np.clip(base + tap, 0, in_len - 1)
        weights = _cubic_weights(tap - frac).astype(np.float32)
        if axis == 0:
            out += array[indices, :, :] * weights[:, None, None]
        else:
            out += array[:, indices, :] * weights[None, :, None]
    return out


def resize_nemochonk_rgb(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Separable bicubic resize matching OpenCV INTER_CUBIC closely enough."""

    array = np.ascontiguousarray(image, dtype=np.float32)
    if array.shape[0] == height and array.shape[1] == width:
        return array
    resized = _resize_axis(array, height, 0)
    resized = _resize_axis(resized, width, 1)
    return np.ascontiguousarray(resized, dtype=np.float32)


def preprocess_nemochonk_image(image: Any, vision: NemochonkVisionConfig) -> NemochonkImage:
    """Resize, normalize and patchify one image exactly as mistral-common."""

    rgb = nemochonk_image_rgb(image)
    height, width = rgb.shape[:2]
    h_tokens, w_tokens = nemochonk_image_grid(height, width, vision)
    stride = vision.patch_merge_size
    target_h, target_w = h_tokens * stride, w_tokens * stride
    pixels = resize_nemochonk_rgb(rgb, target_h, target_w)
    pixels = (pixels / 255.0 - PIXTRAL_MEAN) / PIXTRAL_STD
    pixels_chw = np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32)
    if not np.isfinite(pixels_chw).all():
        raise ValueError("NemoChonk image preprocessing produced non-finite values")
    patch = vision.patch_size
    return NemochonkImage(
        pixels_chw=pixels_chw,
        grid=(h_tokens, w_tokens),
        patch_grid=(target_h // patch, target_w // patch),
        target_size=(target_h, target_w),
    )


def nemochonk_patch_columns(pixels_chw: np.ndarray, patch_size: int) -> np.ndarray:
    """Raster patch matrix [n_patches, C * patch * patch] in kernel order."""

    array = np.ascontiguousarray(pixels_chw, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError("Pixtral patch input must have shape [3, H, W]")
    channels, height, width = array.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Pixtral image dimensions must divide by patch_size")
    rows, cols = height // patch_size, width // patch_size
    blocks = array.reshape(
        channels, rows, patch_size, cols, patch_size
    ).transpose(1, 3, 0, 2, 4)
    return np.ascontiguousarray(
        blocks.reshape(rows * cols, channels * patch_size * patch_size),
        dtype=np.float32,
    )


def expand_nemochonk_image_tokens(
    base_ids: Sequence[int],
    grids: Sequence[tuple[int, int]],
    vision: NemochonkVisionConfig,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Expand each [IMG] placeholder into the Mistral image token grid.

    Returns ``(expanded_ids, spans)`` where each span lists the absolute
    positions of the image's soft placeholder tokens in feature-row order.
    Break tokens (and the final end token) stay outside the soft spans.
    """

    image_token = int(vision.image_token_id)
    break_token = int(vision.image_break_token_id)
    end_token = int(vision.image_end_token_id)
    grids = tuple((int(h), int(w)) for h, w in grids)
    if any(h <= 0 or w <= 0 for h, w in grids):
        raise ValueError("NemoChonk image grids must be positive")
    expanded: list[int] = []
    spans: list[tuple[int, ...]] = []
    cursor = 0
    for token in base_ids:
        token = int(token)
        if token != image_token:
            expanded.append(token)
            continue
        if cursor >= len(grids):
            raise ValueError("prompt has more image placeholders than attached images")
        height_tokens, width_tokens = grids[cursor]
        positions: list[int] = []
        for row in range(height_tokens):
            row_start = len(expanded)
            expanded.extend([image_token] * width_tokens)
            positions.extend(range(row_start, row_start + width_tokens))
            expanded.append(end_token if row == height_tokens - 1 else break_token)
        spans.append(tuple(positions))
        cursor += 1
    if cursor != len(grids):
        raise ValueError(
            f"prompt image placeholders ({cursor}) do not match attached images ({len(grids)})"
        )
    return tuple(expanded), tuple(spans)


def nemochonk_embedding_overrides(
    features: Sequence[np.ndarray],
    spans: Sequence[Sequence[int]],
) -> dict[int, np.ndarray]:
    """Bind projected image rows to absolute prompt positions."""

    if len(features) != len(spans):
        raise ValueError("NemoChonk image feature count does not match placeholder spans")
    overrides: dict[int, np.ndarray] = {}
    for value, positions in zip(features, spans, strict=True):
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 2 or len(array) != len(positions) or not np.isfinite(array).all():
            raise ValueError("NemoChonk image features do not match the placeholder span")
        for offset, position in enumerate(positions):
            overrides[int(position)] = np.ascontiguousarray(array[offset], dtype=np.float32)
    return overrides


__all__ = [
    "NEMOCHONK_IMAGE_MARKER",
    "NemochonkImage",
    "expand_nemochonk_image_tokens",
    "nemochonk_embedding_overrides",
    "nemochonk_image_grid",
    "nemochonk_image_rgb",
    "nemochonk_media_images",
    "nemochonk_patch_columns",
    "preprocess_nemochonk_image",
    "resize_nemochonk_rgb",
]
