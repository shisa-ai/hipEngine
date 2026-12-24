"""Hy4.1 Flash vision tower: configuration, weights and image preprocessing."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np


@dataclass(frozen=True)
class Hy4VisionConfig:
    layers: int
    hidden: int
    ff: int
    heads: int
    patch: int
    merge: int
    edge: int  # Side of the learned position grid.
    out_hidden: int
    eps: float
    image_token: int
    rope_section: tuple[int, int, int] = (12, 10, 10)  # Text rotary pairs per axis: time, height, width.
    min_pixels: int = 4096  # The published processor's bounds on the resized area.
    max_pixels: int = 2048 * 2048

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    def shapes(self) -> dict[str, tuple[int, ...]]:
        h, ff, wide = self.hidden, self.ff, self.hidden * self.merge ** 2
        out = {
            "patch.weight": (h, 3, self.patch, self.patch), "patch.bias": (h,),
            "position": (self.edge ** 2 + 1, h),
            "merge.norm": (h,), "newline": (self.out_hidden,),
            "merge.0.weight": (wide, h, self.merge, self.merge), "merge.0.bias": (wide,),
            "merge.2.weight": (self.out_hidden, wide, 1, 1), "merge.2.bias": (self.out_hidden,),
        }
        for i in range(self.layers):
            for name in ("q", "k", "v", "o"):
                out[f"{i}.{name}.weight"], out[f"{i}.{name}.bias"] = (h, h), (h,)
            for name in ("ln1", "ln2"):
                out[f"{i}.{name}.weight"], out[f"{i}.{name}.bias"] = (h,), (h,)
            out[f"{i}.up.weight"], out[f"{i}.up.bias"] = (ff, h), (ff,)
            out[f"{i}.down.weight"], out[f"{i}.down.bias"] = (h, ff), (h,)
        return out


_ROOT = {
    "patch": "vit.embeddings.patch_embedding", "position": "vit.embeddings.position_embedding.weight",
    "merge.norm": "vit.perceive.norm.weight", "newline": "vit.perceive.image_newline",
    "merge.0": "vit.perceive.proj.0", "merge.2": "vit.perceive.proj.2",
}
_LAYER = {
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
    "ln1": "input_layernorm", "ln2": "post_attention_layernorm", "up": "mlp.dense_h_to_4h", "down": "mlp.dense_4h_to_h",
}


def stored_name(name: str) -> str:
    if name in _ROOT:
        return _ROOT[name]
    stem, kind = name.rsplit(".", 1)
    if stem in _ROOT:
        return f"{_ROOT[stem]}.{kind}"
    layer, part = stem.split(".")
    return f"vit.layers.{layer}.{_LAYER[part]}.{kind}"


@dataclass(frozen=True)
class Hy4Vision:
    """The tower's configuration and an FP32 reader for each named operand."""

    config: Hy4VisionConfig
    read: Callable[[str], np.ndarray] = field(repr=False, compare=False)


def vision_config(config: Mapping[str, Any], hidden: int) -> Hy4VisionConfig | None:
    v = config.get("vision_config")
    if not v or config.get("image_token_id") is None:
        return None
    expected = dict(hidden_act="gelu", interpolate_mode="bilinear", num_channels=3, temporal_patch_size=1,
                    out_hidden_size=hidden, perceive_pre_norm=True, perceive_post_norm=False)
    for key, value in expected.items():
        if v.get(key, value) != value:
            raise ValueError(f"unsupported Hy4 vision setting {key}={v[key]!r}")
    sections = {tuple(r.get("mrope_section") or ()) for r in config["text_config"]["rope_parameters"].values()}
    if len(sections) != 1 or len(section := sections.pop()) != 3:
        raise ValueError("Hy4 vision needs one three-axis mrope_section shared by every layer type")
    c = Hy4VisionConfig(
        int(v["num_hidden_layers"]), int(v["hidden_size"]), int(v["intermediate_size"]),
        int(v["num_attention_heads"]), int(v["patch_size"]), int(v["spatial_merge_size"]),
        int(v["max_image_size"]) // int(v["patch_size"]), hidden, float(v["rms_norm_eps"]),
        int(config["image_token_id"]), section)
    if c.hidden % c.heads or v.get("num_key_value_heads", c.heads) != c.heads:
        raise ValueError("Hy4 vision needs equal query and key-value heads that divide the hidden size")
    return c


class Hy4Image(NamedTuple):
    patches: np.ndarray  # [grid_h * grid_w, 3 * patch * patch] in raster order, channel first, in [-1, 1].
    grid: tuple[int, int]

    def rows(self, merge: int) -> int:
        """Embedding rows: each merged patch row ends with a newline embedding."""
        return self.grid[0] // merge * (self.grid[1] // merge + 1)


def resize_target(height: int, width: int, c: Hy4VisionConfig) -> tuple[int, int]:
    """The processor's ``smart_resize``: multiples of a merged patch inside the pixel bounds."""
    factor = c.patch * c.merge
    if min(height, width) < 1 or max(height, width) > 200 * min(height, width):
        raise ValueError(f"Hy4 images need an aspect ratio of at most 200, got {height}x{width}")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > c.max_pixels:
        beta = math.sqrt(height * width / c.max_pixels)
        h, w = (max(factor, math.floor(x / beta / factor) * factor) for x in (height, width))
    elif h * w < c.min_pixels:
        beta = math.sqrt(c.min_pixels / (height * width))
        h, w = (math.ceil(x * beta / factor) * factor for x in (height, width))
    return h, w


def preprocess_image(image: Any, c: Hy4VisionConfig) -> Hy4Image:
    from hipengine.loading.gemma4_image import _resize_bicubic, gemma4_vision_image_array

    pixels = gemma4_vision_image_array(image)
    target = resize_target(*pixels.shape[:2], c)
    if pixels.shape[:2] != target:
        pixels = _resize_bicubic(pixels, target)
    p, gh, gw = c.patch, target[0] // c.patch, target[1] // c.patch
    blocks = pixels.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3)
    return Hy4Image(blocks.reshape(gh * gw, 3 * p * p).astype(np.float32) / np.float32(127.5) - np.float32(1), (gh, gw))


def position_rows(table: np.ndarray, grid: tuple[int, int], edge: int) -> np.ndarray:
    """Bilinear resize of the learned grid with the reference's ``(size + 0.1) / edge`` scale."""
    def axis(size):
        source = np.maximum((np.arange(size) + 0.5) / ((size + 0.1) / edge) - 0.5, 0)
        lo = np.minimum(np.floor(source).astype(np.int64), edge - 1)
        return lo, np.minimum(lo + 1, edge - 1), (source - lo).astype(np.float32)

    (y0, y1, wy), (x0, x1, wx) = axis(grid[0]), axis(grid[1])
    cells = table[1:].reshape(edge, edge, -1)  # Row 0 belongs to an unused class token.
    wx, wy = wx[None, :, None], wy[:, None, None]
    top = cells[y0][:, x0] * (1 - wx) + cells[y0][:, x1] * wx
    low = cells[y1][:, x0] * (1 - wx) + cells[y1][:, x1] * wx
    return (top * (1 - wy) + low * wy).reshape(grid[0] * grid[1], -1).astype(np.float32)
