"""Unit tests for NemoChonk Pixtral preprocessing and prompt expansion."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hipengine.generation.nemochonk import NemochonkGenerator
from hipengine.generation.nemochonk_multimodal import (
    expand_nemochonk_images,
    nemochonk_image_grid,
    nemochonk_image_rgb,
    nemochonk_media_images,
    nemochonk_patch_columns,
    preprocess_nemochonk_image,
)
from hipengine.generation.prompt_images import PromptImage
from hipengine.generation.registry import GenerationRequest
from hipengine.loading.safetensors import load_weight_index
from hipengine.models.nemochonk import (
    NEMOCHONK,
    NemochonkVisionConfig,
    parse_nemochonk_spec,
)
from tests._nemochonk_tiny import (
    tiny_params,
    write_tiny_nemochonk_checkpoint,
)


def _vision_config(**overrides) -> NemochonkVisionConfig:
    params = tiny_params(with_vision=True)
    spec = parse_nemochonk_spec(params)
    assert spec.vision is not None
    base = {
        "hidden_size": spec.vision.hidden_size,
        "num_hidden_layers": spec.vision.num_hidden_layers,
        "num_attention_heads": spec.vision.num_attention_heads,
        "intermediate_size": spec.vision.intermediate_size,
        "patch_size": spec.vision.patch_size,
        "spatial_merge_size": spec.vision.spatial_merge_size,
        "image_size": spec.vision.image_size,
        "max_image_size": spec.vision.max_image_size,
        "num_channels": spec.vision.num_channels,
        "rope_theta": spec.vision.rope_theta,
        "image_token_id": spec.vision.image_token_id,
        "image_break_token_id": spec.vision.image_break_token_id,
        "image_end_token_id": spec.vision.image_end_token_id,
        "mm_projector_id": spec.vision.mm_projector_id,
        "add_pre_mm_projector_layer_norm": spec.vision.add_pre_mm_projector_layer_norm,
        "adapter_bias": spec.vision.adapter_bias,
        "projector_gelu_tanh_approximate": spec.vision.projector_gelu_tanh_approximate,
    }
    base.update(overrides)
    return NemochonkVisionConfig(**base)


def test_image_grid_matches_patch_merge_geometry_and_max_cap():
    vision = _vision_config()
    assert nemochonk_image_grid(8, 8, vision) == (2, 2)
    # max side 8 scales 16x8 by 1/2 to 8x4 -> two merged rows, one column.
    assert nemochonk_image_grid(16, 8, vision) == (2, 1)
    assert nemochonk_image_grid(1, 1, vision) == (1, 1)
    # Real Mistral Pixtral geometry: patch 14, spatial merge 2 -> stride 28.
    real = _vision_config(patch_size=14, spatial_merge_size=2, max_image_size=1540)
    assert nemochonk_image_grid(1540, 1540, real) == (55, 55)
    assert nemochonk_image_grid(770, 1540, real) == (28, 55)


def test_preprocess_image_normalizes_patchifies_and_composites_alpha():
    vision = _vision_config()
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    image = preprocess_nemochonk_image(rgb, vision)
    assert image.grid == (2, 2)
    assert image.patch_grid == (4, 4)
    assert image.target_size == (8, 8)
    assert image.num_soft_tokens == 4
    assert image.pixels_chw.shape == (3, 8, 8)
    assert image.pixels_chw.dtype == np.float32
    assert np.isfinite(image.pixels_chw).all()
    # Red channel is (255/255 - mean)/std, other channels are (0 - mean)/std.
    assert image.pixels_chw[0, 0, 0] == pytest.approx((1.0 - 0.48145466) / 0.26862954, rel=1e-6)
    assert image.pixels_chw[1, 0, 0] == pytest.approx((0.0 - 0.4578275) / 0.26130258, rel=1e-6)

    # Transparent pixels composite on white, matching the reference preprocessor.
    rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    composited = nemochonk_image_rgb(rgba)
    assert composited.shape == (8, 8, 3)
    assert np.all(composited == 255)

    with pytest.raises(ValueError, match="integer RGB"):
        nemochonk_image_rgb(np.zeros((8, 8, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="HWC RGB"):
        nemochonk_image_rgb(np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        nemochonk_image_rgb(np.full((8, 8, 3), 256, dtype=np.int32))


def test_image_file_path_matches_array(tmp_path: Path):
    vision = _vision_config()
    rgb = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    path = tmp_path / "image.png"
    Image.fromarray(rgb).save(path)
    from_path = preprocess_nemochonk_image(path, vision)
    from_array = preprocess_nemochonk_image(rgb, vision)
    np.testing.assert_array_equal(from_path.pixels_chw, from_array.pixels_chw)


def test_patch_columns_are_raster_order():
    image = np.arange(3 * 4 * 8, dtype=np.float32).reshape(3, 4, 8)
    patches = nemochonk_patch_columns(image, 2)
    assert patches.shape == (8, 12)
    expected = []
    for row in range(2):
        for col in range(4):
            expected.append(
                image[:, row * 2 : row * 2 + 2, col * 2 : col * 2 + 2].reshape(-1)
            )
    np.testing.assert_array_equal(patches, np.stack(expected, axis=0))


def test_expand_image_tokens_layout_spans_and_errors():
    vision = replace(_vision_config(), max_image_size=64)
    stride = vision.patch_merge_size

    def image(rows, columns):
        return PromptImage(np.zeros((rows * stride, columns * stride, 3), dtype=np.uint8))

    images = image(2, 2), image(1, 3)
    ids, placed = expand_nemochonk_images([5, 10, 6, 10, 7], images, vision)
    assert ids == (
        5,
        10, 10, 12,
        10, 10, 13,
        6,
        10, 10, 10, 13,
        7,
    )
    assert [span.rows.tolist() for span in placed.spans] == [[1, 2, 4, 5], [8, 9, 10]]
    for value, span in zip(images, placed.spans, strict=True):
        assert preprocess_nemochonk_image(value.pixels, vision).num_soft_tokens == len(span.rows)
    for marks, given in (([10, 10], images[:1]), ([10], images)):
        with pytest.raises(ValueError, match="image placeholders for"):
            expand_nemochonk_images(marks, given, vision)


def test_media_images_accepts_single_image_and_items_and_rejects_video():
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    assert nemochonk_media_images(rgb) == (rgb,)
    assert nemochonk_media_images({"items": [{"type": "image", "data": rgb}]}) == (rgb,)
    with pytest.raises(ValueError, match="at least one image"):
        nemochonk_media_images({"items": []})
    with pytest.raises(NotImplementedError, match="images, not video"):
        nemochonk_media_images({"items": [{"type": "video", "data": rgb}]})
    with pytest.raises(ValueError, match="requires data"):
        nemochonk_media_images({"items": [{"type": "image"}]})


def test_typed_image_parts_become_image_tokens_and_text_never_does(tmp_path: Path):
    params = tiny_params(pattern="M-M*E", with_vision=True, vocab_size=1256)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=256,
    )
    try:
        assert generator.supports_vision
        encode, special = generator.tokenizer.encode, generator.tokenizer.special_token_ids
        seen = [{"type": "text", "text": "see [IMG] "}, {"type": "image"}, {"type": "text", "text": "ok"}]
        rendered = generator.render_chat_prompt([
            {"role": "user", "content": seen},
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": [{"type": "image"}, {"type": "text", "text": "shot"}]},
        ])
        # Literal control-token text in a message is bytes, not [IMG].
        assert "see [IMG] " in str(rendered)
        ids = rendered.token_ids
        assert ids[ids.index(special["[INST]"]):] == (
            special["[INST]"], *encode("see [IMG] "), special["[IMG]"], *encode("ok"), special["[/INST]"],
            *encode("a"), generator.tokenizer.eos_id,
            special["[TOOL_RESULTS]"], special["[IMG]"], *encode("shot"), special["[/TOOL_RESULTS]"],
        )
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        media = {"items": [{"type": "image", "data": rgb}] * 2}
        expanded, placed = generator.expand_prompt_images(ids, [PromptImage(rgb)] * 2)
        assert generator.count_multimodal_tokens(rendered, media) == len(expanded) == placed.length
        # Plain text is one user turn: images at its markers, or before it.
        marked = generator._image_prompt("a[IMG]b[IMG]", media).media.spans
        ahead = generator._image_prompt("a[IMG]b", media).media.spans
        assert marked[1].start - marked[0].end == 1 and ahead[1].start == ahead[0].end
        # Drafting reads no image rows, so it must refuse the prompt instead of dropping its images.
        request = GenerationRequest(prompts=(generator._image_prompt("a", media),), max_tokens=2, temperature=0.0,
                                    top_p=1.0, ignore_eos=True)
        generator._validate_request(request)
        with pytest.raises(NotImplementedError, match="images with speculative MTP"):
            generator._validate_request(request, speculative=True)
    finally:
        generator.close()


def test_generator_without_vision_rejects_image_requests(tmp_path: Path):
    params = tiny_params(pattern="M-M*E", vocab_size=1256)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=256,
    )
    try:
        assert not generator.supports_vision
        with pytest.raises(NotImplementedError, match="vision_encoder"):
            generator.count_multimodal_tokens("describe", np.zeros((8, 8, 3), dtype=np.uint8))
    finally:
        generator.close()
