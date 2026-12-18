"""Unit tests for NemoChonk Pixtral preprocessing and prompt expansion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hipengine.generation.nemochonk import NemochonkGenerator, render_nemochonk_chat_prompt
from hipengine.generation.nemochonk_multimodal import (
    NEMOCHONK_IMAGE_MARKER,
    expand_nemochonk_image_tokens,
    nemochonk_embedding_overrides,
    nemochonk_image_grid,
    nemochonk_image_rgb,
    nemochonk_media_images,
    nemochonk_patch_columns,
    preprocess_nemochonk_image,
)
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
    vision = _vision_config()
    base = [5, 10, 6, 10, 7]
    expanded, spans = expand_nemochonk_image_tokens(base, [(2, 2), (1, 3)], vision)
    assert expanded == (
        5,
        10, 10, 12,
        10, 10, 13,
        6,
        10, 10, 10, 13,
        7,
    )
    assert spans == ((1, 2, 4, 5), (8, 9, 10))
    with pytest.raises(ValueError, match="more image placeholders"):
        expand_nemochonk_image_tokens([10, 10], [(1, 1)], vision)
    with pytest.raises(ValueError, match="do not match attached images"):
        expand_nemochonk_image_tokens([10], [(1, 1), (1, 1)], vision)
    with pytest.raises(ValueError, match="must be positive"):
        expand_nemochonk_image_tokens([10], [(0, 1)], vision)


def test_embedding_overrides_bind_rows_and_reject_mismatch():
    features = [np.arange(12, dtype=np.float32).reshape(4, 3)]
    overrides = nemochonk_embedding_overrides(features, [(2, 5, 7, 9)])
    assert sorted(overrides) == [2, 5, 7, 9]
    np.testing.assert_array_equal(overrides[7], np.array([6.0, 7.0, 8.0], dtype=np.float32))
    with pytest.raises(ValueError, match="feature count"):
        nemochonk_embedding_overrides(features, [(1, 2), (3, 4)])
    with pytest.raises(ValueError, match="placeholder span"):
        nemochonk_embedding_overrides([np.zeros((3, 3), dtype=np.float32)], [(1, 2, 3, 4)])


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


def test_chat_marker_maps_to_image_token_without_splitting_user_text(tmp_path: Path):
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
        assert generator.vision_prompt_marker == NEMOCHONK_IMAGE_MARKER
        assert generator.vision_uses_chat_template is True
        assert generator.vision_media_input == "items"
        rendered = generator.render_chat_prompt(
            [{"role": "user", "content": NEMOCHONK_IMAGE_MARKER + " literal [IMG] text"}]
        )
        image_id = int(generator.tokenizer.special_token_ids["[IMG]"])
        assert tuple(rendered.token_ids).count(image_id) == 1
        # Literal control-token text in the user message is bytes, not [IMG].
        assert "[IMG]" in str(rendered)
        assert len(rendered.token_ids) == len(
            render_nemochonk_chat_prompt(
                [{"role": "user", "content": NEMOCHONK_IMAGE_MARKER + " literal [IMG] text"}],
                generator.tokenizer,
                special_markers={NEMOCHONK_IMAGE_MARKER: image_id},
            ).token_ids
        )
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        expanded, spans = expand_nemochonk_image_tokens(
            rendered.token_ids, [(2, 2)], generator.spec.vision
        )
        count = generator.count_multimodal_tokens(
            rendered, {"items": [{"type": "image", "data": rgb}]}
        )
        assert count == len(expanded)
        assert len(spans) == 1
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
