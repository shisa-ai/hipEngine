"""The vision tower of the Qwen4 family writes rows as wide as its text model reads them."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine.loading import qwen4_exp_vision_gguf as vision


def _header(width: int, *, stated: int | None = None):
    metadata = {
        "general.architecture": "clip", "clip.projector_type": "qwen3vl_merger", "clip.vision.block_count": 27,
        "clip.vision.embedding_length": 1152, "clip.vision.feed_forward_length": 4304,
        "clip.vision.projection_dim": width if stated is None else stated, "clip.vision.attention.head_count": 16,
        "clip.vision.patch_size": 16, "clip.vision.spatial_merge_size": 2, "clip.vision.image_size": 768,
        "clip.vision.attention.layer_norm_epsilon": 1e-6}
    formats = vision._qtypes()
    return SimpleNamespace(path=Path("mmproj.gguf"), metadata=metadata, tensors=[
        SimpleNamespace(name=name, shape=shape, ggml_type_name=formats[name])
        for name, shape in vision._shapes(width).items()])


@pytest.mark.parametrize("width", [2048, 2560])
def test_the_towers_of_both_models_are_valid(width):
    checked = vision.validate_qwen4_exp_vision_gguf([_header(width)])
    assert checked.passed, (checked.metadata_errors, checked.shape_errors)
    assert checked.config.output_size == width


def test_the_stated_width_has_to_be_that_of_the_weights():
    checked = vision.validate_qwen4_exp_vision_gguf([_header(2048, stated=2560)])
    assert not checked.passed and any("mm.2.weight" in error for error in checked.shape_errors)
    assert any("output_size=0" in error for error in
               vision.validate_qwen4_exp_vision_gguf([_header(2048, stated=0)]).metadata_errors)
