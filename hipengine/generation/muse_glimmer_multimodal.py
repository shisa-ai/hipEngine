"""Prompt preparation for Muse Glimmer image embedding spans.

Placement matches the mtmd muse-glimmer handler and the captured oracle:
``<|image_start|>`` + n_out ``<|image|>`` placeholder rows + ``<|image_end|>``.
The ATEM chat template renders ``<|patch|>`` for image content parts; that
marker (or the mtmd default ``<__media__>``) is accepted as the media position.
"""
from __future__ import annotations

from collections.abc import Mapping

from hipengine.generation.prompt_images import place_images
from hipengine.kernels.cpu_reference.muse_glimmer_vision import grid_size

IMAGE_BEGIN = '<|image_start|>'
IMAGE_END = '<|image_end|>'
IMAGE_SOFT = '<|image|>'
MEDIA_MARKERS = ('<|patch|>', '<__media__>')


def muse_glimmer_media_images(media):
    """Accept one RGB array/path or an ordered image-item mapping."""

    if isinstance(media, Mapping):
        items = tuple(media.get('items', ()))
        if not items:
            raise ValueError('Muse Glimmer image input requires at least one image item')
        images = []
        for item in items:
            if not isinstance(item, Mapping) or item.get('type') != 'image':
                raise NotImplementedError('Muse Glimmer multimodal input implements images, not video or audio')
            if 'data' not in item:
                raise ValueError('Muse Glimmer image item requires data')
            images.append(item['data'])
        return tuple(images)
    return (media,)


def muse_glimmer_image_text(prompt, count):
    """``prompt`` with ``<|patch|>`` where its ``count`` images go: at its markers, else before the text."""

    text = str(prompt)
    marker = next((m for m in MEDIA_MARKERS if m in text), None)
    if marker is None:
        return '\n'.join((*(MEDIA_MARKERS[0] for _ in range(count)), text))
    return text.replace(marker, MEDIA_MARKERS[0])


def expand_muse_glimmer_images(ids, images, token_to_id, vision):
    """Replace each ``<|patch|>`` by the image's start, soft and end tokens."""

    patch, begin, soft, end = (
        token_to_id.get(name) for name in (MEDIA_MARKERS[0], IMAGE_BEGIN, IMAGE_SOFT, IMAGE_END)
    )
    if None in (patch, begin, soft, end):
        raise ValueError('Muse Glimmer tokenizer lacks the image patch, begin, soft or end token')
    if soft in ids:
        raise ValueError('Muse Glimmer prompt contains unmatched image placeholders')
    side = vision.patch_size * vision.spatial_merge_size

    def tokens(image):
        height, width = image.size
        w, h = grid_size(width, height, side, vision.max_image_tokens)
        return [begin, *[soft] * (w // side * (h // side)), end]

    return place_images(ids, images, placeholder=patch, row_token=soft, tokens=tokens)


__all__ = [
    'IMAGE_BEGIN', 'IMAGE_END', 'IMAGE_SOFT', 'MEDIA_MARKERS',
    'expand_muse_glimmer_images', 'muse_glimmer_image_text', 'muse_glimmer_media_images',
]
