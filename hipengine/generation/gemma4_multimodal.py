"""Prompt preparation for Gemma 4 image embedding spans."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext

from hipengine.generation.prompt_images import place_images
from hipengine.loading.gemma4_image import gemma4_vision_resize_target

IMAGE_MARKER = '<|image|>'
IMAGE_BEGIN = '<|image>'
IMAGE_END = '<image|>'


def gemma4_media_images(media):
    """Accept one RGB array or the server's ordered image-item mapping."""

    if isinstance(media, Mapping):
        items = tuple(media.get('items', ()))
        if not items:
            raise ValueError('Gemma 4 image input requires at least one image item')
        images = []
        for item in items:
            if not isinstance(item, Mapping) or item.get('type') != 'image':
                raise NotImplementedError('Gemma 4 multimodal input implements images, not video or audio')
            if 'data' not in item:
                raise ValueError('Gemma 4 image item requires data')
            images.append(item['data'])
        return tuple(images)
    return (media,)


def gemma4_marked_prompt(prompt, count, render_chat):
    """The rendered chat of a prompt with one marker for each of its ``count`` images.

    A preformatted conversation is already rendered, including its thinking policy. Plain text becomes one user turn
    through the artifact template, behind its images if it does not mark their places.
    """

    text = str(prompt)
    markers = text.count(IMAGE_MARKER)
    if markers == 0:
        text = '\n'.join((*(IMAGE_MARKER for _ in range(count)), text))
    elif markers != count:
        raise ValueError(f'Gemma 4 image markers ({markers}) do not match images ({count})')
    if '<|turn>' not in text:
        text = render_chat([{'role':'user', 'content':text}])
    return text


def expand_gemma4_images(ids, images, config, token_to_id):
    """``ids`` with each image marker replaced by the tokens of its image, and where they sit."""

    begin, soft, end = (token_to_id.get(name) for name in (IMAGE_BEGIN, IMAGE_MARKER, IMAGE_END))
    if None in (begin, soft, end):
        raise ValueError('Gemma 4 tokenizer lacks the image begin, soft or end token')

    def tokens(image):
        height, width = gemma4_vision_resize_target(
            *image.size, patch_size=config.patch_size, max_soft_tokens=config.max_soft_tokens,
            pooling_kernel_size=config.pooling_kernel_size)
        rows, columns = height // config.patch_size, width // config.patch_size
        config.check_grid(rows, columns)
        return [begin, *[soft] * (rows * columns // config.pooling_kernel_size ** 2), end]

    return place_images(ids, images, placeholder=soft, row_token=soft, tokens=tokens)


def gemma4_image_input(runner, images, start, count):
    """A context in which ``runner`` reads the images among the tokens ``start : start + count``, whole ones."""

    spans = [] if images is None else [
        (int(span.rows[0]), int(span.rows[-1]) + 1) for span in images.images.spans if start <= span.rows[0] < start + count]
    if not spans:
        return nullcontext()
    return runner.image_input({start + offset + row: values for offset, rows in images.runs(start, count)
                               for row, values in enumerate(rows)}, spans)
