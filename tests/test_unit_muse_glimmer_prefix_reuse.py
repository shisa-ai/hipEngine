"""Muse Glimmer resident prefix bookkeeping, snapshot metadata, and mode plumbing.

CPU only: the session's token history and resume arithmetic are exercised on
an unallocated instance; the GPU behavior is covered by
tests/test_live_muse_glimmer_prefix_cache.py.
"""

from __future__ import annotations

from contextlib import contextmanager
import re
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.engine_loop import _SubmitPollTextRunner
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession
from hipengine.runtime.muse_glimmer_context import read_meta, write_meta


def _session(max_context: int = 64, chunk: int = 8) -> MuseGlimmerResidentSession:
    s = object.__new__(MuseGlimmerResidentSession)
    s.max_context, s.prefill_chunk, s._closed = max_context, chunk, False
    s._length, s._history_valid = 0, 0
    s._history = np.zeros(max_context, dtype=np.int64)
    s._history_tags = np.zeros(max_context, dtype=np.uint64)
    s._image_overrides = None
    s._prompt_visual_tags = None
    return s


def _write(s, ids, offset: int) -> None:
    ids = np.asarray(ids, dtype=np.int64)
    s._record_history(ids, offset)
    s._length = offset + ids.size


def test_reuse_is_the_common_prefix_rounded_to_a_chunk() -> None:
    s = _session()
    _write(s, range(100, 130), 0)
    prompt = list(range(100, 125)) + [7, 8, 9]
    assert s.reusable_prefix(prompt) == 24  # common 25 -> chunk boundary 24
    assert s.reusable_prefix(list(range(100, 105))) == 0  # one token always prefilled
    assert s.reusable_prefix([1, 2, 3] + list(range(103, 130))) == 0
    assert s.reusable_prefix(list(range(100, 140)), limit=20) == 16


def test_truncate_and_rewrite_bound_the_reusable_history() -> None:
    s = _session()
    _write(s, range(100, 130), 0)
    s.truncate(10)
    assert s.history.tolist() == list(range(100, 110))
    _write(s, [1, 2], 10)
    assert s.history.tolist() == list(range(100, 110)) + [1, 2]
    s.reset()
    assert s.history.size == 0


def test_image_rows_end_the_reusable_history() -> None:
    s = _session()
    s._image_overrides = {12: np.zeros(4, dtype=np.float32)}
    _write(s, range(100, 120), 0)
    s._image_overrides = None
    _write(s, [5, 6], 20)
    assert s.history.size == 12


def test_visual_tags_reuse_matching_image_and_reject_different_image() -> None:
    s = _session(chunk=8)
    ids = np.arange(100, 130)
    overrides = {pos: np.zeros(4, dtype=np.float32) for pos in range(2, 8)}
    tags = np.zeros(ids.size, dtype=np.uint64)
    tags[2:8] = 1234
    with s.image_input(overrides, visual_tags=tags):
        _write(s, ids, 0)
    assert s.history.size == ids.size
    # Same image, different suffix after the aligned image span: reuse the
    # image rows and text before it.
    same_prompt = list(ids[:12]) + [999]
    same_tags = np.zeros(len(same_prompt), dtype=np.uint64)
    same_tags[2:8] = 1234
    with s.image_input(overrides, visual_tags=same_tags):
        assert s.reusable_prefix(same_prompt) == 8
    # Different image with identical placeholder token ids: the content tag
    # mismatch stops reuse at the image start.
    other_tags = np.zeros(len(same_prompt), dtype=np.uint64)
    other_tags[2:8] = 5678
    with s.image_input(overrides, visual_tags=other_tags):
        assert s.reusable_prefix(same_prompt) == 0


def test_visual_tags_allow_chunk_aligned_resume_inside_an_image() -> None:
    s = _session(chunk=8)
    ids = np.arange(100, 130)
    overrides = {pos: np.zeros(4, dtype=np.float32) for pos in range(2, 12)}
    tags = np.zeros(ids.size, dtype=np.uint64)
    tags[2:12] = 4321
    with s.image_input(overrides, visual_tags=tags):
        _write(s, ids, 0)
    prompt = list(ids[:14]) + [999]
    prompt_tags = np.zeros(len(prompt), dtype=np.uint64)
    prompt_tags[2:12] = 4321
    with s.image_input(overrides, visual_tags=prompt_tags):
        # Common prefix is 14; the chunk boundary at 8 lies inside the image,
        # but all cached visual tags through 8 match.
        assert s.reusable_prefix(prompt) == 8
        s._begin_prefill(np.asarray(prompt, dtype=np.int64), 8)
    different = np.zeros(len(prompt), dtype=np.uint64)
    different[2:12] = 9999
    with s.image_input(overrides, visual_tags=different):
        with pytest.raises(ValueError, match="cached prefix"):
            s._begin_prefill(np.asarray(prompt, dtype=np.int64), 8)


def test_untagged_image_input_keeps_truncate_at_first_image_fallback() -> None:
    s = _session(chunk=8)
    ids = np.arange(100, 130)
    overrides = {pos: np.zeros(4, dtype=np.float32) for pos in range(2, 12)}
    with s.image_input(overrides):
        _write(s, ids, 0)
    assert s.history.size == 2
    with s.image_input(overrides):
        assert s.reusable_prefix(list(ids) + [999]) == 0


def test_resumed_chunks_keep_the_fresh_schedule() -> None:
    s = _session(chunk=8)
    assert list(s._prefill_chunks(20, 0)) == [(0, 8), (8, 16), (16, 20)]
    assert list(s._prefill_chunks(20, 8)) == [(8, 16), (16, 20)]


def test_prefill_refuses_a_start_past_the_cached_prefix() -> None:
    s = _session()
    _write(s, range(100, 116), 0)
    ids = np.arange(100, 120, dtype=np.int64)
    s._begin_prefill(ids, 16)
    assert s.length == 16
    ids[3] = 0
    with pytest.raises(ValueError, match="cached prefix"):
        s._begin_prefill(ids, 16)


def test_generator_multimodal_passes_visual_content_tags() -> None:
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
    from hipengine.generation.registry import (
        FinishDetails,
        GenerationOutput,
        GenerationRequest,
    )

    class Tokenizer:
        token_to_id = {
            "<|image_start|>": 10,
            "<|image|>": 11,
            "<|image_end|>": 12,
        }

        def encode(self, text, *, add_special_tokens=True):
            del add_special_tokens
            pieces = re.split(r"(<\|image_start\|>|<\|image\|>|<\|image_end\|>)", text)
            out = []
            for piece in pieces:
                if not piece:
                    continue
                if piece in self.token_to_id:
                    out.append(self.token_to_id[piece])
                else:
                    out.extend([20] * len(piece))
            return out

    class Session:
        def __init__(self):
            self.visual_tags = None

        @contextmanager
        def image_input(self, overrides, *, visual_tags=None):
            del overrides
            self.visual_tags = visual_tags
            yield self

        def close(self):
            pass

    class Vision:
        def encode(self, image, *, request=None):
            del request
            return np.full((3, 4), float(image.mean()), dtype=np.float32)

    generator = object.__new__(MuseGlimmerGGUFGenerator)
    generator._closed = False
    generator._lock = threading.RLock()
    generator.context_length = 64
    generator.tokenizer = Tokenizer()
    generator._session = Session()
    generator._vision_runner = Vision()

    def fake_generate(prepared):
        tags = generator._session.visual_tags
        assert tags is not None
        nonzero = np.flatnonzero(tags)
        assert nonzero.tolist() == [4, 5, 6]
        assert len(set(int(tags[position]) for position in nonzero)) == 1
        return (
            GenerationOutput(
                text="ok",
                generated_token_ids=(1,),
                finish_details=FinishDetails(reason="length"),
                prompt_tokens=len(prepared.prompts[0]),
            ),
        )

    generator.generate_detailed = fake_generate
    request = GenerationRequest(
        prompts=("hi <|patch|> bye",),
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        ignore_eos=True,
    )
    red = np.zeros((4, 4, 3), dtype=np.uint8)
    blue = np.full((4, 4, 3), 255, dtype=np.uint8)
    generator.generate_multimodal_detailed(
        "hi <|patch|> bye", {"items": [{"type": "image", "data": red}]}, request
    )
    red_tag = int(generator._session.visual_tags[4])
    generator.generate_multimodal_detailed(
        "hi <|patch|> bye", {"items": [{"type": "image", "data": red}]}, request
    )
    assert int(generator._session.visual_tags[4]) == red_tag
    generator.generate_multimodal_detailed(
        "hi <|patch|> bye", {"items": [{"type": "image", "data": blue}]}, request
    )
    assert int(generator._session.visual_tags[4]) != red_tag


def test_snapshot_metadata_round_trip(tmp_path) -> None:
    tokens = np.arange(5, dtype=np.int64)
    write_meta(tmp_path, {"tokens": 5, "target": {"n_layers": 2, "kv_dim": 4}}, tokens)
    meta, loaded = read_meta(tmp_path)
    assert meta["target"] == {"n_layers": 2, "kv_dim": 4}
    assert loaded.tolist() == tokens.tolist()
    (tmp_path / "context.json").write_text('{"format": "other", "tokens": 5}')
    with pytest.raises(ValueError, match="not a"):
        read_meta(tmp_path)


def test_serving_prefix_mode_reaches_the_generator() -> None:
    gen = object.__new__(MuseGlimmerGGUFGenerator)
    gen._prefix_cache_mode = "radix"
    runner = _SubmitPollTextRunner(gen, capacity=1)
    runner.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert gen.prefix_cache_mode == "off"
    assert gen.prefix_reuse_start(_session(), [1, 2, 3]) == 0
