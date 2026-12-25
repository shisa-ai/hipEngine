"""Muse Glimmer resident prefix bookkeeping, snapshot metadata, and mode plumbing.

CPU only: the session's token history and resume arithmetic are exercised on
an unallocated instance; the GPU behavior is covered by
tests/test_live_muse_glimmer_prefix_cache.py.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import re
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.engine_loop import _SubmitPollTextRunner
from hipengine.generation.multimodal_prefix import visual_tags_from_ranges
from hipengine.generation.muse_glimmer_dflash import MuseGlimmerDFlashTextProvider
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator, prefix_cache_telemetry
from hipengine.generation.registry import GenerationOutput
from hipengine.kvcache.prefix_store import PrefixStore
from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession
from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter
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
    gen._prefix_cache_mode, gen._lock = "radix", threading.RLock()
    runner = _SubmitPollTextRunner(gen, capacity=1)
    runner.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert gen.prefix_cache_mode == "off"
    assert gen.prefix_reuse_start(_session(), [1, 2, 3]) == 0


class _HostMemory:
    """Device calls over host buffers."""

    def __init__(self) -> None:
        self.live: dict[int, ctypes.Array] = {}

    def malloc(self, size):
        owner = ctypes.create_string_buffer(size)
        self.live[ctypes.addressof(owner)] = owner
        return ctypes.addressof(owner)

    def free(self, ptr):
        del self.live[ptr]

    def memcpy(self, dst, src, size, kind):
        ctypes.memmove(dst, src, size)


class _Blocks:
    """The addresses of the blocks that are allocated."""

    def __init__(self, memory) -> None:
        self.memory = memory

    def __contains__(self, ptr) -> bool:
        return any(base <= ptr < base + len(owner) for base, owner in self.memory.live.items())


def _kv(layers: int, rows: int, width: int):
    arrays = [np.full((rows, width), -1, np.int16) for _ in range(2 * layers)]
    buffers = [SimpleNamespace(ptr=a.ctypes.data) for a in arrays]
    return arrays, list(zip(buffers[::2], buffers[1::2], strict=True))


def _conversations(chunk: int = 8, budget: int = 1 << 20):
    """A generator whose KV rows spell their token, as a prefill would leave them."""
    s = _session(chunk=chunk)
    s.runtime, s.config = _HostMemory(), SimpleNamespace(n_layers=2, kv_dim=3)
    s.arrays, s._kv = _kv(2, s.max_context, 3)
    gen = object.__new__(MuseGlimmerGGUFGenerator)
    gen._prefix_cache_mode, gen._prefixes = "radix", PrefixStore(s.runtime.free, budget)
    gen._lock, gen._closed = threading.RLock(), False

    def prefill(ids, start):
        s._begin_prefill(np.asarray(ids), start)
        for n, a in enumerate(s.arrays):
            a[start:len(ids)] = np.asarray(ids[start:])[:, None] + 1000 * n
        _write(s, ids[start:], start)

    def ask(ids):
        start = gen.prefix_reuse_start(s, ids)
        for n, a in enumerate(s.arrays):
            np.testing.assert_array_equal(a[:start], np.repeat(np.asarray(ids[:start])[:, None] + 1000 * n, 3, 1))
        prefill(ids, start)
        return start

    return gen, s, ask


def test_a_conversation_returns_after_another_used_the_session() -> None:
    gen, s, ask = _conversations()
    system = list(range(100, 112))
    first, second = system + list(range(200, 220)), system + list(range(300, 320))
    assert ask(first) == 0
    assert ask(first + [1, 2]) == 32
    assert len(gen._prefixes) == 0  # One conversation is never copied.
    assert ask(second) == 8
    assert ask(first + [1, 2, 3]) == 32
    assert ask(second + [4]) == 32
    assert len(gen._prefixes) == 7  # The shared chunk is stored once.
    gen.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert not s.runtime.live


def test_a_full_store_keeps_the_prefix_the_prompt_needs() -> None:
    gen, s, ask = _conversations(budget=3 * 2 * 2 * 8 * 3 * 2)
    assert s.prefix_block_bytes == 192
    prompts = [list(range(at, at + 25)) for at in (100, 200, 300)]
    assert [ask(p) for p in prompts] == [0, 0, 0]
    assert ask(prompts[1]) == 24  # Storing the third prompt must not evict the second.
    assert gen._prefixes.nbytes <= gen._prefixes.budget


@pytest.mark.parametrize("ending", ["off", "close"])
def test_the_store_is_not_emptied_while_a_prompt_is_restored(ending) -> None:
    """Another thread turns the cache off, or closes the model, in the middle of a copy."""
    gen, s, ask = _conversations()
    first, copy = list(range(100, 132)), s.runtime.memcpy
    ask(first)
    ask(list(range(200, 232)))
    gen._session = SimpleNamespace(close=lambda: None)
    waiting, others, blocks = threading.Event(), [], _Blocks(s.runtime)

    def end():
        waiting.set()
        gen.configure_engine_loop(SimpleNamespace(prefix_cache="off")) if ending == "off" else gen.close()

    def memcpy(dst, src, size, kind):
        if not others:
            others.append(threading.Thread(target=end))
            others[0].start()
            assert waiting.wait(5)
            others[0].join(0.05)
            assert others[0].is_alive()
        assert src in blocks or dst in blocks
        copy(dst, src, size, kind)

    s.runtime.memcpy = memcpy
    with gen._lock:  # As a request does.
        assert ask(first + [1]) == 32
    others[0].join(5)
    assert not others[0].is_alive() and not s.runtime.live and not len(gen._prefixes)


def test_another_image_does_not_restore_a_stored_prefix() -> None:
    gen, s, ask = _conversations()
    ids, overrides = list(range(100, 120)), {pos: np.zeros(4, np.float32) for pos in range(2, 6)}

    def look(tag):
        with s.image_input(overrides, visual_tags=visual_tags_from_ranges(20, [(2, 6)], [tag])):
            return ask(ids)

    assert look(7) == 0
    assert ask(list(range(500, 520))) == 0
    assert look(8) == 0
    assert look(7) == 16


class _Drafter:
    """The drafter's cursor and rows without its weights."""

    kv_start = MuseGlimmerDFlashDrafter.kv_start
    context_length = MuseGlimmerDFlashDrafter.context_length
    for _name in ("can_resume", "reset", "skip_to", "truncate", "prefix_block_bytes", "save_prefix", "load_prefix"):
        locals()[_name] = getattr(MuseGlimmerDFlashDrafter, _name)

    def __init__(self, window: int) -> None:
        self.config = SimpleNamespace(sliding_window=window, n_layers=1, n_kv_heads=1, head_dim=2)
        self.runtime, self.max_context, self._kv_capacity = _HostMemory(), 64, 64
        self._ctx_len = self._kv_start = 0
        self.arrays, self._kv = _kv(1, 64, 2)

    def fill(self, ids) -> None:
        for a in self.arrays:
            a[self._ctx_len - self._kv_start:len(ids) - self._kv_start] = np.asarray(ids[self._ctx_len:])[:, None]
        self._ctx_len = len(ids)

    def rows(self):
        return self.arrays[0][:self._ctx_len - self._kv_start, 0].tolist()


def _draft_turns(window: int = 10):
    gen, s, ask = _conversations()
    provider = object.__new__(MuseGlimmerDFlashTextProvider)
    provider.target, provider._drafter_tokens = gen, np.zeros(0, np.int64)
    drafter = _Drafter(window)
    provider._drafts = PrefixStore(drafter.runtime.free, 1 << 20)
    gen._speculative_provider = provider

    def turn(ids):
        start = provider._resume(s, drafter, tuple(ids))
        # What the drafter reads next is its last window, and every row there is from this prompt.
        assert drafter.context_length == start and len(ids) - drafter.kv_start >= min(len(ids), window)
        assert drafter.rows() == ids[drafter.kv_start:start]
        ask(ids)
        drafter.fill(ids)
        provider._drafter_tokens = np.asarray(ids)
        return start

    return provider, drafter, ask, turn


def test_draft_rows_return_with_their_conversation() -> None:
    provider, drafter, _ask, turn = _draft_turns()
    first, second = list(range(100, 134)), list(range(200, 234))
    assert turn(first) == 0
    assert turn(first + [1]) == 32 and len(provider._drafts) == 0
    assert turn(second) == 0
    assert turn(first + [1, 2]) == 32 and drafter.kv_start == 16
    assert turn(second + [3]) == 32
    provider.target.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert not drafter.runtime.live and not len(provider._drafts)


def test_missing_draft_rows_cost_one_window_not_the_prompt() -> None:
    provider, drafter, ask, turn = _draft_turns()
    first = list(range(100, 140))
    assert ask(first) == 0  # A sampled request: the target reads it and the drafter does not.
    assert turn(first + [1]) == 24  # 40 tokens are cached; the drafter needs the last ten.
    provider.target.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert turn(first + [1, 2]) == 0


def test_a_streamed_draft_reply_reports_its_reuse() -> None:
    provider = object.__new__(MuseGlimmerDFlashTextProvider)
    telemetry = prefix_cache_telemetry(
        mode="radix", prompt_tokens=9, generated_tokens=1, reused_tokens=8, execution_path="x")
    provider.generate_detailed = lambda request: [GenerationOutput(text="a", telemetry=telemetry)]
    (chunk,) = provider.stream_detailed(None)
    assert chunk.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 8
