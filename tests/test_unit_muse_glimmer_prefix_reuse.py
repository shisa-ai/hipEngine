"""Muse Glimmer resident prefix bookkeeping, snapshot metadata, and mode plumbing.

CPU only: the session's token history and resume arithmetic are exercised on
an unallocated instance; the GPU behavior is covered by
tests/test_live_muse_glimmer_prefix_cache.py.
"""

from __future__ import annotations

from collections import Counter
import ctypes
import re
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.engine_loop import _SubmitPollTextRunner
from hipengine.generation.muse_glimmer_dflash import DrafterRows, MuseGlimmerDFlashTextProvider
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator, prefix_cache_telemetry
from hipengine.generation.prompt_images import ImageRows, ImageSpan, PromptImage, PromptImages, RecentImages
from hipengine.generation.registry import FinishDetails, GenerationOutput, GenerationRequest
from hipengine.kernels.cpu_reference.muse_glimmer import MuseGlimmerConfig
from hipengine.kvcache.prompt_parts import block_bytes
from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession
from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter
from hipengine.runtime.muse_glimmer_context import read_meta, write_meta


def _session(max_context: int = 64, chunk: int = 8) -> MuseGlimmerResidentSession:
    s = object.__new__(MuseGlimmerResidentSession)
    s.max_context, s.prefill_chunk, s._closed = max_context, chunk, False
    s._length, s._history_valid = 0, 0
    s._history = np.zeros(max_context, dtype=np.int64)
    s._history_tags = np.zeros(max_context, dtype=np.uint64)
    s._images = None
    return s


def _images(length: int, start: int, end: int, shade: int, encoded: list | None = None) -> ImageRows:
    """One image of the given shade whose rows are positions ``start:end`` of a prompt of ``length``."""

    image = PromptImage(np.full((4, 4, 3), shade, np.uint8))

    def encode(image):
        if encoded is not None:
            encoded.append(int(image.pixels[0, 0, 0]))
        return np.zeros((end - start, 4), np.float32)

    span = ImageSpan(image, start, end, np.arange(start, end))
    return ImageRows(PromptImages(length, (span,)), encode, 4)


def _held(s, prompt) -> int:
    """What the session itself still holds of a prompt."""
    gen = object.__new__(MuseGlimmerGGUFGenerator)
    gen._reuse, s.runtime, s.config = PromptReuse(s.max_context), _HostMemory(), SimpleNamespace(kv_dim=1)
    s.arrays, s._kv = _kv(1, s.max_context, 1)
    return gen.prefix_reuse_start(s, prompt)


def _write(s, ids, offset: int) -> None:
    ids = np.asarray(ids, dtype=np.int64)
    s._record_history(ids, offset)
    s._length = offset + ids.size


def test_reuse_is_the_common_prefix_rounded_to_a_chunk() -> None:
    s = _session()
    _write(s, range(100, 130), 0)
    prompt = list(range(100, 125)) + [7, 8, 9]
    assert _held(s, prompt) == 24  # common 25 -> chunk boundary 24
    assert _held(s, list(range(100, 105))) == 0  # one token always prefilled
    assert _held(s, [1, 2, 3] + list(range(103, 130))) == 0


def test_truncate_and_rewrite_bound_the_reusable_history() -> None:
    s = _session()
    _write(s, range(100, 130), 0)
    s.truncate(10)
    assert s.history.tolist() == list(range(100, 110))
    _write(s, [1, 2], 10)
    assert s.history.tolist() == list(range(100, 110)) + [1, 2]
    s.reset()
    assert s.history.size == 0


def test_an_image_is_reused_only_for_the_same_content() -> None:
    s = _session(chunk=8)
    ids = np.arange(100, 130)
    with s.image_input(_images(30, 2, 8, 12)):
        _write(s, ids, 0)
    assert s.history.size == ids.size
    # Same image, different suffix after the aligned image span: reuse the
    # image rows and text before it.
    same_prompt = list(ids[:12]) + [999]
    with s.image_input(_images(13, 2, 8, 12)):
        assert _held(s, same_prompt) == 8
    # A different image, or none, behind identical token ids stops reuse at
    # the image start.
    with s.image_input(_images(13, 2, 8, 56)):
        assert _held(s, same_prompt) == 0
    assert _held(s, same_prompt) == 0


def test_a_prefill_may_resume_inside_an_image() -> None:
    s = _session(chunk=8)
    ids = np.arange(100, 130)
    with s.image_input(_images(30, 2, 12, 43)):
        _write(s, ids, 0)
    prompt = list(ids[:14]) + [999]
    with s.image_input(_images(15, 2, 12, 43)):
        # Common prefix is 14; the chunk boundary at 8 lies inside the image,
        # but all cached visual tags through 8 match.
        assert _held(s, prompt) == 8
        s._begin_prefill(np.asarray(prompt, dtype=np.int64), 8)
    with s.image_input(_images(15, 2, 12, 99)):
        with pytest.raises(ValueError, match="cached prefix"):
            s._begin_prefill(np.asarray(prompt, dtype=np.int64), 8)


def test_prefill_observes_stop_before_submitting_another_chunk():
    s = _session(chunk=8)
    checks = []

    def check():
        if checks:
            raise TimeoutError('cancel')
        checks.append(True)

    chunks = s._prefill_chunks(20, 0, check)
    assert next(chunks) == (0, 8)
    with pytest.raises(TimeoutError, match='cancel'):
        next(chunks)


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


def _image_generator(encoded: list):
    """The generator over a session that keeps history but computes nothing."""

    names = {"<|patch|>": 9, "<|image_start|>": 10, "<|image|>": 11, "<|image_end|>": 12}

    class Tokenizer:
        token_to_id = names

        def encode(self, text, *, add_special_tokens=True):
            pieces = re.split("(" + "|".join(map(re.escape, names)) + ")", text)
            return [token for piece in pieces for token in ([names[piece]] if piece in names else [20] * len(piece))]

        def decode(self, ids, **_):
            return "ok"

    class Vision:
        def encode(self, pixels, *, request=None):
            encoded.append(int(pixels[0, 0, 0]))
            return np.zeros((pixels.shape[0] // 4 * (pixels.shape[1] // 4), 4), np.float32)

    s = _session(max_context=128, chunk=8)
    seen = []

    def prefill(ids, start=0, check_stop=None):
        ids = np.asarray(ids)
        s._begin_prefill(ids, start)
        for first, end in s._prefill_chunks(ids.size, start):
            if s._images is not None:
                seen.extend(first + offset + i for offset, rows in s._images.runs(first, end - first)
                            for i in range(len(rows)))
            _write(s, ids[first:end], first)
            yield end
        return np.zeros(32, np.float32)

    def decode_step(token, *, remaining_steps=1):
        assert s._images is None  # Decode must be free to use its graph.
        _write(s, [token], s._length)
        return np.zeros(32, np.float32)

    s.prefill_steps, s.decode_step, s.decode_launches = prefill, decode_step, Counter()
    s.decode_graph_stats = lambda before: None
    gen = object.__new__(MuseGlimmerGGUFGenerator)
    gen._closed, gen._lock = False, threading.RLock()
    gen.context_length = gen.max_prompt_tokens = 128
    gen.config = MuseGlimmerConfig(
        n_layers=1, n_embd=4, n_ff=8, n_heads=1, n_kv_heads=1, head_dim=4, vocab_size=32, rope_freq_base=1e4,
        rms_eps=1e-5, post_norm_eps=1e-5, sliding_window=8, swa_pattern=(False,), logit_scale=1.0,
        final_logit_softcapping=None,
    )
    gen.tokenizer, gen._session, gen._vision_runner = Tokenizer(), s, Vision()
    gen._recent_images, gen._lanes, gen._shared_checks = RecentImages(), [], None
    gen._vision_config = SimpleNamespace(patch_size=2, spatial_merge_size=2, max_image_tokens=16)
    gen._reuse, gen._speculative_provider = PromptReuse(s.max_context), None
    s.runtime, s.config = _HostMemory(), SimpleNamespace(kv_dim=3)
    s.arrays, s._kv = _kv(1, s.max_context, 3)
    gen.stop_ids = lambda request: frozenset()
    return gen, seen


def _image_request(prompt="", max_tokens=2) -> GenerationRequest:
    return GenerationRequest(prompts=(prompt,), max_tokens=max_tokens, temperature=0.0, top_p=1.0, ignore_eos=True)


def test_generator_reads_images_at_their_markers_and_reuses_them_by_content() -> None:
    encoded: list[int] = []
    gen, seen = _image_generator(encoded)
    red, blue, green = (np.full((8, 12, 3), shade, np.uint8) for shade in (1, 2, 3))

    def ask(prompt, *images):
        seen.clear()
        encoded.clear()
        media = {"items": [{"type": "image", "data": image} for image in images]}
        out = gen.generate_multimodal_detailed(prompt, media, _image_request(prompt))
        return out.prompt_tokens, out.telemetry.diagnostics["prefix_cache"]["reused_tokens"]

    # Four letters, the start token, 2 x 3 rows, the end token and the text after them.
    assert ask("abcd<|patch|>efghijkl", red) == (20, 0)
    assert seen == [5, 6, 7, 8, 9, 10] and encoded == [1]
    # The cached prefix ends behind the image, so nothing is encoded.
    assert ask("abcd<|patch|>efghijkl and more", red) == (29, 16) and not encoded
    # The same tokens over another image share only what comes before it.
    assert ask("abcd<|patch|>efghijkl and more", blue) == (29, 0) and encoded == [2]
    # A later turn adds an image: only that one is encoded.
    assert ask("abcd<|patch|>efghijkl and more<|patch|>", blue, green) == (37, 24) and encoded == [3]
    # The prefix cache resumes inside that image, whose rows are still at hand.
    assert ask("abcd<|patch|>efghijkl and more<|patch|>ok", blue, green) == (39, 32) and not encoded and seen
    # Without a marker the images come first.
    assert ask("hi", red)[0] == 8 + 3 and seen == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match="1 image placeholders for 2"):
        ask("<|patch|>", red, blue)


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
    gen._reuse, gen._lock, gen._speculative_provider = PromptReuse(64), threading.RLock(), None
    runner = _SubmitPollTextRunner(gen, capacity=1)
    runner.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert gen.prefix_cache_mode == "off"
    assert gen.prefix_reuse_start(_session(), [1, 2, 3]) == 0


class _HostMemory:
    """Device calls over host buffers."""

    def __init__(self, free: int = 1 << 24) -> None:
        self.available = free
        self.live: dict[int, ctypes.Array] = {}

    def mem_get_info(self):
        return self.available, self.available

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


def _conversations(chunk: int = 8, free: int = 1 << 24):
    """A generator whose KV rows spell their token, as a prefill would leave them."""
    s = _session(chunk=chunk)
    s.runtime, s.config = _HostMemory(free), SimpleNamespace(n_layers=2, kv_dim=3)
    s.arrays, s._kv = _kv(2, s.max_context, 3)
    gen = object.__new__(MuseGlimmerGGUFGenerator)
    gen._reuse, gen._speculative_provider = PromptReuse(s.max_context), None
    gen._lock, gen._closed, gen._lanes, gen._shared_checks = threading.RLock(), False, [], None

    def prefill(ids, start, check_stop=None):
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
    assert len(gen._reuse) == 0  # One conversation is never copied.
    assert ask(second) == 8
    assert ask(first + [1, 2, 3]) == 32
    assert ask(second + [4]) == 32
    assert len(gen._reuse) == 7  # The shared chunk is stored once.
    gen.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert not s.runtime.live


def test_a_full_store_keeps_the_prefix_the_prompt_needs() -> None:
    assert block_bytes(_conversations()[1].kv_rows(), 8) == 192
    gen, s, ask = _conversations(free=6 * 192)  # Half of it is less than one context.
    prompts = [list(range(at, at + 25)) for at in (100, 200, 300)]
    assert [ask(p) for p in prompts] == [0, 0, 0]
    assert ask(prompts[1]) == 24  # Storing the third prompt must not evict the second.
    assert gen._reuse.nbytes == 3 * 192


@pytest.mark.parametrize("ending", ["off", "close"])
def test_a_restore_keeps_what_it_reads(ending) -> None:
    """Another thread turns the cache off, or closes the model, in the middle of a copy."""
    gen, s, ask = _conversations()
    first, copy = list(range(100, 132)), s.runtime.memcpy
    ask(first)
    ask(list(range(200, 232)))
    gen._session = SimpleNamespace(close=lambda: None)
    others, blocks = [], _Blocks(s.runtime)

    def end():
        gen.configure_engine_loop(SimpleNamespace(prefix_cache="off")) if ending == "off" else gen.close()

    def memcpy(dst, src, size, kind):
        if not others:
            others.append(threading.Thread(target=end))
            others[0].start()
            others[0].join(0.2)  # It waits for the request, or leaves what the request has borrowed.
        assert src in blocks or dst in blocks
        copy(dst, src, size, kind)

    s.runtime.memcpy = memcpy
    with gen._lock:  # As a request does.
        assert ask(first + [1]) == 32
    others[0].join(5)
    assert not others[0].is_alive() and not s.runtime.live and not len(gen._reuse)


def test_another_image_does_not_restore_a_stored_prefix() -> None:
    gen, s, ask = _conversations()
    ids = list(range(100, 120))

    def look(shade):
        with s.image_input(_images(20, 2, 6, shade)):
            return ask(ids)

    assert look(7) == 0
    assert ask(list(range(500, 520))) == 0
    assert look(8) == 0
    assert look(7) == 16


class _Drafter:
    """The drafter's cursor and rows without its weights."""

    kv_start = MuseGlimmerDFlashDrafter.kv_start
    context_length = MuseGlimmerDFlashDrafter.context_length
    for _name in ("can_resume", "reset", "skip_to", "truncate", "kv_rows", "extend_to"):
        locals()[_name] = getattr(MuseGlimmerDFlashDrafter, _name)

    def __init__(self, window: int, runtime: _HostMemory) -> None:
        self.config = SimpleNamespace(sliding_window=window, n_layers=1, n_kv_heads=1, head_dim=2)
        self.runtime, self.max_context, self._kv_capacity = runtime, 64, 64
        self._ctx_len = self._kv_start = 0
        self.tokens = np.zeros(0, np.int64)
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
    provider.target = gen
    drafter = _Drafter(window, s.runtime)
    s.drafter_rows, gen._speculative_provider = DrafterRows(provider, drafter, s), provider

    def turn(ids):
        """A drafting request. What its drafter reads next is its last window, and every row there is from this prompt."""

        start = provider._resume(s, drafter, tuple(ids))
        assert drafter.context_length == start and len(ids) - drafter.kv_start >= min(len(ids), window or 64)
        assert drafter.rows() == ids[drafter.kv_start:start]
        assert s.drafter_rows.prompt is None
        for n, a in enumerate(s.arrays):
            np.testing.assert_array_equal(a[:start, 0], np.asarray(ids[:start]) + 1000 * n)
        ask(ids)
        drafter.fill(ids)
        drafter.tokens = np.asarray(ids)
        return start

    return gen, drafter, ask, turn, s


def _stored_rows(gen) -> list[int]:
    """Where stored prompts have rows of the drafter."""

    return sorted(entry.tokens for entry in gen._reuse._store if any(kind[0] == "drafter" for kind in entry.state.kept))


@pytest.mark.parametrize("window", [10, 0])
def test_draft_rows_return_with_their_conversation(window) -> None:
    gen, drafter, _ask, turn, _s = _draft_turns(window)
    first, second = list(range(100, 134)), list(range(200, 234))
    assert turn(first) == 0
    assert turn(first + [1]) == 32 and not len(gen._reuse)
    assert turn(second) == 0
    assert _stored_rows(gen) == [8, 16, 24, 32]
    assert turn(first + [1, 2]) == 32 and drafter.kv_start == (16 if window else 0)
    assert turn(second + [3]) == 32
    assert gen._reuse.nbytes == sum(map(len, drafter.runtime.live.values()))
    gen.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert not drafter.runtime.live and turn(second + [3, 4]) == 0


def test_missing_draft_rows_cost_one_window_not_the_prompt() -> None:
    gen, drafter, ask, turn, _s = _draft_turns()
    first = list(range(100, 140))
    assert ask(first) == 0  # A sampled request: the target reads it and the drafter does not.
    assert turn(first + [1]) == 24  # 40 tokens are cached; the drafter needs the last ten.
    # The rows that it has read now are stored where the target's are, and bring it back after somebody else.
    ask(list(range(200, 240)))
    assert _stored_rows(gen) == [32, 40]
    assert turn(first + [1, 2]) == 40 and drafter.kv_start == 24


def test_a_request_without_drafts_leaves_the_drafter_what_it_has() -> None:
    gen, drafter, ask, turn, _s = _draft_turns()
    first, second = list(range(100, 134)), list(range(200, 234))
    turn(first)
    assert ask(second) == 0 and drafter.rows() == first
    assert ask(first + [1]) == 32
    assert turn(first + [1, 2]) == 32 and drafter.kv_start == 0
    # Its rows are those of a prompt that the target no longer holds. They are not stored as those of the other one.
    ask(second + [3])
    ask(first + [1, 2, 3])
    rows = {entry.tokens for entry in gen._reuse._store
            for name in [entry.names.get(8)] if name == gen._reuse._store.names(second, None, gen._reuse._grid[1]).get(8)
            if any(kind[0] == "drafter" for kind in entry.state.kept)}
    assert not rows


def test_rows_of_a_text_are_not_stored_with_an_image_that_has_the_same_tokens() -> None:
    gen, _drafter, ask, turn, s = _draft_turns()
    ids = list(range(100, 134))
    turn(ids)
    with s.image_input(_images(34, 2, 8, 12)):
        assert ask(ids) == 0
    assert _stored_rows(gen) == [8, 16, 24, 32]  # Those of the text, which the image has overwritten.
    ask(list(range(200, 234)))
    assert len(gen._reuse) == 8 and _stored_rows(gen) == [8, 16, 24, 32]


def test_a_failed_copy_leaves_the_drafter_without_rows_it_does_not_have() -> None:
    gen, drafter, _ask, turn, _s = _draft_turns()
    first = list(range(100, 134))
    turn(first)
    turn(list(range(200, 234)))
    copy, mine = drafter.runtime.memcpy, {a.ctypes.data + n * 4 for a in drafter.arrays for n in range(64)}

    def memcpy(dst, src, size, kind):
        if dst in mine:
            raise ValueError("the copy failed")
        copy(dst, src, size, kind)

    drafter.runtime.memcpy = memcpy
    with pytest.raises(ValueError, match="the copy failed"):
        turn(first + [1])
    drafter.runtime.memcpy = copy
    assert drafter.rows() == []
    assert turn(first + [1, 2]) == 32


def test_a_streamed_draft_reply_reports_its_reuse() -> None:
    provider = object.__new__(MuseGlimmerDFlashTextProvider)
    telemetry = prefix_cache_telemetry(
        mode="radix", prompt_tokens=9, generated_tokens=1, reused_tokens=8, execution_path="x")
    provider.target = SimpleNamespace(_lock=threading.RLock(), run_passes=None, make_decoder=lambda: None)

    def frame(request):
        yield 0
        return GenerationOutput(text="a", telemetry=telemetry, finish_details=FinishDetails("stop"))

    provider._request_frame = frame
    (chunk,) = provider.stream_detailed(_image_request())
    assert chunk.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 8
