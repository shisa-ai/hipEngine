"""Flash-Next prompt-prefix checkpoints over a host-memory device model.

The fake runtime backs every "device" allocation with one bytearray, so the
copies run for real. The fake runner writes position- and
token-dependent rows into its append-only planes and folds every token into its
private state, which makes a wrong offset, granularity or segment visible as a
byte mismatch against a cold prefill.
"""

from __future__ import annotations

from types import MappingProxyType, MethodType, SimpleNamespace

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.dispatch import RequestState
from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
AR_BATCH_ENV = "HIPENGINE_QWEN4_EXP_AR_BATCH"
from hipengine.generation.qwen4_dflash2 import Qwen4DFlash2Draft
from hipengine.generation.qwen4_exp_gguf import (
    Qwen4ExpGGUFTextGenerator,
    Qwen4ExpResidentServingRunner,
    _Qwen4ExpServingRow,
)
from hipengine.generation.registry import GenerationRequest
from hipengine.generation.qwen4_exp_serving_prefix import FlashNextPrompt, FlashNextStops
from hipengine.kvcache.prompt_parts import Answer
from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.speculative.dflash2_native import DFlash2NativeDrafter
from tests.support.failures import FAULTS, shortage
from tests._fake_streaming import StreamsByDecode

ROW = 8  # K/V bytes per token per layer
INDEX = 4  # raw index bytes per token
RATIO = 4  # tokens per pooled index block
STATE = 16  # private recurrent bytes per owner


class _Arena:
    """Bump-allocated host bytes standing in for device memory."""

    def __init__(self, size=1 << 22):
        self.memory = bytearray(size)
        self.top = 64
        self.live = {}

    def malloc(self, nbytes):
        ptr = self.top
        self.top += (int(nbytes) + 63) // 64 * 64
        if self.top > len(self.memory):
            raise MemoryError("arena exhausted")
        self.live[ptr] = int(nbytes)
        return ptr

    def free(self, ptr):
        self.live.pop(int(ptr))

    def memcpy(self, dst, src, nbytes, kind):
        del kind
        self.memory[dst:dst + nbytes] = self.memory[src:src + nbytes]

    def memset(self, ptr, value, nbytes):
        self.memory[ptr:ptr + nbytes] = bytes([value]) * nbytes

    def mem_get_info(self):
        return len(self.memory) - self.top, len(self.memory)

    def buffer(self, nbytes):
        return DeviceBuffer(self.malloc(nbytes), nbytes)

    def read(self, buffer, start=0, nbytes=None):
        size = buffer.nbytes if nbytes is None else nbytes
        return bytes(self.memory[buffer.ptr + start:buffer.ptr + start + size])


_HOST_BASE = 1 << 40


class _HostArena(_Arena):
    """Arena plus a separate pinned-host byte space for parking tests."""

    def __init__(self, size=1 << 22, host_size=1 << 22):
        super().__init__(size)
        self.host_memory = bytearray(host_size)
        self.host_top = 0
        self.host_live = {}
        self.host_allocations = 0
        self.host_frees = 0
        self.host_fail = False

    def host_malloc(self, nbytes):
        if self.host_fail:
            raise MemoryError("host allocation refused")
        size = int(nbytes)
        ptr = self.host_top
        self.host_top += (size + 63) // 64 * 64
        if self.host_top > len(self.host_memory):
            raise MemoryError("host memory exhausted")
        address = _HOST_BASE + ptr
        self.host_live[address] = size
        self.host_allocations += 1
        return address

    def host_free(self, ptr):
        address = int(ptr)
        if address not in self.host_live:
            raise RuntimeError("invalid host free")
        del self.host_live[address]
        self.host_frees += 1

    def memcpy(self, dst, src, nbytes, kind):
        del kind
        dst_host = int(dst) >= _HOST_BASE
        src_host = int(src) >= _HOST_BASE
        if dst_host and src_host:
            d = int(dst) - _HOST_BASE
            s = int(src) - _HOST_BASE
            self.host_memory[d:d + nbytes] = self.host_memory[s:s + nbytes]
        elif dst_host:
            d = int(dst) - _HOST_BASE
            self.host_memory[d:d + nbytes] = self.memory[src:src + nbytes]
        elif src_host:
            s = int(src) - _HOST_BASE
            self.memory[dst:dst + nbytes] = self.host_memory[s:s + nbytes]
        else:
            self.memory[dst:dst + nbytes] = self.memory[src:src + nbytes]


class _Attention:
    def __init__(self, arena, positions):
        self.block_size = 4
        self.block_host = np.arange(positions // 4, dtype=np.int32)
        self.max_positions = positions
        self.key_cache = arena.buffer(positions * ROW)
        self.value_cache = arena.buffer(positions * ROW)
        self.cursor = 0

    def set_position(self, value):
        self.cursor = int(value)


class _Index:
    def __init__(self, arena, positions):
        self.capacity = positions
        self.compression_ratio = RATIO
        self.raw_keys = arena.buffer(positions * INDEX)
        self.pooled_keys = arena.buffer(positions // RATIO * INDEX)
        self.count = 0

    def restore_count(self, count):
        self.count = int(count)


def _fill(arena, buffer, offset, nbytes, value):
    arena.memory[buffer.ptr + offset:buffer.ptr + offset + nbytes] = bytes([value % 251]) * nbytes


class _ArenaRunner:
    """A c1 runner whose state is a deterministic function of its tokens."""

    prefill_chunk_size = 64

    def __init__(self, arena, *, layers=2, positions=2048, bias=0):
        self.runtime = arena
        self.max_sequence_length = positions
        self.attention_states = tuple(_Attention(arena, positions) for _ in range(layers))
        self.index_states = tuple(_Index(arena, positions) for _ in range(layers))
        self.state = SimpleNamespace(owned_buffers=MappingProxyType({
            "gdn_matrix": arena.buffer(STATE), "ple_conv": arena.buffer(STATE),
        }))
        self.tokens: list[int] = []
        self.position = 0
        self.bias = bias
        self._ple = {}
        self.prefill_calls: list[int] = []
        self.closed = False

    @property
    def ple_hash_states(self):
        return MappingProxyType(dict(self._ple))

    def reset(self):
        for buffer in self.state.owned_buffers.values():
            self.runtime.memset(buffer.ptr, 0, buffer.nbytes)
        self.tokens.clear()
        self.position = 0
        self._ple = {}

    def adopt_prefix_cursor(self, position, ple_hash_states):
        for attention in self.attention_states:
            attention.set_position(max(position - 1, 0))
        for index in self.index_states:
            index.restore_count(position)
        self._ple = dict(ple_hash_states)
        self.position = int(position)

    def _state_digest(self):
        raw = self.runtime.read(self.state.owned_buffers["gdn_matrix"])
        return sum(raw) % 251

    def prefill_append(self, tokens, **kwargs):
        capture_logits = bool(kwargs.get("capture_logits", False))
        self.prefill_calls.append(len(tokens))
        for token in tokens:
            position = self.position
            for layer, (attention, index) in enumerate(
                zip(self.attention_states, self.index_states)
            ):
                _fill(self.runtime, attention.key_cache, position * ROW, ROW, token + position + layer)
                _fill(self.runtime, attention.value_cache, position * ROW, ROW, 3 * token + layer)
                _fill(self.runtime, index.raw_keys, position * INDEX, INDEX, token * 7 + layer)
                if (position + 1) % RATIO == 0:
                    block = position // RATIO
                    _fill(self.runtime, index.pooled_keys, block * INDEX, INDEX, token + block)
            for name, buffer in self.state.owned_buffers.items():
                old = self.runtime.read(buffer)
                mixed = bytes((value * 5 + token + len(name)) % 251 for value in old)
                self.runtime.memory[buffer.ptr:buffer.ptr + buffer.nbytes] = mixed
            self._ple = {0: (self._ple.get(0, 0) * 3 + token) % 1009}
            self.position += 1
        token_id = (self._state_digest() + self.bias) % 50 + 1
        logits = None
        if capture_logits:
            logits = np.full(64, -1.0, dtype=np.float32)
            logits[token_id] = 0.25 + (self._state_digest() % 7) * 0.01
        self.device_token = token_id
        return SimpleNamespace(token_id=token_id, logits=logits)

    def step(self, token, *, token_id_resident=False, **kwargs):
        """A resident token is the one that was sampled last, whatever ``token`` says."""

        return self.prefill_append(
            [self.device_token if token_id_resident else int(token)], **kwargs)

    def dump(self):
        """Every byte that describes positions below the cursor."""

        parts = []
        for attention, index in zip(self.attention_states, self.index_states):
            parts.append(self.runtime.read(attention.key_cache, 0, self.position * ROW))
            parts.append(self.runtime.read(attention.value_cache, 0, self.position * ROW))
            parts.append(self.runtime.read(index.raw_keys, 0, self.position * INDEX))
            parts.append(self.runtime.read(index.pooled_keys, 0, self.position // RATIO * INDEX))
        parts.extend(self.runtime.read(buffer) for buffer in self.state.owned_buffers.values())
        return b"".join(parts), dict(self._ple), self.position

    def close(self):
        self.closed = True


class _DraftRunner:
    """Minimal MTP draft state owner with one attention/index plane pair."""

    config = SimpleNamespace(residual_width=3)

    def __init__(self, arena, positions=2048):
        self.arena = arena
        self.attention = _Attention(arena, positions)
        self.index = _Index(arena, positions)
        self.position = 0

    def reset(self):
        self.position = 0

    def adopt_prefix_position(self, position):
        self.attention.set_position(max(int(position) - 1, 0))
        self.index.restore_count(int(position))
        self.position = int(position)

    def write_tokens(self, tokens, start=0):
        for offset, token in enumerate(tokens):
            position = int(start) + offset
            _fill(self.arena, self.attention.key_cache,
                  position * ROW, ROW, token + position + 9)
            _fill(self.arena, self.attention.value_cache,
                  position * ROW, ROW, 5 * token)
            _fill(self.arena, self.index.raw_keys,
                  position * INDEX, INDEX, token * 11)
            if (position + 1) % RATIO == 0:
                _fill(self.arena, self.index.pooled_keys,
                      position // RATIO * INDEX, INDEX, token + position // RATIO)
        self.position = int(start) + len(tokens)

    def dump(self):
        return b"".join((
            self.arena.read(self.attention.key_cache, 0, self.position * ROW),
            self.arena.read(self.attention.value_cache, 0, self.position * ROW),
            self.arena.read(self.index.raw_keys, 0, self.position * INDEX),
            self.arena.read(self.index.pooled_keys, 0, self.position // RATIO * INDEX),
        ))


class _WindowDraft(Qwen4DFlash2Draft):
    """DFlash2 with a window of 100 rows. A row says which tokens it has seen."""

    def __init__(self, arena):
        buffer, values = (DeviceBuffer(arena.malloc(size), size) for size in (800, 400))
        self.arena, self.buffer, self.captured = arena, buffer, {}
        self.model = SimpleNamespace(ctx_len=0, sliding_window=100, max_context_len=2048, kv_features=1, num_layers=1,
                                     ctx_k=[buffer], ctx_v=[values], _kv_start=0)
        for name in ("window_rows", "stand_at", "reset_context"):
            setattr(self.model, name, MethodType(getattr(DFlash2NativeDrafter, name), self.model))

    def write_tokens(self, tokens, start=0):
        end = start + len(tokens)
        self.model.stand_at(end)
        for ptr, size in self.window_rows(end):
            self.arena.memset(ptr, sum(tokens) % 251 + 1, size)

    def dump(self):
        return [bytes(self.arena.read(SimpleNamespace(ptr=ptr), 0, size)) for ptr, size in self.window_rows(self.position)]


def _tokens(count, seed):
    rng = np.random.default_rng(seed)
    return [int(value) for value in rng.integers(1, 200, size=count)]


def _prefill(runner, tokens, chunk=64):
    for start in range(0, len(tokens), chunk):
        runner.prefill_append(tokens[start:start + chunk])


def _read(reuse, runner, tokens, *, draft=None, chunk=64, **begin):
    """Read a prompt as the generator does. Its logits tell which prompt they belong to."""

    runner.reset()
    if draft is not None:
        draft.reset()
    row = SimpleNamespace(draft=draft, previous_hidden=None)
    run = reuse.begin(FlashNextPrompt(runner, len(tokens), row), tokens, **begin)
    at = run.start
    try:
        while at < len(tokens):
            part = tokens[at:at + run.take(at, chunk)]
            runner.prefill_append(part)
            if draft is not None:
                draft.write_tokens(part, start=at)
                row.previous_hidden = np.full(3, sum(tokens[:at + len(part)]), np.float32)
            at += len(part)
            done = at == len(tokens) and draft is None
            run.done(at, Answer(7, np.full(8, sum(tokens), np.float32)) if done else None)
    finally:
        run.close()
    run.hidden = row.previous_hidden
    return run


def _cold(arena, tokens, *, draft=None, positions=2048):
    runner = _ArenaRunner(arena, positions=positions)
    for start in range(0, len(tokens), 64):
        runner.prefill_append(tokens[start:start + 64])
    if draft is not None:
        draft.write_tokens(tokens)
    return runner.dump()


def _reuse(arena, limit=1 << 20, **options):
    return PromptReuse(2048, limit=limit, available=lambda: limit, **options)


def _size(tokens):
    """Device memory of a stored prompt: its rows and one private state."""

    return tokens * (2 * ROW + INDEX) * 2 + tokens // RATIO * INDEX * 2 + 2 * STATE


def _released(arena, reuse, before):
    reuse.close()
    assert not reuse.nbytes and set(arena.live) == before


def test_a_restored_prompt_continues_as_a_cold_one_does():
    arena = _HostArena()
    reuse, runner = _reuse(arena), _ArenaRunner(arena)
    before = set(arena.live)
    first = _tokens(700, seed=1)
    second = [*first, *_tokens(300, seed=2)]
    third = [*second, *_tokens(17, seed=3)]
    assert _read(reuse, runner, first).start == 0
    # Its first stop behind a page, and its end. Each has only the rows that the one before it lacks.
    assert sorted(entry.tokens for entry in reuse._store) == [256, 700]
    assert reuse.nbytes == _size(700) + 2 * STATE
    for prompt, start in ((second, 700), (third, 1000)):
        run = _read(reuse, runner, prompt)
        assert (run.start, run.matched) == (start, start)
        assert run.copied >= start * (2 * ROW + INDEX) * 2
        assert runner.dump() == _cold(_HostArena(), prompt)
    _released(arena, reuse, before)


def test_a_prompt_stores_its_quarters_and_an_edit_deep_in_it_resumes_near():
    arena = _HostArena(1 << 24)
    runner, reuse = _ArenaRunner(arena, positions=16384), _reuse(arena, 1 << 23)
    prompt = _tokens(9000, seed=4)
    _read(reuse, runner, prompt)
    ends = sorted(entry.tokens for entry in reuse._store)
    assert ends[0] == 256 and ends[-1] == 9000 and 9000 - 64 <= ends[-2]
    assert len(ends) == 6 and all(0 <= end - 2250 * quarter < 64 for quarter, end in enumerate(ends[1:4], 1))
    edited = [*prompt[:7000], *_tokens(1500, seed=5)]
    assert _read(reuse, runner, edited).start == ends[3]
    assert runner.dump() == _cold(_HostArena(1 << 24), edited, positions=16384)


def test_a_drafting_request_adds_what_an_ordinary_one_left_out():
    arena = _HostArena()
    reuse, runner, draft = _reuse(arena), _ArenaRunner(arena), _DraftRunner(arena)
    before = set(arena.live)
    first = _tokens(700, seed=6)
    second = [*first, *_tokens(300, seed=7)]
    _read(reuse, runner, first)
    plain = reuse.nbytes
    # A drafting request reads the end of its prompt itself, and goes on from the first stop for that.
    # What is stored of the ordinary prompt stays and gets the draft's rows.
    assert _read(reuse, runner, first, draft=draft).start == 256
    rows = 444 * (2 * ROW + INDEX) + 444 // RATIO * INDEX
    assert reuse.nbytes == plain + rows and len(reuse) == 2
    run = _read(reuse, runner, second, draft=draft)
    assert run.start == 700 and run.hidden[0] == sum(second)
    assert runner.dump() == _cold(_HostArena(), second)  # The draft has no rows of the first 256 tokens.
    assert _read(reuse, runner, [*second, 5, 6]).start == 1000  # An ordinary request can use it as well.
    _released(arena, reuse, before)


def test_a_drafting_request_goes_on_from_an_ordinary_one_with_zeros_for_its_draft():
    arena = _HostArena()
    reuse, runner, draft = _reuse(arena), _ArenaRunner(arena), _DraftRunner(arena)
    before = set(arena.live)
    first = _tokens(700, seed=16)
    second = [*first, *_tokens(300, seed=17)]
    draft.write_tokens(_tokens(1200, seed=18))  # What another prompt left there.
    _read(reuse, runner, first)
    row = SimpleNamespace(draft=draft, previous_hidden=None)
    with reuse.prompt(FlashNextPrompt(runner, 1000, row), second) as run:
        assert run.start == draft.position == 700 and row.previous_hidden.tolist() == [0] * 3
        assert not any(draft.dump())
    assert _read(reuse, runner, second, draft=draft).start == 700
    assert runner.dump() == _cold(_HostArena(), second)
    _released(arena, reuse, before)


def test_dflash2_goes_on_with_its_window_or_without_one():
    arena = _HostArena()
    reuse, runner, draft = _reuse(arena), _ArenaRunner(arena), _WindowDraft(arena)
    first, second = _tokens(700, seed=26), _tokens(700, seed=27)
    _read(reuse, runner, first)
    _read(reuse, runner, second, draft=draft)
    window = draft.dump()
    assert all(any(rows) for rows in window)
    for prompt, want in ((second, window), (first, [bytes(len(rows)) for rows in window])):
        draft.reset()
        draft.arena.memset(draft.buffer.ptr, 9, 800)  # What another prompt left there.
        with reuse.prompt(FlashNextPrompt(runner, 701, SimpleNamespace(draft=draft, previous_hidden=None)), [*prompt, 9]) as run:
            assert run.start == draft.position == 700 and draft.dump() == want


def test_the_draft_goes_on_with_the_hidden_state_of_the_stored_prompt():
    arena = _HostArena()
    reuse, runner, draft = _reuse(arena), _ArenaRunner(arena), _DraftRunner(arena)
    prompt = _tokens(700, seed=8)
    _read(reuse, runner, prompt, draft=draft)
    row = SimpleNamespace(draft=draft, previous_hidden=None)
    with reuse.prompt(FlashNextPrompt(runner, 701, row), [*prompt, 9]) as run:
        assert run.start == 700 and row.previous_hidden.tolist() == [sum(prompt)] * 3
        row.previous_hidden[:] = 0
    with reuse.prompt(FlashNextPrompt(runner, 701, row), [*prompt, 9]):
        assert row.previous_hidden.tolist() == [sum(prompt)] * 3


def test_a_beginning_that_others_continue_gives_up_its_private_state_and_gets_it_back():
    arena = _HostArena()
    reuse, runner = _reuse(arena), _ArenaRunner(arena)
    before = set(arena.live)
    first = _tokens(700, seed=9)
    second = [*first, *_tokens(600, seed=10)]
    _read(reuse, runner, first)
    _read(reuse, runner, second)
    full = reuse.nbytes
    ends = {entry.tokens: entry for entry in reuse._store}
    assert reuse.give_way() and ends[256].bare  # The oldest one goes first. Its rows stay, for the others.
    assert reuse.nbytes == full - 2 * STATE and len(reuse) == len(ends)
    branch = [*first[:256], *_tokens(500, seed=11)]
    assert _read(reuse, runner, branch).start == 0  # This prompt stops at 256 as well, and completes what is there.
    assert not ends[256].bare
    assert _read(reuse, runner, [*first[:256], *_tokens(520, seed=12)]).start == 256
    assert runner.dump() == _cold(_HostArena(), [*first[:256], *_tokens(520, seed=12)])
    while reuse.give_way():
        pass
    assert not reuse.nbytes and not len(reuse) and set(arena.live) == before


def test_a_running_prompt_keeps_what_it_continues():
    arena = _HostArena()
    reuse, runner, other = _reuse(arena), _ArenaRunner(arena), _ArenaRunner(arena)
    first = _tokens(700, seed=13)
    second = [*first, *_tokens(300, seed=14)]
    _read(reuse, runner, first)
    run = reuse.begin(FlashNextPrompt(runner, 1000), second)
    assert run.start == 700
    while reuse.give_way():
        pass
    assert {entry.tokens for entry in reuse._store} == {256, 700}
    _read(reuse, other, _tokens(400, seed=15))
    runner.prefill_append(second[700:])
    run.done(1000)
    run.close()
    assert _read(reuse, other, [*second, 1]).start == 1000 and other.dump() == _cold(_HostArena(), [*second, 1])


def test_what_the_device_has_no_room_for_waits_on_the_host():
    arena = _HostArena()
    before = set(arena.live)
    first, second = _tokens(900, seed=16), _tokens(900, seed=17)
    reuse, runner = _reuse(arena, _size(900) + 4 * STATE, host_limit=1 << 20), _ArenaRunner(arena)
    before |= set(arena.live)
    _read(reuse, runner, first)
    assert not reuse.counts["host_moves"]
    one = reuse.nbytes
    _read(reuse, runner, second)
    assert reuse.nbytes <= reuse.budget and reuse.counts["host_moves"] and not reuse.counts["evictions"]
    assert reuse.counts["host_bytes"] + reuse.nbytes == 2 * one
    longer = [*first, *_tokens(30, seed=18)]
    run = _read(reuse, runner, longer)
    assert run.hosted and run.start == 900 and runner.dump() == _cold(_HostArena(), longer)
    _released(arena, reuse, before)
    assert not arena.host_live


@pytest.mark.parametrize("budget", [0, STATE])
def test_a_state_larger_than_the_device_budget_is_saved_to_the_host(budget):
    prompts = [_tokens(900, seed=seed) for seed in range(60, 64)]
    arena = _HostArena()
    before = set(arena.live)
    reuse = _reuse(arena, budget, host_limit=3 << 16, save_to_host=True)
    runner = _ArenaRunner(arena)
    before |= set(arena.live)
    for prompt in prompts:
        _read(reuse, runner, prompt)
        assert reuse.nbytes == 0 and set(arena.live) == before, "nothing passes through the device"
        assert 0 < reuse.counts["host_bytes"] <= 3 << 16
    longer = [*prompts[-1], *_tokens(30, seed=18)]
    run = _read(reuse, runner, longer)
    assert run.hosted and run.start == 900 and runner.dump() == _cold(_HostArena(), longer)
    _released(arena, reuse, before)
    assert not arena.host_live


def test_the_host_keeps_what_is_worth_most_and_nothing_without_a_limit():
    prompts = [_tokens(900, seed=seed) for seed in range(20, 26)]
    limit = _size(900) + 4 * STATE
    for host, kept in ((0, 1), (3 << 16, 4)):
        arena = _HostArena()
        reuse, runner = _reuse(arena, limit, host_limit=host), _ArenaRunner(arena)
        for prompt in prompts:
            _read(reuse, runner, prompt)
        starts = [_probe(reuse, runner, [*prompt, 1]) for prompt in prompts]
        assert starts[-1] == 900 and 0 in starts and sum(start == 900 for start in starts) in (kept, kept + 1)
        assert reuse.counts.get("host_bytes", 0) <= host
        reuse.close()
        assert not arena.host_live


def test_a_limit_on_the_number_counts_those_on_the_host():
    """A move there made room for bytes, and the number stayed the same."""
    arena = _HostArena()
    reuse, runner = _reuse(arena, _size(900) + 4 * STATE, host_limit=1 << 20), _ArenaRunner(arena)
    prompts = [_tokens(900, seed=seed) for seed in range(40, 44)]
    for prompt in prompts:
        _read(reuse, runner, prompt)
    assert reuse.counts["host_moves"] and len(reuse.states()) >= 4
    reuse.most = 2
    assert reuse.fit() and len(reuse.states()) == 2
    for prompt in prompts:
        _read(reuse, runner, prompt)
        assert len(reuse.states()) <= 2
    assert _probe(reuse, runner, [*prompts[-1], 1]) == 900
    reuse.close()
    assert not arena.host_live


def _probe(reuse, runner, tokens):
    runner.reset()
    with reuse.prompt(FlashNextPrompt(runner, len(tokens)), tokens) as run:
        return run.start


def test_a_repeated_prompt_is_answered_as_long_as_there_is_room(monkeypatch):
    arena = _HostArena()
    reuse, runner = _reuse(arena), _ArenaRunner(arena)
    prompts = [_tokens(300, seed=seed) for seed in range(30, 33)]
    monkeypatch.setattr("hipengine.kvcache.prompt_reuse.STORED_ANSWER_BYTES", 2 * 32)
    for prompt in prompts:
        _read(reuse, runner, prompt)

    def again(prompt, repeat):
        run = _read(reuse, runner, prompt, repeat=repeat)
        assert runner.dump() == _cold(_HostArena(), prompt)
        return run

    run = again(prompts[2], lambda answer: answer.logits is not None)
    assert run.start == 300 and run.answer.token == 7 and run.answer.logits[0] == sum(prompts[2])
    assert again(prompts[2], None).answer is None  # Nobody asked. It reads the end once more.
    assert again(prompts[2], lambda answer: False).answer is None
    assert again(prompts[0], lambda answer: True).answer is None  # Two others were answered later.


def test_an_unusual_layout_is_not_stored():
    arena = _HostArena()
    reuse, runner = _reuse(arena), _ArenaRunner(arena)
    runner.attention_states[1].block_host = runner.attention_states[1].block_host[::-1]
    run = _read(reuse, runner, _tokens(600, seed=40))
    assert run.missed == "unsupported_layout" and not len(reuse)


STOPS = FlashNextStops(SimpleNamespace(prefill_chunk_size=2048))


def test_a_prompt_goes_on_from_any_stored_state():
    assert all(STOPS.resumes(at, 6300, whole) for at in (256, 5789, 6299) for whole in (False, True))


@pytest.mark.parametrize("start, limit, end, split", [(0, 769, 780, 768), (0, 769, 4000, 768), (4096, 5000, 6144, 4996), (100, 105, 200, 100)])
def test_a_call_stops_where_two_prompts_part_at_a_whole_cycle(start, limit, end, split):
    assert STOPS.split(start, limit, end) == split


@pytest.mark.parametrize("name", [*FAULTS, "memory", "layout", "failed-reset"])
def test_a_failed_restore_becomes_a_cold_prompt_unless_the_device_failed(monkeypatch, name) -> None:
    error = {**FAULTS, "memory": shortage}.get(name, lambda: ValueError("layout"))()
    driver, generator = _serving(monkeypatch, prefix_cache="radix")
    native = generator._resident_model_runner
    arena, copy = generator.runner.runtime, generator.runner.runtime.memcpy
    copies = []

    def fail(*args):
        copies.append(args)
        if len(copies) == 3:
            raise error
        copy(*args)

    try:
        first, second = _turns()
        driver.generate_detailed(GenerationRequest(
            prompts=(first,), max_tokens=1, temperature=0.0, top_p=1.0, ignore_eos=True))
        ids = tuple(_Tokenizer().encode(second))
        native.register_batch((901,), GenerationRequest(
            prompts=(second,), max_tokens=1, temperature=0.0, top_p=1.0, ignore_eos=True), prompt_rows=(ids,))
        row, free = native._row(901), len(native._available)
        runner = native._available[-1]
        state = RequestState.from_tokens(901, ids, max_new_tokens=1)
        arena.memcpy = fail
        if name == "failed-reset":
            adopt = runner.adopt_prefix_cursor

            def broken(position, ngrams):
                if position == len(ids):
                    raise OSError("state is unknown")
                adopt(position, ngrams)

            monkeypatch.setattr(runner, "adopt_prefix_cursor", broken)
        if name in ("memory", "layout"):
            assert native.reserve_admission(state) is None
            assert native._prefix_reason(row) == "restore_failed" and row.runner.position == 0
            assert not any(arena.read(buffer).strip(b"\0") for buffer in row.runner.state.owned_buffers.values())
        else:
            with pytest.raises(OSError if name == "failed-reset" else type(error)) as caught:
                native.reserve_admission(state)
            assert name == "failed-reset" or caught.value is error
            assert row.runner is None and len(native._available) == free
        native.discard((901,))
    finally:
        arena.memcpy = copy
        driver.close()


@pytest.mark.parametrize("name", [*FAULTS, "memory"])
@pytest.mark.parametrize("stage", ["save", "host copy", "host allocation"])
def test_a_failed_save_costs_a_stored_prompt_unless_the_device_failed(monkeypatch, stage, name) -> None:
    error = {**FAULTS, "memory": shortage}[name]()
    arena = _HostArena()
    reuse, runner = _reuse(arena, _size(600) + 2 * STATE, host_limit=1 << 20), _ArenaRunner(arena)
    before, copy, host_malloc = set(arena.live), arena.memcpy, arena.host_malloc
    first, second = _tokens(600, seed=71), _tokens(600, seed=72)

    def fail(*_args, **_kwargs):
        raise error

    def fail_copy(dst, src, nbytes, kind):
        if stage == "save" or dst >= _HOST_BASE:
            raise error
        copy(dst, src, nbytes, kind)

    if stage != "save":  # The second prompt moves this one to the host.
        _read(reuse, runner, first)
    held = reuse.nbytes
    if stage == "host allocation":
        monkeypatch.setattr("hipengine.kvcache.host_parking.HostParkingArena.allocate", fail)
    else:
        arena.memcpy = fail_copy
    if name in FAULTS:
        with pytest.raises(type(error)) as caught:
            _read(reuse, runner, second)
        assert caught.value is error and reuse.nbytes == held
    elif stage == "save":
        _read(reuse, runner, second)
        assert not len(reuse) and not reuse.nbytes
    else:
        _read(reuse, runner, second)
        assert not reuse.counts["host_moves"] and _probe(reuse, runner, [*first, 1]) == 0
    monkeypatch.undo()
    arena.memcpy = copy
    assert arena.host_malloc == host_malloc
    _released(arena, reuse, before)
    assert not arena.host_live


# -- resident serving integration --------------------------------------------


class _Tokenizer(StreamsByDecode):
    eos_token_id = 0

    def encode(self, text):
        return [ord(char) % 32 + 1 for char in str(text)]

    def decode(self, ids, *, skip_special=False):
        del skip_special
        return ":".join(str(value) for value in ids)


def _serving(monkeypatch, *, prefix_cache, chunk=64, arena_cls=_Arena):
    from tests._qwen4_exp_c1_control import select_request_owned_c1
    select_request_owned_c1(monkeypatch)
    arena = arena_cls(1 << 24)
    primary = _ArenaRunner(arena)
    primary.prefill_chunk_size = chunk
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf", weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(), tokenizer=_Tokenizer(), runner=primary,
    )
    generator._resident = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        lambda *args, **kwargs: _ArenaRunner(arena),
    )
    driver = SubmitPollTextGenerator(
        generator,
        config=EngineLoopConfig(max_active_requests=1, max_prefill_chunk_tokens=chunk,
                                prefix_cache=prefix_cache),
    )
    return driver, generator


def _turns():
    system = "".join(chr(65 + (index * 7) % 26) for index in range(900))
    return (system + " first question?", system + " first question? answer. second?")


def test_resident_runner_reuses_the_previous_turn_and_matches_cold_output(monkeypatch) -> None:
    results = {}
    for mode in ("off", "radix"):
        driver, generator = _serving(monkeypatch, prefix_cache=mode)
        native = generator._resident_model_runner
        assert isinstance(native, Qwen4ExpResidentServingRunner)
        outputs = []
        try:
            for prompt in _turns():
                request = GenerationRequest(prompts=(prompt,), max_tokens=4,
                                            temperature=0.0, top_p=1.0, ignore_eos=True)
                outputs.extend(driver.generate_detailed(request))
            observability = native.observability_snapshot()["prefix_cache"]
        finally:
            driver.close()
        results[mode] = (outputs, observability)
    cold, _ = results["off"]
    warm, observability = results["radix"]
    assert [o.generated_token_ids for o in warm] == [o.generated_token_ids for o in cold]
    blocks = [o.telemetry.diagnostics["prefix_cache"] for o in warm]
    assert blocks[0]["hit"] is False and blocks[0]["fallback_reason"] == "no_cached_prefix"
    assert blocks[1]["hit"] is True
    first_prompt = len(_Tokenizer().encode(_turns()[0]))
    assert blocks[1]["reused_tokens"] == first_prompt
    assert blocks[1]["executed_prefill_tokens"] == len(_Tokenizer().encode(_turns()[1])) - first_prompt
    assert observability["mode"] == "radix" and observability["snapshot_entries"] >= 2
    off_block = cold[1].telemetry.diagnostics["prefix_cache"]
    assert off_block["hit"] is False and off_block["fallback_reason"] == "cache_off"


def test_root_checkpoint_reuses_a_shared_system_prompt_prefix(monkeypatch) -> None:
    system = "S" * 700
    prompts = (system + " one " + "X" * 350, system + " two " + "X" * 350)
    results = {}
    for mode in ("off", "radix"):
        driver, _ = _serving(monkeypatch, prefix_cache=mode, chunk=64)
        try:
            outputs = [
                driver.generate_detailed(GenerationRequest(
                    prompts=(prompt,), max_tokens=3, temperature=0.0,
                    top_p=1.0, ignore_eos=True,
                ))[0]
                for prompt in prompts
            ]
        finally:
            driver.close()
        results[mode] = outputs
    cold, warm = results["off"], results["radix"]
    assert [output.generated_token_ids for output in warm] == [
        output.generated_token_ids for output in cold
    ]
    block = warm[1].telemetry.diagnostics["prefix_cache"]
    assert block["hit"] is True
    assert block["reused_tokens"] == 256
    assert block["executed_prefill_tokens"] == len(_Tokenizer().encode(prompts[1])) - 256


def test_exact_greedy_retry_skips_prefill_and_matches_cold_output(monkeypatch) -> None:
    prompt = "A" * 600 + " question?"
    results = {}
    for mode in ("off", "radix"):
        driver, generator = _serving(monkeypatch, prefix_cache=mode, chunk=64)
        native = generator._resident_model_runner
        try:
            outputs = [
                driver.generate_detailed(GenerationRequest(
                    prompts=(prompt,), max_tokens=4, temperature=0.0,
                    top_p=1.0, ignore_eos=True,
                ))[0]
                for _ in range(2)
            ]
            observability = native.observability_snapshot()["prefix_cache"]
        finally:
            driver.close()
        results[mode] = (outputs, observability)
    cold, _ = results["off"]
    warm, observability = results["radix"]
    assert [output.generated_token_ids for output in warm] == [
        output.generated_token_ids for output in cold
    ]
    assert warm[0].telemetry.diagnostics["prefix_cache"]["exact_retry"] is False
    block = warm[1].telemetry.diagnostics["prefix_cache"]
    assert block["hit"] is True and block["exact_retry"] is True
    assert block["exact_logits"] is False
    assert block["reused_tokens"] == len(_Tokenizer().encode(prompt))
    assert block["executed_prefill_tokens"] == 0
    phases = warm[1].telemetry.diagnostics["request_phases"]
    assert phases["cached_prompt_tokens"] == len(_Tokenizer().encode(prompt))
    assert phases["new_prompt_tokens"] == 0
    assert observability["stats"]["exact_retries"] == 1 and not observability["stats"]["exact_logit_retries"]


class _FakeARBatch:
    failure = None

    def __init__(self):
        self._owns = set()
        self._imported = set()
        self.imports = []
        self.steps = []

    @property
    def free_slot_count(self):
        return 4

    @property
    def free_block_count(self):
        return 100

    def fits(self, positions):
        del positions
        return True

    def blocks_for_positions(self, positions):
        del positions
        return 1

    def owns(self, request_id):
        return int(request_id) in self._owns

    def failed(self, request_id):
        del request_id
        return False

    def imported(self, request_id):
        return int(request_id) in self._imported

    def reserve(self, request_id, *, positions):
        del positions
        self._owns.add(int(request_id))

    def import_prefilled(self, request_id, source):
        rid = int(request_id)
        self.imports.append((rid, int(source.position)))
        self._imported.add(rid)

    def release(self, request_id):
        rid = int(request_id)
        self._owns.discard(rid)
        self._imported.discard(rid)

    def close(self):
        pass

    def step(self, rows, *, capture_logits):
        self.steps.append((tuple(rows), bool(capture_logits)))
        return {
            request_id: SimpleNamespace(
                token_id=(int(token) + 11) % 50 + 1,
                logits=None,
                hidden_seeds=None,
                native_sample=None,
            )
            for request_id, token in rows
        }

    def request_telemetry(self, request_id):
        del request_id
        return None


def test_exact_retry_imports_restored_state_into_ar_batch(monkeypatch) -> None:
    prompt = "C" * 700 + " question?"
    results = {}
    for mode in ("off", "radix"):
        driver, generator = _serving(monkeypatch, prefix_cache=mode, chunk=64)
        native = generator._resident_model_runner
        batch = _FakeARBatch()
        native._ar_batch = batch
        native._ar_batch_mode = "fake"
        try:
            outputs = [
                driver.generate_detailed(GenerationRequest(
                    prompts=(prompt,), max_tokens=3, temperature=0.0,
                    top_p=1.0, ignore_eos=True,
                ))[0]
                for _ in range(2)
            ]
        finally:
            driver.close()
        results[mode] = (outputs, batch)
    cold, _ = results["off"]
    warm, batch = results["radix"]
    assert [output.generated_token_ids for output in warm] == [
        output.generated_token_ids for output in cold
    ]
    assert [position for _rid, position in batch.imports] == [
        len(_Tokenizer().encode(prompt)),
    ] * 2
    block = warm[1].telemetry.diagnostics["prefix_cache"]
    assert block["hit"] is True and block["exact_retry"] is True
    assert block["executed_prefill_tokens"] == 0
    assert batch.steps


def test_exact_logit_retry_reuses_raw_logits_for_controlled_sampling(monkeypatch) -> None:
    prompt = "B" * 600 + " question?"
    results = {}
    for mode in ("off", "radix"):
        driver, generator = _serving(monkeypatch, prefix_cache=mode, chunk=64)
        native = generator._resident_model_runner
        try:
            request = GenerationRequest(
                prompts=(prompt,), max_tokens=3, temperature=0.7, top_p=1.0,
                seed=123, ignore_eos=True,
            )
            outputs = [driver.generate_detailed(request)[0] for _ in range(2)]
            observability = native.observability_snapshot()["prefix_cache"]
        finally:
            driver.close()
        results[mode] = (outputs, observability)
    cold, _ = results["off"]
    warm, observability = results["radix"]
    assert [output.generated_token_ids for output in warm] == [
        output.generated_token_ids for output in cold
    ]
    block = warm[1].telemetry.diagnostics["prefix_cache"]
    assert block["hit"] is True and block["exact_retry"] is True
    assert block["exact_logits"] is True
    assert block["reused_tokens"] == len(_Tokenizer().encode(prompt))
    assert block["executed_prefill_tokens"] == 0
    assert observability["stats"]["exact_logit_retries"] == 1


@pytest.mark.parametrize(
    'shared, reused',
    [(511, [0, 0, 0]), (512, [0, 0, 0]), (515, [0, 0, 0]),
     (516, [0, 0, 516]), (769, [0, 0, 768])],
)
def test_wide_chunk_checkpoints_observed_divergence(monkeypatch, shared, reused):
    prompts = ['a' * shared + suffix * 512 for suffix in 'bcd']
    results = {}
    for mode in ('off', 'radix'):
        driver, _ = _serving(monkeypatch, prefix_cache=mode, chunk=1536)
        try:
            results[mode] = [driver.generate_detailed(GenerationRequest(
                prompts=(prompt,), max_tokens=4, temperature=0.0, top_p=1.0, ignore_eos=True,
            ))[0] for prompt in prompts]
        finally:
            driver.close()
    assert [o.generated_token_ids for o in results['radix']] == [
        o.generated_token_ids for o in results['off']]
    assert [o.telemetry.diagnostics['prefix_cache']['reused_tokens']
            for o in results['radix']] == reused


def test_short_questions_after_the_same_long_beginning_read_little_more_than_themselves(monkeypatch) -> None:
    """The first two conversations part after 1,500 tokens. The third reads its 40 tokens and at most one cycle more."""

    driver, generator = _serving(monkeypatch, prefix_cache="radix", chunk=2048)
    native, starts = generator._resident_model_runner, []
    shared, request = _tokens(1500, seed=40), GenerationRequest(
        prompts=("unused",), max_tokens=1, temperature=0.0, top_p=1.0, ignore_eos=True)
    try:
        for number in range(3):
            ids = (*shared, *_tokens(40, seed=41 + number))
            native.register_batch((number,), request, prompt_rows=(ids,))
            moved = native.reserve_admission(RequestState.from_tokens(number, ids, max_new_tokens=1))
            starts.append(0 if moved is None else moved.next_prompt_index)
            assert native._prefill_row(native._row(number), ids[starts[-1]:]) is True
            native._release_runner(native._row(number))
        assert starts[:2] == [0, 0] and 1488 < starts[2] <= 1500
    finally:
        driver.close()


@pytest.mark.parametrize("drafts", [False, True])
def test_a_drafting_prompt_stops_where_it_parts_from_another_one_too(monkeypatch, drafts) -> None:
    """The first two part after 1,000 tokens. The third goes on from a little before that."""
    driver, generator = _serving(monkeypatch, prefix_cache="radix", chunk=2048)
    native = generator._resident_model_runner
    draft, starts, calls = _DraftRunner(generator.runner.runtime), [], []

    def draft_reads(row, chunk, result):
        row.draft.write_tokens(chunk, start=row.prefill_tokens_seen)
        row.previous_hidden = np.ones(3, np.float32)
        calls.append((row.prefill_tokens_seen, len(chunk)))

    monkeypatch.setattr(native, "_prefill_mtp", draft_reads)
    shared = _tokens(1000, seed=30)
    request = GenerationRequest(prompts=("unused",), max_tokens=1, temperature=0.0, top_p=1.0, ignore_eos=True)
    try:
        for number in range(3):
            ids = (*shared, *_tokens(600, seed=31 + number))
            native.register_batch((number,), request, prompt_rows=(ids,))
            row = native._row(number)
            if drafts:
                row.mtp_budget, native._available_drafts = 3, [draft]
            moved = native.reserve_admission(RequestState.from_tokens(number, ids, max_new_tokens=1))
            starts.append(0 if moved is None else moved.next_prompt_index)
            assert native._prefill_row(row, ids[starts[-1]:]) is True
            native._release_runner(row)
        assert starts[:2] == [0, 0] and 900 < starts[2] <= 1000
        assert not drafts or calls == [(0, 1600), (0, starts[2]), (starts[2], 1600 - starts[2]), (starts[2], 1600 - starts[2])]
    finally:
        driver.close()


def test_reserve_admission_moves_the_prompt_cursor_past_reused_tokens(monkeypatch) -> None:
    driver, generator = _serving(monkeypatch, prefix_cache="radix")
    native = generator._resident_model_runner
    try:
        first, second = _turns()
        request = GenerationRequest(prompts=(first,), max_tokens=1, temperature=0.0,
                                    top_p=1.0, ignore_eos=True)
        driver.generate_detailed(request)
        ids = tuple(_Tokenizer().encode(second))
        follow = GenerationRequest(prompts=(second,), max_tokens=1, temperature=0.0,
                                   top_p=1.0, ignore_eos=True)
        native.register_batch((901,), follow, prompt_rows=(ids,))
        moved = native.reserve_admission(RequestState.from_tokens(901, ids, max_new_tokens=1))
        assert moved is not None
        assert moved.next_prompt_index == len(_Tokenizer().encode(first))
        native.discard((901,))
    finally:
        driver.close()


def test_streamed_follow_up_reports_prefix_reuse_on_the_terminal_chunk(monkeypatch) -> None:
    driver, _ = _serving(monkeypatch, prefix_cache="radix")
    try:
        first, second = _turns()
        driver.generate_detailed(GenerationRequest(
            prompts=(first,), max_tokens=2, temperature=0.0, top_p=1.0, ignore_eos=True))
        chunks = list(driver.stream_detailed(GenerationRequest(
            prompts=(second,), max_tokens=3, temperature=0.0, top_p=1.0, ignore_eos=True)))
    finally:
        driver.close()
    assert any(chunk.text for chunk in chunks)
    block = chunks[-1].telemetry.diagnostics["prefix_cache"]
    assert block["hit"] is True
    assert block["reused_tokens"] == len(_Tokenizer().encode(first))


def test_request_phase_clock_is_frozen_and_excludes_the_prefill_output(monkeypatch) -> None:
    driver, generator = _serving(monkeypatch, prefix_cache="off")
    native = generator._resident_model_runner
    request = GenerationRequest(prompts=("abc",), max_tokens=4, temperature=0.0,
                                top_p=1.0, ignore_eos=True)
    row = _Qwen4ExpServingRow(9, 0, request, (1, 2, 3), 10.0)
    row.prefill_started_at = 12.0
    row.prefill_completed_at = 15.0
    row.prefix_reused_tokens = 2
    row.prefix_restore_ms = 30.0
    row.generated_ids[:] = [4, 5, 6, 7]
    clock = [17.0]
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.time.perf_counter", lambda: clock[0])
    try:
        first = native._with_prefix_telemetry(row, None)
        clock[0] = 99.0
        second = native._with_prefix_telemetry(row, first)
    finally:
        driver.close()
    phases = first.diagnostics["request_phases"]
    assert second.diagnostics["request_phases"] == phases
    assert phases["prefill_wall_ms"] == 3000.0
    assert phases["decode_wall_ms"] == 2000.0
    assert phases["registered_to_prefill_ms"] == 2000.0
    assert phases["request_wall_ms"] == 7000.0
    assert phases["cache_restore_ms"] == 30.0
    assert phases["prompt_tokens"] == 3
    assert phases["cached_prompt_tokens"] == 2
    assert phases["new_prompt_tokens"] == 1
    assert phases["generated_tokens"] == 4
    assert phases["decode_transitions"] == 3
    assert phases["complete"] is True


def test_unstarted_request_does_not_fabricate_phase_durations(monkeypatch) -> None:
    driver, generator = _serving(monkeypatch, prefix_cache="off")
    row = _Qwen4ExpServingRow(
        9, 0, GenerationRequest(prompts=("abc",), max_tokens=0, temperature=0.0,
                                top_p=1.0, ignore_eos=True), (1, 2, 3), 10.0,
    )
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.time.perf_counter", lambda: 12.0)
    try:
        phases = generator._resident_model_runner._with_prefix_telemetry(row, None).diagnostics["request_phases"]
    finally:
        driver.close()
    assert phases["prefill_wall_ms"] is None
    assert phases["decode_wall_ms"] is None
    assert phases["complete"] is False


def test_suspended_branch_prefill_finishes_shared_rows_before_suffix(monkeypatch):
    driver, generator = _serving(monkeypatch, prefix_cache="radix", chunk=1024)
    native = generator._resident_model_runner
    first, second = "a" * 521 + "b" * 512, "a" * 521 + "c" * 512
    prompt = tuple(_Tokenizer().encode(second))
    driver.generate_detailed(GenerationRequest(prompts=(first,), max_tokens=1, temperature=0.0,
                                               top_p=1.0, ignore_eos=True))
    request = GenerationRequest(prompts=(second,), max_tokens=4, temperature=0.0,
                                top_p=1.0, ignore_eos=True)
    native.register_batch((9,), request, prompt_rows=(prompt,))
    assert native.reserve_admission(RequestState.from_tokens(9, prompt, max_new_tokens=4)) is None
    row = native._row(9)
    row.runner.prefill_calls.clear()
    calls = []

    def resume(tokens, **kwargs):
        calls.append(tokens)
        if len(calls) == 1:
            row.runner._pending_prefill_append = (None, None, tokens)
            return None
        row.runner._pending_prefill_append = None
        return row.runner.prefill_append(tokens, **kwargs)

    runner = row.runner
    monkeypatch.setattr(runner, "prefill_append_resumable", resume, raising=False)
    try:
        assert not native._prefill_row(row, prompt, resumable=True)
        assert row.prefill_tokens_seen == 0
        assert native._prefill_row(row, prompt, resumable=True)
        assert calls == [prompt[:516], prompt[:516]]
        assert runner.prefill_calls == [516, 517]
        assert row.prefill_tokens_seen == len(prompt)
    finally:
        driver.close()


def test_prefill_clock_includes_resumed_work_draft_catchup_and_batch_import(monkeypatch) -> None:
    driver, generator = _serving(monkeypatch, prefix_cache="off")
    native = generator._resident_model_runner
    request = GenerationRequest(prompts=("abc",), max_tokens=4, temperature=0.0,
                                top_p=1.0, ignore_eos=True)
    native.register_batch((9,), request, prompt_rows=((1, 2, 3),))
    row = native._row(9)
    row.runner = generator.runner
    row.mtp_budget = 3
    clock = [12.0]
    calls = []

    def resume(tokens, **kwargs):
        calls.append(tuple(tokens))
        clock[0] += 1.0
        return None if len(calls) == 1 else SimpleNamespace(token_id=4)

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr(row.runner, "prefill_append_resumable", resume, raising=False)
    monkeypatch.setattr(native, "_prefill_mtp", lambda *args: advance(2.0))
    monkeypatch.setattr(native, "_capture_prefix", lambda *args: None)
    monkeypatch.setattr(native, "_import_ar_batch", lambda *args: advance(3.0))
    try:
        assert native._prefill_row(row, (1, 2, 3), resumable=True) is False
        assert row.prefill_started_at == 12.0 and row.prefill_completed_at is None
        clock[0] = 20.0
        assert native._prefill_row(row, (1, 2, 3), resumable=True) is True
        assert row.prefill_started_at == 12.0 and row.prefill_completed_at == 26.0
    finally:
        driver.close()


def test_served_phase_accounting_covers_cold_cached_and_streamed_requests(monkeypatch) -> None:
    driver, _ = _serving(monkeypatch, prefix_cache="radix")
    try:
        first, second = _turns()
        cold = driver.generate_detailed(GenerationRequest(
            prompts=(first,), max_tokens=3, temperature=0.0, top_p=1.0, ignore_eos=True,
        ))[0]
        warm = driver.generate_detailed(GenerationRequest(
            prompts=(second,), max_tokens=3, temperature=0.0, top_p=1.0, ignore_eos=True,
        ))[0]
        chunks = list(driver.stream_detailed(GenerationRequest(
            prompts=(second + " third?",), max_tokens=3, temperature=0.0,
            top_p=1.0, ignore_eos=True,
        )))
    finally:
        driver.close()
    for output in (cold, warm, chunks[-1]):
        phases = output.telemetry.diagnostics["request_phases"]
        assert phases["complete"] is True
        assert phases["prefill_wall_ms"] > 0
        assert phases["decode_wall_ms"] > 0
        assert phases["generated_tokens"] == 3
        assert phases["decode_transitions"] == 2
        assert phases["request_wall_ms"] >= phases["prefill_wall_ms"] + phases["decode_wall_ms"]
        assert phases["new_prompt_tokens"] + phases["cached_prompt_tokens"] == phases["prompt_tokens"]
    assert warm.telemetry.diagnostics["request_phases"]["cached_prompt_tokens"] == len(_Tokenizer().encode(first))


def test_served_session_switches_report_host_parked_restore(monkeypatch) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES", str(_size(900) + 4096))
    monkeypatch.setenv("HIPENGINE_PREFIX_HOST_PARK_BYTES", str(1 << 20))
    system_a = "".join(chr(65 + (index * 7) % 26) for index in range(900))
    system_b = "".join(chr(90 - (index * 5) % 26) for index in range(900))
    prompts = (
        system_a + " alpha?",
        system_b + " beta?",
        system_a + " alpha? answer. follow?",
    )
    results = {}
    for mode in ("off", "radix"):
        driver, generator = _serving(
            monkeypatch, prefix_cache=mode, arena_cls=_HostArena
        )
        native = generator._resident_model_runner
        outputs = []
        try:
            for prompt in prompts:
                request = GenerationRequest(
                    prompts=(prompt,), max_tokens=4, temperature=0.0,
                    top_p=1.0, ignore_eos=True,
                )
                outputs.extend(driver.generate_detailed(request))
            observability = native.observability_snapshot()["prefix_cache"]
        finally:
            driver.close()
        results[mode] = (outputs, observability)
    cold, _ = results["off"]
    warm, observability = results["radix"]
    assert [o.generated_token_ids for o in warm] == [o.generated_token_ids for o in cold]
    assert warm[2].telemetry.diagnostics["prefix_cache"]["hit"] is True
    assert warm[2].telemetry.diagnostics["prefix_cache"]["source"] == "host_parked"
    assert observability["host_parks"] >= 1
    assert observability["host_restores"] >= 1
    assert observability["host_bytes"] <= observability["host_limit_bytes"]


def _serving_capacity(monkeypatch, *, prefix_cache, chunk=64, capacity=3):
    from tests._qwen4_exp_c1_control import select_request_owned_c1
    select_request_owned_c1(monkeypatch)
    arena = _Arena(1 << 24)
    primary = _ArenaRunner(arena)
    primary.prefill_chunk_size = chunk
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf", weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(), tokenizer=_Tokenizer(), runner=primary,
    )
    generator._resident = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
        lambda *args, **kwargs: _ArenaRunner(arena),
    )
    driver = SubmitPollTextGenerator(
        generator,
        config=EngineLoopConfig(max_active_requests=capacity, max_prefill_chunk_tokens=chunk,
                                prefix_cache=prefix_cache),
    )
    return driver, generator


@pytest.mark.parametrize("shared_len,reused", [(64, 64), (512, 512)])
def test_empty_cache_shared_prefix_cohort_admits_one_representative_and_reuses_prefix(
    monkeypatch,
    shared_len,
    reused,
) -> None:
    shared = "A" * shared_len
    prompts = (shared + "b" * 16, shared + "c" * 16, shared + "d" * 16)
    results = {}
    for mode in ("off", "radix"):
        driver, generator = _serving_capacity(monkeypatch, prefix_cache=mode)
        native = generator._resident_model_runner
        try:
            request = GenerationRequest(
                prompts=prompts,
                max_tokens=2,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
            outputs = driver.generate_detailed(request)
            observability = native.observability_snapshot()["prefix_cache"]
        finally:
            driver.close()
        results[mode] = (outputs, observability)
    cold, _ = results["off"]
    warm, observability = results["radix"]
    assert [output.generated_token_ids for output in warm] == [
        output.generated_token_ids for output in cold
    ]
    blocks = [output.telemetry.diagnostics["prefix_cache"] for output in warm]
    assert blocks[0]["reused_tokens"] == 0
    assert blocks[1]["reused_tokens"] == reused
    assert blocks[2]["reused_tokens"] == reused
    assert blocks[1]["executed_prefill_tokens"] == 16
    assert blocks[2]["executed_prefill_tokens"] == 16
    assert blocks[1]["source"] == "checkpoint"
    assert observability["mode"] == "radix"


class _PictureRunner(_ArenaRunner):
    """What it reads at an image token is the image's row, and all it reads depends on its place."""

    images = places = None
    config = SimpleNamespace(hidden_size=1)

    def reset(self):
        super().reset()
        self.images = self.places = None

    def read_images(self, images, places):
        assert self.position == 0
        self.images, self.places = images, places

    def prefill_append(self, tokens, **kwargs):
        tokens, start = [int(token) for token in tokens], self.position
        if self.images is not None:
            for offset, rows in self.images.runs(start, len(tokens)):
                tokens[offset:offset + len(rows)] = [int(value) for value in rows[:, 0]]
            shift = int(self.places.max()) + 1 - self.places.shape[1]
            tokens = [token + int(self.places[2, at] if at < self.places.shape[1] else at + shift)
                      for at, token in enumerate(tokens, start)]
        return super().prefill_append(tokens, **kwargs)


@pytest.mark.parametrize("together", [False, True])
def test_a_stored_beginning_is_that_of_the_same_picture_only(monkeypatch, together) -> None:
    """Prompts whose tokens agree, with pictures that do not, one after another and as a group."""

    from hipengine.generation.prompt_images import PromptImage
    from hipengine.generation.registry import PreparedPromptInput

    monkeypatch.setattr("tests.test_unit_qwen4exp_prefix_cache._ArenaRunner", _PictureRunner)
    monkeypatch.setattr(_Tokenizer, "token_to_id", {"<|image_pad|>": 40, "<|video_pad|>": 41}, raising=False)
    encoded = []

    def prompt(generator, shade, question):
        ids = [1] * 300 + [40] + [2] * 300 + generator.tokenizer.encode(question)
        picture = PromptImage(np.full((320, 352, 3), shade, np.uint8))
        ids, placed = generator.expand_prompt_images(ids, [picture])
        return PreparedPromptInput("", ids, media=placed)

    def answers(mode, together):
        driver, generator = _serving_capacity(monkeypatch, prefix_cache=mode, chunk=256)
        generator._vision_runner = SimpleNamespace(close=lambda: None, begin=lambda pixels, *, video, key: (
            encoded.append(int(pixels[0, 0, 0])), SimpleNamespace(step=lambda: 0, features=SimpleNamespace(
                embeddings=np.full((110, 1), pixels[0, 0, 0], np.float32))))[1])
        prompts = [prompt(generator, shade, question)
                   for shade, question in ((3, "what"), (7, "what"), (3, "where"), (3, "what"))]
        try:
            outputs = []
            for group in ([prompts] if together else [[one] for one in prompts]):
                outputs += driver.generate_detailed(GenerationRequest(
                    prompts=tuple(group), max_tokens=3, temperature=0.0, top_p=1.0, ignore_eos=True))
        finally:
            driver.close()
        return outputs

    cold = [answers("off", False)[index] for index in range(4)]
    encoded.clear()
    warm = answers("radix", together)
    assert [output.generated_token_ids for output in warm] == [output.generated_token_ids for output in cold]
    assert cold[0].generated_token_ids != cold[1].generated_token_ids
    reused = [output.telemetry.diagnostics["prefix_cache"]["reused_tokens"] for output in warm]
    assert reused[0] == 0 and reused[1] <= 300 and max(reused[2:]) > 400
    assert sorted(encoded) == [3, 7]  # The rows of a picture that was read a moment ago are kept.
