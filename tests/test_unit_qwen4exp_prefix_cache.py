"""Flash-Next prompt-prefix checkpoints over a host-memory device model.

The fake runtime backs every "device" allocation with one bytearray, so the
store's copies run for real. The fake runner writes position- and
token-dependent rows into its append-only planes and folds every token into its
private state, which makes a wrong offset, granularity or segment visible as a
byte mismatch against a cold prefill.
"""

from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.dispatch import RequestState
from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
AR_BATCH_ENV = "HIPENGINE_QWEN4_EXP_AR_BATCH"
from hipengine.generation.qwen4_exp_gguf import (
    Qwen4ExpGGUFTextGenerator,
    Qwen4ExpResidentServingRunner,
    _Qwen4ExpServingRow,
)
from hipengine.generation.registry import GenerationRequest
from hipengine.runtime.qwen4_exp_prefix_cache import (
    ParkedPrefixSnapshot,
    PrefixCacheUnsupported,
    PrefixChain,
    Qwen4ExpPrefixCache,
    capture_targets,
)
from tests.support.failures import FAULTS, shortage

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
        return SimpleNamespace(token_id=token_id, logits=logits)

    def step(self, token, **kwargs):
        return self.prefill_append([int(token)], **kwargs)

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


def _tokens(count, seed):
    rng = np.random.default_rng(seed)
    return [int(value) for value in rng.integers(1, 200, size=count)]


def _entry_bytes(depth=600):
    return (
        depth * (2 * ROW + INDEX) * 2
        + depth // RATIO * INDEX * 2
        + 2 * STATE
    )


def _prefill(runner, tokens, chunk=64):
    for start in range(0, len(tokens), chunk):
        runner.prefill_append(tokens[start:start + chunk])


def test_restore_plus_suffix_matches_cold_prefill_through_shared_segments() -> None:
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=1 << 20)
    first = _tokens(1003, seed=1)
    writer = _ArenaRunner(arena)
    chain = PrefixChain()
    # Two checkpoints from one request: the second shares the first's rows.
    _prefill(writer, first[:640])
    chain, early, _ = cache.capture(first[:640], writer, None, chain=chain,
                                    previous_hidden=None, kind="grid")
    _prefill(writer, first[640:])
    chain, late, _ = cache.capture(first, writer, None, chain=chain,
                                   previous_hidden=None, kind="prompt_end")
    assert early is not None and late is not None
    assert late.segments[0] is early.segments[0]
    assert len(late.segments) == 2
    cache.release_chain(chain)

    second = first + _tokens(301, seed=2)
    branch = first[:700] + _tokens(400, seed=3)
    for prompt, expected_depth in ((second, 1003), (branch, 640)):
        lookup = cache.lookup(prompt, need_draft=False)
        assert lookup.snapshot is not None
        assert lookup.snapshot.depth == expected_depth
        warm = _ArenaRunner(arena)
        warm.reset()
        restored_chain, copied = cache.restore(lookup.snapshot, warm, None)
        assert copied > 0 and warm.position == expected_depth
        _prefill(warm, prompt[expected_depth:])
        cold = _ArenaRunner(arena)
        _prefill(cold, prompt)
        assert warm.dump() == cold.dump()
        cache.release_chain(restored_chain)
    assert cache.lookup(branch, need_draft=False).matched_tokens == 700


def test_lookup_needs_an_unmatched_suffix_and_draft_state_for_mtp() -> None:
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=1 << 20)
    prompt = _tokens(512, seed=4)
    runner = _ArenaRunner(arena)
    _prefill(runner, prompt)
    chain, snapshot, _ = cache.capture(prompt, runner, None, chain=PrefixChain(),
                                       previous_hidden=None, kind="prompt_end")
    assert snapshot is not None and not snapshot.has_draft
    identical = cache.lookup(prompt, need_draft=False)
    assert identical.snapshot is None and identical.matched_tokens == 512
    longer = prompt + [7]
    assert cache.lookup(longer, need_draft=False).snapshot is snapshot
    mtp = cache.lookup(longer, need_draft=True)
    assert mtp.snapshot is None and mtp.reason == "draft_state_not_cached"
    # A repeat capture of identical tokens refreshes the entry, never duplicates it.
    _, again, reason = cache.capture(prompt, runner, None, chain=chain,
                                     previous_hidden=None, kind="prompt_end")
    assert again is None and reason == "duplicate" and cache.entries == 1


def test_rebalanced_tail_reuses_the_matching_chunk_boundary_not_a_later_prompt_end():
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=1 << 20)
    prompt = _tokens(1536, seed=4)
    runner = _ArenaRunner(arena)
    chain = PrefixChain()
    try:
        for start, end in ((0, 512), (512, 1152)):
            _prefill(runner, prompt[start:end])
            chain, snapshot, _ = cache.capture(
                prompt[:end], runner, None, chain=chain, previous_hidden=None,
                kind="grid" if end == 512 else "prompt_end")
            assert snapshot is not None
        # The deeper match leaves only 128 rows and would change arithmetic.
        result = cache.lookup(prompt[:1280], need_draft=False, chunk_grid=(1024, 512))
        assert result.matched_tokens == 1152
        assert result.snapshot.depth == 512
        # A request without the shifted boundary cannot reuse either checkpoint.
        result = cache.lookup(prompt, need_draft=False, chunk_grid=(1024, 1024))
        assert result.snapshot is None and result.reason == "prefill_boundary_mismatch"
    finally:
        cache.release_chain(chain)
        cache.close()


def test_shorter_edit_keeps_wide_tail_and_can_restore_an_earlier_branch():
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=1 << 20)
    prompt = _tokens(1536, seed=4)
    runner = _ArenaRunner(arena)
    chain = PrefixChain()
    for start, end in ((0, 516), (516, 1020)):
        _prefill(runner, prompt[start:end])
        chain, snapshot, _ = cache.capture(prompt[:end], runner, None, chain=chain,
                                           previous_hidden=None, kind='divergence')
        assert snapshot is not None
    for suffix, expected in ((63, 516), (511, 516), (512, 1020), (516, 1020)):
        lookup = cache.lookup(prompt[:1020 + suffix], need_draft=False)
        assert lookup.matched_tokens == 1020
        assert lookup.snapshot.depth == expected
    cache.release_chain(chain)
    cache.close()


def test_budget_evicts_least_recently_used_and_frees_unshared_rows() -> None:
    arena = _Arena()
    runner = _ArenaRunner(arena)
    prompt = _tokens(600, seed=5)
    _prefill(runner, prompt)
    per_entry = 600 * (2 * ROW + INDEX) * 2 + 600 // RATIO * INDEX * 2 + 2 * STATE
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=int(per_entry * 1.5))
    other = _ArenaRunner(arena)
    other_prompt = _tokens(600, seed=6)
    _prefill(other, other_prompt)
    baseline = len(arena.live)
    live, first, _ = cache.capture(prompt, runner, None, chain=PrefixChain(),
                                   previous_hidden=None, kind="prompt_end")
    # While the first row is live its rows stay resident, so nothing fits.
    _, refused, reason = cache.capture(other_prompt, other, None, chain=PrefixChain(),
                                       previous_hidden=None, kind="prompt_end")
    assert first is not None and refused is None and reason == "budget"
    assert cache.entries == 1 and cache.counters["evictions"] == 0
    cache.release_chain(live)
    _, second, _ = cache.capture(other_prompt, other, None, chain=PrefixChain(),
                                 previous_hidden=None, kind="prompt_end")
    assert second is not None
    assert cache.entries == 1 and cache.counters["evictions"] == 1
    assert cache.lookup(prompt + [1], need_draft=False).snapshot is None
    assert cache.resident_bytes <= cache.limit_bytes
    cache.close()
    assert len(arena.live) == baseline


@pytest.mark.parametrize("depths", [(512, 512), (512, 997), (4096, 8138)])
def test_lru_eviction_removes_the_selected_owner_not_array_equal_snapshot(depths) -> None:
    arena = _Arena()
    runner = _ArenaRunner(arena, positions=16384)
    baseline = dict(arena.live)
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=1 << 21, max_entries=2)
    prompts = [_tokens(depth, seed=index + 31) for index, depth in enumerate((*depths, 257))]
    snapshots = []
    for prompt in prompts[:2]:
        runner.reset()
        _prefill(runner, prompt)
        chain, snapshot, _ = cache.capture(prompt, runner, None, chain=PrefixChain(),
                                          previous_hidden=None, kind="prompt_end")
        assert snapshot is not None
        snapshots.append(snapshot)
        cache.release_chain(chain)
    # Refresh the first entry so eviction must remove the second list element.
    assert cache.lookup(prompts[0] + [7], need_draft=False).snapshot is snapshots[0]
    runner.reset()
    _prefill(runner, prompts[2])
    chain, newest, _ = cache.capture(prompts[2], runner, None, chain=PrefixChain(),
                                    previous_hidden=None, kind="prompt_end")
    assert newest is not None and cache.counters["evictions"] == 1
    assert cache.lookup(prompts[1] + [7], need_draft=False).snapshot is None
    assert cache.lookup(prompts[0] + [7], need_draft=False).snapshot is snapshots[0]
    assert snapshots[1].recurrent.ptr not in arena.live
    assert snapshots[0].recurrent.ptr in arena.live and newest.recurrent.ptr in arena.live
    cache.release_chain(chain)
    cache.close()
    assert arena.live == baseline


def test_protected_lru_keeps_hit_checkpoint_over_one_off_prompts() -> None:
    arena = _Arena()
    per_entry = _entry_bytes(600)
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=per_entry * 3, max_entries=3)
    shared = _tokens(600, seed=71)
    writer = _ArenaRunner(arena)
    _prefill(writer, shared)
    chain, snapshot, _ = cache.capture(
        shared, writer, None, chain=PrefixChain(),
        previous_hidden=None, kind="prompt_end",
    )
    assert snapshot is not None
    cache.release_chain(chain)
    lookup = cache.lookup(shared + [1], need_draft=False)
    assert lookup.snapshot is snapshot
    warm = _ArenaRunner(arena)
    warm.reset()
    restored, _ = cache.restore(snapshot, warm, None)
    cache.release_chain(restored)
    assert snapshot.hits == 1 and snapshot.protected
    assert cache.protected_entries == 1
    assert cache.protected_bytes <= cache.limit_bytes // 2
    assert cache.counters["protected_promotions"] == 1

    one_offs = []
    for seed in (72, 73, 74):
        prompt = _tokens(600, seed=seed)
        other = _ArenaRunner(arena)
        _prefill(other, prompt)
        chain, new_snapshot, _ = cache.capture(
            prompt, other, None, chain=PrefixChain(),
            previous_hidden=None, kind="prompt_end",
        )
        assert new_snapshot is not None
        cache.release_chain(chain)
        one_offs.append((prompt, new_snapshot))
    # Three one-off prompt endings passed through a three-slot cache; the
    # oldest one-off was evicted and the reused shared checkpoint survived.
    assert cache.entries == 3 and cache.counters["evictions"] == 1
    assert cache.counters["protected_promotions"] == 1
    assert cache.lookup(shared + [1], need_draft=False).snapshot is snapshot
    assert cache.lookup(one_offs[0][0] + [1], need_draft=False).snapshot is None
    assert cache.lookup(one_offs[1][0] + [1], need_draft=False).snapshot is one_offs[1][1]
    assert cache.lookup(one_offs[2][0] + [1], need_draft=False).snapshot is one_offs[2][1]
    assert cache.resident_bytes <= cache.limit_bytes
    assert cache.protected_bytes <= cache.limit_bytes // 2
    cache.close()


def test_shared_capture_protects_and_demotes_oldest_within_half_budget() -> None:
    arena = _Arena()
    per_entry = _entry_bytes(600)
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=per_entry * 4, max_entries=4)
    snapshots = []
    for seed in (80, 81, 82):
        prompt = _tokens(600, seed=seed)
        runner = _ArenaRunner(arena)
        _prefill(runner, prompt)
        chain, snapshot, _ = cache.capture(
            prompt, runner, None, chain=PrefixChain(),
            previous_hidden=None, kind="cohort", shared=True,
        )
        assert snapshot is not None
        cache.release_chain(chain)
        snapshots.append(snapshot)
    assert cache.entries == 3
    assert cache.protected_entries == 2
    assert cache.protected_bytes <= cache.limit_bytes // 2
    assert cache.counters["protected_promotions"] == 3
    assert cache.counters["protected_demotions"] == 1
    # New shared cohorts age the oldest protected checkpoint out of the
    # protected segment without evicting it from the cache.
    assert snapshots[0].protected is False
    assert snapshots[1].protected and snapshots[2].protected
    cache.close()


def test_protected_segment_rejects_entry_larger_than_half_budget() -> None:
    arena = _Arena()
    per_entry = _entry_bytes(600)
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=per_entry, max_entries=4)
    prompt = _tokens(600, seed=90)
    runner = _ArenaRunner(arena)
    _prefill(runner, prompt)
    chain, snapshot, _ = cache.capture(
        prompt, runner, None, chain=PrefixChain(),
        previous_hidden=None, kind="prompt_end",
    )
    assert snapshot is not None
    cache.release_chain(chain)
    warm = _ArenaRunner(arena)
    warm.reset()
    restored, _ = cache.restore(snapshot, warm, None)
    cache.release_chain(restored)
    assert snapshot.hits == 1 and not snapshot.protected
    assert cache.protected_entries == 0
    assert cache.counters["protected_promotions"] == 0
    other_prompt = _tokens(600, seed=91)
    other = _ArenaRunner(arena)
    _prefill(other, other_prompt)
    chain, second, _ = cache.capture(
        other_prompt, other, None, chain=PrefixChain(),
        previous_hidden=None, kind="prompt_end",
    )
    assert second is not None
    cache.release_chain(chain)
    assert cache.entries == 1 and cache.counters["evictions"] == 1
    assert cache.lookup(prompt + [1], need_draft=False).snapshot is None
    cache.close()


def test_capture_targets_cover_the_root_tail_and_long_prompt_grid() -> None:
    assert capture_targets(200, 1024) == ()
    assert capture_targets(3000, 1024) == (256, 1976)
    targets = capture_targets(40_000, 1024)
    assert 256 in targets and 38_976 in targets
    assert {10_000, 20_000, 30_000} <= set(targets)


def test_exact_retry_requires_allow_exact_and_preserves_raw_logits() -> None:
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=1 << 20)
    prompt = _tokens(600, seed=9)
    runner = _ArenaRunner(arena)
    _prefill(runner, prompt)
    raw = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    chain, snapshot, _ = cache.capture(
        prompt, runner, None, chain=PrefixChain(), previous_hidden=None,
        kind="prompt_end", logits=raw, token_id=17,
    )
    assert snapshot is not None and snapshot.token_id == 17
    assert snapshot.logits is not None and snapshot.logits is not raw
    assert cache.lookup(prompt, need_draft=False).snapshot is None
    exact = cache.lookup(
        prompt, need_draft=False, allow_exact=True, need_logits=True,
    )
    assert exact.exact and exact.snapshot is snapshot
    assert exact.matched_tokens == len(prompt)
    warm = _ArenaRunner(arena)
    warm.reset()
    restored, copied = cache.restore(exact.snapshot, warm, None)
    assert copied > 0 and warm.position == len(prompt)
    cold = _ArenaRunner(arena)
    _prefill(cold, prompt)
    assert warm.dump() == cold.dump()
    cache.note_exact_retry(used_logits=True)
    assert cache.stats()["exact_logit_retries"] == 1
    different = prompt[:-1] + [prompt[-1] ^ 1]
    assert cache.lookup(
        different, need_draft=False, allow_exact=True, need_logits=True,
    ).snapshot is None
    longer = cache.lookup(
        prompt + [1], need_draft=False, allow_exact=True, need_logits=True,
    )
    assert longer.snapshot is snapshot and not longer.exact
    assert longer.matched_tokens == len(prompt)
    cache.release_chain(chain)
    cache.close()
    assert cache.entries == 0 and cache.stats()["resident_bytes"] == 0


def test_exact_token_only_payload_serves_greedy_but_not_logit_requests() -> None:
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(arena, limit_bytes=1 << 20)
    prompt = _tokens(600, seed=10)
    runner = _ArenaRunner(arena)
    _prefill(runner, prompt)
    chain, snapshot, _ = cache.capture(
        prompt, runner, None, chain=PrefixChain(), previous_hidden=None,
        kind="prompt_end", token_id=23,
    )
    assert snapshot is not None and snapshot.logits is None and snapshot.token_id == 23
    greedy = cache.lookup(
        prompt, need_draft=False, allow_exact=True, need_logits=False,
    )
    assert greedy.exact and greedy.snapshot is snapshot
    controlled = cache.lookup(
        prompt, need_draft=False, allow_exact=True, need_logits=True,
    )
    assert controlled.snapshot is None and controlled.reason == "exact_payload_unavailable"
    cache.release_chain(chain)
    cache.close()


def test_exact_logits_are_bounded_and_evicted_with_their_snapshot() -> None:
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(
        arena, limit_bytes=1 << 20, max_logit_entries=1,
    )
    runner = _ArenaRunner(arena)
    first = _tokens(600, seed=11)
    second = _tokens(600, seed=12)
    _prefill(runner, first)
    chain, first_snapshot, _ = cache.capture(
        first, runner, None, chain=PrefixChain(), previous_hidden=None,
        kind="prompt_end", logits=np.ones(32, dtype=np.float32),
    )
    runner.reset()
    _prefill(runner, second)
    chain, second_snapshot, _ = cache.capture(
        second, runner, None, chain=chain, previous_hidden=None,
        kind="prompt_end", logits=np.full(32, 2.0, dtype=np.float32),
    )
    assert first_snapshot is not None and second_snapshot is not None
    assert first_snapshot.logits is None and second_snapshot.logits is not None
    assert cache.stats()["logit_entries"] == 1
    assert cache.stats()["logit_evictions"] == 1
    controlled = cache.lookup(
        first, need_draft=False, allow_exact=True, need_logits=True,
    )
    assert controlled.snapshot is None and controlled.reason == "exact_payload_unavailable"
    greedy = cache.lookup(
        first, need_draft=False, allow_exact=True, need_logits=False,
    )
    assert greedy.exact and greedy.snapshot is first_snapshot
    cache.release_chain(chain)
    cache.close()


def test_exact_logit_bytes_bound_and_duplicate_payload_refresh() -> None:
    arena = _Arena()
    cache = Qwen4ExpPrefixCache(
        arena, limit_bytes=1 << 20, max_logit_bytes=64,
    )
    prompt = _tokens(600, seed=15)
    runner = _ArenaRunner(arena)
    _prefill(runner, prompt)
    chain, snapshot, _ = cache.capture(
        prompt, runner, None, chain=PrefixChain(), previous_hidden=None,
        kind="prompt_end", logits=np.ones(32, dtype=np.float32), token_id=4,
    )
    assert snapshot is not None and snapshot.logits is None and snapshot.token_id == 4
    assert cache.stats()["logit_entries"] == 0
    controlled = cache.lookup(
        prompt, need_draft=False, allow_exact=True, need_logits=True,
    )
    assert controlled.snapshot is None and controlled.reason == "exact_payload_unavailable"
    # A duplicate capture with a fitting payload refreshes the exact entry.
    small = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    _, again, reason = cache.capture(
        prompt, runner, None, chain=chain, previous_hidden=None,
        kind="prompt_end", logits=small,
    )
    assert again is None and reason == "duplicate"
    assert snapshot.logits is not None and np.array_equal(snapshot.logits, small)
    assert snapshot.token_id == int(np.argmax(small))
    assert cache.lookup(
        prompt, need_draft=False, allow_exact=True, need_logits=True,
    ).snapshot is snapshot
    cache.release_chain(chain)
    cache.close()


def test_host_parking_preserves_exact_retry_payload_and_restores_state() -> None:
    arena = _HostArena()
    cache = Qwen4ExpPrefixCache(
        arena, limit_bytes=1 << 20, max_entries=1,
        host_limit_bytes=1 << 20, host_slab_bytes=4096,
    )
    runner = _ArenaRunner(arena)
    first = _tokens(300, seed=13)
    second = _tokens(300, seed=14)
    _prefill(runner, first)
    logits = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    chain, first_snapshot, _ = cache.capture(
        first, runner, None, chain=PrefixChain(), previous_hidden=None,
        kind="prompt_end", logits=logits, token_id=5,
    )
    runner.reset()
    _prefill(runner, second)
    chain, second_snapshot, _ = cache.capture(
        second, runner, None, chain=chain, previous_hidden=None,
        kind="prompt_end", logits=np.zeros(32, dtype=np.float32),
    )
    assert first_snapshot is not None and second_snapshot is not None
    assert cache.parked_entries == 1 and cache.stats()["host_parks"] == 1
    exact = cache.lookup(
        first, need_draft=False, allow_exact=True, need_logits=True,
    )
    assert exact.exact and isinstance(exact.snapshot, ParkedPrefixSnapshot)
    assert exact.snapshot.logits is not None
    assert np.array_equal(exact.snapshot.logits, logits)
    warm = _ArenaRunner(arena)
    warm.reset()
    restored, _ = cache.restore(exact.snapshot, warm, None)
    assert warm.position == len(first)
    cache.release_chain(restored)
    cache.release_chain(chain)
    cache.close()


# -- resident serving integration --------------------------------------------


class _Tokenizer:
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
    assert observability["stats"]["exact_token_retries"] == 1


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
    assert observability["stats"]["logit_entries"] >= 1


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


@pytest.mark.parametrize('length, split', [(1027, 1027), (1028, 516), (1080, 564), (1537, 768)])
def test_branch_split_keeps_a_wide_suffix(length, split):
    row = SimpleNamespace(prefill_tokens_seen=0, prefix_last_capture=0,
                          prefix_targets=[(1, 769, 'divergence')])
    assert Qwen4ExpResidentServingRunner._prefix_chunk_length(row, length) == split


def test_suspended_branch_prefill_finishes_shared_rows_before_suffix(monkeypatch):
    driver, generator = _serving(monkeypatch, prefix_cache="radix", chunk=1024)
    native = generator._resident_model_runner
    prompt = tuple([1] * 521 + [2] * 512)
    request = GenerationRequest(prompts=(prompt,), max_tokens=4, temperature=0.0,
                                top_p=1.0, ignore_eos=True)
    native.register_batch((9,), request, prompt_rows=(prompt,))
    row = native._row(9)
    row.runner = generator.runner
    row.prefix_targets = [(1, 521, "divergence")]
    calls = []

    def resume(tokens, **kwargs):
        calls.append(tokens)
        if len(calls) == 1:
            row.runner._pending_prefill_append = (None, None, tokens)
            return None
        row.runner._pending_prefill_append = None
        return row.runner.prefill_append(tokens, **kwargs)

    monkeypatch.setattr(row.runner, "prefill_append_resumable", resume, raising=False)
    try:
        assert not native._prefill_row(row, prompt, resumable=True)
        assert row.prefill_tokens_seen == 0
        assert native._prefill_row(row, prompt, resumable=True)
        assert calls == [prompt[:516], prompt[:516]]
        assert generator.runner.prefill_calls == [516, 517]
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


# -- host-parked multi-session checkpoints ----------------------------------


def test_host_parking_parks_an_evicted_checkpoint_and_restores_exact_state() -> None:
    arena = _HostArena()
    cache = Qwen4ExpPrefixCache(
        arena,
        limit_bytes=1 << 20,
        max_entries=1,
        host_limit_bytes=1 << 20,
        host_slab_bytes=4096,
    )
    prompt_a = _tokens(600, seed=21)
    prompt_b = _tokens(600, seed=22)
    suffix_a = _tokens(301, seed=23)
    suffix_b = _tokens(257, seed=24)
    writer_a = _ArenaRunner(arena)
    writer_b = _ArenaRunner(arena)
    try:
        _prefill(writer_a, prompt_a)
        chain_a, snapshot_a, _ = cache.capture(
            prompt_a, writer_a, None, chain=PrefixChain(),
            previous_hidden=None, kind="prompt_end",
        )
        assert snapshot_a is not None
        a_segment_ptr = snapshot_a.segments[0].buffer.ptr
        a_recurrent_ptr = snapshot_a.recurrent.ptr
        cache.release_chain(chain_a)

        _prefill(writer_b, prompt_b)
        chain_b, snapshot_b, _ = cache.capture(
            prompt_b, writer_b, None, chain=PrefixChain(),
            previous_hidden=None, kind="prompt_end",
        )
        assert snapshot_b is not None
        cache.release_chain(chain_b)
        assert cache.entries == 1 and cache.parked_entries == 1
        assert cache.counters["host_parks"] == 1
        assert cache.counters["evictions"] == 0
        assert a_segment_ptr not in arena.live and a_recurrent_ptr not in arena.live
        assert arena.host_live
        assert cache.host_bytes <= cache.host_limit_bytes

        parked = cache.lookup(prompt_a + suffix_a, need_draft=False)
        assert isinstance(parked.snapshot, ParkedPrefixSnapshot)
        assert parked.snapshot.depth == 600
        warm = _ArenaRunner(arena)
        warm.reset()
        restored_chain, copied = cache.restore(parked.snapshot, warm, None)
        assert copied > 0 and warm.position == 600
        assert cache.counters["host_restores"] == 1
        assert cache.counters["host_restore_bytes"] > 0
        _prefill(warm, (prompt_a + suffix_a)[600:])
        cold = _ArenaRunner(arena)
        _prefill(cold, prompt_a + suffix_a)
        assert warm.dump() == cold.dump()
        cache.release_chain(restored_chain)

        # B was parked when A was rehydrated; returning to B restores it too.
        parked_b = cache.lookup(prompt_b + suffix_b, need_draft=False)
        assert isinstance(parked_b.snapshot, ParkedPrefixSnapshot)
        warm_b = _ArenaRunner(arena)
        warm_b.reset()
        restored_b, _ = cache.restore(parked_b.snapshot, warm_b, None)
        _prefill(warm_b, (prompt_b + suffix_b)[600:])
        cold_b = _ArenaRunner(arena)
        _prefill(cold_b, prompt_b + suffix_b)
        assert warm_b.dump() == cold_b.dump()
        cache.release_chain(restored_b)
        assert cache.resident_bytes <= cache.limit_bytes
        assert cache.host_bytes <= cache.host_limit_bytes
        assert cache.counters["evictions"] == 0
    finally:
        cache.close()
    assert not arena.host_live


def test_host_parked_restore_direct_h2d_when_device_budget_cannot_rehydrate() -> None:
    arena = _HostArena()
    per_entry = _entry_bytes(600)
    cache = Qwen4ExpPrefixCache(
        arena,
        limit_bytes=per_entry + 4096,
        max_entries=1,
        host_limit_bytes=1 << 20,
        host_slab_bytes=4096,
    )
    prompt_a = _tokens(600, seed=31)
    prompt_b = _tokens(600, seed=32)
    suffix = _tokens(64, seed=33)
    writer_a = _ArenaRunner(arena)
    writer_b = _ArenaRunner(arena)
    try:
        _prefill(writer_a, prompt_a)
        chain_a, snapshot_a, _ = cache.capture(
            prompt_a, writer_a, None, chain=PrefixChain(),
            previous_hidden=None, kind="prompt_end",
        )
        assert snapshot_a is not None
        cache.release_chain(chain_a)
        _prefill(writer_b, prompt_b)
        # Keep B's chain live so its rows are pinned on the device.
        chain_b, snapshot_b, _ = cache.capture(
            prompt_b, writer_b, None, chain=PrefixChain(),
            previous_hidden=None, kind="prompt_end",
        )
        assert snapshot_b is not None and cache.parked_entries == 1
        parked = cache.lookup(prompt_a + suffix, need_draft=False)
        assert isinstance(parked.snapshot, ParkedPrefixSnapshot)
        warm = _ArenaRunner(arena)
        warm.reset()
        restored_chain, copied = cache.restore(parked.snapshot, warm, None)
        assert restored_chain.segments == () and restored_chain.depth == 0
        assert cache.counters["host_direct_restores"] == 1
        assert cache.counters["host_restores"] == 0
        assert copied > 0 and cache.parked_entries == 1
        _prefill(warm, suffix)
        cold = _ArenaRunner(arena)
        _prefill(cold, prompt_a + suffix)
        assert warm.dump() == cold.dump()
        cache.release_chain(chain_b)
    finally:
        cache.close()
    assert not arena.host_live


def test_host_parking_disabled_or_failed_falls_back_to_device_eviction() -> None:
    for host_limit, fail_host in ((0, False), (1 << 20, True)):
        arena = _HostArena()
        arena.host_fail = fail_host
        cache = Qwen4ExpPrefixCache(
            arena, limit_bytes=1 << 20, max_entries=1,
            host_limit_bytes=host_limit, host_slab_bytes=4096,
        )
        prompt_a = _tokens(600, seed=41)
        prompt_b = _tokens(600, seed=42)
        try:
            first = _ArenaRunner(arena)
            _prefill(first, prompt_a)
            chain, snapshot, _ = cache.capture(
                prompt_a, first, None, chain=PrefixChain(),
                previous_hidden=None, kind="prompt_end",
            )
            assert snapshot is not None
            cache.release_chain(chain)
            second = _ArenaRunner(arena)
            _prefill(second, prompt_b)
            chain, snapshot, reason = cache.capture(
                prompt_b, second, None, chain=PrefixChain(),
                previous_hidden=None, kind="prompt_end",
            )
            assert snapshot is not None and reason is None
            cache.release_chain(chain)
            assert cache.entries == 1 and cache.parked_entries == 0
            assert cache.counters["evictions"] == 1
            assert not arena.host_live
        finally:
            cache.close()
        assert not arena.host_live


def test_host_parking_evicts_oldest_lineage_as_a_whole() -> None:
    arena = _HostArena()
    cache = Qwen4ExpPrefixCache(
        arena,
        limit_bytes=1 << 20,
        max_entries=2,
        host_limit_bytes=100_000,
        host_slab_bytes=4096,
    )
    prompt_a = _tokens(1000, seed=50)
    others = [_tokens(600, seed=51 + index) for index in range(3)]
    try:
        # Two snapshots from one conversation lineage.
        runner_a = _ArenaRunner(arena)
        _prefill(runner_a, prompt_a[:600])
        chain_a, early, _ = cache.capture(
            prompt_a[:600], runner_a, None, chain=PrefixChain(),
            previous_hidden=None, kind="grid",
        )
        assert early is not None
        _prefill(runner_a, prompt_a[600:])
        chain_a, late, _ = cache.capture(
            prompt_a, runner_a, None, chain=chain_a,
            previous_hidden=None, kind="prompt_end",
        )
        assert late is not None
        cache.release_chain(chain_a)
        for prompt in others:
            runner = _ArenaRunner(arena)
            _prefill(runner, prompt)
            chain, snapshot, _ = cache.capture(
                prompt, runner, None, chain=PrefixChain(),
                previous_hidden=None, kind="prompt_end",
            )
            assert snapshot is not None
            cache.release_chain(chain)
        # A's two parked snapshots are evicted together before B's snapshot
        # can be parked; C and D remain as the hot residents.
        assert cache.counters["host_evictions"] == 2
        assert cache.parked_entries == 1
        assert cache.host_bytes <= cache.host_limit_bytes
        assert cache.lookup(prompt_a[:600] + [1], need_draft=False).snapshot is None
        assert cache.lookup(prompt_a + [1], need_draft=False).snapshot is None
        assert cache.lookup(others[0] + [1], need_draft=False).snapshot is not None
    finally:
        cache.close()
    assert not arena.host_live


def test_served_session_switches_report_host_parked_restore(monkeypatch) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES", str(_entry_bytes(900) + 4096))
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


def test_host_parking_round_trips_draft_planes_and_previous_hidden() -> None:
    arena = _HostArena()
    cache = Qwen4ExpPrefixCache(
        arena,
        limit_bytes=1 << 20,
        max_entries=1,
        host_limit_bytes=1 << 20,
        host_slab_bytes=4096,
    )
    prompt_a = _tokens(600, seed=71)
    prompt_b = _tokens(600, seed=72)
    previous_hidden = np.linspace(-0.5, 0.75, 16, dtype=np.float32)
    writer = _ArenaRunner(arena)
    draft_writer = _DraftRunner(arena)
    try:
        _prefill(writer, prompt_a)
        draft_writer.write_tokens(prompt_a)
        chain, snapshot, _ = cache.capture(
            prompt_a, writer, draft_writer, chain=PrefixChain(),
            previous_hidden=previous_hidden, kind="prompt_end",
        )
        assert snapshot is not None and snapshot.has_draft
        cache.release_chain(chain)

        other = _ArenaRunner(arena)
        _prefill(other, prompt_b)
        chain, snapshot_b, _ = cache.capture(
            prompt_b, other, None, chain=PrefixChain(),
            previous_hidden=None, kind="prompt_end",
        )
        assert snapshot_b is not None
        cache.release_chain(chain)
        assert cache.parked_entries == 1

        lookup = cache.lookup(prompt_a + [3], need_draft=True)
        assert isinstance(lookup.snapshot, ParkedPrefixSnapshot)
        warm = _ArenaRunner(arena)
        warm.reset()
        draft = _DraftRunner(arena)
        draft.reset()
        restored_chain, _ = cache.restore(lookup.snapshot, warm, draft)
        assert draft.position == 600
        assert np.array_equal(
            lookup.snapshot.previous_hidden, previous_hidden
        )
        cold = _ArenaRunner(arena)
        _prefill(cold, prompt_a)
        cold_draft = _DraftRunner(arena)
        cold_draft.write_tokens(prompt_a)
        assert warm.dump() == cold.dump()
        assert draft.dump() == cold_draft.dump()
        cache.release_chain(restored_chain)
    finally:
        cache.close()
    assert not arena.host_live


def test_host_park_budget_env_override(monkeypatch) -> None:
    from hipengine.runtime.qwen4_exp_prefix_cache import default_host_park_limit_bytes

    monkeypatch.setenv("HIPENGINE_PREFIX_HOST_PARK_BYTES", "0")
    assert default_host_park_limit_bytes() == 0
    monkeypatch.setenv("HIPENGINE_PREFIX_HOST_PARK_BYTES", "12345")
    assert default_host_park_limit_bytes() == 12345
    monkeypatch.setenv("HIPENGINE_PREFIX_HOST_PARK_BYTES", "-1")
    with pytest.raises(ValueError):
        default_host_park_limit_bytes()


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


RECOVERABLE = {"memory": shortage, "host": lambda: ValueError("layout"), "unsupported": lambda: PrefixCacheUnsupported("x")}


@pytest.mark.parametrize("name", [*FAULTS, *RECOVERABLE, "failed-reset"])
def test_a_restore_becomes_a_cold_prompt_unless_the_device_failed(monkeypatch, name) -> None:
    error = {**FAULTS, **RECOVERABLE, "failed-reset": RECOVERABLE["host"]}[name]()
    driver, generator = _serving(monkeypatch, prefix_cache="radix")
    native = generator._resident_model_runner

    def restore(*_args):
        raise error

    def reset(*_args):
        raise OSError("state is unknown")

    try:
        first, second = _turns()
        driver.generate_detailed(GenerationRequest(
            prompts=(first,), max_tokens=1, temperature=0.0, top_p=1.0, ignore_eos=True))
        ids = tuple(_Tokenizer().encode(second))
        native.register_batch((901,), GenerationRequest(
            prompts=(second,), max_tokens=1, temperature=0.0, top_p=1.0, ignore_eos=True), prompt_rows=(ids,))
        monkeypatch.setattr(native._prefix, "restore", restore)
        if name == "failed-reset":
            monkeypatch.setattr(native, "_reset_after_failed_restore", reset)
        state, row, free = RequestState.from_tokens(901, ids, max_new_tokens=1), native._row(901), len(native._available)
        if name in RECOVERABLE:
            assert native.reserve_admission(state) is None
            expected = "unsupported_layout: x" if name == "unsupported" else f"restore_failed: {type(error).__name__}"
            assert row.prefix_reason == expected and row.runner.position == 0
        else:
            with pytest.raises(OSError if name == "failed-reset" else type(error)) as caught:
                native.reserve_admission(state)
            assert name == "failed-reset" or caught.value is error
            assert row.runner is None and len(native._available) == free
        native.discard((901,))
    finally:
        driver.close()


@pytest.mark.parametrize("name", [*FAULTS, "memory"])
@pytest.mark.parametrize("stage", ["capture", "park", "park-allocation"])
def test_a_failed_save_costs_a_checkpoint_unless_the_device_failed(monkeypatch, stage, name) -> None:
    error = {**FAULTS, "memory": shortage}[name]()
    arena = _HostArena()
    cache = Qwen4ExpPrefixCache(
        arena, limit_bytes=1 << 20, max_entries=1, host_limit_bytes=1 << 20, host_slab_bytes=4096)

    def capture(seed):
        prompt, runner = _tokens(600, seed=seed), _ArenaRunner(arena)
        _prefill(runner, prompt)
        return cache.capture(prompt, runner, None, chain=PrefixChain(), previous_hidden=None, kind="prompt_end")

    copy = arena.memcpy

    def fail(*_args, **_kwargs):
        raise error

    def fail_copy(dst, src, nbytes, kind):
        if stage == "capture" or dst >= _HOST_BASE:
            raise error
        copy(dst, src, nbytes, kind)

    try:
        if stage != "capture":  # The next capture moves this one to the host.
            chain, _snapshot, _reason = capture(71)
            cache.release_chain(chain)
        held = cache.resident_bytes
        if stage == "park-allocation":
            monkeypatch.setattr(cache._host_arena, "allocate", fail)
        else:
            arena.memcpy = fail_copy
        if name in FAULTS:
            with pytest.raises(type(error)) as caught:
                capture(72)
            assert caught.value is error
            assert cache.resident_bytes == held and cache.entries == (stage != "capture")
        else:
            chain, _snapshot, reason = capture(72)
            assert reason == ("device_alloc_failed" if stage == "capture" else None)
            assert cache.parked_entries == 0
            cache.release_chain(chain)
    finally:
        arena.memcpy = copy
        cache.close()
    assert not arena.host_live
