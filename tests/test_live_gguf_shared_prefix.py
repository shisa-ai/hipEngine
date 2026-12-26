"""A retained prefix keeps its bytes while others borrow it, and is freed once.

Qwen GGUF shares whole KV pages and copies the recurrent state, so a borrower writes
only pages of its own. Matching text would not show a write that lands in a shared page
and happens not to matter. This test reads the pages, the saved recurrent state and the
draft checkpoint at every scheduler barrier, while other requests draft, sample, decode
in packed slots, replay graphs and grow the workspace.
"""
from __future__ import annotations

import ctypes
import dataclasses
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

MODEL = Path(os.environ.get("HIPENGINE_INT8_MTP_MODEL", "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"))


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (_hip_available() and MODEL.is_file()), reason="requires ROCm and the dense 27B GGUF")

SHARED = "The crew logs each crate before it is loaded onto the ship. " * 48
QUESTIONS = [f"{SHARED}\nQuestion {n}: what does the crew do, and why?" for n in range(4)]


def _device_ranges(value, found=None):
    """Every device buffer reachable from a checkpoint, as (address, bytes)."""

    found = [] if found is None else found
    if hasattr(value, "ptr") and hasattr(value, "nbytes"):
        found.append((int(value.ptr), int(value.nbytes)))
    elif isinstance(value, dict):
        for item in value.values():
            _device_ranges(item, found)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _device_ranges(item, found)
    elif dataclasses.is_dataclass(value):
        for item in dataclasses.fields(value):
            _device_ranges(getattr(value, item.name), found)
    return found


def _stored(loop):
    """Pages and state of each stored prompt, by its tokens."""

    from hipengine.generation.qwen35_gguf_prompts import names, snapshots

    states = loop._prompts.states()
    return {tokens: (pages, snapshot) for (tokens, pages), snapshot in zip(names(states), snapshots(states))}


class _Watch:
    """One retained prefix: where it lives, what it held, and who may write there."""

    def __init__(self, loop, tokens):
        self.loop, self.tokens = loop, tokens
        self.pages, self.snapshot = _stored(loop)[tokens]
        snapshot = self.snapshot
        backing, self.kv = snapshot.backing, []
        for plane in (*backing.full_key_caches, *backing.full_value_caches):
            if plane is not None:
                size = int(plane.nbytes) // int(backing.pages)
                self.kv += [(int(plane.ptr) + page * size, size) for page in self.pages]
        self.state = _device_ranges((snapshot.layer_conv_states, snapshot.layer_recurrent_states))
        self.draft = self.draft_ranges()
        assert self.kv and self.state and self.draft
        self.before = [self.read(ranges) for ranges in (self.kv, self.state, self.draft)]
        self.checks = self.borrowers = self.widest = 0

    def draft_ranges(self):
        store = self.loop._mtp2_adapter._prefix_checkpoint_store_instance
        return store.device_allocations_for(self.tokens)

    def read(self, ranges):
        from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr

        runtime = self.snapshot.runtime
        runtime.device_synchronize()
        host = np.empty(sum(nbytes for _, nbytes in ranges), np.uint8)
        start = 0
        for ptr, nbytes in ranges:
            copy_device_to_host(host_array_ptr(host[start:]), DeviceBuffer(ptr, nbytes), nbytes,
                                runtime=runtime)
            start += nbytes
        return host

    def unchanged(self, ranges, which):
        return np.array_equal(self.read(ranges), self.before[which])

    def check(self):
        """Nobody can write these ranges, and nobody has."""

        pool, borrowers = self.loop._kv_pool, 0
        for row in self.loop._rows.values():
            allocation = row.kv_allocation
            if allocation is None:
                continue
            assert not set(allocation.allocated_block_ids) & set(self.pages)
            if set(allocation.block_ids) & set(self.pages):
                borrowers += 1
                assert allocation.reused_block_ids == self.pages
                scratch = row.lease.session.scratch
                live = _device_ranges((scratch.layer_conv_states, scratch.layer_recurrent_states))
                assert not {ptr for ptr, _ in live} & {ptr for ptr, _ in self.state}
                # Rows below the boundary are the shared ones.
                assert row.lease.session.position in {0, *range(self.snapshot.position, 4096)}
        cached = self.tokens in _stored(self.loop)
        for page in self.pages:
            assert pool.refcount(page) == borrowers + cached
        self.borrowers += borrowers > 0
        self.widest = max(self.widest, len(self.loop._rows))
        if cached or borrowers:
            assert self.unchanged(self.kv, 0), "a shared KV page was written"
            self.checks += 1
        if cached:
            assert self.unchanged(self.state, 1), "the saved state was written"
            if self.draft_ranges() != self.draft:
                # A borrower that drafts saves the boundary again, in new buffers.
                self.draft = self.draft_ranges()
                self.before[2] = self.read(self.draft)
            assert self.unchanged(self.draft, 2), "the draft checkpoint was written"


def test_a_shared_prefix_is_never_written_and_is_freed_once(monkeypatch):
    from fastapi.testclient import TestClient

    from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner as Loop
    from hipengine.server import ServerConfig, create_app

    loops, watches, failures, jobs = [], [], [], []
    barrier = Loop.loop_barrier

    def observed_barrier(self, **counts):
        if self not in loops:
            loops.append(self)
        try:
            for watch in watches:
                watch.check()
            while jobs and jobs[0](self):
                jobs.pop(0)
        except BaseException as error:  # Report it in the test, not as a server failure.
            failures.append(error)
            watches.clear()
        return barrier(self, **counts)

    monkeypatch.setattr(Loop, "loop_barrier", observed_barrier)
    config = ServerConfig(
        model=str(MODEL), served_model_name="m", max_context_tokens=4096,
        max_active_requests=4, startup_chat_smoke=False)
    with TestClient(create_app(config)) as client:
        def ask(prompt, tokens=16, **options):
            reply = client.post("/v1/chat/completions", json={
                "model": "m", "max_tokens": tokens, "temperature": 0, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": prompt}], **options})
            assert reply.status_code == 200, reply.text[:500]
            body = reply.json()
            return (body["choices"][0]["message"]["content"],
                    body["usage"]["prompt_tokens_details"]["cached_tokens"])

        first, cached = ask(QUESTIONS[0])
        assert cached == 0
        loop = loops[0]
        (tokens,) = _stored(loop)
        watch = _Watch(loop, tokens)
        watches.append(watch)

        # Drafting, sampled and plain borrowers, beside prompts that make the packed
        # workspace grow. Six requests, four slots.
        other = "A river runs past the mill and the old stone bridge. "
        with ThreadPoolExecutor(6) as pool:
            replies = list(pool.map(lambda call: ask(*call[0], **call[1]), [
                ((QUESTIONS[0],), {}),
                ((QUESTIONS[1],), {"temperature": 0.7, "seed": 3}),
                ((QUESTIONS[2],), {"speculative_mtp": False}),
                ((other * 110,), {}),
                ((other * 40,), {"speculative_mtp": False}),
                ((QUESTIONS[3],), {}),
            ]))
        assert not failures, failures[0]
        assert [replies[i][1] for i in (0, 1, 2, 5)] == [len(tokens)] * 4
        assert replies[0][0] == first
        assert watch.widest == 4 and watch.borrowers >= 10

        # Evict it under a borrower. The pages must outlive the cache entry.
        evicted = []

        def evict(self):
            if not any(set(row.kv_allocation.block_ids) & set(watch.pages)
                       and len(row.slot.generated_ids) >= 4
                       for row in self._rows.values()
                       if row.kv_allocation is not None and row.slot is not None):
                return False
            self._prompts.clear()
            assert not _stored(self) and watch.snapshot.closed
            assert not self._mtp2_adapter.has_prefix_checkpoint(tokens, watch.pages)
            evicted.append([self._kv_pool.refcount(page) for page in watch.pages])
            return True

        # The borrower is sampled: its seed must give the same text once nothing is cached.
        sampled = {"temperature": 0.7, "seed": 3, "ignore_eos": True}
        jobs.append(evict)
        borrowed, cached = ask(QUESTIONS[1], **sampled)
        assert not failures, failures[0]
        assert cached == len(tokens)
        assert evicted == [[1] * len(watch.pages)]
        watches.clear()

        # Nothing is left to share, so the same prompt is computed again.
        assert not any(loop._kv_pool.refcount(page) for page in watch.pages)
        assert ask(QUESTIONS[1], **sampled) == (borrowed, 0)
        # That sampled request cached the prefix again, for a greedy one.
        assert ask(QUESTIONS[0]) == (first, len(tokens))
        assert not failures, failures[0]
    print(f"{watch.checks} checks, {watch.borrowers} with a borrower, widest {watch.widest}")
