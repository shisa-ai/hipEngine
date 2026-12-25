from __future__ import annotations

from itertools import permutations
from types import SimpleNamespace

import pytest

from hipengine.core.device import Device
from hipengine.core.tensor import Tensor
from hipengine.dispatch import (
    PagedAttnDecodeKind,
    PagedKVWriteKind,
    WorkItem,
    WorkKind,
    plan_paged_attn_decode,
    plan_paged_kv_write,
)
from hipengine.kvcache import (
    ChunkedKVPool,
    DeviceChunkedKVPool,
    FixedPagedKVPolicy,
    KVLiveSpans,
    KVScaleMetadata,
    KVTransaction,
    RadixCache,
    resolve_kv_policy,
    PREFIX_CACHE_DEFAULT,
    resolve_prefix_cache_mode,
)
from hipengine.kvcache.pool import DeviceKVContiguityError, backing_pages, contiguous_backing_page
from hipengine.kvcache.radix import _RadixNode


def _tensor(ptr: int, shape: tuple[int, ...], dtype: str, device: Device | None = None) -> Tensor:
    return Tensor.from_handle(ptr, shape, dtype, device or Device("hip", 0))


def _scale_metadata(ptr_base: int, *, shape: tuple[int, ...] = (4, 16, 2)) -> KVScaleMetadata:
    return KVScaleMetadata(
        k_scale=_tensor(ptr_base, shape, "fp16"),
        v_scale=_tensor(ptr_base + 0x100, shape, "fp16"),
    )


def _register(policy: FixedPagedKVPolicy, request_id: int, *, ptr_base: int) -> None:
    scale_metadata = _scale_metadata(ptr_base + 0x200) if policy.storage_dtype.value == "int8_per_token_head" else None
    policy.register(
        request_id,
        block_table=_tensor(ptr_base, (4,), "int32"),
        live_counts=_tensor(ptr_base + 0x100, (1,), "int64"),
        max_live_count=3,
        scale_metadata=scale_metadata,
    )


def test_kv_live_spans_accepts_batch_row_metadata() -> None:
    spans = KVLiveSpans.paged_uniform(
        block_table=_tensor(0x1000, (2, 4), "int32"),
        live_counts=_tensor(0x2000, (2,), "int64"),
        max_live_count=5,
        storage_dtype="bf16",
        request_ids=_tensor(0x3000, (2,), "int64"),
        row_positions=_tensor(0x4000, (2,), "int32"),
        span_role="verify_tree",
    )

    assert spans.request_ids is not None and spans.request_ids.ptr == 0x3000
    assert spans.row_positions is not None and spans.row_positions.ptr == 0x4000
    assert spans.span_role == "verify_tree"
    assert spans.live_counts.numel == 2


def test_kv_live_spans_validates_batch_row_metadata() -> None:
    with pytest.raises(ValueError, match="request_ids must be int64"):
        KVLiveSpans.paged_uniform(
            block_table=_tensor(1, (2, 4), "int32"),
            live_counts=_tensor(2, (2,), "int64"),
            max_live_count=1,
            storage_dtype="bf16",
            request_ids=_tensor(3, (2,), "int32"),
        )
    with pytest.raises(ValueError, match="one entry"):
        KVLiveSpans.paged_uniform(
            block_table=_tensor(1, (2, 4), "int32"),
            live_counts=_tensor(2, (2,), "int64"),
            max_live_count=1,
            storage_dtype="bf16",
            request_ids=_tensor(3, (1,), "int64"),
        )
    with pytest.raises(ValueError, match="span_role"):
        KVLiveSpans.paged_uniform(
            block_table=_tensor(1, (2, 4), "int32"),
            live_counts=_tensor(2, (2,), "int64"),
            max_live_count=1,
            storage_dtype="bf16",
            span_role="draft",
        )


def test_resolve_kv_policy_records_explicit_selection() -> None:
    default = resolve_kv_policy("auto", block_size=256)
    assert default.storage_dtype.value == "bf16"
    assert default.to_json_dict()["int8_explicit"] is False
    assert default.to_json_dict()["int8_admission_gated"] is False
    assert default.to_json_dict()["scale_metadata_format"]["present"] is False

    explicit = resolve_kv_policy("int8_per_token_head", scale_dtype="fp32")
    payload = explicit.to_json_dict()
    assert payload["resolved_storage_dtype"] == "int8_per_token_head"
    assert payload["int8_explicit"] is True
    assert payload["int8_admission_gated"] is False
    assert payload["scale_metadata_format"] == {
        "present": True,
        "scale_dtype": "fp32",
        "granularity": "per_token_head",
        "k_scale": "per_token_head",
        "v_scale": "per_token_head",
    }

    with pytest.raises(TypeError, match="admission_gated_int8"):
        resolve_kv_policy("auto", admission_gated_int8=True)

    from argparse import Namespace
    from scripts.qwen35_kv_policy_args import resolve_args_kv_policy

    assert resolve_args_kv_policy(Namespace()).storage_dtype.value == "bf16"
    with pytest.raises(TypeError, match="admission_gated_int8"):
        resolve_args_kv_policy(Namespace(), admission_gated_int8=True)


def test_radix_cache_hits_full_blocks_and_misses_partial_edges() -> None:
    # Prefix reuse is the default; an unset mode resolves to it, and "off" is
    # the explicit opt-out.
    assert resolve_prefix_cache_mode(None) == PREFIX_CACHE_DEFAULT == "radix"
    assert resolve_prefix_cache_mode("") == "radix"
    assert resolve_prefix_cache_mode("off") == "off"
    assert resolve_prefix_cache_mode("RADIX") == "radix"
    with pytest.raises(ValueError, match="prefix cache"):
        resolve_prefix_cache_mode("tree")

    cache = RadixCache(block_size=4)
    inserted = cache.insert(1, [10, 11, 12, 13, 14, 15], [100, 101])

    assert inserted.cached_tokens == 4
    assert inserted.cached_blocks == 1
    assert cache.stats.entries == 1

    hit = cache.match([10, 11, 12, 13, 99])
    assert hit.hit is True
    assert hit.matched_tokens == (10, 11, 12, 13)
    assert hit.block_ids == (100,)
    assert hit.remaining_tokens == (99,)

    partial = cache.match([10, 11, 12, 99])
    assert partial.hit is False
    assert partial.matched_tokens == ()
    assert partial.remaining_tokens == (10, 11, 12, 99)
    assert cache.stats.partial_block_misses == 1


def test_radix_cache_long_context_stats_and_entry_states_are_iterative() -> None:
    cache = RadixCache(block_size=256)
    tokens = tuple(range(8192))
    blocks = tuple(range(32))

    inserted = cache.insert(1, tokens, blocks)

    assert inserted.cached_tokens == 8192
    assert inserted.cached_blocks == 32
    assert cache.stats.entries == 32
    states = cache.entry_states()
    assert len(states) == 32
    assert states[-1].matched_tokens == tokens
    assert states[-1].block_ids == blocks


def test_radix_cache_cancellation_removes_live_prefix_ownership() -> None:
    cache = RadixCache(block_size=2)
    cache.insert(1, [1, 2, 3, 4], [10, 11])
    cache.insert(2, [1, 2], [10])

    assert cache.match([1, 2, 5]).block_ids == (10,)
    cancel_one = cache.cancel(1)
    assert cancel_one.removed_entries == 2
    assert cancel_one.removed_blocks == (10, 11)
    assert cache.match([1, 2, 5]).block_ids == (10,)
    assert cache.stats.entries == 1

    cancel_two = cache.cancel(2)
    assert cancel_two.removed_entries == 1
    assert cancel_two.removed_blocks == (10,)
    assert cache.match([1, 2, 5]).hit is False
    assert cache.stats.entries == 0


def test_radix_cache_retained_entry_survives_request_cancel_until_eviction() -> None:
    cache = RadixCache(block_size=2)
    cache.insert(1, [1, 2, 3, 4], [10, 11])

    retained = cache.retain_entry([1, 2], [10])
    assert retained.cache_owned is True
    assert retained.owner_request_ids == (1,)

    cache.cancel(1)
    cached = cache.entry_state([1, 2])
    assert cached.cache_owned is True
    assert cached.owner_request_ids == ()
    assert cache.match([1, 2, 9]).block_ids == (10,)

    evicted = cache.evict_entry([1, 2])
    assert evicted.cache_owned is False
    assert evicted.block_ids == ()
    assert cache.match([1, 2, 9]).hit is False


def test_radix_cache_conflicting_insert_owns_nothing() -> None:
    """A refused insert must not keep the entries above the conflict alive."""

    cache = RadixCache(block_size=2)
    cache.insert(1, (1, 2, 3, 4), (10, 11))
    cache.retain_entry((1, 2), (10,))
    cache.cancel(1)
    cache.insert(2, (1, 2, 3, 4), (10, 12))
    with pytest.raises(ValueError, match="conflicting block ids"):
        cache.insert(3, (1, 2, 3, 4), (10, 13))
    assert cache.entry_state((1, 2)).owner_request_ids == (2,)

    cache.cancel(3)
    cache.cancel(2)
    cache.evict_entry((1, 2))
    assert cache.match((1, 2, 3)).hit is False
    # The prefix can be cached again, on other pages.
    cache.insert(4, (1, 2), (20,))
    assert cache.match((1, 2, 3)).block_ids == (20,)


def test_radix_cache_drops_the_tokens_of_finished_prompts() -> None:
    cache = RadixCache(block_size=2)
    cache.insert(1, (1, 2, 3, 4), (10, 11))
    cache.insert(2, (1, 2, 5, 6), (10, 12))
    cache.retain_entry((1, 2, 5, 6), (10, 12))
    cache.cancel(1)

    def kept(node):
        return {token: kept(child) for token, child in node.children.items()}

    assert kept(cache._root) == {1: {2: {5: {6: {}}}}}
    cache.cancel(2)
    assert kept(cache._root) == {1: {2: {5: {6: {}}}}}
    cache.evict_entry((1, 2, 5, 6))
    assert kept(cache._root) == {}


@pytest.mark.parametrize("retained", (0, 3, 16), ids=lambda blocks: f"{blocks} blocks kept")
@pytest.mark.parametrize("order", tuple(permutations("abc")), ids="".join)
def test_radix_cache_cancel_checks_each_dropped_token_once(monkeypatch, order, retained) -> None:
    """Cancelling a prompt costs its length, not its length times its blocks."""

    block, prompt = 32, tuple(range(16 * 32))
    prompts = {
        "a": prompt,
        "b": prompt[: 5 * block] + tuple(range(1000, 1000 + 11 * block)),  # leaves after 5 blocks
        "c": prompt[: 2 * block],  # ends above the others
    }
    pages = {"a": tuple(range(16)), "b": (*range(5), *range(20, 31)), "c": (0, 1)}
    cache = RadixCache(block_size=block)
    for name, tokens in prompts.items():
        cache.insert(ord(name), tokens, pages[name])
    if retained:
        cache.retain_entry(prompt[: retained * block], pages["a"][:retained])

    def tokens_kept() -> int:
        count, stack = -1, [cache._root]  # the root holds no token
        while stack:
            count += 1
            stack.extend(stack.pop().children.values())
        return count

    checks = []
    live = _RadixNode.live
    monkeypatch.setattr(
        _RadixNode, "live", property(lambda node: checks.append(node) or live.fget(node)))
    waiting = set(prompts)
    for name in order:
        before = tokens_kept()
        checks.clear()
        cache.cancel(ord(name))
        waiting.remove(name)
        assert len(checks) <= before - tokens_kept() + 1
        for other in waiting:
            assert cache.match(prompts[other]).block_ids == pages[other]
    assert tokens_kept() == retained * block
    assert cache.match(prompt).matched_block_count == retained


def test_radix_cache_split_entry_keeps_prefix_and_clears_tail() -> None:
    cache = RadixCache(block_size=2)
    cache.insert(1, [1, 2, 3, 4, 5, 6], [10, 11, 12])
    cache.retain_entry([1, 2, 3, 4, 5, 6], [10, 11, 12])
    cache.cancel(1)

    state = cache.split_entry([1, 2, 3, 4, 5, 6], [1, 2, 3, 4], [10, 11])
    assert state.matched_tokens == (1, 2, 3, 4)
    assert state.block_ids == (10, 11)
    assert state.cache_owned is True
    assert state.owner_request_ids == ()
    match = cache.match([1, 2, 3, 4, 5, 6, 7])
    assert match.hit is True
    assert match.matched_tokens == (1, 2, 3, 4)
    assert match.block_ids == (10, 11)
    assert match.remaining_tokens == (5, 6, 7)
    with pytest.raises(KeyError):
        cache.entry_state([1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError, match="page-aligned"):
        cache.split_entry([1, 2, 3, 4], [1, 2, 3], [10])


def test_radix_cache_entry_state_is_pointer_independent_kvtc_guardrail() -> None:
    cache = RadixCache(block_size=2)
    cache.insert(1, [1, 2, 3, 4], [10, 11])
    cache.insert(2, [1, 2], [10])

    state = cache.entry_state([1, 2])
    assert state.block_ids == (10,)
    assert state.owner_request_ids == (1, 2)
    assert state.refcount == 2
    assert state.eviction_state == "resident"
    assert "pointer" not in state.to_json_dict()

    tiered = cache.mark_entry_eviction_state([1, 2], "tiered:host")
    assert tiered.block_ids == (10,)
    assert tiered.refcount == 2
    assert tiered.eviction_state == "tiered:host"
    assert cache.match([1, 2, 99]).block_ids == (10,)

    states = {entry.matched_tokens: entry for entry in cache.entry_states()}
    assert states[(1, 2)].block_ids == (10,)
    assert states[(1, 2, 3, 4)].block_ids == (10, 11)
    assert states[(1, 2)].to_json_dict() == {
        "matched_tokens": [1, 2],
        "block_ids": [10],
        "owner_request_ids": [1, 2],
        "refcount": 2,
        "cache_owned": False,
        "eviction_state": "tiered:host",
    }

    cache.cancel(1)
    shared = cache.entry_state([1, 2])
    assert shared.block_ids == (10,)
    assert shared.owner_request_ids == (2,)
    assert shared.refcount == 1
    assert shared.eviction_state == "tiered:host"

    cache.cancel(2)
    with pytest.raises(KeyError, match="no live prefix cache entry"):
        cache.entry_state([1, 2])


def test_chunked_kv_pool_grows_and_shrinks_on_burst_idle() -> None:
    pool = ChunkedKVPool(
        page_bytes=1024,
        initial_pages=2,
        low_water_pages=2,
        high_water_pages=6,
        chunk_pages=2,
        idle_grace_seconds=5.0,
    )

    burst = pool.allocate(5, now_seconds=1.0)

    assert burst.block_ids == (0, 1, 2, 3, 4)
    assert burst.pointers == tuple(pool.pointer_for(block_id) for block_id in burst.block_ids)
    assert pool.stats.grow_events == 2
    assert pool.stats.current_pages == 6
    assert pool.stats.free_pages == 1
    assert pool.stats.refcounted_pages == 5
    assert pool.stats.high_water_observed_pages == 6

    pool.release(list(burst.block_ids), now_seconds=2.0)
    assert pool.shrink_idle(now_seconds=4.0) == 0
    assert pool.shrink_idle(now_seconds=8.0) == 4

    stats = pool.stats
    assert stats.current_pages == 2
    assert stats.shrink_events == 2
    assert stats.free_pages == 2
    assert stats.refcounted_pages == 0

    again = pool.allocate(1, now_seconds=9.0)
    assert again.block_ids == (0,)
    assert again.pointers == (pool.pointer_for(0),)


def test_device_chunked_kv_pool_reports_retired_pages_and_bytes() -> None:
    freed: list[int] = []

    def allocate_chunk(start_block_id: int, pages: int):
        return {
            "ptr": 0x90000000 + len(freed) * 0x100000,
            "pages": int(pages),
        }

    pool = DeviceChunkedKVPool(
        page_bytes=4096,
        initial_pages=2,
        low_water_pages=2,
        chunk_pages=2,
        idle_grace_seconds=1.0,
        allocate_chunk=allocate_chunk,
        free_chunk=lambda backing: freed.append(int(backing["ptr"])),
        page_pointer=lambda backing, local_page: int(backing["ptr"]) + int(local_page) * 4096,
    )

    pool.allocate(10, 4, now_seconds=1.0)
    pool.release(10, now_seconds=2.0)
    assert pool.shrink_idle(now_seconds=4.0) == 4
    assert pool.stats.retired_pages == 4
    assert pool.stats.retired_bytes == 4 * 4096

    pool.allocate(20, 4, now_seconds=5.0)
    pool.release(20, now_seconds=6.0)
    assert pool.shrink_idle(now_seconds=8.0) == 4
    assert pool.stats.retired_pages == 8
    assert pool.stats.retired_bytes == 8 * 4096

    pool.close()
    assert pool.stats.retired_pages == 10
    assert pool.stats.retired_bytes == 10 * 4096
    assert len(freed) == 3

    payload = pool.stats.to_json_dict()
    assert payload["retired_pages"] == 10
    assert payload["retired_bytes"] == 10 * 4096


def test_device_chunked_kv_pool_burst_shrink_regrow_preserves_live_pointers() -> None:
    allocated: list[tuple[int, int, int]] = []
    freed: list[int] = []

    def allocate_chunk(start_block_id: int, pages: int):
        backing = {
            "ptr": 0x80000000 + len(allocated) * 0x100000,
            "pages": int(pages),
        }
        allocated.append((int(start_block_id), int(pages), int(backing["ptr"])))
        return backing

    pool = DeviceChunkedKVPool(
        page_bytes=4096,
        initial_pages=2,
        low_water_pages=2,
        high_water_pages=4,
        chunk_pages=2,
        idle_grace_seconds=1.0,
        allocate_chunk=allocate_chunk,
        free_chunk=lambda backing: freed.append(int(backing["ptr"])),
        page_pointer=lambda backing, local_page: int(backing["ptr"]) + int(local_page) * 4096,
    )

    steady = pool.allocate(10, 2, now_seconds=1.0)
    burst = pool.allocate(20, 2, now_seconds=2.0)
    steady_pointers = steady.pointers
    burst_pointers = burst.pointers
    assert pool.stats.current_pages == 4
    assert pool.stats.grow_events == 1

    pool.pin(burst.block_ids)
    pool.release(20, now_seconds=3.0)
    assert pool.shrink_idle(now_seconds=5.0) == 0
    assert pool.stats.pinned_pages == 2
    assert pool.stats.free_pages == 0

    pool.unpin(burst.block_ids)
    assert pool.shrink_idle(now_seconds=5.0) == 2
    assert freed == [burst_pointers[0]]
    assert steady.pointers == steady_pointers
    assert tuple(pool.pointer_for(block_id) for block_id in steady.block_ids) == steady_pointers

    regrown = pool.allocate(30, 2, now_seconds=6.0)
    assert regrown.block_ids == (4, 5)
    assert regrown.pointers != burst_pointers
    assert pool.stats.grow_events == 2
    assert pool.stats.high_water_observed_pages == 4

    pool.release(30, now_seconds=7.0)
    assert pool.shrink_idle(now_seconds=9.0) == 2
    pool.release(10, now_seconds=10.0)
    pool.close()
    assert len(freed) == 3


def test_device_chunked_kv_pool_high_water_failure_is_atomic() -> None:
    backings: list[dict[str, int]] = []

    def allocate_chunk(start_block_id: int, pages: int):
        backing = {"ptr": 0x90000000 + int(start_block_id) * 4096, "pages": int(pages)}
        backings.append(backing)
        return backing

    pool = DeviceChunkedKVPool(
        page_bytes=4096,
        initial_pages=1,
        low_water_pages=1,
        high_water_pages=2,
        chunk_pages=1,
        allocate_chunk=allocate_chunk,
        free_chunk=lambda backing: None,
        page_pointer=lambda backing, local_page: int(backing["ptr"]) + int(local_page) * 4096,
    )
    first = pool.allocate(1, 1)
    second = pool.allocate(2, 1)
    before = pool.stats

    with pytest.raises(MemoryError, match="high-water"):
        pool.allocate(3, 1)

    after = pool.stats
    assert pool.allocations == {1: first, 2: second}
    assert after.current_pages == before.current_pages == 2
    assert after.refcounted_pages == before.refcounted_pages == 2
    assert after.grow_events == before.grow_events == 1
    assert after.grow_failures == before.grow_failures + 1
    pool.release(2)
    pool.release(1)
    pool.close()


@pytest.mark.parametrize(
    "blocks, local, base",
    [
        ((8,), (0,), 0),
        ((11, 12), (3, 4), 3),
        ((11, 13), (3, 5), None),
        ((12, 11), (4, 3), None),
    ],
)
def test_device_kv_placement_is_relative_to_the_backing(
    blocks: tuple[int, ...], local: tuple[int, ...], base: int | None,
) -> None:
    allocation = SimpleNamespace(block_ids=blocks, chunk_start_block_id=8)
    assert backing_pages(allocation) == local
    assert contiguous_backing_page(allocation) == base


def test_device_chunked_kv_pool_shared_prefix_cow_reclaims_after_last_ref_and_pin() -> None:
    pool = DeviceChunkedKVPool(
        page_bytes=4096,
        initial_pages=6,
        low_water_pages=6,
        high_water_pages=6,
        chunk_pages=6,
        allocate_chunk=lambda start, pages: {
            "ptr": 0xA0000000 + int(start) * 4096,
            "pages": int(pages),
        },
        free_chunk=lambda backing: None,
        page_pointer=lambda backing, local_page: int(backing["ptr"]) + int(local_page) * 4096,
    )
    parent = pool.allocate(10, 2, now_seconds=1.0)

    left = pool.admit_with_shared_prefix(
        20,
        parent.block_ids,
        suffix_pages=1,
        now_seconds=2.0,
    )
    right = pool.fork_copy_on_write(
        30,
        parent.block_ids,
        suffix_pages=1,
        first_divergent_token=512,
        now_seconds=3.0,
    )

    assert left.reused_block_ids == parent.block_ids
    assert right.reused_block_ids == parent.block_ids
    assert left.allocated_block_ids == (2,)
    assert right.allocated_block_ids == (3,)
    assert left.block_ids == (0, 1, 2)
    assert right.block_ids == (0, 1, 3)
    assert contiguous_backing_page(left) == 0
    assert contiguous_backing_page(right) is None
    assert backing_pages(right) == (0, 1, 3)
    assert left.backing is parent.backing is right.backing
    assert pool.refcount(0) == pool.refcount(1) == 3
    assert pool.refcount(2) == pool.refcount(3) == 1
    assert pool.stats.prefix_reuse_events == 2
    assert pool.stats.prefix_reused_pages == 4
    assert pool.stats.cow_fork_events == 1
    assert pool.stats.cow_forked_pages == 1

    pool.pin(right.block_ids)
    pool.release(10, now_seconds=4.0)
    pool.release(20, now_seconds=5.0)
    pool.release(30, now_seconds=6.0)

    assert all(pool.refcount(block_id) == 0 for block_id in range(4))
    assert pool.stats.free_pages == 3
    assert pool.stats.pinned_pages == 3
    pool.unpin(right.block_ids)
    assert pool.stats.free_pages == 6
    assert pool.stats.pinned_pages == 0
    pool.close()


def test_device_chunked_kv_pool_cache_ref_survives_request_release() -> None:
    pool = DeviceChunkedKVPool(
        page_bytes=4096,
        initial_pages=3,
        low_water_pages=3,
        high_water_pages=3,
        chunk_pages=3,
        allocate_chunk=lambda start, pages: {
            "ptr": 0xAA000000 + int(start) * 4096,
            "pages": int(pages),
        },
        free_chunk=lambda backing: None,
        page_pointer=lambda backing, local_page: int(backing["ptr"]) + int(local_page) * 4096,
    )
    request = pool.allocate(10, 2)

    pool.retain_blocks(request.block_ids[:1])
    assert pool.refcount(request.block_ids[0]) == 2
    pool.release(10)
    assert pool.refcount(request.block_ids[0]) == 1
    assert pool.refcount(request.block_ids[1]) == 0
    assert pool.stats.free_pages == 2

    with pytest.raises(RuntimeError, match="retained references"):
        pool.close()
    pool.release_blocks(request.block_ids[:1])
    assert pool.refcount(request.block_ids[0]) == 0
    assert pool.stats.free_pages == 3
    pool.close()


def test_device_chunked_kv_pool_shared_admission_failure_is_atomic() -> None:
    pool = DeviceChunkedKVPool(
        page_bytes=4096,
        initial_pages=3,
        low_water_pages=3,
        high_water_pages=3,
        chunk_pages=3,
        allocate_chunk=lambda start, pages: {
            "ptr": 0xB0000000 + int(start) * 4096,
            "pages": int(pages),
        },
        free_chunk=lambda backing: None,
        page_pointer=lambda backing, local_page: int(backing["ptr"]) + int(local_page) * 4096,
    )
    parent = pool.allocate(10, 2)
    blocker = pool.allocate(11, 1)
    before = pool.stats

    with pytest.raises(MemoryError, match="same backing chunk"):
        pool.admit_with_shared_prefix(20, parent.block_ids, suffix_pages=1)

    after = pool.stats
    assert pool.allocations == {10: parent, 11: blocker}
    assert pool.refcount(0) == pool.refcount(1) == pool.refcount(2) == 1
    assert after.free_pages == before.free_pages == 0
    assert after.refcounted_pages == before.refcounted_pages == 3
    assert after.prefix_reuse_events == before.prefix_reuse_events == 0
    assert after.prefix_reused_pages == before.prefix_reused_pages == 0
    pool.release(11)
    pool.release(10)
    pool.close()


def test_chunked_kv_pool_copy_on_write_fork_preserves_prefix_and_splits_suffix() -> None:
    pool = ChunkedKVPool(
        page_bytes=2048,
        initial_pages=4,
        low_water_pages=2,
        high_water_pages=8,
        chunk_pages=2,
        idle_grace_seconds=0.0,
    )
    prefix = pool.allocate(2, now_seconds=1.0)
    prefix_pointers = prefix.pointers

    left = pool.fork_copy_on_write(prefix.block_ids, suffix_pages=1, first_divergent_token=512, now_seconds=2.0)
    right = pool.fork_copy_on_write(prefix.block_ids, suffix_pages=1, first_divergent_token=512, now_seconds=3.0)

    assert left.shared_block_ids == prefix.block_ids
    assert right.shared_block_ids == prefix.block_ids
    assert left.shared_pointers == prefix_pointers
    assert right.shared_pointers == prefix_pointers
    assert left.forked_block_ids != right.forked_block_ids
    assert set(left.forked_block_ids).isdisjoint(right.forked_block_ids)
    assert set(left.forked_pointers).isdisjoint(right.forked_pointers)
    assert pool.refcount(prefix.block_ids[0]) == 3
    assert pool.refcount(prefix.block_ids[1]) == 3
    assert pool.refcount(left.forked_block_ids[0]) == 1
    assert pool.refcount(right.forked_block_ids[0]) == 1
    assert pool.stats.cow_fork_events == 2
    assert pool.stats.cow_forked_pages == 2

    pool.release(prefix.block_ids, now_seconds=4.0)
    assert pool.refcount(prefix.block_ids[0]) == 2
    assert pool.refcount(prefix.block_ids[1]) == 2
    assert pool.stats.free_pages == 0

    pool.release(left.block_ids, now_seconds=5.0)
    assert pool.refcount(prefix.block_ids[0]) == 1
    assert pool.refcount(prefix.block_ids[1]) == 1
    assert pool.refcount(left.forked_block_ids[0]) == 0
    probe = pool.allocate(1, now_seconds=6.0)
    assert probe.block_ids == left.forked_block_ids
    pool.release(probe.block_ids, now_seconds=6.5)

    pool.release(right.block_ids, now_seconds=7.0)
    assert pool.refcount(prefix.block_ids[0]) == 0
    assert pool.refcount(prefix.block_ids[1]) == 0
    assert pool.refcount(right.forked_block_ids[0]) == 0

    with pytest.raises(ValueError, match="copy-on-write"):
        pool.fork_copy_on_write(prefix.block_ids, suffix_pages=0, first_divergent_token=512)


def test_chunked_kv_pool_shared_prefix_refcounts_reclaim_zero_only() -> None:
    pool = ChunkedKVPool(
        page_bytes=2048,
        initial_pages=4,
        low_water_pages=2,
        high_water_pages=6,
        chunk_pages=2,
        idle_grace_seconds=0.0,
    )
    parent = pool.allocate(2, now_seconds=1.0)

    child = pool.admit_with_shared_prefix(parent.block_ids, suffix_pages=1, now_seconds=2.0)

    assert child.reused_block_ids == parent.block_ids
    assert child.allocated_block_ids == (2,)
    assert child.block_ids == (0, 1, 2)
    assert child.pointers == tuple(pool.pointer_for(block_id) for block_id in child.block_ids)
    assert pool.refcount(0) == 2
    assert pool.refcount(1) == 2
    assert pool.refcount(2) == 1
    assert pool.stats.prefix_reuse_events == 1
    assert pool.stats.prefix_reused_pages == 2

    pool.release(parent.block_ids, now_seconds=3.0)

    assert pool.refcount(0) == 1
    assert pool.refcount(1) == 1
    assert pool.refcount(2) == 1
    assert pool.stats.free_pages == 1
    probe = pool.allocate(1, now_seconds=4.0)
    assert probe.block_ids == (3,)
    pool.release(probe.block_ids, now_seconds=5.0)

    pool.release(child.block_ids, now_seconds=6.0)

    assert pool.refcount(0) == 0
    assert pool.refcount(1) == 0
    assert pool.refcount(2) == 0
    assert pool.stats.free_pages == 4
    assert pool.shrink_idle(now_seconds=6.0) == 0

    with pytest.raises(ValueError, match="free prefix"):
        pool.admit_with_shared_prefix((0,), suffix_pages=0, now_seconds=7.0)


def test_chunked_kv_pool_preserves_refcounted_tail_and_capacity_failures() -> None:
    pool = ChunkedKVPool(
        page_bytes=4096,
        initial_pages=1,
        low_water_pages=1,
        high_water_pages=3,
        chunk_pages=1,
        idle_grace_seconds=0.0,
    )
    allocation = pool.allocate(3, now_seconds=1.0)
    pool.incref([allocation.block_ids[-1]])
    pool.release([allocation.block_ids[0], allocation.block_ids[1], allocation.block_ids[-1]], now_seconds=2.0)

    assert pool.refcount(allocation.block_ids[-1]) == 1
    assert pool.shrink_idle(now_seconds=2.0) == 0
    assert pool.stats.current_pages == 3

    pool.release([allocation.block_ids[-1]], now_seconds=3.0)
    assert pool.shrink_idle(now_seconds=3.0) == 2
    assert pool.stats.current_pages == 1

    with pytest.raises(MemoryError, match="cannot grow"):
        pool.allocate(4, now_seconds=4.0)
    assert pool.stats.grow_failures == 1


def test_fixed_paged_policy_c1_spans_and_admission_cap() -> None:
    policy = FixedPagedKVPolicy(block_size=16, storage_dtype="bf16")
    _register(policy, 101, ptr_base=0x1000)

    req = SimpleNamespace(request_id=101)
    spans = policy.batch_spans([req])

    assert spans.base_offsets.ptr == 0x1000
    assert spans.live_counts.ptr == 0x1100
    assert spans.max_live_count == 3
    assert spans.span_role == "decode"
    assert policy.admission_cap(req) == 64 - 3


def test_fixed_paged_policy_global_admission_cap_tracks_reclaim() -> None:
    policy = FixedPagedKVPolicy(block_size=16, storage_dtype="bf16", total_capacity_tokens=128)
    assert policy.admission_cap() == 128

    policy.register(
        101,
        block_table=_tensor(0x1000, (4,), "int32"),
        live_counts=_tensor(0x2000, (1,), "int64"),
        max_live_count=3,
        capacity_tokens=64,
    )
    policy.register(
        202,
        block_table=_tensor(0x3000, (2,), "int32"),
        live_counts=_tensor(0x4000, (1,), "int64"),
        max_live_count=2,
        capacity_tokens=32,
    )

    assert policy.admission_cap() == 32
    assert policy.admission_cap(SimpleNamespace(request_id=101)) == 32

    policy.reclaim(101)

    assert policy.admission_cap() == 96
    policy.register(
        303,
        block_table=_tensor(0x5000, (6,), "int32"),
        live_counts=_tensor(0x6000, (1,), "int64"),
        max_live_count=0,
        capacity_tokens=96,
    )
    assert policy.admission_cap() == 0

    with pytest.raises(ValueError, match="admission capacity"):
        policy.register(
            404,
            block_table=_tensor(0x7000, (1,), "int32"),
            live_counts=_tensor(0x8000, (1,), "int64"),
            max_live_count=0,
            capacity_tokens=16,
        )


def test_fixed_paged_policy_audits_append_only_block_pointers() -> None:
    policy = FixedPagedKVPolicy(block_size=16, storage_dtype="bf16")
    policy.register(
        101,
        block_table=_tensor(0x1000, (2,), "int32"),
        live_counts=_tensor(0x2000, (1,), "int64"),
        max_live_count=1,
        block_pointer_map={0: 0xA000, 1: 0xB000},
    )

    with pytest.raises(ValueError, match="already live"):
        policy.register(
            202,
            block_table=_tensor(0x3000, (2,), "int32"),
            live_counts=_tensor(0x4000, (1,), "int64"),
            max_live_count=1,
            block_pointer_map={1: 0xB000, 2: 0xC000},
        )

    policy.reclaim(101)
    policy.register(
        303,
        block_table=_tensor(0x5000, (1,), "int32"),
        live_counts=_tensor(0x6000, (1,), "int64"),
        max_live_count=0,
        block_pointer_map={0: 0xA000},
    )
    policy.reclaim(303)

    with pytest.raises(ValueError, match="backing pointer changed"):
        policy.register(
            404,
            block_table=_tensor(0x7000, (1,), "int32"),
            live_counts=_tensor(0x8000, (1,), "int64"),
            max_live_count=0,
            block_pointer_map={0: 0xD000},
        )


def test_fixed_paged_policy_accepts_int8_scale_metadata() -> None:
    policy = FixedPagedKVPolicy(block_size=16, storage_dtype="int8_per_token_head")
    metadata = _scale_metadata(0x3000)
    reservation = policy.register(
        202,
        block_table=_tensor(0x1000, (4,), "int32"),
        live_counts=_tensor(0x2000, (1,), "int64"),
        max_live_count=3,
        scale_metadata=metadata,
    )
    spans = policy.batch_spans([202])

    assert reservation.storage_dtype.value == "int8_per_token_head"
    assert reservation.scale_metadata is metadata
    assert spans.storage_dtype.value == "int8_per_token_head"
    assert spans.scale_metadata is metadata
    assert policy.admission_cap(202) == 64 - 3


def test_fixed_paged_policy_requires_int8_scale_metadata() -> None:
    policy = FixedPagedKVPolicy(block_size=16, storage_dtype="int8_per_token_head")
    with pytest.raises(ValueError, match="require scale metadata"):
        policy.register(
            303,
            block_table=_tensor(0x1000, (4,), "int32"),
            live_counts=_tensor(0x2000, (1,), "int64"),
            max_live_count=3,
        )


def test_fixed_paged_policy_requires_packed_metadata_for_c_gt_1() -> None:
    policy = FixedPagedKVPolicy(block_size=16)
    _register(policy, 1, ptr_base=0x1000)
    _register(policy, 2, ptr_base=0x2000)

    with pytest.raises(ValueError, match="packed block_table"):
        policy.batch_spans([1, 2])

    spans = policy.batch_spans(
        [1, 2],
        role="prefill",
        block_table=_tensor(0xA000, (2, 4), "int32"),
        live_counts=_tensor(0xB000, (2,), "int64"),
        request_ids=_tensor(0xC000, (2,), "int64"),
        row_positions=_tensor(0xD000, (2,), "int64"),
        max_live_count=7,
    )

    assert spans.base_offsets.shape == (2, 4)
    assert spans.live_counts.shape == (2,)
    assert spans.span_role == "prefill"
    assert spans.request_ids is not None and spans.request_ids.ptr == 0xC000
    assert spans.row_positions is not None and spans.row_positions.ptr == 0xD000


def test_fixed_paged_policy_per_row_spans_route_bf16_and_int8_dispatch() -> None:
    bf16 = FixedPagedKVPolicy(block_size=16, storage_dtype="bf16")
    _register(bf16, 11, ptr_base=0x11000)
    _register(bf16, 22, ptr_base=0x22000)
    bf16_spans = bf16.batch_spans(
        [11, 22],
        role="decode",
        block_table=_tensor(0xA000, (2, 4), "int32"),
        live_counts=_tensor(0xB000, (2,), "int64"),
        request_ids=_tensor(0xC000, (2,), "int64"),
        row_positions=_tensor(0xD000, (2,), "int32"),
        max_live_count=33,
    )

    assert bf16_spans.request_ids is not None and bf16_spans.request_ids.shape == (2,)
    assert bf16_spans.row_positions is not None and bf16_spans.row_positions.shape == (2,)
    bf16_write = plan_paged_kv_write(
        bf16_spans,
        kind=PagedKVWriteKind.BATCH,
        source_dtype="bf16",
        model_quant="w4_paro",
    )
    bf16_attn = plan_paged_attn_decode(
        bf16_spans,
        kind=PagedAttnDecodeKind.GQA_SPLITK,
        model_quant="w4_paro",
    )
    assert (bf16_write.layer, bf16_write.quant, bf16_write.variant) == (
        "paged_kv_write",
        "w4_paro",
        "mixed_bf16_batch_spans",
    )
    assert (bf16_attn.layer, bf16_attn.quant, bf16_attn.variant) == (
        "paged_attn_decode",
        "w4_paro",
        "bf16_split_k_gqa_spans",
    )

    int8 = FixedPagedKVPolicy(block_size=16, storage_dtype="int8_per_token_head")
    _register(int8, 33, ptr_base=0x33000)
    _register(int8, 44, ptr_base=0x44000)
    packed_scale = _scale_metadata(0x55000, shape=(2, 16, 2))
    int8_spans = int8.batch_spans(
        [33, 44],
        role="decode",
        block_table=_tensor(0xE000, (2, 4), "int32"),
        live_counts=_tensor(0xF000, (2,), "int64"),
        request_ids=_tensor(0xAB00, (2,), "int64"),
        row_positions=_tensor(0xBC00, (2,), "int32"),
        max_live_count=33,
        scale_metadata=packed_scale,
    )

    assert int8_spans.storage_dtype.value == "int8_per_token_head"
    assert int8_spans.scale_metadata is packed_scale
    assert int8_spans.request_ids is not None and int8_spans.request_ids.ptr == 0xAB00
    assert int8_spans.row_positions is not None and int8_spans.row_positions.ptr == 0xBC00
    int8_write = plan_paged_kv_write(
        int8_spans,
        kind=PagedKVWriteKind.BATCH,
        source_dtype="fp32",
        model_quant="w4_paro",
    )
    int8_attn = plan_paged_attn_decode(
        int8_spans,
        kind=PagedAttnDecodeKind.GQA_SPLITK,
        model_quant="w4_paro",
    )
    assert (int8_write.layer, int8_write.quant, int8_write.variant) == (
        "paged_kv_write",
        "int8_per_token_head",
        "per_token_head_batch_spans",
    )
    assert (int8_attn.layer, int8_attn.quant, int8_attn.variant) == (
        "paged_attn_decode",
        "int8_per_token_head",
        "per_token_head_gqa_splitk_spans",
    )


def test_fixed_paged_policy_rejects_duplicate_transaction_requests() -> None:
    with pytest.raises(ValueError, match="unique"):
        KVTransaction(transaction_id=0, request_ids=(1, 1), draft_rows=1, role="verify_chain")

    policy = FixedPagedKVPolicy()
    _register(policy, 1, ptr_base=0x1000)
    draft = WorkItem(kind=WorkKind.VERIFY_CHAIN, request_ids=(1,), row_to_request=(1,), draft_depth=1)

    with pytest.raises(ValueError, match="unique"):
        policy.begin_transaction([1, SimpleNamespace(request_id=1)], draft)


def test_kv_transaction_validates_role() -> None:
    with pytest.raises(ValueError, match="role"):
        KVTransaction(transaction_id=0, request_ids=(1,), draft_rows=1, role="decode")


def test_kv_transaction_validates_terminal_state() -> None:
    with pytest.raises(ValueError, match="requires accepted_counts"):
        KVTransaction(transaction_id=0, request_ids=(1,), draft_rows=1, role="verify_chain", committed=True)
    with pytest.raises(ValueError, match="require committed"):
        KVTransaction(transaction_id=0, request_ids=(1,), draft_rows=1, role="verify_chain", accepted_counts=(1,))
    with pytest.raises(ValueError, match="non-negative"):
        KVTransaction(
            transaction_id=0,
            request_ids=(1,),
            draft_rows=1,
            role="verify_chain",
            committed=True,
            accepted_counts=(-1,),
        )
    with pytest.raises(ValueError, match="candidate_counts"):
        KVTransaction(
            transaction_id=0,
            request_ids=(1,),
            draft_rows=1,
            role="verify_chain",
            candidate_counts=(0,),
            committed=True,
            accepted_counts=(1,),
        )
    with pytest.raises(ValueError, match="draft_rows"):
        KVTransaction(
            transaction_id=0,
            request_ids=(1, 2),
            draft_rows=1,
            role="verify_chain",
            committed=True,
            accepted_counts=(1, 1),
        )


def test_fixed_paged_policy_transaction_commit_and_rollback() -> None:
    policy = FixedPagedKVPolicy()
    _register(policy, 1, ptr_base=0x1000)
    _register(policy, 2, ptr_base=0x2000)
    draft = WorkItem(kind=WorkKind.VERIFY_CHAIN, request_ids=(1, 2), row_to_request=(1, 1, 2), draft_depth=2)

    txn = policy.begin_transaction([1, 2], draft)
    assert txn == KVTransaction(transaction_id=0, request_ids=(1, 2), draft_rows=3, role="verify_chain", candidate_counts=(2, 1))

    with pytest.raises(ValueError, match="candidate_counts"):
        policy.commit(txn, [3, 0])
    committed = policy.commit(txn, [2, 1])
    assert committed.committed
    assert committed.accepted_counts == (2, 1)
    with pytest.raises(ValueError, match="committed"):
        policy.rollback(committed)
    with pytest.raises(ValueError, match="already committed"):
        policy.commit(committed, [2, 1])

    txn2 = policy.begin_transaction([1], WorkItem(kind=WorkKind.VERIFY_TREE, request_ids=(1,), row_to_request=(1,), draft_depth=1))
    rolled_back = policy.rollback(txn2)
    assert rolled_back.rolled_back
    with pytest.raises(ValueError, match="rolled-back"):
        policy.commit(rolled_back, [0])
    with pytest.raises(ValueError, match="already rolled-back"):
        policy.rollback(rolled_back)


def test_fixed_paged_policy_reclaims_reservations() -> None:
    policy = FixedPagedKVPolicy()
    _register(policy, 77, ptr_base=0x7000)

    reservation = policy.reclaim(77)
    assert reservation.request_id == 77
    with pytest.raises(KeyError):
        policy.admission_cap(77)


def test_device_chunked_kv_pool_shared_admission_contiguity_contract() -> None:
    """The legacy chunked pool keeps the same contiguous-run admission contract."""

    def build() -> DeviceChunkedKVPool:
        return DeviceChunkedKVPool(
            page_bytes=4096,
            initial_pages=8,
            low_water_pages=8,
            high_water_pages=8,
            chunk_pages=8,
            allocate_chunk=lambda start, pages: {
                "ptr": 0xB0000000 + int(start) * 4096,
                "pages": int(pages),
            },
            free_chunk=lambda backing: None,
            page_pointer=lambda backing, local_page: int(backing["ptr"])
            + int(local_page) * 4096,
        )

    # Pages directly after the prefix are free, so the suffix continues the run
    # instead of taking the lowest free pages below the prefix.
    pool = build()
    pool.allocate(10, 4, now_seconds=1.0)
    source = pool.allocate(20, 2, now_seconds=1.0)
    pool.release(10, now_seconds=1.0)
    shared = pool.admit_with_shared_prefix(
        30,
        source.block_ids,
        suffix_pages=2,
        require_contiguous=True,
    )
    assert source.block_ids == (4, 5)
    assert shared.block_ids == (4, 5, 6, 7)
    pool.release(30)
    pool.release(20)

    # With the run after the prefix held, the requirement declines the reuse
    # rather than returning an allocation with a page gap.
    pool = build()
    pool.allocate(10, 2, now_seconds=1.0)
    source = pool.allocate(20, 2, now_seconds=1.0)
    pool.allocate(40, 2, now_seconds=1.0)
    with pytest.raises(DeviceKVContiguityError, match="contiguous prefix-plus-suffix run"):
        pool.admit_with_shared_prefix(
            30,
            source.block_ids,
            suffix_pages=2,
            require_contiguous=True,
        )
    assert pool.stats.free_pages == 2
    fallback = pool.admit_with_shared_prefix(30, source.block_ids, suffix_pages=2)
    assert fallback.block_ids == (2, 3, 6, 7)
