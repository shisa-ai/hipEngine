"""Placement and lifetime of NemoChonk's strip-major MXFP4 expert banks."""

from __future__ import annotations

from dataclasses import dataclass

# Experts one promotion can hold at once (NEMO_POOL_PAIRS in nemochonk.hip).
MAX_POOL_PAIRS = 256
# Host memory left for the page cache, the process and everything else.
_HOST_MARGIN = 8 << 30


def available_host_bytes() -> int | None:
    try:
        with open('/proc/meminfo') as lines:
            return next(int(line.split()[1]) << 10 for line in lines if line.startswith('MemAvailable'))
    except (OSError, StopIteration):
        return None


def host_expert_budget() -> int | None:
    available = available_host_bytes()
    return None if available is None else max(0, available - _HOST_MARGIN)


@dataclass(frozen=True)
class RuntimePlan:
    reserve: int
    target_pages: int
    draft_pages: int


KV_PAGE_SIZE = 16


def pool_page_count(pages: int, wanted: int, pool_bytes: int, page_bytes: int) -> int:
    """Cap the shared pool, but allow at least one complete context."""
    return min(wanted, max(pages, pool_bytes // page_bytes))


def plan_runtime(*, context: int, slots: int, target_page: int, draft_page: int,
                 state_bytes: int, pool_bytes: int, prefix_contexts: int,
                 bank_bytes: int, spare: int) -> RuntimePlan:
    """Reserve live pages before placing experts. Only spare space buys extra prefixes.

    ``spare`` is free VRAM after budgeting all banks and the embedding. Keep
    the old 5.5 GiB short-context floor, of which 1 GiB can hold state and KV.
    The rest covers bounded prefill, draft workspace, head and repacking.
    """
    pages = (context + KV_PAGE_SIZE - 1) // KV_PAGE_SIZE
    wanted = pool_page_count(pages, max(slots, prefix_contexts) * pages, pool_bytes, target_page)
    live = min(slots * pages, wanted)
    workspace = 9 << 29
    floor = max(2 * bank_bytes, 11 << 29)
    page_cost = target_page + draft_page
    available = max(floor, spare) - workspace - state_bytes
    # Admission uses the target pool, so the draft must cover every live page too.
    target = min(wanted, max(live, available // page_cost))
    draft = 0
    if draft_page:
        draft = min((slots + prefix_contexts) * pages,
                    max(target, (available - target * target_page) // draft_page))
    reserve = max(floor, workspace + state_bytes + target * target_page + draft * draft_page)
    return RuntimePlan(reserve, target, draft)


class ExpertResidency:
    """Whole banks on the device, plus one pool of slots shared by the spilled ones."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.cold: set[int] = set()
        self._owners: list[int] = []
        # Block -> (first lookup key, bank in host memory).
        self.caches: dict[int, tuple[int, tuple[int, ...]]] = {}
        self.slots = 0
        self.limit = 0
        self.state = 0
        self.pool: tuple[int, ...] = ()

    @staticmethod
    def _state_bytes(keys: int, slots: int) -> int:
        # Clock, lookup, owner and last use of each slot, misses of one batch.
        return 4 * (1 + keys + 2 * slots + MAX_POOL_PAIRS)

    def plan(self, blocks: list[int], *, bank_bytes: int, budget: int,
             experts: int = 0, top_k: int = 1, host_budget: int | None = None) -> None:
        # Early layers had the least reuse in W7900 code, prose and JSON traces,
        # so they keep whole banks.
        self.slots = 0
        count = len(blocks)
        hot = min(count, max(0, budget // bank_bytes))
        if hot < count and experts:
            expert = bank_bytes // experts
            # Spill twice the shortfall. The pool then holds about half of the
            # experts that compete for it, enough for recency to choose well.
            shortfall = count * bank_bytes - max(0, budget)
            cold = min(count, -(-2 * shortfall // bank_bytes))
            if host_budget is not None:
                cold = min(cold, max(count - hot, host_budget // bank_bytes))
            while cold >= count - hot:
                spare = budget - (count - cold) * bank_bytes - self._state_bytes(cold * experts, 0)
                slots = min(cold * experts, max(0, spare) // (expert + 8))
                if slots >= top_k:
                    hot, self.slots = count - cold, slots
                    break
                cold -= 1
        self.cold = set(blocks[hot:])

    def enable(self, weights) -> None:
        """Build the device pool shared by the spilled banks."""
        slots = self.slots
        if not slots or not self.cold:
            return
        width = weights.spec.expert_hidden_dim * weights.spec.expert_latent_dim // 2
        if width % 256:
            return  # vectorized copies include a 16-byte scale vector
        experts = weights.spec.num_experts
        self.vectors = width // 16
        self.keys = len(self.cold) * experts
        self.limit = min(MAX_POOL_PAIRS, slots)
        plane = width * slots
        scales = plane // 16
        base = weights.allocator.alloc(2 * (plane + scales))
        self.pool = (base, base + plane, base + plane + scales, base + 2 * plane + scales)
        self.state = weights.allocator.alloc(self._state_bytes(self.keys, slots), zero=True)
        for i, block in enumerate(sorted(self.cold)):
            self.caches[block] = i * experts, self.original(weights, block)

    @staticmethod
    def original(weights, block):
        prefix = f'b{block}.expert_'
        return tuple(weights.ptr(prefix + key) for key in ('w1', 'w1_scale', 'w2', 'w2_scale'))

    def banks(self, weights, block, ids, pairs, glue):
        """Bring this batch's experts into the pool and rewrite ``ids`` to slots.

        A block without a cache, or a batch over ``limit``, keeps its IDs.
        """
        cache = self.caches.get(block)
        if cache is None or pairs > self.limit:
            return self.original(weights, block)
        base, source = cache
        # One stream uses the pool at a time: a caller off stream zero orders
        # itself against it. Never expose remapped IDs without the matching
        # copy or reuse potentially partial metadata.
        try:
            glue.promote_experts(ids, self.state, source, self.pool[0], self.keys, self.slots,
                                 pairs, self.vectors, base)
        except BaseException:
            self.caches.clear()
            raise
        return self.pool

    def sorted_banks(self, weights, block, ws, max_chunks, glue):
        """(bank, chunk experts) pairs that together cover a batch sorted by expert."""
        original = self.original(weights, block), ws['chunk_expert']
        cache = self.caches.get(block)
        if cache is None or glue.stream:
            return (original,)
        glue.split_chunks(ws['chunk_expert'], ws['chunk_count'], self.state + 4 * (1 + cache[0]),
                          ws['chunk_pooled'], ws['chunk_host'], max_chunks)
        return (self.pool, ws['chunk_pooled']), (original[0], ws['chunk_host'])

    def mapped(self, size: int) -> int:
        host = self.runtime.host_malloc(size)
        self._owners.append(host)
        return self.runtime.host_get_device_pointer(host)

    def close(self) -> None:
        if self._owners:
            self.runtime.stream_synchronize(0)
        self.caches.clear()
        while self._owners:
            self.runtime.host_free(self._owners[-1])
            self._owners.pop()
