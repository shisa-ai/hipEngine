"""Placement and lifetime of NemoChonk's strip-major MXFP4 expert banks."""

from __future__ import annotations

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
        # Stream for copies that run beside the mixer, and its two events.
        self._copy: tuple[int, int, int] = (0, 0, 0)
        self._copying = False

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
        self._copy = (self.runtime.stream_create(), self.runtime.event_create(), self.runtime.event_create())
        for i, block in enumerate(sorted(self.cold)):
            self.caches[block] = i * experts, self.original(weights, block)

    @staticmethod
    def original(weights, block):
        prefix = f'b{block}.expert_'
        return tuple(weights.ptr(prefix + key) for key in ('w1', 'w1_scale', 'w2', 'w2_scale'))

    def join(self) -> None:
        """Make stream zero wait for copies started with ``ahead``."""
        if self._copying:
            self.runtime.stream_wait_event(0, self._copy[2])
            self._copying = False

    def banks(self, weights, block, ids, pairs, glue, ahead=False):
        """Bring this batch's experts into the pool and rewrite ``ids`` to slots.

        A block without a cache, or a batch over ``limit``, keeps its IDs. With
        ``ahead`` the caller must ``join`` before it reads the pool.
        """
        cache = self.caches.get(block)
        if cache is None or pairs > self.limit:
            return self.original(weights, block)
        base, source = cache
        # Model execution is serialized on stream zero. Never expose remapped
        # IDs without the matching copy or reuse potentially partial metadata.
        if glue.stream:
            return source
        self.join()
        copy = self._copy if ahead else (0, 0, 0)
        try:
            glue.promote_experts(ids, self.state, source, self.pool[0], self.keys, self.slots,
                                 pairs, self.vectors, base, copy)
        except BaseException:
            self.caches.clear()
            raise
        self._copying = bool(copy[0])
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
        stream, *events = self._copy
        self._copy, self._copying = (0, 0, 0), False
        if stream:
            self.runtime.stream_synchronize(stream)
            for event in events:
                self.runtime.event_destroy(event)
            self.runtime.stream_destroy(stream)
        while self._owners:
            self.runtime.host_free(self._owners[-1])
            self._owners.pop()
