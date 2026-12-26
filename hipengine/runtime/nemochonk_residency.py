"""Placement and lifetime of NemoChonk's strip-major MXFP4 expert banks."""

from __future__ import annotations


class ExpertResidency:
    def __init__(self, runtime):
        self.runtime = runtime
        self.cold: set[int] = set()
        self._owners: list[int] = []
        self.caches: dict[int, tuple[int, tuple[int, ...], tuple[int, ...]]] = {}
        self.slots = 0

    @staticmethod
    def _state_bytes(experts: int, slots: int) -> int:
        # LRU headers, expert lookup, owner/prev/next (slot zero is null), misses.
        return 4 * (3 + experts + 3 * (slots + 1) + slots)

    def plan(self, blocks: list[int], *, bank_bytes: int, budget: int,
             experts: int = 0, top_k: int = 1) -> None:
        # Early layers had the least reuse in W7900 code, prose and JSON traces.
        # Reserve a cache per spilled layer before filling whole early banks.
        self.slots = 0
        hot = max(0, budget // bank_bytes)
        slots = min(experts // 4, 112)
        if hot < len(blocks) and slots >= top_k:
            cache = slots * (bank_bytes // experts) + self._state_bytes(experts, slots)
            if cache < bank_bytes and budget >= len(blocks) * cache:
                hot = (budget - len(blocks) * cache) // (bank_bytes - cache)
                # Spend the fraction left after the last complete bank on
                # additional slots, without changing host RAM or scratch space.
                per_bank = (budget - hot * bank_bytes) // (len(blocks) - hot)
                fixed = self._state_bytes(experts, 0)
                per_slot = bank_bytes // experts + self._state_bytes(experts, 1) - fixed
                self.slots = min(experts, (per_bank - fixed) // per_slot)
        self.cold = set(blocks[hot:])

    def enable(self, weights) -> None:
        """Build private device slots for each spilled bank, shared by its two projections."""
        slots = self.slots
        if not slots or not self.cold:
            return
        width = weights.spec.expert_hidden_dim * weights.spec.expert_latent_dim // 2
        if width % 256:
            return  # vectorized copies include a 16-byte scale vector
        self.experts = weights.spec.num_experts
        self.vectors = width // 16
        plane = width * slots
        scales = plane // 16
        for block in sorted(self.cold):
            src = self.original(weights, block)
            base = weights.allocator.alloc(2 * (plane + scales))
            dest = (base, base + plane, base + plane + scales, base + 2 * plane + scales)
            state = weights.allocator.alloc(self._state_bytes(self.experts, slots), zero=True)
            self.caches[block] = state, src, dest

    @staticmethod
    def original(weights, block):
        prefix = f'b{block}.expert_'
        return tuple(weights.ptr(prefix + key) for key in ('w1', 'w1_scale', 'w2', 'w2_scale'))

    def banks(self, weights, block, ids, pairs, glue):
        cache = self.caches.get(block)
        if cache is None or pairs > self.slots:
            return self.original(weights, block)
        state, source, dest = cache
        # Model execution is serialized on stream zero. Never expose remapped
        # IDs without the matching copy or reuse potentially partial metadata.
        if glue.stream:
            return source
        try:
            glue.promote_experts(ids, state, source, dest[0], self.experts, self.slots, pairs, self.vectors)
        except BaseException:
            self.caches.pop(block)
            raise
        return dest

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
